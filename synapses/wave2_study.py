"""Serial native Level 1 study. Run with python -m synapses.wave2_study RUN_NAME."""
from pathlib import Path
import argparse
import json
import subprocess
import time

import numpy as np
import torch

from .complete_cns_pinnacle import TRAIN_SLUGS
from .complete_cns_boss_gauntlet import EXECUTION_ORDER
from .osu_mania_fly_arena import JUDGMENT_NAMES, score_osu_4k
from .wave2_feedback import Feedback
from .wave2_gates import build, gates, metrics, world
from .wave2_replay import _timeline, save_replay
from .wave2_streams import prepare_wave2_inputs

BLIND = "unseen_human_pick"
MARKER = Path("runs/wave2-final-blind.started")
WEIGHT_KEYS = ("kc_w", "kc_w_slow", "aud_w", "aud_w_slow")


def load_weight_state(path: Path) -> dict[str, np.ndarray]:
    """Load plastic weight arrays (fast and consolidated slow when present)."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in ("kc_w", "aud_w") if k not in z.files]
        if missing:
            raise KeyError(f"Missing required weight keys {missing} in {path}")
        return {key: z[key].copy() for key in WEIGHT_KEYS if key in z.files}


def checkpoint(folder, brain, name):
    state = brain.get_plastic_state()
    path = folder / (name + ".npz")
    np.savez_compressed(path, **state)
    with np.load(path, allow_pickle=False) as z:
        for key, value in state.items():
            if not np.all(np.isfinite(value)) or not np.array_equal(value, z[key]):
                raise RuntimeError(f"Checkpoint failed verification: {key}")
    missing = [k for k in ("kc_w", "aud_w") if k not in state]
    if missing:
        raise KeyError(f"Missing required weight keys {missing} in plastic state")
    return {key: state[key] for key in WEIGHT_KEYS if key in state}


def parse_seeds(spec: str) -> list[int]:
    """Parse a comma-separated list of integer RNG seeds."""
    parts = [s.strip() for s in str(spec).split(",") if s.strip()]
    if not parts:
        raise ValueError("Expected at least one RNG seed")
    return [int(p) for p in parts]


def parse_slugs(spec: str) -> list[str]:
    """Parse a comma-separated list of chart slugs."""
    parts = [s.strip() for s in str(spec).split(",") if s.strip()]
    if not parts:
        raise ValueError("Expected at least one chart slug")
    return parts


def summarize_replay_metrics(chart, downs, ups, lead, score) -> dict:
    """Compute exact-key, excess-press, timing-spread, and per-key miss summaries."""
    tl = _timeline(chart, downs, ups, lead)
    errors = []
    per_key_misses = [0, 0, 0, 0]
    for row in tl:
        k = int(row["key"])
        if row["judgment"] == JUDGMENT_NAMES[5]:
            per_key_misses[k] += 1
        elif row.get("offset_ms") is not None:
            errors.append(float(row["offset_ms"]))
        if row.get("is_ln") and row.get("tail_judgment") == JUDGMENT_NAMES[5]:
            per_key_misses[k] += 1
    return dict(
        exact_keys=float(score["exact_keys"]),
        excess=int(round(float(score["excess_per_note"]) * int(score["notes"]))),
        excess_per_note=float(score["excess_per_note"]),
        mean_dt_ms=(score["mean_dt_ms"] if score.get("mean_dt_ms") is not None
                    else (round(float(np.mean(errors)), 2) if errors else None)),
        std_dt_ms=round(float(np.std(errors)), 2) if errors else None,
        per_key_misses=per_key_misses,
    )


def validate_source_config(source_info: dict, eval_config: dict, *, allow_config_mismatch: bool = False) -> bool:
    """Verify source run passed gates and matches eval_config unless explicitly overridden."""
    if not source_info.get("passed"):
        raise ValueError("Source study did not pass native qualification")
    src_cfg = source_info.get("config")
    norm_eval = json.loads(json.dumps(eval_config))
    if src_cfg != norm_eval:
        if not allow_config_mismatch:
            raise ValueError(
                f"Source and evaluation profiles/configs must match "
                f"(use --allow-config-mismatch to override): source={src_cfg!r}, eval={norm_eval!r}"
            )
        return True
    return False


def episode(cns, w, root, step, stage, slug, seed, weights=None, *, config_mismatch=False):
    learn = stage == "train"
    if learn and slug not in TRAIN_SLUGS:
        raise ValueError("Training map outside the three-map pool")
    if (slug == BLIND) != (stage == "final_blind"):
        raise ValueError("Blind evaluation must be final")
    folder = root / f"{step:03d}-{stage}-{slug}"
    folder.mkdir()
    print("starting", folder, flush=True)
    brain = cns.brain
    cns.reset(rng_seed=seed)
    if weights is not None:
        brain.set_plastic_state(weights)
    if stage == "mb_ablated":
        # Remove KC and WED plastic input to MBONs. Other MB inputs remain.
        for meta in (brain.kc_meta, brain.aud_meta):
            brain.w_both_gpu.values()[meta["csr_pos"]] = 0
    before = checkpoint(folder, brain, "initial")
    inp = prepare_wave2_inputs(cns, w, slug, seed,
        audio_mode="shifted187ms" if stage == "shifted" else "sync",
        final_blind_marker=MARKER if slug == BLIND else None)
    chart, lead, n = inp["chart"], inp["lead_in_ms"], inp["n_frames"]
    sounds = torch.from_numpy(inp["audio_spikes"]).cuda()
    senses = world(cns, n*5, seed+5000)
    feedback = Feedback(chart, lead, brain.da_mode) if learn else None
    us = None
    pulses = []
    start = time.perf_counter()
    for f in range(n):
        if f % 2000 == 0:
            chunk = torch.from_numpy(senses[5*f:5*(f+2000)]).cuda()
        t = 5*(f+1)
        j = 5*(f % 2000)
        cns.step_5ms(None if stage == "visual_off" else inp["vis_gpu"][f],
            optic_tonic4=None if stage == "visual_off" else inp["tonic4_signed"][f],
            audio_5ms=sounds[t-5:t], world_senses_5ms=chunk[j:j+5],
            reward_us_5ms=us, learn=learn)
        if learn:
            us = feedback.step(t, [bool(d and d[-1] == t) for d in cns.body._downs_5ms],
                               [bool(u and u[-1] == t) for u in cns.body._ups_5ms])
            if np.any(us):
                pulses.append([t, np.asarray(us).tolist()])
        if (f+1) % 10000 == 0:
            print(f"  {f+1}/{n} frames, {time.perf_counter()-start:.1f}s", flush=True)
    after = checkpoint(folder, brain, "checkpoint")
    delta = {key: int(np.count_nonzero(after[key] != before[key])) for key in before}
    downs, ups = cns.body.finalize_events()
    rec = dict(stage=stage, step=step, slug=slug, seed=seed, mode=brain.da_mode, config=cns.config,
               revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
               audio="synthetic_percussion" if slug == BLIND else "song",
               checkpoint="checkpoint.npz", n_frames=n, neurons=cns.n_total_neurons,
               wall_s=time.perf_counter()-start, changed=delta, **metrics(cns))
    if config_mismatch:
        rec["config_mismatch"] = True
    (folder/"feedback.json").write_text(json.dumps(pulses))
    sc = save_replay(folder, chart, lead, n, downs, ups, rec)
    rot = score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)
    extra = summarize_replay_metrics(chart, downs, ups, lead, sc)
    rec.update(acc=sc["combined_lazer_acc"], misses=sc["misses"],
               judgments=sc["judgment_counts"], rotated=rot["combined_lazer_acc"],
               **extra)
    with (root/"scores.jsonl").open("a") as out:
        print(json.dumps(rec), file=out)
    print(json.dumps(rec), flush=True)
    if learn and not delta["kc_w"]:
        raise RuntimeError("No KC updates. Retain the recorded failure.")
    if learn and (getattr(brain, "aud_learn", None) is False or getattr(getattr(brain, "wave2", None), "aud_learn", None) is False) and (delta.get("aud_w", 0) or delta.get("aud_w_slow", 0)):
        raise RuntimeError("Audio weights changed while aud_learn=False")
    if not learn and any(delta.values()):
        raise RuntimeError("Frozen weights changed")
    return after, rec


def create_fly(mode, profile, fast, *, aud_learn=True):
    if profile == "original":
        cns, w = build(mode, fast=fast, aud_learn=aud_learn)
    elif profile == "motor":
        from .wave2_motor_learning import MotorEligibleBrain
        cns, w = build(mode, gk=(1.55, 3.85, 4.10, 3.35), adaptation=0.65,
                       visual_gain=(0.20, 0.31, 0.37, 0.23), fast_off_decay=True,
                       brain_type=MotorEligibleBrain, fast=fast, aud_learn=aud_learn)
    elif profile == "mb_necessity":
        from .wave2_motor_learning import MotorEligibleBrain
        # Lowered direct visual_gain rebalanced across Keys 0-3 so Naive sits
        # in the ~62-70% regime without starving low-MB-scale Keys 0 and 3.
        cns, w = build(mode, gk=(1.55, 3.85, 4.10, 3.35), adaptation=0.65,
                       visual_gain=(0.125, 0.19, 0.26, 0.19), fast_off_decay=True,
                       brain_type=MotorEligibleBrain, fast=fast, aud_learn=aud_learn)
    else:
        raise ValueError(profile)
    cns.config["profile"] = profile
    cns.config["da_mode"] = mode
    cns.config["aud_learn"] = bool(aud_learn)
    return cns, w


def study(root, mode, passes, final, profile="original", fast=False, source=None,
          hold_ref=None, controls=False, *, aud_learn=True, seeds=(8100,),
          allow_config_mismatch=False, slugs=None):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Expected at least one RNG seed")
    cns, w = create_fly(mode, profile, fast, aud_learn=aud_learn)
    b = cns.brain
    if hold_ref is not None:
        # Only the four tonic posture cells. Playing and OFF DNs keep 3 ms.
        b.t_ref_vec[b.native_posture_i[:4], 0] = hold_ref
        cns.config["hold_ref_ms"] = float(hold_ref)
    else:
        cns.config["hold_ref_ms"] = float(b.t_ref_vec[b.native_posture_i[:4], 0].mean().item())
    effective_config = json.loads(json.dumps(cns.config))

    config_mismatch = False
    weights = None
    if source is not None:
        info = json.loads((source/"gates.json").read_text())
        config_mismatch = validate_source_config(
            info, effective_config, allow_config_mismatch=allow_config_mismatch
        )
        weights = load_weight_state(source / "trained.npz")

    root.mkdir(exist_ok=False)
    report = gates(cns, w)
    if config_mismatch:
        report["config_mismatch"] = True
    (root/"gates.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Native qualification failed")

    step = 0
    probe = "04_cc_omega"
    if source is None:
        train_seed = seeds[0]
        episode(cns, w, root, step, "naive", probe, train_seed)
        for epoch in range(passes):
            for slug in TRAIN_SLUGS:
                step += 1
                weights, _ = episode(cns, w, root, step, "train", slug, train_seed + step, weights)
        np.savez_compressed(root/"trained.npz", **weights)
        for eval_seed in seeds:
            if eval_seed != train_seed:
                step += 1
                episode(cns, w, root, step, "naive", probe, eval_seed)
            for stage in ("trained", "mb_ablated", "shifted", "visual_off"):
                step += 1
                episode(cns, w, root, step, stage, probe, eval_seed, weights)
    else:
        np.savez_compressed(root/"trained.npz", **weights)
        if slugs is None:
            for s_idx, eval_seed in enumerate(seeds):
                if controls:
                    if s_idx > 0 or step > 0:
                        step += 1
                    episode(cns, w, root, step, "naive", probe, eval_seed, config_mismatch=config_mismatch)
                    step += 1
                elif s_idx > 0:
                    step += 1
                episode(cns, w, root, step, "trained", probe, eval_seed, weights, config_mismatch=config_mismatch)
                if controls:
                    for stage in ("mb_ablated", "shifted", "visual_off"):
                        step += 1
                        episode(cns, w, root, step, stage, probe, eval_seed, weights, config_mismatch=config_mismatch)
        else:
            first = True
            for slug in slugs:
                if slug == BLIND:
                    if not first:
                        step += 1
                    first = False
                    episode(cns, w, root, step, "final_blind", slug, seeds[0], weights, config_mismatch=config_mismatch)
                    continue
                for eval_seed in seeds:
                    if controls:
                        if not first:
                            step += 1
                        first = False
                        episode(cns, w, root, step, "naive", slug, eval_seed, config_mismatch=config_mismatch)
                    if not first:
                        step += 1
                    first = False
                    episode(cns, w, root, step, "trained", slug, eval_seed, weights, config_mismatch=config_mismatch)
                    if controls:
                        ctrl_stages = ("mb_ablated", "shifted", "visual_off") if slug in TRAIN_SLUGS else ("mb_ablated",)
                        for stage in ctrl_stages:
                            step += 1
                            episode(cns, w, root, step, stage, slug, eval_seed, weights, config_mismatch=config_mismatch)
    if final and slugs is None:
        for slug in (*[s for s in TRAIN_SLUGS if s != probe], *EXECUTION_ORDER, BLIND):
            if slug == BLIND:
                step += 1
                episode(cns, w, root, step, "final_blind", slug, seeds[0], weights, config_mismatch=config_mismatch)
                continue
            for eval_seed in seeds:
                step += 1
                episode(cns, w, root, step, "trained", slug, eval_seed, weights, config_mismatch=config_mismatch)
                if controls:
                    ctrl_stages = ("naive", "mb_ablated", "shifted", "visual_off") if slug in TRAIN_SLUGS else ("naive", "mb_ablated")
                    for stage in ctrl_stages:
                        step += 1
                        episode(cns, w, root, step, stage, slug, eval_seed,
                                None if stage == "naive" else weights, config_mismatch=config_mismatch)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--da-mode", "--mode", dest="da_mode", choices=["compartment_da", "global_da"], default="compartment_da")
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--final", action="store_true")
    p.add_argument("--source", type=Path, help="Evaluate a previous study without retraining")
    p.add_argument("--profile", choices=["original", "motor", "mb_necessity"], default="original")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--hold-ref", type=float, choices=[3.0, 4.0])
    p.add_argument("--controls", action="store_true", help="Repeat controls on evaluated non-blind songs")
    p.add_argument("--no-aud-learn", action="store_true", help="Disable auditory edge plasticity (aud_learn=False)")
    p.add_argument(
        "--seeds", type=parse_seeds, default=[8100],
        help="Comma-separated evaluation noise RNG seeds (first seed trains the fly once; all seeds evaluate controls)",
    )
    p.add_argument("--slugs", type=parse_slugs, default=None, help="Optional comma-separated slugs to evaluate with --source")
    p.add_argument("--allow-config-mismatch", action="store_true", help="Debug flag: allow evaluating source weights with mismatched config")
    return p


if __name__ == "__main__":
    p = build_parser()
    args = p.parse_args()
    if Path(args.name).name != args.name or args.passes < 1:
        p.error("Choose a new run name and at least one pass")
    if args.slugs is not None and args.source is None:
        p.error("--slugs requires --source")
    study(Path("runs")/args.name, args.da_mode, args.passes, args.final,
          args.profile, args.fast, args.source, args.hold_ref, args.controls,
          aud_learn=not args.no_aud_learn, seeds=args.seeds,
          allow_config_mismatch=args.allow_config_mismatch, slugs=args.slugs)
