"""Serial recorded Stage 3 study. Only generated pixels and the three open training maps."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .stage3_baseline import (fixture, encode_chart_with_tonic_gpu, extract_multistrip_from_chart,
                              _prepare_visual, Stage3Bridge, Cord, checkpoint, create_fly,
                              save_replay, score_osu_4k)
from .stage3_verify import verify_record
from .wave2_feedback import Feedback
from .wave2_gates import world
from .wave2_streams import prepare_wave2_inputs
from .wave2_study import TRAIN_SLUGS, parse_seeds, summarize_replay_metrics


def finalize_key_events(fly, n_frames: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return paired (downs, ups), closing any open holds at song end."""
    if hasattr(fly, "finalize_events"):
        downs, ups = fly.finalize_events()
    else:
        downs, ups = fly.key_events()
    end_ms = int(n_frames) * 5
    closed_downs, closed_ups = [], []
    for d, u in zip(downs, ups):
        d_arr = np.asarray(d, dtype=np.int64)
        u_arr = np.asarray(u, dtype=np.int64)
        if len(u_arr) < len(d_arr):
            close_t = max(end_ms, int(d_arr[-1])) if len(d_arr) else end_ms
            u_arr = np.append(u_arr, np.full(len(d_arr) - len(u_arr), close_t, dtype=np.int64))
        closed_downs.append(d_arr)
        closed_ups.append(u_arr)
    return closed_downs, closed_ups


def episode(root, cns, w, fly, stage, slug, step, weights=None, *, seed=None, folder_suffix=""):
    pilot = stage == "pilot"
    if slug not in TRAIN_SLUGS and not (pilot and slug == "fixture"):
        raise ValueError("Outside training pool")
    folder = root / f"{step:02d}-{stage}-{slug}{folder_suffix}"
    folder.mkdir()
    learn = stage in ("train", "pilot")
    seed = (8100 + step if stage == "train" else 8100) if seed is None else int(seed)
    brain = fly.brain
    fly.reset(rng_seed=seed)
    if weights is not None:
        fly.set_plastic_state(weights)
    hold_ref_ms = float(brain.t_ref_vec[brain.native_posture_i[:4], 0].mean().item())
    info = dict(stage=stage, slug=slug, step=step, seed=seed, learn=learn,
                config=dict(cns.config, hold_ref_ms=hold_ref_ms, body="stage3", feedback=True,
                            modeled_neck=True, song=not pilot, world=not pilot),
                checkpoint="checkpoint.npz",
                revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    print("starting", folder, flush=True)
    (folder/"config.json").write_text(json.dumps(info, indent=2))
    before = checkpoint(folder, brain, "initial")
    if weights is not None and any(k not in before or not np.array_equal(before[k], weights[k]) for k in weights):
        raise RuntimeError("Weight restoration mismatch")
    if pilot:
        chart = fixture()
        enc = encode_chart_with_tonic_gpu(chart, 28.)
        inp = _prepare_visual(cns.brain_anatomy, w, brain, slug, chart, enc,
                              strips=extract_multistrip_from_chart(chart, 28.))
    else:
        inp = prepare_wave2_inputs(cns, w, slug, seed)
        chart = inp["chart"]
        audio = torch.from_numpy(inp["audio_spikes"]).cuda()
        senses = world(cns, inp["n_frames"]*5, seed+5000)
    n, lead = inp["n_frames"], inp["lead_in_ms"]
    judge = Feedback(chart, lead, brain.da_mode) if learn else None
    reward = None
    pulses = []
    trace = np.empty((n, 5, 12), bool)
    previous = np.zeros(4, bool)
    start = time.perf_counter()
    for f in range(n):
        t = 5*(f+1)
        j = 5*(f % 2000)
        if not pilot and j == 0:
            chunk = torch.from_numpy(senses[5*f:5*(f+2000)]).cuda()
        out = fly.step_5ms(inp["vis_gpu"][f], optic_tonic4=inp["tonic4_signed"][f],
                           audio_5ms=None if pilot else audio[t-5:t],
                           world_senses_5ms=None if pilot else chunk[j:j+5],
                           reward_us_5ms=reward, learn=learn)
        trace[f,:,:4] = out["dn_spikes_5x4"]
        trace[f,:,4:] = out["posture_spikes_5x8"]
        if learn:
            keys = out["key_down_5x4"][-1]
            reward = judge.step(t, keys & ~previous, previous & ~keys)
            previous = keys.copy()
            if np.any(reward):
                pulses.append([t, np.asarray(reward).tolist()])
        if (f+1) % 2000 == 0:
            print(folder.name, f+1, n, round(time.perf_counter()-start, 1), flush=True)
    np.save(folder/"descending.npy", trace.reshape(-1, 12))
    (folder/"feedback.json").write_text(json.dumps(pulses))
    after = checkpoint(folder, brain, "checkpoint")
    downs, ups = finalize_key_events(fly, n)
    rates = brain.get_summary_rates()["rates_hz"][cns.brain_anatomy["cmap"]["all_dn_idxs"]]
    pre_score = score_osu_4k(chart, downs, ups, lead_in_ms=lead)
    extra = summarize_replay_metrics(chart, downs, ups, lead, pre_score)
    info.update(wall_s=time.perf_counter()-start, digest=chart.digest(),
                changed={k:int(np.count_nonzero(after[k] != before[k])) for k in before},
                runaway=int((rates > 50).sum()), peak_hz=float(rates.max()),
                rotated=score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)["combined_lazer_acc"],
                accuracy=pre_score["combined_lazer_acc"], misses=pre_score["misses"],
                judgments=pre_score["judgment_counts"],
                presses=sum(map(len, downs)), pulses=len(pulses), **extra)
    score = save_replay(folder, chart, lead, n, downs, ups, info)
    if score["misses"] != info["misses"]:
        raise RuntimeError("Saved replay score differs")
    with (root/"scores.jsonl").open("a") as log:
        print(json.dumps(info), file=log)
    print("verified", json.dumps(info), flush=True)
    if learn and not any(info["changed"].values()):
        raise RuntimeError("No learning detected")
    if learn and (getattr(brain, "aud_learn", None) is False or getattr(getattr(brain, "wave2", None), "aud_learn", None) is False) and (info["changed"].get("aud_w", 0) or info["changed"].get("aud_w_slow", 0)):
        raise RuntimeError("Audio weights changed while aud_learn=False")
    if not learn and any(info["changed"].values()):
        raise RuntimeError("Frozen weights changed")
    return after


DEFAULT_BASELINE_DIR = Path("runs/stage3-baseline-004")


def run(root, *, da_mode="compartment_da", profile="motor", aud_learn=True, seeds=(8100,),
        baseline_dir: Path | None = DEFAULT_BASELINE_DIR):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Expected at least one RNG seed")
    if baseline_dir is not None:
        if baseline_dir.exists():
            print("verified baseline", verify_record(baseline_dir), flush=True)
        elif baseline_dir != DEFAULT_BASELINE_DIR:
            raise FileNotFoundError(f"Stage 3 baseline directory not found: {baseline_dir}")
        else:
            print(f"skipping baseline check ({baseline_dir} not found)", flush=True)
    root.mkdir(exist_ok=False)
    cns, w = create_fly(da_mode, profile, True, aud_learn=aud_learn)
    fly = Stage3Bridge.from_wave2(cns, Cord())
    multi = len(seeds) > 1

    def play(stage, slug, step, weights=None, *, seed=None):
        suffix = f"-s{seed}" if (seed is not None and (multi or seed != 8100)) else ""
        return episode(root, cns, w, fly, stage, slug, step, weights, seed=seed, folder_suffix=suffix)

    train_seed = seeds[0]
    play("pilot", "fixture", 0, seed=train_seed)
    cc = "04_cc_omega"
    for eval_seed in seeds:
        play("naive", cc, 0, seed=eval_seed)
    weights = None
    for step, slug in enumerate(TRAIN_SLUGS, 1):
        weights = play("train", slug, step, weights, seed=train_seed + step)
    np.savez_compressed(root/"trained.npz", **weights)
    for slug in (cc, *(s for s in TRAIN_SLUGS if s != cc)):
        for eval_seed in seeds:
            play("frozen", slug, 3, weights, seed=eval_seed)
            if slug != cc:
                play("naive", slug, 0, seed=eval_seed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--da-mode", choices=["compartment_da", "global_da"], default="compartment_da")
    p.add_argument("--profile", choices=["original", "motor", "mb_necessity"], default="motor")
    p.add_argument("--no-aud-learn", action="store_true", help="Disable auditory edge plasticity (aud_learn=False)")
    p.add_argument(
        "--seeds", type=parse_seeds, default=[8100],
        help="Comma-separated evaluation noise RNG seeds (first seed trains the fly once; all seeds evaluate naive/frozen)",
    )
    p.add_argument(
        "--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR,
        help="Optional Stage 3 baseline record directory to verify before training",
    )
    p.add_argument("--no-baseline", action="store_true", help="Skip baseline record verification")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    name = args.name
    if Path(name).name != name or not name.startswith("stage3-train-"):
        raise ValueError("Use a new stage3-train- run name")
    run(Path("runs")/name, da_mode=args.da_mode, profile=args.profile,
        aud_learn=not args.no_aud_learn, seeds=args.seeds,
        baseline_dir=None if args.no_baseline else args.baseline_dir)
