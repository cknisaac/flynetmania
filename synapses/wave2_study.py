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
from .osu_mania_fly_arena import score_osu_4k
from .wave2_feedback import Feedback
from .wave2_gates import build, gates, metrics, world
from .wave2_replay import save_replay
from .wave2_streams import prepare_wave2_inputs

BLIND = "unseen_human_pick"
MARKER = Path("runs/wave2-final-blind.started")


def checkpoint(folder, brain, name):
    state = brain.get_plastic_state()
    path = folder / (name + ".npz")
    np.savez_compressed(path, **state)
    with np.load(path, allow_pickle=False) as z:
        for key, value in state.items():
            if not np.all(np.isfinite(value)) or not np.array_equal(value, z[key]):
                raise RuntimeError(f"Checkpoint failed verification: {key}")
    return {key: state[key] for key in ("kc_w", "aud_w")}


def episode(cns, w, root, step, stage, slug, seed, weights=None, *, blind_marker=MARKER):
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
        final_blind_marker=blind_marker if slug == BLIND else None)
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
    (folder/"feedback.json").write_text(json.dumps(pulses))
    sc = save_replay(folder, chart, lead, n, downs, ups, rec)
    rot = score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)
    rec.update(acc=sc["combined_lazer_acc"], misses=sc["misses"],
               judgments=sc["judgment_counts"], rotated=rot["combined_lazer_acc"])
    with (root/"scores.jsonl").open("a") as out:
        print(json.dumps(rec), file=out)
    print(json.dumps(rec), flush=True)
    if learn and not delta["kc_w"]:
        raise RuntimeError("No KC updates. Retain the recorded failure.")
    if not learn and any(delta.values()):
        raise RuntimeError("Frozen weights changed")
    return after, rec


def create_fly(mode, profile, fast):
    if profile == "original":
        return build(mode, fast=fast)
    if profile == "motor":
        from .wave2_motor_learning import MotorEligibleBrain
        return build(mode, gk=(1.55, 3.85, 4.10, 3.35), adaptation=0.65,
                     visual_gain=(0.20, 0.31, 0.37, 0.23), fast_off_decay=True,
                     brain_type=MotorEligibleBrain, fast=fast)
    raise ValueError(profile)


def study(root, mode, passes, final, profile="original", fast=False, source=None,
          hold_ref=None, controls=False):
    root.mkdir(exist_ok=False)
    cns, w = create_fly(mode, profile, fast)
    source_config = json.loads(json.dumps(cns.config))
    if hold_ref is not None:
        # Only the four tonic posture cells. Playing and OFF DNs keep 3 ms.
        b = cns.brain
        b.t_ref_vec[b.native_posture_i[:4], 0] = hold_ref
        cns.config["hold_ref_ms"] = hold_ref
    report = gates(cns, w)
    (root/"gates.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Native qualification failed")
    step = 0
    seed = 8100
    probe = "04_cc_omega"
    if source is None:
        episode(cns, w, root, step, "naive", probe, seed)
        weights = None
        for epoch in range(passes):
            for slug in TRAIN_SLUGS:
                step += 1
                weights, _ = episode(cns, w, root, step, "train", slug, seed+step, weights)
        np.savez_compressed(root/"trained.npz", **weights)
        for stage in ("trained", "mb_ablated", "shifted", "visual_off"):
            step += 1
            episode(cns, w, root, step, stage, probe, seed, weights)
    else:
        info = json.loads((source/"gates.json").read_text())
        if not info["passed"] or info.get("config") != source_config:
            raise ValueError("Source and evaluation profiles must match")
        with np.load(source/"trained.npz", allow_pickle=False) as z:
            weights = {key:z[key] for key in ("kc_w","aud_w")}
        np.savez_compressed(root/"trained.npz", **weights)
        if controls:
            episode(cns, w, root, step, "naive", probe, seed)
            step += 1
        episode(cns, w, root, step, "trained", probe, seed, weights)
        if controls:
            for stage in ("mb_ablated", "shifted", "visual_off"):
                step += 1
                episode(cns, w, root, step, stage, probe, seed, weights)
    if final:
        for slug in (*[s for s in TRAIN_SLUGS if s != probe], *EXECUTION_ORDER, BLIND):
            step += 1
            episode(cns, w, root, step, "final_blind" if slug == BLIND else "trained",
                    slug, seed, weights)
            if controls and slug in TRAIN_SLUGS:
                for stage in ("naive", "mb_ablated", "shifted", "visual_off"):
                    step += 1
                    episode(cns, w, root, step, stage, slug, seed,
                            None if stage == "naive" else weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--mode", choices=["compartment_da", "global_da"], default="compartment_da")
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--final", action="store_true")
    p.add_argument("--source", type=Path, help="Evaluate a previous study without retraining")
    p.add_argument("--profile", choices=["original", "motor"], default="original")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--hold-ref", type=float, choices=[3.0, 4.0])
    p.add_argument("--controls", action="store_true", help="Repeat controls on all nonblind easy songs")
    args = p.parse_args()
    if Path(args.name).name != args.name or args.passes < 1:
        p.error("Choose a new run name and at least one pass")
    study(Path("runs")/args.name, args.mode, args.passes, args.final,
          args.profile, args.fast, args.source, args.hold_ref, args.controls)
