"""Serial recorded Stage 3 study. Only generated pixels and the three open training maps."""
import json
from pathlib import Path
import subprocess
import sys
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
from .wave2_study import TRAIN_SLUGS


def episode(root, cns, w, fly, stage, slug, step, weights=None):
    pilot = stage == "pilot"
    if slug not in TRAIN_SLUGS and not (pilot and slug == "fixture"):
        raise ValueError("Outside training pool")
    folder = root / f"{step:02d}-{stage}-{slug}"
    folder.mkdir()
    learn = stage in ("train", "pilot")
    seed = 8100 + step if stage == "train" else 8100
    brain = fly.brain
    fly.reset(rng_seed=seed)
    if weights is not None:
        fly.set_plastic_state(weights)
    info = dict(stage=stage, slug=slug, step=step, seed=seed, learn=learn,
                config=dict(cns.config, hold_ref_ms=4, body="stage3", feedback=True,
                            modeled_neck=True, song=not pilot, world=not pilot),
                checkpoint="checkpoint.npz",
                revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    print("starting", folder, flush=True)
    (folder/"config.json").write_text(json.dumps(info, indent=2))
    before = checkpoint(folder, brain, "initial")
    if weights is not None and any(not np.array_equal(before[k], weights[k]) for k in before):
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
    downs, ups = fly.key_events()
    rates = brain.get_summary_rates()["rates_hz"][cns.brain_anatomy["cmap"]["all_dn_idxs"]]
    info.update(wall_s=time.perf_counter()-start, digest=chart.digest(),
                changed={k:int(np.count_nonzero(after[k] != before[k])) for k in before},
                runaway=int((rates > 50).sum()), peak_hz=float(rates.max()),
                rotated=score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)["combined_lazer_acc"])
    score = save_replay(folder, chart, lead, n, downs, ups, info)
    info.update(accuracy=score["combined_lazer_acc"], misses=score["misses"],
                judgments=score["judgment_counts"], excess=round(score["excess_per_note"]*score["notes"]),
                presses=sum(map(len, downs)), pulses=len(pulses))
    with (root/"scores.jsonl").open("a") as log:
        print(json.dumps(info), file=log)
    print("verified", json.dumps(info), flush=True)
    if learn and not any(info["changed"].values()):
        raise RuntimeError("No learning detected")
    if not learn and any(info["changed"].values()):
        raise RuntimeError("Frozen weights changed")
    return after


def run(root):
    root.mkdir(exist_ok=False)
    print("verified baseline", verify_record(Path("runs/stage3-baseline-004")), flush=True)
    cns, w = create_fly("compartment_da", "motor", True)
    b = cns.brain
    b.t_ref_vec[b.native_posture_i[:4], 0] = 4.
    fly = Stage3Bridge.from_wave2(cns, Cord())
    def play(*args):
        return episode(root, cns, w, fly, *args)
    play("pilot", "fixture", 0)
    cc = "04_cc_omega"
    play("naive", cc, 0)
    weights = None
    for step, slug in enumerate(TRAIN_SLUGS, 1):
        weights = play("train", slug, step, weights)
    np.savez_compressed(root/"trained.npz", **weights)
    for slug in (cc, *(s for s in TRAIN_SLUGS if s != cc)):
        play("frozen", slug, 3, weights)
        if slug != cc:
            play("naive", slug, 0)


if __name__ == "__main__":
    name = sys.argv[1]
    if Path(name).name != name or not name.startswith("stage3-train-"):
        raise ValueError("Use a new stage3-train- run name")
    run(Path("runs")/name)
