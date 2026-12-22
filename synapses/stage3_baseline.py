"""Recorded untrained qualification on generated pixels, never a held-out song."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .osu_mania_fly_arena import LANE_TO_KEY, OsuChart, OsuNote, TimingPoint, score_osu_4k
from .osu_optic_lobe_v7 import extract_multistrip_from_chart
from .osu_user_pool_trainer import encode_chart_with_tonic_gpu
from .stage3_bridge import Stage3Bridge
from .stage3_cord import Cord
from .wave2_replay import save_replay
from .wave2_streams import _prepare_visual
from .wave2_study import checkpoint, create_fly


def fixture():
    notes = tuple(OsuNote(k, LANE_TO_KEY[k], t, t+length, bool(length))
                  for k, t, length in [(0, 1000, 0), (1, 1400, 0), (2, 1800, 0),
                                       (3, 2200, 0), (3, 2400, 0), (0, 2800, 450)])
    return OsuChart("Isolated switches", "", "Stage 3", "01", 4, 9,
                    (TimingPoint(0, 400),), notes, 4050)


def run(folder, blank=False):
    folder.mkdir(parents=True, exist_ok=False)
    chart = fixture()
    seed = 8100
    cns, w = create_fly("compartment_da", "motor", True)
    b = cns.brain
    bridge = Stage3Bridge.from_wave2(cns, Cord())
    bridge.reset(rng_seed=seed)
    hold_ref_ms = float(b.t_ref_vec[b.native_posture_i[:4], 0].mean().item())
    info = dict(stage="visual_off" if blank else "untrained", step=0, seed=seed,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                config=dict(cns.config, hold_ref_ms=hold_ref_ms, body="stage3", audio="silent",
                            world="off", feedback=True, modeled_neck=True),
                digest=chart.digest(), checkpoint="checkpoint.npz", learn=False)
    (folder/"config.json").write_text(json.dumps(info, indent=2))
    checkpoint(folder, b, "initial")
    enc = encode_chart_with_tonic_gpu(chart, 28.)
    strips = extract_multistrip_from_chart(chart, 28.)
    visual = _prepare_visual(cns.brain_anatomy, w, b, "stage3", chart, enc, strips=strips)
    trace = []
    descending = []
    for f in range(visual["n_frames"]):
        out = bridge.step_5ms(None if blank else visual["vis_gpu"][f],
                              optic_tonic4=None if blank else visual["tonic4_signed"][f])
        descending.append(np.column_stack((out["dn_spikes_5x4"], out["posture_spikes_5x8"])))
        trace.append(np.r_[out["dn_spikes_5x4"].sum(0), out["posture_spikes_5x8"].sum(0),
                           out["next_an_5x131"].sum(), bridge.motor.legs.travel,
                           bridge.motor.legs.stretch])
    np.save(folder/"motion.npy", trace)
    np.save(folder/"descending.npy", np.concatenate(descending))
    checkpoint(folder, b, "checkpoint")
    with np.load(folder/"initial.npz") as a, np.load(folder/"checkpoint.npz") as z:
        if any(not np.array_equal(a[k], z[k]) for k in a.files):
            raise RuntimeError("Frozen state changed")
    downs, ups = bridge.finalize_events()
    lead = visual["lead_in_ms"]
    rates = b.get_summary_rates()["rates_hz"][cns.brain_anatomy["cmap"]["all_dn_idxs"]]
    info.update(runaway=int((rates > 50).sum()), peak_hz=float(np.max(rates)),
                rotated=score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)["combined_lazer_acc"])
    score = save_replay(folder, chart, lead, visual["n_frames"], downs, ups, info)
    print(info, downs, ups, score["combined_lazer_acc"], score["judgment_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--blank", action="store_true")
    args = parser.parse_args()
    if not args.name.startswith("stage3-") or Path(args.name).name != args.name:
        parser.error("Choose a new stage3- run name")
    run(Path("runs")/args.name, args.blank)
