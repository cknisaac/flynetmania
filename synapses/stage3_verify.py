"""Audit archived Stage 3 intervention traces and pixel replays on CPU."""
import json
from pathlib import Path

import numpy as np

from .stage3_baseline import fixture
from .wave2_replay import load_replay, render_compact_movie, score_osu_4k


def verify_record(folder):
    data = json.loads((folder/"replay.json").read_text())
    chart = fixture()
    bank, ids, downs, ups = load_replay(folder)
    expected, idx, lead = render_compact_movie(chart)
    if not (data["metadata"]["digest"] == chart.digest() and data["lead_in_ms"] == lead
            and len(ids) == data["n_frames"] and np.array_equal(ids, idx)
            and np.array_equal(bank.index, expected.index)
            and np.array_equal(bank.tiles, expected.tiles)):
        raise ValueError("Screen archive differs from fixture")
    score = score_osu_4k(chart, downs, ups, lead_in_ms=lead)
    if score != data["score"]:
        raise ValueError("Reopened score differs")
    with np.load(folder/"initial.npz") as a, np.load(folder/"checkpoint.npz") as b:
        if set(a.files) != set(b.files) or any(
                not np.isfinite(a[k]).all() or not np.array_equal(a[k], b[k]) for k in a.files):
            raise ValueError("Untrained checkpoint mismatch")
    motion = np.load(folder/"motion.npy")
    if motion.shape != (len(ids), 23) or not np.isfinite(motion).all():
        raise ValueError("Incomplete mechanical trace")
    return dict(stage=data["metadata"]["stage"], presses=sum(map(len, downs)),
                judgments=score["judgment_counts"], accuracy=score["combined_lazer_acc"],
                runaway=data["metadata"]["runaway"], ascending=int(motion[:, 12].sum()),
                hold_window_dn=motion[520:680, :12].sum(0).astype(int).tolist())


def motor_summary(folder):
    def read(name):
        return json.loads((folder/(name+".json")).read_text())

    rest = read("rest")
    if any(rest["down"]) or rest["motor_spikes_ms"]:
        raise ValueError("Rest activity")
    for k in range(4):
        trial = read(f"tap{k}")
        for i, (down, up) in enumerate(zip(trial["down"], trial["up"])):
            if len(down) != int(i == k) or len(up) != len(down) or (down and up[0] <= down[0]):
                raise ValueError("Tap isolation or release failure")
    summary = {}
    for name in ("loom", "groomL", "groomR", "odor", "odor_swap"):
        trial, off = read(name), read(name+"_off")
        if not off["silenced"] or trial["world_spikes"] != off["world_spikes"] or any(
                off[key] != rest[key] for key in ("stretch", "down", "up", "motor_spikes_ms")):
            raise ValueError("Unmatched control")
        spikes = trial["motor_spikes_ms"]
        summary[name] = dict(active_mn=len(spikes), spikes=sum(map(len, spikes.values())),
                             identified={k: len(spikes.get(k, [])) for k in
                                         ("10068", "10110", "12686", "16250")})
    return summary


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:]:
        folder = Path("runs")/name
        print(name, motor_summary(folder) if (folder/"rest.json").exists() else verify_record(folder))
