"""Audit local documentary records and export only small, non-media results."""
import argparse
import json
from pathlib import Path

import numpy as np

from .wave2_replay import load_replay
from .osu_mania_fly_arena import JUDGMENT_NAMES


def audit(root):
    records = []
    previous = None
    evaluating = not any(json.loads(line)["stage"] == "train"
                         for line in (root/"scores.jsonl").read_text().splitlines())
    if evaluating and (root/"trained.npz").exists():
        with np.load(root/"trained.npz") as z:
            previous = {k:z[k] for k in ("kc_w", "aud_w")}
    for line in (root/"scores.jsonl").read_text().splitlines():
        rec = json.loads(line)
        step, stage, slug = rec["step"], rec["stage"], rec["slug"]
        folder = root/f"{step:03d}-{stage}-{slug}"
        manifest = json.loads((folder/"replay.json").read_text())
        timeline = json.loads((folder/"timeline.json").read_text())
        scores = manifest["score"]
        if (not manifest["playback_verified"] or scores["combined_lazer_acc"] != rec["acc"]
                or scores["misses"] != rec["misses"]):
            raise ValueError(f"Manifest mismatch in {folder}")
        movie, ids, downs, ups = load_replay(folder)
        if len(ids) != rec["n_frames"] or list(map(len, downs)) != rec["downs"]:
            raise ValueError(f"Stream mismatch in {folder}")
        sample = movie[ids[[0, len(ids)//2, -1]]]
        if sample.shape != (3,416,416) or not np.isfinite(sample).all():
            raise ValueError("Invalid raster")
        errors, tail_errors = [], []
        counts = [0]*6
        last = [None]*4
        bins = {k:{"heads":0, "misses":0} for k in ("first","lt75","75to100","100to150","ge150")}
        for row in timeline:
            key = row["key"]
            t = row["start_ms"]
            gap = t-last[key] if last[key] is not None else None
            bucket = ("first" if gap is None else "lt75" if gap < 75 else
                      "75to100" if gap < 100 else "100to150" if gap < 150 else "ge150")
            last[key] = t
            bins[bucket]["heads"] += 1
            bins[bucket]["misses"] += int(row["judgment"] == JUDGMENT_NAMES[5])
            counts[JUDGMENT_NAMES.index(row["judgment"])] += 1
            if row["offset_ms"] is not None and row["judgment"] != JUDGMENT_NAMES[5]:
                errors.append(row["offset_ms"])
            if row["is_ln"]:
                counts[JUDGMENT_NAMES.index(row["tail_judgment"])] += 1
                if row["tail_offset_ms"] is not None and row["tail_judgment"] != JUDGMENT_NAMES[5]:
                    tail_errors.append(row["tail_offset_ms"])
        if counts != rec["judgments"] or counts[-1] != rec["misses"]:
            raise ValueError(f"Judgment mismatch in {folder}")
        rec["key_targets"] = [sum(r["key"] == k for r in timeline) for k in range(4)]
        rec["by_same_key_head_gap_ms"] = bins
        rec["median_head_ms"] = float(np.median(errors)) if errors else None
        rec["median_tail_ms"] = float(np.median(tail_errors)) if tail_errors else None
        rec["feedback_ticks"] = len(json.loads((folder/"feedback.json").read_text()))
        stats = {}
        with np.load(folder/"initial.npz") as a, np.load(folder/"checkpoint.npz") as b:
            for name in ("kc_w","aud_w"):
                v = b[name]
                diff = v-a[name]
                if not np.isfinite(v).all() or v.min() < 0 or np.count_nonzero(diff) != rec["changed"][name]:
                    raise ValueError(f"Invalid {name} in {folder}")
                if previous is not None and stage != "naive" and not np.array_equal(a[name], previous[name]):
                    raise ValueError(f"Discontinuous {name} in {folder}")
                stats[name] = dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                                   zero=int((v==0).sum()), mean_abs_change=float(np.abs(diff).mean()))
            if not evaluating and stage in ("naive", "train"):
                previous = {k:b[k].copy() for k in stats}
        rec["weights"] = stats
        records.append(rec)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    records = audit(args.root)
    with args.output.open("x") as f:
        json.dump(records, f, indent=2)
        f.write("\n")
