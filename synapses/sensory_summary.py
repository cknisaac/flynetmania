"""Aggregate and check the portable recordings without any GPU or local data cache."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STAGES = ("circuit", "legs", "brain", "vision", "audio", "shifted", "world")


def summarize(folder):
    rows = {}
    rates = {}
    digests = {}
    for seed in (7201, 7202, 7203):
        metrics = json.loads((folder / f"metrics_{seed}.json").read_text())
        rates[str(seed)] = metrics["rates_hz"]
        rows[str(seed)] = {}
        spikes = {}
        for stage in STAGES:
            replay = json.loads((folder / f"{seed}_{stage}.json").read_text())
            assert replay["arm"] == stage and replay["seed"] == seed
            assert replay["score"] == metrics["scores"][stage]
            spikes[stage] = replay["dn_ms"]
            score = replay["score"]
            offsets = [abs(press - t) for ts, js in zip(replay["targets"], replay["judgments"], strict=True)
                       for t, (_, grade, press) in zip(ts, js, strict=True) if grade < 5]
            assert len(offsets) + score["misses"] == score["notes"]
            rows[str(seed)][stage] = dict(score, hit_errors=offsets)
        assert spikes["circuit"] == spikes["legs"]
        assert spikes["brain"] == spikes["vision"]
    for path in sorted(folder.iterdir()):
        if path.suffix in {".gz", ".npz", ".json"} and path.name != "summary.json":
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    totals = {}
    for stage in STAGES:
        scores = [row[stage] for row in rows.values()]
        errors = [v for s in scores for v in s.pop("hit_errors")]
        notes = sum(s["notes"] for s in scores)
        great = sum(round(s["first_great_per_note"] * s["notes"]) for s in scores)
        totals[stage] = dict(
            notes=notes, first_great=great, first_great_per_note=great/notes,
            median_abs_ms=float(np.median(errors)) if errors else None,
            misses=sum(s["misses"] for s in scores),
            lazer_acc=sum(s["lazer_acc"] * s["notes"] for s in scores)/notes,
            exact_keys=sum(s["exact_keys"]*s["onsets"] for s in scores)/sum(s["onsets"] for s in scores))
    means = {arm: {k: float(np.mean([seed[arm][k] for seed in rates.values()])) for k in group}
             for arm, group in rates["7201"].items()}
    return dict(pooled=totals, per_seed=rows, mean_rates_hz=means, sha256=digests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    summary = summarize(args.folder)
    path = args.folder / "summary.json"
    if path.exists():
        assert json.loads(path.read_text()) == summary, "Replay or metrics changed"
        print("Summary and hashes verified")
    else:
        with path.open("x", encoding="utf8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
