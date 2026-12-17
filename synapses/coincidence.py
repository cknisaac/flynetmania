"""Local coincidence sensitivity for the archived MBON05 visual assay."""
from pathlib import Path
import sys
import json

import numpy as np

from .anatomy import digest, REPORT, save
from .pairing import setup
from .specificity import OUT
from .visual_delay import DT, inputs, ONSETS
from .visual_input import load, MIXES, SPEEDS, OUT as MOVIES

STARTS = (180, 200, 220)
EPS = 1e-12


def exposures(train):
    if train:
        return [np.flatnonzero(w) for w in inputs()[np.isin(ONSETS, STARTS)]]
    return [np.array([start]) for start in STARTS]


def losses(samples, cuts):
    """At each cutoff sum x dt where x > cutoff. Equal activities switch together."""
    bins = np.zeros((len(cuts) + 1, samples.shape[1]))
    np.add.at(bins, (np.searchsorted(cuts, samples), np.arange(samples.shape[1])), samples)
    # Reverse sum avoids leaving a floating residual at the all-disabled endpoint.
    return bins[:0:-1].cumsum(axis=0)[::-1] * DT


def peaks(effect):
    high = effect.max(axis=1)
    unique = ((high[:, None] - effect) <= EPS).sum(axis=1) == 1
    return np.where(unique & (high > EPS), 5 * (effect.argmax(axis=1) + 1), -1)


def response(note, stripe, counts, rows):
    cuts = np.unique(np.r_[0., note[rows].ravel(), stripe[rows].ravel()])
    raw = {}
    effect = np.zeros((len(cuts), 400))
    for label, x, sign in (("note", note, 1), ("stripe", stripe, -1)):
        loss = losses(x[rows], cuts)
        drive = (loss * counts) @ x[:400].T
        raw[label + "_loss"] = loss[0].copy()
        raw[label + "_drive_loss"] = drive[0].copy()
        effect += sign * drive
    return cuts, peaks(effect), raw


def combine(records):
    # A union cutoff acts as the greatest local cutoff no larger than itself.
    grid = np.unique(np.concatenate([c for c, _ in records]))
    times = np.stack([t[np.searchsorted(c, grid, side="right") - 1] for c, t in records], axis=1)
    return grid, times


def ordered(times):
    return (times[:, 0] > 0) & (np.diff(times, axis=1) > 0).all(axis=1)


def scan(data, counts, train):
    rows = exposures(train)
    archive = dict(initial_loss=np.zeros_like(counts, dtype=float), rows=np.stack(rows))
    checks = []
    report = {}
    for speed in SPEEDS[1:]:
        for mix in MIXES:
            key = f"{speed}_{mix}"
            trials = []
            for start, indices in zip(STARTS, rows):
                cuts, times, raw = response(data[speed, mix], data[0, mix], counts, indices)
                trials.append((cuts, times))
                for label, values in raw.items():
                    archive[f"{key}_{start}_{label}"] = values
            grid, times = combine(trials)
            passes = ordered(times)
            checks.append((grid, passes))
            archive[key + "_cuts"] = grid
            archive[key + "_times_ms"] = times.astype(np.int16)
            report[key] = dict(ungated_ms=times[0].tolist(), partitions=len(grid),
                               passing=int(passes.sum()))
    grid, passed = combine(checks)
    archive.update(grid=grid, passed=passed)
    return archive, dict(streams=report, partitions=len(grid), passing=int(passed.all(axis=1).sum()),
                         ungated=int(passed[0].sum()), most_simultaneous=int(passed.sum(axis=1).max()))


def run(out=OUT / "projection", verify=False):
    contacts, masks, types = setup()
    j, = np.flatnonzero(types == "MBON05")
    keep = masks[j]
    counts = contacts[j, keep]
    config = dict(inputs=digest(MOVIES / "inputs.json"), circuit=digest(REPORT / "circuit.npz"),
                  protocol=digest(Path("research/SPECIFICITY.md")), slots=np.flatnonzero(keep).tolist(),
                  counts=counts.tolist(), dt=DT, starts=list(STARTS), tolerance=EPS, keys=None,
                  judgments=None, response="input loss per unit learning rate")
    if not verify:
        out.mkdir(exist_ok=False)
        save(out / "study.json", config)
    assert config == json.loads((out / "study.json").read_text())
    data = {}
    for speed in SPEEDS:
        streams = load(MOVIES, speed)
        for mix in MIXES:
            data[speed, mix] = streams[str(mix)][:400, keep].astype(float)
    report = {}
    for label in ("instant", "train"):
        archive, report[label] = scan(data, counts, label == "train")
        print(label, {k: v for k, v in report[label].items() if k != "streams"}, flush=True)
        path = out / f"{label}.npz"
        if not verify:
            with path.open("xb") as f:
                np.savez_compressed(f, **archive)
        with np.load(path) as saved:
            assert set(saved.files) == set(archive)
            for key, v in archive.items():
                if "drive_loss" in key:
                    np.testing.assert_allclose(saved[key], v, atol=EPS, rtol=0)
                else:
                    np.testing.assert_array_equal(saved[key], v)
    if not verify:
        save(out / "summary.json", report)
    assert report == json.loads((out / "summary.json").read_text())


if __name__ == "__main__":
    run(verify="--verify" in sys.argv)
