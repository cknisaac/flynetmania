"""Cross both test screens with both learned states. No intervention on activity."""
import json
import sys
from pathlib import Path

import numpy as np

from .anatomy import digest, REPORT, save
from .coincidence import peaks, ordered, STARTS
from .pairing import setup
from .specificity import OUT
from .visual_input import MIXES, SPEEDS, load, movie, OUT as MOVIES
from .visual_delay import INITIAL, DT, inputs, ONSETS

IDS = np.searchsorted(ONSETS, STARTS)
RULES = ("instant", "train", *INITIAL)


def cross(states, x, counts):
    """Axes are training cue, replay cue, intervention onset, then replay time."""
    drives = np.stack([(w * counts) @ x.transpose(0, 2, 1) for w in states])
    matching = drives[0, 0] - drives[1, 1]
    interaction = (drives[0, 0] - drives[0, 1]) - (drives[1, 0] - drives[1, 1])
    direct = ((states[0] - states[1]) * counts) @ (x[0] - x[1]).T
    np.testing.assert_allclose(interaction, direct, rtol=1e-10, atol=1e-12)
    return drives, matching, direct


def describe(effect, visible):
    t = peaks(effect)
    probe = t[IDS]
    ordered_times = bool(ordered(probe[None])[0])
    in_view = bool(np.isin(probe, (visible + 1) * 5).all())
    scale = abs(effect).max()
    return t, dict(ms=probe.tolist(), ordered=ordered_times, visible=in_view,
                   pre_fraction=float(abs(effect[:, :visible[0]]).max() / scale) if scale else None)


def analyze(data, counts, speed, mix, kind, waves):
    x = data[:, :400]
    if kind == "instant":
        states = data[:, ONSETS] * DT
    elif kind == "train":
        states = (waves @ data) * DT
    else:
        records = []
        for s in (speed, 0):
            with np.load(MOVIES / f"{s}_{mix}_{kind}.npz") as z:
                records.append((INITIAL[kind] - z["states"][:, 0], z["delta"]))
        states = np.stack([w for w, _ in records])
    drives, old, effect = cross(states, x, counts)
    if kind in INITIAL:
        for j in (0, 1):
            np.testing.assert_allclose(drives[j, j], records[j][1], atol=1e-12, rtol=0)
    else:
        with np.load(OUT / "projection" / f"{kind}.npz") as z:
            for a, idx in zip(STARTS, IDS):
                for j, cue in enumerate(("note", "stripe")):
                    key = f"{speed}_{mix}_{a}_{cue}"
                    np.testing.assert_allclose(states[j, idx], z[key + "_loss"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(drives[j, j, idx], z[key + "_drive_loss"], atol=1e-12, rtol=0)
    if kind == "instant":
        expected = DT * ((x[0, ONSETS] - x[1, ONSETS])**2 @ counts)
        np.testing.assert_allclose(effect[np.arange(len(ONSETS)), ONSETS], expected, atol=1e-14)
    visible = np.flatnonzero(movie(speed)[1][:400])
    diag_t, diag = describe(old, visible)
    t, corrected = describe(effect, visible)
    stats = dict(matching=diag, crossed=corrected,
                 initial_input_difference=float(abs(x[0, :visible[0]] - x[1, :visible[0]]).max()))
    # Save the exact factors of all four matrices instead of duplicating the same movies.
    return dict(states=states, matching_ms=diag_t, crossed_ms=t, four_probes=drives[:, :, IDS]), stats


def run(out=OUT / "crossed", verify=False):
    contacts, masks, types = setup()
    j, = np.flatnonzero(types == "MBON05")
    keep = masks[j]
    counts = contacts[j, keep]
    cfg = dict(protocol=digest(Path("research/CROSSED.md")), inputs=digest(MOVIES / "inputs.json"),
               circuit=digest(REPORT / "circuit.npz"), slots=np.flatnonzero(keep).tolist(),
               contacts=counts.tolist(), onsets=ONSETS.tolist(), dt=DT, order=["note", "stripe"],
               keys=None, judgments=None)
    if not verify:
        out.mkdir(exist_ok=False)
        save(out / "study.json", cfg)
    assert cfg == json.loads((out / "study.json").read_text())
    blank = load(MOVIES, 0)
    report = {k: {} for k in RULES}
    waves = inputs()
    for speed in SPEEDS[1:]:
        note = load(MOVIES, speed)
        for mix in MIXES:
            key = f"{speed}_{mix}"
            data = np.stack([a[str(mix)][:, keep] for a in (note, blank)]).astype(float)
            arrays = {}
            for kind in RULES:
                values, report[kind][key] = analyze(data, counts, speed, mix, kind, waves)
                arrays.update({f"{kind}_{k}": v for k, v in values.items()})
            path = out / (key + ".npz")
            if not verify:
                with path.open("xb") as f:
                    np.savez_compressed(f, **arrays)
            with np.load(path) as z:
                assert sorted(z.files) == sorted(arrays)
                for k, v in arrays.items():
                    np.testing.assert_allclose(z[k], v, atol=1e-12, rtol=0)
    if not verify:
        save(out / "summary.json", report)
    saved = json.loads((out / "summary.json").read_text())
    for k, cases in report.items():
        for key, case in cases.items():
            for label in ("matching", "crossed"):
                original = saved[k][key][label]
                for field, value in case[label].items():
                    if field == "pre_fraction" and value is not None:
                        np.testing.assert_allclose(value, original[field], atol=1e-12)
                    else:
                        assert original[field] == value
            assert saved[k][key]["initial_input_difference"] == case["initial_input_difference"]
        for label in ("matching", "crossed"):
            rows = [case[label] for case in cases.values()]
            print(k, label, sum(r["ordered"] for r in rows),
                  sum(r["ordered"] and r["visible"] for r in rows), max(r["pre_fraction"] for r in rows))


if __name__ == "__main__":
    run(verify="--verify" in sys.argv)
