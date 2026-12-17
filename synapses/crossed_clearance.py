"""Re-evaluate archived MBON12 reinforcement with both training and replay cues."""
import json
import sys
import numpy as np
from pathlib import Path

from .anatomy import digest, save
from .clearance_study import (OUT as SOURCE, sources, config, anatomy, load, VIS, drives,
                              evaluate, MIXES, SPEEDS, CLOCKS)
from .visual_input import movie
from .specificity import OUT


def compare(saved, actual):
    assert saved.keys() == actual.keys()
    for key, row in actual.items():
        assert saved[key].keys() == row.keys()
        for field, val in row.items():
            np.testing.assert_allclose(saved[key][field], val, rtol=1e-9, atol=1e-10)


def replay(out=OUT / "recorded", verify=False):
    _, rates, expected = sources()
    slots, counts = anatomy()
    cfg = config(slots, counts, rates, expected)
    original = json.loads((SOURCE / "study.json").read_text())
    assert all(original[k] == v for k, v in cfg.items())
    paths = sorted(SOURCE.glob("*.npz"))
    assert len(paths) == len(SPEEDS) * len(MIXES) * len(CLOCKS)
    meta = dict(archives={p.name: digest(p) for p in paths}, config=digest(SOURCE / "study.json"),
                protocol=digest(Path("research/CROSSED_CLEARANCE.md")), keys=None, judgments=None)
    if not verify:
        out.mkdir(exist_ok=False)
        save(out / "study.json", meta)
    assert meta == json.loads((out / "study.json").read_text())
    original_rows = {}
    crossed = {}
    base = {}
    for speed in SPEEDS:
        visual = load(VIS, speed)
        visible = 5 * (np.flatnonzero(movie(speed)[1][:400]) + 1)
        for mix in MIXES:
            x = visual[str(mix)][:400, slots].astype(float)
            for key in CLOCKS:
                with np.load(SOURCE / f"{speed}_{mix}_{key}.npz") as z:
                    w = z["changes"]
                    raw = drives(w, x, counts)
                    np.testing.assert_allclose(raw.mean(0), z["raw_mean"], rtol=1e-9, atol=1e-10)
                if speed == 0:
                    base[mix, key] = w, x, raw
                    continue
                other, y, control = base[mix, key]
                interaction = drives(w - other, x - y, counts)
                four = (raw - drives(w, y, counts)) - (drives(other, x, counts) - control)
                np.testing.assert_allclose(interaction, four, atol=1e-10, rtol=1e-9)
                sign = 1 if key.startswith("sucrose") else -1
                for p, checkpoint in enumerate(cfg["checkpoints"]):
                    for cell in range(2):
                        name = f"{key}_{checkpoint}_{speed}_{mix}_{cell}"
                        original_rows[name] = evaluate(sign * (raw - control)[:, :, :, p, cell])
                        row = evaluate(sign * interaction[:, :, :, p, cell])
                        row["visible"] = bool(np.isin(row["times_ms"], visible).all())
                        crossed[name] = row
    compare(json.loads((SOURCE / "summary.json").read_text()), original_rows)
    path = out / "summary.json"
    if not verify:
        save(path, crossed)
    compare(json.loads(path.read_text()), crossed)
    for clock in CLOCKS:
        for checkpoint in cfg["checkpoints"]:
            subset = [r for k, r in crossed.items() if k.startswith(f"{clock}_{checkpoint}_")]
            assert len(subset) == 18
            print(clock, checkpoint,
                  "sign", sum(all(r["signs"]) for r in subset),
                  "ordered", sum(all(r["ordered"]) for r in subset),
                  "robust", sum(r["robust"] for r in subset),
                  "visible passes", sum(r["robust"] and r["visible"] for r in subset),
                  "omission stable", sum(r["robust"] and all(r["omissions"]) for r in subset),
                  "individual", sum(sum(r["individual"]) for r in subset),
                  "empty", sum(r["empty_passes"] for r in subset))


if __name__ == "__main__":
    replay(verify="--verify" in sys.argv)
