"""Record partial projection input, without simulating descending spiking."""
import json
import sys

import numpy as np

from .fast_timing import OUT, VIS, SPEEDS, load, save, digest
from .visual_input import movie

DEST = OUT / "direct"


def measure(active, blank, weights):
    diff = (active - blank) @ weights
    peak = np.abs(diff).max()
    hits = np.flatnonzero(np.abs(diff) == peak)
    if peak == 0 or len(hits) != 1:
        return dict(error_ms=None, amplitude=float(peak))
    i = int(hits[0])
    return dict(error_ms=5*(i+1)-1000, amplitude=float(peak), signed=float(diff[i]))


def targets():
    result = {}
    data = json.loads((OUT/"convergence.json").read_text())
    for d, r in data["dns"].items():
        weights = {k:e["contacts"] for k,e in r["edges"].items()
                   if e["matched"] and e["contacts"] >= 5}
        if weights:
            result[d] = dict(name=r["name"], side=r["side"], weights=weights)
    return result


def capture():
    from behavior.stream import Optics, PROJECTION_SHA, SHA256
    eye = Optics()
    ids = list(eye.saved["vpn_ids"])
    roots = sorted({k for r in targets().values() for k in r["weights"]})
    cols = [ids.index(k) for k in roots]
    DEST.mkdir(exist_ok=False)
    save(DEST/"config.json", dict(roots=roots, targets=targets(), projection=PROJECTION_SHA,
         checkpoint=SHA256, inputs=digest(VIS/"inputs.json"), frames=400, dt_ms=5))
    arrays, errors = {}, {}
    for speed in SPEEDS:
        bank, index = movie(speed)
        for mix, x in load(VIS, speed).items():
            name = f"{speed}_{mix}"
            data = eye.stream(bank, index[:400], int(mix), capture_vpn=True)
            errors[name] = float(np.abs(data["combined"] - x[:400]).max())
            assert errors[name] < .001, errors
            arrays[name] = data["vpn"][:,cols]
    np.savez_compressed(DEST/"projected.npz", **arrays)
    save(DEST/"reproduction.json", dict(errors=errors, data=digest(DEST/"projected.npz")))


def replay():
    cfg = json.loads((DEST/"config.json").read_text())
    check = json.loads((DEST/"reproduction.json").read_text())
    assert check["data"] == digest(DEST/"projected.npz")
    assert max(check["errors"].values()) < .001 and cfg["targets"] == targets()
    out = {}
    with np.load(DEST/"projected.npz") as f:
        for d, r in targets().items():
            w = np.array([r["weights"].get(k, 0) for k in cfg["roots"]])
            rows = {}
            for key in f.files:
                speed, mix = key.split("_")
                if speed != "0":
                    rows[key] = measure(f[key], f["0_"+mix], w / w.sum())
            assert len(rows) == 9
            out[d] = rows
            print(r["name"], [v["error_ms"] for v in rows.values()])
    return out


if __name__ == "__main__":
    path = DEST/"peaks.json"
    if "--verify" in sys.argv:
        assert replay() == json.loads(path.read_text())
    else:
        capture()
        save(path, replay())
