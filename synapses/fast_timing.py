"""Passive timing and convergence assay. No action selection or weight changes."""
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

from .anatomy import CACHE, FILES, digest, save
from .descending import OUT as DN, pairs
from .visual_input import OUT as VIS, SPEEDS, load

OUT = Path("results/fast-timing-001")
TAUS = [0, 50, 100, 200, 500, 1000, 5000]
GAPS = [15, 35, 50, 100, 200]
PANEL = ["DNp01", "DNp07", "DNp10", "DNp42", "DNa02", "DNg13"]
MOVIE = VIS / "study.json"
SCREEN = DN / "screen.csv"


def trace(x, tau):
    q = np.exp(-5 / tau) if tau else 0.
    y = np.empty_like(x, dtype=float)
    prev = np.zeros(x.shape[1])
    for i, row in enumerate(x):
        y[i] = prev = q * prev + (1 - q) * row
    recovered = (y - q * np.vstack([np.zeros_like(prev), y[:-1]])) / (1 - q)
    np.testing.assert_allclose(recovered, x, atol=1e-11, rtol=1e-10)
    return y, float(np.hypot(1, q) / (1 - q))


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def probe(x, tau):
    y, gain = trace(x, tau)
    u = unit(y)
    gaps = {}
    for gap in GAPS:
        i = (1000 - gap / 2) // 5
        a, b = u[int(i)-1], u[int(i)-1+gap//5]
        if not a.any() or not b.any():
            raise ValueError("Undefined cosine")
        gaps[str(gap)] = [float(a @ b), float(np.linalg.norm(a-b) / 2)]
    errors = []
    for t in (900, 1000, 1100):
        scores = unit(x) @ u[t//5-1]
        peaks = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))
        errors.append(int(5*(peaks[0]+1)-t) if len(peaks)==1 and scores.max()>0 else None)
    return dict(gaps=gaps, errors_ms=errors, noise_gain=gain)


def signals():
    slots = json.loads(MOVIE.read_text())["slots"]
    assert len(slots) == 40
    out = {}
    for speed in SPEEDS[1:]:
        for mix, data in load(VIS, speed).items():
            x = data[:400, slots].astype(float)
            out[f"{speed}_{mix}"] = {str(t): probe(x, t) for t in TAUS}
    assert len(out) == 9
    return out


def convergence():
    from vision.projection import anatomy
    projected = set(anatomy()[0])
    for path, sha in FILES.items():
        assert digest(CACHE/path) == sha
    with (CACHE/"neurons.tsv").open(encoding="utf8") as f:
        cells = {r["root_id"]: (r["super_class"], r["cell_type"], r["side"])
                 for r in csv.DictReader(f, delimiter="\t")}
    dns = {k for k, (_, name, _) in cells.items() if name in PANEL}
    with SCREEN.open() as f:
        routes = list(csv.DictReader(f))
    assert dns <= {r["dn"] for r in routes}
    raw, totals = pairs(CACHE/"connections_princeton_no_threshold.csv.gz", [], dns, True)
    strong, _ = pairs(CACHE/"connections_princeton.csv.gz", [], dns)
    assert strong == {e: n for e, n in raw.items() if n >= 5}
    result = {}
    for d in sorted(dns):
        mb = {}
        for r in routes:
            if r["dn"] == d and int(r["paths_ge5"]):
                key = r["source"]
                mb[key] = min(mb.get(key, 4), int(r["hops"]))
        edges = {}
        for (a, b), n in raw.items():
            if b != d:
                continue
            group, name, _ = cells[a]
            if group == "visual_projection" or a in projected:
                edges[a] = dict(name=name, contacts=n, visual=group=="visual_projection",
                                lc=bool(re.match(r"^(LPLC|LC)\d", name)), matched=a in projected)
        result[d] = dict(name=cells[d][1], side=cells[d][2], incoming=totals[d],
                         mbon_hops=mb, edges=edges)
    return dict(matched=len(projected & cells.keys()), total=len(projected), dns=result)


def main():
    verify = "--verify" in sys.argv
    if not verify:
        OUT.mkdir(exist_ok=False)
    cfg = dict(taus_ms=TAUS, gaps_ms=GAPS, panel=PANEL, files=FILES,
               screen=digest(SCREEN), movie=digest(MOVIE), inputs=digest(VIS/"inputs.json"))
    for name, fn in [("config", lambda: cfg), ("signals", signals), ("convergence", convergence)]:
        path = OUT/f"{name}.json"
        record = fn()
        if verify:
            assert record == json.loads(path.read_text())
        else:
            save(path, record)
        print(name, "verified" if verify else "saved", flush=True)


if __name__ == "__main__":
    main()
