"""Exploratory spatial projection of recorded activity. No game or policy."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

from research.check_visual_inputs import BASE, REVISION
from .probes import TASKS, cases, predict

TABLES = {
    "Figure5_VPN_LVIN_KC_connectivity": "ec17774621547058e192fe6086c74a4b30ca2b8e0f553312aecf1b846e0738b2",
    "SourceData_Figure4C_4D": "1f9234430f849d2967ea150f5e14c5792cb775f8a64f89881a82aa425ee307fe",
    "SourceData_Figure3A": "fcfaa1f36003236394222467e223df3950c6c3028b6cc8da7f25260f7df764d1",
}


def table(name):
    path = Path(".cache/visual-study") / (name+".csv")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(f"{BASE}{REVISION}/Results/{name}.csv", timeout=45) as data:
            path.write_bytes(data.read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TABLES[name]:
        raise ValueError(name)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def normalize(weights):
    sums = weights.sum(axis=0)
    return weights / np.where(sums > 0, sums, 1)


def anatomy():
    links, meta, relays = map(table, TABLES)
    groups = {}
    for r in meta:
        group = groups.setdefault(r["Flywire ID_updated"], [])
        if r not in group:
            group.append(r)
    fields = {}
    for ident, rows in groups.items():
        if len(rows) != 1 or rows[0]["vPN or LVIN"] != "vPN":
            continue
        try:
            xyz = tuple(float(rows[0][k]) for k in ("centroid_x","centroid_y","RF_size"))
        except ValueError:
            continue
        if np.isfinite(xyz).all() and xyz[2] > 0:
            fields[ident] = xyz
    vpn = list(fields)
    sources = [r["source"] for r in links]
    targets = list(links[0])[1:]
    direct = np.equal.outer(vpn, sources).astype(float)
    indirect = np.zeros_like(direct)
    for row in relays:
        if row["source"] in fields:
            indirect[vpn.index(row["source"])] = [float(row.get(k, 0)) for k in sources]
    indirect = normalize(np.sqrt(indirect))
    assert not (direct * indirect).any()
    final = np.array([[float(r[k]) for k in targets] for r in links])
    return vpn, sources, targets, np.array(list(fields.values())), direct, indirect, final


def centers():
    return np.array([(int(13*(u+v/2))+208, 13*v+208) for u in range(-15, 16)
                     for v in range(max(-15, -15-u), min(15, 15-u)+1)])


def projection(fields, yx):
    xy = np.stack([(1-fields[:, 1])*208, (2+fields[:, 0])*208], axis=1)
    radius = 13 * np.sqrt(fields[:, 2]/np.pi)
    distance = np.linalg.norm(yx[:, None]-xy[None], axis=2)
    pooling = normalize(np.maximum(0, 1-distance/radius))
    visible = pooling.sum(0) > 0
    # Each receptor alone is a synthetic spot. Check peak location independently.
    offsets = np.linalg.norm(yx[pooling.argmax(0)]-xy, axis=1)
    assert np.all(offsets[visible] <= np.maximum(radius[visible], 13))
    return pooling, offsets


def controls(w, seed):
    """Rewire final edges only. Preserve nonzero contact values per target."""
    rng = np.random.default_rng(seed)
    y = w.copy()
    edges = np.argwhere(w > 0)
    for _ in range(20*len(edges)):
        i, j = rng.integers(len(edges), size=2)
        a, b = edges[i]
        c, d = edges[j]
        if y[a, d] or y[c, b]:
            continue
        y[c, b], y[a, d] = y[a, b], y[c, d]
        y[a, b] = y[c, d] = 0
        edges[i, 0], edges[j, 0] = c, a
    z = np.zeros_like(w)
    valid = np.flatnonzero(w.sum(1))
    for j, col in enumerate(w.T):
        weights = col[col > 0]
        z[rng.choice(valid, len(weights), replace=False), j] = weights
    for matrix in (y, z):
        np.testing.assert_array_equal(np.sort(matrix, axis=0), np.sort(w, axis=0))
    np.testing.assert_array_equal((w > 0).sum(1), (y > 0).sum(1))
    return y, z


def evaluate(data):
    scores = {"active": int((data.max(axis=0) > 1e-7).sum())}
    for task, x in zip(TASKS, np.split(data, 3), strict=True):
        pred = predict(x[:200], x[200:], "ridge")
        scores[task] = float(np.mean(pred == np.tile([0,1], 100)))
    return scores


def project_activity(x, saved, seed, wiring="combined"):
    """Apply a saved instantaneous projection to T × 10 × 721 deviations from grey."""
    pooled = x @ saved["pooling"]
    inputs = np.maximum(0, np.einsum("ntv,tv->nv", pooled, saved[f"mix_{seed}"]))
    drive = inputs @ (saved["direct"] + saved["relay"])
    weights = saved["contacts" if wiring == "combined" else f"{wiring}_{seed}"]
    h = drive @ normalize(np.sqrt(weights))
    return np.maximum(h-0.5*h.mean(1, keepdims=True), 0)


def run(folder, out):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert json.loads((folder/"cases.json").read_text()) == list(cases())
    valid = [c["task"] != "grid" for c in cases()]
    last = []
    for name, sha in manifest["models"]["000"]["chunks"].items():
        path = folder/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(name)
        with np.load(path) as f:
            last.append(f["final"])
    x = np.concatenate(last)[valid] - np.load(folder/"000_blank.npy")[-1]
    vpn, src, kc, fields, direct, relay, counts = anatomy()
    yx = centers()
    np.testing.assert_array_equal(yx, np.load("runs/baseline-001/centers.npy"))
    pool, errors = projection(fields, yx)
    active = pool.sum(0) > 0
    available = (direct+relay)[active].sum(0) > 0
    mask = np.where(available[:, None], counts, 0)
    visual = (x.reshape(-1, 721) @ pool).reshape(len(x), 10, len(vpn))
    report = dict(visual_sources=len(vpn), covered=int(active.sum()),
                  input_rows=int(available.sum()), reachable=int((mask.sum(0)>0).sum()),
                  median_peak_error_px=float(np.median(errors[active])), runs={})
    arrays = dict(vpn_ids=vpn, source_ids=src, kc_ids=kc, centroids=fields,
                  pooling=pool, direct=direct, relay=relay, contacts=mask)
    for seed in (818, 819, 820):
        mix = np.random.default_rng(seed).standard_normal((10, len(vpn)))
        mix /= np.linalg.norm(mix, axis=0)
        inputs = np.maximum(0, np.einsum("ntv,tv->nv", visual, mix))
        p, q = inputs @ direct, inputs @ relay
        shuffled, random = controls(mask, seed)
        arrays[f"mix_{seed}"] = mix
        arrays[f"shuffled_{seed}"] = shuffled
        arrays[f"random_{seed}"] = random
        outputs = dict(projection=inputs, pre_kc=p+q)
        for label, drive, wiring in [("direct", p, mask), ("relay", q, mask),
                                     ("combined", p+q, mask), ("shuffled", p+q, shuffled),
                                     ("random", p+q, random)]:
            h = drive @ normalize(np.sqrt(wiring))
            outputs[label] = np.maximum(h-0.5*h.mean(1, keepdims=True), 0)
        report["runs"][seed] = {k: evaluate(v) for k, v in outputs.items()}
        for k, v in outputs.items():
            arrays[f"{k}_response_{seed}"] = v.astype(np.float32)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"states.npz", **arrays)
    with np.load(out/"states.npz") as data:
        for k in arrays:
            np.testing.assert_array_equal(data[k], arrays[k])
    (out/"results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
