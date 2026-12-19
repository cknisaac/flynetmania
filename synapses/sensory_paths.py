"""Audit population coverage and downstream activity without modifying the archived run."""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def audit(csr, metrics, world, counts):
    index = {str(root): i for i, root in enumerate(csr["root_ids"])}
    types = csr["cell_type"].astype(str)
    n = len(index)
    mat = csr_matrix((csr["data"], csr["indices"], csr["indptr"]), shape=(n, n))
    groups = {"JO_AB": metrics["monitor_roots"]["JO_AB"]}
    groups.update({name: block["root_ids"] for name, block in world["groups"].items()})
    groups = {k: np.array([index[r] for r in roots]) for k, roots in groups.items()}
    coverage = {k: int(np.count_nonzero(mat[:, ids].getnnz(axis=0))) for k, ids in groups.items()}

    def downstream(inputs):
        return np.flatnonzero(mat[:, inputs].getnnz(axis=1))

    odors = np.concatenate([ids for k, ids in groups.items() if k.startswith("odor_")])
    pn = downstream(odors)
    pn = pn[np.char.endswith(types[pn], "PN")]
    kc = downstream(pn)
    kc = kc[np.char.startswith(types[kc], "KC") & (types[kc] != "KCg-d")]
    apl = np.array([index[r] for r in metrics["monitor_roots"]["APL"]])
    kc = kc[mat[apl][:, kc].getnnz(axis=0) > 0]
    groups.update(odor_PN=pn, non_KCgd_to_APL=kc, APL=apl,
                  sweet_posts=downstream(groups["sweet"]), bitter_posts=downstream(groups["bitter"]))
    rates = {}
    for name, ids in groups.items():
        assert len(ids)
        means = np.array([x[ids].mean(axis=0) for x in counts]) * (1000 / metrics["duration_ms"])
        rates[name] = dict(n=len(ids), audio_hz=round(float(means[:, 1].mean()), 4),
                           world_hz=round(float(means[:, 3].mean()), 4),
                           delta_hz_by_seed=np.round(means[:, 3] - means[:, 1], 4).tolist())
    return dict(outgoing_cells=coverage, activity=rates)


if __name__ == "__main__":
    root = Path("results/sensory-ladder-001")
    metrics = json.loads((root / "metrics_7201.json").read_text())
    world = json.loads((root / "world_7201.json").read_text())
    with np.load("runs/whole-brain-139k-001/flywire_v783_csr.npz", allow_pickle=True) as data:
        counts = []
        for seed in (7201, 7202, 7203):
            with np.load(f"runs/sensory-ladder-001/{seed}.npz") as f:
                assert np.array_equal(data["root_ids"], f["roots"])
                counts.append(f["counts"])
        print(json.dumps(audit(data, metrics, world, counts), indent=2))
