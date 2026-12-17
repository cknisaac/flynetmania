"""Descriptive counts, retaining shared-animal structure and raw directions."""
import json
import numpy as np

from .tonic_study import OUT, CLOCKS


def measure(out=OUT):
    cfg = json.loads((out / "study.json").read_text())
    records = json.loads((out / "summary.json").read_text())
    hz = cfg["rest_rates"]
    endpoints = [int(np.argmin(hz)), int(np.argmax(hz))]
    archives = []
    for key in records:
        with np.load(out / f"{key}.npz") as z:
            archives.append({k: z[k] for k in z.files if k.endswith("_mean")})

    def stack(k):
        return np.stack([a[k] for a in archives])

    def signs(v):
        return dict(positive=int((v > 0).sum()), total=v.size, median=float(np.median(v)))

    rest = stack("rest_mean")
    stats = dict(rest=[dict(trial=signs(rest[..., i, :]), fly=signs(rest.mean(2)[..., i, :]))
                       for i in range(3)])
    for key in CLOCKS:
        tonic = stack(key + "_tonic_mean")
        recorded = stack(key + "_recorded_mean").mean(1)[:, 1:]
        subset = [r[f"{key}_{j}"] for r in records.values() for j in range(2)]
        stages = []
        for i in range(3):
            v = recorded[..., i, :]
            row = dict(recorded=signs(v))
            if i < 2:
                q = tonic[:, endpoints][:, :, :, i, :]
                assert q.shape == v.shape and (v > 0).all()
                row.update(tonic=signs(tonic[..., i, :]),
                           ratio_min_median_max=np.percentile(q / v, [0, 50, 100]).tolist(),
                           recorded_minus_tonic=signs(v - q))
            else:
                row["max_abs_tonic"] = float(abs(tonic[..., i, :]).max())
            stages.append(row)
        stats[key] = dict(stages=stages, correct_sign=sum(all(r["signs"]) for r in subset),
                          ordered=sum(all(r["ordered"]) for r in subset),
                          robust=sum(r["robust"] for r in subset),
                          individuals=sum(sum(r["individual"]) for r in subset),
                          omissions=sum(all(r["omissions"]) and r["robust"] for r in subset))
    return stats


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
