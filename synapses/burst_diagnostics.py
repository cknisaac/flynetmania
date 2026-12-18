"""Retrospective PPL103 count and washout diagnostics."""
import sys
from pathlib import Path

import numpy as np

from .anatomy import digest
from .burst_input import OUT as ISI, filtered
from .olfactory import OUT as RAW, sources, rest_trials
from .pulse import checkpoint, record
from .tonic import final_drive, TAU, LAMBDA

OUT = Path("results/burst-diagnostics-001")
DEN = LAMBDA + 1/TAU
DECAY = np.exp(-5/TAU)


def windows(t, start, width):
    bins = np.arange(start, start+5001)
    cumulative = np.searchsorted(t, bins)
    return cumulative[width:] - cumulative[:-width]


def compare(rest, shock):
    r = np.bincount(rest.ravel()).astype(float)
    r /= r.sum()
    rank = np.r_[r.cumsum()-r/2, 1.]
    return dict(auc=float(rank[np.minimum(shock, len(r))].mean()),
                rest_max=int(rest.max()), shock_max=int(shock.max()),
                above=float((shock > rest.max()).mean()),
                rest_mean=float(rest.mean()), shock_mean=float(shock.mean()))


def counts(g, arrays):
    rest = [t for b in rest_trials(g)[0] for t in b]
    shock = [g["PPL103", "shock", i][1] for i in range(1, 13)]
    result = {}
    for width in range(100, 1001, 100):
        r = np.stack([windows(t, 0, width) for t in rest])
        s = np.stack([windows(t, 4000, width) for t in shock])
        for name, values in (("rest", r), ("shock", s)):
            key = f"{name}_{width}"
            arrays[key] = np.stack([np.bincount(x, minlength=values.max()+1) for x in values])
            arrays[key+"_first"] = values[:, 0]
        result[str(width)] = dict(all=compare(r, s), first=compare(r[:, 0], s[:, 0]),
                                  peak=compare(r.max(1), s.max(1)))
    return result


def split(start, tail, events, p):
    # Replace the first five seconds and then the asymptotic rate independently.
    discounted = sum(np.exp(-events*.001/TAU)) if events is not None else tail*TAU*(1-DECAY)
    return p*(start*TAU*(1-DECAY)-discounted)/DEN, p*TAU*DECAY*(start-tail)/DEN


def diagnose(g, z, prefix, arrays):
    blocks, prior = rest_trials(g)
    trials = [t for b in blocks for t in b]
    rates = prior.mean(1)
    ends = [rates.min(), rates.max()]
    futures = [(r, None) for r in ends] + list(zip(prior.ravel(), trials, strict=True))
    rest = z[prefix+"rest"]
    groups = {}
    rows = []
    # Column 6 is matched, 7/8 constant, 9..168 recorded.
    for i, starts in enumerate(rest):
        for j, start in enumerate([prior.flat[i], *ends]):
            matched = starts[j, 6]
            for k, (tail, t) in enumerate([(start, None), *futures][:3 if j else None]):
                kind = ("endpoints" if j else "matched" if not k else "constant" if k < 3
                        else "same" if i//8 == (k-3)//8 else "cross")
                first, later = split(start, tail, t, starts[j, 4])
                value = starts[j, 6+k]
                if j and not k:
                    continue
                groups.setdefault(kind, []).append(value)
                rows.append([i, j, k, start, tail, matched, first, later, value])
    rows = np.array(rows)
    assert len(rows) == 26720
    np.testing.assert_allclose(rows[:, 5:8].sum(1), rows[:, 8], atol=1e-9)
    arrays[prefix+"drift"] = rows
    stats = {k: [len(v), float(np.median(np.abs(v))), float(np.max(np.abs(v)))]
             for k, v in groups.items()}
    worst = rows[np.abs(rows[:, 8]).argmax()]
    shock = z[prefix+"shock4"]
    failures = []
    shock_rows = []
    for j, start in enumerate(ends):
        c = []
        for i in range(1, 13):
            t = g["PPL103", "shock", i][1]
            c.append(final_drive(t[t < 9000], 9000, start))
        offset = shock[:, j, 0].mean() - (1-DECAY)*(np.mean(c)+start*TAU)/DEN
        matched = shock[:, j, 6].mean()
        p = shock[:, j, 4].mean()
        for k, (tail, t) in enumerate([(start, None), *futures]):
            first, later = split(start, tail, t, p)
            value = shock[:, j, 6+k].mean()
            shock_rows.append([j, k, start, tail, offset, matched-offset, first, later, value])
            if value >= 0:
                failures.append([j, k, value])
    a = np.array(shock_rows)
    np.testing.assert_allclose(a[:, 4:8].sum(1), a[:, 8], atol=1e-9)
    arrays[prefix+"shock"] = a
    return dict(groups=stats, worst=worst.tolist(), failures=failures,
                matched=a[::163, 8].tolist(), offset=a[::163, 4].tolist())


def main(verify):
    g, _, sha = sources()
    checkpoint(OUT, dict(events=sha, design=digest(Path("research/BURST_DIAGNOSTICS.md")),
                         raw=digest(RAW/"states.npz"), isi=digest(ISI/"states.npz")), verify)
    arrays = {}
    result = dict(counts=counts(g, arrays))
    for prefix, path, groups in [("", RAW, g), ("20_", ISI, filtered(g, 20)[0])]:
        with np.load(path/"states.npz") as z:
            result[prefix+"audit"] = diagnose(groups, z, prefix, arrays)
    record(OUT, arrays, result, verify)


if __name__ == "__main__":
    main("--verify" in sys.argv)
