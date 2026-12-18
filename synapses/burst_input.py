"""Two independent follow-ups to the timing and odor screens."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .anatomy import CACHE, FILES, digest, save
from .descending import pairs
from .fast_timing import OUT as FAST
from .olfactory import evaluate, rest_trials, sources, summarize, study
from .pulse import checkpoint, config, record

OUT = Path("results/burst-input-001")
WINDOWS = (10, 20, 30, 50, 100)


def census():
    for path, sha in FILES.items():
        assert digest(CACHE/path) == sha
    targets = json.loads((FAST/"direct/config.json").read_text())["targets"]
    (dn,) = [k for k, v in targets.items() if v["name"] == "DNp42" and v["side"] == "left"]
    weights = targets[dn]["weights"]
    edges, _ = pairs(CACHE/"connections_princeton_no_threshold.csv.gz", [], [dn])
    counts = {a: n for (a, b), n in edges.items()}
    assert sum(counts.values()) == 5982
    assert {a: counts[a] for a in weights} == weights
    with (CACHE/"neurons.tsv").open(encoding="utf8") as f:
        cells = {r["root_id"]: r for r in csv.DictReader(f, delimiter="\t")
                 if r["root_id"] in counts}
    fields = ("super_class", "cell_class", "cell_sub_class", "cell_type", "nerve")
    rows = [dict(root=a, contacts=n, modeled=a in weights,
                 **{k: cells[a][k] for k in fields})
            for a, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    missing = Counter()
    for row in rows:
        if not row["modeled"]:
            missing[row["super_class"]] += row["contacts"]
    assert sum(missing.values()) == 5952
    return dict(target=dn, remaining=dict(missing), partners=rows)


def release(t, ms):
    return t[1:][np.diff(t) <= ms]


def filtered(groups, ms):
    result = {}
    counts = Counter()
    for key, block in groups.items():
        if key[0] == "PPL103":
            block = {i: release(t, ms) for i, t in block.items()}
            counts[key[1]] += sum(map(len, block.values()))
        result[key] = block
    return result, dict(counts)


def main(verify):
    study(True)
    g, _, sha = sources()
    checkpoint(OUT, dict(config(sha), windows_ms=list(WINDOWS), files=FILES,
                         design=digest(Path("research/BURST_INPUT.md"))), verify)
    path = OUT/"inputs.json"
    inputs = census()
    if not verify:
        save(path, inputs)
    assert inputs == json.loads(path.read_text())
    states, report = {}, {}
    for ms in WINDOWS:
        groups, counts = filtered(g, ms)
        blocks, prior = rest_trials(groups)
        rates = np.array([sum(map(len, b))/40 for b in blocks])
        arrays = evaluate(groups, blocks, prior, [rates.min(), rates.max()])
        report[str(ms)] = dict(summarize(arrays), retained=counts, rates=rates.tolist())
        for key, a in dict(arrays, prior=prior).items():
            states[f"{ms}_{key}"] = a
    record(OUT, states, report, verify)


if __name__ == "__main__":
    main("--verify" in sys.argv)
