"""Audit the aggregate modulation evidence, preserving both recording gaps."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .anatomy import digest, save

OUT = Path("results/specificity-001")
BOOK = Path(".cache/switch.xlsx")
PHASES = ((2, 101), (103, 241), (243, 442))


def sheet(book, number):
    tree = ET.fromstring(book.read(f"xl/worksheets/sheet{number}.xml"))
    return {c.get("r"): float(c.findtext("{*}v")) for c in tree.iterfind(".//{*}c")
            if c.get("t", "n") == "n" and c.findtext("{*}v") is not None}


def compare(values):
    # The paper uses independent groups. Do not pair columns across conditions.
    a, b = np.asarray(values, float).reshape(2, 5)
    observed = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    null = []
    for selection in combinations(range(10), 5):
        first = pooled[list(selection)]
        null.append((pooled.sum() - 2 * first.sum()) / 5)
    extreme = np.abs(null) >= abs(observed) - 1e-12
    omitted = [b.mean() - np.delete(a, i).mean() for i in range(5)]
    omitted += [np.delete(b, i).mean() - a.mean() for i in range(5)]
    return dict(means=[a.mean(), b.mean()], difference=observed,
                extreme=int(extreme.sum()), allocations=len(null), p=float(extreme.mean()),
                leave_one_out=omitted)


def analyze(table):
    def rows(indices, cols):
        return np.array([[table[f"{c}{i}"] for c in cols] for i in indices])
    phases = [rows(range(i, j + 1), "BCDEFGHIJK") for i, j in PHASES]
    raw = np.stack([phase.mean(axis=0) for phase in phases])
    published = rows([445, 446, 447], "CDEFGHIJKL")
    ratios = rows([451], "CDEFGHIJKL")[0]
    delta = abs(published[2] / published[1] - ratios)
    np.testing.assert_allclose(delta, 0, atol=1e-5)
    result = dict(ratio_max_error=delta.max(), published_ratio=compare(ratios),
                  recomputed_ratio=compare(published[2] / published[1]),
                  full_block_ratio=compare(raw[2] / raw[1]),
                  max_phase_discrepancy=abs(raw - published).max(axis=1).tolist())
    for key, data in (("panel_B", published), ("full_block", raw)):
        base, da, both = data
        result[key] = dict(da_above_base=compare(da - base),
                           both_above_base=compare(both - base),
                           change_from_da=compare(both - da))
    return result


def calcium(book):
    groups = ("control", "voltage_insensitive", "overexpression")
    result = {}
    for sheet_id, start, odors in ((3, 505, ("OCT", "MCH")), (11, 506, ("GA", "IAA"))):
        data = sheet(book, sheet_id)
        for index, odor in enumerate(odors):
            result[odor] = {}
            for metric, cols in (("on", ("CDE", "GHI")), ("off", ("MNO", "QRS")),
                                 ("area", ("WXY", ("AA", "AB", "AC")))):
                summary = {}
                for group, col in zip(groups, cols[index]):
                    values = [data[col + str(i)] for i in range(start, start + 11)
                              if col + str(i) in data]
                    summary[group] = dict(n=len(values), mean=float(np.mean(values)))
                result[odor][metric] = summary
    return result


def run(out=OUT, verify=False):
    if hashlib.md5(BOOK.read_bytes()).hexdigest() != "38bc0b1d994a702c08f6a2966d835f6c":
        raise ValueError("Unexpected Zenodo 18045004 workbook")
    config = dict(workbook=digest(BOOK), protocol=digest(Path("research/SPECIFICITY.md")),
                  sheet=5, blocks=[list(pair) for pair in PHASES], hz=30,
                  gaps=[102, 242], groups=["no odor", "IAA"], keys=None, judgments=None)
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "study.json", config)
    assert config == json.loads((out / "study.json").read_text())
    with ZipFile(BOOK) as book:
        table = sheet(book, 5)
        result = dict(camp=analyze(table), calcium=calcium(book))
    if not verify:
        save(out / "observations.json", result)
    assert result == json.loads((out / "observations.json").read_text())
    print("Published ratios", result["camp"]["published_ratio"])


if __name__ == "__main__":
    run(verify="--verify" in sys.argv)
