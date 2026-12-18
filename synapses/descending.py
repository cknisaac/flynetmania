"""Directed paths to the first descending cell from the audited MBONs."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from .anatomy import CACHE, FILES, REPORT, digest, save

OUT = Path("results/descending-001")
SCHEMA = b"pre_root_id,post_root_id,neuropil,syn_count,nt_type"
PANEL = {"DNp01", "DNa01", "DNa02", "DNg13", "DNp09", "MDN", "DNg11", "DNp07", "DNp10"}


def selected(name):
    return name in PANEL or name.startswith("DNg12_")


def pairs(path, sources, targets, denominators=False):
    """Keep only relevant edges. Count every incoming contact for the denominator."""
    pre_ids = {s.encode() for s in sources}
    post_ids = {t.encode() for t in targets}
    incoming = Counter()
    edges = Counter()
    with gzip.open(path, "rb") as f:
        if next(f).strip() != SCHEMA:
            raise ValueError("Unexpected FlyWire columns")
        for line in f:
            a, b, _, n, _ = line.split(b",")
            if denominators:
                incoming[b] += int(n)
            if a in pre_ids or b in post_ids:
                edges[a, b] += int(n)
    return ({(a.decode(), b.decode()): n for (a, b), n in edges.items()},
            {k.decode(): v for k, v in incoming.items()})


def routes(sources, central, descending, edges):
    """Direct and one-relay paths at any strength, two relays at >=5 per pair."""
    middle = central - set(sources)
    first = defaultdict(list)
    last = defaultdict(list)
    between = defaultdict(list)
    for (a, b), n in edges.items():
        if a in sources and b in descending:
            yield (a, b), (n,)
        if a in sources and b in middle:
            first[a].append((b, n))
        if a in middle and b in descending:
            last[a].append((b, n))
        if a in middle and b in middle and a != b and n >= 5:
            between[a].append((b, n))
    for a in sources:
        for b, n in first[a]:
            for d, m in last[b]:
                yield (a, b, d), (n, m)
            if n >= 5:
                for c, k in between[b]:
                    for d, m in last[c]:
                        if m >= 5:
                            yield (a, b, c, d), (n, k, m)


def rank(ids, counts, incoming):
    fraction = math.prod(n / incoming[node] for node, n in zip(ids[1:], counts, strict=True))
    return (-min(counts), -fraction, ids)


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def extract(out):
    for filename, sha in FILES.items():
        if digest(CACHE / filename) != sha:
            raise ValueError(filename)
    info = json.loads((REPORT / "anatomy.json").read_text())
    circuit = REPORT / "circuit.npz"
    assert digest(circuit) == info["hashes"]["circuit.npz"]
    with np.load(circuit) as data:
        sources = data["mbon_ids"].tolist()
        cre_counts = data["mbon_to_cre"].tolist()
    cre = info["recipient"]
    labels = {}
    classes = defaultdict(set)
    with (CACHE / "neurons.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            i = r["root_id"]
            if r["super_class"] in ("central", "descending"):
                assert i not in labels
                classes[r["super_class"]].add(i)
                labels[i] = tuple(r[k] for k in ("cell_type", "side", "top_nt", "known_nt"))
    central, dns = classes["central"], classes["descending"]
    assert [labels[i][0] for i in sources] == ["MBON12", "MBON12", "MBON05"]
    out.mkdir(exist_ok=False)
    filtered = CACHE / "connections_princeton.csv.gz"
    direct, _ = pairs(filtered, sources, [])
    starts = set(sources) | {b for a,b in direct if b in central}
    print("First layer", len(starts), flush=True)
    clean, _ = pairs(filtered, starts, dns)
    raw, incoming = pairs(CACHE / "connections_princeton_no_threshold.csv.gz", starts, dns, True)
    if clean != {edge: n for edge, n in raw.items() if n >= 5}:
        raise ValueError("Published pair filter disagrees with raw inputs")
    assert [raw[i, cre] for i in sources] == cre_counts
    paths = defaultdict(list)
    for ids, counts in routes(sources, central, dns, raw):
        paths[ids[0], ids[-1], len(counts)].append((rank(ids, counts, incoming), counts))
    rows, details, panel = [], [], []
    used = set(sources) | dns
    for d in sorted(dns):
        for a in sources:
            for hops in (1, 2, 3):
                candidates = sorted(paths[a, d, hops])
                n5 = sum(-r[0] >= 5 for r, c in candidates)
                n10 = sum(-r[0] >= 10 for r, c in candidates)
                row = [a, d, labels[d][0], labels[d][1], hops,
                       len(candidates) if hops < 3 else "", n5, n10]
                if candidates:
                    (neg, frac, ids), counts = candidates[0]
                    row.extend([-neg, " ".join(ids[1:-1]), " ".join(map(str, counts)),
                                counts[-1] / incoming[d], -frac])
                    for (neg, frac, ids), counts in candidates:
                        used.update(ids)
                        details.append([a, d, " ".join(ids[1:-1]), " ".join(map(str,counts))])
                else:
                    row.extend([0, "", "", "", ""])
                rows.append(row)
                if selected(labels[d][0]) and candidates:
                    panel.append(row)
    header = ["source","dn","type","side","hops","raw_paths","paths_ge5","paths_ge10",
              "best_min","relays","counts","final_input_fraction","fraction_product"]
    write_csv(out/"screen.csv", header, rows)
    write_csv(out/"candidates.csv", header, panel)
    write_csv(out/"nodes.csv", ["root","type","side","predicted","curated","incoming"],
              ([i,*labels[i],incoming.get(i, 0)] for i in sorted(used)))
    with (out/"paths.csv.gz").open("xb") as dest:
        with gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as stream:
            stream.write(b"source,dn,relays,counts\n")
            for row in details:
                stream.write((",".join(row)+"\n").encode())
    save(out/"audit.json", dict(sources=sources, cre=cre, files=FILES, circuit=digest(circuit),
                                descending=len(dns), central=len(central), checked_pairs=len(raw),
                                published_pairs=len(clean), paths=len(details)))
    print(len(dns), "DNs", len(details), "paths", flush=True)


def verify():
    with tempfile.TemporaryDirectory(dir=".cache") as tmp:
        test = Path(tmp) / "replay"
        extract(test)
        for name in ("audit.json","nodes.csv","screen.csv","candidates.csv","paths.csv.gz"):
            if name.endswith(".gz"):
                with gzip.open(test/name) as a, gzip.open(OUT/name) as b:
                    assert a.read() == b.read()
            else:
                assert (test/name).read_text(encoding="utf-8") == (OUT/name).read_text(encoding="utf-8")


if __name__ == "__main__":
    verify() if "--verify" in sys.argv else extract(OUT)
