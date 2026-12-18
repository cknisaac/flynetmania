"""Independent recount of shared single relays and candidate edges by neuropil."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import sys

from .anatomy import CACHE, digest
from .descending import OUT, write_csv


def shared(edges, sources, central, dns):
    choices = [{b for (a, b), v in edges.items() if a == src and v >= 5} for src in sources]
    relays = central.intersection(*choices) - set(sources)
    return {(b, d): tuple(edges[a, b] for a in sources) + (n,)
            for (b, d), n in edges.items() if b in relays and d in dns and n >= 5}


def recount():
    meta = json.loads((OUT / "audit.json").read_text())
    sources = meta["sources"]
    raw = CACHE / "connections_princeton_no_threshold.csv.gz"
    assert digest(raw) == meta["files"][raw.name]
    assert digest(CACHE / "neurons.tsv") == meta["files"]["neurons.tsv"]
    with (CACHE / "neurons.tsv").open(encoding="utf-8") as f:
        nodes = {r["root_id"]: (r["cell_type"], r["side"], r["super_class"])
                 for r in csv.DictReader(f, delimiter="\t")}
    central = {i for i, row in nodes.items() if row[2] == "central"}
    dns = {i for i, row in nodes.items() if row[2] == "descending"}
    relay_types = {"MBON20", "LHCENT11", "VES013", "CB0359", "CB0356", "AOTU063a", "LAL112"}
    end_types = {"DNp42","DNp10","DNp07","DNa02","DNa03","DNg13","DNb05","DNpe021","MDN"}
    relay = {i for i in central if nodes[i][0] in relay_types} | {meta["cre"]}
    ends = {i for i in dns if nodes[i][0] in end_types}
    focus = set(sources) | relay | {i for i in ends if nodes[i][0] in ("DNp42", "DNa03")}
    totals = Counter()
    regions = Counter()
    with gzip.open(raw, "rt", encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == ["pre_root_id","post_root_id","neuropil","syn_count","nt_type"]
        for a, b, region, amount, nt in reader:
            if a in sources or b in dns or (a in focus and b in relay):
                totals[a,b] += int(amount)
                if a in focus and (b in relay or b in ends or (b in dns and a in sources)):
                    regions[a,b,region,nt] += int(amount)
    common = shared(totals, sources, central, dns)
    paths = defaultdict(dict)
    with gzip.open(OUT / "paths.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a, b, d = row["source"], row["relays"], row["dn"]
            if not b:
                assert totals[a,d] == int(row["counts"])
            elif " " not in b:
                pair = tuple(map(int, row["counts"].split()))
                assert pair == (totals[a,b], totals[b,d])
                if min(pair) >= 5:
                    paths[b,d][a] = pair
    assert common == {k: tuple(v[i][0] for i in sources) + (v[sources[0]][1],)
                      for k,v in paths.items() if len(v) == len(sources)}
    print("Shared relays", len(common))
    for a in sorted(ends):
        if nodes[a][0] == "DNp42":
            print(a, "DN recipients at 1/5/10 contacts",
                  [sum(totals[a,b] >= k for b in dns - {a}) for k in (1,5,10)])
    return nodes, common, totals, regions


def study(verify=False):
    nodes, common, totals, regions = recount()
    tables = [
        ("shared", ["relay","relay_type","relay_side","dn","type","side",
                    "MBON12_443","MBON12_703","MBON05_374","to_dn"],
         [[b,*nodes[b][:2],d,*nodes[d][:2],*v] for (b,d),v in sorted(common.items())]),
        ("regions", ["source","source_type","source_side","target","target_type","target_side",
                     "neuropil","nt_prediction","contacts","pair_total"],
         [[a,*nodes[a][:2],b,*nodes[b][:2],reg,nt,n,totals[a,b]]
          for (a,b,reg,nt),n in sorted(regions.items())])]
    for name, fields, rows in tables:
        file = OUT / (name + ".csv")
        if not verify:
            write_csv(file, fields, rows)
        with file.open(encoding="utf-8") as f:
            assert list(csv.reader(f)) == [fields] + [list(map(str,r)) for r in rows]


if __name__ == "__main__":
    study("--verify" in sys.argv)
