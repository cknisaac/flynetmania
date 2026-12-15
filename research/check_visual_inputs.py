"""Audit the published visual input matrix without importing the study's code."""
import csv
import hashlib
import io
import math
from collections import Counter
from statistics import median
from urllib.request import urlopen

REVISION = "f4e95eebfc08d03ebad913ee0eb19bcd9788fa04"
BASE = "https://raw.githubusercontent.com/ishanigan/visual-inputs-to-mushroom-body/"


def read_table(name):
    with urlopen(f"{BASE}{REVISION}/Results/{name}.csv", timeout=30) as response:
        data = response.read()
    print(name, hashlib.sha256(data).hexdigest())
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def main():
    rows = read_table("Figure5_VPN_LVIN_KC_connectivity")
    metadata = read_table("SourceData_Figure4C_4D")
    relays = read_table("SourceData_Figure3A")
    # Keep 18-digit neuron IDs as strings. Never join on rounded v630 IDs.
    by_id = {}
    for record in metadata:
        group = by_id.setdefault(record["Flywire ID_updated"], [])
        if record not in group:
            group.append(record)
    sources = [row["source"] for row in rows]
    targets = [key for key in rows[0] if key != "source"]
    assert len(set(sources)) == len(sources)
    assert all(key.isdecimal() for key in sources + targets)
    matrix = [[float(row[key]) for key in targets] for row in rows]
    assert all(x.is_integer() and x >= 0 for row in matrix for x in row)
    degrees = [sum(x > 0 for x in col) for col in zip(*matrix)]
    print("sources, targets, positive pairs, contacts:", len(rows), len(targets),
          sum(degrees), int(sum(map(sum, matrix))))
    print("fan-in min/median/max, disconnected targets:", min(degrees),
          median(degrees), max(degrees), degrees.count(0))
    print("metadata matches per source:", Counter(len(by_id.get(s, [])) for s in sources))
    fields = ("centroid_x", "centroid_y", "RF_size")
    visual = set()
    for source in by_id:
        matches = by_id.get(source, [])
        if len(matches) != 1:
            continue
        try:
            x, y, size = (float(matches[0][field]) for field in fields)
        except ValueError:
            continue
        if all(map(math.isfinite, (x, y, size))) and size > 0:
            if matches[0]["vPN or LVIN"] == "vPN":
                visual.add(source)
    indirect = {key for row in relays if row["source"] in visual
                for key, value in row.items() if key != "source" and float(value) > 0}
    print("visual IDs with numeric RF fields:", len(visual))
    print("of which drive relays:", len(visual & {row["source"] for row in relays}))
    for name, ids in [("direct", visual), ("via relay", indirect),
                      ("combined", visual | indirect)]:
        usable = [i for i, source in enumerate(sources) if source in ids]
        print(name, "sources, targets, pairs, contacts:", len(usable),
              sum(any(matrix[i][j] for i in usable) for j in range(len(targets))),
              sum(x > 0 for i in usable for x in matrix[i]),
              int(sum(sum(matrix[i]) for i in usable)))


if __name__ == "__main__":
    main()
