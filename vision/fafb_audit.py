"""Cross-check visual routes against FlyWire v783. Standard library only."""
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from vision.visual_fields import tables, matrix, reconstruct

ROOT = "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
ANNOTATIONS = ("https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
               "a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/"
               "Supplemental_file1_neuron_annotations.tsv")
ANNOTATION_SHA = "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"
ALL_SHA = "62c2e562a7470bfd32cbb98e36af3daa607ba0822b37223b34f2aa45250a920e"
FILTERED_SHA = "445f996bf6c4b1803b9ba186189138a3061ff8623aa94c0abcf38af30a5bd48b"


def verified(path, url, expected):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=120) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source changed at {url}")
    return raw


def annotations(cache):
    raw = verified(cache / "neurons.tsv", ANNOTATIONS, ANNOTATION_SHA)
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf8") as f:
        return {row["root_id"]: (row["cell_type"], row["side"], row["top_nt"], row["super_class"])
                for row in csv.DictReader(f, delimiter="\t")}


def read_incoming(cache, targets, filtered):
    name = "connections_princeton" + ("" if filtered else "_no_threshold") + ".csv.gz"
    raw = verified(cache / name, ROOT + name, FILTERED_SHA if filtered else ALL_SHA)
    incoming = defaultdict(Counter)
    selected = {s.encode() for s in targets}
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected schema")
        for line in stream:
            pre, post, _, count, _ = line.split(b",")
            if post in selected:
                incoming[post.decode()][pre.decode()] += int(count)
    return incoming


# Exact labels from TuragaLab/flyvis v1.2.0, fib25-fib19_v2.2.json.
MODELED = set("""R1 R2 R3 R4 R5 R6 R7 R8 L1 L2 L3 L4 L5 Lawf1 Lawf2 Am C2 C3 CT1(Lo1) CT1(M10) Mi1
Mi2 Mi3 Mi4 Mi9 Mi10 Mi11 Mi12 Mi13 Mi14 Mi15 T1 T2 T2a T3 T4a T4b T4c T4d T5a T5b T5c T5d Tm1
Tm2 Tm3 Tm4 Tm5Y Tm5a Tm5b Tm5c Tm9 Tm16 Tm20 Tm28 Tm30 TmY3 TmY4 TmY5a TmY9 TmY10 TmY13 TmY14 TmY15 TmY18""".split())
EXPORTED = set("L1 L2 T4a T4b T4c T4d T5a T5b T5c T5d".split())


def compare(rows, neurons, incoming):
    candidates = {(s, k): n for s, links in matrix(rows).items() if s in neurons
                  for k, n in links.items() if k in neurons}
    observed = {pair: incoming[pair[1]][pair[0]] for pair in candidates}
    return dict(comparable=len(candidates), present=sum(n > 0 for n in observed.values()),
                at_least_five=sum(n >= 5 for n in observed.values()),
                exact=sum(n == candidates[pair] for pair, n in observed.items()))


def channel_coverage(incoming, neurons, vpns, labels, threshold):
    counts = Counter()
    destinations = set()
    total = 0
    for vpn in vpns:
        for source, n in incoming[vpn].items():
            if n < threshold:
                continue
            total += n
            label, side, _, _ = neurons.get(source, ("",) * 4)
            if label in labels and side == "left":
                counts[label] += n
                destinations.add(vpn)
    return dict(vpns=len(destinations), contacts=sum(counts.values()), denominator=total,
                by_type=dict(counts.most_common())), destinations


def supported_paths(data, incoming, sources, targets, threshold):
    """Require every hop in the paper's route to also exist in v783."""
    relays = matrix(data["SourceData_Figure3A"])
    final = matrix(data["revision"])
    via = {r for s in sources for r in relays.get(s, {}) if incoming[r][s] >= threshold}
    direct = {k for s in sources for k in final.get(s, {})
              if k in targets and incoming[k][s] >= threshold}
    indirect = {k for r in via for k in final.get(r, {})
                if k in targets and incoming[k][r] >= threshold}
    return dict(direct=len(direct), via=len(indirect), either=len(direct | indirect))


def analyze(cache):
    data = tables(cache, False)
    neurons = annotations(cache)
    report, _, fields, paths = reconstruct(cache)
    kcs = {s for s, v in neurons.items() if v[:2] == ("KCg-d", "left")}
    assert len(kcs) == 147
    shared = paths.keys() & neurons.keys()
    assert shared <= kcs
    vpns = fields.keys() & neurons.keys()
    targets = kcs | set(paths) | set(report["routes"]) | set(matrix(data["SourceData_Figure3A"]))
    targets.update(set(data["SourceData_Figure3A"][0]) - {"source"})
    incoming = read_incoming(cache, targets, False)
    filtered = read_incoming(cache, targets, True)
    expected = {(s, t): n for t, row in incoming.items() for s, n in row.items() if n >= 5}
    actual = {(s, t): n for t, row in filtered.items() for s, n in row.items()}
    if expected != actual or not all(incoming[s] for s in vpns | kcs):
        raise ValueError("Incomplete or inconsistent release")
    assert len(expected) == 15094
    result = dict(common_kcs=len(shared), common_vpns=len(vpns))
    for key in ("revision", "Figure5_VPN_LVIN_KC_connectivity", "SourceData_Figure3A"):
        result[key] = compare(data[key], neurons, incoming)
    interneurons = MODELED - {f"R{i}" for i in range(1, 9)}
    for key, labels in (("exported", EXPORTED), ("inventory", MODELED),
                        ("without_receptors", interneurons)):
        result[key] = {}
        for n in (1, 5):
            coverage, destinations = channel_coverage(incoming, neurons, vpns, labels, n)
            coverage["kc_paths"] = supported_paths(data, incoming, destinations, shared, n)
            result[key][n] = coverage
    apl = Counter()
    for target in kcs:
        for source, n in incoming[target].items():
            label, _, transmitter, _ = neurons.get(source, ("",) * 4)
            if transmitter == "gaba":
                apl[label] += n
    result["filtered_pairs"] = len(expected)
    result["apl_targets"] = sum(any(neurons.get(s, ("",))[0] == "APL" for s in incoming[t])
                                for t in kcs)
    result["predicted_gaba_to_kcs"] = dict(apl.most_common())
    result["unmapped"] = {s: neurons.get(s) for s, r in report["routes"].items()
                          if r["status"].startswith("no ")}
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(analyze(root), indent=2))
