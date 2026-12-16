"""Reconstruct anatomical support for the left visual calyx from published data.

Run python -m vision.visual_fields CACHE [--fetch] from the repository root.
The optional download populates a new cache from the pinned study. No GPU needed.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.error import HTTPError
from urllib.request import urlopen

from research.check_visual_inputs import BASE, REVISION

TABLES = {
    "Figure5_VPN_LVIN_KC_connectivity": "Results/Figure5_VPN_LVIN_KC_connectivity.csv",
    "SourceData_Figure3A": "Results/SourceData_Figure3A.csv",
    "SourceData_Figure4C_4D": "Results/SourceData_Figure4C_4D.csv",
    "bank": "Data/updated_id_bank.csv",
    "meta": "Data/KCy-d_Visual_Inputs.csv",
    "lobula_eye_map": "Data/Eyemap_data/eyemap/lobula_eye_map.csv",
    "revision": "Data/VPN_LVIN_KC_connectivity_revisions.csv",
    "shape": "Results/SourceData_Figure1Supplement1D.csv",
}
TABLE_HASH = "53294c670907d2f82f84e0f83b93695fe603e2d3597737db2fd8c21c719e26cd"
FIELD_HASH = "ab61c2f83481fb05010cda1f92b4c4a8665e18d90b20807e4c6e22cda1c3c908"
EYE_HASH = "d999ec163093c46b3656b4b74650e9e8593c75281a63f6083e14e14d6f37b34d"


def fetch(path, remote, optional=False):
    if path.exists():
        return
    try:
        with urlopen(f"{BASE}{REVISION}/{remote}", timeout=45) as response:
            raw = response.read()
    except HTTPError as error:
        if optional and error.code == 404:
            return
        raise
    with path.open("xb") as stream:
        stream.write(raw)


def tables(cache, download):
    digest = hashlib.sha256()
    result = {}
    for name, remote in TABLES.items():
        path = cache / (name + ".csv")
        if download:
            fetch(path, remote)
        raw = path.read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        result[name] = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if digest.hexdigest() != TABLE_HASH:
        raise ValueError("Source table checksum mismatch")
    return result


def directions(raw):
    """Read only the numeric N x 3 NPY v1 layout of the verified eye maps."""
    if raw[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("Expected NPY v1")
    start = 10 + int.from_bytes(raw[8:10], "little")
    header = ast.literal_eval(raw[10:start].decode("ascii"))
    n, width = header["shape"]
    if width != 3 or header["descr"] != "<f8" or len(raw) != start + 24*n:
        raise ValueError("Invalid direction matrix")
    values = struct.unpack_from(f"<{3*n}d", raw, start)
    if header["fortran_order"]:
        return list(zip(values[:n], values[n:2*n], values[2*n:], strict=True))
    return list(struct.iter_unpack("<ddd", raw[start:]))


def read_fields(cache, sources, download):
    digest = hashlib.sha256()
    files = {}
    for source in sorted(sources):
        path = cache / f"eyemap_{source}.npy"
        if download:
            fetch(path, "Data/Eyemap_data/" + path.name, optional=True)
        digest.update(source.encode("ascii"))
        if path.exists():
            files[source] = path.read_bytes()
            digest.update(hashlib.sha256(files[source]).digest())
        else:
            digest.update(b"-")
    if digest.hexdigest() != FIELD_HASH:
        raise ValueError("Incomplete or incompatible maps. Check the cache or use --fetch.")
    return {s: directions(data) for s, data in files.items()}


def indexed(rows, key):
    result = {}
    for row in rows:
        ident = row[key]
        if not ident.isdecimal() or result.setdefault(ident, row) != row:
            raise ValueError(f"Invalid or ambiguous ID {ident}")
    return result


def matrix(rows):
    return {s: {k: int(float(v)) for k, v in row.items() if k != "source" and float(v)}
            for s, row in indexed(rows, "source").items()}


def check_identity(data, final, targets, relay_ids):
    """Distinguish whole-column permutations from changed input partners."""
    previous = matrix(data["Figure5_VPN_LVIN_KC_connectivity"])
    if previous.keys() != final.keys() or set(targets) != set(data["Figure5_VPN_LVIN_KC_connectivity"][0]) - {"source"}:
        raise ValueError("Different cell populations")

    def signatures(rows):
        return {k: tuple(rows[s].get(k, 0) for s in sorted(rows)) for k in targets}

    old, revised = signatures(previous), signatures(final)
    if Counter(old.values()) != Counter(revised.values()):
        raise ValueError("Input signatures have changed")
    evidence = set()
    for row in data["shape"]:
        s, k = row["Presynaptic neuron"], row["Postsynaptic neuron"]
        if (s in relay_ids) != (row["Presynaptic neuron type"] == "LVIN"):
            raise ValueError("Source class conflict")
        if k not in final[s] or (s, k) in evidence:
            raise ValueError("Inconsistent synapse annotation")
        evidence.add((s, k))
    return dict(same_label=sum(old[k] == revised[k] for k in targets),
                annotated=len(evidence), previous_matches=sum(k in previous[s] for s, k in evidence),
                revised_matches=len(evidence), unannotated=sum(map(len, final.values()))-len(evidence))


def hull_centroid(points):
    """Centroid of the convex hull in published Mollweide coordinates."""
    def chain(sequence):
        hull = []
        for x, y in sequence:
            while len(hull) >= 2:
                a, b = hull[-2]
                c, d = hull[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    ordered = sorted(set(points))
    hull = chain(ordered) + chain(reversed(ordered))
    area = mx = my = 0.
    for (x, y), (u, v) in zip(hull, hull[1:] + hull[:1]):
        cross = x*v - y*u
        area += cross
        mx += (x+u)*cross
        my += (y+v)*cross
    if not area:
        raise ValueError("Degenerate field")
    return mx / (3*area), my / (3*area)


def direction_key(xyz):
    return tuple(round(float(value), 9) for value in xyz)


def eye_axes(cache, rows, download):
    """Keep the lobula table order, then append unique directions from the full eye."""
    path = cache / "eyemap_full.npy"
    if download:
        fetch(path, "Data/Eyemap_data/eyemap/" + path.name)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EYE_HASH:
        raise ValueError("Unexpected full eye map")
    rays = [tuple(float(row[k]) for k in "xyz") for row in rows]
    axes = {direction_key(ray): ray for ray in rays}
    assert len(axes) == len(rows)
    for ray in directions(raw):
        axes.setdefault(direction_key(ray), ray)
    return list(axes.values())


def register(rows, axes, maps, metadata):
    lookup = {direction_key(ray): i for i, ray in enumerate(axes)}
    plane = [(-float(r["Moll_x"]), float(r["Moll_y"])) for r in rows]
    supports = {}
    errors, overlaps, unmatched = [], [], {}
    for source, rays in maps.items():
        native = {lookup[direction_key(ray)] for ray in rays}
        if len(native) != len(rays):
            raise ValueError(f"Duplicate directions for {source}")
        # Reproduce the published centroid only on its own coordinate table.
        ids = {i for i in native if i < len(plane)}
        unmatched[source] = len(native) - len(ids)
        if len(native) < 3:
            continue
        supports[source] = native
        if source not in metadata:
            continue
        row = metadata[source]
        assert len(rays) == int(row["RF_size"])
        center = float(row["centroid_x"]), float(row["centroid_y"])
        computed = hull_centroid(plane[i] for i in ids)
        errors.append(math.dist(center, computed))
        nearest = sorted(range(len(plane)), key=lambda i: math.dist(plane[i], center))
        disk = set(nearest[:len(ids)])
        overlaps.append(len(disk & ids) / len(disk | ids))
    checks = dict(plot_directions=len(plane), union_directions=len(axes), rays=sum(map(len, maps.values())),
                  outside_plot=sum(unmatched.values()), affected=sum(n > 0 for n in unmatched.values()),
                  compared=len(errors), median_center_error=median(errors),
                  max_center_error=max(errors), median_disk_iou=median(overlaps))
    return supports, checks, unmatched


def propagate(fields, relays, final, targets):
    """Binary anatomical possibility. Keep direct and indirect paths distinct."""
    via = {}
    for source, links in relays.items():
        for relay in links:
            via.setdefault(relay, set()).update(fields.get(source, set()))
    out = {k: {"direct": set(), "via": set()} for k in targets}
    for source, links in final.items():
        for target in links:
            out[target]["direct"].update(fields.get(source, set()))
            out[target]["via"].update(via.get(source, set()))
    return out


def coverage(final, relays, available, threshold=5):
    driven = {r for source in available for r, n in relays.get(source, {}).items()
              if n >= threshold}
    used = (available | driven) & final.keys()
    edges = [(k, n) for source in used for k, n in final[source].items() if n >= threshold]
    return dict(rows=len(used), direct=len(used & available), relay=len(used & driven),
                targets=len({k for k, _ in edges}), pairs=len(edges),
                contacts=sum(n for _, n in edges))


def reconstruct(cache, download=False):
    if download:
        cache.mkdir(exist_ok=True, parents=True)
    data = tables(cache, download)
    final_rows = data["revision"]
    relay_rows = data["SourceData_Figure3A"]
    final, relays = matrix(final_rows), matrix(relay_rows)
    targets = list(final_rows[0])[1:]
    relay_ids = set(relay_rows[0]) - {"source"}
    identity = check_identity(data, final, targets, relay_ids)
    direct = final.keys() - relay_ids
    sources = direct | relays.keys()
    assert not sources & relay_ids
    original = indexed(data["SourceData_Figure4C_4D"], "Flywire ID_updated")
    legacy = {s for s, row in original.items() if row["vPN or LVIN"] == "vPN"
              and row["centroid_x"] != "no_RF" and int(row["RF_size"]) > 0}
    bank = indexed(data["bank"], "vpn")
    reverse = indexed(data["bank"], "updated_id")
    assert len(bank) == len(reverse)
    aliases = {bank[s]["updated_id"]: original[s] for s in legacy if s in bank}
    meta = indexed(data["meta"], "Neuron ID 05Oct2023")
    maps = read_fields(cache, sources, download)
    axes = eye_axes(cache, data["lobula_eye_map"], download)
    fields, geometry, unmatched = register(data["lobula_eye_map"], axes, maps, aliases)
    upstream = {r: {s for s in relays if r in relays[s]} for r in relay_ids}
    routes = {}
    for s, links in final.items():
        if s in relay_ids:
            status = "relay" if upstream[s] & fields.keys() else "no mapped upstream"
        elif s not in fields:
            status = "no usable field"
        elif s in legacy:
            status = "original"
        elif s in aliases:
            status = "crosswalk"
        else:
            status = "exact eye map"
        info = meta.get(s, {})
        routes[s] = dict(status=status, contacts=sum(links.values()), targets=len(links),
                         type=info.get("Type"), transmitter=info.get("NT prediction"),
                         old_id=reverse.get(s, {}).get("vpn"),
                         upstream_mapped=len(upstream.get(s, set()) & fields.keys()),
                         upstream_total=len(upstream.get(s, set())))
    stages = {"original": legacy, "crosswalk": set(aliases), "native": set(fields),
              "fully_on_plot": {s for s in fields if not unmatched[s]}}
    scores = {name: coverage(final, relays, ids) for name, ids in stages.items()}
    scores["all_matrix_rows"] = dict(rows=len(final), targets=len(set().union(*final.values())),
                                     pairs=sum(map(len, final.values())),
                                     contacts=sum(sum(row.values()) for row in final.values()))
    scores["native_above_five"] = coverage(final, relays, set(fields), 6)
    outputs = propagate(fields, relays, final, targets)
    geometry["used_directions"] = len(set().union(*fields.values()))
    geometry["mapped_to_relay_contacts"] = sum(sum(row.values()) for s, row in relays.items()
                                               if s in fields)
    geometry["all_to_relay_contacts"] = sum(sum(row.values()) for row in relays.values())
    summary = dict(identity=identity, geometry=geometry, coverage=scores,
                   fields=dict(candidates=len(sources), absent=len(sources)-len(maps),
                               too_small=len(maps)-len(fields), usable=len(fields)),
                   routes=routes, unsupported=[s for s in sorted(sources) if s not in fields],
                   silent=[k for k, paths in outputs.items() if not any(paths.values())])
    return summary, axes, fields, outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    report, _, _, _ = reconstruct(args.cache, args.fetch)
    print(json.dumps(report, indent=2))
