"""Direct 1-hop full-FlyVis connectome projection + NT-signed VPN->KC contacts.

Extends Visual -> MB Pass 2 (`vision/connectome_projection.py`) in two ways:
1. Exports all non-receptor MODELED FlyVis optic-lobe cell types that make
   direct (>= 5-contact) FlyWire v783 synapses onto the 240 v783-resolved VPNs
   from `results/projection-001/states.npz`, and runs the exact 1,200 non-grid
   sensory probe sweeps through `FlyVis model 000` (`flow/0000/000`).
2. Builds deterministic direct 1-hop connectome weights (both unsigned and
   NT-signed via `top_nt`: ACH=+1, GABA=-1, GLUT=-1) and evaluates unsigned vs.
   NT-signed VPN->KC contacts (including the 5 GABAergic VPN/LVIN sources from
   `results/visual-kc-002`) on `native_matched` and `disk_matched` fields.
"""
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import fafb_audit as fafb
from .probes import cases, square
from .projection import evaluate, normalize
from .registration import CACHE, REFERENCE, sample_fields
from .visual_fields import indexed, reconstruct, tables
from behavior.screens import sha, write

OUT = Path("results/visual-connectome-002")
PROBE_CACHE = CACHE / "flyvis_full_direct_probes.npz"

NT_SIGN_MAP = {
    "acetylcholine": 1.0,
    "ach": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "glut": -1.0,
}

RECEPTOR_TYPES = frozenset(f"R{i}" for i in range(1, 9))
NON_RECEPTOR_MODELED = frozenset(fafb.MODELED - RECEPTOR_TYPES)


def nt_sign(top_nt, *, gaba_only=False):
    """Map FlyWire `top_nt` annotation to synaptic sign (+1 excitatory, -1 inhibitory)."""
    key = (top_nt or "").strip().lower()
    if gaba_only:
        return -1.0 if key == "gaba" else 1.0
    return NT_SIGN_MAP.get(key, 1.0)


def unit_cols(mat):
    """L2-normalize each nonzero column of a 2D weight matrix."""
    mat = np.asarray(mat, dtype=float)
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    return np.where(norms > 0.0, mat / np.where(norms > 0.0, norms, 1.0), 0.0)


def signed_kc_weights(contacts, source_signs):
    """Apply presynaptic NT signs to sqrt(contacts) normalized by unsigned column L1 norm."""
    mag = np.sqrt(np.asarray(contacts, dtype=float))
    sums = mag.sum(axis=0, keepdims=True)
    signs = np.asarray(source_signs, dtype=float)
    if signs.shape != (mag.shape[0],):
        raise ValueError(f"Expected source_signs shape {(mag.shape[0],)}, got {signs.shape}")
    return (signs[:, None] * mag) / np.where(sums > 0.0, sums, 1.0)


def build_full_direct_weights(cache, vpn_ids, source_ids, convert):
    """Build deterministic direct 1-hop FlyVis->VPN weights and VPN/LVIN->KC NT signs."""
    neurons = fafb.annotations(cache)

    resolved_vpn = {}
    for j, vpn in enumerate(vpn_ids):
        vpn_s = str(vpn)
        upd = convert.get(vpn_s, vpn_s)
        if upd in neurons:
            resolved_vpn[upd] = j
        elif vpn_s in neurons:
            resolved_vpn[vpn_s] = j

    # Single streaming pass over filtered FlyWire v783 edges (>=5 contacts) into resolved VPNs.
    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )
    vpn_bytes = {r.encode(): r for r in resolved_vpn}
    in_to_vpn = defaultdict(Counter)

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected schema")
        for line in stream:
            pre_b, post_b, _, count_b, _ = line.split(b",")
            if post_b in vpn_bytes:
                in_to_vpn[vpn_bytes[post_b]][pre_b.decode()] += int(count_b)

    # Identify all non-receptor MODELED left-side cell types with direct >=5 contacts.
    type_contacts = Counter()
    type_vpns = defaultdict(set)
    type_nts = defaultdict(Counter)
    direct_edges = []

    for vpn_root, j in resolved_vpn.items():
        for pre, n_syn in in_to_vpn.get(vpn_root, {}).items():
            ctype, side, top_nt, _ = neurons.get(pre, ("", "", "", ""))
            if side == "left" and ctype in NON_RECEPTOR_MODELED:
                type_contacts[ctype] += n_syn
                type_vpns[ctype].add(vpn_root)
                type_nts[ctype][top_nt] += n_syn
                direct_edges.append((ctype, j, n_syn, top_nt))

    direct_types = sorted(type_contacts)
    type_idx = {name: i for i, name in enumerate(direct_types)}
    n_types = len(direct_types)
    n_vpn = len(vpn_ids)

    w_unsigned_raw = np.zeros((n_types, n_vpn), dtype=float)
    w_signed_raw = np.zeros((n_types, n_vpn), dtype=float)
    for ctype, j, n_syn, top_nt in direct_edges:
        ti = type_idx[ctype]
        w_unsigned_raw[ti, j] += n_syn
        w_signed_raw[ti, j] += nt_sign(top_nt) * n_syn

    # Resolve VPN/LVIN source NT annotations for VPN->KC edges.
    source_nt_labels = []
    source_nt_signs = np.ones(len(source_ids), dtype=float)
    source_gaba_signs = np.ones(len(source_ids), dtype=float)
    source_nt_counts = Counter()
    gaba_sources = []
    glut_sources = []

    for i, src in enumerate(source_ids):
        src_s = str(src)
        upd = convert.get(src_s, src_s)
        rec = neurons.get(upd) or neurons.get(src_s)
        top_nt = rec[2] if rec else ""
        label = top_nt if top_nt else "unresolved"
        source_nt_labels.append(label)
        source_nt_counts[label] += 1
        source_nt_signs[i] = nt_sign(top_nt, gaba_only=False)
        source_gaba_signs[i] = nt_sign(top_nt, gaba_only=True)
        if label.lower() == "gaba":
            gaba_sources.append(dict(index=i, source_id=src_s, updated_id=upd, cell_type=rec[0], top_nt=top_nt))
        elif label.lower() == "glutamate":
            glut_sources.append(dict(index=i, source_id=src_s, updated_id=upd, cell_type=rec[0], top_nt=top_nt))

    reached_vpns = set().union(*type_vpns.values()) if type_vpns else set()
    by_type = {
        t: dict(
            contacts=int(type_contacts[t]),
            vpns=len(type_vpns[t]),
            nt_contacts={k: int(v) for k, v in sorted(type_nts[t].items())},
        )
        for t in sorted(direct_types, key=lambda k: (-type_contacts[k], k))
    }

    return dict(
        types=direct_types,
        direct_unsigned=unit_cols(w_unsigned_raw),
        direct_signed=unit_cols(w_signed_raw),
        direct_contacts_unsigned=w_unsigned_raw,
        direct_contacts_signed=w_signed_raw,
        source_nt_signs=source_nt_signs,
        source_gaba_signs=source_gaba_signs,
        source_nt_labels=source_nt_labels,
        stats=dict(
            total_vpns=n_vpn,
            resolved_in_v783=len(resolved_vpn),
            direct_modeled_types=n_types,
            vpns_with_direct_modeled=len(reached_vpns),
            total_direct_contacts=int(sum(type_contacts.values())),
            source_nt_counts={k: int(v) for k, v in sorted(source_nt_counts.items())},
            gaba_sources=gaba_sources,
            glut_sources=glut_sources,
            by_type=by_type,
        ),
    )


def extract_flyvis_probes(cell_types, cache_path=PROBE_CACHE, batch_size=40, force=False):
    """Run the 1,200 non-grid sensory probe sweeps on FlyVis model 000 for `cell_types`."""
    cell_types = list(cell_types)
    if not force and cache_path.exists():
        with np.load(cache_path) as data:
            cached_types = [str(t) for t in data["types"]]
            if cached_types == cell_types and data["deviations"].shape == (1200, len(cell_types), 721):
                return data["deviations"].astype(np.float32), float(data["elapsed_s"])

    # Import vision.frontend before flyvis so FLYVIS_ROOT_DIR is configured.
    import torch
    from .frontend import load_network
    import flyvis
    from flyvis.datasets.rendering.eye import BoxEye

    t0 = time.perf_counter()
    net = load_network()
    eye = BoxEye(extent=15, kernel_size=13)
    nodes = net.connectome.nodes
    names = nodes.type[:].astype(str)
    u, v = nodes.u[:], nodes.v[:]
    uv = [(i, j) for i in range(-15, 16)
          for j in range(max(-15, -15 - i), min(15, 15 - i) + 1)]

    indexes = []
    for name in cell_types:
        lookup = {(u[k], v[k]): k for k in np.flatnonzero(names == name)}
        if len(lookup) != len(uv):
            raise ValueError(f"FlyVis cell type {name!r} has {len(lookup)} unique (u,v) nodes, expected {len(uv)}")
        indexes.append([lookup[point] for point in uv])
    type_index = torch.tensor(indexes, dtype=torch.long, device=flyvis.device)

    dt = 0.005
    with torch.no_grad():
        steady1 = net.steady_state(1.0, dt, 1)
        v0 = steady1.nodes.activity[0].clone()
        p = net._param_api()
        src, dst = net._source_indices.flatten(), net._target_indices.flatten()
        w = torch.sparse_coo_tensor(
            torch.stack([dst, src]),
            p.edges.weight.flatten(),
            (net.n_nodes, net.n_nodes),
        ).coalesce().to_sparse_csr()
        bias = p.nodes.bias.flatten()
        factor = 1.0 / p.nodes.time_const.flatten().clamp(min=dt)
        in_idx = torch.as_tensor(net.stimulus.input_index, dtype=torch.long, device=flyvis.device)

        def sim_batch(eye_batch):
            bsz, steps, _ = eye_batch.shape
            a = v0.unsqueeze(0).expand(bsz, -1).clone()
            stim = torch.zeros(bsz, net.n_nodes, device=flyvis.device, dtype=torch.float32)
            for t in range(steps):
                stim[:, in_idx] = eye_batch[:, t, :].unsqueeze(1)
                currents = torch.sparse.mm(w, torch.relu(a).T).T
                a = a + factor * (-a + bias + currents + stim) * dt
            return a

        blank_eye = eye(
            torch.full((1, 41, 416, 416), 0.5, dtype=torch.float32, device=flyvis.device)
        )[:, :, 0, :]
        blank_final = sim_batch(blank_eye)[0, type_index].cpu().numpy()

        non_grid = [c for c in cases() if c["task"] != "grid"]
        assert len(non_grid) == 1200
        chunks = []
        for start in range(0, len(non_grid), batch_size):
            batch = non_grid[start:start + batch_size]
            movies = np.stack([square(**c["args"]) for c in batch], axis=0)
            eye_b = eye(torch.as_tensor(movies, dtype=torch.float32, device=flyvis.device))[:, :, 0, :]
            a_final = sim_batch(eye_b)
            chunks.append(a_final[:, type_index].cpu().numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    deviations = (np.concatenate(chunks, axis=0) - blank_final[None, :, :]).astype(np.float32)
    elapsed_s = float(time.perf_counter() - t0)

    # Cross-check L2 against runs/visibility-001 when archived probes are present.
    vis_dir = Path("runs/visibility-001")
    if "L2" in cell_types and (vis_dir / "manifest.json").exists():
        from .registration import sensory_inputs
        ref_l2 = sensory_inputs(vis_dir)[:, 1, :]
        l2_idx = cell_types.index("L2")
        max_diff = float(np.abs(deviations[:, l2_idx, :] - ref_l2).max())
        if max_diff > 1e-4:
            raise ValueError(f"FlyVis L2 probe mismatch vs runs/visibility-001: {max_diff}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        types=np.asarray(cell_types),
        deviations=deviations,
        blank=blank_final.astype(np.float32),
        elapsed_s=np.asarray(elapsed_s, dtype=np.float64),
    )
    return deviations, elapsed_s


def project_full(x, pooling, mix, direct, relay, contacts, source_signs=None):
    """Project (N, C, 721) FlyVis deviations to (N, 147) KC responses."""
    pooled = x @ pooling
    inputs = np.maximum(0.0, np.einsum("ncv,cv->nv", pooled, mix))
    drive = inputs @ (direct + relay)
    kc_w = normalize(np.sqrt(contacts)) if source_signs is None else signed_kc_weights(contacts, source_signs)
    h = drive @ kc_w
    return np.maximum(h - 0.5 * h.mean(1, keepdims=True), 0.0)


def analyze(cache=CACHE, probe_cache=PROBE_CACHE, expected_probe_sha=None):
    """Build direct 1-hop weights, run/load FlyVis probes, and evaluate all arms."""
    data = tables(cache, False)
    _, _, fields, _ = reconstruct(cache)
    plane = np.array([[-float(r["Moll_x"]), float(r["Moll_y"])] for r in data["lobula_eye_map"]])
    d_moll = np.linalg.norm(plane[:, None] - plane[None], axis=2)
    np.fill_diagonal(d_moll, np.inf)
    spacing = float(np.median(d_moll.min(1)))

    with np.load(REFERENCE) as file:
        saved = {k: file[k] for k in file if "response" not in k}
    convert = {s: r["updated_id"] for s, r in indexed(data["bank"], "vpn").items()}
    native, _, _ = sample_fields(plane, spacing, fields, saved["vpn_ids"], convert)
    disk = saved["pooling"]
    common = (native.sum(0) > 0) & (disk.sum(0) > 0)

    built = build_full_direct_weights(cache, saved["vpn_ids"], saved["source_ids"], convert)
    # Record contact totals for GABA and Glut sources in saved["contacts"].
    for entry in built["stats"]["gaba_sources"]:
        entry["kc_contacts"] = int(saved["contacts"][entry["index"]].sum())
    for entry in built["stats"]["glut_sources"]:
        entry["kc_contacts"] = int(saved["contacts"][entry["index"]].sum())
    built["stats"]["gaba_total_kc_contacts"] = int(
        sum(e["kc_contacts"] for e in built["stats"]["gaba_sources"])
    )
    built["stats"]["glut_total_kc_contacts"] = int(
        sum(e["kc_contacts"] for e in built["stats"]["glut_sources"])
    )

    if expected_probe_sha is not None and probe_cache.exists():
        actual_sha = sha(probe_cache)
        if actual_sha != expected_probe_sha:
            raise ValueError(f"Probe cache SHA-256 mismatch: {actual_sha} != {expected_probe_sha}")

    x, probe_elapsed_s = extract_flyvis_probes(built["types"], cache_path=probe_cache)
    assert x.shape == (1200, len(built["types"]), 721)

    arms = [
        ("direct_unsigned__kc_unsigned", built["direct_unsigned"], None),
        ("direct_unsigned__kc_gaba_signed", built["direct_unsigned"], built["source_gaba_signs"]),
        ("direct_unsigned__kc_nt_signed", built["direct_unsigned"], built["source_nt_signs"]),
        ("direct_signed__kc_unsigned", built["direct_signed"], None),
        ("direct_signed__kc_gaba_signed", built["direct_signed"], built["source_gaba_signs"]),
        ("direct_signed__kc_nt_signed", built["direct_signed"], built["source_nt_signs"]),
    ]

    scores = {}
    for field_name, pool in (
        ("disk_matched", disk * common[None, :]),
        ("native_matched", native * common[None, :]),
    ):
        scores[field_name] = {}
        for arm_name, mix, kc_signs in arms:
            z = project_full(x, pool, mix, saved["direct"], saved["relay"], saved["contacts"], kc_signs)
            ev = evaluate(z)
            ev["active_vpns_with_weights"] = int(((pool.sum(0) > 0) & (np.linalg.norm(mix, axis=0) > 0)).sum())
            ev["sensory_pass"] = bool(
                ev["position"] >= 0.70 and ev["direction"] >= 0.70 and ev["speed"] >= 0.70
            )
            scores[field_name][arm_name] = ev

    native_pass = {k: v["sensory_pass"] for k, v in scores["native_matched"].items()}
    summary = dict(
        types=built["types"],
        coverage=built["stats"],
        matched_fields=int(common.sum()),
        probe_cache_sha256=sha(probe_cache),
        scores=scores,
        native_pass=native_pass,
    )
    return summary, built, probe_elapsed_s


def render_readme(summary, probe_elapsed_s):
    cov = summary["coverage"]
    lines = [
        "# Visual -> MB Pass 3 · Direct 1-Hop Full-FlyVis Connectome Projection + NT-Signed VPN->KC",
        "",
        "[Results](summary.json) · [Weights](weights.npz) · [Manifest](study.json)",
        "",
        f"Resolved `{cov['resolved_in_v783']}/{cov['total_vpns']}` VPNs in FlyWire v783.  ",
        f"Exported all **`{cov['direct_modeled_types']}`** non-receptor `MODELED` FlyVis optic-lobe cell types making direct `>= 5`-contact synapses onto resolved VPNs (`{cov['total_direct_contacts']:,}` total contacts reaching **`{cov['vpns_with_direct_modeled']}`** VPNs; `{summary['matched_fields']}` matched native/disk fields; 1,200 FlyVis model 000 sweeps extracted in `{probe_elapsed_s:.1f}s`).",
        "",
        "Exported FlyVis cell types (sorted):  ",
        f"`{', '.join(summary['types'])}`",
        "",
        f"VPN/LVIN -> KC neurotransmitter annotations (FlyWire v783 `top_nt`): "
        f"`{cov['source_nt_counts']}` — `{len(cov['gaba_sources'])}` GABAergic sources "
        f"(`{cov['gaba_total_kc_contacts']}` contacts: `{', '.join(e['cell_type'] for e in cov['gaba_sources'])}`), "
        f"`{len(cov['glut_sources'])}` glutamatergic sources (`{cov['glut_total_kc_contacts']}` contacts).",
        "",
        "| Field pooling | Arm (`FlyVis->VPN` / `VPN->KC`) | Active VPNs | Active KCs | Position | Direction | Speed | Pass (`>=70%` all) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for field_name, arms in summary["scores"].items():
        for arm_name, ev in arms.items():
            lines.append(
                f"| `{field_name}` | `{arm_name}` | {ev['active_vpns_with_weights']} | {ev['active']} | "
                f"{ev['position']*100:.1f}% | {ev['direction']*100:.1f}% | {ev['speed']*100:.1f}% | `{ev['sensory_pass']}` |"
            )
    lines.extend([
        "",
        "## Replay",
        "",
        "Run `python -m vision.full_connectome_projection --verify` with `.cache/visual-002`.",
    ])
    return "\n".join(lines) + "\n"


def main(verify=False):
    if verify:
        archived_study = json.loads((OUT / "study.json").read_text())
        archived_summary = json.loads((OUT / "summary.json").read_text())
        summary, built, _ = analyze(
            CACHE,
            PROBE_CACHE,
            expected_probe_sha=archived_study.get("probe_cache_sha256"),
        )
        assert archived_summary == summary, "Full connectome projection summary mismatch"
        with np.load(OUT / "weights.npz") as w:
            assert [str(t) for t in w["types"]] == built["types"]
            for key in (
                "direct_unsigned",
                "direct_signed",
                "direct_contacts_unsigned",
                "direct_contacts_signed",
                "source_nt_signs",
                "source_gaba_signs",
            ):
                np.testing.assert_allclose(w[key], built[key], atol=1e-12, rtol=0.0)
        return summary

    summary, built, probe_elapsed_s = analyze(CACHE, PROBE_CACHE)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "study.json", dict(
        pass_name="visual-mb-pass-3-full-direct",
        projection_sha=sha(REFERENCE),
        probe_cache=str(PROBE_CACHE).replace("\\", "/"),
        probe_cache_sha256=summary["probe_cache_sha256"],
        probe_elapsed_s=round(probe_elapsed_s, 3),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(OUT / "summary.json", summary)
    np.savez_compressed(
        OUT / "weights.npz",
        types=np.asarray(built["types"]),
        direct_unsigned=built["direct_unsigned"],
        direct_signed=built["direct_signed"],
        direct_contacts_unsigned=built["direct_contacts_unsigned"],
        direct_contacts_signed=built["direct_contacts_signed"],
        source_nt_signs=built["source_nt_signs"],
        source_gaba_signs=built["source_gaba_signs"],
    )
    (OUT / "README.md").write_text(render_readme(summary, probe_elapsed_s), encoding="utf8")
    return summary


if __name__ == "__main__":
    out = main("--verify" in sys.argv)
    print(json.dumps(dict(
        types=out["types"],
        coverage={k: v for k, v in out["coverage"].items() if k != "by_type"},
        scores=out["scores"],
    ), indent=2))
