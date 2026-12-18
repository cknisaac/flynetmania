"""Visual -> MB Pass 2: Connectome-derived FlyVis channel weights vs. synthetic random mixtures.

Replaces the synthetic Gaussian channel mixtures mix_{818,819,820} with deterministic
FlyWire v783 1-hop and 2-hop presynaptic path weights from the 10 exported FlyVis
channels (L1, L2, T4a-d, T5a-d) onto the mapped visual projection neurons (VPNs),
evaluated on the exact 1,200 archived sensory probes from runs/visibility-001.
"""
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import fafb_audit as fafb
from .frontend import CHANNELS
from .projection import evaluate, normalize
from .registration import CACHE, REFERENCE, sample_fields, sensory_inputs
from .visual_fields import indexed, reconstruct, tables
from behavior.screens import MIXES, sha, write

OUT = Path("results/visual-connectome-001")
NT_SIGN = {"ACH": 1.0, "GABA": -1.0, "GLUT": -1.0}


def build_channel_weights(cache, vpn_ids, convert):
    """Build deterministic 10 x N_vpn channel weight matrices from FlyWire v783 (>=5 contacts)."""
    neurons = fafb.annotations(cache)
    ch_index = {name: i for i, name in enumerate(CHANNELS)}

    # Map every left-side root belonging to the 10 exported FlyVis types.
    exported_roots = {}
    for root, (ctype, side, top_nt, _sclass) in neurons.items():
        if side == "left" and ctype in ch_index:
            exported_roots[root] = (ch_index[ctype], NT_SIGN.get(top_nt, 1.0))

    # Resolve each projection VPN ID to its updated v783 root_id when present.
    resolved = {}
    for j, vpn in enumerate(vpn_ids):
        upd = convert.get(vpn, vpn)
        if upd in neurons:
            resolved[upd] = j
        elif vpn in neurons:
            resolved[vpn] = j

    # Single streaming pass over filtered FlyWire v783 edges (>=5 contacts):
    #   1) Collect outgoing edges from exported FlyVis roots (hop 1 -> interneurons or VPNs).
    #   2) Collect incoming edges into resolved VPNs (direct or from interneurons).
    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )
    out_from_exp = defaultdict(Counter)  # interneuron -> Counter(channel_idx -> contacts)
    out_from_exp_signed = defaultdict(lambda: np.zeros(len(CHANNELS), dtype=float))
    in_to_vpn = defaultdict(Counter)     # vpn_root -> Counter(pre_root -> contacts)

    exp_bytes = {r.encode(): r for r in exported_roots}
    vpn_bytes = {r.encode(): r for r in resolved}

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected schema")
        for line in stream:
            pre_b, post_b, _, count_b, _ = line.split(b",")
            c = int(count_b)
            if pre_b in exp_bytes:
                pre = exp_bytes[pre_b]
                ch_i, sign = exported_roots[pre]
                post = post_b.decode()
                out_from_exp[post][ch_i] += c
                out_from_exp_signed[post][ch_i] += sign * c
            if post_b in vpn_bytes:
                post = vpn_bytes[post_b]
                in_to_vpn[post][pre_b.decode()] += c

    n_vpn = len(vpn_ids)
    w_direct = np.zeros((len(CHANNELS), n_vpn), dtype=float)
    w_2hop_unsigned = np.zeros((len(CHANNELS), n_vpn), dtype=float)
    w_2hop_signed = np.zeros((len(CHANNELS), n_vpn), dtype=float)

    direct_vpns = 0
    twohop_vpns = 0

    for vpn_root, j in resolved.items():
        inc = in_to_vpn.get(vpn_root)
        if not inc:
            continue
        has_dir = False
        has_2h = False
        for pre, n_syn in inc.items():
            if pre in exported_roots:
                ch_i, sign = exported_roots[pre]
                w_direct[ch_i, j] += n_syn
                w_2hop_unsigned[ch_i, j] += n_syn
                w_2hop_signed[ch_i, j] += sign * n_syn
                has_dir = True
            if pre in out_from_exp:
                # 2-hop effective path weight: geometric mean of hop-1 and hop-2 synapse counts.
                pre_nt = neurons.get(pre, ("", "", "", ""))[2]
                pre_sign = NT_SIGN.get(pre_nt, 1.0)
                hop1 = out_from_exp[pre]
                hop1_s = out_from_exp_signed[pre]
                for ch_i, c1 in hop1.items():
                    w_2hop_unsigned[ch_i, j] += np.sqrt(c1 * n_syn)
                # Signed 2-hop: sign(hop1) * sign(hop2) * sqrt(|c1| * n_syn).
                w_2hop_signed[:, j] += pre_sign * np.sign(hop1_s) * np.sqrt(np.abs(hop1_s) * n_syn)
                has_2h = True
        if has_dir:
            direct_vpns += 1
        if has_dir or has_2h:
            twohop_vpns += 1

    def unit_cols(mat):
        norms = np.linalg.norm(mat, axis=0, keepdims=True)
        return np.where(norms > 0, mat / np.where(norms > 0, norms, 1.0), 0.0)

    return dict(
        direct_unsigned=unit_cols(w_direct),
        twohop_unsigned=unit_cols(w_2hop_unsigned),
        twohop_signed=unit_cols(w_2hop_signed),
        stats=dict(
            total_vpns=n_vpn,
            resolved_in_v783=len(resolved),
            exported_left_roots=len(exported_roots),
            vpns_with_direct_exported=direct_vpns,
            vpns_with_1or2hop_exported=twohop_vpns,
        ),
    )


def project_with_mix(x, pooling, mix, direct, relay, contacts):
    """Apply projection with an arbitrary 10 x N_vpn channel mix matrix."""
    pooled = x @ pooling
    inputs = np.maximum(0.0, np.einsum("ntv,tv->nv", pooled, mix))
    drive = inputs @ (direct + relay)
    h = drive @ normalize(np.sqrt(contacts))
    return np.maximum(h - 0.5 * h.mean(1, keepdims=True), 0.0)


def analyze(cache=CACHE):
    folder = Path("runs/visibility-001")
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

    x = sensory_inputs(folder)
    assert x.shape == (1200, 10, 721)

    built = build_channel_weights(cache, saved["vpn_ids"], convert)
    mix_arms = {
        "connectome_direct": built["direct_unsigned"],
        "connectome_2hop_unsigned": built["twohop_unsigned"],
        "connectome_2hop_signed": built["twohop_signed"],
    }
    for seed in MIXES:
        mix_arms[f"random_{seed}"] = saved[f"mix_{seed}"]

    scores = {}
    for field_name, pool in (("disk_matched", disk * common[None, :]), ("native_matched", native * common[None, :])):
        scores[field_name] = {}
        for arm_name, mix in mix_arms.items():
            z = project_with_mix(x, pool, mix, saved["direct"], saved["relay"], saved["contacts"])
            ev = evaluate(z)
            ev["active_vpns_with_weights"] = int(((pool.sum(0) > 0) & (np.linalg.norm(mix, axis=0) > 0)).sum())
            ev["sensory_pass"] = bool(ev["position"] >= 0.70 and ev["direction"] >= 0.70)
            scores[field_name][arm_name] = ev

    # Compare connectome_2hop_signed & unsigned on native_matched against the 70% gate.
    native_conn_pass = {
        k: scores["native_matched"][k]["sensory_pass"]
        for k in ("connectome_direct", "connectome_2hop_unsigned", "connectome_2hop_signed")
    }
    return dict(
        channels=list(CHANNELS),
        coverage=built["stats"],
        matched_fields=int(common.sum()),
        scores=scores,
        native_connectome_pass=native_conn_pass,
    ), built


def render_readme(summary):
    cov = summary["coverage"]
    lines = [
        "# Visual → MB Pass 2 · Connectome-Derived FlyVis Channel Weights",
        "",
        "[Results](summary.json) · [Weights](weights.npz) · [Manifest](study.json)",
        "",
        f"Resolved `{cov['resolved_in_v783']}/{cov['total_vpns']}` VPNs in FlyWire v783 (`{cov['exported_left_roots']}` left-side roots across the 10 exported FlyVis types `{', '.join(summary['channels'])}`).  ",
        f"Direct `>= 5`-contact edges reach `{cov['vpns_with_direct_exported']}` VPNs; 1+2-hop optic-lobe paths reach **`{cov['vpns_with_1or2hop_exported']}`** VPNs (`{summary['matched_fields']}` matched native/disk fields).",
        "",
        "| Field pooling | Channel weights | Active VPNs | Active KCs | Position | Direction | Speed | Sensory pass (>=70% pos & dir) |",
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
        "Run `python -m vision.connectome_projection --verify` with `.cache/visual-002` and `runs/visibility-001`.",
    ])
    return "\n".join(lines) + "\n"


def main(verify=False):
    summary, built = analyze(CACHE)
    if verify:
        archived = json.loads((OUT / "summary.json").read_text())
        assert archived == summary, "Connectome projection summary mismatch"
        return summary
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "study.json", dict(
        pass_name="visual-mb-pass-2",
        projection_sha=sha(REFERENCE),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(OUT / "summary.json", summary)
    np.savez_compressed(
        OUT / "weights.npz",
        direct_unsigned=built["direct_unsigned"],
        twohop_unsigned=built["twohop_unsigned"],
        twohop_signed=built["twohop_signed"],
    )
    (OUT / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    out = main("--verify" in sys.argv)
    print(json.dumps(dict(coverage=out["coverage"], native=out["scores"]["native_matched"]), indent=2))
