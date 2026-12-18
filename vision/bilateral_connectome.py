"""True bilateral two-eye FlyVis-24 connectome vision + per-DN direct visual drives.

Builds and verifies strictly causal, pixels-only FlyWire FAFB v783 visual pathways:
  1. Right-eye direct 1-hop `FlyVis-24 -> right VPN -> right LVIN/direct -> 148 right KCg-d`
     weights (NT-signed via FlyWire `top_nt`: ACh=+1, GABA=-1, Glut=-1), with optic-column
     spatial pooling from `column_assignment.csv.gz` (`(p, q)` mapped cleanly onto the
     721-column FlyVis hex grid `(u, v) = (-q, q - p)`) and horizontal image mirroring
     (`frame[..., ::-1]`) for the right eye viewing the fronto-parallel monitor.
  2. Distinct per-DN direct `FlyVis-24 -> ipsilateral VPN -> DN` visual projection drives
     for all 4 real FlyWire v783 descending neurons (`DNp42_L`, `DNg13_L`, `DNa03_R`,
     `DNa02_R`), using each VPN's actual FlyWire v783 presynaptic optic columns and
     NT-signed synapses (`ACh=+1, GABA=-1, Glut=-1`).
  3. Exact FlyWire FAFB v783 `295 bilateral KCg-d (147 left + 148 right) -> 8 bilateral
     visual MBONs` (`MBON05_R, MBON35_L, MBON27_L, MBON32_L, MBON05_L, MBON27_R, MBON32_R,
     MBON09_R`) synapse matrix.

Strictly causal, pixels-only: zero chart timestamps, zero lane-to-key hardwiring,
zero blank subtraction inside the visual stack.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from behavior.lanes import PHASES, events, movie
from behavior.screens import sha, write
from vision import fafb_audit as fafb
from vision.full_connectome_projection import (
    PROBE_CACHE,
    nt_sign,
    project_full,
    signed_kc_weights,
    unit_cols,
)
from vision.projection import evaluate, normalize
from vision.registration import CACHE, COLUMN_SHA

OUT = Path("results/bilateral-vision-001")
RUN_OUT = Path("runs/bio-lanes-bilateral-001")
PRIOR_LEFT_RUNS = Path("runs/bio-lanes-001")
V2_WEIGHTS = Path("results/visual-connectome-002/weights.npz")
LANE_SEEDS = (7201, 7202, 7203)
BATCH = 32

# Exact FlyWire FAFB v783 root IDs for the 4 unified single-fly descending neurons.
DN_SPECS = (
    ("DNp42_L", "720575940618594022", "left"),
    ("DNg13_L", "720575940616471052", "left"),
    ("DNa03_R", "720575940630085583", "right"),
    ("DNa02_R", "720575940604737708", "right"),
)
DN_ORDER = tuple(spec[0] for spec in DN_SPECS)

# Exact FlyWire FAFB v783 root IDs for the 8 bilateral visual MBONs.
# Note: MBON09_R is a 2-cell type in FAFB v783 (720575940630864847: 77/148 R-KCs, 519 syn;
# 720575940610964946: 63/148 R-KCs, 428 syn). The primary 8-row matrix uses the stronger
# visual-KC cell (720575940630864847) for 1-to-1 single-neuron identity, while we also
# archive the full 9-neuron matrix and the MBON09_R-pooled 8-row matrix in weights_bilateral.npz.
MBON_SPECS = (
    ("MBON05_R", "720575940630496374", "MBON05", "right"),
    ("MBON35_L", "720575940637902938", "MBON35", "left"),
    ("MBON27_L", "720575940622979277", "MBON27", "left"),
    ("MBON32_L", "720575940609959637", "MBON32", "left"),
    ("MBON05_L", "720575940621164720", "MBON05", "left"),
    ("MBON27_R", "720575940618249797", "MBON27", "right"),
    ("MBON32_R", "720575940638526278", "MBON32", "right"),
    ("MBON09_R", "720575940630864847", "MBON09", "right"),
)
MBON09_R_SISTER = ("MBON09_R_b", "720575940610964946", "MBON09", "right")
MBON_ORDER = tuple(spec[0] for spec in MBON_SPECS)

# Canonical 721-column FlyVis hex grid coordinates (u, v) and Cartesian projections.
FLYVIS_UV = tuple(
    (u, v)
    for u in range(-15, 16)
    for v in range(max(-15, -15 - u), min(15, 15 - u) + 1)
)
_FLYVIS_UV_ARR = np.asarray(FLYVIS_UV, dtype=np.float64)
_FLYVIS_CART = np.stack(
    [_FLYVIS_UV_ARR[:, 1], -(_FLYVIS_UV_ARR[:, 0] + 0.5 * _FLYVIS_UV_ARR[:, 1])],
    axis=1,
)
_FLYVIS_UV_LOOKUP = {pt: i for i, pt in enumerate(FLYVIS_UV)}


def load_flyvis24_types(v2_path=V2_WEIGHTS):
    """Load the exact 24 FlyVis cell type names from visual-connectome-002."""
    with np.load(v2_path) as w:
        types = tuple(str(t) for t in w["types"])
    if len(types) != 24:
        raise ValueError(f"Expected 24 FlyVis types in {v2_path}, got {len(types)}")
    return types


def load_optic_columns(cache=CACHE):
    """Load and SHA-verify FlyWire v783 `column_assignment.csv.gz` for both eyes."""
    name = "column_assignment.csv.gz"
    raw = fafb.verified(cache / name, fafb.ROOT + name, COLUMN_SHA)
    rows = csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf8")))
    col_pq = {}
    counts = Counter()
    unique_pq = {"left": set(), "right": set()}
    for row in rows:
        hemi = row["hemisphere"]
        pq = (int(row["p"]), int(row["q"]))
        col_pq[row["root_id"]] = (pq[0], pq[1], hemi)
        counts[hemi] += 1
        if hemi in unique_pq:
            unique_pq[hemi].add(pq)
    stats = dict(
        columns_sha256=COLUMN_SHA,
        left_neurons=int(counts["left"]),
        right_neurons=int(counts["right"]),
        left_unique_columns=len(unique_pq["left"]),
        right_unique_columns=len(unique_pq["right"]),
        left_exact_hex_matches=sum((-q, q - p) in _FLYVIS_UV_LOOKUP for p, q in unique_pq["left"]),
        right_exact_hex_matches=sum((-q, q - p) in _FLYVIS_UV_LOOKUP for p, q in unique_pq["right"]),
    )
    return col_pq, stats


def map_pq_to_flyvis_index(p, q):
    """Map FlyWire optic column `(p, q)` onto the 721-column FlyVis hex grid `(u, v)`.

    Uses the exact zero-parameter hex-lattice isomorphism `(u, v) = (-q, q - p)` where
    `v = q - p` aligns with the anterior-posterior horizontal axis and `-(u + v/2) = (p + q)/2`
    aligns with the dorsal-ventral vertical axis (matching 699/785 left and 704/796 right
    columns identically). Outer-rim columns (`max(|p|, |q|, |q - p|) > 15`) snap to their
    nearest boundary FlyVis hex receptor in Cartesian hex coordinates.
    """
    exact = _FLYVIS_UV_LOOKUP.get((-q, q - p))
    if exact is not None:
        return exact
    xc = float(q - p)
    yc = 0.5 * float(p + q)
    d2 = (_FLYVIS_CART[:, 0] - xc) ** 2 + (_FLYVIS_CART[:, 1] - yc) ** 2
    return int(np.argmin(d2))


def build_column_pooling(vpn_ids, side, inc_vpn, inc_optic, col_pq):
    """Pool each VPN's presynaptic FlyWire v783 optic columns (1-hop + 2-hop) onto FlyVis-721.

    For presynaptic neurons directly listed in `column_assignment.csv.gz` (1-hop), adds
    `syn_count` directly to that column. For presynaptic optic interneurons not listed in
    `column_assignment.csv.gz` (e.g. `Tm16`, `TmY5a`, `TmY10`, `Tm5a/b/c`), propagates
    column weights across their presynaptic `column_assignment` inputs proportional to
    incoming synapse fraction (`n1 * n2 / sum_n2`). Each nonzero VPN column is L1-normalized.
    """
    pool = np.zeros((len(FLYVIS_UV), len(vpn_ids)), dtype=np.float64)
    col_counts = []
    hop1_vpns = 0
    hop2_only_vpns = 0
    for j, vpn in enumerate(vpn_ids):
        cw = Counter()
        has_hop1 = False
        for pre, n1 in inc_vpn.get(vpn, {}).items():
            rec = col_pq.get(pre)
            if rec is not None and rec[2] == side:
                cw[(rec[0], rec[1])] += float(n1)
                has_hop1 = True
            elif pre in inc_optic:
                inc2 = inc_optic[pre]
                tot = sum(
                    n2
                    for p2, n2 in inc2.items()
                    if (p2_rec := col_pq.get(p2)) is not None and p2_rec[2] == side
                )
                if tot > 0:
                    scale = float(n1) / float(tot)
                    for p2, n2 in inc2.items():
                        p2_rec = col_pq.get(p2)
                        if p2_rec is not None and p2_rec[2] == side:
                            cw[(p2_rec[0], p2_rec[1])] += scale * float(n2)
        if has_hop1:
            hop1_vpns += 1
        elif cw:
            hop2_only_vpns += 1
        col_counts.append(len(cw))
        for (p, q), weight in cw.items():
            pool[map_pq_to_flyvis_index(p, q), j] += weight
    return normalize(pool), dict(
        total_vpns=len(vpn_ids),
        vpns_with_columns=int(sum(c > 0 for c in col_counts)),
        hop1_vpns=int(hop1_vpns),
        hop2_only_vpns=int(hop2_only_vpns),
        median_columns=float(np.median([c for c in col_counts if c > 0])) if any(col_counts) else 0.0,
    )


def _read_incoming_multi(cache, targets):
    """Single streaming pass over verified filtered FlyWire v783 edges (`>= 5` contacts)."""
    return fafb.read_incoming(cache, targets, True)


def build_bilateral_connectome(cache=CACHE, v2_path=V2_WEIGHTS):
    """Extract all right-eye KCg-d, per-DN direct FlyVis-24, and bilateral KC->MBON matrices."""
    fv24 = load_flyvis24_types(v2_path)
    fv24_idx = {t: i for i, t in enumerate(fv24)}
    neurons = fafb.annotations(cache)
    col_pq, col_stats = load_optic_columns(cache)

    # Left KCg-d ordering matches revision.csv / results/projection-001/states.npz / bio-lanes-001.
    with (cache / "revision.csv").open("r", encoding="utf8", newline="") as f:
        kc_left_ids = tuple(next(csv.reader(f))[1:])
    if len(kc_left_ids) != 147:
        raise ValueError(f"Expected 147 left KCg-d IDs in revision.csv, got {len(kc_left_ids)}")

    # Right KCg-d ordering: all 148 FlyWire v783 ("KCg-d", "right") neurons sorted by root_id.
    kc_right_ids = tuple(sorted(r for r, v in neurons.items() if v[:2] == ("KCg-d", "right")))
    if len(kc_right_ids) != 148:
        raise ValueError(f"Expected 148 right KCg-d IDs in neurons.tsv, got {len(kc_right_ids)}")

    kc_bilateral_ids = kc_left_ids + kc_right_ids
    kc_bi_idx = {rid: i for i, rid in enumerate(kc_bilateral_ids)}
    kc_r_idx = {rid: i for i, rid in enumerate(kc_right_ids)}

    # Verify exact identities of the 4 DNs and 8 (+1 sister) bilateral visual MBONs.
    for dname, drid, dside in DN_SPECS:
        rec = neurons.get(drid)
        if rec is None or rec[1] != dside or rec[3] != "descending":
            raise ValueError(f"DN identity mismatch for {dname} ({drid}): {rec}")

    mbon9_specs = MBON_SPECS + (MBON09_R_SISTER,)
    for mname, mrid, mtype, mside in mbon9_specs:
        rec = neurons.get(mrid)
        if rec is None or rec[:2] != (mtype, mside):
            raise ValueError(f"MBON identity mismatch for {mname} ({mrid}): {rec}")

    # Pass 1: incoming edges to right KCg-d, 4 DNs, and all 9 MBONs.
    pass1_targets = (
        set(kc_right_ids)
        | {spec[1] for spec in DN_SPECS}
        | {spec[1] for spec in mbon9_specs}
    )
    inc1 = _read_incoming_multi(cache, pass1_targets)

    # --- 1. Bilateral 295 KCg-d -> 8 (+1 sister) visual MBONs ---
    kc_to_mbon_all9 = np.zeros((9, 295), dtype=np.int32)
    mbon_to_mbon = np.zeros((8, 8), dtype=np.int32)
    mbon8_idx_by_root = {spec[1]: i for i, spec in enumerate(MBON_SPECS)}
    for i, (_mname, mrid, _mtype, _mside) in enumerate(mbon9_specs):
        for pre, n_syn in inc1[mrid].items():
            if pre in kc_bi_idx:
                kc_to_mbon_all9[i, kc_bi_idx[pre]] = int(n_syn)
            if i < 8 and pre in mbon8_idx_by_root:
                mbon_to_mbon[mbon8_idx_by_root[pre], i] = int(n_syn)

    kc_to_mbon = kc_to_mbon_all9[:8].copy()
    kc_to_mbon_pooled_mbon09 = kc_to_mbon.copy()
    kc_to_mbon_pooled_mbon09[7] += kc_to_mbon_all9[8]

    # --- 2. Right-eye KCg-d circuit: direct right VPNs + right LVIN relays ---
    r_direct_vpns = set()
    r_cand_lvins = set()
    for kc in kc_right_ids:
        for pre in inc1[kc]:
            ct, side, _nt, sc = neurons.get(pre, ("", "", "", ""))
            if sc == "visual_projection" and side == "right":
                r_direct_vpns.add(pre)
            elif (
                sc == "central"
                and side == "right"
                and ct not in ("APL", "DPM")
                and not ct.startswith(("KC", "MBON", "PAM", "PPL"))
            ):
                r_cand_lvins.add(pre)

    # Pass 2: incoming edges to candidate right LVINs to confirm right VPN -> LVIN links.
    inc_lvin = _read_incoming_multi(cache, r_cand_lvins)
    r_lvins = set()
    r_relay_vpns = set()
    lvin_from_vpn = defaultdict(Counter)
    for cand in r_cand_lvins:
        for pre, n_syn in inc_lvin[cand].items():
            _ct, side, _nt, sc = neurons.get(pre, ("", "", "", ""))
            if sc == "visual_projection" and side == "right":
                lvin_from_vpn[cand][pre] += int(n_syn)
                r_relay_vpns.add(pre)
        if lvin_from_vpn[cand]:
            r_lvins.add(cand)

    vpn_right_ids = tuple(sorted(r_direct_vpns | r_relay_vpns))
    source_right_ids = tuple(sorted(r_direct_vpns | r_lvins))
    vpn_r_idx = {r: i for i, r in enumerate(vpn_right_ids)}
    src_r_idx = {r: i for i, r in enumerate(source_right_ids)}

    direct_right = np.zeros((len(vpn_right_ids), len(source_right_ids)), dtype=np.float64)
    relay_raw_right = np.zeros((len(vpn_right_ids), len(source_right_ids)), dtype=np.float64)
    for vpn in r_direct_vpns:
        direct_right[vpn_r_idx[vpn], src_r_idx[vpn]] = 1.0
    for lvin in r_lvins:
        for vpn, n_syn in lvin_from_vpn[lvin].items():
            relay_raw_right[vpn_r_idx[vpn], src_r_idx[lvin]] = float(n_syn)
    relay_right = normalize(np.sqrt(relay_raw_right))

    contacts_right = np.zeros((len(source_right_ids), len(kc_right_ids)), dtype=np.float64)
    for kc in kc_right_ids:
        for pre, n_syn in inc1[kc].items():
            if pre in src_r_idx:
                contacts_right[src_r_idx[pre], kc_r_idx[kc]] = float(n_syn)

    source_nt_signs_right = np.asarray(
        [nt_sign(neurons[s][2]) for s in source_right_ids], dtype=np.float64
    )
    kc_weights_right = signed_kc_weights(contacts_right, source_nt_signs_right)
    proj_to_kc_right = (direct_right + relay_right) @ kc_weights_right

    # --- 3. Per-DN direct ipsilateral visual_projection neurons ---
    dn_raw_vpns = {}
    all_dn_cand_vpns = set()
    for dname, drid, dside in DN_SPECS:
        found = {}
        for pre, n_syn in inc1[drid].items():
            ct, side, nt, sc = neurons.get(pre, ("", "", "", ""))
            if sc == "visual_projection" and side == dside:
                found[pre] = dict(root_id=pre, cell_type=ct, side=side, top_nt=nt, syn_to_dn=int(n_syn))
                all_dn_cand_vpns.add(pre)
        dn_raw_vpns[dname] = found

    # Pass 3: incoming edges to all right KCg-d VPNs + all candidate DN VPNs.
    pass3_targets = set(vpn_right_ids) | all_dn_cand_vpns
    inc_vpn = _read_incoming_multi(cache, pass3_targets)

    # Pass 4: incoming edges to presynaptic optic interneurons for 2-hop column pooling.
    optic_targets = set()
    for vpn in pass3_targets:
        vside = neurons[vpn][1]
        for pre in inc_vpn[vpn]:
            _ct, pside, _nt, psc = neurons.get(pre, ("", "", "", ""))
            if pside == vside and psc == "optic" and pre not in col_pq:
                optic_targets.add(pre)
    inc_optic = _read_incoming_multi(cache, optic_targets)

    def _build_ch_matrices(vpn_list, side):
        w_u = np.zeros((len(fv24), len(vpn_list)), dtype=np.float64)
        w_s = np.zeros((len(fv24), len(vpn_list)), dtype=np.float64)
        for j, vpn in enumerate(vpn_list):
            for pre, n_syn in inc_vpn[vpn].items():
                ct, pside, nt, _sc = neurons.get(pre, ("", "", "", ""))
                if pside == side and ct in fv24_idx:
                    ti = fv24_idx[ct]
                    w_u[ti, j] += float(n_syn)
                    w_s[ti, j] += nt_sign(nt) * float(n_syn)
        return unit_cols(w_u), unit_cols(w_s), w_u, w_s

    ch_right_unsigned, ch_right_signed, ch_right_contacts_u, ch_right_contacts_s = _build_ch_matrices(
        vpn_right_ids, "right"
    )
    pooling_right, pool_right_stats = build_column_pooling(
        vpn_right_ids, "right", inc_vpn, inc_optic, col_pq
    )

    # Keep only DN ipsilateral VPNs with direct FlyVis-24 inputs (exact match to DNp42/DNg13/DNa03/DNa02 sets).
    dn_vpn_left_all = sorted(
        {r for d in ("DNp42_L", "DNg13_L") for r in dn_raw_vpns[d]}
    )
    dn_vpn_right_all = sorted(
        {r for d in ("DNa03_R", "DNa02_R") for r in dn_raw_vpns[d]}
    )
    _, _ch_l_tmp, ch_l_cu_tmp, _ = _build_ch_matrices(dn_vpn_left_all, "left")
    _, _ch_r_tmp, ch_r_cu_tmp, _ = _build_ch_matrices(dn_vpn_right_all, "right")
    dn_vpn_left_ids = tuple(
        v for j, v in enumerate(dn_vpn_left_all) if ch_l_cu_tmp[:, j].sum() > 0
    )
    dn_vpn_right_ids = tuple(
        v for j, v in enumerate(dn_vpn_right_all) if ch_r_cu_tmp[:, j].sum() > 0
    )

    ch_dn_left_u, ch_dn_left_s, ch_dn_left_cu, _ = _build_ch_matrices(dn_vpn_left_ids, "left")
    ch_dn_right_u, ch_dn_right_s, ch_dn_right_cu, _ = _build_ch_matrices(dn_vpn_right_ids, "right")
    pooling_dn_left, pool_dn_left_stats = build_column_pooling(
        dn_vpn_left_ids, "left", inc_vpn, inc_optic, col_pq
    )
    pooling_dn_right, pool_dn_right_stats = build_column_pooling(
        dn_vpn_right_ids, "right", inc_vpn, inc_optic, col_pq
    )

    def _build_dn_proj(dn_names, vpn_list, ch_contacts_u):
        w_signed = np.zeros((len(vpn_list), len(dn_names)), dtype=np.float64)
        w_unsigned = np.zeros((len(vpn_list), len(dn_names)), dtype=np.float64)
        meta = {}
        for k, dname in enumerate(dn_names):
            entries = []
            for j, vpn in enumerate(vpn_list):
                info = dn_raw_vpns[dname].get(vpn)
                if info is None:
                    continue
                n_syn = float(info["syn_to_dn"])
                sgn = nt_sign(info["top_nt"])
                w_unsigned[j, k] = n_syn
                w_signed[j, k] = sgn * n_syn
                top_fv = {
                    fv24[ti]: int(ch_contacts_u[ti, j])
                    for ti in np.flatnonzero(ch_contacts_u[:, j] > 0)
                }
                entries.append(dict(
                    **info,
                    nt_sign=float(sgn),
                    flyvis24_contacts=int(ch_contacts_u[:, j].sum()),
                    flyvis24_by_type=top_fv,
                ))
            denom = w_unsigned[:, k].sum()
            if denom <= 0:
                raise ValueError(f"No FlyVis-24-driven direct VPNs found for {dname}")
            w_signed[:, k] /= denom
            w_unsigned[:, k] /= denom
            meta[dname] = dict(
                total_syn_to_dn=int(denom),
                net_signed_ratio=float(w_signed[:, k].sum()),
                vpn_types=sorted({e["cell_type"] for e in entries}),
                vpns=sorted(entries, key=lambda e: (-e["syn_to_dn"], e["root_id"])),
            )
        return w_signed, w_unsigned, meta

    dn_w_left_signed, dn_w_left_unsigned, dn_meta_left = _build_dn_proj(
        ("DNp42_L", "DNg13_L"), dn_vpn_left_ids, ch_dn_left_cu
    )
    dn_w_right_signed, dn_w_right_unsigned, dn_meta_right = _build_dn_proj(
        ("DNa03_R", "DNa02_R"), dn_vpn_right_ids, ch_dn_right_cu
    )

    mbon_summary = []
    for i, (mname, mrid, mtype, mside) in enumerate(MBON_SPECS):
        l_row = kc_to_mbon[i, :147]
        r_row = kc_to_mbon[i, 147:]
        mbon_summary.append(dict(
            name=mname,
            root_id=mrid,
            cell_type=mtype,
            side=mside,
            top_nt=neurons[mrid][2],
            left_kcs=int((l_row > 0).sum()),
            left_syn=int(l_row.sum()),
            right_kcs=int((r_row > 0).sum()),
            right_syn=int(r_row.sum()),
        ))
    sister_row = kc_to_mbon_all9[8, 147:]
    mbon09_sister_info = dict(
        name=MBON09_R_SISTER[0],
        root_id=MBON09_R_SISTER[1],
        cell_type=MBON09_R_SISTER[2],
        side=MBON09_R_SISTER[3],
        top_nt=neurons[MBON09_R_SISTER[1]][2],
        right_kcs=int((sister_row > 0).sum()),
        right_syn=int(sister_row.sum()),
    )

    right_stats = dict(
        kc_right_count=len(kc_right_ids),
        reachable_kc_right=int((contacts_right.sum(0) > 0).sum()),
        direct_vpns=len(r_direct_vpns),
        lvins=len(r_lvins),
        total_vpns=len(vpn_right_ids),
        total_sources=len(source_right_ids),
        vpns_with_flyvis24=int((ch_right_contacts_u.sum(0) > 0).sum()),
        active_vpns=int(((pooling_right.sum(0) > 0) & (np.linalg.norm(ch_right_signed, axis=0) > 0)).sum()),
        total_flyvis24_contacts=int(ch_right_contacts_u.sum()),
        source_nt_counts={k: int(v) for k, v in sorted(Counter(neurons[s][2] for s in source_right_ids).items())},
        column_pooling=pool_right_stats,
    )

    return dict(
        types=np.asarray(fv24),
        kc_left_ids=np.asarray(kc_left_ids),
        kc_right_ids=np.asarray(kc_right_ids),
        kc_bilateral_ids=np.asarray(kc_bilateral_ids),
        vpn_right_ids=np.asarray(vpn_right_ids),
        source_right_ids=np.asarray(source_right_ids),
        pooling_right=pooling_right,
        ch_right_signed=ch_right_signed,
        ch_right_unsigned=ch_right_unsigned,
        ch_right_contacts_unsigned=ch_right_contacts_u,
        ch_right_contacts_signed=ch_right_contacts_s,
        direct_right=direct_right,
        relay_right=relay_right,
        contacts_right=contacts_right,
        source_nt_signs_right=source_nt_signs_right,
        kc_weights_right=kc_weights_right,
        proj_to_kc_right=proj_to_kc_right,
        dn_order=np.asarray(DN_ORDER),
        dn_roots=np.asarray([spec[1] for spec in DN_SPECS]),
        dn_vpn_left_ids=np.asarray(dn_vpn_left_ids),
        dn_vpn_right_ids=np.asarray(dn_vpn_right_ids),
        pooling_dn_left=pooling_dn_left,
        pooling_dn_right=pooling_dn_right,
        ch_dn_left_signed=ch_dn_left_s,
        ch_dn_left_unsigned=ch_dn_left_u,
        ch_dn_right_signed=ch_dn_right_s,
        ch_dn_right_unsigned=ch_dn_right_u,
        dn_weights_left_signed=dn_w_left_signed,
        dn_weights_left_unsigned=dn_w_left_unsigned,
        dn_weights_right_signed=dn_w_right_signed,
        dn_weights_right_unsigned=dn_w_right_unsigned,
        mbon_names=np.asarray(MBON_ORDER),
        mbon_roots=np.asarray([spec[1] for spec in MBON_SPECS]),
        mbon_nts=np.asarray([neurons[spec[1]][2] for spec in MBON_SPECS]),
        kc_to_mbon=kc_to_mbon,
        mbon9_names=np.asarray([spec[0] for spec in mbon9_specs]),
        mbon9_roots=np.asarray([spec[1] for spec in mbon9_specs]),
        kc_to_mbon_all9=kc_to_mbon_all9,
        kc_to_mbon_pooled_mbon09=kc_to_mbon_pooled_mbon09,
        mbon_to_mbon=mbon_to_mbon,
        stats=dict(
            optic_columns=col_stats,
            right_eye_kc=right_stats,
            dn_direct={**dn_meta_left, **dn_meta_right},
            dn_pooling=dict(left=pool_dn_left_stats, right=pool_dn_right_stats),
            bilateral_mbons=mbon_summary,
            mbon09_r_sister=mbon09_sister_info,
        ),
    )


def save_weights(built, path=OUT / "weights_bilateral.npz"):
    """Save deterministic bilateral connectome arrays to compressed NPZ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in built.items() if k != "stats"}
    np.savez_compressed(path, **arrays)
    return path


def load_weights(path=OUT / "weights_bilateral.npz"):
    """Load saved bilateral connectome arrays from NPZ."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def evaluate_right_eye_probes(built, probe_cache=PROBE_CACHE):
    """Evaluate right-eye 148 KCg-d connectome on the 1,200 FlyVis-24 sensory probes."""
    with np.load(probe_cache) as p:
        cached_types = tuple(str(t) for t in p["types"])
        expected_types = tuple(str(t) for t in built["types"])
        if cached_types != expected_types:
            raise ValueError(f"Probe cache types mismatch: {cached_types} != {expected_types}")
        x = p["deviations"].astype(np.float64)

    arms = {}
    for arm_name, ch_w, signs in (
        ("direct_signed__kc_nt_signed", built["ch_right_signed"], built["source_nt_signs_right"]),
        ("direct_unsigned__kc_unsigned", built["ch_right_unsigned"], None),
    ):
        z = project_full(
            x,
            built["pooling_right"],
            ch_w,
            built["direct_right"],
            built["relay_right"],
            built["contacts_right"],
            signs,
        )
        ev = evaluate(z)
        ev["sensory_pass"] = bool(
            ev["position"] >= 0.70 and ev["direction"] >= 0.70 and ev["speed"] >= 0.70
        )
        arms[arm_name] = ev
    return dict(probe_cache_sha256=sha(probe_cache), arms=arms)


class BilateralOpticsGPU:
    """Fast GPU CUDAGraph runner for bilateral two-eye FlyVis-24 vision + 4-DN drives."""

    def __init__(self, weights):
        import torch
        from vision.frontend import Vision

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for bilateral FlyVis-24 rendering")

        self.torch = torch
        self.weights = weights
        self.types = tuple(str(t) for t in weights["types"])
        self.v = v = Vision()
        n = v.net
        p = n._param_api()
        src, dst = n._source_indices.flatten(), n._target_indices.flatten()
        self.w = torch.sparse_coo_tensor(
            torch.stack([dst, src]),
            p.edges.weight.flatten(),
            (n.n_nodes, n.n_nodes),
        ).coalesce().to_sparse_csr()
        dev = self.w.device

        nodes = n.connectome.nodes
        names = nodes.type[:].astype(str)
        u_c, v_c = nodes.u[:], nodes.v[:]
        indexes = []
        for tname in self.types:
            lookup = {(int(u_c[k]), int(v_c[k])): int(k) for k in np.flatnonzero(names == tname)}
            indexes.append([lookup[pt] for pt in FLYVIS_UV])
        self.type_index = torch.tensor(indexes, dtype=torch.long, device=dev)

        self.v0 = v.state.nodes.activity[0].clone().to(dev)
        self.state = self.v0.clone()
        self.bias = p.nodes.bias.flatten()
        self.factor = 1.0 / p.nodes.time_const.flatten().clamp(min=0.005)
        self.input = torch.zeros(BATCH, 721, device=dev)
        self.external = torch.zeros(BATCH, n.n_nodes, device=dev)
        self.idx = torch.as_tensor(n.stimulus.input_index, dtype=torch.long, device=dev)

        # Right-eye KCg-d projection tensors on GPU.
        self.pool_r = torch.as_tensor(weights["pooling_right"], dtype=torch.float32, device=dev)
        self.ch_r = torch.as_tensor(weights["ch_right_signed"], dtype=torch.float32, device=dev)
        self.proj_kc_r = torch.as_tensor(weights["proj_to_kc_right"], dtype=torch.float32, device=dev)

        # Per-DN direct visual projection tensors on GPU (NT-signed VPN->DN).
        self.pool_dn_l = torch.as_tensor(weights["pooling_dn_left"], dtype=torch.float32, device=dev)
        self.ch_dn_l = torch.as_tensor(weights["ch_dn_left_signed"], dtype=torch.float32, device=dev)
        self.w_dn_l = torch.as_tensor(weights["dn_weights_left_signed"], dtype=torch.float32, device=dev)

        self.pool_dn_r = torch.as_tensor(weights["pooling_dn_right"], dtype=torch.float32, device=dev)
        self.ch_dn_r = torch.as_tensor(weights["ch_dn_right_signed"], dtype=torch.float32, device=dev)
        self.w_dn_r = torch.as_tensor(weights["dn_weights_right_signed"], dtype=torch.float32, device=dev)

        # Capture CUDAGraph for 32-frame stepping.
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._chunk()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.result = self._chunk()
        self.state.copy_(self.v0)

        # Exact uniform 0.5-grey steady-state equilibrium across all 24 FlyVis types.
        with torch.no_grad():
            grey_eye = self.eye(np.full((64, 416, 416), 0.5, dtype=np.float32))
            self.state.copy_(self.v0)
            for chunk in grey_eye.split(BATCH):
                self.input.copy_(chunk)
                self.graph.replay()
            self.grey = self.result[-1].clone()
            self.state.copy_(self.v0)

    def _chunk(self):
        torch = self.torch
        self.external[:, self.idx] = self.input[:, None, :]
        a = self.state
        out = []
        for stim in self.external.unbind():
            currents = torch.mv(self.w, torch.relu(a))
            a = a + self.factor * (-a + self.bias + currents + stim) * 0.005
            out.append(a[self.type_index])
        self.state.copy_(a)
        return torch.stack(out)

    def eye(self, frames):
        torch = self.torch
        with torch.no_grad():
            return self.v.eye(
                torch.as_tensor(frames, dtype=torch.float32, device=self.w.device)[None]
            )[0, :, 0]

    def _encode_bank(self, bank, *, mirror=False):
        torch = self.torch
        chunks = []
        for i in range(0, len(bank), 64):
            arr = bank[i : i + 64]
            if mirror:
                arr = np.ascontiguousarray(arr[..., ::-1])
            chunks.append(self.eye(arr))
        return torch.cat(chunks)

    def stream_bilateral(self, bank, ids):
        """Stream a 4-lane Raster causally through both eyes -> `(kc_right[T, 148], dn4[T, 4])`."""
        torch = self.torch
        with torch.no_grad():
            n = len(ids)
            padded = np.pad(ids, (0, (-n) % BATCH))
            padded_t = torch.as_tensor(padded, dtype=torch.long, device=self.w.device)

            # Pass A: Left eye (unmirrored) -> [DNp42_L, DNg13_L].
            self.state.copy_(self.v0)
            eye_l = self._encode_bank(bank, mirror=False)
            inputs_l = eye_l[padded_t]
            dn_left_chunks = []
            for start in range(0, len(inputs_l), 1024):
                outputs = []
                for chunk in inputs_l[start : start + 1024].split(BATCH):
                    self.input.copy_(chunk)
                    self.graph.replay()
                    outputs.append(self.result.clone())
                activity = torch.cat(outputs) - self.grey
                pooled = torch.matmul(activity, self.pool_dn_l)
                vpn = (pooled * self.ch_dn_l.unsqueeze(0)).sum(1).relu()
                dn_l = torch.matmul(vpn, self.w_dn_l)
                dn_left_chunks.append(dn_l.cpu().numpy())

            # Pass B: Right eye (horizontally mirrored `bank[..., ::-1]`) -> kc_right (148) + [DNa03_R, DNa02_R].
            self.state.copy_(self.v0)
            eye_r = self._encode_bank(bank, mirror=True)
            inputs_r = eye_r[padded_t]
            kc_r_chunks = []
            dn_right_chunks = []
            for start in range(0, len(inputs_r), 1024):
                outputs = []
                for chunk in inputs_r[start : start + 1024].split(BATCH):
                    self.input.copy_(chunk)
                    self.graph.replay()
                    outputs.append(self.result.clone())
                activity = torch.cat(outputs) - self.grey
                pooled_kc = torch.matmul(activity, self.pool_r)
                vpn_kc = (pooled_kc * self.ch_r.unsqueeze(0)).sum(1).relu()
                kc_r = torch.matmul(vpn_kc, self.proj_kc_r).relu()
                kc_r_chunks.append(kc_r.cpu().numpy())

                pooled_dn = torch.matmul(activity, self.pool_dn_r)
                vpn_dn = (pooled_dn * self.ch_dn_r.unsqueeze(0)).sum(1).relu()
                dn_r = torch.matmul(vpn_dn, self.w_dn_r)
                dn_right_chunks.append(dn_r.cpu().numpy())

            kc_right = np.concatenate(kc_r_chunks)[:n].astype(np.float32)
            dn4 = np.concatenate(
                [np.concatenate(dn_left_chunks)[:n], np.concatenate(dn_right_chunks)[:n]],
                axis=1,
            ).astype(np.float32)
            return kc_right, dn4


def render_all(
    weights,
    *,
    out=RUN_OUT,
    prior_left=PRIOR_LEFT_RUNS,
    seeds=LANE_SEEDS,
    phases=PHASES,
):
    """Render all 3 seeds x 5 phases on CUDA GPU into `runs/bio-lanes-bilateral-001/`."""
    out.mkdir(parents=True, exist_ok=True)
    optics = None
    t0 = time.perf_counter()
    stream_summary = {}

    for seed in seeds:
        for phase in phases:
            bank, ids, targets = movie(seed, phase)
            digest = bank.digest(ids)
            prior_meta_path = prior_left / f"{seed}_{phase}.json"
            if not prior_meta_path.exists():
                raise FileNotFoundError(f"Expected prior left-eye metadata at {prior_meta_path}")
            prior_meta = json.loads(prior_meta_path.read_text(encoding="utf8"))
            if prior_meta["pixels"] != digest:
                raise ValueError(f"Pixel digest mismatch vs {prior_meta_path}")

            kc_r_path = out / f"{seed}_{phase}_kc_right.npy"
            dn4_path = out / f"{seed}_{phase}_dn4.npy"
            meta_path = out / f"{seed}_{phase}.json"

            if kc_r_path.exists() and dn4_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf8"))
                if (
                    meta["pixels"] == digest
                    and meta["files"]["kc_right"] == sha(kc_r_path)
                    and meta["files"]["dn4"] == sha(dn4_path)
                ):
                    kc_r = np.load(kc_r_path, mmap_mode="r")
                    dn4 = np.load(dn4_path, mmap_mode="r")
                else:
                    raise ValueError(f"Checksum or pixel digest mismatch in {meta_path}")
            else:
                if optics is None:
                    optics = BilateralOpticsGPU(weights)
                kc_r, dn4 = optics.stream_bilateral(bank, ids)
                if kc_r.shape != (len(ids), 148) or dn4.shape != (len(ids), 4):
                    raise ValueError(f"Unexpected output shapes: kc_r={kc_r.shape}, dn4={dn4.shape}")
                if not (np.isfinite(kc_r).all() and np.isfinite(dn4).all()):
                    raise ValueError(f"Non-finite output in {seed}_{phase}")
                np.save(kc_r_path, kc_r)
                np.save(dn4_path, dn4)
                write(
                    meta_path,
                    dict(
                        seed=int(seed),
                        phase=phase,
                        frames=int(len(ids)),
                        notes_per_key=[int(len(t)) for t in targets],
                        pixels=digest,
                        prior_left_pixels_match=True,
                        prior_left_kc_sha256=prior_meta["files"]["kc"],
                        right_eye_mirrored=True,
                        kc_right_count=148,
                        dn_order=list(DN_ORDER),
                        dn_roots=[spec[1] for spec in DN_SPECS],
                        dn_sign_mode="nt_signed",
                        files=dict(kc_right=sha(kc_r_path), dn4=sha(dn4_path)),
                    ),
                )

            stream_summary[f"{seed}_{phase}"] = dict(
                frames=int(len(ids)),
                kc_right_p95=float(np.percentile(kc_r, 95)),
                kc_right_max=float(np.max(kc_r)),
                dn4_mean=[round(float(v), 6) for v in np.mean(dn4, axis=0)],
                dn4_p05=[round(float(v), 6) for v in np.percentile(dn4, 5, axis=0)],
                dn4_p95=[round(float(v), 6) for v in np.percentile(dn4, 95, axis=0)],
            )
            print(
                f"Bilateral {seed}_{phase}: {len(ids)} frames, "
                f"kc_r_p95={stream_summary[f'{seed}_{phase}']['kc_right_p95']:.4f}, "
                f"dn4_p05={stream_summary[f'{seed}_{phase}']['dn4_p05']}, "
                f"dn4_p95={stream_summary[f'{seed}_{phase}']['dn4_p95']}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"All 15 bilateral streams ready in {elapsed:.1f}s", flush=True)
    return stream_summary


def verify_rendered_streams(out=RUN_OUT, prior_left=PRIOR_LEFT_RUNS, seeds=LANE_SEEDS, phases=PHASES):
    """Verify SHA-256 checksums, shapes, finiteness, and pixel digest match for all 15 streams."""
    checked = {}
    for seed in seeds:
        for phase in phases:
            bank, ids, _ = movie(seed, phase)
            digest = bank.digest(ids)
            prior_meta = json.loads((prior_left / f"{seed}_{phase}.json").read_text(encoding="utf8"))
            meta_path = out / f"{seed}_{phase}.json"
            kc_r_path = out / f"{seed}_{phase}_kc_right.npy"
            dn4_path = out / f"{seed}_{phase}_dn4.npy"
            meta = json.loads(meta_path.read_text(encoding="utf8"))
            assert meta["pixels"] == digest, f"Pixel digest mismatch in {meta_path}"
            assert prior_meta["pixels"] == digest, f"Prior left pixel digest mismatch for {seed}_{phase}"
            assert meta["files"]["kc_right"] == sha(kc_r_path), f"kc_right SHA mismatch for {seed}_{phase}"
            assert meta["files"]["dn4"] == sha(dn4_path), f"dn4 SHA mismatch for {seed}_{phase}"
            kc_r = np.load(kc_r_path, mmap_mode="r")
            dn4 = np.load(dn4_path, mmap_mode="r")
            assert kc_r.shape == (len(ids), 148) and kc_r.dtype == np.float32
            assert dn4.shape == (len(ids), 4) and dn4.dtype == np.float32
            assert np.isfinite(kc_r).all() and np.isfinite(dn4).all()
            checked[f"{seed}_{phase}"] = dict(
                frames=int(len(ids)),
                kc_right_sha256=meta["files"]["kc_right"],
                dn4_sha256=meta["files"]["dn4"],
            )
    return checked


def evaluate_4lane_decode(kc_left, kc_right, ev_list, *, ridge=10.0):
    """5-fold linear ridge 4-lane decode on `kc_left (147)`, `kc_right (148)`, and `295` bilateral."""
    y = np.asarray([lanes[0] for _f, lanes in ev_list], dtype=np.int64)
    kc_bi = np.hstack([kc_left, kc_right])

    def _cv_ridge(feats):
        accs = []
        for fold in range(5):
            test = (np.arange(len(y)) % 5) == fold
            train = ~test
            mu = feats[train].mean(axis=0, keepdims=True)
            sd = feats[train].std(axis=0, keepdims=True) + 1e-6
            xtr = (feats[train] - mu) / sd
            xte = (feats[test] - mu) / sd
            ytr = np.eye(4, dtype=np.float64)[y[train]]
            w = np.linalg.solve(xtr.T @ xtr + ridge * np.eye(xtr.shape[1]), xtr.T @ ytr)
            pred = (xte @ w).argmax(axis=1)
            accs.append(float((pred == y[test]).mean()))
        return dict(mean=float(np.mean(accs)), folds=[round(a, 6) for a in accs])

    results = {}
    for label, mat in (
        ("kc_left_147", kc_left),
        ("kc_right_148", kc_right),
        ("kc_bilateral_295", kc_bi),
    ):
        hit_win = np.stack([mat[f - 10 : f + 11].mean(axis=0) for f, _ in ev_list]).astype(np.float64)
        at_hit = np.stack([mat[f] for f, _ in ev_list]).astype(np.float64)
        early = np.stack([mat[f - 50] for f, _ in ev_list]).astype(np.float64)
        results[label] = dict(
            units=int(mat.shape[1]),
            active_units=int((mat.max(axis=0) > 1e-7).sum()),
            hit_window_pm10=_cv_ridge(hit_win),
            single_frame_t0=_cv_ridge(at_hit),
            single_frame_early_tm50=_cv_ridge(early),
        )
    return results


def evaluate_dn4_diagnostics(dn4, ev_list, *, tau_ad_s=0.25, dt_s=0.005):
    """Evaluate causal onset polarity & 4-lane visual contrast of all 4 per-DN direct drives."""
    n = len(dn4)
    busy = np.zeros(n, dtype=bool)
    for f, _ in ev_list:
        busy[max(0, f - 75) : min(n, f + 45)] = True

    q_ad = math.exp(-dt_s / tau_ad_s)
    report = {}
    for k, dname in enumerate(DN_ORDER):
        sig = np.asarray(dn4[:, k], dtype=np.float64)
        quiet = float(sig[~busy].mean()) if (~busy).any() else float(sig.mean())

        # Strictly causal exponential adaptation (identical to synapses/bio_fly_4dn.py).
        ad = sig[0]
        neg_onset = np.zeros(n, dtype=np.float64)
        pos_onset = np.zeros(n, dtype=np.float64)
        for t in range(n):
            val = sig[t]
            diff = ad - val
            if diff > 0.0:
                neg_onset[t] = diff
            else:
                pos_onset[t] = -diff
            ad = q_ad * ad + (1.0 - q_ad) * val

        # Peri-hit means by lane (`f - 10 .. f + 10`) and approach window (`f - 40 .. f + 10`).
        hit_raw_by_lane = []
        hit_delta_by_lane = []
        neg_onset_by_lane = []
        pos_onset_by_lane = []
        for lane in range(4):
            frames = [f for f, ls in ev_list if ls[0] == lane]
            hit_mean = float(np.mean([sig[f - 10 : f + 11].mean() for f in frames]))
            hit_raw_by_lane.append(round(hit_mean, 6))
            hit_delta_by_lane.append(round(hit_mean - quiet, 6))
            neg_onset_by_lane.append(round(float(np.mean([neg_onset[f - 10 : f + 11].max() for f in frames])), 6))
            pos_onset_by_lane.append(round(float(np.mean([pos_onset[f - 10 : f + 11].max() for f in frames])), 6))

        mean_neg = float(np.mean(neg_onset_by_lane))
        mean_pos = float(np.mean(pos_onset_by_lane))
        dominant_polarity = "negative_onset" if mean_neg >= mean_pos else "positive_onset"
        dom_by_lane = neg_onset_by_lane if dominant_polarity == "negative_onset" else pos_onset_by_lane
        min_lane = float(min(dom_by_lane))
        max_lane = float(max(dom_by_lane))
        contrast_ratio = float(max_lane / max(min_lane, 1e-9))

        report[dname] = dict(
            quiet_baseline=round(quiet, 6),
            p05=round(float(np.percentile(sig, 5)), 6),
            p95=round(float(np.percentile(sig, 95)), 6),
            hit_raw_by_lane=hit_raw_by_lane,
            hit_delta_vs_quiet_by_lane=hit_delta_by_lane,
            causal_neg_onset_peak_by_lane=neg_onset_by_lane,
            causal_pos_onset_peak_by_lane=pos_onset_by_lane,
            dominant_onset_polarity=dominant_polarity,
            dominant_onset_mean=round(max(mean_neg, mean_pos), 6),
            opposite_onset_mean=round(min(mean_neg, mean_pos), 6),
            lane_contrast_max_over_min=round(contrast_ratio, 3),
            all_lanes_same_hit_delta_sign=bool(
                all(d < 0 for d in hit_delta_by_lane) or all(d > 0 for d in hit_delta_by_lane)
            ),
        )
    return report


def render_readme(summary):
    """Render concise Markdown summary for `results/bilateral-vision-001/README.md`."""
    cols = summary["connectome"]["optic_columns"]
    rkc = summary["connectome"]["right_eye_kc"]
    pr = summary["right_eye_probes"]["arms"]["direct_signed__kc_nt_signed"]
    dec = summary["singles_7201_decode"]
    dn4 = summary["singles_7201_dn4"]
    mbons = summary["connectome"]["bilateral_mbons"]
    sis = summary["connectome"]["mbon09_r_sister"]

    lines = [
        "# Bilateral Two-Eye Vision & Per-DN Direct FlyVis-24 Drives (`bilateral-vision-001`)",
        "",
        "[Summary JSON](summary.json) · [Bilateral Weights](weights_bilateral.npz)",
        "",
        "Strictly causal, pixels-only FlyWire FAFB v783 bilateral visual stack (`147` left + `148` right = **`295` bilateral `KCg-d`**) plus distinct per-DN direct `FlyVis-24 -> VPN -> DN` projection drives for all 4 real descending neurons (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`). Zero chart timestamps, zero lane-to-key hardwiring, zero blank subtraction inside the visual stack.",
        "",
        "## 1. FlyWire FAFB v783 Optic Column Mapping & Right-Eye `KCg-d` Circuit",
        "",
        f"- **Optic columns (`column_assignment.csv.gz`)**: `{cols['left_neurons']:,}` left neurons (`{cols['left_unique_columns']}` unique `(p, q)` columns; `{cols['left_exact_hex_matches']}` exact 1-to-1 matches) and `{cols['right_neurons']:,}` right neurons (`{cols['right_unique_columns']}` unique `(p, q)` columns; `{cols['right_exact_hex_matches']}` exact 1-to-1 matches) mapped onto the 721-column FlyVis hex grid via the zero-parameter hex isomorphism `(u, v) = (-q, q - p)` (outer rim snapped to nearest boundary receptor).",
        f"- **Right-eye mirroring**: For the right eye viewing the fronto-parallel monitor, input frames are horizontally mirrored (`frame[..., ::-1]`) before FlyVis so anatomical anterior-posterior (`q - p`) coordinates match the left eye.",
        f"- **Right-eye `KCg-d` connectome**: `{rkc['total_vpns']}` right VPNs (`{rkc['direct_vpns']}` direct to right `KCg-d` + `{rkc['lvins']}` right LVIN relays; `{rkc['active_vpns']}` active with FlyVis-24 contacts & optic columns; `{rkc['total_flyvis24_contacts']:,}` direct FlyVis-24 contacts) projecting to **`{rkc['kc_right_count']}` right `KCg-d`** (`{rkc['reachable_kc_right']}/148` reachable; NT-signed `top_nt`: `{rkc['source_nt_counts']}`).",
        f"- **1,200 FlyVis-24 sensory probes (right eye, NT-signed)**: `active = {pr['active']}/148`, `position = {pr['position']*100:.1f}%`, `direction = {pr['direction']*100:.1f}%`, `speed = {pr['speed']*100:.1f}%` (`sensory_pass = {pr['sensory_pass']}`).",
        "",
        "## 2. 5-Fold Linear 4-Lane Decode on `7201_singles`",
        "",
        "| Population | Units (Active) | Hit Window (`t ± 10` frames) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("kc_left_147", "`kc_left` (147)"),
        ("kc_right_148", "`kc_right` (148)"),
        ("kc_bilateral_295", "**`bilateral` (295)**"),
    ):
        d = dec[key]
        lines.append(
            f"| {label} | {d['units']} ({d['active_units']}) | "
            f"{d['hit_window_pm10']['mean']*100:.2f}% | "
            f"{d['single_frame_t0']['mean']*100:.2f}% | "
            f"{d['single_frame_early_tm50']['mean']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Per-DN Direct FlyVis-24 Visual Projection Drives (`dn4`, NT-Signed)",
        "",
        "| DN (`root_id`) | Eye | Direct FlyVis-24 VPNs (`syn -> DN`, NT) | Quiet Base | Hit Delta vs Quiet (`L0..L3`) | Dominant Onset (`tau=250ms`) | Lane Contrast (`max/min`) |",
        "|---|---|---|---|---|---|---:|",
    ])
    for dname, drid, dside in DN_SPECS:
        dm = summary["connectome"]["dn_direct"][dname]
        dd = dn4[dname]
        vpn_str = ", ".join(sorted(dm["vpn_types"]))
        deltas = ", ".join(f"{v:+.5f}" for v in dd["hit_delta_vs_quiet_by_lane"])
        lines.append(
            f"| `{dname}` (`{drid[-6:]}`) | {dside} | `{vpn_str}` (`{dm['total_syn_to_dn']}` syn, net={dm['net_signed_ratio']:+.2f}) | "
            f"`{dd['quiet_baseline']:+.5f}` | `[{deltas}]` | `{dd['dominant_onset_polarity']}` (`{dd['dominant_onset_mean']:.5f}`) | "
            f"`{dd['lane_contrast_max_over_min']:.2f}x` |"
        )

    d_p42 = dn4["DNp42_L"]
    d_g13 = dn4["DNg13_L"]
    d_a03 = dn4["DNa03_R"]
    d_a02 = dn4["DNa02_R"]
    lines.extend([
        "",
        "### Honest Polarity & Lane-Coverage Notes",
        f"- **`DNp42_L`** (`LTe51, MTe28, LT67, LC36`, 100% ACh `+1`): OFF-sensitive VPNs drop below the dark hit-line quiet baseline when a bright white note crosses, producing a consistent **negative-going onset** (`dn_ad - dn_raw > 0`) across all 4 lanes (hit delta vs quiet `L0..L3 = {d_p42['hit_delta_vs_quiet_by_lane']}`, causal negative-onset peaks `{d_p42['causal_neg_onset_peak_by_lane']}`, contrast `{d_p42['lane_contrast_max_over_min']:.2f}x`).",
        f"- **`DNg13_L`** (`LTe42b` ACh `+43`, `LT51` Glut `-15`): Net **negative-going onset** across all 4 lanes (OFF-sensitive `LTe42b` drops and glutamatergic `LT51` inhibits), strongest in Lane 3 (hit delta vs quiet `L0..L3 = {d_g13['hit_delta_vs_quiet_by_lane']}`, causal negative-onset peaks `{d_g13['causal_neg_onset_peak_by_lane']}`, contrast `{d_g13['lane_contrast_max_over_min']:.2f}x`).",
        f"- **`DNa03_R`** (`LC33` Glut `-190`, `LT51` Glut `-164`, `LPT04_HST` ACh `+22`): Strongly glutamatergic (`-354` vs `+22` ACh), producing a strong **negative-going onset** in right-hemifield Lanes 2–3 (`{d_a03['hit_delta_vs_quiet_by_lane'][2]:+.5f}`, `{d_a03['hit_delta_vs_quiet_by_lane'][3]:+.5f}` vs quiet) but minimal response / weak positive rebound in left-hemifield Lanes 0–1 (`{d_a03['hit_delta_vs_quiet_by_lane'][0]:+.5f}`, `{d_a03['hit_delta_vs_quiet_by_lane'][1]:+.5f}`; causal negative-onset peaks `{d_a03['causal_neg_onset_peak_by_lane']}`, `{d_a03['lane_contrast_max_over_min']:.2f}x` uneven lane contrast reflecting right-eye `LC33/LT51` receptive fields).",
        f"- **`DNa02_R`** (`LT51` Glut `-186`, `LC33` Glut `-17`, `LPT22` GABA `-9`, `LC19` ACh `+13`, `LT82a` ACh `+6`): Dominantly inhibitory direct VPNs (`-212` vs `+19` ACh), yielding **negative-going causal onset** peaks across all 4 lanes (`{d_a02['causal_neg_onset_peak_by_lane']}`, contrast `{d_a02['lane_contrast_max_over_min']:.2f}x`), strongest in Lanes 1–3 with weak positive mean hit-delta in far-left Lane 0 (`{d_a02['hit_delta_vs_quiet_by_lane'][0]:+.5f}`). Note that `HSS/HSN/HSE` (`T4a/T5a` horizontal motion cells) also synapse onto `DNa02_R` in v783 but have zero FlyVis-24 direct inputs and are excluded from the FlyVis-24 drive.",
        "",
        "## 4. Exact FlyWire v783 `295 Bilateral KCg-d -> 8 Bilateral Visual MBONs`",
        "",
        "| MBON | FlyWire v783 `root_id` | `top_nt` | Left `KCg-d` (`147`) | Right `KCg-d` (`148`) |",
        "|---|---|---|---:|---:|",
    ])
    for m in mbons:
        lines.append(
            f"| `{m['name']}` | `{m['root_id']}` | `{m['top_nt']}` | "
            f"{m['left_kcs']} KCs ({m['left_syn']} syn) | {m['right_kcs']} KCs ({m['right_syn']} syn) |"
        )
    lines.extend([
        "",
        f"> Note: `MBON09_R` is a 2-cell type in FAFB v783; row 7 of `kc_to_mbon` (`(8, 295)`) uses primary cell `720575940630864847` (`77` R-KCs, `519` syn), while sister cell `{sis['root_id']}` (`{sis['right_kcs']}` R-KCs, `{sis['right_syn']}` syn) is archived alongside in `kc_to_mbon_all9` (`(9, 295)`) and `kc_to_mbon_pooled_mbon09` (`(8, 295)`).",
        "",
        "## 5. Verification & Replay",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe -m vision.bilateral_connectome --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_bilateral_connectome.py -q",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_all(*, verify=False, cache=CACHE, out=OUT, run_out=RUN_OUT, prior_left=PRIOR_LEFT_RUNS):
    """Build or verify bilateral connectome weights, GPU streams, and evaluations."""
    built = build_bilateral_connectome(cache=cache)
    probe_eval = evaluate_right_eye_probes(built)
    weights_path = out / "weights_bilateral.npz"

    if verify:
        archived_summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
        saved = load_weights(weights_path)
        for key, value in built.items():
            if key == "stats":
                continue
            assert key in saved, f"Missing key {key} in {weights_path}"
            if np.issubdtype(value.dtype, np.floating):
                np.testing.assert_allclose(saved[key], value, atol=1e-12, rtol=0.0)
            else:
                np.testing.assert_array_equal(saved[key], value)
        streams_checked = verify_rendered_streams(out=run_out, prior_left=prior_left)
    else:
        save_weights(built, weights_path)
        render_all(built, out=run_out, prior_left=prior_left)
        streams_checked = verify_rendered_streams(out=run_out, prior_left=prior_left)

    # Evaluate 5-fold 4-lane decode and per-DN causal onset diagnostics on 7201_singles.
    ev_list, _ = events(7201, "singles")
    kc_left = np.load(prior_left / "7201_singles_kc.npy", mmap_mode="r")
    kc_right = np.load(run_out / "7201_singles_kc_right.npy", mmap_mode="r")
    dn4 = np.load(run_out / "7201_singles_dn4.npy", mmap_mode="r")
    decode_eval = evaluate_4lane_decode(kc_left, kc_right, ev_list)
    dn4_eval = evaluate_dn4_diagnostics(dn4, ev_list)

    summary = dict(
        study="bilateral-vision-001",
        weights_sha256=sha(weights_path),
        connectome=built["stats"],
        right_eye_probes=probe_eval,
        singles_7201_decode=decode_eval,
        singles_7201_dn4=dn4_eval,
        streams=streams_checked,
    )

    if verify:
        assert archived_summary == summary, "Bilateral vision summary mismatch during --verify"
        return summary

    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv
    result = run_all(verify=verify_flag)
    print(json.dumps(dict(
        study=result["study"],
        verified=verify_flag,
        right_eye_probes=result["right_eye_probes"]["arms"],
        singles_7201_decode={
            k: dict(
                hit_window_pm10=v["hit_window_pm10"]["mean"],
                single_frame_t0=v["single_frame_t0"]["mean"],
                single_frame_early_tm50=v["single_frame_early_tm50"]["mean"],
            )
            for k, v in result["singles_7201_decode"].items()
        },
        singles_7201_dn4={
            k: dict(
                dominant_onset_polarity=v["dominant_onset_polarity"],
                dominant_onset_mean=v["dominant_onset_mean"],
                lane_contrast_max_over_min=v["lane_contrast_max_over_min"],
                hit_delta_vs_quiet_by_lane=v["hit_delta_vs_quiet_by_lane"],
            )
            for k, v in result["singles_7201_dn4"].items()
        },
        streams_count=len(result["streams"]),
    ), indent=2))
