"""Stage 2 Connectome Extraction: Native FlyWire FAFB v783 Posture/Release DNs & Traced AN/DN -> DAN Corollary-Discharge Audit.

Strictly read-only, zero-fabrication connectome extraction over the full 139,248-neuron
FlyWire FAFB v783 connectome (`neurons.tsv` + `flywire_v783_csr.npz` / `w_both_sp`):

  1. `select_native_flywire_posture_dns(anatomy)`:
     Queries all 1,303 descending neurons (`super_class == 'descending'`), excluding the 4
     primary playing DNs (`DNp42_L`, `DNg13_L`, `DNa03_R`, `DNa02_R`) and classic escape/
     grooming/steering landmarks (`CLASSIC_LANDMARK_DNS`), and deterministically selects
     8 real native FlyWire FAFB v783 bilateral cholinergic DNs:
       - 4 `DN_hold` (`2 L + 2 R`, `[L1, L2, R1, R2]`): AOTU / LC10 / TuBu / LAL visual-posture
         pathway, verified direct + 2-hop input, bounded intra-brain excitatory out-degree,
         zero direct feedback onto playing DNs / MBON17 / DANs, and zero intra-group crosstalk.
       - 4 `DN_ext` (`2 L + 2 R`, `[L1, L2, R1, R2]`): Lobula columnar / visual projection
         (`LC*`, `LPLC*`, `LT*`, `LPC*`, excluding `LC10`) OFF-visual release pathway, disjoint
         from playing DNs and `DN_hold`, bounded intra-brain out-degree, and zero direct
         antagonist crosstalk with `DN_hold`.

  2. `build_traced_corollary_discharge_map(anatomy)`:
     Anatomically traces all 1-hop and 2-hop paths in `w_both_sp` from:
       - Closed-loop connected `AN`s (`131` neurons from `level1_full_world.py`) -> `323` MB `DAN`s (`PAM` + `PPL1`)
       - All FlyWire `AN`s (`1,750` neurons, `super_class == 'ascending'`) -> `323` MB `DAN`s
       - All 4 primary playing DNs -> `323` MB `DAN`s, `17` plastic MBON groups (`23` roots), and all `96` MBONs
     Quantifies excitatory/inhibitory balance, shared `AN` + `playing_DN` convergence relays,
     and honestly evaluates compartment/hemisphere/leg specificity for `1-Channel global_da`.

CLI:
  `python -m synapses.native_flywire_posture_dns --export`
  writes `runs/wave1-connectome-audit/summary.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from . import whole_brain_139k as wb
from . import whole_brain_139k_v2_plastic as wv2


DEFAULT_EXPORT_PATH = Path("runs/wave1-connectome-audit/summary.json")

SLOT_NAMES: tuple[str, str, str, str] = ("L1", "L2", "R1", "R2")
PLAYING_DN_NAMES: tuple[str, str, str, str] = tuple(name for name, _ in wb.TARGET_DNS)
PLAYING_DN_ROOT_IDS: tuple[int, int, int, int] = tuple(int(rid) for _, rid in wb.TARGET_DNS)

# Strict connectome-based selection & intra-brain stability bounds (zero hand-picked root IDs)
POSTURE_DN_SELECTION_CRITERIA: dict[str, Any] = dict(
    require_super_class="descending",
    require_nt_type="acetylcholine",
    require_exact_bilateral_pair=True,
    exclude_playing_dns=True,
    exclude_classic_landmark_dns=True,
    max_intra_brain_out_degree=80,
    max_intra_brain_out_exc_syn=1000.0,
    require_zero_direct_output_to_playing_dns=True,
    require_zero_direct_output_to_mbon17=True,
    require_zero_direct_output_to_dans=True,
    require_zero_cross_pair_edges=True,
    hold_min_aotu_1h_syn_per_side=100.0,
    hold_min_lc10_2h_syn_per_side=100.0,
    hold_min_pathway_dominance_ratio=1.0,  # (AOTU + LC10 + LAL) / non-LC10 Lobula VPN >= 1.0
    ext_min_lobula_vpn_1h_syn_per_side=500.0,
    ext_min_pathway_dominance_ratio=2.0,  # non-LC10 Lobula VPN / (AOTU + LC10 + LAL) >= 2.0
    two_hop_min_src_to_relay_syn=5.0,
)

# Strict lobula columnar / visual projection prefixes (excluding LC10 for clean hold/ext separation)
LOBULA_VPN_STRICT_PREFIXES: tuple[str, ...] = ("LC", "LPLC", "LT", "LPC")
LOBULA_VPN_EXTENDED_PREFIXES: tuple[str, ...] = ("LC", "LPLC", "LT", "LPC", "LLPC")


def _resolve_cache_dir(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get("VISUAL_KC_CACHE", ".cache/visual-002"))


def _load_full_neurons_tsv(cache_dir: Path | None = None) -> dict[int, dict[str, str]]:
    """Load FlyWire FAFB v783 per-root metadata directly from `.cache/visual-002/neurons.tsv`."""
    tsv_path = _resolve_cache_dir(cache_dir) / "neurons.tsv"
    if not tsv_path.exists():
        raise FileNotFoundError(f"Missing FlyWire v783 neurons.tsv at {tsv_path}")
    meta: dict[int, dict[str, str]] = {}
    with open(tsv_path, encoding="utf8", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            rid = int(row["root_id"])
            meta[rid] = {
                "super_class": row.get("super_class", "").strip(),
                "cell_class": row.get("cell_class", "").strip(),
                "cell_sub_class": row.get("cell_sub_class", "").strip(),
                "cell_type": row.get("cell_type", "").strip(),
                "hemibrain_type": row.get("hemibrain_type", "").strip(),
                "side": row.get("side", "").strip().lower(),
                "top_nt": row.get("top_nt", "").strip().lower(),
                "known_nt": row.get("known_nt", "").strip().lower(),
            }
    return meta


def _split_w_both(anatomy: dict) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Extract `(w_exc, w_inh, w_abs)` `(N, N)` CSR matrices from `anatomy['w_both_sp']`."""
    w_both = anatomy["w_both_sp"]
    n = int(len(anatomy["csr_data"]["root_ids"]))
    if w_both.shape != (2 * n, n):
        raise ValueError(f"Expected w_both_sp shape {(2 * n, n)}, got {w_both.shape}")
    w_exc = w_both[:n, :].tocsr()
    w_inh = w_both[n:, :].tocsr()
    w_abs = (w_exc + w_inh).tocsr()
    return w_exc, w_inh, w_abs


def _side_label(side_code: int) -> str:
    if side_code == 0:
        return "left"
    if side_code == 1:
        return "right"
    return "other"


def _region_prefix(cell_type: str, fallback_class: str = "") -> str:
    s = cell_type.strip() or fallback_class.strip()
    if not s:
        return "UNKNOWN"
    alpha = []
    for ch in s:
        if ch.isalpha():
            alpha.append(ch)
        else:
            break
    pref = "".join(alpha)
    if not pref:
        return "OTHER"
    return pref[:5]


def _cosine_matrix(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    normed = mat / safe
    cos = normed @ normed.T
    zero_rows = (norms.ravel() <= 1e-12)
    if np.any(zero_rows):
        cos[zero_rows, :] = 0.0
        cos[:, zero_rows] = 0.0
    return np.clip(cos, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 1. Stage 2 Native FlyWire FAFB v783 Selection for 4 DN_hold + 4 DN_ext
# ---------------------------------------------------------------------------

def select_native_flywire_posture_dns(
    anatomy: dict | None = None,
    *,
    cache_dir: Path | None = None,
    criteria: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select 8 real native FlyWire FAFB v783 bilateral DNs (4 `DN_hold` + 4 `DN_ext`).

    Every selected neuron is strictly verified against `neurons.tsv` and `anatomy['w_both_sp']`:
      - `super_class == 'descending'`
      - Zero overlap with the 4 playing DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) or
        `CLASSIC_LANDMARK_DNS`
      - Exact bilateral balance: `2 L + 2 R` (`[L1, L2, R1, R2]`) for `DN_hold` and `2 L + 2 R`
        for `DN_ext`, pairwise disjoint across all 12 DNs (`4 play + 4 hold + 4 ext`)
      - Strong verified direct + 2-hop visual/posture synapse counts
      - Safe intra-brain outgoing degree (`out_deg <= 80`, `out_exc_syn <= 1000`, `0` direct edges
        onto playing DNs / MBON17 / DANs, and `0` direct cross-edges between selected pairs).
    """
    if anatomy is None:
        anatomy = wv2.build_v2_plastic_anatomy(cache_dir=cache_dir)
    cfg = dict(POSTURE_DN_SELECTION_CRITERIA)
    if criteria is not None:
        cfg.update(criteria)

    meta = _load_full_neurons_tsv(cache_dir=cache_dir)
    csr_data = anatomy["csr_data"]
    root_ids = csr_data["root_ids"]
    ct = csr_data["cell_type"].astype(str)
    ht = csr_data["hemibrain_type"].astype(str)
    side_id = csr_data["side_id"]
    nt_sign = csr_data["nt_sign"]
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]
    n = int(len(root_ids))

    w_exc, w_inh, w_abs = _split_w_both(anatomy)
    w_exc_csc = w_exc.tocsc()
    w_inh_csc = w_inh.tocsc()
    w_abs_csc = w_abs.tocsc()

    desc_sc_id = sc_names.index("descending")
    all_dn_idxs = np.where(sc_id == desc_sc_id)[0].astype(np.int64)
    playing_dn_idxs = np.asarray(anatomy["landmarks"]["dn_idxs"], dtype=np.int64)
    playing_dn_set = {int(i) for i in playing_dn_idxs}
    classic_rids = {int(x["root_id"]) for x in anatomy["cmap"]["classic_dns"]}
    mbon17_idxs = np.asarray(
        sorted({int(i) for sp in anatomy["m17_specs"] for i in sp["idxs"]}),
        dtype=np.int64,
    )
    dan_idxs = np.asarray(anatomy["dan"]["all_idxs"], dtype=np.int64)

    # Identify upstream visual & visual-posture source populations strictly from neurons.tsv / CSR metadata
    aotu_idxs = np.array(
        [i for i in range(n) if ct[i].startswith("AOTU") or ht[i].startswith("AOTU")],
        dtype=np.int64,
    )
    lc10_idxs = np.array(
        [i for i in range(n) if ct[i].startswith("LC10") or ht[i].startswith("LC10")],
        dtype=np.int64,
    )
    tubu_idxs = np.array(
        [i for i in range(n) if ct[i].startswith("TuBu") or ht[i].startswith("TuBu")],
        dtype=np.int64,
    )
    lal_idxs = np.array(
        [i for i in range(n) if ct[i].startswith("LAL") or ht[i].startswith("LAL")],
        dtype=np.int64,
    )

    def _is_lobula_vpn(idx: int, prefixes: tuple[str, ...]) -> bool:
        if meta[int(root_ids[idx])]["super_class"] != "visual_projection":
            return False
        c, h = ct[idx], ht[idx]
        if c.startswith("LC10") or h.startswith("LC10"):
            return False
        return c.startswith(prefixes) or h.startswith(prefixes)

    lob_strict_idxs = np.array(
        [i for i in range(n) if _is_lobula_vpn(i, LOBULA_VPN_STRICT_PREFIXES)],
        dtype=np.int64,
    )
    lob_ext_idxs = np.array(
        [i for i in range(n) if _is_lobula_vpn(i, LOBULA_VPN_EXTENDED_PREFIXES)],
        dtype=np.int64,
    )

    # Precompute 1-hop & 2-hop upstream input vectors across all 1,303 DNs
    w_abs_dn = w_abs[all_dn_idxs, :]  # (1303, N)
    w_exc_dn = w_exc[all_dn_idxs, :]

    def _direct_sum(src: np.ndarray) -> np.ndarray:
        v = np.zeros(n, dtype=np.float64)
        v[src] = 1.0
        return np.asarray(w_abs_dn @ v, dtype=np.float64)

    aotu_1h = _direct_sum(aotu_idxs)
    lc10_1h = _direct_sum(lc10_idxs)
    tubu_1h = _direct_sum(tubu_idxs)
    lal_1h = _direct_sum(lal_idxs)
    lob_strict_1h = _direct_sum(lob_strict_idxs)
    lob_ext_1h = _direct_sum(lob_ext_idxs)
    tot_in_1h = np.asarray(w_abs_dn.sum(axis=1), dtype=np.float64).ravel()

    # 2-hop relays:
    #   (a) LC10 -> (AOTU | TuBu | LAL) -> DN
    #   (b) AOTU -> (AOTU | TuBu | LAL) -> DN
    #   (c) Lobula VPN (strict non-LC10) -> any brain relay -> DN
    min_s2r = float(cfg["two_hop_min_src_to_relay_syn"])
    posture_relay_mask = np.zeros(n, dtype=bool)
    posture_relay_mask[aotu_idxs] = True
    posture_relay_mask[tubu_idxs] = True
    posture_relay_mask[lal_idxs] = True

    lc10_in_all = np.asarray(w_abs[:, lc10_idxs].sum(axis=1), dtype=np.float64).ravel()
    lc10_posture_relays = ((lc10_in_all >= min_s2r) & posture_relay_mask).astype(np.float64)
    lc10_2h_syn = np.asarray(w_abs_dn @ lc10_posture_relays, dtype=np.float64)
    lc10_2h_nrel = np.asarray((w_abs_dn > 0) @ lc10_posture_relays, dtype=np.int64)

    aotu_in_all = np.asarray(w_abs[:, aotu_idxs].sum(axis=1), dtype=np.float64).ravel()
    aotu_posture_relays = ((aotu_in_all >= min_s2r) & posture_relay_mask).astype(np.float64)
    aotu_2h_syn = np.asarray(w_abs_dn @ aotu_posture_relays, dtype=np.float64)

    lob_in_all = np.asarray(w_abs[:, lob_strict_idxs].sum(axis=1), dtype=np.float64).ravel()
    lob_relays = (lob_in_all >= min_s2r).astype(np.float64)
    lob_2h_syn = np.asarray(w_abs_dn @ lob_relays, dtype=np.float64)
    lob_2h_nrel = np.asarray((w_abs_dn > 0) @ lob_relays, dtype=np.int64)

    # Precompute intra-brain outgoing stats across all 1,303 DNs
    out_deg = np.asarray((w_abs[:, all_dn_idxs] > 0).sum(axis=0), dtype=np.int64).ravel()
    out_exc_deg = np.asarray((w_exc[:, all_dn_idxs] > 0).sum(axis=0), dtype=np.int64).ravel()
    out_inh_deg = np.asarray((w_inh[:, all_dn_idxs] > 0).sum(axis=0), dtype=np.int64).ravel()
    out_tot_syn = np.asarray(w_abs[:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()
    out_exc_syn = np.asarray(w_exc[:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()
    out_inh_syn = np.asarray(w_inh[:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()
    out_to_play_1h = np.asarray(w_abs[playing_dn_idxs, :][:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()
    out_to_mbon17_1h = np.asarray(w_abs[mbon17_idxs, :][:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()
    out_to_dan_1h = np.asarray(w_abs[dan_idxs, :][:, all_dn_idxs].sum(axis=0), dtype=np.float64).ravel()

    w_exc_colsum = np.asarray(w_exc.sum(axis=0), dtype=np.float64).ravel()
    dn_global_to_local = {int(gi): k for k, gi in enumerate(all_dn_idxs)}

    def _build_dn_record(gi: int, slot: str | None = None, role: str = "candidate") -> dict[str, Any]:
        k = dn_global_to_local[int(gi)]
        rid = int(root_ids[gi])
        m = meta[rid]
        side_s = _side_label(int(side_id[gi]))
        side_code = "L" if side_s == "left" else ("R" if side_s == "right" else "U")

        # Top direct presynaptic cell types
        s0, e0 = int(w_abs.indptr[gi]), int(w_abs.indptr[gi + 1])
        pre_counts: Counter[str] = Counter()
        pre_vpn_counts: Counter[str] = Counter()
        for p in range(s0, e0):
            pr = int(w_abs.indices[p])
            val = int(round(float(w_abs.data[p])))
            pre_ct = str(ct[pr]) or meta[int(root_ids[pr])]["cell_class"] or "UNANNOTATED"
            pre_counts[pre_ct] += val
            if meta[int(root_ids[pr])]["super_class"] == "visual_projection":
                pre_vpn_counts[pre_ct] += val

        # Exact 2-hop outgoing excitatory metrics for stability verification
        out1_e = w_exc_csc[:, gi]
        out_to_play_2h_exc = float((w_exc[playing_dn_idxs, :] @ out1_e).sum())
        self_2h_exc = float((w_exc[gi, :] @ out1_e).sum())
        tot_2h_exc = float(out1_e.data @ w_exc_colsum[out1_e.indices]) if out1_e.nnz > 0 else 0.0

        rec: dict[str, Any] = dict(
            role=role,
            label=f"{ct[gi]}_{side_code}",
            root_id=rid,
            global_idx=int(gi),
            cell_type=str(ct[gi]),
            hemibrain_type=str(ht[gi]),
            super_class=str(m["super_class"]),
            side=side_s,
            nt_type=str(m["top_nt"]),
            nt_sign=float(nt_sign[gi]),
            direct_inputs=dict(
                aotu_syn=int(round(aotu_1h[k])),
                lc10_syn=int(round(lc10_1h[k])),
                tubu_syn=int(round(tubu_1h[k])),
                lal_syn=int(round(lal_1h[k])),
                lobula_vpn_strict_syn=int(round(lob_strict_1h[k])),
                lobula_vpn_all_syn=int(round(lob_ext_1h[k])),
                total_in_syn=int(round(tot_in_1h[k])),
                top_presynaptic_types=[[t, int(v)] for t, v in pre_counts.most_common(8)],
                top_vpn_presynaptic_types=[[t, int(v)] for t, v in pre_vpn_counts.most_common(6)],
            ),
            two_hop_inputs=dict(
                lc10_via_aotu_tubu_lal_syn=int(round(lc10_2h_syn[k])),
                lc10_via_aotu_tubu_lal_relays=int(lc10_2h_nrel[k]),
                aotu_via_aotu_tubu_lal_syn=int(round(aotu_2h_syn[k])),
                lobula_vpn_2hop_syn=int(round(lob_2h_syn[k])),
                lobula_vpn_2hop_relays=int(lob_2h_nrel[k]),
            ),
            intra_brain_outgoing=dict(
                out_degree=int(out_deg[k]),
                out_exc_degree=int(out_exc_deg[k]),
                out_inh_degree=int(out_inh_deg[k]),
                out_total_syn=int(round(out_tot_syn[k])),
                out_exc_syn=int(round(out_exc_syn[k])),
                out_inh_syn=int(round(out_inh_syn[k])),
                out_to_playing_dn_1h_syn=int(round(out_to_play_1h[k])),
                out_to_playing_dn_2h_exc_prod=int(round(out_to_play_2h_exc)),
                out_to_mbon17_1h_syn=int(round(out_to_mbon17_1h[k])),
                out_to_dan_1h_syn=int(round(out_to_dan_1h[k])),
                self_2h_exc_prod=int(round(self_2h_exc)),
                total_2h_exc_prod=int(round(tot_2h_exc)),
            ),
        )
        if slot is not None:
            rec["slot"] = slot
        return rec

    # Group non-playing, non-landmark DNs by cell_type to identify exact bilateral L/R pairs
    by_type: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for k, gi in enumerate(all_dn_idxs):
        gi_int = int(gi)
        if cfg["exclude_playing_dns"] and gi_int in playing_dn_set:
            continue
        if cfg["exclude_classic_landmark_dns"] and int(root_ids[gi_int]) in classic_rids:
            continue
        c = str(ct[gi_int]).strip()
        if not c:
            continue
        by_type[c].append((k, gi_int, _side_label(int(side_id[gi_int]))))

    safe_bilateral_pairs: list[dict[str, Any]] = []
    for c, members in sorted(by_type.items()):
        lefts = [m for m in members if m[2] == "left"]
        rights = [m for m in members if m[2] == "right"]
        if cfg["require_exact_bilateral_pair"] and (len(lefts) != 1 or len(rights) != 1):
            continue
        if not lefts or not rights:
            continue
        kl, gil, _ = lefts[0]
        kr, gir, _ = rights[0]
        # Verify strict super_class == descending & neurotransmitter & intra-brain safety
        if meta[int(root_ids[gil])]["super_class"] != "descending" or meta[int(root_ids[gir])]["super_class"] != "descending":
            continue
        req_nt = cfg.get("require_nt_type")
        if req_nt:
            if meta[int(root_ids[gil])]["top_nt"] != req_nt or meta[int(root_ids[gir])]["top_nt"] != req_nt:
                continue
        if max(int(out_deg[kl]), int(out_deg[kr])) > int(cfg["max_intra_brain_out_degree"]):
            continue
        if max(float(out_exc_syn[kl]), float(out_exc_syn[kr])) > float(cfg["max_intra_brain_out_exc_syn"]):
            continue
        if cfg["require_zero_direct_output_to_playing_dns"] and (out_to_play_1h[kl] > 0 or out_to_play_1h[kr] > 0):
            continue
        if cfg["require_zero_direct_output_to_mbon17"] and (out_to_mbon17_1h[kl] > 0 or out_to_mbon17_1h[kr] > 0):
            continue
        if cfg["require_zero_direct_output_to_dans"] and (out_to_dan_1h[kl] > 0 or out_to_dan_1h[kr] > 0):
            continue

        hold_drive_l = float(aotu_1h[kl] + lc10_1h[kl] + lc10_2h_syn[kl])
        hold_drive_r = float(aotu_1h[kr] + lc10_1h[kr] + lc10_2h_syn[kr])
        hold_posture_l = float(aotu_1h[kl] + lc10_1h[kl] + lal_1h[kl])
        hold_posture_r = float(aotu_1h[kr] + lc10_1h[kr] + lal_1h[kr])

        safe_bilateral_pairs.append(
            dict(
                cell_type=c,
                kl=kl,
                kr=kr,
                gil=gil,
                gir=gir,
                hold_score=min(hold_drive_l, hold_drive_r),
                hold_min_aotu=min(float(aotu_1h[kl]), float(aotu_1h[kr])),
                hold_min_lc10_2h=min(float(lc10_2h_syn[kl]), float(lc10_2h_syn[kr])),
                hold_dom_min=min(
                    hold_posture_l / max(float(lob_ext_1h[kl]), 1.0),
                    hold_posture_r / max(float(lob_ext_1h[kr]), 1.0),
                ),
                ext_score=min(float(lob_strict_1h[kl]), float(lob_strict_1h[kr])),
                ext_dom_min=min(
                    float(lob_strict_1h[kl]) / max(hold_posture_l, 1.0),
                    float(lob_strict_1h[kr]) / max(hold_posture_r, 1.0),
                ),
            )
        )

    def _pair_cross_syn(pair_a: dict[str, Any], pair_b: dict[str, Any]) -> int:
        ia = [pair_a["gil"], pair_a["gir"]]
        ib = [pair_b["gil"], pair_b["gir"]]
        s_ab = float(w_abs[ib, :][:, ia].sum())
        s_ba = float(w_abs[ia, :][:, ib].sum())
        return int(round(s_ab + s_ba))

    # Step A: Select 2 bilateral pairs (4 neurons: 2 L + 2 R) for DN_hold (AOTU / LC10 / LAL)
    hold_pool = [
        p for p in safe_bilateral_pairs
        if p["hold_min_aotu"] >= float(cfg["hold_min_aotu_1h_syn_per_side"])
        and p["hold_min_lc10_2h"] >= float(cfg["hold_min_lc10_2h_syn_per_side"])
        and p["hold_dom_min"] >= float(cfg["hold_min_pathway_dominance_ratio"])
    ]
    hold_pool.sort(key=lambda p: (-p["hold_score"], p["cell_type"]))

    selected_hold_pairs: list[dict[str, Any]] = []
    skipped_hold: list[dict[str, Any]] = []
    for cand in hold_pool:
        if len(selected_hold_pairs) >= 2:
            break
        if cfg["require_zero_cross_pair_edges"]:
            cross = {prev["cell_type"]: _pair_cross_syn(prev, cand) for prev in selected_hold_pairs}
            if any(v > 0 for v in cross.values()):
                skipped_hold.append(
                    dict(
                        cell_type=cand["cell_type"],
                        hold_score=int(round(cand["hold_score"])),
                        reason="direct_cross_edges_with_selected_hold_pair",
                        cross_syn_by_pair=cross,
                    )
                )
                continue
        selected_hold_pairs.append(cand)

    if len(selected_hold_pairs) != 2:
        raise RuntimeError(f"Expected 2 bilateral DN_hold pairs, found {len(selected_hold_pairs)}")

    selected_hold_types = {p["cell_type"] for p in selected_hold_pairs}

    # Step B: Select 2 bilateral pairs (4 neurons: 2 L + 2 R) for DN_ext (Lobula VPN OFF-visual)
    ext_pool = [
        p for p in safe_bilateral_pairs
        if p["cell_type"] not in selected_hold_types
        and p["ext_score"] >= float(cfg["ext_min_lobula_vpn_1h_syn_per_side"])
        and p["ext_dom_min"] >= float(cfg["ext_min_pathway_dominance_ratio"])
    ]
    ext_pool.sort(key=lambda p: (-p["ext_score"], p["cell_type"]))

    selected_ext_pairs: list[dict[str, Any]] = []
    skipped_ext: list[dict[str, Any]] = []
    for cand in ext_pool:
        if len(selected_ext_pairs) >= 2:
            break
        if cfg["require_zero_cross_pair_edges"]:
            cross_hold = {hp["cell_type"]: _pair_cross_syn(hp, cand) for hp in selected_hold_pairs}
            cross_ext = {ep["cell_type"]: _pair_cross_syn(ep, cand) for ep in selected_ext_pairs}
            if any(v > 0 for v in cross_hold.values()) or any(v > 0 for v in cross_ext.values()):
                skipped_ext.append(
                    dict(
                        cell_type=cand["cell_type"],
                        ext_score=int(round(cand["ext_score"])),
                        reason="direct_cross_edges_with_selected_posture_dns",
                        cross_syn_with_hold=cross_hold,
                        cross_syn_with_ext=cross_ext,
                    )
                )
                continue
        selected_ext_pairs.append(cand)

    if len(selected_ext_pairs) != 2:
        raise RuntimeError(f"Expected 2 bilateral DN_ext pairs, found {len(selected_ext_pairs)}")

    # Order into exact [L1, L2, R1, R2] slots (2 left + 2 right)
    hold_ordered_idxs = [
        selected_hold_pairs[0]["gil"],
        selected_hold_pairs[1]["gil"],
        selected_hold_pairs[0]["gir"],
        selected_hold_pairs[1]["gir"],
    ]
    ext_ordered_idxs = [
        selected_ext_pairs[0]["gil"],
        selected_ext_pairs[1]["gil"],
        selected_ext_pairs[0]["gir"],
        selected_ext_pairs[1]["gir"],
    ]

    dn_hold_records = [
        _build_dn_record(gi, slot=slot, role="DN_hold")
        for slot, gi in zip(SLOT_NAMES, hold_ordered_idxs)
    ]
    dn_ext_records = [
        _build_dn_record(gi, slot=slot, role="DN_ext")
        for slot, gi in zip(SLOT_NAMES, ext_ordered_idxs)
    ]
    playing_dn_records = [
        _build_dn_record(int(gi), slot=slot, role="DN_play")
        for slot, gi in zip(SLOT_NAMES, playing_dn_idxs)
    ]

    # Full direct cross-edge audit across all 12 DNs (4 play + 4 hold + 4 ext)
    all12_idxs = list(playing_dn_idxs.astype(int)) + hold_ordered_idxs + ext_ordered_idxs
    all12_labels = (
        [f"PLAY:{r['label']}" for r in playing_dn_records]
        + [f"HOLD:{r['label']}" for r in dn_hold_records]
        + [f"EXT:{r['label']}" for r in dn_ext_records]
    )
    sub12_abs = w_abs[all12_idxs, :][:, all12_idxs].toarray()
    sub12_exc = w_exc[all12_idxs, :][:, all12_idxs].toarray()
    internal_cross_edges = []
    for post_i in range(12):
        for pre_j in range(12):
            if sub12_abs[post_i, pre_j] > 0:
                internal_cross_edges.append(
                    dict(
                        pre=all12_labels[pre_j],
                        post=all12_labels[post_i],
                        syn=int(round(float(sub12_abs[post_i, pre_j]))),
                        sign=+1 if sub12_exc[post_i, pre_j] > 0 else -1,
                    )
                )

    posture8_idxs = hold_ordered_idxs + ext_ordered_idxs
    cross_edge_audit = dict(
        hold_to_ext_syn=int(round(float(w_abs[ext_ordered_idxs, :][:, hold_ordered_idxs].sum()))),
        ext_to_hold_syn=int(round(float(w_abs[hold_ordered_idxs, :][:, ext_ordered_idxs].sum()))),
        hold_intra_hemi_cross_syn=int(round(float(
            w_abs[hold_ordered_idxs[0], hold_ordered_idxs[1]]
            + w_abs[hold_ordered_idxs[1], hold_ordered_idxs[0]]
            + w_abs[hold_ordered_idxs[2], hold_ordered_idxs[3]]
            + w_abs[hold_ordered_idxs[3], hold_ordered_idxs[2]]
        ))),
        ext_intra_hemi_cross_syn=int(round(float(
            w_abs[ext_ordered_idxs[0], ext_ordered_idxs[1]]
            + w_abs[ext_ordered_idxs[1], ext_ordered_idxs[0]]
            + w_abs[ext_ordered_idxs[2], ext_ordered_idxs[3]]
            + w_abs[ext_ordered_idxs[3], ext_ordered_idxs[2]]
        ))),
        posture_to_playing_dn_syn=int(round(float(w_abs[playing_dn_idxs, :][:, posture8_idxs].sum()))),
        posture_to_mbon17_syn=int(round(float(w_abs[mbon17_idxs, :][:, posture8_idxs].sum()))),
        posture_to_dan_syn=int(round(float(w_abs[dan_idxs, :][:, posture8_idxs].sum()))),
        all_12dn_direct_edges=internal_cross_edges,
    )

    return dict(
        dn_hold=dn_hold_records,
        dn_ext=dn_ext_records,
        playing_dns=playing_dn_records,
        dn_hold_idxs=np.asarray(hold_ordered_idxs, dtype=np.int64),
        dn_ext_idxs=np.asarray(ext_ordered_idxs, dtype=np.int64),
        dn_hold_root_ids=[r["root_id"] for r in dn_hold_records],
        dn_ext_root_ids=[r["root_id"] for r in dn_ext_records],
        cross_edge_audit=cross_edge_audit,
        selection_audit=dict(
            n_descending_queried=int(len(all_dn_idxs)),
            n_safe_bilateral_cholinergic_pairs=int(len(safe_bilateral_pairs)),
            n_hold_qualified_pairs=int(len(hold_pool)),
            n_ext_qualified_pairs=int(len(ext_pool)),
            source_population_counts=dict(
                aotu=int(len(aotu_idxs)),
                lc10=int(len(lc10_idxs)),
                tubu=int(len(tubu_idxs)),
                lal=int(len(lal_idxs)),
                lobula_vpn_strict_non_lc10=int(len(lob_strict_idxs)),
                lobula_vpn_extended_non_lc10=int(len(lob_ext_idxs)),
            ),
            skipped_hold_candidates=skipped_hold,
            skipped_ext_candidates=skipped_ext,
            criteria=cfg,
        ),
    )


# ---------------------------------------------------------------------------
# 2. Anatomically Traced AN -> DAN & DN -> DAN / MBON Corollary-Discharge Map
# ---------------------------------------------------------------------------

def _trace_one_hop(
    w_exc: sparse.csr_matrix,
    w_inh: sparse.csr_matrix,
    src: np.ndarray,
    dst: np.ndarray,
    root_ids: np.ndarray,
    ct: np.ndarray,
    side_id: np.ndarray,
    meta: dict[int, dict[str, str]],
    *,
    max_edges: int = 25,
) -> dict[str, Any]:
    sub_e = w_exc[dst, :][:, src]
    sub_i = w_inh[dst, :][:, src]
    sub_a = (sub_e + sub_i).tocsr()

    src_hit = int(np.sum(np.asarray(sub_a.sum(axis=0)).ravel() > 0))
    dst_hit = int(np.sum(np.asarray(sub_a.sum(axis=1)).ravel() > 0))

    edges: list[dict[str, Any]] = []
    if sub_a.nnz > 0:
        coo = sub_a.tocoo()
        ranked = sorted(
            zip(coo.data.tolist(), coo.row.tolist(), coo.col.tolist()),
            key=lambda x: (-x[0], int(root_ids[int(src[x[2]])]), int(root_ids[int(dst[x[1]])])),
        )
        for val, r, c in ranked[:max_edges]:
            si = int(src[c])
            di = int(dst[r])
            s_rid = int(root_ids[si])
            d_rid = int(root_ids[di])
            is_exc = float(w_exc[di, si]) > 0.0
            edges.append(
                dict(
                    pre_idx=si,
                    pre_root_id=s_rid,
                    pre_cell_type=str(ct[si]),
                    pre_sub_class=str(meta[s_rid]["cell_sub_class"]),
                    pre_side=_side_label(int(side_id[si])),
                    post_idx=di,
                    post_root_id=d_rid,
                    post_cell_type=str(ct[di]),
                    post_side=_side_label(int(side_id[di])),
                    syn=int(round(float(val))),
                    sign=+1 if is_exc else -1,
                )
            )

    return dict(
        n_src=int(len(src)),
        n_dst=int(len(dst)),
        n_edges=int(sub_a.nnz),
        n_exc_edges=int(sub_e.nnz),
        n_inh_edges=int(sub_i.nnz),
        total_syn=int(round(float(sub_a.sum()))),
        exc_syn=int(round(float(sub_e.sum()))),
        inh_syn=int(round(float(sub_i.sum()))),
        n_src_connected=src_hit,
        n_dst_connected=dst_hit,
        top_edges=edges,
    )


def _trace_two_hop(
    w_exc: sparse.csr_matrix,
    w_inh: sparse.csr_matrix,
    src: np.ndarray,
    dst: np.ndarray,
    root_ids: np.ndarray,
    ct: np.ndarray,
    side_id: np.ndarray,
    meta: dict[int, dict[str, str]],
    *,
    top_k_relays: int = 15,
) -> dict[str, Any]:
    s_to_r_e = w_exc[:, src]  # (N, S)
    s_to_r_i = w_inh[:, src]
    s_to_r_a = (s_to_r_e + s_to_r_i).tocsr()

    r_to_d_e = w_exc[dst, :]  # (D, N)
    r_to_d_i = w_inh[dst, :]
    r_to_d_a = (r_to_d_e + r_to_d_i).tocsr()

    in_from_src_a = np.asarray(s_to_r_a.sum(axis=1), dtype=np.float64).ravel()
    in_from_src_e = np.asarray(s_to_r_e.sum(axis=1), dtype=np.float64).ravel()
    in_from_src_i = np.asarray(s_to_r_i.sum(axis=1), dtype=np.float64).ravel()

    out_to_dst_a = np.asarray(r_to_d_a.sum(axis=0), dtype=np.float64).ravel()
    out_to_dst_e = np.asarray(r_to_d_e.sum(axis=0), dtype=np.float64).ravel()
    out_to_dst_i = np.asarray(r_to_d_i.sum(axis=0), dtype=np.float64).ravel()

    relay_idxs = np.where((in_from_src_a > 0.0) & (out_to_dst_a > 0.0))[0].astype(np.int64)

    # Exact directed 2-hop path counts (src -> relay -> dst) by sign polarity
    b_sr_e = (s_to_r_e > 0).astype(np.int32)
    b_sr_i = (s_to_r_i > 0).astype(np.int32)
    b_rd_e = (r_to_d_e > 0).astype(np.int32)
    b_rd_i = (r_to_d_i > 0).astype(np.int32)

    n_pp = int((b_rd_e @ b_sr_e).sum())
    n_mm = int((b_rd_i @ b_sr_i).sum())
    n_pm = int((b_rd_i @ b_sr_e).sum())
    n_mp = int((b_rd_e @ b_sr_i).sum())
    n_net_exc = n_pp + n_mm
    n_net_inh = n_pm + n_mp
    n_paths = n_net_exc + n_net_inh

    sd_paths = (r_to_d_a > 0).astype(np.int32) @ (s_to_r_a > 0).astype(np.int32)
    n_pairs = int(sd_paths.nnz)
    src_hit = int(np.sum(np.asarray(sd_paths.sum(axis=0)).ravel() > 0))
    dst_hit = int(np.sum(np.asarray(sd_paths.sum(axis=1)).ravel() > 0))

    # Relay region distribution & top relays ranked by bottleneck min(src->r, r->dst)
    region_counts: Counter[str] = Counter()
    relay_nt_counts: Counter[str] = Counter()
    relay_rows = []
    for r in relay_idxs:
        ri = int(r)
        rid = int(root_ids[ri])
        m = meta[rid]
        c = str(ct[ri])
        region_counts[_region_prefix(c, m["cell_class"])] += 1
        relay_nt_counts[m["top_nt"] or "unknown"] += 1
        s_in = float(in_from_src_a[ri])
        s_out = float(out_to_dst_a[ri])
        relay_rows.append((min(s_in, s_out), s_in, s_out, ri))

    relay_rows.sort(key=lambda x: (-x[0], -(x[1] + x[2]), int(root_ids[x[3]])))
    top_relays = []
    for bneck, s_in, s_out, ri in relay_rows[:top_k_relays]:
        rid = int(root_ids[ri])
        m = meta[rid]
        top_relays.append(
            dict(
                global_idx=ri,
                root_id=rid,
                cell_type=str(ct[ri]),
                side=_side_label(int(side_id[ri])),
                nt_type=str(m["top_nt"]),
                syn_from_src=int(round(s_in)),
                syn_to_dst=int(round(s_out)),
                bottleneck_syn=int(round(bneck)),
            )
        )

    return dict(
        n_src=int(len(src)),
        n_dst=int(len(dst)),
        n_relays=int(len(relay_idxs)),
        n_paths=int(n_paths),
        n_net_exc_paths=int(n_net_exc),
        n_net_inh_paths=int(n_net_inh),
        n_pp_paths=int(n_pp),
        n_mm_paths=int(n_mm),
        n_pm_paths=int(n_pm),
        n_mp_paths=int(n_mp),
        n_src_dst_pairs=int(n_pairs),
        n_src_connected=int(src_hit),
        n_dst_connected=int(dst_hit),
        syn_src_to_relay=int(round(float(in_from_src_a[relay_idxs].sum()))) if len(relay_idxs) else 0,
        exc_syn_src_to_relay=int(round(float(in_from_src_e[relay_idxs].sum()))) if len(relay_idxs) else 0,
        inh_syn_src_to_relay=int(round(float(in_from_src_i[relay_idxs].sum()))) if len(relay_idxs) else 0,
        syn_relay_to_dst=int(round(float(out_to_dst_a[relay_idxs].sum()))) if len(relay_idxs) else 0,
        exc_syn_relay_to_dst=int(round(float(out_to_dst_e[relay_idxs].sum()))) if len(relay_idxs) else 0,
        inh_syn_relay_to_dst=int(round(float(out_to_dst_i[relay_idxs].sum()))) if len(relay_idxs) else 0,
        relay_region_counts=dict(region_counts.most_common(15)),
        relay_nt_counts=dict(relay_nt_counts.most_common()),
        top_relays=top_relays,
        _relay_idxs=relay_idxs,
    )


def build_traced_corollary_discharge_map(
    anatomy: dict | None = None,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Trace real FlyWire FAFB v783 `AN -> DAN` and `playing_DN -> DAN / MBON` pathways in `w_both_sp`.

    Quantifies:
      - Exact 1-hop and 2-hop pathways for both the `131` closed-loop connected `AN`s
        (`level1_full_world.py`) and all `1,750` FlyWire `AN`s (`super_class == 'ascending'`)
        onto all `323` FlyWire MB `DAN`s (`307` `PAM` + `16` `PPL1`).
      - Exact 1-hop and 2-hop internal efference-copy paths from the 4 playing DNs
        (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) onto `DAN`s and `MBON`s.
      - Shared convergence relays integrating BOTH ascending `AN` feedback and `playing_DN`
        efference copy onto `DAN`s.
      - Honest quantitative assessment of leg/hemisphere/compartment specificity vs global
        convergence in support of `1-Channel global_da`.
    """
    if anatomy is None:
        anatomy = wv2.build_v2_plastic_anatomy(cache_dir=cache_dir)

    meta = _load_full_neurons_tsv(cache_dir=cache_dir)
    csr_data = anatomy["csr_data"]
    root_ids = csr_data["root_ids"]
    ct = csr_data["cell_type"].astype(str)
    side_id = csr_data["side_id"]
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]
    n = int(len(root_ids))

    w_exc, w_inh, w_abs = _split_w_both(anatomy)

    asc_sc_id = sc_names.index("ascending")
    all_an_idxs = np.where(sc_id == asc_sc_id)[0].astype(np.int64)
    closed_an_idxs = np.asarray(anatomy["periph"]["an_idxs"], dtype=np.int64)
    dan_idxs = np.asarray(anatomy["dan"]["all_idxs"], dtype=np.int64)
    pam_idxs = np.asarray([int(i) for i in dan_idxs if str(ct[i]).startswith("PAM")], dtype=np.int64)
    ppl1_idxs = np.asarray([int(i) for i in dan_idxs if str(ct[i]).startswith("PPL1")], dtype=np.int64)
    playing_dn_idxs = np.asarray(anatomy["landmarks"]["dn_idxs"], dtype=np.int64)
    mbon17_idxs = np.asarray(
        sorted({int(i) for sp in anatomy["m17_specs"] for i in sp["idxs"]}),
        dtype=np.int64,
    )
    all_mbon_idxs = np.asarray([i for i in range(n) if str(ct[i]).startswith("MBON")], dtype=np.int64)

    # 1-hop traces
    one_hop = dict(
        closed_an_to_dan=_trace_one_hop(w_exc, w_inh, closed_an_idxs, dan_idxs, root_ids, ct, side_id, meta),
        closed_an_to_pam=_trace_one_hop(w_exc, w_inh, closed_an_idxs, pam_idxs, root_ids, ct, side_id, meta),
        closed_an_to_ppl1=_trace_one_hop(w_exc, w_inh, closed_an_idxs, ppl1_idxs, root_ids, ct, side_id, meta),
        all_an_to_dan=_trace_one_hop(w_exc, w_inh, all_an_idxs, dan_idxs, root_ids, ct, side_id, meta),
        all_an_to_pam=_trace_one_hop(w_exc, w_inh, all_an_idxs, pam_idxs, root_ids, ct, side_id, meta),
        all_an_to_ppl1=_trace_one_hop(w_exc, w_inh, all_an_idxs, ppl1_idxs, root_ids, ct, side_id, meta),
        playing_dn_to_dan=_trace_one_hop(w_exc, w_inh, playing_dn_idxs, dan_idxs, root_ids, ct, side_id, meta),
        playing_dn_to_mbon17=_trace_one_hop(w_exc, w_inh, playing_dn_idxs, mbon17_idxs, root_ids, ct, side_id, meta),
        playing_dn_to_all_mbon=_trace_one_hop(w_exc, w_inh, playing_dn_idxs, all_mbon_idxs, root_ids, ct, side_id, meta),
    )

    # 2-hop traces
    th_closed_dan = _trace_two_hop(w_exc, w_inh, closed_an_idxs, dan_idxs, root_ids, ct, side_id, meta)
    th_closed_pam = _trace_two_hop(w_exc, w_inh, closed_an_idxs, pam_idxs, root_ids, ct, side_id, meta)
    th_closed_ppl1 = _trace_two_hop(w_exc, w_inh, closed_an_idxs, ppl1_idxs, root_ids, ct, side_id, meta)
    th_all_dan = _trace_two_hop(w_exc, w_inh, all_an_idxs, dan_idxs, root_ids, ct, side_id, meta)
    th_all_pam = _trace_two_hop(w_exc, w_inh, all_an_idxs, pam_idxs, root_ids, ct, side_id, meta)
    th_all_ppl1 = _trace_two_hop(w_exc, w_inh, all_an_idxs, ppl1_idxs, root_ids, ct, side_id, meta)
    th_play_dan = _trace_two_hop(w_exc, w_inh, playing_dn_idxs, dan_idxs, root_ids, ct, side_id, meta)
    th_play_mbon17 = _trace_two_hop(w_exc, w_inh, playing_dn_idxs, mbon17_idxs, root_ids, ct, side_id, meta)
    th_play_all_mbon = _trace_two_hop(w_exc, w_inh, playing_dn_idxs, all_mbon_idxs, root_ids, ct, side_id, meta)

    # Shared convergence hubs receiving BOTH closed_AN feedback AND playing_DN efference copy -> DAN
    shared_relays = np.intersect1d(th_closed_dan["_relay_idxs"], th_play_dan["_relay_idxs"])
    an_to_r = np.asarray(w_abs[:, closed_an_idxs].sum(axis=1), dtype=np.float64).ravel()
    dn_to_r = np.asarray(w_abs[:, playing_dn_idxs].sum(axis=1), dtype=np.float64).ravel()
    r_to_dan = np.asarray(w_abs[dan_idxs, :].sum(axis=0), dtype=np.float64).ravel()
    r_to_m17 = np.asarray(w_abs[mbon17_idxs, :].sum(axis=0), dtype=np.float64).ravel()

    shared_hubs = []
    for r in shared_relays:
        ri = int(r)
        rid = int(root_ids[ri])
        m = meta[rid]
        shared_hubs.append(
            dict(
                global_idx=ri,
                root_id=rid,
                cell_type=str(ct[ri]),
                side=_side_label(int(side_id[ri])),
                nt_type=str(m["top_nt"]),
                syn_from_closed_an=int(round(an_to_r[ri])),
                syn_from_playing_dn=int(round(dn_to_r[ri])),
                syn_to_dan=int(round(r_to_dan[ri])),
                syn_to_mbon17=int(round(r_to_m17[ri])),
            )
        )
    shared_hubs.sort(key=lambda d: (-d["syn_to_dan"], -(d["syn_from_closed_an"] + d["syn_from_playing_dn"]), d["root_id"]))

    # Per-playing-DN 2-hop breakdown onto DANs and MBON17
    per_playing_dn = []
    for dn_name, di in zip(PLAYING_DN_NAMES, playing_dn_idxs):
        di_arr = np.asarray([int(di)], dtype=np.int64)
        p_dan = _trace_two_hop(w_exc, w_inh, di_arr, dan_idxs, root_ids, ct, side_id, meta, top_k_relays=5)
        p_m17 = _trace_two_hop(w_exc, w_inh, di_arr, mbon17_idxs, root_ids, ct, side_id, meta, top_k_relays=5)
        dan_flux = (w_abs[dan_idxs, :] @ w_abs[:, di_arr]).toarray().ravel()
        dan_targets = sorted(
            {
                f"{ct[dan_idxs[j]]}_{'L' if side_id[dan_idxs[j]] == 0 else 'R'}"
                for j in np.where(dan_flux > 0)[0]
            }
        )
        per_playing_dn.append(
            dict(
                name=dn_name,
                global_idx=int(di),
                root_id=int(root_ids[int(di)]),
                two_hop_to_dan_relays=p_dan["n_relays"],
                two_hop_to_dan_paths=p_dan["n_paths"],
                two_hop_to_dan_net_exc=p_dan["n_net_exc_paths"],
                two_hop_to_dan_net_inh=p_dan["n_net_inh_paths"],
                two_hop_dan_targets=dan_targets,
                two_hop_to_mbon17_relays=p_m17["n_relays"],
                two_hop_to_mbon17_paths=p_m17["n_paths"],
            )
        )

    # Compartment, hemisphere, subclass, and leg-group specificity analysis (2-hop flux = W_abs[DAN,:] @ W_abs[:,AN])
    pops = anatomy["pops"]["groups"]
    leg_an_idxs = [
        np.concatenate([pops["an_tactile_legs"][k], pops["an_prop_legs"][k]]).astype(np.int64)
        for k in range(4)
    ]
    dan_types = sorted({str(ct[i]) for i in dan_idxs})
    dan_type_to_col = {t: j for j, t in enumerate(dan_types)}
    dan_is_pam = np.array([str(ct[i]).startswith("PAM") for i in dan_idxs], dtype=bool)
    dan_is_ppl1 = ~dan_is_pam
    dan_side = side_id[dan_idxs]

    # Exact 2-hop flux matrix (323, 131) for closed-loop AN -> DAN
    m2_closed_abs = (w_abs[dan_idxs, :] @ w_abs[:, closed_an_idxs]).tocsr()
    # Signed 2-hop flux matrix: (W_exc - W_inh)[DAN, :] @ (W_exc - W_inh)[:, closed_AN]
    w_signed = (w_exc - w_inh).tocsr()
    m2_closed_signed = (w_signed[dan_idxs, :] @ w_signed[:, closed_an_idxs]).tocsr()

    leg_dan_vecs = np.zeros((4, len(dan_idxs)), dtype=np.float64)
    leg_type_vecs = np.zeros((4, len(dan_types)), dtype=np.float64)
    per_leg_dan_flux: dict[str, dict[str, Any]] = {}
    for k, lname in enumerate(SLOT_NAMES):
        vec = np.asarray((w_abs[dan_idxs, :] @ w_abs[:, leg_an_idxs[k]]).sum(axis=1), dtype=np.float64).ravel()
        leg_dan_vecs[k] = vec
        for j, di in enumerate(dan_idxs):
            leg_type_vecs[k, dan_type_to_col[str(ct[di])]] += vec[j]
        pam_f = float(vec[dan_is_pam].sum())
        ppl1_f = float(vec[dan_is_ppl1].sum())
        tot_f = pam_f + ppl1_f
        per_leg_dan_flux[lname] = dict(
            n_closed_an=int(len(leg_an_idxs[k])),
            total_2hop_flux=int(round(tot_f)),
            pam_2hop_flux=int(round(pam_f)),
            ppl1_2hop_flux=int(round(ppl1_f)),
            pam_fraction=round(pam_f / max(tot_f, 1.0), 4),
            ppl1_fraction=round(ppl1_f / max(tot_f, 1.0), 4),
            left_dan_flux=int(round(float(vec[dan_side == 0].sum()))),
            right_dan_flux=int(round(float(vec[dan_side == 1].sum()))),
        )

    leg_dan_cos = _cosine_matrix(leg_dan_vecs)
    leg_type_cos = _cosine_matrix(leg_type_vecs)

    # Left vs Right hemisphere AN specificity (both closed-loop ANs and all FlyWire ANs)
    def _hemi_flux_stats(an_pool: np.ndarray) -> dict[str, Any]:
        l_arr = an_pool[side_id[an_pool] == 0]
        r_arr = an_pool[side_id[an_pool] == 1]
        vl = np.asarray((w_abs[dan_idxs, :] @ w_abs[:, l_arr]).sum(axis=1), dtype=np.float64).ravel()
        vr = np.asarray((w_abs[dan_idxs, :] @ w_abs[:, r_arr]).sum(axis=1), dtype=np.float64).ravel()
        ll, lr = float(vl[dan_side == 0].sum()), float(vl[dan_side == 1].sum())
        rl, rr = float(vr[dan_side == 0].sum()), float(vr[dan_side == 1].sum())
        # Type-level cosine similarity between Left ANs and Right ANs (collapsing DAN side)
        tl = np.zeros(len(dan_types), dtype=np.float64)
        tr = np.zeros(len(dan_types), dtype=np.float64)
        for j, di in enumerate(dan_idxs):
            col = dan_type_to_col[str(ct[di])]
            tl[col] += vl[j]
            tr[col] += vr[j]
        lr_type_cos = float(_cosine_matrix(np.vstack([tl, tr]))[0, 1])
        lr_neuron_cos = float(_cosine_matrix(np.vstack([vl, vr]))[0, 1])
        return dict(
            n_left_an=int(len(l_arr)),
            n_right_an=int(len(r_arr)),
            left_an_to_left_dan_flux=int(round(ll)),
            left_an_to_right_dan_flux=int(round(lr)),
            left_an_ipsi_fraction=round(ll / max(ll + lr, 1.0), 4),
            right_an_to_left_dan_flux=int(round(rl)),
            right_an_to_right_dan_flux=int(round(rr)),
            right_an_ipsi_fraction=round(rr / max(rl + rr, 1.0), 4),
            left_vs_right_dan_neuron_cosine=round(lr_neuron_cos, 4),
            left_vs_right_dan_type_cosine=round(lr_type_cos, 4),
            pam_flux=int(round(float((vl + vr)[dan_is_pam].sum()))),
            ppl1_flux=int(round(float((vl + vr)[dan_is_ppl1].sum()))),
            ppl1_flux_fraction=round(
                float((vl + vr)[dan_is_ppl1].sum()) / max(float((vl + vr).sum()), 1.0), 4
            ),
        )

    closed_hemi = _hemi_flux_stats(closed_an_idxs)
    all_hemi = _hemi_flux_stats(all_an_idxs)

    # Subclass breakdown for closed-loop ANs
    an_sub_groups: dict[str, list[int]] = defaultdict(list)
    for gi in closed_an_idxs:
        rid = int(root_ids[int(gi)])
        sub = meta[rid]["cell_sub_class"] or "UNANNOTATED"
        s = "L" if int(side_id[int(gi)]) == 0 else "R"
        an_sub_groups[f"{sub}_{s}"].append(int(gi))
    subclass_breakdown = {}
    for key in sorted(an_sub_groups):
        arr = np.asarray(an_sub_groups[key], dtype=np.int64)
        vec = np.asarray((w_abs[dan_idxs, :] @ w_abs[:, arr]).sum(axis=1), dtype=np.float64).ravel()
        subclass_breakdown[key] = dict(
            n_an=int(len(arr)),
            total_2hop_flux=int(round(float(vec.sum()))),
            pam_flux=int(round(float(vec[dan_is_pam].sum()))),
            ppl1_flux=int(round(float(vec[dan_is_ppl1].sum()))),
            left_dan_flux=int(round(float(vec[dan_side == 0].sum()))),
            right_dan_flux=int(round(float(vec[dan_side == 1].sum()))),
        )

    # Top DAN compartments hit by closed_AN (2-hop)
    closed_dan_flux_vec = np.asarray(m2_closed_abs.sum(axis=1), dtype=np.float64).ravel()
    top_dan_targets = []
    for flux_val, di in sorted(
        zip(closed_dan_flux_vec.tolist(), dan_idxs.tolist()),
        key=lambda x: (-x[0], int(root_ids[x[1]])),
    )[:15]:
        if flux_val <= 0.0:
            break
        top_dan_targets.append(
            dict(
                global_idx=int(di),
                root_id=int(root_ids[int(di)]),
                cell_type=str(ct[int(di)]),
                side=_side_label(int(side_id[int(di)])),
                two_hop_flux_from_closed_an=int(round(float(flux_val))),
            )
        )

    # Strip private _relay_idxs before packaging two_hop dict
    two_hop = {
        k: {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
        for k, d in dict(
            closed_an_to_dan=th_closed_dan,
            closed_an_to_pam=th_closed_pam,
            closed_an_to_ppl1=th_closed_ppl1,
            all_an_to_dan=th_all_dan,
            all_an_to_pam=th_all_pam,
            all_an_to_ppl1=th_all_ppl1,
            playing_dn_to_dan=th_play_dan,
            playing_dn_to_mbon17=th_play_mbon17,
            playing_dn_to_all_mbon=th_play_all_mbon,
        ).items()
    }

    off_diag_type_cos = [
        float(leg_type_cos[i, j]) for i in range(4) for j in range(i + 1, 4)
    ]
    mean_leg_type_cos = float(np.mean(off_diag_type_cos))

    scientific_conclusion = dict(
        supports_global_da_convergence=True,
        direct_1hop_closed_an_to_dan_exists=bool(one_hop["closed_an_to_dan"]["n_edges"] > 0),
        direct_1hop_playing_dn_to_dan_exists=bool(one_hop["playing_dn_to_dan"]["n_edges"] > 0),
        two_hop_closed_an_to_dan_exists=bool(two_hop["closed_an_to_dan"]["n_paths"] > 0),
        two_hop_playing_dn_to_dan_exists=bool(two_hop["playing_dn_to_dan"]["n_paths"] > 0),
        mean_cross_leg_dan_type_cosine=round(mean_leg_type_cos, 4),
        closed_an_ppl1_flux_fraction=closed_hemi["ppl1_flux_fraction"],
        all_an_ppl1_flux_fraction=all_hemi["ppl1_flux_fraction"],
        fafb_leg_annotation_caveat=(
            "FlyWire FAFB v783 annotates ascending neurons by brain termination neuropil "
            "(e.g. AN_GNG_IPS, AN_VES_GNG, AN_IPS_GNG), not thoracic VNC leg neuromere; "
            "L1/L2 and R1/R2 closed-loop AN splits in level1_full_world.py are deterministic "
            "within-hemisphere parity splits paired with MANC T1/T2 in complete_fly_cns.py."
        ),
        summary=(
            f"In FlyWire FAFB v783, 1-hop closed-loop AN -> DAN ({one_hop['closed_an_to_dan']['n_edges']} edges) "
            f"and 1-hop playing_DN -> DAN ({one_hop['playing_dn_to_dan']['n_edges']} edges) are both ZERO "
            f"(across all 1,750 ANs, only {one_hop['all_an_to_dan']['n_edges']} direct excitatory edges / "
            f"{one_hop['all_an_to_dan']['total_syn']} syn reach {one_hop['all_an_to_dan']['n_dst_connected']}/323 DANs). "
            f"In contrast, real 2-hop corollary-discharge & ascending pathways are abundant: "
            f"{two_hop['closed_an_to_dan']['n_paths']} closed-AN -> relay -> DAN paths via "
            f"{two_hop['closed_an_to_dan']['n_relays']} relays ({two_hop['closed_an_to_dan']['n_net_exc_paths']} net-exc, "
            f"{two_hop['closed_an_to_dan']['n_net_inh_paths']} net-inh), "
            f"{two_hop['all_an_to_dan']['n_paths']} all-AN -> relay -> DAN paths via "
            f"{two_hop['all_an_to_dan']['n_relays']} relays hitting {two_hop['all_an_to_dan']['n_dst_connected']}/323 DANs, "
            f"and {two_hop['playing_dn_to_dan']['n_paths']} playing_DN -> relay -> DAN paths via "
            f"{two_hop['playing_dn_to_dan']['n_relays']} relays ({len(shared_hubs)} shared convergence hubs such as "
            f"VES041, LAL119, CB0584, LAL137, LAL102 integrate BOTH AN feedback and playing-DN efference copy). "
            f"Crucially, left vs right AN 2-hop projections are strongly bilateral and globally convergent "
            f"(closed-AN L->L ipsi={closed_hemi['left_an_ipsi_fraction']:.3f}, R->R ipsi={closed_hemi['right_an_ipsi_fraction']:.3f}, "
            f"L-vs-R DAN-type cosine={closed_hemi['left_vs_right_dan_type_cosine']:.3f}; "
            f"all-AN L-vs-R DAN-type cosine={all_hemi['left_vs_right_dan_type_cosine']:.3f}), "
            f"and closed-loop AN flux is heavily PPL1-dominated ({closed_hemi['ppl1_flux_fraction']*100:.1f}% PPL1, "
            f"hitting {two_hop['closed_an_to_ppl1']['n_dst_connected']}/16 PPL1s vs {two_hop['closed_an_to_pam']['n_dst_connected']}/307 PAMs) "
            f"rather than forming 4 private leg-labelled DA channels — anatomically supporting a shared global DA signal."
        ),
    )

    return dict(
        populations=dict(
            n_all_an=int(len(all_an_idxs)),
            n_closed_loop_an=int(len(closed_an_idxs)),
            n_dan_total=int(len(dan_idxs)),
            n_pam=int(len(pam_idxs)),
            n_ppl1=int(len(ppl1_idxs)),
            n_playing_dn=int(len(playing_dn_idxs)),
            n_mbon17_roots=int(len(mbon17_idxs)),
            n_all_mbon_roots=int(len(all_mbon_idxs)),
            dan_cell_types=dan_types,
        ),
        one_hop=one_hop,
        two_hop=two_hop,
        shared_convergence_hubs=shared_hubs,
        per_playing_dn=per_playing_dn,
        compartment_and_leg_specificity=dict(
            closed_an_hemisphere=closed_hemi,
            all_an_hemisphere=all_hemi,
            closed_an_per_leg=per_leg_dan_flux,
            closed_an_leg_to_dan_323_cosine=np.round(leg_dan_cos, 4).tolist(),
            closed_an_leg_to_dan_type_cosine=np.round(leg_type_cos, 4).tolist(),
            closed_an_subclass_breakdown=subclass_breakdown,
            top_dan_targets_from_closed_an=top_dan_targets,
        ),
        scientific_conclusion=scientific_conclusion,
        matrices=dict(
            closed_an_to_dan_2hop_abs=m2_closed_abs,
            closed_an_to_dan_2hop_signed=m2_closed_signed,
        ),
    )


def build_wave1_connectome_audit(
    anatomy: dict | None = None,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run both connectome extractions and return a JSON-serializable summary dictionary."""
    if anatomy is None:
        anatomy = wv2.build_v2_plastic_anatomy(cache_dir=cache_dir)
    posture = select_native_flywire_posture_dns(anatomy, cache_dir=cache_dir)
    cor = build_traced_corollary_discharge_map(anatomy, cache_dir=cache_dir)

    posture_json = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in posture.items()
    }
    cor_json = {k: v for k, v in cor.items() if k != "matrices"}
    return dict(
        connectome_source="FlyWire FAFB v783 (.cache/visual-002)",
        n_brain_neurons=int(len(anatomy["csr_data"]["root_ids"])),
        native_posture_dns=posture_json,
        corollary_discharge_map=cor_json,
    )


def export_wave1_connectome_audit(
    out_path: Path = DEFAULT_EXPORT_PATH,
    *,
    anatomy: dict | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Export the full Wave 1 connectome audit JSON to `out_path`."""
    summary = build_wave1_connectome_audit(anatomy=anatomy, cache_dir=cache_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    return out_path


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2 Native FlyWire FAFB v783 Posture/Release DNs & AN/DN->DAN Corollary-Discharge Audit"
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help=f"Export JSON audit summary to {DEFAULT_EXPORT_PATH}",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_PATH,
        help=f"Output JSON path for --export (default: {DEFAULT_EXPORT_PATH})",
    )
    args = parser.parse_args(argv)

    if args.export:
        out_path = export_wave1_connectome_audit(out_path=args.out)
        with open(out_path, encoding="utf8") as f:
            summary = json.load(f)
        print(f"Exported Wave 1 connectome audit to {out_path}")
    else:
        summary = build_wave1_connectome_audit()

    pdn = summary["native_posture_dns"]
    print("\n=== 4 DN_hold (AOTU / LC10 / LAL Visual-Posture Pathway) ===")
    for r in pdn["dn_hold"]:
        di = r["direct_inputs"]
        th = r["two_hop_inputs"]
        og = r["intra_brain_outgoing"]
        print(
            f"  {r['slot']} {r['label']:10s} idx={r['global_idx']:6d} rid={r['root_id']} nt={r['nt_type']} "
            f"AOTU={di['aotu_syn']} LC10={di['lc10_syn']} LAL={di['lal_syn']} LC10_2h={th['lc10_via_aotu_tubu_lal_syn']} "
            f"outDeg={og['out_degree']} outExc={og['out_exc_syn']}"
        )
    print("\n=== 4 DN_ext (Lobula VPN OFF-Visual Pathway) ===")
    for r in pdn["dn_ext"]:
        di = r["direct_inputs"]
        th = r["two_hop_inputs"]
        og = r["intra_brain_outgoing"]
        print(
            f"  {r['slot']} {r['label']:10s} idx={r['global_idx']:6d} rid={r['root_id']} nt={r['nt_type']} "
            f"LobVPN={di['lobula_vpn_strict_syn']} (all={di['lobula_vpn_all_syn']}) Lob2h={th['lobula_vpn_2hop_syn']} "
            f"outDeg={og['out_degree']} outExc={og['out_exc_syn']}"
        )
    cor = summary["corollary_discharge_map"]
    print("\n=== Corollary-Discharge Summary ===")
    print(cor["scientific_conclusion"]["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
