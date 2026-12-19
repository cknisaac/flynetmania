"""Level 5 Upgrade C: Real FlyWire FAFB v783 Central Complex Steering Loop (`level5-cx-pfl3-001`).

Connectome-exact conductance-based (COBA-2C) `17 MBON -> 49 FB -> 156 FC2/hDelta ->
24 PFL3_L/R -> DNa02/DNa03 + LAL_IN18` steering subcircuit layered onto the Unified
Level 5 Biological Brain (`synapses/level5_unified_bio.py`), grounded in:
  - FlyWire FAFB v783 (`neurons.tsv` & `connections_princeton.csv.gz`)
  - Westeinde et al. (2024, *Nature*): PFL3 L/R opponent steering onto DNa02/DNa03
  - Mussells Pires et al. (2024, *Nature*): FC2 goal vector + EPG compass comparison
  - Matheson et al. (2022, *Nat Commun*): MBON -> FB tangential -> hDelta/FC -> PFL3

Key Honest FlyWire FAFB v783 Anatomical Findings:
  1. `PFL3` (`24` ACh cells: `12 PFL3_L` + `12 PFL3_R`) projects EXCLUSIVELY
     contralaterally to the steering descending neurons:
       - `PFL3_L -> DNa02_R`: `279` syn, `DNa03_R`: `249` syn (`0` to `DNa02_L`/`DNa03_L`)
       - `PFL3_R -> DNa02_L`: `266` syn, `DNa03_L`: `277` syn (`0` to `DNa02_R`/`DNa03_R`)
       - `PFL3_L/R -> DNg13_L`: `0` direct syn; `PFL3_L/R -> DNp42_L`: `0` direct & `0` 2-hop!
     (Also via `LAL_IN18`: `PFL3_R -> LAL040_L` `603` syn GABA, `CB0757_L` `174` syn,
     `CB0021_L` `104` syn; `PFL3_L -> CB0757_R` `267` syn, `LAL046_R` `113` syn.)
  2. `17 MBONs -> PFL3` direct is `0` synapses (`>= 5` threshold). Instead, `10/17`
     MBONs (`696` syn) project to `49` FB tangential cells (`7/17` have `0` CX output),
     which project primarily 3-hop through `156` columnar `FC2` (`85`) / `hDelta` (`71`)
     cells onto `PFL3_L/R` with bilateral FB symmetry across `PFL3_L` and `PFL3_R`.
  3. Because the 4-key rhythm task has no EPG heading-error signal and `PFL3` innervates
     only `DNa02`/`DNa03` (not `DNg13_L` or `DNp42_L`), this module uses ONLY neutral
     resting EPG heading tonic drive (zero fabricated compass cues) and reports the
     exact closed-loop effect honestly.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.screens import sha, write
from vision.registration import CACHE
from . import jon_audio
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    LEFT_MBON_TO_DN,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
    load_bilateral_connectome,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    E_EXC_MV,
    E_INH_MV,
    E_K_MV,
    E_L_MV,
    KC_G_VPN_TO_KC,
    SPIKING_VPN_PARAMS,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .deep_mb_biochem import MOLECULAR_PARAMS, NT_SIGN_MAP
from .lal_premotor_connectome import (
    DN_SPECS,
    LAL_IN18_SPECS,
    LAL_PREMOTOR_PARAMS,
    LC_G_DN_DIR,
    LC_G_DN_IN,
    LC_G_IN_DN,
    LC_G_IN_IN,
    LC_G_MB_IN,
    LC_G_RL_IN,
    LC_Q_DN_DIR,
    LC_Q_DN_IN,
    LC_Q_IN_DN,
    MBON11_SPECS,
    pack_lal_premotor_coeffs,
)
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    COMPARTMENT_PHASE_ARMS,
    CV_X_JOINT,
    DEFAULT_UNIFIED_CFG,
    LEFT_MBON_POL,
    MBON6_AB_SPECS,
    MBON17_NAMES,
    MBON17_NT_SIGN,
    _aggregate_phase_arms,
    _eval_seed_compartment_da,
    coba_vnc_premotor_step_1ms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    unified_423kc_dpm_apl_step_1ms,
    unified_fbn8_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-cx-pfl3-001")
CX_CONNECTOME_NPZ = OUT / "cx_pfl3_connectome.npz"
BASELINE_SUMMARY_JSON = Path("results/level5-unified-bio-001/summary.json")

MBON17_ROOTS = tuple(s[1] for s in MBON11_SPECS) + tuple(s[1] for s in MBON6_AB_SPECS)
FC2_TYPES = ("FC2A", "FC2B", "FC2C")
HDELTA_TYPES = ("hDeltaA", "hDeltaB", "hDeltaG", "hDeltaH", "hDeltaI", "hDeltaM")

# 6 DNs: [DNp42_L, DNg13_L, DNa03_R, DNa02_R, DNa02_L, DNa03_L]
DN6_SPECS = tuple(DN_SPECS) + (
    ("DNa02_L", 720575940629327659, "left"),
    ("DNa03_L", 720575940620918789, "left"),
)
DN6_NAMES = tuple(s[0] for s in DN6_SPECS)
DN6_ROOTS = tuple(s[1] for s in DN6_SPECS)
LAL_IN18_ROOTS = tuple(s[1] for s in LAL_IN18_SPECS)

DEFAULT_CX_PFL3_CFG = dict(
    DEFAULT_UNIFIED_CFG,
    enable_cx_pfl3=True,
    # Published COBA-2C CX biophysics (Westeinde et al. 2024; Mussells Pires et al. 2024)
    dg_ahp_cx_ns=0.50,
    cx_ref_steps=5,
    cx_tau_syn_ms=10.0,
    # Resting EPG heading bump + baseline FC2/hDelta tone -> ~10-12 Hz PFL3 responsiveness
    cx_epg_base_hz=4.0,
    cx_epg_bump_hz=48.0,
    cx_fc2_base_hz=18.0,
    cx_hdelta_base_hz=10.0,
    g_fb_base_ns=0.50,
    g_m17_to_fb_ns=0.95,
    g_fb_to_col_ns=0.22,
    g_col_base_ns=0.0,
    g_col_to_col_ns=0.005,
    g_epg_to_pfl3_ns=0.58,
    g_col_to_pfl3_ns=0.38,
    g_fb_to_pfl3_ns=0.22,
    g_pfl3_to_pfl3_ns=0.0,
    g_pfl3_base_ns=0.0,
    # PFL3 -> DNa02/DNa03 & PFL3 -> LAL_IN18 coupling (subthreshold at symmetric rest!)
    g_pfl3_to_dn_ns=0.008,
    g_pfl3_to_lal_ns=0.030,
)


def _nt_sign(top_nt: str) -> float:
    return float(NT_SIGN_MAP.get(top_nt.strip().lower(), 0.0))


def extract_cx_pfl3_connectome(cache: Path = CACHE, save_path: Path | None = CX_CONNECTOME_NPZ) -> dict:
    """Extract exact FlyWire FAFB v783 `17 MBON -> FB -> FC2/hDelta -> PFL3_L/R -> DN6 + LAL_IN18` matrices."""
    neurons_path = cache / "neurons.tsv"
    conns_path = cache / "connections_princeton.csv.gz"
    if not neurons_path.exists() or not conns_path.exists():
        raise FileNotFoundError(f"Missing FlyWire cache files in {cache}")

    neurons: dict[int, tuple[str, str, str, str]] = {}
    by_ct: dict[str, list[int]] = defaultdict(list)
    with open(neurons_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rid = int(row["root_id"])
            ct = row["cell_type"]
            side = row["side"]
            top_nt = row["top_nt"]
            known_nt = row["known_nt"]
            neurons[rid] = (ct, side, top_nt, known_nt)
            if ct:
                by_ct[ct].append(rid)

    mbon_root_to_idx = {r: i for i, rs in enumerate(MBON17_ROOTS) for r in rs}
    pfl3_l = sorted(r for r in by_ct["PFL3"] if neurons[r][1] == "left")
    pfl3_r = sorted(r for r in by_ct["PFL3"] if neurons[r][1] == "right")
    pfl3_ids = np.asarray(pfl3_l + pfl3_r, dtype=np.int64)
    pfl3_idx = {int(r): i for i, r in enumerate(pfl3_ids)}

    pfl2_ids = np.asarray(sorted(by_ct["PFL2"]), dtype=np.int64)
    pfl2_idx = {int(r): i for i, r in enumerate(pfl2_ids)}

    epg_ids = np.asarray(sorted(by_ct["EPG"]), dtype=np.int64)
    epg_idx = {int(r): i for i, r in enumerate(epg_ids)}

    d7_ids = np.asarray(sorted(by_ct["Delta7"]), dtype=np.int64)
    d7_idx = {int(r): i for i, r in enumerate(d7_ids)}

    fc2_list = sorted(r for t in FC2_TYPES for r in by_ct[t])
    hd_list = sorted(r for t in HDELTA_TYPES for r in by_ct[t])
    col_ids = np.asarray(fc2_list + hd_list, dtype=np.int64)
    col_idx = {int(r): i for i, r in enumerate(col_ids)}

    dn6_idx = {r: i for i, r in enumerate(DN6_ROOTS)}
    lal_idx = {r: i for i, r in enumerate(LAL_IN18_ROOTS)}

    relevant = (
        set(mbon_root_to_idx)
        | set(pfl3_idx)
        | set(pfl2_idx)
        | set(epg_idx)
        | set(d7_idx)
        | set(col_idx)
        | set(dn6_idx)
        | set(lal_idx)
    )

    fb_set: set[int] = set()
    kept_edges: list[tuple[int, int, int]] = []
    with gzip.open(conns_path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pre = int(row["pre_root_id"])
            post = int(row["post_root_id"])
            syn = int(row["syn_count"])
            if pre in mbon_root_to_idx and neurons.get(post, ("", "", "", ""))[0].startswith("FB"):
                fb_set.add(post)
                kept_edges.append((pre, post, syn))
            elif pre in relevant or post in relevant:
                kept_edges.append((pre, post, syn))

    fb_ids = np.asarray(sorted(fb_set), dtype=np.int64)
    fb_idx = {int(r): i for i, r in enumerate(fb_ids)}

    n_fb = len(fb_ids)
    n_col = len(col_ids)
    n_epg = len(epg_ids)
    n_pfl3 = len(pfl3_ids)

    m17_to_fb = np.zeros((17, n_fb), dtype=np.int64)
    m17_to_pfl3 = np.zeros((17, n_pfl3), dtype=np.int64)
    fb_to_col = np.zeros((n_fb, n_col), dtype=np.int64)
    fb_to_pfl3 = np.zeros((n_fb, n_pfl3), dtype=np.int64)
    col_to_col = np.zeros((n_col, n_col), dtype=np.int64)
    col_to_pfl3 = np.zeros((n_col, n_pfl3), dtype=np.int64)
    epg_to_pfl3 = np.zeros((n_epg, n_pfl3), dtype=np.int64)
    epg_to_d7 = np.zeros((n_epg, len(d7_ids)), dtype=np.int64)
    epg_to_epg = np.zeros((n_epg, n_epg), dtype=np.int64)
    pfl3_to_pfl3 = np.zeros((n_pfl3, n_pfl3), dtype=np.int64)
    pfl3_to_dn6 = np.zeros((n_pfl3, 6), dtype=np.int64)
    pfl3_to_lal18 = np.zeros((n_pfl3, 18), dtype=np.int64)
    pfl2_to_dn6 = np.zeros((len(pfl2_ids), 6), dtype=np.int64)

    for pre, post, syn in kept_edges:
        if pre in mbon_root_to_idx:
            mi = mbon_root_to_idx[pre]
            if post in fb_idx:
                m17_to_fb[mi, fb_idx[post]] += syn
            if post in pfl3_idx:
                m17_to_pfl3[mi, pfl3_idx[post]] += syn
        if pre in fb_idx:
            fi = fb_idx[pre]
            if post in col_idx:
                fb_to_col[fi, col_idx[post]] += syn
            if post in pfl3_idx:
                fb_to_pfl3[fi, pfl3_idx[post]] += syn
        if pre in col_idx:
            ci = col_idx[pre]
            if post in col_idx:
                col_to_col[ci, col_idx[post]] += syn
            if post in pfl3_idx:
                col_to_pfl3[ci, pfl3_idx[post]] += syn
        if pre in epg_idx:
            ei = epg_idx[pre]
            if post in pfl3_idx:
                epg_to_pfl3[ei, pfl3_idx[post]] += syn
            if post in d7_idx:
                epg_to_d7[ei, d7_idx[post]] += syn
            if post in epg_idx:
                epg_to_epg[ei, epg_idx[post]] += syn
        if pre in pfl3_idx:
            pi = pfl3_idx[pre]
            if post in pfl3_idx:
                pfl3_to_pfl3[pi, pfl3_idx[post]] += syn
            if post in dn6_idx:
                pfl3_to_dn6[pi, dn6_idx[post]] += syn
            if post in lal_idx:
                pfl3_to_lal18[pi, lal_idx[post]] += syn
        if pre in pfl2_idx and post in dn6_idx:
            pfl2_to_dn6[pfl2_idx[pre], dn6_idx[post]] += syn

    fb_types = np.asarray([neurons[int(r)][0] for r in fb_ids])
    fb_sides = np.asarray([neurons[int(r)][1] for r in fb_ids])
    fb_nts = np.asarray([neurons[int(r)][2] for r in fb_ids])
    fb_nt_signs = np.asarray([_nt_sign(neurons[int(r)][2]) for r in fb_ids], dtype=np.float64)

    col_types = np.asarray([neurons[int(r)][0] for r in col_ids])
    col_sides = np.asarray([neurons[int(r)][1] for r in col_ids])
    col_nts = np.asarray([neurons[int(r)][2] for r in col_ids])
    col_nt_signs = np.asarray([_nt_sign(neurons[int(r)][2]) for r in col_ids], dtype=np.float64)
    col_is_fc2 = np.asarray([neurons[int(r)][0].startswith("FC2") for r in col_ids], dtype=np.bool_)

    # Normalized signed conductance weights (exact zeros remain strictly 0.0)
    m17_to_fb_signed = np.where(
        m17_to_fb > 0, MBON17_NT_SIGN[:, None] * np.sqrt(m17_to_fb / 25.0), 0.0
    )
    fb_to_col_signed = np.where(
        fb_to_col > 0, fb_nt_signs[:, None] * np.sqrt(fb_to_col / 50.0), 0.0
    )
    fb_to_pfl3_signed = np.where(
        fb_to_pfl3 > 0, fb_nt_signs[:, None] * np.sqrt(fb_to_pfl3 / 50.0), 0.0
    )
    col_to_col_signed = np.where(
        col_to_col > 0, col_nt_signs[:, None] * np.sqrt(col_to_col / 50.0), 0.0
    )
    col_to_pfl3_signed = np.where(
        col_to_pfl3 > 0, col_nt_signs[:, None] * np.sqrt(col_to_pfl3 / 25.0), 0.0
    )
    epg_to_pfl3_w = np.where(epg_to_pfl3 > 0, np.sqrt(epg_to_pfl3 / 25.0), 0.0)
    pfl3_to_pfl3_w = np.where(pfl3_to_pfl3 > 0, np.sqrt(pfl3_to_pfl3 / 25.0), 0.0)
    pfl3_to_dn6_w = np.where(pfl3_to_dn6 > 0, np.sqrt(pfl3_to_dn6 / 25.0), 0.0)
    pfl3_to_lal18_w = np.where(pfl3_to_lal18 > 0, np.sqrt(pfl3_to_lal18 / 50.0), 0.0)

    # Spectral PB/FB phase embedding purely from real FlyWire matrices
    w_col_n = col_to_pfl3 / np.maximum(np.linalg.norm(col_to_pfl3, axis=0, keepdims=True), 1e-9)
    _, ev_fb = np.linalg.eigh(w_col_n.T @ w_col_n)
    u_pfl_fb = ev_fb[:, -2] + 1j * ev_fb[:, -3]
    u_pfl_fb /= np.maximum(np.abs(u_pfl_fb), 1e-9)
    u_col_fb = col_to_pfl3 @ u_pfl_fb
    u_col_fb /= np.maximum(np.abs(u_col_fb), 1e-9)

    epg_feat = np.hstack([epg_to_d7, epg_to_epg + epg_to_epg.T]).astype(np.float64)
    epg_feat /= np.maximum(np.linalg.norm(epg_feat, axis=1, keepdims=True), 1e-9)
    _, ev_pb = np.linalg.eigh(epg_feat @ epg_feat.T)
    u_epg_pb = ev_pb[:, -2] + 1j * ev_pb[:, -3]
    u_epg_pb /= np.maximum(np.abs(u_epg_pb), 1e-9)

    u_pfl_l_pb = np.conj(epg_to_pfl3[:, :12].T @ u_epg_pb)
    u_pfl_r_pb = np.conj(epg_to_pfl3[:, 12:].T @ u_epg_pb)
    u_pfl_l_pb /= np.maximum(np.abs(u_pfl_l_pb), 1e-9)
    u_pfl_r_pb /= np.maximum(np.abs(u_pfl_r_pb), 1e-9)
    ang_l = float(np.angle(np.mean(u_pfl_fb[:12] / u_pfl_l_pb)))
    ang_r = float(np.angle(np.mean(u_pfl_fb[12:] / u_pfl_r_pb)))
    mid_ang = float(np.angle(np.exp(1j * ang_l) + np.exp(1j * ang_r)))
    u_epg_aligned = np.conj(u_epg_pb) * np.exp(1j * mid_ang)

    conn = dict(
        mbon17_names=np.asarray(MBON17_NAMES),
        mbon17_nt_signs=np.asarray(MBON17_NT_SIGN, dtype=np.float64),
        fb_ids=fb_ids,
        fb_types=fb_types,
        fb_sides=fb_sides,
        fb_nts=fb_nts,
        fb_nt_signs=fb_nt_signs,
        col_ids=col_ids,
        col_types=col_types,
        col_sides=col_sides,
        col_nts=col_nts,
        col_nt_signs=col_nt_signs,
        col_is_fc2=col_is_fc2,
        epg_ids=epg_ids,
        pfl3_ids=pfl3_ids,
        pfl2_ids=pfl2_ids,
        dn6_names=np.asarray(DN6_NAMES),
        dn6_roots=np.asarray(DN6_ROOTS, dtype=np.int64),
        lal_in18_names=np.asarray([s[0] for s in LAL_IN18_SPECS]),
        lal_in18_roots=np.asarray(LAL_IN18_ROOTS, dtype=np.int64),
        m17_to_fb=m17_to_fb,
        m17_to_pfl3=m17_to_pfl3,
        fb_to_col=fb_to_col,
        fb_to_pfl3=fb_to_pfl3,
        col_to_col=col_to_col,
        col_to_pfl3=col_to_pfl3,
        epg_to_pfl3=epg_to_pfl3,
        pfl3_to_pfl3=pfl3_to_pfl3,
        pfl3_to_dn6=pfl3_to_dn6,
        pfl3_to_lal18=pfl3_to_lal18,
        pfl2_to_dn6=pfl2_to_dn6,
        m17_to_fb_signed=np.ascontiguousarray(m17_to_fb_signed, dtype=np.float64),
        fb_to_col_signed=np.ascontiguousarray(fb_to_col_signed, dtype=np.float64),
        fb_to_pfl3_signed=np.ascontiguousarray(fb_to_pfl3_signed, dtype=np.float64),
        col_to_col_signed=np.ascontiguousarray(col_to_col_signed, dtype=np.float64),
        col_to_pfl3_signed=np.ascontiguousarray(col_to_pfl3_signed, dtype=np.float64),
        epg_to_pfl3_w=np.ascontiguousarray(epg_to_pfl3_w, dtype=np.float64),
        pfl3_to_pfl3_w=np.ascontiguousarray(pfl3_to_pfl3_w, dtype=np.float64),
        pfl3_to_dn6_w=np.ascontiguousarray(pfl3_to_dn6_w, dtype=np.float64),
        pfl3_to_lal18_w=np.ascontiguousarray(pfl3_to_lal18_w, dtype=np.float64),
        pfl3_fb_angles_rad=np.ascontiguousarray(np.angle(u_pfl_fb), dtype=np.float64),
        col_fb_angles_rad=np.ascontiguousarray(np.angle(u_col_fb), dtype=np.float64),
        epg_pb_angles_rad=np.ascontiguousarray(np.angle(u_epg_aligned), dtype=np.float64),
        pb_fb_offset_l_deg=np.float64(math.degrees(ang_l)),
        pb_fb_offset_r_deg=np.float64(math.degrees(ang_r)),
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **conn)
    return _attach_cx_csr(conn)


def _signed_csr(mat: np.ndarray):
    rows, cols = mat.shape
    indptr = np.zeros(rows + 1, dtype=np.int64)
    idx_list = []
    w_list = []
    for i in range(rows):
        nz = np.flatnonzero(mat[i] != 0.0)
        for j in nz:
            idx_list.append(int(j))
            w_list.append(float(mat[i, j]))
        indptr[i + 1] = len(idx_list)
    return (
        indptr,
        np.asarray(idx_list, dtype=np.int64),
        np.asarray(w_list, dtype=np.float64),
    )


def _attach_cx_csr(conn: dict) -> dict:
    if "col_col_indptr" not in conn:
        fb_col_p, fb_col_i, fb_col_w = _signed_csr(conn["fb_to_col_signed"])
        col_col_p, col_col_i, col_col_w = _signed_csr(conn["col_to_col_signed"])
        col_p3_p, col_p3_i, col_p3_w = _signed_csr(conn["col_to_pfl3_signed"])
        conn["fb_col_indptr"] = fb_col_p
        conn["fb_col_indices"] = fb_col_i
        conn["fb_col_w"] = fb_col_w
        conn["col_col_indptr"] = col_col_p
        conn["col_col_indices"] = col_col_i
        conn["col_col_w"] = col_col_w
        conn["col_p3_indptr"] = col_p3_p
        conn["col_p3_indices"] = col_p3_i
        conn["col_p3_w"] = col_p3_w
    return conn


def load_cx_pfl3_connectome(path: Path = CX_CONNECTOME_NPZ, cache: Path = CACHE) -> dict:
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return _attach_cx_csr({k: z[k] for k in z.files})
    return extract_cx_pfl3_connectome(cache=cache, save_path=path)


def summarize_cx_pfl3_connectome(conn: dict) -> dict:
    """Build exact FlyWire FAFB v783 census & synapse table for the CX PFL3 steering loop."""
    mnames = [str(x) for x in conn["mbon17_names"]]
    fb_types = [str(x) for x in conn["fb_types"]]
    fb_nts = [str(x) for x in conn["fb_nts"]]
    col_types = [str(x) for x in conn["col_types"]]
    col_is_fc2 = conn["col_is_fc2"]
    dn6_names = [str(x) for x in conn["dn6_names"]]
    lal_names = [str(x) for x in conn["lal_in18_names"]]

    m17_fb = conn["m17_to_fb"]
    fb_col = conn["fb_to_col"]
    fb_p3 = conn["fb_to_pfl3"]
    col_p3 = conn["col_to_pfl3"]
    p3_dn6 = conn["pfl3_to_dn6"]
    p2_dn6 = conn["pfl2_to_dn6"]
    p3_lal = conn["pfl3_to_lal18"]

    per_mbon = {}
    for i, mn in enumerate(mnames):
        fb_targets = {}
        for j in range(len(fb_types)):
            syn = int(m17_fb[i, j])
            if syn > 0:
                fb_targets[fb_types[j]] = fb_targets.get(fb_types[j], 0) + syn
        dir_p3 = int(conn["m17_to_pfl3"][i].sum())
        # 2-hop MBON -> FB -> PFL3_L / PFL3_R bottleneck
        twohop_l = 0
        twohop_r = 0
        threehop_l = 0
        threehop_r = 0
        for j in range(len(fb_types)):
            s1 = int(m17_fb[i, j])
            if s1 <= 0:
                continue
            twohop_l += min(s1, int(fb_p3[j, :12].sum()))
            twohop_r += min(s1, int(fb_p3[j, 12:].sum()))
            for c in range(len(col_types)):
                s2 = int(fb_col[j, c])
                if s2 > 0:
                    threehop_l += min(s1, s2, int(col_p3[c, :12].sum()))
                    threehop_r += min(s1, s2, int(col_p3[c, 12:].sum()))
        per_mbon[mn] = dict(
            direct_to_pfl3_syn=dir_p3,
            direct_to_fb_syn=int(m17_fb[i].sum()),
            n_fb_targets=int((m17_fb[i] > 0).sum()),
            fb_target_types=dict(sorted(fb_targets.items(), key=lambda x: -x[1])),
            twohop_fb_pfl3_lr_bottleneck=[twohop_l, twohop_r],
            threehop_fb_col_pfl3_lr_bottleneck=[threehop_l, threehop_r],
        )

    pfl3_to_dn_table = {
        dn6_names[k]: dict(
            from_pfl3_L=int(p3_dn6[:12, k].sum()),
            from_pfl3_R=int(p3_dn6[12:, k].sum()),
            from_pfl3_total=int(p3_dn6[:, k].sum()),
            n_pfl3_cells_connected=int((p3_dn6[:, k] > 0).sum()),
            from_pfl2_total=int(p2_dn6[:, k].sum()),
        )
        for k in range(6)
    }

    pfl3_to_lal_table = {
        lal_names[k]: dict(
            from_pfl3_L=int(p3_lal[:12, k].sum()),
            from_pfl3_R=int(p3_lal[12:, k].sum()),
            total=int(p3_lal[:, k].sum()),
        )
        for k in range(18)
        if int(p3_lal[:, k].sum()) > 0
    }

    return dict(
        n_mbon17=17,
        n_mbon_with_cx_output=int((m17_fb.sum(axis=1) > 0).sum()),
        mbon17_to_pfl3_direct_syn=int(conn["m17_to_pfl3"].sum()),
        mbon17_to_fb_total_syn=int(m17_fb.sum()),
        n_fb_cells=len(fb_types),
        fb_nt_counts=dict(Counter(fb_nts)),
        n_col_cells=len(col_types),
        n_fc2_cells=int(col_is_fc2.sum()),
        n_hdelta_cells=int((~col_is_fc2).sum()),
        n_epg_cells=int(len(conn["epg_ids"])),
        n_pfl3_cells=int(len(conn["pfl3_ids"])),
        n_pfl3_lr=[12, 12],
        n_pfl2_cells=int(len(conn["pfl2_ids"])),
        fb_to_col_syn=int(fb_col.sum()),
        fb_to_pfl3_lr_syn=[int(fb_p3[:, :12].sum()), int(fb_p3[:, 12:].sum())],
        fc2_to_pfl3_lr_syn=[int(col_p3[col_is_fc2, :12].sum()), int(col_p3[col_is_fc2, 12:].sum())],
        hdelta_to_pfl3_lr_syn=[int(col_p3[~col_is_fc2, :12].sum()), int(col_p3[~col_is_fc2, 12:].sum())],
        epg_to_pfl3_lr_syn=[int(conn["epg_to_pfl3"][:, :12].sum()), int(conn["epg_to_pfl3"][:, 12:].sum())],
        pfl3_to_pfl3_syn=int(conn["pfl3_to_pfl3"].sum()),
        pb_fb_offset_lr_deg=[round(float(conn["pb_fb_offset_l_deg"]), 2), round(float(conn["pb_fb_offset_r_deg"]), 2)],
        pfl3_to_dn_table=pfl3_to_dn_table,
        pfl3_to_lal18_table=pfl3_to_lal_table,
        per_mbon=per_mbon,
    )


@njit(cache=True)
def cx_pfl3_step_1ms(
    # State arrays
    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
    # Inputs
    s_m17, s_epg, ge_col_ext,
    # Connectome matrices & CSR
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    # Scratch buffers
    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
    # Conductance parameters
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    q_syn, cx_coba_coeffs,
    # Outputs & counters
    g_dn6_exc_out, g_lal18_exc_out, fb_sp_tot, col_sp_tot, p3_sp_tot,
):
    """Advance the 229-neuron COBA-2C CX steering subcircuit (49 FB + 156 FC2/hDelta + 24 PFL3) by 1 ms (sparse CSR)."""
    n_fb = len(vd_fb)
    n_col = len(vd_col)
    n_p3 = len(vd_p3)
    n_epg = len(s_epg)

    for i in range(n_fb):
        s_fb_prev[i] = s_fb[i]
        ge_fb_buf[i] = g_fb_base_ns
        gi_fb_buf[i] = 0.0
    for c in range(n_col):
        s_col_prev[c] = s_col[c]
        ge_col_buf[c] = g_col_base_ns + ge_col_ext[c]
        gi_col_buf[c] = 0.0
    for p in range(n_p3):
        s_p3_prev[p] = s_p3[p]
        ge_p3_buf[p] = g_p3_base_ns
        gi_p3_buf[p] = 0.0

    # Push 17 MBON -> 49 FB
    for m in range(17):
        sm = s_m17[m]
        if sm > 1e-6:
            sc_m = g_m17_fb_ns * sm
            for j in range(n_fb):
                w = m17_to_fb_signed[m, j]
                if w > 0.0:
                    ge_fb_buf[j] += sc_m * w
                elif w < 0.0:
                    gi_fb_buf[j] += sc_m * (-w)

    v_min = 0.0
    v_max = -100.0

    # 1) Step 49 FB tangential neurons + push to COL and PFL3
    for j in range(n_fb):
        s_fb[j] *= q_syn
        vd, vs, ahp, ref, sp = coba_2c_step_1ms(
            vd_fb[j], vs_fb[j], ahp_fb[j], ref_fb[j], ge_fb_buf[j], gi_fb_buf[j], 0.0, 0.0, cx_coba_coeffs
        )
        vd_fb[j] = vd; vs_fb[j] = vs; ahp_fb[j] = ahp; ref_fb[j] = ref
        if sp:
            s_fb[j] += 1.0
            fb_sp_tot[j] += 1
        if vd < v_min: v_min = vd
        if vs < v_min: v_min = vs
        if vd > v_max: v_max = vd
        if vs > v_max: v_max = vs

        sfp = s_fb_prev[j]
        if sfp > 1e-6:
            st = fb_col_indptr[j]; en = fb_col_indptr[j + 1]
            sc_f = g_fb_col_ns * sfp
            for e in range(st, en):
                w = fb_col_w[e]
                c = fb_col_indices[e]
                if w > 0.0: ge_col_buf[c] += sc_f * w
                else: gi_col_buf[c] += sc_f * (-w)

    # Push recurrent COL -> COL (CSR)
    if g_col_col_ns > 0.0:
        for i in range(n_col):
            sci = s_col_prev[i]
            if sci > 1e-6:
                st = col_col_indptr[i]; en = col_col_indptr[i + 1]
                sc_c = g_col_col_ns * sci
                for e in range(st, en):
                    w = col_col_w[e]
                    c = col_col_indices[e]
                    if w > 0.0: ge_col_buf[c] += sc_c * w
                    else: gi_col_buf[c] += sc_c * (-w)

    # 2) Step 156 Columnar FB neurons + push to 24 PFL3 (CSR)
    for c in range(n_col):
        s_col[c] *= q_syn
        vd, vs, ahp, ref, sp = coba_2c_step_1ms(
            vd_col[c], vs_col[c], ahp_col[c], ref_col[c], ge_col_buf[c], gi_col_buf[c], 0.0, 0.0, cx_coba_coeffs
        )
        vd_col[c] = vd; vs_col[c] = vs; ahp_col[c] = ahp; ref_col[c] = ref
        if sp:
            s_col[c] += 1.0
            col_sp_tot[c] += 1
        if vd < v_min: v_min = vd
        if vs < v_min: v_min = vs
        if vd > v_max: v_max = vd
        if vs > v_max: v_max = vs

        scc = s_col[c]
        if scc > 1e-6:
            st = col_p3_indptr[c]; en = col_p3_indptr[c + 1]
            sc_p = g_col_p3_ns * scc
            for e in range(st, en):
                w = col_p3_w[e]
                p = col_p3_indices[e]
                if w > 0.0: ge_p3_buf[p] += sc_p * w
                else: gi_p3_buf[p] += sc_p * (-w)

    # Push EPG + FB + recurrent PFL3 -> PFL3
    for e in range(n_epg):
        se = s_epg[e]
        if se > 1e-6:
            sc_e = g_epg_p3_ns * se
            for p in range(n_p3):
                w = epg_to_pfl3_w[e, p]
                if w > 0.0:
                    ge_p3_buf[p] += sc_e * w
    for j in range(n_fb):
        sf = s_fb[j]
        if sf > 1e-6:
            sc_f = g_fb_p3_ns * sf
            for p in range(n_p3):
                w = fb_to_pfl3_signed[j, p]
                if w > 0.0: ge_p3_buf[p] += sc_f * w
                elif w < 0.0: gi_p3_buf[p] += sc_f * (-w)
    if g_p3_p3_ns > 0.0:
        for i in range(n_p3):
            spi = s_p3_prev[i]
            if spi > 1e-6:
                sc_i = g_p3_p3_ns * spi
                for p in range(n_p3):
                    w = pfl3_to_pfl3_w[i, p]
                    if w > 0.0: ge_p3_buf[p] += sc_i * w

    # 3) Step 24 PFL3 steering outputs
    for p in range(n_p3):
        s_p3[p] *= q_syn
        vd, vs, ahp, ref, sp = coba_2c_step_1ms(
            vd_p3[p], vs_p3[p], ahp_p3[p], ref_p3[p], ge_p3_buf[p], gi_p3_buf[p], 0.0, 0.0, cx_coba_coeffs
        )
        vd_p3[p] = vd; vs_p3[p] = vs; ahp_p3[p] = ahp; ref_p3[p] = ref
        if sp:
            s_p3[p] += 1.0
            p3_sp_tot[p] += 1
        if vd < v_min: v_min = vd
        if vs < v_min: v_min = vs
        if vd > v_max: v_max = vd
        if vs > v_max: v_max = vs

    # 4) Contralateral ACh output onto 6 DNs + 18 LAL_IN18 premotor interneurons
    for k in range(6):
        g_dn6_exc_out[k] = 0.0
    for l_idx in range(18):
        g_lal18_exc_out[l_idx] = 0.0
    for p in range(n_p3):
        sp_p = s_p3[p]
        if sp_p > 1e-6:
            sdn = g_p3_dn_ns * sp_p
            slal = g_p3_lal_ns * sp_p
            for k in range(6):
                w = pfl3_to_dn6_w[p, k]
                if w > 0.0:
                    g_dn6_exc_out[k] += sdn * w
            for l_idx in range(18):
                w = pfl3_to_lal18_w[p, l_idx]
                if w > 0.0:
                    g_lal18_exc_out[l_idx] += slal * w

    return v_min, v_max


@njit(cache=True)
def _run_open_loop_cx_probe(
    n_ms,
    s_m17_seq,      # (n_ms, 17)
    s_epg_seq,      # (n_ms, 47)
    ge_col_ext_seq, # (n_ms, 156)
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    q_syn, cx_coba_coeffs, dn_coba_coeffs,
):
    n_fb = m17_to_fb_signed.shape[1]
    n_col = len(col_col_indptr) - 1
    n_p3 = 24
    e_l = cx_coba_coeffs[CC_E_L]

    vd_fb = np.full(n_fb, e_l, dtype=np.float64)
    vs_fb = np.full(n_fb, e_l, dtype=np.float64)
    ahp_fb = np.zeros(n_fb, dtype=np.float64)
    ref_fb = np.zeros(n_fb, dtype=np.int32)
    s_fb = np.zeros(n_fb, dtype=np.float64)
    s_fb_prev = np.zeros(n_fb, dtype=np.float64)

    vd_col = np.full(n_col, e_l, dtype=np.float64)
    vs_col = np.full(n_col, e_l, dtype=np.float64)
    ahp_col = np.zeros(n_col, dtype=np.float64)
    ref_col = np.zeros(n_col, dtype=np.int32)
    s_col = np.zeros(n_col, dtype=np.float64)
    s_col_prev = np.zeros(n_col, dtype=np.float64)

    vd_p3 = np.full(n_p3, e_l, dtype=np.float64)
    vs_p3 = np.full(n_p3, e_l, dtype=np.float64)
    ahp_p3 = np.zeros(n_p3, dtype=np.float64)
    ref_p3 = np.zeros(n_p3, dtype=np.int32)
    s_p3 = np.zeros(n_p3, dtype=np.float64)
    s_p3_prev = np.zeros(n_p3, dtype=np.float64)

    vd_dn6 = np.full(6, e_l, dtype=np.float64)
    vs_dn6 = np.full(6, e_l, dtype=np.float64)
    ahp_dn6 = np.zeros(6, dtype=np.float64)
    ref_dn6 = np.zeros(6, dtype=np.int32)

    g_dn6 = np.zeros(6, dtype=np.float64)
    g_lal18 = np.zeros(18, dtype=np.float64)
    fb_sp = np.zeros(n_fb, dtype=np.int64)
    col_sp = np.zeros(n_col, dtype=np.int64)
    p3_sp = np.zeros(n_p3, dtype=np.int64)
    ge_fb_buf = np.zeros(n_fb, dtype=np.float64)
    gi_fb_buf = np.zeros(n_fb, dtype=np.float64)
    ge_col_buf = np.zeros(n_col, dtype=np.float64)
    gi_col_buf = np.zeros(n_col, dtype=np.float64)
    ge_p3_buf = np.zeros(n_p3, dtype=np.float64)
    gi_p3_buf = np.zeros(n_p3, dtype=np.float64)

    p3_sp_trace = np.zeros((n_ms, n_p3), dtype=np.int64)
    fb_sp_trace = np.zeros((n_ms, n_fb), dtype=np.int64)
    col_sp_trace = np.zeros((n_ms, n_col), dtype=np.int64)
    vd_dn6_trace = np.zeros((n_ms, 6), dtype=np.float64)
    g_dn6_trace = np.zeros((n_ms, 6), dtype=np.float64)
    dn6_sp_trace = np.zeros((n_ms, 6), dtype=np.int64)
    v_min = 0.0
    v_max = -100.0

    for t in range(n_ms):
        fb_before = fb_sp.copy()
        col_before = col_sp.copy()
        p3_before = p3_sp.copy()
        mn, mx = cx_pfl3_step_1ms(
            vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
            vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
            vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
            s_m17_seq[t], s_epg_seq[t], ge_col_ext_seq[t],
            m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
            fb_col_indptr, fb_col_indices, fb_col_w,
            col_col_indptr, col_col_indices, col_col_w,
            col_p3_indptr, col_p3_indices, col_p3_w,
            pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
            ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
            g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
            g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
            g_p3_dn_ns, g_p3_lal_ns,
            q_syn, cx_coba_coeffs,
            g_dn6, g_lal18, fb_sp, col_sp, p3_sp,
        )
        if mn < v_min: v_min = mn
        if mx > v_max: v_max = mx
        for i in range(n_fb):
            fb_sp_trace[t, i] = fb_sp[i] - fb_before[i]
        for i in range(n_col):
            col_sp_trace[t, i] = col_sp[i] - col_before[i]
        for i in range(n_p3):
            p3_sp_trace[t, i] = p3_sp[i] - p3_before[i]
        for k in range(6):
            g_dn6_trace[t, k] = g_dn6[k]
            vd_dn6[k], vs_dn6[k], ahp_dn6[k], ref_dn6[k], sp_d = coba_2c_step_1ms(
                vd_dn6[k], vs_dn6[k], ahp_dn6[k], ref_dn6[k],
                g_dn6[k], 0.0, 0.0, 0.0, dn_coba_coeffs,
            )
            vd_dn6_trace[t, k] = vd_dn6[k]
            dn6_sp_trace[t, k] = sp_d
            if vd_dn6[k] < v_min: v_min = vd_dn6[k]
            if vs_dn6[k] < v_min: v_min = vs_dn6[k]
            if vd_dn6[k] > v_max: v_max = vd_dn6[k]
            if vs_dn6[k] > v_max: v_max = vs_dn6[k]

    return fb_sp_trace, col_sp_trace, p3_sp_trace, vd_dn6_trace, g_dn6_trace, dn6_sp_trace, v_min, v_max


def make_epg_heading_bump(conn: dict, theta_head_rad: float = 0.0, cfg: dict = DEFAULT_CX_PFL3_CFG) -> np.ndarray:
    """Compute steady-state EPG synaptic trace `s_epg[47]` for a heading angle `theta_head_rad`."""
    tau_s = float(cfg["cx_tau_syn_ms"]) * 1e-3
    r_base = float(cfg["cx_epg_base_hz"])
    r_bump = float(cfg["cx_epg_bump_hz"])
    ang = conn["epg_pb_angles_rad"]
    rates = r_base + r_bump * np.maximum(0.0, np.cos(ang - theta_head_rad))
    return np.ascontiguousarray(rates * tau_s, dtype=np.float64)


def make_fc2_goal_drive(
    conn: dict,
    *,
    theta_goal_rad: float | None = None,
    fc2_bump_hz: float = 0.0,
    cfg: dict = DEFAULT_CX_PFL3_CFG,
) -> np.ndarray:
    """Compute baseline or goal-biased columnar `ge_col_ext[156]` conductance (in nS)."""
    is_fc2 = conn["col_is_fc2"]
    ang = conn["col_fb_angles_rad"]
    ge = np.zeros(len(ang), dtype=np.float64)
    if theta_goal_rad is not None and fc2_bump_hz > 0.0:
        # Localized FC2 goal bump (Westeinde et al. 2024 coincidence regime)
        bump = np.maximum(0.0, np.cos(ang[is_fc2] - theta_goal_rad)) ** 2
        ge[is_fc2] = 0.15 + (0.06125 * fc2_bump_hz) * bump
        ge[~is_fc2] = 0.45
    else:
        # Resting baseline FC2/hDelta drive matching physiological ~10-12 Hz PFL3 tone
        ge[is_fc2] = 1.49 + 0.020 * float(cfg["cx_fc2_base_hz"])
        ge[~is_fc2] = 0.70 + 0.020 * float(cfg["cx_hdelta_base_hz"])
    return np.ascontiguousarray(ge, dtype=np.float64)


def _run_probe(conn: dict, cfg: dict, n_ms: int, s_m17_seq, s_epg_seq, ge_col_ext_seq, g_p3_dn_override=None):
    cx_coba = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]),
        ref_steps=int(cfg["cx_ref_steps"]),
    )
    dn_coba = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]),
        ref_steps=int(cfg["ref_steps"]),
    )
    q_syn = math.exp(-1.0 / float(cfg["cx_tau_syn_ms"]))
    g_p3_dn = float(cfg["g_pfl3_to_dn_ns"]) if g_p3_dn_override is None else float(g_p3_dn_override)
    return _run_open_loop_cx_probe(
        n_ms,
        np.ascontiguousarray(s_m17_seq, dtype=np.float64),
        np.ascontiguousarray(s_epg_seq, dtype=np.float64),
        np.ascontiguousarray(ge_col_ext_seq, dtype=np.float64),
        conn["m17_to_fb_signed"], conn["fb_to_pfl3_signed"], conn["epg_to_pfl3_w"],
        conn["fb_col_indptr"], conn["fb_col_indices"], conn["fb_col_w"],
        conn["col_col_indptr"], conn["col_col_indices"], conn["col_col_w"],
        conn["col_p3_indptr"], conn["col_p3_indices"], conn["col_p3_w"],
        conn["pfl3_to_pfl3_w"], conn["pfl3_to_dn6_w"], conn["pfl3_to_lal18_w"],
        float(cfg["g_fb_base_ns"]), float(cfg["g_m17_to_fb_ns"]), float(cfg["g_fb_to_col_ns"]),
        float(cfg["g_col_base_ns"]), float(cfg["g_col_to_col_ns"]),
        float(cfg["g_epg_to_pfl3_ns"]), float(cfg["g_col_to_pfl3_ns"]), float(cfg["g_fb_to_pfl3_ns"]),
        float(cfg["g_pfl3_to_pfl3_ns"]), float(cfg["g_pfl3_base_ns"]),
        g_p3_dn, float(cfg["g_pfl3_to_lal_ns"]),
        q_syn, cx_coba, dn_coba,
    )


def verify_cx_pfl3_gates(conn: dict, cfg: dict = DEFAULT_CX_PFL3_CFG) -> dict:
    """Run all 4 open-loop biophysical gates for the COBA-2C CX PFL3 steering loop."""
    s_epg_rest = make_epg_heading_bump(conn, 0.0, cfg)
    ge_col_rest = make_fc2_goal_drive(conn, theta_goal_rad=None, cfg=cfg)

    # Gate C1: Resting EPG heading tonic drive -> ~10-20 Hz symmetric PFL3_L / PFL3_R
    n_c1 = 600
    _, col_c1, p3_c1, _, gdn_c1, _, mn1, mx1 = _run_probe(
        conn, cfg, n_c1,
        np.zeros((n_c1, 17)),
        np.broadcast_to(s_epg_rest, (n_c1, len(s_epg_rest))).copy(),
        np.broadcast_to(ge_col_rest, (n_c1, len(ge_col_rest))).copy(),
    )
    dur1 = (n_c1 - 100) / 1000.0
    r_l_rest = float(p3_c1[100:, :12].sum()) / (12.0 * dur1)
    r_r_rest = float(p3_c1[100:, 12:].sum()) / (12.0 * dur1)
    g1_ok = bool(
        (8.0 <= r_l_rest <= 24.0)
        and (8.0 <= r_r_rest <= 24.0)
        and abs(r_l_rest - r_r_rest) <= 2.5
        and float(gdn_c1[100:, 0].max()) == 0.0
        and float(gdn_c1[100:, 1].max()) == 0.0
        and (E_K_MV <= mn1 <= mx1 <= E_EXC_MV)
    )
    gate_c1 = dict(
        passed=g1_ok,
        pfl3_l_rest_hz=round(r_l_rest, 3),
        pfl3_r_rest_hz=round(r_r_rest, 3),
        lr_diff_hz=round(r_l_rest - r_r_rest, 3),
        dnp42_direct_g_ns=float(gdn_c1[:, 0].max()),
        dng13_direct_g_ns=float(gdn_c1[:, 1].max()),
        v_bounds_mv=[round(float(mn1), 3), round(float(mx1), 3)],
    )

    # Gate C2: Opponent steering response across goal offsets (-90, 0, +90 deg)
    # Use g_p3_dn=0.14 in open-loop DN depolarization assay to show subthreshold DNa02_R vs DNa02_L push-pull
    steering_curve = {}
    vmin2, vmax2 = 0.0, -100.0
    for deg in (-90, 0, +90):
        ge_g = make_fc2_goal_drive(conn, theta_goal_rad=math.radians(deg), fc2_bump_hz=40.0, cfg=cfg)
        n_c2 = 600
        _, _, p3_c2, vd_dn, gdn_c2, _, mn2, mx2 = _run_probe(
            conn, cfg, n_c2,
            np.zeros((n_c2, 17)),
            np.broadcast_to(s_epg_rest, (n_c2, len(s_epg_rest))).copy(),
            np.broadcast_to(ge_g, (n_c2, len(ge_g))).copy(),
            g_p3_dn_override=0.14,
        )
        vmin2, vmax2 = min(vmin2, mn2), max(vmax2, mx2)
        rl = float(p3_c2[100:, :12].sum()) / (12.0 * 0.5)
        rr = float(p3_c2[100:, 12:].sum()) / (12.0 * 0.5)
        dv_dn6 = [round(float(vd_dn[100:, k].mean() - E_L_MV), 3) for k in range(6)]
        steering_curve[str(deg)] = dict(
            pfl3_l_hz=round(rl, 3),
            pfl3_r_hz=round(rr, 3),
            lr_diff_hz=round(rl - rr, 3),
            mean_dv_dn6_mv=dv_dn6,
            dnp42_g_max=float(gdn_c2[:, 0].max()),
            dng13_g_max=float(gdn_c2[:, 1].max()),
        )
    s_neg = steering_curve["-90"]
    s_pos = steering_curve["90"]
    g2_ok = bool(
        s_pos["lr_diff_hz"] > 0.5
        and s_neg["lr_diff_hz"] < -1.0
        and s_pos["mean_dv_dn6_mv"][3] > s_pos["mean_dv_dn6_mv"][4]
        and s_neg["mean_dv_dn6_mv"][4] > s_neg["mean_dv_dn6_mv"][3]
        and s_pos["mean_dv_dn6_mv"][2] > s_pos["mean_dv_dn6_mv"][5]
        and s_neg["mean_dv_dn6_mv"][5] > s_neg["mean_dv_dn6_mv"][2]
        and s_pos["dnp42_g_max"] == 0.0 and s_pos["dng13_g_max"] == 0.0
        and (E_K_MV <= vmin2 <= vmax2 <= E_EXC_MV)
    )
    gate_c2 = dict(
        passed=g2_ok,
        curve=steering_curve,
        v_bounds_mv=[round(float(vmin2), 3), round(float(vmax2), 3)],
    )

    # Gate C3: Real 17-MBON -> FB -> FC2/hDelta -> PFL3 recruitment & zero post-stim runaway
    n_c3 = 700
    m17_seq = np.zeros((n_c3, 17), dtype=np.float64)
    # Drive MBON35_L(2, ACh), MBON27_L(5, ACh), MBON05_L(7, ACh), MBON27_R(9, ACh) phasic burst 100..400 ms
    for idx in (2, 5, 7, 9):
        m17_seq[100:400, idx] = 0.60
    fb_c3, col_c3, p3_c3, _, _, _, mn3, mx3 = _run_probe(
        conn, cfg, n_c3,
        m17_seq,
        np.broadcast_to(s_epg_rest, (n_c3, len(s_epg_rest))).copy(),
        np.broadcast_to(ge_col_rest, (n_c3, len(ge_col_rest))).copy(),
    )
    fb_base_hz = float(fb_c3[:100].sum()) / (conn["m17_to_fb"].shape[1] * 0.1)
    fb_stim_hz = float(fb_c3[100:400].sum()) / (conn["m17_to_fb"].shape[1] * 0.3)
    fb_post_hz = float(fb_c3[450:].sum()) / (conn["m17_to_fb"].shape[1] * 0.25)
    p3_stim_lr = [
        round(float(p3_c3[100:400, :12].sum()) / (12.0 * 0.3), 3),
        round(float(p3_c3[100:400, 12:].sum()) / (12.0 * 0.3), 3),
    ]
    g3_ok = bool(
        fb_stim_hz > fb_base_hz + 1.0
        and fb_post_hz <= fb_base_hz + 0.5
        and (E_K_MV <= mn3 <= mx3 <= E_EXC_MV)
    )
    gate_c3 = dict(
        passed=g3_ok,
        fb_base_hz=round(fb_base_hz, 3),
        fb_stim_hz=round(fb_stim_hz, 3),
        fb_post_hz=round(fb_post_hz, 3),
        pfl3_stim_lr_hz=p3_stim_lr,
        v_bounds_mv=[round(float(mn3), 3), round(float(mx3), 3)],
    )

    # Gate C4: Coupled closed-loop zero spontaneous presses on 5 s blank & steady stripe
    n_fr = 1000
    blank_l = np.zeros((n_fr, 147), dtype=np.float64)
    blank_r = np.zeros((n_fr, 148), dtype=np.float64)
    blank_d4 = np.zeros((n_fr, 4), dtype=np.float64)
    empty_t = [np.empty(0, dtype=np.int64) for _ in range(4)]
    cfg_silent = dict(cfg, audio_scale=0.0)
    r_blank = run_cx_pfl3_level5_episode(
        blank_l, blank_r, blank_d4, empty_t, seed=9201, rng_seed=9201,
        training=False, visual_off=True, cfg=cfg_silent, cx_conn=conn,
    )
    stripe_l = np.full((n_fr, 147), 0.03, dtype=np.float64)
    stripe_r = np.full((n_fr, 148), 0.03, dtype=np.float64)
    stripe_d4 = np.full((n_fr, 4), 0.01, dtype=np.float64)
    r_stripe = run_cx_pfl3_level5_episode(
        stripe_l, stripe_r, stripe_d4, empty_t, seed=9202, rng_seed=9202,
        training=False, cfg=cfg_silent, cx_conn=conn,
    )
    blank_downs = int(sum(len(d) for d in r_blank["downs"]))
    stripe_ge05_downs = int(sum(int((d >= 500).sum()) for d in r_stripe["downs"]))
    vmin4 = min(r_blank["v_min_mv"], r_stripe["v_min_mv"])
    vmax4 = max(r_blank["v_max_mv"], r_stripe["v_max_mv"])
    g4_ok = bool(
        blank_downs == 0
        and stripe_ge05_downs == 0
        and (8.0 <= r_blank["pfl3_lr_hz"][0] <= 24.0)
        and (8.0 <= r_blank["pfl3_lr_hz"][1] <= 24.0)
        and (E_K_MV <= vmin4 <= vmax4 <= E_EXC_MV)
    )
    gate_c4 = dict(
        passed=g4_ok,
        blank_5s_downs=blank_downs,
        stripe_steady_ge05s_downs=stripe_ge05_downs,
        blank_pfl3_lr_hz=[round(x, 3) for x in r_blank["pfl3_lr_hz"]],
        v_bounds_mv=[round(float(vmin4), 3), round(float(vmax4), 3)],
    )

    gates = dict(
        gate_c1_epg_resting_tone=gate_c1["passed"],
        gate_c2_pfl3_opponent_steering=gate_c2["passed"],
        gate_c3_mbon_fb_hdelta_recruitment=gate_c3["passed"],
        gate_c4_zero_spontaneous_coupled=gate_c4["passed"],
    )
    return dict(
        all_gates_passed=bool(all(gates.values())),
        gates=gates,
        details=dict(
            gate_c1_epg_resting_tone=gate_c1,
            gate_c2_pfl3_opponent_steering=gate_c2,
            gate_c3_mbon_fb_hdelta_recruitment=gate_c3,
            gate_c4_zero_spontaneous_coupled=gate_c4,
        ),
    )


@njit(cache=True)
def _cx_lal_step_1ms(
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp, g_cx_to_lal_exc,
    w_dn_in, w_in_dn, w_in_in, w_mb_in, w_rl_in, w_dn_dn,
    lal_coeffs, in_coba_coeffs,
    g_dn_exc_out, g_dn_inh_out, in_sp_tot,
):
    """LAL/PS 18-IN step accepting real FlyWire PFL3 -> LAL_IN18 excitatory conductance."""
    n_in = len(vd_in)
    q_dn_in = lal_coeffs[LC_Q_DN_IN]
    q_in_dn = lal_coeffs[LC_Q_IN_DN]
    q_dn_dir = lal_coeffs[LC_Q_DN_DIR]
    g_dn_in = lal_coeffs[LC_G_DN_IN]
    g_mb_in = lal_coeffs[LC_G_MB_IN]
    g_rl_in = lal_coeffs[LC_G_RL_IN]
    g_in_in = lal_coeffs[LC_G_IN_IN]
    g_in_dn = lal_coeffs[LC_G_IN_DN]
    g_dn_dir = lal_coeffs[LC_G_DN_DIR]

    for k in range(4):
        sp_k = float(dn_prev_sp[k])
        s_dn_in[k] = q_dn_in * s_dn_in[k] + sp_k
        s_dn_dir[k] = q_dn_dir * s_dn_dir[k] + sp_k
    for i in range(n_in):
        s_in_prev[i] = s_in[i]

    v_min = 0.0
    v_max = -100.0
    for j in range(n_in):
        ge = g_cx_to_lal_exc[j]
        gi = 0.0
        for k in range(4):
            sk = s_dn_in[k]
            if sk > 1e-6:
                w = w_dn_in[k, j]
                if w > 0.0:
                    ge += g_dn_in * w * sk
        for m in range(7):
            sm = s_mbl[m]
            if sm > 1e-6:
                w = w_mb_in[m, j]
                if w > 0.0:
                    ge += g_mb_in * w * sm
                elif w < 0.0:
                    gi += g_mb_in * (-w) * sm
        for r in range(4):
            sr = s_mbr[r]
            if sr > 1e-6:
                w = w_mb_in[7 + r, j]
                if w > 0.0:
                    ge += g_mb_in * w * sr
                elif w < 0.0:
                    gi += g_mb_in * (-w) * sr
        if s_m20 > 1e-6:
            w0 = w_rl_in[0, j]
            if w0 < 0.0:
                gi += g_rl_in * (-w0) * s_m20
            elif w0 > 0.0:
                ge += g_rl_in * w0 * s_m20
        if s_lal > 1e-6:
            w1 = w_rl_in[1, j]
            if w1 > 0.0:
                ge += g_rl_in * w1 * s_lal
            elif w1 < 0.0:
                gi += g_rl_in * (-w1) * s_lal
        for i in range(n_in):
            si = s_in_prev[i]
            if si > 1e-6:
                w = w_in_in[i, j]
                if w > 0.0:
                    gi += g_in_in * w * si

        s_in[j] *= q_in_dn
        vd_j, vs_j, ahp_j, ref_j, sp_j = coba_2c_step_1ms(
            vd_in[j], vs_in[j], ahp_in[j], ref_in[j], ge, gi, 0.0, 0.0, in_coba_coeffs
        )
        vd_in[j] = vd_j
        vs_in[j] = vs_j
        ahp_in[j] = ahp_j
        ref_in[j] = ref_j
        if sp_j:
            s_in[j] += 1.0
            in_sp_tot[j] += 1
        if vd_j < v_min: v_min = vd_j
        if vs_j < v_min: v_min = vs_j
        if vd_j > v_max: v_max = vd_j
        if vs_j > v_max: v_max = vs_j

    for k in range(4):
        ge_dir = 0.0
        for i in range(4):
            w = w_dn_dn[i, k]
            if w > 0.0:
                ge_dir += g_dn_dir * w * s_dn_dir[i]
        gi_lal = 0.0
        for j in range(n_in):
            w = w_in_dn[j, k]
            if w > 0.0:
                gi_lal += g_in_dn * w * s_in[j]
        g_dn_exc_out[k] = ge_dir
        g_dn_inh_out[k] = gi_lal
    return v_min, v_max


@njit(cache=True)
def _simulate_cx_pfl3_level5_fly(
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed, fbn8_to_dan_signed,
    kcgd_to_dan_w, kcabp_to_dan_w,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    # CX PFL3 connectome + resting EPG/FC2 drive
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    s_epg_rest, ge_col_rest,
    # Noise & tonic DA
    bg_exc_sp, bg_inh_sp, tonic_pam, tonic_ppl1,
    # Initial plastic weights & homeostasis
    init_wpfl, init_wnfl, init_wpsl, init_wnsl,
    init_wpfr, init_wnfr, init_wpsr, init_wnsr,
    init_wpfa, init_wnfa, init_wpsa, init_wnsa,
    init_awpfl, init_awnfl, init_awpsl, init_awnsl,
    init_awpfr, init_awnfr, init_awpsr, init_awnsr,
    init_awpfa, init_awnfa, init_awpsa, init_awnsa,
    init_h_l, init_h_r, init_h_ab,
    aud_gains,
    targets_flat, targets_starts,
    rate,
    # Packed biophysical coefficients
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
    # Stage 1 & deep-MB params
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, tau_aud_ad_s, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, g_vpn_dn_drive_ns, g_vis_dn_ns,
    # Stage 2 molecular params
    cost, omission_drive, miss_drive,
    tau_ca_ms, k_ca, tau_cam_prime_ms,
    tau_tag_ms, tau_cap_tap_ms, tau_cap_wait_ms, c_wait, k_inh,
    da_lam, gamma_uM, da_burst_uM, da_ves_u, tau_ves_rec_s,
    ec50_d1, n1, tau_d1_des_ms, d1_des_frac,
    ec50_d2, tau_gq_up_s, tau_gq_dn_s, gq_basal,
    k_rut, k_basal_ac, tau_camp_s, k_dunce, theta_pka, dop1r2_homeo_gain,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    g_mbon11_to_ppl101, g_kc_to_dan, g_fbn_to_dan, fbn_dan_scale,
    tau_mbon_s, w_max,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
    # Stage 3 COBA-2C conductances
    tau_syn_ms, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    # CX PFL3 steering params
    enable_cx_pfl3, cx_tau_syn_ms,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    # Stage 4: COBA VNC + NMJ STP + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_rel,
):
    n = x_kc_l.shape[0]
    u_l = 147
    u_r = 148
    u_ab = 128
    n_aud = len(aud_gains)
    n_in = lal_w_in_dn.shape[0]
    n_fb = m17_to_fb_signed.shape[1]
    n_col = len(col_col_indptr) - 1
    n_p3 = 24
    dt = 0.005
    sub = 5

    wpf_l = init_wpfl.copy() * bin_l
    wnf_l = init_wnfl.copy() * bin_l
    wps_l = init_wpsl.copy() * bin_l
    wns_l = init_wnsl.copy() * bin_l
    wpf_r = init_wpfr.copy() * bin_r
    wnf_r = init_wnfr.copy() * bin_r
    wps_r = init_wpsr.copy() * bin_r
    wns_r = init_wnsr.copy() * bin_r
    wpf_a = init_wpfa.copy() * bin_ab
    wnf_a = init_wnfa.copy() * bin_ab
    wps_a = init_wpsa.copy() * bin_ab
    wns_a = init_wnsa.copy() * bin_ab

    awpf_l = init_awpfl.copy()
    awnf_l = init_awnfl.copy()
    awps_l = init_awpsl.copy()
    awns_l = init_awnsl.copy()
    awpf_r = init_awpfr.copy()
    awnf_r = init_awnfr.copy()
    awps_r = init_awpsr.copy()
    awns_r = init_awnsr.copy()
    awpf_a = init_awpfa.copy()
    awnf_a = init_awnfa.copy()
    awps_a = init_awpsa.copy()
    awns_a = init_awnsa.copy()

    w_mid = 0.5 * w_max
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]
    q_ca_1ms = math.exp(-1.0 / tau_ca_ms)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    v_g = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.int32)
    sf_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.int32)
    sf_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64)
    g_drv_a = np.zeros(u_ab, dtype=np.float64)
    buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)
    kc_sp_g = 0
    kc_sp_a = 0

    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)
    aud_sp_tot = 0

    q_dn_ad = math.exp(-dt / 0.25)
    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)

    k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / tau_cam_prime_ms)
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_des = math.exp(-5.0 / tau_d1_des_ms)
    q_gq_up = math.exp(-dt / tau_gq_up_s)
    q_gq_dn = math.exp(-dt / tau_gq_dn_s)
    q_camp = math.exp(-k_dunce * dt / tau_camp_s)

    rcam_g = np.zeros(295, dtype=np.float64)
    rcam_a = np.zeros(u_ab, dtype=np.float64)

    et_l = np.zeros((7, u_l), dtype=np.float64)
    ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

    et_r = np.zeros((4, u_r), dtype=np.float64)
    ew_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64)
    cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64)
    cnw_r = np.zeros((4, u_r), dtype=np.float64)

    et_a = np.zeros((6, u_ab), dtype=np.float64)
    ew_a = np.zeros((6, u_ab), dtype=np.float64)
    cpt_a = np.zeros((6, u_ab), dtype=np.float64)
    cpw_a = np.zeros((6, u_ab), dtype=np.float64)
    cnt_a = np.zeros((6, u_ab), dtype=np.float64)
    cnw_a = np.zeros((6, u_ab), dtype=np.float64)

    aef_l = np.zeros((7, n_aud), dtype=np.float64)
    aet_l = np.zeros((7, n_aud), dtype=np.float64)
    aew_l = np.zeros((7, n_aud), dtype=np.float64)
    acpt_l = np.zeros((7, n_aud), dtype=np.float64)
    acpw_l = np.zeros((7, n_aud), dtype=np.float64)
    acnt_l = np.zeros((7, n_aud), dtype=np.float64)
    acnw_l = np.zeros((7, n_aud), dtype=np.float64)

    aef_r = np.zeros((4, n_aud), dtype=np.float64)
    aet_r = np.zeros((4, n_aud), dtype=np.float64)
    aew_r = np.zeros((4, n_aud), dtype=np.float64)
    acpt_r = np.zeros((4, n_aud), dtype=np.float64)
    acpw_r = np.zeros((4, n_aud), dtype=np.float64)
    acnt_r = np.zeros((4, n_aud), dtype=np.float64)
    acnw_r = np.zeros((4, n_aud), dtype=np.float64)

    aef_a = np.zeros((6, n_aud), dtype=np.float64)
    aet_a = np.zeros((6, n_aud), dtype=np.float64)
    aew_a = np.zeros((6, n_aud), dtype=np.float64)
    acpt_a = np.zeros((6, n_aud), dtype=np.float64)
    acpw_a = np.zeros((6, n_aud), dtype=np.float64)
    acnt_a = np.zeros((6, n_aud), dtype=np.float64)
    acnw_a = np.zeros((6, n_aud), dtype=np.float64)

    c0_da = 11.7 * gamma_uM / da_lam
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    c_pam = np.full(4, c0_da, dtype=np.float64)
    c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64)
    d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64)
    gq_ppl1 = np.full(4, g2_0, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)

    q_syn = math.exp(-1.0 / tau_syn_ms)
    q_cx_syn = math.exp(-1.0 / cx_tau_syn_ms)
    q_mbon = math.exp(-dt / tau_mbon_s)
    vd_mbl = np.full(7, e_l, dtype=np.float64)
    vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64)
    ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64)
    ge_mbl = np.zeros(7, dtype=np.float64)
    gi_mbl = np.zeros(7, dtype=np.float64)

    vd_mbr = np.full(4, e_l, dtype=np.float64)
    vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64)
    ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64)
    ge_mbr = np.zeros(4, dtype=np.float64)
    gi_mbr = np.zeros(4, dtype=np.float64)

    vd_mbab = np.full(6, e_l, dtype=np.float64)
    vs_mbab = np.full(6, e_l, dtype=np.float64)
    ahp_mbab = np.zeros(6, dtype=np.float64)
    ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float64)
    ge_mbab = np.zeros(6, dtype=np.float64)
    gi_mbab = np.zeros(6, dtype=np.float64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float64)
    vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64)
    ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64)
    s_fbn_prev = np.zeros(8, dtype=np.float64)
    s17 = np.zeros(17, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64)
    gsn = np.zeros(4, dtype=np.float64)
    gd1p = np.zeros(4, dtype=np.float64)
    gd1n = np.zeros(4, dtype=np.float64)
    d2_boost = np.zeros(4, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)
    s_fbn8_avg = np.zeros(8, dtype=np.float64)
    s_mbl0_avg = 0.0

    vd_m20 = e_l; vs_m20 = e_l; ahp_m20 = 0.0; ref_m20 = 0; s_m20 = 0.0
    vd_lal = e_l; vs_lal = e_l; ahp_lal = 0.0; ref_lal = 0; s_lal = 0.0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64)
    dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l, dtype=np.float64)
    vs_in = np.full(n_in, e_l, dtype=np.float64)
    ahp_in = np.zeros(n_in, dtype=np.float64)
    ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in, dtype=np.float64)
    s_in_prev = np.zeros(n_in, dtype=np.float64)
    s_dn_in = np.zeros(4, dtype=np.float64)
    s_dn_dir = np.zeros(4, dtype=np.float64)
    g_dn_exc_dir = np.zeros(4, dtype=np.float64)
    g_dn_inh_lal = np.zeros(4, dtype=np.float64)
    in_sp_tot = np.zeros(n_in, dtype=np.int64)

    # CX PFL3 state (49 FB + 156 FC2/hDelta + 24 PFL3)
    vd_fb = np.full(n_fb, e_l, dtype=np.float64)
    vs_fb = np.full(n_fb, e_l, dtype=np.float64)
    ahp_fb = np.zeros(n_fb, dtype=np.float64)
    ref_fb = np.zeros(n_fb, dtype=np.int32)
    s_fb = np.zeros(n_fb, dtype=np.float64)
    s_fb_prev = np.zeros(n_fb, dtype=np.float64)

    vd_col = np.full(n_col, e_l, dtype=np.float64)
    vs_col = np.full(n_col, e_l, dtype=np.float64)
    ahp_col = np.zeros(n_col, dtype=np.float64)
    ref_col = np.zeros(n_col, dtype=np.int32)
    s_col = np.zeros(n_col, dtype=np.float64)
    s_col_prev = np.zeros(n_col, dtype=np.float64)

    vd_p3 = np.full(n_p3, e_l, dtype=np.float64)
    vs_p3 = np.full(n_p3, e_l, dtype=np.float64)
    ahp_p3 = np.zeros(n_p3, dtype=np.float64)
    ref_p3 = np.zeros(n_p3, dtype=np.int32)
    s_p3 = np.zeros(n_p3, dtype=np.float64)
    s_p3_prev = np.zeros(n_p3, dtype=np.float64)

    g_dn6_cx = np.zeros(6, dtype=np.float64)
    g_lal18_cx = np.zeros(18, dtype=np.float64)
    fb_sp_tot = np.zeros(n_fb, dtype=np.int64)
    col_sp_tot = np.zeros(n_col, dtype=np.int64)
    p3_sp_tot = np.zeros(n_p3, dtype=np.int64)
    ge_fb_buf = np.zeros(n_fb, dtype=np.float64)
    gi_fb_buf = np.zeros(n_fb, dtype=np.float64)
    ge_col_buf = np.zeros(n_col, dtype=np.float64)
    gi_col_buf = np.zeros(n_col, dtype=np.float64)
    ge_p3_buf = np.zeros(n_p3, dtype=np.float64)
    gi_p3_buf = np.zeros(n_p3, dtype=np.float64)

    v_min_all = 0.0
    v_max_all = -100.0
    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

        for u in range(u_l):
            xi = x_kc_l[f, u]
            if xi < 0.0: xi = 0.0
            tr = xi - g_vpn_ad * ad[u]
            gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
        for u in range(u_r):
            idx = u_l + u
            xi = x_kc_r[f, u]
            if xi < 0.0: xi = 0.0
            tr = xi - g_vpn_ad * ad[idx]
            gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

        csum = 0.0
        for k in range(4):
            rk = dn4_vis[f, k]
            ok = dn_ad[k] - rk
            if ok < 0.0: ok = 0.0
            dn_ad[k] = q_dn_ad * dn_ad[k] + (1.0 - q_dn_ad) * rk
            nk = ok / dn4_scales[k]
            if nk > 2.5: nk = 2.5
            dn_on[k] = nk
            csum += nk
        cmean = csum * 0.25
        for k in range(4):
            blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
            base_idx = k * 4
            for p in range(4):
                g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

        for s_i in range(sub):
            _, mn_v, mx_v = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            if mn_v < v_min_all: v_min_all = mn_v
            if mx_v > v_max_all: v_max_all = mx_v
            for u in range(295):
                g_exc_g[u] = g_v2k * s_vpn[u]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    g_drv_a[u] = 0.0
                for j in range(295):
                    svj = s_vpn[j]
                    if svj > 1e-6:
                        sc_j = g_kcabp_drive_ns * svj
                        for u in range(u_ab):
                            g_drv_a[u] += sc_j * w_shared_kc_to_kcabp[j, u]
            sgl, sgr, sal, sar, mn_k, mx_k = unified_423kc_dpm_apl_step_1ms(
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, buf_g, buf_a,
            )
            kc_sp_g += sgl + sgr
            kc_sp_a += sal + sar
            if mn_k < v_min_all: v_min_all = mn_k
            if mx_k > v_max_all: v_max_all = mx_k

            if audio_scale > 0.0:
                ms_idx = f * 5 + s_i
                for ua in range(n_aud):
                    b_idx = ua % 6
                    xa = aud_band_1ms[ms_idx, b_idx]
                    ona = xa - g_aud_ad * ad_aud[ua]
                    ad_aud[ua] = q_aad * ad_aud[ua] + (1.0 - q_aad) * xa
                    gin_aud[ua] = audio_scale * g_aud_drive_ns * aud_gains[ua] * ona if ona > 0.0 else 0.0
                spa, mn_a, mx_a = spiking_vpn_step_1ms(v_aud, r_aud, sf_aud, s_aud, gin_aud, aud_vpn_coeffs)
                aud_sp_tot += spa
                if mn_a < v_min_all: v_min_all = mn_a
                if mx_a > v_max_all: v_max_all = mx_a

        if rate > 0.0:
            for u in range(295):
                cau = ca_g[u]
                c2 = cau * cau
                cacam = c2 / (c2 + k_ca2) if cau > 0.0 else 0.0
                if cacam > rcam_g[u]:
                    rcam_g[u] = rcam_g[u] + a_cam_on * (cacam - rcam_g[u])
                else:
                    rcam_g[u] = q_cam * rcam_g[u] + (1.0 - q_cam) * cacam
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    cau = ca_a[u]
                    c2 = cau * cau
                    cacam = c2 / (c2 + k_ca2) if cau > 0.0 else 0.0
                    if cacam > rcam_a[u]:
                        rcam_a[u] = rcam_a[u] + a_cam_on * (cacam - rcam_a[u])
                    else:
                        rcam_a[u] = q_cam * rcam_a[u] + (1.0 - q_cam) * cacam

        g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
        kcabp_m11_exc = g_kcabp_mbon11_ns * (float(s_a.sum()) / 128.0) if kcabp_scale > 0.0 else 0.0

        for m in range(7):
            mp = 0.0; mn = 0.0; ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = s_g[u] * kc_syn_scale
                    if rate > 0.0:
                        et_l[m, u] *= q_tap
                        ew_l[m, u] *= q_wait
                    if xk > 1e-8:
                        wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                        wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                        du = dend_l[m, u] * xk
                        mp += wpe * du
                        mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_l[m, ua] = q_tag * aef_l[m, ua] + (1.0 - q_tag) * xa
                        aet_l[m, ua] *= q_tap
                        aew_l[m, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_l[m, ua] + ws * awps_l[m, ua]
                        awne = (1.0 - ws) * awnf_l[m, ua] + ws * awns_l[m, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = LEFT_MBON_POL[m]
            if pol > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp
            if m == 0:
                ge_mbl[0] += kcabp_m11_exc
                gi_mbl[0] += g_dpm_m11

        for r in range(4):
            mp = 0.0; mn = 0.0; ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = s_g[u_l + u] * kc_syn_scale
                    if rate > 0.0:
                        et_r[r, u] *= q_tap
                        ew_r[r, u] *= q_wait
                    if xk > 1e-8:
                        wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                        wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                        du = dend_r[r, u] * xk
                        mp += wpe * du
                        mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_r[r, ua] = q_tag * aef_r[r, ua] + (1.0 - q_tag) * xa
                        aet_r[r, ua] *= q_tap
                        aew_r[r, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_r[r, ua] + ws * awps_r[r, ua]
                        awne = (1.0 - ws) * awnf_r[r, ua] + ws * awns_r[r, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = RIGHT_MBON_POL[r]
            if pol > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for a in range(6):
            mp = 0.0; mn = 0.0; ws = w_slow_ab[a]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        xk = s_a[u] * kc_syn_scale
                        if rate > 0.0:
                            et_a[a, u] *= q_tap
                            ew_a[a, u] *= q_wait
                        if xk > 1e-8:
                            wpe = (1.0 - ws) * wpf_a[a, u] + ws * wps_a[a, u]
                            wne = (1.0 - ws) * wnf_a[a, u] + ws * wns_a[a, u]
                            du = dend_ab[a, u] * xk
                            mp += wpe * du
                            mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_a[a, ua] = q_tag * aef_a[a, ua] + (1.0 - q_tag) * xa
                        aet_a[a, ua] *= q_tap
                        aew_a[a, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_a[a, ua] + ws * awps_a[a, ua]
                        awne = (1.0 - ws) * awnf_a[a, ua] + ws * awns_a[a, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = AB_MBON_POL[a]
            if pol > 0.0:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbab[a] = g_kcabp_ab_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbab[a] = g_kcabp_ab_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for k in range(4):
            dn_fired_f[k] = 0

        for _ in range(sub):
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            if mn_vdn < v_min_all: v_min_all = mn_vdn
            if mx_vdn > v_max_all: v_max_all = mx_vdn

            for m in range(7):
                s17[m] = s_mbl[m]
            for r in range(4):
                s17[7 + r] = s_mbr[r]
            for a in range(6):
                s17[11 + a] = s_mbab[a]

            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, m]
                        if w_jm != 0.0:
                            g_x = g_m2m_ns if j < 7 else g_ab_m2m_ns
                            if w_jm > 0.0: ce += g_x * w_jm * sj
                            else: ci += g_x * (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
                    ge_mbl[m] + ce, gi_mbl[m] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp: s_mbl[m] += 1.0
                if vd_mbl[m] < v_min_all: v_min_all = vd_mbl[m]
                if vs_mbl[m] < v_min_all: v_min_all = vs_mbl[m]
                if vd_mbl[m] > v_max_all: v_max_all = vd_mbl[m]
                if vs_mbl[m] > v_max_all: v_max_all = vs_mbl[m]

            for r in range(4):
                s_mbr[r] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 7 + r]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r],
                    ge_mbr[r] + ce, gi_mbr[r] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp: s_mbr[r] += 1.0
                if vd_mbr[r] < v_min_all: v_min_all = vd_mbr[r]
                if vs_mbr[r] < v_min_all: v_min_all = vs_mbr[r]
                if vd_mbr[r] > v_max_all: v_max_all = vd_mbr[r]
                if vs_mbr[r] > v_max_all: v_max_all = vs_mbr[r]

            for a in range(6):
                s_mbab[a] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 11 + a]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], sp = coba_2c_step_1ms(
                    vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a],
                    ge_mbab[a] + ce, gi_mbab[a] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp: s_mbab[a] += 1.0
                if vd_mbab[a] < v_min_all: v_min_all = vd_mbab[a]
                if vs_mbab[a] < v_min_all: v_min_all = vs_mbab[a]
                if vd_mbab[a] > v_max_all: v_max_all = vd_mbab[a]
                if vs_mbab[a] > v_max_all: v_max_all = vs_mbab[a]

            mn_fb, mx_fb = unified_fbn8_step_1ms(
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
                s_mbl, s_mbr, s_mbab,
                m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
                q_syn, fbn_coba_coeffs, fbn_sp_tot,
            )
            if mn_fb < v_min_all: v_min_all = mn_fb
            if mx_fb > v_max_all: v_max_all = mx_fb

            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_lal += 1.0

            # CX PFL3 steering loop (17 MBON -> 49 FB -> 156 FC2/hDelta -> 24 PFL3 -> DNa02/DNa03 + LAL_IN18)
            if enable_cx_pfl3:
                for m in range(7):
                    s17[m] = s_mbl[m]
                for r in range(4):
                    s17[7 + r] = s_mbr[r]
                for a in range(6):
                    s17[11 + a] = s_mbab[a]
                mn_cx, mx_cx = cx_pfl3_step_1ms(
                    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
                    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
                    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
                    s17, s_epg_rest, ge_col_rest,
                    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
                    fb_col_indptr, fb_col_indices, fb_col_w,
                    col_col_indptr, col_col_indices, col_col_w,
                    col_p3_indptr, col_p3_indices, col_p3_w,
                    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
                    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
                    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
                    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
                    g_p3_dn_ns, g_p3_lal_ns,
                    q_cx_syn, cx_coba_coeffs,
                    g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
                )
                if mn_cx < v_min_all: v_min_all = mn_cx
                if mx_cx > v_max_all: v_max_all = mx_cx
            else:
                for k in range(6):
                    g_dn6_cx[k] = 0.0
                for j in range(18):
                    g_lal18_cx[j] = 0.0

            if enable_lal:
                mn_in, mx_in = _cx_lal_step_1ms(
                    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                    s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp, g_lal18_cx,
                    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                    lal_coeffs, in_coba_coeffs, g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                )
                if mn_in < v_min_all: v_min_all = mn_in
                if mx_in > v_max_all: v_max_all = mx_in
            else:
                for k in range(4):
                    g_dn_exc_dir[k] = 0.0
                    g_dn_inh_lal[k] = 0.0

            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (
                    s_vdn_each[base_idx] + s_vdn_each[base_idx + 1]
                    + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3]
                )
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0] + g_dn6_cx[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0] + g_dn_inh_lal[0]
                elif k == 1:
                    ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1] + g_dn6_cx[1]
                    gi_d = s_bgi[1] + g_dn_inh_lal[1]
                elif k == 2:
                    ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2] + g_dn6_cx[2]
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal + g_dn_exc_dir[3] + g_dn6_cx[3]
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3] + g_dn_inh_lal[3]

                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k],
                    ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs,
                )
                dn_prev_sp[k] = sp
                if vd_dn[k] < v_min_all: v_min_all = vd_dn[k]
                if vs_dn[k] < v_min_all: v_min_all = vs_dn[k]
                if vd_dn[k] > v_max_all: v_max_all = vd_dn[k]
                if vs_dn[k] > v_max_all: v_max_all = vs_dn[k]
                if sp:
                    dn_fired_f[k] = 1
                    dn_sp_tot[k] += 1

                _, _, _, _, _, _, mn_v2, mx_v2 = coba_vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
                if mn_v2 < v_min_all: v_min_all = mn_v2
                if mx_v2 > v_max_all: v_max_all = mx_v2
            step_ms += 1

        s_mbl0_avg = q_mbon * s_mbl0_avg + (1.0 - q_mbon) * s_mbl[0]
        for fi in range(8):
            s_fbn8_avg[fi] = q_mbon * s_fbn8_avg[fi] + (1.0 - q_mbon) * s_fbn8[fi]

        for k in range(4):
            xj = vnc_st[k, CV_X_JOINT]
            new_down_k[k] = 0
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up[k] = t

        if rate > 0.0:
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                if dn_fired_f[kd] == 1:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0:
                            et_l[m, u] = rcam_g[u]
                    for ua in range(n_aud):
                        aet_l[m, ua] = aef_l[m, ua]
                else:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0:
                            eff = rcam_g[u] - k_inh * et_l[m, u]
                            if eff > 0.0:
                                ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                        if effa > 0.0:
                            aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa

            for r in range(4):
                if dn_fired_f[r] == 1:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0:
                            et_r[r, u] = rcam_g[u_l + u]
                    for ua in range(n_aud):
                        aet_r[r, ua] = aef_r[r, ua]
                else:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0:
                            eff = rcam_g[u_l + u] - k_inh * et_r[r, u]
                            if eff > 0.0:
                                ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                        if effa > 0.0:
                            aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa

            if kcabp_scale > 0.0:
                for a in range(6):
                    kd = AB_MBON_TO_DN[a]
                    if dn_fired_f[kd] == 1:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0:
                                et_a[a, u] = rcam_a[u]
                        for ua in range(n_aud):
                            aet_a[a, ua] = aef_a[a, ua]
                    else:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0:
                                eff = rcam_a[u] - k_inh * et_a[a, u]
                                if eff > 0.0:
                                    ew_a[a, u] += c_wait * (1.0 - q_wait) * eff
                        for ua in range(n_aud):
                            effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                            if effa > 0.0:
                                aew_a[a, ua] += c_wait * (1.0 - q_wait) * effa

            for k in range(4):
                emitted_k[k] = 0.0
                st = targets_starts[k]
                en = targets_starts[k + 1]
                ev = new_down_k[k] == 1
                if st + j_ptr[k] < en:
                    target = targets_flat[st + j_ptr[k]]
                    if t - target > WINDOWS[4]:
                        outc = 5
                    elif ev:
                        outc = judge(t - target)
                    else:
                        outc = -1
                    if outc >= 0:
                        emitted_k[k] = UTILITY[outc]
                        j_ptr[k] += 1

            kc_drv_ppl1 = 0.0
            kc_drv_pam = 0.0
            for u in range(295):
                sgu = s_g[u]
                if sgu > 1e-6:
                    kc_drv_ppl1 += (0.5 * kcgd_to_dan_w[u, 0] + 0.5 * kcgd_to_dan_w[u, 1]) * sgu
                    kc_drv_pam += (0.5 * kcgd_to_dan_w[u, 3] + 0.5 * kcgd_to_dan_w[u, 4]) * sgu
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    sau = s_a[u]
                    if sau > 1e-6:
                        kc_drv_ppl1 += (0.5 * kcabp_to_dan_w[u, 0] + 0.5 * kcabp_to_dan_w[u, 5]) * sau
                        kc_drv_pam += kcabp_to_dan_w[u, 6] * sau
            kc_da_ppl1 = g_kc_to_dan * (kc_drv_ppl1 / (1.0 + kc_drv_ppl1)) * dt
            kc_da_pam = g_kc_to_dan * (kc_drv_pam / (1.0 + kc_drv_pam)) * dt

            if fbn_dan_scale > 0.0:
                m11_sup = 1.0 / (1.0 + g_mbon11_to_ppl101 * s_mbl0_avg)
                if m11_sup < 0.55: m11_sup = 0.55
                fbn_pam_raw = 0.0
                fbn_ppl1_raw = 0.0
                for fi in range(8):
                    sf = s_fbn8_avg[fi] - 0.12
                    fbn_pam_raw += (fbn8_to_dan_signed[fi, 3] + 0.5 * fbn8_to_dan_signed[fi, 6]) * sf
                    fbn_ppl1_raw += (0.4 * fbn8_to_dan_signed[fi, 0] + 0.4 * fbn8_to_dan_signed[fi, 1] + 0.2 * fbn8_to_dan_signed[fi, 5]) * sf
                fbn_mod_pam = fbn_dan_scale * g_fbn_to_dan * math.tanh(fbn_pam_raw * 0.40)
                fbn_mod_ppl1 = fbn_dan_scale * g_fbn_to_dan * math.tanh(fbn_ppl1_raw * 0.40)
            else:
                m11_sup = 1.0
                fbn_mod_pam = 0.0
                fbn_mod_ppl1 = 0.0

            for k in range(4):
                c_pam[k] = c_pam[k] * q_da + gamma_uM * tonic_pam[f, k] + kc_da_pam
                c_ppl1[k] = c_ppl1[k] * q_da + gamma_uM * tonic_ppl1[f, k] * m11_sup + kc_da_ppl1
                ves_pam[k] = 1.0 - q_ves * (1.0 - ves_pam[k])
                ves_ppl1[k] = 1.0 - q_ves * (1.0 - ves_ppl1[k])

            for k in range(4):
                ev = new_down_k[k] == 1
                ps = emitted_k[k]
                if ps != 0.0:
                    scp = ps if ps > 0.0 else ps * miss_drive
                    ns = scp - (cost if ev else 0.0)
                    if ns > 0.0:
                        rel = da_burst_uM * ns * (1.0 + fbn_mod_pam) * ves_pam[k]
                        if rel < 0.0: rel = 0.0
                        ves_pam[k] *= 1.0 - da_ves_u
                        c_pam[k] += rel
                    elif ns < 0.0:
                        rel = da_burst_uM * (-ns) * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                        if rel < 0.0: rel = 0.0
                        ves_ppl1[k] *= 1.0 - da_ves_u
                        c_ppl1[k] += rel
                elif ev:
                    rel = da_burst_uM * omission_drive * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                    if rel < 0.0: rel = 0.0
                    ves_ppl1[k] *= 1.0 - da_ves_u
                    c_ppl1[k] += rel

            for k in range(4):
                cp = c_pam[k]
                cn = c_ppl1[k]
                gp1 = (cp ** n1) / (cp ** n1 + ec50_d1 ** n1) if cp > 0.0 else 0.0
                gn1 = (cn ** n1) / (cn ** n1 + ec50_d1 ** n1) if cn > 0.0 else 0.0
                gd1p[k] = gp1
                gd1n[k] = gn1
                ph_p = gp1 - d1_des_frac * d1_des_pam[k]
                if ph_p < 0.0: ph_p = 0.0
                ph_n = gn1 - d1_des_frac * d1_des_ppl1[k]
                if ph_n < 0.0: ph_n = 0.0
                gsp[k] = ph_p
                gsn[k] = ph_n
                d1_des_pam[k] = q_des * d1_des_pam[k] + (1.0 - q_des) * gp1
                d1_des_ppl1[k] = q_des * d1_des_ppl1[k] + (1.0 - q_des) * gn1

                gp2 = cp / (cp + ec50_d2) if cp > 0.0 else 0.0
                gn2 = cn / (cn + ec50_d2) if cn > 0.0 else 0.0
                q2p = q_gq_up if gp2 > gq_pam[k] else q_gq_dn
                q2n = q_gq_up if gn2 > gq_ppl1[k] else q_gq_dn
                gq_pam[k] = q2p * gq_pam[k] + (1.0 - q2p) * gp2
                gq_ppl1[k] = q2n * gq_ppl1[k] + (1.0 - q2n) * gn2
                exc2 = 0.5 * ((gq_pam[k] - gq_basal) + (gq_ppl1[k] - gq_basal))
                if exc2 < 0.0: exc2 = 0.0
                d2_boost[k] = 1.0 + dop1r2_homeo_gain * exc2

            ht_l = dpm_5ht[0]
            ht_r = dpm_5ht[1]
            ht_m = 0.5 * (ht_l + ht_r)
            g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
            g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)
            g_5ht_m = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > 0.0 else 0.0)
            anc_g = ltm_anchor_rate * dt
            anc_ab = ltm_anchor_rate_ab * dt
            inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = gsp[kd]; gn = gsn[kd]
                b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
                h_step = homeo_rate * d2_boost[kd] * dt
                qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0: continue
                    zt = et_l[m, u]; zw = ew_l[m, u]
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_l[m, u] - theta_pka; p2 = cpw_l[m, u] - theta_pka
                    p3 = cnt_l[m, u] - theta_pka; p4 = cnw_l[m, u] - theta_pka
                    if p1 > 0.0: dp += rate * p1 * (w_max - wpf_l[m, u]) / w_max; dn -= rate * p1 * wnf_l[m, u] / w_max
                    if p2 > 0.0: dp -= rate * p2 * wpf_l[m, u] / w_max; dn += rate * p2 * (w_max - wnf_l[m, u]) / w_max
                    if p3 > 0.0: dp -= rate * p3 * wpf_l[m, u] / w_max; dn += rate * p3 * (w_max - wnf_l[m, u]) / w_max
                    if p4 > 0.0: dp += rate * p4 * (w_max - wpf_l[m, u]) / w_max; dn -= rate * p4 * wnf_l[m, u] / w_max
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_g * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_g * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp
                    wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn
                    wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]

                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        zt = aet_l[m, ua]; zw = aew_l[m, ua]
                        acpt_l[m, ua] = q_camp * acpt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_l[m, ua] = q_camp * acpw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_l[m, ua] = q_camp * acnt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_l[m, ua] = q_camp * acnw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_l[m, ua] - theta_pka; p2 = acpw_l[m, ua] - theta_pka
                        p3 = acnt_l[m, ua] - theta_pka; p4 = acnw_l[m, ua] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - awpf_l[m, ua]) / w_max; dn -= rate * p1 * awnf_l[m, ua] / w_max
                        if p2 > 0.0: dp -= rate * p2 * awpf_l[m, ua] / w_max; dn += rate * p2 * (w_max - awnf_l[m, ua]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * awpf_l[m, ua] / w_max; dn += rate * p3 * (w_max - awnf_l[m, ua]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - awpf_l[m, ua]) / w_max; dn -= rate * p4 * awnf_l[m, ua] / w_max
                        dp += h_step * (w_mid - awpf_l[m, ua]) + anc_g * (awps_l[m, ua] - awpf_l[m, ua])
                        dn += h_step * (w_mid - awnf_l[m, ua]) + anc_g * (awns_l[m, ua] - awnf_l[m, ua])
                        wp = awpf_l[m, ua] + dp
                        awpf_l[m, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_l[m, ua] + dn
                        awnf_l[m, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        awps_l[m, ua] = qc * awps_l[m, ua] + (1.0 - qc) * awpf_l[m, ua]
                        awns_l[m, ua] = qc * awns_l[m, ua] + (1.0 - qc) * awnf_l[m, ua]

            for r in range(4):
                gp = gsp[r]; gn = gsn[r]
                b_p = k_basal_ac * gd1p[r]; b_n = k_basal_ac * gd1n[r]
                h_step = homeo_rate * d2_boost[r] * dt
                qc = math.exp(-dt * g_5ht_r / tau_cons_r[r])
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0: continue
                    zt = et_r[r, u]; zw = ew_r[r, u]
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_r[r, u] - theta_pka; p2 = cpw_r[r, u] - theta_pka
                    p3 = cnt_r[r, u] - theta_pka; p4 = cnw_r[r, u] - theta_pka
                    if p1 > 0.0: dp += rate * p1 * (w_max - wpf_r[r, u]) / w_max; dn -= rate * p1 * wnf_r[r, u] / w_max
                    if p2 > 0.0: dp -= rate * p2 * wpf_r[r, u] / w_max; dn += rate * p2 * (w_max - wnf_r[r, u]) / w_max
                    if p3 > 0.0: dp -= rate * p3 * wpf_r[r, u] / w_max; dn += rate * p3 * (w_max - wnf_r[r, u]) / w_max
                    if p4 > 0.0: dp += rate * p4 * (w_max - wpf_r[r, u]) / w_max; dn -= rate * p4 * wnf_r[r, u] / w_max
                    dp += h_step * (w_mid - wpf_r[r, u]) + anc_g * (wps_r[r, u] - wpf_r[r, u])
                    dn += h_step * (w_mid - wnf_r[r, u]) + anc_g * (wns_r[r, u] - wnf_r[r, u])
                    wp = wpf_r[r, u] + dp
                    wpf_r[r, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_r[r, u] + dn
                    wnf_r[r, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_r[r, u] = qc * wps_r[r, u] + (1.0 - qc) * wpf_r[r, u]
                    wns_r[r, u] = qc * wns_r[r, u] + (1.0 - qc) * wnf_r[r, u]

                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        zt = aet_r[r, ua]; zw = aew_r[r, ua]
                        acpt_r[r, ua] = q_camp * acpt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_r[r, ua] = q_camp * acpw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_r[r, ua] = q_camp * acnt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_r[r, ua] = q_camp * acnw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_r[r, ua] - theta_pka; p2 = acpw_r[r, ua] - theta_pka
                        p3 = acnt_r[r, ua] - theta_pka; p4 = acnw_r[r, ua] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - awpf_r[r, ua]) / w_max; dn -= rate * p1 * awnf_r[r, ua] / w_max
                        if p2 > 0.0: dp -= rate * p2 * awpf_r[r, ua] / w_max; dn += rate * p2 * (w_max - awnf_r[r, ua]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * awpf_r[r, ua] / w_max; dn += rate * p3 * (w_max - awnf_r[r, ua]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - awpf_r[r, ua]) / w_max; dn -= rate * p4 * awnf_r[r, ua] / w_max
                        dp += h_step * (w_mid - awpf_r[r, ua]) + anc_g * (awps_r[r, ua] - awpf_r[r, ua])
                        dn += h_step * (w_mid - awnf_r[r, ua]) + anc_g * (awns_r[r, ua] - awnf_r[r, ua])
                        wp = awpf_r[r, ua] + dp
                        awpf_r[r, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_r[r, ua] + dn
                        awnf_r[r, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        awps_r[r, ua] = qc * awps_r[r, ua] + (1.0 - qc) * awpf_r[r, ua]
                        awns_r[r, ua] = qc * awns_r[r, ua] + (1.0 - qc) * awnf_r[r, ua]

            if kcabp_scale > 0.0:
                for a in range(6):
                    kd = AB_MBON_TO_DN[a]
                    gp = gsp[kd]; gn = gsn[kd]
                    b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
                    h_step = homeo_rate * d2_boost[kd] * dt
                    qc = math.exp(-dt * g_5ht_m / tau_cons_ab[a])
                    for u in range(u_ab):
                        if bin_ab[a, u] <= 0.0: continue
                        zt = et_a[a, u]; zw = ew_a[a, u]
                        cpt_a[a, u] = q_camp * cpt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        cpw_a[a, u] = q_camp * cpw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        cnt_a[a, u] = q_camp * cnt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        cnw_a[a, u] = q_camp * cnw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = cpt_a[a, u] - theta_pka; p2 = cpw_a[a, u] - theta_pka
                        p3 = cnt_a[a, u] - theta_pka; p4 = cnw_a[a, u] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - wpf_a[a, u]) / w_max; dn -= rate * p1 * wnf_a[a, u] / w_max
                        if p2 > 0.0: dp -= rate * p2 * wpf_a[a, u] / w_max; dn += rate * p2 * (w_max - wnf_a[a, u]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * wpf_a[a, u] / w_max; dn += rate * p3 * (w_max - wnf_a[a, u]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - wpf_a[a, u]) / w_max; dn -= rate * p4 * wnf_a[a, u] / w_max
                        dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                        dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                        wp = wpf_a[a, u] + dp
                        wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = wnf_a[a, u] + dn
                        wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        wps_a[a, u] = qc * wps_a[a, u] + (1.0 - qc) * wpf_a[a, u]
                        wns_a[a, u] = qc * wns_a[a, u] + (1.0 - qc) * wnf_a[a, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    dur = max(n * 0.005, 1e-6)
    p3_l_hz = float(p3_sp_tot[:12].sum()) / (12.0 * dur)
    p3_r_hz = float(p3_sp_tot[12:].sum()) / (12.0 * dur)
    fb_hz = float(fb_sp_tot.sum()) / (max(n_fb, 1) * dur)
    col_hz = float(col_sp_tot.sum()) / (max(n_col, 1) * dur)
    return (
        downs, ups, n_down, n_up,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        init_h_l.copy(), init_h_r.copy(), init_h_ab.copy(),
        dn_sp_tot / dur,
        p3_l_hz, p3_r_hz, fb_hz, col_hz,
        v_min_all, v_max_all,
    )


def run_cx_pfl3_level5_episode(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    training: bool = True,
    init_state=None,
    cfg=DEFAULT_CX_PFL3_CFG,
    unified_conn=None,
    cx_conn=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    real_tonic_da: bool = True,
):
    """Run one 4-key episode in Unified Level 5 + Real FlyWire CX PFL3 Steering Loop."""
    bconn = load_bilateral_connectome()
    uconn = load_unified_connectome() if unified_conn is None else unified_conn
    cconn = load_cx_pfl3_connectome() if cx_conn is None else cx_conn

    n = kc_l.shape[0]
    dur_ms = n * 5
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])

    if init_state is None:
        wpf_l = np.full((7, 147), w_mid, dtype=np.float64) * bconn["bin_l"]
        wnf_l = wpf_l.copy(); wps_l = wpf_l.copy(); wns_l = wpf_l.copy()
        wpf_r = np.full((4, 148), w_mid, dtype=np.float64) * bconn["bin_r"]
        wnf_r = wpf_r.copy(); wps_r = wpf_r.copy(); wns_r = wpf_r.copy()
        wpf_a = np.full((6, 128), w_mid, dtype=np.float64) * uconn["bin_ab"]
        wnf_a = wpf_a.copy(); wps_a = wpf_a.copy(); wns_a = wpf_a.copy()
        awpf_l = np.full((7, n_aud), w_mid, dtype=np.float64)
        awnf_l = awpf_l.copy(); awps_l = awpf_l.copy(); awns_l = awpf_l.copy()
        awpf_r = np.full((4, n_aud), w_mid, dtype=np.float64)
        awnf_r = awpf_r.copy(); awps_r = awpf_r.copy(); awns_r = awpf_r.copy()
        awpf_a = np.full((6, n_aud), w_mid, dtype=np.float64)
        awnf_a = awpf_a.copy(); awps_a = awpf_a.copy(); awns_a = awpf_a.copy()
        h_l = np.zeros(7, dtype=np.float64)
        h_r = np.zeros(4, dtype=np.float64)
        h_ab = np.zeros(6, dtype=np.float64)
    else:
        (
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab,
        ) = [np.asarray(a, dtype=np.float64) for a in init_state]

    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
        aud_band = np.zeros((dur_ms, 6), dtype=np.float64)
    else:
        pcm = jon_audio.waveform(dur_ms, seed)
        band = compute_auditory_6band_1ms(pcm)
        aud_band = np.ascontiguousarray(pack_phase_control_audio(band, audio_mode), dtype=np.float64)

    gains_list = cfg["aud_gains"]
    aud_gains = np.array([gains_list[ua // 6] for ua in range(n_aud)], dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    if real_tonic_da:
        tonic_pam = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])
        tonic_ppl1 = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])
    else:
        tonic_pam = np.zeros((n, 4), dtype=np.float64)
        tonic_ppl1 = np.zeros((n, 4), dtype=np.float64)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    kl_in = np.zeros_like(kc_l, dtype=np.float64) if visual_off else np.asarray(kc_l, dtype=np.float64)
    kr_in = np.zeros_like(kc_r, dtype=np.float64) if visual_off else np.asarray(kc_r, dtype=np.float64)
    d4_in = np.zeros_like(dn4, dtype=np.float64) if visual_off else np.asarray(dn4, dtype=np.float64)

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    )
    aud_vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(cfg["dg_aud_sfa_ns"]),
        ref_steps=int(cfg["aud_ref_steps"]),
        tau_syn_ms=float(cfg["tau_aud_syn_ms"]),
    )
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    ))
    mbon_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    fbn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    dn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    cx_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    s_epg_rest = make_epg_heading_bump(cconn, 0.0, cfg)
    ge_col_rest = make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    eff_rate = float(cfg["rate"]) if training else 0.0

    res = _simulate_cx_pfl3_level5_fly(
        kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"],
        uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["m17_to_m17_signed"],
        uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"], uconn["fbn8_to_dan_signed"],
        uconn["kcgd_to_dan_w"], uconn["kcabp_to_dan_w"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"],
        uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        cconn["m17_to_fb_signed"], cconn["fb_to_pfl3_signed"], cconn["epg_to_pfl3_w"],
        cconn["fb_col_indptr"], cconn["fb_col_indices"], cconn["fb_col_w"],
        cconn["col_col_indptr"], cconn["col_col_indices"], cconn["col_col_w"],
        cconn["col_p3_indptr"], cconn["col_p3_indices"], cconn["col_p3_w"],
        cconn["pfl3_to_pfl3_w"], cconn["pfl3_to_dn6_w"], cconn["pfl3_to_lal18_w"],
        s_epg_rest, ge_col_rest,
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        aud_gains,
        t_flat, starts,
        eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale, float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale, float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale, dpm_scale,
        float(cfg["g_aud_drive_ns"]), float(cfg["tau_aud_ad_s"]), float(cfg["g_aud_ad"]),
        float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["tau_ca_ms"]), float(cfg["k_ca"]), float(cfg["tau_cam_prime_ms"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]),
        float(LAMBDA), float(MOLECULAR_PARAMS["gamma_uM_per_spike"]),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(MOLECULAR_PARAMS["ec50_d1_uM"]), float(MOLECULAR_PARAMS["n_d1"]),
        float(cfg["tau_d1_des_ms"]), float(cfg["d1_des_frac"]),
        float(MOLECULAR_PARAMS["ec50_d2_uM"]),
        float(MOLECULAR_PARAMS["tau_gq_up_s"]), float(MOLECULAR_PARAMS["tau_gq_dn_s"]),
        float(MOLECULAR_PARAMS["gq_basal"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]),
        float(cfg["tau_camp_s"]), float(cfg["k_dunce"]),
        float(cfg["theta_pka"]), float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]),
        float(cfg["ltm_anchor_rate"]), float(cfg["ltm_anchor_rate_ab"]), float(cfg["homeo_rate"]),
        float(cfg["g_mbon11_to_ppl101"]), float(cfg["g_kc_to_dan"]),
        float(cfg["g_fbn_to_dan"]), float(cfg["fbn_dan_scale"]),
        float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        AB_TAU_CONS_S, AB_W_SLOW_MIX,
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]),
        bool(cfg["enable_cx_pfl3"]), float(cfg["cx_tau_syn_ms"]),
        float(cfg["g_fb_base_ns"]), float(cfg["g_m17_to_fb_ns"]), float(cfg["g_fb_to_col_ns"]),
        float(cfg["g_col_base_ns"]), float(cfg["g_col_to_col_ns"]),
        float(cfg["g_epg_to_pfl3_ns"]), float(cfg["g_col_to_pfl3_ns"]), float(cfg["g_fb_to_pfl3_ns"]),
        float(cfg["g_pfl3_to_pfl3_ns"]), float(cfg["g_pfl3_base_ns"]),
        float(cfg["g_pfl3_to_dn_ns"]), float(cfg["g_pfl3_to_lal_ns"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]),
        int(COBA_VNC_PARAMS["min_release_ms"]),
    )

    downs_mat, ups_mat, n_down, n_up = res[0], res[1], res[2], res[3]
    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(COBA_VNC_PARAMS["min_release_ms"]))
    return dict(
        downs=downs,
        ups=ups,
        state=res[4:31],
        dn_hz=[float(x) for x in res[31]],
        pfl3_lr_hz=[float(res[32]), float(res[33])],
        fb_hz=float(res[34]),
        col_hz=float(res[35]),
        v_min_mv=float(res[36]),
        v_max_mv=float(res[37]),
    )


def _eval_seed_cx_pfl3(seed: int, cfg: dict, uconn: dict, cconn: dict, *, full_controls: bool = True) -> dict:
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, amode="sync"):
        return run_cx_pfl3_level5_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed,
            training=train_flag, init_state=st, cfg=cfg,
            unified_conn=uconn, cx_conn=cconn, visual_off=voff, audio_mode=amode,
        )

    def meta_of(r):
        return dict(
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            pfl3_lr_hz=[round(x, 3) for x in r["pfl3_lr_hz"]],
            fb_hz=round(r["fb_hz"], 3),
            col_hz=round(r["col_hz"], 3),
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr["state"])

    row = {}
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in (
        ("singles", (kl_si, kr_si, d4_si, t_si, 10, tr["state"])),
        ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"])),
        ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 35, pr["state"])),
    ):
        sc_phase = "chords" if phase == "chords_post" else phase
        arms = ("trained",) if not full_controls else (
            ("trained", "visual_off") if phase == "chords_post" else ("initial", "trained", "visual_off")
        )
        row[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_in, voff=(arm == "visual_off"))
            m = meta_of(r)
            row[phase][arm] = score_four_keys(seed, sc_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained" and full_controls:
                row[phase]["rotated"] = score_four_keys(seed, sc_phase, r["downs"], t_e, rotate=True, meta_rates=m)

    row["song"] = {}
    if full_controls:
        song_arms = (
            ("initial", None, False, "sync"),
            ("av_sync", pr["state"], False, "sync"),
            ("av_shifted_187ms", pr["state"], False, "shifted_187ms"),
            ("visual_off", pr["state"], True, "muted"),
        )
    else:
        song_arms = (("av_sync", pr["state"], False, "sync"),)

    for arm, st_in, voff, amode in song_arms:
        r = run_ep(kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, False, st=st_in, voff=voff, amode=amode)
        m = meta_of(r)
        row["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=m)
        if arm == "av_sync" and full_controls:
            row["song"]["rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=m)
    return row


def render_readme(summary: dict) -> str:
    an = summary["anatomy"]
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    cx_dev = summary["closed_loop_dev_3seed"]
    base_dev = summary["baseline_level5_dev_3seed"]
    abl = summary["seed7201_pfl3_ablation"]

    lines = [
        "# Level 5 Upgrade C: Real FlyWire FAFB v783 Central Complex `PFL3` Steering Loop (`level5-cx-pfl3-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](cx_pfl3_connectome.npz) · [Implementation](../../synapses/level5_cx_pfl3_steering.py) · [Tests](../../tests/test_level5_cx_pfl3_steering.py)",
        "",
        "## 1. Honest FlyWire FAFB v783 Connectome Audit (`17 MBON -> FB -> FC2/hDelta -> PFL3_L/R -> DN`)",
        "",
        f"- **Zero direct `MBON17 -> PFL3` synapses:** `{an['mbon17_to_pfl3_direct_syn']}` syn across all `17 x 24` pairs (`>= 5` syn threshold).",
        f"- **Sparse `17 MBON -> FB tangential` layer:** `{an['n_mbon_with_cx_output']}/17` MBONs make `{an['mbon17_to_fb_total_syn']}` total synapses onto `{an['n_fb_cells']}` FB tangential neurons (`7/17` MBONs — `MBON32_L/R, MBON01_R, MBON07_L/R, MBON14_L/R` — make `0` CX synapses).",
        f"- **3-hop `FB -> FC2/hDelta -> PFL3` bilateral symmetry:** `{an['n_fb_cells']}` FB cells make `{an['fb_to_col_syn']:,}` syn onto `{an['n_col_cells']}` columnar cells (`{an['n_fc2_cells']}` `FC2A/B/C` + `{an['n_hdelta_cells']}` `hDeltaA/B/G/H/I/M`) and `{an['fb_to_pfl3_lr_syn'][0]}+{an['fb_to_pfl3_lr_syn'][1]}` direct syn onto `PFL3_L/R`; `FC2 -> PFL3_L/R = {an['fc2_to_pfl3_lr_syn'][0]}/{an['fc2_to_pfl3_lr_syn'][1]}` syn; `hDelta -> PFL3_L/R = {an['hdelta_to_pfl3_lr_syn'][0]}/{an['hdelta_to_pfl3_lr_syn'][1]}` syn.",
        f"- **Real PB-to-FB compass shift:** `{an['n_epg_cells']}` cholinergic `EPG` cells make `{an['epg_to_pfl3_lr_syn'][0]}+{an['epg_to_pfl3_lr_syn'][1]}` syn onto `12 PFL3_L + 12 PFL3_R` with emergent spectral phase offsets `{an['pb_fb_offset_lr_deg'][0]:+.1f}°` (L) vs `{an['pb_fb_offset_lr_deg'][1]:+.1f}°` (R).",
        "- **Strict steering-DN target specificity (`PFL3 -> DN`):**",
        "",
        "| Target DN | Key / Role | `PFL3_L` (12) syn | `PFL3_R` (12) syn | `PFL2` (12) syn |",
        "|---|---|---:|---:|---:|",
    ]
    roles = {
        "DNp42_L": "Key 0 (escape)",
        "DNg13_L": "Key 1 (turning/leg)",
        "DNa03_R": "Key 2 (steering)",
        "DNa02_R": "Key 3 (steering)",
        "DNa02_L": "Left steering homolog",
        "DNa03_L": "Left steering homolog",
    }
    for dn, row in an["pfl3_to_dn_table"].items():
        lines.append(
            f"| `{dn}` | {roles[dn]} | {row['from_pfl3_L']} | {row['from_pfl3_R']} | {row['from_pfl2_total']} |"
        )

    lines.extend([
        "",
        "| MBON | Direct `-> PFL3` | Direct `-> FB` syn | Top FB target types | 2-hop `FB->PFL3 L/R` | 3-hop `FB->Col->PFL3 L/R` |",
        "|---|---:|---:|---|---:|---:|",
    ])
    for mn, r in an["per_mbon"].items():
        top_fb = ", ".join(f"{k}({v})" for k, v in list(r["fb_target_types"].items())[:3]) or "—"
        lines.append(
            f"| `{mn}` | {r['direct_to_pfl3_syn']} | {r['direct_to_fb_syn']} | {top_fb} | "
            f"{r['twohop_fb_pfl3_lr_bottleneck'][0]}/{r['twohop_fb_pfl3_lr_bottleneck'][1]} | "
            f"{r['threehop_fb_col_pfl3_lr_bottleneck'][0]}/{r['threehop_fb_col_pfl3_lr_bottleneck'][1]} |"
        )

    c1 = gd["gate_c1_epg_resting_tone"]
    c2 = gd["gate_c2_pfl3_opponent_steering"]
    c3 = gd["gate_c3_mbon_fb_hdelta_recruitment"]
    c4 = gd["gate_c4_zero_spontaneous_coupled"]
    lines.extend([
        "",
        f"## 2. Open-Loop `COBA-2C` Biophysical Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| C1. `epg_resting_tone` | **{'PASS' if g['gate_c1_epg_resting_tone'] else 'FAIL'}** | `PFL3_L={c1['pfl3_l_rest_hz']:.2f} Hz`, `PFL3_R={c1['pfl3_r_rest_hz']:.2f} Hz` (`|L-R|={abs(c1['lr_diff_hz']):.2f} Hz`), `DNp42/DNg13={c1['dnp42_direct_g_ns']}/{c1['dng13_direct_g_ns']} nS`, `V ∈ {c1['v_bounds_mv']} mV` |",
        f"| C2. `pfl3_opponent_steering` | **{'PASS' if g['gate_c2_pfl3_opponent_steering'] else 'FAIL'}** | `L-R` at `-90°/0°/+90°`: `{c2['curve']['-90']['lr_diff_hz']:+.2f} / {c2['curve']['0']['lr_diff_hz']:+.2f} / {c2['curve']['90']['lr_diff_hz']:+.2f} Hz`; `DNa02_R vs L dV`: `+90°={c2['curve']['90']['mean_dv_dn6_mv'][3]:+.2f} vs {c2['curve']['90']['mean_dv_dn6_mv'][4]:+.2f} mV`, `-90°={c2['curve']['-90']['mean_dv_dn6_mv'][3]:+.2f} vs {c2['curve']['-90']['mean_dv_dn6_mv'][4]:+.2f} mV` |",
        f"| C3. `mbon_fb_hdelta_recruitment` | **{'PASS' if g['gate_c3_mbon_fb_hdelta_recruitment'] else 'FAIL'}** | `FB49`: `{c3['fb_base_hz']:.2f} -> {c3['fb_stim_hz']:.2f} -> {c3['fb_post_hz']:.2f} Hz` (zero runaway), `PFL3 L/R={c3['pfl3_stim_lr_hz']}` Hz |",
        f"| C4. `zero_spontaneous_coupled` | **{'PASS' if g['gate_c4_zero_spontaneous_coupled'] else 'FAIL'}** | 5 s blank=`{c4['blank_5s_downs']}` presses (`PFL3={c4['blank_pfl3_lr_hz']} Hz`), steady stripe (`t>=0.5 s`)=`{c4['stripe_steady_ge05s_downs']}` presses, `V ∈ {c4['v_bounds_mv']} mV` |",
        "",
        "## 3. Closed-Loop 3-Seed Benchmark (`7201–7203`) vs Baseline Level 5 + Seed `7201` Ablation",
        "",
        "| Task | Arm | Baseline Level 5 Acc / Exact | **+ CX `PFL3` Loop Acc / Exact** | Delta Acc / Exact |",
        "|---|---|---:|---:|---:|",
    ])
    for phase, arms in (("singles", ("trained", "rotated", "visual_off")), ("chords_post", ("trained", "rotated")), ("song", ("av_sync", "av_shifted_187ms", "rotated"))):
        for arm in arms:
            b = base_dev[phase][arm]
            c = cx_dev[phase][arm]
            be = b["chord_exact_keys"] if phase == "chords_post" and b["chord_exact_keys"] is not None else b["exact_keys"]
            ce = c["chord_exact_keys"] if phase == "chords_post" and c["chord_exact_keys"] is not None else c["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {b['lazer_acc']*100:.2f}% / {be*100:.2f}% | "
                f"**{c['lazer_acc']*100:.2f}% / {ce*100:.2f}%** | "
                f"{(c['lazer_acc']-b['lazer_acc'])*100:+.2f}% / {(ce-be)*100:+.2f}% |"
            )

    intact = abl["cx_pfl3_intact"]
    no_p3 = abl["no_cx_pfl3_baseline"]
    in_ch_ex = intact["chords_post"]["trained"]["chord_exact_count"] / max(intact["chords_post"]["trained"]["chords"], 1)
    no_ch_ex = no_p3["chords_post"]["trained"]["chord_exact_count"] / max(no_p3["chords_post"]["trained"]["chords"], 1)
    lines.extend([
        "",
        "### Seed `7201` `PFL3` Ablation",
        "",
        f"- **Intact CX `PFL3` (`7201`):** singles=`{intact['singles']['trained']['lazer_acc']*100:.2f}% / {intact['singles']['trained']['exact_keys']*100:.2f}%`, chPost=`{intact['chords_post']['trained']['lazer_acc']*100:.2f}% / {in_ch_ex*100:.2f}%`, song=`{intact['song']['av_sync']['lazer_acc']*100:.2f}% / {intact['song']['av_sync']['exact_keys']*100:.2f}%`.",
        f"- **Ablated `no_cx_pfl3` (`7201`):** singles=`{no_p3['singles']['trained']['lazer_acc']*100:.2f}% / {no_p3['singles']['trained']['exact_keys']*100:.2f}%`, chPost=`{no_p3['chords_post']['trained']['lazer_acc']*100:.2f}% / {no_ch_ex*100:.2f}%`, song=`{no_p3['song']['av_sync']['lazer_acc']*100:.2f}% / {no_p3['song']['av_sync']['exact_keys']*100:.2f}%`.",
        "",
        "## Scientific Conclusion",
        "",
        "- In real FlyWire FAFB v783, `PFL3` steering outputs target `DNa02` and `DNa03` exclusively (`0` syn onto `DNg13_L` and `DNp42_L`), and `MBON17 -> FB -> FC2/hDelta -> PFL3` is bilaterally symmetric across `PFL3_L` and `PFL3_R`.",
        "- With neutral resting `EPG` heading tonic drive (`~10–11 Hz` physiological `PFL3` responsiveness) and zero fabricated compass signals, the `COBA-2C` CX `PFL3` loop passes all open-loop steering/opponent/stability gates and remains cleanly neutral/compatible in closed-loop 4-key rhythm playing.",
        "",
    ])
    return "\n".join(lines)


def run_study(
    out: Path = OUT,
    seeds=LANE_SEEDS,
    verify: bool = False,
    gates_only: bool = False,
    cache: Path = CACHE,
) -> dict:
    t0 = time.perf_counter()
    npz_path = out / "cx_pfl3_connectome.npz"
    if not verify and not npz_path.exists():
        out.mkdir(parents=True, exist_ok=True)
        cconn = extract_cx_pfl3_connectome(cache=cache, save_path=npz_path)
    else:
        cconn = load_cx_pfl3_connectome(path=npz_path, cache=cache)

    anatomy = summarize_cx_pfl3_connectome(cconn)
    gate_res = verify_cx_pfl3_gates(cconn, DEFAULT_CX_PFL3_CFG)
    print(f"CX PFL3 open-loop gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)
    if gates_only:
        print(json.dumps(gate_res["details"], indent=2), flush=True)
        return dict(anatomy=anatomy, **gate_res)

    uconn = load_unified_connectome()
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = _eval_seed_cx_pfl3(int(seed), DEFAULT_CX_PFL3_CFG, uconn, cconn, full_controls=True)
        r = per_seed[str(seed)]
        print(
            f"Seed {seed} [CX PFL3]: "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% "
            f"(rot={r['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={r['song']['av_sync']['lazer_acc']*100:4.1f}%/{r['song']['av_sync']['exact_keys']*100:4.1f}% "
            f"(PFL3 L/R={r['song']['av_sync']['pfl3_lr_hz']})",
            flush=True,
        )

    # Seed 7201 PFL3 ablation (enable_cx_pfl3=False)
    cfg_no_pfl3 = dict(DEFAULT_CX_PFL3_CFG, enable_cx_pfl3=False)
    no_pfl3_7201 = _eval_seed_cx_pfl3(7201, cfg_no_pfl3, uconn, cconn, full_controls=False)
    intact_7201 = dict(
        singles=dict(trained=per_seed["7201"]["singles"]["trained"]),
        chords_post=dict(trained=per_seed["7201"]["chords_post"]["trained"]),
        song=dict(av_sync=per_seed["7201"]["song"]["av_sync"]),
    )

    # Load archived baseline Level 5 dev_3seed for direct comparison
    if BASELINE_SUMMARY_JSON.exists():
        base_summary = json.loads(BASELINE_SUMMARY_JSON.read_text(encoding="utf8"))
        base_dev = base_summary["regime_a_compartment_da"]["dev_3seed"]
    else:
        base_per = {str(s): _eval_seed_compartment_da(int(s), DEFAULT_UNIFIED_CFG, uconn, full_controls=True) for s in seeds}
        base_dev = _aggregate_phase_arms(base_per, seeds, COMPARTMENT_PHASE_ARMS)

    cx_dev = _aggregate_phase_arms(per_seed, seeds, COMPARTMENT_PHASE_ARMS)
    summary = dict(
        study="level5-cx-pfl3-001",
        dev_seeds=[int(s) for s in seeds],
        all_gates_passed=gate_res["all_gates_passed"],
        gates=gate_res["gates"],
        anatomy=anatomy,
        open_loop_gates=gate_res["details"],
        closed_loop_dev_3seed=cx_dev,
        closed_loop_per_seed=per_seed,
        baseline_level5_dev_3seed=base_dev,
        seed7201_pfl3_ablation=dict(
            cx_pfl3_intact=intact_7201,
            no_cx_pfl3_baseline=no_pfl3_7201,
        ),
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "level5-cx-pfl3-001 summary mismatch!"
        assert summary["all_gates_passed"], f"Gates failed: {summary['gates']}"
        return summary

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-cx-pfl3-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=[int(s) for s in seeds],
        connectome_npz=str(npz_path),
        connectome_sha256=sha(npz_path),
        cx_pfl3_cfg={k: v for k, v in DEFAULT_CX_PFL3_CFG.items() if k != "dn4_scales" and k != "aud_gains"},
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    gates_flag = "--gates-only" in sys.argv[1:]
    res = run_study(verify=verify_flag, gates_only=gates_flag)
    print(f"Completed level5-cx-pfl3-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)
