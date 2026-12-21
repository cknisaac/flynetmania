"""Fast CPU (Numba fp32 + 0.1 mV LUT + Sparse Plasticity) & Batched RTX 3080 CUDA Engine
for Level 5 v2 Unified Biological Brain (`level5-v2-fast-001`).

Delivers zero-compromise biological acceleration for `synapses/level5_v2_unified.py`
with drop-in support for:
  - 3-stage behavioral shaping `(shaping_windows_5, shaping_utility_6)`
  - `tonic4` pixels-only LN hold maintenance (`LC10 -> DN` & postural VNC sustain)
  - Configurable `kc_substeps_per_ms = 1` (`dt_kc = 1.0 ms`) vs `2` (`dt_kc = 0.5 ms`)
  - Both `compartment_da` and `global_da` regimes and all biophysical knockouts.

Two engines:
  1. `run_v2_fast_cpu`: Single-fly `@njit(cache=True, fastmath=True)` CPU engine with
     `0.1 mV` somatic `Shal` (`Kv4`) `I_A` (config keys `shaker_*`) / `cacophony` (`Cav2`)
     voltage LUT (`[-90, +25] mV`, 1,151 floats), flat sparse
     active-edge plasticity (`1,161` active KC->MBON contacts) with sub-threshold PKA
     branch skipping, pre-packed activity-sparse CSR connectomes, and `float32` inner state.
  2. `Level5V2BatchedGPU`: Batched PyTorch CUDA (`CUDAGraph`-captured) engine running
     `B = 1, 6, 16, 32` independent Level 5 v2 flies simultaneously on RTX 3080 with
     zero per-ms GPU->CPU syncs, chunked H2D streaming (`1000-5000` frames), per-lane
     configs/seeds/lengths, and deterministic atomic-free block reductions.
"""
from __future__ import annotations

from functools import lru_cache
import math
import time
from typing import Any

from numba import njit
import numpy as np
import torch

from behavior.core import UTILITY, WINDOWS
from . import jon_audio
from .bio_fly_bilateral import (
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
)
from .coba_spiking_vpn import (
    CC_DG_AHP,
    CC_E_EXC,
    CC_E_INH,
    CC_E_K,
    CC_E_L,
    CC_GC,
    CC_GLD,
    CC_GLS,
    CC_INV_CD,
    CC_INV_CS,
    CC_Q_AHP,
    CC_REF_STEPS,
    CC_V_RESET,
    CC_V_TH,
    COBA_2C_PARAMS,
    E_EXC_MV,
    E_K_MV,
    KC_DG_SFA,
    KC_E_EXC,
    KC_E_INH,
    KC_E_K,
    KC_E_L,
    KC_G_APL_MAX,
    KC_G_VPN_TO_KC,
    KC_GL,
    KC_INV_C,
    KC_K2_APL,
    KC_Q_APL,
    KC_Q_SFA,
    KC_Q_SYN,
    KC_REF_STEPS,
    KC_V_RESET,
    KC_V_TH,
    SPIKING_VPN_PARAMS,
    VC_DG_SFA,
    VC_E_EXC,
    VC_E_K,
    VC_E_L,
    VC_GL,
    VC_INV_C,
    VC_Q_SFA,
    VC_Q_SYN,
    VC_REF_STEPS,
    VC_V_RESET,
    VC_V_TH,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
)
from .deep_mb_biochem import MOLECULAR_PARAMS
from .lal_premotor_connectome import (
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
    pack_lal_premotor_coeffs,
)
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_cx_pfl3_steering import make_epg_heading_bump, make_fc2_goal_drive
from .level5_embodied_closed_loop import (
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    SF_KC_VIS_ACTIVE,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SI_ANY_DN_CD,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    SI_STEP_MS,
    _init_weights_and_homeo,
)
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    CV_CA_E,
    CV_CA_F,
    CV_CA_S,
    CV_FECO_POS,
    CV_FECO_VEL,
    CV_F_E,
    CV_F_F,
    CV_F_S,
    CV_REF_IE,
    CV_REF_II,
    CV_REF_ME,
    CV_REF_MF,
    CV_REF_MS,
    CV_S_DN,
    CV_S_IE,
    CV_S_II,
    CV_U_E,
    CV_U_F,
    CV_U_S,
    CV_V_IE,
    CV_V_II,
    CV_V_ME,
    CV_V_MF,
    CV_V_MS,
    CV_X_E,
    CV_X_F,
    CV_X_JOINT,
    CV_X_S,
    VCF_A_FECO,
    VCF_A_F_E,
    VCF_A_F_F,
    VCF_A_F_S,
    VCF_EXT_ENABLED,
    VCF_E_EXC,
    VCF_E_INH,
    VCF_E_L,
    VCF_FECO_ENABLED,
    VCF_GL_E,
    VCF_GL_F,
    VCF_GL_IN,
    VCF_GL_S,
    VCF_G_DN_IE,
    VCF_G_DN_II,
    VCF_G_EXT_TONIC,
    VCF_G_FP_EXT,
    VCF_G_FP_II,
    VCF_G_FV_EXT,
    VCF_G_IE_F,
    VCF_G_IE_S,
    VCF_G_II_EXT,
    VCF_IN_REF,
    VCF_INV_C_E,
    VCF_INV_C_F,
    VCF_INV_C_IN,
    VCF_INV_C_S,
    VCF_K_F_E,
    VCF_K_F_F,
    VCF_K_F_S,
    VCF_NECK_DELAY,
    VCF_NMJ_DELAY,
    VCF_Q_CA_E,
    VCF_Q_CA_F,
    VCF_Q_CA_S,
    VCF_Q_DN,
    VCF_Q_FAC_E,
    VCF_Q_FAC_F,
    VCF_Q_FAC_S,
    VCF_Q_PE,
    VCF_Q_PI,
    VCF_Q_REC_E,
    VCF_Q_REC_F,
    VCF_Q_REC_S,
    VCF_REF_E,
    VCF_REF_F,
    VCF_REF_S,
    VCF_U0_E,
    VCF_U0_F,
    VCF_U0_S,
    VCF_VTH_E,
    VCF_VTH_F,
    VCF_VTH_IE,
    VCF_VTH_II,
    VCF_VTH_S,
    VCF_V_RESET,
    init_coba_vnc_state,
    pack_coba_vnc_coeffs,
)
from .level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    N_V2_SCALARS_F,
    N_V2_SCALARS_I,
    SF_CGMP_ACC,
    SF_DA_PAM_ACC,
    SF_DA_PPL1_ACC,
    SF_KC_DAN_PAM,
    SF_KC_DAN_PPL1,
    load_v2_connectomes,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

# ---------------------------------------------------------------------------
# 0. Constants & Voltage LUT (`0.1 mV` over `[-90.0, +25.0] mV`, 1,151 floats)
# ---------------------------------------------------------------------------

OD9_WINDOWS_5: np.ndarray = np.asarray(WINDOWS[:5], dtype=np.float64)
OD9_UTILITY_6: np.ndarray = np.asarray(UTILITY, dtype=np.float64)
LN_TAIL_LENIENCY_DEFAULT: float = 1.5
LN_TAIL_WINDOWS_5_DEFAULT: np.ndarray = np.asarray(
    [LN_TAIL_LENIENCY_DEFAULT * float(w) for w in WINDOWS[:5]], dtype=np.float64
)

LUT_V_MIN_MV: float = -90.0
LUT_V_MAX_MV: float = 25.0
LUT_STEP_MV: float = 0.1
LUT_INV_STEP: float = 10.0
LUT_SIZE: int = 1151

_LEFT_MBON_TO_DN_I32 = np.asarray(LEFT_MBON_TO_DN, dtype=np.int32)
_LEFT_MBON_POL_F32 = np.asarray(LEFT_MBON_POL, dtype=np.float32)
_RIGHT_MBON_POL_F32 = np.asarray(RIGHT_MBON_POL, dtype=np.float32)
_AB_MBON_TO_DN_I32 = np.asarray(AB_MBON_TO_DN, dtype=np.int32)
_AB_MBON_POL_F32 = np.asarray(AB_MBON_POL, dtype=np.float32)

_W_SLOW_L_F32 = np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float32)
_W_SLOW_R_F32 = np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float32)
_W_SLOW_AB_F32 = np.asarray(AB_W_SLOW_MIX, dtype=np.float32)
_TAU_CONS_L_F32 = np.asarray(GAMMA_TAU_CONS_S, dtype=np.float32)
_TAU_CONS_R_F32 = np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float32)
_TAU_CONS_AB_F32 = np.asarray(AB_TAU_CONS_S, dtype=np.float32)


@lru_cache(maxsize=16)
def _build_lut_cached(
    vhm_a: float, km_a: float, vhh_a: float, kh_a: float, v_half_ca: float, k_ca_v: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.linspace(LUT_V_MIN_MV, LUT_V_MAX_MV, LUT_SIZE, dtype=np.float64)
    m_shaker = (1.0 / (1.0 + np.exp(-(v - vhm_a) / km_a))).astype(np.float32)
    h_shaker = (1.0 / (1.0 + np.exp((v - vhh_a) / kh_a))).astype(np.float32)
    m_cac = (1.0 / (1.0 + np.exp(-(v - v_half_ca) / k_ca_v))).astype(np.float32)
    return (
        np.ascontiguousarray(m_shaker),
        np.ascontiguousarray(h_shaker),
        np.ascontiguousarray(m_cac),
    )


def build_channel_voltage_lut(
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 1,151-float `0.1 mV` LUTs over `[-90.0, +25.0] mV` for Shaker & Cacophony."""
    return _build_lut_cached(
        float(cfg["shaker_v_half_m_mv"]),
        float(cfg["shaker_k_m_mv"]),
        float(cfg["shaker_v_half_h_mv"]),
        float(cfg["shaker_k_h_mv"]),
        float(cfg["cac_v_half_mv"]),
        float(cfg["cac_k_mv"]),
    )


def verify_lut_accuracy(cfg: dict = DEFAULT_V2_UNIFIED_CFG) -> dict:
    """Verify linear-interp voltage LUT error < 1e-4 across `[-90.0, +25.0] mV`."""
    lut_m, lut_h, lut_ca = build_channel_voltage_lut(cfg)
    vhm_a = float(cfg["shaker_v_half_m_mv"])
    km_a = float(cfg["shaker_k_m_mv"])
    vhh_a = float(cfg["shaker_v_half_h_mv"])
    kh_a = float(cfg["shaker_k_h_mv"])
    v_half_ca = float(cfg["cac_v_half_mv"])
    k_ca_v = float(cfg["cac_k_mv"])

    v_test = np.linspace(LUT_V_MIN_MV, LUT_V_MAX_MV, 11501, dtype=np.float64)
    pos = np.clip((v_test - LUT_V_MIN_MV) * LUT_INV_STEP, 0.0, float(LUT_SIZE - 1))
    idx = np.minimum(pos.astype(np.int64), LUT_SIZE - 2)
    frac = (pos - idx).astype(np.float64)

    m_interp = lut_m[idx].astype(np.float64) + frac * (lut_m[idx + 1].astype(np.float64) - lut_m[idx].astype(np.float64))
    h_interp = lut_h[idx].astype(np.float64) + frac * (lut_h[idx + 1].astype(np.float64) - lut_h[idx].astype(np.float64))
    ca_interp = lut_ca[idx].astype(np.float64) + frac * (lut_ca[idx + 1].astype(np.float64) - lut_ca[idx].astype(np.float64))

    m_exact = 1.0 / (1.0 + np.exp(-(v_test - vhm_a) / km_a))
    h_exact = 1.0 / (1.0 + np.exp((v_test - vhh_a) / kh_a))
    ca_exact = 1.0 / (1.0 + np.exp(-(v_test - v_half_ca) / k_ca_v))

    err_m = float(np.max(np.abs(m_interp - m_exact)))
    err_h = float(np.max(np.abs(h_interp - h_exact)))
    err_ca = float(np.max(np.abs(ca_interp - ca_exact)))
    max_err = max(err_m, err_h, err_ca)
    return dict(
        passed=bool(max_err < 1e-4),
        lut_size=LUT_SIZE,
        shaker_m_inf_max_abs_err=err_m,
        shaker_h_inf_max_abs_err=err_h,
        cacophony_m_inf_max_abs_err=err_ca,
        max_abs_err=max_err,
    )


# ---------------------------------------------------------------------------
# 1. Pre-Packed Sparse Connectomes (Pre-oriented for CPU & Post-oriented for GPU)
# ---------------------------------------------------------------------------

def _dense_to_pre_csr(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(N_pre, N_post)` matrix to pre-oriented CSR `(indptr[N_pre+1], post_idx[nnz], w[nnz])`."""
    n_pre, _n_post = mat.shape
    indptr = np.zeros(n_pre + 1, dtype=np.int32)
    idx_list: list[int] = []
    w_list: list[float] = []
    for pre in range(n_pre):
        nz = np.flatnonzero(mat[pre] != 0.0)
        for post in nz:
            idx_list.append(int(post))
            w_list.append(float(mat[pre, post]))
        indptr[pre + 1] = len(idx_list)
    return (
        np.ascontiguousarray(indptr, dtype=np.int32),
        np.ascontiguousarray(idx_list, dtype=np.int32),
        np.ascontiguousarray(w_list, dtype=np.float32),
    )


def _dense_to_post_csr(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(N_pre, N_post)` matrix to post-oriented CSR `(indptr[N_post+1], pre_idx[nnz], w[nnz])`."""
    _n_pre, n_post = mat.shape
    indptr = np.zeros(n_post + 1, dtype=np.int32)
    idx_list: list[int] = []
    w_list: list[float] = []
    for post in range(n_post):
        nz = np.flatnonzero(mat[:, post] != 0.0)
        for pre in nz:
            idx_list.append(int(pre))
            w_list.append(float(mat[pre, post]))
        indptr[post + 1] = len(idx_list)
    return (
        np.ascontiguousarray(indptr, dtype=np.int32),
        np.ascontiguousarray(idx_list, dtype=np.int32),
        np.ascontiguousarray(w_list, dtype=np.float32),
    )


def _pre_csr_to_post_csr(
    n_pre: int, n_post: int, pre_indptr: np.ndarray, pre_indices: np.ndarray, pre_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transpose a `(n_pre, n_post)` CSR into post-oriented CSR `(post_indptr, pre_indices, w)`."""
    cols_pre: list[list[int]] = [[] for _ in range(n_post)]
    cols_w: list[list[float]] = [[] for _ in range(n_post)]
    for pre in range(n_pre):
        st = int(pre_indptr[pre])
        en = int(pre_indptr[pre + 1])
        for e in range(st, en):
            post = int(pre_indices[e])
            cols_pre[post].append(pre)
            cols_w[post].append(float(pre_w[e]))
    indptr = np.zeros(n_post + 1, dtype=np.int32)
    idx_flat: list[int] = []
    w_flat: list[float] = []
    for post in range(n_post):
        idx_flat.extend(cols_pre[post])
        w_flat.extend(cols_w[post])
        indptr[post + 1] = len(idx_flat)
    return (
        np.ascontiguousarray(indptr, dtype=np.int32),
        np.ascontiguousarray(idx_flat, dtype=np.int32),
        np.ascontiguousarray(w_flat, dtype=np.float32),
    )


def _pack_active_mbon_edges(bin_mat: np.ndarray, dend_mat: np.ndarray, u_offset: int = 0):
    """Pack ONLY non-zero `bin_mat[m, u] > 0` contacts into flat edge arrays + CSR pointers."""
    n_m, _n_u = bin_mat.shape
    m_ptr = np.zeros(n_m + 1, dtype=np.int32)
    edge_m: list[int] = []
    edge_u: list[int] = []
    edge_dend: list[float] = []
    for m in range(n_m):
        cols = np.flatnonzero(bin_mat[m] > 0.0)
        for u in cols:
            edge_m.append(int(m))
            edge_u.append(int(u + u_offset))
            edge_dend.append(float(dend_mat[m, u]))
        m_ptr[m + 1] = len(edge_m)
    return (
        np.ascontiguousarray(m_ptr, dtype=np.int32),
        np.ascontiguousarray(edge_m, dtype=np.int32),
        np.ascontiguousarray(edge_u, dtype=np.int32),
        np.ascontiguousarray(edge_dend, dtype=np.float32),
    )


def prepare_fast_connectomes(connectomes: tuple[dict, dict, dict, dict] | None = None) -> dict[str, Any]:
    """Pre-pack FlyWire FAFB v783 connectomes for both activity-sparse CPU and post-CSR GPU."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, dconn, cconn = connectomes

    # Active KC -> MBON edges (556 L + 332 R + 273 AB = 1,161 edges vs 2,389 dense)
    mptr_l, em_l, eu_l, ed_l = _pack_active_mbon_edges(bconn["bin_l"], bconn["dend_l"], u_offset=0)
    mptr_r, em_r, eu_r, ed_r = _pack_active_mbon_edges(bconn["bin_r"], bconn["dend_r"], u_offset=147)
    mptr_a, em_a, eu_a, ed_a = _pack_active_mbon_edges(uconn["bin_ab"], uconn["dend_ab"], u_offset=0)

    # Pre-oriented CSR (CPU activity-sparse `if s > 1e-6:`)
    kcgd_pre_p = np.ascontiguousarray(uconn["kcgd_indptr"], dtype=np.int32)
    kcgd_pre_i = np.ascontiguousarray(uconn["kcgd_indices"], dtype=np.int32)
    kcgd_pre_w = np.ascontiguousarray(uconn["kcgd_w"], dtype=np.float32)
    kcabp_pre_p = np.ascontiguousarray(uconn["kcabp_indptr"], dtype=np.int32)
    kcabp_pre_i = np.ascontiguousarray(uconn["kcabp_indices"], dtype=np.int32)
    kcabp_pre_w = np.ascontiguousarray(uconn["kcabp_w"], dtype=np.float32)

    gap_g_p = np.ascontiguousarray(uconn["gap_kcgd_indptr"], dtype=np.int32)
    gap_g_i = np.ascontiguousarray(uconn["gap_kcgd_indices"], dtype=np.int32)
    gap_g_w = np.ascontiguousarray(uconn["gap_kcgd_w"], dtype=np.float32)
    gap_a_p = np.ascontiguousarray(uconn["gap_kcabp_indptr"], dtype=np.int32)
    gap_a_i = np.ascontiguousarray(uconn["gap_kcabp_indices"], dtype=np.int32)
    gap_a_w = np.ascontiguousarray(uconn["gap_kcabp_w"], dtype=np.float32)

    vpn_kcabp_pre_p, vpn_kcabp_pre_i, vpn_kcabp_pre_w = _dense_to_pre_csr(uconn["w_shared_kc_to_kcabp"])
    vpn_kcabp_in_p, vpn_kcabp_in_i, vpn_kcabp_in_w = _dense_to_post_csr(uconn["w_shared_kc_to_kcabp"])
    w_shared_kcabp = np.ascontiguousarray(uconn["w_shared_kc_to_kcabp"], dtype=np.float32)

    # Post-oriented CSR (GPU zero-atomic)
    kcgd_in_p, kcgd_in_i, kcgd_in_w = _pre_csr_to_post_csr(295, 295, kcgd_pre_p, kcgd_pre_i, kcgd_pre_w)
    kcabp_in_p, kcabp_in_i, kcabp_in_w = _pre_csr_to_post_csr(128, 128, kcabp_pre_p, kcabp_pre_i, kcabp_pre_w)

    # DPM & DAN weights
    kcgd_to_dpm_w0 = np.ascontiguousarray(uconn["kcgd_to_dpm_w"][:, 0], dtype=np.float32)
    kcgd_to_dpm_w1 = np.ascontiguousarray(uconn["kcgd_to_dpm_w"][:, 1], dtype=np.float32)
    kcabp_to_dpm_w0 = np.ascontiguousarray(uconn["kcabp_to_dpm_w"][:, 0], dtype=np.float32)
    kcabp_to_dpm_w1 = np.ascontiguousarray(uconn["kcabp_to_dpm_w"][:, 1], dtype=np.float32)
    dpm_to_kcgd_w0 = np.ascontiguousarray(uconn["dpm_to_kcgd_w"][0], dtype=np.float32)
    dpm_to_kcgd_w1 = np.ascontiguousarray(uconn["dpm_to_kcgd_w"][1], dtype=np.float32)
    dpm_to_kcabp_w0 = np.ascontiguousarray(uconn["dpm_to_kcabp_w"][0], dtype=np.float32)
    dpm_to_kcabp_w1 = np.ascontiguousarray(uconn["dpm_to_kcabp_w"][1], dtype=np.float32)

    kcgd_dan_ppl1 = np.ascontiguousarray(0.5 * uconn["kcgd_to_dan_w"][:, 0] + 0.5 * uconn["kcgd_to_dan_w"][:, 1], dtype=np.float32)
    kcgd_dan_pam = np.ascontiguousarray(0.5 * uconn["kcgd_to_dan_w"][:, 3] + 0.5 * uconn["kcgd_to_dan_w"][:, 4], dtype=np.float32)
    kcabp_dan_ppl1 = np.ascontiguousarray(0.5 * uconn["kcabp_to_dan_w"][:, 0] + 0.5 * uconn["kcabp_to_dan_w"][:, 5], dtype=np.float32)
    kcabp_dan_pam = np.ascontiguousarray(uconn["kcabp_to_dan_w"][:, 6], dtype=np.float32)

    # MBON17 & FBN6/FBN8
    m17_m17_in_p, m17_m17_in_i, m17_m17_in_w = _dense_to_post_csr(uconn["m17_to_m17_signed"])
    fbn8_cols = [0, 1, 4, 5, 6, 7]
    m17_fbn6_in_p, m17_fbn6_in_i, m17_fbn6_in_w = _dense_to_post_csr(uconn["m17_to_fbn8_signed"][:, fbn8_cols])
    fbn8_fbn6_in_p, fbn8_fbn6_in_i, fbn8_fbn6_in_w = _dense_to_post_csr(uconn["fbn8_to_fbn8_signed"][:, fbn8_cols])

    fbn8_dan_w = uconn["fbn8_to_dan_signed"]
    fbn8_dan_pam = np.ascontiguousarray(fbn8_dan_w[:, 3] + 0.5 * fbn8_dan_w[:, 6], dtype=np.float32)
    fbn8_dan_ppl1 = np.ascontiguousarray(0.4 * fbn8_dan_w[:, 0] + 0.4 * fbn8_dan_w[:, 1] + 0.2 * fbn8_dan_w[:, 5], dtype=np.float32)
    m17_pam_w = np.ascontiguousarray(dconn["m17_to_pam_signed"], dtype=np.float32)
    m17_ppl1_w = np.ascontiguousarray(dconn["m17_to_ppl1_signed"], dtype=np.float32)

    # CX PFL3 (both pre-oriented for CPU and post-oriented for GPU)
    n_fb = int(cconn["m17_to_fb_signed"].shape[1])
    n_col = int(len(cconn["col_col_indptr"]) - 1)
    n_p3 = 24
    m17_fb_pre_p, m17_fb_pre_i, m17_fb_pre_w = _dense_to_pre_csr(cconn["m17_to_fb_signed"])
    fb_col_pre_p = np.ascontiguousarray(cconn["fb_col_indptr"], dtype=np.int32)
    fb_col_pre_i = np.ascontiguousarray(cconn["fb_col_indices"], dtype=np.int32)
    fb_col_pre_w = np.ascontiguousarray(cconn["fb_col_w"], dtype=np.float32)
    col_col_pre_p = np.ascontiguousarray(cconn["col_col_indptr"], dtype=np.int32)
    col_col_pre_i = np.ascontiguousarray(cconn["col_col_indices"], dtype=np.int32)
    col_col_pre_w = np.ascontiguousarray(cconn["col_col_w"], dtype=np.float32)
    col_p3_pre_p = np.ascontiguousarray(cconn["col_p3_indptr"], dtype=np.int32)
    col_p3_pre_i = np.ascontiguousarray(cconn["col_p3_indices"], dtype=np.int32)
    col_p3_pre_w = np.ascontiguousarray(cconn["col_p3_w"], dtype=np.float32)
    fb_p3_pre_p, fb_p3_pre_i, fb_p3_pre_w = _dense_to_pre_csr(cconn["fb_to_pfl3_signed"])
    p3_p3_pre_p, p3_p3_pre_i, p3_p3_pre_w = _dense_to_pre_csr(cconn["pfl3_to_pfl3_w"])
    p3_dn6_pre_p, p3_dn6_pre_i, p3_dn6_pre_w = _dense_to_pre_csr(cconn["pfl3_to_dn6_w"])
    p3_lal18_pre_p, p3_lal18_pre_i, p3_lal18_pre_w = _dense_to_pre_csr(cconn["pfl3_to_lal18_w"])

    m17_fb_in_p, m17_fb_in_i, m17_fb_in_w = _dense_to_post_csr(cconn["m17_to_fb_signed"])
    fb_col_in_p, fb_col_in_i, fb_col_in_w = _pre_csr_to_post_csr(n_fb, n_col, fb_col_pre_p, fb_col_pre_i, fb_col_pre_w)
    col_col_in_p, col_col_in_i, col_col_in_w = _pre_csr_to_post_csr(n_col, n_col, col_col_pre_p, col_col_pre_i, col_col_pre_w)
    col_p3_in_p, col_p3_in_i, col_p3_in_w = _pre_csr_to_post_csr(n_col, n_p3, col_p3_pre_p, col_p3_pre_i, col_p3_pre_w)
    fb_p3_in_p, fb_p3_in_i, fb_p3_in_w = _dense_to_post_csr(cconn["fb_to_pfl3_signed"])
    p3_p3_in_p, p3_p3_in_i, p3_p3_in_w = _dense_to_post_csr(cconn["pfl3_to_pfl3_w"])
    p3_dn6_in_p, p3_dn6_in_i, p3_dn6_in_w = _dense_to_post_csr(cconn["pfl3_to_dn6_w"])
    p3_lal18_in_p, p3_lal18_in_i, p3_lal18_in_w = _dense_to_post_csr(cconn["pfl3_to_lal18_w"])
    epg_to_pfl3_w = np.ascontiguousarray(cconn["epg_to_pfl3_w"], dtype=np.float32)

    # LAL/PS 18-IN
    lal_dn_in_p, lal_dn_in_i, lal_dn_in_w = _dense_to_post_csr(uconn["lal_w_dn_in"])
    lal_mb_in_p, lal_mb_in_i, lal_mb_in_w = _dense_to_post_csr(uconn["lal_w_mb_in"])
    lal_in_in_p, lal_in_in_i, lal_in_in_w = _dense_to_post_csr(uconn["lal_w_in_in"])
    lal_in_dn_p, lal_in_dn_i, lal_in_dn_w = _dense_to_post_csr(uconn["lal_w_in_dn"])
    lal_rl_in = np.ascontiguousarray(uconn["lal_w_rl_in"], dtype=np.float32)
    lal_dn_dn = np.ascontiguousarray(uconn["lal_w_dn_dn"], dtype=np.float32)

    return dict(
        connectomes=connectomes,
        n_fb=n_fb,
        n_col=n_col,
        n_in=int(uconn["lal_w_in_dn"].shape[0]),
        mptr_l=mptr_l, edge_m_l=em_l, edge_u_l=eu_l, edge_dend_l=ed_l,
        mptr_r=mptr_r, edge_m_r=em_r, edge_u_r=eu_r, edge_dend_r=ed_r,
        mptr_a=mptr_a, edge_m_a=em_a, edge_u_a=eu_a, edge_dend_a=ed_a,
        kcgd_pre_p=kcgd_pre_p, kcgd_pre_i=kcgd_pre_i, kcgd_pre_w=kcgd_pre_w,
        kcabp_pre_p=kcabp_pre_p, kcabp_pre_i=kcabp_pre_i, kcabp_pre_w=kcabp_pre_w,
        kcgd_in_p=kcgd_in_p, kcgd_in_i=kcgd_in_i, kcgd_in_w=kcgd_in_w,
        kcabp_in_p=kcabp_in_p, kcabp_in_i=kcabp_in_i, kcabp_in_w=kcabp_in_w,
        gap_g_p=gap_g_p, gap_g_i=gap_g_i, gap_g_w=gap_g_w,
        gap_a_p=gap_a_p, gap_a_i=gap_a_i, gap_a_w=gap_a_w,
        vpn_kcabp_pre_p=vpn_kcabp_pre_p, vpn_kcabp_pre_i=vpn_kcabp_pre_i, vpn_kcabp_pre_w=vpn_kcabp_pre_w,
        vpn_kcabp_in_p=vpn_kcabp_in_p, vpn_kcabp_in_i=vpn_kcabp_in_i, vpn_kcabp_in_w=vpn_kcabp_in_w,
        w_shared_kcabp=w_shared_kcabp,
        kcgd_to_dpm_w0=kcgd_to_dpm_w0, kcgd_to_dpm_w1=kcgd_to_dpm_w1,
        kcabp_to_dpm_w0=kcabp_to_dpm_w0, kcabp_to_dpm_w1=kcabp_to_dpm_w1,
        dpm_to_kcgd_w0=dpm_to_kcgd_w0, dpm_to_kcgd_w1=dpm_to_kcgd_w1,
        dpm_to_kcabp_w0=dpm_to_kcabp_w0, dpm_to_kcabp_w1=dpm_to_kcabp_w1,
        kcgd_dan_ppl1=kcgd_dan_ppl1, kcgd_dan_pam=kcgd_dan_pam,
        kcabp_dan_ppl1=kcabp_dan_ppl1, kcabp_dan_pam=kcabp_dan_pam,
        m17_m17_in_p=m17_m17_in_p, m17_m17_in_i=m17_m17_in_i, m17_m17_in_w=m17_m17_in_w,
        m17_fbn6_in_p=m17_fbn6_in_p, m17_fbn6_in_i=m17_fbn6_in_i, m17_fbn6_in_w=m17_fbn6_in_w,
        fbn8_fbn6_in_p=fbn8_fbn6_in_p, fbn8_fbn6_in_i=fbn8_fbn6_in_i, fbn8_fbn6_in_w=fbn8_fbn6_in_w,
        fbn8_dan_pam=fbn8_dan_pam, fbn8_dan_ppl1=fbn8_dan_ppl1,
        m17_pam_w=m17_pam_w, m17_ppl1_w=m17_ppl1_w,
        m17_fb_pre_p=m17_fb_pre_p, m17_fb_pre_i=m17_fb_pre_i, m17_fb_pre_w=m17_fb_pre_w,
        fb_col_pre_p=fb_col_pre_p, fb_col_pre_i=fb_col_pre_i, fb_col_pre_w=fb_col_pre_w,
        col_col_pre_p=col_col_pre_p, col_col_pre_i=col_col_pre_i, col_col_pre_w=col_col_pre_w,
        col_p3_pre_p=col_p3_pre_p, col_p3_pre_i=col_p3_pre_i, col_p3_pre_w=col_p3_pre_w,
        fb_p3_pre_p=fb_p3_pre_p, fb_p3_pre_i=fb_p3_pre_i, fb_p3_pre_w=fb_p3_pre_w,
        p3_p3_pre_p=p3_p3_pre_p, p3_p3_pre_i=p3_p3_pre_i, p3_p3_pre_w=p3_p3_pre_w,
        p3_dn6_pre_p=p3_dn6_pre_p, p3_dn6_pre_i=p3_dn6_pre_i, p3_dn6_pre_w=p3_dn6_pre_w,
        p3_lal18_pre_p=p3_lal18_pre_p, p3_lal18_pre_i=p3_lal18_pre_i, p3_lal18_pre_w=p3_lal18_pre_w,
        m17_fb_in_p=m17_fb_in_p, m17_fb_in_i=m17_fb_in_i, m17_fb_in_w=m17_fb_in_w,
        fb_col_in_p=fb_col_in_p, fb_col_in_i=fb_col_in_i, fb_col_in_w=fb_col_in_w,
        col_col_in_p=col_col_in_p, col_col_in_i=col_col_in_i, col_col_in_w=col_col_in_w,
        col_p3_in_p=col_p3_in_p, col_p3_in_i=col_p3_in_i, col_p3_in_w=col_p3_in_w,
        fb_p3_in_p=fb_p3_in_p, fb_p3_in_i=fb_p3_in_i, fb_p3_in_w=fb_p3_in_w,
        p3_p3_in_p=p3_p3_in_p, p3_p3_in_i=p3_p3_in_i, p3_p3_in_w=p3_p3_in_w,
        p3_dn6_in_p=p3_dn6_in_p, p3_dn6_in_i=p3_dn6_in_i, p3_dn6_in_w=p3_dn6_in_w,
        p3_lal18_in_p=p3_lal18_in_p, p3_lal18_in_i=p3_lal18_in_i, p3_lal18_in_w=p3_lal18_in_w,
        epg_to_pfl3_w=epg_to_pfl3_w,
        lal_dn_in_p=lal_dn_in_p, lal_dn_in_i=lal_dn_in_i, lal_dn_in_w=lal_dn_in_w,
        lal_mb_in_p=lal_mb_in_p, lal_mb_in_i=lal_mb_in_i, lal_mb_in_w=lal_mb_in_w,
        lal_in_in_p=lal_in_in_p, lal_in_in_i=lal_in_in_i, lal_in_in_w=lal_in_in_w,
        lal_in_dn_p=lal_in_dn_p, lal_in_dn_i=lal_in_dn_i, lal_in_dn_w=lal_in_dn_w,
        lal_rl_in=lal_rl_in, lal_dn_dn=lal_dn_dn,
    )


def _pack_sparse_kc_weights(
    weights_tuple: tuple[np.ndarray, ...], fast_conn: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Pack dense `(7,147)/(4,148)/(6,128)` KC weights into flat active-edge `float32` arrays."""
    (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    ) = weights_tuple
    em_l, eu_l = fast_conn["edge_m_l"], fast_conn["edge_u_l"]
    em_r, eu_r = fast_conn["edge_m_r"], fast_conn["edge_u_r"] - 147
    em_a, eu_a = fast_conn["edge_m_a"], fast_conn["edge_u_a"]
    return dict(
        wpf_l=np.ascontiguousarray(wpf_l[em_l, eu_l], dtype=np.float32),
        wnf_l=np.ascontiguousarray(wnf_l[em_l, eu_l], dtype=np.float32),
        wps_l=np.ascontiguousarray(wps_l[em_l, eu_l], dtype=np.float32),
        wns_l=np.ascontiguousarray(wns_l[em_l, eu_l], dtype=np.float32),
        wpf_r=np.ascontiguousarray(wpf_r[em_r, eu_r], dtype=np.float32),
        wnf_r=np.ascontiguousarray(wnf_r[em_r, eu_r], dtype=np.float32),
        wps_r=np.ascontiguousarray(wps_r[em_r, eu_r], dtype=np.float32),
        wns_r=np.ascontiguousarray(wns_r[em_r, eu_r], dtype=np.float32),
        wpf_a=np.ascontiguousarray(wpf_a[em_a, eu_a], dtype=np.float32),
        wnf_a=np.ascontiguousarray(wnf_a[em_a, eu_a], dtype=np.float32),
        wps_a=np.ascontiguousarray(wps_a[em_a, eu_a], dtype=np.float32),
        wns_a=np.ascontiguousarray(wns_a[em_a, eu_a], dtype=np.float32),
        awpf_l=np.ascontiguousarray(awpf_l, dtype=np.float32),
        awnf_l=np.ascontiguousarray(awnf_l, dtype=np.float32),
        awps_l=np.ascontiguousarray(awps_l, dtype=np.float32),
        awns_l=np.ascontiguousarray(awns_l, dtype=np.float32),
        awpf_r=np.ascontiguousarray(awpf_r, dtype=np.float32),
        awnf_r=np.ascontiguousarray(awnf_r, dtype=np.float32),
        awps_r=np.ascontiguousarray(awps_r, dtype=np.float32),
        awns_r=np.ascontiguousarray(awns_r, dtype=np.float32),
        awpf_a=np.ascontiguousarray(awpf_a, dtype=np.float32),
        awnf_a=np.ascontiguousarray(awnf_a, dtype=np.float32),
        awps_a=np.ascontiguousarray(awps_a, dtype=np.float32),
        awns_a=np.ascontiguousarray(awns_a, dtype=np.float32),
        h_l=np.ascontiguousarray(h_l, dtype=np.float32),
        h_r=np.ascontiguousarray(h_r, dtype=np.float32),
        h_ab=np.ascontiguousarray(h_ab, dtype=np.float32),
    )


def _unpack_sparse_kc_weights(
    packed: dict[str, np.ndarray], fast_conn: dict[str, Any]
) -> tuple[np.ndarray, ...]:
    """Unpack flat active-edge weights back into standard `(7,147)/(4,148)/(6,128)` `float64` state tuple."""
    em_l, eu_l = fast_conn["edge_m_l"], fast_conn["edge_u_l"]
    em_r, eu_r = fast_conn["edge_m_r"], fast_conn["edge_u_r"] - 147
    em_a, eu_a = fast_conn["edge_m_a"], fast_conn["edge_u_a"]

    def _scatter(shape: tuple[int, int], em: np.ndarray, eu: np.ndarray, vals: np.ndarray) -> np.ndarray:
        out = np.zeros(shape, dtype=np.float64)
        out[em, eu] = vals.astype(np.float64)
        return out

    return (
        _scatter((7, 147), em_l, eu_l, packed["wpf_l"]),
        _scatter((7, 147), em_l, eu_l, packed["wnf_l"]),
        _scatter((7, 147), em_l, eu_l, packed["wps_l"]),
        _scatter((7, 147), em_l, eu_l, packed["wns_l"]),
        _scatter((4, 148), em_r, eu_r, packed["wpf_r"]),
        _scatter((4, 148), em_r, eu_r, packed["wnf_r"]),
        _scatter((4, 148), em_r, eu_r, packed["wps_r"]),
        _scatter((4, 148), em_r, eu_r, packed["wns_r"]),
        _scatter((6, 128), em_a, eu_a, packed["wpf_a"]),
        _scatter((6, 128), em_a, eu_a, packed["wnf_a"]),
        _scatter((6, 128), em_a, eu_a, packed["wps_a"]),
        _scatter((6, 128), em_a, eu_a, packed["wns_a"]),
        np.asarray(packed["awpf_l"], dtype=np.float64),
        np.asarray(packed["awnf_l"], dtype=np.float64),
        np.asarray(packed["awps_l"], dtype=np.float64),
        np.asarray(packed["awns_l"], dtype=np.float64),
        np.asarray(packed["awpf_r"], dtype=np.float64),
        np.asarray(packed["awnf_r"], dtype=np.float64),
        np.asarray(packed["awps_r"], dtype=np.float64),
        np.asarray(packed["awns_r"], dtype=np.float64),
        np.asarray(packed["awpf_a"], dtype=np.float64),
        np.asarray(packed["awnf_a"], dtype=np.float64),
        np.asarray(packed["awps_a"], dtype=np.float64),
        np.asarray(packed["awns_a"], dtype=np.float64),
        np.asarray(packed["h_l"], dtype=np.float64),
        np.asarray(packed["h_r"], dtype=np.float64),
        np.asarray(packed["h_ab"], dtype=np.float64),
    )


_AUDIO_CACHE: dict[tuple[int, int, str], np.ndarray] = {}


def _get_aud_band_1ms(dur_ms: int, seed: int, audio_mode: str) -> np.ndarray:
    key = (int(dur_ms), int(seed), str(audio_mode))
    cached = _AUDIO_CACHE.get(key)
    if cached is not None:
        return cached
    pcm = jon_audio.waveform(dur_ms, seed)
    band = compute_auditory_6band_1ms(pcm)
    arr = np.ascontiguousarray(pack_phase_control_audio(band, audio_mode), dtype=np.float32)
    if len(_AUDIO_CACHE) >= 32:
        _AUDIO_CACHE.clear()
    _AUDIO_CACHE[key] = arr
    return arr


# ---------------------------------------------------------------------------
# 2. Modular Fast Single-Fly CPU Numba Kernels (`float32` + LUT + Pre-CSR)
# ---------------------------------------------------------------------------

@njit(inline="always", fastmath=True)
def _lut_interp_f32(v_mv, lut):
    pos = (v_mv - np.float32(-90.0)) * np.float32(10.0)
    if pos <= np.float32(0.0):
        return lut[0]
    if pos >= np.float32(1150.0):
        return lut[1150]
    idx = int(pos)
    if idx >= 1150:
        return lut[1150]
    frac = pos - np.float32(idx)
    return lut[idx] + frac * (lut[idx + 1] - lut[idx])


@njit(inline="always", fastmath=True)
def _coba_2c_f32(
    v_d, v_s, g_ahp, ref, g_d_exc, g_d_inh,
    inv_cd, inv_cs, gld, gls, gc,
    e_exc, e_inh, e_l, e_k, v_th, v_reset, ref_steps, q_ahp, dg_ahp,
):
    f0 = np.float32(0.0)
    f1 = np.float32(1.0)
    ge_d = g_d_exc if g_d_exc > f0 else f0
    gi_d = g_d_inh if g_d_inh > f0 else f0
    g_ahp_n = q_ahp * g_ahp
    if ref > 0:
        v_s_n = v_reset
        ref_n = ref - 1
        spiked = 0
        gd = gld + ge_d + gi_d + gc
        id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh + gc * v_reset
        vd_inf = id_tot / gd
        v_d_n = vd_inf + (v_d - vd_inf) * np.exp(-inv_cd * gd)
    else:
        gd = gld + ge_d + gi_d + gc
        id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh
        gs = gls + g_ahp_n + gc
        is_tot = gls * e_l + g_ahp_n * e_k
        a11 = f1 + inv_cd * gd
        a12 = -inv_cd * gc
        a21 = -inv_cs * gc
        a22 = f1 + inv_cs * gs
        rhs_d = v_d + inv_cd * id_tot
        rhs_s = v_s + inv_cs * is_tot
        det = a11 * a22 - a12 * a21
        v_d_n = (a22 * rhs_d - a12 * rhs_s) / det
        v_s_n = (-a21 * rhs_d + a11 * rhs_s) / det
        if v_s_n >= v_th:
            v_s_n = v_reset
            ref_n = ref_steps
            g_ahp_n += dg_ahp
            spiked = 1
        else:
            ref_n = 0
            spiked = 0
    return v_d_n, v_s_n, g_ahp_n, ref_n, spiked


@njit(inline="always", fastmath=True)
def _coba_lif_f32(v, ref, inv_c, gl, ge, gi, e_exc, e_inh, e_l, v_th, v_reset, ref_steps):
    if ref > 0:
        return v_reset, ref - 1, 0
    f0 = np.float32(0.0)
    ge_p = ge if ge > f0 else f0
    gi_p = gi if gi > f0 else f0
    gtot = gl + ge_p + gi_p
    vinf = (gl * e_l + ge_p * e_exc + gi_p * e_inh) / gtot
    vn = vinf + (v - vinf) * np.exp(-inv_c * gtot)
    if vn >= v_th:
        return v_reset, ref_steps, 1
    return vn, 0, 0


@njit(cache=True, fastmath=True)
def _fast_spiking_vpn_f32(v_vpn, ref_vpn, g_sfa, s_vpn, g_in_exc, coeffs):
    n_u = len(v_vpn)
    inv_c = coeffs[VC_INV_C]; gl = coeffs[VC_GL]
    e_exc = coeffs[VC_E_EXC]; e_l = coeffs[VC_E_L]; e_k = coeffs[VC_E_K]
    v_th = coeffs[VC_V_TH]; v_reset = coeffs[VC_V_RESET]
    ref_steps = int(coeffs[VC_REF_STEPS])
    q_sfa = coeffs[VC_Q_SFA]; dg_sfa = coeffs[VC_DG_SFA]; q_syn = coeffs[VC_Q_SYN]

    f0 = np.float32(0.0); f1 = np.float32(1.0)
    sp_count = 0
    v_min = e_exc; v_max = e_k
    for u in range(n_u):
        s_vpn[u] *= q_syn
        g_sfa[u] *= q_sfa
        if ref_vpn[u] > 0:
            ref_vpn[u] -= 1
            v_vpn[u] = v_reset
        else:
            ge = g_in_exc[u] if g_in_exc[u] > f0 else f0
            gs = g_sfa[u]
            gtot = gl + ge + gs
            vinf = (gl * e_l + ge * e_exc + gs * e_k) / gtot
            v_new = vinf + (v_vpn[u] - vinf) * np.exp(-inv_c * gtot)
            if v_new >= v_th:
                v_vpn[u] = v_reset
                ref_vpn[u] = ref_steps
                s_vpn[u] += f1
                g_sfa[u] += dg_sfa
                sp_count += 1
            else:
                v_vpn[u] = v_new
        vu = v_vpn[u]
        if vu < v_min: v_min = vu
        if vu > v_max: v_max = vu
    return sp_count, v_min, v_max


@njit(cache=True, fastmath=True)
def _fast_423kc_step_1ms_f32(
    v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
    v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
    s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
    lut_shaker_m, lut_shaker_h, lut_cac_m,
    kcgd_pre_p, kcgd_pre_i, kcgd_pre_w,
    kcabp_pre_p, kcabp_pre_i, kcabp_pre_w,
    gap_g_p, gap_g_i, gap_g_w,
    gap_a_p, gap_a_i, gap_a_w,
    kcgd_to_dpm_w0, kcgd_to_dpm_w1, dpm_to_kcgd_w0, dpm_to_kcgd_w1,
    kcabp_to_dpm_w0, kcabp_to_dpm_w1, dpm_to_kcabp_w0, dpm_to_kcabp_w1,
    g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, qm_a, qh_a,
    cac_scale, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
    sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
    q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    kc_coeffs,
    m0_a_el, h0_a_el, m0_a_rst, h0_a_rst, m0_ca_el, m0_ca_rst, m0_ca_ap,
):
    f0 = np.float32(0.0); f1 = np.float32(1.0)
    feps6 = np.float32(1e-6); feps9 = np.float32(1e-9)
    inv_c = kc_coeffs[KC_INV_C]; gl = kc_coeffs[KC_GL]
    e_exc = kc_coeffs[KC_E_EXC]; e_inh = kc_coeffs[KC_E_INH]
    e_l = kc_coeffs[KC_E_L]; e_k = kc_coeffs[KC_E_K]
    v_th = kc_coeffs[KC_V_TH]; v_reset = kc_coeffs[KC_V_RESET]
    ref_ms = np.float32(int(kc_coeffs[KC_REF_STEPS]))
    dg_sfa = kc_coeffs[KC_DG_SFA]; q_syn = kc_coeffs[KC_Q_SYN]
    q_apl = kc_coeffs[KC_Q_APL]; g_apl_max = kc_coeffs[KC_G_APL_MAX]; k2_apl = kc_coeffs[KC_K2_APL]

    for u in range(295):
        s_g[u] *= q_syn
        buf_g[u] = f0
    if g_kc_kc_ns > f0:
        for pre in range(295):
            sp = s_g[pre]
            if sp > feps6:
                sc = g_kc_kc_ns * sp
                st = kcgd_pre_p[pre]; en = kcgd_pre_p[pre + 1]
                for e in range(st, en):
                    buf_g[kcgd_pre_i[e]] += sc * kcgd_pre_w[e]

    for u in range(128):
        if kcabp_scale > f0:
            s_a[u] *= q_syn
        else:
            s_a[u] = f0; ca_a[u] = f0
        buf_a[u] = f0
    if kcabp_scale > f0 and g_kcabp_rec_ns > f0:
        for pre in range(128):
            sp = s_a[pre]
            if sp > feps6:
                sc = g_kcabp_rec_ns * sp
                st = kcabp_pre_p[pre]; en = kcabp_pre_p[pre + 1]
                for e in range(st, en):
                    buf_a[kcabp_pre_i[e]] += sc * kcabp_pre_w[e]

    dv_apl_0 = v_apl_mv[0] - e_l; dv_apl_1 = v_apl_mv[1] - e_l
    act_apl_0 = (dv_apl_0 * np.float32(0.008)) if dv_apl_0 > f0 else f0
    act_apl_1 = (dv_apl_1 * np.float32(0.008)) if dv_apl_1 > f0 else f0
    s0 = np.float32(0.5) * (s_apl[0] + act_apl_0) + g_dpm_to_apl * s_dpm_gaba[0]
    s1 = np.float32(0.5) * (s_apl[1] + act_apl_1) + g_dpm_to_apl * s_dpm_gaba[1]
    g_apl_l = g_apl_max * ((s0 * s0) / (k2_apl + s0 * s0))
    g_apl_r = g_apl_max * ((s1 * s1) / (k2_apl + s1 * s1))

    v_min = e_exc; v_max = e_k
    sp_gl = 0; sp_gr = 0; sp_al = 0; sp_ar = 0
    sdpm0 = s_dpm_gaba[0]; sdpm1 = s_dpm_gaba[1]
    neg_dt_invc = -(dt_kc * kc_coeffs[KC_INV_C])

    for _sk in range(sub_kc):
        for u in range(295):
            v_gp[u] = v_g[u]
        if kcabp_scale > f0:
            for u in range(128):
                v_ap[u] = v_a[u]

        for u in range(295):
            g_sfa_g[u] *= q_sfa_kc
            vu = v_gp[u]
            if g_bar_a_kc_ns > f0:
                if abs(vu - e_l) < np.float32(1e-6):
                    mn = m0_a_el + (m_ag[u] - m0_a_el) * qm_a
                    hn = h0_a_el + (h_ag[u] - h0_a_el) * qh_a
                elif abs(vu - v_reset) < np.float32(1e-6):
                    mn = m0_a_rst + (m_ag[u] - m0_a_rst) * qm_a
                    hn = h0_a_rst + (h_ag[u] - h0_a_rst) * qh_a
                else:
                    mi = _lut_interp_f32(vu, lut_shaker_m)
                    hi = _lut_interp_f32(vu, lut_shaker_h)
                    mn = mi + (m_ag[u] - mi) * qm_a
                    hn = hi + (h_ag[u] - hi) * qh_a
                m_ag[u] = mn; h_ag[u] = hn
                ga = g_bar_a_kc_ns * (mn * mn * mn) * hn
            else:
                ga = f0

            if r_g[u] > feps9:
                v_bouton = v_ap_peak if r_g[u] > (ref_ms - f1 - feps9) else v_reset
                r_g[u] -= dt_kc
                if r_g[u] < feps9:
                    r_g[u] = f0
                v_g[u] = v_reset
            else:
                ge = g_exc_g[u] + buf_g[u]
                if ge < f0: ge = f0
                g_inh = (g_apl_l if u < 147 else g_apl_r) + g_dpm_to_kc_ns * (
                    dpm_to_kcgd_w0[u] * sdpm0 + dpm_to_kcgd_w1[u] * sdpm1
                )
                gs = g_sfa_g[u] + ga
                ggap_sum = f0; igap_sum = f0
                if g_gap_g_ns > f0:
                    st_g = gap_g_p[u]; en_g = gap_g_p[u + 1]
                    for e in range(st_g, en_g):
                        gg = g_gap_g_ns * gap_g_w[e]
                        ggap_sum += gg
                        igap_sum += gg * v_gp[gap_g_i[e]]
                gtot = gl + ge + g_inh + gs + ggap_sum
                vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k + igap_sum) / gtot
                vn = vinf + (vu - vinf) * np.exp(neg_dt_invc * gtot)
                if vn >= v_th:
                    v_g[u] = v_reset; r_g[u] = ref_ms; v_bouton = v_ap_peak
                    s_g[u] += f1; g_sfa_g[u] += dg_sfa
                    if u < 147: sp_gl += 1
                    else: sp_gr += 1
                else:
                    v_g[u] = vn; v_bouton = vn

            if cac_scale > f0:
                if abs(v_bouton - e_l) < np.float32(1e-6):
                    mc = m0_ca_el + (m_cg[u] - m0_ca_el) * qm_ca
                elif abs(v_bouton - v_ap_peak) < np.float32(1e-6):
                    mc = m0_ca_ap + (m_cg[u] - m0_ca_ap) * qm_ca
                elif abs(v_bouton - v_reset) < np.float32(1e-6):
                    mc = m0_ca_rst + (m_cg[u] - m0_ca_rst) * qm_ca
                else:
                    mci = _lut_interp_f32(v_bouton, lut_cac_m)
                    mc = mci + (m_cg[u] - mci) * qm_ca
                m_cg[u] = mc
                drv = cac_scale * (mc * mc) * (e_ca - v_bouton)
                ca_g[u] = q_ca_kc * ca_g[u] + cac_ca_dt_scale * (drv if drv > f0 else f0)
            else:
                ca_g[u] = f0

            vu_n = v_g[u]
            if vu_n < v_min: v_min = vu_n
            if vu_n > v_max: v_max = vu_n

        if kcabp_scale > f0:
            for u in range(128):
                g_sfa_a[u] *= q_sfa_kc
                vu = v_ap[u]
                if g_bar_a_kc_ns > f0:
                    if abs(vu - e_l) < np.float32(1e-6):
                        mn = m0_a_el + (m_aa[u] - m0_a_el) * qm_a
                        hn = h0_a_el + (h_aa[u] - h0_a_el) * qh_a
                    elif abs(vu - v_reset) < np.float32(1e-6):
                        mn = m0_a_rst + (m_aa[u] - m0_a_rst) * qm_a
                        hn = h0_a_rst + (h_aa[u] - h0_a_rst) * qh_a
                    else:
                        mi = _lut_interp_f32(vu, lut_shaker_m)
                        hi = _lut_interp_f32(vu, lut_shaker_h)
                        mn = mi + (m_aa[u] - mi) * qm_a
                        hn = hi + (h_aa[u] - hi) * qh_a
                    m_aa[u] = mn; h_aa[u] = hn
                    ga = g_bar_a_kc_ns * (mn * mn * mn) * hn
                else:
                    ga = f0

                if r_a[u] > feps9:
                    v_bouton = v_ap_peak if r_a[u] > (ref_ms - f1 - feps9) else v_reset
                    r_a[u] -= dt_kc
                    if r_a[u] < feps9:
                        r_a[u] = f0
                    v_a[u] = v_reset
                else:
                    gd = g_drv_a[u]
                    ge = (gd if gd > f0 else f0) + buf_a[u]
                    gi_drv = (-gd) if gd < f0 else f0
                    g_inh = (g_apl_l if u < 67 else g_apl_r) + gi_drv + g_dpm_to_kcabp_ns * (
                        dpm_to_kcabp_w0[u] * sdpm0 + dpm_to_kcabp_w1[u] * sdpm1
                    )
                    gs = g_sfa_a[u] + ga
                    ggap_sum = f0; igap_sum = f0
                    if g_gap_a_ns > f0:
                        st_a = gap_a_p[u]; en_a = gap_a_p[u + 1]
                        for e in range(st_a, en_a):
                            gg = g_gap_a_ns * gap_a_w[e]
                            ggap_sum += gg
                            igap_sum += gg * v_ap[gap_a_i[e]]
                    gtot = gl + ge + g_inh + gs + ggap_sum
                    vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k + igap_sum) / gtot
                    vn = vinf + (vu - vinf) * np.exp(neg_dt_invc * gtot)
                    if vn >= v_th:
                        v_a[u] = v_reset; r_a[u] = ref_ms; v_bouton = v_ap_peak
                        s_a[u] += f1; g_sfa_a[u] += dg_sfa
                        if u < 67: sp_al += 1
                        else: sp_ar += 1
                    else:
                        v_a[u] = vn; v_bouton = vn

                if cac_scale > f0:
                    if abs(v_bouton - e_l) < np.float32(1e-6):
                        mc = m0_ca_el + (m_ca[u] - m0_ca_el) * qm_ca
                    elif abs(v_bouton - v_ap_peak) < np.float32(1e-6):
                        mc = m0_ca_ap + (m_ca[u] - m0_ca_ap) * qm_ca
                    elif abs(v_bouton - v_reset) < np.float32(1e-6):
                        mc = m0_ca_rst + (m_ca[u] - m0_ca_rst) * qm_ca
                    else:
                        mci = _lut_interp_f32(v_bouton, lut_cac_m)
                        mc = mci + (m_ca[u] - mci) * qm_ca
                    m_ca[u] = mc
                    drv = cac_scale * (mc * mc) * (e_ca - v_bouton)
                    ca_a[u] = q_ca_kc * ca_a[u] + cac_ca_dt_scale * (drv if drv > f0 else f0)
                else:
                    ca_a[u] = f0

                vu_n = v_a[u]
                if vu_n < v_min: v_min = vu_n
                if vu_n > v_max: v_max = vu_n

    s_apl[0] = q_apl * s_apl[0] + (np.float32(sp_gl) / np.float32(147.0)) + np.float32(0.15) * (np.float32(sp_al) / np.float32(67.0))
    s_apl[1] = q_apl * s_apl[1] + (np.float32(sp_gr) / np.float32(148.0)) + np.float32(0.15) * (np.float32(sp_ar) / np.float32(61.0))

    dpm_in_0 = f0; dpm_in_1 = f0
    for u in range(295):
        sgu = s_g[u]
        if sgu > feps6:
            dpm_in_0 += kcgd_to_dpm_w0[u] * sgu
            dpm_in_1 += kcgd_to_dpm_w1[u] * sgu
    if kcabp_scale > f0:
        for u in range(128):
            sau = s_a[u]
            if sau > feps6:
                dpm_in_0 += kcabp_to_dpm_w0[u] * sau
                dpm_in_1 += kcabp_to_dpm_w1[u] * sau

    one_m_dpm_m = f1 - q_dpm_m_1ms
    one_m_dpm_g = f1 - q_dpm_gaba_1ms
    one_m_dpm_5 = f1 - q_dpm_5ht_1ms
    for h in range(2):
        va_prev = v_apl_mv[h]; vd_prev = v_dpm_mv[h]
        ge_apl = g_kc_to_apl_ns * s_apl[h]
        gt_apl = g_l_apl + ge_apl + g_gap_ad_ns
        vinf_apl = (g_l_apl * e_l + ge_apl * e_exc + g_gap_ad_ns * vd_prev) / gt_apl
        v_apl_mv[h] = vinf_apl + (va_prev - vinf_apl) * np.exp(-inv_c_apl * gt_apl)

        if dpm_scale > f0:
            kc_drv = dpm_in_0 if h == 0 else dpm_in_1
            drv = np.float32(1.8) * kc_drv + np.float32(0.35) * s_apl[h]
            ge_dpm = g_kc_to_dpm_coba_ns * drv
            gt_dpm = g_l_dpm + ge_dpm + g_gap_ad_ns
            vinf_dpm = (g_l_dpm * e_l + ge_dpm * e_exc + g_gap_ad_ns * va_prev) / gt_dpm
            v_dpm_mv[h] = vinf_dpm + (vd_prev - vinf_dpm) * np.exp(-inv_c_dpm * gt_dpm)
            v_dpm[h] = q_dpm_m_1ms * v_dpm[h] + one_m_dpm_m * drv
            dv_gap = (v_dpm_mv[h] - e_l) * np.float32(0.025)
            v_eff = v_dpm[h] + (dv_gap if dv_gap > f0 else f0)
            act = v_eff / (np.float32(0.25) + v_eff) if v_eff > f0 else f0
            s_dpm_gaba[h] = q_dpm_gaba_1ms * s_dpm_gaba[h] + one_m_dpm_g * (dpm_scale * act)
            dpm_5ht[h] = q_dpm_5ht_1ms * dpm_5ht[h] + one_m_dpm_5 * (dpm_scale * act)
        else:
            v_dpm_mv[h] = e_l; v_dpm[h] = f0; s_dpm_gaba[h] = f0; dpm_5ht[h] = f0

        if v_apl_mv[h] < v_min: v_min = v_apl_mv[h]
        if v_apl_mv[h] > v_max: v_max = v_apl_mv[h]
        if v_dpm_mv[h] < v_min: v_min = v_dpm_mv[h]
        if v_dpm_mv[h] > v_max: v_max = v_dpm_mv[h]

    return sp_gl, sp_gr, sp_al, sp_ar, v_min, v_max


@njit(cache=True, fastmath=True)
def _fast_prepare_5ms(
    f,
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    lut_shaker_m, lut_shaker_h, lut_cac_m,
    mptr_l, edge_u_l, edge_dend_l,
    mptr_r, edge_u_r, edge_dend_r,
    mptr_a, edge_u_a, edge_dend_a,
    w_shared_kcabp,
    kcgd_pre_p, kcgd_pre_i, kcgd_pre_w,
    kcabp_pre_p, kcabp_pre_i, kcabp_pre_w,
    gap_g_p, gap_g_i, gap_g_w,
    gap_a_p, gap_a_i, gap_a_w,
    kcgd_to_dpm_w0, kcgd_to_dpm_w1, dpm_to_kcgd_w0, dpm_to_kcgd_w1,
    kcabp_to_dpm_w0, kcabp_to_dpm_w1, dpm_to_kcabp_w0, dpm_to_kcabp_w1,
    kcgd_dan_ppl1, kcgd_dan_pam, kcabp_dan_ppl1, kcabp_dan_pam,
    aud_gains, is_global_da, rate,
    vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, qm_a, qh_a,
    cac_scale, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
    sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
    g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
    q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
    q_rate, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    fbn_dan_scale, g_kc_to_dan_ns,
    w_slow_l, w_slow_r, w_slow_ab,
    m0_a_el, h0_a_el, m0_a_rst, h0_a_rst, m0_ca_el, m0_ca_rst, m0_ca_ap,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
    v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
    v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
    s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
    ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
    dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
    rcam_g, rcam_a,
    et_l, ew_l, et_r, ew_r, et_a, ew_a,
    aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
    ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
    sp_pam_f, sp_ppl1_f, dn_fired_f, sf_arr, si_arr,
):
    f0 = np.float32(0.0); f1 = np.float32(1.0)
    feps6 = np.float32(1e-6); feps8 = np.float32(1e-8)
    n_aud = len(aud_gains)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    one_m_q_vad = f1 - q_vad
    one_m_q_dn_ad = f1 - q_dn_ad
    one_m_q_aad = f1 - q_aad
    one_m_q_cam = f1 - q_cam
    one_m_q_tag = f1 - q_tag
    one_m_q_rate = f1 - q_rate

    for u in range(147):
        xi = x_kc_l[f, u]
        if xi < f0: xi = f0
        tr = xi - g_vpn_ad * ad[u]
        gin[u] = g_vpn_drive_ns * tr if tr > f0 else f0
        ad[u] = q_vad * ad[u] + one_m_q_vad * xi
    for u in range(148):
        idx = 147 + u
        xi = x_kc_r[f, u]
        if xi < f0: xi = f0
        tr = xi - g_vpn_ad * ad[idx]
        gin[idx] = g_vpn_drive_ns * tr if tr > f0 else f0
        ad[idx] = q_vad * ad[idx] + one_m_q_vad * xi

    csum = f0
    for k in range(4):
        rk = dn4_vis[f, k]
        ok = dn_ad[k] - rk
        if ok < f0: ok = f0
        dn_ad[k] = q_dn_ad * dn_ad[k] + one_m_q_dn_ad * rk
        nk = ok / dn4_scales[k]
        if nk > np.float32(2.5): nk = np.float32(2.5)
        dn_on[k] = nk
        csum += nk
    cmean = csum * np.float32(0.25)
    for k in range(4):
        blend_k = dn4_own_mix * dn_on[k] + (f1 - dn4_own_mix) * cmean
        if is_global_da:
            r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + one_m_q_rate * blend_k
        bidx = k * 4
        g_in_vdn[bidx] = g_vpn_dn_drive_ns * np.float32(0.85) * blend_k
        g_in_vdn[bidx + 1] = g_vpn_dn_drive_ns * f1 * blend_k
        g_in_vdn[bidx + 2] = g_vpn_dn_drive_ns * np.float32(1.15) * blend_k
        g_in_vdn[bidx + 3] = g_vpn_dn_drive_ns * np.float32(1.30) * blend_k

    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    kc_sp_g = si_arr[SI_KC_SP_G]
    kc_sp_a = si_arr[SI_KC_SP_A]
    aud_sp_tot = si_arr[SI_AUD_SP_TOT]

    for s_i in range(5):
        _, mn_v, mx_v = _fast_spiking_vpn_f32(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
        if float(mn_v) < v_min_all: v_min_all = float(mn_v)
        if float(mx_v) > v_max_all: v_max_all = float(mx_v)
        for u in range(295):
            g_exc_g[u] = g_v2k * s_vpn[u]
        if kcabp_scale > f0:
            for u in range(128):
                g_drv_a[u] = f0
            for j in range(295):
                svj = s_vpn[j]
                if svj > feps6:
                    sc_j = g_kcabp_drive_ns * svj
                    w_row = w_shared_kcabp[j]
                    for u in range(128):
                        g_drv_a[u] += sc_j * w_row[u]

        sgl, sgr, sal, sar, mn_k, mx_k = _fast_423kc_step_1ms_f32(
            v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
            v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
            s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
            lut_shaker_m, lut_shaker_h, lut_cac_m,
            kcgd_pre_p, kcgd_pre_i, kcgd_pre_w,
            kcabp_pre_p, kcabp_pre_i, kcabp_pre_w,
            gap_g_p, gap_g_i, gap_g_w,
            gap_a_p, gap_a_i, gap_a_w,
            kcgd_to_dpm_w0, kcgd_to_dpm_w1, dpm_to_kcgd_w0, dpm_to_kcgd_w1,
            kcabp_to_dpm_w0, kcabp_to_dpm_w1, dpm_to_kcabp_w0, dpm_to_kcabp_w1,
            g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
            g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
            g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
            g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
            g_bar_a_kc_ns, qm_a, qh_a,
            cac_scale, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
            sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
            q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
            kc_coeffs,
            m0_a_el, h0_a_el, m0_a_rst, h0_a_rst, m0_ca_el, m0_ca_rst, m0_ca_ap,
        )
        kc_sp_g += sgl + sgr
        kc_sp_a += sal + sar
        if float(mn_k) < v_min_all: v_min_all = float(mn_k)
        if float(mx_k) > v_max_all: v_max_all = float(mx_k)

        if audio_scale > f0:
            ms_idx = f * 5 + s_i
            for ua in range(n_aud):
                xa = aud_band_1ms[ms_idx, ua % 6]
                ona = xa - g_aud_ad * ad_aud[ua]
                ad_aud[ua] = q_aad * ad_aud[ua] + one_m_q_aad * xa
                gin_aud[ua] = audio_scale * g_aud_drive_ns * aud_gains[ua] * ona if ona > f0 else f0
            spa, mn_a, mx_a = _fast_spiking_vpn_f32(v_aud, r_aud, sf_aud, s_aud, gin_aud, aud_vpn_coeffs)
            aud_sp_tot += spa
            if float(mn_a) < v_min_all: v_min_all = float(mn_a)
            if float(mx_a) > v_max_all: v_max_all = float(mx_a)

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all
    si_arr[SI_KC_SP_G] = kc_sp_g
    si_arr[SI_KC_SP_A] = kc_sp_a
    si_arr[SI_AUD_SP_TOT] = aud_sp_tot
    sf_arr[SF_DPM_5HT_ACC_L] += float(dpm_5ht[0])
    sf_arr[SF_DPM_5HT_ACC_R] += float(dpm_5ht[1])

    act_kc_tot = 0
    if rate > f0:
        for u in range(295):
            cau = ca_g[u]
            if s_g[u] > np.float32(0.05):
                act_kc_tot += 1
            c2 = cau * cau
            cacam = c2 / (c2 + k_ca2) if cau > f0 else f0
            if cacam > rcam_g[u]:
                rcam_g[u] = rcam_g[u] + a_cam_on * (cacam - rcam_g[u])
            else:
                rcam_g[u] = q_cam * rcam_g[u] + one_m_q_cam * cacam
        if kcabp_scale > f0:
            for u in range(128):
                cau = ca_a[u]
                c2 = cau * cau
                cacam = c2 / (c2 + k_ca2) if cau > f0 else f0
                if cacam > rcam_a[u]:
                    rcam_a[u] = rcam_a[u] + a_cam_on * (cacam - rcam_a[u])
                else:
                    rcam_a[u] = q_cam * rcam_a[u] + one_m_q_cam * cacam
    sf_arr[SF_KC_VIS_ACTIVE] = 1.0 if act_kc_tot >= 4 else 0.0

    g_dpm_m11 = g_dpm_to_mbon11_ns * (np.float32(0.926) * s_dpm_gaba[0] + np.float32(0.074) * s_dpm_gaba[1])
    sa_sum = f0
    if kcabp_scale > f0:
        for u in range(128):
            sa_sum += s_a[u]
    kcabp_m11_exc = g_kcabp_mbon11_ns * (sa_sum / np.float32(128.0)) if kcabp_scale > f0 else f0

    for m in range(7):
        mp = f0; mn = f0; du_sum = f0; ws = w_slow_l[m]; one_m_ws = f1 - ws
        st = mptr_l[m]; en = mptr_l[m + 1]
        for e in range(st, en):
            xk = s_g[edge_u_l[e]] * kc_syn_scale
            if rate > f0:
                et_l[e] *= q_tap; ew_l[e] *= q_wait
            if xk > feps8 or is_global_da:
                wpe = one_m_ws * wpf_l[e] + ws * wps_l[e]
                wne = one_m_ws * wnf_l[e] + ws * wns_l[e]
                du = edge_dend_l[e] * xk
                mp += wpe * du; mn += wne * du; du_sum += du
        amp = f0; amn = f0
        if audio_scale > f0:
            for ua in range(n_aud):
                xa = s_aud[ua] * aud_syn_scale
                if rate > f0:
                    aef_l[m, ua] = q_tag * aef_l[m, ua] + one_m_q_tag * xa
                    aet_l[m, ua] *= q_tap; aew_l[m, ua] *= q_wait
                if xa > feps8:
                    awpe = one_m_ws * awpf_l[m, ua] + ws * awps_l[m, ua]
                    awne = one_m_ws * awnf_l[m, ua] + ws * awns_l[m, ua]
                    amp += awpe * xa; amn += awne * xa
        pol = _LEFT_MBON_POL_F32[m]
        h_eff = pol * h_l[m] * du_sum if is_global_da else f0
        if pol > f0:
            ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < f0 else f0)
        else:
            ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < f0 else f0)
        if m == 0:
            ge_mbl[0] += kcabp_m11_exc; gi_mbl[0] += g_dpm_m11

    for r in range(4):
        mp = f0; mn = f0; du_sum = f0; ws = w_slow_r[r]; one_m_ws = f1 - ws
        st = mptr_r[r]; en = mptr_r[r + 1]
        for e in range(st, en):
            xk = s_g[edge_u_r[e]] * kc_syn_scale
            if rate > f0:
                et_r[e] *= q_tap; ew_r[e] *= q_wait
            if xk > feps8 or is_global_da:
                wpe = one_m_ws * wpf_r[e] + ws * wps_r[e]
                wne = one_m_ws * wnf_r[e] + ws * wns_r[e]
                du = edge_dend_r[e] * xk
                mp += wpe * du; mn += wne * du; du_sum += du
        amp = f0; amn = f0
        if audio_scale > f0:
            for ua in range(n_aud):
                xa = s_aud[ua] * aud_syn_scale
                if rate > f0:
                    aef_r[r, ua] = q_tag * aef_r[r, ua] + one_m_q_tag * xa
                    aet_r[r, ua] *= q_tap; aew_r[r, ua] *= q_wait
                if xa > feps8:
                    awpe = one_m_ws * awpf_r[r, ua] + ws * awps_r[r, ua]
                    awne = one_m_ws * awnf_r[r, ua] + ws * awns_r[r, ua]
                    amp += awpe * xa; amn += awne * xa
        pol = _RIGHT_MBON_POL_F32[r]
        h_eff = pol * h_r[r] * du_sum if is_global_da else f0
        if pol > f0:
            ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < f0 else f0)
        else:
            ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < f0 else f0)

    for a in range(6):
        mp = f0; mn = f0; du_sum = f0; ws = w_slow_ab[a]; one_m_ws = f1 - ws
        if kcabp_scale > f0:
            st = mptr_a[a]; en = mptr_a[a + 1]
            for e in range(st, en):
                xk = s_a[edge_u_a[e]] * kc_syn_scale
                if rate > f0:
                    et_a[e] *= q_tap; ew_a[e] *= q_wait
                if xk > feps8 or is_global_da:
                    wpe = one_m_ws * wpf_a[e] + ws * wps_a[e]
                    wne = one_m_ws * wnf_a[e] + ws * wns_a[e]
                    du = edge_dend_a[e] * xk
                    mp += wpe * du; mn += wne * du; du_sum += du
        amp = f0; amn = f0
        if audio_scale > f0:
            for ua in range(n_aud):
                xa = s_aud[ua] * aud_syn_scale
                if rate > f0:
                    aef_a[a, ua] = q_tag * aef_a[a, ua] + one_m_q_tag * xa
                    aet_a[a, ua] *= q_tap; aew_a[a, ua] *= q_wait
                if xa > feps8:
                    awpe = one_m_ws * awpf_a[a, ua] + ws * awps_a[a, ua]
                    awne = one_m_ws * awnf_a[a, ua] + ws * awns_a[a, ua]
                    amp += awpe * xa; amn += awne * xa
        pol = _AB_MBON_POL_F32[a]
        h_eff = pol * h_ab[a] * du_sum if is_global_da else f0
        if pol > f0:
            ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kcabp_ab_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbab[a] = g_kcabp_ab_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < f0 else f0)
        else:
            ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kcabp_ab_exc_ns * h_eff if h_eff > f0 else f0)
            gi_mbab[a] = g_kcabp_ab_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < f0 else f0)

    kc_drv_ppl1 = f0; kc_drv_pam = f0
    if fbn_dan_scale > f0 and g_kc_to_dan_ns > f0:
        for u in range(295):
            sgu = s_g[u]
            if sgu > feps6:
                kc_drv_ppl1 += kcgd_dan_ppl1[u] * sgu
                kc_drv_pam += kcgd_dan_pam[u] * sgu
        if kcabp_scale > f0:
            for u in range(128):
                sau = s_a[u]
                if sau > feps6:
                    kc_drv_ppl1 += kcabp_dan_ppl1[u] * sau
                    kc_drv_pam += kcabp_dan_pam[u] * sau
        sf_arr[SF_KC_DAN_PPL1] = float(g_kc_to_dan_ns * (kc_drv_ppl1 / (f1 + kc_drv_ppl1)))
        sf_arr[SF_KC_DAN_PAM] = float(g_kc_to_dan_ns * (kc_drv_pam / (f1 + kc_drv_pam)))
    else:
        sf_arr[SF_KC_DAN_PPL1] = 0.0; sf_arr[SF_KC_DAN_PAM] = 0.0

    for k in range(4):
        dn_fired_f[k] = 0; sp_pam_f[k] = 0; sp_ppl1_f[k] = 0


@njit(cache=True, fastmath=True)
def _fast_substep_1ms(
    f, s_i,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    g_lc10_dn, lut_shaker_m, lut_shaker_h,
    m17_m17_in_p, m17_m17_in_i, m17_m17_in_w,
    m17_fbn6_in_p, m17_fbn6_in_i, m17_fbn6_in_w,
    fbn8_fbn6_in_p, fbn8_fbn6_in_i, fbn8_fbn6_in_w,
    fbn8_dan_pam, fbn8_dan_ppl1, m17_pam_w, m17_ppl1_w,
    m17_fb_pre_p, m17_fb_pre_i, m17_fb_pre_w,
    fb_col_pre_p, fb_col_pre_i, fb_col_pre_w,
    col_col_pre_p, col_col_pre_i, col_col_pre_w,
    col_p3_pre_p, col_p3_pre_i, col_p3_pre_w,
    fb_p3_pre_p, fb_p3_pre_i, fb_p3_pre_w,
    p3_p3_pre_p, p3_p3_pre_i, p3_p3_pre_w,
    p3_dn6_pre_p, p3_dn6_pre_i, p3_dn6_pre_w,
    p3_lal18_pre_p, p3_lal18_pre_i, p3_lal18_pre_w,
    ge_epg_p3_const, ge_col_rest,
    lal_dn_in_p, lal_dn_in_i, lal_dn_in_w,
    lal_mb_in_p, lal_mb_in_i, lal_mb_in_w,
    lal_in_in_p, lal_in_in_i, lal_in_in_w,
    lal_in_dn_p, lal_in_dn_i, lal_in_dn_w,
    lal_rl_in, lal_dn_dn,
    vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
    is_global_da, q_syn, q_cx_syn, g_m2m_ns, g_ab_m2m_ns, g_vis_dn_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
    n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
    g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_dan_to_dan_ns,
    da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
    ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal, qm_a_1ms, qh_a_1ms, g_bar_a_dn_ns,
    enable_cx_pfl3,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns, g_p3_dn_ns, g_p3_lal_ns,
    v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
    vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
    s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam,
    vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
    s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1,
    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
    g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
    vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    dn_fired_f, sf_arr, si_arr, dn_out_row,
):
    f0 = np.float32(0.0); f1 = np.float32(1.0); feps6 = np.float32(1e-6)
    inv_sub = np.float32(0.2)
    inv_n_dan = f1 / np.float32(n_dan_pool)
    v_min_all = sf_arr[SF_V_MIN_ALL]; v_max_all = sf_arr[SF_V_MAX_ALL]
    g_kc_dan_ppl1 = np.float32(sf_arr[SF_KC_DAN_PPL1])
    g_kc_dan_pam = np.float32(sf_arr[SF_KC_DAN_PAM])

    _, mn_vdn, mx_vdn = _fast_spiking_vpn_f32(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
    if float(mn_vdn) < v_min_all: v_min_all = float(mn_vdn)
    if float(mx_vdn) > v_max_all: v_max_all = float(mx_vdn)

    for m in range(7): s17[m] = s_mbl[m]
    for r in range(4): s17[7 + r] = s_mbr[r]
    for a in range(6): s17[11 + a] = s_mbab[a]

    mb_inv_cd = mbon_coba_coeffs[CC_INV_CD]; mb_inv_cs = mbon_coba_coeffs[CC_INV_CS]
    mb_gld = mbon_coba_coeffs[CC_GLD]; mb_gls = mbon_coba_coeffs[CC_GLS]; mb_gc = mbon_coba_coeffs[CC_GC]
    mb_e_exc = mbon_coba_coeffs[CC_E_EXC]; mb_e_inh = mbon_coba_coeffs[CC_E_INH]
    mb_e_l = mbon_coba_coeffs[CC_E_L]; mb_e_k = mbon_coba_coeffs[CC_E_K]
    mb_v_th = mbon_coba_coeffs[CC_V_TH]; mb_v_reset = mbon_coba_coeffs[CC_V_RESET]
    mb_ref = int(mbon_coba_coeffs[CC_REF_STEPS]); mb_q_ahp = mbon_coba_coeffs[CC_Q_AHP]; mb_dg_ahp = mbon_coba_coeffs[CC_DG_AHP]

    for m in range(7):
        s_mbl[m] *= q_syn
        ce = f0; ci = f0
        st = m17_m17_in_p[m]; en = m17_m17_in_p[m + 1]
        for e in range(st, en):
            j = m17_m17_in_i[e]; sj = s17[j]
            if sj > feps6:
                g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
                w_jm = m17_m17_in_w[e]
                if w_jm > f0: ce += g_x * w_jm * sj
                else: ci += g_x * (-w_jm) * sj
        vd, vs, ahp, rf, sp = _coba_2c_f32(
            vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], ge_mbl[m] + ce, gi_mbl[m] + ci,
            mb_inv_cd, mb_inv_cs, mb_gld, mb_gls, mb_gc, mb_e_exc, mb_e_inh, mb_e_l, mb_e_k, mb_v_th, mb_v_reset, mb_ref, mb_q_ahp, mb_dg_ahp,
        )
        vd_mbl[m] = vd; vs_mbl[m] = vs; ahp_mbl[m] = ahp; ref_mbl[m] = rf
        if sp: s_mbl[m] += f1; sp_mbl[m] += 1
        if float(vd) < v_min_all: v_min_all = float(vd)
        if float(vs) < v_min_all: v_min_all = float(vs)
        if float(vd) > v_max_all: v_max_all = float(vd)
        if float(vs) > v_max_all: v_max_all = float(vs)

    for r in range(4):
        s_mbr[r] *= q_syn
        ce = f0; ci = f0
        st = m17_m17_in_p[7 + r]; en = m17_m17_in_p[8 + r]
        for e in range(st, en):
            j = m17_m17_in_i[e]; sj = s17[j]
            if sj > feps6:
                g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
                w_jm = m17_m17_in_w[e]
                if w_jm > f0: ce += g_x * w_jm * sj
                else: ci += g_x * (-w_jm) * sj
        vd, vs, ahp, rf, sp = _coba_2c_f32(
            vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], ge_mbr[r] + ce, gi_mbr[r] + ci,
            mb_inv_cd, mb_inv_cs, mb_gld, mb_gls, mb_gc, mb_e_exc, mb_e_inh, mb_e_l, mb_e_k, mb_v_th, mb_v_reset, mb_ref, mb_q_ahp, mb_dg_ahp,
        )
        vd_mbr[r] = vd; vs_mbr[r] = vs; ahp_mbr[r] = ahp; ref_mbr[r] = rf
        if sp: s_mbr[r] += f1; sp_mbr[r] += 1
        if float(vd) < v_min_all: v_min_all = float(vd)
        if float(vs) < v_min_all: v_min_all = float(vs)
        if float(vd) > v_max_all: v_max_all = float(vd)
        if float(vs) > v_max_all: v_max_all = float(vs)

    for a in range(6):
        s_mbab[a] *= q_syn
        ce = f0; ci = f0
        st = m17_m17_in_p[11 + a]; en = m17_m17_in_p[12 + a]
        for e in range(st, en):
            j = m17_m17_in_i[e]; sj = s17[j]
            if sj > feps6:
                w_jm = m17_m17_in_w[e]
                if w_jm > f0: ce += g_ab_m2m_ns * w_jm * sj
                else: ci += g_ab_m2m_ns * (-w_jm) * sj
        vd, vs, ahp, rf, sp = _coba_2c_f32(
            vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], ge_mbab[a] + ce, gi_mbab[a] + ci,
            mb_inv_cd, mb_inv_cs, mb_gld, mb_gls, mb_gc, mb_e_exc, mb_e_inh, mb_e_l, mb_e_k, mb_v_th, mb_v_reset, mb_ref, mb_q_ahp, mb_dg_ahp,
        )
        vd_mbab[a] = vd; vs_mbab[a] = vs; ahp_mbab[a] = ahp; ref_mbab[a] = rf
        if sp: s_mbab[a] += f1; sp_mbab[a] += 1
        if float(vd) < v_min_all: v_min_all = float(vd)
        if float(vs) < v_min_all: v_min_all = float(vs)
        if float(vd) > v_max_all: v_max_all = float(vd)
        if float(vs) > v_max_all: v_max_all = float(vs)

    for m in range(7): s17[m] = s_mbl[m]
    for r in range(4): s17[7 + r] = s_mbr[r]
    for a in range(6): s17[11 + a] = s_mbab[a]

    # 8 FBN/SMP
    s_fbn8[2] = s_mbab[0]; s_fbn8[3] = s_mbab[1]
    for i in range(8): s_fbn_prev[i] = s_fbn8[i]
    fb_inv_cd = fbn_coba_coeffs[CC_INV_CD]; fb_inv_cs = fbn_coba_coeffs[CC_INV_CS]
    fb_gld = fbn_coba_coeffs[CC_GLD]; fb_gls = fbn_coba_coeffs[CC_GLS]; fb_gc = fbn_coba_coeffs[CC_GC]
    fb_e_exc = fbn_coba_coeffs[CC_E_EXC]; fb_e_inh = fbn_coba_coeffs[CC_E_INH]
    fb_e_l = fbn_coba_coeffs[CC_E_L]; fb_e_k = fbn_coba_coeffs[CC_E_K]
    fb_v_th = fbn_coba_coeffs[CC_V_TH]; fb_v_reset = fbn_coba_coeffs[CC_V_RESET]
    fb_ref = int(fbn_coba_coeffs[CC_REF_STEPS]); fb_q_ahp = fbn_coba_coeffs[CC_Q_AHP]; fb_dg_ahp = fbn_coba_coeffs[CC_DG_AHP]

    for idx6 in range(6):
        f8 = idx6 if idx6 < 2 else idx6 + 2
        ge = g_fbn_base_ns; gi = f0
        st = m17_fbn6_in_p[idx6]; en = m17_fbn6_in_p[idx6 + 1]
        for e in range(st, en):
            sm = s17[m17_fbn6_in_i[e]]
            if sm > feps6:
                w = m17_fbn6_in_w[e]
                if w > f0: ge += g_m17_fbn_ns * w * sm
                else: gi += g_m17_fbn_ns * (-w) * sm
        st = fbn8_fbn6_in_p[idx6]; en = fbn8_fbn6_in_p[idx6 + 1]
        for e in range(st, en):
            sfj = s_fbn_prev[fbn8_fbn6_in_i[e]]
            if sfj > feps6:
                w = fbn8_fbn6_in_w[e]
                if w > f0: ge += g_fbn_fbn_ns * w * sfj
                else: gi += g_fbn_fbn_ns * (-w) * sfj
        s_fbn8[f8] *= q_syn
        vd, vs, ahp, rf, sp = _coba_2c_f32(
            vd_fbn6[idx6], vs_fbn6[idx6], ahp_fbn6[idx6], ref_fbn6[idx6], ge, gi,
            fb_inv_cd, fb_inv_cs, fb_gld, fb_gls, fb_gc, fb_e_exc, fb_e_inh, fb_e_l, fb_e_k, fb_v_th, fb_v_reset, fb_ref, fb_q_ahp, fb_dg_ahp,
        )
        vd_fbn6[idx6] = vd; vs_fbn6[idx6] = vs; ahp_fbn6[idx6] = ahp; ref_fbn6[idx6] = rf
        if sp: s_fbn8[f8] += f1; fbn_sp_tot[f8] += 1
        if float(vd) < v_min_all: v_min_all = float(vd)
        if float(vs) < v_min_all: v_min_all = float(vs)
        if float(vd) > v_max_all: v_max_all = float(vd)
        if float(vs) > v_max_all: v_max_all = float(vs)

    # 32 Spiking DANs
    ge_fbn_pam = f0; gi_fbn_pam = f0; ge_fbn_ppl1 = f0; gi_fbn_ppl1 = f0; g_m11_inh = f0
    if fbn_dan_scale > f0:
        g_m11_inh = g_m11_to_ppl1_ns * s_mbl[0]
        fbn_pam_raw = f0; fbn_ppl1_raw = f0
        for fi in range(8):
            sfi = s_fbn8[fi]
            if sfi > feps6:
                fbn_pam_raw += fbn8_dan_pam[fi] * sfi
                fbn_ppl1_raw += fbn8_dan_ppl1[fi] * sfi
        m17_pam_raw = f0; m17_ppl1_raw = f0
        for mi in range(1, 17):
            smi = s17[mi]
            if smi > feps6:
                m17_pam_raw += m17_pam_w[mi] * smi
                m17_ppl1_raw += m17_ppl1_w[mi] * smi
        val_p = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_pam_raw + g_m17_to_dan_ns * m17_pam_raw)
        if val_p > f0: ge_fbn_pam = val_p
        else: gi_fbn_pam = -val_p
        val_n = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_ppl1_raw + g_m17_to_dan_ns * m17_ppl1_raw)
        if val_n > f0: ge_fbn_ppl1 = val_n
        else: gi_fbn_ppl1 = -val_n

    da_inv_cd = dan_coba_coeffs[CC_INV_CD]; da_inv_cs = dan_coba_coeffs[CC_INV_CS]
    da_gld = dan_coba_coeffs[CC_GLD]; da_gls = dan_coba_coeffs[CC_GLS]; da_gc = dan_coba_coeffs[CC_GC]
    da_e_exc = dan_coba_coeffs[CC_E_EXC]; da_e_inh = dan_coba_coeffs[CC_E_INH]
    da_e_l = dan_coba_coeffs[CC_E_L]; da_e_k = dan_coba_coeffs[CC_E_K]
    da_v_th = dan_coba_coeffs[CC_V_TH]; da_v_reset = dan_coba_coeffs[CC_V_RESET]
    da_ref = int(dan_coba_coeffs[CC_REF_STEPS]); da_q_ahp = dan_coba_coeffs[CC_Q_AHP]; da_dg_ahp = dan_coba_coeffs[CC_DG_AHP]

    n_active_pools = 1 if is_global_da else 4
    for k in range(n_active_pools):
        g_us_pam[k] *= q_us_1ms; g_us_ppl1[k] *= q_us_1ms
        ge_p = g_pace_dan_ns + g_us_pam[k] + g_kc_dan_pam + ge_fbn_pam
        gi_p = gi_fbn_pam + g_dan_to_dan_ns * (np.float32(0.5) * s_pam_pool[k] + np.float32(0.5) * s_ppl1_pool[k])
        ge_n = g_pace_dan_ns + g_us_ppl1[k] + g_kc_dan_ppl1 + ge_fbn_ppl1
        gi_n = g_m11_inh + gi_fbn_ppl1 + g_dan_to_dan_ns * s_ppl1_pool[k]

        sp_pk = 0; da_rel_p = f0
        for i in range(n_dan_pool):
            idx_bg = k * n_dan_pool + i
            gb_e = q_dan_syn * ge_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) * inv_sub
            gb_i = q_dan_syn * gi_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) * inv_sub
            ge_bg_pam[k, i] = gb_e; gi_bg_pam[k, i] = gb_i
            uv = da_u0 + q_fac_1ms * (u_ves_pam[k, i] - da_u0)
            xv = f1 - q_rec_1ms * (f1 - x_ves_pam[k, i])
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i], ge_p + gb_e, gi_p + gb_i,
                da_inv_cd, da_inv_cs, da_gld, da_gls, da_gc, da_e_exc, da_e_inh, da_e_l, da_e_k, da_v_th, da_v_reset, da_ref, da_q_ahp, da_dg_ahp,
            )
            vd_pam[k, i] = vd; vs_pam[k, i] = vs; ahp_pam[k, i] = ahp; ref_pam[k, i] = rf
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)
            if sp:
                sp_pk += 1; uv = uv + da_u0 * (f1 - uv)
                da_rel_p += gamma_da_max_uM * (uv * xv); xv *= (f1 - uv)
            u_ves_pam[k, i] = uv; x_ves_pam[k, i] = xv

        sp_nk = 0; da_rel_n = f0
        for i in range(n_dan_pool):
            idx_bg = (4 + k) * n_dan_pool + i
            gb_e = q_dan_syn * ge_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) * inv_sub
            gb_i = q_dan_syn * gi_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) * inv_sub
            ge_bg_ppl1[k, i] = gb_e; gi_bg_ppl1[k, i] = gb_i
            uv = da_u0 + q_fac_1ms * (u_ves_ppl1[k, i] - da_u0)
            xv = f1 - q_rec_1ms * (f1 - x_ves_ppl1[k, i])
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i], ge_n + gb_e, gi_n + gb_i,
                da_inv_cd, da_inv_cs, da_gld, da_gls, da_gc, da_e_exc, da_e_inh, da_e_l, da_e_k, da_v_th, da_v_reset, da_ref, da_q_ahp, da_dg_ahp,
            )
            vd_ppl1[k, i] = vd; vs_ppl1[k, i] = vs; ahp_ppl1[k, i] = ahp; ref_ppl1[k, i] = rf
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)
            if sp:
                sp_nk += 1; uv = uv + da_u0 * (f1 - uv)
                da_rel_n += gamma_da_max_uM * (uv * xv); xv *= (f1 - uv)
            u_ves_ppl1[k, i] = uv; x_ves_ppl1[k, i] = xv

        s_pam_pool[k] = q_dan_syn * s_pam_pool[k] + np.float32(sp_pk) * inv_n_dan
        s_ppl1_pool[k] = q_dan_syn * s_ppl1_pool[k] + np.float32(sp_nk) * inv_n_dan
        pam_sp_tot[k] += sp_pk; ppl1_sp_tot[k] += sp_nk; sp_pam_f[k] += sp_pk; sp_ppl1_f[k] += sp_nk
        cp_tot = c_pam[k] + da_rel_p
        c_pam[k] = cp_tot / (f1 + np.float32(0.001) * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + cp_tot) + ddat_k_diff_s))
        cn_tot = c_ppl1[k] + da_rel_n
        c_ppl1[k] = cn_tot / (f1 + np.float32(0.001) * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + cn_tot) + ddat_k_diff_s))

    if is_global_da:
        for k in range(1, 4):
            c_pam[k] = c_pam[0]; c_ppl1[k] = c_ppl1[0]

    # 2 Relays
    s_m20_f32 = np.float32(sf_arr[5]) * q_syn
    vd_m20, vs_m20, ahp_m20, ref_m20, sp = _coba_2c_f32(
        np.float32(sf_arr[6]), np.float32(sf_arr[7]), np.float32(sf_arr[8]), int(si_arr[3]),
        g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0], g_09L_m20_ns * s_mbl[3],
        mb_inv_cd, mb_inv_cs, mb_gld, mb_gls, mb_gc, mb_e_exc, mb_e_inh, mb_e_l, mb_e_k, mb_v_th, mb_v_reset, mb_ref, mb_q_ahp, mb_dg_ahp,
    )
    if sp: s_m20_f32 += f1
    if float(vd_m20) < v_min_all: v_min_all = float(vd_m20)
    if float(vs_m20) < v_min_all: v_min_all = float(vs_m20)
    if float(vd_m20) > v_max_all: v_max_all = float(vd_m20)
    if float(vs_m20) > v_max_all: v_max_all = float(vs_m20)
    sf_arr[6] = float(vd_m20); sf_arr[7] = float(vs_m20); sf_arr[8] = float(ahp_m20); si_arr[3] = ref_m20; sf_arr[5] = float(s_m20_f32)

    s_lal_f32 = np.float32(sf_arr[9]) * q_syn
    vd_lal, vs_lal, ahp_lal, ref_lal, sp = _coba_2c_f32(
        np.float32(sf_arr[10]), np.float32(sf_arr[11]), np.float32(sf_arr[12]), int(si_arr[4]),
        g_lal_base_ns + g_27L_lal_ns * s_mbl[5], g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
        mb_inv_cd, mb_inv_cs, mb_gld, mb_gls, mb_gc, mb_e_exc, mb_e_inh, mb_e_l, mb_e_k, mb_v_th, mb_v_reset, mb_ref, mb_q_ahp, mb_dg_ahp,
    )
    if sp: s_lal_f32 += f1
    if float(vd_lal) < v_min_all: v_min_all = float(vd_lal)
    if float(vs_lal) < v_min_all: v_min_all = float(vs_lal)
    if float(vd_lal) > v_max_all: v_max_all = float(vd_lal)
    if float(vs_lal) > v_max_all: v_max_all = float(vs_lal)
    sf_arr[10] = float(vd_lal); sf_arr[11] = float(vs_lal); sf_arr[12] = float(ahp_lal); si_arr[4] = ref_lal; sf_arr[9] = float(s_lal_f32)

    # CX PFL3 (229 neurons, activity-sparse pre-oriented CSR!)
    if enable_cx_pfl3:
        n_fb = len(vd_fb); n_col = len(vd_col)
        cx_inv_cd = cx_coba_coeffs[CC_INV_CD]; cx_inv_cs = cx_coba_coeffs[CC_INV_CS]
        cx_gld = cx_coba_coeffs[CC_GLD]; cx_gls = cx_coba_coeffs[CC_GLS]; cx_gc = cx_coba_coeffs[CC_GC]
        cx_e_exc = cx_coba_coeffs[CC_E_EXC]; cx_e_inh = cx_coba_coeffs[CC_E_INH]
        cx_e_l = cx_coba_coeffs[CC_E_L]; cx_e_k = cx_coba_coeffs[CC_E_K]
        cx_v_th = cx_coba_coeffs[CC_V_TH]; cx_v_reset = cx_coba_coeffs[CC_V_RESET]
        cx_ref = int(cx_coba_coeffs[CC_REF_STEPS]); cx_q_ahp = cx_coba_coeffs[CC_Q_AHP]; cx_dg_ahp = cx_coba_coeffs[CC_DG_AHP]

        for j in range(n_fb):
            s_fb_prev[j] = s_fb[j]; ge_fb_buf[j] = g_fb_base_ns; gi_fb_buf[j] = f0
        for c in range(n_col):
            s_col_prev[c] = s_col[c]; ge_col_buf[c] = g_col_base_ns + ge_col_rest[c]; gi_col_buf[c] = f0
        for p in range(24):
            s_p3_prev[p] = s_p3[p]; ge_p3_buf[p] = g_p3_base_ns + ge_epg_p3_const[p]; gi_p3_buf[p] = f0

        for m in range(17):
            sm = s17[m]
            if sm > feps6:
                scm = g_m17_fb_ns * sm
                st = m17_fb_pre_p[m]; en = m17_fb_pre_p[m + 1]
                for e in range(st, en):
                    w = m17_fb_pre_w[e]; j = m17_fb_pre_i[e]
                    if w > f0: ge_fb_buf[j] += scm * w
                    else: gi_fb_buf[j] += scm * (-w)

        for j in range(n_fb):
            s_fb[j] *= q_cx_syn
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_fb[j], vs_fb[j], ahp_fb[j], ref_fb[j], ge_fb_buf[j], gi_fb_buf[j],
                cx_inv_cd, cx_inv_cs, cx_gld, cx_gls, cx_gc, cx_e_exc, cx_e_inh, cx_e_l, cx_e_k, cx_v_th, cx_v_reset, cx_ref, cx_q_ahp, cx_dg_ahp,
            )
            vd_fb[j] = vd; vs_fb[j] = vs; ahp_fb[j] = ahp; ref_fb[j] = rf
            if sp: s_fb[j] += f1; fb_sp_tot[j] += 1
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)

            sfp = s_fb_prev[j]
            if sfp > feps6:
                scf = g_fb_col_ns * sfp
                st = fb_col_pre_p[j]; en = fb_col_pre_p[j + 1]
                for e in range(st, en):
                    w = fb_col_pre_w[e]; c = fb_col_pre_i[e]
                    if w > f0: ge_col_buf[c] += scf * w
                    else: gi_col_buf[c] += scf * (-w)

        if g_col_col_ns > f0:
            for i in range(n_col):
                sci = s_col_prev[i]
                if sci > feps6:
                    scc = g_col_col_ns * sci
                    st = col_col_pre_p[i]; en = col_col_pre_p[i + 1]
                    for e in range(st, en):
                        w = col_col_pre_w[e]; c = col_col_pre_i[e]
                        if w > f0: ge_col_buf[c] += scc * w
                        else: gi_col_buf[c] += scc * (-w)

        for c in range(n_col):
            s_col[c] *= q_cx_syn
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_col[c], vs_col[c], ahp_col[c], ref_col[c], ge_col_buf[c], gi_col_buf[c],
                cx_inv_cd, cx_inv_cs, cx_gld, cx_gls, cx_gc, cx_e_exc, cx_e_inh, cx_e_l, cx_e_k, cx_v_th, cx_v_reset, cx_ref, cx_q_ahp, cx_dg_ahp,
            )
            vd_col[c] = vd; vs_col[c] = vs; ahp_col[c] = ahp; ref_col[c] = rf
            if sp: s_col[c] += f1; col_sp_tot[c] += 1
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)

            scc = s_col[c]
            if scc > feps6:
                scp = g_col_p3_ns * scc
                st = col_p3_pre_p[c]; en = col_p3_pre_p[c + 1]
                for e in range(st, en):
                    w = col_p3_pre_w[e]; p = col_p3_pre_i[e]
                    if w > f0: ge_p3_buf[p] += scp * w
                    else: gi_p3_buf[p] += scp * (-w)

        for j in range(n_fb):
            sf_j = s_fb[j]
            if sf_j > feps6:
                scf = g_fb_p3_ns * sf_j
                st = fb_p3_pre_p[j]; en = fb_p3_pre_p[j + 1]
                for e in range(st, en):
                    w = fb_p3_pre_w[e]; p = fb_p3_pre_i[e]
                    if w > f0: ge_p3_buf[p] += scf * w
                    else: gi_p3_buf[p] += scf * (-w)

        if g_p3_p3_ns > f0:
            for i in range(24):
                spi = s_p3_prev[i]
                if spi > feps6:
                    sci = g_p3_p3_ns * spi
                    st = p3_p3_pre_p[i]; en = p3_p3_pre_p[i + 1]
                    for e in range(st, en):
                        ge_p3_buf[p3_p3_pre_i[e]] += sci * p3_p3_pre_w[e]

        for k in range(6): g_dn6_cx[k] = f0
        for l_idx in range(18): g_lal18_cx[l_idx] = f0

        for p in range(24):
            s_p3[p] *= q_cx_syn
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_p3[p], vs_p3[p], ahp_p3[p], ref_p3[p], ge_p3_buf[p], gi_p3_buf[p],
                cx_inv_cd, cx_inv_cs, cx_gld, cx_gls, cx_gc, cx_e_exc, cx_e_inh, cx_e_l, cx_e_k, cx_v_th, cx_v_reset, cx_ref, cx_q_ahp, cx_dg_ahp,
            )
            vd_p3[p] = vd; vs_p3[p] = vs; ahp_p3[p] = ahp; ref_p3[p] = rf
            if sp: s_p3[p] += f1; p3_sp_tot[p] += 1
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)

            sp_p = s_p3[p]
            if sp_p > feps6:
                sdn = g_p3_dn_ns * sp_p; slal = g_p3_lal_ns * sp_p
                st = p3_dn6_pre_p[p]; en = p3_dn6_pre_p[p + 1]
                for e in range(st, en):
                    g_dn6_cx[p3_dn6_pre_i[e]] += sdn * p3_dn6_pre_w[e]
                st = p3_lal18_pre_p[p]; en = p3_lal18_pre_p[p + 1]
                for e in range(st, en):
                    g_lal18_cx[p3_lal18_pre_i[e]] += slal * p3_lal18_pre_w[e]
    else:
        for k in range(6): g_dn6_cx[k] = f0
        for j in range(18): g_lal18_cx[j] = f0

    # 18 LAL/PS INs
    if enable_lal:
        n_in = len(vd_in)
        lc_q_dn_in = lal_coeffs[LC_Q_DN_IN]; lc_q_in_dn = lal_coeffs[LC_Q_IN_DN]; lc_q_dn_dir = lal_coeffs[LC_Q_DN_DIR]
        lc_g_dn_in = lal_coeffs[LC_G_DN_IN]; lc_g_mb_in = lal_coeffs[LC_G_MB_IN]; lc_g_rl_in = lal_coeffs[LC_G_RL_IN]
        lc_g_in_in = lal_coeffs[LC_G_IN_IN]; lc_g_in_dn = lal_coeffs[LC_G_IN_DN]; lc_g_dn_dir = lal_coeffs[LC_G_DN_DIR]
        in_inv_cd = in_coba_coeffs[CC_INV_CD]; in_inv_cs = in_coba_coeffs[CC_INV_CS]
        in_gld = in_coba_coeffs[CC_GLD]; in_gls = in_coba_coeffs[CC_GLS]; in_gc = in_coba_coeffs[CC_GC]
        in_e_exc = in_coba_coeffs[CC_E_EXC]; in_e_inh = in_coba_coeffs[CC_E_INH]
        in_e_l = in_coba_coeffs[CC_E_L]; in_e_k = in_coba_coeffs[CC_E_K]
        in_v_th = in_coba_coeffs[CC_V_TH]; in_v_reset = in_coba_coeffs[CC_V_RESET]
        in_ref = int(in_coba_coeffs[CC_REF_STEPS]); in_q_ahp = in_coba_coeffs[CC_Q_AHP]; in_dg_ahp = in_coba_coeffs[CC_DG_AHP]

        for k in range(4):
            sp_k = np.float32(dn_prev_sp[k])
            s_dn_in[k] = lc_q_dn_in * s_dn_in[k] + sp_k
            s_dn_dir[k] = lc_q_dn_dir * s_dn_dir[k] + sp_k
        for i in range(n_in): s_in_prev[i] = s_in[i]
        for j in range(n_in):
            ge = g_lal18_cx[j]; gi = f0
            st = lal_dn_in_p[j]; en = lal_dn_in_p[j + 1]
            for e in range(st, en):
                sk = s_dn_in[lal_dn_in_i[e]]
                if sk > feps6: ge += lc_g_dn_in * lal_dn_in_w[e] * sk
            st = lal_mb_in_p[j]; en = lal_mb_in_p[j + 1]
            for e in range(st, en):
                sm = s17[lal_mb_in_i[e]]
                if sm > feps6:
                    w = lal_mb_in_w[e]
                    if w > f0: ge += lc_g_mb_in * w * sm
                    else: gi += lc_g_mb_in * (-w) * sm
            if s_m20_f32 > feps6:
                w0 = lal_rl_in[0, j]
                if w0 > f0: ge += lc_g_rl_in * w0 * s_m20_f32
                elif w0 < f0: gi += lc_g_rl_in * (-w0) * s_m20_f32
            if s_lal_f32 > feps6:
                w1 = lal_rl_in[1, j]
                if w1 > f0: ge += lc_g_rl_in * w1 * s_lal_f32
                elif w1 < f0: gi += lc_g_rl_in * (-w1) * s_lal_f32
            st = lal_in_in_p[j]; en = lal_in_in_p[j + 1]
            for e in range(st, en):
                si = s_in_prev[lal_in_in_i[e]]
                if si > feps6: gi += lc_g_in_in * lal_in_in_w[e] * si
            s_in[j] *= lc_q_in_dn
            vd, vs, ahp, rf, sp = _coba_2c_f32(
                vd_in[j], vs_in[j], ahp_in[j], ref_in[j], ge, gi,
                in_inv_cd, in_inv_cs, in_gld, in_gls, in_gc, in_e_exc, in_e_inh, in_e_l, in_e_k, in_v_th, in_v_reset, in_ref, in_q_ahp, in_dg_ahp,
            )
            vd_in[j] = vd; vs_in[j] = vs; ahp_in[j] = ahp; ref_in[j] = rf
            if sp: s_in[j] += f1; in_sp_tot[j] += 1
            if float(vd) < v_min_all: v_min_all = float(vd)
            if float(vs) < v_min_all: v_min_all = float(vs)
            if float(vd) > v_max_all: v_max_all = float(vd)
            if float(vs) > v_max_all: v_max_all = float(vs)

        for k in range(4):
            ge_dir = f0
            for i in range(4):
                w = lal_dn_dn[i, k]
                if w > f0: ge_dir += lc_g_dn_dir * w * s_dn_dir[i]
            gi_lal = f0
            st = lal_in_dn_p[k]; en = lal_in_dn_p[k + 1]
            for e in range(st, en):
                gi_lal += lc_g_in_dn * lal_in_dn_w[e] * s_in[lal_in_dn_i[e]]
            g_dn_exc_dir[k] = ge_dir; g_dn_inh_lal[k] = gi_lal
    else:
        for k in range(4): g_dn_exc_dir[k] = f0; g_dn_inh_lal[k] = f0

    # 4 COBA-2C DNs with LUT Shaker I_A
    dn_inv_cd = dn_coba_coeffs[CC_INV_CD]; dn_inv_cs = dn_coba_coeffs[CC_INV_CS]
    dn_gld = dn_coba_coeffs[CC_GLD]; dn_gls = dn_coba_coeffs[CC_GLS]; dn_gc = dn_coba_coeffs[CC_GC]
    dn_e_exc = dn_coba_coeffs[CC_E_EXC]; dn_e_inh = dn_coba_coeffs[CC_E_INH]
    dn_e_l = dn_coba_coeffs[CC_E_L]; dn_e_k = dn_coba_coeffs[CC_E_K]
    dn_v_th = dn_coba_coeffs[CC_V_TH]; dn_v_reset = dn_coba_coeffs[CC_V_RESET]
    dn_ref = int(dn_coba_coeffs[CC_REF_STEPS]); dn_q_ahp = dn_coba_coeffs[CC_Q_AHP]; dn_dg_ahp = dn_coba_coeffs[CC_DG_AHP]

    for k in range(4):
        s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) * inv_sub
        s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) * inv_sub
        bidx = k * 4
        s_vdn_pool = np.float32(0.25) * (s_vdn_each[bidx] + s_vdn_each[bidx + 1] + s_vdn_each[bidx + 2] + s_vdn_each[bidx + 3])
        g_vis = g_vis_dn_ns * s_vdn_pool + g_lc10_dn[k]
        if k == 0:
            ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0] + g_dn6_cx[0]
            gi_d = g_m20_dn0_ns * s_m20_f32 + s_bgi[0] + g_dn_inh_lal[0]
        elif k == 1:
            ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1] + g_dn6_cx[1]
            gi_d = s_bgi[1] + g_dn_inh_lal[1]
        elif k == 2:
            ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2] + g_dn6_cx[2]
            gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
        else:
            ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal_f32 + g_dn_exc_dir[3] + g_dn6_cx[3]
            gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3] + g_dn_inh_lal[3]

        ge_dp = ge_d if ge_d > f0 else f0
        gi_dp = gi_d if gi_d > f0 else f0
        vs_cur = vs_dn[k]; vd_cur = vd_dn[k]
        m_inf = _lut_interp_f32(vs_cur, lut_shaker_m); h_inf = _lut_interp_f32(vs_cur, lut_shaker_h)
        m_dn_n = m_inf + (m_a_dn[k] - m_inf) * qm_a_1ms; h_dn_n = h_inf + (h_a_dn[k] - h_inf) * qh_a_1ms
        m_a_dn[k] = m_dn_n; h_a_dn[k] = h_dn_n
        ga_dn = g_bar_a_dn_ns * (m_dn_n * m_dn_n * m_dn_n) * h_dn_n
        g_ahp_n = dn_q_ahp * ahp_dn[k]
        if ref_dn[k] > 0:
            vs_n = dn_v_reset; rf_n = ref_dn[k] - 1; sp = 0
            gd = dn_gld + ge_dp + gi_dp + dn_gc
            id_tot = dn_gld * dn_e_l + ge_dp * dn_e_exc + gi_dp * dn_e_inh + dn_gc * dn_v_reset
            vd_inf = id_tot / gd
            vd_n = vd_inf + (vd_cur - vd_inf) * np.exp(-dn_inv_cd * gd)
        else:
            gd = dn_gld + ge_dp + gi_dp + dn_gc
            id_tot = dn_gld * dn_e_l + ge_dp * dn_e_exc + gi_dp * dn_e_inh
            gs = dn_gls + g_ahp_n + ga_dn + dn_gc
            is_tot = dn_gls * dn_e_l + (g_ahp_n + ga_dn) * dn_e_k
            a11 = f1 + dn_inv_cd * gd; a12 = -dn_inv_cd * dn_gc
            a21 = -dn_inv_cs * dn_gc; a22 = f1 + dn_inv_cs * gs
            rhs_d = vd_cur + dn_inv_cd * id_tot; rhs_s = vs_cur + dn_inv_cs * is_tot
            det = a11 * a22 - a12 * a21
            vd_n = (a22 * rhs_d - a12 * rhs_s) / det
            vs_n = (-a21 * rhs_d + a11 * rhs_s) / det
            if vs_n >= dn_v_th:
                vs_n = dn_v_reset; rf_n = dn_ref; g_ahp_n += dn_dg_ahp; sp = 1
            else:
                rf_n = 0; sp = 0
        vd_dn[k] = vd_n; vs_dn[k] = vs_n; ahp_dn[k] = g_ahp_n; ref_dn[k] = rf_n
        dn_prev_sp[k] = sp
        if float(vd_n) < v_min_all: v_min_all = float(vd_n)
        if float(vs_n) < v_min_all: v_min_all = float(vs_n)
        if float(vd_n) > v_max_all: v_max_all = float(vd_n)
        if float(vs_n) > v_max_all: v_max_all = float(vs_n)
        if sp:
            dn_fired_f[k] = 1; dn_sp_tot[k] += 1
        dn_out_row[k] = f1 if sp else f0

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all


@njit(cache=True, fastmath=True)
def _fast_vnc_5ms_f32(vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_drive_5x4, vnc_ext_snap, vnc_coeffs, vnc_spikes, sf_arr, si_arr):
    f0 = np.float32(0.0); f1 = np.float32(1.0)
    v_e_exc = vnc_coeffs[VCF_E_EXC]; v_e_inh = vnc_coeffs[VCF_E_INH]
    v_e_l = vnc_coeffs[VCF_E_L]; v_reset_vnc = vnc_coeffs[VCF_V_RESET]
    neck_delay = int(vnc_coeffs[VCF_NECK_DELAY]); nmj_delay = int(vnc_coeffs[VCF_NMJ_DELAY])
    neck_len = vnc_neck.shape[1]; nmj_len = vnc_nmj_f.shape[1]
    v_inv_c_in = vnc_coeffs[VCF_INV_C_IN]; v_gl_in = vnc_coeffs[VCF_GL_IN]
    v_q_dn = vnc_coeffs[VCF_Q_DN]; v_vth_ie = vnc_coeffs[VCF_VTH_IE]; v_vth_ii = vnc_coeffs[VCF_VTH_II]
    v_in_ref = int(vnc_coeffs[VCF_IN_REF]); v_g_dn_ie = vnc_coeffs[VCF_G_DN_IE]; v_g_dn_ii = vnc_coeffs[VCF_G_DN_II]
    v_q_pe = vnc_coeffs[VCF_Q_PE]; v_q_pi = vnc_coeffs[VCF_Q_PI]
    v_inv_c_s = vnc_coeffs[VCF_INV_C_S]; v_gl_s = vnc_coeffs[VCF_GL_S]; v_vth_s = vnc_coeffs[VCF_VTH_S]
    v_ref_s = int(vnc_coeffs[VCF_REF_S]); v_g_ie_s = vnc_coeffs[VCF_G_IE_S]
    v_inv_c_f = vnc_coeffs[VCF_INV_C_F]; v_gl_f = vnc_coeffs[VCF_GL_F]; v_vth_f = vnc_coeffs[VCF_VTH_F]
    v_ref_f = int(vnc_coeffs[VCF_REF_F]); v_g_ie_f = vnc_coeffs[VCF_G_IE_F]
    v_inv_c_e = vnc_coeffs[VCF_INV_C_E]; v_gl_e = vnc_coeffs[VCF_GL_E]; v_vth_e = vnc_coeffs[VCF_VTH_E]
    v_ref_e = int(vnc_coeffs[VCF_REF_E]); v_g_ext_tonic = vnc_coeffs[VCF_G_EXT_TONIC]
    v_g_ii_ext = vnc_coeffs[VCF_G_II_EXT]; v_g_fp_ext = vnc_coeffs[VCF_G_FP_EXT]
    v_g_fv_ext = vnc_coeffs[VCF_G_FV_EXT]; v_g_fp_ii = vnc_coeffs[VCF_G_FP_II]
    v_a_feco = vnc_coeffs[VCF_A_FECO]; v_ext_on = vnc_coeffs[VCF_EXT_ENABLED] > np.float32(0.5)
    v_feco_on = vnc_coeffs[VCF_FECO_ENABLED] > np.float32(0.5)
    v_u0_s = vnc_coeffs[VCF_U0_S]; v_q_fac_s = vnc_coeffs[VCF_Q_FAC_S]; v_q_rec_s = vnc_coeffs[VCF_Q_REC_S]
    v_u0_f = vnc_coeffs[VCF_U0_F]; v_q_fac_f = vnc_coeffs[VCF_Q_FAC_F]; v_q_rec_f = vnc_coeffs[VCF_Q_REC_F]
    v_u0_e = vnc_coeffs[VCF_U0_E]; v_q_fac_e = vnc_coeffs[VCF_Q_FAC_E]; v_q_rec_e = vnc_coeffs[VCF_Q_REC_E]
    v_q_ca_s = vnc_coeffs[VCF_Q_CA_S]; v_a_f_s = vnc_coeffs[VCF_A_F_S]; v_k_f_s = vnc_coeffs[VCF_K_F_S]
    v_q_ca_f = vnc_coeffs[VCF_Q_CA_F]; v_a_f_f = vnc_coeffs[VCF_A_F_F]; v_k_f_f = vnc_coeffs[VCF_K_F_F]
    v_q_ca_e = vnc_coeffs[VCF_Q_CA_E]; v_a_f_e = vnc_coeffs[VCF_A_F_E]; v_k_f_e = vnc_coeffs[VCF_K_F_E]

    step_ms_vnc = int(si_arr[SI_STEP_MS])
    v_min_all = sf_arr[SF_V_MIN_ALL]; v_max_all = sf_arr[SF_V_MAX_ALL]

    for s_i in range(5):
        n_slot = step_ms_vnc % neck_len; n_src = (step_ms_vnc - neck_delay) % neck_len
        nmj_slot = step_ms_vnc % nmj_len; nmj_src = (step_ms_vnc - nmj_delay) % nmj_len
        for k in range(4):
            vnc_neck[k, n_slot] = vnc_drive_5x4[s_i, k]
            dn_arr = vnc_neck[k, n_src] if step_ms_vnc >= neck_delay else f0
            s_dn = v_q_dn * vnc_st[k, CV_S_DN] + dn_arr
            vnc_st[k, CV_S_DN] = s_dn
            fpos = vnc_st[k, CV_FECO_POS] if v_feco_on else f0
            fvel = vnc_st[k, CV_FECO_VEL] if v_feco_on else f0

            ext_snap_k = vnc_ext_snap[k]
            gi_ie_snap = np.float32(0.5) * ext_snap_k if ext_snap_k > f0 else f0
            gi_ii_snap = ext_snap_k if ext_snap_k > f0 else f0

            s_ie = v_q_pe * vnc_st[k, CV_S_IE]
            v_ie, r_ie, sp_ie = _coba_lif_f32(
                vnc_st[k, CV_V_IE], int(vnc_st[k, CV_REF_IE]), v_inv_c_in, v_gl_in,
                v_g_dn_ie * s_dn, gi_ie_snap, v_e_exc, v_e_inh, v_e_l, v_vth_ie, v_reset_vnc, v_in_ref,
            )
            if sp_ie: s_ie += f1
            vnc_st[k, CV_V_IE] = v_ie; vnc_st[k, CV_REF_IE] = np.float32(r_ie); vnc_st[k, CV_S_IE] = s_ie

            s_ii = v_q_pi * vnc_st[k, CV_S_II]
            v_ii, r_ii, sp_ii = _coba_lif_f32(
                vnc_st[k, CV_V_II], int(vnc_st[k, CV_REF_II]), v_inv_c_in, v_gl_in,
                v_g_dn_ii * s_dn, v_g_fp_ii * fpos + gi_ii_snap, v_e_exc, v_e_inh, v_e_l, v_vth_ii, v_reset_vnc, v_in_ref,
            )
            if sp_ii: s_ii += f1
            vnc_st[k, CV_V_II] = v_ii; vnc_st[k, CV_REF_II] = np.float32(r_ii); vnc_st[k, CV_S_II] = s_ii

            v_ms, r_ms, sp_ms = _coba_lif_f32(
                vnc_st[k, CV_V_MS], int(vnc_st[k, CV_REF_MS]), v_inv_c_s, v_gl_s,
                v_g_ie_s * s_ie, f0, v_e_exc, v_e_inh, v_e_l, v_vth_s, v_reset_vnc, v_ref_s,
            )
            vnc_st[k, CV_V_MS] = v_ms; vnc_st[k, CV_REF_MS] = np.float32(r_ms)

            v_mf, r_mf, sp_mf = _coba_lif_f32(
                vnc_st[k, CV_V_MF], int(vnc_st[k, CV_REF_MF]), v_inv_c_f, v_gl_f,
                v_g_ie_f * s_ie, f0, v_e_exc, v_e_inh, v_e_l, v_vth_f, v_reset_vnc, v_ref_f,
            )
            vnc_st[k, CV_V_MF] = v_mf; vnc_st[k, CV_REF_MF] = np.float32(r_mf)

            sp_me = 0; v_me = vnc_st[k, CV_V_ME]
            if v_ext_on:
                ge_e = v_g_ext_tonic + v_g_fp_ext * fpos + v_g_fv_ext * fvel + gi_ii_snap
                gi_e = v_g_ii_ext * s_ii
                v_me, r_me, sp_me = _coba_lif_f32(
                    v_me, int(vnc_st[k, CV_REF_ME]), v_inv_c_e, v_gl_e,
                    ge_e, gi_e, v_e_exc, v_e_inh, v_e_l, v_vth_e, v_reset_vnc, v_ref_e,
                )
                vnc_st[k, CV_V_ME] = v_me; vnc_st[k, CV_REF_ME] = np.float32(r_me)

            for vv in (v_ie, v_ii, v_ms, v_mf, v_me):
                if float(vv) < v_min_all: v_min_all = float(vv)
                if float(vv) > v_max_all: v_max_all = float(vv)

            vnc_spikes[k, 0] += sp_ie; vnc_spikes[k, 1] += sp_ii
            vnc_spikes[k, 2] += sp_ms; vnc_spikes[k, 3] += sp_mf; vnc_spikes[k, 4] += sp_me

            vnc_nmj_s[k, nmj_slot] = sp_ms; vnc_nmj_f[k, nmj_slot] = sp_mf; vnc_nmj_e[k, nmj_slot] = sp_me
            if step_ms_vnc >= nmj_delay:
                arr_s = vnc_nmj_s[k, nmj_src]; arr_f = vnc_nmj_f[k, nmj_src]; arr_e = vnc_nmj_e[k, nmj_src]
            else:
                arr_s = 0; arr_f = 0; arr_e = 0

            u_s = v_u0_s + (vnc_st[k, CV_U_S] - v_u0_s) * v_q_fac_s
            x_s = f1 - (f1 - vnc_st[k, CV_X_S]) * v_q_rec_s
            rel_s = f0
            if arr_s:
                u_s = u_s + v_u0_s * (f1 - u_s); rel_s = (u_s * x_s) / v_u0_s; x_s *= (f1 - u_s)
            vnc_st[k, CV_U_S] = u_s; vnc_st[k, CV_X_S] = x_s

            u_f = v_u0_f + (vnc_st[k, CV_U_F] - v_u0_f) * v_q_fac_f
            x_f = f1 - (f1 - vnc_st[k, CV_X_F]) * v_q_rec_f
            rel_f = f0
            if arr_f:
                u_f = u_f + v_u0_f * (f1 - u_f); rel_f = (u_f * x_f) / v_u0_f; x_f *= (f1 - u_f)
            vnc_st[k, CV_U_F] = u_f; vnc_st[k, CV_X_F] = x_f

            u_e = v_u0_e + (vnc_st[k, CV_U_E] - v_u0_e) * v_q_fac_e
            x_e = f1 - (f1 - vnc_st[k, CV_X_E]) * v_q_rec_e
            rel_e = f0
            if arr_e:
                u_e = u_e + v_u0_e * (f1 - u_e); rel_e = (u_e * x_e) / v_u0_e; x_e *= (f1 - u_e)
            vnc_st[k, CV_U_E] = u_e; vnc_st[k, CV_X_E] = x_e

            ca_s = v_q_ca_s * vnc_st[k, CV_CA_S] + rel_s
            f_s = vnc_st[k, CV_F_S] + v_a_f_s * (v_k_f_s * ca_s - vnc_st[k, CV_F_S])
            vnc_st[k, CV_CA_S] = ca_s; vnc_st[k, CV_F_S] = f_s

            ca_f = v_q_ca_f * vnc_st[k, CV_CA_F] + rel_f
            f_f = vnc_st[k, CV_F_F] + v_a_f_f * (v_k_f_f * ca_f - vnc_st[k, CV_F_F])
            vnc_st[k, CV_CA_F] = ca_f; vnc_st[k, CV_F_F] = f_f

            ca_e = v_q_ca_e * vnc_st[k, CV_CA_E] + rel_e
            f_e = vnc_st[k, CV_F_E] + v_a_f_e * (v_k_f_e * ca_e - vnc_st[k, CV_F_E])
            vnc_st[k, CV_CA_E] = ca_e; vnc_st[k, CV_F_E] = f_e

            x_prev = vnc_st[k, CV_X_JOINT]
            x_joint = (f_s + f_f) - f_e
            vnc_st[k, CV_X_JOINT] = x_joint
            pos_raw = x_joint if x_joint > f0 else f0
            vel_raw = (x_joint - x_prev) * np.float32(1000.0) if x_joint > f0 else f0
            vel_pos = vel_raw if vel_raw > f0 else f0
            vnc_st[k, CV_FECO_POS] += v_a_feco * (pos_raw - vnc_st[k, CV_FECO_POS])
            vnc_st[k, CV_FECO_VEL] += v_a_feco * (vel_pos - vnc_st[k, CV_FECO_VEL])
        step_ms_vnc += 1

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all
    si_arr[SI_STEP_MS] = step_ms_vnc


@njit(inline="always", fastmath=True)
def _judge_shaping_f(delta, shaping_windows_5):
    ad = delta if delta >= 0.0 else -delta
    for i in range(5):
        if ad <= shaping_windows_5[i]:
            return i
    if ad <= shaping_windows_5[4] + 37.0:
        return 5
    return -1


@njit(cache=True, fastmath=True)
def _fast_plasticity_5ms(
    f, n_frames, switch_val, x_on, x_off, min_rel,
    mptr_l, edge_u_l, mptr_r, edge_u_r, mptr_a, edge_u_a,
    targets_flat, targets_starts,
    ln_starts_flat, ln_ends_flat, ln_starts_idx,
    shaping_windows_5, shaping_utility_6, ln_tail_windows_5,
    is_global_da, rate, n_aud, audio_scale, kcabp_scale,
    gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
    q_rate, alpha_p, cost, omission_drive, miss_drive,
    c_wait, k_inh, q_wait, n_dan_pool, g_us_exc_ns,
    nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
    ec50_d1, n1, q_des, d1_des_frac,
    ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
    k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    w_max, w_mid, tau_cons_l, tau_cons_r, tau_cons_ab,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab, dpm_5ht, rcam_g, rcam_a,
    et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
    et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
    et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
    aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
    aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
    aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
    c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1,
    g_us_pam, g_us_ppl1, sp_pam_f, sp_ppl1_f,
    nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
    r_dn_hz, r_vis_dn_ema, p_dn, gsp, gsn, gd1p, gd1n, d2_boost,
    pressed, last_up, downs, ups, n_down, n_up,
    j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
    sf_arr, si_arr,
):
    f0 = np.float32(0.0); f1 = np.float32(1.0); feps6 = np.float32(1e-6)
    dt_f32 = np.float32(0.005)
    t = (f + 1) * 5
    kc_vis_active = sf_arr[SF_KC_VIS_ACTIVE]
    any_dn_cd = si_arr[SI_ANY_DN_CD]

    max_ev = downs.shape[1]
    for k in range(4):
        xj = switch_val[k]
        new_down_k[k] = 0; new_up_k[k] = 0
        if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n_frames * 5):
            if n_down[k] < max_ev:
                pressed[k] = 1; downs[k, n_down[k]] = t; n_down[k] += 1; new_down_k[k] = 1
        elif pressed[k] == 1 and xj <= x_off:
            pressed[k] = 0
            if n_up[k] < max_ev:
                ups[k, n_up[k]] = t; n_up[k] += 1
            last_up[k] = t; new_up_k[k] = 1
        if is_global_da:
            a_k = f1 if dn_fired_f[k] == 1 else f0
            if kc_vis_active > 0.0: p_dn[k] += alpha_p * (a_k - p_dn[k])
            r_dn_hz[k] = q_rate * r_dn_hz[k] + (f1 - q_rate) * (a_k / dt_f32)

    if rate <= f0:
        return

    c_wait_1mq = c_wait * (f1 - q_wait)
    for m in range(7):
        kd = _LEFT_MBON_TO_DN_I32[m]
        st = mptr_l[m]; en = mptr_l[m + 1]
        if dn_fired_f[kd] == 1:
            for e in range(st, en): et_l[e] = rcam_g[edge_u_l[e]]
            for ua in range(n_aud): aet_l[m, ua] = aef_l[m, ua]
        elif not is_global_da:
            for e in range(st, en):
                eff = rcam_g[edge_u_l[e]] - k_inh * et_l[e]
                if eff > f0: ew_l[e] += c_wait_1mq * eff
            for ua in range(n_aud):
                effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                if effa > f0: aew_l[m, ua] += c_wait_1mq * effa
        if is_global_da:
            rt = gda_k_vis_target * r_vis_dn_ema[kd]
            hs = h_l[m] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt_f32
            h_l[m] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    for r in range(4):
        st = mptr_r[r]; en = mptr_r[r + 1]
        if dn_fired_f[r] == 1:
            for e in range(st, en): et_r[e] = rcam_g[edge_u_r[e]]
            for ua in range(n_aud): aet_r[r, ua] = aef_r[r, ua]
        elif not is_global_da:
            for e in range(st, en):
                eff = rcam_g[edge_u_r[e]] - k_inh * et_r[e]
                if eff > f0: ew_r[e] += c_wait_1mq * eff
            for ua in range(n_aud):
                effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                if effa > f0: aew_r[r, ua] += c_wait_1mq * effa
        if is_global_da:
            rt = gda_k_vis_target * r_vis_dn_ema[r]
            hs = h_r[r] + gda_eta_h_syn * (rt - r_dn_hz[r]) * dt_f32
            h_r[r] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    if kcabp_scale > f0:
        for a in range(6):
            kd = _AB_MBON_TO_DN_I32[a]
            st = mptr_a[a]; en = mptr_a[a + 1]
            if dn_fired_f[kd] == 1:
                for e in range(st, en): et_a[e] = rcam_a[edge_u_a[e]]
                for ua in range(n_aud): aet_a[a, ua] = aef_a[a, ua]
            elif not is_global_da:
                for e in range(st, en):
                    eff = rcam_a[edge_u_a[e]] - k_inh * et_a[e]
                    if eff > f0: ew_a[e] += c_wait_1mq * eff
                for ua in range(n_aud):
                    effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                    if effa > f0: aew_a[a, ua] += c_wait_1mq * effa
            if is_global_da:
                rt = gda_k_vis_target * r_vis_dn_ema[kd]
                hs = h_ab[a] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt_f32
                h_ab[a] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    has_lns = len(ln_starts_flat) > 0
    for k in range(4):
        emitted_k[k] = f0
        st_idx = targets_starts[k]; en_idx = targets_starts[k + 1]
        ev = new_down_k[k] == 1
        if st_idx + j_ptr[k] < en_idx:
            target = targets_flat[st_idx + j_ptr[k]]
            if float(t - target) > shaping_windows_5[4]:
                outc = 5
            elif ev:
                outc = _judge_shaping_f(float(t - target), shaping_windows_5)
            else:
                outc = -1
            if outc >= 0:
                emitted_k[k] = np.float32(shaping_utility_6[outc])
                if has_lns:
                    ln_s = ln_starts_idx[k]; ln_e = ln_starts_idx[k + 1]
                    while ln_s + ln_ptr[k] < ln_e and ln_starts_flat[ln_s + ln_ptr[k]] < target:
                        ln_ptr[k] += 1
                    if ln_s + ln_ptr[k] < ln_e and ln_starts_flat[ln_s + ln_ptr[k]] == target:
                        if outc < 5: active_ln_end[k] = ln_ends_flat[ln_s + ln_ptr[k]]
                        ln_ptr[k] += 1
                j_ptr[k] += 1

    if is_global_da:
        any_pos = f0; any_neg = f0; any_om = f0
        for k in range(4):
            ps = emitted_k[k]; ev = new_down_k[k] == 1
            if ps > f0: any_pos += ps
            elif ps < f0: any_neg += (-ps) * miss_drive
            elif ev: any_om += omission_drive
        if any_pos > f0:
            net_p = any_pos - cost
            if net_p > f0: g_us_pam[0] += g_us_exc_ns * net_p
        neg_s = any_neg + any_om
        if neg_s > f0: g_us_ppl1[0] += g_us_exc_ns * neg_s
    else:
        for k in range(4):
            ev = new_down_k[k] == 1; ps = emitted_k[k]
            if ps != f0:
                scp = ps if ps > f0 else ps * miss_drive
                ns = scp - (cost if ev else f0)
                if ns > f0: g_us_pam[k] += g_us_exc_ns * ns
                elif ns < f0: g_us_ppl1[k] += g_us_exc_ns * (-ns)
            elif ev and active_ln_end[k] < 0:
                g_us_ppl1[k] += g_us_exc_ns * omission_drive

            if active_ln_end[k] > 0:
                end_t = active_ln_end[k]; tail_tol = ln_tail_windows_5[4]
                if t < end_t - 25:
                    if new_up_k[k] == 1:
                        g_us_ppl1[k] += g_us_exc_ns * np.float32(0.35); active_ln_end[k] = -1
                    elif pressed[k] == 1:
                        g_us_pam[k] += g_us_exc_ns * np.float32(0.025)
                else:
                    if new_up_k[k] == 1:
                        outc_t = _judge_shaping_f(float(t - end_t), ln_tail_windows_5)
                        if 0 <= outc_t < 5:
                            ut_t = np.float32(shaping_utility_6[outc_t])
                            if ut_t > f0: g_us_pam[k] += g_us_exc_ns * ut_t
                        else:
                            g_us_ppl1[k] += g_us_exc_ns * np.float32(0.35)
                        active_ln_end[k] = -1
                    elif float(t - end_t) > tail_tol:
                        g_us_ppl1[k] += g_us_exc_ns * np.float32(0.03)
                        if float(t - end_t) > tail_tol + 80.0: active_ln_end[k] = -1

    r_rest_hz = np.float32(2.0)
    inv_n_dan_dt = f1 / (np.float32(n_dan_pool) * dt_f32)
    one_m_q_nos = f1 - q_nos; one_m_q_cgmp = f1 - q_cgmp; one_m_q_des = f1 - q_des
    n_active_pools = 1 if is_global_da else 4
    for k in range(n_active_pools):
        rp_k = np.float32(sp_pam_f[k]) * inv_n_dan_dt
        rn_k = np.float32(sp_ppl1_f[k]) * inv_n_dan_dt
        nos_pam[k] = q_nos * nos_pam[k] + one_m_q_nos * rp_k
        nos_ppl1[k] = q_nos * nos_ppl1[k] + one_m_q_nos * rn_k
        ep = nos_pam[k] - r_rest_hz; ep = ep if ep > f0 else f0
        en_ = nos_ppl1[k] - r_rest_hz; en_ = en_ if en_ > f0 else f0
        cgmp_pam[k] = q_cgmp * cgmp_pam[k] + one_m_q_cgmp * (ep / (k_no_half_hz + ep))
        cgmp_ppl1[k] = q_cgmp * cgmp_ppl1[k] + one_m_q_cgmp * (en_ / (k_no_half_hz + en_))
    if is_global_da:
        for k in range(1, 4): cgmp_pam[k] = cgmp_pam[0]; cgmp_ppl1[k] = cgmp_ppl1[0]
    sf_arr[SF_CGMP_ACC] += 0.125 * float(
        cgmp_pam[0] + cgmp_pam[1] + cgmp_pam[2] + cgmp_pam[3]
        + cgmp_ppl1[0] + cgmp_ppl1[1] + cgmp_ppl1[2] + cgmp_ppl1[3]
    )

    ec50_d1_n1 = np.float32(float(ec50_d1) ** float(n1))
    for k in range(4):
        cp = c_pam[k]; cn = c_ppl1[k]
        gp1 = (np.float32(float(cp) ** float(n1)) / (np.float32(float(cp) ** float(n1)) + ec50_d1_n1)) if cp > f0 else f0
        gn1 = (np.float32(float(cn) ** float(n1)) / (np.float32(float(cn) ** float(n1)) + ec50_d1_n1)) if cn > f0 else f0
        gd1p[k] = gp1; gd1n[k] = gn1
        ph_p = gp1 - d1_des_frac * d1_des_pam[k]; ph_n = gn1 - d1_des_frac * d1_des_ppl1[k]
        gsp[k] = ph_p if ph_p > f0 else f0; gsn[k] = ph_n if ph_n > f0 else f0
        d1_des_pam[k] = q_des * d1_des_pam[k] + one_m_q_des * gp1
        d1_des_ppl1[k] = q_des * d1_des_ppl1[k] + one_m_q_des * gn1
        gp2 = cp / (cp + ec50_d2) if cp > f0 else f0
        gn2 = cn / (cn + ec50_d2) if cn > f0 else f0
        q2p = q_gq_up if gp2 > gq_pam[k] else q_gq_dn
        q2n = q_gq_up if gn2 > gq_ppl1[k] else q_gq_dn
        gq_pam[k] = q2p * gq_pam[k] + (f1 - q2p) * gp2
        gq_ppl1[k] = q2n * gq_ppl1[k] + (f1 - q2n) * gn2
        exc2 = np.float32(0.5) * ((gq_pam[k] - gq_basal) + (gq_ppl1[k] - gq_basal))
        d2_boost[k] = f1 + dop1r2_homeo_gain * (exc2 if exc2 > f0 else f0)

    ht_l = dpm_5ht[0]; ht_r = dpm_5ht[1]; ht_m = np.float32(0.5) * (ht_l + ht_r)
    g_5ht_l = dpm_cons_leak + (f1 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > f0 else f0)
    g_5ht_r = dpm_cons_leak + (f1 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > f0 else f0)
    g_5ht_m = dpm_cons_leak + (f1 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > f0 else f0)
    anc_g = ltm_anchor_rate * dt_f32; anc_ab = ltm_anchor_rate_ab * dt_f32
    inv_dnc = f1 / (k_dunce if k_dunce > feps6 else feps6)
    no_dt_g = nos_scale * k_no_opp * dt_f32; no_dt_ab = nos_scale * no_ab_scale * k_no_opp * dt_f32
    one_m_q_camp = f1 - q_camp; inv_w_max = f1 / w_max

    for m in range(7):
        kd = _LEFT_MBON_TO_DN_I32[m]
        gp = gsp[kd]; gn = gsn[kd]
        b_p_dnc = (k_basal_ac * gd1p[kd]) * inv_dnc; b_n_dnc = (k_basal_ac * gd1n[kd]) * inv_dnc
        basal_sub = (b_p_dnc <= theta_pka) and (b_n_dnc <= theta_pka)
        kr_gp = k_rut * gp * inv_dnc; kr_gn = k_rut * gn * inv_dnc
        h_step = homeo_rate * d2_boost[kd] * dt_f32
        qc = np.float32(math.exp(-float(dt_f32 * g_5ht_l / tau_cons_l[m])))
        one_m_qc = f1 - qc; pk = p_dn[kd]; cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
        st = mptr_l[m]; en = mptr_l[m + 1]
        for e in range(st, en):
            u_g = edge_u_l[e]
            if is_global_da:
                zk = et_l[e] - pk * rcam_g[u_g]
                zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
            else:
                zt = et_l[e]; zw = ew_l[e]
            c1 = q_camp * cpt_l[e] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
            c2 = q_camp * cpw_l[e] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
            c3 = q_camp * cnt_l[e] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
            c4 = q_camp * cnw_l[e] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
            cpt_l[e] = c1; cpw_l[e] = c2; cnt_l[e] = c3; cnw_l[e] = c4
            wp_cur = wpf_l[e]; wn_cur = wnf_l[e]; dp = f0; dn = f0
            if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
            if no_dt_g > f0:
                nog = no_dt_g * (np.float32(0.25) + np.float32(0.75) * rcam_g[u_g])
                dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
            dp += h_step * (w_mid - wp_cur) + anc_g * (wps_l[e] - wp_cur)
            dn += h_step * (w_mid - wn_cur) + anc_g * (wns_l[e] - wn_cur)
            wp = wp_cur + dp; wn = wn_cur + dn
            wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
            wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
            wpf_l[e] = wp; wnf_l[e] = wn
            wps_l[e] = qc * wps_l[e] + one_m_qc * wp; wns_l[e] = qc * wns_l[e] + one_m_qc * wn

        if audio_scale > f0:
            for ua in range(n_aud):
                if is_global_da:
                    zk = aet_l[m, ua] - pk * aef_l[m, ua]
                    zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
                else:
                    zt = aet_l[m, ua]; zw = aew_l[m, ua]
                c1 = q_camp * acpt_l[m, ua] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
                c2 = q_camp * acpw_l[m, ua] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
                c3 = q_camp * acnt_l[m, ua] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
                c4 = q_camp * acnw_l[m, ua] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
                acpt_l[m, ua] = c1; acpw_l[m, ua] = c2; acnt_l[m, ua] = c3; acnw_l[m, ua] = c4
                wp_cur = awpf_l[m, ua]; wn_cur = awnf_l[m, ua]; dp = f0; dn = f0
                if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                    p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                    if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                    if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                    if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                    if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
                if no_dt_g > f0:
                    nog = no_dt_g * (np.float32(0.25) + np.float32(0.75) * aef_l[m, ua])
                    dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                    dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
                dp += h_step * (w_mid - wp_cur) + anc_g * (awps_l[m, ua] - wp_cur)
                dn += h_step * (w_mid - wn_cur) + anc_g * (awns_l[m, ua] - wn_cur)
                wp = wp_cur + dp; wn = wn_cur + dn
                wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
                wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
                awpf_l[m, ua] = wp; awnf_l[m, ua] = wn
                awps_l[m, ua] = qc * awps_l[m, ua] + one_m_qc * wp; awns_l[m, ua] = qc * awns_l[m, ua] + one_m_qc * wn

    for r in range(4):
        gp = gsp[r]; gn = gsn[r]
        b_p_dnc = (k_basal_ac * gd1p[r]) * inv_dnc; b_n_dnc = (k_basal_ac * gd1n[r]) * inv_dnc
        basal_sub = (b_p_dnc <= theta_pka) and (b_n_dnc <= theta_pka)
        kr_gp = k_rut * gp * inv_dnc; kr_gn = k_rut * gn * inv_dnc
        h_step = homeo_rate * d2_boost[r] * dt_f32
        qc = np.float32(math.exp(-float(dt_f32 * g_5ht_r / tau_cons_r[r])))
        one_m_qc = f1 - qc; pk = p_dn[r]; cgp = cgmp_pam[r]; cgn = cgmp_ppl1[r]
        st = mptr_r[r]; en = mptr_r[r + 1]
        for e in range(st, en):
            u_g = edge_u_r[e]
            if is_global_da:
                zk = et_r[e] - pk * rcam_g[u_g]
                zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
            else:
                zt = et_r[e]; zw = ew_r[e]
            c1 = q_camp * cpt_r[e] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
            c2 = q_camp * cpw_r[e] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
            c3 = q_camp * cnt_r[e] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
            c4 = q_camp * cnw_r[e] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
            cpt_r[e] = c1; cpw_r[e] = c2; cnt_r[e] = c3; cnw_r[e] = c4
            wp_cur = wpf_r[e]; wn_cur = wnf_r[e]; dp = f0; dn = f0
            if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
            if no_dt_g > f0:
                nog = no_dt_g * (np.float32(0.25) + np.float32(0.75) * rcam_g[u_g])
                dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
            dp += h_step * (w_mid - wp_cur) + anc_g * (wps_r[e] - wp_cur)
            dn += h_step * (w_mid - wn_cur) + anc_g * (wns_r[e] - wn_cur)
            wp = wp_cur + dp; wn = wn_cur + dn
            wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
            wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
            wpf_r[e] = wp; wnf_r[e] = wn
            wps_r[e] = qc * wps_r[e] + one_m_qc * wp; wns_r[e] = qc * wns_r[e] + one_m_qc * wn

        if audio_scale > f0:
            for ua in range(n_aud):
                if is_global_da:
                    zk = aet_r[r, ua] - pk * aef_r[r, ua]
                    zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
                else:
                    zt = aet_r[r, ua]; zw = aew_r[r, ua]
                c1 = q_camp * acpt_r[r, ua] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
                c2 = q_camp * acpw_r[r, ua] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
                c3 = q_camp * acnt_r[r, ua] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
                c4 = q_camp * acnw_r[r, ua] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
                acpt_r[r, ua] = c1; acpw_r[r, ua] = c2; acnt_r[r, ua] = c3; acnw_r[r, ua] = c4
                wp_cur = awpf_r[r, ua]; wn_cur = awnf_r[r, ua]; dp = f0; dn = f0
                if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                    p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                    if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                    if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                    if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                    if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
                if no_dt_g > f0:
                    nog = no_dt_g * (np.float32(0.25) + np.float32(0.75) * aef_r[r, ua])
                    dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                    dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
                dp += h_step * (w_mid - wp_cur) + anc_g * (awps_r[r, ua] - wp_cur)
                dn += h_step * (w_mid - wn_cur) + anc_g * (awns_r[r, ua] - wn_cur)
                wp = wp_cur + dp; wn = wn_cur + dn
                wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
                wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
                awpf_r[r, ua] = wp; awnf_r[r, ua] = wn
                awps_r[r, ua] = qc * awps_r[r, ua] + one_m_qc * wp; awns_r[r, ua] = qc * awns_r[r, ua] + one_m_qc * wn

    if kcabp_scale > f0:
        for a in range(6):
            kd = _AB_MBON_TO_DN_I32[a]
            gp = gsp[kd]; gn = gsn[kd]
            b_p_dnc = (k_basal_ac * gd1p[kd]) * inv_dnc; b_n_dnc = (k_basal_ac * gd1n[kd]) * inv_dnc
            basal_sub = (b_p_dnc <= theta_pka) and (b_n_dnc <= theta_pka)
            kr_gp = k_rut * gp * inv_dnc; kr_gn = k_rut * gn * inv_dnc
            h_step = homeo_rate * d2_boost[kd] * dt_f32
            qc = np.float32(math.exp(-float(dt_f32 * g_5ht_m / tau_cons_ab[a])))
            one_m_qc = f1 - qc; pk = p_dn[kd]; cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
            st = mptr_a[a]; en = mptr_a[a + 1]
            for e in range(st, en):
                u_a = edge_u_a[e]
                if is_global_da:
                    zk = et_a[e] - pk * rcam_a[u_a]
                    zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
                else:
                    zt = et_a[e]; zw = ew_a[e]
                c1 = q_camp * cpt_a[e] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
                c2 = q_camp * cpw_a[e] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
                c3 = q_camp * cnt_a[e] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
                c4 = q_camp * cnw_a[e] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
                cpt_a[e] = c1; cpw_a[e] = c2; cnt_a[e] = c3; cnw_a[e] = c4
                wp_cur = wpf_a[e]; wn_cur = wnf_a[e]; dp = f0; dn = f0
                if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                    p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                    if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                    if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                    if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                    if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
                if no_dt_ab > f0:
                    nog = no_dt_ab * (np.float32(0.25) + np.float32(0.75) * rcam_a[u_a])
                    dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                    dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
                dp += h_step * (w_mid - wp_cur) + anc_ab * (wps_a[e] - wp_cur)
                dn += h_step * (w_mid - wn_cur) + anc_ab * (wns_a[e] - wn_cur)
                wp = wp_cur + dp; wn = wn_cur + dn
                wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
                wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
                wpf_a[e] = wp; wnf_a[e] = wn
                wps_a[e] = qc * wps_a[e] + one_m_qc * wp; wns_a[e] = qc * wns_a[e] + one_m_qc * wn

            if audio_scale > f0:
                for ua in range(n_aud):
                    if is_global_da:
                        zk = aet_a[a, ua] - pk * aef_a[a, ua]
                        zt = zk if zk > f0 else f0; zw = (-zk) if (zk < f0 and any_dn_cd > 0) else f0
                    else:
                        zt = aet_a[a, ua]; zw = aew_a[a, ua]
                    c1 = q_camp * acpt_a[a, ua] + one_m_q_camp * (kr_gp * zt + b_p_dnc)
                    c2 = q_camp * acpw_a[a, ua] + one_m_q_camp * (kr_gp * zw + b_p_dnc)
                    c3 = q_camp * acnt_a[a, ua] + one_m_q_camp * (kr_gn * zt + b_n_dnc)
                    c4 = q_camp * acnw_a[a, ua] + one_m_q_camp * (kr_gn * zw + b_n_dnc)
                    acpt_a[a, ua] = c1; acpw_a[a, ua] = c2; acnt_a[a, ua] = c3; acnw_a[a, ua] = c4
                    wp_cur = awpf_a[a, ua]; wn_cur = awnf_a[a, ua]; dp = f0; dn = f0
                    if (zt > f0 or zw > f0) or not basal_sub or (c1 > theta_pka or c2 > theta_pka or c3 > theta_pka or c4 > theta_pka):
                        p1 = c1 - theta_pka; p2 = c2 - theta_pka; p3 = c3 - theta_pka; p4 = c4 - theta_pka
                        if p1 > f0: dp += rate * p1 * (w_max - wp_cur) * inv_w_max; dn -= rate * p1 * wn_cur * inv_w_max
                        if p2 > f0: dp -= rate * p2 * wp_cur * inv_w_max; dn += rate * p2 * (w_max - wn_cur) * inv_w_max
                        if p3 > f0: dp -= rate * p3 * wp_cur * inv_w_max; dn += rate * p3 * (w_max - wn_cur) * inv_w_max
                        if p4 > f0: dp += rate * p4 * (w_max - wp_cur) * inv_w_max; dn -= rate * p4 * wn_cur * inv_w_max
                    if no_dt_ab > f0:
                        nog = no_dt_ab * (np.float32(0.25) + np.float32(0.75) * aef_a[a, ua])
                        dp += nog * (cgn * (w_max - wp_cur) - cgp * wp_cur)
                        dn += nog * (cgp * (w_max - wn_cur) - cgn * wn_cur)
                    dp += h_step * (w_mid - wp_cur) + anc_ab * (awps_a[a, ua] - wp_cur)
                    dn += h_step * (w_mid - wn_cur) + anc_ab * (awns_a[a, ua] - wn_cur)
                    wp = wp_cur + dp; wn = wn_cur + dn
                    wp = w_max if wp > w_max else (f0 if wp < f0 else wp)
                    wn = w_max if wn > w_max else (f0 if wn < f0 else wn)
                    awpf_a[a, ua] = wp; awnf_a[a, ua] = wn
                    awps_a[a, ua] = qc * awps_a[a, ua] + one_m_qc * wp; awns_a[a, ua] = qc * awns_a[a, ua] + one_m_qc * wn


@njit(cache=True, fastmath=True)
def _simulate_v2_fast_cpu_5ms(
    n_frames, record_dn,
    x_kc_l, x_kc_r, dn4_vis, tonic4, has_tonic4, aud_band_1ms,
    g_lc10_dn_ns, g_lc10_vnc_sustain, g_l2_off_ext_ns, tonic_hold_thresh, tonic_ref,
    lut_shaker_m, lut_shaker_h, lut_cac_m,
    mptr_l, edge_u_l, edge_dend_l, mptr_r, edge_u_r, edge_dend_r, mptr_a, edge_u_a, edge_dend_a,
    w_shared_kcabp,
    kcgd_pre_p, kcgd_pre_i, kcgd_pre_w, kcabp_pre_p, kcabp_pre_i, kcabp_pre_w,
    gap_g_p, gap_g_i, gap_g_w, gap_a_p, gap_a_i, gap_a_w,
    kcgd_to_dpm_w0, kcgd_to_dpm_w1, dpm_to_kcgd_w0, dpm_to_kcgd_w1,
    kcabp_to_dpm_w0, kcabp_to_dpm_w1, dpm_to_kcabp_w0, dpm_to_kcabp_w1,
    kcgd_dan_ppl1, kcgd_dan_pam, kcabp_dan_ppl1, kcabp_dan_pam,
    m17_m17_in_p, m17_m17_in_i, m17_m17_in_w,
    m17_fbn6_in_p, m17_fbn6_in_i, m17_fbn6_in_w,
    fbn8_fbn6_in_p, fbn8_fbn6_in_i, fbn8_fbn6_in_w,
    fbn8_dan_pam, fbn8_dan_ppl1, m17_pam_w, m17_ppl1_w,
    m17_fb_pre_p, m17_fb_pre_i, m17_fb_pre_w,
    fb_col_pre_p, fb_col_pre_i, fb_col_pre_w,
    col_col_pre_p, col_col_pre_i, col_col_pre_w,
    col_p3_pre_p, col_p3_pre_i, col_p3_pre_w,
    fb_p3_pre_p, fb_p3_pre_i, fb_p3_pre_w,
    p3_p3_pre_p, p3_p3_pre_i, p3_p3_pre_w,
    p3_dn6_pre_p, p3_dn6_pre_i, p3_dn6_pre_w,
    p3_lal18_pre_p, p3_lal18_pre_i, p3_lal18_pre_w,
    ge_epg_p3_const, ge_col_rest,
    lal_dn_in_p, lal_dn_in_i, lal_dn_in_w,
    lal_mb_in_p, lal_mb_in_i, lal_mb_in_w,
    lal_in_in_p, lal_in_in_i, lal_in_in_w,
    lal_in_dn_p, lal_in_dn_i, lal_in_dn_w,
    lal_rl_in, lal_dn_dn,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    aud_gains, targets_flat, targets_starts,
    ln_starts_flat, ln_ends_flat, ln_starts_idx,
    shaping_windows_5, shaping_utility_6, ln_tail_windows_5,
    is_global_da, rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, g_bar_a_dn_ns, qm_a, qm_a_1ms, qh_a, qh_a_1ms,
    cac_scale, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
    sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
    g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns, g_vis_dn_ns,
    q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
    q_rate, q_syn, q_cx_syn, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
    n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
    g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_kc_to_dan_ns, g_dan_to_dan_ns,
    da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
    ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal, gda_cd_frames,
    enable_cx_pfl3,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    w_slow_l, w_slow_r, w_slow_ab,
    x_on, x_off, min_rel, n_aud,
    gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
    alpha_p, cost, omission_drive, miss_drive,
    c_wait, k_inh, g_us_exc_ns,
    nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
    ec50_d1, n1, q_des, d1_des_frac,
    ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
    k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    w_max, w_mid, tau_cons_l, tau_cons_r, tau_cons_ab,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
    v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
    v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
    s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
    ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
    dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
    rcam_g, rcam_a,
    et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
    et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
    et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
    aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
    aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
    aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
    vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
    s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam, d1_des_pam, gq_pam,
    vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
    s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1, d1_des_ppl1, gq_ppl1,
    nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
    r_dn_hz, p_dn, gsp, gsn, gd1p, gd1n, d2_boost,
    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
    g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
    vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_spikes,
    pressed, last_up, downs, ups, n_down, n_up,
    j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
    g_lc10_dn, vnc_ext_snap, dn_spikes_5x4, vnc_drive_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
):
    f0 = np.float32(0.0); feps6 = np.float32(1e-6)
    kc_e_l = kc_coeffs[KC_E_L]; kc_v_reset = kc_coeffs[KC_V_RESET]
    m0_a_el = _lut_interp_f32(kc_e_l, lut_shaker_m)
    h0_a_el = _lut_interp_f32(kc_e_l, lut_shaker_h)
    m0_a_rst = _lut_interp_f32(kc_v_reset, lut_shaker_m)
    h0_a_rst = _lut_interp_f32(kc_v_reset, lut_shaker_h)
    m0_ca_el = _lut_interp_f32(kc_e_l, lut_cac_m)
    m0_ca_rst = _lut_interp_f32(kc_v_reset, lut_cac_m)
    m0_ca_ap = _lut_interp_f32(v_ap_peak, lut_cac_m)
    inv_tref = np.float32(1.0) / (tonic_ref if tonic_ref > feps6 else feps6)

    for f in range(n_frames):
        if has_tonic4:
            for k in range(4):
                tk = tonic4[f, k]
                if pressed[k] == 1 and tk > tonic_hold_thresh:
                    ratio = tk * inv_tref
                    if ratio > np.float32(1.25): ratio = np.float32(1.25)
                    g_lc10_dn[k] = g_lc10_dn_ns * ratio if g_lc10_dn_ns > f0 else f0
                    vnc_sust_k = g_lc10_vnc_sustain * ratio if g_lc10_vnc_sustain > f0 else f0
                    vnc_ext_snap[k] = f0
                elif pressed[k] == 1 and tk < f0 and g_l2_off_ext_ns > f0:
                    off_ratio = (-tk) * inv_tref
                    if off_ratio > np.float32(1.5): off_ratio = np.float32(1.5)
                    g_lc10_dn[k] = f0
                    vnc_sust_k = f0
                    vnc_ext_snap[k] = g_l2_off_ext_ns * off_ratio
                else:
                    g_lc10_dn[k] = f0; vnc_sust_k = f0; vnc_ext_snap[k] = f0
                for s_i in range(5): vnc_drive_5x4[s_i, k] = vnc_sust_k
        else:
            for k in range(4):
                g_lc10_dn[k] = f0
                vnc_ext_snap[k] = f0
                for s_i in range(5): vnc_drive_5x4[s_i, k] = f0

        _fast_prepare_5ms(
            f,
            x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
            lut_shaker_m, lut_shaker_h, lut_cac_m,
            mptr_l, edge_u_l, edge_dend_l, mptr_r, edge_u_r, edge_dend_r, mptr_a, edge_u_a, edge_dend_a,
            w_shared_kcabp,
            kcgd_pre_p, kcgd_pre_i, kcgd_pre_w, kcabp_pre_p, kcabp_pre_i, kcabp_pre_w,
            gap_g_p, gap_g_i, gap_g_w, gap_a_p, gap_a_i, gap_a_w,
            kcgd_to_dpm_w0, kcgd_to_dpm_w1, dpm_to_kcgd_w0, dpm_to_kcgd_w1,
            kcabp_to_dpm_w0, kcabp_to_dpm_w1, dpm_to_kcabp_w0, dpm_to_kcabp_w1,
            kcgd_dan_ppl1, kcgd_dan_pam, kcabp_dan_ppl1, kcabp_dan_pam,
            aud_gains, is_global_da, rate,
            vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
            g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
            g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
            g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
            g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
            g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
            g_bar_a_kc_ns, qm_a, qh_a,
            cac_scale, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
            sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
            g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
            g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
            dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
            q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
            k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
            q_rate, g_mbon_base_ns, g_ab_base_ns,
            g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
            g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
            fbn_dan_scale, g_kc_to_dan_ns,
            w_slow_l, w_slow_r, w_slow_ab,
            m0_a_el, h0_a_el, m0_a_rst, h0_a_rst, m0_ca_el, m0_ca_rst, m0_ca_ap,
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab,
            ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
            v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
            v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
            s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
            ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
            dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
            rcam_g, rcam_a,
            et_l, ew_l, et_r, ew_r, et_a, ew_a,
            aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
            ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
            sp_pam_f, sp_ppl1_f, dn_fired_f, sf_arr, si_arr,
        )
        for s_i in range(5):
            _fast_substep_1ms(
                f, s_i,
                bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
                g_lc10_dn, lut_shaker_m, lut_shaker_h,
                m17_m17_in_p, m17_m17_in_i, m17_m17_in_w,
                m17_fbn6_in_p, m17_fbn6_in_i, m17_fbn6_in_w,
                fbn8_fbn6_in_p, fbn8_fbn6_in_i, fbn8_fbn6_in_w,
                fbn8_dan_pam, fbn8_dan_ppl1, m17_pam_w, m17_ppl1_w,
                m17_fb_pre_p, m17_fb_pre_i, m17_fb_pre_w,
                fb_col_pre_p, fb_col_pre_i, fb_col_pre_w,
                col_col_pre_p, col_col_pre_i, col_col_pre_w,
                col_p3_pre_p, col_p3_pre_i, col_p3_pre_w,
                fb_p3_pre_p, fb_p3_pre_i, fb_p3_pre_w,
                p3_p3_pre_p, p3_p3_pre_i, p3_p3_pre_w,
                p3_dn6_pre_p, p3_dn6_pre_i, p3_dn6_pre_w,
                p3_lal18_pre_p, p3_lal18_pre_i, p3_lal18_pre_w,
                ge_epg_p3_const, ge_col_rest,
                lal_dn_in_p, lal_dn_in_i, lal_dn_in_w,
                lal_mb_in_p, lal_mb_in_i, lal_mb_in_w,
                lal_in_in_p, lal_in_in_i, lal_in_in_w,
                lal_in_dn_p, lal_in_dn_i, lal_in_dn_w,
                lal_rl_in, lal_dn_dn,
                vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
                lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
                is_global_da, q_syn, q_cx_syn, g_m2m_ns, g_ab_m2m_ns, g_vis_dn_ns,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
                n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
                g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_dan_to_dan_ns,
                da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
                ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
                g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
                g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
                g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
                g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
                g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
                g_bg_exc_ns, g_bg_inh_ns, enable_lal, qm_a_1ms, qh_a_1ms, g_bar_a_dn_ns,
                enable_cx_pfl3,
                g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
                g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns, g_p3_dn_ns, g_p3_lal_ns,
                v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
                vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
                vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
                vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
                vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
                s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam,
                vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
                s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1,
                vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
                vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
                vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
                ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
                g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
                vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
                vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                dn_fired_f, sf_arr, si_arr, dn_spikes_5x4[s_i],
            )
            for k in range(4):
                vnc_drive_5x4[s_i, k] += dn_spikes_5x4[s_i, k]
            if record_dn:
                base = f * 5 + s_i
                for k in range(4):
                    dn_spikes_1ms_out[base, k] = 1 if dn_spikes_5x4[s_i, k] > np.float32(0.5) else 0

        sf_arr[SF_DA_PAM_ACC] += 0.25 * float(c_pam[0] + c_pam[1] + c_pam[2] + c_pam[3])
        sf_arr[SF_DA_PPL1_ACC] += 0.25 * float(c_ppl1[0] + c_ppl1[1] + c_ppl1[2] + c_ppl1[3])
        if is_global_da:
            if (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0:
                si_arr[SI_ANY_DN_CD] = gda_cd_frames
            elif si_arr[SI_ANY_DN_CD] > 0:
                si_arr[SI_ANY_DN_CD] -= 1

        _fast_vnc_5ms_f32(vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_drive_5x4, vnc_ext_snap, vnc_coeffs, vnc_spikes, sf_arr, si_arr)
        for k in range(4):
            switch_val[k] = vnc_st[k, CV_X_JOINT]

        _fast_plasticity_5ms(
            f, n_frames, switch_val, x_on, x_off, min_rel,
            mptr_l, edge_u_l, mptr_r, edge_u_r, mptr_a, edge_u_a,
            targets_flat, targets_starts,
            ln_starts_flat, ln_ends_flat, ln_starts_idx,
            shaping_windows_5, shaping_utility_6, ln_tail_windows_5,
            is_global_da, rate, n_aud, audio_scale, kcabp_scale,
            gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
            q_rate, alpha_p, cost, omission_drive, miss_drive,
            c_wait, k_inh, q_wait, n_dan_pool, g_us_exc_ns,
            nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
            ec50_d1, n1, q_des, d1_des_frac,
            ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
            k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
            k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
            w_max, w_mid, tau_cons_l, tau_cons_r, tau_cons_ab,
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab, dpm_5ht, rcam_g, rcam_a,
            et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
            et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
            et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
            aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
            aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
            aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
            c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1,
            g_us_pam, g_us_ppl1, sp_pam_f, sp_ppl1_f,
            nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
            r_dn_hz, r_vis_dn_ema, p_dn, gsp, gsn, gd1p, gd1n, d2_boost,
            pressed, last_up, downs, ups, n_down, n_up,
            j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
            sf_arr, si_arr,
        )


def _prepare_episode_common(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str,
    training: bool,
    init_state,
    cfg: dict,
    fast_conn: dict[str, Any],
    visual_off: bool,
    audio_mode: str,
    audio_off: bool,
    aud_band: np.ndarray | None,
    shaping_windows_5,
    shaping_utility_6,
    tonic4,
    ln_intervals_per_key,
    ln_tail_windows_5,
    kc_substeps_per_ms: int | None,
):
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    bconn, uconn, _dconn, cconn = fast_conn["connectomes"]
    n = int(kc_l.shape[0])
    dur_ms = n * 5
    w_max = float(cfg["w_max"])
    n_aud = int(cfg["n_aud_relays"])
    n_dan_pool = int(cfg["n_dan_per_pool"])

    win_arr = np.ascontiguousarray(shaping_windows_5, dtype=np.float64)
    util_arr = np.ascontiguousarray(shaping_utility_6, dtype=np.float64)
    if ln_tail_windows_5 is None:
        ln_win_arr = np.ascontiguousarray(win_arr * LN_TAIL_LENIENCY_DEFAULT, dtype=np.float64)
    else:
        ln_win_arr = np.ascontiguousarray(ln_tail_windows_5, dtype=np.float64)

    weights = _init_weights_and_homeo(init_state, bconn, uconn, w_max, n_aud)
    packed_w = _pack_sparse_kc_weights(weights, fast_conn)

    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
        eff_audio_scale = 0.0
        aud_band_arr = np.zeros((dur_ms, 6), dtype=np.float32)
    elif aud_band is not None:
        eff_audio_scale = audio_scale
        aud_band_arr = np.ascontiguousarray(aud_band, dtype=np.float32)
    else:
        eff_audio_scale = audio_scale
        aud_band_arr = _get_aud_band_1ms(dur_ms, seed, audio_mode)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    if ln_intervals_per_key is not None:
        ln_s_list, ln_e_list = [], []
        ln_idx = np.zeros(5, dtype=np.int64)
        for k in range(4):
            arr = np.asarray(ln_intervals_per_key[k], dtype=np.int64).reshape(-1, 2)
            ln_idx[k + 1] = ln_idx[k] + len(arr)
            if len(arr):
                ln_s_list.append(arr[:, 0])
                ln_e_list.append(arr[:, 1])
        ln_s_flat = np.concatenate(ln_s_list) if ln_s_list else np.empty(0, dtype=np.int64)
        ln_e_flat = np.concatenate(ln_e_list) if ln_e_list else np.empty(0, dtype=np.int64)
    else:
        ln_idx = np.zeros(5, dtype=np.int64)
        ln_s_flat = np.empty(0, dtype=np.int64)
        ln_e_flat = np.empty(0, dtype=np.int64)

    sub_kc = int(cfg["kc_substeps_per_ms"]) if kc_substeps_per_ms is None else int(kc_substeps_per_ms)
    if sub_kc not in (1, 2):
        raise ValueError(f"kc_substeps_per_ms must be 1 or 2, got {sub_kc}")

    return dict(
        n=n, dur_ms=dur_ms, w_max=w_max, n_aud=n_aud, n_dan_pool=n_dan_pool,
        is_global=(regime == "global_da"),
        win_arr=win_arr, util_arr=util_arr, ln_win_arr=ln_win_arr,
        packed_w=packed_w, aud_band=aud_band_arr, eff_audio_scale=eff_audio_scale,
        t_flat=t_flat, starts=starts,
        ln_s_flat=ln_s_flat, ln_e_flat=ln_e_flat, ln_idx=ln_idx,
        sub_kc=sub_kc,
        s_epg_rest=make_epg_heading_bump(cconn, 0.0, cfg),
        ge_col_rest=make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg),
    )


def run_v2_fast_cpu(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    connectomes=None,
    fast_conn: dict[str, Any] | None = None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    audio_off: bool = False,
    aud_band: np.ndarray | None = None,
    shaping_windows_5=OD9_WINDOWS_5,
    shaping_utility_6=OD9_UTILITY_6,
    tonic4=None,
    ln_intervals_per_key=None,
    ln_tail_windows_5=None,
    kc_substeps_per_ms: int | None = None,
    ablate_feco: bool = False,
    record_dn: bool = False,
) -> dict:
    """Fast single-fly Numba CPU engine (`float32` inner state + `0.1 mV` LUT + sparse plasticity)."""
    t_wall0 = time.perf_counter()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)

    prep = _prepare_episode_common(
        kc_l, kc_r, dn4, targets_per_key,
        seed=seed, rng_seed=rng_seed, regime=regime, training=training,
        init_state=init_state, cfg=cfg, fast_conn=fast_conn,
        visual_off=visual_off, audio_mode=audio_mode, audio_off=audio_off, aud_band=aud_band,
        shaping_windows_5=shaping_windows_5, shaping_utility_6=shaping_utility_6,
        tonic4=tonic4, ln_intervals_per_key=ln_intervals_per_key,
        ln_tail_windows_5=ln_tail_windows_5, kc_substeps_per_ms=kc_substeps_per_ms,
    )
    n = prep["n"]; dur_ms = prep["dur_ms"]
    is_global = prep["is_global"]
    n_aud = prep["n_aud"]; n_dan_pool = prep["n_dan_pool"]
    sub_kc = prep["sub_kc"]; dt_kc = 1.0 / float(sub_kc)
    dt = 0.005

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float32)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float32)
    dan_bg_exc = rng.poisson(float(cfg["dan_bg_exc_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float32)
    dan_bg_inh = rng.poisson(float(cfg["dan_bg_inh_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float32)

    kl_in = np.zeros((n, 147), dtype=np.float32) if visual_off else np.ascontiguousarray(kc_l, dtype=np.float32)
    kr_in = np.zeros((n, 148), dtype=np.float32) if visual_off else np.ascontiguousarray(kc_r, dtype=np.float32)
    d4_in = np.zeros((n, 4), dtype=np.float32) if visual_off else np.ascontiguousarray(dn4, dtype=np.float32)

    has_tonic4 = tonic4 is not None and not visual_off and (
        float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
        or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
        or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
    )
    t4_in = np.ascontiguousarray(tonic4, dtype=np.float32) if has_tonic4 else np.empty((0, 4), dtype=np.float32)

    lut_m, lut_h, lut_ca = build_channel_voltage_lut(cfg)

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"])).astype(np.float32)
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    ).astype(np.float32)
    aud_vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(cfg["dg_aud_sfa_ns"]),
        ref_steps=int(cfg["aud_ref_steps"]),
        tau_syn_ms=float(cfg["tau_aud_syn_ms"]),
    ).astype(np.float32)
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    )).astype(np.float32)
    mbon_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"])).astype(np.float32)
    fbn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"])).astype(np.float32)
    dan_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]), ref_steps=int(cfg["dan_ref_steps"])).astype(np.float32)
    dn_coba_params = dict(COBA_2C_PARAMS, tau_ahp_ms=float(cfg.get("tau_ahp_dn_ms", COBA_2C_PARAMS["tau_ahp_ms"])))
    dn_coba_coeffs = pack_coba_2c_coeffs(dn_coba_params, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"])).astype(np.float32)
    cx_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"])).astype(np.float32)
    lal_c_f64, in_c_f64 = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    lal_coeffs = lal_c_f64.astype(np.float32)
    in_coba_coeffs = in_c_f64.astype(np.float32)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=ablate_feco).astype(np.float32)

    vnc_st64, vnc_neck64, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)
    vnc_st = vnc_st64.astype(np.float32)
    vnc_neck = vnc_neck64.astype(np.float32)

    ge_epg_p3_const = np.ascontiguousarray(
        float(cfg["g_epg_to_pfl3_ns"]) * (prep["s_epg_rest"].astype(np.float32) @ fast_conn["epg_to_pfl3_w"]),
        dtype=np.float32,
    )
    ge_col_rest = np.ascontiguousarray(prep["ge_col_rest"], dtype=np.float32)

    e_l = float(mbon_coba_coeffs[CC_E_L])
    vhm_a = float(cfg["shaker_v_half_m_mv"]); km_a = float(cfg["shaker_k_m_mv"]); tau_m_a = float(cfg["shaker_tau_m_ms"])
    vhh_a = float(cfg["shaker_v_half_h_mv"]); kh_a = float(cfg["shaker_k_h_mv"]); tau_h_a = float(cfg["shaker_tau_h_ms"])
    v_half_ca = float(cfg["cac_v_half_mv"]); k_ca_v = float(cfg["cac_k_mv"])
    m0_a = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_ca = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))

    da_u0 = float(cfg["da_u0"]); gamma_da_max_uM = float(cfg["gamma_da_max_uM"])
    ddat_scale = float(cfg["ddat_scale"]); ddat_vmax_uM_s = float(cfg["ddat_vmax_uM_s"])
    ddat_km_uM = float(cfg["ddat_km_uM"]); ddat_k_diff_s = float(cfg["ddat_k_diff_s"])
    ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"]); n1 = float(MOLECULAR_PARAMS["n_d1"])
    ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
    r_rest_hz = 2.0
    q_in_rest = float(n_dan_pool) * r_rest_hz * (gamma_da_max_uM * da_u0)
    lam_lin = (ddat_scale * ddat_vmax_uM_s / ddat_km_uM) + ddat_k_diff_s
    c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    gq_basal = g2_0

    pw = prep["packed_w"]
    n_el = len(pw["wpf_l"]); n_er = len(pw["wpf_r"]); n_ea = len(pw["wpf_a"])
    n_fb = fast_conn["n_fb"]; n_col = fast_conn["n_col"]; n_in = fast_conn["n_in"]; n_p3 = 24

    ad = np.zeros(295, dtype=np.float32); gin = np.zeros(295, dtype=np.float32)
    v_vpn = np.full(295, e_l, dtype=np.float32); r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float32); s_vpn = np.zeros(295, dtype=np.float32)

    v_g = np.full(295, e_l, dtype=np.float32); v_gp = np.full(295, e_l, dtype=np.float32)
    r_g = np.zeros(295, dtype=np.float32); g_sfa_g = np.zeros(295, dtype=np.float32)
    s_g = np.zeros(295, dtype=np.float32); m_ag = np.full(295, m0_a, dtype=np.float32)
    h_ag = np.full(295, h0_a, dtype=np.float32); m_cg = np.full(295, m0_ca, dtype=np.float32)
    ca_g = np.zeros(295, dtype=np.float32); g_exc_g = np.zeros(295, dtype=np.float32)
    buf_g = np.zeros(295, dtype=np.float32)

    v_a = np.full(128, e_l, dtype=np.float32); v_ap = np.full(128, e_l, dtype=np.float32)
    r_a = np.zeros(128, dtype=np.float32); g_sfa_a = np.zeros(128, dtype=np.float32)
    s_a = np.zeros(128, dtype=np.float32); m_aa = np.full(128, m0_a, dtype=np.float32)
    h_aa = np.full(128, h0_a, dtype=np.float32); m_ca = np.full(128, m0_ca, dtype=np.float32)
    ca_a = np.zeros(128, dtype=np.float32); g_drv_a = np.zeros(128, dtype=np.float32)
    buf_a = np.zeros(128, dtype=np.float32)

    s_apl = np.zeros(2, dtype=np.float32); v_apl_mv = np.full(2, e_l, dtype=np.float32)
    v_dpm_mv = np.full(2, e_l, dtype=np.float32); v_dpm = np.zeros(2, dtype=np.float32)
    s_dpm_gaba = np.zeros(2, dtype=np.float32); dpm_5ht = np.zeros(2, dtype=np.float32)

    ad_aud = np.zeros(n_aud, dtype=np.float32); v_aud = np.full(n_aud, e_l, dtype=np.float32)
    r_aud = np.zeros(n_aud, dtype=np.int32); sf_aud = np.zeros(n_aud, dtype=np.float32)
    s_aud = np.zeros(n_aud, dtype=np.float32); gin_aud = np.zeros(n_aud, dtype=np.float32)

    dn_ad = np.array(d4_in[0], dtype=np.float32) if n > 0 else np.zeros(4, dtype=np.float32)
    dn_on = np.zeros(4, dtype=np.float32); v_vdn = np.full(16, e_l, dtype=np.float32)
    r_vdn = np.zeros(16, dtype=np.int32); sf_vdn = np.zeros(16, dtype=np.float32)
    s_vdn_each = np.zeros(16, dtype=np.float32); g_in_vdn = np.zeros(16, dtype=np.float32)

    rcam_g = np.zeros(295, dtype=np.float32); rcam_a = np.zeros(128, dtype=np.float32)

    et_l = np.zeros(n_el, dtype=np.float32); ew_l = np.zeros(n_el, dtype=np.float32)
    cpt_l = np.zeros(n_el, dtype=np.float32); cpw_l = np.zeros(n_el, dtype=np.float32)
    cnt_l = np.zeros(n_el, dtype=np.float32); cnw_l = np.zeros(n_el, dtype=np.float32)
    et_r = np.zeros(n_er, dtype=np.float32); ew_r = np.zeros(n_er, dtype=np.float32)
    cpt_r = np.zeros(n_er, dtype=np.float32); cpw_r = np.zeros(n_er, dtype=np.float32)
    cnt_r = np.zeros(n_er, dtype=np.float32); cnw_r = np.zeros(n_er, dtype=np.float32)
    et_a = np.zeros(n_ea, dtype=np.float32); ew_a = np.zeros(n_ea, dtype=np.float32)
    cpt_a = np.zeros(n_ea, dtype=np.float32); cpw_a = np.zeros(n_ea, dtype=np.float32)
    cnt_a = np.zeros(n_ea, dtype=np.float32); cnw_a = np.zeros(n_ea, dtype=np.float32)

    aef_l = np.zeros((7, n_aud), dtype=np.float32); aet_l = np.zeros((7, n_aud), dtype=np.float32); aew_l = np.zeros((7, n_aud), dtype=np.float32)
    acpt_l = np.zeros((7, n_aud), dtype=np.float32); acpw_l = np.zeros((7, n_aud), dtype=np.float32); acnt_l = np.zeros((7, n_aud), dtype=np.float32); acnw_l = np.zeros((7, n_aud), dtype=np.float32)
    aef_r = np.zeros((4, n_aud), dtype=np.float32); aet_r = np.zeros((4, n_aud), dtype=np.float32); aew_r = np.zeros((4, n_aud), dtype=np.float32)
    acpt_r = np.zeros((4, n_aud), dtype=np.float32); acpw_r = np.zeros((4, n_aud), dtype=np.float32); acnt_r = np.zeros((4, n_aud), dtype=np.float32); acnw_r = np.zeros((4, n_aud), dtype=np.float32)
    aef_a = np.zeros((6, n_aud), dtype=np.float32); aet_a = np.zeros((6, n_aud), dtype=np.float32); aew_a = np.zeros((6, n_aud), dtype=np.float32)
    acpt_a = np.zeros((6, n_aud), dtype=np.float32); acpw_a = np.zeros((6, n_aud), dtype=np.float32); acnt_a = np.zeros((6, n_aud), dtype=np.float32); acnw_a = np.zeros((6, n_aud), dtype=np.float32)

    vd_mbl = np.full(7, e_l, dtype=np.float32); vs_mbl = np.full(7, e_l, dtype=np.float32); ahp_mbl = np.zeros(7, dtype=np.float32); ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float32); ge_mbl = np.zeros(7, dtype=np.float32); gi_mbl = np.zeros(7, dtype=np.float32); sp_mbl = np.zeros(7, dtype=np.int64)
    vd_mbr = np.full(4, e_l, dtype=np.float32); vs_mbr = np.full(4, e_l, dtype=np.float32); ahp_mbr = np.zeros(4, dtype=np.float32); ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float32); ge_mbr = np.zeros(4, dtype=np.float32); gi_mbr = np.zeros(4, dtype=np.float32); sp_mbr = np.zeros(4, dtype=np.int64)
    vd_mbab = np.full(6, e_l, dtype=np.float32); vs_mbab = np.full(6, e_l, dtype=np.float32); ahp_mbab = np.zeros(6, dtype=np.float32); ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float32); ge_mbab = np.zeros(6, dtype=np.float32); gi_mbab = np.zeros(6, dtype=np.float32); sp_mbab = np.zeros(6, dtype=np.int64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float32); vs_fbn6 = np.full(6, e_l, dtype=np.float32); ahp_fbn6 = np.zeros(6, dtype=np.float32); ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float32); s_fbn_prev = np.zeros(8, dtype=np.float32); fbn_sp_tot = np.zeros(8, dtype=np.int64); s17 = np.zeros(17, dtype=np.float32)

    c_pam = np.full(4, c0_da, dtype=np.float32); c_ppl1 = np.full(4, c0_da, dtype=np.float32)
    d1_des_pam = np.full(4, g1_0, dtype=np.float32); d1_des_ppl1 = np.full(4, g1_0, dtype=np.float32)
    gq_pam = np.full(4, g2_0, dtype=np.float32); gq_ppl1 = np.full(4, g2_0, dtype=np.float32)
    vd_pam = np.full((4, n_dan_pool), e_l, dtype=np.float32); vs_pam = np.full((4, n_dan_pool), e_l, dtype=np.float32)
    ahp_pam = np.zeros((4, n_dan_pool), dtype=np.float32); ref_pam = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_pam = np.full((4, n_dan_pool), da_u0, dtype=np.float32); x_ves_pam = np.ones((4, n_dan_pool), dtype=np.float32)
    ge_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float32); gi_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float32)
    s_pam_pool = np.zeros(4, dtype=np.float32); g_us_pam = np.zeros(4, dtype=np.float32)
    pam_sp_tot = np.zeros(4, dtype=np.int64); sp_pam_f = np.zeros(4, dtype=np.int64)

    vd_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float32); vs_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float32)
    ahp_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float32); ref_ppl1 = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_ppl1 = np.full((4, n_dan_pool), da_u0, dtype=np.float32); x_ves_ppl1 = np.ones((4, n_dan_pool), dtype=np.float32)
    ge_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float32); gi_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float32)
    s_ppl1_pool = np.zeros(4, dtype=np.float32); g_us_ppl1 = np.zeros(4, dtype=np.float32)
    ppl1_sp_tot = np.zeros(4, dtype=np.int64); sp_ppl1_f = np.zeros(4, dtype=np.int64)

    nos_pam = np.full(4, r_rest_hz, dtype=np.float32); nos_ppl1 = np.full(4, r_rest_hz, dtype=np.float32)
    cgmp_pam = np.zeros(4, dtype=np.float32); cgmp_ppl1 = np.zeros(4, dtype=np.float32)
    r_dn_hz = np.zeros(4, dtype=np.float32); r_vis_dn_ema = np.zeros(4, dtype=np.float32); p_dn = np.full(4, 0.02, dtype=np.float32)
    gsp = np.zeros(4, dtype=np.float32); gsn = np.zeros(4, dtype=np.float32)
    gd1p = np.zeros(4, dtype=np.float32); gd1n = np.zeros(4, dtype=np.float32); d2_boost = np.zeros(4, dtype=np.float32)

    vd_fb = np.full(n_fb, e_l, dtype=np.float32); vs_fb = np.full(n_fb, e_l, dtype=np.float32); ahp_fb = np.zeros(n_fb, dtype=np.float32); ref_fb = np.zeros(n_fb, dtype=np.int32)
    s_fb = np.zeros(n_fb, dtype=np.float32); s_fb_prev = np.zeros(n_fb, dtype=np.float32)
    vd_col = np.full(n_col, e_l, dtype=np.float32); vs_col = np.full(n_col, e_l, dtype=np.float32); ahp_col = np.zeros(n_col, dtype=np.float32); ref_col = np.zeros(n_col, dtype=np.int32)
    s_col = np.zeros(n_col, dtype=np.float32); s_col_prev = np.zeros(n_col, dtype=np.float32)
    vd_p3 = np.full(n_p3, e_l, dtype=np.float32); vs_p3 = np.full(n_p3, e_l, dtype=np.float32); ahp_p3 = np.zeros(n_p3, dtype=np.float32); ref_p3 = np.zeros(n_p3, dtype=np.int32)
    s_p3 = np.zeros(n_p3, dtype=np.float32); s_p3_prev = np.zeros(n_p3, dtype=np.float32)
    ge_fb_buf = np.zeros(n_fb, dtype=np.float32); gi_fb_buf = np.zeros(n_fb, dtype=np.float32)
    ge_col_buf = np.zeros(n_col, dtype=np.float32); gi_col_buf = np.zeros(n_col, dtype=np.float32)
    ge_p3_buf = np.zeros(n_p3, dtype=np.float32); gi_p3_buf = np.zeros(n_p3, dtype=np.float32)
    g_dn6_cx = np.zeros(6, dtype=np.float32); g_lal18_cx = np.zeros(18, dtype=np.float32)
    fb_sp_tot = np.zeros(n_fb, dtype=np.int64); col_sp_tot = np.zeros(n_col, dtype=np.int64); p3_sp_tot = np.zeros(n_p3, dtype=np.int64)

    vd_dn = np.full(4, e_l, dtype=np.float32); vs_dn = np.full(4, e_l, dtype=np.float32); ahp_dn = np.zeros(4, dtype=np.float32); ref_dn = np.zeros(4, dtype=np.int32)
    m_a_dn = np.full(4, m0_a, dtype=np.float32); h_a_dn = np.full(4, h0_a, dtype=np.float32)
    s_bge = np.zeros(4, dtype=np.float32); s_bgi = np.zeros(4, dtype=np.float32); dn_sp_tot = np.zeros(4, dtype=np.int64); dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l, dtype=np.float32); vs_in = np.full(n_in, e_l, dtype=np.float32); ahp_in = np.zeros(n_in, dtype=np.float32); ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in, dtype=np.float32); s_in_prev = np.zeros(n_in, dtype=np.float32)
    s_dn_in = np.zeros(4, dtype=np.float32); s_dn_dir = np.zeros(4, dtype=np.float32)
    g_dn_exc_dir = np.zeros(4, dtype=np.float32); g_dn_inh_lal = np.zeros(4, dtype=np.float32); in_sp_tot = np.zeros(n_in, dtype=np.int64)

    pressed = np.zeros(4, dtype=np.int8); last_up = np.full(4, -1000, dtype=np.int64)
    # Capacity >= n // 2 + 64 guarantees no overflow even at min_release_ms=0..10 ms
    max_ev = n // 2 + 64
    downs = np.empty((4, max_ev), dtype=np.int64); ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64); n_up = np.zeros(4, dtype=np.int64)
    j_ptr = np.zeros(4, dtype=np.int64); ln_ptr = np.zeros(4, dtype=np.int64)
    active_ln_end = np.full(4, -1, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float32); new_down_k = np.zeros(4, dtype=np.int8); new_up_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8); g_lc10_dn = np.zeros(4, dtype=np.float32); vnc_ext_snap = np.zeros(4, dtype=np.float32)
    dn_spikes_5x4 = np.zeros((5, 4), dtype=np.float32); vnc_drive_5x4 = np.zeros((5, 4), dtype=np.float32)
    dn_spikes_1ms_out = np.zeros((dur_ms, 4), dtype=np.int8) if record_dn else np.empty((0, 4), dtype=np.int8)
    switch_val = np.zeros(4, dtype=np.float32); vnc_spikes = np.zeros((4, 5), dtype=np.int64)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0; sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[6] = e_l; sf_arr[7] = e_l; sf_arr[10] = e_l; sf_arr[11] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    kc_kc_scale = float(cfg["kc_kc_scale"]); kcabp_scale = float(cfg["kcabp_scale"]); dpm_scale = float(cfg["dpm_scale"])
    gap_scale = float(cfg["gap_scale"]); shaker_scale = float(cfg["shaker_scale"]); cac_scale = float(cfg["cac_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0
    tau_tap = float(cfg["gda_tau_cap_tap_ms"]) if is_global else float(cfg["tau_cap_tap_ms"])
    k_dunce = float(cfg["k_dunce"])
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])

    _simulate_v2_fast_cpu_5ms(
        n, record_dn,
        kl_in, kr_in, d4_in, t4_in, has_tonic4, prep["aud_band"],
        np.float32(cfg.get("g_lc10_dn_ns", 0.0)), np.float32(cfg.get("g_lc10_vnc_sustain", 0.0)),
        np.float32(cfg.get("g_l2_off_ext_ns", 0.0)),
        np.float32(cfg.get("tonic_hold_thresh", 0.27)), np.float32(cfg.get("tonic_ref", 0.3538)),
        lut_m, lut_h, lut_ca,
        fast_conn["mptr_l"], fast_conn["edge_u_l"], fast_conn["edge_dend_l"],
        fast_conn["mptr_r"], fast_conn["edge_u_r"], fast_conn["edge_dend_r"],
        fast_conn["mptr_a"], fast_conn["edge_u_a"], fast_conn["edge_dend_a"],
        fast_conn["w_shared_kcabp"],
        fast_conn["kcgd_pre_p"], fast_conn["kcgd_pre_i"], fast_conn["kcgd_pre_w"],
        fast_conn["kcabp_pre_p"], fast_conn["kcabp_pre_i"], fast_conn["kcabp_pre_w"],
        fast_conn["gap_g_p"], fast_conn["gap_g_i"], fast_conn["gap_g_w"],
        fast_conn["gap_a_p"], fast_conn["gap_a_i"], fast_conn["gap_a_w"],
        fast_conn["kcgd_to_dpm_w0"], fast_conn["kcgd_to_dpm_w1"], fast_conn["dpm_to_kcgd_w0"], fast_conn["dpm_to_kcgd_w1"],
        fast_conn["kcabp_to_dpm_w0"], fast_conn["kcabp_to_dpm_w1"], fast_conn["dpm_to_kcabp_w0"], fast_conn["dpm_to_kcabp_w1"],
        fast_conn["kcgd_dan_ppl1"], fast_conn["kcgd_dan_pam"], fast_conn["kcabp_dan_ppl1"], fast_conn["kcabp_dan_pam"],
        fast_conn["m17_m17_in_p"], fast_conn["m17_m17_in_i"], fast_conn["m17_m17_in_w"],
        fast_conn["m17_fbn6_in_p"], fast_conn["m17_fbn6_in_i"], fast_conn["m17_fbn6_in_w"],
        fast_conn["fbn8_fbn6_in_p"], fast_conn["fbn8_fbn6_in_i"], fast_conn["fbn8_fbn6_in_w"],
        fast_conn["fbn8_dan_pam"], fast_conn["fbn8_dan_ppl1"], fast_conn["m17_pam_w"], fast_conn["m17_ppl1_w"],
        fast_conn["m17_fb_pre_p"], fast_conn["m17_fb_pre_i"], fast_conn["m17_fb_pre_w"],
        fast_conn["fb_col_pre_p"], fast_conn["fb_col_pre_i"], fast_conn["fb_col_pre_w"],
        fast_conn["col_col_pre_p"], fast_conn["col_col_pre_i"], fast_conn["col_col_pre_w"],
        fast_conn["col_p3_pre_p"], fast_conn["col_p3_pre_i"], fast_conn["col_p3_pre_w"],
        fast_conn["fb_p3_pre_p"], fast_conn["fb_p3_pre_i"], fast_conn["fb_p3_pre_w"],
        fast_conn["p3_p3_pre_p"], fast_conn["p3_p3_pre_i"], fast_conn["p3_p3_pre_w"],
        fast_conn["p3_dn6_pre_p"], fast_conn["p3_dn6_pre_i"], fast_conn["p3_dn6_pre_w"],
        fast_conn["p3_lal18_pre_p"], fast_conn["p3_lal18_pre_i"], fast_conn["p3_lal18_pre_w"],
        ge_epg_p3_const, ge_col_rest,
        fast_conn["lal_dn_in_p"], fast_conn["lal_dn_in_i"], fast_conn["lal_dn_in_w"],
        fast_conn["lal_mb_in_p"], fast_conn["lal_mb_in_i"], fast_conn["lal_mb_in_w"],
        fast_conn["lal_in_in_p"], fast_conn["lal_in_in_i"], fast_conn["lal_in_in_w"],
        fast_conn["lal_in_dn_p"], fast_conn["lal_in_dn_i"], fast_conn["lal_in_dn_w"],
        fast_conn["lal_rl_in"], fast_conn["lal_dn_dn"],
        bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
        np.array([cfg["aud_gains"][ua // 6] for ua in range(n_aud)], dtype=np.float32),
        prep["t_flat"], prep["starts"],
        prep["ln_s_flat"], prep["ln_e_flat"], prep["ln_idx"],
        prep["win_arr"], prep["util_arr"], prep["ln_win_arr"],
        is_global, np.float32(eff_rate),
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
        np.float32(cfg["g_vpn_drive_ns"]), np.float32(math.exp(-dt / float(cfg["tau_vpn_ad_s"]))),
        np.float32(cfg["g_vpn_ad"]), np.float32(cfg["kc_syn_scale"]),
        np.float32(cfg["g_kcabp_drive_ns"]), np.float32(float(cfg["g_kc_kc_ns"]) * kc_kc_scale),
        np.float32(float(cfg["g_kcabp_rec_ns"]) * kcabp_scale), np.float32(kcabp_scale),
        np.float32(float(cfg["g_dpm_to_kc_ns"]) * dpm_scale), np.float32(float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale),
        np.float32(float(cfg["g_dpm_to_apl"]) * dpm_scale), np.float32(float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale), np.float32(dpm_scale),
        np.float32(float(cfg["g_gap_kcgd_ns"]) * gap_scale), np.float32(float(cfg["g_gap_kcabp_ns"]) * gap_scale),
        np.float32(float(cfg["g_gap_apl_dpm_ns"]) * gap_scale),
        np.float32(cfg["g_kc_to_apl_ns"]), np.float32(1.0 / float(cfg["c_apl_pf"])), np.float32(cfg["g_l_apl_ns"]),
        np.float32(cfg["g_kc_to_dpm_coba_ns"]), np.float32(1.0 / float(cfg["c_dpm_pf"])), np.float32(cfg["g_l_dpm_ns"]),
        np.float32(float(cfg["g_bar_a_kc_ns"]) * shaker_scale), np.float32(float(cfg["g_bar_a_dn_ns"]) * shaker_scale),
        np.float32(math.exp(-dt_kc / tau_m_a)), np.float32(math.exp(-1.0 / tau_m_a)),
        np.float32(math.exp(-dt_kc / tau_h_a)), np.float32(math.exp(-1.0 / tau_h_a)),
        np.float32(cac_scale), np.float32(math.exp(-dt_kc / float(cfg["cac_tau_m_ms"]))),
        np.float32(cfg["e_ca_mv"]), np.float32(cfg["v_ap_peak_mv"]), np.float32(float(cfg["cac_ca_per_mv_ms"]) * dt_kc),
        sub_kc, np.float32(dt_kc),
        np.float32(math.pow(float(kc_coeffs[KC_Q_SFA]), dt_kc)), np.float32(math.exp(-dt_kc / float(cfg["tau_ca_ms"]))),
        np.float32(cfg["g_aud_drive_ns"]), np.float32(math.exp(-0.001 / float(cfg["tau_aud_ad_s"]))),
        np.float32(cfg["g_aud_ad"]), np.float32(cfg["aud_syn_scale"]), np.float32(prep["eff_audio_scale"]),
        np.float32(cfg["g_aud_mbon_exc_ns"]), np.float32(cfg["g_aud_mbon_inh_ns"]),
        np.float32(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float32),
        np.float32(math.exp(-dt / float(cfg.get("tau_dn_ad_s", 0.25)))), np.float32(cfg["g_vpn_dn_drive_ns"]), np.float32(cfg["g_vis_dn_ns"]),
        np.float32(math.exp(-1.0 / 25.0)), np.float32(math.exp(-1.0 / 150.0)), np.float32(math.exp(-0.001 / 2.0)),
        np.float32(float(cfg["k_ca"]) ** 2), np.float32(math.exp(-5.0 / float(cfg["tau_cam_prime_ms"]))),
        np.float32(1.0 - math.exp(-5.0 / 10.0)), np.float32(math.exp(-5.0 / float(cfg["tau_tag_ms"]))),
        np.float32(math.exp(-5.0 / tau_tap)), np.float32(math.exp(-5.0 / float(cfg["tau_cap_wait_ms"]))),
        np.float32(math.exp(-dt / float(cfg["gda_damped_tau_rate_s"]))),
        np.float32(math.exp(-1.0 / float(cfg["tau_syn_ms"]))), np.float32(math.exp(-1.0 / float(cfg["cx_tau_syn_ms"]))),
        np.float32(cfg["g_mbon_base_ns"]), np.float32(cfg["g_ab_base_ns"]),
        np.float32(cfg["g_kc_mbon_exc_ns"]), np.float32(cfg["g_kc_mbon_inh_ns"]),
        np.float32(cfg["g_kcabp_ab_exc_ns"]), np.float32(cfg["g_kcabp_ab_inh_ns"]), np.float32(cfg["g_kcabp_mbon11_ns"]),
        np.float32(cfg["g_m2m_ns"]), np.float32(cfg["g_ab_m2m_ns"]),
        np.float32(cfg["g_fbn_base_ns"]), np.float32(cfg["g_m17_fbn_ns"]), np.float32(cfg["g_fbn_fbn_ns"]), np.float32(cfg["fbn_dan_scale"]),
        n_dan_pool, np.float32(cfg["g_pace_dan_ns"]), np.float32(cfg["g_dan_bg_ns"]),
        np.float32(math.exp(-1.0 / float(cfg["tau_dan_syn_ms"]))), np.float32(math.exp(-1.0 / float(cfg["tau_us_ms"]))),
        np.float32(cfg["g_m11_to_ppl1_ns"]), np.float32(cfg["g_m17_to_dan_ns"]),
        np.float32(cfg["g_fbn_to_dan_ns"]), np.float32(cfg["g_kc_to_dan_ns"]), np.float32(cfg["g_dan_to_dan_ns"]),
        np.float32(da_u0), np.float32(math.exp(-1.0 / float(cfg["tau_da_fac_ms"]))),
        np.float32(math.exp(-1.0 / float(cfg["tau_da_rec_ms"]))), np.float32(gamma_da_max_uM),
        np.float32(ddat_scale), np.float32(ddat_vmax_uM_s), np.float32(ddat_km_uM), np.float32(ddat_k_diff_s),
        np.float32(cfg["g_m20_base_ns"]), np.float32(cfg["g_mbon05L_to_m20_ns"]),
        np.float32(cfg["g_mbon05R_to_m20_ns"]), np.float32(cfg["g_mbon09L_to_m20_ns"]),
        np.float32(cfg["g_lal_base_ns"]), np.float32(cfg["g_mbon32L_to_lal_ns"]),
        np.float32(cfg["g_mbon32R_to_lal_ns"]), np.float32(cfg["g_mbon27L_to_lal_ns"]),
        np.float32(cfg["g_dn0_base_ns"]), np.float32(cfg["g_m20_to_dn0_ns"]),
        np.float32(cfg["g_dn1_base_ns"]), np.float32(cfg["g_mbon35L_to_dn1_ns"]), np.float32(cfg["g_mbon09R_to_dn1_ns"]),
        np.float32(cfg["g_dn2_base_ns"]), np.float32(cfg["g_mbon27L_to_dn2_ns"]),
        np.float32(cfg["g_mbon27R_to_dn2_ns"]), np.float32(cfg["g_mbon32L_to_dn2_ns"]),
        np.float32(cfg["g_dn3_base_ns"]), np.float32(cfg["g_lal_to_dn3_ns"]), np.float32(cfg["g_mbon32L_to_dn3_ns"]),
        np.float32(cfg["g_bg_exc_ns"]), np.float32(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]), int(cfg["gda_cd_frames"]),
        bool(cfg["enable_cx_pfl3"]),
        np.float32(cfg["g_fb_base_ns"]), np.float32(cfg["g_m17_to_fb_ns"]), np.float32(cfg["g_fb_to_col_ns"]),
        np.float32(cfg["g_col_base_ns"]), np.float32(cfg["g_col_to_col_ns"]),
        np.float32(cfg["g_col_to_pfl3_ns"]), np.float32(cfg["g_fb_to_pfl3_ns"]), np.float32(cfg["g_pfl3_to_pfl3_ns"]),
        np.float32(cfg["g_pfl3_base_ns"]), np.float32(cfg["g_pfl3_to_dn_ns"]), np.float32(cfg["g_pfl3_to_lal_ns"]),
        _W_SLOW_L_F32, _W_SLOW_R_F32, _W_SLOW_AB_F32,
        np.float32(COBA_VNC_PARAMS["x_on"]), np.float32(COBA_VNC_PARAMS["x_off"]), min_rel, n_aud,
        np.float32(cfg["gda_k_vis_target"]), np.float32(cfg["gda_damped_eta_h_syn"]),
        np.float32(cfg["gda_h_syn_min"]), np.float32(cfg["gda_h_syn_max"]),
        np.float32(1.0 - math.exp(-dt / float(cfg["gda_tau_p_s"]))), np.float32(cfg["cost"]),
        np.float32(cfg["gda_omission_drive"] if is_global else cfg["omission_drive"]),
        np.float32(cfg["gda_miss_drive"] if is_global else cfg["miss_drive"]),
        np.float32(cfg["c_wait"]), np.float32(cfg["k_inh"]), np.float32(cfg["g_us_exc_ns"]),
        np.float32(cfg["nos_scale"]), np.float32(math.exp(-dt / float(cfg["tau_nos_s"]))),
        np.float32(cfg["k_no_half_hz"]), np.float32(math.exp(-dt / float(cfg["tau_cgmp_s"]))),
        np.float32(cfg["k_no_opp"]), np.float32(cfg["no_ab_scale"]),
        np.float32(ec50_d1), np.float32(n1), np.float32(math.exp(-5.0 / float(cfg["tau_d1_des_ms"]))), np.float32(cfg["d1_des_frac"]),
        np.float32(ec50_d2), np.float32(math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_up_s"]))),
        np.float32(math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_dn_s"]))), np.float32(gq_basal), np.float32(cfg["dop1r2_homeo_gain"]),
        np.float32(cfg["k_rut"]), np.float32(cfg["k_basal_ac"]),
        np.float32(math.exp(-k_dunce * dt / float(cfg["tau_camp_s"]))), np.float32(k_dunce), np.float32(cfg["theta_pka"]),
        np.float32(cfg["k_5ht"]), np.float32(cfg["dpm_cons_leak"]),
        np.float32(cfg["gda_ltm_anchor_rate"] if is_global else cfg["ltm_anchor_rate"]),
        np.float32(cfg["ltm_anchor_rate_ab"]),
        np.float32(cfg["gda_homeo_rate"] if is_global else cfg["homeo_rate"]),
        np.float32(prep["w_max"]), np.float32(0.5 * prep["w_max"]),
        _TAU_CONS_L_F32, _TAU_CONS_R_F32, _TAU_CONS_AB_F32,
        pw["wpf_l"], pw["wnf_l"], pw["wps_l"], pw["wns_l"],
        pw["wpf_r"], pw["wnf_r"], pw["wps_r"], pw["wns_r"],
        pw["wpf_a"], pw["wnf_a"], pw["wps_a"], pw["wns_a"],
        pw["awpf_l"], pw["awnf_l"], pw["awps_l"], pw["awns_l"],
        pw["awpf_r"], pw["awnf_r"], pw["awps_r"], pw["awns_r"],
        pw["awpf_a"], pw["awnf_a"], pw["awps_a"], pw["awns_a"],
        pw["h_l"], pw["h_r"], pw["h_ab"],
        ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
        v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
        v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
        s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
        ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
        dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
        rcam_g, rcam_a,
        et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
        et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
        et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
        aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
        aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
        aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
        vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
        vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
        vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
        vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
        vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
        s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam, d1_des_pam, gq_pam,
        vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
        s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1, d1_des_ppl1, gq_ppl1,
        nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
        r_dn_hz, p_dn, gsp, gsn, gd1p, gd1n, d2_boost,
        vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
        vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
        vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
        ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
        g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
        vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
        vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
        g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_spikes,
        pressed, last_up, downs, ups, n_down, n_up,
        j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
        g_lc10_dn, vnc_ext_snap, dn_spikes_5x4, vnc_drive_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
    )

    for k in range(4):
        if pressed[k] == 1 and n_up[k] < max_ev:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    downs_list = [downs[k, : n_down[k]].copy() for k in range(4)]
    ups_list = [ups[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs_list[k], ups_list[k], min_rel)

    dur = max(n * 0.005, 1e-6)
    holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]
    state_out = _unpack_sparse_kc_weights(pw, fast_conn)

    out = dict(
        engine="fast_cpu",
        embodied=False,
        mode="1d_vnc",
        step_mode="5ms",
        kc_substeps_per_ms=sub_kc,
        downs=downs_list,
        ups=ups_list,
        state=state_out,
        kcgd_hz=float(si_arr[SI_KC_SP_G] / (dur * 295.0)),
        kcabp_hz=float(si_arr[SI_KC_SP_A] / (dur * 128.0)),
        aud_hz=float(si_arr[SI_AUD_SP_TOT] / (dur * n_aud)),
        dn_hz=[float(x) for x in (dn_sp_tot / dur)],
        lal_in_hz_mean=float(np.mean(in_sp_tot / dur)),
        fbn_hz=[float(x) for x in (fbn_sp_tot / dur)],
        dan_pam_hz=[float(x) for x in (pam_sp_tot / (dur * float(n_dan_pool)))],
        dan_ppl1_hz=[float(x) for x in (ppl1_sp_tot / (dur * float(n_dan_pool)))],
        da_pam_mean_uM=float(sf_arr[SF_DA_PAM_ACC] / max(n, 1)),
        da_ppl1_mean_uM=float(sf_arr[SF_DA_PPL1_ACC] / max(n, 1)),
        cgmp_mean=float(sf_arr[SF_CGMP_ACC] / max(n, 1)),
        pfl3_lr_hz=[
            float(p3_sp_tot[:12].sum()) / (12.0 * dur),
            float(p3_sp_tot[12:].sum()) / (12.0 * dur),
        ],
        fb_hz=float(fb_sp_tot.sum()) / (max(n_fb, 1) * dur),
        col_hz=float(col_sp_tot.sum()) / (max(n_col, 1) * dur),
        dpm_5ht_mean_lr=[float(sf_arr[SF_DPM_5HT_ACC_L] / max(n, 1)), float(sf_arr[SF_DPM_5HT_ACC_R] / max(n, 1))],
        mean_hold_ms=holds,
        v_min_mv=float(sf_arr[SF_V_MIN_ALL]),
        v_max_mv=float(sf_arr[SF_V_MAX_ALL]),
        wall_s=round(time.perf_counter() - t_wall0, 4),
        vnc_spikes=dict(
            in_exc=[int(vnc_spikes[k, 0]) for k in range(4)],
            in_inh=[int(vnc_spikes[k, 1]) for k in range(4)],
            mn_slow=[int(vnc_spikes[k, 2]) for k in range(4)],
            mn_fast=[int(vnc_spikes[k, 3]) for k in range(4)],
            mn_ext=[int(vnc_spikes[k, 4]) for k in range(4)],
        ),
    )
    if record_dn:
        out["dn_spikes_1ms"] = dn_spikes_1ms_out
    return out


# ---------------------------------------------------------------------------
# 3. Batched RTX 3080 CUDA Engine (`Level5V2BatchedGPU`: NVRTC + CUDAGraph)
# ---------------------------------------------------------------------------

_MAX_AUD_GPU = 24
_MAX_DAN_POOL_GPU = 8
_MAX_FB_GPU = 64
_MAX_COL_GPU = 192
_MAX_IN_GPU = 32
_N_EL_GPU = 556
_N_ER_GPU = 332
_N_EA_GPU = 273
_NECK_LEN_GPU = 6
_NMJ_LEN_GPU = 6

# Exact FCFG float32 parameter slots (0..226)
_FCFG_SCALAR_KEYS = [
    "g_lc10_dn_ns", "g_lc10_vnc_sustain", "g_l2_off_ext_ns", "tonic_hold_thresh", "tonic_ref",
    "shaker_v_half_m_mv", "shaker_k_m_mv", "shaker_v_half_h_mv", "shaker_k_h_mv",
    "cac_v_half_mv", "cac_k_mv",
    "g_vpn_drive_ns", "q_vad", "g_vpn_ad", "kc_syn_scale",
    "g_kcabp_drive_ns", "g_kc_kc_ns", "g_kcabp_rec_ns", "kcabp_scale",
    "g_dpm_to_kc_ns", "g_dpm_to_kcabp_ns", "g_dpm_to_apl", "g_dpm_to_mbon11_ns", "dpm_scale",
    "g_gap_g_ns", "g_gap_a_ns", "g_gap_ad_ns",
    "g_kc_to_apl_ns", "inv_c_apl", "g_l_apl", "g_kc_to_dpm_coba_ns", "inv_c_dpm", "g_l_dpm",
    "g_bar_a_kc_ns", "g_bar_a_dn_ns", "qm_a", "qm_a_1ms", "qh_a", "qh_a_1ms",
    "cac_scale", "qm_ca", "e_ca", "v_ap_peak", "cac_ca_dt_scale",
    "dt_kc", "q_sfa_kc", "q_ca_kc",
    "g_aud_drive_ns", "q_aad", "g_aud_ad", "aud_syn_scale", "audio_scale",
    "g_aud_mbon_exc_ns", "g_aud_mbon_inh_ns",
    "dn4_own_mix", "q_dn_ad", "g_vpn_dn_drive_ns", "g_vis_dn_ns",
    "q_dpm_m_1ms", "q_dpm_gaba_1ms", "q_dpm_5ht_1ms",
    "k_ca2", "q_cam", "a_cam_on", "q_tag", "q_tap", "q_wait",
    "q_rate", "q_syn", "q_cx_syn", "g_mbon_base_ns", "g_ab_base_ns",
    "g_kc_mbon_exc_ns", "g_kc_mbon_inh_ns",
    "g_kcabp_ab_exc_ns", "g_kcabp_ab_inh_ns", "g_kcabp_mbon11_ns",
    "g_m2m_ns", "g_ab_m2m_ns",
    "g_fbn_base_ns", "g_m17_fbn_ns", "g_fbn_fbn_ns", "fbn_dan_scale",
    "g_pace_dan_ns", "g_dan_bg_ns", "q_dan_syn", "q_us_1ms",
    "g_m11_to_ppl1_ns", "g_m17_to_dan_ns", "g_fbn_to_dan_ns", "g_kc_to_dan_ns", "g_dan_to_dan_ns",
    "da_u0", "q_fac_1ms", "q_rec_1ms", "gamma_da_max_uM",
    "ddat_scale", "ddat_vmax_uM_s", "ddat_km_uM", "ddat_k_diff_s",
    "g_m20_base_ns", "g_05L_m20_ns", "g_05R_m20_ns", "g_09L_m20_ns",
    "g_lal_base_ns", "g_32L_lal_ns", "g_32R_lal_ns", "g_27L_lal_ns",
    "g_dn0_base_ns", "g_m20_dn0_ns", "g_dn1_base_ns", "g_35L_dn1_ns", "g_09R_dn1_ns",
    "g_dn2_base_ns", "g_27L_dn2_ns", "g_27R_dn2_ns", "g_32L_dn2_ns",
    "g_dn3_base_ns", "g_lal_dn3_ns", "g_32L_dn3_ns",
    "g_bg_exc_ns", "g_bg_inh_ns",
    "g_fb_base_ns", "g_m17_fb_ns", "g_fb_col_ns", "g_col_base_ns", "g_col_col_ns",
    "g_col_p3_ns", "g_fb_p3_ns", "g_p3_p3_ns", "g_p3_base_ns", "g_p3_dn_ns", "g_p3_lal_ns",
    "x_on", "x_off", "rate",
    "gda_k_vis_target", "gda_eta_h_syn", "gda_h_min", "gda_h_max",
    "alpha_p", "cost", "omission_drive", "miss_drive",
    "c_wait", "k_inh", "g_us_exc_ns",
    "nos_scale", "q_nos", "k_no_half_hz", "q_cgmp", "k_no_opp", "no_ab_scale",
    "ec50_d1_n1", "n1", "q_des", "d1_des_frac",
    "ec50_d2", "q_gq_up", "q_gq_dn", "gq_basal", "dop1r2_homeo_gain",
    "k_rut", "k_basal_ac", "q_camp", "k_dunce", "theta_pka",
    "k_5ht", "dpm_cons_leak", "ltm_anchor_rate", "ltm_anchor_rate_ab", "homeo_rate",
    "w_max", "w_mid",
    "bg_exc_lam", "bg_inh_lam", "dan_bg_exc_lam", "dan_bg_inh_lam",
    "m0_a_el", "h0_a_el", "m0_a_rst", "h0_a_rst", "m0_ca_el", "m0_ca_rst", "m0_ca_ap",
]

_FCFG_ARRAYS = [
    ("vpn_coeffs", 11),
    ("vpn_dn_coeffs", 11),
    ("aud_vpn_coeffs", 11),
    ("kc_coeffs", 16),
    ("mbon_coba_coeffs", 14),
    ("fbn_coba_coeffs", 14),
    ("dan_coba_coeffs", 14),
    ("dn_coba_coeffs", 14),
    ("lal_coeffs", 9),
    ("in_coba_coeffs", 14),
    ("cx_coba_coeffs", 14),
    ("vnc_coeffs", 56),
    ("aud_gains", 24),
    ("dn4_scales", 4),
    ("shaping_windows_5", 5),
    ("shaping_utility_6", 6),
    ("ln_tail_windows_5", 5),
    ("tau_cons_17", 17),
    ("w_slow_17", 17),
]

_ICFG_KEYS = [
    "n_frames", "sub_kc", "n_aud", "n_dan_pool", "is_global",
    "enable_lal", "enable_cx_pfl3", "gda_cd_frames", "min_rel",
    "has_tonic4", "visual_off", "n_el", "n_er", "n_ea", "n_fb", "n_col", "n_in",
    "rng_seed_lo", "rng_seed_hi",
    "t_st0", "t_st1", "t_st2", "t_st3", "t_st4",
]

_COFF_I32_NAMES = [
    "mptr_l", "edge_u_l", "edge_m_l", "edge_kd_l",
    "mptr_r", "edge_u_r", "edge_m_r",
    "mptr_a", "edge_u_a", "edge_m_a", "edge_kd_a",
    "kcgd_in_p", "kcgd_in_i",
    "kcabp_in_p", "kcabp_in_i",
    "gap_g_p", "gap_g_i",
    "gap_a_p", "gap_a_i",
    "m17_m17_in_p", "m17_m17_in_i",
    "m17_fbn6_in_p", "m17_fbn6_in_i",
    "fbn8_fbn6_in_p", "fbn8_fbn6_in_i",
    "m17_fb_in_p", "m17_fb_in_i",
    "fb_col_in_p", "fb_col_in_i",
    "col_col_in_p", "col_col_in_i",
    "col_p3_in_p", "col_p3_in_i",
    "fb_p3_in_p", "fb_p3_in_i",
    "p3_p3_in_p", "p3_p3_in_i",
    "p3_dn6_in_p", "p3_dn6_in_i",
    "p3_lal18_in_p", "p3_lal18_in_i",
    "lal_dn_in_p", "lal_dn_in_i",
    "lal_mb_in_p", "lal_mb_in_i",
    "lal_in_in_p", "lal_in_in_i",
    "lal_in_dn_p", "lal_in_dn_i",
]

_COFF_F32_NAMES = [
    "edge_dend_l", "edge_dend_r", "edge_dend_a",
    "w_shared_kcabp", "kcgd_in_w", "kcabp_in_w", "gap_g_w", "gap_a_w",
    "kcgd_to_dpm_w0", "kcgd_to_dpm_w1", "dpm_to_kcgd_w0", "dpm_to_kcgd_w1",
    "kcabp_to_dpm_w0", "kcabp_to_dpm_w1", "dpm_to_kcabp_w0", "dpm_to_kcabp_w1",
    "kcgd_dan_ppl1", "kcgd_dan_pam", "kcabp_dan_ppl1", "kcabp_dan_pam",
    "m17_m17_in_w", "m17_fbn6_in_w", "fbn8_fbn6_in_w",
    "fbn8_dan_pam", "fbn8_dan_ppl1", "m17_pam_w", "m17_ppl1_w",
    "m17_fb_in_w", "fb_col_in_w", "col_col_in_w", "col_p3_in_w",
    "fb_p3_in_w", "p3_p3_in_w", "p3_dn6_in_w", "p3_lal18_in_w",
    "lal_dn_in_w", "lal_mb_in_w", "lal_in_in_w", "lal_in_dn_w",
    "lal_rl_in", "lal_dn_dn",
    "m17_pol",
]

_FSTATE_FIELDS = [
    ("ad", 295), ("gin", 295), ("v_vpn", 295), ("sf_vpn", 295), ("s_vpn", 295),
    ("v_g", 295), ("v_gp", 295), ("r_g", 295), ("g_sfa_g", 295), ("s_g", 295),
    ("m_ag", 295), ("h_ag", 295), ("m_cg", 295), ("ca_g", 295), ("g_exc_g", 295), ("rcam_g", 295),
    ("v_a", 128), ("v_ap", 128), ("r_a", 128), ("g_sfa_a", 128), ("s_a", 128),
    ("m_aa", 128), ("h_aa", 128), ("m_ca", 128), ("ca_a", 128), ("g_drv_a", 128), ("rcam_a", 128),
    ("s_apl", 2), ("v_apl_mv", 2), ("v_dpm_mv", 2), ("v_dpm", 2), ("s_dpm_gaba", 2), ("dpm_5ht", 2),
    ("ad_aud", _MAX_AUD_GPU), ("v_aud", _MAX_AUD_GPU), ("sf_aud", _MAX_AUD_GPU),
    ("s_aud", _MAX_AUD_GPU), ("gin_aud", _MAX_AUD_GPU),
    ("dn_ad", 4), ("dn_on", 4), ("v_vdn", 16), ("sf_vdn", 16), ("s_vdn_each", 16),
    ("g_in_vdn", 16), ("r_vis_dn_ema", 4),
    ("wpf_l", _N_EL_GPU), ("wnf_l", _N_EL_GPU), ("wps_l", _N_EL_GPU), ("wns_l", _N_EL_GPU),
    ("et_l", _N_EL_GPU), ("ew_l", _N_EL_GPU), ("cpt_l", _N_EL_GPU), ("cpw_l", _N_EL_GPU), ("cnt_l", _N_EL_GPU), ("cnw_l", _N_EL_GPU),
    ("wpf_r", _N_ER_GPU), ("wnf_r", _N_ER_GPU), ("wps_r", _N_ER_GPU), ("wns_r", _N_ER_GPU),
    ("et_r", _N_ER_GPU), ("ew_r", _N_ER_GPU), ("cpt_r", _N_ER_GPU), ("cpw_r", _N_ER_GPU), ("cnt_r", _N_ER_GPU), ("cnw_r", _N_ER_GPU),
    ("wpf_a", _N_EA_GPU), ("wnf_a", _N_EA_GPU), ("wps_a", _N_EA_GPU), ("wns_a", _N_EA_GPU),
    ("et_a", _N_EA_GPU), ("ew_a", _N_EA_GPU), ("cpt_a", _N_EA_GPU), ("cpw_a", _N_EA_GPU), ("cnt_a", _N_EA_GPU), ("cnw_a", _N_EA_GPU),
    ("awpf_17", 17 * _MAX_AUD_GPU), ("awnf_17", 17 * _MAX_AUD_GPU),
    ("awps_17", 17 * _MAX_AUD_GPU), ("awns_17", 17 * _MAX_AUD_GPU),
    ("aef_17", 17 * _MAX_AUD_GPU), ("aet_17", 17 * _MAX_AUD_GPU), ("aew_17", 17 * _MAX_AUD_GPU),
    ("acpt_17", 17 * _MAX_AUD_GPU), ("acpw_17", 17 * _MAX_AUD_GPU),
    ("acnt_17", 17 * _MAX_AUD_GPU), ("acnw_17", 17 * _MAX_AUD_GPU),
    ("h17", 17),
    ("vd_m17", 17), ("vs_m17", 17), ("ahp_m17", 17), ("s_m17", 17), ("ge_m17", 17), ("gi_m17", 17),
    ("vd_fbn6", 6), ("vs_fbn6", 6), ("ahp_fbn6", 6), ("s_fbn8", 8),
    ("vd_dan", 8 * _MAX_DAN_POOL_GPU), ("vs_dan", 8 * _MAX_DAN_POOL_GPU), ("ahp_dan", 8 * _MAX_DAN_POOL_GPU),
    ("u_ves_dan", 8 * _MAX_DAN_POOL_GPU), ("x_ves_dan", 8 * _MAX_DAN_POOL_GPU),
    ("ge_bg_dan", 8 * _MAX_DAN_POOL_GPU), ("gi_bg_dan", 8 * _MAX_DAN_POOL_GPU),
    ("c_dan", 8), ("d1_des_dan", 8), ("gq_dan", 8), ("s_dan_pool", 8), ("g_us_dan", 8), ("nos_dan", 8), ("cgmp_dan", 8),
    ("r_dn_hz", 4), ("p_dn", 4), ("gsp", 4), ("gsn", 4), ("gd1p", 4), ("gd1n", 4), ("d2_boost", 4),
    ("relay_st", 8),
    ("vd_fb", _MAX_FB_GPU), ("vs_fb", _MAX_FB_GPU), ("ahp_fb", _MAX_FB_GPU), ("s_fb", _MAX_FB_GPU),
    ("vd_col", _MAX_COL_GPU), ("vs_col", _MAX_COL_GPU), ("ahp_col", _MAX_COL_GPU), ("s_col", _MAX_COL_GPU),
    ("vd_p3", 24), ("vs_p3", 24), ("ahp_p3", 24), ("s_p3", 24),
    ("ge_epg_p3_const", 24), ("ge_col_rest", _MAX_COL_GPU),
    ("vd_in", _MAX_IN_GPU), ("vs_in", _MAX_IN_GPU), ("ahp_in", _MAX_IN_GPU), ("s_in", _MAX_IN_GPU),
    ("s_dn_in", 4), ("s_dn_dir", 4),
    ("vd_dn", 4), ("vs_dn", 4), ("ahp_dn", 4), ("m_a_dn", 4), ("h_a_dn", 4), ("s_bge", 4), ("s_bgi", 4),
    ("vnc_st", 4 * 28), ("vnc_neck", 4 * _NECK_LEN_GPU),
]

_ISTATE_FIELDS = [
    ("r_vpn", 295), ("r_aud", _MAX_AUD_GPU), ("r_vdn", 16),
    ("ref_m17", 17), ("ref_fbn6", 6), ("ref_dan", 8 * _MAX_DAN_POOL_GPU),
    ("relay_ref", 2),
    ("ref_fb", _MAX_FB_GPU), ("ref_col", _MAX_COL_GPU), ("ref_p3", 24), ("ref_in", _MAX_IN_GPU),
    ("dn_prev_sp", 4), ("ref_dn", 4),
    ("vnc_nmj_s", 4 * _NMJ_LEN_GPU), ("vnc_nmj_f", 4 * _NMJ_LEN_GPU), ("vnc_nmj_e", 4 * _NMJ_LEN_GPU),
    ("pressed", 4), ("last_up", 4), ("j_ptr", 4), ("active_ln_end", 4),
    ("any_dn_cd", 1), ("step_ms_vnc", 1),
]

_SPCNT_FIELDS = [
    ("kc_g", 1), ("kc_a", 1), ("aud", 1),
    ("dn", 4), ("mbl", 7), ("mbr", 4), ("mbab", 6),
    ("fbn", 8), ("pam", 4), ("ppl1", 4),
    ("fb", _MAX_FB_GPU), ("col", _MAX_COL_GPU), ("p3", 24), ("in_sp", _MAX_IN_GPU), ("vnc", 20),
]

_DACC_NAMES = ["v_min_all", "v_max_all", "dpm_5ht_l", "dpm_5ht_r", "da_pam_acc", "da_ppl1_acc", "cgmp_acc"]


def _build_layout(fields: list[tuple[str, int]]) -> tuple[dict[str, int], int]:
    off: dict[str, int] = {}
    cur = 0
    for name, sz in fields:
        off[name] = cur
        cur += sz
    return off, cur


_FCFG_OFF: dict[str, int] = {}
_FCFG_STRIDE: int = 0
for _k in _FCFG_SCALAR_KEYS:
    _FCFG_OFF[_k] = _FCFG_STRIDE
    _FCFG_STRIDE += 1
for _k, _sz in _FCFG_ARRAYS:
    _FCFG_OFF[_k] = _FCFG_STRIDE
    _FCFG_STRIDE += _sz

_ICFG_OFF = {k: i for i, k in enumerate(_ICFG_KEYS)}
_ICFG_STRIDE = len(_ICFG_KEYS)

_COFF_I32 = {k: i for i, k in enumerate(_COFF_I32_NAMES)}
_COFF_F32 = {k: len(_COFF_I32_NAMES) + i for i, k in enumerate(_COFF_F32_NAMES)}

_FSTATE_OFF, _FSTATE_STRIDE = _build_layout(_FSTATE_FIELDS)
_ISTATE_OFF, _ISTATE_STRIDE = _build_layout(_ISTATE_FIELDS)
_SPCNT_OFF, _SPCNT_STRIDE = _build_layout(_SPCNT_FIELDS)
_DACC_OFF = {k: i for i, k in enumerate(_DACC_NAMES)}


def _build_cuda_defines() -> str:
    lines: list[str] = []
    # Coeff indices imported directly from source modules (zero mismatch!)
    const_map = {
        "VC_INV_C": VC_INV_C, "VC_GL": VC_GL, "VC_E_EXC": VC_E_EXC, "VC_E_L": VC_E_L, "VC_E_K": VC_E_K,
        "VC_V_TH": VC_V_TH, "VC_V_RESET": VC_V_RESET, "VC_REF_STEPS": VC_REF_STEPS,
        "VC_Q_SFA": VC_Q_SFA, "VC_DG_SFA": VC_DG_SFA, "VC_Q_SYN": VC_Q_SYN,
        "KC_INV_C": KC_INV_C, "KC_GL": KC_GL, "KC_E_EXC": KC_E_EXC, "KC_E_INH": KC_E_INH,
        "KC_E_L": KC_E_L, "KC_E_K": KC_E_K, "KC_V_TH": KC_V_TH, "KC_V_RESET": KC_V_RESET,
        "KC_REF_STEPS": KC_REF_STEPS, "KC_DG_SFA": KC_DG_SFA, "KC_Q_SYN": KC_Q_SYN,
        "KC_Q_APL": KC_Q_APL, "KC_G_VPN_TO_KC": KC_G_VPN_TO_KC, "KC_G_APL_MAX": KC_G_APL_MAX, "KC_K2_APL": KC_K2_APL,
        "CC_INV_CD": CC_INV_CD, "CC_INV_CS": CC_INV_CS, "CC_GLD": CC_GLD, "CC_GLS": CC_GLS, "CC_GC": CC_GC,
        "CC_E_EXC": CC_E_EXC, "CC_E_INH": CC_E_INH, "CC_E_L": CC_E_L, "CC_E_K": CC_E_K,
        "CC_V_TH": CC_V_TH, "CC_V_RESET": CC_V_RESET, "CC_REF_STEPS": CC_REF_STEPS,
        "CC_Q_AHP": CC_Q_AHP, "CC_DG_AHP": CC_DG_AHP,
        "LC_Q_DN_IN": LC_Q_DN_IN, "LC_Q_IN_DN": LC_Q_IN_DN, "LC_Q_DN_DIR": LC_Q_DN_DIR,
        "LC_G_DN_IN": LC_G_DN_IN, "LC_G_MB_IN": LC_G_MB_IN, "LC_G_RL_IN": LC_G_RL_IN,
        "LC_G_IN_IN": LC_G_IN_IN, "LC_G_IN_DN": LC_G_IN_DN, "LC_G_DN_DIR": LC_G_DN_DIR,
        "CV_V_IE": CV_V_IE, "CV_REF_IE": CV_REF_IE, "CV_S_IE": CV_S_IE,
        "CV_V_II": CV_V_II, "CV_REF_II": CV_REF_II, "CV_S_II": CV_S_II,
        "CV_V_MS": CV_V_MS, "CV_REF_MS": CV_REF_MS, "CV_CA_S": CV_CA_S, "CV_F_S": CV_F_S, "CV_U_S": CV_U_S, "CV_X_S": CV_X_S,
        "CV_V_MF": CV_V_MF, "CV_REF_MF": CV_REF_MF, "CV_CA_F": CV_CA_F, "CV_F_F": CV_F_F, "CV_U_F": CV_U_F, "CV_X_F": CV_X_F,
        "CV_V_ME": CV_V_ME, "CV_REF_ME": CV_REF_ME, "CV_CA_E": CV_CA_E, "CV_F_E": CV_F_E, "CV_U_E": CV_U_E, "CV_X_E": CV_X_E,
        "CV_S_DN": CV_S_DN, "CV_X_JOINT": CV_X_JOINT, "CV_FECO_POS": CV_FECO_POS, "CV_FECO_VEL": CV_FECO_VEL,
        "VCF_E_EXC": VCF_E_EXC, "VCF_E_INH": VCF_E_INH, "VCF_E_L": VCF_E_L, "VCF_V_RESET": VCF_V_RESET,
        "VCF_NECK_DELAY": VCF_NECK_DELAY, "VCF_NMJ_DELAY": VCF_NMJ_DELAY,
        "VCF_INV_C_IN": VCF_INV_C_IN, "VCF_GL_IN": VCF_GL_IN, "VCF_Q_DN": VCF_Q_DN,
        "VCF_VTH_IE": VCF_VTH_IE, "VCF_VTH_II": VCF_VTH_II, "VCF_IN_REF": VCF_IN_REF,
        "VCF_G_DN_IE": VCF_G_DN_IE, "VCF_G_DN_II": VCF_G_DN_II, "VCF_Q_PE": VCF_Q_PE, "VCF_Q_PI": VCF_Q_PI,
        "VCF_INV_C_S": VCF_INV_C_S, "VCF_GL_S": VCF_GL_S, "VCF_VTH_S": VCF_VTH_S, "VCF_REF_S": VCF_REF_S, "VCF_G_IE_S": VCF_G_IE_S,
        "VCF_INV_C_F": VCF_INV_C_F, "VCF_GL_F": VCF_GL_F, "VCF_VTH_F": VCF_VTH_F, "VCF_REF_F": VCF_REF_F, "VCF_G_IE_F": VCF_G_IE_F,
        "VCF_INV_C_E": VCF_INV_C_E, "VCF_GL_E": VCF_GL_E, "VCF_VTH_E": VCF_VTH_E, "VCF_REF_E": VCF_REF_E,
        "VCF_G_EXT_TONIC": VCF_G_EXT_TONIC, "VCF_G_II_EXT": VCF_G_II_EXT, "VCF_G_FP_EXT": VCF_G_FP_EXT,
        "VCF_G_FV_EXT": VCF_G_FV_EXT, "VCF_G_FP_II": VCF_G_FP_II, "VCF_A_FECO": VCF_A_FECO,
        "VCF_EXT_ENABLED": VCF_EXT_ENABLED, "VCF_FECO_ENABLED": VCF_FECO_ENABLED,
        "VCF_U0_S": VCF_U0_S, "VCF_Q_FAC_S": VCF_Q_FAC_S, "VCF_Q_REC_S": VCF_Q_REC_S,
        "VCF_U0_F": VCF_U0_F, "VCF_Q_FAC_F": VCF_Q_FAC_F, "VCF_Q_REC_F": VCF_Q_REC_F,
        "VCF_U0_E": VCF_U0_E, "VCF_Q_FAC_E": VCF_Q_FAC_E, "VCF_Q_REC_E": VCF_Q_REC_E,
        "VCF_Q_CA_S": VCF_Q_CA_S, "VCF_A_F_S": VCF_A_F_S, "VCF_K_F_S": VCF_K_F_S,
        "VCF_Q_CA_F": VCF_Q_CA_F, "VCF_A_F_F": VCF_A_F_F, "VCF_K_F_F": VCF_K_F_F,
        "VCF_Q_CA_E": VCF_Q_CA_E, "VCF_A_F_E": VCF_A_F_E, "VCF_K_F_E": VCF_K_F_E,
        "MAX_AUD": _MAX_AUD_GPU, "MAX_DAN_POOL": _MAX_DAN_POOL_GPU,
        "MAX_FB": _MAX_FB_GPU, "MAX_COL": _MAX_COL_GPU, "MAX_IN": _MAX_IN_GPU,
        "NECK_LEN": _NECK_LEN_GPU, "NMJ_LEN": _NMJ_LEN_GPU,
        "FCFG_STRIDE": _FCFG_STRIDE, "ICFG_STRIDE": _ICFG_STRIDE,
        "FSTATE_STRIDE": _FSTATE_STRIDE, "ISTATE_STRIDE": _ISTATE_STRIDE,
        "SPCNT_STRIDE": _SPCNT_STRIDE,
    }
    for k, v in const_map.items():
        lines.append(f"#define {k} {int(v)}")
    for k, v in _FCFG_OFF.items():
        lines.append(f"#define FC_{k} {v}")
    for k, v in _ICFG_OFF.items():
        lines.append(f"#define IC_{k} {v}")
    for k, v in _COFF_I32.items():
        lines.append(f"#define OI_{k} {v}")
    for k, v in _COFF_F32.items():
        lines.append(f"#define OF_{k} {v}")
    for k, v in _FSTATE_OFF.items():
        lines.append(f"#define FS_{k} {v}")
    for k, v in _ISTATE_OFF.items():
        lines.append(f"#define IS_{k} {v}")
    for k, v in _SPCNT_OFF.items():
        lines.append(f"#define SP_{k} {v}")
    for k, v in _DACC_OFF.items():
        lines.append(f"#define DA_{k} {v}")
    return "\n".join(lines) + "\n"


_V2_CUDA_BODY = r"""
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float poisson_knuth(unsigned long long seed, int frame, int chan, float lam) {
    if (lam <= 0.0f) return 0.0f;
    unsigned long long st = seed * 0x9e3779b97f4a7c15ULL
        ^ ((unsigned long long)(frame + 1) * 0xbf58476d1ce4e5b9ULL)
        ^ ((unsigned long long)(chan + 17) * 0x94d049bb133111ebULL);
    if (lam <= 15.0f) {
        float L = expf(-lam);
        int k = 0;
        float p = 1.0f;
        do {
            k++;
            st = splitmix64(st);
            float u = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
            p *= u;
        } while (p > L && k < 64);
        return (float)(k - 1);
    }
    st = splitmix64(st);
    float u1 = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
    st = splitmix64(st);
    float u2 = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    float v = floorf(lam + sqrtf(lam) * z + 0.5f);
    return v > 0.0f ? v : 0.0f;
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i(int v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void block_reduce_sum2(float v0, float v1, float* r0, float* r1, int tid, float* out0, float* out1) {
    v0 = warp_reduce_sum_f(v0);
    v1 = warp_reduce_sum_f(v1);
    if ((tid & 31) == 0) { r0[tid >> 5] = v0; r1[tid >> 5] = v1; }
    __syncthreads();
    if (tid < 32) {
        float s0 = (tid < 8) ? r0[tid] : 0.0f;
        float s1 = (tid < 8) ? r1[tid] : 0.0f;
        s0 += __shfl_down_sync(0xffffffffu, s0, 4);
        s0 += __shfl_down_sync(0xffffffffu, s0, 2);
        s0 += __shfl_down_sync(0xffffffffu, s0, 1);
        s1 += __shfl_down_sync(0xffffffffu, s1, 4);
        s1 += __shfl_down_sync(0xffffffffu, s1, 2);
        s1 += __shfl_down_sync(0xffffffffu, s1, 1);
        if (tid == 0) { r0[0] = s0; r1[0] = s1; }
    }
    __syncthreads();
    *out0 = r0[0];
    *out1 = r1[0];
}

__device__ __forceinline__ int block_reduce_sum_i(int v, float* r0, int tid) {
    v = warp_reduce_sum_i(v);
    if ((tid & 31) == 0) ((int*)r0)[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        int sv = (tid < 8) ? ((int*)r0)[tid] : 0;
        sv += __shfl_down_sync(0xffffffffu, sv, 4);
        sv += __shfl_down_sync(0xffffffffu, sv, 2);
        sv += __shfl_down_sync(0xffffffffu, sv, 1);
        if (tid == 0) ((int*)r0)[0] = sv;
    }
    __syncthreads();
    return ((int*)r0)[0];
}

__device__ __forceinline__ void coba_2c_dev(
    float v_d, float v_s, float g_ahp, int ref, float g_d_exc, float g_d_inh,
    float inv_cd, float inv_cs, float gld, float gls, float gc,
    float e_exc, float e_inh, float e_l, float e_k, float v_th, float v_reset,
    int ref_steps, float q_ahp, float dg_ahp,
    float* ov_d, float* ov_s, float* og_ahp, int* oref, int* osp
) {
    float ge_d = g_d_exc > 0.0f ? g_d_exc : 0.0f;
    float gi_d = g_d_inh > 0.0f ? g_d_inh : 0.0f;
    float g_ahp_n = q_ahp * g_ahp;
    if (ref > 0) {
        float gd = gld + ge_d + gi_d + gc;
        float id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh + gc * v_reset;
        float vd_inf = id_tot / gd;
        *ov_d = vd_inf + (v_d - vd_inf) * expf(-inv_cd * gd);
        *ov_s = v_reset;
        *og_ahp = g_ahp_n;
        *oref = ref - 1;
        *osp = 0;
    } else {
        float gd = gld + ge_d + gi_d + gc;
        float id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh;
        float gs = gls + g_ahp_n + gc;
        float is_tot = gls * e_l + g_ahp_n * e_k;
        float a11 = 1.0f + inv_cd * gd;
        float a12 = -inv_cd * gc;
        float a21 = -inv_cs * gc;
        float a22 = 1.0f + inv_cs * gs;
        float rhs_d = v_d + inv_cd * id_tot;
        float rhs_s = v_s + inv_cs * is_tot;
        float det = a11 * a22 - a12 * a21;
        float v_d_n = (a22 * rhs_d - a12 * rhs_s) / det;
        float v_s_n = (-a21 * rhs_d + a11 * rhs_s) / det;
        *ov_d = v_d_n;
        if (v_s_n >= v_th) {
            *ov_s = v_reset;
            *oref = ref_steps;
            *og_ahp = g_ahp_n + dg_ahp;
            *osp = 1;
        } else {
            *ov_s = v_s_n;
            *oref = 0;
            *og_ahp = g_ahp_n;
            *osp = 0;
        }
    }
}

__device__ __forceinline__ void coba_lif_dev(
    float v, int ref, float inv_c, float gl, float ge, float gi,
    float e_exc, float e_inh, float e_l, float v_th, float v_reset, int ref_steps,
    float* ov, int* oref, int* osp
) {
    if (ref > 0) {
        *ov = v_reset; *oref = ref - 1; *osp = 0;
        return;
    }
    float ge_p = ge > 0.0f ? ge : 0.0f;
    float gi_p = gi > 0.0f ? gi : 0.0f;
    float gtot = gl + ge_p + gi_p;
    float vinf = (gl * e_l + ge_p * e_exc + gi_p * e_inh) / gtot;
    float vn = vinf + (v - vinf) * expf(-inv_c * gtot);
    if (vn >= v_th) {
        *ov = v_reset; *oref = ref_steps; *osp = 1;
    } else {
        *ov = vn; *oref = 0; *osp = 0;
    }
}

__device__ __forceinline__ int judge_shaping_dev(float delta, const float* win5) {
    float ad = delta >= 0.0f ? delta : -delta;
    for (int i = 0; i < 5; ++i) {
        if (ad <= win5[i]) return i;
    }
    if (ad <= win5[4] + 37.0f) return 5;
    return -1;
}

extern "C"
__global__ __launch_bounds__(256) void v2_gpu_chunk_kernel(
    const int* __restrict__ ci32,
    const float* __restrict__ cf32,
    const int* __restrict__ coff,
    float* __restrict__ all_fstate,
    int* __restrict__ all_istate,
    double* __restrict__ all_dacc,
    long long* __restrict__ all_spcnt,
    const float* __restrict__ all_fcfg,
    const int* __restrict__ all_icfg,
    const int* __restrict__ all_targets,
    const int* __restrict__ all_target_ln_end,
    const float* __restrict__ in_kc_l,
    const float* __restrict__ in_kc_r,
    const float* __restrict__ in_dn4,
    const float* __restrict__ in_tonic4,
    const float* __restrict__ in_aud,
    unsigned char* __restrict__ out_ev,
    const int* __restrict__ chunk_meta,
    int max_t_flat,
    int chunk_len
) {
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    float* fs = all_fstate + (size_t)b * FSTATE_STRIDE;
    int* is = all_istate + (size_t)b * ISTATE_STRIDE;
    double* dacc = all_dacc + (size_t)b * 7;
    long long* spcnt = all_spcnt + (size_t)b * SPCNT_STRIDE;
    const float* fc = all_fcfg + (size_t)b * FCFG_STRIDE;
    const int* ic = all_icfg + (size_t)b * ICFG_STRIDE;
    const int* tgt_b = all_targets + (size_t)b * max_t_flat;
    const int* tln_b = all_target_ln_end + (size_t)b * max_t_flat;

    const int f_start = chunk_meta[0];
    const int cur_len = chunk_meta[1];
    const int cf_off = chunk_meta[2];
    const int cf_count = chunk_meta[3];

    const int n_frames_b = ic[IC_n_frames];
    const int sub_kc = ic[IC_sub_kc];
    const int n_aud = ic[IC_n_aud];
    const int n_dan_pool = ic[IC_n_dan_pool];
    const int is_global = ic[IC_is_global];
    const int enable_lal = ic[IC_enable_lal];
    const int enable_cx_pfl3 = ic[IC_enable_cx_pfl3];
    const int gda_cd_frames = ic[IC_gda_cd_frames];
    const int min_rel = ic[IC_min_rel];
    const int has_tonic4 = ic[IC_has_tonic4];
    const int visual_off = ic[IC_visual_off];
    const int n_el = ic[IC_n_el];
    const int n_er = ic[IC_n_er];
    const int n_ea = ic[IC_n_ea];
    const int n_fb = ic[IC_n_fb];
    const int n_col = ic[IC_n_col];
    const int n_in = ic[IC_n_in];
    const unsigned long long rng_seed = ((unsigned long long)(unsigned int)ic[IC_rng_seed_hi] << 32)
                                      | (unsigned long long)(unsigned int)ic[IC_rng_seed_lo];

    // Static connectome pointers
    const int* mptr_l = ci32 + coff[OI_mptr_l];
    const int* edge_u_l = ci32 + coff[OI_edge_u_l];
    const int* edge_m_l = ci32 + coff[OI_edge_m_l];
    const int* edge_kd_l = ci32 + coff[OI_edge_kd_l];
    const int* mptr_r = ci32 + coff[OI_mptr_r];
    const int* edge_u_r = ci32 + coff[OI_edge_u_r];
    const int* edge_m_r = ci32 + coff[OI_edge_m_r];
    const int* mptr_a = ci32 + coff[OI_mptr_a];
    const int* edge_u_a = ci32 + coff[OI_edge_u_a];
    const int* edge_m_a = ci32 + coff[OI_edge_m_a];
    const int* edge_kd_a = ci32 + coff[OI_edge_kd_a];

    const int* kcgd_in_p = ci32 + coff[OI_kcgd_in_p];
    const int* kcgd_in_i = ci32 + coff[OI_kcgd_in_i];
    const int* kcabp_in_p = ci32 + coff[OI_kcabp_in_p];
    const int* kcabp_in_i = ci32 + coff[OI_kcabp_in_i];
    const int* gap_g_p = ci32 + coff[OI_gap_g_p];
    const int* gap_g_i = ci32 + coff[OI_gap_g_i];
    const int* gap_a_p = ci32 + coff[OI_gap_a_p];
    const int* gap_a_i = ci32 + coff[OI_gap_a_i];

    const int* m17_m17_in_p = ci32 + coff[OI_m17_m17_in_p];
    const int* m17_m17_in_i = ci32 + coff[OI_m17_m17_in_i];
    const int* m17_fbn6_in_p = ci32 + coff[OI_m17_fbn6_in_p];
    const int* m17_fbn6_in_i = ci32 + coff[OI_m17_fbn6_in_i];
    const int* fbn8_fbn6_in_p = ci32 + coff[OI_fbn8_fbn6_in_p];
    const int* fbn8_fbn6_in_i = ci32 + coff[OI_fbn8_fbn6_in_i];

    const int* m17_fb_in_p = ci32 + coff[OI_m17_fb_in_p];
    const int* m17_fb_in_i = ci32 + coff[OI_m17_fb_in_i];
    const int* fb_col_in_p = ci32 + coff[OI_fb_col_in_p];
    const int* fb_col_in_i = ci32 + coff[OI_fb_col_in_i];
    const int* col_col_in_p = ci32 + coff[OI_col_col_in_p];
    const int* col_col_in_i = ci32 + coff[OI_col_col_in_i];
    const int* col_p3_in_p = ci32 + coff[OI_col_p3_in_p];
    const int* col_p3_in_i = ci32 + coff[OI_col_p3_in_i];
    const int* fb_p3_in_p = ci32 + coff[OI_fb_p3_in_p];
    const int* fb_p3_in_i = ci32 + coff[OI_fb_p3_in_i];
    const int* p3_p3_in_p = ci32 + coff[OI_p3_p3_in_p];
    const int* p3_p3_in_i = ci32 + coff[OI_p3_p3_in_i];
    const int* p3_dn6_in_p = ci32 + coff[OI_p3_dn6_in_p];
    const int* p3_dn6_in_i = ci32 + coff[OI_p3_dn6_in_i];
    const int* p3_lal18_in_p = ci32 + coff[OI_p3_lal18_in_p];
    const int* p3_lal18_in_i = ci32 + coff[OI_p3_lal18_in_i];

    const int* lal_dn_in_p = ci32 + coff[OI_lal_dn_in_p];
    const int* lal_dn_in_i = ci32 + coff[OI_lal_dn_in_i];
    const int* lal_mb_in_p = ci32 + coff[OI_lal_mb_in_p];
    const int* lal_mb_in_i = ci32 + coff[OI_lal_mb_in_i];
    const int* lal_in_in_p = ci32 + coff[OI_lal_in_in_p];
    const int* lal_in_in_i = ci32 + coff[OI_lal_in_in_i];
    const int* lal_in_dn_p = ci32 + coff[OI_lal_in_dn_p];
    const int* lal_in_dn_i = ci32 + coff[OI_lal_in_dn_i];

    const float* edge_dend_l = cf32 + coff[OF_edge_dend_l];
    const float* edge_dend_r = cf32 + coff[OF_edge_dend_r];
    const float* edge_dend_a = cf32 + coff[OF_edge_dend_a];
    const float* w_shared_kcabp = cf32 + coff[OF_w_shared_kcabp];
    const float* kcgd_in_w = cf32 + coff[OF_kcgd_in_w];
    const float* kcabp_in_w = cf32 + coff[OF_kcabp_in_w];
    const float* gap_g_w = cf32 + coff[OF_gap_g_w];
    const float* gap_a_w = cf32 + coff[OF_gap_a_w];

    const float* kcgd_to_dpm_w0 = cf32 + coff[OF_kcgd_to_dpm_w0];
    const float* kcgd_to_dpm_w1 = cf32 + coff[OF_kcgd_to_dpm_w1];
    const float* dpm_to_kcgd_w0 = cf32 + coff[OF_dpm_to_kcgd_w0];
    const float* dpm_to_kcgd_w1 = cf32 + coff[OF_dpm_to_kcgd_w1];
    const float* kcabp_to_dpm_w0 = cf32 + coff[OF_kcabp_to_dpm_w0];
    const float* kcabp_to_dpm_w1 = cf32 + coff[OF_kcabp_to_dpm_w1];
    const float* dpm_to_kcabp_w0 = cf32 + coff[OF_dpm_to_kcabp_w0];
    const float* dpm_to_kcabp_w1 = cf32 + coff[OF_dpm_to_kcabp_w1];
    const float* kcgd_dan_ppl1 = cf32 + coff[OF_kcgd_dan_ppl1];
    const float* kcgd_dan_pam = cf32 + coff[OF_kcgd_dan_pam];
    const float* kcabp_dan_ppl1 = cf32 + coff[OF_kcabp_dan_ppl1];
    const float* kcabp_dan_pam = cf32 + coff[OF_kcabp_dan_pam];

    const float* m17_m17_in_w = cf32 + coff[OF_m17_m17_in_w];
    const float* m17_fbn6_in_w = cf32 + coff[OF_m17_fbn6_in_w];
    const float* fbn8_fbn6_in_w = cf32 + coff[OF_fbn8_fbn6_in_w];
    const float* fbn8_dan_pam = cf32 + coff[OF_fbn8_dan_pam];
    const float* fbn8_dan_ppl1 = cf32 + coff[OF_fbn8_dan_ppl1];
    const float* m17_pam_w = cf32 + coff[OF_m17_pam_w];
    const float* m17_ppl1_w = cf32 + coff[OF_m17_ppl1_w];

    const float* m17_fb_in_w = cf32 + coff[OF_m17_fb_in_w];
    const float* fb_col_in_w = cf32 + coff[OF_fb_col_in_w];
    const float* col_col_in_w = cf32 + coff[OF_col_col_in_w];
    const float* col_p3_in_w = cf32 + coff[OF_col_p3_in_w];
    const float* fb_p3_in_w = cf32 + coff[OF_fb_p3_in_w];
    const float* p3_p3_in_w = cf32 + coff[OF_p3_p3_in_w];
    const float* p3_dn6_in_w = cf32 + coff[OF_p3_dn6_in_w];
    const float* p3_lal18_in_w = cf32 + coff[OF_p3_lal18_in_w];

    const float* lal_dn_in_w = cf32 + coff[OF_lal_dn_in_w];
    const float* lal_mb_in_w = cf32 + coff[OF_lal_mb_in_w];
    const float* lal_in_in_w = cf32 + coff[OF_lal_in_in_w];
    const float* lal_in_dn_w = cf32 + coff[OF_lal_in_dn_w];
    const float* lal_rl_in = cf32 + coff[OF_lal_rl_in];
    const float* lal_dn_dn = cf32 + coff[OF_lal_dn_dn];
    const float* m17_pol = cf32 + coff[OF_m17_pol];

    // Shared fast memory per fly (~14 KB)
    __shared__ float s_vpn[295];
    __shared__ float s_g[295];
    __shared__ float v_gp[295];
    __shared__ float g_exc_g[295];
    __shared__ float s_a[128];
    __shared__ float v_ap[128];
    __shared__ float g_drv_a[128];
    __shared__ float s_fb[MAX_FB];
    __shared__ float s_fb_prev[MAX_FB];
    __shared__ float s_col[MAX_COL];
    __shared__ float s_col_prev[MAX_COL];
    __shared__ float s_p3[24];
    __shared__ float s_p3_prev[24];
    __shared__ float s_in[MAX_IN];
    __shared__ float s_in_prev[MAX_IN];
    __shared__ float s17[17];
    __shared__ float ge_m17[17];
    __shared__ float gi_m17[17];
    __shared__ float s_fbn8[8];
    __shared__ float s_fbn_prev[8];
    __shared__ float s_aud[MAX_AUD];
    __shared__ float s_vdn_each[16];
    __shared__ float g_in_vdn[16];
    __shared__ float g_lal18_cx[MAX_IN];
    __shared__ float g_dn6_cx[6];
    __shared__ float s_dn_in[4];
    __shared__ float s_dn_dir[4];
    __shared__ float g_dn_exc_dir[4];
    __shared__ float g_dn_inh_lal[4];
    __shared__ float s_apl[2], v_apl_mv[2], v_dpm_mv[2], v_dpm[2], s_dpm_gaba[2], dpm_5ht[2];
    __shared__ float s_pam_pool[4], s_ppl1_pool[4], c_pam[4], c_ppl1[4], g_us_pam[4], g_us_ppl1[4];
    __shared__ float g_lc10_dn[4], vnc_drive_5x4[20], vnc_ext_snap[4], switch_val[4], emitted_k[4];
    __shared__ float bg_exc_f[4], bg_inh_f[4], dan_bg_exc_f[64], dan_bg_inh_f[64];
    __shared__ int dn_prev_sp[4], dn_fired_f[4], sp_pam_f[4], sp_ppl1_f[4];
    __shared__ int new_down_k[4], new_up_k[4];
    __shared__ float sh_ge_p, sh_gi_p, sh_ge_n, sh_gi_n, sh_m11_inh;
    __shared__ float sh_kc_dan_ppl1, sh_kc_dan_pam, sh_s_m20, sh_s_lal, sh_kc_vis_act;
    __shared__ short act_vpn_i[295];
    __shared__ float act_vpn_v[295];
    __shared__ int sh_n_act_vpn;
    __shared__ float red0[256], red1[256];

    // Load small shared vectors from global fstate/istate once at kernel start
    for (int u = tid; u < 295; u += 256) { s_vpn[u] = fs[FS_s_vpn + u]; s_g[u] = fs[FS_s_g + u]; }
    if (tid < 128) s_a[tid] = fs[FS_s_a + tid];
    if (tid < n_fb) s_fb[tid] = fs[FS_s_fb + tid];
    if (tid < n_col) s_col[tid] = fs[FS_s_col + tid];
    if (tid < 24) s_p3[tid] = fs[FS_s_p3 + tid];
    if (tid < n_in) s_in[tid] = fs[FS_s_in + tid];
    if (tid < 17) {
        s17[tid] = fs[FS_s_m17 + tid];
        ge_m17[tid] = fs[FS_ge_m17 + tid];
        gi_m17[tid] = fs[FS_gi_m17 + tid];
    }
    if (tid < 8) s_fbn8[tid] = fs[FS_s_fbn8 + tid];
    if (tid < n_aud) s_aud[tid] = fs[FS_s_aud + tid];
    if (tid < 16) { s_vdn_each[tid] = fs[FS_s_vdn_each + tid]; g_in_vdn[tid] = fs[FS_g_in_vdn + tid]; }
    if (tid < 2) {
        s_apl[tid] = fs[FS_s_apl + tid]; v_apl_mv[tid] = fs[FS_v_apl_mv + tid];
        v_dpm_mv[tid] = fs[FS_v_dpm_mv + tid]; v_dpm[tid] = fs[FS_v_dpm + tid];
        s_dpm_gaba[tid] = fs[FS_s_dpm_gaba + tid]; dpm_5ht[tid] = fs[FS_dpm_5ht + tid];
    }
    if (tid < 4) {
        s_dn_in[tid] = fs[FS_s_dn_in + tid]; s_dn_dir[tid] = fs[FS_s_dn_dir + tid];
        dn_prev_sp[tid] = is[IS_dn_prev_sp + tid];
        s_pam_pool[tid] = fs[FS_s_dan_pool + tid]; s_ppl1_pool[tid] = fs[FS_s_dan_pool + 4 + tid];
        c_pam[tid] = fs[FS_c_dan + tid]; c_ppl1[tid] = fs[FS_c_dan + 4 + tid];
        g_us_pam[tid] = fs[FS_g_us_dan + tid]; g_us_ppl1[tid] = fs[FS_g_us_dan + 4 + tid];
    }
    if (tid == 0) {
        sh_s_m20 = fs[FS_relay_st + 0];
        sh_s_lal = fs[FS_relay_st + 4];
    }
    __syncthreads();

    float v_min_th = (float)dacc[DA_v_min_all];
    float v_max_th = (float)dacc[DA_v_max_all];

    // Preload frequently used config scalars into registers
    const float f_g_vpn_drive = fc[FC_g_vpn_drive_ns], f_q_vad = fc[FC_q_vad], f_g_vpn_ad = fc[FC_g_vpn_ad];
    const float f_kc_syn_scale = fc[FC_kc_syn_scale], f_g_kcabp_drive = fc[FC_g_kcabp_drive_ns];
    const float f_g_kc_kc = fc[FC_g_kc_kc_ns], f_g_kcabp_rec = fc[FC_g_kcabp_rec_ns], f_kcabp_scale = fc[FC_kcabp_scale];
    const float f_g_dpm_kc = fc[FC_g_dpm_to_kc_ns], f_g_dpm_kcabp = fc[FC_g_dpm_to_kcabp_ns];
    const float f_g_dpm_apl = fc[FC_g_dpm_to_apl], f_g_dpm_m11 = fc[FC_g_dpm_to_mbon11_ns], f_dpm_scale = fc[FC_dpm_scale];
    const float f_g_gap_g = fc[FC_g_gap_g_ns], f_g_gap_a = fc[FC_g_gap_a_ns], f_g_gap_ad = fc[FC_g_gap_ad_ns];
    const float f_g_kc_apl = fc[FC_g_kc_to_apl_ns], f_inv_c_apl = fc[FC_inv_c_apl], f_g_l_apl = fc[FC_g_l_apl];
    const float f_g_kc_dpm = fc[FC_g_kc_to_dpm_coba_ns], f_inv_c_dpm = fc[FC_inv_c_dpm], f_g_l_dpm = fc[FC_g_l_dpm];
    const float f_g_bar_a_kc = fc[FC_g_bar_a_kc_ns], f_g_bar_a_dn = fc[FC_g_bar_a_dn_ns];
    const float f_qm_a = fc[FC_qm_a], f_qm_a_1ms = fc[FC_qm_a_1ms], f_qh_a = fc[FC_qh_a], f_qh_a_1ms = fc[FC_qh_a_1ms];
    const float f_cac_scale = fc[FC_cac_scale], f_qm_ca = fc[FC_qm_ca], f_e_ca = fc[FC_e_ca], f_v_ap_peak = fc[FC_v_ap_peak];
    const float f_cac_ca_dt = fc[FC_cac_ca_dt_scale], f_dt_kc = fc[FC_dt_kc], f_q_sfa_kc = fc[FC_q_sfa_kc], f_q_ca_kc = fc[FC_q_ca_kc];
    const float f_vhm_a = fc[FC_shaker_v_half_m_mv], f_inv_km_a = 1.0f / fc[FC_shaker_k_m_mv];
    const float f_vhh_a = fc[FC_shaker_v_half_h_mv], f_inv_kh_a = 1.0f / fc[FC_shaker_k_h_mv];
    const float f_vhca = fc[FC_cac_v_half_mv], f_inv_kca = 1.0f / fc[FC_cac_k_mv];
    const float f_m0_a_el = fc[FC_m0_a_el], f_h0_a_el = fc[FC_h0_a_el], f_m0_a_rst = fc[FC_m0_a_rst], f_h0_a_rst = fc[FC_h0_a_rst];
    const float f_m0_ca_el = fc[FC_m0_ca_el], f_m0_ca_rst = fc[FC_m0_ca_rst], f_m0_ca_ap = fc[FC_m0_ca_ap];
    const float f_audio_scale = fc[FC_audio_scale], f_g_aud_drive = fc[FC_g_aud_drive_ns], f_q_aad = fc[FC_q_aad];
    const float f_g_aud_ad = fc[FC_g_aud_ad], f_aud_syn_scale = fc[FC_aud_syn_scale];
    const float f_g_aud_m_e = fc[FC_g_aud_mbon_exc_ns], f_g_aud_m_i = fc[FC_g_aud_mbon_inh_ns];
    const float f_dn4_mix = fc[FC_dn4_own_mix], f_q_dn_ad = fc[FC_q_dn_ad], f_g_vdn_drv = fc[FC_g_vpn_dn_drive_ns], f_g_vis_dn = fc[FC_g_vis_dn_ns];
    const float f_rate = fc[FC_rate];
    const float f_q_syn = fc[FC_q_syn], f_q_cx_syn = fc[FC_q_cx_syn];

    const int cf_end = min(cur_len, cf_off + cf_count);
    for (int cf = cf_off; cf < cf_end; ++cf) {
        const int f_glob = f_start + cf;
        if (f_glob >= n_frames_b) break;

        // 0. Draw deterministic per-frame background Poisson spikes + tonic4
        if (tid < 4) {
            bg_exc_f[tid] = poisson_knuth(rng_seed, f_glob, tid, fc[FC_bg_exc_lam]);
            bg_inh_f[tid] = poisson_knuth(rng_seed, f_glob, 4 + tid, fc[FC_bg_inh_lam]);
        }
        if (tid < 8 * n_dan_pool) {
            dan_bg_exc_f[tid] = poisson_knuth(rng_seed, f_glob, 8 + tid, fc[FC_dan_bg_exc_lam]);
            dan_bg_inh_f[tid] = poisson_knuth(rng_seed, f_glob, 72 + tid, fc[FC_dan_bg_inh_lam]);
        }
        if (tid < 4) {
            float sust = 0.0f, glc = 0.0f, esnap = 0.0f;
            if (has_tonic4) {
                float tk = in_tonic4[((size_t)b * chunk_len + cf) * 4 + tid];
                float tref = fc[FC_tonic_ref] > 1e-6f ? fc[FC_tonic_ref] : 1e-6f;
                float inv_tref = 1.0f / tref;
                if (is[IS_pressed + tid] == 1 && tk > fc[FC_tonic_hold_thresh]) {
                    float ratio = tk * inv_tref;
                    if (ratio > 1.25f) ratio = 1.25f;
                    glc = fc[FC_g_lc10_dn_ns] > 0.0f ? fc[FC_g_lc10_dn_ns] * ratio : 0.0f;
                    sust = fc[FC_g_lc10_vnc_sustain] > 0.0f ? fc[FC_g_lc10_vnc_sustain] * ratio : 0.0f;
                } else if (is[IS_pressed + tid] == 1 && tk < 0.0f && fc[FC_g_l2_off_ext_ns] > 0.0f) {
                    float off_ratio = (-tk) * inv_tref;
                    if (off_ratio > 1.5f) off_ratio = 1.5f;
                    esnap = fc[FC_g_l2_off_ext_ns] * off_ratio;
                }
            }
            g_lc10_dn[tid] = glc;
            vnc_ext_snap[tid] = esnap;
            for (int si = 0; si < 5; ++si) vnc_drive_5x4[si * 4 + tid] = sust;
            dn_fired_f[tid] = 0; sp_pam_f[tid] = 0; sp_ppl1_f[tid] = 0;
        }
        __syncthreads();

        // 1. Visual VPN & DN4 visual prep for this 5ms frame
        for (int u = tid; u < 295; u += 256) {
            float xi = 0.0f;
            if (!visual_off) {
                xi = u < 147
                    ? in_kc_l[((size_t)b * chunk_len + cf) * 147 + u]
                    : in_kc_r[((size_t)b * chunk_len + cf) * 148 + (u - 147)];
            }
            if (xi < 0.0f) xi = 0.0f;
            float adu = fs[FS_ad + u];
            float tr = xi - f_g_vpn_ad * adu;
            fs[FS_gin + u] = tr > 0.0f ? f_g_vpn_drive * tr : 0.0f;
            fs[FS_ad + u] = f_q_vad * adu + (1.0f - f_q_vad) * xi;
        }
        if (tid < 4) {
            float rk = visual_off ? 0.0f : in_dn4[((size_t)b * chunk_len + cf) * 4 + tid];
            if (f_glob == 0) fs[FS_dn_ad + tid] = rk;
            float dad = fs[FS_dn_ad + tid];
            float ok = dad - rk; if (ok < 0.0f) ok = 0.0f;
            fs[FS_dn_ad + tid] = f_q_dn_ad * dad + (1.0f - f_q_dn_ad) * rk;
            float nk = ok / fc[FC_dn4_scales + tid];
            if (nk > 2.5f) nk = 2.5f;
            fs[FS_dn_on + tid] = nk;
        }
        __syncthreads();
        if (tid < 4) {
            float csum = fs[FS_dn_on] + fs[FS_dn_on + 1] + fs[FS_dn_on + 2] + fs[FS_dn_on + 3];
            float cmean = 0.25f * csum;
            float bk = f_dn4_mix * fs[FS_dn_on + tid] + (1.0f - f_dn4_mix) * cmean;
            if (is_global) {
                fs[FS_r_vis_dn_ema + tid] = fc[FC_q_rate] * fs[FS_r_vis_dn_ema + tid] + (1.0f - fc[FC_q_rate]) * bk;
            }
            int bidx = tid * 4;
            g_in_vdn[bidx + 0] = f_g_vdn_drv * 0.85f * bk;
            g_in_vdn[bidx + 1] = f_g_vdn_drv * 1.00f * bk;
            g_in_vdn[bidx + 2] = f_g_vdn_drv * 1.15f * bk;
            g_in_vdn[bidx + 3] = f_g_vdn_drv * 1.30f * bk;
        }
        __syncthreads();

        // 2. Five 1ms visual/KC/audio steps
        const float vpn_inv_c = fc[FC_vpn_coeffs + VC_INV_C], vpn_gl = fc[FC_vpn_coeffs + VC_GL];
        const float vpn_ee = fc[FC_vpn_coeffs + VC_E_EXC], vpn_el = fc[FC_vpn_coeffs + VC_E_L], vpn_ek = fc[FC_vpn_coeffs + VC_E_K];
        const float vpn_vth = fc[FC_vpn_coeffs + VC_V_TH], vpn_vrst = fc[FC_vpn_coeffs + VC_V_RESET];
        const int vpn_ref = (int)fc[FC_vpn_coeffs + VC_REF_STEPS];
        const float vpn_qsfa = fc[FC_vpn_coeffs + VC_Q_SFA], vpn_dgsfa = fc[FC_vpn_coeffs + VC_DG_SFA], vpn_qsyn = fc[FC_vpn_coeffs + VC_Q_SYN];

        const float kc_inv_c = fc[FC_kc_coeffs + KC_INV_C], kc_gl = fc[FC_kc_coeffs + KC_GL];
        const float kc_ee = fc[FC_kc_coeffs + KC_E_EXC], kc_ei = fc[FC_kc_coeffs + KC_E_INH];
        const float kc_el = fc[FC_kc_coeffs + KC_E_L], kc_ek = fc[FC_kc_coeffs + KC_E_K];
        const float kc_vth = fc[FC_kc_coeffs + KC_V_TH], kc_vrst = fc[FC_kc_coeffs + KC_V_RESET];
        const float kc_ref_ms = (float)((int)fc[FC_kc_coeffs + KC_REF_STEPS]);
        const float kc_dgsfa = fc[FC_kc_coeffs + KC_DG_SFA], kc_qsyn = fc[FC_kc_coeffs + KC_Q_SYN];
        const float kc_qapl = fc[FC_kc_coeffs + KC_Q_APL], kc_gv2k = fc[FC_kc_coeffs + KC_G_VPN_TO_KC];
        const float kc_gaplmax = fc[FC_kc_coeffs + KC_G_APL_MAX], kc_k2apl = fc[FC_kc_coeffs + KC_K2_APL];
        const float neg_dt_invc = -(f_dt_kc * kc_inv_c);

        for (int s_i = 0; s_i < 5; ++s_i) {
            // Spiking VPN (295)
            for (int u = tid; u < 295; u += 256) {
                float su = s_vpn[u] * vpn_qsyn;
                float gsf = fs[FS_sf_vpn + u] * vpn_qsfa;
                int rf = is[IS_r_vpn + u];
                float vu = fs[FS_v_vpn + u];
                if (rf > 0) {
                    rf -= 1; vu = vpn_vrst;
                } else {
                    float ge = fs[FS_gin + u]; if (ge < 0.0f) ge = 0.0f;
                    float gtot = vpn_gl + ge + gsf;
                    float vinf = (vpn_gl * vpn_el + ge * vpn_ee + gsf * vpn_ek) / gtot;
                    float vn = vinf + (vu - vinf) * expf(-vpn_inv_c * gtot);
                    if (vn >= vpn_vth) {
                        vu = vpn_vrst; rf = vpn_ref; su += 1.0f; gsf += vpn_dgsfa;
                    } else {
                        vu = vn;
                    }
                }
                s_vpn[u] = su; fs[FS_sf_vpn + u] = gsf; is[IS_r_vpn + u] = rf; fs[FS_v_vpn + u] = vu;
                g_exc_g[u] = kc_gv2k * su;
                if (vu < v_min_th) v_min_th = vu;
                if (vu > v_max_th) v_max_th = vu;
            }
            __syncthreads();

            // Active-sparse coalesced VPN -> KC_abp (all 256 threads: 2 threads/KC)
            if (f_kcabp_scale > 0.0f) {
                if (tid == 0) {
                    int cnt = 0;
                    for (int j = 0; j < 295; ++j) {
                        float sv = s_vpn[j];
                        if (sv > 1e-6f) {
                            act_vpn_i[cnt] = (short)j;
                            act_vpn_v[cnt] = f_g_kcabp_drive * sv;
                            cnt++;
                        }
                    }
                    sh_n_act_vpn = cnt;
                }
                __syncthreads();
                const int n_act = sh_n_act_vpn;
                const int u = tid & 127;
                const int half = tid >> 7;
                float drv_half = 0.0f;
                for (int a = half; a < n_act; a += 2) {
                    int j = (int)act_vpn_i[a];
                    drv_half += act_vpn_v[a] * w_shared_kcabp[j * 128 + u];
                }
                red0[tid] = drv_half;
                __syncthreads();
                if (tid < 128) g_drv_a[tid] = red0[tid] + red0[tid + 128];
            }

            // Decay KC s_g / s_a and accumulate recurrent input via post-CSR (zero atomics!)
            for (int u = tid; u < 295; u += 256) s_g[u] *= kc_qsyn;
            if (tid < 128) {
                if (f_kcabp_scale > 0.0f) s_a[tid] *= kc_qsyn;
                else { s_a[tid] = 0.0f; fs[FS_ca_a + tid] = 0.0f; }
            }
            __syncthreads();

            float buf_g_loc[2] = {0.0f, 0.0f};
            if (f_g_kc_kc > 0.0f) {
                for (int p = 0; p < 2; ++p) {
                    int u = tid + p * 256;
                    if (u < 295) {
                        float acc = 0.0f;
                        int st = kcgd_in_p[u], en = kcgd_in_p[u + 1];
                        for (int e = st; e < en; ++e) {
                            float sp = s_g[kcgd_in_i[e]];
                            if (sp > 1e-6f) acc += sp * kcgd_in_w[e];
                        }
                        buf_g_loc[p] = f_g_kc_kc * acc;
                    }
                }
            }
            float buf_a_loc = 0.0f;
            if (f_kcabp_scale > 0.0f && f_g_kcabp_rec > 0.0f && tid < 128) {
                float acc = 0.0f;
                int st = kcabp_in_p[tid], en = kcabp_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float sp = s_a[kcabp_in_i[e]];
                    if (sp > 1e-6f) acc += sp * kcabp_in_w[e];
                }
                buf_a_loc = f_g_kcabp_rec * acc;
            }

            float dv_a0 = v_apl_mv[0] - kc_el, dv_a1 = v_apl_mv[1] - kc_el;
            float act0 = dv_a0 > 0.0f ? dv_a0 * 0.008f : 0.0f;
            float act1 = dv_a1 > 0.0f ? dv_a1 * 0.008f : 0.0f;
            float s0_apl = 0.5f * (s_apl[0] + act0) + f_g_dpm_apl * s_dpm_gaba[0];
            float s1_apl = 0.5f * (s_apl[1] + act1) + f_g_dpm_apl * s_dpm_gaba[1];
            float g_apl_l = kc_gaplmax * ((s0_apl * s0_apl) / (kc_k2apl + s0_apl * s0_apl));
            float g_apl_r = kc_gaplmax * ((s1_apl * s1_apl) / (kc_k2apl + s1_apl * s1_apl));

            int sp_gl_loc = 0, sp_gr_loc = 0, sp_al_loc = 0, sp_ar_loc = 0;

            for (int sk = 0; sk < sub_kc; ++sk) {
                for (int u = tid; u < 295; u += 256) v_gp[u] = fs[FS_v_g + u];
                if (f_kcabp_scale > 0.0f && tid < 128) v_ap[tid] = fs[FS_v_a + tid];
                __syncthreads();

                for (int p = 0; p < 2; ++p) {
                    int u = tid + p * 256;
                    if (u < 295) {
                        float gsfa = fs[FS_g_sfa_g + u] * f_q_sfa_kc;
                        float vu = v_gp[u];
                        float ga = 0.0f;
                        if (f_g_bar_a_kc > 0.0f) {
                            float mn, hn;
                            if (fabsf(vu - kc_el) < 1e-6f) {
                                mn = f_m0_a_el + (fs[FS_m_ag + u] - f_m0_a_el) * f_qm_a;
                                hn = f_h0_a_el + (fs[FS_h_ag + u] - f_h0_a_el) * f_qh_a;
                            } else if (fabsf(vu - kc_vrst) < 1e-6f) {
                                mn = f_m0_a_rst + (fs[FS_m_ag + u] - f_m0_a_rst) * f_qm_a;
                                hn = f_h0_a_rst + (fs[FS_h_ag + u] - f_h0_a_rst) * f_qh_a;
                            } else {
                                float mi = 1.0f / (1.0f + expf(-(vu - f_vhm_a) * f_inv_km_a));
                                float hi = 1.0f / (1.0f + expf((vu - f_vhh_a) * f_inv_kh_a));
                                mn = mi + (fs[FS_m_ag + u] - mi) * f_qm_a;
                                hn = hi + (fs[FS_h_ag + u] - hi) * f_qh_a;
                            }
                            fs[FS_m_ag + u] = mn; fs[FS_h_ag + u] = hn;
                            ga = f_g_bar_a_kc * (mn * mn * mn) * hn;
                        }
                        float rg = fs[FS_r_g + u];
                        float v_bouton, v_new;
                        if (rg > 1e-9f) {
                            v_bouton = rg > (kc_ref_ms - 1.0f - 1e-9f) ? f_v_ap_peak : kc_vrst;
                            rg -= f_dt_kc;
                            if (rg < 1e-9f) rg = 0.0f;
                            fs[FS_r_g + u] = rg;
                            v_new = kc_vrst;
                        } else {
                            float ge = g_exc_g[u] + buf_g_loc[p];
                            if (ge < 0.0f) ge = 0.0f;
                            float g_inh = (u < 147 ? g_apl_l : g_apl_r)
                                + f_g_dpm_kc * (dpm_to_kcgd_w0[u] * s_dpm_gaba[0] + dpm_to_kcgd_w1[u] * s_dpm_gaba[1]);
                            float gs = gsfa + ga;
                            float ggap = 0.0f, igap = 0.0f;
                            if (f_g_gap_g > 0.0f) {
                                int sg = gap_g_p[u], eg = gap_g_p[u + 1];
                                for (int e = sg; e < eg; ++e) {
                                    float gg = f_g_gap_g * gap_g_w[e];
                                    ggap += gg;
                                    igap += gg * v_gp[gap_g_i[e]];
                                }
                            }
                            float gtot = kc_gl + ge + g_inh + gs + ggap;
                            float vinf = (kc_gl * kc_el + ge * kc_ee + g_inh * kc_ei + gs * kc_ek + igap) / gtot;
                            float vn = vinf + (vu - vinf) * expf(neg_dt_invc * gtot);
                            if (vn >= kc_vth) {
                                v_new = kc_vrst; fs[FS_r_g + u] = kc_ref_ms; v_bouton = f_v_ap_peak;
                                s_g[u] += 1.0f; gsfa += kc_dgsfa;
                                if (u < 147) sp_gl_loc += 1; else sp_gr_loc += 1;
                            } else {
                                v_new = vn; v_bouton = vn;
                            }
                        }
                        fs[FS_v_g + u] = v_new; fs[FS_g_sfa_g + u] = gsfa;
                        if (f_cac_scale > 0.0f) {
                            float mc;
                            if (fabsf(v_bouton - kc_el) < 1e-6f) mc = f_m0_ca_el + (fs[FS_m_cg + u] - f_m0_ca_el) * f_qm_ca;
                            else if (fabsf(v_bouton - f_v_ap_peak) < 1e-6f) mc = f_m0_ca_ap + (fs[FS_m_cg + u] - f_m0_ca_ap) * f_qm_ca;
                            else if (fabsf(v_bouton - kc_vrst) < 1e-6f) mc = f_m0_ca_rst + (fs[FS_m_cg + u] - f_m0_ca_rst) * f_qm_ca;
                            else {
                                float mci = 1.0f / (1.0f + expf(-(v_bouton - f_vhca) * f_inv_kca));
                                mc = mci + (fs[FS_m_cg + u] - mci) * f_qm_ca;
                            }
                            fs[FS_m_cg + u] = mc;
                            float drv = f_cac_scale * (mc * mc) * (f_e_ca - v_bouton);
                            fs[FS_ca_g + u] = f_q_ca_kc * fs[FS_ca_g + u] + f_cac_ca_dt * (drv > 0.0f ? drv : 0.0f);
                        } else {
                            fs[FS_ca_g + u] = 0.0f;
                        }
                        if (v_new < v_min_th) v_min_th = v_new;
                        if (v_new > v_max_th) v_max_th = v_new;
                    }
                }

                if (f_kcabp_scale > 0.0f && tid < 128) {
                    int u = tid;
                    float gsfa = fs[FS_g_sfa_a + u] * f_q_sfa_kc;
                    float vu = v_ap[u];
                    float ga = 0.0f;
                    if (f_g_bar_a_kc > 0.0f) {
                        float mn, hn;
                        if (fabsf(vu - kc_el) < 1e-6f) {
                            mn = f_m0_a_el + (fs[FS_m_aa + u] - f_m0_a_el) * f_qm_a;
                            hn = f_h0_a_el + (fs[FS_h_aa + u] - f_h0_a_el) * f_qh_a;
                        } else if (fabsf(vu - kc_vrst) < 1e-6f) {
                            mn = f_m0_a_rst + (fs[FS_m_aa + u] - f_m0_a_rst) * f_qm_a;
                            hn = f_h0_a_rst + (fs[FS_h_aa + u] - f_h0_a_rst) * f_qh_a;
                        } else {
                            float mi = 1.0f / (1.0f + expf(-(vu - f_vhm_a) * f_inv_km_a));
                            float hi = 1.0f / (1.0f + expf((vu - f_vhh_a) * f_inv_kh_a));
                            mn = mi + (fs[FS_m_aa + u] - mi) * f_qm_a;
                            hn = hi + (fs[FS_h_aa + u] - hi) * f_qh_a;
                        }
                        fs[FS_m_aa + u] = mn; fs[FS_h_aa + u] = hn;
                        ga = f_g_bar_a_kc * (mn * mn * mn) * hn;
                    }
                    float ra = fs[FS_r_a + u];
                    float v_bouton, v_new;
                    if (ra > 1e-9f) {
                        v_bouton = ra > (kc_ref_ms - 1.0f - 1e-9f) ? f_v_ap_peak : kc_vrst;
                        ra -= f_dt_kc; if (ra < 1e-9f) ra = 0.0f;
                        fs[FS_r_a + u] = ra;
                        v_new = kc_vrst;
                    } else {
                        float gd = g_drv_a[u];
                        float ge = (gd > 0.0f ? gd : 0.0f) + buf_a_loc;
                        float gi_drv = gd < 0.0f ? (-gd) : 0.0f;
                        float g_inh = (u < 67 ? g_apl_l : g_apl_r) + gi_drv
                            + f_g_dpm_kcabp * (dpm_to_kcabp_w0[u] * s_dpm_gaba[0] + dpm_to_kcabp_w1[u] * s_dpm_gaba[1]);
                        float gs = gsfa + ga;
                        float ggap = 0.0f, igap = 0.0f;
                        if (f_g_gap_a > 0.0f) {
                            int sa = gap_a_p[u], ea = gap_a_p[u + 1];
                            for (int e = sa; e < ea; ++e) {
                                float gg = f_g_gap_a * gap_a_w[e];
                                ggap += gg;
                                igap += gg * v_ap[gap_a_i[e]];
                            }
                        }
                        float gtot = kc_gl + ge + g_inh + gs + ggap;
                        float vinf = (kc_gl * kc_el + ge * kc_ee + g_inh * kc_ei + gs * kc_ek + igap) / gtot;
                        float vn = vinf + (vu - vinf) * expf(neg_dt_invc * gtot);
                        if (vn >= kc_vth) {
                            v_new = kc_vrst; fs[FS_r_a + u] = kc_ref_ms; v_bouton = f_v_ap_peak;
                            s_a[u] += 1.0f; gsfa += kc_dgsfa;
                            if (u < 67) sp_al_loc += 1; else sp_ar_loc += 1;
                        } else {
                            v_new = vn; v_bouton = vn;
                        }
                    }
                    fs[FS_v_a + u] = v_new; fs[FS_g_sfa_a + u] = gsfa;
                    if (f_cac_scale > 0.0f) {
                        float mc;
                        if (fabsf(v_bouton - kc_el) < 1e-6f) mc = f_m0_ca_el + (fs[FS_m_ca + u] - f_m0_ca_el) * f_qm_ca;
                        else if (fabsf(v_bouton - f_v_ap_peak) < 1e-6f) mc = f_m0_ca_ap + (fs[FS_m_ca + u] - f_m0_ca_ap) * f_qm_ca;
                        else if (fabsf(v_bouton - kc_vrst) < 1e-6f) mc = f_m0_ca_rst + (fs[FS_m_ca + u] - f_m0_ca_rst) * f_qm_ca;
                        else {
                            float mci = 1.0f / (1.0f + expf(-(v_bouton - f_vhca) * f_inv_kca));
                            mc = mci + (fs[FS_m_ca + u] - mci) * f_qm_ca;
                        }
                        fs[FS_m_ca + u] = mc;
                        float drv = f_cac_scale * (mc * mc) * (f_e_ca - v_bouton);
                        fs[FS_ca_a + u] = f_q_ca_kc * fs[FS_ca_a + u] + f_cac_ca_dt * (drv > 0.0f ? drv : 0.0f);
                    } else {
                        fs[FS_ca_a + u] = 0.0f;
                    }
                    if (v_new < v_min_th) v_min_th = v_new;
                    if (v_new > v_max_th) v_max_th = v_new;
                }
                __syncthreads();
            }

            // Reduce ALL 4 KC spike counts + 2 DPM inputs in ONE single __syncthreads()!
            float di0_loc = 0.0f, di1_loc = 0.0f;
            for (int u = tid; u < 295; u += 256) {
                float sgu = s_g[u];
                if (sgu > 1e-6f) { di0_loc += kcgd_to_dpm_w0[u] * sgu; di1_loc += kcgd_to_dpm_w1[u] * sgu; }
            }
            if (f_kcabp_scale > 0.0f && tid < 128) {
                float sau = s_a[tid];
                if (sau > 1e-6f) { di0_loc += kcabp_to_dpm_w0[tid] * sau; di1_loc += kcabp_to_dpm_w1[tid] * sau; }
            }
            unsigned int sp_ga = warp_reduce_sum_i((sp_gl_loc & 0xFFFF) | ((sp_gr_loc & 0xFFFF) << 16));
            unsigned int sp_aa = warp_reduce_sum_i((sp_al_loc & 0xFFFF) | ((sp_ar_loc & 0xFFFF) << 16));
            di0_loc = warp_reduce_sum_f(di0_loc);
            di1_loc = warp_reduce_sum_f(di1_loc);
            if ((tid & 31) == 0) {
                int w = tid >> 5;
                ((unsigned int*)red0)[32 + w] = sp_ga;
                ((unsigned int*)red0)[40 + w] = sp_aa;
                red0[w] = di0_loc;
                red1[w] = di1_loc;
            }
            __syncthreads();
            if (tid < 32) {
                unsigned int g_v = (tid < 8) ? ((unsigned int*)red0)[32 + tid] : 0u;
                unsigned int a_v = (tid < 8) ? ((unsigned int*)red0)[40 + tid] : 0u;
                float d0 = (tid < 8) ? red0[tid] : 0.0f;
                float d1 = (tid < 8) ? red1[tid] : 0.0f;
                g_v += __shfl_down_sync(0xffffffffu, g_v, 4); g_v += __shfl_down_sync(0xffffffffu, g_v, 2); g_v += __shfl_down_sync(0xffffffffu, g_v, 1);
                a_v += __shfl_down_sync(0xffffffffu, a_v, 4); a_v += __shfl_down_sync(0xffffffffu, a_v, 2); a_v += __shfl_down_sync(0xffffffffu, a_v, 1);
                d0 += __shfl_down_sync(0xffffffffu, d0, 4); d0 += __shfl_down_sync(0xffffffffu, d0, 2); d0 += __shfl_down_sync(0xffffffffu, d0, 1);
                d1 += __shfl_down_sync(0xffffffffu, d1, 4); d1 += __shfl_down_sync(0xffffffffu, d1, 2); d1 += __shfl_down_sync(0xffffffffu, d1, 1);
                if (tid == 0) {
                    int sp_gl = (int)(g_v & 0xFFFFu), sp_gr = (int)(g_v >> 16);
                    int sp_al = (int)(a_v & 0xFFFFu), sp_ar = (int)(a_v >> 16);
                    red0[0] = d0; red1[0] = d1;
                    spcnt[SP_kc_g] += (long long)(sp_gl + sp_gr);
                    spcnt[SP_kc_a] += (long long)(sp_al + sp_ar);
                    s_apl[0] = kc_qapl * s_apl[0] + ((float)sp_gl / 147.0f) + 0.15f * ((float)sp_al / 67.0f);
                    s_apl[1] = kc_qapl * s_apl[1] + ((float)sp_gr / 148.0f) + 0.15f * ((float)sp_ar / 61.0f);
                }
            }
            __syncthreads();
            float dpm_in_0 = red0[0], dpm_in_1 = red1[0];

            if (tid < 2) {
                float va_prev = v_apl_mv[tid], vd_prev = v_dpm_mv[tid];
                float ge_apl = f_g_kc_apl * s_apl[tid];
                float gt_apl = f_g_l_apl + ge_apl + f_g_gap_ad;
                float vinf_a = (f_g_l_apl * kc_el + ge_apl * kc_ee + f_g_gap_ad * vd_prev) / gt_apl;
                float va_n = vinf_a + (va_prev - vinf_a) * expf(-f_inv_c_apl * gt_apl);
                v_apl_mv[tid] = va_n;
                if (va_n < v_min_th) v_min_th = va_n;
                if (va_n > v_max_th) v_max_th = va_n;
                if (f_dpm_scale > 0.0f) {
                    float kcd = tid == 0 ? dpm_in_0 : dpm_in_1;
                    float drv = 1.8f * kcd + 0.35f * s_apl[tid];
                    float ge_dpm = f_g_kc_dpm * drv;
                    float gt_dpm = f_g_l_dpm + ge_dpm + f_g_gap_ad;
                    float vinf_d = (f_g_l_dpm * kc_el + ge_dpm * kc_ee + f_g_gap_ad * va_prev) / gt_dpm;
                    float vd_n = vinf_d + (vd_prev - vinf_d) * expf(-f_inv_c_dpm * gt_dpm);
                    v_dpm_mv[tid] = vd_n;
                    float vd_lp = fc[FC_q_dpm_m_1ms] * v_dpm[tid] + (1.0f - fc[FC_q_dpm_m_1ms]) * drv;
                    v_dpm[tid] = vd_lp;
                    float dv_gap = (vd_n - kc_el) * 0.025f;
                    float v_eff = vd_lp + (dv_gap > 0.0f ? dv_gap : 0.0f);
                    float act = v_eff > 0.0f ? (v_eff / (0.25f + v_eff)) : 0.0f;
                    s_dpm_gaba[tid] = fc[FC_q_dpm_gaba_1ms] * s_dpm_gaba[tid] + (1.0f - fc[FC_q_dpm_gaba_1ms]) * (f_dpm_scale * act);
                    dpm_5ht[tid] = fc[FC_q_dpm_5ht_1ms] * dpm_5ht[tid] + (1.0f - fc[FC_q_dpm_5ht_1ms]) * (f_dpm_scale * act);
                    if (vd_n < v_min_th) v_min_th = vd_n;
                    if (vd_n > v_max_th) v_max_th = vd_n;
                } else {
                    v_dpm_mv[tid] = kc_el; v_dpm[tid] = 0.0f; s_dpm_gaba[tid] = 0.0f; dpm_5ht[tid] = 0.0f;
                }
            }

            // Auditory VPNs (24)
            int sp_aud_loc = 0;
            if (f_audio_scale > 0.0f) {
                if (tid < n_aud) {
                    int ms_idx = cf * 5 + s_i;
                    float xa = in_aud[((size_t)b * chunk_len * 5 + ms_idx) * 6 + (tid % 6)];
                    float aad = fs[FS_ad_aud + tid];
                    float ona = xa - f_g_aud_ad * aad;
                    fs[FS_ad_aud + tid] = f_q_aad * aad + (1.0f - f_q_aad) * xa;
                    float ga = ona > 0.0f ? f_audio_scale * f_g_aud_drive * fc[FC_aud_gains + tid] * ona : 0.0f;
                    float su = s_aud[tid] * fc[FC_aud_vpn_coeffs + VC_Q_SYN];
                    float gsf = fs[FS_sf_aud + tid] * fc[FC_aud_vpn_coeffs + VC_Q_SFA];
                    int rf = is[IS_r_aud + tid];
                    float vu = fs[FS_v_aud + tid];
                    if (rf > 0) {
                        rf -= 1; vu = fc[FC_aud_vpn_coeffs + VC_V_RESET];
                    } else {
                        float gl = fc[FC_aud_vpn_coeffs + VC_GL];
                        float gtot = gl + ga + gsf;
                        float vinf = (gl * fc[FC_aud_vpn_coeffs + VC_E_L] + ga * fc[FC_aud_vpn_coeffs + VC_E_EXC] + gsf * fc[FC_aud_vpn_coeffs + VC_E_K]) / gtot;
                        float vn = vinf + (vu - vinf) * expf(-fc[FC_aud_vpn_coeffs + VC_INV_C] * gtot);
                        if (vn >= fc[FC_aud_vpn_coeffs + VC_V_TH]) {
                            vu = fc[FC_aud_vpn_coeffs + VC_V_RESET]; rf = (int)fc[FC_aud_vpn_coeffs + VC_REF_STEPS];
                            su += 1.0f; gsf += fc[FC_aud_vpn_coeffs + VC_DG_SFA]; sp_aud_loc = 1;
                        } else {
                            vu = vn;
                        }
                    }
                    s_aud[tid] = su; fs[FS_sf_aud + tid] = gsf; is[IS_r_aud + tid] = rf; fs[FS_v_aud + tid] = vu;
                    if (vu < v_min_th) v_min_th = vu;
                    if (vu > v_max_th) v_max_th = vu;
                }
                int sp_aud_sum = block_reduce_sum_i(sp_aud_loc, red0, tid);
                if (tid == 0) spcnt[SP_aud] += (long long)sp_aud_sum;
            }
            __syncthreads();
        } // end 5ms KC+Aud

        if (tid == 0) {
            dacc[DA_dpm_5ht_l] += (double)dpm_5ht[0];
            dacc[DA_dpm_5ht_r] += (double)dpm_5ht[1];
        }

        // 3. Ca2+ -> rCaM + active KC count + MBON11 + KC->MBON conductances
        int act_kc_loc = 0;
        float kcd_ppl1_loc = 0.0f, kcd_pam_loc = 0.0f;
        const float f_kca2 = fc[FC_k_ca2], f_qcam = fc[FC_q_cam], f_acamon = fc[FC_a_cam_on];
        for (int u = tid; u < 295; u += 256) {
            if (f_rate > 0.0f) {
                if (s_g[u] > 0.05f) act_kc_loc += 1;
                float cau = fs[FS_ca_g + u];
                float c2 = cau * cau;
                float cacam = cau > 0.0f ? c2 / (c2 + f_kca2) : 0.0f;
                float rcur = fs[FS_rcam_g + u];
                fs[FS_rcam_g + u] = cacam > rcur ? (rcur + f_acamon * (cacam - rcur)) : (f_qcam * rcur + (1.0f - f_qcam) * cacam);
            }
            if (f_kcabp_scale > 0.0f && u < 128 && f_rate > 0.0f) {
                float cau = fs[FS_ca_a + u];
                float c2 = cau * cau;
                float cacam = cau > 0.0f ? c2 / (c2 + f_kca2) : 0.0f;
                float rcur = fs[FS_rcam_a + u];
                fs[FS_rcam_a + u] = cacam > rcur ? (rcur + f_acamon * (cacam - rcur)) : (f_qcam * rcur + (1.0f - f_qcam) * cacam);
            }
            if (fc[FC_fbn_dan_scale] > 0.0f && fc[FC_g_kc_to_dan_ns] > 0.0f) {
                float sgu = s_g[u];
                if (sgu > 1e-6f) { kcd_ppl1_loc += kcgd_dan_ppl1[u] * sgu; kcd_pam_loc += kcgd_dan_pam[u] * sgu; }
                if (f_kcabp_scale > 0.0f && u < 128) {
                    float sau = s_a[u];
                    if (sau > 1e-6f) { kcd_ppl1_loc += kcabp_dan_ppl1[u] * sau; kcd_pam_loc += kcabp_dan_pam[u] * sau; }
                }
            }
        }
        float sa_loc = (f_kcabp_scale > 0.0f && tid < 128) ? s_a[tid] : 0.0f;
        int act_kc_tot = block_reduce_sum_i(act_kc_loc, red0, tid);
        float kcd_ppl1_sum, kcd_pam_sum;
        block_reduce_sum2(kcd_ppl1_loc, kcd_pam_loc, red0, red1, tid, &kcd_ppl1_sum, &kcd_pam_sum);
        float sa_sum_val, dummy_zero;
        block_reduce_sum2(sa_loc, 0.0f, red0, red1, tid, &sa_sum_val, &dummy_zero);

        if (tid == 0) {
            sh_kc_vis_act = act_kc_tot >= 4 ? 1.0f : 0.0f;
            if (fc[FC_fbn_dan_scale] > 0.0f && fc[FC_g_kc_to_dan_ns] > 0.0f) {
                sh_kc_dan_ppl1 = fc[FC_g_kc_to_dan_ns] * (kcd_ppl1_sum / (1.0f + kcd_ppl1_sum));
                sh_kc_dan_pam = fc[FC_g_kc_to_dan_ns] * (kcd_pam_sum / (1.0f + kcd_pam_sum));
            } else {
                sh_kc_dan_ppl1 = 0.0f; sh_kc_dan_pam = 0.0f;
            }
        }

        // Decay eligibility & audio traces in parallel across 256 threads
        if (f_rate > 0.0f) {
            const float f_qtap = fc[FC_q_tap], f_qwait = fc[FC_q_wait], f_qtag = fc[FC_q_tag];
            for (int e = tid; e < n_el; e += 256) { fs[FS_et_l + e] *= f_qtap; fs[FS_ew_l + e] *= f_qwait; }
            for (int e = tid; e < n_er; e += 256) { fs[FS_et_r + e] *= f_qtap; fs[FS_ew_r + e] *= f_qwait; }
            if (f_kcabp_scale > 0.0f) {
                for (int e = tid; e < n_ea; e += 256) { fs[FS_et_a + e] *= f_qtap; fs[FS_ew_a + e] *= f_qwait; }
            }
            if (f_audio_scale > 0.0f) {
                for (int idx = tid; idx < 17 * n_aud; idx += 256) {
                    int ua = idx % n_aud;
                    float xa = s_aud[ua] * f_aud_syn_scale;
                    fs[FS_aef_17 + idx] = f_qtag * fs[FS_aef_17 + idx] + (1.0f - f_qtag) * xa;
                    fs[FS_aet_17 + idx] *= f_qtap;
                    fs[FS_aew_17 + idx] *= f_qwait;
                }
            }
        }
        __syncthreads();

        // Compute MBON17 ge_m17, gi_m17 (1 thread per MBON, 0..16)
        if (tid < 17) {
            float mp = 0.0f, mn = 0.0f, du_sum = 0.0f;
            float ws = fc[FC_w_slow_17 + tid], one_m_ws = 1.0f - ws;
            if (tid < 7) {
                int st = mptr_l[tid], en = mptr_l[tid + 1];
                for (int e = st; e < en; ++e) {
                    float xk = s_g[edge_u_l[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_l + e] + ws * fs[FS_wps_l + e];
                        float wne = one_m_ws * fs[FS_wnf_l + e] + ws * fs[FS_wns_l + e];
                        float du = edge_dend_l[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            } else if (tid < 11) {
                int r = tid - 7;
                int st = mptr_r[r], en = mptr_r[r + 1];
                for (int e = st; e < en; ++e) {
                    float xk = s_g[edge_u_r[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_r + e] + ws * fs[FS_wps_r + e];
                        float wne = one_m_ws * fs[FS_wnf_r + e] + ws * fs[FS_wns_r + e];
                        float du = edge_dend_r[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            } else if (f_kcabp_scale > 0.0f) {
                int a = tid - 11;
                int st = mptr_a[a], en = mptr_a[a + 1];
                for (int e = st; e < en; ++e) {
                    float xk = s_a[edge_u_a[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_a + e] + ws * fs[FS_wps_a + e];
                        float wne = one_m_ws * fs[FS_wnf_a + e] + ws * fs[FS_wns_a + e];
                        float du = edge_dend_a[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            }
            float amp = 0.0f, amn = 0.0f;
            if (f_audio_scale > 0.0f) {
                int row_off = tid * n_aud;
                for (int ua = 0; ua < n_aud; ++ua) {
                    float xa = s_aud[ua] * f_aud_syn_scale;
                    if (xa > 1e-8f) {
                        int idx = row_off + ua;
                        float awpe = one_m_ws * fs[FS_awpf_17 + idx] + ws * fs[FS_awps_17 + idx];
                        float awne = one_m_ws * fs[FS_awnf_17 + idx] + ws * fs[FS_awns_17 + idx];
                        amp += awpe * xa; amn += awne * xa;
                    }
                }
            }
            float pol = m17_pol[tid];
            float h_eff = is_global ? (pol * fs[FS_h17 + tid] * du_sum) : 0.0f;
            float g_base = (tid < 11) ? fc[FC_g_mbon_base_ns] : fc[FC_g_ab_base_ns];
            float g_ke = (tid < 11) ? fc[FC_g_kc_mbon_exc_ns] : fc[FC_g_kcabp_ab_exc_ns];
            float g_ki = (tid < 11) ? fc[FC_g_kc_mbon_inh_ns] : fc[FC_g_kcabp_ab_inh_ns];
            float g_e, g_i;
            if (pol > 0.0f) {
                g_e = g_base + g_ke * mp + f_g_aud_m_e * amp + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);
                g_i = g_ki * mn + f_g_aud_m_i * amn + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);
            } else {
                g_e = g_base + g_ke * mn + f_g_aud_m_e * amn + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);
                g_i = g_ki * mp + f_g_aud_m_i * amp + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);
            }
            if (tid == 0) {
                float kcm11 = f_kcabp_scale > 0.0f ? fc[FC_g_kcabp_mbon11_ns] * (sa_sum_val / 128.0f) : 0.0f;
                float gdpm11 = f_g_dpm_m11 * (0.926f * s_dpm_gaba[0] + 0.074f * s_dpm_gaba[1]);
                g_e += kcm11; g_i += gdpm11;
            }
            ge_m17[tid] = g_e; gi_m17[tid] = g_i;
        }
        __syncthreads();

        // 4. Five 1ms MBON->FBN->DAN->CX->LAL->DN substeps
        const float mb_icd = fc[FC_mbon_coba_coeffs + CC_INV_CD], mb_ics = fc[FC_mbon_coba_coeffs + CC_INV_CS];
        const float mb_gld = fc[FC_mbon_coba_coeffs + CC_GLD], mb_gls = fc[FC_mbon_coba_coeffs + CC_GLS], mb_gc = fc[FC_mbon_coba_coeffs + CC_GC];
        const float mb_ee = fc[FC_mbon_coba_coeffs + CC_E_EXC], mb_ei = fc[FC_mbon_coba_coeffs + CC_E_INH];
        const float mb_el = fc[FC_mbon_coba_coeffs + CC_E_L], mb_ek = fc[FC_mbon_coba_coeffs + CC_E_K];
        const float mb_vth = fc[FC_mbon_coba_coeffs + CC_V_TH], mb_vrst = fc[FC_mbon_coba_coeffs + CC_V_RESET];
        const int mb_ref = (int)fc[FC_mbon_coba_coeffs + CC_REF_STEPS];
        const float mb_qahp = fc[FC_mbon_coba_coeffs + CC_Q_AHP], mb_dgahp = fc[FC_mbon_coba_coeffs + CC_DG_AHP];

        const float cx_icd = fc[FC_cx_coba_coeffs + CC_INV_CD], cx_ics = fc[FC_cx_coba_coeffs + CC_INV_CS];
        const float cx_gld = fc[FC_cx_coba_coeffs + CC_GLD], cx_gls = fc[FC_cx_coba_coeffs + CC_GLS], cx_gc = fc[FC_cx_coba_coeffs + CC_GC];
        const float cx_ee = fc[FC_cx_coba_coeffs + CC_E_EXC], cx_ei = fc[FC_cx_coba_coeffs + CC_E_INH];
        const float cx_el = fc[FC_cx_coba_coeffs + CC_E_L], cx_ek = fc[FC_cx_coba_coeffs + CC_E_K];
        const float cx_vth = fc[FC_cx_coba_coeffs + CC_V_TH], cx_vrst = fc[FC_cx_coba_coeffs + CC_V_RESET];
        const int cx_ref = (int)fc[FC_cx_coba_coeffs + CC_REF_STEPS];
        const float cx_qahp = fc[FC_cx_coba_coeffs + CC_Q_AHP], cx_dgahp = fc[FC_cx_coba_coeffs + CC_DG_AHP];

        const int n_active_pools = is_global ? 1 : 4;
        const float inv_n_dan = 1.0f / (float)n_dan_pool;

        for (int s_i = 0; s_i < 5; ++s_i) {
            // VDN spiking VPN (16)
            if (tid < 16) {
                float su = s_vdn_each[tid] * fc[FC_vpn_dn_coeffs + VC_Q_SYN];
                float gsf = fs[FS_sf_vdn + tid] * fc[FC_vpn_dn_coeffs + VC_Q_SFA];
                int rf = is[IS_r_vdn + tid];
                float vu = fs[FS_v_vdn + tid];
                if (rf > 0) {
                    rf -= 1; vu = fc[FC_vpn_dn_coeffs + VC_V_RESET];
                } else {
                    float gl = fc[FC_vpn_dn_coeffs + VC_GL];
                    float ge = g_in_vdn[tid] > 0.0f ? g_in_vdn[tid] : 0.0f;
                    float gtot = gl + ge + gsf;
                    float vinf = (gl * fc[FC_vpn_dn_coeffs + VC_E_L] + ge * fc[FC_vpn_dn_coeffs + VC_E_EXC] + gsf * fc[FC_vpn_dn_coeffs + VC_E_K]) / gtot;
                    float vn = vinf + (vu - vinf) * expf(-fc[FC_vpn_dn_coeffs + VC_INV_C] * gtot);
                    if (vn >= fc[FC_vpn_dn_coeffs + VC_V_TH]) {
                        vu = fc[FC_vpn_dn_coeffs + VC_V_RESET]; rf = (int)fc[FC_vpn_dn_coeffs + VC_REF_STEPS];
                        su += 1.0f; gsf += fc[FC_vpn_dn_coeffs + VC_DG_SFA];
                    } else vu = vn;
                }
                s_vdn_each[tid] = su; fs[FS_sf_vdn + tid] = gsf; is[IS_r_vdn + tid] = rf; fs[FS_v_vdn + tid] = vu;
                if (vu < v_min_th) v_min_th = vu;
                if (vu > v_max_th) v_max_th = vu;
            }
            // MBON17 step (reads old s17)
            if (tid < 17) {
                float ce = 0.0f, ci = 0.0f;
                int st = m17_m17_in_p[tid], en = m17_m17_in_p[tid + 1];
                float gx_ab = fc[FC_g_ab_m2m_ns], gx_g = fc[FC_g_m2m_ns];
                for (int e = st; e < en; ++e) {
                    int j = m17_m17_in_i[e]; float sj = s17[j];
                    if (sj > 1e-6f) {
                        float gx = (tid >= 11 || j >= 11) ? gx_ab : gx_g;
                        float w = m17_m17_in_w[e];
                        if (w > 0.0f) ce += gx * w * sj; else ci += gx * (-w) * sj;
                    }
                }
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(fs[FS_vd_m17 + tid], fs[FS_vs_m17 + tid], fs[FS_ahp_m17 + tid], is[IS_ref_m17 + tid],
                            ge_m17[tid] + ce, gi_m17[tid] + ci,
                            mb_icd, mb_ics, mb_gld, mb_gls, mb_gc, mb_ee, mb_ei, mb_el, mb_ek, mb_vth, mb_vrst, mb_ref, mb_qahp, mb_dgahp,
                            &ovd, &ovs, &oahp, &orf, &osp);
                fs[FS_vd_m17 + tid] = ovd; fs[FS_vs_m17 + tid] = ovs; fs[FS_ahp_m17 + tid] = oahp; is[IS_ref_m17 + tid] = orf;
                float sn = s17[tid] * f_q_syn;
                if (osp) {
                    sn += 1.0f;
                    spcnt[(tid < 7) ? (SP_mbl + tid) : (tid < 11 ? SP_mbr + (tid - 7) : SP_mbab + (tid - 11))] += 1LL;
                }
                fs[FS_s_m17 + tid] = sn;
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
            }
            __syncthreads();
            if (tid < 17) s17[tid] = fs[FS_s_m17 + tid];
            if (tid == 0) { s_fbn8[2] = fs[FS_s_m17 + 11]; s_fbn8[3] = fs[FS_s_m17 + 12]; }
            __syncthreads();
            if (tid < 8) s_fbn_prev[tid] = s_fbn8[tid];
            __syncthreads();

            // 6 FBNs
            if (tid < 6) {
                int f8 = tid < 2 ? tid : tid + 2;
                float ge = fc[FC_g_fbn_base_ns], gi = 0.0f;
                int st = m17_fbn6_in_p[tid], en = m17_fbn6_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float sm = s17[m17_fbn6_in_i[e]];
                    if (sm > 1e-6f) {
                        float w = m17_fbn6_in_w[e];
                        if (w > 0.0f) ge += fc[FC_g_m17_fbn_ns] * w * sm; else gi += fc[FC_g_m17_fbn_ns] * (-w) * sm;
                    }
                }
                st = fbn8_fbn6_in_p[tid]; en = fbn8_fbn6_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float sfj = s_fbn_prev[fbn8_fbn6_in_i[e]];
                    if (sfj > 1e-6f) {
                        float w = fbn8_fbn6_in_w[e];
                        if (w > 0.0f) ge += fc[FC_g_fbn_fbn_ns] * w * sfj; else gi += fc[FC_g_fbn_fbn_ns] * (-w) * sfj;
                    }
                }
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(fs[FS_vd_fbn6 + tid], fs[FS_vs_fbn6 + tid], fs[FS_ahp_fbn6 + tid], is[IS_ref_fbn6 + tid], ge, gi,
                            fc[FC_fbn_coba_coeffs + CC_INV_CD], fc[FC_fbn_coba_coeffs + CC_INV_CS],
                            fc[FC_fbn_coba_coeffs + CC_GLD], fc[FC_fbn_coba_coeffs + CC_GLS], fc[FC_fbn_coba_coeffs + CC_GC],
                            fc[FC_fbn_coba_coeffs + CC_E_EXC], fc[FC_fbn_coba_coeffs + CC_E_INH], fc[FC_fbn_coba_coeffs + CC_E_L],
                            fc[FC_fbn_coba_coeffs + CC_E_K], fc[FC_fbn_coba_coeffs + CC_V_TH], fc[FC_fbn_coba_coeffs + CC_V_RESET],
                            (int)fc[FC_fbn_coba_coeffs + CC_REF_STEPS], fc[FC_fbn_coba_coeffs + CC_Q_AHP], fc[FC_fbn_coba_coeffs + CC_DG_AHP],
                            &ovd, &ovs, &oahp, &orf, &osp);
                fs[FS_vd_fbn6 + tid] = ovd; fs[FS_vs_fbn6 + tid] = ovs; fs[FS_ahp_fbn6 + tid] = oahp; is[IS_ref_fbn6 + tid] = orf;
                float sn = s_fbn8[f8] * f_q_syn;
                if (osp) { sn += 1.0f; spcnt[SP_fbn + f8] += 1LL; }
                s_fbn8[f8] = sn;
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
            }
            __syncthreads();

            // DAN input drive
            if (tid == 0) {
                float gep = 0.0f, gip = 0.0f, gen = 0.0f, gin_ = 0.0f, m11i = 0.0f;
                if (fc[FC_fbn_dan_scale] > 0.0f) {
                    m11i = fc[FC_g_m11_to_ppl1_ns] * s17[0];
                    float fp = 0.0f, fn = 0.0f;
                    for (int fi = 0; fi < 8; ++fi) {
                        float sfi = s_fbn8[fi];
                        if (sfi > 1e-6f) { fp += fbn8_dan_pam[fi] * sfi; fn += fbn8_dan_ppl1[fi] * sfi; }
                    }
                    float mp_ = 0.0f, mn_ = 0.0f;
                    for (int mi = 1; mi < 17; ++mi) {
                        float smi = s17[mi];
                        if (smi > 1e-6f) { mp_ += m17_pam_w[mi] * smi; mn_ += m17_ppl1_w[mi] * smi; }
                    }
                    float vp = fc[FC_fbn_dan_scale] * (fc[FC_g_fbn_to_dan_ns] * fp + fc[FC_g_m17_to_dan_ns] * mp_);
                    if (vp > 0.0f) gep = vp; else gip = -vp;
                    float vn = fc[FC_fbn_dan_scale] * (fc[FC_g_fbn_to_dan_ns] * fn + fc[FC_g_m17_to_dan_ns] * mn_);
                    if (vn > 0.0f) gen = vn; else gin_ = -vn;
                }
                sh_ge_p = gep; sh_gi_p = gip; sh_ge_n = gen; sh_gi_n = gin_; sh_m11_inh = m11i;
            }
            if (tid < n_active_pools) {
                g_us_pam[tid] *= fc[FC_q_us_1ms];
                g_us_ppl1[tid] *= fc[FC_q_us_1ms];
            }
            __syncthreads();

            // 32+32 Spiking DANs (parallel across tid < 2 * n_active_pools * n_dan_pool)
            int dan_tot_active = n_active_pools * n_dan_pool;
            int sp_dan_loc = 0; float da_rel_loc = 0.0f;
            if (tid < 2 * dan_tot_active) {
                bool is_ppl1 = tid >= dan_tot_active;
                int local_id = is_ppl1 ? (tid - dan_tot_active) : tid;
                int k = local_id / n_dan_pool;
                int i = local_id - k * n_dan_pool;
                int dslot = is_ppl1 ? ((4 + k) * MAX_DAN_POOL + i) : (k * MAX_DAN_POOL + i);
                int bg_idx = is_ppl1 ? ((4 + k) * n_dan_pool + i) : (k * n_dan_pool + i);

                float gb_e = fc[FC_q_dan_syn] * fs[FS_ge_bg_dan + dslot] + (fc[FC_g_dan_bg_ns] * dan_bg_exc_f[bg_idx]) * 0.2f;
                float gb_i = fc[FC_q_dan_syn] * fs[FS_gi_bg_dan + dslot] + (fc[FC_g_dan_bg_ns] * dan_bg_inh_f[bg_idx]) * 0.2f;
                fs[FS_ge_bg_dan + dslot] = gb_e; fs[FS_gi_bg_dan + dslot] = gb_i;

                float ge_base = is_ppl1
                    ? (fc[FC_g_pace_dan_ns] + g_us_ppl1[k] + sh_kc_dan_ppl1 + sh_ge_n)
                    : (fc[FC_g_pace_dan_ns] + g_us_pam[k] + sh_kc_dan_pam + sh_ge_p);
                float gi_base = is_ppl1
                    ? (sh_m11_inh + sh_gi_n + fc[FC_g_dan_to_dan_ns] * s_ppl1_pool[k])
                    : (sh_gi_p + fc[FC_g_dan_to_dan_ns] * (0.5f * s_pam_pool[k] + 0.5f * s_ppl1_pool[k]));

                float da_u0 = fc[FC_da_u0];
                float uv = da_u0 + fc[FC_q_fac_1ms] * (fs[FS_u_ves_dan + dslot] - da_u0);
                float xv = 1.0f - fc[FC_q_rec_1ms] * (1.0f - fs[FS_x_ves_dan + dslot]);
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(fs[FS_vd_dan + dslot], fs[FS_vs_dan + dslot], fs[FS_ahp_dan + dslot], is[IS_ref_dan + dslot],
                            ge_base + gb_e, gi_base + gb_i,
                            fc[FC_dan_coba_coeffs + CC_INV_CD], fc[FC_dan_coba_coeffs + CC_INV_CS],
                            fc[FC_dan_coba_coeffs + CC_GLD], fc[FC_dan_coba_coeffs + CC_GLS], fc[FC_dan_coba_coeffs + CC_GC],
                            fc[FC_dan_coba_coeffs + CC_E_EXC], fc[FC_dan_coba_coeffs + CC_E_INH], fc[FC_dan_coba_coeffs + CC_E_L],
                            fc[FC_dan_coba_coeffs + CC_E_K], fc[FC_dan_coba_coeffs + CC_V_TH], fc[FC_dan_coba_coeffs + CC_V_RESET],
                            (int)fc[FC_dan_coba_coeffs + CC_REF_STEPS], fc[FC_dan_coba_coeffs + CC_Q_AHP], fc[FC_dan_coba_coeffs + CC_DG_AHP],
                            &ovd, &ovs, &oahp, &orf, &osp);
                fs[FS_vd_dan + dslot] = ovd; fs[FS_vs_dan + dslot] = ovs; fs[FS_ahp_dan + dslot] = oahp; is[IS_ref_dan + dslot] = orf;
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                if (osp) {
                    sp_dan_loc = 1;
                    uv = uv + da_u0 * (1.0f - uv);
                    da_rel_loc = fc[FC_gamma_da_max_uM] * (uv * xv);
                    xv *= (1.0f - uv);
                }
                fs[FS_u_ves_dan + dslot] = uv; fs[FS_x_ves_dan + dslot] = xv;
                red0[tid] = (float)sp_dan_loc;
                red1[tid] = da_rel_loc;
            }
            __syncthreads();
            if (tid < 2 * n_active_pools) {
                bool is_ppl1 = tid >= n_active_pools;
                int k = is_ppl1 ? (tid - n_active_pools) : tid;
                int base_off = (is_ppl1 ? dan_tot_active : 0) + k * n_dan_pool;
                int sp_sum = 0; float da_sum = 0.0f;
                for (int i = 0; i < n_dan_pool; ++i) {
                    sp_sum += (int)red0[base_off + i];
                    da_sum += red1[base_off + i];
                }
                float ddt_s = fc[FC_ddat_scale], ddt_v = fc[FC_ddat_vmax_uM_s], ddt_km = fc[FC_ddat_km_uM], ddt_kd = fc[FC_ddat_k_diff_s];
                if (!is_ppl1) {
                    s_pam_pool[k] = fc[FC_q_dan_syn] * s_pam_pool[k] + (float)sp_sum * inv_n_dan;
                    spcnt[SP_pam + k] += (long long)sp_sum; sp_pam_f[k] += sp_sum;
                    float cp_tot = c_pam[k] + da_sum;
                    c_pam[k] = cp_tot / (1.0f + 0.001f * (ddt_s * ddt_v / (ddt_km + cp_tot) + ddt_kd));
                } else {
                    s_ppl1_pool[k] = fc[FC_q_dan_syn] * s_ppl1_pool[k] + (float)sp_sum * inv_n_dan;
                    spcnt[SP_ppl1 + k] += (long long)sp_sum; sp_ppl1_f[k] += sp_sum;
                    float cn_tot = c_ppl1[k] + da_sum;
                    c_ppl1[k] = cn_tot / (1.0f + 0.001f * (ddt_s * ddt_v / (ddt_km + cn_tot) + ddt_kd));
                }
            }
            __syncthreads();
            if (is_global && tid >= 1 && tid < 4) {
                c_pam[tid] = c_pam[0]; c_ppl1[tid] = c_ppl1[0];
            }

            // 2 Relays (m20, lal)
            if (tid < 2) {
                float ge_r = (tid == 0)
                    ? (fc[FC_g_m20_base_ns] + fc[FC_g_05L_m20_ns] * s17[4] + fc[FC_g_05R_m20_ns] * s17[7])
                    : (fc[FC_g_lal_base_ns] + fc[FC_g_27L_lal_ns] * s17[5]);
                float gi_r = (tid == 0)
                    ? (fc[FC_g_09L_m20_ns] * s17[3])
                    : (fc[FC_g_32L_lal_ns] * s17[1] + fc[FC_g_32R_lal_ns] * s17[10]);
                int ro = tid * 4;
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(fs[FS_relay_st + ro + 1], fs[FS_relay_st + ro + 2], fs[FS_relay_st + ro + 3], is[IS_relay_ref + tid], ge_r, gi_r,
                            mb_icd, mb_ics, mb_gld, mb_gls, mb_gc, mb_ee, mb_ei, mb_el, mb_ek, mb_vth, mb_vrst, mb_ref, mb_qahp, mb_dgahp,
                            &ovd, &ovs, &oahp, &orf, &osp);
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                float sr = fs[FS_relay_st + ro + 0] * f_q_syn + (osp ? 1.0f : 0.0f);
                fs[FS_relay_st + ro + 0] = sr; fs[FS_relay_st + ro + 1] = ovd; fs[FS_relay_st + ro + 2] = ovs; fs[FS_relay_st + ro + 3] = oahp;
                is[IS_relay_ref + tid] = orf;
                if (tid == 0) sh_s_m20 = sr; else sh_s_lal = sr;
            }
            __syncthreads();

            // CX PFL3 (229)
            if (enable_cx_pfl3) {
                if (tid < n_fb) s_fb_prev[tid] = s_fb[tid];
                if (tid < n_col) s_col_prev[tid] = s_col[tid];
                if (tid < 24) s_p3_prev[tid] = s_p3[tid];
                __syncthreads();

                // Update FB & Col in parallel!
                if (tid < n_fb) {
                    float ge = fc[FC_g_fb_base_ns], gi = 0.0f;
                    int st = m17_fb_in_p[tid], en = m17_fb_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sm = s17[m17_fb_in_i[e]];
                        if (sm > 1e-6f) {
                            float w = m17_fb_in_w[e];
                            if (w > 0.0f) ge += fc[FC_g_m17_fb_ns] * w * sm; else gi += fc[FC_g_m17_fb_ns] * (-w) * sm;
                        }
                    }
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(fs[FS_vd_fb + tid], fs[FS_vs_fb + tid], fs[FS_ahp_fb + tid], is[IS_ref_fb + tid], ge, gi,
                                cx_icd, cx_ics, cx_gld, cx_gls, cx_gc, cx_ee, cx_ei, cx_el, cx_ek, cx_vth, cx_vrst, cx_ref, cx_qahp, cx_dgahp,
                                &ovd, &ovs, &oahp, &orf, &osp);
                    fs[FS_vd_fb + tid] = ovd; fs[FS_vs_fb + tid] = ovs; fs[FS_ahp_fb + tid] = oahp; is[IS_ref_fb + tid] = orf;
                    float sn = s_fb[tid] * f_q_cx_syn;
                    if (osp) { sn += 1.0f; spcnt[SP_fb + tid] += 1LL; }
                    s_fb[tid] = sn;
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                }
                if (tid < n_col) {
                    float ge = fc[FC_g_col_base_ns] + fs[FS_ge_col_rest + tid], gi = 0.0f;
                    int st = fb_col_in_p[tid], en = fb_col_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sf = s_fb_prev[fb_col_in_i[e]];
                        if (sf > 1e-6f) {
                            float w = fb_col_in_w[e];
                            if (w > 0.0f) ge += fc[FC_g_fb_col_ns] * w * sf; else gi += fc[FC_g_fb_col_ns] * (-w) * sf;
                        }
                    }
                    if (fc[FC_g_col_col_ns] > 0.0f) {
                        st = col_col_in_p[tid]; en = col_col_in_p[tid + 1];
                        for (int e = st; e < en; ++e) {
                            float sc = s_col_prev[col_col_in_i[e]];
                            if (sc > 1e-6f) {
                                float w = col_col_in_w[e];
                                if (w > 0.0f) ge += fc[FC_g_col_col_ns] * w * sc; else gi += fc[FC_g_col_col_ns] * (-w) * sc;
                            }
                        }
                    }
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(fs[FS_vd_col + tid], fs[FS_vs_col + tid], fs[FS_ahp_col + tid], is[IS_ref_col + tid], ge, gi,
                                cx_icd, cx_ics, cx_gld, cx_gls, cx_gc, cx_ee, cx_ei, cx_el, cx_ek, cx_vth, cx_vrst, cx_ref, cx_qahp, cx_dgahp,
                                &ovd, &ovs, &oahp, &orf, &osp);
                    fs[FS_vd_col + tid] = ovd; fs[FS_vs_col + tid] = ovs; fs[FS_ahp_col + tid] = oahp; is[IS_ref_col + tid] = orf;
                    float sn = s_col[tid] * f_q_cx_syn;
                    if (osp) { sn += 1.0f; spcnt[SP_col + tid] += 1LL; }
                    s_col[tid] = sn;
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                }
                __syncthreads();

                if (tid < 24) {
                    float ge = fc[FC_g_p3_base_ns] + fs[FS_ge_epg_p3_const + tid], gi = 0.0f;
                    int st = col_p3_in_p[tid], en = col_p3_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sc = s_col[col_p3_in_i[e]];
                        if (sc > 1e-6f) {
                            float w = col_p3_in_w[e];
                            if (w > 0.0f) ge += fc[FC_g_col_p3_ns] * w * sc; else gi += fc[FC_g_col_p3_ns] * (-w) * sc;
                        }
                    }
                    st = fb_p3_in_p[tid]; en = fb_p3_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sf = s_fb[fb_p3_in_i[e]];
                        if (sf > 1e-6f) {
                            float w = fb_p3_in_w[e];
                            if (w > 0.0f) ge += fc[FC_g_fb_p3_ns] * w * sf; else gi += fc[FC_g_fb_p3_ns] * (-w) * sf;
                        }
                    }
                    if (fc[FC_g_p3_p3_ns] > 0.0f) {
                        st = p3_p3_in_p[tid]; en = p3_p3_in_p[tid + 1];
                        for (int e = st; e < en; ++e) {
                            float sp = s_p3_prev[p3_p3_in_i[e]];
                            if (sp > 1e-6f) ge += fc[FC_g_p3_p3_ns] * p3_p3_in_w[e] * sp;
                        }
                    }
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(fs[FS_vd_p3 + tid], fs[FS_vs_p3 + tid], fs[FS_ahp_p3 + tid], is[IS_ref_p3 + tid], ge, gi,
                                cx_icd, cx_ics, cx_gld, cx_gls, cx_gc, cx_ee, cx_ei, cx_el, cx_ek, cx_vth, cx_vrst, cx_ref, cx_qahp, cx_dgahp,
                                &ovd, &ovs, &oahp, &orf, &osp);
                    fs[FS_vd_p3 + tid] = ovd; fs[FS_vs_p3 + tid] = ovs; fs[FS_ahp_p3 + tid] = oahp; is[IS_ref_p3 + tid] = orf;
                    float sn = s_p3[tid] * f_q_cx_syn;
                    if (osp) { sn += 1.0f; spcnt[SP_p3 + tid] += 1LL; }
                    s_p3[tid] = sn;
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                }
                __syncthreads();
                if (tid < 6) {
                    float acc = 0.0f;
                    int st = p3_dn6_in_p[tid], en = p3_dn6_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sp = s_p3[p3_dn6_in_i[e]];
                        if (sp > 1e-6f) acc += sp * p3_dn6_in_w[e];
                    }
                    g_dn6_cx[tid] = fc[FC_g_p3_dn_ns] * acc;
                }
                if (tid < n_in) {
                    float acc = 0.0f;
                    int st = p3_lal18_in_p[tid], en = p3_lal18_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sp = s_p3[p3_lal18_in_i[e]];
                        if (sp > 1e-6f) acc += sp * p3_lal18_in_w[e];
                    }
                    g_lal18_cx[tid] = fc[FC_g_p3_lal_ns] * acc;
                }
            } else {
                if (tid < 6) g_dn6_cx[tid] = 0.0f;
                if (tid < n_in) g_lal18_cx[tid] = 0.0f;
            }
            __syncthreads();

            // LAL/PS 18 INs
            if (enable_lal) {
                if (tid < 4) {
                    float spk = (float)dn_prev_sp[tid];
                    s_dn_in[tid] = fc[FC_lal_coeffs + LC_Q_DN_IN] * s_dn_in[tid] + spk;
                    s_dn_dir[tid] = fc[FC_lal_coeffs + LC_Q_DN_DIR] * s_dn_dir[tid] + spk;
                }
                if (tid < n_in) s_in_prev[tid] = s_in[tid];
                __syncthreads();
                if (tid < n_in) {
                    float ge = g_lal18_cx[tid], gi = 0.0f;
                    int st = lal_dn_in_p[tid], en = lal_dn_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sk = s_dn_in[lal_dn_in_i[e]];
                        if (sk > 1e-6f) ge += fc[FC_lal_coeffs + LC_G_DN_IN] * lal_dn_in_w[e] * sk;
                    }
                    st = lal_mb_in_p[tid]; en = lal_mb_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sm = s17[lal_mb_in_i[e]];
                        if (sm > 1e-6f) {
                            float w = lal_mb_in_w[e];
                            if (w > 0.0f) ge += fc[FC_lal_coeffs + LC_G_MB_IN] * w * sm;
                            else gi += fc[FC_lal_coeffs + LC_G_MB_IN] * (-w) * sm;
                        }
                    }
                    if (sh_s_m20 > 1e-6f) {
                        float w0 = lal_rl_in[tid];
                        if (w0 > 0.0f) ge += fc[FC_lal_coeffs + LC_G_RL_IN] * w0 * sh_s_m20;
                        else if (w0 < 0.0f) gi += fc[FC_lal_coeffs + LC_G_RL_IN] * (-w0) * sh_s_m20;
                    }
                    if (sh_s_lal > 1e-6f) {
                        float w1 = lal_rl_in[n_in + tid];
                        if (w1 > 0.0f) ge += fc[FC_lal_coeffs + LC_G_RL_IN] * w1 * sh_s_lal;
                        else if (w1 < 0.0f) gi += fc[FC_lal_coeffs + LC_G_RL_IN] * (-w1) * sh_s_lal;
                    }
                    st = lal_in_in_p[tid]; en = lal_in_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float si_v = s_in_prev[lal_in_in_i[e]];
                        if (si_v > 1e-6f) gi += fc[FC_lal_coeffs + LC_G_IN_IN] * lal_in_in_w[e] * si_v;
                    }
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(fs[FS_vd_in + tid], fs[FS_vs_in + tid], fs[FS_ahp_in + tid], is[IS_ref_in + tid], ge, gi,
                                fc[FC_in_coba_coeffs + CC_INV_CD], fc[FC_in_coba_coeffs + CC_INV_CS],
                                fc[FC_in_coba_coeffs + CC_GLD], fc[FC_in_coba_coeffs + CC_GLS], fc[FC_in_coba_coeffs + CC_GC],
                                fc[FC_in_coba_coeffs + CC_E_EXC], fc[FC_in_coba_coeffs + CC_E_INH], fc[FC_in_coba_coeffs + CC_E_L],
                                fc[FC_in_coba_coeffs + CC_E_K], fc[FC_in_coba_coeffs + CC_V_TH], fc[FC_in_coba_coeffs + CC_V_RESET],
                                (int)fc[FC_in_coba_coeffs + CC_REF_STEPS], fc[FC_in_coba_coeffs + CC_Q_AHP], fc[FC_in_coba_coeffs + CC_DG_AHP],
                                &ovd, &ovs, &oahp, &orf, &osp);
                    fs[FS_vd_in + tid] = ovd; fs[FS_vs_in + tid] = ovs; fs[FS_ahp_in + tid] = oahp; is[IS_ref_in + tid] = orf;
                    float sn = s_in[tid] * fc[FC_lal_coeffs + LC_Q_IN_DN];
                    if (osp) { sn += 1.0f; spcnt[SP_in_sp + tid] += 1LL; }
                    s_in[tid] = sn;
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                }
                __syncthreads();
                if (tid < 4) {
                    float ge_dir = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        float w = lal_dn_dn[i * 4 + tid];
                        if (w > 0.0f) ge_dir += fc[FC_lal_coeffs + LC_G_DN_DIR] * w * s_dn_dir[i];
                    }
                    float gi_lal = 0.0f;
                    int st = lal_in_dn_p[tid], en = lal_in_dn_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        gi_lal += fc[FC_lal_coeffs + LC_G_IN_DN] * lal_in_dn_w[e] * s_in[lal_in_dn_i[e]];
                    }
                    g_dn_exc_dir[tid] = ge_dir; g_dn_inh_lal[tid] = gi_lal;
                }
            } else {
                if (tid < 4) { g_dn_exc_dir[tid] = 0.0f; g_dn_inh_lal[tid] = 0.0f; }
            }
            __syncthreads();

            // 4 DNs with Shaker I_A
            if (tid < 4) {
                float sbge = f_q_syn * fs[FS_s_bge + tid] + (fc[FC_g_bg_exc_ns] * bg_exc_f[tid]) * 0.2f;
                float sbgi = f_q_syn * fs[FS_s_bgi + tid] + (fc[FC_g_bg_inh_ns] * bg_inh_f[tid]) * 0.2f;
                fs[FS_s_bge + tid] = sbge; fs[FS_s_bgi + tid] = sbgi;
                int bidx = tid * 4;
                float svdn = 0.25f * (s_vdn_each[bidx] + s_vdn_each[bidx + 1] + s_vdn_each[bidx + 2] + s_vdn_each[bidx + 3]);
                float g_vis = f_g_vis_dn * svdn + g_lc10_dn[tid];
                float ge_d = 0.0f, gi_d = 0.0f;
                if (tid == 0) {
                    ge_d = fc[FC_g_dn0_base_ns] + g_vis + sbge + g_dn_exc_dir[0] + g_dn6_cx[0];
                    gi_d = fc[FC_g_m20_dn0_ns] * sh_s_m20 + sbgi + g_dn_inh_lal[0];
                } else if (tid == 1) {
                    ge_d = fc[FC_g_dn1_base_ns] + g_vis + sbge + fc[FC_g_35L_dn1_ns] * s17[2] + fc[FC_g_09R_dn1_ns] * s17[8] + g_dn_exc_dir[1] + g_dn6_cx[1];
                    gi_d = sbgi + g_dn_inh_lal[1];
                } else if (tid == 2) {
                    ge_d = fc[FC_g_dn2_base_ns] + g_vis + sbge + fc[FC_g_27L_dn2_ns] * s17[5] + fc[FC_g_27R_dn2_ns] * s17[9] + g_dn_exc_dir[2] + g_dn6_cx[2];
                    gi_d = fc[FC_g_32L_dn2_ns] * s17[1] + sbgi + g_dn_inh_lal[2];
                } else {
                    ge_d = fc[FC_g_dn3_base_ns] + g_vis + sbge + fc[FC_g_lal_dn3_ns] * sh_s_lal + g_dn_exc_dir[3] + g_dn6_cx[3];
                    gi_d = fc[FC_g_32L_dn3_ns] * s17[1] + sbgi + g_dn_inh_lal[3];
                }
                float ge_dp = ge_d > 0.0f ? ge_d : 0.0f;
                float gi_dp = gi_d > 0.0f ? gi_d : 0.0f;
                float vs_cur = fs[FS_vs_dn + tid], vd_cur = fs[FS_vd_dn + tid];
                float m_inf = 1.0f / (1.0f + expf(-(vs_cur - f_vhm_a) * f_inv_km_a));
                float h_inf = 1.0f / (1.0f + expf((vs_cur - f_vhh_a) * f_inv_kh_a));
                float m_dn = m_inf + (fs[FS_m_a_dn + tid] - m_inf) * f_qm_a_1ms;
                float h_dn = h_inf + (fs[FS_h_a_dn + tid] - h_inf) * f_qh_a_1ms;
                fs[FS_m_a_dn + tid] = m_dn; fs[FS_h_a_dn + tid] = h_dn;
                float ga_dn = f_g_bar_a_dn * (m_dn * m_dn * m_dn) * h_dn;

                const float dn_icd = fc[FC_dn_coba_coeffs + CC_INV_CD], dn_ics = fc[FC_dn_coba_coeffs + CC_INV_CS];
                const float dn_gld = fc[FC_dn_coba_coeffs + CC_GLD], dn_gls = fc[FC_dn_coba_coeffs + CC_GLS], dn_gc = fc[FC_dn_coba_coeffs + CC_GC];
                const float dn_ee = fc[FC_dn_coba_coeffs + CC_E_EXC], dn_ei = fc[FC_dn_coba_coeffs + CC_E_INH];
                const float dn_el = fc[FC_dn_coba_coeffs + CC_E_L], dn_ek = fc[FC_dn_coba_coeffs + CC_E_K];
                const float dn_vth = fc[FC_dn_coba_coeffs + CC_V_TH], dn_vrst = fc[FC_dn_coba_coeffs + CC_V_RESET];
                const int dn_ref = (int)fc[FC_dn_coba_coeffs + CC_REF_STEPS];
                float g_ahp_n = fc[FC_dn_coba_coeffs + CC_Q_AHP] * fs[FS_ahp_dn + tid];
                int rf = is[IS_ref_dn + tid], sp = 0;
                float vd_n, vs_n;
                if (rf > 0) {
                    vs_n = dn_vrst; rf -= 1;
                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;
                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei + dn_gc * dn_vrst;
                    float vd_inf = idt / gd;
                    vd_n = vd_inf + (vd_cur - vd_inf) * expf(-dn_icd * gd);
                } else {
                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;
                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei;
                    float gs = dn_gls + g_ahp_n + ga_dn + dn_gc;
                    float ist = dn_gls * dn_el + (g_ahp_n + ga_dn) * dn_ek;
                    float a11 = 1.0f + dn_icd * gd, a12 = -dn_icd * dn_gc;
                    float a21 = -dn_ics * dn_gc, a22 = 1.0f + dn_ics * gs;
                    float rhs_d = vd_cur + dn_icd * idt, rhs_s = vs_cur + dn_ics * ist;
                    float det = a11 * a22 - a12 * a21;
                    vd_n = (a22 * rhs_d - a12 * rhs_s) / det;
                    vs_n = (-a21 * rhs_d + a11 * rhs_s) / det;
                    if (vs_n >= dn_vth) {
                        vs_n = dn_vrst; rf = dn_ref; g_ahp_n += fc[FC_dn_coba_coeffs + CC_DG_AHP]; sp = 1;
                    } else rf = 0;
                }
                fs[FS_vd_dn + tid] = vd_n; fs[FS_vs_dn + tid] = vs_n; fs[FS_ahp_dn + tid] = g_ahp_n; is[IS_ref_dn + tid] = rf;
                dn_prev_sp[tid] = sp;
                if (vd_n < v_min_th) v_min_th = vd_n; if (vs_n < v_min_th) v_min_th = vs_n;
                if (vd_n > v_max_th) v_max_th = vd_n; if (vs_n > v_max_th) v_max_th = vs_n;
                if (sp) {
                    dn_fired_f[tid] = 1; spcnt[SP_dn + tid] += 1LL;
                    vnc_drive_5x4[s_i * 4 + tid] += 1.0f;
                }
            }
            __syncthreads();
        } // end 5ms substeps

        if (tid == 0) {
            dacc[DA_da_pam_acc] += 0.25 * (double)(c_pam[0] + c_pam[1] + c_pam[2] + c_pam[3]);
            dacc[DA_da_ppl1_acc] += 0.25 * (double)(c_ppl1[0] + c_ppl1[1] + c_ppl1[2] + c_ppl1[3]);
            if (is_global) {
                if (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3] > 0) is[IS_any_dn_cd] = gda_cd_frames;
                else if (is[IS_any_dn_cd] > 0) is[IS_any_dn_cd] -= 1;
            }
        }

        // 5. COBA VNC (4 channels in parallel)
        if (tid < 4) {
            const float* vc = fc + FC_vnc_coeffs;
            float* vst = fs + FS_vnc_st + tid * 28;
            float* vnk = fs + FS_vnc_neck + tid * NECK_LEN;
            int* vns = is + IS_vnc_nmj_s + tid * NMJ_LEN;
            int* vnf = is + IS_vnc_nmj_f + tid * NMJ_LEN;
            int* vne = is + IS_vnc_nmj_e + tid * NMJ_LEN;
            int step_ms = is[IS_step_ms_vnc];
            const int nk_del = (int)vc[VCF_NECK_DELAY], nm_del = (int)vc[VCF_NMJ_DELAY];
            const bool ext_on = vc[VCF_EXT_ENABLED] > 0.5f, feco_on = vc[VCF_FECO_ENABLED] > 0.5f;
            const float ee = vc[VCF_E_EXC], ei = vc[VCF_E_INH], el = vc[VCF_E_L], vr = vc[VCF_V_RESET];

            for (int s_i = 0; s_i < 5; ++s_i) {
                int n_slot = step_ms % NECK_LEN;
                int n_src = (step_ms - nk_del + 64 * NECK_LEN) % NECK_LEN;
                int nm_slot = step_ms % NMJ_LEN;
                int nm_src = (step_ms - nm_del + 64 * NMJ_LEN) % NMJ_LEN;
                vnk[n_slot] = vnc_drive_5x4[s_i * 4 + tid];
                float dn_arr = (step_ms >= nk_del) ? vnk[n_src] : 0.0f;
                float s_dn = vc[VCF_Q_DN] * vst[CV_S_DN] + dn_arr;
                vst[CV_S_DN] = s_dn;
                float fpos = feco_on ? vst[CV_FECO_POS] : 0.0f;
                float fvel = feco_on ? vst[CV_FECO_VEL] : 0.0f;

                float ext_snap_k = vnc_ext_snap[tid];
                float gi_ie_snap = ext_snap_k > 0.0f ? 0.5f * ext_snap_k : 0.0f;
                float gi_ii_snap = ext_snap_k > 0.0f ? ext_snap_k : 0.0f;

                float s_ie = vc[VCF_Q_PE] * vst[CV_S_IE], v_ie; int r_ie, sp_ie;
                coba_lif_dev(vst[CV_V_IE], (int)vst[CV_REF_IE], vc[VCF_INV_C_IN], vc[VCF_GL_IN],
                             vc[VCF_G_DN_IE] * s_dn, gi_ie_snap, ee, ei, el, vc[VCF_VTH_IE], vr, (int)vc[VCF_IN_REF],
                             &v_ie, &r_ie, &sp_ie);
                if (sp_ie) s_ie += 1.0f;
                vst[CV_V_IE] = v_ie; vst[CV_REF_IE] = (float)r_ie; vst[CV_S_IE] = s_ie;

                float s_ii = vc[VCF_Q_PI] * vst[CV_S_II], v_ii; int r_ii, sp_ii;
                coba_lif_dev(vst[CV_V_II], (int)vst[CV_REF_II], vc[VCF_INV_C_IN], vc[VCF_GL_IN],
                             vc[VCF_G_DN_II] * s_dn, vc[VCF_G_FP_II] * fpos + gi_ii_snap, ee, ei, el, vc[VCF_VTH_II], vr, (int)vc[VCF_IN_REF],
                             &v_ii, &r_ii, &sp_ii);
                if (sp_ii) s_ii += 1.0f;
                vst[CV_V_II] = v_ii; vst[CV_REF_II] = (float)r_ii; vst[CV_S_II] = s_ii;

                float v_ms; int r_ms, sp_ms;
                coba_lif_dev(vst[CV_V_MS], (int)vst[CV_REF_MS], vc[VCF_INV_C_S], vc[VCF_GL_S],
                             vc[VCF_G_IE_S] * s_ie, 0.0f, ee, ei, el, vc[VCF_VTH_S], vr, (int)vc[VCF_REF_S],
                             &v_ms, &r_ms, &sp_ms);
                vst[CV_V_MS] = v_ms; vst[CV_REF_MS] = (float)r_ms;

                float v_mf; int r_mf, sp_mf;
                coba_lif_dev(vst[CV_V_MF], (int)vst[CV_REF_MF], vc[VCF_INV_C_F], vc[VCF_GL_F],
                             vc[VCF_G_IE_F] * s_ie, 0.0f, ee, ei, el, vc[VCF_VTH_F], vr, (int)vc[VCF_REF_F],
                             &v_mf, &r_mf, &sp_mf);
                vst[CV_V_MF] = v_mf; vst[CV_REF_MF] = (float)r_mf;

                float v_me = vst[CV_V_ME]; int r_me, sp_me = 0;
                if (ext_on) {
                    coba_lif_dev(v_me, (int)vst[CV_REF_ME], vc[VCF_INV_C_E], vc[VCF_GL_E],
                                 vc[VCF_G_EXT_TONIC] + vc[VCF_G_FP_EXT] * fpos + vc[VCF_G_FV_EXT] * fvel + gi_ii_snap,
                                 vc[VCF_G_II_EXT] * s_ii, ee, ei, el, vc[VCF_VTH_E], vr, (int)vc[VCF_REF_E],
                                 &v_me, &r_me, &sp_me);
                    vst[CV_V_ME] = v_me; vst[CV_REF_ME] = (float)r_me;
                }
                v_min_th = fminf(v_min_th, fminf(fminf(v_ie, v_ii), fminf(fminf(v_ms, v_mf), v_me)));
                v_max_th = fmaxf(v_max_th, fmaxf(fmaxf(v_ie, v_ii), fmaxf(fmaxf(v_ms, v_mf), v_me)));

                spcnt[SP_vnc + tid * 5 + 0] += (long long)sp_ie;
                spcnt[SP_vnc + tid * 5 + 1] += (long long)sp_ii;
                spcnt[SP_vnc + tid * 5 + 2] += (long long)sp_ms;
                spcnt[SP_vnc + tid * 5 + 3] += (long long)sp_mf;
                spcnt[SP_vnc + tid * 5 + 4] += (long long)sp_me;

                vns[nm_slot] = sp_ms; vnf[nm_slot] = sp_mf; vne[nm_slot] = sp_me;
                int arr_s = step_ms >= nm_del ? vns[nm_src] : 0;
                int arr_f = step_ms >= nm_del ? vnf[nm_src] : 0;
                int arr_e = step_ms >= nm_del ? vne[nm_src] : 0;

                float us = vc[VCF_U0_S] + (vst[CV_U_S] - vc[VCF_U0_S]) * vc[VCF_Q_FAC_S];
                float xs = 1.0f - (1.0f - vst[CV_X_S]) * vc[VCF_Q_REC_S], rel_s = 0.0f;
                if (arr_s) { us = us + vc[VCF_U0_S] * (1.0f - us); rel_s = (us * xs) / vc[VCF_U0_S]; xs *= (1.0f - us); }
                vst[CV_U_S] = us; vst[CV_X_S] = xs;

                float uf = vc[VCF_U0_F] + (vst[CV_U_F] - vc[VCF_U0_F]) * vc[VCF_Q_FAC_F];
                float xf = 1.0f - (1.0f - vst[CV_X_F]) * vc[VCF_Q_REC_F], rel_f = 0.0f;
                if (arr_f) { uf = uf + vc[VCF_U0_F] * (1.0f - uf); rel_f = (uf * xf) / vc[VCF_U0_F]; xf *= (1.0f - uf); }
                vst[CV_U_F] = uf; vst[CV_X_F] = xf;

                float ue = vc[VCF_U0_E] + (vst[CV_U_E] - vc[VCF_U0_E]) * vc[VCF_Q_FAC_E];
                float xe = 1.0f - (1.0f - vst[CV_X_E]) * vc[VCF_Q_REC_E], rel_e = 0.0f;
                if (arr_e) { ue = ue + vc[VCF_U0_E] * (1.0f - ue); rel_e = (ue * xe) / vc[VCF_U0_E]; xe *= (1.0f - ue); }
                vst[CV_U_E] = ue; vst[CV_X_E] = xe;

                float cas = vc[VCF_Q_CA_S] * vst[CV_CA_S] + rel_s;
                float fs_v = vst[CV_F_S] + vc[VCF_A_F_S] * (vc[VCF_K_F_S] * cas - vst[CV_F_S]);
                vst[CV_CA_S] = cas; vst[CV_F_S] = fs_v;

                float caf = vc[VCF_Q_CA_F] * vst[CV_CA_F] + rel_f;
                float ff_v = vst[CV_F_F] + vc[VCF_A_F_F] * (vc[VCF_K_F_F] * caf - vst[CV_F_F]);
                vst[CV_CA_F] = caf; vst[CV_F_F] = ff_v;

                float cae = vc[VCF_Q_CA_E] * vst[CV_CA_E] + rel_e;
                float fe_v = vst[CV_F_E] + vc[VCF_A_F_E] * (vc[VCF_K_F_E] * cae - vst[CV_F_E]);
                vst[CV_CA_E] = cae; vst[CV_F_E] = fe_v;

                float x_prev = vst[CV_X_JOINT];
                float xj = (fs_v + ff_v) - fe_v;
                vst[CV_X_JOINT] = xj;
                float pr = xj > 0.0f ? xj : 0.0f;
                float vr_ = xj > 0.0f ? (xj - x_prev) * 1000.0f : 0.0f;
                float vp_ = vr_ > 0.0f ? vr_ : 0.0f;
                vst[CV_FECO_POS] += vc[VCF_A_FECO] * (pr - vst[CV_FECO_POS]);
                vst[CV_FECO_VEL] += vc[VCF_A_FECO] * (vp_ - vst[CV_FECO_VEL]);
                step_ms += 1;
            }
            if (tid == 0) is[IS_step_ms_vnc] = step_ms;
            switch_val[tid] = vst[CV_X_JOINT];
        }
        __syncthreads();

        // 6. Key actuation & 5ms Plasticity
        const int t_ms = (f_glob + 1) * 5;
        if (tid < 4) {
            float xj = switch_val[tid];
            int pr = is[IS_pressed + tid], lup = is[IS_last_up + tid];
            int nd = 0, nu = 0;
            if (pr == 0 && xj >= fc[FC_x_on] && (t_ms - lup >= min_rel) && (t_ms + 30 <= n_frames_b * 5)) {
                pr = 1; nd = 1;
            } else if (pr == 1 && xj <= fc[FC_x_off]) {
                pr = 0; lup = t_ms; nu = 1;
            }
            is[IS_pressed + tid] = pr; is[IS_last_up + tid] = lup;
            new_down_k[tid] = nd; new_up_k[tid] = nu;
            if (is_global) {
                float ak = dn_fired_f[tid] == 1 ? 1.0f : 0.0f;
                if (sh_kc_vis_act > 0.0f) fs[FS_p_dn + tid] += fc[FC_alpha_p] * (ak - fs[FS_p_dn + tid]);
                fs[FS_r_dn_hz + tid] = fc[FC_q_rate] * fs[FS_r_dn_hz + tid] + (1.0f - fc[FC_q_rate]) * (ak / 0.005f);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int mask = 0;
            for (int k = 0; k < 4; ++k) {
                if (new_down_k[k]) mask |= (1u << k);
                if (new_up_k[k] || (f_glob == n_frames_b - 1 && is[IS_pressed + k] == 1)) mask |= (1u << (4 + k));
            }
            out_ev[(size_t)b * chunk_len + cf] = (unsigned char)mask;
        }

        if (f_rate <= 0.0f) {
            __syncthreads();
            continue;
        }

        // Shaping / Target matching + LN interval reinforcement (4 threads)
        if (tid < 4) {
            float em = 0.0f;
            int st_idx = ic[IC_t_st0 + tid], en_idx = ic[IC_t_st0 + tid + 1];
            int jp = is[IS_j_ptr + tid];
            bool ev = new_down_k[tid] == 1;
            const float* win5 = fc + FC_shaping_windows_5;
            const float* util6 = fc + FC_shaping_utility_6;
            if (st_idx + jp < en_idx) {
                int target = tgt_b[st_idx + jp];
                int outc = -1;
                if ((float)(t_ms - target) > win5[4]) outc = 5;
                else if (ev) outc = judge_shaping_dev((float)(t_ms - target), win5);
                if (outc >= 0) {
                    em = util6[outc];
                    int ln_e = tln_b[st_idx + jp];
                    if (ln_e >= 0 && outc < 5) is[IS_active_ln_end + tid] = ln_e;
                    is[IS_j_ptr + tid] = jp + 1;
                }
            }
            emitted_k[tid] = em;
        }
        __syncthreads();

        if (tid == 0) {
            float g_us_e = fc[FC_g_us_exc_ns];
            if (is_global) {
                float any_pos = 0.0f, any_neg = 0.0f, any_om = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    float ps = emitted_k[k];
                    if (ps > 0.0f) any_pos += ps;
                    else if (ps < 0.0f) any_neg += (-ps) * fc[FC_miss_drive];
                    else if (new_down_k[k] == 1) any_om += fc[FC_omission_drive];
                }
                if (any_pos > 0.0f) {
                    float np_ = any_pos - fc[FC_cost];
                    if (np_ > 0.0f) g_us_pam[0] += g_us_e * np_;
                }
                float neg_s = any_neg + any_om;
                if (neg_s > 0.0f) g_us_ppl1[0] += g_us_e * neg_s;
            } else {
                const float* lnw5 = fc + FC_ln_tail_windows_5;
                const float* util6 = fc + FC_shaping_utility_6;
                for (int k = 0; k < 4; ++k) {
                    bool ev = new_down_k[k] == 1;
                    float ps = emitted_k[k];
                    int aln = is[IS_active_ln_end + k];
                    if (ps != 0.0f) {
                        float scp = ps > 0.0f ? ps : ps * fc[FC_miss_drive];
                        float ns = scp - (ev ? fc[FC_cost] : 0.0f);
                        if (ns > 0.0f) g_us_pam[k] += g_us_e * ns;
                        else if (ns < 0.0f) g_us_ppl1[k] += g_us_e * (-ns);
                    } else if (ev && aln < 0) {
                        g_us_ppl1[k] += g_us_e * fc[FC_omission_drive];
                    }
                    if (aln > 0) {
                        float tail_tol = lnw5[4];
                        if (t_ms < aln - 25) {
                            if (new_up_k[k] == 1) { g_us_ppl1[k] += g_us_e * 0.35f; is[IS_active_ln_end + k] = -1; }
                            else if (is[IS_pressed + k] == 1) g_us_pam[k] += g_us_e * 0.025f;
                        } else {
                            if (new_up_k[k] == 1) {
                                int outc_t = judge_shaping_dev((float)(t_ms - aln), lnw5);
                                if (outc_t >= 0 && outc_t < 5) {
                                    float ut_t = util6[outc_t];
                                    if (ut_t > 0.0f) g_us_pam[k] += g_us_e * ut_t;
                                } else {
                                    g_us_ppl1[k] += g_us_e * 0.35f;
                                }
                                is[IS_active_ln_end + k] = -1;
                            } else if ((float)(t_ms - aln) > tail_tol) {
                                g_us_ppl1[k] += g_us_e * 0.03f;
                                if ((float)(t_ms - aln) > tail_tol + 80.0f) is[IS_active_ln_end + k] = -1;
                            }
                        }
                    }
                }
            }

            // NO/cGMP
            float inv_n_dan_dt = 1.0f / ((float)n_dan_pool * 0.005f);
            float q_nos = fc[FC_q_nos], q_cgmp = fc[FC_q_cgmp], khalf = fc[FC_k_no_half_hz];
            for (int k = 0; k < n_active_pools; ++k) {
                float rpk = (float)sp_pam_f[k] * inv_n_dan_dt;
                float rnk = (float)sp_ppl1_f[k] * inv_n_dan_dt;
                float np_ = q_nos * fs[FS_nos_dan + k] + (1.0f - q_nos) * rpk;
                float nn_ = q_nos * fs[FS_nos_dan + 4 + k] + (1.0f - q_nos) * rnk;
                fs[FS_nos_dan + k] = np_; fs[FS_nos_dan + 4 + k] = nn_;
                float ep = np_ - 2.0f; if (ep < 0.0f) ep = 0.0f;
                float en_ = nn_ - 2.0f; if (en_ < 0.0f) en_ = 0.0f;
                fs[FS_cgmp_dan + k] = q_cgmp * fs[FS_cgmp_dan + k] + (1.0f - q_cgmp) * (ep / (khalf + ep));
                fs[FS_cgmp_dan + 4 + k] = q_cgmp * fs[FS_cgmp_dan + 4 + k] + (1.0f - q_cgmp) * (en_ / (khalf + en_));
            }
            if (is_global) {
                float cgp0 = fs[FS_cgmp_dan + 0], cgn0 = fs[FS_cgmp_dan + 4];
                for (int k = 1; k < 4; ++k) { fs[FS_cgmp_dan + k] = cgp0; fs[FS_cgmp_dan + 4 + k] = cgn0; }
            }
            double cacc = 0.0;
            for (int k = 0; k < 8; ++k) cacc += (double)fs[FS_cgmp_dan + k];
            dacc[DA_cgmp_acc] += 0.125 * cacc;
        }
        __syncthreads();

        // DopR1/Desens/DopR2 (4 threads) + global homeo h17 (17 threads)
        if (tid < 4) {
            float cp = c_pam[tid], cn = c_ppl1[tid];
            float n1 = fc[FC_n1], e50n = fc[FC_ec50_d1_n1];
            float cp_n = cp > 0.0f ? powf(cp, n1) : 0.0f;
            float cn_n = cn > 0.0f ? powf(cn, n1) : 0.0f;
            float gp1 = cp > 0.0f ? (cp_n / (cp_n + e50n)) : 0.0f;
            float gn1 = cn > 0.0f ? (cn_n / (cn_n + e50n)) : 0.0f;
            fs[FS_gd1p + tid] = gp1; fs[FS_gd1n + tid] = gn1;
            float php = gp1 - fc[FC_d1_des_frac] * fs[FS_d1_des_dan + tid];
            float phn = gn1 - fc[FC_d1_des_frac] * fs[FS_d1_des_dan + 4 + tid];
            fs[FS_gsp + tid] = php > 0.0f ? php : 0.0f;
            fs[FS_gsn + tid] = phn > 0.0f ? phn : 0.0f;
            fs[FS_d1_des_dan + tid] = fc[FC_q_des] * fs[FS_d1_des_dan + tid] + (1.0f - fc[FC_q_des]) * gp1;
            fs[FS_d1_des_dan + 4 + tid] = fc[FC_q_des] * fs[FS_d1_des_dan + 4 + tid] + (1.0f - fc[FC_q_des]) * gn1;

            float e50_2 = fc[FC_ec50_d2];
            float gp2 = cp > 0.0f ? cp / (cp + e50_2) : 0.0f;
            float gn2 = cn > 0.0f ? cn / (cn + e50_2) : 0.0f;
            float gqp = fs[FS_gq_dan + tid], gqn = fs[FS_gq_dan + 4 + tid];
            float q2p = gp2 > gqp ? fc[FC_q_gq_up] : fc[FC_q_gq_dn];
            float q2n = gn2 > gqn ? fc[FC_q_gq_up] : fc[FC_q_gq_dn];
            gqp = q2p * gqp + (1.0f - q2p) * gp2;
            gqn = q2n * gqn + (1.0f - q2n) * gn2;
            fs[FS_gq_dan + tid] = gqp; fs[FS_gq_dan + 4 + tid] = gqn;
            float exc2 = 0.5f * ((gqp - fc[FC_gq_basal]) + (gqn - fc[FC_gq_basal]));
            fs[FS_d2_boost + tid] = 1.0f + fc[FC_dop1r2_homeo_gain] * (exc2 > 0.0f ? exc2 : 0.0f);
        }
        if (is_global && tid < 17) {
            int kd = (tid < 7) ? edge_kd_l[mptr_l[tid]] : (tid < 11 ? (tid - 7) : edge_kd_a[mptr_a[tid - 11]]);
            float rt = fc[FC_gda_k_vis_target] * fs[FS_r_vis_dn_ema + kd];
            float hs = fs[FS_h17 + tid] + fc[FC_gda_eta_h_syn] * (rt - fs[FS_r_dn_hz + kd]) * 0.005f;
            float hmin = fc[FC_gda_h_min], hmax = fc[FC_gda_h_max];
            fs[FS_h17 + tid] = hs > hmax ? hmax : (hs < hmin ? hmin : hs);
        }
        __syncthreads();

        // Parallel Molecular cAMP/PKA/NO/5-HT Plasticity across ALL 256 threads
        const float f_cw1mq = fc[FC_c_wait] * (1.0f - fc[FC_q_wait]);
        const float f_kinh = fc[FC_k_inh];
        const float f_ht_l = dpm_5ht[0], f_ht_r = dpm_5ht[1], f_ht_m = 0.5f * (f_ht_l + f_ht_r);
        const float f_k5ht = fc[FC_k_5ht], f_leak = fc[FC_dpm_cons_leak];
        const float g5_l = f_leak + (1.0f - f_leak) * (f_ht_l > 0.0f ? f_ht_l / (f_ht_l + f_k5ht) : 0.0f);
        const float g5_r = f_leak + (1.0f - f_leak) * (f_ht_r > 0.0f ? f_ht_r / (f_ht_r + f_k5ht) : 0.0f);
        const float g5_m = f_leak + (1.0f - f_leak) * (f_ht_m > 0.0f ? f_ht_m / (f_ht_m + f_k5ht) : 0.0f);
        const float anc_g = fc[FC_ltm_anchor_rate] * 0.005f, anc_ab = fc[FC_ltm_anchor_rate_ab] * 0.005f;
        const float inv_dnc = 1.0f / (fc[FC_k_dunce] > 1e-6f ? fc[FC_k_dunce] : 1e-6f);
        const float no_dt_g = fc[FC_nos_scale] * fc[FC_k_no_opp] * 0.005f;
        const float no_dt_ab = no_dt_g * fc[FC_no_ab_scale];
        const float q_camp = fc[FC_q_camp], one_m_qcamp = 1.0f - q_camp, th_pka = fc[FC_theta_pka];
        const float w_max = fc[FC_w_max], w_mid = fc[FC_w_mid], inv_wmax = 1.0f / w_max;
        const float homeo_dt = fc[FC_homeo_rate] * 0.005f;
        const int any_dn_cd = is[IS_any_dn_cd];

        // KC_gd Left (556 edges)
        for (int e = tid; e < n_el; e += 256) {
            int m = edge_m_l[e], kd = edge_kd_l[e], u_g = edge_u_l[e];
            float rcu = fs[FS_rcam_g + u_g];
            float et_v = fs[FS_et_l + e], ew_v = fs[FS_ew_l + e];
            if (dn_fired_f[kd] == 1) { et_v = rcu; fs[FS_et_l + e] = et_v; }
            else if (!is_global) {
                float eff = rcu - f_kinh * et_v;
                if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[FS_ew_l + e] = ew_v; }
            }
            float zt, zw;
            if (is_global) {
                float zk = et_v - fs[FS_p_dn + kd] * rcu;
                zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;
            } else { zt = et_v; zw = ew_v; }
            float kr_gp = fc[FC_k_rut] * fs[FS_gsp + kd] * inv_dnc;
            float kr_gn = fc[FC_k_rut] * fs[FS_gsn + kd] * inv_dnc;
            float bp = fc[FC_k_basal_ac] * fs[FS_gd1p + kd] * inv_dnc;
            float bn = fc[FC_k_basal_ac] * fs[FS_gd1n + kd] * inv_dnc;
            float c1 = q_camp * fs[FS_cpt_l + e] + one_m_qcamp * (kr_gp * zt + bp);
            float c2 = q_camp * fs[FS_cpw_l + e] + one_m_qcamp * (kr_gp * zw + bp);
            float c3 = q_camp * fs[FS_cnt_l + e] + one_m_qcamp * (kr_gn * zt + bn);
            float c4 = q_camp * fs[FS_cnw_l + e] + one_m_qcamp * (kr_gn * zw + bn);
            fs[FS_cpt_l + e] = c1; fs[FS_cpw_l + e] = c2; fs[FS_cnt_l + e] = c3; fs[FS_cnw_l + e] = c4;
            float wpc = fs[FS_wpf_l + e], wnc = fs[FS_wnf_l + e], dp = 0.0f, dn = 0.0f;
            float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;
            if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }
            if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }
            if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }
            if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }
            if (no_dt_g > 0.0f) {
                float nog = no_dt_g * (0.25f + 0.75f * rcu);
                float cgp = fs[FS_cgmp_dan + kd], cgn = fs[FS_cgmp_dan + 4 + kd];
                dp += nog * (cgn * (w_max - wpc) - cgp * wpc);
                dn += nog * (cgp * (w_max - wnc) - cgn * wnc);
            }
            float hs = homeo_dt * fs[FS_d2_boost + kd];
            float wps_v = fs[FS_wps_l + e], wns_v = fs[FS_wns_l + e];
            dp += hs * (w_mid - wpc) + anc_g * (wps_v - wpc);
            dn += hs * (w_mid - wnc) + anc_g * (wns_v - wnc);
            float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));
            float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));
            float qc = expf(-0.005f * g5_l / fc[FC_tau_cons_17 + m]);
            fs[FS_wpf_l + e] = wp; fs[FS_wnf_l + e] = wn;
            fs[FS_wps_l + e] = qc * wps_v + (1.0f - qc) * wp;
            fs[FS_wns_l + e] = qc * wns_v + (1.0f - qc) * wn;
        }

        // KC_gd Right (332 edges)
        for (int e = tid; e < n_er; e += 256) {
            int kd = edge_m_r[e], u_g = edge_u_r[e];
            float rcu = fs[FS_rcam_g + u_g];
            float et_v = fs[FS_et_r + e], ew_v = fs[FS_ew_r + e];
            if (dn_fired_f[kd] == 1) { et_v = rcu; fs[FS_et_r + e] = et_v; }
            else if (!is_global) {
                float eff = rcu - f_kinh * et_v;
                if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[FS_ew_r + e] = ew_v; }
            }
            float zt, zw;
            if (is_global) {
                float zk = et_v - fs[FS_p_dn + kd] * rcu;
                zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;
            } else { zt = et_v; zw = ew_v; }
            float kr_gp = fc[FC_k_rut] * fs[FS_gsp + kd] * inv_dnc;
            float kr_gn = fc[FC_k_rut] * fs[FS_gsn + kd] * inv_dnc;
            float bp = fc[FC_k_basal_ac] * fs[FS_gd1p + kd] * inv_dnc;
            float bn = fc[FC_k_basal_ac] * fs[FS_gd1n + kd] * inv_dnc;
            float c1 = q_camp * fs[FS_cpt_r + e] + one_m_qcamp * (kr_gp * zt + bp);
            float c2 = q_camp * fs[FS_cpw_r + e] + one_m_qcamp * (kr_gp * zw + bp);
            float c3 = q_camp * fs[FS_cnt_r + e] + one_m_qcamp * (kr_gn * zt + bn);
            float c4 = q_camp * fs[FS_cnw_r + e] + one_m_qcamp * (kr_gn * zw + bn);
            fs[FS_cpt_r + e] = c1; fs[FS_cpw_r + e] = c2; fs[FS_cnt_r + e] = c3; fs[FS_cnw_r + e] = c4;
            float wpc = fs[FS_wpf_r + e], wnc = fs[FS_wnf_r + e], dp = 0.0f, dn = 0.0f;
            float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;
            if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }
            if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }
            if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }
            if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }
            if (no_dt_g > 0.0f) {
                float nog = no_dt_g * (0.25f + 0.75f * rcu);
                float cgp = fs[FS_cgmp_dan + kd], cgn = fs[FS_cgmp_dan + 4 + kd];
                dp += nog * (cgn * (w_max - wpc) - cgp * wpc);
                dn += nog * (cgp * (w_max - wnc) - cgn * wnc);
            }
            float hs = homeo_dt * fs[FS_d2_boost + kd];
            float wps_v = fs[FS_wps_r + e], wns_v = fs[FS_wns_r + e];
            dp += hs * (w_mid - wpc) + anc_g * (wps_v - wpc);
            dn += hs * (w_mid - wnc) + anc_g * (wns_v - wnc);
            float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));
            float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));
            float qc = expf(-0.005f * g5_r / fc[FC_tau_cons_17 + 7 + kd]);
            fs[FS_wpf_r + e] = wp; fs[FS_wnf_r + e] = wn;
            fs[FS_wps_r + e] = qc * wps_v + (1.0f - qc) * wp;
            fs[FS_wns_r + e] = qc * wns_v + (1.0f - qc) * wn;
        }

        // KC_abp (273 edges)
        if (f_kcabp_scale > 0.0f) {
            for (int e = tid; e < n_ea; e += 256) {
                int a = edge_m_a[e], kd = edge_kd_a[e], u_a = edge_u_a[e];
                float rcu = fs[FS_rcam_a + u_a];
                float et_v = fs[FS_et_a + e], ew_v = fs[FS_ew_a + e];
                if (dn_fired_f[kd] == 1) { et_v = rcu; fs[FS_et_a + e] = et_v; }
                else if (!is_global) {
                    float eff = rcu - f_kinh * et_v;
                    if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[FS_ew_a + e] = ew_v; }
                }
                float zt, zw;
                if (is_global) {
                    float zk = et_v - fs[FS_p_dn + kd] * rcu;
                    zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;
                } else { zt = et_v; zw = ew_v; }
                float kr_gp = fc[FC_k_rut] * fs[FS_gsp + kd] * inv_dnc;
                float kr_gn = fc[FC_k_rut] * fs[FS_gsn + kd] * inv_dnc;
                float bp = fc[FC_k_basal_ac] * fs[FS_gd1p + kd] * inv_dnc;
                float bn = fc[FC_k_basal_ac] * fs[FS_gd1n + kd] * inv_dnc;
                float c1 = q_camp * fs[FS_cpt_a + e] + one_m_qcamp * (kr_gp * zt + bp);
                float c2 = q_camp * fs[FS_cpw_a + e] + one_m_qcamp * (kr_gp * zw + bp);
                float c3 = q_camp * fs[FS_cnt_a + e] + one_m_qcamp * (kr_gn * zt + bn);
                float c4 = q_camp * fs[FS_cnw_a + e] + one_m_qcamp * (kr_gn * zw + bn);
                fs[FS_cpt_a + e] = c1; fs[FS_cpw_a + e] = c2; fs[FS_cnt_a + e] = c3; fs[FS_cnw_a + e] = c4;
                float wpc = fs[FS_wpf_a + e], wnc = fs[FS_wnf_a + e], dp = 0.0f, dn = 0.0f;
                float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;
                if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }
                if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }
                if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }
                if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }
                if (no_dt_ab > 0.0f) {
                    float nog = no_dt_ab * (0.25f + 0.75f * rcu);
                    float cgp = fs[FS_cgmp_dan + kd], cgn = fs[FS_cgmp_dan + 4 + kd];
                    dp += nog * (cgn * (w_max - wpc) - cgp * wpc);
                    dn += nog * (cgp * (w_max - wnc) - cgn * wnc);
                }
                float hs = homeo_dt * fs[FS_d2_boost + kd];
                float wps_v = fs[FS_wps_a + e], wns_v = fs[FS_wns_a + e];
                dp += hs * (w_mid - wpc) + anc_ab * (wps_v - wpc);
                dn += hs * (w_mid - wnc) + anc_ab * (wns_v - wnc);
                float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));
                float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));
                float qc = expf(-0.005f * g5_m / fc[FC_tau_cons_17 + 11 + a]);
                fs[FS_wpf_a + e] = wp; fs[FS_wnf_a + e] = wn;
                fs[FS_wps_a + e] = qc * wps_v + (1.0f - qc) * wp;
                fs[FS_wns_a + e] = qc * wns_v + (1.0f - qc) * wn;
            }
        }

        // Audio -> MBON17 (17 * n_aud <= 408 edges)
        if (f_audio_scale > 0.0f) {
            for (int idx = tid; idx < 17 * n_aud; idx += 256) {
                int m = idx / n_aud;
                if (m >= 11 && f_kcabp_scale <= 0.0f) continue;
                int kd = (m < 7) ? edge_kd_l[mptr_l[m]] : (m < 11 ? (m - 7) : edge_kd_a[mptr_a[m - 11]]);
                float rcu = fs[FS_aef_17 + idx];
                float et_v = fs[FS_aet_17 + idx], ew_v = fs[FS_aew_17 + idx];
                if (dn_fired_f[kd] == 1) { et_v = rcu; fs[FS_aet_17 + idx] = et_v; }
                else if (!is_global) {
                    float eff = rcu - f_kinh * et_v;
                    if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[FS_aew_17 + idx] = ew_v; }
                }
                float zt, zw;
                if (is_global) {
                    float zk = et_v - fs[FS_p_dn + kd] * rcu;
                    zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;
                } else { zt = et_v; zw = ew_v; }
                float kr_gp = fc[FC_k_rut] * fs[FS_gsp + kd] * inv_dnc;
                float kr_gn = fc[FC_k_rut] * fs[FS_gsn + kd] * inv_dnc;
                float bp = fc[FC_k_basal_ac] * fs[FS_gd1p + kd] * inv_dnc;
                float bn = fc[FC_k_basal_ac] * fs[FS_gd1n + kd] * inv_dnc;
                float c1 = q_camp * fs[FS_acpt_17 + idx] + one_m_qcamp * (kr_gp * zt + bp);
                float c2 = q_camp * fs[FS_acpw_17 + idx] + one_m_qcamp * (kr_gp * zw + bp);
                float c3 = q_camp * fs[FS_acnt_17 + idx] + one_m_qcamp * (kr_gn * zt + bn);
                float c4 = q_camp * fs[FS_acnw_17 + idx] + one_m_qcamp * (kr_gn * zw + bn);
                fs[FS_acpt_17 + idx] = c1; fs[FS_acpw_17 + idx] = c2; fs[FS_acnt_17 + idx] = c3; fs[FS_acnw_17 + idx] = c4;
                float wpc = fs[FS_awpf_17 + idx], wnc = fs[FS_awnf_17 + idx], dp = 0.0f, dn = 0.0f;
                float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;
                if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }
                if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }
                if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }
                if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }
                float ndt = (m < 11) ? no_dt_g : no_dt_ab;
                if (ndt > 0.0f) {
                    float nog = ndt * (0.25f + 0.75f * rcu);
                    float cgp = fs[FS_cgmp_dan + kd], cgn = fs[FS_cgmp_dan + 4 + kd];
                    dp += nog * (cgn * (w_max - wpc) - cgp * wpc);
                    dn += nog * (cgp * (w_max - wnc) - cgn * wnc);
                }
                float anc_ = (m < 11) ? anc_g : anc_ab;
                float hs = homeo_dt * fs[FS_d2_boost + kd];
                float wps_v = fs[FS_awps_17 + idx], wns_v = fs[FS_awns_17 + idx];
                dp += hs * (w_mid - wpc) + anc_ * (wps_v - wpc);
                dn += hs * (w_mid - wnc) + anc_ * (wns_v - wnc);
                float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));
                float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));
                float g5 = (m < 7) ? g5_l : (m < 11 ? g5_r : g5_m);
                float qc = expf(-0.005f * g5 / fc[FC_tau_cons_17 + m]);
                fs[FS_awpf_17 + idx] = wp; fs[FS_awnf_17 + idx] = wn;
                fs[FS_awps_17 + idx] = qc * wps_v + (1.0f - qc) * wp;
                fs[FS_awns_17 + idx] = qc * wns_v + (1.0f - qc) * wn;
            }
        }
        __syncthreads();
    } // end cf loop

    // Store back shared vectors & min/max voltages at end of kernel launch
    for (int u = tid; u < 295; u += 256) { fs[FS_s_vpn + u] = s_vpn[u]; fs[FS_s_g + u] = s_g[u]; }
    if (tid < 128) fs[FS_s_a + tid] = s_a[tid];
    if (tid < n_fb) fs[FS_s_fb + tid] = s_fb[tid];
    if (tid < n_col) fs[FS_s_col + tid] = s_col[tid];
    if (tid < 24) fs[FS_s_p3 + tid] = s_p3[tid];
    if (tid < n_in) fs[FS_s_in + tid] = s_in[tid];
    if (tid < 17) {
        fs[FS_s_m17 + tid] = s17[tid];
        fs[FS_ge_m17 + tid] = ge_m17[tid];
        fs[FS_gi_m17 + tid] = gi_m17[tid];
    }
    if (tid < 8) fs[FS_s_fbn8 + tid] = s_fbn8[tid];
    if (tid < n_aud) fs[FS_s_aud + tid] = s_aud[tid];
    if (tid < 16) { fs[FS_s_vdn_each + tid] = s_vdn_each[tid]; fs[FS_g_in_vdn + tid] = g_in_vdn[tid]; }
    if (tid < 2) {
        fs[FS_s_apl + tid] = s_apl[tid]; fs[FS_v_apl_mv + tid] = v_apl_mv[tid];
        fs[FS_v_dpm_mv + tid] = v_dpm_mv[tid]; fs[FS_v_dpm + tid] = v_dpm[tid];
        fs[FS_s_dpm_gaba + tid] = s_dpm_gaba[tid]; fs[FS_dpm_5ht + tid] = dpm_5ht[tid];
    }
    if (tid < 4) {
        fs[FS_s_dn_in + tid] = s_dn_in[tid]; fs[FS_s_dn_dir + tid] = s_dn_dir[tid];
        is[IS_dn_prev_sp + tid] = dn_prev_sp[tid];
        fs[FS_s_dan_pool + tid] = s_pam_pool[tid]; fs[FS_s_dan_pool + 4 + tid] = s_ppl1_pool[tid];
        fs[FS_c_dan + tid] = c_pam[tid]; fs[FS_c_dan + 4 + tid] = c_ppl1[tid];
        fs[FS_g_us_dan + tid] = g_us_pam[tid]; fs[FS_g_us_dan + 4 + tid] = g_us_ppl1[tid];
    }
    red0[tid] = v_min_th;
    red1[tid] = v_max_th;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (red0[tid + s] < red0[tid]) red0[tid] = red0[tid + s];
            if (red1[tid + s] > red1[tid]) red1[tid] = red1[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dacc[DA_v_min_all] = (double)red0[0];
        dacc[DA_v_max_all] = (double)red1[0];
    }
}
"""


@lru_cache(maxsize=2)
def _compile_v2_cuda_kernel():
    helpers, kernel_src = _V2_CUDA_BODY.split('extern "C"', 1)
    return torch.cuda._compile_kernel(
        'extern "C"' + kernel_src,
        "v2_gpu_chunk_kernel",
        header_code=_build_cuda_defines() + helpers,
        nvcc_options=["--use_fast_math"],
    )


def _match_targets_ln_ends(targets_per_key, ln_intervals_per_key) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten targets per key and align each target with its LN interval end_t (or -1)."""
    t_arrays = [np.asarray(t, dtype=np.int32) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int32)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int32)
    t_ln_end = np.full(len(t_flat), -1, dtype=np.int32)
    if ln_intervals_per_key is not None and len(t_flat) > 0:
        for k in range(4):
            iv = np.asarray(ln_intervals_per_key[k], dtype=np.int64).reshape(-1, 2)
            if len(iv) == 0:
                continue
            p = 0
            st = int(starts[k])
            en = int(starts[k + 1])
            for idx in range(st, en):
                tgt = int(t_flat[idx])
                while p < len(iv) and int(iv[p, 0]) < tgt:
                    p += 1
                if p < len(iv) and int(iv[p, 0]) == tgt:
                    t_ln_end[idx] = int(iv[p, 1])
                    p += 1
    return t_flat, t_ln_end, starts


def _pack_episode_fcfg_icfg(
    *,
    n_frames: int,
    seed: int,
    rng_seed: int,
    regime: str,
    training: bool,
    cfg: dict,
    fast_conn: dict[str, Any],
    visual_off: bool,
    audio_mode: str,
    audio_off: bool,
    shaping_windows_5,
    shaping_utility_6,
    ln_tail_windows_5,
    has_tonic4: bool,
    kc_substeps_per_ms: int,
    ablate_feco: bool,
    t_starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-fly float32/int32 configs & CX resting drives."""
    _bconn, _uconn, _dconn, cconn = fast_conn["connectomes"]
    is_global = regime == "global_da"
    sub_kc = int(kc_substeps_per_ms)
    dt_kc = 1.0 / float(sub_kc)
    dt = 0.005
    n_aud = int(cfg["n_aud_relays"])
    n_dan_pool = int(cfg["n_dan_per_pool"])
    if n_aud > _MAX_AUD_GPU or n_dan_pool > _MAX_DAN_POOL_GPU:
        raise ValueError(f"GPU max n_aud={_MAX_AUD_GPU}, n_dan_per_pool={_MAX_DAN_POOL_GPU}")

    kc_kc_scale = float(cfg["kc_kc_scale"]); kcabp_scale = float(cfg["kcabp_scale"]); dpm_scale = float(cfg["dpm_scale"])
    gap_scale = float(cfg["gap_scale"]); shaker_scale = float(cfg["shaker_scale"]); cac_scale = float(cfg["cac_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0
    tau_tap = float(cfg["gda_tau_cap_tap_ms"]) if is_global else float(cfg["tau_cap_tap_ms"])
    k_dunce = float(cfg["k_dunce"])

    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_off or audio_mode in ("muted", "vision_only", "av_trained_muted"):
        audio_scale = 0.0

    mbon_coba = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"])).astype(np.float32)
    e_l = float(mbon_coba[CC_E_L])
    kc_c = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    )).astype(np.float32)
    kc_e_l = float(kc_c[KC_E_L]); kc_vrst = float(kc_c[KC_V_RESET])
    vhm_a = float(cfg["shaker_v_half_m_mv"]); km_a = float(cfg["shaker_k_m_mv"]); tau_m_a = float(cfg["shaker_tau_m_ms"])
    vhh_a = float(cfg["shaker_v_half_h_mv"]); kh_a = float(cfg["shaker_k_h_mv"]); tau_h_a = float(cfg["shaker_tau_h_ms"])
    v_half_ca = float(cfg["cac_v_half_mv"]); k_ca_v = float(cfg["cac_k_mv"]); v_ap_peak = float(cfg["v_ap_peak_mv"])

    def _sig_p(v, vh, k): return 1.0 / (1.0 + math.exp(-(v - vh) / k))
    def _sig_n(v, vh, k): return 1.0 / (1.0 + math.exp((v - vh) / k))

    da_u0 = float(cfg["da_u0"]); gamma_da_max_uM = float(cfg["gamma_da_max_uM"])
    ddat_scale = float(cfg["ddat_scale"]); ddat_vmax_uM_s = float(cfg["ddat_vmax_uM_s"])
    ddat_km_uM = float(cfg["ddat_km_uM"]); ddat_k_diff_s = float(cfg["ddat_k_diff_s"])
    ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"]); n1 = float(MOLECULAR_PARAMS["n_d1"])
    ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
    q_in_rest = float(n_dan_pool) * 2.0 * (gamma_da_max_uM * da_u0)
    lam_lin = (ddat_scale * ddat_vmax_uM_s / ddat_km_uM) + ddat_k_diff_s
    c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
    gq_basal = c0_da / (c0_da + ec50_d2)
    w_max = float(cfg["w_max"])

    win_arr = np.asarray(shaping_windows_5, dtype=np.float32)
    util_arr = np.asarray(shaping_utility_6, dtype=np.float32)
    ln_win_arr = np.asarray(win_arr * LN_TAIL_LENIENCY_DEFAULT if ln_tail_windows_5 is None else ln_tail_windows_5, dtype=np.float32)

    fcfg = np.zeros(_FCFG_STRIDE, dtype=np.float32)
    scalars = {
        "g_lc10_dn_ns": float(cfg.get("g_lc10_dn_ns", 0.0)),
        "g_lc10_vnc_sustain": float(cfg.get("g_lc10_vnc_sustain", 0.0)),
        "g_l2_off_ext_ns": float(cfg.get("g_l2_off_ext_ns", 0.0)),
        "tonic_hold_thresh": float(cfg.get("tonic_hold_thresh", 0.27)),
        "tonic_ref": float(cfg.get("tonic_ref", 0.3538)),
        "shaker_v_half_m_mv": vhm_a, "shaker_k_m_mv": km_a, "shaker_v_half_h_mv": vhh_a, "shaker_k_h_mv": kh_a,
        "cac_v_half_mv": v_half_ca, "cac_k_mv": k_ca_v,
        "g_vpn_drive_ns": float(cfg["g_vpn_drive_ns"]), "q_vad": math.exp(-dt / float(cfg["tau_vpn_ad_s"])),
        "g_vpn_ad": float(cfg["g_vpn_ad"]), "kc_syn_scale": float(cfg["kc_syn_scale"]),
        "g_kcabp_drive_ns": float(cfg["g_kcabp_drive_ns"]), "g_kc_kc_ns": float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        "g_kcabp_rec_ns": float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, "kcabp_scale": kcabp_scale,
        "g_dpm_to_kc_ns": float(cfg["g_dpm_to_kc_ns"]) * dpm_scale,
        "g_dpm_to_kcabp_ns": float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        "g_dpm_to_apl": float(cfg["g_dpm_to_apl"]) * dpm_scale,
        "g_dpm_to_mbon11_ns": float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale,
        "dpm_scale": dpm_scale,
        "g_gap_g_ns": float(cfg["g_gap_kcgd_ns"]) * gap_scale,
        "g_gap_a_ns": float(cfg["g_gap_kcabp_ns"]) * gap_scale,
        "g_gap_ad_ns": float(cfg["g_gap_apl_dpm_ns"]) * gap_scale,
        "g_kc_to_apl_ns": float(cfg["g_kc_to_apl_ns"]), "inv_c_apl": 1.0 / float(cfg["c_apl_pf"]), "g_l_apl": float(cfg["g_l_apl_ns"]),
        "g_kc_to_dpm_coba_ns": float(cfg["g_kc_to_dpm_coba_ns"]), "inv_c_dpm": 1.0 / float(cfg["c_dpm_pf"]), "g_l_dpm": float(cfg["g_l_dpm_ns"]),
        "g_bar_a_kc_ns": float(cfg["g_bar_a_kc_ns"]) * shaker_scale, "g_bar_a_dn_ns": float(cfg["g_bar_a_dn_ns"]) * shaker_scale,
        "qm_a": math.exp(-dt_kc / tau_m_a), "qm_a_1ms": math.exp(-1.0 / tau_m_a),
        "qh_a": math.exp(-dt_kc / tau_h_a), "qh_a_1ms": math.exp(-1.0 / tau_h_a),
        "cac_scale": cac_scale, "qm_ca": math.exp(-dt_kc / float(cfg["cac_tau_m_ms"])),
        "e_ca": float(cfg["e_ca_mv"]), "v_ap_peak": v_ap_peak, "cac_ca_dt_scale": float(cfg["cac_ca_per_mv_ms"]) * dt_kc,
        "dt_kc": dt_kc, "q_sfa_kc": math.pow(float(kc_c[KC_Q_SFA]), dt_kc), "q_ca_kc": math.exp(-dt_kc / float(cfg["tau_ca_ms"])),
        "g_aud_drive_ns": float(cfg["g_aud_drive_ns"]), "q_aad": math.exp(-0.001 / float(cfg["tau_aud_ad_s"])),
        "g_aud_ad": float(cfg["g_aud_ad"]), "aud_syn_scale": float(cfg["aud_syn_scale"]), "audio_scale": audio_scale,
        "g_aud_mbon_exc_ns": float(cfg["g_aud_mbon_exc_ns"]), "g_aud_mbon_inh_ns": float(cfg["g_aud_mbon_inh_ns"]),
        "dn4_own_mix": float(cfg["dn4_own_mix"]), "q_dn_ad": math.exp(-dt / float(cfg.get("tau_dn_ad_s", 0.25))),
        "g_vpn_dn_drive_ns": float(cfg["g_vpn_dn_drive_ns"]), "g_vis_dn_ns": float(cfg["g_vis_dn_ns"]),
        "q_dpm_m_1ms": math.exp(-1.0 / 25.0), "q_dpm_gaba_1ms": math.exp(-1.0 / 150.0), "q_dpm_5ht_1ms": math.exp(-0.001 / 2.0),
        "k_ca2": float(cfg["k_ca"]) ** 2, "q_cam": math.exp(-5.0 / float(cfg["tau_cam_prime_ms"])),
        "a_cam_on": 1.0 - math.exp(-5.0 / 10.0), "q_tag": math.exp(-5.0 / float(cfg["tau_tag_ms"])),
        "q_tap": math.exp(-5.0 / tau_tap), "q_wait": math.exp(-5.0 / float(cfg["tau_cap_wait_ms"])),
        "q_rate": math.exp(-dt / float(cfg["gda_damped_tau_rate_s"])),
        "q_syn": math.exp(-1.0 / float(cfg["tau_syn_ms"])), "q_cx_syn": math.exp(-1.0 / float(cfg["cx_tau_syn_ms"])),
        "g_mbon_base_ns": float(cfg["g_mbon_base_ns"]), "g_ab_base_ns": float(cfg["g_ab_base_ns"]),
        "g_kc_mbon_exc_ns": float(cfg["g_kc_mbon_exc_ns"]), "g_kc_mbon_inh_ns": float(cfg["g_kc_mbon_inh_ns"]),
        "g_kcabp_ab_exc_ns": float(cfg["g_kcabp_ab_exc_ns"]), "g_kcabp_ab_inh_ns": float(cfg["g_kcabp_ab_inh_ns"]),
        "g_kcabp_mbon11_ns": float(cfg["g_kcabp_mbon11_ns"]), "g_m2m_ns": float(cfg["g_m2m_ns"]), "g_ab_m2m_ns": float(cfg["g_ab_m2m_ns"]),
        "g_fbn_base_ns": float(cfg["g_fbn_base_ns"]), "g_m17_fbn_ns": float(cfg["g_m17_fbn_ns"]),
        "g_fbn_fbn_ns": float(cfg["g_fbn_fbn_ns"]), "fbn_dan_scale": float(cfg["fbn_dan_scale"]),
        "g_pace_dan_ns": float(cfg["g_pace_dan_ns"]), "g_dan_bg_ns": float(cfg["g_dan_bg_ns"]),
        "q_dan_syn": math.exp(-1.0 / float(cfg["tau_dan_syn_ms"])), "q_us_1ms": math.exp(-1.0 / float(cfg["tau_us_ms"])),
        "g_m11_to_ppl1_ns": float(cfg["g_m11_to_ppl1_ns"]), "g_m17_to_dan_ns": float(cfg["g_m17_to_dan_ns"]),
        "g_fbn_to_dan_ns": float(cfg["g_fbn_to_dan_ns"]), "g_kc_to_dan_ns": float(cfg["g_kc_to_dan_ns"]),
        "g_dan_to_dan_ns": float(cfg["g_dan_to_dan_ns"]),
        "da_u0": da_u0, "q_fac_1ms": math.exp(-1.0 / float(cfg["tau_da_fac_ms"])),
        "q_rec_1ms": math.exp(-1.0 / float(cfg["tau_da_rec_ms"])), "gamma_da_max_uM": gamma_da_max_uM,
        "ddat_scale": ddat_scale, "ddat_vmax_uM_s": ddat_vmax_uM_s, "ddat_km_uM": ddat_km_uM, "ddat_k_diff_s": ddat_k_diff_s,
        "g_m20_base_ns": float(cfg["g_m20_base_ns"]), "g_05L_m20_ns": float(cfg["g_mbon05L_to_m20_ns"]),
        "g_05R_m20_ns": float(cfg["g_mbon05R_to_m20_ns"]), "g_09L_m20_ns": float(cfg["g_mbon09L_to_m20_ns"]),
        "g_lal_base_ns": float(cfg["g_lal_base_ns"]), "g_32L_lal_ns": float(cfg["g_mbon32L_to_lal_ns"]),
        "g_32R_lal_ns": float(cfg["g_mbon32R_to_lal_ns"]), "g_27L_lal_ns": float(cfg["g_mbon27L_to_lal_ns"]),
        "g_dn0_base_ns": float(cfg["g_dn0_base_ns"]), "g_m20_dn0_ns": float(cfg["g_m20_to_dn0_ns"]),
        "g_dn1_base_ns": float(cfg["g_dn1_base_ns"]), "g_35L_dn1_ns": float(cfg["g_mbon35L_to_dn1_ns"]), "g_09R_dn1_ns": float(cfg["g_mbon09R_to_dn1_ns"]),
        "g_dn2_base_ns": float(cfg["g_dn2_base_ns"]), "g_27L_dn2_ns": float(cfg["g_mbon27L_to_dn2_ns"]),
        "g_27R_dn2_ns": float(cfg["g_mbon27R_to_dn2_ns"]), "g_32L_dn2_ns": float(cfg["g_mbon32L_to_dn2_ns"]),
        "g_dn3_base_ns": float(cfg["g_dn3_base_ns"]), "g_lal_dn3_ns": float(cfg["g_lal_to_dn3_ns"]), "g_32L_dn3_ns": float(cfg["g_mbon32L_to_dn3_ns"]),
        "g_bg_exc_ns": float(cfg["g_bg_exc_ns"]), "g_bg_inh_ns": float(cfg["g_bg_inh_ns"]),
        "g_fb_base_ns": float(cfg["g_fb_base_ns"]), "g_m17_fb_ns": float(cfg["g_m17_to_fb_ns"]), "g_fb_col_ns": float(cfg["g_fb_to_col_ns"]),
        "g_col_base_ns": float(cfg["g_col_base_ns"]), "g_col_col_ns": float(cfg["g_col_to_col_ns"]),
        "g_col_p3_ns": float(cfg["g_col_to_pfl3_ns"]), "g_fb_p3_ns": float(cfg["g_fb_to_pfl3_ns"]),
        "g_p3_p3_ns": float(cfg["g_pfl3_to_pfl3_ns"]), "g_p3_base_ns": float(cfg["g_pfl3_base_ns"]),
        "g_p3_dn_ns": float(cfg["g_pfl3_to_dn_ns"]), "g_p3_lal_ns": float(cfg["g_pfl3_to_lal_ns"]),
        "x_on": float(COBA_VNC_PARAMS["x_on"]), "x_off": float(COBA_VNC_PARAMS["x_off"]),
        "rate": eff_rate,
        "gda_k_vis_target": float(cfg["gda_k_vis_target"]), "gda_eta_h_syn": float(cfg["gda_damped_eta_h_syn"]),
        "gda_h_min": float(cfg["gda_h_syn_min"]), "gda_h_max": float(cfg["gda_h_syn_max"]),
        "alpha_p": 1.0 - math.exp(-dt / float(cfg["gda_tau_p_s"])), "cost": float(cfg["cost"]),
        "omission_drive": float(cfg["gda_omission_drive"] if is_global else cfg["omission_drive"]),
        "miss_drive": float(cfg["gda_miss_drive"] if is_global else cfg["miss_drive"]),
        "c_wait": float(cfg["c_wait"]), "k_inh": float(cfg["k_inh"]), "g_us_exc_ns": float(cfg["g_us_exc_ns"]),
        "nos_scale": float(cfg["nos_scale"]), "q_nos": math.exp(-dt / float(cfg["tau_nos_s"])),
        "k_no_half_hz": float(cfg["k_no_half_hz"]), "q_cgmp": math.exp(-dt / float(cfg["tau_cgmp_s"])),
        "k_no_opp": float(cfg["k_no_opp"]), "no_ab_scale": float(cfg["no_ab_scale"]),
        "ec50_d1_n1": ec50_d1 ** n1, "n1": n1, "q_des": math.exp(-5.0 / float(cfg["tau_d1_des_ms"])), "d1_des_frac": float(cfg["d1_des_frac"]),
        "ec50_d2": ec50_d2, "q_gq_up": math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_up_s"])),
        "q_gq_dn": math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_dn_s"])), "gq_basal": gq_basal,
        "dop1r2_homeo_gain": float(cfg["dop1r2_homeo_gain"]),
        "k_rut": float(cfg["k_rut"]), "k_basal_ac": float(cfg["k_basal_ac"]),
        "q_camp": math.exp(-k_dunce * dt / float(cfg["tau_camp_s"])), "k_dunce": k_dunce, "theta_pka": float(cfg["theta_pka"]),
        "k_5ht": float(cfg["k_5ht"]), "dpm_cons_leak": float(cfg["dpm_cons_leak"]),
        "ltm_anchor_rate": float(cfg["gda_ltm_anchor_rate"] if is_global else cfg["ltm_anchor_rate"]),
        "ltm_anchor_rate_ab": float(cfg["ltm_anchor_rate_ab"]),
        "homeo_rate": float(cfg["gda_homeo_rate"] if is_global else cfg["homeo_rate"]),
        "w_max": w_max, "w_mid": 0.5 * w_max,
        "bg_exc_lam": float(cfg["bg_exc_hz"]) * dt, "bg_inh_lam": float(cfg["bg_inh_hz"]) * dt,
        "dan_bg_exc_lam": float(cfg["dan_bg_exc_hz"]) * dt, "dan_bg_inh_lam": float(cfg["dan_bg_inh_hz"]) * dt,
        "m0_a_el": _sig_p(kc_e_l, vhm_a, km_a), "h0_a_el": _sig_n(kc_e_l, vhh_a, kh_a),
        "m0_a_rst": _sig_p(kc_vrst, vhm_a, km_a), "h0_a_rst": _sig_n(kc_vrst, vhh_a, kh_a),
        "m0_ca_el": _sig_p(kc_e_l, v_half_ca, k_ca_v), "m0_ca_rst": _sig_p(kc_vrst, v_half_ca, k_ca_v),
        "m0_ca_ap": _sig_p(v_ap_peak, v_half_ca, k_ca_v),
    }
    for k, val in scalars.items():
        fcfg[_FCFG_OFF[k]] = np.float32(val)

    lal_c, in_c = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    arrays = {
        "vpn_coeffs": pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"])).astype(np.float32),
        "vpn_dn_coeffs": pack_spiking_vpn_coeffs(
            SPIKING_VPN_PARAMS, dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
            ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]), tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
        ).astype(np.float32),
        "aud_vpn_coeffs": pack_spiking_vpn_coeffs(
            SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_aud_sfa_ns"]),
            ref_steps=int(cfg["aud_ref_steps"]), tau_syn_ms=float(cfg["tau_aud_syn_ms"]),
        ).astype(np.float32),
        "kc_coeffs": kc_c,
        "mbon_coba_coeffs": mbon_coba,
        "fbn_coba_coeffs": mbon_coba,
        "dan_coba_coeffs": pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]), ref_steps=int(cfg["dan_ref_steps"])).astype(np.float32),
        "dn_coba_coeffs": pack_coba_2c_coeffs(dict(COBA_2C_PARAMS, tau_ahp_ms=float(cfg.get("tau_ahp_dn_ms", COBA_2C_PARAMS["tau_ahp_ms"]))), dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"])).astype(np.float32),
        "lal_coeffs": lal_c.astype(np.float32),
        "in_coba_coeffs": in_c.astype(np.float32),
        "cx_coba_coeffs": pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"])).astype(np.float32),
        "vnc_coeffs": pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=ablate_feco).astype(np.float32),
        "aud_gains": np.array([cfg["aud_gains"][ua // 6] if ua < n_aud else 0.0 for ua in range(_MAX_AUD_GPU)], dtype=np.float32),
        "dn4_scales": np.asarray(cfg["dn4_scales"], dtype=np.float32),
        "shaping_windows_5": win_arr,
        "shaping_utility_6": util_arr,
        "ln_tail_windows_5": ln_win_arr,
        "tau_cons_17": np.concatenate([_TAU_CONS_L_F32, _TAU_CONS_R_F32, _TAU_CONS_AB_F32]),
        "w_slow_17": np.concatenate([_W_SLOW_L_F32, _W_SLOW_R_F32, _W_SLOW_AB_F32]),
    }
    for k, arr in arrays.items():
        off = _FCFG_OFF[k]
        fcfg[off:off + len(arr)] = arr

    rs64 = int(rng_seed) & 0xFFFFFFFFFFFFFFFF
    icfg = np.array([
        int(n_frames), sub_kc, n_aud, n_dan_pool, int(is_global),
        int(bool(cfg["enable_lal"])), int(bool(cfg["enable_cx_pfl3"])), int(cfg["gda_cd_frames"]), int(COBA_VNC_PARAMS["min_release_ms"]),
        int(has_tonic4), int(visual_off),
        len(fast_conn["edge_dend_l"]), len(fast_conn["edge_dend_r"]), len(fast_conn["edge_dend_a"]),
        int(fast_conn["n_fb"]), int(fast_conn["n_col"]), int(fast_conn["n_in"]),
        int(rs64 & 0xFFFFFFFF) if (rs64 & 0x80000000) == 0 else int((rs64 & 0xFFFFFFFF) - 0x100000000),
        int((rs64 >> 32) & 0xFFFFFFFF) if ((rs64 >> 32) & 0x80000000) == 0 else int(((rs64 >> 32) & 0xFFFFFFFF) - 0x100000000),
        int(t_starts[0]), int(t_starts[1]), int(t_starts[2]), int(t_starts[3]), int(t_starts[4]),
    ], dtype=np.int32)

    s_epg_rest = make_epg_heading_bump(cconn, 0.0, cfg).astype(np.float32)
    ge_epg_p3_const = np.ascontiguousarray(float(cfg["g_epg_to_pfl3_ns"]) * (s_epg_rest @ fast_conn["epg_to_pfl3_w"]), dtype=np.float32)
    ge_col_rest = np.ascontiguousarray(make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg), dtype=np.float32)
    return fcfg, icfg, ge_epg_p3_const, ge_col_rest


class Level5V2BatchedGPU:
    """Batched PyTorch CUDA (`NVRTC + CUDAGraph`) engine for `B = 1..64` Level 5 v2 flies."""

    def __init__(
        self,
        batch_size: int,
        connectomes=None,
        fast_conn: dict[str, Any] | None = None,
        *,
        chunk_frames: int = 2000,
        steps_per_launch: int = 500,
        device: str = "cuda",
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for Level5V2BatchedGPU")
        self.B = int(batch_size)
        self.chunk_frames = int(chunk_frames)
        self.steps_per_launch = int(steps_per_launch)
        self.device = torch.device(device)
        self.fast_conn = fast_conn if fast_conn is not None else prepare_fast_connectomes(connectomes)
        fc = self.fast_conn
        assert fc["n_fb"] <= _MAX_FB_GPU and fc["n_col"] <= _MAX_COL_GPU and fc["n_in"] <= _MAX_IN_GPU

        self._edge_kd_l = _LEFT_MBON_TO_DN_I32[fc["edge_m_l"]].astype(np.int32)
        self._edge_kd_a = _AB_MBON_TO_DN_I32[fc["edge_m_a"]].astype(np.int32)
        m17_pol = np.concatenate([_LEFT_MBON_POL_F32, _RIGHT_MBON_POL_F32, _AB_MBON_POL_F32]).astype(np.float32)

        # Pack read-only connectomes once onto GPU
        i32_map = {
            "mptr_l": fc["mptr_l"], "edge_u_l": fc["edge_u_l"], "edge_m_l": fc["edge_m_l"], "edge_kd_l": self._edge_kd_l,
            "mptr_r": fc["mptr_r"], "edge_u_r": fc["edge_u_r"], "edge_m_r": fc["edge_m_r"],
            "mptr_a": fc["mptr_a"], "edge_u_a": fc["edge_u_a"], "edge_m_a": fc["edge_m_a"], "edge_kd_a": self._edge_kd_a,
            "kcgd_in_p": fc["kcgd_in_p"], "kcgd_in_i": fc["kcgd_in_i"],
            "kcabp_in_p": fc["kcabp_in_p"], "kcabp_in_i": fc["kcabp_in_i"],
            "gap_g_p": fc["gap_g_p"], "gap_g_i": fc["gap_g_i"],
            "gap_a_p": fc["gap_a_p"], "gap_a_i": fc["gap_a_i"],
            "m17_m17_in_p": fc["m17_m17_in_p"], "m17_m17_in_i": fc["m17_m17_in_i"],
            "m17_fbn6_in_p": fc["m17_fbn6_in_p"], "m17_fbn6_in_i": fc["m17_fbn6_in_i"],
            "fbn8_fbn6_in_p": fc["fbn8_fbn6_in_p"], "fbn8_fbn6_in_i": fc["fbn8_fbn6_in_i"],
            "m17_fb_in_p": fc["m17_fb_in_p"], "m17_fb_in_i": fc["m17_fb_in_i"],
            "fb_col_in_p": fc["fb_col_in_p"], "fb_col_in_i": fc["fb_col_in_i"],
            "col_col_in_p": fc["col_col_in_p"], "col_col_in_i": fc["col_col_in_i"],
            "col_p3_in_p": fc["col_p3_in_p"], "col_p3_in_i": fc["col_p3_in_i"],
            "fb_p3_in_p": fc["fb_p3_in_p"], "fb_p3_in_i": fc["fb_p3_in_i"],
            "p3_p3_in_p": fc["p3_p3_in_p"], "p3_p3_in_i": fc["p3_p3_in_i"],
            "p3_dn6_in_p": fc["p3_dn6_in_p"], "p3_dn6_in_i": fc["p3_dn6_in_i"],
            "p3_lal18_in_p": fc["p3_lal18_in_p"], "p3_lal18_in_i": fc["p3_lal18_in_i"],
            "lal_dn_in_p": fc["lal_dn_in_p"], "lal_dn_in_i": fc["lal_dn_in_i"],
            "lal_mb_in_p": fc["lal_mb_in_p"], "lal_mb_in_i": fc["lal_mb_in_i"],
            "lal_in_in_p": fc["lal_in_in_p"], "lal_in_in_i": fc["lal_in_in_i"],
            "lal_in_dn_p": fc["lal_in_dn_p"], "lal_in_dn_i": fc["lal_in_dn_i"],
        }
        f32_map = {
            "edge_dend_l": fc["edge_dend_l"], "edge_dend_r": fc["edge_dend_r"], "edge_dend_a": fc["edge_dend_a"],
            "w_shared_kcabp": fc["w_shared_kcabp"], "kcgd_in_w": fc["kcgd_in_w"], "kcabp_in_w": fc["kcabp_in_w"],
            "gap_g_w": fc["gap_g_w"], "gap_a_w": fc["gap_a_w"],
            "kcgd_to_dpm_w0": fc["kcgd_to_dpm_w0"], "kcgd_to_dpm_w1": fc["kcgd_to_dpm_w1"],
            "dpm_to_kcgd_w0": fc["dpm_to_kcgd_w0"], "dpm_to_kcgd_w1": fc["dpm_to_kcgd_w1"],
            "kcabp_to_dpm_w0": fc["kcabp_to_dpm_w0"], "kcabp_to_dpm_w1": fc["kcabp_to_dpm_w1"],
            "dpm_to_kcabp_w0": fc["dpm_to_kcabp_w0"], "dpm_to_kcabp_w1": fc["dpm_to_kcabp_w1"],
            "kcgd_dan_ppl1": fc["kcgd_dan_ppl1"], "kcgd_dan_pam": fc["kcgd_dan_pam"],
            "kcabp_dan_ppl1": fc["kcabp_dan_ppl1"], "kcabp_dan_pam": fc["kcabp_dan_pam"],
            "m17_m17_in_w": fc["m17_m17_in_w"], "m17_fbn6_in_w": fc["m17_fbn6_in_w"], "fbn8_fbn6_in_w": fc["fbn8_fbn6_in_w"],
            "fbn8_dan_pam": fc["fbn8_dan_pam"], "fbn8_dan_ppl1": fc["fbn8_dan_ppl1"],
            "m17_pam_w": fc["m17_pam_w"], "m17_ppl1_w": fc["m17_ppl1_w"],
            "m17_fb_in_w": fc["m17_fb_in_w"], "fb_col_in_w": fc["fb_col_in_w"], "col_col_in_w": fc["col_col_in_w"],
            "col_p3_in_w": fc["col_p3_in_w"], "fb_p3_in_w": fc["fb_p3_in_w"], "p3_p3_in_w": fc["p3_p3_in_w"],
            "p3_dn6_in_w": fc["p3_dn6_in_w"], "p3_lal18_in_w": fc["p3_lal18_in_w"],
            "lal_dn_in_w": fc["lal_dn_in_w"], "lal_mb_in_w": fc["lal_mb_in_w"],
            "lal_in_in_w": fc["lal_in_in_w"], "lal_in_dn_w": fc["lal_in_dn_w"],
            "lal_rl_in": fc["lal_rl_in"].reshape(-1), "lal_dn_dn": fc["lal_dn_dn"].reshape(-1),
            "m17_pol": m17_pol,
        }

        i32_parts, f32_parts = [], []
        coff = np.zeros(len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES), dtype=np.int32)
        cur = 0
        for name in _COFF_I32_NAMES:
            arr = np.ascontiguousarray(i32_map[name], dtype=np.int32).reshape(-1)
            coff[_COFF_I32[name]] = cur
            i32_parts.append(arr)
            cur += len(arr)
        cur = 0
        for name in _COFF_F32_NAMES:
            arr = np.ascontiguousarray(f32_map[name], dtype=np.float32).reshape(-1)
            coff[_COFF_F32[name]] = cur
            f32_parts.append(arr)
            cur += len(arr)

        self.d_ci32 = torch.from_numpy(np.concatenate(i32_parts)).to(self.device)
        self.d_cf32 = torch.from_numpy(np.concatenate(f32_parts)).to(self.device)
        self.d_coff = torch.from_numpy(coff).to(self.device)

        # Allocate persistent GPU state & chunk buffers
        B, C = self.B, self.chunk_frames
        self.d_fstate = torch.zeros((B, _FSTATE_STRIDE), dtype=torch.float32, device=self.device)
        self.d_istate = torch.zeros((B, _ISTATE_STRIDE), dtype=torch.int32, device=self.device)
        self.d_dacc = torch.zeros((B, 7), dtype=torch.float64, device=self.device)
        self.d_spcnt = torch.zeros((B, _SPCNT_STRIDE), dtype=torch.int64, device=self.device)
        self.d_fcfg = torch.zeros((B, _FCFG_STRIDE), dtype=torch.float32, device=self.device)
        self.d_icfg = torch.zeros((B, _ICFG_STRIDE), dtype=torch.int32, device=self.device)

        self.d_in_kc_l = torch.zeros((B, C, 147), dtype=torch.float32, device=self.device)
        self.d_in_kc_r = torch.zeros((B, C, 148), dtype=torch.float32, device=self.device)
        self.d_in_dn4 = torch.zeros((B, C, 4), dtype=torch.float32, device=self.device)
        self.d_in_tonic4 = torch.zeros((B, C, 4), dtype=torch.float32, device=self.device)
        self.d_in_aud = torch.zeros((B, C * 5, 6), dtype=torch.float32, device=self.device)
        self.d_out_ev = torch.zeros((B, C), dtype=torch.uint8, device=self.device)

        self._n_launches = (C + self.steps_per_launch - 1) // self.steps_per_launch
        self.d_launch_metas = [
            torch.tensor([0, C, i * self.steps_per_launch, self.steps_per_launch], dtype=torch.int32, device=self.device)
            for i in range(self._n_launches)
        ]

        # Pinned CPU staging buffers for fast async H2D / D2H
        self._h_kc_l = torch.empty((B, C, 147), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_kc_r = torch.empty((B, C, 148), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_dn4 = torch.empty((B, C, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_tonic4 = torch.empty((B, C, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_aud = torch.empty((B, C * 5, 6), dtype=torch.float32, device="cpu", pin_memory=True)

        self._kernel = _compile_v2_cuda_kernel()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_max_t_flat: int = -1
        self.d_targets = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((B, 1), dtype=torch.int32, device=self.device)

    def _ensure_targets_and_graph(self, max_t_flat: int) -> None:
        max_t = max(int(max_t_flat), 1)
        if self._graph is not None and max_t <= self._graph_max_t_flat:
            return
        self.d_targets = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self._graph_max_t_flat = max_t

        # Warmup outside graph capture
        torch.cuda.synchronize(self.device)
        for meta in self.d_launch_metas:
            meta[0] = 0
            meta[1] = 0  # cur_len = 0 -> immediate no-op warmup
            self._kernel(
                grid=(self.B, 1, 1), block=(256, 1, 1),
                args=[
                    self.d_ci32, self.d_cf32, self.d_coff,
                    self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                    self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                    self.d_in_kc_l, self.d_in_kc_r, self.d_in_dn4, self.d_in_tonic4, self.d_in_aud,
                    self.d_out_ev, meta, self._graph_max_t_flat, self.chunk_frames,
                ],
            )
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for meta in self.d_launch_metas:
                self._kernel(
                    grid=(self.B, 1, 1), block=(256, 1, 1),
                    args=[
                        self.d_ci32, self.d_cf32, self.d_coff,
                        self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                        self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                        self.d_in_kc_l, self.d_in_kc_r, self.d_in_dn4, self.d_in_tonic4, self.d_in_aud,
                        self.d_out_ev, meta, self._graph_max_t_flat, self.chunk_frames,
                    ],
                )
        torch.cuda.synchronize(self.device)
        self._graph = g

    def compile_and_warmup(self, max_targets: int = 16384) -> None:
        """Pre-compile NVRTC kernel and capture CUDAGraph ahead of timed benchmarks."""
        self._ensure_targets_and_graph(max_targets)

    def run_batch(self, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run `B` heterogeneous/homogeneous Level 5 v2 episodes concurrently on GPU."""
        t_wall0 = time.perf_counter()
        if len(episodes) != self.B:
            raise ValueError(f"Expected {self.B} episodes, got {len(episodes)}")
        fc = self.fast_conn
        bconn, uconn, _dconn, _cconn = fc["connectomes"]

        # 1. Prepare per-lane host state, configs, weights, targets, audio
        fstate_h = np.zeros((self.B, _FSTATE_STRIDE), dtype=np.float32)
        istate_h = np.zeros((self.B, _ISTATE_STRIDE), dtype=np.int32)
        dacc_h = np.zeros((self.B, 7), dtype=np.float64)
        dacc_h[:, _DACC_OFF["v_min_all"]] = 0.0
        dacc_h[:, _DACC_OFF["v_max_all"]] = -100.0
        fcfg_h = np.zeros((self.B, _FCFG_STRIDE), dtype=np.float32)
        icfg_h = np.zeros((self.B, _ICFG_STRIDE), dtype=np.int32)

        t_flats, t_ln_ends, aud_bands, kc_l_list, kc_r_list, dn4_list, ton4_list = [], [], [], [], [], [], []
        n_frames_list = []

        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            regime = ep.get("regime", "compartment_da")
            if regime not in ("compartment_da", "global_da"):
                raise ValueError(f"Unknown regime {regime!r}")
            training = bool(ep.get("training", True))
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            ablate_feco = bool(ep.get("ablate_feco", False))
            seed = int(ep["seed"])
            rng_seed = int(ep["rng_seed"])
            shaping_w5 = ep.get("shaping_windows_5", OD9_WINDOWS_5)
            shaping_u6 = ep.get("shaping_utility_6", OD9_UTILITY_6)
            ln_tail_w5 = ep.get("ln_tail_windows_5", None)
            sub_kc = int(cfg["kc_substeps_per_ms"]) if ep.get("kc_substeps_per_ms") is None else int(ep["kc_substeps_per_ms"])
            if sub_kc not in (1, 2):
                raise ValueError(f"kc_substeps_per_ms must be 1 or 2, got {sub_kc}")

            kl = np.asarray(ep["kc_l"], dtype=np.float32)
            kr = np.asarray(ep["kc_r"], dtype=np.float32)
            d4 = np.asarray(ep["dn4"], dtype=np.float32)
            nf = int(kl.shape[0])
            n_frames_list.append(nf)
            kc_l_list.append(kl); kc_r_list.append(kr); dn4_list.append(d4)

            ton4 = ep.get("tonic4", None)
            has_ton4 = (
                ton4 is not None and not visual_off
                and (
                    float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
                    or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
                    or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
                )
            )
            ton4_list.append(np.asarray(ton4, dtype=np.float32) if has_ton4 else None)

            audio_scale = float(cfg["audio_scale"])
            if visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
                ab = None
            elif ep.get("aud_band") is not None:
                ab = np.asarray(ep["aud_band"], dtype=np.float32)
            else:
                ab = _get_aud_band_1ms(nf * 5, seed, audio_mode)
            aud_bands.append(ab)

            tf, tln, t_st = _match_targets_ln_ends(ep["targets_per_key"], ep.get("ln_intervals_per_key"))
            t_flats.append(tf); t_ln_ends.append(tln)

            fcfg_b, icfg_b, ge_epg_b, ge_col_b = _pack_episode_fcfg_icfg(
                n_frames=nf, seed=seed, rng_seed=rng_seed, regime=regime, training=training,
                cfg=cfg, fast_conn=fc, visual_off=visual_off, audio_mode=audio_mode, audio_off=audio_off,
                shaping_windows_5=shaping_w5, shaping_utility_6=shaping_u6, ln_tail_windows_5=ln_tail_w5,
                has_tonic4=has_ton4, kc_substeps_per_ms=sub_kc, ablate_feco=ablate_feco, t_starts=t_st,
            )
            fcfg_h[b] = fcfg_b
            icfg_h[b] = icfg_b

            # Initialize per-lane state identically to CPU
            w_max = float(cfg["w_max"])
            n_aud = int(cfg["n_aud_relays"])
            n_dan_pool = int(cfg["n_dan_per_pool"])
            weights = _init_weights_and_homeo(ep.get("init_state"), bconn, uconn, w_max, n_aud)
            pw = _pack_sparse_kc_weights(weights, fc)

            fs_b = fstate_h[b]; is_b = istate_h[b]
            e_l = float(fcfg_b[_FCFG_OFF["mbon_coba_coeffs"] + CC_E_L])
            m0a = float(fcfg_b[_FCFG_OFF["m0_a_el"]])
            h0a = float(fcfg_b[_FCFG_OFF["h0_a_el"]])
            m0c = float(fcfg_b[_FCFG_OFF["m0_ca_el"]])
            for k in ("v_vpn", "v_g", "v_gp"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = e_l
            for k in ("m_ag",): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = m0a
            for k in ("h_ag",): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = h0a
            for k in ("m_cg",): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = m0c
            for k in ("v_a", "v_ap"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 128] = e_l
            fs_b[_FSTATE_OFF["m_aa"]:_FSTATE_OFF["m_aa"] + 128] = m0a
            fs_b[_FSTATE_OFF["h_aa"]:_FSTATE_OFF["h_aa"] + 128] = h0a
            fs_b[_FSTATE_OFF["m_ca"]:_FSTATE_OFF["m_ca"] + 128] = m0c
            fs_b[_FSTATE_OFF["v_apl_mv"]:_FSTATE_OFF["v_apl_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_dpm_mv"]:_FSTATE_OFF["v_dpm_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_aud"]:_FSTATE_OFF["v_aud"] + _MAX_AUD_GPU] = e_l
            fs_b[_FSTATE_OFF["v_vdn"]:_FSTATE_OFF["v_vdn"] + 16] = e_l
            for k in ("vd_m17", "vs_m17"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 17] = e_l
            for k in ("vd_fbn6", "vs_fbn6"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 6] = e_l
            for k in ("vd_fb", "vs_fb"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_fb"]] = e_l
            for k in ("vd_col", "vs_col"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_col"]] = e_l
            for k in ("vd_p3", "vs_p3"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 24] = e_l
            for k in ("vd_in", "vs_in"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_in"]] = e_l
            for k in ("vd_dn", "vs_dn"): fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 4] = e_l
            fs_b[_FSTATE_OFF["m_a_dn"]:_FSTATE_OFF["m_a_dn"] + 4] = m0a
            fs_b[_FSTATE_OFF["h_a_dn"]:_FSTATE_OFF["h_a_dn"] + 4] = h0a
            fs_b[_FSTATE_OFF["ge_epg_p3_const"]:_FSTATE_OFF["ge_epg_p3_const"] + 24] = ge_epg_b
            fs_b[_FSTATE_OFF["ge_col_rest"]:_FSTATE_OFF["ge_col_rest"] + fc["n_col"]] = ge_col_b
            fs_b[_FSTATE_OFF["relay_st"] + 1] = e_l; fs_b[_FSTATE_OFF["relay_st"] + 2] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 5] = e_l; fs_b[_FSTATE_OFF["relay_st"] + 6] = e_l

            # DAN initial states
            da_u0 = float(cfg["da_u0"]); gamma_da_max = float(cfg["gamma_da_max_uM"])
            ddat_scale = float(cfg["ddat_scale"]); ddat_vmax = float(cfg["ddat_vmax_uM_s"])
            ddat_km = float(cfg["ddat_km_uM"]); ddat_kd = float(cfg["ddat_k_diff_s"])
            q_in_rest = float(n_dan_pool) * 2.0 * (gamma_da_max * da_u0)
            lam_lin = (ddat_scale * ddat_vmax / ddat_km) + ddat_kd
            c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
            ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"]); n1 = float(MOLECULAR_PARAMS["n_d1"])
            ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
            g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
            g2_0 = c0_da / (c0_da + ec50_d2)
            fs_b[_FSTATE_OFF["vd_dan"]:_FSTATE_OFF["vd_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["vs_dan"]:_FSTATE_OFF["vs_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["u_ves_dan"]:_FSTATE_OFF["u_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = da_u0
            fs_b[_FSTATE_OFF["x_ves_dan"]:_FSTATE_OFF["x_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = 1.0
            fs_b[_FSTATE_OFF["c_dan"]:_FSTATE_OFF["c_dan"] + 8] = c0_da
            fs_b[_FSTATE_OFF["d1_des_dan"]:_FSTATE_OFF["d1_des_dan"] + 8] = g1_0
            fs_b[_FSTATE_OFF["gq_dan"]:_FSTATE_OFF["gq_dan"] + 8] = g2_0
            fs_b[_FSTATE_OFF["nos_dan"]:_FSTATE_OFF["nos_dan"] + 8] = 2.0
            fs_b[_FSTATE_OFF["p_dn"]:_FSTATE_OFF["p_dn"] + 4] = 0.02

            # VNC initial state
            vnc_st64, vnc_nk64, _ns, _nf, _ne = init_coba_vnc_state(4)
            fs_b[_FSTATE_OFF["vnc_st"]:_FSTATE_OFF["vnc_st"] + 4 * 28] = vnc_st64.astype(np.float32).reshape(-1)
            fs_b[_FSTATE_OFF["vnc_neck"]:_FSTATE_OFF["vnc_neck"] + 4 * _NECK_LEN_GPU] = vnc_nk64.astype(np.float32).reshape(-1)
            is_b[_ISTATE_OFF["last_up"]:_ISTATE_OFF["last_up"] + 4] = -1000
            is_b[_ISTATE_OFF["active_ln_end"]:_ISTATE_OFF["active_ln_end"] + 4] = -1

            # Plastic weights
            for wk in ("wpf_l", "wnf_l", "wps_l", "wns_l", "wpf_r", "wnf_r", "wps_r", "wns_r", "wpf_a", "wnf_a", "wps_a", "wns_a"):
                arr = pw[wk]
                fs_b[_FSTATE_OFF[wk]:_FSTATE_OFF[wk] + len(arr)] = arr
            awpf_17 = np.concatenate([pw["awpf_l"], pw["awpf_r"], pw["awpf_a"]], axis=0).reshape(-1)
            awnf_17 = np.concatenate([pw["awnf_l"], pw["awnf_r"], pw["awnf_a"]], axis=0).reshape(-1)
            awps_17 = np.concatenate([pw["awps_l"], pw["awps_r"], pw["awps_a"]], axis=0).reshape(-1)
            awns_17 = np.concatenate([pw["awns_l"], pw["awns_r"], pw["awns_a"]], axis=0).reshape(-1)
            n_aw = len(awpf_17)
            fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + n_aw] = awpf_17
            fs_b[_FSTATE_OFF["awnf_17"]:_FSTATE_OFF["awnf_17"] + n_aw] = awnf_17
            fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + n_aw] = awps_17
            fs_b[_FSTATE_OFF["awns_17"]:_FSTATE_OFF["awns_17"] + n_aw] = awns_17
            fs_b[_FSTATE_OFF["h17"]:_FSTATE_OFF["h17"] + 17] = np.concatenate([pw["h_l"], pw["h_r"], pw["h_ab"]])

        max_t_flat = max(max(len(x) for x in t_flats), 1)
        self._ensure_targets_and_graph(max_t_flat)
        t_mat = np.zeros((self.B, self._graph_max_t_flat), dtype=np.int32)
        tln_mat = np.full((self.B, self._graph_max_t_flat), -1, dtype=np.int32)
        for b in range(self.B):
            L = len(t_flats[b])
            if L > 0:
                t_mat[b, :L] = t_flats[b]
                tln_mat[b, :L] = t_ln_ends[b]

        self.d_fstate.copy_(torch.from_numpy(fstate_h), non_blocking=False)
        self.d_istate.copy_(torch.from_numpy(istate_h), non_blocking=False)
        self.d_dacc.copy_(torch.from_numpy(dacc_h), non_blocking=False)
        self.d_spcnt.zero_()
        self.d_fcfg.copy_(torch.from_numpy(fcfg_h), non_blocking=False)
        self.d_icfg.copy_(torch.from_numpy(icfg_h), non_blocking=False)
        self.d_targets.copy_(torch.from_numpy(t_mat), non_blocking=False)
        self.d_target_ln_end.copy_(torch.from_numpy(tln_mat), non_blocking=False)

        # 2. Stream visual chunks to GPU -> replay CUDAGraph -> extract event bitmasks
        max_frames = max(n_frames_list) if n_frames_list else 0
        ev_chunks: list[np.ndarray] = []
        C = self.chunk_frames
        h_kc_l_np = self._h_kc_l.numpy()
        h_kc_r_np = self._h_kc_r.numpy()
        h_dn4_np = self._h_dn4.numpy()
        h_ton4_np = self._h_tonic4.numpy()
        h_aud_np = self._h_aud.numpy()

        for f0 in range(0, max_frames, C):
            cur_len = min(C, max_frames - f0)
            for b in range(self.B):
                nf = n_frames_list[b]
                if f0 < nf:
                    take = min(cur_len, nf - f0)
                    h_kc_l_np[b, :take] = kc_l_list[b][f0:f0 + take]
                    h_kc_r_np[b, :take] = kc_r_list[b][f0:f0 + take]
                    h_dn4_np[b, :take] = dn4_list[b][f0:f0 + take]
                    if ton4_list[b] is not None:
                        h_ton4_np[b, :take] = ton4_list[b][f0:f0 + take]
                    if aud_bands[b] is not None:
                        h_aud_np[b, :take * 5] = aud_bands[b][f0 * 5:(f0 + take) * 5]

            self.d_in_kc_l[:, :cur_len].copy_(self._h_kc_l[:, :cur_len], non_blocking=True)
            self.d_in_kc_r[:, :cur_len].copy_(self._h_kc_r[:, :cur_len], non_blocking=True)
            self.d_in_dn4[:, :cur_len].copy_(self._h_dn4[:, :cur_len], non_blocking=True)
            self.d_in_tonic4[:, :cur_len].copy_(self._h_tonic4[:, :cur_len], non_blocking=True)
            self.d_in_aud[:, :cur_len * 5].copy_(self._h_aud[:, :cur_len * 5], non_blocking=True)
            for i, meta in enumerate(self.d_launch_metas):
                meta[0] = f0
                meta[1] = cur_len
                meta[2] = i * self.steps_per_launch
                meta[3] = self.steps_per_launch
            self._graph.replay()
            ev_chunks.append(self.d_out_ev[:, :cur_len].cpu().numpy())

        torch.cuda.synchronize(self.device)
        fstate_out = self.d_fstate.cpu().numpy()
        dacc_out = self.d_dacc.cpu().numpy()
        spcnt_out = self.d_spcnt.cpu().numpy()
        ev_all = np.concatenate(ev_chunks, axis=1) if ev_chunks else np.zeros((self.B, 0), dtype=np.uint8)
        wall_tot = time.perf_counter() - t_wall0

        # 3. Unpack standard Episode Result Dicts for all B flies
        results: list[dict[str, Any]] = []
        n_fb = int(fc["n_fb"]); n_col = int(fc["n_col"]); n_in = int(fc["n_in"])
        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            nf = n_frames_list[b]
            dur = max(nf * 0.005, 1e-6)
            n_aud = int(cfg["n_aud_relays"]); n_dan_pool = int(cfg["n_dan_per_pool"])
            sub_kc = int(icfg_h[b, _ICFG_OFF["sub_kc"]])
            min_rel = int(icfg_h[b, _ICFG_OFF["min_rel"]])

            ev_b = ev_all[b, :nf]
            downs_list = []
            ups_list = []
            for k in range(4):
                dk = (np.flatnonzero(ev_b & (1 << k)) + 1) * 5
                uk = (np.flatnonzero(ev_b & (1 << (4 + k))) + 1) * 5
                verify_switch_events(dk, uk, min_rel)
                downs_list.append(dk.astype(np.int64))
                ups_list.append(uk.astype(np.int64))
            holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]

            fs_b = fstate_out[b]
            n_aw = 17 * n_aud
            awpf_17 = fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + n_aw].reshape(17, n_aud)
            awnf_17 = fs_b[_FSTATE_OFF["awnf_17"]:_FSTATE_OFF["awnf_17"] + n_aw].reshape(17, n_aud)
            awps_17 = fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + n_aw].reshape(17, n_aud)
            awns_17 = fs_b[_FSTATE_OFF["awns_17"]:_FSTATE_OFF["awns_17"] + n_aw].reshape(17, n_aud)
            h17 = fs_b[_FSTATE_OFF["h17"]:_FSTATE_OFF["h17"] + 17]
            pw_out = dict(
                wpf_l=fs_b[_FSTATE_OFF["wpf_l"]:_FSTATE_OFF["wpf_l"] + _N_EL_GPU],
                wnf_l=fs_b[_FSTATE_OFF["wnf_l"]:_FSTATE_OFF["wnf_l"] + _N_EL_GPU],
                wps_l=fs_b[_FSTATE_OFF["wps_l"]:_FSTATE_OFF["wps_l"] + _N_EL_GPU],
                wns_l=fs_b[_FSTATE_OFF["wns_l"]:_FSTATE_OFF["wns_l"] + _N_EL_GPU],
                wpf_r=fs_b[_FSTATE_OFF["wpf_r"]:_FSTATE_OFF["wpf_r"] + _N_ER_GPU],
                wnf_r=fs_b[_FSTATE_OFF["wnf_r"]:_FSTATE_OFF["wnf_r"] + _N_ER_GPU],
                wps_r=fs_b[_FSTATE_OFF["wps_r"]:_FSTATE_OFF["wps_r"] + _N_ER_GPU],
                wns_r=fs_b[_FSTATE_OFF["wns_r"]:_FSTATE_OFF["wns_r"] + _N_ER_GPU],
                wpf_a=fs_b[_FSTATE_OFF["wpf_a"]:_FSTATE_OFF["wpf_a"] + _N_EA_GPU],
                wnf_a=fs_b[_FSTATE_OFF["wnf_a"]:_FSTATE_OFF["wnf_a"] + _N_EA_GPU],
                wps_a=fs_b[_FSTATE_OFF["wps_a"]:_FSTATE_OFF["wps_a"] + _N_EA_GPU],
                wns_a=fs_b[_FSTATE_OFF["wns_a"]:_FSTATE_OFF["wns_a"] + _N_EA_GPU],
                awpf_l=awpf_17[:7], awnf_l=awnf_17[:7], awps_l=awps_17[:7], awns_l=awns_17[:7],
                awpf_r=awpf_17[7:11], awnf_r=awnf_17[7:11], awps_r=awps_17[7:11], awns_r=awns_17[7:11],
                awpf_a=awpf_17[11:17], awnf_a=awnf_17[11:17], awps_a=awps_17[11:17], awns_a=awns_17[11:17],
                h_l=h17[:7], h_r=h17[7:11], h_ab=h17[11:17],
            )
            state_out = _unpack_sparse_kc_weights(pw_out, fc)

            sp = spcnt_out[b]
            da = dacc_out[b]
            dn_sp = sp[_SPCNT_OFF["dn"]:_SPCNT_OFF["dn"] + 4]
            fbn_sp = sp[_SPCNT_OFF["fbn"]:_SPCNT_OFF["fbn"] + 8]
            pam_sp = sp[_SPCNT_OFF["pam"]:_SPCNT_OFF["pam"] + 4]
            ppl1_sp = sp[_SPCNT_OFF["ppl1"]:_SPCNT_OFF["ppl1"] + 4]
            fb_sp = sp[_SPCNT_OFF["fb"]:_SPCNT_OFF["fb"] + n_fb]
            col_sp = sp[_SPCNT_OFF["col"]:_SPCNT_OFF["col"] + n_col]
            p3_sp = sp[_SPCNT_OFF["p3"]:_SPCNT_OFF["p3"] + 24]
            in_sp = sp[_SPCNT_OFF["in_sp"]:_SPCNT_OFF["in_sp"] + n_in]
            vnc_sp = sp[_SPCNT_OFF["vnc"]:_SPCNT_OFF["vnc"] + 20].reshape(4, 5)

            results.append(dict(
                engine="batched_gpu",
                batch_size=self.B,
                embodied=False,
                mode="1d_vnc",
                step_mode="5ms",
                kc_substeps_per_ms=sub_kc,
                downs=downs_list,
                ups=ups_list,
                state=state_out,
                kcgd_hz=float(sp[_SPCNT_OFF["kc_g"]] / (dur * 295.0)),
                kcabp_hz=float(sp[_SPCNT_OFF["kc_a"]] / (dur * 128.0)),
                aud_hz=float(sp[_SPCNT_OFF["aud"]] / (dur * n_aud)),
                dn_hz=[float(x) for x in (dn_sp / dur)],
                lal_in_hz_mean=float(np.mean(in_sp / dur)),
                fbn_hz=[float(x) for x in (fbn_sp / dur)],
                dan_pam_hz=[float(x) for x in (pam_sp / (dur * float(n_dan_pool)))],
                dan_ppl1_hz=[float(x) for x in (ppl1_sp / (dur * float(n_dan_pool)))],
                da_pam_mean_uM=float(da[_DACC_OFF["da_pam_acc"]] / max(nf, 1)),
                da_ppl1_mean_uM=float(da[_DACC_OFF["da_ppl1_acc"]] / max(nf, 1)),
                cgmp_mean=float(da[_DACC_OFF["cgmp_acc"]] / max(nf, 1)),
                pfl3_lr_hz=[
                    float(p3_sp[:12].sum()) / (12.0 * dur),
                    float(p3_sp[12:].sum()) / (12.0 * dur),
                ],
                fb_hz=float(fb_sp.sum()) / (max(n_fb, 1) * dur),
                col_hz=float(col_sp.sum()) / (max(n_col, 1) * dur),
                dpm_5ht_mean_lr=[float(da[_DACC_OFF["dpm_5ht_l"]] / max(nf, 1)), float(da[_DACC_OFF["dpm_5ht_r"]] / max(nf, 1))],
                mean_hold_ms=holds,
                v_min_mv=float(da[_DACC_OFF["v_min_all"]]),
                v_max_mv=float(da[_DACC_OFF["v_max_all"]]),
                wall_s=round(wall_tot, 4),
                vnc_spikes=dict(
                    in_exc=[int(vnc_sp[k, 0]) for k in range(4)],
                    in_inh=[int(vnc_sp[k, 1]) for k in range(4)],
                    mn_slow=[int(vnc_sp[k, 2]) for k in range(4)],
                    mn_fast=[int(vnc_sp[k, 3]) for k in range(4)],
                    mn_ext=[int(vnc_sp[k, 4]) for k in range(4)],
                ),
            ))
        return results

