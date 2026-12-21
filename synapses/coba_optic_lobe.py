"""Frontier 3A: 100% Biophysical Cellular `COBA` *Drosophila* Optic Lobe (`synapses/coba_optic_lobe.py`).

Replaces ALL algebraic filter shortcuts in `osu_optic_lobe_v7.py` (exponential moving averages,
frame-counter bar timers, binary hold latches, and timestamp FIFO queues) with a strictly causal,
`1 ms` exponential-Euler **Conductance-Based (`COBA`)** *Drosophila* optic-lobe microcircuit
driven exclusively by raw pixels-only `BoxEye` receptor intensities `(s_hit, s_pre, s_mid, s_hi)`.

Simulated cell populations (`185` named core optic cells + `4` `v_off_snap` OFF-snap relay
interneurons = `189` simulated `COBA` compartments across `4` lanes × `4` vertical strips):
  1. **Outer Photoreceptors `R1–R6` (`16` cells = `4 strips × 4 lanes`)**:
     `E_L = -60 mV`, `E_dep = 0 mV` (TRP/TRPL channels), `C_m = 4 pF`, `g_L = 1.0 nS`
     (`tau_m = 4 ms`). Depolarization drives graded histamine release `r_hist` (`0.0` exact
     at rest `V_R = -60 mV`; zero-dark-histamine simplified baseline).
  2. **Lamina Monopolar Cells `L1` (ON), `L2` (OFF), `L3` (Sustained) (`48` cells)**:
     Sign-inverting histaminergic **`Ort` (`HisCl2` / `hclA`)** chloride conductance
     (`E_Cl = -75 mV`, `E_L = -55 mV`; note `HisCl1`/`hclB` is localized to laminar
     epithelial glia and `R7/R8` inner photoreceptors per Pantazis et al. 2008, Gao et al.
     2008, and Schnaitmann et al. 2018) hyperpolarizes `L1, L2, L3` toward `-75 mV` on
     bright light. `L1` (`tau_ad = 13 ms`) and `L2` (`tau_ad = 22 ms` / `12 ms` tap-hit)
     express balanced `I_h` / `C2-C3` centrifugal adaptation conductance (`E_h = -25 mV`)
     such that steady light cancels identically at `V_L = -55 mV` (`exact 0` tonic output
     on blank/uniform/steady screens), `L1` hyperpolarizes crisply at ON edges, `L2`
     rebounds above `-55 mV` at OFF edges, and `L3` maintains sustained hyperpolarization
     (`-55 mV -> -72 mV`).
  3. **Medulla Relay Neurons `Mi1/Tm3` (ON), `Tm1/Tm2` (OFF), and sustained-ON bar-body
     relay proxy `Tm9` (`48` cells)**:
     `E_L = -60 mV`, `E_exc = 0 mV`. `Mi1` receives sign-inverted ON drive from `L1`
     (proxy for biological `L1` glutamatergic `GluClα` disinhibition), `Tm1/Tm2` receives
     cholinergic excitation from `L2` OFF-rebound, and the sustained-ON bar-body pathway
     (config/variable name `Tm9` retained for compatibility) acts as a **sustained-ON
     medulla relay proxy** driven by sign-inverted `L3` hyperpolarization. Biological note:
     in *Drosophila*, `L3 -> Tm9` is sign-preserving cholinergic **OFF** (depolarizes to
     dark, hyperpolarizes to light; Silies et al. 2013; Fisher et al. 2015; Molina-Obando
     et al. 2019), whereas sustained ON luminance flows via `L1 -> Mi1/Mi4`.
  4. **Elementary Motion Detectors `T4` (`64` subunits = `4 lanes × 16 delays`) -> `VS` (`1` cell)
     and `LC4/LPLC2` (`4` cells)**:
     2-arm Hassenstein-Reichardt coincidence proxy (`Mi1_hi(t - d_m)` × `Mi1_mid(t)` with
     `Mi4/CT1` onset shunting; omits the `Mi9` 3rd-arm OFF disinhibition and `T5` OFF EMD)
     drives push-pull excitatory/inhibitory conductances onto wide-field `VS`
     (`C_m = 1500 pF`, `g_L = 0.20 nS`, `tau_VS = 7.5 s` slow adaptive speed-envelope
     integrator — distinct from passive somatic *Drosophila* `VS` `tau_m ~ 10–30 ms` in
     Joesch et al. 2008 / Schnell et al. 2010 — `E_L = -50 mV`, `E_exc = 0 mV`,
     `E_inh = -75 mV`). `V_VS` modulates causal axonal/dendritic delays onto `LC4`
     (task-adapted `Mi1_hit` speed-compensated ON proxy; biological `LC4` is a looming
     `r/v` detector) and `LC10`/`Tm1_mid` LN tail release.
  5. **Lobula Columnar `LC10` Spatial Bar-Length Coincidence Cells (`4` `COBA` cells) +
     `v_off_snap` OFF-Snap Relay Units (`4` `COBA` compartments)**:
     Task-adapted elongated-bar proxy (biological `LC10` tracks small moving objects):
     dendritic `Tm9_hit × Tm9_pre × Tm9_mid` shunting coincidence + `NMDA` slow unblock
     (`V_VS`-scaled charging rate) + `Tm9_mid/pre` sustained hold + reciprocal `GABA_A`
     inhibition (`E_inh = -75 mV`) from `Tm1/Tm2` OFF cells. Remains at resting `-60 mV` on
     compact `34 px` taps, depolarizes cleanly on true LN bodies, and gets quenched by
     `Tm1/Tm2` OFF `~20-24 ms` before `t_end`, recruiting the `4` `v_off_snap` COBA
     rebound interneurons.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from numba import njit
import numpy as np

from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_unified import load_v2_connectomes
from .osu_5k_challenger import compute_combo_and_ln_metrics
from .osu_mania_fly_arena import DT_MS, FRAME_SIZE, parse_osu_4k, score_osu_4k
from .osu_optic_lobe_v7 import OPTIC_V7_DIR, load_cached_optic_v7_stream
from .osu_user_pool_multispeed import load_cached_speed_stream
from .osu_user_pool_trainer import POOL_DIR, STREAMS_S28_DIR, synthesize_chart_audio_1ms


# ---------------------------------------------------------------------------
# Constants & Biophysical Configuration
# ---------------------------------------------------------------------------

E_L_PHOTORECEPTOR_MV: float = -60.0
E_DEP_TRP_MV: float = 0.0
C_M_PHOTORECEPTOR_PF: float = 4.0
G_L_PHOTORECEPTOR_NS: float = 1.0

E_L_LAMINA_MV: float = -55.0
E_CL_HIS_MV: float = -75.0
E_H_REBOUND_MV: float = -25.0
C_M_LAMINA_PF: float = 3.0
G_L_LAMINA_NS: float = 1.0

E_L_MEDULLA_MV: float = -60.0
E_EXC_MV: float = 0.0
E_INH_GABA_MV: float = -75.0
C_M_MEDULLA_PF: float = 3.0
G_L_MEDULLA_NS: float = 1.0

E_L_VS_MV: float = -50.0
# Slow adaptive speed-envelope integrator: tau_VS = 1500 pF / 0.20 nS = 7.5 s
# (distinct from passive somatic Drosophila VS membrane tau_m ~ 10-30 ms; Joesch 2008 / Schnell 2010).
C_M_VS_PF: float = 1500.0
G_L_VS_NS: float = 0.20

V_MIN_PHYS_MV: float = -80.0
V_MAX_PHYS_MV: float = 10.0

N_T4_DELAYS: int = 16
T4_DELAYS_MS: tuple[int, ...] = (93, 81, 72, 65, 59, 54, 50, 46, 43, 40, 38, 36, 34, 32, 31, 29)
# 185 named core optic cells + 4 v_off_snap OFF-snap COBA relay units = 189 total COBA compartments
N_COBA_OPTIC_CELLS: int = 16 + 48 + 48 + 64 + 1 + 4 + 4  # 185 named core optic cells
N_COBA_OFF_SNAP_CELLS: int = 4  # 4 v_off_snap COBA relay units
N_COBA_OPTIC_TOTAL_COMPARTMENTS: int = N_COBA_OPTIC_CELLS + N_COBA_OFF_SNAP_CELLS  # 189 total

COBA_OPTIC_DEFAULT_CFG: dict[str, float] = {
    # Output coupling (compatible with Phase 8 PINNACLE_V8_CFG / OPTIC_V8_PINNACLE_CFG)
    "dn4_w": 0.01,
    "l1_w": 0.105,
    # Photoreceptor R1-R6 (16 cells)
    "g_photo_max_ns": 2.5,
    "s_dark_floor": 1e-5,
    "v_half_hist_mv": -34.0,
    "k_hist_mv": 7.0,
    # Lamina L1, L2, L3 (48 cells)
    "g_his_max_ns": 4.5,
    "g_his_l3_max_ns": 5.5,
    "tau_l1_ad_ms": 13.0,
    "tau_l2_ad_ms": 22.0,
    "tau_l2_tap_ad_ms": 12.0,
    # Medulla Mi1/Tm3, Tm1/Tm2, Tm9 (48 cells)
    "k_mi1_ns_mv": 0.18,
    "k_tm1_ns_mv": 0.20,
    "k_tm9_ns_mv": 0.16,
    "v_th_mi1_mv": -58.5,
    "mi1_out_scale": 195.0,  # maps V_Mi1 peak (~ -20 mV) to ~0.20 matching v7
    "v_th_tm1_mv": -55.0,
    "tm1_out_scale": 42.0,
    # T4 (64 subunits) -> VS (1 cell)
    "vs_dy_px": 26.0,
    "vs_v_init_px_ms": 0.58,
    "vs_v_ref_px_ms": 0.5948,
    "vs_v_min_px_ms": 0.30,
    "vs_v_max_px_ms": 1.00,
    "vs_v_gain_mv": 40.0,  # mV per (px/ms) around v_init
    "v_th_t4_mi1_mv": -45.0,
    "g_t4_max_ns": 12.0,
    "v_th_t4_out_mv": -42.0,
    "g_t4_to_vs_ns": 20.0,
    # LC4/LPLC2 speed-compensated ON projection (4 cells)
    "vs_comp_gain_px": 16.0,
    "g_lc4_max_ns": 4.5,
    "v_th_lc4_mv": -58.5,
    "lc4_out_scale": 190.0,
    # LC10 spatial bar-length coincidence + Tm1/Tm2 OFF-snap (4 + 4 cells)
    "off_delay_px": 12.0,
    "bar_thresh": 0.28,
    "bar_confirm_px": 14.0,
    "mid_off_thresh": 0.18,
    "hit_off_thresh": 0.15,
    "lc10_hold_base": 0.42,
    "off_pulse_amp": 0.45,
    "tau_off_snap_ms": 22.0,
    "tap_off_gain": 0.80,
    "g_lc10_coinc_ns": 5.0,
    "g_lc10_sustain_ns": 3.5,
    "g_lc10_nmda_rec_ns": 4.5,
    "g_tm1_to_lc10_gaba_ns": 14.0,
    "v_th_lc10_nmda_mv": -43.0,
    "v_th_lc10_out_mv": -43.0,
    "lc10_out_scale": 92.0,
}


def build_coba_optic_cfg(overrides: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, float]:
    """Return a copy of `COBA_OPTIC_DEFAULT_CFG` updated with optional overrides."""
    cfg = dict(COBA_OPTIC_DEFAULT_CFG)
    if overrides:
        for k, v in overrides.items():
            if k in cfg and v is not None:
                cfg[k] = float(v)
    for k, v in kwargs.items():
        if k in cfg and v is not None:
            cfg[k] = float(v)
    return cfg


# ---------------------------------------------------------------------------
# Numba Causal 1 ms Exponential-Euler COBA Optic-Lobe Microcircuit
# ---------------------------------------------------------------------------

@njit(cache=True)
def _exp_euler_coba(v: float, c_m: float, g_l: float, e_l: float, g_tot: float, g_e_sum: float, dt: float) -> float:
    """Exact 1 ms exponential-Euler step for a conductance-based membrane."""
    v_inf = g_e_sum / g_tot
    decay = math.exp(-dt * g_tot / c_m)
    return v_inf + (v - v_inf) * decay


@njit(cache=True)
def _run_coba_optic_lobe_njit(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    dn4_w: float,
    l1_w: float,
    g_photo_max_ns: float,
    s_dark_floor: float,
    v_half_hist_mv: float,
    k_hist_mv: float,
    g_his_max_ns: float,
    g_his_l3_max_ns: float,
    tau_l1_ad_ms: float,
    tau_l2_ad_ms: float,
    tau_l2_tap_ad_ms: float,
    k_mi1_ns_mv: float,
    k_tm1_ns_mv: float,
    k_tm9_ns_mv: float,
    v_th_mi1_mv: float,
    mi1_out_scale: float,
    v_th_tm1_mv: float,
    tm1_out_scale: float,
    vs_dy_px: float,
    vs_v_init_px_ms: float,
    vs_v_ref_px_ms: float,
    vs_v_min_px_ms: float,
    vs_v_max_px_ms: float,
    vs_v_gain_mv: float,
    v_th_t4_mi1_mv: float,
    g_t4_max_ns: float,
    v_th_t4_out_mv: float,
    g_t4_to_vs_ns: float,
    vs_comp_gain_px: float,
    g_lc4_max_ns: float,
    v_th_lc4_mv: float,
    lc4_out_scale: float,
    off_delay_px: float,
    bar_thresh: float,
    bar_confirm_px: float,
    mid_off_thresh: float,
    hit_off_thresh: float,
    lc10_hold_base: float,
    off_pulse_amp: float,
    tau_off_snap_ms: float,
    tap_off_gain: float,
    g_lc10_coinc_ns: float,
    g_lc10_sustain_ns: float,
    g_lc10_nmda_rec_ns: float,
    g_tm1_to_lc10_gaba_ns: float,
    v_th_lc10_nmda_mv: float,
    v_th_lc10_out_mv: float,
    lc10_out_scale: float,
    frame_dt_ms: float,
) -> tuple[
    np.ndarray,  # dn4_eff (T, 4)
    np.ndarray,  # tonic4_signed (T, 4)
    np.ndarray,  # v_vs_trace (T,)
    np.ndarray,  # v_r_trace (T, 4, 4) -> peak stats
    np.ndarray,  # scalar_stats (8,)
]:
    """Strictly causal 1 ms sub-stepped COBA Drosophila optic-lobe microcircuit."""
    n_frames = s_hit.shape[0]
    dn4_eff = np.zeros((n_frames, 4), dtype=np.float32)
    tonic4_signed = np.zeros((n_frames, 4), dtype=np.float32)
    v_vs_trace = np.empty(n_frames, dtype=np.float32)
    # 8 scalar summary stats: [v_min_mv, v_max_mv, r_hist_peak, l1_min_mv, mi1_max_mv, lc10_max_mv, tm1_max_mv, r_max_mv]
    scalar_stats = np.empty(8, dtype=np.float64)
    # Per-frame diagnostic peaks for R, L1, Mi1, LC10, Tm1 (4 strips/lanes summary)
    diag_peaks = np.zeros((n_frames, 5), dtype=np.float32)

    if n_frames == 0:
        scalar_stats[0] = E_L_PHOTORECEPTOR_MV
        scalar_stats[1] = E_L_LAMINA_MV
        scalar_stats[2] = 0.0
        scalar_stats[3] = E_L_LAMINA_MV
        scalar_stats[4] = E_L_MEDULLA_MV
        scalar_stats[5] = E_L_MEDULLA_MV
        scalar_stats[6] = E_L_MEDULLA_MV
        scalar_stats[7] = E_L_PHOTORECEPTOR_MV
        return dn4_eff, tonic4_signed, v_vs_trace, diag_peaks, scalar_stats

    n_sub = int(round(frame_dt_ms))
    if n_sub < 1:
        n_sub = 1
    dt = frame_dt_ms / float(n_sub)  # 1.0 ms

    # Reversal & membrane constants
    e_lr = E_L_PHOTORECEPTOR_MV
    e_dep = E_DEP_TRP_MV
    cm_r = C_M_PHOTORECEPTOR_PF
    gl_r = G_L_PHOTORECEPTOR_NS

    e_ll = E_L_LAMINA_MV
    e_cl = E_CL_HIS_MV
    e_h = E_H_REBOUND_MV
    cm_l = C_M_LAMINA_PF
    gl_l = G_L_LAMINA_NS
    # Exact steady-state balance: g_reb * (e_h - e_ll) == g_his * (e_ll - e_cl)
    g_reb_max_ns = g_his_max_ns * (e_ll - e_cl) / (e_h - e_ll)

    e_lm = E_L_MEDULLA_MV
    e_exc = E_EXC_MV
    e_inh = E_INH_GABA_MV
    cm_m = C_M_MEDULLA_PF
    gl_m = G_L_MEDULLA_NS
    cm_tm9 = 2.0
    cm_lc4 = 1.5
    cm_lc10 = 5.0
    cm_t4 = 1.5

    e_lvs = E_L_VS_MV
    cm_vs = C_M_VS_PF
    gl_vs = G_L_VS_NS

    # Histamine sigmoid rest baseline so r_hist == 0.0 exact at V_R == e_lr
    sig_rest = 1.0 / (1.0 + math.exp(-(e_lr - v_half_hist_mv) / k_hist_mv))
    inv_one_m_sig_rest = 1.0 / (1.0 - sig_rest)

    # Adaptation decay factors at dt = 1 ms
    q_l1 = math.exp(-dt / tau_l1_ad_ms)
    one_m_ql1 = 1.0 - q_l1
    q_l2 = math.exp(-dt / tau_l2_ad_ms)
    one_m_ql2 = 1.0 - q_l2
    q_l2_tap = math.exp(-dt / tau_l2_tap_ad_ms)
    one_m_ql2_tap = 1.0 - q_l2_tap

    # Reference Tm9 depolarization corresponding to bar_thresh / mid_off_thresh / hit_off_thresh
    # Compute exact steady-state V_Tm9(s) for calibration consistency
    def_g_r_bar = g_photo_max_ns * bar_thresh
    def_vr_bar = (gl_r * e_lr + def_g_r_bar * e_dep) / (gl_r + def_g_r_bar)
    sig_bar = 1.0 / (1.0 + math.exp(-(def_vr_bar - v_half_hist_mv) / k_hist_mv))
    rh_bar = (sig_bar - sig_rest) * inv_one_m_sig_rest
    def_vl3_bar = (gl_l * e_ll + g_his_l3_max_ns * rh_bar * e_cl) / (gl_l + g_his_l3_max_ns * rh_bar)
    def_gtm9_bar = k_tm9_ns_mv * (e_ll - def_vl3_bar)
    v_tm9_bar_th = (gl_m * e_lm + def_gtm9_bar * e_exc) / (gl_m + def_gtm9_bar)

    def_g_r_mid = g_photo_max_ns * mid_off_thresh
    def_vr_mid = (gl_r * e_lr + def_g_r_mid * e_dep) / (gl_r + def_g_r_mid)
    sig_mid = 1.0 / (1.0 + math.exp(-(def_vr_mid - v_half_hist_mv) / k_hist_mv))
    rh_mid = (sig_mid - sig_rest) * inv_one_m_sig_rest
    def_vl3_mid = (gl_l * e_ll + g_his_l3_max_ns * rh_mid * e_cl) / (gl_l + g_his_l3_max_ns * rh_mid)
    def_gtm9_mid = k_tm9_ns_mv * (e_ll - def_vl3_mid)
    v_tm9_mid_th = (gl_m * e_lm + def_gtm9_mid * e_exc) / (gl_m + def_gtm9_mid)

    def_g_r_hit = g_photo_max_ns * hit_off_thresh
    def_vr_hit = (gl_r * e_lr + def_g_r_hit * e_dep) / (gl_r + def_g_r_hit)
    sig_hit = 1.0 / (1.0 + math.exp(-(def_vr_hit - v_half_hist_mv) / k_hist_mv))
    rh_hit = (sig_hit - sig_rest) * inv_one_m_sig_rest
    def_vl3_hit = (gl_l * e_ll + g_his_l3_max_ns * rh_hit * e_cl) / (gl_l + g_his_l3_max_ns * rh_hit)
    def_gtm9_hit = k_tm9_ns_mv * (e_ll - def_vl3_hit)
    v_tm9_hit_th = (gl_m * e_lm + def_gtm9_hit * e_exc) / (gl_m + def_gtm9_hit)

    # Full bright Tm9 reference (~s=0.50, or raised above bar/mid thresholds to prevent div-by-zero / sign flip)
    s_bar_gap = 0.50 - bar_thresh
    if s_bar_gap < 1e-4:
        s_bar_gap = 1e-4
    s_mid_gap = 0.50 - mid_off_thresh
    if s_mid_gap < 1e-4:
        s_mid_gap = 1e-4
    s_full_ref = 0.50
    if bar_thresh + s_bar_gap > s_full_ref:
        s_full_ref = bar_thresh + s_bar_gap
    if mid_off_thresh + s_mid_gap > s_full_ref:
        s_full_ref = mid_off_thresh + s_mid_gap
    def_g_r_full = g_photo_max_ns * s_full_ref
    def_vr_full = (gl_r * e_lr + def_g_r_full * e_dep) / (gl_r + def_g_r_full)
    sig_full = 1.0 / (1.0 + math.exp(-(def_vr_full - v_half_hist_mv) / k_hist_mv))
    rh_full = (sig_full - sig_rest) * inv_one_m_sig_rest
    def_vl3_full = (gl_l * e_ll + g_his_l3_max_ns * rh_full * e_cl) / (gl_l + g_his_l3_max_ns * rh_full)
    def_gtm9_full = k_tm9_ns_mv * (e_ll - def_vl3_full)
    v_tm9_full = (gl_m * e_lm + def_gtm9_full * e_exc) / (gl_m + def_gtm9_full)
    denom_bar_mv = v_tm9_full - v_tm9_bar_th
    if denom_bar_mv < 1e-4:
        denom_bar_mv = 1e-4
    denom_mid_mv = v_tm9_full - v_tm9_mid_th
    if denom_mid_mv < 1e-4:
        denom_mid_mv = 1e-4

    # State arrays: 4 strips (0=hit, 1=pre, 2=mid, 3=hi) x 4 lanes
    v_r = np.full((4, 4), e_lr, dtype=np.float64)
    v_l1 = np.full((4, 4), e_ll, dtype=np.float64)
    v_l2 = np.full((4, 4), e_ll, dtype=np.float64)
    v_l3 = np.full((4, 4), e_ll, dtype=np.float64)
    a_l1 = np.zeros((4, 4), dtype=np.float64)
    a_l2 = np.zeros((4, 4), dtype=np.float64)

    v_mi1 = np.full((4, 4), e_lm, dtype=np.float64)
    v_tm1 = np.full((4, 4), e_lm, dtype=np.float64)
    v_tm9 = np.full((4, 4), e_lm, dtype=np.float64)

    # T4 delay subunits: 4 lanes x 16 delays spaced uniformly in velocity (0.28..0.88 px/ms)
    # Scaled by vs_dy_px / 26.0 and 1 / dt (exact match to T4_DELAYS_MS at vs_dy_px=26.0, dt=1.0 ms).
    t4_base_delays = np.array(
        (93, 81, 72, 65, 59, 54, 50, 46, 43, 40, 38, 36, 34, 32, 31, 29),
        dtype=np.int64,
    )
    t4_delays = np.empty(16, dtype=np.int64)
    dy_dt_scale = (vs_dy_px / 26.0) / dt
    for m in range(16):
        dm_i = int(round(float(t4_base_delays[m]) * dy_dt_scale))
        if dm_i < 1:
            dm_i = 1
        elif dm_i > 126:
            dm_i = 126
        t4_delays[m] = dm_i
    v_t4 = np.full((4, 16), e_lm, dtype=np.float64)
    # Mi4/CT1 fast inhibitory shunting state on T4 (tau=4 ms) isolates crisp ON-edge coincidence
    b_t4_hi = np.zeros(4, dtype=np.float64)
    b_t4_mid = np.zeros(4, dtype=np.float64)
    q_ct1 = math.exp(-dt / 4.0)
    one_m_qct1 = 1.0 - q_ct1

    # Precompute T4 -> VS push-pull synaptic reversal split alpha_m
    t4_alpha = np.empty(16, dtype=np.float64)
    inv_span_ei = 1.0 / (e_exc - e_inh)
    for m in range(16):
        v_pref = 0.28 + 0.04 * float(m)
        if v_pref < vs_v_min_px_ms:
            v_pref = vs_v_min_px_ms
        elif v_pref > vs_v_max_px_ms:
            v_pref = vs_v_max_px_ms
        v_eq_m = e_lvs + vs_v_gain_mv * (v_pref - vs_v_init_px_ms)
        if v_eq_m < e_inh + 2.0:
            v_eq_m = e_inh + 2.0
        elif v_eq_m > e_exc - 2.0:
            v_eq_m = e_exc - 2.0
        t4_alpha[m] = (v_eq_m - e_inh) * inv_span_ei

    v_vs = e_lvs

    # LC4 & LC10 & Dendritic NMDA / OFF-snap COBA states (4 lanes)
    v_lc4 = np.full(4, e_lm, dtype=np.float64)
    v_lc10 = np.full(4, e_lm, dtype=np.float64)
    # Slow dendritic NMDA priming conductance state [0, 1] for bar confirmation (COBA NMDA gate)
    s_nmda = np.zeros(4, dtype=np.float64)
    # GABAergic OFF-snap rebound interneuron state (Tm1/Tm2_mid -> LC10 & VNC extensor)
    v_off_snap = np.full(4, e_lm, dtype=np.float64)

    # 1 ms causal axonal delay ring buffers (length 128 >= max delay 93 ms & max LC4/OFF delay 60 ms)
    # Initialize buf_tm9_mid to resting medulla potential E_L_MEDULLA_MV (-60.0 mV), NOT 0.0 mV (E_exc)!
    buf_len = 128
    buf_mi1_hi = np.zeros((buf_len, 4), dtype=np.float64)
    buf_mi1_hit = np.zeros((buf_len, 4), dtype=np.float64)
    buf_tm9_mid = np.full((buf_len, 4), e_lm, dtype=np.float64)
    buf_tm1_mid = np.zeros((buf_len, 4), dtype=np.float64)
    ring_idx = 0

    inv_v_ref = 1.0 / vs_v_ref_px_ms
    max_comp_delay_ms = 60.0

    # Global physiological voltage tracker across ALL 189 COBA compartments (185 named + 4 v_off_snap)
    g_vmin = e_lr
    g_vmax = e_lvs
    has_nonfinite = False
    r_hist_peak = 0.0
    l1_min_mv = e_ll
    mi1_max_mv = e_lm
    lc10_max_mv = e_lm
    tm1_max_mv = e_lm
    r_max_mv = e_lr

    s_cur = np.empty((4, 4), dtype=np.float64)
    r_hist = np.empty((4, 4), dtype=np.float64)
    mi1_raw_act = np.empty((4, 4), dtype=np.float64)
    tm1_raw_act = np.empty((4, 4), dtype=np.float64)

    q_snap = math.exp(-dt / tau_off_snap_ms)

    for f in range(n_frames):
        # Latch current 5 ms frame intensities (strictly causal: never touches f+1)
        for k in range(4):
            sh = float(s_hit[f, k])
            sp = float(s_pre[f, k])
            sm = float(s_mid[f, k])
            shi = float(s_hi[f, k])
            s_cur[0, k] = sh - s_dark_floor if (not math.isfinite(sh) or sh > s_dark_floor) else 0.0
            s_cur[1, k] = sp - s_dark_floor if (not math.isfinite(sp) or sp > s_dark_floor) else 0.0
            s_cur[2, k] = sm - s_dark_floor if (not math.isfinite(sm) or sm > s_dark_floor) else 0.0
            s_cur[3, k] = shi - s_dark_floor if (not math.isfinite(shi) or shi > s_dark_floor) else 0.0

        f_r_max = e_lr
        f_l1_min = e_ll
        f_mi1_max = e_lm
        f_lc10_max = e_lm
        f_tm1_max = e_lm

        for _sub in range(n_sub):
            # ------------------------------------------------------------------
            # 1. R1-R6 Photoreceptors -> 2. L1/L2/L3 Lamina -> 3. Mi1/Tm1/Tm9 Medulla
            # ------------------------------------------------------------------
            for b in range(4):
                for k in range(4):
                    sb = s_cur[b, k]
                    vr_old = v_r[b, k]
                    if sb == 0.0 and vr_old == e_lr:
                        vr_new = e_lr
                        rh = 0.0
                    else:
                        gp = g_photo_max_ns * sb
                        vr_new = _exp_euler_coba(
                            vr_old, cm_r, gl_r, e_lr,
                            gl_r + gp, gl_r * e_lr + gp * e_dep, dt,
                        )
                        if abs(vr_new - e_lr) < 1e-12 and sb == 0.0:
                            vr_new = e_lr
                        sig_v = 1.0 / (1.0 + math.exp(-(vr_new - v_half_hist_mv) / k_hist_mv))
                        rh = (sig_v - sig_rest) * inv_one_m_sig_rest
                        if rh < 0.0:
                            rh = 0.0
                    v_r[b, k] = vr_new
                    r_hist[b, k] = rh

                    if not math.isfinite(vr_new):
                        has_nonfinite = True
                    elif vr_new < g_vmin:
                        g_vmin = vr_new
                    if vr_new > g_vmax:
                        g_vmax = vr_new
                    if vr_new > r_max_mv:
                        r_max_mv = vr_new
                    if vr_new > f_r_max:
                        f_r_max = vr_new
                    if rh > r_hist_peak:
                        r_hist_peak = rh

                    # L1 (ON-transient, tau=13 ms)
                    al1 = a_l1[b, k]
                    if rh == 0.0 and al1 == 0.0 and v_l1[b, k] == e_ll:
                        vl1_new = e_ll
                    else:
                        gh = g_his_max_ns * rh
                        gr = g_reb_max_ns * al1
                        vl1_new = _exp_euler_coba(
                            v_l1[b, k], cm_l, gl_l, e_ll,
                            gl_l + gh + gr, gl_l * e_ll + gh * e_cl + gr * e_h, dt,
                        )
                        al1_new = q_l1 * al1 + one_m_ql1 * rh
                        if al1_new < 1e-15 and rh == 0.0:
                            al1_new = 0.0
                        a_l1[b, k] = al1_new
                        if abs(vl1_new - e_ll) < 1e-12 and rh == 0.0 and al1_new == 0.0:
                            vl1_new = e_ll
                    v_l1[b, k] = vl1_new
                    if not math.isfinite(vl1_new):
                        has_nonfinite = True
                    elif vl1_new < g_vmin:
                        g_vmin = vl1_new
                    if vl1_new > g_vmax:
                        g_vmax = vl1_new
                    if vl1_new < l1_min_mv:
                        l1_min_mv = vl1_new
                    if vl1_new < f_l1_min:
                        f_l1_min = vl1_new

                    # L2 (OFF-rebound: tau=12 ms on hit strip for tap snap, 22 ms on pre/mid/hi for LN OFF)
                    al2 = a_l2[b, k]
                    if rh == 0.0 and al2 == 0.0 and v_l2[b, k] == e_ll:
                        vl2_new = e_ll
                    else:
                        gh = g_his_max_ns * rh
                        gr = g_reb_max_ns * al2
                        vl2_new = _exp_euler_coba(
                            v_l2[b, k], cm_l, gl_l, e_ll,
                            gl_l + gh + gr, gl_l * e_ll + gh * e_cl + gr * e_h, dt,
                        )
                        if b == 0:
                            al2_new = q_l2_tap * al2 + one_m_ql2_tap * rh
                        else:
                            al2_new = q_l2 * al2 + one_m_ql2 * rh
                        if al2_new < 1e-15 and rh == 0.0:
                            al2_new = 0.0
                        a_l2[b, k] = al2_new
                        if abs(vl2_new - e_ll) < 1e-12 and rh == 0.0 and al2_new == 0.0:
                            vl2_new = e_ll
                    v_l2[b, k] = vl2_new
                    if not math.isfinite(vl2_new):
                        has_nonfinite = True
                    elif vl2_new < g_vmin:
                        g_vmin = vl2_new
                    if vl2_new > g_vmax:
                        g_vmax = vl2_new

                    # L3 (Sustained hyperpolarization)
                    if rh == 0.0 and v_l3[b, k] == e_ll:
                        vl3_new = e_ll
                    else:
                        gh3 = g_his_l3_max_ns * rh
                        vl3_new = _exp_euler_coba(
                            v_l3[b, k], cm_l, gl_l, e_ll,
                            gl_l + gh3, gl_l * e_ll + gh3 * e_cl, dt,
                        )
                        if abs(vl3_new - e_ll) < 1e-12 and rh == 0.0:
                            vl3_new = e_ll
                    v_l3[b, k] = vl3_new
                    if not math.isfinite(vl3_new):
                        has_nonfinite = True
                    elif vl3_new < g_vmin:
                        g_vmin = vl3_new
                    if vl3_new > g_vmax:
                        g_vmax = vl3_new

                    # Mi1/Tm3 (ON-transient medulla cell)
                    d_l1 = e_ll - vl1_new
                    if d_l1 <= 0.0 and v_mi1[b, k] == e_lm:
                        vmi1_new = e_lm
                    else:
                        g_mi1 = k_mi1_ns_mv * d_l1 if d_l1 > 0.0 else 0.0
                        vmi1_new = _exp_euler_coba(
                            v_mi1[b, k], cm_m, gl_m, e_lm,
                            gl_m + g_mi1, gl_m * e_lm + g_mi1 * e_exc, dt,
                        )
                        if abs(vmi1_new - e_lm) < 1e-12 and g_mi1 == 0.0:
                            vmi1_new = e_lm
                    v_mi1[b, k] = vmi1_new
                    mi1_act = (vmi1_new - v_th_mi1_mv) / mi1_out_scale if vmi1_new > v_th_mi1_mv else 0.0
                    mi1_raw_act[b, k] = mi1_act
                    if not math.isfinite(vmi1_new):
                        has_nonfinite = True
                    elif vmi1_new < g_vmin:
                        g_vmin = vmi1_new
                    if vmi1_new > g_vmax:
                        g_vmax = vmi1_new
                    if vmi1_new > mi1_max_mv:
                        mi1_max_mv = vmi1_new
                    if vmi1_new > f_mi1_max:
                        f_mi1_max = vmi1_new

                    # Tm1/Tm2 (OFF-transient medulla cell)
                    d_l2 = vl2_new - e_ll
                    if d_l2 <= 0.0 and v_tm1[b, k] == e_lm:
                        vtm1_new = e_lm
                    else:
                        g_tm1 = k_tm1_ns_mv * d_l2 if d_l2 > 0.0 else 0.0
                        vtm1_new = _exp_euler_coba(
                            v_tm1[b, k], cm_m, gl_m, e_lm,
                            gl_m + g_tm1, gl_m * e_lm + g_tm1 * e_exc, dt,
                        )
                        if abs(vtm1_new - e_lm) < 1e-12 and g_tm1 == 0.0:
                            vtm1_new = e_lm
                    v_tm1[b, k] = vtm1_new
                    tm1_act = (vtm1_new - v_th_tm1_mv) / tm1_out_scale if vtm1_new > v_th_tm1_mv else 0.0
                    tm1_raw_act[b, k] = tm1_act
                    if not math.isfinite(vtm1_new):
                        has_nonfinite = True
                    elif vtm1_new < g_vmin:
                        g_vmin = vtm1_new
                    if vtm1_new > g_vmax:
                        g_vmax = vtm1_new
                    if vtm1_new > tm1_max_mv:
                        tm1_max_mv = vtm1_new
                    if vtm1_new > f_tm1_max:
                        f_tm1_max = vtm1_new

                    # Sustained-ON medulla relay proxy (named Tm9 for config compatibility;
                    # biological L3->Tm9 is sign-preserving cholinergic OFF per Fisher et al. 2015)
                    d_l3 = e_ll - vl3_new
                    if d_l3 <= 0.0 and v_tm9[b, k] == e_lm:
                        vtm9_new = e_lm
                    else:
                        g_tm9 = k_tm9_ns_mv * d_l3 if d_l3 > 0.0 else 0.0
                        vtm9_new = _exp_euler_coba(
                            v_tm9[b, k], cm_tm9, gl_m, e_lm,
                            gl_m + g_tm9, gl_m * e_lm + g_tm9 * e_exc, dt,
                        )
                        if abs(vtm9_new - e_lm) < 1e-12 and g_tm9 == 0.0:
                            vtm9_new = e_lm
                    v_tm9[b, k] = vtm9_new
                    if not math.isfinite(vtm9_new):
                        has_nonfinite = True
                    elif vtm9_new < g_vmin:
                        g_vmin = vtm9_new
                    if vtm9_new > g_vmax:
                        g_vmax = vtm9_new

            # Write causal 1 ms axonal buffers at ring_idx
            for k in range(4):
                # Crisp suprathreshold Mi1 drive with Mi4/CT1 onset shunting for T4 EMD
                v_hi = v_mi1[3, k]
                a_hi_raw = (v_hi - v_th_t4_mi1_mv) / 14.0 if v_hi > v_th_t4_mi1_mv else 0.0
                if a_hi_raw > 1.5:
                    a_hi_raw = 1.5
                a_hi_t4 = a_hi_raw - 0.90 * b_t4_hi[k]
                if a_hi_t4 < 0.0:
                    a_hi_t4 = 0.0
                b_t4_hi[k] = q_ct1 * b_t4_hi[k] + one_m_qct1 * a_hi_raw
                if b_t4_hi[k] < 1e-15 and a_hi_raw == 0.0:
                    b_t4_hi[k] = 0.0

                buf_mi1_hi[ring_idx, k] = a_hi_t4
                buf_mi1_hit[ring_idx, k] = mi1_raw_act[0, k]
                buf_tm9_mid[ring_idx, k] = v_tm9[2, k]
                buf_tm1_mid[ring_idx, k] = tm1_raw_act[2, k]

            # ------------------------------------------------------------------
            # 4. T4 (64 delay subunits) -> VS (1 wide-field COBA cell)
            # ------------------------------------------------------------------
            g_vs_exc = 0.0
            g_vs_inh = 0.0
            for k in range(4):
                v_mid = v_mi1[2, k]
                a_mid_raw = (v_mid - v_th_t4_mi1_mv) / 14.0 if v_mid > v_th_t4_mi1_mv else 0.0
                if a_mid_raw > 1.5:
                    a_mid_raw = 1.5
                a_mid_t4 = a_mid_raw - 0.90 * b_t4_mid[k]
                if a_mid_t4 < 0.0:
                    a_mid_t4 = 0.0
                b_t4_mid[k] = q_ct1 * b_t4_mid[k] + one_m_qct1 * a_mid_raw
                if b_t4_mid[k] < 1e-15 and a_mid_raw == 0.0:
                    b_t4_mid[k] = 0.0
                for m in range(16):
                    d_m = t4_delays[m]
                    idx_d = (ring_idx - d_m) & 127
                    a_hi_del = buf_mi1_hi[idx_d, k]
                    coinc_t4 = a_hi_del * a_mid_t4
                    if coinc_t4 <= 0.0 and v_t4[k, m] == e_lm:
                        vt4_new = e_lm
                    else:
                        g_t4 = g_t4_max_ns * coinc_t4
                        vt4_new = _exp_euler_coba(
                            v_t4[k, m], cm_t4, gl_m, e_lm,
                            gl_m + g_t4, gl_m * e_lm + g_t4 * e_exc, dt,
                        )
                        if abs(vt4_new - e_lm) < 1e-12 and g_t4 == 0.0:
                            vt4_new = e_lm
                    v_t4[k, m] = vt4_new
                    if not math.isfinite(vt4_new):
                        has_nonfinite = True
                    elif vt4_new < g_vmin:
                        g_vmin = vt4_new
                    if vt4_new > g_vmax:
                        g_vmax = vt4_new

                    if vt4_new > v_th_t4_out_mv:
                        out_m = (vt4_new - v_th_t4_out_mv) / 15.0
                        g_m = g_t4_to_vs_ns * (out_m * out_m)
                        al_m = t4_alpha[m]
                        g_vs_exc += al_m * g_m
                        g_vs_inh += (1.0 - al_m) * g_m

            if g_vs_exc > 0.0 or g_vs_inh > 0.0 or v_vs != e_lvs:
                # Slow adaptive speed-envelope integrator: C_m_VS = 1500 pF, g_L_VS = 0.20 nS -> tau_VS = 7.5 s
                # (distinct from passive somatic Drosophila VS tau_m ~ 10-30 ms; Joesch 2008 / Schnell 2010).
                v_vs = _exp_euler_coba(
                    v_vs, cm_vs, gl_vs, e_lvs,
                    gl_vs + g_vs_exc + g_vs_inh,
                    gl_vs * e_lvs + g_vs_exc * e_exc + g_vs_inh * e_inh,
                    dt,
                )
                if abs(v_vs - e_lvs) < 1e-12 and g_vs_exc == 0.0 and g_vs_inh == 0.0:
                    v_vs = e_lvs
            if not math.isfinite(v_vs):
                has_nonfinite = True
            elif v_vs < g_vmin:
                g_vmin = v_vs
            if v_vs > g_vmax:
                g_vmax = v_vs

            # Decode current causal scroll speed from V_VS membrane potential
            v_speed = vs_v_init_px_ms + (v_vs - e_lvs) / vs_v_gain_mv
            if v_speed < vs_v_min_px_ms:
                v_speed = vs_v_min_px_ms
            elif v_speed > vs_v_max_px_ms:
                v_speed = vs_v_max_px_ms

            # V_VS-modulated causal axonal delays (1-substep resolution with linear interp)
            inv_v_diff = (1.0 / v_speed) - inv_v_ref
            if inv_v_diff < 0.0:
                inv_v_diff = 0.0

            mi1_delay_ms = vs_comp_gain_px * inv_v_diff
            if mi1_delay_ms > max_comp_delay_ms:
                mi1_delay_ms = max_comp_delay_ms
            mi1_delay_steps = mi1_delay_ms / dt
            if mi1_delay_steps > float(buf_len - 2):
                mi1_delay_steps = float(buf_len - 2)
            d_lc4_0 = int(math.floor(mi1_delay_steps))
            d_lc4_1 = d_lc4_0 + 1
            f_lc4 = mi1_delay_steps - float(d_lc4_0)

            off_delay_ms = off_delay_px * inv_v_diff
            if off_delay_ms > max_comp_delay_ms:
                off_delay_ms = max_comp_delay_ms
            off_delay_steps = off_delay_ms / dt
            if off_delay_steps > float(buf_len - 2):
                off_delay_steps = float(buf_len - 2)
            d_off_0 = int(math.floor(off_delay_steps))
            d_off_1 = d_off_0 + 1
            f_off = off_delay_steps - float(d_off_0)

            confirm_req_ms = bar_confirm_px / v_speed

            # ------------------------------------------------------------------
            # 5. LC4 (4 cells) + 6. LC10 Spatial Bar-Length (4 cells) & Tm1 OFF
            # ------------------------------------------------------------------
            for k in range(4):
                # LC4 speed-compensated ON projection
                idx_l0 = (ring_idx - d_lc4_0) & 127
                idx_l1 = (ring_idx - d_lc4_1) & 127
                a_lc4_in = (1.0 - f_lc4) * buf_mi1_hit[idx_l0, k] + f_lc4 * buf_mi1_hit[idx_l1, k]
                if a_lc4_in <= 0.0 and v_lc4[k] == e_lm:
                    vlc4_new = e_lm
                else:
                    g_lc4 = g_lc4_max_ns * a_lc4_in * 5.0
                    vlc4_new = _exp_euler_coba(
                        v_lc4[k], cm_lc4, gl_m, e_lm,
                        gl_m + g_lc4, gl_m * e_lm + g_lc4 * e_exc, dt,
                    )
                    if abs(vlc4_new - e_lm) < 1e-12 and g_lc4 == 0.0:
                        vlc4_new = e_lm
                v_lc4[k] = vlc4_new
                if not math.isfinite(vlc4_new):
                    has_nonfinite = True
                elif vlc4_new < g_vmin:
                    g_vmin = vlc4_new
                if vlc4_new > g_vmax:
                    g_vmax = vlc4_new

                # LC10: Dendritic coincidence of Tm9_hit, Tm9_pre, Tm9_mid + NMDA unblock + Tm1 OFF GABA
                idx_o0 = (ring_idx - d_off_0) & 127
                idx_o1 = (ring_idx - d_off_1) & 127
                v_tm9_mid_del = (1.0 - f_off) * buf_tm9_mid[idx_o0, k] + f_off * buf_tm9_mid[idx_o1, k]
                tm1_mid_del = (1.0 - f_off) * buf_tm1_mid[idx_o0, k] + f_off * buf_tm1_mid[idx_o1, k]

                v_tm9_hit_k = v_tm9[0, k]
                v_tm9_pre_k = v_tm9[1, k]
                v_tm9_mid_k = v_tm9[2, k]

                # Normalized bar coincidence from Tm9 membranes (0.0 below bar_thresh)
                c0 = (v_tm9_hit_k - v_tm9_bar_th) / denom_bar_mv if v_tm9_hit_k > v_tm9_bar_th else 0.0
                c1 = (v_tm9_pre_k - v_tm9_bar_th) / denom_bar_mv if v_tm9_pre_k > v_tm9_bar_th else 0.0
                c2 = (v_tm9_mid_k - v_tm9_bar_th) / denom_bar_mv if v_tm9_mid_k > v_tm9_bar_th else 0.0
                c_min = c0
                if c1 < c_min:
                    c_min = c1
                if c2 < c_min:
                    c_min = c2

                # NMDA dendritic priming state (COBA Ca2+/NMDA integration, tau_rise ~ 0.90 * confirm_req_ms)
                sn_old = s_nmda[k]
                if c_min > 0.0 and v_tm9_hit_k > v_tm9_bar_th and v_tm9_mid_k > v_tm9_mid_th:
                    tau_nmda_rise = confirm_req_ms if confirm_req_ms > 8.0 else 8.0
                    q_nr = math.exp(-dt / tau_nmda_rise)
                    sn_new = q_nr * sn_old + (1.0 - q_nr) * 1.0
                    if sn_new > 1.0:
                        sn_new = 1.0
                else:
                    # Fast NMDA unbinding when inter-note gap detected (rejects tap & jack false positives)
                    q_nd = math.exp(-dt / 3.0)
                    sn_new = q_nd * sn_old
                    if sn_new < 1e-12:
                        sn_new = 0.0
                s_nmda[k] = sn_new

                # Sustained Tm9 hold once NMDA-gated LC10 is active; quenched by Tm1 OFF when mid or hit drops
                hold_active_prev = v_lc10[k] > v_th_lc10_nmda_mv
                mid_lost = (v_tm9_mid_del <= v_tm9_mid_th) or (v_tm9_hit_k <= v_tm9_hit_th)

                g_lc10_e = 0.0
                g_lc10_i = 0.0
                if hold_active_prev and not mid_lost:
                    # Sustained excitatory drive from Tm9_mid_del + recurrent NMDA self-excitation
                    s_mid_norm = (v_tm9_mid_del - v_tm9_mid_th) / denom_mid_mv
                    if s_mid_norm < 0.0:
                        s_mid_norm = 0.0
                    elif s_mid_norm > 1.2:
                        s_mid_norm = 1.2
                    g_lc10_e = g_lc10_nmda_rec_ns + g_lc10_sustain_ns * s_mid_norm
                elif (not hold_active_prev) and sn_new > 0.68 and v_tm9_hit_k > v_tm9_bar_th and v_tm9_mid_k > v_tm9_mid_th:
                    # Coincidence crosses NMDA unblock threshold -> crisp depolarization
                    g_lc10_e = g_lc10_coinc_ns * sn_new + g_lc10_nmda_rec_ns
                elif hold_active_prev and mid_lost:
                    # Reciprocal GABA_A inhibition from Tm1/Tm2 OFF cells quenches LC10!
                    g_lc10_i = g_tm1_to_lc10_gaba_ns * (1.0 + tm1_mid_del)

                if g_lc10_e == 0.0 and g_lc10_i == 0.0 and v_lc10[k] == e_lm:
                    vlc10_new = e_lm
                else:
                    vlc10_new = _exp_euler_coba(
                        v_lc10[k], cm_lc10, gl_m, e_lm,
                        gl_m + g_lc10_e + g_lc10_i,
                        gl_m * e_lm + g_lc10_e * e_exc + g_lc10_i * e_inh,
                        dt,
                    )
                    if abs(vlc10_new - e_lm) < 1e-12 and g_lc10_e == 0.0 and g_lc10_i == 0.0:
                        vlc10_new = e_lm
                v_lc10[k] = vlc10_new
                if not math.isfinite(vlc10_new):
                    has_nonfinite = True
                elif vlc10_new < g_vmin:
                    g_vmin = vlc10_new
                if vlc10_new > g_vmax:
                    g_vmax = vlc10_new
                if vlc10_new > lc10_max_mv:
                    lc10_max_mv = vlc10_new
                if vlc10_new > f_lc10_max:
                    f_lc10_max = vlc10_new

                # OFF-snap COBA cell driven by Tm1/Tm2_mid at LN release (quenches hold & snaps extensor)
                # Fires sharply when LC10 transitions from depolarized hold -> quenched by mid_lost
                vos_old = v_off_snap[k]
                if hold_active_prev and mid_lost:
                    g_snap_e = 6.0 * (1.0 + 0.8 * tm1_mid_del)
                    vos_new = _exp_euler_coba(
                        vos_old, 2.0, gl_m, e_lm,
                        gl_m + g_snap_e, gl_m * e_lm + g_snap_e * e_exc, dt,
                    )
                elif vlc10_new > v_th_lc10_out_mv:
                    vos_new = e_lm
                else:
                    if vos_old == e_lm:
                        vos_new = e_lm
                    else:
                        vos_new = e_lm + (vos_old - e_lm) * q_snap
                        if abs(vos_new - e_lm) < 1e-12:
                            vos_new = e_lm
                v_off_snap[k] = vos_new
                if not math.isfinite(vos_new):
                    has_nonfinite = True
                elif vos_new < g_vmin:
                    g_vmin = vos_new
                if vos_new > g_vmax:
                    g_vmax = vos_new

            ring_idx = (ring_idx + 1) & 127

        # Frame-end readout at 5 ms boundary from COBA membrane potentials
        v_vs_trace[f] = np.float32(v_speed)
        diag_peaks[f, 0] = np.float32(f_r_max)
        diag_peaks[f, 1] = np.float32(f_l1_min)
        diag_peaks[f, 2] = np.float32(f_mi1_max)
        diag_peaks[f, 3] = np.float32(f_lc10_max)
        diag_peaks[f, 4] = np.float32(f_tm1_max)

        for k in range(4):
            vlc4_k = v_lc4[k]
            act_lc4 = (vlc4_k - v_th_lc4_mv) / lc4_out_scale if vlc4_k > v_th_lc4_mv else 0.0
            dn4_eff[f, k] = np.float32(dn4_w * float(dn4[f, k]) - l1_w * act_lc4)

            vlc10_k = v_lc10[k]
            if vlc10_k > v_th_lc10_out_mv:
                act_lc10 = lc10_hold_base + (vlc10_k - v_th_lc10_out_mv) / lc10_out_scale
                if act_lc10 > 0.50:
                    act_lc10 = 0.50
                tonic4_signed[f, k] = np.float32(act_lc10)
            else:
                vos_k = v_off_snap[k]
                act_ln_off = off_pulse_amp * ((vos_k - e_lm) / 48.0) if vos_k > e_lm else 0.0
                if act_ln_off > off_pulse_amp:
                    act_ln_off = off_pulse_amp
                act_tap_off = tap_off_gain * tm1_raw_act[0, k]
                tonic4_signed[f, k] = np.float32(-(act_ln_off + act_tap_off))

    if has_nonfinite:
        g_vmin = math.nan
        g_vmax = math.nan
    scalar_stats[0] = g_vmin
    scalar_stats[1] = g_vmax
    scalar_stats[2] = r_hist_peak
    scalar_stats[3] = l1_min_mv
    scalar_stats[4] = mi1_max_mv
    scalar_stats[5] = lc10_max_mv
    scalar_stats[6] = tm1_max_mv
    scalar_stats[7] = r_max_mv
    return dn4_eff, tonic4_signed, v_vs_trace, diag_peaks, scalar_stats


# ---------------------------------------------------------------------------
# Public Drop-In API (`run_coba_optic_lobe_5ms`)
# ---------------------------------------------------------------------------

def run_coba_optic_lobe_5ms(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run the 100% COBA 1 ms Drosophila optic-lobe microcircuit on `(T, 4)` 5 ms streams.

    Returns `(dn4_eff, tonic4_signed, stats)` as a clean drop-in replacement for
    `osu_optic_lobe_v7.compute_optic_v7_streams`.
    """
    c = build_coba_optic_cfg(cfg)
    d4 = np.ascontiguousarray(dn4, dtype=np.float32)
    sh = np.ascontiguousarray(s_hit, dtype=np.float32)
    sp = np.ascontiguousarray(s_pre, dtype=np.float32)
    sm = np.ascontiguousarray(s_mid, dtype=np.float32)
    shi = np.ascontiguousarray(s_hi, dtype=np.float32)

    if d4.ndim != 2 or d4.shape[1] != 4:
        raise ValueError(f"Expected (T, 4) shape for dn4, got {d4.shape}")
    for name, arr in (("s_hit", sh), ("s_pre", sp), ("s_mid", sm), ("s_hi", shi)):
        if arr.shape != d4.shape:
            raise ValueError(f"Shape mismatch for {name}: {arr.shape} vs {d4.shape}")

    dn4_eff, tonic4_signed, v_vs_trace, diag_peaks, scalar_stats = _run_coba_optic_lobe_njit(
        d4,
        sh,
        sp,
        sm,
        shi,
        c["dn4_w"],
        c["l1_w"],
        c["g_photo_max_ns"],
        c["s_dark_floor"],
        c["v_half_hist_mv"],
        c["k_hist_mv"],
        c["g_his_max_ns"],
        c["g_his_l3_max_ns"],
        c["tau_l1_ad_ms"],
        c["tau_l2_ad_ms"],
        c["tau_l2_tap_ad_ms"],
        c["k_mi1_ns_mv"],
        c["k_tm1_ns_mv"],
        c["k_tm9_ns_mv"],
        c["v_th_mi1_mv"],
        c["mi1_out_scale"],
        c["v_th_tm1_mv"],
        c["tm1_out_scale"],
        c["vs_dy_px"],
        c["vs_v_init_px_ms"],
        c["vs_v_ref_px_ms"],
        c["vs_v_min_px_ms"],
        c["vs_v_max_px_ms"],
        c["vs_v_gain_mv"],
        c["v_th_t4_mi1_mv"],
        c["g_t4_max_ns"],
        c["v_th_t4_out_mv"],
        c["g_t4_to_vs_ns"],
        c["vs_comp_gain_px"],
        c["g_lc4_max_ns"],
        c["v_th_lc4_mv"],
        c["lc4_out_scale"],
        c["off_delay_px"],
        c["bar_thresh"],
        c["bar_confirm_px"],
        c["mid_off_thresh"],
        c["hit_off_thresh"],
        c["lc10_hold_base"],
        c["off_pulse_amp"],
        c["tau_off_snap_ms"],
        c["tap_off_gain"],
        c["g_lc10_coinc_ns"],
        c["g_lc10_sustain_ns"],
        c["g_lc10_nmda_rec_ns"],
        c["g_tm1_to_lc10_gaba_ns"],
        c["v_th_lc10_nmda_mv"],
        c["v_th_lc10_out_mv"],
        c["lc10_out_scale"],
        float(dt_ms),
    )

    stats: dict[str, Any] = {
        "n_coba_cells": N_COBA_OPTIC_CELLS,
        "v_min_mv": float(scalar_stats[0]),
        "v_max_mv": float(scalar_stats[1]),
        "v_vs_trace": v_vs_trace,
        "r_hist_peak": float(scalar_stats[2]),
        "l1_min_mv": float(scalar_stats[3]),
        "mi1_max_mv": float(scalar_stats[4]),
        "lc10_max_mv": float(scalar_stats[5]),
        "tm1_max_mv": float(scalar_stats[6]),
        "r_max_mv": float(scalar_stats[7]),
        "diag_peaks": diag_peaks,
    }
    return dn4_eff, tonic4_signed, stats


def compute_coba_optic_streams(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
) -> dict[str, Any]:
    """Dictionary-returning adapter matching `compute_optic_v7_streams` signature."""
    dn4_eff, tonic4_signed, stats = run_coba_optic_lobe_5ms(
        dn4, s_hit, s_pre, s_mid, s_hi, cfg, dt_ms=dt_ms
    )
    return {
        "dn4_eff": dn4_eff,
        "tonic4_signed": tonic4_signed,
        "v_vs": stats["v_vs_trace"],
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Biophysical Sanity Gates (`verify_coba_optic_lobe_gates`)
# ---------------------------------------------------------------------------

def verify_coba_optic_lobe_gates(
    cfg: dict[str, Any] | None = None,
    *,
    connectomes=None,
    fast_conn: dict | None = None,
    init_state=None,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    check_brain_gates: bool = True,
) -> dict[str, Any]:
    """Verify all COBA optic-lobe biophysical gates:
      1. BoxEye blank (0.5+0.15 hitline), uniform (0.0..1.0), and ramp-steady (0.2->0.9):
         exact 0.0 output (`max |dn4_eff| == 0.0`, `max |tonic4_signed| == 0.0`), cells at E_L.
      2. Strict physiological voltage bounds across all 185 COBA cells: -80.0 <= V <= +10.0 mV.
      3. Sign-inverting histamine physics: bright flash depolarizes R1-R6 (`V_R > -40 mV`),
         hyperpolarizes L1/L2/L3 (`V_L1 < -65 mV`), and depolarizes Mi1/Tm3 (`V_Mi1 > -40 mV`).
      4. Strict causality: perturbing frame `t+1` changes zero outputs at `<= t`.
      5. Optional full brain (run_v2_fast_cpu) 0/0/0 blank/steady/ramp & 04_cc_omega tonic gate.
    """
    c = build_coba_optic_cfg(cfg)

    # 1. BoxEye pixel projections on blank, uniform, and ramp-steady screens
    import torch
    from .osu_optic_lobe_v7 import (
        build_multistrip_boxeye_projections,
        get_boxeye,
        verify_multistrip_zero_gates,
    )

    eye, yx, dev = get_boxeye(device="cpu")
    projs = build_multistrip_boxeye_projections(yx)
    p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)
    ms_zero = verify_multistrip_zero_gates(boxeye=eye, projections=projs, tol=1e-6)

    def _project_screens(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad(), torch.device(dev):
            e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, :, 0]
            strips = torch.einsum("tr,rsk->tsk", e, p_stack).clamp(min=0.0).cpu().numpy()
        return (
            np.ascontiguousarray(strips[:, 0, :], dtype=np.float32),
            np.ascontiguousarray(strips[:, 1, :], dtype=np.float32),
            np.ascontiguousarray(strips[:, 2, :], dtype=np.float32),
            np.ascontiguousarray(strips[:, 3, :], dtype=np.float32),
        )

    def _nan_min(a: float, b: float) -> float:
        return math.nan if (not np.isfinite(a) or not np.isfinite(b)) else (a if a < b else b)

    def _nan_max(a: float, b: float) -> float:
        return math.nan if (not np.isfinite(a) or not np.isfinite(b)) else (a if a > b else b)

    n_gate = 200
    blank_arr = np.full((n_gate, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    blank_arr[:, 270:274, :] = 0.15
    ramp_vals = np.linspace(0.2, 0.9, 40, dtype=np.float32)
    ramp_arr = np.empty((n_gate, FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    for t in range(n_gate):
        val = float(ramp_vals[t]) if t < 40 else 0.9
        ramp_arr[t].fill(val)

    screen_tests: dict[str, np.ndarray] = {
        "blank_hitline": blank_arr,
        "uniform_0.0": np.zeros((n_gate, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        "uniform_0.5": np.full((n_gate, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32),
        "uniform_1.0": np.ones((n_gate, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        "ramp_steady_0.2_0.9": ramp_arr,
    }
    z4 = np.zeros((n_gate, 4), dtype=np.float32)
    zero_screen_report: dict[str, Any] = {}
    zero_screens_passed = bool(ms_zero.get("passed", False))

    g_vmin = 0.0
    g_vmax = -80.0
    for name, arr in screen_tests.items():
        sh, sp, sm, shi = _project_screens(arr)
        d_eff, t_sig, st = run_coba_optic_lobe_5ms(z4, sh, sp, sm, shi, c)
        max_d = float(np.max(np.abs(d_eff)))
        max_t = float(np.max(np.abs(t_sig)))
        at_rest = (
            abs(st["r_max_mv"] - E_L_PHOTORECEPTOR_MV) < 1e-6
            and abs(st["l1_min_mv"] - E_L_LAMINA_MV) < 1e-6
            and abs(st["mi1_max_mv"] - E_L_MEDULLA_MV) < 1e-6
            and abs(st["lc10_max_mv"] - E_L_MEDULLA_MV) < 1e-6
            and abs(st["tm1_max_mv"] - E_L_MEDULLA_MV) < 1e-6
        )
        ok_i = (max_d == 0.0) and (max_t == 0.0) and at_rest
        if not ok_i:
            zero_screens_passed = False
        g_vmin = _nan_min(g_vmin, st["v_min_mv"])
        g_vmax = _nan_max(g_vmax, st["v_max_mv"])
        zero_screen_report[name] = {
            "max_abs_dn4_eff": max_d,
            "max_abs_tonic4_signed": max_t,
            "at_rest_el": at_rest,
            "passed": ok_i,
        }

    # 2. Sign-inverting histamine physics on a bright flash (s = 0.60)
    n_flash = 60
    sh_fl = np.zeros((n_flash, 4), dtype=np.float32)
    sh_fl[10:30, :] = 0.60
    z_fl = np.zeros((n_flash, 4), dtype=np.float32)
    d_fl, t_fl, st_fl = run_coba_optic_lobe_5ms(z_fl, sh_fl, z_fl, z_fl, z_fl, c)
    g_vmin = _nan_min(g_vmin, st_fl["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_fl["v_max_mv"])

    histamine_ok = bool(
        st_fl["r_max_mv"] > -40.0
        and st_fl["l1_min_mv"] < -65.0
        and st_fl["mi1_max_mv"] > -40.0
        and st_fl["r_hist_peak"] > 0.5
        and st_fl["tm1_max_mv"] > -40.0
    )

    # 3. Direct steady strip adaptation gate (L1/L2 adapt back to exact 0 tonic Mi1/Tm1 output)
    n_adap = 200
    s_const = np.full((n_adap, 4), 0.50, dtype=np.float32)
    z_adap = np.zeros((n_adap, 4), dtype=np.float32)
    d_ad, _t_ad, st_ad = run_coba_optic_lobe_5ms(z_adap, s_const, s_const, s_const, s_const, c)
    steady_tail_mi1_max = float(np.max(np.abs(d_ad[100:])))  # t >= 500 ms
    steady_adapt_ok = bool(steady_tail_mi1_max < 1e-6)
    g_vmin = _nan_min(g_vmin, st_ad["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_ad["v_max_mv"])

    # 4. Strict causality test: perturbing frame t+1 changes zero outputs at <= t
    rng = np.random.default_rng(9901)
    T_c = 80
    d_r = rng.standard_normal((T_c, 4)).astype(np.float32)
    sh_r = rng.random((T_c, 4)).astype(np.float32) * 0.6
    sp_r = rng.random((T_c, 4)).astype(np.float32) * 0.6
    sm_r = rng.random((T_c, 4)).astype(np.float32) * 0.6
    shi_r = rng.random((T_c, 4)).astype(np.float32) * 0.6

    d_full, t_full, st_full = run_coba_optic_lobe_5ms(d_r, sh_r, sp_r, sm_r, shi_r, c)
    d_half, t_half, st_half = run_coba_optic_lobe_5ms(
        d_r[:40], sh_r[:40], sp_r[:40], sm_r[:40], shi_r[:40], c
    )
    causality_ok = bool(
        np.array_equal(d_full[:40], d_half)
        and np.array_equal(t_full[:40], t_half)
        and np.array_equal(st_full["v_vs_trace"][:40], st_half["v_vs_trace"])
    )
    g_vmin = _nan_min(g_vmin, st_full["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_full["v_max_mv"])

    bounds_ok = bool(
        np.isfinite(g_vmin)
        and np.isfinite(g_vmax)
        and V_MIN_PHYS_MV <= g_vmin <= g_vmax <= V_MAX_PHYS_MV
    )

    brain_gate_report: dict[str, Any] | None = None
    brain_gates_ok = True
    if check_brain_gates and cfg is not None and "g_mbon_base_ns" in cfg:
        if connectomes is None:
            connectomes = load_v2_connectomes()
        if fast_conn is None:
            fast_conn = prepare_fast_connectomes(connectomes)

        n5 = 1000
        t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
        kl_b = np.zeros((n5, 147), dtype=np.float32)
        kr_b = np.zeros((n5, 148), dtype=np.float32)
        z5 = np.zeros((n5, 4), dtype=np.float32)
        d_b5, t_b5, _ = run_coba_optic_lobe_5ms(z5, z5, z5, z5, z5, c)
        r_blank = run_v2_fast_cpu(
            kl_b, kr_b, d_b5, t_empty,
            seed=9301, rng_seed=9301, training=False, init_state=init_state,
            cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
            visual_off=False, audio_off=True, tonic4=t_b5, kc_substeps_per_ms=1,
        )
        blank_presses = int(sum(len(x) for x in r_blank["downs"]))

        kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
        kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
        d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
        s_st = np.full((n5, 4), 0.35, dtype=np.float32)
        d_s5, t_s5, _ = run_coba_optic_lobe_5ms(d4_s, s_st, s_st, s_st, s_st, c)
        r_steady = run_v2_fast_cpu(
            kl_s, kr_s, d_s5, t_empty,
            seed=9302, rng_seed=9302, training=False, init_state=init_state,
            cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
            visual_off=False, audio_off=True, tonic4=t_s5, kc_substeps_per_ms=1,
        )
        steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_steady["downs"]))

        s_ramp = np.full((n5, 4), 0.35, dtype=np.float32)
        s_ramp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
        d_r5, t_r5, _ = run_coba_optic_lobe_5ms(d4_s, s_ramp, s_ramp, s_ramp, s_ramp, c)
        r_ramp = run_v2_fast_cpu(
            kl_s, kr_s, d_r5, t_empty,
            seed=9303, rng_seed=9303, training=False, init_state=init_state,
            cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
            visual_off=False, audio_off=True, tonic4=t_r5, kc_substeps_per_ms=1,
        )
        ramp_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_ramp["downs"]))

        ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
        enc_om = load_cached_speed_stream(ch_om, "04_cc_omega", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
        v7_om = load_cached_optic_v7_stream(ch_om, "04_cc_omega", 28.0, cache_dir=optic_v7_dir, verify_sha=False)
        d_om, t_om, st_om = run_coba_optic_lobe_5ms(
            enc_om["dn4"], v7_om["s_hit"], v7_om["s_pre"], v7_om["s_mid"], v7_om["s_hi"], c
        )
        g_vmin = _nan_min(g_vmin, st_om["v_min_mv"])
        g_vmax = _nan_max(g_vmax, st_om["v_max_mv"])
        bounds_ok = bool(
            np.isfinite(g_vmin)
            and np.isfinite(g_vmax)
            and V_MIN_PHYS_MV <= g_vmin <= g_vmax <= V_MAX_PHYS_MV
        )

        aud_om = synthesize_chart_audio_1ms(
            ch_om, int(enc_om["frames"]) * 5, lead_in_ms=int(enc_om["lead_in_ms"]), seed=8104
        ).astype(np.float32)

        cfg_no_ton = dict(cfg, g_lc10_dn_ns=0.0, g_lc10_vnc_sustain=0.0, g_l2_off_ext_ns=0.0)
        r_no_ton = run_v2_fast_cpu(
            enc_om["kc_l"], enc_om["kc_r"], d_om, enc_om["targets_per_key"],
            seed=8104, rng_seed=8104, training=False, init_state=init_state,
            cfg=cfg_no_ton, connectomes=connectomes, fast_conn=fast_conn,
            aud_band=aud_om, tonic4=t_om, ln_intervals_per_key=enc_om["ln_intervals_per_key"],
            kc_substeps_per_ms=1,
        )
        sc_no_ton = score_osu_4k(ch_om, r_no_ton["downs"], r_no_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))

        r_ton = run_v2_fast_cpu(
            enc_om["kc_l"], enc_om["kc_r"], d_om, enc_om["targets_per_key"],
            seed=8104, rng_seed=8104, training=False, init_state=init_state,
            cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
            aud_band=aud_om, tonic4=t_om, ln_intervals_per_key=enc_om["ln_intervals_per_key"],
            kc_substeps_per_ms=1,
        )
        sc_ton = score_osu_4k(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))
        cm_ton = compute_combo_and_ln_metrics(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))

        cov_off = float(sc_no_ton["ln_hold_coverage"] or 0.0)
        cov_on = float(sc_ton["ln_hold_coverage"] or 0.0)
        brain_gates_ok = bool(
            blank_presses == 0
            and steady_ge05s_presses == 0
            and ramp_ge05s_presses == 0
            and cov_on > cov_off + 0.05
        )
        brain_gate_report = {
            "passed": brain_gates_ok,
            "blank_presses": blank_presses,
            "steady_ge05s_presses": steady_ge05s_presses,
            "ramp_ge05s_presses": ramp_ge05s_presses,
            "omega_no_tonic_ln_cov": round(cov_off, 4),
            "omega_with_tonic_ln_cov": round(cov_on, 4),
            "omega_acc": round(float(sc_ton["combined_lazer_acc"]), 6),
            "omega_ln_tail_median_ms": cm_ton["ln_tail_median_ms"],
        }

    all_passed = bool(
        zero_screens_passed
        and bounds_ok
        and histamine_ok
        and steady_adapt_ok
        and causality_ok
        and brain_gates_ok
    )

    return {
        "passed": all_passed,
        "n_coba_cells": N_COBA_OPTIC_CELLS,
        "zero_screens_passed": zero_screens_passed,
        "zero_screens": zero_screen_report,
        "voltage_bounds_passed": bounds_ok,
        "v_min_mv": round(g_vmin, 3) if np.isfinite(g_vmin) else float(g_vmin),
        "v_max_mv": round(g_vmax, 3) if np.isfinite(g_vmax) else float(g_vmax),
        "histamine_sign_inversion_passed": histamine_ok,
        "flash_physics": {
            "r_max_mv": round(st_fl["r_max_mv"], 3),
            "r_hist_peak": round(st_fl["r_hist_peak"], 4),
            "l1_min_mv": round(st_fl["l1_min_mv"], 3),
            "mi1_max_mv": round(st_fl["mi1_max_mv"], 3),
            "tm1_max_mv": round(st_fl["tm1_max_mv"], 3),
        },
        "steady_adaptation_passed": steady_adapt_ok,
        "steady_tail_max_abs_dn4_eff": steady_tail_mi1_max,
        "causality_passed": causality_ok,
        "brain_gates": brain_gate_report,
    }


__all__ = [
    "COBA_OPTIC_DEFAULT_CFG",
    "E_L_MEDULLA_MV",
    "G_L_VS_NS",
    "N_COBA_OFF_SNAP_CELLS",
    "N_COBA_OPTIC_CELLS",
    "N_COBA_OPTIC_TOTAL_COMPARTMENTS",
    "N_T4_DELAYS",
    "T4_DELAYS_MS",
    "V_MAX_PHYS_MV",
    "V_MIN_PHYS_MV",
    "build_coba_optic_cfg",
    "compute_coba_optic_streams",
    "run_coba_optic_lobe_5ms",
    "verify_coba_optic_lobe_gates",
]
