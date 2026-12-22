"""Stage 2 Full Biophysical Cellular `COBA` *Drosophila* Optic Lobe v2 (`synapses/coba_optic_v2.py`).

Builds directly on the `201`-cell COBA optic lobe (`coba_optic_lobe.py`) without modifying it,
upgrading the strictly causal `1 ms` exponential-Euler conductance-based microcircuit with four
major *Drosophila* visual-system biophysical mechanisms (`281` named core optic cells + `4`
`v_off_snap` OFF-snap relay interneurons = `285` simulated `COBA` compartments):

  1. **Nonzero Tonic Dark Histamine (`r_hist_dark > 0`; Hardie 2001; Juusola & Hardie 2001):**
     `R1–R6` photoreceptors (`16` cells = `4 strips × 4 lanes`, `V_rest = -60.0 mV`, `C_m = 4 pF`,
     `g_L = 1.0 nS`) continuously release tonic baseline histamine `r_hist_dark > 0` in darkness,
     driving tonic histaminergic **`Ort` (`HisCl2`, `E_Cl = -75 mV`)** chloride conductance onto
     lamina monopolar cells `L1`, `L2`, `L3` (`48` cells) and holding them at real hyperpolarized
     dark resting potentials (`V_L_dark < E_L_lamina`). Light depolarizes `R1–R6` -> increases
     `r_hist` -> further hyperpolarizes `L1/L2/L3`; light OFF drops `r_hist` -> rebound
     depolarization via balanced `I_h` / `C2-C3` centrifugal adaptation (`E_h = -25 mV`) that
     cancels steady illumination identically at `V_L_dark`.

  2. **True `L1` Glutamatergic `GluClα` Disinhibition onto `Mi1/Tm3` & `Mi4`
     (*Molina-Obando et al. 2019 eLife*):**
     Instead of an excitatory proxy, `L1` tonically inhibits `Mi1/Tm3` (`16` cells) and `Mi4`
     (`16` cells) via glutamatergic `GluClα` chloride conductance (`E_Cl = -75 mV`) opposing a
     tonic intrinsic/background depolarizing leak (`g_bg`, `E_exc = 0 mV`). Bright light
     hyperpolarizes `L1` -> withdraws `g_glucl` Cl- inhibition -> genuine disinhibitory ON
     depolarization (`g_glucl` strictly decreases while `V_Mi1` strictly depolarizes). `Mi4`
     combines transient `L1` `GluClα` and sustained `Mi9` `GluClα` disinhibition so sustained LN
     bars depolarize `Mi4` smoothly while blank/uniform/slow-ramp screens still produce exact
     zero downstream triggers.

  3. **True 3-Arm Hybrid `T4` ON EMD + `T5` OFF Motion Detector
     (*Haag et al. 2016/2017; Gruntman et al. 2018; Borst 2018*):**
     - **`Mi9` (`16` cells):** Sustained OFF medulla neuron driven sign-preservingly by `L3`
       (tonic dark depolarization `V_Mi9_dark = -50.0 mV`, hyperpolarizes on bright light)
       providing trailing preferred-side **`GluClα` disinhibition** to `T4` (`E_Cl = -75 mV`).
     - **`T4` (`64` subunits = `4 lanes × 16 velocity delays`):** 3-arm hybrid ON EMD:
       trailing preferred-side `Mi9` (`s_hi`, delayed `d_m`) `GluClα` disinhibition +
       central `Mi1/Tm3` (`s_mid`) fast ON cholinergic excitation (with velocity-matched axonal
       coincidence) + leading null-side `Mi4/CT1` (`s_pre`) delayed ON GABA suppression
       (`E_inh = -75 mV`).
     - **`T5` (`64` subunits = `4 lanes × 16 velocity delays`):** True OFF motion detector:
       trailing preferred-side `Tm9` (`s_hi`, delayed `d_m`) sustained OFF excitation +
       central `Tm1/Tm2` (`s_mid`) fast OFF excitation + leading null-side `Tm4/CT1` (`s_pre`)
       delayed OFF GABA inhibition (`E_inh = -75 mV`).
     - Both `T4` (ON) and `T5` (OFF) drive wide-field **`VS`** (`1` cell, true physiological
       `C_m = 20.0 pF, g_L = 1.0 nS => tau_VS = 20.0 ms`; Joesch et al. 2008; Schnell et al. 2010)
       in push-pull, feeding a causal activity-gated dual-timescale central optic-flow tracker
       (fast + slow conductance-weighted tracking during active `T4/T5` motion events, zero leak
       hold during silent/dark pauses).

  4. **Active Photomechanical Rhabdomere Microsaccades
     (*Juusola et al. 2017 eLife*; *Kemppainen et al. 2022 PNAS*):**
     Inside `_run_coba_optic_v2_njit`, causal `PIP2`-hydrolysis-triggered contraction state per
     ommatidial strip (`tau_rise = 6.0 ms`, `tau_relax = 25.0 ms`, `0.0..1.8 um`) models
     dynamic acceptance-narrowing contrast and inter-strip edge-gradient sharpening on the 1D
     pre-extracted strip traces (`enable_microsaccades: bool = True` toggle for ablation).
     For true 2D spatial sub-pixel ommatidial shifts on raw 2D frames `(T, H, W)`, use the
     optional `sample_microsaccadic_boxeye(...)` helper.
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

E_L_LAMINA_MV: float = -50.0  # Uninhibited LMC leak; tonic dark Ort Cl- holds V_L_dark ~ -55.8 mV
E_CL_HIS_MV: float = -75.0
E_H_REBOUND_MV: float = -25.0
C_M_LAMINA_PF: float = 3.0
G_L_LAMINA_NS: float = 1.0

E_L_MEDULLA_MV: float = -60.0
E_L_DISINH_BG_MV: float = -50.0   # Passive leak for GluCl-disinhibited Mi1 & Mi4
E_L_OFF_LEAK_MV: float = -69.0    # Leak for sign-preserving cholinergic L3 -> Mi9 / Tm9
E_REST_TM9_MV: float = -50.0      # Exact dark steady state: (-69.0) / (1.0 + 0.38) = -50.0 mV
E_REST_MI9_MV: float = -50.0      # Exact dark steady state: (-69.0) / (1.0 + 0.38) = -50.0 mV
E_L_T4_UNINH_MV: float = -48.0    # Uninhibited T4 leak (below T4 threshold; tonic Mi9 holds ~ -68.6 mV)
E_EXC_MV: float = 0.0
E_INH_GABA_MV: float = -75.0
E_CL_GLUCL_MV: float = -75.0
C_M_MEDULLA_PF: float = 3.0
G_L_MEDULLA_NS: float = 1.0

E_L_VS_MV: float = -50.0
# True physiological Drosophila VS passive membrane: tau_VS = 20.0 pF / 1.0 nS = 20.0 ms
# (Joesch et al. 2008 Curr Biol; Schnell et al. 2010 J Neurosci).
C_M_VS_PF: float = 20.0
G_L_VS_NS: float = 1.0
TAU_VS_PASSIVE_MS: float = C_M_VS_PF / G_L_VS_NS  # 20.0 ms
TAU_SPEED_ADAPT_MS: float = 7500.0

V_MIN_PHYS_MV: float = -80.0
V_MAX_PHYS_MV: float = 10.0

N_T4_DELAYS: int = 16
N_T5_DELAYS: int = 16
T4_DELAYS_MS: tuple[int, ...] = (93, 81, 72, 65, 59, 54, 50, 46, 43, 40, 38, 36, 34, 32, 31, 29)

# Explicit Stage 2 COBA cell accounting:
# 16 R1-R6 + 48 L1/L2/L3 + 16 Mi1/Tm3 + 16 Tm1/Tm2 + 16 Mi4 + 16 Tm9 + 16 Mi9
# + 64 T4 + 64 T5 + 1 VS + 4 LC4 + 4 LC10 = 281 core optic cells
N_COBA_OPTIC_V2_CELLS: int = (
    16 + 48 + 16 + 16 + 16 + 16 + 16 + 64 + 64 + 1 + 4 + 4
)  # 281 named core optic cells
N_COBA_OFF_SNAP_CELLS: int = 4  # 4 v_off_snap COBA relay interneurons
N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS: int = N_COBA_OPTIC_V2_CELLS + N_COBA_OFF_SNAP_CELLS  # 285 total

COBA_OPTIC_V2_DEFAULT_CFG: dict[str, float] = {
    # Output coupling (compatible with Phase 8 PINNACLE_V8_CFG / PURE_BIO_L5_CFG)
    "dn4_w": 0.01,
    "l1_w": 0.105,
    # Photoreceptor R1-R6 (16 cells) + Nonzero tonic dark histamine (r_hist_dark ~ 0.0601 > 0)
    "g_photo_max_ns": 2.5,
    "s_dark_floor": 1e-5,
    "v_half_hist_mv": -38.0,
    "k_hist_mv": 8.0,
    # Active Photomechanical Rhabdomere Microsaccades (Juusola 2017; Kemppainen 2022)
    "enable_microsaccades": 1.0,      # 1.0 = enabled, 0.0 = disabled (ablation toggle)
    "tau_micro_rise_ms": 6.0,         # fast PIP2 contraction rise (~6 ms)
    "tau_micro_relax_ms": 25.0,       # elastic relaxation (~25 ms)
    "tau_pip2_adapt_ms": 35.0,        # PIP2 depletion adaptation baseline
    "micro_max_um": 1.8,              # max lateral/axial rhabdomere shift (0..1.8 um)
    "micro_half_drive": 0.28,         # half-saturation of PIP2 contraction drive
    "micro_contrast_gain": 0.18,      # transient acceptance-narrowing contrast gain
    "micro_edge_gain": 0.22,          # transient spatial edge-gradient sharpening
    # Lamina L1, L2, L3 (48 cells) under tonic dark Ort (HisCl2, E_Cl = -75 mV) Cl- conductance
    "g_his_max_ns": 5.0,
    "g_his_l3_max_ns": 5.5,
    "tau_l1_ad_ms": 13.0,
    "tau_l1_fall_ms": 4.0,            # fast dimming recovery for short post-LN gaps
    "l1_gap_gain": 0.65,              # post-dip contrast-increment recovery gain on s_hit
    "tau_l2_ad_ms": 22.0,
    "tau_l2_tap_ad_ms": 12.0,
    # Medulla: True L1 GluCl-alpha disinhibition onto Mi1/Tm3 (16) & Mi4 (16),
    # plus Tm1/Tm2 (16), Tm9 (16), and Mi9 (16) = 80 medulla cells
    "g_bg_mi1_ns": 3.0,               # tonic intrinsic depolarizing conductance on Mi1/Tm3
    "c_m_mi1_pf": 5.0,                # fast crisp Mi1 membrane under high tonic GluCl conductance
    "v_l1_glu_zero_mv": -67.5,        # V_L1 where L1 GluCl release approaches 0
    "g_bg_mi4_ns": 2.2,               # tonic intrinsic depolarizing conductance on Mi4
    "c_m_mi4_pf": 4.0,
    "w_l1_mi4_glucl": 0.25,           # transient L1 -> Mi4 GluCl-alpha fraction
    "w_mi9_mi4_glucl": 0.75,          # sustained Mi9 -> Mi4 GluCl-alpha fraction
    "v_mi9_glu_zero_mv": -64.5,       # V_Mi9 where Mi9 GluCl release approaches 0
    "k_tm1_ns_mv": 0.20,
    "g_l3_to_mi9_ns": 0.38,           # sign-preserving cholinergic L3 -> Mi9 (V_rest = -50.0 mV)
    "g_l3_to_tm9_ns": 0.38,           # sign-preserving cholinergic L3 -> Tm9 (V_rest = -50.0 mV)
    "k_l2_to_tm9_ns_mv": 0.08,        # cholinergic L2 -> Tm9 OFF-rebound on dark OFF edges
    "v_th_mi1_mv": -58.5,
    "mi1_out_scale": 182.0,
    "v_th_tm1_mv": -55.0,
    "tm1_out_scale": 42.0,
    # True 3-Arm Hybrid T4 ON (64 subunits) + T5 OFF (64 subunits) -> VS (1 cell, tau_m = 20 ms)
    # -> Activity-Gated Dual-Timescale Speed Tracker (fast + slow active, zero-leak pause hold)
    "vs_dy_px": 26.0,
    "vs_v_init_px_ms": 0.58,
    "vs_v_ref_px_ms": 0.6939,
    "vs_v_min_px_ms": 0.25,
    "vs_v_max_px_ms": 1.15,
    "vs_v_gain_mv": 40.0,
    "v_th_t4_mi1_mv": -59.0,
    "t4_mi1_scale": 8.5,
    "t4_mi1_lag_ms": -6.0,            # trailing-arm centroid phase alignment (clamped to [1, 126] ms)
    "tau_t4_ct1_ms": 8.5,
    "t4_ct1_shunt": 0.72,
    "g_mi9_to_t4_glucl_ns": 7.5,      # trailing preferred-side Mi9 tonic GluCl-alpha onto T4
    "ablate_mi9_t4": 0.0,             # 1.0 freezes Mi9 at dark tonic inhibition (ablation test)
    "g_t4_mi1_base_ns": 0.10,         # central direct Mi1/Tm3 fast ON ACh onto T4
    "g_t4_coinc_ns": 18.0,            # geometric-mean dendritic ACh coincidence on T4
    "g_mi4_to_t4_gaba_ns": 12.0,      # leading null-side Mi4/CT1 delayed ON GABA onto T4
    "v_th_t4_out_mv": -47.0,
    "g_t4_to_vs_ns": 72.0,            # T4 ON push-pull conductance onto 20 pF / 1.0 nS VS
    # T5 OFF EMD (64 subunits)
    "v_th_tm9_t5_mv": -47.0,          # trailing Tm9 OFF rebound threshold (above -50 mV rest)
    "t5_tm9_lag_ms": 2.0,             # causal Tm9_hi trailing-arm lag compensation (ms)
    "t5_ct1_shunt": 0.95,             # crisp T5 CT1 onset shunting
    "v_th_t5_tm1_mv": -45.0,          # central Tm1/Tm2 fast OFF threshold
    "g_t5_tm1_base_ns": 0.15,         # central direct Tm1/Tm2 OFF excitation onto T5
    "g_t5_coinc_ns": 8.0,             # trailing Tm9 x central Tm1/Tm2 OFF coincidence on T5
    "g_ct1_to_t5_gaba_ns": 14.0,      # leading null-side Tm4/CT1 delayed OFF GABA onto T5
    "tau_tm4_ct1_ms": 14.0,           # leading Tm4/CT1 OFF inhibition time constant
    "v_th_t5_out_mv": -40.0,
    "g_t5_to_vs_ns": 16.0,            # T5 OFF push-pull conductance onto 20 pF / 1.0 nS VS
    "tau_speed_adapt_ms": TAU_SPEED_ADAPT_MS,
    "c_speed_adapt_pf": 2200.0,       # fast active speed-tracking capacitance (~250 ms eff tau)
    "c_speed_slow_pf": 8000.0,        # slow active speed stabilizer capacitance
    "w_speed_fast": 0.70,             # dual-timescale fast/slow blend weight
    # LC4/LPLC2 speed-compensated ON projection (4 cells)
    "vs_comp_gain_px": 18.0,
    "g_lc4_max_ns": 4.5,
    "v_th_lc4_mv": -58.5,
    "lc4_out_scale": 190.0,
    # LC10 spatial bar-length coincidence + Tm1/Tm2 OFF-snap (4 + 4 compartments)
    "off_delay_px": 12.0,
    "bar_thresh": 0.28,
    "bar_confirm_px": 14.0,
    "mi4_body_ceil_s": 0.485,         # upper s_mid plateau rejecting 1.0 overlapping tap heads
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

# Cache lightweight per-cfg biophysical probe telemetry (PD/ND ratios + blank zero check)
_PROBE_CACHE: dict[tuple[float, ...], dict[str, Any]] = {}


def build_coba_optic_v2_cfg(
    overrides: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Return a copy of `COBA_OPTIC_V2_DEFAULT_CFG` updated with optional overrides."""
    cfg = dict(COBA_OPTIC_V2_DEFAULT_CFG)
    if overrides:
        for k, v in overrides.items():
            if k in cfg and v is not None:
                cfg[k] = float(v)
    for k, v in kwargs.items():
        if k in cfg and v is not None:
            cfg[k] = float(v)
    return cfg


def compute_dark_equilibria(cfg: dict[str, float] | None = None) -> dict[str, float]:
    """Analytically compute exact dark resting states under nonzero tonic dark histamine."""
    c = build_coba_optic_v2_cfg(cfg)
    r_hist_dark = 1.0 / (
        1.0 + math.exp(-(E_L_PHOTORECEPTOR_MV - c["v_half_hist_mv"]) / c["k_hist_mv"])
    )
    g_his_dark = c["g_his_max_ns"] * r_hist_dark
    g_his_l3_dark = c["g_his_l3_max_ns"] * r_hist_dark
    v_l_dark = (G_L_LAMINA_NS * E_L_LAMINA_MV + g_his_dark * E_CL_HIS_MV) / (
        G_L_LAMINA_NS + g_his_dark
    )
    v_l3_dark = (G_L_LAMINA_NS * E_L_LAMINA_MV + g_his_l3_dark * E_CL_HIS_MV) / (
        G_L_LAMINA_NS + g_his_l3_dark
    )
    v_mi9_dark = (G_L_MEDULLA_NS * E_L_OFF_LEAK_MV + c["g_l3_to_mi9_ns"] * E_EXC_MV) / (
        G_L_MEDULLA_NS + c["g_l3_to_mi9_ns"]
    )
    v_tm9_dark = (G_L_MEDULLA_NS * E_L_OFF_LEAK_MV + c["g_l3_to_tm9_ns"] * E_EXC_MV) / (
        G_L_MEDULLA_NS + c["g_l3_to_tm9_ns"]
    )
    g_glucl_mi1_dark = (
        G_L_MEDULLA_NS * (E_L_DISINH_BG_MV - E_L_MEDULLA_MV)
        + c["g_bg_mi1_ns"] * (E_EXC_MV - E_L_MEDULLA_MV)
    ) / (E_L_MEDULLA_MV - E_CL_GLUCL_MV)
    g_glucl_mi4_dark = (
        G_L_MEDULLA_NS * (E_L_DISINH_BG_MV - E_L_MEDULLA_MV)
        + c["g_bg_mi4_ns"] * (E_EXC_MV - E_L_MEDULLA_MV)
    ) / (E_L_MEDULLA_MV - E_CL_GLUCL_MV)
    v_t4_dark = (
        G_L_MEDULLA_NS * E_L_T4_UNINH_MV + c["g_mi9_to_t4_glucl_ns"] * E_CL_GLUCL_MV
    ) / (G_L_MEDULLA_NS + c["g_mi9_to_t4_glucl_ns"])
    return {
        "r_hist_dark": r_hist_dark,
        "g_his_dark_ns": g_his_dark,
        "g_his_l3_dark_ns": g_his_l3_dark,
        "v_l_dark_mv": v_l_dark,
        "v_l3_dark_mv": v_l3_dark,
        "v_mi9_dark_mv": v_mi9_dark,
        "v_tm9_dark_mv": v_tm9_dark,
        "g_glucl_mi1_dark_ns": g_glucl_mi1_dark,
        "g_glucl_mi4_dark_ns": g_glucl_mi4_dark,
        "v_t4_dark_mv": v_t4_dark,
    }


# ---------------------------------------------------------------------------
# Numba Causal 1 ms Exponential-Euler Stage 2 COBA Optic-Lobe Microcircuit
# ---------------------------------------------------------------------------

@njit(cache=True)
def _exp_euler_coba(
    v: float, c_m: float, g_tot: float, g_e_sum: float, dt: float
) -> float:
    """Exact 1 ms exponential-Euler step for a conductance-based membrane."""
    v_inf = g_e_sum / g_tot
    decay = math.exp(-dt * g_tot / c_m)
    return v_inf + (v - v_inf) * decay


@njit(cache=True)
def _steady_mi4_v_for_s(
    s_val: float,
    g_photo_max_ns: float,
    v_half_hist_mv: float,
    k_hist_mv: float,
    g_his_l3_max_ns: float,
    v_l3_dark: float,
    g_l3_to_mi9_ns: float,
    v_mi9_dark: float,
    v_mi9_glu_zero_mv: float,
    g_bg_mi4_ns: float,
    g_glucl_mi4_dark: float,
    w_l1_mi4_glucl: float,
    w_mi9_mi4_glucl: float,
) -> float:
    """Exact steady-state V_Mi4(s) through R1-R6 -> L3 -> Mi9 -> Mi4 GluCl-alpha disinhibition."""
    gp = g_photo_max_ns * s_val
    vr = (G_L_PHOTORECEPTOR_NS * E_L_PHOTORECEPTOR_MV + gp * E_DEP_TRP_MV) / (
        G_L_PHOTORECEPTOR_NS + gp
    )
    rh = 1.0 / (1.0 + math.exp(-(vr - v_half_hist_mv) / k_hist_mv))
    gh3 = g_his_l3_max_ns * rh
    vl3 = (G_L_LAMINA_NS * E_L_LAMINA_MV + gh3 * E_CL_HIS_MV) / (G_L_LAMINA_NS + gh3)
    inv_l3_span = 1.0 / (v_l3_dark - E_CL_HIS_MV)
    r_ach = (vl3 - E_CL_HIS_MV) * inv_l3_span
    if r_ach < 0.0:
        r_ach = 0.0
    elif r_ach > 1.0:
        r_ach = 1.0
    g_mi9_ach = g_l3_to_mi9_ns * r_ach
    v_mi9 = (G_L_MEDULLA_NS * E_L_OFF_LEAK_MV + g_mi9_ach * E_EXC_MV) / (
        G_L_MEDULLA_NS + g_mi9_ach
    )
    span_mi9 = v_mi9_dark - v_mi9_glu_zero_mv
    if span_mi9 < 1.0:
        span_mi9 = 1.0
    r_glu_mi9 = (v_mi9 - v_mi9_glu_zero_mv) / span_mi9
    if r_glu_mi9 < 0.0:
        r_glu_mi9 = 0.0
    elif r_glu_mi9 > 1.5:
        r_glu_mi9 = 1.5
    # In steady state, L1 adapts back to V_L_dark => r_glu_l1 = 1.0
    g_glucl = g_glucl_mi4_dark * (w_l1_mi4_glucl * 1.0 + w_mi9_mi4_glucl * r_glu_mi9)
    return (
        G_L_MEDULLA_NS * E_L_DISINH_BG_MV
        + g_bg_mi4_ns * E_EXC_MV
        + g_glucl * E_CL_GLUCL_MV
    ) / (G_L_MEDULLA_NS + g_bg_mi4_ns + g_glucl)


@njit(cache=True)
def _run_coba_optic_v2_njit(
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
    enable_microsaccades: float,
    tau_micro_rise_ms: float,
    tau_micro_relax_ms: float,
    tau_pip2_adapt_ms: float,
    micro_max_um: float,
    micro_half_drive: float,
    micro_contrast_gain: float,
    micro_edge_gain: float,
    g_his_max_ns: float,
    g_his_l3_max_ns: float,
    tau_l1_ad_ms: float,
    tau_l1_fall_ms: float,
    l1_gap_gain: float,
    tau_l2_ad_ms: float,
    tau_l2_tap_ad_ms: float,
    g_bg_mi1_ns: float,
    c_m_mi1_pf: float,
    v_l1_glu_zero_mv: float,
    g_bg_mi4_ns: float,
    c_m_mi4_pf: float,
    w_l1_mi4_glucl: float,
    w_mi9_mi4_glucl: float,
    v_mi9_glu_zero_mv: float,
    k_tm1_ns_mv: float,
    g_l3_to_mi9_ns: float,
    g_l3_to_tm9_ns: float,
    k_l2_to_tm9_ns_mv: float,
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
    t4_mi1_scale: float,
    t4_mi1_lag_ms: float,
    tau_t4_ct1_ms: float,
    t4_ct1_shunt: float,
    g_mi9_to_t4_glucl_ns: float,
    ablate_mi9_t4: float,
    g_t4_mi1_base_ns: float,
    g_t4_coinc_ns: float,
    g_mi4_to_t4_gaba_ns: float,
    v_th_t4_out_mv: float,
    g_t4_to_vs_ns: float,
    v_th_tm9_t5_mv: float,
    t5_tm9_lag_ms: float,
    t5_ct1_shunt: float,
    v_th_t5_tm1_mv: float,
    g_t5_tm1_base_ns: float,
    g_t5_coinc_ns: float,
    g_ct1_to_t5_gaba_ns: float,
    tau_tm4_ct1_ms: float,
    v_th_t5_out_mv: float,
    g_t5_to_vs_ns: float,
    tau_speed_adapt_ms: float,
    c_speed_adapt_pf: float,
    c_speed_slow_pf: float,
    w_speed_fast: float,
    vs_comp_gain_px: float,
    g_lc4_max_ns: float,
    v_th_lc4_mv: float,
    lc4_out_scale: float,
    off_delay_px: float,
    bar_thresh: float,
    bar_confirm_px: float,
    mi4_body_ceil_s: float,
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
    np.ndarray,  # v_vs_trace (T,) fast 20 ms VS membrane voltage (mV)
    np.ndarray,  # v_speed_env_trace (T,) slow 7.5 s central speed-adaptation estimate (px/ms)
    np.ndarray,  # diag_peaks (T, 14)
    np.ndarray,  # scalar_stats (26,)
]:
    """Strictly causal 1 ms sub-stepped Stage 2 COBA Drosophila optic-lobe microcircuit."""
    n_frames = s_hit.shape[0]
    dn4_eff = np.zeros((n_frames, 4), dtype=np.float32)
    tonic4_signed = np.zeros((n_frames, 4), dtype=np.float32)
    v_vs_trace = np.empty(n_frames, dtype=np.float32)
    v_speed_env_trace = np.empty(n_frames, dtype=np.float32)
    # Per-frame diagnostic peaks (14 columns; cols 0..7 match v1 layout):
    # [0:r_max, 1:l1_min, 2:mi1_max, 3:lc10_max, 4:tm1_max, 5:mi4_max, 6:tm9_min, 7:tm9_max,
    #  8:mi9_min, 9:mi9_max, 10:g_glucl_mi1_min, 11:t4_out_max, 12:t5_out_max, 13:micro_max_um]
    diag_peaks = np.zeros((n_frames, 14), dtype=np.float32)
    # 26 scalar summary stats:
    # [0:v_min, 1:v_max, 2:r_hist_peak, 3:l1_min, 4:mi1_max, 5:lc10_max, 6:tm1_max, 7:r_max,
    #  8:mi4_max, 9:tm9_min, 10:tm9_max, 11:vs_min, 12:vs_max,
    #  13:r_hist_dark, 14:v_l_dark, 15:g_glucl_mi1_dark, 16:g_glucl_mi1_min,
    #  17:g_glucl_mi4_dark, 18:g_glucl_mi4_min, 19:mi9_min, 20:mi9_max,
    #  21:t4_max_mv, 22:t5_max_mv, 23:t4_out_peak, 24:t5_out_peak, 25:micro_peak_um]
    scalar_stats = np.empty(26, dtype=np.float64)

    # Exact dark baseline equilibria under nonzero tonic dark histamine
    e_lr = E_L_PHOTORECEPTOR_MV
    e_dep = E_DEP_TRP_MV
    cm_r = C_M_PHOTORECEPTOR_PF
    gl_r = G_L_PHOTORECEPTOR_NS

    e_ll = E_L_LAMINA_MV
    e_cl = E_CL_HIS_MV
    e_h = E_H_REBOUND_MV
    cm_l = C_M_LAMINA_PF
    gl_l = G_L_LAMINA_NS

    e_lm = E_L_MEDULLA_MV
    e_l_bg = E_L_DISINH_BG_MV
    e_l_off = E_L_OFF_LEAK_MV
    e_l_t4 = E_L_T4_UNINH_MV
    e_exc = E_EXC_MV
    e_inh = E_INH_GABA_MV
    e_glucl = E_CL_GLUCL_MV
    cm_m = C_M_MEDULLA_PF
    gl_m = G_L_MEDULLA_NS

    r_hist_dark = 1.0 / (1.0 + math.exp(-(e_lr - v_half_hist_mv) / k_hist_mv))
    g_his_dark = g_his_max_ns * r_hist_dark
    g_his_l3_dark = g_his_l3_max_ns * r_hist_dark
    v_l_dark = (gl_l * e_ll + g_his_dark * e_cl) / (gl_l + g_his_dark)
    v_l3_dark = (gl_l * e_ll + g_his_l3_dark * e_cl) / (gl_l + g_his_l3_dark)
    # Exact steady-state adaptation balance around v_l_dark:
    # g_reb_max * (e_h - v_l_dark) == g_his_max * (v_l_dark - e_cl)
    g_reb_max_ns = g_his_max_ns * (v_l_dark - e_cl) / (e_h - v_l_dark)

    v_mi9_rest = (gl_m * e_l_off + g_l3_to_mi9_ns * e_exc) / (gl_m + g_l3_to_mi9_ns)
    v_tm9_rest = (gl_m * e_l_off + g_l3_to_tm9_ns * e_exc) / (gl_m + g_l3_to_tm9_ns)

    # Exact tonic dark GluCl-alpha conductances holding Mi1 and Mi4 at -60.0 mV
    g_glucl_mi1_dark = (
        gl_m * (e_l_bg - e_lm) + g_bg_mi1_ns * (e_exc - e_lm)
    ) / (e_lm - e_glucl)
    g_glucl_mi4_dark = (
        gl_m * (e_l_bg - e_lm) + g_bg_mi4_ns * (e_exc - e_lm)
    ) / (e_lm - e_glucl)

    # Exact dark T4 resting potential under trailing tonic Mi9 GluCl-alpha
    v_t4_dark = (gl_m * e_l_t4 + g_mi9_to_t4_glucl_ns * e_glucl) / (
        gl_m + g_mi9_to_t4_glucl_ns
    )

    e_lvs = E_L_VS_MV

    if n_frames == 0:
        v_lo0 = v_t4_dark if v_t4_dark < e_lr else e_lr
        v_hi0 = v_tm9_rest if v_tm9_rest > e_lvs else e_lvs
        if v_mi9_rest > v_hi0:
            v_hi0 = v_mi9_rest
        scalar_stats[0] = v_lo0
        scalar_stats[1] = v_hi0
        scalar_stats[2] = r_hist_dark
        scalar_stats[3] = v_l_dark
        scalar_stats[4] = e_lm
        scalar_stats[5] = e_lm
        scalar_stats[6] = e_lm
        scalar_stats[7] = e_lr
        scalar_stats[8] = e_lm
        scalar_stats[9] = v_tm9_rest
        scalar_stats[10] = v_tm9_rest
        scalar_stats[11] = e_lvs
        scalar_stats[12] = e_lvs
        scalar_stats[13] = r_hist_dark
        scalar_stats[14] = v_l_dark
        scalar_stats[15] = g_glucl_mi1_dark
        scalar_stats[16] = g_glucl_mi1_dark
        scalar_stats[17] = g_glucl_mi4_dark
        scalar_stats[18] = g_glucl_mi4_dark
        scalar_stats[19] = v_mi9_rest
        scalar_stats[20] = v_mi9_rest
        scalar_stats[21] = v_t4_dark
        scalar_stats[22] = e_lm
        scalar_stats[23] = 0.0
        scalar_stats[24] = 0.0
        scalar_stats[25] = 0.0
        return dn4_eff, tonic4_signed, v_vs_trace, v_speed_env_trace, diag_peaks, scalar_stats

    n_sub = int(round(frame_dt_ms))
    if n_sub < 1:
        n_sub = 1
    dt = frame_dt_ms / float(n_sub)  # 1.0 ms

    inv_l3_span = 1.0 / (v_l3_dark - e_cl)
    span_l1_glu = v_l_dark - v_l1_glu_zero_mv
    if span_l1_glu < 1.0:
        span_l1_glu = 1.0
    inv_l1_glu = 1.0 / span_l1_glu

    span_mi9_glu = v_mi9_rest - v_mi9_glu_zero_mv
    if span_mi9_glu < 1.0:
        span_mi9_glu = 1.0
    inv_mi9_glu = 1.0 / span_mi9_glu

    cm_mi9 = 2.0
    cm_tm9 = 2.0
    cm_lc4 = 1.5
    cm_lc10 = 5.0
    cm_t4 = 1.5
    cm_t5 = 1.5

    cm_vs = C_M_VS_PF
    gl_vs = G_L_VS_NS
    inv_c_speed_fast = 1.0 / c_speed_adapt_pf
    inv_c_speed_slow = 1.0 / c_speed_slow_pf

    # Decay factors at dt = 1 ms
    q_l1 = math.exp(-dt / tau_l1_ad_ms)
    one_m_ql1 = 1.0 - q_l1
    q_l1_fall = math.exp(-dt / tau_l1_fall_ms)
    one_m_ql1_fall = 1.0 - q_l1_fall
    q_l2 = math.exp(-dt / tau_l2_ad_ms)
    one_m_ql2 = 1.0 - q_l2
    q_l2_tap = math.exp(-dt / tau_l2_tap_ad_ms)
    one_m_ql2_tap = 1.0 - q_l2_tap

    q_micro_rise = math.exp(-dt / tau_micro_rise_ms)
    q_micro_relax = math.exp(-dt / tau_micro_relax_ms)
    q_pip2 = math.exp(-dt / tau_pip2_adapt_ms)
    one_m_qpip2 = 1.0 - q_pip2
    q_pip2_fall = math.exp(-dt / 8.0)
    one_m_qpip2_fall = 1.0 - q_pip2_fall
    inv_micro_max = 1.0 / micro_max_um if micro_max_um > 1e-6 else 0.0
    use_micro = enable_microsaccades > 0.5
    mi9_ablated = ablate_mi9_t4 > 0.5

    q_ct1 = math.exp(-dt / 4.0)
    one_m_qct1 = 1.0 - q_ct1
    q_t4_ct1 = math.exp(-dt / tau_t4_ct1_ms)
    one_m_qt4_ct1 = 1.0 - q_t4_ct1
    q_tm4 = math.exp(-dt / tau_tm4_ct1_ms)
    one_m_qtm4 = 1.0 - q_tm4
    q_mi4_pre = math.exp(-dt / 8.0)
    one_m_qmi4_pre = 1.0 - q_mi4_pre
    t4_lag_steps = int(round(t4_mi1_lag_ms / dt))
    t5_lag_steps = int(round(t5_tm9_lag_ms / dt))
    if t5_lag_steps < 0:
        t5_lag_steps = 0

    # Exact steady-state Mi4 thresholds calibrated to v2 GluCl-alpha disinhibition
    v_mi4_bar_th = _steady_mi4_v_for_s(
        bar_thresh,
        g_photo_max_ns, v_half_hist_mv, k_hist_mv, g_his_l3_max_ns, v_l3_dark,
        g_l3_to_mi9_ns, v_mi9_rest, v_mi9_glu_zero_mv,
        g_bg_mi4_ns, g_glucl_mi4_dark, w_l1_mi4_glucl, w_mi9_mi4_glucl,
    )
    v_mi4_mid_th = _steady_mi4_v_for_s(
        mid_off_thresh,
        g_photo_max_ns, v_half_hist_mv, k_hist_mv, g_his_l3_max_ns, v_l3_dark,
        g_l3_to_mi9_ns, v_mi9_rest, v_mi9_glu_zero_mv,
        g_bg_mi4_ns, g_glucl_mi4_dark, w_l1_mi4_glucl, w_mi9_mi4_glucl,
    )
    v_mi4_hit_th = _steady_mi4_v_for_s(
        hit_off_thresh,
        g_photo_max_ns, v_half_hist_mv, k_hist_mv, g_his_l3_max_ns, v_l3_dark,
        g_l3_to_mi9_ns, v_mi9_rest, v_mi9_glu_zero_mv,
        g_bg_mi4_ns, g_glucl_mi4_dark, w_l1_mi4_glucl, w_mi9_mi4_glucl,
    )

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
    v_mi4_full = _steady_mi4_v_for_s(
        s_full_ref,
        g_photo_max_ns, v_half_hist_mv, k_hist_mv, g_his_l3_max_ns, v_l3_dark,
        g_l3_to_mi9_ns, v_mi9_rest, v_mi9_glu_zero_mv,
        g_bg_mi4_ns, g_glucl_mi4_dark, w_l1_mi4_glucl, w_mi9_mi4_glucl,
    )
    v_mi4_body_ceil = _steady_mi4_v_for_s(
        mi4_body_ceil_s,
        g_photo_max_ns, v_half_hist_mv, k_hist_mv, g_his_l3_max_ns, v_l3_dark,
        g_l3_to_mi9_ns, v_mi9_rest, v_mi9_glu_zero_mv,
        g_bg_mi4_ns, g_glucl_mi4_dark, w_l1_mi4_glucl, w_mi9_mi4_glucl,
    )
    denom_bar_mv = v_mi4_full - v_mi4_bar_th
    if denom_bar_mv < 1e-4:
        denom_bar_mv = 1e-4
    denom_mid_mv = v_mi4_full - v_mi4_mid_th
    if denom_mid_mv < 1e-4:
        denom_mid_mv = 1e-4

    # State arrays: 4 strips (0=hit, 1=pre, 2=mid, 3=hi) x 4 lanes
    v_r = np.full((4, 4), e_lr, dtype=np.float64)
    p_pip2 = np.zeros((4, 4), dtype=np.float64)
    x_micro = np.zeros((4, 4), dtype=np.float64)

    v_l1 = np.full((4, 4), v_l_dark, dtype=np.float64)
    v_l2 = np.full((4, 4), v_l_dark, dtype=np.float64)
    v_l3 = np.full((4, 4), v_l3_dark, dtype=np.float64)
    a_l1 = np.full((4, 4), r_hist_dark, dtype=np.float64)
    a_l2 = np.full((4, 4), r_hist_dark, dtype=np.float64)

    v_mi1 = np.full((4, 4), e_lm, dtype=np.float64)
    v_tm1 = np.full((4, 4), e_lm, dtype=np.float64)
    v_mi4 = np.full((4, 4), e_lm, dtype=np.float64)
    v_tm9 = np.full((4, 4), v_tm9_rest, dtype=np.float64)
    v_mi9 = np.full((4, 4), v_mi9_rest, dtype=np.float64)

    # Velocity-tuned delay banks (16 delays for T4 ON and 16 delays for T5 OFF)
    emd_base_delays = np.array(
        (93, 81, 72, 65, 59, 54, 50, 46, 43, 40, 38, 36, 34, 32, 31, 29),
        dtype=np.int64,
    )
    emd_delays = np.empty(16, dtype=np.int64)
    dy_dt_scale = (vs_dy_px / 26.0) / dt
    for m in range(16):
        dm_i = int(round(float(emd_base_delays[m]) * dy_dt_scale))
        if dm_i < 1:
            dm_i = 1
        elif dm_i > 126:
            dm_i = 126
        emd_delays[m] = dm_i

    v_t4 = np.full((4, 16), v_t4_dark, dtype=np.float64)
    v_t5 = np.full((4, 16), e_lm, dtype=np.float64)

    # Fast CT1 edge shunting states for T4 ON and T5 OFF
    b_t4_hi = np.zeros(4, dtype=np.float64)
    b_t4_mid = np.zeros(4, dtype=np.float64)
    b_t5_hi = np.zeros(4, dtype=np.float64)
    b_t5_mid = np.zeros(4, dtype=np.float64)
    # Leading null-side delayed inhibition states (Mi4/CT1 on s_pre for T4; Tm4/CT1 on s_pre for T5)
    b_mi4_pre_t4 = np.zeros(4, dtype=np.float64)
    b_tm4_pre_t5 = np.zeros(4, dtype=np.float64)

    # Precompute T4/T5 -> VS push-pull reversal splits alpha_m
    emd_alpha = np.empty(16, dtype=np.float64)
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
        emd_alpha[m] = (v_eq_m - e_inh) * inv_span_ei

    v_vs = e_lvs
    v_env_fast_mv = e_lvs
    v_env_slow_mv = e_lvs
    v_vs_env_mv = e_lvs

    # LC4, LC10, NMDA priming, body-continuity confirmation, and v_off_snap relay compartments (4 lanes)
    v_lc4 = np.full(4, e_lm, dtype=np.float64)
    v_lc10 = np.full(4, e_lm, dtype=np.float64)
    s_nmda = np.zeros(4, dtype=np.float64)
    s_body_nmda = np.zeros(4, dtype=np.float64)
    v_off_snap = np.full(4, e_lm, dtype=np.float64)

    # 1 ms causal axonal delay ring buffers (length 128 >= max delay 93 ms)
    buf_len = 128
    buf_mi1_hi = np.zeros((buf_len, 4), dtype=np.float64)
    buf_mi9_glu_hi = np.ones((buf_len, 4), dtype=np.float64)  # tonic dark GluCl = 1.0!
    buf_tm9_hi = np.zeros((buf_len, 4), dtype=np.float64)
    buf_mi1_hit = np.zeros((buf_len, 4), dtype=np.float64)
    buf_mi4_mid = np.full((buf_len, 4), e_lm, dtype=np.float64)
    buf_tm1_mid = np.zeros((buf_len, 4), dtype=np.float64)
    ring_idx = 0

    inv_v_ref = 1.0 / vs_v_ref_px_ms
    max_comp_delay_ms = 60.0

    # Global physiological voltage & biophysical telemetry trackers across all 285 compartments
    g_vmin = v_t4_dark if v_t4_dark < e_lr else e_lr
    g_vmax = v_tm9_rest if v_tm9_rest > e_lvs else e_lvs
    if v_mi9_rest > g_vmax:
        g_vmax = v_mi9_rest
    has_nonfinite = False

    r_hist_peak = r_hist_dark
    l1_min_mv = v_l_dark
    mi1_max_mv = e_lm
    lc10_max_mv = e_lm
    tm1_max_mv = e_lm
    r_max_mv = e_lr
    mi4_max_mv = e_lm
    tm9_min_mv = v_tm9_rest
    tm9_max_mv = v_tm9_rest
    mi9_min_mv = v_mi9_rest
    mi9_max_mv = v_mi9_rest
    vs_min_mv = e_lvs
    vs_max_mv = e_lvs
    g_glucl_mi1_min = g_glucl_mi1_dark
    g_glucl_mi4_min = g_glucl_mi4_dark
    t4_max_mv = v_t4_dark
    t5_max_mv = e_lm
    t4_out_peak = 0.0
    t5_out_peak = 0.0
    micro_peak_um = 0.0

    s_cur = np.empty((4, 4), dtype=np.float64)
    s_eff = np.empty((4, 4), dtype=np.float64)
    r_glu_mi9_cur = np.ones((4, 4), dtype=np.float64)
    mi1_raw_act = np.empty((4, 4), dtype=np.float64)
    tm1_raw_act = np.empty((4, 4), dtype=np.float64)

    q_snap = math.exp(-dt / tau_off_snap_ms)

    for f in range(n_frames):
        # Latch current 5 ms frame intensities (strictly causal: never reads f+1)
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
        f_l1_min = v_l_dark
        f_mi1_max = e_lm
        f_lc10_max = e_lm
        f_tm1_max = e_lm
        f_mi4_max = e_lm
        f_tm9_min = 1e9
        f_tm9_max = -1e9
        f_mi9_min = 1e9
        f_mi9_max = -1e9
        f_glucl_mi1_min = g_glucl_mi1_dark
        f_t4_out_max = 0.0
        f_t5_out_max = 0.0
        f_micro_max = 0.0

        for _sub in range(n_sub):
            # ------------------------------------------------------------------
            # 0. Active Photomechanical Rhabdomere Microsaccades (PIP2 contraction)
            # ------------------------------------------------------------------
            for b in range(4):
                for k in range(4):
                    sb = s_cur[b, k]
                    if use_micro:
                        p_old = p_pip2[b, k]
                        x_old = x_micro[b, k]
                        if sb == 0.0 and p_old == 0.0 and x_old == 0.0:
                            s_eff[b, k] = 0.0
                        else:
                            u_pip2 = sb - p_old
                            if u_pip2 < 0.0:
                                u_pip2 = 0.0
                            if not math.isfinite(u_pip2):
                                x_tgt = micro_max_um
                            elif u_pip2 > 0.0:
                                x_tgt = micro_max_um * (u_pip2 / (u_pip2 + micro_half_drive))
                            else:
                                x_tgt = 0.0
                            if x_tgt > x_old:
                                x_new = x_tgt + (x_old - x_tgt) * q_micro_rise
                            else:
                                x_new = x_tgt + (x_old - x_tgt) * q_micro_relax
                            if x_new < 1e-12 and x_tgt == 0.0:
                                x_new = 0.0
                            if sb >= p_old:
                                p_new = q_pip2 * p_old + one_m_qpip2 * sb
                            else:
                                p_new = q_pip2_fall * p_old + one_m_qpip2_fall * sb
                            if p_new < 1e-15 and sb == 0.0:
                                p_new = 0.0
                            p_pip2[b, k] = p_new
                            x_micro[b, k] = x_new
                            if x_new > micro_peak_um:
                                micro_peak_um = x_new
                            if x_new > f_micro_max:
                                f_micro_max = x_new

                            if sb == 0.0:
                                s_eff[b, k] = 0.0
                            else:
                                x_norm = x_new * inv_micro_max
                                if b == 0:
                                    s_neigh = s_cur[1, k]
                                elif b == 3:
                                    s_neigh = s_cur[2, k]
                                else:
                                    s_neigh = 0.5 * (s_cur[b - 1, k] + s_cur[b + 1, k])
                                edge_g = sb - s_neigh
                                if edge_g < 0.0:
                                    edge_g = 0.0
                                s_eff[b, k] = sb * (1.0 + micro_contrast_gain * x_norm) + micro_edge_gain * x_norm * edge_g
                    else:
                        s_eff[b, k] = sb

            # ------------------------------------------------------------------
            # 1. R1-R6 (16) -> 2. L1/L2/L3 (48) -> 3. Mi9/Tm9/Mi1/Tm1/Mi4 (80)
            # ------------------------------------------------------------------
            for b in range(4):
                for k in range(4):
                    sb = s_eff[b, k]
                    vr_old = v_r[b, k]
                    if sb == 0.0 and vr_old == e_lr:
                        vr_new = e_lr
                        rh = r_hist_dark
                    else:
                        gp = g_photo_max_ns * sb
                        vr_new = _exp_euler_coba(
                            vr_old, cm_r, gl_r + gp, gl_r * e_lr + gp * e_dep, dt
                        )
                        if abs(vr_new - e_lr) < 1e-12 and sb == 0.0:
                            vr_new = e_lr
                        rh = 1.0 / (1.0 + math.exp(-(vr_new - v_half_hist_mv) / k_hist_mv))
                    v_r[b, k] = vr_new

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

                    # L1 (ON-transient, tau=13 ms rise, 4 ms dimming recovery) under tonic dark Ort Cl-
                    al1 = a_l1[b, k]
                    if rh == r_hist_dark and al1 == r_hist_dark and v_l1[b, k] == v_l_dark:
                        vl1_new = v_l_dark
                    else:
                        gh = g_his_max_ns * rh
                        da_pos = rh - al1
                        # Causal post-dip contrast-increment recovery on s_hit (prevents post-LN gap blinding)
                        if b == 0 and da_pos > 0.05 and al1 > r_hist_dark + 0.25:
                            gh += l1_gap_gain * g_his_max_ns * (da_pos - 0.03) * (1.0 + 4.0 * (al1 - r_hist_dark))
                        da1 = al1 - r_hist_dark
                        gr = g_reb_max_ns * da1 if da1 > 0.0 else 0.0
                        vl1_new = _exp_euler_coba(
                            v_l1[b, k], cm_l,
                            gl_l + gh + gr, gl_l * e_ll + gh * e_cl + gr * e_h, dt,
                        )
                        if rh >= al1:
                            al1_new = q_l1 * al1 + one_m_ql1 * rh
                        else:
                            al1_new = q_l1_fall * al1 + one_m_ql1_fall * rh
                        if abs(al1_new - r_hist_dark) < 1e-14 and rh == r_hist_dark:
                            al1_new = r_hist_dark
                        a_l1[b, k] = al1_new
                        if abs(vl1_new - v_l_dark) < 1e-12 and rh == r_hist_dark and al1_new == r_hist_dark:
                            vl1_new = v_l_dark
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

                    # L2 (OFF-rebound: tau=12 ms on hit, 22 ms on pre/mid/hi) under tonic dark Ort Cl-
                    al2 = a_l2[b, k]
                    if rh == r_hist_dark and al2 == r_hist_dark and v_l2[b, k] == v_l_dark:
                        vl2_new = v_l_dark
                    else:
                        gh = g_his_max_ns * rh
                        da2 = al2 - r_hist_dark
                        gr = g_reb_max_ns * da2 if da2 > 0.0 else 0.0
                        vl2_new = _exp_euler_coba(
                            v_l2[b, k], cm_l,
                            gl_l + gh + gr, gl_l * e_ll + gh * e_cl + gr * e_h, dt,
                        )
                        if b == 0:
                            al2_new = q_l2_tap * al2 + one_m_ql2_tap * rh
                        else:
                            al2_new = q_l2 * al2 + one_m_ql2 * rh
                        if abs(al2_new - r_hist_dark) < 1e-14 and rh == r_hist_dark:
                            al2_new = r_hist_dark
                        a_l2[b, k] = al2_new
                        if abs(vl2_new - v_l_dark) < 1e-12 and rh == r_hist_dark and al2_new == r_hist_dark:
                            vl2_new = v_l_dark
                    v_l2[b, k] = vl2_new
                    if not math.isfinite(vl2_new):
                        has_nonfinite = True
                    elif vl2_new < g_vmin:
                        g_vmin = vl2_new
                    if vl2_new > g_vmax:
                        g_vmax = vl2_new

                    # L3 (Sustained hyperpolarization) under tonic dark Ort Cl-
                    if rh == r_hist_dark and v_l3[b, k] == v_l3_dark:
                        vl3_new = v_l3_dark
                    else:
                        gh3 = g_his_l3_max_ns * rh
                        vl3_new = _exp_euler_coba(
                            v_l3[b, k], cm_l,
                            gl_l + gh3, gl_l * e_ll + gh3 * e_cl, dt,
                        )
                        if abs(vl3_new - v_l3_dark) < 1e-12 and rh == r_hist_dark:
                            vl3_new = v_l3_dark
                    v_l3[b, k] = vl3_new
                    if not math.isfinite(vl3_new):
                        has_nonfinite = True
                    elif vl3_new < g_vmin:
                        g_vmin = vl3_new
                    if vl3_new > g_vmax:
                        g_vmax = vl3_new

                    # Shared L3 sign-preserving cholinergic drive for Mi9 and Tm9
                    r_ach_l3 = (vl3_new - e_cl) * inv_l3_span
                    if r_ach_l3 < 0.0:
                        r_ach_l3 = 0.0
                    elif r_ach_l3 > 1.0:
                        r_ach_l3 = 1.0

                    # Mi9 (16 cells, Sustained OFF): L3 sign-preserving -> tonic dark -50 mV,
                    # hyperpolarizes on bright light -> withdraws GluCl-alpha onto T4 & Mi4
                    if vl3_new == v_l3_dark and v_mi9[b, k] == v_mi9_rest:
                        vmi9_new = v_mi9_rest
                        r_glu_mi9 = 1.0
                    else:
                        g_mi9_ach = g_l3_to_mi9_ns * r_ach_l3
                        vmi9_new = _exp_euler_coba(
                            v_mi9[b, k], cm_mi9,
                            gl_m + g_mi9_ach, gl_m * e_l_off + g_mi9_ach * e_exc, dt,
                        )
                        if abs(vmi9_new - v_mi9_rest) < 1e-12 and vl3_new == v_l3_dark:
                            vmi9_new = v_mi9_rest
                        r_glu_mi9 = (vmi9_new - v_mi9_glu_zero_mv) * inv_mi9_glu
                        if r_glu_mi9 < 0.0:
                            r_glu_mi9 = 0.0
                        elif r_glu_mi9 > 1.5:
                            r_glu_mi9 = 1.5
                    v_mi9[b, k] = vmi9_new
                    r_glu_mi9_cur[b, k] = r_glu_mi9
                    if not math.isfinite(vmi9_new):
                        has_nonfinite = True
                    elif vmi9_new < g_vmin:
                        g_vmin = vmi9_new
                    if vmi9_new > g_vmax:
                        g_vmax = vmi9_new
                    if vmi9_new < mi9_min_mv:
                        mi9_min_mv = vmi9_new
                    if vmi9_new > mi9_max_mv:
                        mi9_max_mv = vmi9_new
                    if vmi9_new < f_mi9_min:
                        f_mi9_min = vmi9_new
                    if vmi9_new > f_mi9_max:
                        f_mi9_max = vmi9_new

                    # True L1 -> Mi1/Tm3 GluCl-alpha disinhibition (Molina-Obando et al. 2019 eLife)
                    # L1 tonically inhibits Mi1 via Cl- (E_Cl = -75 mV) against tonic depolarizing leak;
                    # light hyperpolarizes L1 -> cooperative Ca2+ release shutoff drops g_glucl -> Mi1 depolarizes!
                    u_glu_l1 = (vl1_new - v_l1_glu_zero_mv) * inv_l1_glu
                    if u_glu_l1 <= 0.0:
                        r_glu_l1 = 0.0
                    elif u_glu_l1 < 1.0:
                        r_glu_l1 = u_glu_l1 * u_glu_l1
                    elif u_glu_l1 > 2.0:
                        r_glu_l1 = 2.0
                    else:
                        r_glu_l1 = u_glu_l1
                    g_glucl_mi1 = g_glucl_mi1_dark * r_glu_l1
                    if vl1_new == v_l_dark and v_mi1[b, k] == e_lm:
                        vmi1_new = e_lm
                    else:
                        vmi1_new = _exp_euler_coba(
                            v_mi1[b, k], c_m_mi1_pf,
                            gl_m + g_bg_mi1_ns + g_glucl_mi1,
                            gl_m * e_l_bg + g_bg_mi1_ns * e_exc + g_glucl_mi1 * e_glucl,
                            dt,
                        )
                        if abs(vmi1_new - e_lm) < 1e-12 and vl1_new == v_l_dark:
                            vmi1_new = e_lm
                    v_mi1[b, k] = vmi1_new
                    mi1_act = (vmi1_new - v_th_mi1_mv) / mi1_out_scale if vmi1_new > v_th_mi1_mv else 0.0
                    mi1_raw_act[b, k] = mi1_act
                    if g_glucl_mi1 < g_glucl_mi1_min:
                        g_glucl_mi1_min = g_glucl_mi1
                    if g_glucl_mi1 < f_glucl_mi1_min:
                        f_glucl_mi1_min = g_glucl_mi1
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

                    # Tm1/Tm2 (16 cells, OFF-transient): cholinergic excitation from L2 OFF rebound
                    d_l2 = vl2_new - v_l_dark
                    if d_l2 <= 0.0 and v_tm1[b, k] == e_lm:
                        vtm1_new = e_lm
                    else:
                        g_tm1 = k_tm1_ns_mv * d_l2 if d_l2 > 0.0 else 0.0
                        vtm1_new = _exp_euler_coba(
                            v_tm1[b, k], cm_m,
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

                    # True Mi4 (16 cells, Sustained ON) via L1 + Mi9 GluCl-alpha disinhibition
                    g_glucl_mi4 = g_glucl_mi4_dark * (
                        w_l1_mi4_glucl * r_glu_l1 + w_mi9_mi4_glucl * r_glu_mi9
                    )
                    if vl1_new == v_l_dark and vmi9_new == v_mi9_rest and v_mi4[b, k] == e_lm:
                        vmi4_new = e_lm
                    else:
                        vmi4_new = _exp_euler_coba(
                            v_mi4[b, k], c_m_mi4_pf,
                            gl_m + g_bg_mi4_ns + g_glucl_mi4,
                            gl_m * e_l_bg + g_bg_mi4_ns * e_exc + g_glucl_mi4 * e_glucl,
                            dt,
                        )
                        if abs(vmi4_new - e_lm) < 1e-12 and vl1_new == v_l_dark and vmi9_new == v_mi9_rest:
                            vmi4_new = e_lm
                    v_mi4[b, k] = vmi4_new
                    if g_glucl_mi4 < g_glucl_mi4_min:
                        g_glucl_mi4_min = g_glucl_mi4
                    if not math.isfinite(vmi4_new):
                        has_nonfinite = True
                    elif vmi4_new < g_vmin:
                        g_vmin = vmi4_new
                    if vmi4_new > g_vmax:
                        g_vmax = vmi4_new
                    if vmi4_new > mi4_max_mv:
                        mi4_max_mv = vmi4_new
                    if vmi4_new > f_mi4_max:
                        f_mi4_max = vmi4_new

                    # True Tm9 (16 cells, Sustained OFF): sign-preserving L3 + L2 OFF-rebound
                    if vl3_new == v_l3_dark and d_l2 <= 0.0 and v_tm9[b, k] == v_tm9_rest:
                        vtm9_new = v_tm9_rest
                    else:
                        g_l2_tm9 = k_l2_to_tm9_ns_mv * d_l2 if d_l2 > 0.0 else 0.0
                        g_tm9_ach = g_l3_to_tm9_ns * r_ach_l3 + g_l2_tm9
                        vtm9_new = _exp_euler_coba(
                            v_tm9[b, k], cm_tm9,
                            gl_m + g_tm9_ach, gl_m * e_l_off + g_tm9_ach * e_exc, dt,
                        )
                        if abs(vtm9_new - v_tm9_rest) < 1e-12 and vl3_new == v_l3_dark and g_l2_tm9 == 0.0:
                            vtm9_new = v_tm9_rest
                    v_tm9[b, k] = vtm9_new
                    if not math.isfinite(vtm9_new):
                        has_nonfinite = True
                    elif vtm9_new < g_vmin:
                        g_vmin = vtm9_new
                    if vtm9_new > g_vmax:
                        g_vmax = vtm9_new
                    if vtm9_new < tm9_min_mv:
                        tm9_min_mv = vtm9_new
                    if vtm9_new > tm9_max_mv:
                        tm9_max_mv = vtm9_new
                    if vtm9_new < f_tm9_min:
                        f_tm9_min = vtm9_new
                    if vtm9_new > f_tm9_max:
                        f_tm9_max = vtm9_new

            # Write causal 1 ms axonal delay buffers at ring_idx
            for k in range(4):
                # T4 trailing ON-edge timing (Mi1_hi with CT1 fast onset shunting) + Mi9_hi GluCl
                v_hi = v_mi1[3, k]
                a_hi_raw = (v_hi - v_th_t4_mi1_mv) / t4_mi1_scale if v_hi > v_th_t4_mi1_mv else 0.0
                if a_hi_raw > 1.5:
                    a_hi_raw = 1.5
                a_hi_t4 = a_hi_raw - t4_ct1_shunt * b_t4_hi[k]
                if a_hi_t4 < 0.0:
                    a_hi_t4 = 0.0
                b_t4_hi[k] = q_t4_ct1 * b_t4_hi[k] + one_m_qt4_ct1 * a_hi_raw
                if b_t4_hi[k] < 1e-15 and a_hi_raw == 0.0:
                    b_t4_hi[k] = 0.0

                # T5 trailing OFF-edge drive from Tm9_hi (with CT1 fast onset shunting)
                v_tm9_hi = v_tm9[3, k]
                a_tm9_raw = (v_tm9_hi - v_th_tm9_t5_mv) / 10.0 if v_tm9_hi > v_th_tm9_t5_mv else 0.0
                if a_tm9_raw > 1.5:
                    a_tm9_raw = 1.5
                a_hi_t5 = a_tm9_raw - t5_ct1_shunt * b_t5_hi[k]
                if a_hi_t5 < 0.0:
                    a_hi_t5 = 0.0
                b_t5_hi[k] = q_ct1 * b_t5_hi[k] + one_m_qct1 * a_tm9_raw
                if b_t5_hi[k] < 1e-15 and a_tm9_raw == 0.0:
                    b_t5_hi[k] = 0.0

                buf_mi1_hi[ring_idx, k] = a_hi_t4
                buf_mi9_glu_hi[ring_idx, k] = r_glu_mi9_cur[3, k]
                buf_tm9_hi[ring_idx, k] = a_hi_t5
                buf_mi1_hit[ring_idx, k] = mi1_raw_act[0, k]
                buf_mi4_mid[ring_idx, k] = v_mi4[2, k]
                buf_tm1_mid[ring_idx, k] = tm1_raw_act[2, k]

            # ------------------------------------------------------------------
            # 4. True 3-Arm Hybrid T4 ON (64) + T5 OFF (64) -> VS (1, tau=20 ms)
            # ------------------------------------------------------------------
            g_vs_exc = 0.0
            g_vs_inh = 0.0
            for k in range(4):
                # Central T4 arm: Mi1_mid fast ON ACh with CT1 onset shunting
                v_mid = v_mi1[2, k]
                a_mid_raw = (v_mid - v_th_t4_mi1_mv) / t4_mi1_scale if v_mid > v_th_t4_mi1_mv else 0.0
                if a_mid_raw > 1.5:
                    a_mid_raw = 1.5
                a_mid_t4 = a_mid_raw - t4_ct1_shunt * b_t4_mid[k]
                if a_mid_t4 < 0.0:
                    a_mid_t4 = 0.0
                b_t4_mid[k] = q_t4_ct1 * b_t4_mid[k] + one_m_qt4_ct1 * a_mid_raw
                if b_t4_mid[k] < 1e-15 and a_mid_raw == 0.0:
                    b_t4_mid[k] = 0.0

                # Leading null-side T4 arm: delayed Mi4/CT1 ON GABA from s_pre
                v_mi4_pre = v_mi4[1, k]
                a_mi4_pre_raw = (v_mi4_pre - (e_lm + 2.0)) / 18.0 if v_mi4_pre > (e_lm + 2.0) else 0.0
                if a_mi4_pre_raw > 1.5:
                    a_mi4_pre_raw = 1.5
                g_gaba_mi4_t4 = g_mi4_to_t4_gaba_ns * b_mi4_pre_t4[k]
                b_mi4_pre_t4[k] = q_mi4_pre * b_mi4_pre_t4[k] + one_m_qmi4_pre * a_mi4_pre_raw
                if b_mi4_pre_t4[k] < 1e-15 and a_mi4_pre_raw == 0.0:
                    b_mi4_pre_t4[k] = 0.0

                # Central T5 arm: Tm1/Tm2_mid fast OFF with CT1 onset shunting
                v_tm1_mid = v_tm1[2, k]
                a_tm1_raw = (v_tm1_mid - v_th_t5_tm1_mv) / 14.0 if v_tm1_mid > v_th_t5_tm1_mv else 0.0
                if a_tm1_raw > 1.5:
                    a_tm1_raw = 1.5
                a_mid_t5 = a_tm1_raw - t5_ct1_shunt * b_t5_mid[k]
                if a_mid_t5 < 0.0:
                    a_mid_t5 = 0.0
                b_t5_mid[k] = q_ct1 * b_t5_mid[k] + one_m_qct1 * a_tm1_raw
                if b_t5_mid[k] < 1e-15 and a_tm1_raw == 0.0:
                    b_t5_mid[k] = 0.0

                # Leading null-side T5 arm: delayed Tm4/CT1 OFF GABA from s_pre
                v_tm1_pre = v_tm1[1, k]
                a_tm4_pre_raw = (v_tm1_pre - v_th_t5_tm1_mv) / 12.0 if v_tm1_pre > v_th_t5_tm1_mv else 0.0
                if a_tm4_pre_raw > 1.5:
                    a_tm4_pre_raw = 1.5
                g_gaba_ct1_t5 = g_ct1_to_t5_gaba_ns * b_tm4_pre_t5[k]
                b_tm4_pre_t5[k] = q_tm4 * b_tm4_pre_t5[k] + one_m_qtm4 * a_tm4_pre_raw
                if b_tm4_pre_t5[k] < 1e-15 and a_tm4_pre_raw == 0.0:
                    b_tm4_pre_t5[k] = 0.0

                for m in range(16):
                    d_m = emd_delays[m]
                    idx_d = (ring_idx - d_m) & 127
                    al_m = emd_alpha[m]

                    # --- 3-arm hybrid T4 ON subunit ---
                    d_t4_hi = d_m - t4_lag_steps
                    if d_t4_hi < 1:
                        d_t4_hi = 1
                    elif d_t4_hi > 126:
                        d_t4_hi = 126
                    idx_d_t4 = (ring_idx - d_t4_hi) & 127
                    a_hi_del = buf_mi1_hi[idx_d_t4, k]
                    # Mi9 has ~6 ms intrinsic L3->Mi9 sustained lag; align axonal read causally (d_m - 6 >= 1)
                    d_mi9 = d_m - 6
                    if d_mi9 < 1:
                        d_mi9 = 1
                    idx_d_mi9 = (ring_idx - d_mi9) & 127
                    r_mi9_del = 1.0 if mi9_ablated else buf_mi9_glu_hi[idx_d_mi9, k]
                    g_glucl_mi9 = g_mi9_to_t4_glucl_ns * r_mi9_del
                    coinc_t4 = a_hi_del * a_mid_t4
                    g_coinc_t4 = g_t4_coinc_ns * math.sqrt(coinc_t4) if coinc_t4 > 0.0 else 0.0
                    g_exc_t4 = g_t4_mi1_base_ns * a_mid_t4 + g_coinc_t4
                    if (
                        g_exc_t4 == 0.0
                        and g_gaba_mi4_t4 == 0.0
                        and r_mi9_del == 1.0
                        and v_t4[k, m] == v_t4_dark
                    ):
                        vt4_new = v_t4_dark
                    else:
                        g_inh_t4 = g_glucl_mi9 + g_gaba_mi4_t4
                        vt4_new = _exp_euler_coba(
                            v_t4[k, m], cm_t4,
                            gl_m + g_exc_t4 + g_inh_t4,
                            gl_m * e_l_t4 + g_exc_t4 * e_exc + g_inh_t4 * e_glucl,
                            dt,
                        )
                        if (
                            abs(vt4_new - v_t4_dark) < 1e-12
                            and g_exc_t4 == 0.0
                            and g_gaba_mi4_t4 == 0.0
                            and r_mi9_del == 1.0
                        ):
                            vt4_new = v_t4_dark
                    v_t4[k, m] = vt4_new
                    if not math.isfinite(vt4_new):
                        has_nonfinite = True
                    elif vt4_new < g_vmin:
                        g_vmin = vt4_new
                    if vt4_new > g_vmax:
                        g_vmax = vt4_new
                    if vt4_new > t4_max_mv:
                        t4_max_mv = vt4_new

                    if vt4_new > v_th_t4_out_mv:
                        out_t4 = (vt4_new - v_th_t4_out_mv) / 15.0
                        out_t4_sq = out_t4 * out_t4
                        if out_t4_sq > t4_out_peak:
                            t4_out_peak = out_t4_sq
                        if out_t4_sq > f_t4_out_max:
                            f_t4_out_max = out_t4_sq
                        g_m4 = g_t4_to_vs_ns * out_t4_sq
                        g_vs_exc += al_m * g_m4
                        g_vs_inh += (1.0 - al_m) * g_m4

                    # --- True 3-arm T5 OFF subunit (with Tm9_hi trailing-arm lag compensation) ---
                    d_tm9 = d_m - t5_lag_steps
                    if d_tm9 < 1:
                        d_tm9 = 1
                    idx_d_tm9 = (ring_idx - d_tm9) & 127
                    a_tm9_del = buf_tm9_hi[idx_d_tm9, k]
                    g_exc_t5 = g_t5_tm1_base_ns * a_mid_t5 + g_t5_coinc_ns * (a_tm9_del * a_mid_t5)
                    if g_exc_t5 == 0.0 and g_gaba_ct1_t5 == 0.0 and v_t5[k, m] == e_lm:
                        vt5_new = e_lm
                    else:
                        vt5_new = _exp_euler_coba(
                            v_t5[k, m], cm_t5,
                            gl_m + g_exc_t5 + g_gaba_ct1_t5,
                            gl_m * e_lm + g_exc_t5 * e_exc + g_gaba_ct1_t5 * e_inh,
                            dt,
                        )
                        if abs(vt5_new - e_lm) < 1e-12 and g_exc_t5 == 0.0 and g_gaba_ct1_t5 == 0.0:
                            vt5_new = e_lm
                    v_t5[k, m] = vt5_new
                    if not math.isfinite(vt5_new):
                        has_nonfinite = True
                    elif vt5_new < g_vmin:
                        g_vmin = vt5_new
                    if vt5_new > g_vmax:
                        g_vmax = vt5_new
                    if vt5_new > t5_max_mv:
                        t5_max_mv = vt5_new

                    if vt5_new > v_th_t5_out_mv:
                        out_t5 = (vt5_new - v_th_t5_out_mv) / 15.0
                        out_t5_sq = out_t5 * out_t5
                        if out_t5_sq > t5_out_peak:
                            t5_out_peak = out_t5_sq
                        if out_t5_sq > f_t5_out_max:
                            f_t5_out_max = out_t5_sq
                        g_m5 = g_t5_to_vs_ns * out_t5_sq
                        g_vs_exc += al_m * g_m5
                        g_vs_inh += (1.0 - al_m) * g_m5

            g_vs_syn = g_vs_exc + g_vs_inh
            if g_vs_syn > 0.0 or v_vs != e_lvs:
                # True physiological Drosophila VS membrane: C_m = 20.0 pF, g_L = 1.0 nS => tau_VS = 20.0 ms
                v_vs = _exp_euler_coba(
                    v_vs, cm_vs,
                    gl_vs + g_vs_syn,
                    gl_vs * e_lvs + g_vs_exc * e_exc + g_vs_inh * e_inh,
                    dt,
                )
                if abs(v_vs - e_lvs) < 1e-12 and g_vs_syn == 0.0:
                    v_vs = e_lvs
            if not math.isfinite(v_vs):
                has_nonfinite = True
            elif v_vs < g_vmin:
                g_vmin = v_vs
            if v_vs > g_vmax:
                g_vmax = v_vs
            if v_vs < vs_min_mv:
                vs_min_mv = v_vs
            if v_vs > vs_max_mv:
                vs_max_mv = v_vs

            # Causal activity-gated dual-timescale optic-flow tracker:
            # Updates fast + slow toward pure synaptic reversal target during T4/T5 motion (g_vs_syn > 0),
            # and HOLDS last estimated speed with zero leak during silent/dark pauses (g_vs_syn == 0).
            if g_vs_syn > 0.0:
                v_syn_tgt = (g_vs_exc * e_exc + g_vs_inh * e_inh) / g_vs_syn
                v_env_fast_mv = v_syn_tgt + (v_env_fast_mv - v_syn_tgt) * math.exp(-dt * g_vs_syn * inv_c_speed_fast)
                v_env_slow_mv = v_syn_tgt + (v_env_slow_mv - v_syn_tgt) * math.exp(-dt * g_vs_syn * inv_c_speed_slow)
                v_vs_env_mv = w_speed_fast * v_env_fast_mv + (1.0 - w_speed_fast) * v_env_slow_mv

            # Decode current causal scroll speed from central speed-adaptation envelope
            v_speed = vs_v_init_px_ms + (v_vs_env_mv - e_lvs) / vs_v_gain_mv
            if v_speed < vs_v_min_px_ms:
                v_speed = vs_v_min_px_ms
            elif v_speed > vs_v_max_px_ms:
                v_speed = vs_v_max_px_ms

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
            # 5. LC4 (4 cells) + 6. LC10 Spatial Bar-Length (4) & OFF-Snap (4)
            # ------------------------------------------------------------------
            for k in range(4):
                idx_l0 = (ring_idx - d_lc4_0) & 127
                idx_l1 = (ring_idx - d_lc4_1) & 127
                a_lc4_in = (1.0 - f_lc4) * buf_mi1_hit[idx_l0, k] + f_lc4 * buf_mi1_hit[idx_l1, k]
                if a_lc4_in <= 0.0 and v_lc4[k] == e_lm:
                    vlc4_new = e_lm
                else:
                    g_lc4 = g_lc4_max_ns * a_lc4_in * 5.0
                    vlc4_new = _exp_euler_coba(
                        v_lc4[k], cm_lc4,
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

                # LC10: Dendritic Mi4 sustained-ON coincidence + NMDA + Tm1 OFF GABA
                idx_o0 = (ring_idx - d_off_0) & 127
                idx_o1 = (ring_idx - d_off_1) & 127
                v_mi4_mid_del = (1.0 - f_off) * buf_mi4_mid[idx_o0, k] + f_off * buf_mi4_mid[idx_o1, k]
                tm1_mid_del = (1.0 - f_off) * buf_tm1_mid[idx_o0, k] + f_off * buf_tm1_mid[idx_o1, k]

                v_mi4_hit_k = v_mi4[0, k]
                v_mi4_pre_k = v_mi4[1, k]
                v_mi4_mid_k = v_mi4[2, k]

                c0 = (v_mi4_hit_k - v_mi4_bar_th) / denom_bar_mv if v_mi4_hit_k > v_mi4_bar_th else 0.0
                c1 = (v_mi4_pre_k - v_mi4_bar_th) / denom_bar_mv if v_mi4_pre_k > v_mi4_bar_th else 0.0
                c2 = (v_mi4_mid_k - v_mi4_bar_th) / denom_bar_mv if v_mi4_mid_k > v_mi4_bar_th else 0.0
                c_min = c0
                if c1 < c_min:
                    c_min = c1
                if c2 < c_min:
                    c_min = c2

                sn_old = s_nmda[k]
                if c_min > 0.0 and v_mi4_hit_k > v_mi4_bar_th and v_mi4_mid_k > v_mi4_mid_th:
                    tau_nmda_rise = confirm_req_ms if confirm_req_ms > 8.0 else 8.0
                    q_nr = math.exp(-dt / tau_nmda_rise)
                    sn_new = q_nr * sn_old + (1.0 - q_nr) * 1.0
                    if sn_new > 1.0:
                        sn_new = 1.0
                    # Bar-body confirmation: requires s_mid to occupy the dimmer LN-body plateau
                    # (<= v_mi4_body_ceil) for ~confirm_req_ms rather than solid 1.0 tap heads
                    if v_mi4_mid_k <= v_mi4_body_ceil:
                        tau_body_rise = confirm_req_ms if confirm_req_ms > 18.0 else 18.0
                        q_br = math.exp(-dt / tau_body_rise)
                        s_body_nmda[k] = q_br * s_body_nmda[k] + (1.0 - q_br) * 1.0
                        if s_body_nmda[k] > 1.0:
                            s_body_nmda[k] = 1.0
                    else:
                        s_body_nmda[k] *= math.exp(-dt / 8.0)
                else:
                    q_nd = math.exp(-dt / 3.0)
                    sn_new = q_nd * sn_old
                    if sn_new < 1e-12:
                        sn_new = 0.0
                    s_body_nmda[k] *= q_nd
                    if s_body_nmda[k] < 1e-12:
                        s_body_nmda[k] = 0.0
                s_nmda[k] = sn_new

                hold_active_prev = v_lc10[k] > v_th_lc10_nmda_mv
                mid_lost = (v_mi4_mid_del <= v_mi4_mid_th) or (v_mi4_hit_k <= v_mi4_hit_th)

                g_lc10_e = 0.0
                g_lc10_i = 0.0
                if hold_active_prev and not mid_lost:
                    s_mid_norm = (v_mi4_mid_del - v_mi4_mid_th) / denom_mid_mv
                    if s_mid_norm < 0.0:
                        s_mid_norm = 0.0
                    elif s_mid_norm > 1.2:
                        s_mid_norm = 1.2
                    g_lc10_e = g_lc10_nmda_rec_ns + g_lc10_sustain_ns * s_mid_norm
                elif (
                    (not hold_active_prev)
                    and sn_new > 0.68
                    and s_body_nmda[k] > 0.50
                    and v_mi4_hit_k > v_mi4_bar_th
                    and v_mi4_mid_k > v_mi4_mid_th
                ):
                    g_lc10_e = g_lc10_coinc_ns * sn_new + g_lc10_nmda_rec_ns
                elif hold_active_prev and mid_lost:
                    g_lc10_i = g_tm1_to_lc10_gaba_ns * (1.0 + tm1_mid_del)

                if g_lc10_e == 0.0 and g_lc10_i == 0.0 and v_lc10[k] == e_lm:
                    vlc10_new = e_lm
                else:
                    vlc10_new = _exp_euler_coba(
                        v_lc10[k], cm_lc10,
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

                # OFF-snap COBA relay interneuron
                vos_old = v_off_snap[k]
                if hold_active_prev and mid_lost:
                    g_snap_e = 6.0 * (1.0 + 0.8 * tm1_mid_del)
                    vos_new = _exp_euler_coba(
                        vos_old, 2.0,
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

        # Frame-end readout at 5 ms boundary
        v_vs_trace[f] = np.float32(v_vs)
        v_speed_env_trace[f] = np.float32(v_speed)
        diag_peaks[f, 0] = np.float32(f_r_max)
        diag_peaks[f, 1] = np.float32(f_l1_min)
        diag_peaks[f, 2] = np.float32(f_mi1_max)
        diag_peaks[f, 3] = np.float32(f_lc10_max)
        diag_peaks[f, 4] = np.float32(f_tm1_max)
        diag_peaks[f, 5] = np.float32(f_mi4_max)
        diag_peaks[f, 6] = np.float32(f_tm9_min)
        diag_peaks[f, 7] = np.float32(f_tm9_max)
        diag_peaks[f, 8] = np.float32(f_mi9_min)
        diag_peaks[f, 9] = np.float32(f_mi9_max)
        diag_peaks[f, 10] = np.float32(f_glucl_mi1_min)
        diag_peaks[f, 11] = np.float32(f_t4_out_max)
        diag_peaks[f, 12] = np.float32(f_t5_out_max)
        diag_peaks[f, 13] = np.float32(f_micro_max)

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
    scalar_stats[8] = mi4_max_mv
    scalar_stats[9] = tm9_min_mv
    scalar_stats[10] = tm9_max_mv
    scalar_stats[11] = vs_min_mv
    scalar_stats[12] = vs_max_mv
    scalar_stats[13] = r_hist_dark
    scalar_stats[14] = v_l_dark
    scalar_stats[15] = g_glucl_mi1_dark
    scalar_stats[16] = g_glucl_mi1_min
    scalar_stats[17] = g_glucl_mi4_dark
    scalar_stats[18] = g_glucl_mi4_min
    scalar_stats[19] = mi9_min_mv
    scalar_stats[20] = mi9_max_mv
    scalar_stats[21] = t4_max_mv
    scalar_stats[22] = t5_max_mv
    scalar_stats[23] = t4_out_peak
    scalar_stats[24] = t5_out_peak
    scalar_stats[25] = micro_peak_um
    return dn4_eff, tonic4_signed, v_vs_trace, v_speed_env_trace, diag_peaks, scalar_stats


# ---------------------------------------------------------------------------
# Internal Core Runner & Direction-Selectivity Probe Helpers
# ---------------------------------------------------------------------------

def _invoke_v2_njit(
    d4: np.ndarray,
    sh: np.ndarray,
    sp: np.ndarray,
    sm: np.ndarray,
    shi: np.ndarray,
    c: dict[str, float],
    dt_ms: float,
):
    return _run_coba_optic_v2_njit(
        d4, sh, sp, sm, shi,
        c["dn4_w"], c["l1_w"],
        c["g_photo_max_ns"], c["s_dark_floor"], c["v_half_hist_mv"], c["k_hist_mv"],
        c["enable_microsaccades"], c["tau_micro_rise_ms"], c["tau_micro_relax_ms"],
        c["tau_pip2_adapt_ms"], c["micro_max_um"], c["micro_half_drive"],
        c["micro_contrast_gain"], c["micro_edge_gain"],
        c["g_his_max_ns"], c["g_his_l3_max_ns"],
        c["tau_l1_ad_ms"], c["tau_l1_fall_ms"], c["l1_gap_gain"],
        c["tau_l2_ad_ms"], c["tau_l2_tap_ad_ms"],
        c["g_bg_mi1_ns"], c["c_m_mi1_pf"], c["v_l1_glu_zero_mv"],
        c["g_bg_mi4_ns"], c["c_m_mi4_pf"],
        c["w_l1_mi4_glucl"], c["w_mi9_mi4_glucl"], c["v_mi9_glu_zero_mv"],
        c["k_tm1_ns_mv"], c["g_l3_to_mi9_ns"], c["g_l3_to_tm9_ns"], c["k_l2_to_tm9_ns_mv"],
        c["v_th_mi1_mv"], c["mi1_out_scale"], c["v_th_tm1_mv"], c["tm1_out_scale"],
        c["vs_dy_px"], c["vs_v_init_px_ms"], c["vs_v_ref_px_ms"],
        c["vs_v_min_px_ms"], c["vs_v_max_px_ms"], c["vs_v_gain_mv"],
        c["v_th_t4_mi1_mv"], c["t4_mi1_scale"], c["t4_mi1_lag_ms"], c["tau_t4_ct1_ms"], c["t4_ct1_shunt"],
        c["g_mi9_to_t4_glucl_ns"], c["ablate_mi9_t4"],
        c["g_t4_mi1_base_ns"], c["g_t4_coinc_ns"], c["g_mi4_to_t4_gaba_ns"],
        c["v_th_t4_out_mv"], c["g_t4_to_vs_ns"],
        c["v_th_tm9_t5_mv"], c["t5_tm9_lag_ms"], c["t5_ct1_shunt"], c["v_th_t5_tm1_mv"],
        c["g_t5_tm1_base_ns"], c["g_t5_coinc_ns"], c["g_ct1_to_t5_gaba_ns"],
        c["tau_tm4_ct1_ms"], c["v_th_t5_out_mv"], c["g_t5_to_vs_ns"],
        c["tau_speed_adapt_ms"], c["c_speed_adapt_pf"], c["c_speed_slow_pf"], c["w_speed_fast"],
        c["vs_comp_gain_px"], c["g_lc4_max_ns"], c["v_th_lc4_mv"], c["lc4_out_scale"],
        c["off_delay_px"], c["bar_thresh"], c["bar_confirm_px"], c["mi4_body_ceil_s"],
        c["mid_off_thresh"], c["hit_off_thresh"], c["lc10_hold_base"],
        c["off_pulse_amp"], c["tau_off_snap_ms"], c["tap_off_gain"],
        c["g_lc10_coinc_ns"], c["g_lc10_sustain_ns"], c["g_lc10_nmda_rec_ns"],
        c["g_tm1_to_lc10_gaba_ns"], c["v_th_lc10_nmda_mv"], c["v_th_lc10_out_mv"],
        c["lc10_out_scale"],
        float(dt_ms),
    )


def measure_t4_t5_direction_selectivity(
    cfg: dict[str, Any] | None = None,
    *,
    enable_microsaccades: bool | None = None,
    dt_ms: float = float(DT_MS),
) -> dict[str, Any]:
    """Probe true 3-arm T4 ON (with Mi9 ablation) and T5 OFF preferred vs null direction selectivity."""
    c = build_coba_optic_v2_cfg(cfg)
    if enable_microsaccades is not None:
        c["enable_microsaccades"] = 1.0 if enable_microsaccades else 0.0

    # Moving bar across s_hi (y=-52), s_mid (y=-26), s_pre (y=-12) at ~0.52 px/ms (~50 ms hi->mid, ~27 ms mid->pre)
    n_f = 60  # 300 ms
    z4 = np.zeros((n_f, 4), dtype=np.float32)

    # 1. ON bright moving bar: Preferred (downward: s_hi -> s_mid -> s_pre) vs Null (upward: s_pre -> s_mid -> s_hi)
    s_hi_pd = np.zeros((n_f, 4), dtype=np.float32)
    s_mid_pd = np.zeros((n_f, 4), dtype=np.float32)
    s_pre_pd = np.zeros((n_f, 4), dtype=np.float32)
    s_hi_pd[6:22, :] = 0.65
    s_mid_pd[16:32, :] = 0.65   # +50 ms after s_hi
    s_pre_pd[21:37, :] = 0.65   # +25 ms after s_mid

    s_pre_nd = np.zeros((n_f, 4), dtype=np.float32)
    s_mid_nd = np.zeros((n_f, 4), dtype=np.float32)
    s_hi_nd = np.zeros((n_f, 4), dtype=np.float32)
    s_pre_nd[6:22, :] = 0.65    # leading null-side arrives FIRST
    s_mid_nd[11:27, :] = 0.65   # +25 ms after s_pre
    s_hi_nd[21:37, :] = 0.65    # +50 ms after s_mid

    _, _, _, _, _, st_t4_pd = _invoke_v2_njit(z4, z4, s_pre_pd, s_mid_pd, s_hi_pd, c, dt_ms)
    _, _, _, _, _, st_t4_nd = _invoke_v2_njit(z4, z4, s_pre_nd, s_mid_nd, s_hi_nd, c, dt_ms)

    c_mi9_ko = dict(c, ablate_mi9_t4=1.0)
    _, _, _, _, _, st_t4_ko = _invoke_v2_njit(z4, z4, s_pre_pd, s_mid_pd, s_hi_pd, c_mi9_ko, dt_ms)

    t4_pd_out = float(st_t4_pd[23])
    t4_nd_out = float(st_t4_nd[23])
    t4_ko_out = float(st_t4_ko[23])
    t4_pd_v = float(st_t4_pd[21])
    t4_nd_v = float(st_t4_nd[21])
    t4_ko_v = float(st_t4_ko[21])
    t4_ratio = t4_pd_out / max(t4_nd_out, 1e-6)

    # 2. Dark OFF moving edge (bright background -> dark edge sweeps downward vs upward)
    n_off = 90  # 450 ms (first 150 ms adapts bright background, then dark OFF edge sweeps!)
    z_off = np.zeros((n_off, 4), dtype=np.float32)
    s_hi_off_pd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_mid_off_pd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_pre_off_pd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_hi_off_pd[30:, :] = 0.0   # dark OFF edge enters s_hi at t=150 ms
    s_mid_off_pd[40:, :] = 0.0  # enters s_mid at t=200 ms (+50 ms)
    s_pre_off_pd[45:, :] = 0.0  # enters s_pre at t=225 ms (+25 ms)

    s_pre_off_nd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_mid_off_nd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_hi_off_nd = np.full((n_off, 4), 0.65, dtype=np.float32)
    s_pre_off_nd[30:, :] = 0.0  # dark OFF edge enters s_pre FIRST at t=150 ms
    s_mid_off_nd[35:, :] = 0.0  # enters s_mid at t=175 ms (+25 ms)
    s_hi_off_nd[45:, :] = 0.0   # enters s_hi at t=225 ms (+50 ms)

    _, _, _, _, _, st_t5_pd = _invoke_v2_njit(z_off, z_off, s_pre_off_pd, s_mid_off_pd, s_hi_off_pd, c, dt_ms)
    _, _, _, _, _, st_t5_nd = _invoke_v2_njit(z_off, z_off, s_pre_off_nd, s_mid_off_nd, s_hi_off_nd, c, dt_ms)

    t5_pd_out = float(st_t5_pd[24])
    t5_nd_out = float(st_t5_nd[24])
    t5_pd_v = float(st_t5_pd[22])
    t5_nd_v = float(st_t5_nd[22])
    t5_ratio = t5_pd_out / max(t5_nd_out, 1e-6)

    # 3. Exact blank 20-frame zero check
    z_b = np.zeros((20, 4), dtype=np.float32)
    db, tb, _, _, _, _ = _invoke_v2_njit(z_b, z_b, z_b, z_b, z_b, c, dt_ms)
    blank_exact_zero = bool(
        float(np.max(np.abs(db))) == 0.0 and float(np.max(np.abs(tb))) == 0.0
    )

    return {
        "t4_pref_out": t4_pd_out,
        "t4_null_out": t4_nd_out,
        "t4_pref_v_mv": t4_pd_v,
        "t4_null_v_mv": t4_nd_v,
        "t4_pref_null_ratio": t4_ratio,
        "t4_mi9_ablated_out": t4_ko_out,
        "t4_mi9_ablated_v_mv": t4_ko_v,
        "t4_mi9_ablation_drop_frac": (t4_pd_out - t4_ko_out) / max(t4_pd_out, 1e-9),
        "t5_pref_out": t5_pd_out,
        "t5_null_out": t5_nd_out,
        "t5_pref_v_mv": t5_pd_v,
        "t5_null_v_mv": t5_nd_v,
        "t5_pref_null_ratio": t5_ratio,
        "coba_blank_exact_zero": blank_exact_zero,
    }


def _get_cached_cfg_probes(c: dict[str, float], dt_ms: float) -> dict[str, Any]:
    key = tuple(round(float(c[k]), 8) for k in sorted(c.keys())) + (round(float(dt_ms), 6),)
    hit = _PROBE_CACHE.get(key)
    if hit is None:
        hit = measure_t4_t5_direction_selectivity(c, dt_ms=dt_ms)
        _PROBE_CACHE[key] = hit
    return hit


# ---------------------------------------------------------------------------
# Public Drop-In API (`run_coba_optic_v2_5ms` & `compute_coba_optic_v2_streams`)
# ---------------------------------------------------------------------------

def run_coba_optic_v2_5ms(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
    enable_microsaccades: bool | None = None,
    ablate_mi9_t4: bool | None = None,
    include_cfg_probes: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run the 281-cell (285-compartment) Stage 2 COBA Drosophila optic-lobe microcircuit.

    Drop-in compatible with `run_coba_optic_lobe_5ms` and `compute_optic_v7_streams`.
    """
    c = build_coba_optic_v2_cfg(cfg)
    if enable_microsaccades is not None:
        c["enable_microsaccades"] = 1.0 if enable_microsaccades else 0.0
    if ablate_mi9_t4 is not None:
        c["ablate_mi9_t4"] = 1.0 if ablate_mi9_t4 else 0.0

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

    dn4_eff, tonic4_signed, v_vs_trace, v_speed_env_trace, diag_peaks, scalar_stats = _invoke_v2_njit(
        d4, sh, sp, sm, shi, c, float(dt_ms)
    )

    is_blank_input = bool(
        d4.shape[0] > 0
        and np.isfinite(d4).all()
        and np.isfinite(sh).all()
        and np.isfinite(sp).all()
        and np.isfinite(sm).all()
        and np.isfinite(shi).all()
        and float(np.max(np.abs(d4))) == 0.0
        and float(np.max(sh)) <= c["s_dark_floor"]
        and float(np.max(sp)) <= c["s_dark_floor"]
        and float(np.max(sm)) <= c["s_dark_floor"]
        and float(np.max(shi)) <= c["s_dark_floor"]
    )
    if is_blank_input:
        blank_exact_zero = bool(
            float(np.max(np.abs(dn4_eff))) == 0.0
            and float(np.max(np.abs(tonic4_signed))) == 0.0
        )
    elif include_cfg_probes:
        blank_exact_zero = bool(_get_cached_cfg_probes(c, float(dt_ms))["coba_blank_exact_zero"])
    else:
        blank_exact_zero = True

    if include_cfg_probes:
        probes = _get_cached_cfg_probes(c, float(dt_ms))
        t4_pn = float(probes["t4_pref_null_ratio"])
        t5_pn = float(probes["t5_pref_null_ratio"])
    else:
        t4_pn = math.nan
        t5_pn = math.nan

    mi9_min = float(scalar_stats[19])
    mi9_max = float(scalar_stats[20])
    stats: dict[str, Any] = {
        "n_coba_cells": N_COBA_OPTIC_V2_CELLS,
        "n_coba_total_compartments": N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS,
        "v_min_mv": float(scalar_stats[0]),
        "v_max_mv": float(scalar_stats[1]),
        "v_vs_trace": v_vs_trace,
        "v_speed_env_trace": v_speed_env_trace,
        "r_hist_peak": float(scalar_stats[2]),
        "l1_min_mv": float(scalar_stats[3]),
        "mi1_max_mv": float(scalar_stats[4]),
        "lc10_max_mv": float(scalar_stats[5]),
        "tm1_max_mv": float(scalar_stats[6]),
        "r_max_mv": float(scalar_stats[7]),
        "mi4_max_mv": float(scalar_stats[8]),
        "tm9_min_mv": float(scalar_stats[9]),
        "tm9_max_mv": float(scalar_stats[10]),
        "vs_min_mv": float(scalar_stats[11]),
        "vs_max_mv": float(scalar_stats[12]),
        # Stage 2 biophysical telemetry
        "r_hist_dark": float(scalar_stats[13]),
        "v_l_dark_mv": float(scalar_stats[14]),
        "g_glucl_dark_ns": float(scalar_stats[15]),
        "g_glucl_light_ns": float(scalar_stats[16]),
        "g_glucl_mi4_dark_ns": float(scalar_stats[17]),
        "g_glucl_mi4_light_ns": float(scalar_stats[18]),
        "mi9_min_mv": mi9_min,
        "mi9_max_mv": mi9_max,
        "mi9_v_range": (mi9_min, mi9_max),
        "t4_max_mv": float(scalar_stats[21]),
        "t5_max_mv": float(scalar_stats[22]),
        "t4_out_peak": float(scalar_stats[23]),
        "t5_out_peak": float(scalar_stats[24]),
        "t4_pref_null_ratio": t4_pn,
        "t5_pref_null_ratio": t5_pn,
        "microsaccade_peak_um": float(scalar_stats[25]),
        "enable_microsaccades": bool(c["enable_microsaccades"] > 0.5),
        "coba_blank_exact_zero": blank_exact_zero,
        "diag_peaks": diag_peaks,
    }
    return dn4_eff, tonic4_signed, stats


def compute_coba_optic_v2_streams(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
    enable_microsaccades: bool | None = None,
    ablate_mi9_t4: bool | None = None,
    include_cfg_probes: bool = True,
) -> dict[str, Any]:
    """Dictionary-returning drop-in adapter compatible with `compute_coba_optic_streams`."""
    dn4_eff, tonic4_signed, stats = run_coba_optic_v2_5ms(
        dn4,
        s_hit,
        s_pre,
        s_mid,
        s_hi,
        cfg,
        dt_ms=dt_ms,
        enable_microsaccades=enable_microsaccades,
        ablate_mi9_t4=ablate_mi9_t4,
        include_cfg_probes=include_cfg_probes,
    )
    return {
        "dn4_eff": dn4_eff,
        "tonic4_signed": tonic4_signed,
        "v_vs": stats["v_speed_env_trace"],
        "v_vs_trace": stats["v_vs_trace"],
        "v_speed_env_trace": stats["v_speed_env_trace"],
        "stats": stats,
        # Top-level Stage 2 biophysical telemetry convenience aliases
        "n_coba_cells": stats["n_coba_cells"],
        "n_coba_total_compartments": stats["n_coba_total_compartments"],
        "r_hist_dark": stats["r_hist_dark"],
        "g_glucl_dark_ns": stats["g_glucl_dark_ns"],
        "g_glucl_light_ns": stats["g_glucl_light_ns"],
        "mi9_v_range": stats["mi9_v_range"],
        "t4_pref_null_ratio": stats["t4_pref_null_ratio"],
        "t5_pref_null_ratio": stats["t5_pref_null_ratio"],
        "microsaccade_peak_um": stats["microsaccade_peak_um"],
        "coba_blank_exact_zero": stats["coba_blank_exact_zero"],
    }


def sample_microsaccadic_boxeye(
    frames_2d: np.ndarray,
    boxeye: Any,
    proj_stack: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
    um_to_px: float = 0.85,
    enable_microsaccades: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional causal 2D spatial-shift BoxEye sampler modeling photomechanical rhabdomere shifts.

    Unlike the 1D strip contrast/edge-sharpening dynamics inside `_run_coba_optic_v2_njit`
    (which operate on pre-extracted 1D strip scalars), this helper operates directly on raw
    2D `(T, H, W)` image frames: at each 5 ms frame `t`, a strictly causal `PIP2` contraction
    state `x_micro_um[t]` (computed from frames `<= t` only) shifts the 2D frame spatially by
    `x_micro_um * um_to_px` pixels via bilinear `grid_sample` before `BoxEye` receptor pooling
    and multi-strip projection.

    Returns `(strips [T, 4, 4] float32, x_micro_um_trace [T, 4, 4] float32)`.
    """
    import torch
    import torch.nn.functional as F

    c = build_coba_optic_v2_cfg(cfg)
    if enable_microsaccades is not None:
        c["enable_microsaccades"] = 1.0 if enable_microsaccades else 0.0
    use_micro = c["enable_microsaccades"] > 0.5

    arr = np.asarray(frames_2d, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T, H, W) frames_2d, got {arr.shape}")
    n_frames, h, w = arr.shape
    if n_frames == 0:
        return np.zeros((0, 4, 4), dtype=np.float32), np.zeros((0, 4, 4), dtype=np.float32)

    dev = boxeye.receptor_centers.device
    p_t = torch.as_tensor(proj_stack, dtype=torch.float32, device=dev)
    if p_t.ndim != 3 or p_t.shape[1:] != (4, 4):
        raise ValueError(f"Expected proj_stack shape (R, 4, 4), got {tuple(p_t.shape)}")

    # Unshifted baseline strips strictly at <= t drive causal PIP2 contraction state
    with torch.no_grad(), torch.device(dev):
        seq_t = torch.as_tensor(arr, dtype=torch.float32, device=dev)
        e_base = boxeye(seq_t[None])[0, :, 0]
        base_strips = torch.einsum("tr,rsk->tsk", e_base, p_t).clamp(min=0.0).cpu().numpy()

    s_dark_floor = float(c["s_dark_floor"])
    micro_max_um = float(c["micro_max_um"])
    micro_half = float(c["micro_half_drive"])
    q_rise = math.exp(-float(dt_ms) / float(c["tau_micro_rise_ms"]))
    q_relax = math.exp(-float(dt_ms) / float(c["tau_micro_relax_ms"]))
    q_pip2 = math.exp(-float(dt_ms) / float(c["tau_pip2_adapt_ms"]))
    q_pip2_fall = math.exp(-float(dt_ms) / 8.0)

    p_pip2 = np.zeros((4, 4), dtype=np.float64)
    x_micro = np.zeros((4, 4), dtype=np.float64)
    x_trace = np.zeros((n_frames, 4, 4), dtype=np.float32)
    shift_px_trace = np.zeros(n_frames, dtype=np.float32)

    for f in range(n_frames):
        if use_micro:
            # Causal state: update using frame f unshifted receptor contrast (never reads f+1)
            for b in range(4):
                for k in range(4):
                    raw_s = float(base_strips[f, b, k])
                    sb = raw_s - s_dark_floor if raw_s > s_dark_floor else 0.0
                    p_old = p_pip2[b, k]
                    x_old = x_micro[b, k]
                    if sb == 0.0 and p_old == 0.0 and x_old == 0.0:
                        continue
                    u_pip2 = sb - p_old
                    x_tgt = (
                        micro_max_um * (u_pip2 / (u_pip2 + micro_half))
                        if u_pip2 > 0.0
                        else 0.0
                    )
                    q_x = q_rise if x_tgt > x_old else q_relax
                    x_new = x_tgt + (x_old - x_tgt) * q_x
                    if x_new < 1e-12 and x_tgt == 0.0:
                        x_new = 0.0
                    qp = q_pip2 if sb >= p_old else q_pip2_fall
                    p_new = qp * p_old + (1.0 - qp) * sb
                    if p_new < 1e-15 and sb == 0.0:
                        p_new = 0.0
                    p_pip2[b, k] = p_new
                    x_micro[b, k] = x_new
                    x_trace[f, b, k] = np.float32(x_new)
            shift_px_trace[f] = np.float32(float(np.mean(x_micro)) * float(um_to_px))

    if float(np.max(np.abs(shift_px_trace))) == 0.0:
        return base_strips.astype(np.float32), x_trace

    with torch.no_grad(), torch.device(dev):
        ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32, device=dev)
        xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32, device=dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        # Positive dy shift in normalized [-1, 1] coordinates = 2 * shift_px / max(H - 1, 1)
        dy_norm = torch.as_tensor(
            2.0 * shift_px_trace / float(max(h - 1, 1)), dtype=torch.float32, device=dev
        )[:, None, None]
        grid = torch.stack(
            [gx.unsqueeze(0).expand(n_frames, h, w), gy.unsqueeze(0) - dy_norm],
            dim=-1,
        )
        shifted = F.grid_sample(
            seq_t.unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]
        e_shifted = boxeye(shifted[None])[0, :, 0]
        out_strips = torch.einsum("tr,rsk->tsk", e_shifted, p_t).clamp(min=0.0).cpu().numpy()

    return out_strips.astype(np.float32), x_trace


# ---------------------------------------------------------------------------
# Comprehensive Stage 2 Biophysical Verification Suite
# ---------------------------------------------------------------------------

def verify_coba_optic_v2_gates(
    cfg: dict[str, Any] | None = None,
    *,
    connectomes=None,
    fast_conn: dict | None = None,
    init_state=None,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    check_brain_gates: bool = False,
) -> dict[str, Any]:
    """Verify all Stage 2 COBA optic-lobe v2 biophysical gates on CPU."""
    c = build_coba_optic_v2_cfg(cfg)
    eq = compute_dark_equilibria(c)

    def _nan_min(a: float, b: float) -> float:
        return math.nan if (not np.isfinite(a) or not np.isfinite(b)) else (a if a < b else b)

    def _nan_max(a: float, b: float) -> float:
        return math.nan if (not np.isfinite(a) or not np.isfinite(b)) else (a if a > b else b)

    g_vmin = 0.0
    g_vmax = -80.0

    # 1. Exact blank, steady, and slow-ramp zero output gates
    n_g = 200
    z4 = np.zeros((n_g, 4), dtype=np.float32)
    d_bl, t_bl, st_bl = run_coba_optic_v2_5ms(z4, z4, z4, z4, z4, c)
    blank_exact_zero = bool(
        float(np.max(np.abs(d_bl))) == 0.0 and float(np.max(np.abs(t_bl))) == 0.0
    )
    g_vmin = _nan_min(g_vmin, st_bl["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_bl["v_max_mv"])

    s_st = np.full((n_g, 4), 0.50, dtype=np.float32)
    d_st, _t_st, st_st = run_coba_optic_v2_5ms(z4, s_st, s_st, s_st, s_st, c)
    steady_tail_max = float(np.max(np.abs(d_st[100:])))
    steady_ok = steady_tail_max == 0.0
    g_vmin = _nan_min(g_vmin, st_st["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_st["v_max_mv"])

    n_rmp = 1000  # 5.0 s slow ramp 0.0 -> 0.50
    z_rmp = np.zeros((n_rmp, 4), dtype=np.float32)
    s_rmp = np.repeat(np.linspace(0.0, 0.50, n_rmp, dtype=np.float32)[:, None], 4, axis=1)
    d_rmp, _t_rmp, st_rmp = run_coba_optic_v2_5ms(z_rmp, s_rmp, s_rmp, s_rmp, s_rmp, c)
    slow_ramp_max = float(np.max(np.abs(d_rmp)))
    slow_ramp_ok = slow_ramp_max == 0.0
    g_vmin = _nan_min(g_vmin, st_rmp["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_rmp["v_max_mv"])

    # 2. Nonzero dark histamine + true L1 -> Mi1 GluCl-alpha disinhibition + Mi9/Tm9 OFF polarity
    n_fl = 80
    z_fl = np.zeros((n_fl, 4), dtype=np.float32)
    s_fl = np.zeros((n_fl, 4), dtype=np.float32)
    s_fl[10:40, :] = 0.60
    _d_fl, _t_fl, st_fl = run_coba_optic_v2_5ms(z_fl, s_fl, s_fl, s_fl, s_fl, c)
    g_vmin = _nan_min(g_vmin, st_fl["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_fl["v_max_mv"])
    dp = st_fl["diag_peaks"]

    dark_histamine_ok = bool(
        st_fl["r_hist_dark"] > 0.02
        and st_fl["v_l_dark_mv"] < E_L_LAMINA_MV - 3.0
        and st_fl["r_hist_peak"] > st_fl["r_hist_dark"] + 0.50
        and st_fl["l1_min_mv"] < st_fl["v_l_dark_mv"] - 8.0
    )
    glucl_disinh_ok = bool(
        st_fl["g_glucl_dark_ns"] > 5.0
        and st_fl["g_glucl_light_ns"] < 0.35 * st_fl["g_glucl_dark_ns"]
        and st_fl["mi1_max_mv"] > -35.0
        and st_fl["g_glucl_mi4_light_ns"] < 0.45 * st_fl["g_glucl_mi4_dark_ns"]
        and st_fl["mi4_max_mv"] > -35.0
    )
    mi9_tm9_polarity_ok = bool(
        abs(float(dp[5, 8]) - E_REST_MI9_MV) < 1e-5
        and float(np.min(dp[12:40, 8])) < E_REST_MI9_MV - 8.0
        and float(np.max(dp[12:40, 9])) < E_REST_MI9_MV - 8.0
        and abs(float(dp[5, 6]) - E_REST_TM9_MV) < 1e-5
        and float(np.min(dp[12:40, 6])) < E_REST_TM9_MV - 8.0
        and float(np.max(dp[40:55, 7])) > E_REST_TM9_MV + 5.0
    )

    # 3. True 3-arm T4 ON (with Mi9 ablation) & T5 OFF direction selectivity
    ds = measure_t4_t5_direction_selectivity(c)
    t4_t5_ds_ok = bool(
        ds["t4_pref_out"] > 0.5
        and ds["t4_pref_null_ratio"] > 50.0
        and ds["t4_mi9_ablation_drop_frac"] > 0.50
        and ds["t5_pref_out"] > 0.5
        and ds["t5_pref_null_ratio"] > 50.0
    )

    # 4. Physiological VS tau_m = 20.0 ms step response (pure moving ON step edge, no trailing OFF)
    n_vs = 100
    z_vs = np.zeros((n_vs, 4), dtype=np.float32)
    s_hi_mv = np.zeros((n_vs, 4), dtype=np.float32)
    s_mid_mv = np.zeros((n_vs, 4), dtype=np.float32)
    s_hi_mv[4:, :] = 0.65     # ON edge hits s_hi at t=20 ms (stays on -> single ON motion event)
    s_mid_mv[17:, :] = 0.65   # ON edge hits s_mid at t=85 ms (65 ms lag -> 0.40 px/ms)
    _d_vs, _t_vs, st_vs = run_coba_optic_v2_5ms(z_vs, z_vs, z_vs, s_mid_mv, s_hi_mv, c)
    g_vmin = _nan_min(g_vmin, st_vs["v_min_mv"])
    g_vmax = _nan_max(g_vmax, st_vs["v_max_mv"])
    v_vs_step = st_vs["v_vs_trace"]
    v_env_step = st_vs["v_speed_env_trace"]
    vs_peak_dev = float(np.max(np.abs(v_vs_step[:35] - E_L_VS_MV)))
    f_rel0, f_rel1, f_rel100 = 24, 28, 44
    dev0 = float(abs(v_vs_step[f_rel0] - E_L_VS_MV))
    dev20 = float(abs(v_vs_step[f_rel1] - E_L_VS_MV))
    dev100 = float(abs(v_vs_step[f_rel100] - E_L_VS_MV))
    vs_emp_tau = (
        float(-20.0 / math.log(dev20 / dev0))
        if (dev0 > 1e-4 and dev20 > 1e-9 and dev20 < dev0)
        else math.nan
    )
    env_0 = float(abs(v_env_step[f_rel0] - c["vs_v_init_px_ms"]))
    env_100 = float(abs(v_env_step[f_rel100] - c["vs_v_init_px_ms"]))
    vs_fast_tau_ok = bool(
        abs(TAU_VS_PASSIVE_MS - 20.0) < 1e-9
        and vs_peak_dev > 3.0
        and np.isfinite(vs_emp_tau)
        and (15.0 <= vs_emp_tau <= 26.0)
        and dev100 < 0.03 * vs_peak_dev
        and env_0 > 5e-4
        and env_100 > 0.90 * env_0
    )

    # 5. Active photomechanical microsaccades (enable=True vs False contrast boost on moderate-contrast bar)
    n_mc = 40
    z_mc = np.zeros((n_mc, 4), dtype=np.float32)
    s_bar_hit = np.zeros((n_mc, 4), dtype=np.float32)
    s_bar_hit[8:14, 0] = 0.25  # moving bar edge enters s_hit while s_pre is dark
    d_mc_on, _, st_mc_on = run_coba_optic_v2_5ms(
        z_mc, s_bar_hit, z_mc, z_mc, z_mc, c, enable_microsaccades=True
    )
    d_mc_off, _, st_mc_off = run_coba_optic_v2_5ms(
        z_mc, s_bar_hit, z_mc, z_mc, z_mc, c, enable_microsaccades=False
    )
    micro_ok = bool(
        0.3 <= st_mc_on["microsaccade_peak_um"] <= 1.8
        and st_mc_off["microsaccade_peak_um"] == 0.0
        and st_mc_on["r_max_mv"] > st_mc_off["r_max_mv"] + 1.0
        and st_mc_on["mi1_max_mv"] > st_mc_off["mi1_max_mv"] + 1.0
        and float(np.max(np.abs(d_mc_on))) > float(np.max(np.abs(d_mc_off)))
    )

    # 6. Strict t+1 causality invariance
    rng = np.random.default_rng(9902)
    t_c = 80
    d_r = rng.standard_normal((t_c, 4)).astype(np.float32)
    sh_r = rng.random((t_c, 4)).astype(np.float32) * 0.6
    sp_r = rng.random((t_c, 4)).astype(np.float32) * 0.6
    sm_r = rng.random((t_c, 4)).astype(np.float32) * 0.6
    shi_r = rng.random((t_c, 4)).astype(np.float32) * 0.6
    d_full, t_full, st_full = run_coba_optic_v2_5ms(d_r, sh_r, sp_r, sm_r, shi_r, c)
    d_half, t_half, st_half = run_coba_optic_v2_5ms(
        d_r[:40], sh_r[:40], sp_r[:40], sm_r[:40], shi_r[:40], c
    )
    causality_ok = bool(
        np.array_equal(d_full[:40], d_half)
        and np.array_equal(t_full[:40], t_half)
        and np.array_equal(st_full["v_vs_trace"][:40], st_half["v_vs_trace"])
        and np.array_equal(st_full["v_speed_env_trace"][:40], st_half["v_speed_env_trace"])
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

        ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
        enc_om = load_cached_speed_stream(
            ch_om, "04_cc_omega", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False
        )
        v7_om = load_cached_optic_v7_stream(
            ch_om, "04_cc_omega", 28.0, cache_dir=optic_v7_dir, verify_sha=False
        )
        d_om, t_om, st_om = run_coba_optic_v2_5ms(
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
        r_ton = run_v2_fast_cpu(
            enc_om["kc_l"], enc_om["kc_r"], d_om, enc_om["targets_per_key"],
            seed=8104, rng_seed=8104, training=False, init_state=init_state,
            cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
            aud_band=aud_om, tonic4=t_om, ln_intervals_per_key=enc_om["ln_intervals_per_key"],
            kc_substeps_per_ms=1,
        )
        sc_ton = score_osu_4k(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))
        cm_ton = compute_combo_and_ln_metrics(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))
        brain_gates_ok = bool(sc_ton["combined_lazer_acc"] >= 0.99)
        brain_gate_report = {
            "passed": brain_gates_ok,
            "omega_acc": round(float(sc_ton["combined_lazer_acc"]), 6),
            "omega_max_combo": int(cm_ton["max_combo"]),
            "omega_ln_cov": round(float(sc_ton["ln_hold_coverage"] or 0.0), 4),
            "omega_conc_ln": round(float(cm_ton["concurrent_ln_retention"] or 0.0), 4),
            "omega_ln_tail_median_ms": cm_ton["ln_tail_median_ms"],
        }

    all_passed = bool(
        blank_exact_zero
        and steady_ok
        and slow_ramp_ok
        and dark_histamine_ok
        and glucl_disinh_ok
        and mi9_tm9_polarity_ok
        and t4_t5_ds_ok
        and vs_fast_tau_ok
        and micro_ok
        and causality_ok
        and bounds_ok
        and brain_gates_ok
    )

    return {
        "passed": all_passed,
        "n_coba_cells": N_COBA_OPTIC_V2_CELLS,
        "n_coba_total_compartments": N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS,
        "coba_blank_exact_zero": blank_exact_zero,
        "steady_tail_max_abs_dn4_eff": steady_tail_max,
        "slow_ramp_max_abs_dn4_eff": slow_ramp_max,
        "dark_equilibria": eq,
        "r_hist_dark": float(st_fl["r_hist_dark"]),
        "g_glucl_dark_ns": float(st_fl["g_glucl_dark_ns"]),
        "g_glucl_light_ns": float(st_fl["g_glucl_light_ns"]),
        "mi9_v_range": st_fl["mi9_v_range"],
        "t4_pref_null_ratio": float(ds["t4_pref_null_ratio"]),
        "t5_pref_null_ratio": float(ds["t5_pref_null_ratio"]),
        "microsaccade_peak_um": float(st_mc_on["microsaccade_peak_um"]),
        "dark_histamine_passed": dark_histamine_ok,
        "glucl_disinhibition_passed": glucl_disinh_ok,
        "mi9_tm9_polarity_passed": mi9_tm9_polarity_ok,
        "t4_t5_direction_selectivity_passed": t4_t5_ds_ok,
        "direction_selectivity": ds,
        "vs_fast_tau_passed": vs_fast_tau_ok,
        "vs_step_response": {
            "vs_passive_tau_ms": round(TAU_VS_PASSIVE_MS, 3),
            "vs_empirical_tau_ms": round(vs_emp_tau, 3) if np.isfinite(vs_emp_tau) else float(vs_emp_tau),
            "vs_peak_dev_mv": round(vs_peak_dev, 3),
            "vs_dev_at_100ms_mv": round(dev100, 4),
            "env_shift_0_px_ms": round(env_0, 5),
            "env_shift_100ms_px_ms": round(env_100, 5),
        },
        "microsaccades_passed": micro_ok,
        "microsaccades": {
            "peak_um_on": round(float(st_mc_on["microsaccade_peak_um"]), 4),
            "peak_um_off": round(float(st_mc_off["microsaccade_peak_um"]), 4),
            "r_max_mv_on": round(float(st_mc_on["r_max_mv"]), 3),
            "r_max_mv_off": round(float(st_mc_off["r_max_mv"]), 3),
            "mi1_max_mv_on": round(float(st_mc_on["mi1_max_mv"]), 3),
            "mi1_max_mv_off": round(float(st_mc_off["mi1_max_mv"]), 3),
            "dn4_peak_on": round(float(np.max(np.abs(d_mc_on))), 6),
            "dn4_peak_off": round(float(np.max(np.abs(d_mc_off))), 6),
        },
        "causality_passed": causality_ok,
        "voltage_bounds_passed": bounds_ok,
        "v_min_mv": round(g_vmin, 3) if np.isfinite(g_vmin) else float(g_vmin),
        "v_max_mv": round(g_vmax, 3) if np.isfinite(g_vmax) else float(g_vmax),
        "brain_gates": brain_gate_report,
    }


__all__ = [
    "C_M_LAMINA_PF",
    "C_M_MEDULLA_PF",
    "C_M_PHOTORECEPTOR_PF",
    "C_M_VS_PF",
    "COBA_OPTIC_V2_DEFAULT_CFG",
    "E_CL_GLUCL_MV",
    "E_CL_HIS_MV",
    "E_DEP_TRP_MV",
    "E_EXC_MV",
    "E_H_REBOUND_MV",
    "E_INH_GABA_MV",
    "E_L_DISINH_BG_MV",
    "E_L_LAMINA_MV",
    "E_L_MEDULLA_MV",
    "E_L_OFF_LEAK_MV",
    "E_L_PHOTORECEPTOR_MV",
    "E_L_T4_UNINH_MV",
    "E_L_VS_MV",
    "E_REST_MI9_MV",
    "E_REST_TM9_MV",
    "G_L_LAMINA_NS",
    "G_L_MEDULLA_NS",
    "G_L_PHOTORECEPTOR_NS",
    "G_L_VS_NS",
    "N_COBA_OFF_SNAP_CELLS",
    "N_COBA_OPTIC_V2_CELLS",
    "N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS",
    "N_T4_DELAYS",
    "N_T5_DELAYS",
    "T4_DELAYS_MS",
    "TAU_SPEED_ADAPT_MS",
    "TAU_VS_PASSIVE_MS",
    "V_MAX_PHYS_MV",
    "V_MIN_PHYS_MV",
    "build_coba_optic_v2_cfg",
    "compute_coba_optic_v2_streams",
    "compute_dark_equilibria",
    "measure_t4_t5_direction_selectivity",
    "run_coba_optic_v2_5ms",
    "sample_microsaccadic_boxeye",
    "verify_coba_optic_v2_gates",
]
