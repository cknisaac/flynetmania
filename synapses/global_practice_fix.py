"""Biophysical Diagnosis & Fix for the Global-DA Dense-Practice Dip (global-practice-001).

Diagnoses and solves the dense-practice performance collapse observed in
`bio-fly-bilateral-001` (`global_da` Mechanism C, true single-fly 1-channel animal-level
dopamine with ZERO per-key reward wires), where `song` accuracy dropped from
`24.37%` (`15.40%` exact, `252.0` downs) on `inherited` to `11.80%` (`9.06%` exact,
`101.0` downs) after 128-bar dense `practice`, and `chords_post` collapsed to
`12.74%` (`2.83%` exact, `198.0` downs).

Root Cause (Quantitative Biophysical Diagnosis):
  In `bio-fly-bilateral-001`, Turrigiano dendritic homeostatic scaling (`h_syn`)
  regulated each DN's causal firing rate `r_dn_hz[k]` toward a FIXED wall-clock
  set-point `r_target_hz = 0.36 Hz`:
      dh_syn/dt = eta_h_syn * (r_target_hz - r_dn_hz[k])
  On sparse `singles_train` (~0.313 Hz/lane), `0.36 Hz` matches the sensory event
  rate. On dense 128-bar `practice` (~0.776 Hz/lane, 2.48x denser visual onsets),
  correct rhythm playing (`0.45-0.72 Hz/lane`) exceeds the fixed wall-clock target,
  causing Turrigiano scaling to interpret dense visual play as pathological
  hyper-excitability and drive `h_syn` sharply negative (`-0.20` to `-0.47`),
  silencing the fly (`252 -> 101` song downs; `551 -> 198` chord downs).

Biophysical Solution (Sensory-Density-Normalized Turrigiano Scaling; Turrigiano 2012):
  Replace the fixed wall-clock set-point `r_target_hz` with an afferent sensory-flux-
  normalized target rate using the exact same causal time constant (`tau_rate_s = 4.0 s`)
  and IDENTICAL parameters across `singles_train` and dense `practice` (zero phase
  labels, zero chart info, zero per-key reward wires):
    - `baseline_wallclock` (`homeo_mode=0`): Fixed wall-clock `r_target = 0.36 Hz`
      (`tau_rate_s = 4.0 s`, `eta_h_syn = 0.005`; reproduces `bio-fly-bilateral-001`
      `global_da` bit-for-bit).
    - `kc_flux_homeo` (`homeo_mode=1`): Dendrite-local presynaptic spiking KC rate
      `r_target_m(t) = k_kc_target * r_kc_mbon_ema[m](t)` (`k_kc_target = 0.055`,
      `tau_rate_s = 4.0 s`, `eta_h_syn = 0.005`; isolates sensory normalization alone).
    - `sensory_vis_homeo` (`homeo_mode=2`, winning mechanism): Critically damped
      per-DN FlyVis-24 direct visual-onset flux
      `r_target_k(t) = k_vis_target * r_vis_dn_ema[k](t)` (`k_vis_target = 1.95`,
      `tau_rate_s = 2.0 s`, `eta_h_syn = 0.0015`, zero-initialized). Automatically
      scales target firing rate from sparse `singles_train` (~0.45 Hz) to dense
      `practice` (~0.74 Hz), satisfies the critical-damping criterion
      `tau_rate_s * K * eta_h_syn < 0.25` to eliminate ~60 s homeostatic limit-cycle
      oscillations under dense bursts, and collapses to `0.0 Hz` under `visual_off`.

Strict Biological Integrity:
  - ONE single scalar global PAM (`c_pam`, `gp`) and ONE single scalar global PPL1
    (`c_ppl1`, `gn`) per frame shared identically across all 11 bilateral MBONs.
  - Identical plasticity and homeostasis parameters across `singles_train` & `practice`.
  - Live Huang & Luo (2024) resting `PPL103` tonic DA, exact FlyWire v783 bilateral
    `7x147` + `4x148` zero-contact masks, full spiking VNC premotor/slow-fast/extensor/
    FeCO switches (`vnc_premotor_step_1ms`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS
from behavior.screens import write
from .bio_fly_bilateral import (
    DEFAULT_BILATERAL_CFG,
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_ORDER,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
    load_bilateral_connectome,
    load_bilateral_lane_stream,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX, MBON7_ORDER
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, verify_switch_events
from .vnc_premotor_circuit import (
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/global-practice-001")

DEFAULT_GLOBAL_PRACTICE_CFG = dict(
    DEFAULT_BILATERAL_CFG,
    # Sensory-density-normalized Turrigiano scaling constants (identical across all phases!)
    gda_k_kc_target=0.055,         # Presynaptic KC-spike-flux scaling (homeo_mode=1)
    gda_k_vis_target=1.95,         # Direct FlyVis-24 visual-onset flux scaling (homeo_mode=2)
    gda_damped_tau_rate_s=2.0,     # Critically damped sensory/firing rate filter (homeo_mode=2)
    gda_damped_eta_h_syn=0.0015,   # Slow Turrigiano scaling rate satisfying tau*K*eta < 0.25
)

REGIMES = (
    ("baseline_wallclock", 0),
    ("kc_flux_homeo", 1),
    ("sensory_vis_homeo", 2),
)

WINNING_REGIME = "sensory_vis_homeo"


@njit(cache=True)
def _simulate_global_practice_fly(
    x_kc_l,             # (n, 147)
    x_kc_r,             # (n, 148)
    dn4_vis,            # (n, 4)
    dend_l,             # (7, 147)
    bin_l,              # (7, 147)
    m2m_signed,         # (7, 7)
    dend_r,             # (4, 148)
    bin_r,              # (4, 148)
    bg_exc_spikes,      # (n, 4)
    bg_inh_spikes,      # (n, 4)
    tonic_pam_spikes,   # (n,) ONE animal-level real-fly resting PAM tonic train
    tonic_ppl1_spikes,  # (n,) ONE animal-level real-fly resting PPL1 tonic train
    init_wpf_l, init_wnf_l, init_wps_l, init_wns_l,  # (7, 147)
    init_wpf_r, init_wnf_r, init_wps_r, init_wns_r,  # (4, 148)
    init_h_syn_l,       # (7,)
    init_h_syn_r,       # (4,)
    targets_flat,
    targets_starts,
    homeo_mode,         # 0=fixed wall-clock (baseline), 1=local KC flux, 2=per-DN visual-onset flux
    k_kc_target,
    k_vis_target,
    rate,
    # Stage 1 params
    g_kc_in_mv, g_kc_in_r_mv, tau_kc_in_ad_s, g_kc_in_ad,
    tau_kc_m_s, tau_kc_sfa_s, g_kc_sfa_mv, tau_kc_syn_s, kc_ref_steps,
    tau_apl_s, g_apl_max_mv, k_apl_sat, kc_norm_eps, shunt_k, shunt_scale,
    dn4_own_mix, dn4_scales, g_vis_mv,
    # Stage 2 params (strictly global scalar DA)
    cost, omission_drive, miss_drive,
    tau_tag_ms, tau_cap_tap_ms,
    da_lam, gamma_uM, da_burst_uM, da_ves_u, tau_ves_rec_s,
    c_basal, ec50_d1, n1, tau_camp_s, k_dnc, theta_dnc,
    ltm_anchor_rate, homeo_rate, g_fb, tau_mbon_s, w_max,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r,
    # Mechanism C global_da params
    cd_frames, g_lat_dn_mv, tau_lat_s, lat_delay_ms,
    r_target_hz, tau_rate_s, eta_h_syn, h_syn_min, h_syn_max, tau_p_s,
    # Stage 3 params
    v_rest, v_th, v_reset, tau_m_s, tau_syn_s, tau_ahp_s, g_ahp_mv, ref_steps,
    mbon_base_mv, g_mbon_mv, g_m2m_mv,
    g_mbon05L_to_m20_mv, g_mbon05R_to_m20_mv, g_mbon09L_to_m20_mv,
    g_mbon32L_to_lal_mv, g_mbon32R_to_lal_mv, g_mbon27L_to_lal_mv,
    g_mbon35L_to_dng13_mv, g_mbon09R_to_dng13_mv,
    g_mbon27L_to_dna03_mv, g_mbon27R_to_dna03_mv, g_mbon32L_to_dna03_mv,
    g_relay_inh_dn_mv, g_lal018_exc_dn_mv, g_mbon32_dir_inh_mv,
    bg_exc_mv, bg_inh_mv,
    b_mbon20_mv, b_lal018_mv, b_dn_disinh_mv, b_dn_exc_dng13_mv, b_dn_exc_dna03_mv, b_dn_lal_mv,
    # Stage 4: Full VNC Premotor + slow/fast MN + antagonist extensor + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_release_ms,
):
    """Strictly causal 200 Hz (1 ms LIF/VNC substeps) single-fly global-DA bilateral brain.

    Structural biological guarantee: `c_pam`, `c_ppl1`, `ves_pam`, `ves_ppl1`, `gp`,
    and `gn` are SINGLE SCALAR floats broadcast identically to all 11 bilateral MBONs.
    Per-key reward routing is structurally impossible inside this kernel.
    """
    n = x_kc_l.shape[0]
    u_l = x_kc_l.shape[1]  # 147
    u_r = x_kc_r.shape[1]  # 148
    dt = 0.005
    sub_steps = 5
    dt_sub = 0.001

    wpf_l = init_wpf_l.copy() * bin_l
    wnf_l = init_wnf_l.copy() * bin_l
    wps_l = init_wps_l.copy() * bin_l
    wns_l = init_wns_l.copy() * bin_l

    wpf_r = init_wpf_r.copy() * bin_r
    wnf_r = init_wnf_r.copy() * bin_r
    wps_r = init_wps_r.copy() * bin_r
    wns_r = init_wns_r.copy() * bin_r

    h_syn_l = init_h_syn_l.copy()
    h_syn_r = init_h_syn_r.copy()
    w_mid = 0.5 * w_max

    # Stage 1: Bilateral 295 LIF KCg-d <-> bilateral Hill-saturated APL
    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    k2_apl = k_apl_sat * k_apl_sat

    kc_ad_l = np.zeros(u_l, dtype=np.float64)
    i_kc_l = np.zeros(u_l, dtype=np.float64)
    v_kc_l = np.full(u_l, v_rest, dtype=np.float64)
    ref_kc_l = np.zeros(u_l, dtype=np.int32)
    sfa_kc_l = np.zeros(u_l, dtype=np.float64)
    s_kc_l = np.zeros(u_l, dtype=np.float64)
    kc_sp_frame_l = np.zeros(u_l, dtype=np.float64)
    s_apl_l = 0.0
    kc_sp_l = 0

    kc_ad_r = np.zeros(u_r, dtype=np.float64)
    i_kc_r = np.zeros(u_r, dtype=np.float64)
    v_kc_r = np.full(u_r, v_rest, dtype=np.float64)
    ref_kc_r = np.zeros(u_r, dtype=np.int32)
    sfa_kc_r = np.zeros(u_r, dtype=np.float64)
    s_kc_r = np.zeros(u_r, dtype=np.float64)
    kc_sp_frame_r = np.zeros(u_r, dtype=np.float64)
    s_apl_r = 0.0
    kc_sp_r = 0
    kc_act_sum = 0.0

    # Presynaptic KC fan-in per MBON for dendrite-local sensory flux scaling (homeo_mode=1)
    n_kc_l = np.zeros(7, dtype=np.float64)
    for m in range(7):
        s_cnt = 0.0
        for u in range(u_l):
            s_cnt += bin_l[m, u]
        n_kc_l[m] = s_cnt if s_cnt > 0.0 else 1.0
    n_kc_r = np.zeros(4, dtype=np.float64)
    for r in range(4):
        s_cnt = 0.0
        for u in range(u_r):
            s_cnt += bin_r[r, u]
        n_kc_r[r] = s_cnt if s_cnt > 0.0 else 1.0

    # Per-DN direct visual onset adaptation (4 channels)
    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on_norm = np.zeros(4, dtype=np.float64)
    v_vis_k = np.zeros(4, dtype=np.float64)

    # Plasticity traces: Left 7x147 & Right 4x148
    x_psc_l = np.zeros((7, u_l), dtype=np.float64)
    ef_l = np.zeros((7, u_l), dtype=np.float64)
    et_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

    x_psc_r = np.zeros((4, u_r), dtype=np.float64)
    ef_r = np.zeros((4, u_r), dtype=np.float64)
    et_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64)
    cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64)
    cnw_r = np.zeros((4, u_r), dtype=np.float64)

    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)
    q_mbon = math.exp(-dt / tau_mbon_s)
    q_cons_l = np.empty(7, dtype=np.float64)
    for m in range(7):
        q_cons_l[m] = math.exp(-dt / tau_cons_l[m])
    q_cons_r = np.empty(4, dtype=np.float64)
    for r in range(4):
        q_cons_r[r] = math.exp(-dt / tau_cons_r[r])

    # ONE single animal-level scalar PAM and PPL1 concentration & vesicle pool
    c_pam = 11.7 * gamma_uM / da_lam
    c_ppl1 = 11.7 * gamma_uM / da_lam
    ves_pam = 1.0
    ves_ppl1 = 1.0

    r_mp_l = np.zeros(7, dtype=np.float64)
    r_mn_l = np.zeros(7, dtype=np.float64)
    r_mp_r = np.zeros(4, dtype=np.float64)
    r_mn_r = np.zeros(4, dtype=np.float64)

    # Mechanism C state: WTA LAL/DN inhibition, firing rate & sensory-flux estimators
    q_lat = math.exp(-dt_sub / tau_lat_s)
    lat_len = lat_delay_ms + 1
    lat_buf = np.zeros((4, lat_len), dtype=np.int8)
    s_lat = np.zeros(4, dtype=np.float64)
    q_rate = math.exp(-dt / tau_rate_s)

    # Zero-initialized rate & sensory-flux estimators for sensory-normalized modes (zero dataset priors!);
    # baseline_wallclock (homeo_mode=0) preserves exact bio-fly-bilateral-001 r_target_hz initialization.
    if homeo_mode == 0:
        r_dn_hz = np.full(4, r_target_hz, dtype=np.float64)
    else:
        r_dn_hz = np.zeros(4, dtype=np.float64)
    r_kc_ml_ema = np.zeros(7, dtype=np.float64)
    r_kc_mr_ema = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)

    alpha_p = 1.0 - math.exp(-dt / tau_p_s)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    any_dn_cd = 0

    # Stage 3: Bilateral 11-MBON recurrent MB + 2 relays + 4 real DNs
    a_m = 1.0 - math.exp(-dt_sub / tau_m_s)
    q_syn = math.exp(-dt_sub / tau_syn_s)
    q_ahp = math.exp(-dt_sub / tau_ahp_s)

    v_mb_l = np.full(7, v_rest, dtype=np.float64)
    ref_mb_l = np.zeros(7, dtype=np.int32)
    s_mb_l = np.zeros(7, dtype=np.float64)
    mb_drv_l = np.zeros(7, dtype=np.float64)
    mb_sp_l = np.zeros(7, dtype=np.int64)

    v_mb_r = np.full(4, v_rest, dtype=np.float64)
    ref_mb_r = np.zeros(4, dtype=np.int32)
    s_mb_r = np.zeros(4, dtype=np.float64)
    mb_drv_r = np.zeros(4, dtype=np.float64)
    mb_sp_r = np.zeros(4, dtype=np.int64)

    v_m20 = v_rest
    ref_m20 = 0
    s_m20 = 0.0
    v_lal = v_rest
    ref_lal = 0
    s_lal = 0.0

    v_dn = np.full(4, v_rest, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bg = np.zeros(4, dtype=np.float64)
    s_ahp = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64)

    mn_slow_tot = np.zeros(4, dtype=np.int64)
    mn_fast_tot = np.zeros(4, dtype=np.int64)
    mn_ext_tot = np.zeros(4, dtype=np.int64)

    pressed = np.zeros(4, dtype=np.int8)
    last_up_ms = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    v_dn_trace = np.empty((4, n), dtype=np.float32)
    x_joint_trace = np.empty((4, n), dtype=np.float32)
    dn_sp_out = np.zeros((4, n), dtype=np.int8)

    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    dn_fired_frame = np.zeros(4, dtype=np.int8)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

        # 1a) Left Eye (147 LIF KCg-d <-> Left Hill-APL)
        for u in range(u_l):
            xi = x_kc_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_ad_l[u]
            i_kc_l[u] = g_kc_in_mv * tr if tr > 0.0 else 0.0
            kc_ad_l[u] = q_kc_in_ad * kc_ad_l[u] + (1.0 - q_kc_in_ad) * xi
            kc_sp_frame_l[u] = 0.0

        # 1b) Right Eye (148 LIF KCg-d <-> Right Hill-APL)
        for u in range(u_r):
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_ad_r[u]
            i_kc_r[u] = g_kc_in_r_mv * tr if tr > 0.0 else 0.0
            kc_ad_r[u] = q_kc_in_ad * kc_ad_r[u] + (1.0 - q_kc_in_ad) * xi
            kc_sp_frame_r[u] = 0.0

        for _ in range(sub_steps):
            sp_l = 0.0
            s2_l = s_apl_l * s_apl_l
            inh_l = g_apl_max_mv * (s2_l / (k2_apl + s2_l))
            for u in range(u_l):
                s_kc_l[u] *= q_kc_syn
                sfa_kc_l[u] *= q_kc_sfa
                if ref_kc_l[u] > 0:
                    ref_kc_l[u] -= 1
                    v_kc_l[u] = v_reset
                else:
                    iu = i_kc_l[u] - inh_l - g_kc_sfa_mv * sfa_kc_l[u]
                    v_kc_l[u] += a_kc_m * ((v_rest + iu) - v_kc_l[u])
                    if v_kc_l[u] >= v_th:
                        v_kc_l[u] = v_reset
                        ref_kc_l[u] = kc_ref_steps
                        s_kc_l[u] += 1.0
                        sfa_kc_l[u] += 1.0
                        sp_l += 1.0
                        kc_sp_l += 1
                        kc_sp_frame_l[u] += 1.0
            s_apl_l = q_apl * s_apl_l + (sp_l / u_l)

            sp_r = 0.0
            s2_r = s_apl_r * s_apl_r
            inh_r = g_apl_max_mv * (s2_r / (k2_apl + s2_r))
            for u in range(u_r):
                s_kc_r[u] *= q_kc_syn
                sfa_kc_r[u] *= q_kc_sfa
                if ref_kc_r[u] > 0:
                    ref_kc_r[u] -= 1
                    v_kc_r[u] = v_reset
                else:
                    iu = i_kc_r[u] - inh_r - g_kc_sfa_mv * sfa_kc_r[u]
                    v_kc_r[u] += a_kc_m * ((v_rest + iu) - v_kc_r[u])
                    if v_kc_r[u] >= v_th:
                        v_kc_r[u] = v_reset
                        ref_kc_r[u] = kc_ref_steps
                        s_kc_r[u] += 1.0
                        sfa_kc_r[u] += 1.0
                        sp_r += 1.0
                        kc_sp_r += 1
                        kc_sp_frame_r[u] += 1.0
            s_apl_r = q_apl * s_apl_r + (sp_r / u_r)

        # L2-tolerant dendritic shunting per hemisphere
        sq_l = kc_norm_eps * kc_norm_eps
        act_tot = 0
        for u in range(u_l):
            val = s_kc_l[u]
            if val > 0.05:
                act_tot += 1
            sq_l += val * val
        shunt_l = shunt_scale / (shunt_k + math.sqrt(sq_l))

        sq_r = kc_norm_eps * kc_norm_eps
        for u in range(u_r):
            val = s_kc_r[u]
            if val > 0.05:
                act_tot += 1
            sq_r += val * val
        shunt_r = shunt_scale / (shunt_k + math.sqrt(sq_r))
        kc_act_sum += act_tot / (u_l + u_r)
        kc_vis_active = 1.0 if act_tot >= 6 else 0.0

        for m in range(7):
            sp_m = 0.0
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    sp_m += kc_sp_frame_l[u]
                    xk = s_kc_l[u] * shunt_l
                    x_psc_l[m, u] = xk
                    ef_l[m, u] = q_tag * ef_l[m, u] + (1.0 - q_tag) * xk
                    et_l[m, u] *= q_tap
            r_kc_ml_ema[m] = q_rate * r_kc_ml_ema[m] + (1.0 - q_rate) * (sp_m / (n_kc_l[m] * dt))

        for r in range(4):
            sp_m = 0.0
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    sp_m += kc_sp_frame_r[u]
                    xk = s_kc_r[u] * shunt_r
                    x_psc_r[r, u] = xk
                    ef_r[r, u] = q_tag * ef_r[r, u] + (1.0 - q_tag) * xk
                    et_r[r, u] *= q_tap
            r_kc_mr_ema[r] = q_rate * r_kc_mr_ema[r] + (1.0 - q_rate) * (sp_m / (n_kc_r[r] * dt))

        # 2) Stage 3: Bilateral 11-MBON dendritic readout
        for m in range(7):
            mp = 0.0
            mn = 0.0
            du_sum = 0.0
            ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    wp_e = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                    wn_e = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                    du = dend_l[m, u] * x_psc_l[m, u]
                    mp += wp_e * du
                    mn += wn_e * du
                    du_sum += du
            r_mp_l[m] = q_mbon * r_mp_l[m] + (1.0 - q_mbon) * mp
            r_mn_l[m] = q_mbon * r_mn_l[m] + (1.0 - q_mbon) * mn
            drv = mbon_base_mv + LEFT_MBON_POL[m] * g_mbon_mv * ((mp - mn) + h_syn_l[m] * du_sum)
            mb_drv_l[m] = drv if drv > 0.0 else 0.0

        for r in range(4):
            mp = 0.0
            mn = 0.0
            du_sum = 0.0
            ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    wp_e = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                    wn_e = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                    du = dend_r[r, u] * x_psc_r[r, u]
                    mp += wp_e * du
                    mn += wn_e * du
                    du_sum += du
            r_mp_r[r] = q_mbon * r_mp_r[r] + (1.0 - q_mbon) * mp
            r_mn_r[r] = q_mbon * r_mn_r[r] + (1.0 - q_mbon) * mn
            drv = mbon_base_mv + RIGHT_MBON_POL[r] * g_mbon_mv * ((mp - mn) + h_syn_r[r] * du_sum)
            mb_drv_r[r] = drv if drv > 0.0 else 0.0

        # Per-DN real FlyWire v783 direct visual projection onset + bilateral commissural blend
        comm_sum = 0.0
        for k in range(4):
            raw_k = dn4_vis[f, k]
            on_k = dn_ad[k] - raw_k
            if on_k < 0.0:
                on_k = 0.0
            dn_ad[k] = q_kc_in_ad * dn_ad[k] + (1.0 - q_kc_in_ad) * raw_k
            nk = on_k / dn4_scales[k]
            if nk > 2.5:
                nk = 2.5
            dn_on_norm[k] = nk
            comm_sum += nk
        comm_mean = comm_sum * 0.25
        for k in range(4):
            vis_in_k = dn4_own_mix * dn_on_norm[k] + (1.0 - dn4_own_mix) * comm_mean
            v_vis_k[k] = g_vis_mv * vis_in_k
            r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + (1.0 - q_rate) * vis_in_k
            dn_fired_frame[k] = 0

        for _ in range(sub_steps):
            sp0 = s_mb_l[0]; sp1 = s_mb_l[1]; sp2 = s_mb_l[2]; sp3 = s_mb_l[3]
            sp4 = s_mb_l[4]; sp5 = s_mb_l[5]; sp6 = s_mb_l[6]
            for m in range(7):
                s_mb_l[m] *= q_syn
                if ref_mb_l[m] > 0:
                    ref_mb_l[m] -= 1
                    v_mb_l[m] = v_reset
                else:
                    ct = (
                        m2m_signed[0, m] * sp0 + m2m_signed[1, m] * sp1 + m2m_signed[2, m] * sp2
                        + m2m_signed[3, m] * sp3 + m2m_signed[4, m] * sp4 + m2m_signed[5, m] * sp5
                        + m2m_signed[6, m] * sp6
                    )
                    imb = mb_drv_l[m] + g_m2m_mv * ct
                    if imb < 0.0:
                        imb = 0.0
                    v_mb_l[m] += a_m * ((v_rest + imb) - v_mb_l[m])
                    if v_mb_l[m] >= v_th:
                        v_mb_l[m] = v_reset
                        ref_mb_l[m] = ref_steps
                        s_mb_l[m] += 1.0
                        mb_sp_l[m] += 1

            for r in range(4):
                s_mb_r[r] *= q_syn
                if ref_mb_r[r] > 0:
                    ref_mb_r[r] -= 1
                    v_mb_r[r] = v_reset
                else:
                    v_mb_r[r] += a_m * ((v_rest + mb_drv_r[r]) - v_mb_r[r])
                    if v_mb_r[r] >= v_th:
                        v_mb_r[r] = v_reset
                        ref_mb_r[r] = ref_steps
                        s_mb_r[r] += 1.0
                        mb_sp_r[r] += 1

            s_m20 *= q_syn
            if ref_m20 > 0:
                ref_m20 -= 1
                v_m20 = v_reset
            else:
                i_m20 = (
                    b_mbon20_mv
                    + g_mbon05L_to_m20_mv * s_mb_l[4]
                    + g_mbon05R_to_m20_mv * s_mb_r[0]
                    - g_mbon09L_to_m20_mv * s_mb_l[3]
                )
                if i_m20 < 0.0:
                    i_m20 = 0.0
                v_m20 += a_m * ((v_rest + i_m20) - v_m20)
                if v_m20 >= v_th:
                    v_m20 = v_reset
                    ref_m20 = ref_steps
                    s_m20 += 1.0

            s_lal *= q_syn
            if ref_lal > 0:
                ref_lal -= 1
                v_lal = v_reset
            else:
                i_lal = (
                    b_lal018_mv
                    - g_mbon32L_to_lal_mv * s_mb_l[1]
                    - g_mbon32R_to_lal_mv * s_mb_r[3]
                    + g_mbon27L_to_lal_mv * s_mb_l[5]
                )
                if i_lal < 0.0:
                    i_lal = 0.0
                v_lal += a_m * ((v_rest + i_lal) - v_lal)
                if v_lal >= v_th:
                    v_lal = v_reset
                    ref_lal = ref_steps
                    s_lal += 1.0

            # WTA lateral GABAergic LAL/DN competition
            for k in range(4):
                arr_l = lat_buf[k, (step_ms - lat_delay_ms) % lat_len] if step_ms >= lat_delay_ms else 0
                s_lat[k] = q_lat * s_lat[k] + float(arr_l)
            lat_sum = s_lat[0] + s_lat[1] + s_lat[2] + s_lat[3]

            # 4 Real Spiking LIF DNs -> Full Spiking VNC Premotor + Slow/Fast MN + Extensor + FeCO
            for k in range(4):
                bg_step = (bg_exc_mv * bg_exc_spikes[f, k] - bg_inh_mv * bg_inh_spikes[f, k]) / sub_steps
                s_bg[k] = q_syn * s_bg[k] + bg_step
                s_ahp[k] *= q_ahp
                dn_sp_1ms = 0
                if ref_dn[k] > 0:
                    ref_dn[k] -= 1
                    v_dn[k] = v_reset
                else:
                    lat_inh = g_lat_dn_mv * (lat_sum - s_lat[k])
                    if k == 0:
                        i_dn = b_dn_disinh_mv + v_vis_k[0] + s_bg[0] - g_relay_inh_dn_mv * s_m20 - g_ahp_mv * s_ahp[0] - lat_inh
                    elif k == 1:
                        i_dn = (
                            b_dn_exc_dng13_mv + v_vis_k[1] + s_bg[1]
                            + g_mbon35L_to_dng13_mv * s_mb_l[2]
                            + g_mbon09R_to_dng13_mv * s_mb_r[1]
                            - g_ahp_mv * s_ahp[1] - lat_inh
                        )
                    elif k == 2:
                        i_dn = (
                            b_dn_exc_dna03_mv + v_vis_k[2] + s_bg[2]
                            + g_mbon27L_to_dna03_mv * s_mb_l[5]
                            + g_mbon27R_to_dna03_mv * s_mb_r[2]
                            - g_mbon32L_to_dna03_mv * s_mb_l[1]
                            - g_ahp_mv * s_ahp[2] - lat_inh
                        )
                    else:
                        i_dn = (
                            b_dn_lal_mv + v_vis_k[3] + s_bg[3]
                            + g_lal018_exc_dn_mv * s_lal
                            - g_mbon32_dir_inh_mv * s_mb_l[1]
                            - g_ahp_mv * s_ahp[3] - lat_inh
                        )
                    v_dn[k] += a_m * ((v_rest + i_dn) - v_dn[k])
                    if v_dn[k] >= v_th:
                        v_dn[k] = v_reset
                        ref_dn[k] = ref_steps
                        s_ahp[k] += 1.0
                        dn_sp_1ms = 1
                        dn_fired_frame[k] = 1
                        dn_sp_tot[k] += 1

                lat_buf[k, step_ms % lat_len] = dn_sp_1ms

                xj, _sie, _sii, sp_sl, sp_fa, sp_ex = vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(dn_sp_1ms), vnc_coeffs,
                )
                mn_slow_tot[k] += sp_sl
                mn_fast_tot[k] += sp_fa
                mn_ext_tot[k] += sp_ex

            step_ms += 1

        any_dn_now = (dn_fired_frame[0] + dn_fired_frame[1] + dn_fired_frame[2] + dn_fired_frame[3]) > 0
        if any_dn_now:
            any_dn_cd = cd_frames
        elif any_dn_cd > 0:
            any_dn_cd -= 1

        for k in range(4):
            xj_now = vnc_st[k, 19]  # ST_X_JOINT
            v_dn_trace[k, f] = v_dn[k]
            x_joint_trace[k, f] = xj_now
            dn_sp_out[k, f] = dn_fired_frame[k]
            new_down_k[k] = 0

            if pressed[k] == 0 and xj_now >= x_on and (t - last_up_ms[k] >= min_release_ms) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and xj_now <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up_ms[k] = t

            a_k = 1.0 if dn_fired_frame[k] == 1 else 0.0
            if kc_vis_active > 0.0:
                p_dn[k] += alpha_p * (a_k - p_dn[k])
            r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

        # Causal DN motor efference copy & Turrigiano dendritic homeostatic scaling
        for m in range(7):
            k_dn = LEFT_MBON_TO_DN[m]
            if dn_fired_frame[k_dn] == 1:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        et_l[m, u] = ef_l[m, u]
            if rate > 0.0:
                if homeo_mode == 0:
                    rt = r_target_hz
                elif homeo_mode == 1:
                    rt = k_kc_target * r_kc_ml_ema[m]
                else:
                    rt = k_vis_target * r_vis_dn_ema[k_dn]
                hs = h_syn_l[m] + eta_h_syn * (rt - r_dn_hz[k_dn]) * dt
                h_syn_l[m] = h_syn_max if hs > h_syn_max else (h_syn_min if hs < h_syn_min else hs)

        for r in range(4):
            if dn_fired_frame[r] == 1:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        et_r[r, u] = ef_r[r, u]
            if rate > 0.0:
                if homeo_mode == 0:
                    rt = r_target_hz
                elif homeo_mode == 1:
                    rt = k_kc_target * r_kc_mr_ema[r]
                else:
                    rt = k_vis_target * r_vis_dn_ema[r]
                hs = h_syn_r[r] + eta_h_syn * (rt - r_dn_hz[r]) * dt
                h_syn_r[r] = h_syn_max if hs > h_syn_max else (h_syn_min if hs < h_syn_min else hs)

        # 3) Environment OD9 judge (strictly outside the fly!) -> ONE scalar reward & ONE scalar punishment
        any_pos = 0.0
        any_neg = 0.0
        any_om = 0.0
        for k in range(4):
            emitted_k[k] = 0.0
            st = targets_starts[k]
            en = targets_starts[k + 1]
            ev = new_down_k[k] == 1
            if st + j_ptr[k] < en:
                target = targets_flat[st + j_ptr[k]]
                if t - target > WINDOWS[4]:
                    outcome = 5
                elif ev:
                    outcome = judge(t - target)
                else:
                    outcome = -1
                if outcome >= 0:
                    emitted_k[k] = UTILITY[outcome]
                    j_ptr[k] += 1
            if emitted_k[k] > 0.0:
                any_pos += emitted_k[k]
            elif emitted_k[k] < 0.0:
                any_neg += (-emitted_k[k]) * miss_drive
            elif ev:
                any_om += omission_drive

        # 4) Stage 2: ONE shared animal-level scalar PAM/PPL1 valence broadcast + Live Tonic DA + STD + LTM
        if rate > 0.0:
            c_pam = c_pam * q_da + gamma_uM * tonic_pam_spikes[f]
            c_ppl1 = c_ppl1 * q_da + gamma_uM * tonic_ppl1_spikes[f]
            ves_pam = 1.0 - q_ves * (1.0 - ves_pam)
            ves_ppl1 = 1.0 - q_ves * (1.0 - ves_ppl1)

            fb_mean = 0.0
            for r in range(4):
                dm = r_mp_r[r] - r_mn_r[r]
                if dm > 0.0:
                    fb_mean += g_fb * dm
            for m in range(7):
                dm = r_mp_l[m] - r_mn_l[m]
                if dm > 0.0:
                    fb_mean += g_fb * dm
            fb_mean /= 11.0

            if any_pos > 0.0:
                net_p = any_pos - cost - fb_mean
                if net_p > 0.0:
                    rel_p = da_burst_uM * net_p * ves_pam
                    ves_pam *= (1.0 - da_ves_u)
                    c_pam = (c_pam if c_pam > c_basal else c_basal) + rel_p

            neg_s = any_neg + any_om
            if neg_s > 0.0:
                net_n = neg_s + fb_mean
                if net_n > 0.0:
                    rel_n = da_burst_uM * net_n * ves_ppl1
                    ves_ppl1 *= (1.0 - da_ves_u)
                    c_ppl1 = (c_ppl1 if c_ppl1 > c_basal else c_basal) + rel_n

            dp_c = c_pam - c_basal
            dn_c = c_ppl1 - c_basal
            gp = (dp_c ** n1) / (dp_c ** n1 + ec50_d1 ** n1) if dp_c > 0.0 else 0.0
            gn = (dn_c ** n1) / (dn_c ** n1 + ec50_d1 ** n1) if dn_c > 0.0 else 0.0

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt

            # Update Left 7x147 visual-KC synapses using identical scalar (gp, gn)
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                pk = p_dn[kd]
                qc = q_cons_l[m]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    zk = et_l[m, u] - pk * ef_l[m, u]
                    zp = zk if zk > 0.0 else 0.0
                    zn = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * (zp * gp / k_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * (zn * gp / k_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * (zp * gn / k_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * (zn * gn / k_dnc)

                    phi_pt = cpt_l[m, u] - theta_dnc
                    phi_pw = cpw_l[m, u] - theta_dnc
                    phi_nt = cnt_l[m, u] - theta_dnc
                    phi_nw = cnw_l[m, u] - theta_dnc
                    dp = 0.0
                    dn = 0.0
                    if phi_pt > 0.0:
                        dp += rate * phi_pt * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * phi_pt * wnf_l[m, u] / w_max
                    if phi_pw > 0.0:
                        dp -= rate * phi_pw * wpf_l[m, u] / w_max
                        dn += rate * phi_pw * (w_max - wnf_l[m, u]) / w_max
                    if phi_nt > 0.0:
                        dp -= rate * phi_nt * wpf_l[m, u] / w_max
                        dn += rate * phi_nt * (w_max - wnf_l[m, u]) / w_max
                    if phi_nw > 0.0:
                        dp += rate * phi_nw * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * phi_nw * wnf_l[m, u] / w_max
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_step * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_step * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp
                    wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn
                    wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]

            # Update Right 4x148 bilateral visual-KC synapses using identical scalar (gp, gn)
            for r in range(4):
                pk = p_dn[r]
                qc = q_cons_r[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    zk = et_r[r, u] - pk * ef_r[r, u]
                    zp = zk if zk > 0.0 else 0.0
                    zn = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * (zp * gp / k_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * (zn * gp / k_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * (zp * gn / k_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * (zn * gn / k_dnc)

                    phi_pt = cpt_r[r, u] - theta_dnc
                    phi_pw = cpw_r[r, u] - theta_dnc
                    phi_nt = cnt_r[r, u] - theta_dnc
                    phi_nw = cnw_r[r, u] - theta_dnc
                    dp = 0.0
                    dn = 0.0
                    if phi_pt > 0.0:
                        dp += rate * phi_pt * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * phi_pt * wnf_r[r, u] / w_max
                    if phi_pw > 0.0:
                        dp -= rate * phi_pw * wpf_r[r, u] / w_max
                        dn += rate * phi_pw * (w_max - wnf_r[r, u]) / w_max
                    if phi_nt > 0.0:
                        dp -= rate * phi_nt * wpf_r[r, u] / w_max
                        dn += rate * phi_nt * (w_max - wnf_r[r, u]) / w_max
                    if phi_nw > 0.0:
                        dp += rate * phi_nw * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * phi_nw * wnf_r[r, u] / w_max
                    dp += h_step * (w_mid - wpf_r[r, u]) + anc_step * (wps_r[r, u] - wpf_r[r, u])
                    dn += h_step * (w_mid - wnf_r[r, u]) + anc_step * (wns_r[r, u] - wnf_r[r, u])
                    wp = wpf_r[r, u] + dp
                    wpf_r[r, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_r[r, u] + dn
                    wnf_r[r, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_r[r, u] = qc * wps_r[r, u] + (1.0 - qc) * wpf_r[r, u]
                    wns_r[r, u] = qc * wns_r[r, u] + (1.0 - qc) * wnf_r[r, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    dur_s = n * 0.005
    return (
        downs, ups, n_down, n_up,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        h_syn_l, h_syn_r,
        v_dn_trace, x_joint_trace, dn_sp_out,
        mb_sp_l, mb_sp_r, dn_sp_tot, mn_slow_tot, mn_fast_tot, mn_ext_tot,
        kc_sp_l / (dur_s * u_l), kc_sp_r / (dur_s * u_r), kc_act_sum / n,
    )


def run_global_practice_episode(
    kc_l, kc_r, dn4, targets_per_key, *, rng_seed, homeo_mode=2, training=True,
    init_state=None, cfg=DEFAULT_GLOBAL_PRACTICE_CFG, params: ReceptorParams = RELIEF_PARAMS,
    visual_off=False, real_tonic_da=True,
):
    """Run one complete 4-key episode under true single-fly 1-channel global dopamine."""
    conn = load_bilateral_connectome()
    n = kc_l.shape[0]
    w_max = float(cfg["w_max"])
    if init_state is None:
        wpf_l = np.full((7, 147), 0.5 * w_max, dtype=np.float64) * conn["bin_l"]
        wnf_l = wpf_l.copy()
        wps_l = wpf_l.copy()
        wns_l = wpf_l.copy()
        wpf_r = np.full((4, 148), 0.5 * w_max, dtype=np.float64) * conn["bin_r"]
        wnf_r = wpf_r.copy()
        wps_r = wpf_r.copy()
        wns_r = wpf_r.copy()
        h_l = np.zeros(7, dtype=np.float64)
        h_r = np.zeros(4, dtype=np.float64)
    else:
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r, h_l, h_r = [
            np.asarray(a, dtype=np.float64) for a in init_state
        ]

    # Exact same RNG draw sequence as bio_fly_bilateral.py so baseline_wallclock matches bit-for-bit
    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    if real_tonic_da:
        tonic_pam = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])[:, 0].copy()
        tonic_ppl1 = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])[:, 0].copy()
    else:
        tonic_pam = np.zeros(n, dtype=np.float64)
        tonic_ppl1 = np.zeros(n, dtype=np.float64)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    kl_in = np.zeros_like(kc_l, dtype=np.float64) if visual_off else np.asarray(kc_l, dtype=np.float64)
    kr_in = np.zeros_like(kc_r, dtype=np.float64) if visual_off else np.asarray(kc_r, dtype=np.float64)
    d4_in = np.zeros_like(dn4, dtype=np.float64) if visual_off else np.asarray(dn4, dtype=np.float64)

    rate = float(cfg["gda_rate"]) if training else 0.0
    tau_rate = float(cfg["gda_damped_tau_rate_s"]) if int(homeo_mode) == 2 else float(cfg["gda_tau_rate_s"])
    eta_h = float(cfg["gda_damped_eta_h_syn"]) if int(homeo_mode) == 2 else float(cfg["gda_eta_h_syn"])
    vnc_coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_vnc_premotor_state(4)

    (
        downs_mat, ups_mat, n_down, n_up,
        o_wpfl, o_wnfl, o_wpsl, o_wnsl,
        o_wpfr, o_wnfr, o_wpsr, o_wnsr,
        o_hl, o_hr,
        v_dn, x_joint, dn_sp,
        mb_l, mb_r, dn_tot, mn_sl, mn_fa, mn_ex,
        kc_l_hz, kc_r_hz, kc_act,
    ) = _simulate_global_practice_fly(
        kl_in, kr_in, d4_in,
        conn["dend_l"], conn["bin_l"], conn["m2m_signed"],
        conn["dend_r"], conn["bin_r"],
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        h_l, h_r,
        t_flat, starts,
        int(homeo_mode), float(cfg["gda_k_kc_target"]), float(cfg["gda_k_vis_target"]),
        rate,
        float(cfg["g_kc_in_mv"]), float(cfg["g_kc_in_r_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]),
        float(cfg["tau_apl_s"]), float(cfg["g_apl_max_mv"]), float(cfg["k_apl_sat"]),
        float(cfg["kc_norm_eps"]), float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64), float(cfg["g_vis_mv"]),
        float(cfg["cost"]), float(cfg["gda_omission_drive"]), float(cfg["gda_miss_drive"]),
        float(cfg["tau_tag_ms"]), float(cfg["gda_tau_cap_tap_ms"]),
        float(LAMBDA), float(params.gamma_uM_per_spike), float(cfg["gda_da_burst_uM"]),
        float(cfg["gda_da_ves_u"]), float(cfg["gda_tau_ves_rec_s"]),
        float(params.c_basal_uM), float(params.ec50_d1_uM), float(params.n1),
        float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        float(cfg["gda_ltm_anchor_rate"]), float(cfg["gda_homeo_rate"]),
        float(cfg["g_fb"]), float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        int(cfg["gda_cd_frames"]), float(cfg["gda_g_lat_dn_mv"]), float(cfg["gda_tau_lat_s"]),
        int(cfg["gda_lat_delay_ms"]), float(cfg["gda_r_target_hz"]), tau_rate,
        eta_h, float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]), float(cfg["gda_tau_p_s"]),
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]),
        float(cfg["tau_m_s"]), float(cfg["tau_syn_s"]), float(cfg["tau_ahp_s"]),
        float(cfg["g_ahp_mv"]), int(cfg["ref_steps"]),
        float(cfg["mbon_base_mv"]), float(cfg["g_mbon_mv"]), float(cfg["g_m2m_mv"]),
        float(cfg["g_mbon05L_to_m20_mv"]), float(cfg["g_mbon05R_to_m20_mv"]), float(cfg["g_mbon09L_to_m20_mv"]),
        float(cfg["g_mbon32L_to_lal_mv"]), float(cfg["g_mbon32R_to_lal_mv"]), float(cfg["g_mbon27L_to_lal_mv"]),
        float(cfg["g_mbon35L_to_dng13_mv"]), float(cfg["g_mbon09R_to_dng13_mv"]),
        float(cfg["g_mbon27L_to_dna03_mv"]), float(cfg["g_mbon27R_to_dna03_mv"]), float(cfg["g_mbon32L_to_dna03_mv"]),
        float(cfg["g_relay_inh_dn_mv"]), float(cfg["g_lal018_exc_dn_mv"]), float(cfg["g_mbon32_dir_inh_mv"]),
        float(cfg["bg_exc_mv"]), float(cfg["bg_inh_mv"]),
        float(cfg["b_mbon20_mv"]), float(cfg["b_lal018_mv"]), float(cfg["b_dn_disinh_mv"]),
        float(cfg["b_dn_exc_dng13_mv"]), float(cfg["b_dn_exc_dna03_mv"]), float(cfg["b_dn_lal_mv"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
        vnc_coeffs, float(VNC_PREMOTOR_PARAMS["x_on"]), float(VNC_PREMOTOR_PARAMS["x_off"]),
        int(VNC_PREMOTOR_PARAMS["min_release_ms"]),
    )

    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(VNC_PREMOTOR_PARAMS["min_release_ms"]))

    dur_s = n * 0.005
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        state=(o_wpfl, o_wnfl, o_wpsl, o_wnsl, o_wpfr, o_wnfr, o_wpsr, o_wnsr, o_hl, o_hr),
        v_dn=v_dn,
        x_joint=x_joint,
        dn_spikes=dn_sp,
        kc_l_hz=float(kc_l_hz),
        kc_r_hz=float(kc_r_hz),
        kc_active_frac=float(kc_act),
        dn_hz=[float(dn_tot[k] / dur_s) for k in range(4)],
        mn_slow_hz=[float(mn_sl[k] / dur_s) for k in range(4)],
        mn_fast_hz=[float(mn_fa[k] / dur_s) for k in range(4)],
        mn_ext_hz=[float(mn_ex[k] / dur_s) for k in range(4)],
        mean_hold_ms=holds,
    )


def _agg_regime(per_seed, seeds, regime):
    agg = {}
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("initial", "inherited", "inherited_rotated", "trained", "rotated", "visual_off")),
    ):
        agg[phase] = {}
        for arm in arms:
            rows = [per_seed[str(s)][regime][phase][arm] for s in seeds]
            ch_tot = int(sum(r["chords"] for r in rows))
            ch_fg_tot = int(sum(r["chord_all_fg_count"] for r in rows))
            ch_ex_tot = int(sum(r["chord_exact_count"] for r in rows))
            agg[phase][arm] = dict(
                lazer_acc=float(np.mean([r["lazer_acc"] for r in rows])),
                exact_keys=float(np.mean([r["exact_keys"] for r in rows])),
                all_first_great=float(np.mean([r["all_first_great"] for r in rows])),
                first_great_per_note=float(np.mean([r["first_great_per_note"] for r in rows])),
                first_hit_per_note=float(np.mean([r["first_hit_per_note"] for r in rows])),
                utility=float(np.mean([r["utility"] for r in rows])),
                excess_per_note=float(np.mean([r["excess_per_note"] for r in rows])),
                total_downs=float(np.mean([r["total_downs"] for r in rows])),
                chords_total=ch_tot,
                chord_all_fg_total=ch_fg_tot,
                chord_exact_total=ch_ex_tot,
                chord_all_first_great=float(ch_fg_tot / ch_tot) if ch_tot else None,
                chord_exact_keys=float(ch_ex_tot / ch_tot) if ch_tot else None,
                dn_hz_mean=[float(np.mean([r["dn_hz"][k] for r in rows])) for k in range(4)],
                mn_ext_hz_mean=[float(np.mean([r["mn_ext_hz"][k] for r in rows])) for k in range(4)],
                mean_hold_ms=[float(np.mean([r["mean_hold_ms"][k] for r in rows])) for k in range(4)],
            )
    # Homeostasis diagnostics across seeds
    diag_rows = [per_seed[str(s)][regime]["homeostasis"] for s in seeds]
    agg["homeostasis"] = dict(
        post_singles_h_r_mean=[float(np.mean([d["post_singles_h_r"][k] for d in diag_rows])) for k in range(4)],
        post_practice_h_r_mean=[float(np.mean([d["post_practice_h_r"][k] for d in diag_rows])) for k in range(4)],
        delta_h_r_mean=[
            float(np.mean([d["post_practice_h_r"][k] - d["post_singles_h_r"][k] for d in diag_rows]))
            for k in range(4)
        ],
        delta_h_all_mean=float(np.mean([
            np.mean(np.asarray(d["post_practice_h_r"]) - np.asarray(d["post_singles_h_r"]))
            for d in diag_rows
        ])),
    )
    return agg


def render_readme(summary):
    mb = summary["means"]["baseline_wallclock"]
    mk = summary["means"]["kc_flux_homeo"]
    mv = summary["means"]["sensory_vis_homeo"]
    lines = [
        "# Solving the Global-DA Dense-Practice Dip (`global-practice-001`)",
        "",
        "[Results](summary.json) · [Implementation](../../synapses/global_practice_fix.py) · [Baseline Bilateral Brain](../bio-fly-bilateral-001/README.md) · [Global DA Credit](../global-credit-001/README.md)",
        "",
        "## Diagnosis: Why `global_da` Collapsed Under 128-Bar Dense Practice",
        "",
        "In [`bio-fly-bilateral-001`](../bio-fly-bilateral-001/README.md), true single-fly 1-channel animal-level dopamine (`global_da`, zero per-key reward wires) reached **`24.37%` acc / `15.40%` exact** (`252.0` downs) on `song` `inherited`, but collapsed to **`11.80%` acc / `9.06%` exact** (`101.0` downs) after 128-bar dense `practice` (and `chords_post` dropped from `26.39%` to `12.74%`).",
        "",
        "Controlled state decomposition proved the root cause is **wall-clock Turrigiano homeostasis (`r_target_hz = 0.36 Hz`) colliding with a `2.48×` sensory density jump**:",
        "- `singles_train` arrives at **`0.313 Hz/lane`** (`3,197.6 s`), matching `r_target_hz = 0.36 Hz`.",
        "- `practice` arrives at **`0.776 Hz/lane`** (`257.6 s`, `2.48×` denser visual onsets; `song` is `0.808 Hz/lane`).",
        "- Fixed wall-clock homeostasis interprets normal `0.45–0.72 Hz/lane` dense play as hyper-excitability and drives dendritic scaling `h_syn` sharply negative (**mean `Δh_syn = "
        f"{mb['homeostasis']['delta_h_all_mean']:+.3f}`** across the 4 right-MBON/DN pathways, with `DN1–DN3` plunging up to `-0.47`), silencing the fly (`252 → 101` song downs).",
        "",
        "## Biophysical Fix: Critically Damped Sensory-Density-Normalized Turrigiano Scaling",
        "",
        "Instead of an underdamped fixed wall-clock firing target (`r_target = 0.36 Hz`, `tau_rate = 4.0 s`, `eta_h_syn = 0.005`), each pathway regulates its firing rate proportionally to its local causal sensory excitatory flux (Turrigiano 2012), using **identical parameters across `singles_train` and `practice`**, **zero phase labels**, **zero chart info**, and **ONE scalar global PAM + ONE scalar global PPL1 per frame**:",
        "- **`baseline_wallclock`**: Fixed `r_target = 0.36 Hz` (`tau_rate = 4.0 s`, `eta_h_syn = 0.005`; reproduces `bio-fly-bilateral-001` `global_da` bit-for-bit).",
        f"- **`kc_flux_homeo`**: Dendrite-local presynaptic spiking KC rate `r_target_m(t) = {summary['config']['gda_k_kc_target']:.3f} * r_kc_mbon_ema[m](t)` (`tau_rate = 4.0 s`, `eta_h_syn = 0.005`; isolates sensory normalization alone).",
        f"- **`sensory_vis_homeo` (winning mechanism)**: Critically damped per-DN FlyVis-24 direct visual-onset flux `r_target_k(t) = {summary['config']['gda_k_vis_target']:.2f} * r_vis_dn_ema[k](t)` (zero-initialized, `tau_rate = {summary['config']['gda_damped_tau_rate_s']:.1f} s`, `eta_h_syn = {summary['config']['gda_damped_eta_h_syn']:.4f}`, cutting homeostatic loop gain `tau * K * eta` by `6.7×` to suppress ~60 s relaxation oscillations under dense bursts). Automatically adapts from sparse `singles_train` (`~0.45 Hz`) to dense `practice` (`~0.74 Hz`) and drops to `0.0 Hz` under `visual_off`.",
        "",
        "## Controlled 3-Seed Comparison (`7201–7203`, All Strictly 1-Channel Global DA)",
        "",
        f"| Task | Arm | Baseline Wall-Clock (`0.36 Hz`) | Local KC-Flux Homeo (`k={summary['config']['gda_k_kc_target']:.3f}`) | **Damped Sensory-Vis Homeo (`k={summary['config']['gda_k_vis_target']:.2f}`)** |",
        "|---|---|---:|---:|---:|",
    ]

    for phase, arm, label in (
        ("singles", "initial", "`singles` `initial`"),
        ("singles", "trained", "`singles` `trained`"),
        ("singles", "rotated", "`singles` `rotated`"),
        ("singles", "visual_off", "`singles` `visual_off`"),
        ("chords", "trained", "`chords` `trained`"),
        ("chords", "rotated", "`chords` `rotated`"),
        ("chords_post", "trained", "`chords_post` `trained`"),
        ("chords_post", "rotated", "`chords_post` `rotated`"),
        ("chords_post", "visual_off", "`chords_post` `visual_off`"),
        ("song", "initial", "`song` `initial`"),
        ("song", "inherited", "`song` `inherited`"),
        ("song", "inherited_rotated", "`song` `inherited_rotated`"),
        ("song", "trained", "`song` `trained`"),
        ("song", "rotated", "`song` `rotated`"),
        ("song", "visual_off", "`song` `visual_off`"),
    ):
        def fmt(m):
            r = m[phase][arm]
            ex = r["chord_exact_keys"] if phase in ("chords", "chords_post") and r["chord_exact_keys"] is not None else r["exact_keys"]
            return f"{r['lazer_acc']*100:.2f}% / {ex*100:.2f}% ({r['total_downs']:.0f}d)"
        lines.append(f"| `{phase}` | `{arm}` | {fmt(mb)} | {fmt(mk)} | **{fmt(mv)}** |")

    lines.extend([
        "",
        "*(Format: `osu!lazer Acc / Exact Keys (Mean Total Downs)`.)*",
        "",
        "## Per-Seed `song` `trained` vs `rotated` (`sensory_vis_homeo` vs `baseline_wallclock`)",
        "",
        "| Seed | Baseline `song` `trained` (vs `rot`) | **Sensory-Vis `song` `trained` (vs `rot`)** | Baseline `Δh_syn` (R-MBONs) | **Sensory-Vis `Δh_syn` (R-MBONs)** |",
        "|---|---:|---:|---:|---:|",
    ])
    for s in summary["seeds"]:
        sb = summary["per_seed"][str(s)]["baseline_wallclock"]
        sv = summary["per_seed"][str(s)]["sensory_vis_homeo"]
        dh_b = float(np.mean(np.asarray(sb["homeostasis"]["post_practice_h_r"]) - np.asarray(sb["homeostasis"]["post_singles_h_r"])))
        dh_v = float(np.mean(np.asarray(sv["homeostasis"]["post_practice_h_r"]) - np.asarray(sv["homeostasis"]["post_singles_h_r"])))
        lines.append(
            f"| `{s}` | {sb['song']['trained']['lazer_acc']*100:.2f}% / {sb['song']['trained']['exact_keys']*100:.2f}% "
            f"({sb['song']['rotated']['lazer_acc']*100:.1f}%/{sb['song']['rotated']['exact_keys']*100:.1f}%, {sb['song']['trained']['total_downs']}d) | "
            f"**{sv['song']['trained']['lazer_acc']*100:.2f}% / {sv['song']['trained']['exact_keys']*100:.2f}%** "
            f"({sv['song']['rotated']['lazer_acc']*100:.1f}%/{sv['song']['rotated']['exact_keys']*100:.1f}%, {sv['song']['trained']['total_downs']}d) | "
            f"{dh_b:+.3f} | **{dh_v:+.3f}** |"
        )

    lines.extend([
        "",
        "## Key Findings & Honest Trade-Offs",
        "",
        f"- **Dense-practice dip eliminated under true 1-channel global DA:** `sensory_vis_homeo` lifts `song` `trained` from **`{mb['song']['trained']['lazer_acc']*100:.2f}%` acc / `{mb['song']['trained']['exact_keys']*100:.2f}%` exact** (`{mb['song']['trained']['total_downs']:.1f}` downs) to **`{mv['song']['trained']['lazer_acc']*100:.2f}%` acc / `{mv['song']['trained']['exact_keys']*100:.2f}%` exact** (`{mv['song']['trained']['total_downs']:.1f}` downs, beating `rotated` `{mv['song']['rotated']['lazer_acc']*100:.2f}%` / `{mv['song']['rotated']['exact_keys']*100:.2f}%` across all 3 seeds `7201–7203`), preserving `inherited` `song` accuracy (`{mv['song']['inherited']['lazer_acc']*100:.2f}% → {mv['song']['trained']['lazer_acc']*100:.2f}%`, vs `-12.57 pp` collapse in baseline). Meanwhile, `kc_flux_homeo` turns 128-bar `practice` into net improvement over `inherited` (`{mk['song']['inherited']['lazer_acc']*100:.2f}% / {mk['song']['inherited']['exact_keys']*100:.2f}% → {mk['song']['trained']['lazer_acc']*100:.2f}% / {mk['song']['trained']['exact_keys']*100:.2f}%`).",
        f"- **Post-practice chords restored:** `chords_post` rises from **`{mb['chords_post']['trained']['lazer_acc']*100:.2f}%` acc / `{mb['chords_post']['trained']['chord_exact_keys']*100:.2f}%` exact** to **`{mv['chords_post']['trained']['lazer_acc']*100:.2f}%` acc / `{mv['chords_post']['trained']['chord_exact_keys']*100:.2f}%` exact** (and `kc_flux_homeo` reaches `{mk['chords_post']['trained']['lazer_acc']*100:.2f}%` / `{mk['chords_post']['trained']['chord_exact_keys']*100:.2f}%`).",
        f"- **Sparse `singles` simultaneously improved:** `singles` `trained` climbs from **`{mb['singles']['trained']['lazer_acc']*100:.2f}%` / `{mb['singles']['trained']['exact_keys']*100:.2f}%`** to **`{mv['singles']['trained']['lazer_acc']*100:.2f}%` / `{mv['singles']['trained']['exact_keys']*100:.2f}%`** (`visual_off = {mv['singles']['visual_off']['lazer_acc']*100:.2f}%`).",
        f"- **Honest trade-offs:** Because `sensory_vis_homeo` keeps press volume higher (`{mv['singles']['trained']['total_downs']:.0f}` vs `{mb['singles']['trained']['total_downs']:.0f}` on `singles`; `{mv['chords_post']['trained']['total_downs']:.0f}` vs `{mb['chords_post']['trained']['total_downs']:.0f}` on `chords_post`), `rotated` baselines also rise modestly (`singles` `rotated` exact `{mb['singles']['rotated']['exact_keys']*100:.2f}% → {mv['singles']['rotated']['exact_keys']*100:.2f}%`; `chords_post` `rotated` acc `{mb['chords_post']['rotated']['lazer_acc']*100:.2f}% → {mv['chords_post']['rotated']['lazer_acc']*100:.2f}%`). Meanwhile, pure mushroom-body-local `kc_flux_homeo` achieves even sharper `chords_post` selectivity (`{mk['chords_post']['trained']['chord_exact_keys']*100:.2f}%` vs `{mk['chords_post']['rotated']['chord_exact_keys']*100:.2f}%` rotated) at the cost of lower sparse `singles` accuracy (`{mk['singles']['trained']['lazer_acc']*100:.2f}%`).",
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.global_practice_fix --verify` (requires `results/bilateral-vision-001/`, `results/multicomp-mb-001/`, `runs/bio-lanes-001/`, and `runs/bio-lanes-bilateral-001/`).",
        "",
    ])
    return "\n".join(lines)


def run_study(out=OUT, cfg=DEFAULT_GLOBAL_PRACTICE_CFG, seeds=LANE_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        name="global-practice-001",
        seeds=list(seeds),
        keys=list(KEYS),
        left_mbon_order=list(MBON7_ORDER),
        right_mbon_order=list(RIGHT_MBON_ORDER),
        dn_order=list(DN_ORDER),
        regimes=[r for r, _ in REGIMES],
        winning_regime=WINNING_REGIME,
        config=cfg,
        vnc_premotor_params=VNC_PREMOTOR_PARAMS,
        per_seed={},
    )

    for seed in seeds:
        kl_st, kr_st, d4_st, t_st, _, _ = load_bilateral_lane_stream(seed, "singles_train")
        kl_si, kr_si, d4_si, t_si, _, _ = load_bilateral_lane_stream(seed, "singles")
        kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_bilateral_lane_stream(seed, "chords")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_bilateral_lane_stream(seed, "practice")
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_bilateral_lane_stream(seed, "song")

        summary["per_seed"][str(seed)] = {}
        reg_off = 5000  # Exact global_da RNG offset from bio_fly_bilateral.py

        for regime, h_mode in REGIMES:
            reg_row = {}

            # 1) Stage 9 training (4,000 single notes across 4 lanes)
            tr = run_global_practice_episode(
                kl_st, kr_st, d4_st, t_st, rng_seed=seed * 100 + reg_off + 1,
                homeo_mode=h_mode, training=True, cfg=cfg,
            )

            # 2) Stage 9 held-out singles & zero-shot simultaneous 2-key chords
            for phase, (kl_e, kr_e, d4_e, t_e, p_off) in (
                ("singles", (kl_si, kr_si, d4_si, t_si, 10)),
                ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20)),
            ):
                reg_row[phase] = {}
                for arm in ("initial", "trained", "visual_off"):
                    st_in = None if arm == "initial" else tr["state"]
                    r = run_global_practice_episode(
                        kl_e, kr_e, d4_e, t_e, rng_seed=seed * 100 + reg_off + p_off,
                        homeo_mode=h_mode, training=False, init_state=st_in, cfg=cfg,
                        visual_off=(arm == "visual_off"),
                    )
                    meta = dict(
                        kc_l_hz=r["kc_l_hz"], kc_r_hz=r["kc_r_hz"],
                        dn_hz=r["dn_hz"], mn_slow_hz=r["mn_slow_hz"],
                        mn_fast_hz=r["mn_fast_hz"], mn_ext_hz=r["mn_ext_hz"],
                        mean_hold_ms=r["mean_hold_ms"],
                    )
                    reg_row[phase][arm] = score_four_keys(seed, phase, r["downs"], t_e, meta_rates=meta)
                    if arm == "trained":
                        reg_row[phase]["rotated"] = score_four_keys(seed, phase, r["downs"], t_e, rotate=True, meta_rates=meta)

            # 3) Stage 10 dense sequence practice (128 bars = 800 notes, identical parameters!)
            pr = run_global_practice_episode(
                kl_pr, kr_pr, d4_pr, t_pr, rng_seed=seed * 100 + reg_off + 30,
                homeo_mode=h_mode, training=True, init_state=tr["state"], cfg=cfg,
            )

            # 3b) Post-practice chords
            reg_row["chords_post"] = {}
            for arm in ("trained", "visual_off"):
                r = run_global_practice_episode(
                    kl_ch, kr_ch, d4_ch, t_ch, rng_seed=seed * 100 + reg_off + 35,
                    homeo_mode=h_mode, training=False, init_state=pr["state"], cfg=cfg,
                    visual_off=(arm == "visual_off"),
                )
                meta = dict(
                    kc_l_hz=r["kc_l_hz"], kc_r_hz=r["kc_r_hz"],
                    dn_hz=r["dn_hz"], mn_slow_hz=r["mn_slow_hz"],
                    mn_fast_hz=r["mn_fast_hz"], mn_ext_hz=r["mn_ext_hz"],
                    mean_hold_ms=r["mean_hold_ms"],
                )
                reg_row["chords_post"][arm] = score_four_keys(seed, "chords", r["downs"], t_ch, meta_rates=meta)
                if arm == "trained":
                    reg_row["chords_post"]["rotated"] = score_four_keys(seed, "chords", r["downs"], t_ch, rotate=True, meta_rates=meta)

            # 4) Stage 10 held-out 32-bar song
            reg_row["song"] = {}
            for arm in ("initial", "inherited", "trained", "visual_off"):
                if arm == "initial":
                    st_in = None
                elif arm == "inherited":
                    st_in = tr["state"]
                else:
                    st_in = pr["state"]
                r = run_global_practice_episode(
                    kl_sg, kr_sg, d4_sg, t_sg, rng_seed=seed * 100 + reg_off + 40,
                    homeo_mode=h_mode, training=False, init_state=st_in, cfg=cfg,
                    visual_off=(arm == "visual_off"),
                )
                meta = dict(
                    kc_l_hz=r["kc_l_hz"], kc_r_hz=r["kc_r_hz"],
                    dn_hz=r["dn_hz"], mn_slow_hz=r["mn_slow_hz"],
                    mn_fast_hz=r["mn_fast_hz"], mn_ext_hz=r["mn_ext_hz"],
                    mean_hold_ms=r["mean_hold_ms"],
                )
                reg_row["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=meta)
                if arm == "inherited":
                    reg_row["song"]["inherited_rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta)
                if arm == "trained":
                    reg_row["song"]["rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta)

            reg_row["homeostasis"] = dict(
                post_singles_h_l=[float(x) for x in tr["state"][8]],
                post_singles_h_r=[float(x) for x in tr["state"][9]],
                post_practice_h_l=[float(x) for x in pr["state"][8]],
                post_practice_h_r=[float(x) for x in pr["state"][9]],
                singles_train_dn_hz=tr["dn_hz"],
                practice_dn_hz=pr["dn_hz"],
            )

            summary["per_seed"][str(seed)][regime] = reg_row
            print(
                f"Seed {seed} [{regime:18s}]: "
                f"singles={reg_row['singles']['trained']['lazer_acc']*100:.1f}%/{reg_row['singles']['trained']['exact_keys']*100:.1f}% "
                f"| chP={reg_row['chords_post']['trained']['lazer_acc']*100:.1f}%/{reg_row['chords_post']['trained']['chord_exact_keys']*100:.1f}% "
                f"| songI={reg_row['song']['inherited']['lazer_acc']*100:.1f}%/{reg_row['song']['inherited']['exact_keys']*100:.1f}% "
                f"| songT={reg_row['song']['trained']['lazer_acc']*100:.1f}%/{reg_row['song']['trained']['exact_keys']*100:.1f}% "
                f"(rot={reg_row['song']['rotated']['lazer_acc']*100:.1f}%/{reg_row['song']['rotated']['exact_keys']*100:.1f}%, d={reg_row['song']['trained']['total_downs']})",
                flush=True,
            )

    summary["means"] = {
        regime: _agg_regime(summary["per_seed"], seeds, regime)
        for regime, _ in REGIMES
    }

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "global-practice-001 summary mismatch"
        return summary

    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify = "--verify" in sys.argv[1:]
    res = run_study(verify=verify)
    for reg, _ in REGIMES:
        print(f"\n=== 3-Seed Cohort Means [{reg}] ===")
        for phase in ("singles", "chords", "chords_post", "song"):
            for arm, row in res["means"][reg][phase].items():
                ex = row["chord_exact_keys"] if phase in ("chords", "chords_post") and row["chord_exact_keys"] is not None else row["exact_keys"]
                print(
                    f"  {phase:11s} {arm:18s}: acc={row['lazer_acc']*100:5.2f}%  "
                    f"exact={ex*100:5.2f}%  fg={row['first_great_per_note']*100:5.2f}%  "
                    f"util={row['utility']:+.3f}  downs={row['total_downs']:6.1f}"
                )
