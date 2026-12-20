"""3-Stage Behavioral Shaping ("Hit Notes First -> Tighten Timing -> OD9 Precision Polish")
for Level 5 v2 Unified Biological Brain (`level5-v2-shaping-001`).

Directly addresses the recall/timidity bottleneck identified in fixed-OD9 spaced training
(`level5-v2-trained-001`):
  - Under fixed OD9 from millisecond 1, early slightly-late taps (`+125..+185 ms`) or
    exploratory taps are punished by harsh `PPL1` (`omission_drive=0.55`, `miss_drive=0.55`)
    that overwhelms weak off-center `PAM` rewards (`Meh=+0.05`, `Ok=+0.20`), driving
    `total_downs` monotonically down and leaving ~40% of notes as outright `Miss`es.
  - 3-Stage Behavioral Shaping applies a purely causal training-time reinforcement schedule
    strictly on `singles_train` and `practice` (zero test-split leakage, zero backprop,
    exact unmodified OD9 `behavior/core.py` evaluation):
      1. Stage 1 ("Hit Notes First"): Wide hit window + generous positive `PAM` reward +
         softened `PPL1` (`omission_drive`, `miss_drive`) to build high-recall lane selectivity.
      2. Stage 2 ("Tighten Timing"): Intermediate OD5/OD6-like timing window + graded reward +
         moderate `PPL1` (with live `KCab-p` + `KCg-d` auditory plasticity on `practice`).
      3. Stage 3 ("OD9 Precision Polish"): Exact strict OD9 `WINDOWS` & `UTILITY` + annealed
         learning rate + firm `PPL1` to prune residual wrong-lane/excess taps.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import time

from numba import njit
import numpy as np

from behavior.analysis import audit
from behavior.core import UTILITY, WINDOWS
from behavior.records import replay_score
from behavior.screens import sha, write
from . import jon_audio
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from .bio_fly_bilateral import LEFT_MBON_TO_DN, RIGHT_MBON_TAU_CONS_S, RIGHT_MBON_W_SLOW_MIX
from .bio_lanes_streams import LANE_SEEDS
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    KC_Q_SFA,
    SPIKING_VPN_PARAMS,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
)
from .deep_mb_biochem import MOLECULAR_PARAMS
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_cx_pfl3_steering import make_epg_heading_bump, make_fc2_goal_drive
from .level5_embodied_closed_loop import (
    SF_KC_VIS_ACTIVE,
    SF_VD_LAL,
    SF_VD_M20,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VS_LAL,
    SF_VS_M20,
    SI_ANY_DN_CD,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
    score_four_keys_embodied,
)
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import (
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    COMPARTMENT_PHASE_ARMS,
    CONNECTOME_NPZ,
    CV_X_JOINT,
    GLOBAL_PHASE_ARMS,
    _aggregate_phase_arms,
    init_coba_vnc_state,
    pack_coba_vnc_coeffs,
)
from .level5_v2_spaced_training import (
    EVAL_SPLITS,
    STATE_NAMES,
    TRAIN_SPLITS,
    _eval_curve_point_1d,
    _eval_full_controls_1d,
    extract_v2_eval_dn_spikes,
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
    score_1d_with_timing,
)
from .level5_v2_unified import (
    CX_CONNECTOME_NPZ,
    DEFAULT_V2_UNIFIED_CFG,
    N_V2_SCALARS_F,
    N_V2_SCALARS_I,
    SF_CGMP_ACC,
    SF_DA_PAM_ACC,
    SF_DA_PPL1_ACC,
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    _v2_brain_frame_forward_5ms,
    load_v2_connectomes,
    run_v2_unified_episode,
)
from .manc_embodied_fly import MancEmbodiedBody, _score_embodied
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-v2-shaping-001")
SPACED_BASELINE_SUMMARY_JSON = Path("results/level5-v2-trained-001/summary.json")
SINGLE_PASS_SUMMARY_JSON = Path("results/level5-v2-unified-001/summary.json")
WEIGHTS_NPZ = OUT / "shaping_v2_weights.npz"

OD9_WINDOWS_5 = np.asarray(WINDOWS[:5], dtype=np.float64)
OD9_UTILITY_6 = np.asarray(UTILITY, dtype=np.float64)

# Locked schedules determined strictly on Dev Seed 7201 (zero OOS 7301-7303 peeking)
REGIME_A_SHAPING_SCHEDULE: dict = {
    "name": "A7_7pass_highrecall_s3",
    "stages": [
        {
            "name": "stage1_hit_first",
            "label": "Stage 1: Hit Notes First",
            "windows_5": (22.5, 50.5, 88.5, 124.5, 160.5),
            "utility_6": (1.0, 0.95, 0.82, 0.58, 0.38, -1.0),
            "passes": [
                {"rate": 8.0, "omission_drive": 0.22, "miss_drive": 0.40, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"rate": 6.5, "omission_drive": 0.26, "miss_drive": 0.44, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage2_tighten_timing",
            "label": "Stage 2: Tighten Timing",
            "windows_5": (17.5, 42.5, 76.5, 108.5, 136.5),
            "utility_6": (1.0, 0.88, 0.60, 0.28, 0.12, -1.0),
            "passes": [
                {"rate": 5.0, "omission_drive": 0.32, "miss_drive": 0.46, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"rate": 4.0, "omission_drive": 0.38, "miss_drive": 0.50, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"rate": 3.2, "omission_drive": 0.44, "miss_drive": 0.52, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage3_od9_polish",
            "label": "Stage 3: OD9 Precision Polish",
            "windows_5": tuple(float(x) for x in WINDOWS[:5]),
            "utility_6": tuple(float(x) for x in UTILITY),
            "passes": [
                {"rate": 2.5, "omission_drive": 0.48, "miss_drive": 0.55, "run_practice": True,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"rate": 1.8, "omission_drive": 0.52, "miss_drive": 0.55, "run_practice": False,
                 "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
    ],
}

REGIME_B_SHAPING_SCHEDULE: dict = {
    "name": "B3_6pass_keep_om",
    "stages": [
        {
            "name": "stage1_hit_first",
            "label": "Stage 1: Hit Notes First",
            "windows_5": (22.5, 50.5, 88.5, 124.5, 160.5),
            "utility_6": (1.0, 0.95, 0.80, 0.55, 0.30, -1.0),
            "passes": [
                {"rate": 12.0, "eta_h": 0.0020, "omission_drive": 0.24, "miss_drive": 0.12, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
                {"rate": 9.5, "eta_h": 0.0015, "omission_drive": 0.26, "miss_drive": 0.14, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage2_tighten_timing",
            "label": "Stage 2: Tighten Timing",
            "windows_5": (17.5, 42.5, 76.5, 108.5, 136.5),
            "utility_6": (1.0, 0.88, 0.60, 0.28, 0.12, -1.0),
            "passes": [
                {"rate": 7.5, "eta_h": 0.0011, "omission_drive": 0.28, "miss_drive": 0.15, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
                {"rate": 5.5, "eta_h": 0.0008, "omission_drive": 0.28, "miss_drive": 0.15, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage3_od9_polish",
            "label": "Stage 3: OD9 Precision Polish",
            "windows_5": tuple(float(x) for x in WINDOWS[:5]),
            "utility_6": tuple(float(x) for x in UTILITY),
            "passes": [
                {"rate": 4.0, "eta_h": 0.0006, "omission_drive": 0.30, "miss_drive": 0.16, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
                {"rate": 3.0, "eta_h": 0.0004, "omission_drive": 0.30, "miss_drive": 0.18, "run_practice": True,
                 "rest": {"rest_s": 60.0, "dpm_5ht_rest": 0.50, "rest_anchor_scale": 1.0, "rest_homeo_scale": 1.0}},
            ],
        },
    ],
}


# ---------------------------------------------------------------------------
# 1. Causal Shaping Judge & Plasticity Kernel (Bit-Exact to level5_v2_unified)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _judge_shaping(delta, shaping_windows_5):
    """Causal shaping window lookup; bit-exact to `behavior.core.judge` for OD9 bounds."""
    for i in range(5):
        if abs(delta) <= shaping_windows_5[i]:
            return i
    if abs(delta) <= shaping_windows_5[4] + 37.0:
        return 5
    return -1


@njit(cache=True)
def _v2_brain_frame_plasticity_shaping_5ms(
    f, n_frames,
    switch_val,
    x_on, x_off, min_rel,
    bin_l, bin_r, bin_ab,
    targets_flat, targets_starts,
    shaping_windows_5, shaping_utility_6,
    is_global_da, rate,
    n_aud, audio_scale, kcabp_scale,
    gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
    q_rate, alpha_p,
    cost, omission_drive, miss_drive,
    c_wait, k_inh, q_wait,
    n_dan_pool, g_us_exc_ns,
    nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
    ec50_d1, n1, q_des, d1_des_frac,
    ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
    k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    w_max, w_mid,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
    # Mutable state
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    dpm_5ht, rcam_g, rcam_a,
    et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
    et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
    et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
    aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
    aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
    aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
    c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1,
    g_us_pam, g_us_ppl1, sp_pam_f, sp_ppl1_f,
    nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
    r_dn_hz, r_vis_dn_ema, p_dn,
    gsp, gsn, gd1p, gd1n, d2_boost,
    pressed, last_up, downs, ups, n_down, n_up,
    j_ptr, emitted_k, new_down_k, dn_fired_f,
    sf_arr, si_arr,
):
    """Shaping-parameterized copy of `level5_v2_unified._v2_brain_frame_plasticity_5ms`."""
    u_l = 147
    u_r = 148
    u_ab = 128
    dt = 0.005
    t = (f + 1) * 5
    kc_vis_active = sf_arr[SF_KC_VIS_ACTIVE]
    any_dn_cd = si_arr[SI_ANY_DN_CD]

    # 4) Physical micro-switch polling
    for k in range(4):
        xj = switch_val[k]
        new_down_k[k] = 0
        if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n_frames * 5):
            pressed[k] = 1
            downs[k, n_down[k]] = t
            n_down[k] += 1
            new_down_k[k] = 1
        elif pressed[k] == 1 and xj <= x_off:
            pressed[k] = 0
            ups[k, n_up[k]] = t
            n_up[k] += 1
            last_up[k] = t

        if is_global_da:
            a_k = 1.0 if dn_fired_f[k] == 1 else 0.0
            if kc_vis_active > 0.0:
                p_dn[k] += alpha_p * (a_k - p_dn[k])
            r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

    if rate <= 0.0:
        return

    # 5) Causal DN motor efference copy gating CaM-primed AC1 + Turrigiano homeostasis
    for m in range(7):
        kd = LEFT_MBON_TO_DN[m]
        if dn_fired_f[kd] == 1:
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    et_l[m, u] = rcam_g[u]
            for ua in range(n_aud):
                aet_l[m, ua] = aef_l[m, ua]
        elif not is_global_da:
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    eff = rcam_g[u] - k_inh * et_l[m, u]
                    if eff > 0.0:
                        ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
            for ua in range(n_aud):
                effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                if effa > 0.0:
                    aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa
        if is_global_da:
            rt = gda_k_vis_target * r_vis_dn_ema[kd]
            hs = h_l[m] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
            h_l[m] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    for r in range(4):
        if dn_fired_f[r] == 1:
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    et_r[r, u] = rcam_g[u_l + u]
            for ua in range(n_aud):
                aet_r[r, ua] = aef_r[r, ua]
        elif not is_global_da:
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    eff = rcam_g[u_l + u] - k_inh * et_r[r, u]
                    if eff > 0.0:
                        ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
            for ua in range(n_aud):
                effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                if effa > 0.0:
                    aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa
        if is_global_da:
            rt = gda_k_vis_target * r_vis_dn_ema[r]
            hs = h_r[r] + gda_eta_h_syn * (rt - r_dn_hz[r]) * dt
            h_r[r] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    if kcabp_scale > 0.0:
        for a in range(6):
            kd = AB_MBON_TO_DN[a]
            if dn_fired_f[kd] == 1:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        et_a[a, u] = rcam_a[u]
                for ua in range(n_aud):
                    aet_a[a, ua] = aef_a[a, ua]
            elif not is_global_da:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        eff = rcam_a[u] - k_inh * et_a[a, u]
                        if eff > 0.0:
                            ew_a[a, u] += c_wait * (1.0 - q_wait) * eff
                for ua in range(n_aud):
                    effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                    if effa > 0.0:
                        aew_a[a, ua] += c_wait * (1.0 - q_wait) * effa
            if is_global_da:
                rt = gda_k_vis_target * r_vis_dn_ema[kd]
                hs = h_ab[a] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
                h_ab[a] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

    # 6) Causal Environment Judge (parameterized by shaping_windows_5 & shaping_utility_6)
    for k in range(4):
        emitted_k[k] = 0.0
        st_idx = targets_starts[k]
        en_idx = targets_starts[k + 1]
        ev = new_down_k[k] == 1
        if st_idx + j_ptr[k] < en_idx:
            target = targets_flat[st_idx + j_ptr[k]]
            if t - target > shaping_windows_5[4]:
                outc = 5
            elif ev:
                outc = _judge_shaping(t - target, shaping_windows_5)
            else:
                outc = -1
            if outc >= 0:
                emitted_k[k] = shaping_utility_6[outc]
                j_ptr[k] += 1

    # 7) US synaptic conductances into spiking COBA-2C PAM & PPL1 DANs
    if is_global_da:
        any_pos = 0.0; any_neg = 0.0; any_om = 0.0
        for k in range(4):
            ps = emitted_k[k]
            ev = new_down_k[k] == 1
            if ps > 0.0:
                any_pos += ps
            elif ps < 0.0:
                any_neg += (-ps) * miss_drive
            elif ev:
                any_om += omission_drive
        if any_pos > 0.0:
            net_p = any_pos - cost
            if net_p > 0.0:
                g_us_pam[0] += g_us_exc_ns * net_p
        neg_s = any_neg + any_om
        if neg_s > 0.0:
            g_us_ppl1[0] += g_us_exc_ns * neg_s
    else:
        for k in range(4):
            ev = new_down_k[k] == 1
            ps = emitted_k[k]
            if ps != 0.0:
                scp = ps if ps > 0.0 else ps * miss_drive
                ns = scp - (cost if ev else 0.0)
                if ns > 0.0:
                    g_us_pam[k] += g_us_exc_ns * ns
                elif ns < 0.0:
                    g_us_ppl1[k] += g_us_exc_ns * (-ns)
            elif ev:
                g_us_ppl1[k] += g_us_exc_ns * omission_drive

    # Nitric Oxide (NOS -> NO -> sGC -> cGMP) per compartment
    r_rest_hz = 2.0
    n_active_pools = 1 if is_global_da else 4
    for k in range(n_active_pools):
        rp_k = float(sp_pam_f[k]) / (float(n_dan_pool) * dt)
        rn_k = float(sp_ppl1_f[k]) / (float(n_dan_pool) * dt)
        nos_pam[k] = q_nos * nos_pam[k] + (1.0 - q_nos) * rp_k
        nos_ppl1[k] = q_nos * nos_ppl1[k] + (1.0 - q_nos) * rn_k
        ep = nos_pam[k] - r_rest_hz
        if ep < 0.0:
            ep = 0.0
        en_ = nos_ppl1[k] - r_rest_hz
        if en_ < 0.0:
            en_ = 0.0
        cgmp_pam[k] = q_cgmp * cgmp_pam[k] + (1.0 - q_cgmp) * (ep / (k_no_half_hz + ep))
        cgmp_ppl1[k] = q_cgmp * cgmp_ppl1[k] + (1.0 - q_cgmp) * (en_ / (k_no_half_hz + en_))
    if is_global_da:
        for k in range(1, 4):
            cgmp_pam[k] = cgmp_pam[0]
            cgmp_ppl1[k] = cgmp_ppl1[0]
    sf_arr[SF_CGMP_ACC] += 0.5 * (float(cgmp_pam.mean()) + float(cgmp_ppl1.mean()))

    # Dop1R1 (Gas phasic) & Dop1R2 (Gaq slow homeostatic recovery)
    for k in range(4):
        cp = c_pam[k]
        cn = c_ppl1[k]
        gp1 = (cp ** n1) / (cp ** n1 + ec50_d1 ** n1) if cp > 0.0 else 0.0
        gn1 = (cn ** n1) / (cn ** n1 + ec50_d1 ** n1) if cn > 0.0 else 0.0
        gd1p[k] = gp1
        gd1n[k] = gn1
        ph_p = gp1 - d1_des_frac * d1_des_pam[k]
        if ph_p < 0.0:
            ph_p = 0.0
        ph_n = gn1 - d1_des_frac * d1_des_ppl1[k]
        if ph_n < 0.0:
            ph_n = 0.0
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
        if exc2 < 0.0:
            exc2 = 0.0
        d2_boost[k] = 1.0 + dop1r2_homeo_gain * exc2

    # DPM 5-HT-gated MTM -> LTM consolidation + NO opponent updating
    ht_l = dpm_5ht[0]
    ht_r = dpm_5ht[1]
    ht_m = 0.5 * (ht_l + ht_r)
    g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
    g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)
    g_5ht_m = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > 0.0 else 0.0)
    anc_g = ltm_anchor_rate * dt
    anc_ab = ltm_anchor_rate_ab * dt
    inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)
    no_dt_g = nos_scale * k_no_opp * dt
    no_dt_ab = nos_scale * no_ab_scale * k_no_opp * dt

    for m in range(7):
        kd = LEFT_MBON_TO_DN[m]
        gp = gsp[kd]; gn = gsn[kd]
        b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
        h_step = homeo_rate * d2_boost[kd] * dt
        qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
        pk = p_dn[kd]
        cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
        for u in range(u_l):
            if bin_l[m, u] <= 0.0:
                continue
            if is_global_da:
                zk = et_l[m, u] - pk * rcam_g[u]
                zt = zk if zk > 0.0 else 0.0
                zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
            else:
                zt = et_l[m, u]
                zw = ew_l[m, u]
            cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
            cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
            cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
            cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
            dp = 0.0; dn = 0.0
            p1 = cpt_l[m, u] - theta_pka; p2 = cpw_l[m, u] - theta_pka
            p3 = cnt_l[m, u] - theta_pka; p4 = cnw_l[m, u] - theta_pka
            if p1 > 0.0:
                dp += rate * p1 * (w_max - wpf_l[m, u]) / w_max
                dn -= rate * p1 * wnf_l[m, u] / w_max
            if p2 > 0.0:
                dp -= rate * p2 * wpf_l[m, u] / w_max
                dn += rate * p2 * (w_max - wnf_l[m, u]) / w_max
            if p3 > 0.0:
                dp -= rate * p3 * wpf_l[m, u] / w_max
                dn += rate * p3 * (w_max - wnf_l[m, u]) / w_max
            if p4 > 0.0:
                dp += rate * p4 * (w_max - wpf_l[m, u]) / w_max
                dn -= rate * p4 * wnf_l[m, u] / w_max
            if no_dt_g > 0.0:
                nog = no_dt_g * (0.25 + 0.75 * rcam_g[u])
                dp += nog * (cgn * (w_max - wpf_l[m, u]) - cgp * wpf_l[m, u])
                dn += nog * (cgp * (w_max - wnf_l[m, u]) - cgn * wnf_l[m, u])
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
                if is_global_da:
                    zk = aet_l[m, ua] - pk * aef_l[m, ua]
                    zt = zk if zk > 0.0 else 0.0
                    zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                else:
                    zt = aet_l[m, ua]
                    zw = aew_l[m, ua]
                acpt_l[m, ua] = q_camp * acpt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                acpw_l[m, ua] = q_camp * acpw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                acnt_l[m, ua] = q_camp * acnt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                acnw_l[m, ua] = q_camp * acnw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                dp = 0.0; dn = 0.0
                p1 = acpt_l[m, ua] - theta_pka; p2 = acpw_l[m, ua] - theta_pka
                p3 = acnt_l[m, ua] - theta_pka; p4 = acnw_l[m, ua] - theta_pka
                if p1 > 0.0:
                    dp += rate * p1 * (w_max - awpf_l[m, ua]) / w_max
                    dn -= rate * p1 * awnf_l[m, ua] / w_max
                if p2 > 0.0:
                    dp -= rate * p2 * awpf_l[m, ua] / w_max
                    dn += rate * p2 * (w_max - awnf_l[m, ua]) / w_max
                if p3 > 0.0:
                    dp -= rate * p3 * awpf_l[m, ua] / w_max
                    dn += rate * p3 * (w_max - awnf_l[m, ua]) / w_max
                if p4 > 0.0:
                    dp += rate * p4 * (w_max - awpf_l[m, ua]) / w_max
                    dn -= rate * p4 * awnf_l[m, ua] / w_max
                if no_dt_g > 0.0:
                    nog = no_dt_g * (0.25 + 0.75 * aef_l[m, ua])
                    dp += nog * (cgn * (w_max - awpf_l[m, ua]) - cgp * awpf_l[m, ua])
                    dn += nog * (cgp * (w_max - awnf_l[m, ua]) - cgn * awnf_l[m, ua])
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
        pk = p_dn[r]
        cgp = cgmp_pam[r]; cgn = cgmp_ppl1[r]
        for u in range(u_r):
            if bin_r[r, u] <= 0.0:
                continue
            if is_global_da:
                zk = et_r[r, u] - pk * rcam_g[u_l + u]
                zt = zk if zk > 0.0 else 0.0
                zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
            else:
                zt = et_r[r, u]
                zw = ew_r[r, u]
            cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
            cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
            cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
            cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
            dp = 0.0; dn = 0.0
            p1 = cpt_r[r, u] - theta_pka; p2 = cpw_r[r, u] - theta_pka
            p3 = cnt_r[r, u] - theta_pka; p4 = cnw_r[r, u] - theta_pka
            if p1 > 0.0:
                dp += rate * p1 * (w_max - wpf_r[r, u]) / w_max
                dn -= rate * p1 * wnf_r[r, u] / w_max
            if p2 > 0.0:
                dp -= rate * p2 * wpf_r[r, u] / w_max
                dn += rate * p2 * (w_max - wnf_r[r, u]) / w_max
            if p3 > 0.0:
                dp -= rate * p3 * wpf_r[r, u] / w_max
                dn += rate * p3 * (w_max - wnf_r[r, u]) / w_max
            if p4 > 0.0:
                dp += rate * p4 * (w_max - wpf_r[r, u]) / w_max
                dn -= rate * p4 * wnf_r[r, u] / w_max
            if no_dt_g > 0.0:
                nog = no_dt_g * (0.25 + 0.75 * rcam_g[u_l + u])
                dp += nog * (cgn * (w_max - wpf_r[r, u]) - cgp * wpf_r[r, u])
                dn += nog * (cgp * (w_max - wnf_r[r, u]) - cgn * wnf_r[r, u])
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
                if is_global_da:
                    zk = aet_r[r, ua] - pk * aef_r[r, ua]
                    zt = zk if zk > 0.0 else 0.0
                    zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                else:
                    zt = aet_r[r, ua]
                    zw = aew_r[r, ua]
                acpt_r[r, ua] = q_camp * acpt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                acpw_r[r, ua] = q_camp * acpw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                acnt_r[r, ua] = q_camp * acnt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                acnw_r[r, ua] = q_camp * acnw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                dp = 0.0; dn = 0.0
                p1 = acpt_r[r, ua] - theta_pka; p2 = acpw_r[r, ua] - theta_pka
                p3 = acnt_r[r, ua] - theta_pka; p4 = acnw_r[r, ua] - theta_pka
                if p1 > 0.0:
                    dp += rate * p1 * (w_max - awpf_r[r, ua]) / w_max
                    dn -= rate * p1 * awnf_r[r, ua] / w_max
                if p2 > 0.0:
                    dp -= rate * p2 * awpf_r[r, ua] / w_max
                    dn += rate * p2 * (w_max - awnf_r[r, ua]) / w_max
                if p3 > 0.0:
                    dp -= rate * p3 * awpf_r[r, ua] / w_max
                    dn += rate * p3 * (w_max - awnf_r[r, ua]) / w_max
                if p4 > 0.0:
                    dp += rate * p4 * (w_max - awpf_r[r, ua]) / w_max
                    dn -= rate * p4 * awnf_r[r, ua] / w_max
                if no_dt_g > 0.0:
                    nog = no_dt_g * (0.25 + 0.75 * aef_r[r, ua])
                    dp += nog * (cgn * (w_max - awpf_r[r, ua]) - cgp * awpf_r[r, ua])
                    dn += nog * (cgp * (w_max - awnf_r[r, ua]) - cgn * awnf_r[r, ua])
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
            pk = p_dn[kd]
            cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
            for u in range(u_ab):
                if bin_ab[a, u] <= 0.0:
                    continue
                if is_global_da:
                    zk = et_a[a, u] - pk * rcam_a[u]
                    zt = zk if zk > 0.0 else 0.0
                    zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                else:
                    zt = et_a[a, u]
                    zw = ew_a[a, u]
                cpt_a[a, u] = q_camp * cpt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                cpw_a[a, u] = q_camp * cpw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                cnt_a[a, u] = q_camp * cnt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                cnw_a[a, u] = q_camp * cnw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                dp = 0.0; dn = 0.0
                p1 = cpt_a[a, u] - theta_pka; p2 = cpw_a[a, u] - theta_pka
                p3 = cnt_a[a, u] - theta_pka; p4 = cnw_a[a, u] - theta_pka
                if p1 > 0.0:
                    dp += rate * p1 * (w_max - wpf_a[a, u]) / w_max
                    dn -= rate * p1 * wnf_a[a, u] / w_max
                if p2 > 0.0:
                    dp -= rate * p2 * wpf_a[a, u] / w_max
                    dn += rate * p2 * (w_max - wnf_a[a, u]) / w_max
                if p3 > 0.0:
                    dp -= rate * p3 * wpf_a[a, u] / w_max
                    dn += rate * p3 * (w_max - wnf_a[a, u]) / w_max
                if p4 > 0.0:
                    dp += rate * p4 * (w_max - wpf_a[a, u]) / w_max
                    dn -= rate * p4 * wnf_a[a, u] / w_max
                if no_dt_ab > 0.0:
                    nog = no_dt_ab * (0.25 + 0.75 * rcam_a[u])
                    dp += nog * (cgn * (w_max - wpf_a[a, u]) - cgp * wpf_a[a, u])
                    dn += nog * (cgp * (w_max - wnf_a[a, u]) - cgn * wnf_a[a, u])
                dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                wp = wpf_a[a, u] + dp
                wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                wn = wnf_a[a, u] + dn
                wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                wps_a[a, u] = qc * wps_a[a, u] + (1.0 - qc) * wpf_a[a, u]
                wns_a[a, u] = qc * wns_a[a, u] + (1.0 - qc) * wnf_a[a, u]

            if audio_scale > 0.0:
                for ua in range(n_aud):
                    if is_global_da:
                        zk = aet_a[a, ua] - pk * aef_a[a, ua]
                        zt = zk if zk > 0.0 else 0.0
                        zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    else:
                        zt = aet_a[a, ua]
                        zw = aew_a[a, ua]
                    acpt_a[a, ua] = q_camp * acpt_a[a, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    acpw_a[a, ua] = q_camp * acpw_a[a, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    acnt_a[a, ua] = q_camp * acnt_a[a, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    acnw_a[a, ua] = q_camp * acnw_a[a, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = acpt_a[a, ua] - theta_pka; p2 = acpw_a[a, ua] - theta_pka
                    p3 = acnt_a[a, ua] - theta_pka; p4 = acnw_a[a, ua] - theta_pka
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - awpf_a[a, ua]) / w_max
                        dn -= rate * p1 * awnf_a[a, ua] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * awpf_a[a, ua] / w_max
                        dn += rate * p2 * (w_max - awnf_a[a, ua]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * awpf_a[a, ua] / w_max
                        dn += rate * p3 * (w_max - awnf_a[a, ua]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - awpf_a[a, ua]) / w_max
                        dn -= rate * p4 * awnf_a[a, ua] / w_max
                    if no_dt_ab > 0.0:
                        nog = no_dt_ab * (0.25 + 0.75 * aef_a[a, ua])
                        dp += nog * (cgn * (w_max - awpf_a[a, ua]) - cgp * awpf_a[a, ua])
                        dn += nog * (cgp * (w_max - awnf_a[a, ua]) - cgn * awnf_a[a, ua])
                    dp += h_step * (w_mid - awpf_a[a, ua]) + anc_ab * (awps_a[a, ua] - awpf_a[a, ua])
                    dn += h_step * (w_mid - awnf_a[a, ua]) + anc_ab * (awns_a[a, ua] - awnf_a[a, ua])
                    wp = awpf_a[a, ua] + dp
                    awpf_a[a, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = awnf_a[a, ua] + dn
                    awnf_a[a, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    awps_a[a, ua] = qc * awps_a[a, ua] + (1.0 - qc) * awpf_a[a, ua]
                    awns_a[a, ua] = qc * awns_a[a, ua] + (1.0 - qc) * awnf_a[a, ua]


@njit(cache=True)
def _simulate_v2_1d_shaping_compiled(
    n_frames,
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    gap_g_indptr, gap_g_indices, gap_g_w,
    gap_a_indptr, gap_a_indices, gap_a_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    kcgd_to_dan_w, kcabp_to_dan_w,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    s_epg_rest, ge_col_rest,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    aud_gains, targets_flat, targets_starts,
    shaping_windows_5, shaping_utility_6,
    is_global_da, rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, g_bar_a_dn_ns, vhm_a, km_a, qm_a, qm_a_1ms, vhh_a, kh_a, qh_a, qh_a_1ms,
    cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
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
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    w_slow_l, w_slow_r, w_slow_ab,
    x_on, x_off, min_rel, n_aud, kcabp_scale_f,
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
    j_ptr, emitted_k, new_down_k, dn_fired_f,
    dn_spikes_5x4, switch_val, sf_arr, si_arr,
):
    """Pure-@njit 1D shaping training loop reusing exact Level 5 v2 forward & VNC engines."""
    for f in range(n_frames):
        _v2_brain_frame_forward_5ms(
            f,
            x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
            dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
            w_shared_kc_to_kcabp,
            kcgd_indptr, kcgd_indices, kcgd_w,
            kcabp_indptr, kcabp_indices, kcabp_w,
            gap_g_indptr, gap_g_indices, gap_g_w,
            gap_a_indptr, gap_a_indices, gap_a_w,
            kcgd_to_dpm_w, dpm_to_kcgd_w,
            kcabp_to_dpm_w, dpm_to_kcabp_w,
            kcgd_to_dan_w, kcabp_to_dan_w,
            m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
            fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
            lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
            m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
            fb_col_indptr, fb_col_indices, fb_col_w,
            col_col_indptr, col_col_indices, col_col_w,
            col_p3_indptr, col_p3_indices, col_p3_w,
            pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
            s_epg_rest, ge_col_rest,
            bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
            aud_gains, is_global_da, rate,
            vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
            mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
            lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
            g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
            g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
            g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
            g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
            g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
            g_bar_a_kc_ns, g_bar_a_dn_ns, vhm_a, km_a, qm_a, qm_a_1ms, vhh_a, kh_a, qh_a, qh_a_1ms,
            cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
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
            g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
            g_p3_dn_ns, g_p3_lal_ns,
            w_slow_l, w_slow_r, w_slow_ab,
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
            et_l, ew_l, et_r, ew_r, et_a, ew_a,
            aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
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
            dn_fired_f, sf_arr, si_arr, dn_spikes_5x4,
        )
        _coba_vnc_5ms_1d_step(
            vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
            dn_spikes_5x4, vnc_coeffs, vnc_spikes, sf_arr, si_arr,
        )
        for k in range(4):
            switch_val[k] = vnc_st[k, CV_X_JOINT]
        _v2_brain_frame_plasticity_shaping_5ms(
            f, n_frames,
            switch_val,
            x_on, x_off, min_rel,
            bin_l, bin_r, bin_ab,
            targets_flat, targets_starts,
            shaping_windows_5, shaping_utility_6,
            is_global_da, rate,
            n_aud, audio_scale, kcabp_scale_f,
            gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
            q_rate, alpha_p,
            cost, omission_drive, miss_drive,
            c_wait, k_inh, q_wait,
            n_dan_pool, g_us_exc_ns,
            nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
            ec50_d1, n1, q_des, d1_des_frac,
            ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
            k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
            k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
            w_max, w_mid,
            tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab,
            dpm_5ht, rcam_g, rcam_a,
            et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
            et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
            et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
            aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
            aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
            aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
            c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1,
            g_us_pam, g_us_ppl1, sp_pam_f, sp_ppl1_f,
            nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
            r_dn_hz, r_vis_dn_ema, p_dn,
            gsp, gsn, gd1p, gd1n, d2_boost,
            pressed, last_up, downs, ups, n_down, n_up,
            j_ptr, emitted_k, new_down_k, dn_fired_f,
            sf_arr, si_arr,
        )


def run_v2_shaping_episode(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    connectomes=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    shaping_windows_5: np.ndarray | tuple[float, ...] = OD9_WINDOWS_5,
    shaping_utility_6: np.ndarray | tuple[float, ...] = OD9_UTILITY_6,
) -> dict:
    """Run one 1D Level 5 v2 episode under a causal `(shaping_windows_5, shaping_utility_6)` schedule."""
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    win_arr = np.ascontiguousarray(shaping_windows_5, dtype=np.float64)
    util_arr = np.ascontiguousarray(shaping_utility_6, dtype=np.float64)
    if win_arr.shape != (5,):
        raise ValueError(f"Expected shaping_windows_5 shape (5,), got {win_arr.shape}")
    if util_arr.shape != (6,):
        raise ValueError(f"Expected shaping_utility_6 shape (6,), got {util_arr.shape}")
    if not np.all(np.diff(win_arr) > 0.0):
        raise ValueError(f"shaping_windows_5 must be strictly increasing, got {win_arr}")

    is_global = regime == "global_da"
    t_wall0 = time.perf_counter()
    if connectomes is None:
        bconn, uconn, dconn, cconn = load_v2_connectomes()
    else:
        bconn, uconn, dconn, cconn = connectomes

    n = int(kc_l.shape[0])
    dur_ms = n * 5
    dt = 0.005
    u_l, u_r, u_ab = 147, 148, 128
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])
    n_dan_pool = int(cfg["n_dan_per_pool"])
    n_in = int(uconn["lal_w_in_dn"].shape[0])
    n_fb = int(cconn["m17_to_fb_signed"].shape[1])
    n_col = int(len(cconn["col_col_indptr"]) - 1)
    n_p3 = 24

    weights = _init_weights_and_homeo(init_state, bconn, uconn, w_max, n_aud)
    (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    ) = weights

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
    dan_bg_exc = rng.poisson(float(cfg["dan_bg_exc_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float64)
    dan_bg_inh = rng.poisson(float(cfg["dan_bg_inh_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float64)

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
    dan_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]), ref_steps=int(cfg["dan_ref_steps"]))
    dn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    cx_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=False)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    s_epg_rest = make_epg_heading_bump(cconn, 0.0, cfg)
    ge_col_rest = make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg)

    e_l = float(mbon_coba_coeffs[CC_E_L])
    q_vad = math.exp(-dt / float(cfg["tau_vpn_ad_s"]))
    q_aad = math.exp(-0.001 / float(cfg["tau_aud_ad_s"]))
    q_dn_ad = math.exp(-dt / 0.25)

    sub_kc = int(cfg["kc_substeps_per_ms"])
    dt_kc = 1.0 / float(sub_kc)
    q_sfa_kc = math.pow(float(kc_coeffs[KC_Q_SFA]), dt_kc)
    q_ca_kc = math.exp(-dt_kc / float(cfg["tau_ca_ms"]))
    vhm_a = float(cfg["shaker_v_half_m_mv"]); km_a = float(cfg["shaker_k_m_mv"]); tau_m_a = float(cfg["shaker_tau_m_ms"])
    vhh_a = float(cfg["shaker_v_half_h_mv"]); kh_a = float(cfg["shaker_k_h_mv"]); tau_h_a = float(cfg["shaker_tau_h_ms"])
    qm_a = math.exp(-dt_kc / tau_m_a); qh_a = math.exp(-dt_kc / tau_h_a)
    qm_a_1ms = math.exp(-1.0 / tau_m_a); qh_a_1ms = math.exp(-1.0 / tau_h_a)
    v_half_ca = float(cfg["cac_v_half_mv"]); k_ca_v = float(cfg["cac_k_mv"])
    qm_ca = math.exp(-dt_kc / float(cfg["cac_tau_m_ms"]))
    e_ca = float(cfg["e_ca_mv"]); v_ap_peak = float(cfg["v_ap_peak_mv"])
    cac_ca_dt_scale = float(cfg["cac_ca_per_mv_ms"]) * dt_kc

    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    k_ca = float(cfg["k_ca"]); k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / float(cfg["tau_cam_prime_ms"]))
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tag = math.exp(-5.0 / float(cfg["tau_tag_ms"]))
    tau_tap = float(cfg["gda_tau_cap_tap_ms"]) if is_global else float(cfg["tau_cap_tap_ms"])
    q_tap = math.exp(-5.0 / tau_tap)
    q_wait = math.exp(-5.0 / float(cfg["tau_cap_wait_ms"]))
    q_des = math.exp(-5.0 / float(cfg["tau_d1_des_ms"]))
    q_gq_up = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_up_s"]))
    q_gq_dn = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_dn_s"]))
    k_dunce = float(cfg["k_dunce"])
    q_camp = math.exp(-k_dunce * dt / float(cfg["tau_camp_s"]))
    q_syn = math.exp(-1.0 / float(cfg["tau_syn_ms"]))
    q_cx_syn = math.exp(-1.0 / float(cfg["cx_tau_syn_ms"]))
    q_rate = math.exp(-dt / float(cfg["gda_damped_tau_rate_s"]))
    alpha_p = 1.0 - math.exp(-dt / float(cfg["gda_tau_p_s"]))

    q_dan_syn = math.exp(-1.0 / float(cfg["tau_dan_syn_ms"]))
    q_us_1ms = math.exp(-1.0 / float(cfg["tau_us_ms"]))
    q_fac_1ms = math.exp(-1.0 / float(cfg["tau_da_fac_ms"]))
    q_rec_1ms = math.exp(-1.0 / float(cfg["tau_da_rec_ms"]))
    q_nos = math.exp(-dt / float(cfg["tau_nos_s"]))
    q_cgmp = math.exp(-dt / float(cfg["tau_cgmp_s"]))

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

    ad = np.zeros(295, dtype=np.float64); gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64); r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64); s_vpn = np.zeros(295, dtype=np.float64)

    m0_a = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_ca = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))

    v_g = np.full(295, e_l, dtype=np.float64); v_gp = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.float64); g_sfa_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64); m_ag = np.full(295, m0_a, dtype=np.float64)
    h_ag = np.full(295, h0_a, dtype=np.float64); m_cg = np.full(295, m0_ca, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64); g_exc_g = np.zeros(295, dtype=np.float64); buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64); v_ap = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.float64); g_sfa_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64); m_aa = np.full(u_ab, m0_a, dtype=np.float64)
    h_aa = np.full(u_ab, h0_a, dtype=np.float64); m_ca = np.full(u_ab, m0_ca, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64); g_drv_a = np.zeros(u_ab, dtype=np.float64); buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64); v_apl_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm_mv = np.full(2, e_l, dtype=np.float64); v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64); dpm_5ht = np.zeros(2, dtype=np.float64)

    ad_aud = np.zeros(n_aud, dtype=np.float64); v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32); sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64); gin_aud = np.zeros(n_aud, dtype=np.float64)

    dn_ad = np.array(d4_in[0], dtype=np.float64) if n > 0 else np.zeros(4, dtype=np.float64)
    dn_on = np.zeros(4, dtype=np.float64); v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32); sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64); g_in_vdn = np.zeros(16, dtype=np.float64)

    rcam_g = np.zeros(295, dtype=np.float64); rcam_a = np.zeros(u_ab, dtype=np.float64)
    et_l = np.zeros((7, u_l)); ew_l = np.zeros((7, u_l)); cpt_l = np.zeros((7, u_l)); cpw_l = np.zeros((7, u_l)); cnt_l = np.zeros((7, u_l)); cnw_l = np.zeros((7, u_l))
    et_r = np.zeros((4, u_r)); ew_r = np.zeros((4, u_r)); cpt_r = np.zeros((4, u_r)); cpw_r = np.zeros((4, u_r)); cnt_r = np.zeros((4, u_r)); cnw_r = np.zeros((4, u_r))
    et_a = np.zeros((6, u_ab)); ew_a = np.zeros((6, u_ab)); cpt_a = np.zeros((6, u_ab)); cpw_a = np.zeros((6, u_ab)); cnt_a = np.zeros((6, u_ab)); cnw_a = np.zeros((6, u_ab))
    aef_l = np.zeros((7, n_aud)); aet_l = np.zeros((7, n_aud)); aew_l = np.zeros((7, n_aud)); acpt_l = np.zeros((7, n_aud)); acpw_l = np.zeros((7, n_aud)); acnt_l = np.zeros((7, n_aud)); acnw_l = np.zeros((7, n_aud))
    aef_r = np.zeros((4, n_aud)); aet_r = np.zeros((4, n_aud)); aew_r = np.zeros((4, n_aud)); acpt_r = np.zeros((4, n_aud)); acpw_r = np.zeros((4, n_aud)); acnt_r = np.zeros((4, n_aud)); acnw_r = np.zeros((4, n_aud))
    aef_a = np.zeros((6, n_aud)); aet_a = np.zeros((6, n_aud)); aew_a = np.zeros((6, n_aud)); acpt_a = np.zeros((6, n_aud)); acpw_a = np.zeros((6, n_aud)); acnt_a = np.zeros((6, n_aud)); acnw_a = np.zeros((6, n_aud))

    vd_mbl = np.full(7, e_l); vs_mbl = np.full(7, e_l); ahp_mbl = np.zeros(7); ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7); ge_mbl = np.zeros(7); gi_mbl = np.zeros(7); sp_mbl = np.zeros(7, dtype=np.int64)
    vd_mbr = np.full(4, e_l); vs_mbr = np.full(4, e_l); ahp_mbr = np.zeros(4); ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4); ge_mbr = np.zeros(4); gi_mbr = np.zeros(4); sp_mbr = np.zeros(4, dtype=np.int64)
    vd_mbab = np.full(6, e_l); vs_mbab = np.full(6, e_l); ahp_mbab = np.zeros(6); ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6); ge_mbab = np.zeros(6); gi_mbab = np.zeros(6); sp_mbab = np.zeros(6, dtype=np.int64)
    vd_fbn6 = np.full(6, e_l); vs_fbn6 = np.full(6, e_l); ahp_fbn6 = np.zeros(6); ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8); s_fbn_prev = np.zeros(8); fbn_sp_tot = np.zeros(8, dtype=np.int64); s17 = np.zeros(17)

    c_pam = np.full(4, c0_da); c_ppl1 = np.full(4, c0_da)
    d1_des_pam = np.full(4, g1_0); d1_des_ppl1 = np.full(4, g1_0)
    gq_pam = np.full(4, g2_0); gq_ppl1 = np.full(4, g2_0)
    vd_pam = np.full((4, n_dan_pool), e_l); vs_pam = np.full((4, n_dan_pool), e_l); ahp_pam = np.zeros((4, n_dan_pool)); ref_pam = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_pam = np.full((4, n_dan_pool), da_u0); x_ves_pam = np.ones((4, n_dan_pool)); ge_bg_pam = np.zeros((4, n_dan_pool)); gi_bg_pam = np.zeros((4, n_dan_pool))
    s_pam_pool = np.zeros(4); g_us_pam = np.zeros(4); pam_sp_tot = np.zeros(4, dtype=np.int64); sp_pam_f = np.zeros(4, dtype=np.int64)
    vd_ppl1 = np.full((4, n_dan_pool), e_l); vs_ppl1 = np.full((4, n_dan_pool), e_l); ahp_ppl1 = np.zeros((4, n_dan_pool)); ref_ppl1 = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_ppl1 = np.full((4, n_dan_pool), da_u0); x_ves_ppl1 = np.ones((4, n_dan_pool)); ge_bg_ppl1 = np.zeros((4, n_dan_pool)); gi_bg_ppl1 = np.zeros((4, n_dan_pool))
    s_ppl1_pool = np.zeros(4); g_us_ppl1 = np.zeros(4); ppl1_sp_tot = np.zeros(4, dtype=np.int64); sp_ppl1_f = np.zeros(4, dtype=np.int64)
    nos_pam = np.full(4, r_rest_hz); nos_ppl1 = np.full(4, r_rest_hz); cgmp_pam = np.zeros(4); cgmp_ppl1 = np.zeros(4)

    r_dn_hz = np.zeros(4); r_vis_dn_ema = np.zeros(4); p_dn = np.full(4, 0.02)
    gsp = np.zeros(4); gsn = np.zeros(4); gd1p = np.zeros(4); gd1n = np.zeros(4); d2_boost = np.zeros(4)

    vd_fb = np.full(n_fb, e_l); vs_fb = np.full(n_fb, e_l); ahp_fb = np.zeros(n_fb); ref_fb = np.zeros(n_fb, dtype=np.int32); s_fb = np.zeros(n_fb); s_fb_prev = np.zeros(n_fb)
    vd_col = np.full(n_col, e_l); vs_col = np.full(n_col, e_l); ahp_col = np.zeros(n_col); ref_col = np.zeros(n_col, dtype=np.int32); s_col = np.zeros(n_col); s_col_prev = np.zeros(n_col)
    vd_p3 = np.full(n_p3, e_l); vs_p3 = np.full(n_p3, e_l); ahp_p3 = np.zeros(n_p3); ref_p3 = np.zeros(n_p3, dtype=np.int32); s_p3 = np.zeros(n_p3); s_p3_prev = np.zeros(n_p3)
    ge_fb_buf = np.zeros(n_fb); gi_fb_buf = np.zeros(n_fb); ge_col_buf = np.zeros(n_col); gi_col_buf = np.zeros(n_col); ge_p3_buf = np.zeros(n_p3); gi_p3_buf = np.zeros(n_p3)
    g_dn6_cx = np.zeros(6); g_lal18_cx = np.zeros(18); fb_sp_tot = np.zeros(n_fb, dtype=np.int64); col_sp_tot = np.zeros(n_col, dtype=np.int64); p3_sp_tot = np.zeros(n_p3, dtype=np.int64)

    vd_dn = np.full(4, e_l); vs_dn = np.full(4, e_l); ahp_dn = np.zeros(4); ref_dn = np.zeros(4, dtype=np.int32)
    m_a_dn = np.full(4, m0_a); h_a_dn = np.full(4, h0_a); s_bge = np.zeros(4); s_bgi = np.zeros(4)
    dn_sp_tot = np.zeros(4, dtype=np.int64); dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l); vs_in = np.full(n_in, e_l); ahp_in = np.zeros(n_in); ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in); s_in_prev = np.zeros(n_in); s_dn_in = np.zeros(4); s_dn_dir = np.zeros(4)
    g_dn_exc_dir = np.zeros(4); g_dn_inh_lal = np.zeros(4); in_sp_tot = np.zeros(n_in, dtype=np.int64)

    pressed = np.zeros(4, dtype=np.int8); last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64); ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64); n_up = np.zeros(4, dtype=np.int64)
    j_ptr = np.zeros(4, dtype=np.int64); emitted_k = np.zeros(4); new_down_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8); dn_spikes_5x4 = np.zeros((5, 4)); switch_val = np.zeros(4)
    vnc_spikes = np.zeros((4, 5), dtype=np.int64)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0; sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l; sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    kcabp_scale = float(cfg["kcabp_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])

    _simulate_v2_1d_shaping_compiled(
        n, kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"], uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["gap_kcgd_indptr"], uconn["gap_kcgd_indices"], uconn["gap_kcgd_w"],
        uconn["gap_kcabp_indptr"], uconn["gap_kcabp_indices"], uconn["gap_kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["kcgd_to_dan_w"], uconn["kcabp_to_dan_w"],
        uconn["m17_to_m17_signed"], uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"],
        uconn["fbn8_to_dan_signed"], dconn["m17_to_ppl1_signed"], dconn["m17_to_pam_signed"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"], uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        cconn["m17_to_fb_signed"], cconn["fb_to_pfl3_signed"], cconn["epg_to_pfl3_w"],
        cconn["fb_col_indptr"], cconn["fb_col_indices"], cconn["fb_col_w"],
        cconn["col_col_indptr"], cconn["col_col_indices"], cconn["col_col_w"],
        cconn["col_p3_indptr"], cconn["col_p3_indices"], cconn["col_p3_w"],
        cconn["pfl3_to_pfl3_w"], cconn["pfl3_to_dn6_w"], cconn["pfl3_to_lal18_w"],
        s_epg_rest, ge_col_rest,
        bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
        aud_gains, t_flat, starts,
        win_arr, util_arr,
        is_global, eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
        float(cfg["g_vpn_drive_ns"]), q_vad, float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]), float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]), float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]), float(cfg["g_dpm_to_mbon11_ns"]) * float(cfg["dpm_scale"]), float(cfg["dpm_scale"]),
        float(cfg["g_gap_kcgd_ns"]) * float(cfg["gap_scale"]), float(cfg["g_gap_kcabp_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_gap_apl_dpm_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * float(cfg["shaker_scale"]), float(cfg["g_bar_a_dn_ns"]) * float(cfg["shaker_scale"]),
        vhm_a, km_a, qm_a, qm_a_1ms, vhh_a, kh_a, qh_a, qh_a_1ms,
        float(cfg["cac_scale"]), v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
        sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
        float(cfg["g_aud_drive_ns"]), q_aad, float(cfg["g_aud_ad"]), float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64), q_dn_ad,
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
        k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
        q_rate, q_syn, q_cx_syn, float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]), float(cfg["fbn_dan_scale"]),
        n_dan_pool, float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]), q_dan_syn, q_us_1ms,
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_m17_to_dan_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_kc_to_dan_ns"]), float(cfg["g_dan_to_dan_ns"]),
        da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
        ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]), float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]), float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]), float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]), float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]), int(cfg["gda_cd_frames"]),
        bool(cfg["enable_cx_pfl3"]),
        float(cfg["g_fb_base_ns"]), float(cfg["g_m17_to_fb_ns"]), float(cfg["g_fb_to_col_ns"]),
        float(cfg["g_col_base_ns"]), float(cfg["g_col_to_col_ns"]),
        float(cfg["g_epg_to_pfl3_ns"]), float(cfg["g_col_to_pfl3_ns"]), float(cfg["g_fb_to_pfl3_ns"]),
        float(cfg["g_pfl3_to_pfl3_ns"]), float(cfg["g_pfl3_base_ns"]),
        float(cfg["g_pfl3_to_dn_ns"]), float(cfg["g_pfl3_to_lal_ns"]),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64), np.asarray(AB_W_SLOW_MIX, dtype=np.float64),
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]), min_rel, n_aud, kcabp_scale,
        float(cfg["gda_k_vis_target"]), float(cfg["gda_damped_eta_h_syn"]), float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]),
        alpha_p, float(cfg["cost"]),
        float(cfg["gda_omission_drive"]) if is_global else float(cfg["omission_drive"]),
        float(cfg["gda_miss_drive"]) if is_global else float(cfg["miss_drive"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(cfg["g_us_exc_ns"]),
        float(cfg["nos_scale"]), q_nos, float(cfg["k_no_half_hz"]), q_cgmp, float(cfg["k_no_opp"]), float(cfg["no_ab_scale"]),
        ec50_d1, n1, q_des, float(cfg["d1_des_frac"]),
        ec50_d2, q_gq_up, q_gq_dn, gq_basal, float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]), q_camp, k_dunce, float(cfg["theta_pka"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]),
        float(cfg["gda_ltm_anchor_rate"]) if is_global else float(cfg["ltm_anchor_rate"]),
        float(cfg["ltm_anchor_rate_ab"]),
        float(cfg["gda_homeo_rate"]) if is_global else float(cfg["homeo_rate"]),
        w_max, w_mid,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(AB_TAU_CONS_S, dtype=np.float64),
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r, wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r, awpf_a, awnf_a, awps_a, awns_a,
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
        j_ptr, emitted_k, new_down_k, dn_fired_f,
        dn_spikes_5x4, switch_val, sf_arr, si_arr,
    )

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    downs_list = [downs[k, : n_down[k]].copy() for k in range(4)]
    ups_list = [ups[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs_list[k], ups_list[k], min_rel)

    dur = max(n * 0.005, 1e-6)
    holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]
    state_out = (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    )
    return dict(
        embodied=False,
        mode="1d_vnc",
        step_mode="5ms",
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
        wall_s=round(time.perf_counter() - t_wall0, 3),
    )


# ---------------------------------------------------------------------------
# 2. 3-Stage Behavioral Shaping Trainer & Evaluation
# ---------------------------------------------------------------------------

def train_shaping_seed(
    seed: int,
    *,
    regime: str = "compartment_da",
    schedule: dict | None = None,
    connectomes=None,
    eval_every_stage: bool = True,
    full_controls: bool = True,
) -> dict:
    """Train one seed via 3-stage behavioral shaping strictly on `singles_train` and `practice`."""
    t0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    is_global = regime == "global_da"
    if schedule is None:
        schedule = REGIME_B_SHAPING_SCHEDULE if is_global else REGIME_A_SHAPING_SCHEDULE

    off = 5000 if is_global else 0
    # Strict train/test split: ONLY load training splits here
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")

    st = None
    pass1_tr_state = None
    stage_progression: list[dict] = []
    if eval_every_stage:
        pt0 = _eval_curve_point_1d(seed, None, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)
        stage_progression.append(dict(
            stage_index=0,
            stage_name="initial",
            stage_label="Initial (Untrained)",
            pass_num=0,
            metrics=pt0,
            wall_s=round(time.perf_counter() - t0, 1),
        ))

    global_pass = 0
    n_stages = len(schedule["stages"])
    for st_idx, stage in enumerate(schedule["stages"], start=1):
        win_5 = tuple(float(x) for x in stage["windows_5"])
        util_6 = tuple(float(x) for x in stage["utility_6"])
        for p_cfg in stage["passes"]:
            global_pass += 1
            patch = {
                "gda_rate" if is_global else "rate": float(p_cfg["rate"]),
                "gda_omission_drive" if is_global else "omission_drive": float(p_cfg["omission_drive"]),
                "gda_miss_drive" if is_global else "miss_drive": float(p_cfg["miss_drive"]),
            }
            if "cost" in p_cfg:
                patch["cost"] = float(p_cfg["cost"])
            if is_global and "eta_h" in p_cfg:
                patch["gda_damped_eta_h_syn"] = float(p_cfg["eta_h"])
            cfg_p = dict(DEFAULT_V2_UNIFIED_CFG, **patch)
            rest_kw = dict(p_cfg.get("rest", {"rest_s": 60.0 if is_global else 120.0, "dpm_5ht_rest": 0.50 if is_global else 0.55, "rest_anchor_scale": 1.0 if is_global else 0.80, "rest_homeo_scale": 1.0}))

            tr = run_v2_shaping_episode(
                kl_st, kr_st, d4_st, t_st,
                seed=seed,
                rng_seed=seed * 100 + off + global_pass * 10 + 1,
                regime=regime,
                training=True,
                init_state=st,
                cfg=cfg_p,
                connectomes=connectomes,
                shaping_windows_5=win_5,
                shaping_utility_6=util_6,
            )
            st = rest_consolidation_step(tr["state"], bconn, uconn, cfg_p, is_global=is_global, **rest_kw)
            if global_pass == 1:
                pass1_tr_state = st

            if p_cfg.get("run_practice", True):
                pr = run_v2_shaping_episode(
                    kl_pr, kr_pr, d4_pr, t_pr,
                    seed=seed,
                    rng_seed=seed * 100 + off + global_pass * 10 + 5,
                    regime=regime,
                    training=True,
                    init_state=st,
                    cfg=cfg_p,
                    connectomes=connectomes,
                    shaping_windows_5=win_5,
                    shaping_utility_6=util_6,
                )
                st = rest_consolidation_step(pr["state"], bconn, uconn, cfg_p, is_global=is_global, **rest_kw)

        if eval_every_stage and st_idx < n_stages:
            pt = _eval_curve_point_1d(seed, st, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)
            stage_progression.append(dict(
                stage_index=st_idx,
                stage_name=stage["name"],
                stage_label=stage["label"],
                pass_num=global_pass,
                metrics=pt,
                wall_s=round(time.perf_counter() - t0, 1),
            ))

    if full_controls:
        final_eval = _eval_full_controls_1d(seed, st, pass1_tr_state, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)
    else:
        final_eval = _eval_curve_point_1d(seed, st, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)

    song_key = "trained" if is_global else "av_sync"
    last_stage = schedule["stages"][-1]
    stage_progression.append(dict(
        stage_index=n_stages,
        stage_name=last_stage["name"],
        stage_label=last_stage["label"],
        pass_num=global_pass,
        metrics={
            "singles": {"trained": final_eval["singles"]["trained"], "rotated": final_eval["singles"]["rotated"]},
            "chords_post": {"trained": final_eval["chords_post"]["trained"], "rotated": final_eval["chords_post"]["rotated"]},
            "song": {song_key: final_eval["song"][song_key], "rotated": final_eval["song"]["rotated"]},
        },
        wall_s=round(time.perf_counter() - t0, 1),
    ))
    final_eval["stage_progression"] = stage_progression
    final_eval["train_meta"] = dict(
        regime=regime,
        schedule_name=schedule.get("name", "custom"),
        total_passes=global_pass,
        seed_wall_s=round(time.perf_counter() - t0, 2),
    )
    return dict(seed=int(seed), regime=regime, eval=final_eval, final_state=st)


# ---------------------------------------------------------------------------
# 3. Seed 7201 3D MuJoCo & MANC v1.2.3 Transfer (Tethered & Compliant)
# ---------------------------------------------------------------------------

def _score_embodied_with_timing(seed: int, phase: str, res: dict, targets_per_key, *, rotate: bool = False) -> dict:
    row = _score_embodied(seed, phase, res, targets_per_key, rotate=rotate)
    downs = [res["downs"][(k - 1) % 4] for k in range(4)] if rotate else list(res["downs"])
    hit_offsets = []
    for k in range(4):
        t = targets_per_key[k]
        d = downs[k]
        j = replay_score(d, t, np.empty(0, dtype=np.int64), 2, 0)
        a = audit(t, d, j)
        hit_offsets.extend(a["offsets"][a["hit"]].tolist())
    row["mean_dt_ms"] = round(float(np.mean(hit_offsets)), 2) if hit_offsets else None
    return row


def _worker_embodied_task(task: tuple) -> tuple[str, dict]:
    kind = task[0]
    if kind == "sty3d":
        _, label, seed, sc_phase, kl, kr, d4, t_k, rseed, st, voff, mode_name = task
        connectomes = load_v2_connectomes()
        r = run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="compartment_da",
            training=False, init_state=st, cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=connectomes,
            visual_off=voff, audio_mode="muted" if voff else "sync",
            embodied=True, mode=mode_name, step_mode="5ms",
        )
        return label, dict(
            trained=_score_embodied_with_timing(seed, sc_phase, r, t_k),
            rotated=_score_embodied_with_timing(seed, sc_phase, r, t_k, rotate=True),
        )
    elif kind == "manc3d":
        _, label, seed, sc_phase, kl, kr, d4, t_k, rseed, st, voff, mode_name = task
        connectomes = load_v2_connectomes()
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)
        dn_1ms, _downs_1d = extract_v2_eval_dn_spikes(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, init_state=st,
            connectomes=connectomes, cfg=DEFAULT_V2_UNIFIED_CFG, regime="compartment_da",
            visual_off=voff, audio_mode="muted" if voff else "sync",
        )
        body = MancEmbodiedBody(conn=mconn, mode=mode_name, readout_w=ro_sel)
        n_frames = len(dn_1ms) // 5
        t_m0 = time.perf_counter()
        for f in range(n_frames):
            body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
        wall_m = time.perf_counter() - t_m0
        m_res = body.get_metrics()
        m_res["ms_per_sim_s"] = round((wall_m * 1000.0) / max(len(dn_1ms) * 0.001, 1e-6), 2)
        return label, dict(
            trained=_score_embodied_with_timing(seed, sc_phase, m_res, t_k),
            rotated=_score_embodied_with_timing(seed, sc_phase, m_res, t_k, rotate=True),
        )
    raise ValueError(f"Unknown task kind {kind!r}")


def eval_seed7201_embodied_and_manc(
    shaped_state_7201: tuple[np.ndarray, ...],
    *,
    max_workers: int = 5,
) -> dict:
    """Evaluate Seed 7201 Stage-3 shaped weights on 3D MuJoCo & MANC v1.2.3 (tethered + compliant)."""
    t0 = time.perf_counter()
    seed = 7201
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    tasks = []
    for ph, sc_ph, kl_e, kr_e, d4_e, t_e, r_off in (
        ("singles", "singles", kl_si, kr_si, d4_si, t_si, 10),
        ("chords_post", "chords", kl_ch, kr_ch, d4_ch, t_ch, 35),
        ("song", "song", kl_sg, kr_sg, d4_sg, t_sg, 40),
    ):
        rseed = seed * 100 + r_off
        tasks.append(("sty3d", f"sty_teth_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, False, "tethered"))
        tasks.append(("sty3d", f"sty_teth_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, True, "tethered"))
        tasks.append(("manc3d", f"manc_teth_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, False, "tethered"))
        tasks.append(("manc3d", f"manc_teth_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, True, "tethered"))
        tasks.append(("manc3d", f"manc_comp_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, False, "compliant"))
        tasks.append(("manc3d", f"manc_comp_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, shaped_state_7201, True, "compliant"))

    ep_results = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as pool:
        for lbl, res in pool.map(_worker_embodied_task, tasks):
            ep_results[lbl] = res

    def _pack(prefix: str) -> dict:
        block = {}
        for ph in ("singles", "chords_post", "song"):
            tr = ep_results[f"{prefix}_{ph}_tr"]
            vo = ep_results[f"{prefix}_{ph}_vo"]
            block[ph] = dict(trained=tr["trained"], rotated=tr["rotated"], visual_off=vo["trained"])
        return block

    return dict(
        seed=seed,
        total_wall_s=round(time.perf_counter() - t0, 2),
        stylized_20_mujoco_3d_tethered=_pack("sty_teth"),
        manc_v123_3d_tethered=_pack("manc_teth"),
        manc_v123_3d_compliant=_pack("manc_comp"),
    )


# ---------------------------------------------------------------------------
# 4. Aggregation, Reporting & Full 6-Seed Study Runner
# ---------------------------------------------------------------------------

def _aggregate_phase_arms_shaping(per_seed: dict, seeds, phase_arms) -> dict:
    """Aggregate metrics across seeds including recall, misses, mean_dt_ms, and judgment counts."""
    agg = _aggregate_phase_arms(per_seed, seeds, phase_arms)
    for phase, arms in phase_arms:
        for arm in arms:
            rows = [per_seed[str(int(s))][phase][arm] for s in seeds]
            dts = [r.get("mean_dt_ms") for r in rows if r.get("mean_dt_ms") is not None]
            agg[phase][arm]["mean_dt_ms"] = round(float(np.mean(dts)), 2) if dts else None
            if "first_hit_per_note" in rows[0]:
                agg[phase][arm]["first_hit_per_note"] = float(np.mean([r["first_hit_per_note"] for r in rows]))
            if "misses" in rows[0]:
                agg[phase][arm]["misses_mean"] = float(np.mean([r["misses"] for r in rows]))
                agg[phase][arm]["misses_total"] = int(sum(int(r["misses"]) for r in rows))
                agg[phase][arm]["notes_total"] = int(sum(int(r["notes"]) for r in rows))
            if "judgment_counts" in rows[0]:
                jtot = np.sum([r["judgment_counts"] for r in rows], axis=0)
                agg[phase][arm]["judgment_counts_total"] = [int(x) for x in jtot]
                agg[phase][arm]["judgment_counts_mean"] = [round(float(x), 2) for x in (jtot / len(rows))]
    return agg


def _aggregate_stage_progression(per_seed: dict, seeds, phase_arms) -> list[dict]:
    n_pts = len(per_seed[str(int(seeds[0]))]["stage_progression"])
    out = []
    for idx in range(n_pts):
        ref_pt = per_seed[str(int(seeds[0]))]["stage_progression"][idx]
        per_seed_pt = {
            str(int(s)): per_seed[str(int(s))]["stage_progression"][idx]["metrics"]
            for s in seeds
        }
        out.append(dict(
            stage_index=ref_pt["stage_index"],
            stage_name=ref_pt["stage_name"],
            stage_label=ref_pt["stage_label"],
            pass_num=ref_pt["pass_num"],
            mean=_aggregate_phase_arms_shaping(per_seed_pt, seeds, phase_arms),
        ))
    return out


def _worker_shaping_seed(task: tuple[int, str, dict]) -> tuple[int, str, dict]:
    seed, regime, sched = task
    connectomes = load_v2_connectomes()
    res = train_shaping_seed(int(seed), regime=regime, schedule=sched, connectomes=connectomes)
    si = res["eval"]["singles"]["trained"]
    ch = res["eval"]["chords_post"]["trained"]
    sg_k = "trained" if regime == "global_da" else "av_sync"
    sg = res["eval"]["song"][sg_k]
    print(
        f"[{regime[:4].upper()} seed_{seed}] ({res['eval']['train_meta']['seed_wall_s']:.1f}s) "
        f"si={si['lazer_acc']*100:5.2f}/{si['exact_keys']*100:5.2f} fh={si['first_hit_per_note']*100:4.1f}% | "
        f"chPost={ch['lazer_acc']*100:5.2f}/{ch['chord_exact_keys']*100:5.2f} fh={ch['first_hit_per_note']*100:4.1f}% | "
        f"song={sg['lazer_acc']*100:5.2f}/{sg['exact_keys']*100:5.2f} fh={sg['first_hit_per_note']*100:4.1f}%",
        flush=True,
    )
    return int(seed), regime, res


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def render_readme(summary: dict) -> str:
    a_dev = summary["regime_a_compartment_da"]["dev_3seed"]
    a_oos = summary["regime_a_compartment_da"]["oos_3seed"]
    a_all = summary["regime_a_compartment_da"]["all_6seed"]
    sp_a = summary["single_pass_v2_ref"]["all_6seed"]
    fx_a = summary["fixed_od9_spaced_ref"]["regime_a_all_6seed"]

    b_dev = summary["regime_b_global_da"]["dev_3seed"]
    b_oos = summary["regime_b_global_da"]["oos_3seed"]
    b_all = summary["regime_b_global_da"]["all_6seed"]
    fx_b = summary["fixed_od9_spaced_ref"]["regime_b_all_6seed"]

    mj = summary["seed7201_embodied_transfer"]

    lines = [
        "# Level 5 v2 3-Stage Behavioral Shaping Campaign (`level5-v2-shaping-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](shaping_v2_weights.npz) · [Implementation](../../synapses/level5_v2_shaping_training.py) · [Tests](../../tests/test_level5_v2_shaping_training.py)",
        "",
        "Causal 3-stage operant shaping (**Hit Notes First -> Tighten Timing -> OD9 Precision Polish**) on the bug-fixed 100% conductance-based (`COBA`, 1 ms) Level 5 v2 unified brain (`synapses/level5_v2_unified.py`), trained strictly on `singles_train` and `practice` (zero test-split leakage, zero backprop, exact unmodified OD9 `behavior/core.py` test evaluation).",
        "",
        "## 1. Regime A (`compartment_da`) 6-Seed Head-to-Head vs Fixed-OD9 Spaced & Single-Pass",
        "",
        "| Task | Arm | Shaping Dev (`7201–7203`) Acc / Exact | **Shaping OOS (`7301–7303`) Acc / Exact** | **Shaping 6-Seed Acc / Exact (FH%)** | Fixed-OD9 Spaced 6-Seed Acc / Exact (FH%) | Single-Pass 6-Seed Acc / Exact | Gain vs Fixed-OD9 (`Acc` / `Exact` / `FH`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            d = a_dev[phase][arm]
            o = a_oos[phase][arm]
            a = a_all[phase][arm]
            f = fx_a[phase][arm]
            s = sp_a[phase][arm]
            is_ch = phase in ("chords", "chords_post")
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            fe = f["chord_exact_keys"] if is_ch and f["chord_exact_keys"] is not None else f["exact_keys"]
            se = s["chord_exact_keys"] if is_ch and s["chord_exact_keys"] is not None else s["exact_keys"]
            dfh = (a["first_hit_per_note"] - f["first_hit_per_note"]) * 100.0
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}% ({a['first_hit_per_note']*100:.1f}%)** | "
                f"{f['lazer_acc']*100:.2f}% / {fe*100:.2f}% ({f['first_hit_per_note']*100:.1f}%) | "
                f"{s['lazer_acc']*100:.2f}% / {se*100:.2f}% | "
                f"{(a['lazer_acc']-f['lazer_acc'])*100:+.2f}% / {(ae-fe)*100:+.2f}% / {dfh:+.1f}% |"
            )

    def _fmt_dt(v, digits: int = 1) -> str:
        return f"{v:+.{digits}f}ms" if v is not None else "—"

    lines.extend([
        "",
        "### Regime A Stage-by-Stage Progression (`all_6seed`)",
        "",
        "| Stage | Passes | `singles` Acc / Exact / FH% (`dt`) | `chords_post` Acc / Exact / FH% (`dt`) | `song` (`av_sync`) Acc / Exact / FH% (`dt`) |",
        "|---|---:|---:|---:|---:|",
    ])
    for pt in summary["regime_a_compartment_da"]["stage_progression_6seed"]:
        m = pt["mean"]
        si = m["singles"]["trained"]
        ch = m["chords_post"]["trained"]
        sg = m["song"]["av_sync"]
        lines.append(
            f"| {pt['stage_label']} | {pt['pass_num']} | "
            f"{si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% / {si['first_hit_per_note']*100:.1f}% (`{_fmt_dt(si.get('mean_dt_ms'))}`) | "
            f"{ch['lazer_acc']*100:.2f}% / {ch['chord_exact_keys']*100:.2f}% / {ch['first_hit_per_note']*100:.1f}% (`{_fmt_dt(ch.get('mean_dt_ms'))}`) | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}% / {sg['first_hit_per_note']*100:.1f}%** (`{_fmt_dt(sg.get('mean_dt_ms'))}`) |"
        )

    lines.extend([
        "",
        "### Regime A Judgment Count Breakdown (`all_6seed` Total `[Perf, Great, Good, Ok, Meh, Miss]`)",
        "",
        "| Task | Method | `[Perf, Great, Good, Ok, Meh, Miss]` | Miss Rate | Downs / Note | Utility |",
        "|---|---|---|---:|---:|---:|",
    ])
    for ph, arm in (("singles", "trained"), ("chords_post", "trained"), ("song", "av_sync")):
        a = a_all[ph][arm]
        f = fx_a[ph][arm]
        lines.append(
            f"| `{ph}` | Shaping (`level5-v2-shaping-001`) | `{a['judgment_counts_total']}` | "
            f"**{a['misses_total']/a['notes_total']*100:.1f}%** | {a['total_downs']:.1f} | **{a['utility']:+.3f}** |"
        )
        lines.append(
            f"| `{ph}` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `{f['judgment_counts_total']}` | "
            f"{f['misses_total']/f['notes_total']*100:.1f}% | {f['total_downs']:.1f} | {f['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## 2. Regime B (`global_da`, 1-Channel Animal-Level DA) 6-Seed Shaping vs Fixed-OD9 Spaced",
        "",
        "| Task | Arm | Shaping Dev Acc / Exact | **Shaping OOS Acc / Exact** | **Shaping 6-Seed Acc / Exact (FH%)** | Fixed-OD9 Spaced 6-Seed Acc / Exact (FH%) | Gain vs Fixed-OD9 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for phase, arms in GLOBAL_PHASE_ARMS:
        for arm in arms:
            d = b_dev[phase][arm]
            o = b_oos[phase][arm]
            a = b_all[phase][arm]
            f = fx_b[phase][arm]
            is_ch = phase == "chords_post"
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            fe = f["chord_exact_keys"] if is_ch and f["chord_exact_keys"] is not None else f["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}% ({a['first_hit_per_note']*100:.1f}%)** | "
                f"{f['lazer_acc']*100:.2f}% / {fe*100:.2f}% ({f['first_hit_per_note']*100:.1f}%) | "
                f"{(a['lazer_acc']-f['lazer_acc'])*100:+.2f}% / {(ae-fe)*100:+.2f}% |"
            )

    lines.extend([
        "",
        "### Regime B Stage-by-Stage Progression (`all_6seed`)",
        "",
        "| Stage | Passes | `singles` Acc / Exact / FH% (`dt`) | `chords_post` Acc / Exact / FH% (`dt`) | `song` Acc / Exact / FH% (`dt`) |",
        "|---|---:|---:|---:|---:|",
    ])
    for pt in summary["regime_b_global_da"]["stage_progression_6seed"]:
        m = pt["mean"]
        si = m["singles"]["trained"]
        ch = m["chords_post"]["trained"]
        sg = m["song"]["trained"]
        lines.append(
            f"| {pt['stage_label']} | {pt['pass_num']} | "
            f"{si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% / {si['first_hit_per_note']*100:.1f}% (`{_fmt_dt(si.get('mean_dt_ms'))}`) | "
            f"{ch['lazer_acc']*100:.2f}% / {ch['chord_exact_keys']*100:.2f}% / {ch['first_hit_per_note']*100:.1f}% (`{_fmt_dt(ch.get('mean_dt_ms'))}`) | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}% / {sg['first_hit_per_note']*100:.1f}%** (`{_fmt_dt(sg.get('mean_dt_ms'))}`) |"
        )

    lines.extend([
        "",
        "### Regime B Judgment Count Breakdown (`all_6seed` Total `[Perf, Great, Good, Ok, Meh, Miss]`)",
        "",
        "| Task | Method | `[Perf, Great, Good, Ok, Meh, Miss]` | Miss Rate | Downs / Note | Utility |",
        "|---|---|---|---:|---:|---:|",
    ])
    for ph, arm in (("singles", "trained"), ("chords_post", "trained"), ("song", "trained")):
        a = b_all[ph][arm]
        f = fx_b[ph][arm]
        lines.append(
            f"| `{ph}` | Shaping (`level5-v2-shaping-001`) | `{a['judgment_counts_total']}` | "
            f"**{a['misses_total']/a['notes_total']*100:.1f}%** | {a['total_downs']:.1f} | **{a['utility']:+.3f}** |"
        )
        lines.append(
            f"| `{ph}` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `{f['judgment_counts_total']}` | "
            f"{f['misses_total']/f['notes_total']*100:.1f}% | {f['total_downs']:.1f} | {f['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## 3. Seed `7201` Zero-Shot Transfer to `MANC v1.2.3` (1,394 Neurons) + 3D MuJoCo Legs",
        "",
        "| Task | Body / Thorax | Arm | Acc / Exact | FH% | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) | Max Pitch / Roll (`deg`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for ph in ("singles", "chords_post", "song"):
        for cond, label in (
            ("stylized_20_mujoco_3d_tethered", "Stylized 20-VNC + 3D (`tethered`)"),
            ("manc_v123_3d_tethered", "MANC v1.2.3 + 3D (`tethered`)"),
            ("manc_v123_3d_compliant", "MANC v1.2.3 + 3D (`compliant` 2-DoF)"),
        ):
            for arm in ("trained", "rotated", "visual_off"):
                r = mj[cond][ph][arm]
                ex = r["chord_exact_keys"] if ph == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
                dt_s = f"{r['mean_dt_ms']:+.2f}" if r.get("mean_dt_ms") is not None else "—"
                lines.append(
                    f"| `{ph}` | {label} | `{arm}` | **{r['lazer_acc']*100:.2f}% / {ex*100:.2f}%** | "
                    f"{r['first_hit_per_note']*100:.1f}% | {r['utility']:+.3f} | {dt_s} | "
                    f"{r['peak_contact_n']:.2f} | {r['max_abs_pitch_deg']:.2f}° / {r['max_abs_roll_deg']:.2f}° |"
                )

    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_shaping_training.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(
    out: Path = OUT,
    *,
    max_workers: int = 5,
    regime_a_schedule: dict = REGIME_A_SHAPING_SCHEDULE,
    regime_b_schedule: dict = REGIME_B_SHAPING_SCHEDULE,
) -> dict:
    """Run the full 6-seed Regime A + Regime B 3-stage shaping study + Seed 7201 MANC 3D transfer."""
    if max_workers > 5:
        raise ValueError(f"CPU budget requires max_workers <= 5, got {max_workers}")
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)

    tasks = (
        [(int(s), "compartment_da", regime_a_schedule) for s in ALL_SEEDS]
        + [(int(s), "global_da", regime_b_schedule) for s in ALL_SEEDS]
    )
    comp_per_seed: dict[str, dict] = {}
    comp_states: dict[int, tuple[np.ndarray, ...]] = {}
    gda_per_seed: dict[str, dict] = {}
    gda_states: dict[int, tuple[np.ndarray, ...]] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for seed, regime, res in pool.map(_worker_shaping_seed, tasks):
            if regime == "compartment_da":
                comp_per_seed[str(seed)] = res["eval"]
                comp_states[seed] = res["final_state"]
            else:
                gda_per_seed[str(seed)] = res["eval"]
                gda_states[seed] = res["final_state"]

    weights_path = save_trained_weights_npz(out / "shaping_v2_weights.npz", comp_states, gda_states)
    mj_transfer = eval_seed7201_embodied_and_manc(comp_states[7201], max_workers=max_workers)

    sp_summary = json.loads(SINGLE_PASS_SUMMARY_JSON.read_text(encoding="utf8"))
    fx_summary = json.loads(SPACED_BASELINE_SUMMARY_JSON.read_text(encoding="utf8"))
    dev_seeds = list(LANE_SEEDS)
    oos_seeds = [int(s) for s in ALL_SEEDS if s not in LANE_SEEDS]

    comp_curve_arms = (
        ("singles", ("trained", "rotated")),
        ("chords_post", ("trained", "rotated")),
        ("song", ("av_sync", "rotated")),
    )
    gda_curve_arms = (
        ("singles", ("trained", "rotated")),
        ("chords_post", ("trained", "rotated")),
        ("song", ("trained", "rotated")),
    )

    fx_a_per = fx_summary["regime_a_compartment_da"]["per_seed"]
    fx_b_per = fx_summary["regime_b_global_da"]["per_seed"]

    summary = dict(
        study="level5-v2-shaping-001",
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=list(ALL_SEEDS),
        train_splits=list(TRAIN_SPLITS),
        eval_splits=list(EVAL_SPLITS),
        schedules=dict(compartment_da=regime_a_schedule, global_da=regime_b_schedule),
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        regime_a_compartment_da=dict(
            dev_3seed=_aggregate_phase_arms_shaping(comp_per_seed, dev_seeds, COMPARTMENT_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms_shaping(comp_per_seed, oos_seeds, COMPARTMENT_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms_shaping(comp_per_seed, ALL_SEEDS, COMPARTMENT_PHASE_ARMS),
            stage_progression_dev=_aggregate_stage_progression(comp_per_seed, dev_seeds, comp_curve_arms),
            stage_progression_oos=_aggregate_stage_progression(comp_per_seed, oos_seeds, comp_curve_arms),
            stage_progression_6seed=_aggregate_stage_progression(comp_per_seed, ALL_SEEDS, comp_curve_arms),
            per_seed=comp_per_seed,
        ),
        regime_b_global_da=dict(
            seeds=list(ALL_SEEDS),
            dev_3seed=_aggregate_phase_arms_shaping(gda_per_seed, dev_seeds, GLOBAL_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms_shaping(gda_per_seed, oos_seeds, GLOBAL_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms_shaping(gda_per_seed, ALL_SEEDS, GLOBAL_PHASE_ARMS),
            stage_progression_dev=_aggregate_stage_progression(gda_per_seed, dev_seeds, gda_curve_arms),
            stage_progression_oos=_aggregate_stage_progression(gda_per_seed, oos_seeds, gda_curve_arms),
            stage_progression_6seed=_aggregate_stage_progression(gda_per_seed, ALL_SEEDS, gda_curve_arms),
            per_seed=gda_per_seed,
        ),
        single_pass_v2_ref=dict(
            dev_3seed=sp_summary["regime_a_compartment_da"]["dev_3seed"],
            oos_3seed=sp_summary["regime_a_compartment_da"]["oos_3seed"],
            all_6seed=sp_summary["regime_a_compartment_da"]["all_6seed"],
        ),
        single_pass_v2_global_da_ref=sp_summary["regime_b_global_da"]["mean"],
        fixed_od9_spaced_ref=dict(
            regime_a_dev_3seed=_aggregate_phase_arms_shaping(fx_a_per, dev_seeds, COMPARTMENT_PHASE_ARMS),
            regime_a_oos_3seed=_aggregate_phase_arms_shaping(fx_a_per, oos_seeds, COMPARTMENT_PHASE_ARMS),
            regime_a_all_6seed=_aggregate_phase_arms_shaping(fx_a_per, ALL_SEEDS, COMPARTMENT_PHASE_ARMS),
            regime_b_dev_3seed=_aggregate_phase_arms_shaping(fx_b_per, dev_seeds, GLOBAL_PHASE_ARMS),
            regime_b_oos_3seed=_aggregate_phase_arms_shaping(fx_b_per, oos_seeds, GLOBAL_PHASE_ARMS),
            regime_b_all_6seed=_aggregate_phase_arms_shaping(fx_b_per, ALL_SEEDS, GLOBAL_PHASE_ARMS),
        ),
        seed7201_embodied_transfer=mj_transfer,
        wall_s=round(time.perf_counter() - t0, 2),
    )

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-v2-shaping-001",
        git=_safe_git_rev(),
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=list(ALL_SEEDS),
        train_splits=list(TRAIN_SPLITS),
        eval_splits=list(EVAL_SPLITS),
        max_workers=int(max_workers),
        schedules=summary["schedules"],
        connectomes=dict(
            unified_npz=str(CONNECTOME_NPZ),
            unified_sha256=sha(CONNECTOME_NPZ),
            dan_npz=str(DAN_NPZ),
            dan_sha256=sha(DAN_NPZ),
            cx_npz=str(CX_CONNECTOME_NPZ),
            cx_sha256=sha(CX_CONNECTOME_NPZ),
            manc_npz=str(MANC_CONNECTOME_NPZ),
            manc_sha256=sha(MANC_CONNECTOME_NPZ),
        ),
        weights_npz=str(weights_path),
        weights_sha256=summary["weights_sha256"],
        wall_s=summary["wall_s"],
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    res = run_study(max_workers=5)
    print(f"Completed level5-v2-shaping-001 in {res['wall_s']:.1f}s", flush=True)
