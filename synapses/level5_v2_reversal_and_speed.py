"""Biological Stress & Plasticity Experiments (`level5-v2-stress-001`) on Level 5 v2 Unified Brain + MANC v1.2.3 + 3D MuJoCo Fly.

Implements two closed-loop stress & plasticity experiments on top of the unmodified
Level 5 v2 Unified Biological Brain (`synapses/level5_v2_unified.py`), literal
1,394-neuron `MANC v1.2.3` VNC (`synapses/manc_v12_vnc.py`), and 3D articulated
MuJoCo NeuroMechFly v2 (`synapses/manc_embodied_fly.py`):

  1. **Experiment 1 — Mid-Life Key-Remap Reversal Learning (`WT` vs `NOS` KO vs `fumin` `dDAT` KO):**
     - Phase A: Strict single-pass `singles_train + practice` under original `(J, D, K, F)`
       reward bindings across dev seeds `7201–7203`, evaluated on held-out `singles` & `song`.
     - Mid-Life Remap (`Phase B`): Cyclically permute all 4 key reward bindings with zero
       fixed points (`J -> D -> K -> F -> J`, i.e., `new_key = (old_key + 1) % 4`, exact
       match to `rotate=True` negative control) and train on `singles_train + practice`
       across 1, 2, and 3 reversal passes.
     - Directly tests Aso et al. (2019, *eLife*) `NOS -> NO -> sGC -> cGMP` active forgetting
       and `dDAT` Michaelis-Menten clearance in full closed-loop gameplay by comparing
       `WT_intact`, `no_nitric_oxide` (`nos_scale=0.0`), and `fumin_ddat_ko` (`ddat_scale=0.0`)
       on both new-mapping acquisition AND old-mapping perseveration errors.

  2. **Experiment 2 — Superhuman Speed / High-BPM Biological Bottleneck Mapping (`1.0x` to `3.0x`):**
     - Evaluates trained Level 5 v2 brains (`7201–7203`) on time-compressed unseen `song`
       across `1.0x, 1.25x, 1.5x, 2.0x, 2.5x, 3.0x` (causal resampling of `5 ms` visual
       and `1 ms` auditory streams, real unscaled `1 ms` neurophysics/biomechanics).
     - Reports BOTH **fixed-ms OD9 windows** (harder physical timing!) and **speed-scaled
       rhythmic windows** (pure frequency/motor ceiling!) across 3 motor layers driven by
       the exact same `1 ms` brain DN spike trains:
         (a) `Level 5 v2 (1D COBA VNC)` (`20` neurons)
         (b) `Level 5 v2 -> Literal 1,394-Neuron MANC v1.2.3 VNC (1D)`
         (c) `Level 5 v2 -> Literal MANC v1.2.3 VNC + 3D Articulated MuJoCo Fly`
             (`tethered` on `7201–7203` + `compliant` on `7201`).
     - Quantifies `lazer_acc`, `exact_keys`, `effective_nps`, `dn_hz`, `vnc_mn_hz`,
       `mean_hold_ms`, `fused_press_rate`, `peak_contact_n`, `thorax_tilt_deg`, and
       identifies which biological layer breaks first.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np

from behavior.analysis import audit, metrics
from behavior.core import UTILITY, WINDOWS
from behavior.lanes import KEYS, events
from behavior.screens import sha, write
from . import jon_audio
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import LEFT_MBON_TO_DN, RIGHT_MBON_TAU_CONS_S, RIGHT_MBON_W_SLOW_MIX
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import LAZER_WEIGHTS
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
from .embodied_fly_leg import MODEL_N_TO_REAL_UN
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_cx_pfl3_steering import CX_CONNECTOME_NPZ, make_epg_heading_bump, make_fc2_goal_drive
from .level5_embodied_closed_loop import (
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VD_LAL,
    SF_VD_M20,
    SF_VS_LAL,
    SF_VS_M20,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
)
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import (
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    CONNECTOME_NPZ,
    CV_X_JOINT,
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
    _v2_brain_frame_forward_5ms,
    _v2_brain_frame_plasticity_5ms,
    load_v2_connectomes,
)
from .manc_embodied_fly import simulate_manc_embodied
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
    simulate_manc_vnc,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-v2-stress-001")
DEV_SEEDS = tuple(int(s) for s in LANE_SEEDS)  # (7201, 7202, 7203)
MAX_CPU_WORKERS = 2  # Strictly <= 2 CPU workers per shared workstation budget

# Cyclic key permutation with 0 fixed points: J(0)->D(1)->K(2)->F(3)->J(0)
# Matches the existing `rotate=True` negative control (`new_key = (old_key + 1) % 4`).
REVERSAL_PERM = (1, 2, 3, 0)
REVERSAL_PASSES = (1, 2, 3)
REVERSAL_CONDITIONS = (
    ("WT_intact", {}),
    ("no_nitric_oxide", {"nos_scale": 0.0}),
    ("fumin_ddat_ko", {"ddat_scale": 0.0}),
)

SPEEDS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
FUSED_HOLD_THRESHOLD_MS = 100.0


# ---------------------------------------------------------------------------
# 1. Exact Compiled Level 5 v2 Runner Capturing 1 ms DN Spikes & Custom Audio
# ---------------------------------------------------------------------------

@njit(cache=True)
def _simulate_v2_1d_with_dn_compiled(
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
    # Mutable state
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
    r_dn_hz, r_vis_dn_ema_unused, p_dn,
    gsp, gsn, gd1p, gd1n, d2_boost,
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
    dn_spikes_5x4, dn_spikes_1ms, switch_val, sf_arr, si_arr,
):
    """Exact Level 5 v2 1D loop recording 1 ms DN spike trains `[n_frames*5, 4]`."""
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
        if dn_spikes_1ms.shape[0] > 0:
            base = f * 5
            for s_i in range(5):
                for k in range(4):
                    dn_spikes_1ms[base + s_i, k] = 1 if dn_spikes_5x4[s_i, k] > 0.0 else 0
        _coba_vnc_5ms_1d_step(
            vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
            dn_spikes_5x4, vnc_coeffs, vnc_spikes, sf_arr, si_arr,
        )
        for k in range(4):
            switch_val[k] = vnc_st[k, CV_X_JOINT]
        _v2_brain_frame_plasticity_5ms(
            f, n_frames,
            switch_val,
            x_on, x_off, min_rel,
            bin_l, bin_r, bin_ab,
            targets_flat, targets_starts,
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


def run_v2_episode_with_dn(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg=DEFAULT_V2_UNIFIED_CFG,
    connectomes=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    aud_band_override: np.ndarray | None = None,
    capture_dn: bool = False,
) -> dict:
    """Bit-identical 1D Level 5 v2 runner returning optional 1 ms DN spikes & custom time-scaled audio."""
    is_global = regime == "global_da"
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")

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
    elif aud_band_override is not None:
        aud_band = np.ascontiguousarray(aud_band_override, dtype=np.float64)
        assert aud_band.shape == (dur_ms, 6)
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
    tau_ca_ms = float(cfg["tau_ca_ms"])
    q_ca_kc = math.exp(-dt_kc / tau_ca_ms)
    vhm_a = float(cfg["shaker_v_half_m_mv"])
    km_a = float(cfg["shaker_k_m_mv"])
    tau_m_a = float(cfg["shaker_tau_m_ms"])
    vhh_a = float(cfg["shaker_v_half_h_mv"])
    kh_a = float(cfg["shaker_k_h_mv"])
    tau_h_a = float(cfg["shaker_tau_h_ms"])
    qm_a = math.exp(-dt_kc / tau_m_a)
    qh_a = math.exp(-dt_kc / tau_h_a)
    qm_a_1ms = math.exp(-1.0 / tau_m_a)
    qh_a_1ms = math.exp(-1.0 / tau_h_a)
    v_half_ca = float(cfg["cac_v_half_mv"])
    k_ca_v = float(cfg["cac_k_mv"])
    qm_ca = math.exp(-dt_kc / float(cfg["cac_tau_m_ms"]))
    e_ca = float(cfg["e_ca_mv"])
    v_ap_peak = float(cfg["v_ap_peak_mv"])
    cac_ca_dt_scale = float(cfg["cac_ca_per_mv_ms"]) * dt_kc

    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    k_ca = float(cfg["k_ca"])
    k_ca2 = k_ca * k_ca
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

    da_u0 = float(cfg["da_u0"])
    gamma_da_max_uM = float(cfg["gamma_da_max_uM"])
    ddat_scale = float(cfg["ddat_scale"])
    ddat_vmax_uM_s = float(cfg["ddat_vmax_uM_s"])
    ddat_km_uM = float(cfg["ddat_km_uM"])
    ddat_k_diff_s = float(cfg["ddat_k_diff_s"])
    ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"])
    n1 = float(MOLECULAR_PARAMS["n_d1"])
    ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])

    r_rest_hz = 2.0
    q_in_rest = float(n_dan_pool) * r_rest_hz * (gamma_da_max_uM * da_u0)
    lam_lin = (ddat_scale * ddat_vmax_uM_s / ddat_km_uM) + ddat_k_diff_s
    c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    gq_basal = g2_0

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    m0_a = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_ca = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))

    v_g = np.full(295, e_l, dtype=np.float64)
    v_gp = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.float64)
    g_sfa_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    m_ag = np.full(295, m0_a, dtype=np.float64)
    h_ag = np.full(295, h0_a, dtype=np.float64)
    m_cg = np.full(295, m0_ca, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64)
    v_ap = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.float64)
    g_sfa_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64)
    m_aa = np.full(u_ab, m0_a, dtype=np.float64)
    h_aa = np.full(u_ab, h0_a, dtype=np.float64)
    m_ca = np.full(u_ab, m0_ca, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64)
    g_drv_a = np.zeros(u_ab, dtype=np.float64)
    buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_apl_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)

    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)

    dn_ad = np.array(d4_in[0], dtype=np.float64) if n > 0 else np.zeros(4, dtype=np.float64)
    dn_on = np.zeros(4, dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)

    rcam_g = np.zeros(295, dtype=np.float64)
    rcam_a = np.zeros(u_ab, dtype=np.float64)

    et_l = np.zeros((7, u_l), dtype=np.float64); ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64); cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64); cnw_l = np.zeros((7, u_l), dtype=np.float64)

    et_r = np.zeros((4, u_r), dtype=np.float64); ew_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64); cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64); cnw_r = np.zeros((4, u_r), dtype=np.float64)

    et_a = np.zeros((6, u_ab), dtype=np.float64); ew_a = np.zeros((6, u_ab), dtype=np.float64)
    cpt_a = np.zeros((6, u_ab), dtype=np.float64); cpw_a = np.zeros((6, u_ab), dtype=np.float64)
    cnt_a = np.zeros((6, u_ab), dtype=np.float64); cnw_a = np.zeros((6, u_ab), dtype=np.float64)

    aef_l = np.zeros((7, n_aud), dtype=np.float64); aet_l = np.zeros((7, n_aud), dtype=np.float64); aew_l = np.zeros((7, n_aud), dtype=np.float64)
    acpt_l = np.zeros((7, n_aud), dtype=np.float64); acpw_l = np.zeros((7, n_aud), dtype=np.float64)
    acnt_l = np.zeros((7, n_aud), dtype=np.float64); acnw_l = np.zeros((7, n_aud), dtype=np.float64)

    aef_r = np.zeros((4, n_aud), dtype=np.float64); aet_r = np.zeros((4, n_aud), dtype=np.float64); aew_r = np.zeros((4, n_aud), dtype=np.float64)
    acpt_r = np.zeros((4, n_aud), dtype=np.float64); acpw_r = np.zeros((4, n_aud), dtype=np.float64)
    acnt_r = np.zeros((4, n_aud), dtype=np.float64); acnw_r = np.zeros((4, n_aud), dtype=np.float64)

    aef_a = np.zeros((6, n_aud), dtype=np.float64); aet_a = np.zeros((6, n_aud), dtype=np.float64); aew_a = np.zeros((6, n_aud), dtype=np.float64)
    acpt_a = np.zeros((6, n_aud), dtype=np.float64); acpw_a = np.zeros((6, n_aud), dtype=np.float64)
    acnt_a = np.zeros((6, n_aud), dtype=np.float64); acnw_a = np.zeros((6, n_aud), dtype=np.float64)

    vd_mbl = np.full(7, e_l, dtype=np.float64); vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64); ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64); ge_mbl = np.zeros(7, dtype=np.float64); gi_mbl = np.zeros(7, dtype=np.float64); sp_mbl = np.zeros(7, dtype=np.int64)

    vd_mbr = np.full(4, e_l, dtype=np.float64); vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64); ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64); ge_mbr = np.zeros(4, dtype=np.float64); gi_mbr = np.zeros(4, dtype=np.float64); sp_mbr = np.zeros(4, dtype=np.int64)

    vd_mbab = np.full(6, e_l, dtype=np.float64); vs_mbab = np.full(6, e_l, dtype=np.float64)
    ahp_mbab = np.zeros(6, dtype=np.float64); ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float64); ge_mbab = np.zeros(6, dtype=np.float64); gi_mbab = np.zeros(6, dtype=np.float64); sp_mbab = np.zeros(6, dtype=np.int64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float64); vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64); ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64); s_fbn_prev = np.zeros(8, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64); s17 = np.zeros(17, dtype=np.float64)

    c_pam = np.full(4, c0_da, dtype=np.float64); c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64); d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64); gq_ppl1 = np.full(4, g2_0, dtype=np.float64)

    vd_pam = np.full((4, n_dan_pool), e_l, dtype=np.float64); vs_pam = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    ahp_pam = np.zeros((4, n_dan_pool), dtype=np.float64); ref_pam = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_pam = np.full((4, n_dan_pool), da_u0, dtype=np.float64); x_ves_pam = np.ones((4, n_dan_pool), dtype=np.float64)
    ge_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float64); gi_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float64)
    s_pam_pool = np.zeros(4, dtype=np.float64); g_us_pam = np.zeros(4, dtype=np.float64)
    pam_sp_tot = np.zeros(4, dtype=np.int64); sp_pam_f = np.zeros(4, dtype=np.int64)

    vd_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float64); vs_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    ahp_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64); ref_ppl1 = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_ppl1 = np.full((4, n_dan_pool), da_u0, dtype=np.float64); x_ves_ppl1 = np.ones((4, n_dan_pool), dtype=np.float64)
    ge_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64); gi_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64)
    s_ppl1_pool = np.zeros(4, dtype=np.float64); g_us_ppl1 = np.zeros(4, dtype=np.float64)
    ppl1_sp_tot = np.zeros(4, dtype=np.int64); sp_ppl1_f = np.zeros(4, dtype=np.int64)

    nos_pam = np.full(4, r_rest_hz, dtype=np.float64); nos_ppl1 = np.full(4, r_rest_hz, dtype=np.float64)
    cgmp_pam = np.zeros(4, dtype=np.float64); cgmp_ppl1 = np.zeros(4, dtype=np.float64)

    r_dn_hz = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64); gsn = np.zeros(4, dtype=np.float64)
    gd1p = np.zeros(4, dtype=np.float64); gd1n = np.zeros(4, dtype=np.float64)
    d2_boost = np.zeros(4, dtype=np.float64)

    vd_fb = np.full(n_fb, e_l, dtype=np.float64); vs_fb = np.full(n_fb, e_l, dtype=np.float64)
    ahp_fb = np.zeros(n_fb, dtype=np.float64); ref_fb = np.zeros(n_fb, dtype=np.int32)
    s_fb = np.zeros(n_fb, dtype=np.float64); s_fb_prev = np.zeros(n_fb, dtype=np.float64)

    vd_col = np.full(n_col, e_l, dtype=np.float64); vs_col = np.full(n_col, e_l, dtype=np.float64)
    ahp_col = np.zeros(n_col, dtype=np.float64); ref_col = np.zeros(n_col, dtype=np.int32)
    s_col = np.zeros(n_col, dtype=np.float64); s_col_prev = np.zeros(n_col, dtype=np.float64)

    vd_p3 = np.full(n_p3, e_l, dtype=np.float64); vs_p3 = np.full(n_p3, e_l, dtype=np.float64)
    ahp_p3 = np.zeros(n_p3, dtype=np.float64); ref_p3 = np.zeros(n_p3, dtype=np.int32)
    s_p3 = np.zeros(n_p3, dtype=np.float64); s_p3_prev = np.zeros(n_p3, dtype=np.float64)

    ge_fb_buf = np.zeros(n_fb, dtype=np.float64); gi_fb_buf = np.zeros(n_fb, dtype=np.float64)
    ge_col_buf = np.zeros(n_col, dtype=np.float64); gi_col_buf = np.zeros(n_col, dtype=np.float64)
    ge_p3_buf = np.zeros(n_p3, dtype=np.float64); gi_p3_buf = np.zeros(n_p3, dtype=np.float64)
    g_dn6_cx = np.zeros(6, dtype=np.float64); g_lal18_cx = np.zeros(18, dtype=np.float64)
    fb_sp_tot = np.zeros(n_fb, dtype=np.int64); col_sp_tot = np.zeros(n_col, dtype=np.int64); p3_sp_tot = np.zeros(n_p3, dtype=np.int64)

    vd_dn = np.full(4, e_l, dtype=np.float64); vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64); ref_dn = np.zeros(4, dtype=np.int32)
    m_a_dn = np.full(4, m0_a, dtype=np.float64); h_a_dn = np.full(4, h0_a, dtype=np.float64)
    s_bge = np.zeros(4, dtype=np.float64); s_bgi = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64); dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l, dtype=np.float64); vs_in = np.full(n_in, e_l, dtype=np.float64)
    ahp_in = np.zeros(n_in, dtype=np.float64); ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in, dtype=np.float64); s_in_prev = np.zeros(n_in, dtype=np.float64)
    s_dn_in = np.zeros(4, dtype=np.float64); s_dn_dir = np.zeros(4, dtype=np.float64)
    g_dn_exc_dir = np.zeros(4, dtype=np.float64); g_dn_inh_lal = np.zeros(4, dtype=np.float64)
    in_sp_tot = np.zeros(n_in, dtype=np.int64)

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
    dn_spikes_5x4 = np.zeros((5, 4), dtype=np.float64)
    dn_spikes_1ms = np.zeros((dur_ms, 4), dtype=np.int8) if capture_dn else np.empty((0, 4), dtype=np.int8)
    switch_val = np.zeros(4, dtype=np.float64)
    vnc_spikes = np.zeros((4, 5), dtype=np.int64)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0
    sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l
    sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])

    _simulate_v2_1d_with_dn_compiled(
        n,
        kl_in, kr_in, d4_in, aud_band,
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
        is_global, eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
        float(cfg["g_vpn_drive_ns"]), q_vad, float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]),
        float(cfg["g_kcabp_rec_ns"]) * float(cfg["kcabp_scale"]), float(cfg["kcabp_scale"]),
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_mbon11_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["dpm_scale"]),
        float(cfg["g_gap_kcgd_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_gap_kcabp_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_gap_apl_dpm_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * float(cfg["shaker_scale"]),
        float(cfg["g_bar_a_dn_ns"]) * float(cfg["shaker_scale"]),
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
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]), float(cfg["g_dn1_base_ns"]),
        float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]), float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]), int(cfg["gda_cd_frames"]),
        bool(cfg["enable_cx_pfl3"]),
        float(cfg["g_fb_base_ns"]), float(cfg["g_m17_to_fb_ns"]), float(cfg["g_fb_to_col_ns"]),
        float(cfg["g_col_base_ns"]), float(cfg["g_col_to_col_ns"]),
        float(cfg["g_epg_to_pfl3_ns"]), float(cfg["g_col_to_pfl3_ns"]), float(cfg["g_fb_to_pfl3_ns"]),
        float(cfg["g_pfl3_to_pfl3_ns"]), float(cfg["g_pfl3_base_ns"]),
        float(cfg["g_pfl3_to_dn_ns"]), float(cfg["g_pfl3_to_lal_ns"]),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        np.asarray(AB_W_SLOW_MIX, dtype=np.float64),
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]), min_rel, n_aud, float(cfg["kcabp_scale"]),
        float(cfg["gda_k_vis_target"]), float(cfg["gda_damped_eta_h_syn"]),
        float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]),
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
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64),
        np.asarray(AB_TAU_CONS_S, dtype=np.float64),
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
        r_dn_hz, r_vis_dn_ema, p_dn,
        gsp, gsn, gd1p, gd1n, d2_boost,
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
        dn_spikes_5x4, dn_spikes_1ms, switch_val, sf_arr, si_arr,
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

    out = dict(
        downs=downs_list,
        ups=ups_list,
        state=state_out,
        dur_s=float(dur),
        kcgd_hz=float(si_arr[SI_KC_SP_G] / (dur * 295.0)),
        kcabp_hz=float(si_arr[SI_KC_SP_A] / (dur * 128.0)),
        aud_hz=float(si_arr[SI_AUD_SP_TOT] / (dur * n_aud)),
        dn_hz=[float(x) for x in (dn_sp_tot / dur)],
        lal_in_hz_mean=float(np.mean(in_sp_tot / dur)),
        dan_pam_hz=[float(x) for x in (pam_sp_tot / (dur * float(n_dan_pool)))],
        dan_ppl1_hz=[float(x) for x in (ppl1_sp_tot / (dur * float(n_dan_pool)))],
        da_pam_mean_uM=float(sf_arr[SF_DA_PAM_ACC] / max(n, 1)),
        da_ppl1_mean_uM=float(sf_arr[SF_DA_PPL1_ACC] / max(n, 1)),
        cgmp_mean=float(sf_arr[SF_CGMP_ACC] / max(n, 1)),
        dpm_5ht_mean_lr=[float(sf_arr[SF_DPM_5HT_ACC_L] / max(n, 1)), float(sf_arr[SF_DPM_5HT_ACC_R] / max(n, 1))],
        mean_hold_ms=holds,
        v_min_mv=float(sf_arr[SF_V_MIN_ALL]),
        v_max_mv=float(sf_arr[SF_V_MAX_ALL]),
        wall_s=round(time.perf_counter() - t_wall0, 3),
        vnc_spikes=dict(
            in_exc=[int(vnc_spikes[k, 0]) for k in range(4)],
            in_inh=[int(vnc_spikes[k, 1]) for k in range(4)],
            mn_slow=[int(vnc_spikes[k, 2]) for k in range(4)],
            mn_fast=[int(vnc_spikes[k, 3]) for k in range(4)],
            mn_ext=[int(vnc_spikes[k, 4]) for k in range(4)],
        ),
    )
    if capture_dn:
        out["dn_spikes_1ms"] = dn_spikes_1ms
    return out


# ---------------------------------------------------------------------------
# 2. Generalized OD9 Scoring, Remapping & Perseveration Metrics
# ---------------------------------------------------------------------------

def permute_targets(targets_per_key, perm: tuple[int, ...] = REVERSAL_PERM) -> list[np.ndarray]:
    """Remap `targets_per_key` so old key `k` targets become new key `perm[k]` targets."""
    if sorted(perm) != [0, 1, 2, 3]:
        raise ValueError(f"Expected permutation of 0..3, got {perm}")
    out: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(4)]
    for old_k, new_k in enumerate(perm):
        out[int(new_k)] = np.asarray(targets_per_key[old_k], dtype=np.int64).copy()
    return out


def replay_score_windows(down: np.ndarray, targets: np.ndarray, windows: tuple[float, ...]) -> np.ndarray:
    """Chronological OD9 tap judge supporting arbitrary ms judgment windows (fixed or speed-scaled)."""
    out = np.full((len(targets), 3), -1, dtype=np.float64)
    i = 0
    w4 = float(windows[4])
    w5 = float(windows[5])
    for j, t in enumerate(targets):
        tf = float(t)
        while i < len(down) and float(down[i]) < tf - w5:
            i += 1
        if i < len(down) and float(down[i]) <= tf + w4:
            dt = abs(float(down[i]) - tf)
            res = 0
            for w in windows[:5]:
                if dt > float(w):
                    res += 1
            out[j, 0] = float(down[i])
            out[j, 1] = float(res)
            out[j, 2] = float(down[i])
            i += 1
        else:
            out[j, 0] = tf + w4
            out[j, 1] = 5.0
            out[j, 2] = -1.0
    return out


def audit_scaled(targets: np.ndarray, down: np.ndarray, judgments: np.ndarray) -> dict:
    """Exact generalization of `behavior.analysis.audit` for float/scaled targets & judgments."""
    size = len(targets)
    if size == 0:
        return dict(
            first_great=np.zeros(0, dtype=bool),
            first_hit=np.zeros(0, dtype=bool),
            utility=np.zeros(0, dtype=np.float64),
            excess=np.zeros(0, dtype=np.int64),
            result=np.zeros(0, dtype=np.int64),
            hit=np.zeros(0, dtype=bool),
            offsets=np.zeros(0, dtype=np.float64),
        )
    if size == 1:
        cell = np.zeros(len(down), dtype=np.int64)
    else:
        cell = np.searchsorted(targets[:-1] + targets[1:], 2.0 * down, side="left")
    count = np.bincount(cell, minlength=size)
    first = np.full(size, -1.0, dtype=np.float64)
    used = count > 0
    first[used] = down[(np.cumsum(count) - count)[used]]
    result = judgments[:, 1].astype(np.int64)
    hit = result < 5
    correct = hit & (np.abs(first - judgments[:, 2]) < 1e-6)
    offsets = judgments[:, 2] - targets
    return dict(
        first_great=correct & (result <= 1),
        first_hit=correct,
        utility=UTILITY[result],
        excess=np.maximum(count - 1, 0),
        result=result,
        hit=hit,
        offsets=offsets,
    )


def score_four_keys_general(
    seed: int,
    phase: str,
    downs_per_key,
    targets_per_key,
    *,
    key_perm: tuple[int, ...] = (0, 1, 2, 3),
    speed: float = 1.0,
    window_mode: str = "fixed_ms",
) -> dict:
    """Score 4-key presses against arbitrary key permutation, speed compression, and OD9 window mode."""
    if window_mode not in ("fixed_ms", "scaled"):
        raise ValueError(f"Unknown window_mode {window_mode!r}")

    windows = WINDOWS if window_mode == "fixed_ms" else tuple(float(w) / speed for w in WINDOWS)
    base_tol = 60.0 if phase == "song" else 125.0
    tol_ms = base_tol if window_mode == "fixed_ms" else (base_tol / speed)

    total_judgments = np.zeros(6, dtype=np.int64)
    total_notes = 0
    total_first_great = 0
    total_first_hit = 0
    total_utility = 0.0
    total_excess = 0
    total_downs = 0
    hit_offsets: list[float] = []
    key_fg_lookup: list[dict[float, bool]] = [{} for _ in range(4)]

    for k in range(4):
        t = np.asarray(targets_per_key[k], dtype=np.float64)
        d = np.asarray(downs_per_key[k], dtype=np.float64)
        j = replay_score_windows(d, t, windows)
        a = audit_scaled(t, d, j)
        m = metrics(a)
        total_judgments += np.asarray(m["judgment_counts"], dtype=np.int64)
        total_notes += len(t)
        total_first_great += int(a["first_great"].sum())
        total_first_hit += int(a["first_hit"].sum())
        total_utility += float(a["utility"].sum())
        total_excess += int(a["excess"].sum())
        total_downs += len(d)
        hit_offsets.extend(a["offsets"][a["hit"]].tolist())
        for ts, fg in zip(t, a["first_great"]):
            key_fg_lookup[k][round(float(ts), 4)] = bool(fg)

    timeline, _ = events(seed, phase)
    exact_onsets = 0
    all_fg_onsets = 0
    chord_total = 0
    chord_exact = 0
    for frame, lanes in timeline:
        t_ms = ((frame + 1) * 5) / float(speed)
        req_keys = {int(key_perm[KEYS[ln]]) for ln in lanes}
        pressed_keys = set()
        for k in range(4):
            dk = downs_per_key[k]
            if len(dk) and np.any(np.abs(np.asarray(dk, dtype=np.float64) - t_ms) <= tol_ms):
                pressed_keys.add(k)
        is_exact = pressed_keys == req_keys
        is_all_fg = all(key_fg_lookup[k].get(round(t_ms, 4), False) for k in req_keys)
        exact_onsets += int(is_exact)
        all_fg_onsets += int(is_all_fg)
        if len(req_keys) >= 2:
            chord_total += 1
            chord_exact += int(is_exact)

    return dict(
        notes=int(total_notes),
        onsets=int(len(timeline)),
        lazer_acc=float(np.dot(total_judgments, LAZER_WEIGHTS) / (305.0 * max(total_notes, 1))),
        first_great_per_note=float(total_first_great / max(total_notes, 1)),
        first_hit_per_note=float(total_first_hit / max(total_notes, 1)),
        first_hit_count=int(total_first_hit),
        utility=float(total_utility / max(total_notes, 1)),
        excess_per_note=float(total_excess / max(total_notes, 1)),
        misses=int(total_judgments[5]),
        total_downs=int(total_downs),
        judgment_counts=total_judgments.tolist(),
        median_abs_ms=float(np.median(np.abs(hit_offsets))) if hit_offsets else None,
        mean_dt_ms=float(np.mean(hit_offsets)) if hit_offsets else None,
        exact_keys=float(exact_onsets / max(len(timeline), 1)),
        all_first_great=float(all_fg_onsets / max(len(timeline), 1)),
        chord_exact_keys=float(chord_exact / chord_total) if chord_total else None,
    )


def compute_perseveration_metrics(
    seed: int,
    phase: str,
    downs_per_key,
    old_targets,
    new_targets,
    perm: tuple[int, ...] = REVERSAL_PERM,
) -> dict:
    """Measure old-mapping accuracy and direct perseveration errors relative to `perm`."""
    old_sc = score_four_keys_general(seed, phase, downs_per_key, old_targets, key_perm=(0, 1, 2, 3))
    new_sc = score_four_keys_general(seed, phase, downs_per_key, new_targets, key_perm=perm)

    timeline, _ = events(seed, phase)
    tol_ms = 60.0 if phase == "song" else 125.0
    strict_persev = 0
    any_old_press = 0
    any_new_press = 0
    total_notes_ev = 0
    for frame, lanes in timeline:
        t_ms = float((frame + 1) * 5)
        for ln in lanes:
            k_old = int(KEYS[ln])
            k_new = int(perm[k_old])
            d_old = downs_per_key[k_old]
            d_new = downs_per_key[k_new]
            hit_old = len(d_old) > 0 and bool(np.any(np.abs(d_old - t_ms) <= tol_ms))
            hit_new = len(d_new) > 0 and bool(np.any(np.abs(d_new - t_ms) <= tol_ms))
            any_old_press += int(hit_old)
            any_new_press += int(hit_new)
            if hit_old and not hit_new:
                strict_persev += 1
            total_notes_ev += 1

    return dict(
        new_mapping_acc=new_sc["lazer_acc"],
        new_mapping_exact_keys=new_sc["exact_keys"],
        new_mapping_utility=new_sc["utility"],
        new_mapping_first_hit=new_sc["first_hit_per_note"],
        new_mapping_first_great=new_sc["first_great_per_note"],
        new_mapping_misses=new_sc["misses"],
        old_mapping_acc=old_sc["lazer_acc"],
        old_mapping_exact_keys=old_sc["exact_keys"],
        old_mapping_utility=old_sc["utility"],
        old_mapping_first_hit=old_sc["first_hit_per_note"],
        old_key_hit_rate=float(any_old_press / max(total_notes_ev, 1)),
        new_key_hit_rate=float(any_new_press / max(total_notes_ev, 1)),
        strict_perseveration_rate=float(strict_persev / max(total_notes_ev, 1)),
        new_minus_old_acc=float(new_sc["lazer_acc"] - old_sc["lazer_acc"]),
        total_downs=new_sc["total_downs"],
    )


# ---------------------------------------------------------------------------
# 3. Experiment 1 Worker & Aggregation (Reversal Learning)
# ---------------------------------------------------------------------------

def _eval_reversal_checkpoint(
    seed: int,
    state,
    cfg: dict,
    connectomes,
    streams: dict,
    perm: tuple[int, ...] = REVERSAL_PERM,
) -> tuple[dict, dict]:
    """Evaluate `state` (`training=False`) on held-out `singles` & `song` against OLD & NEW mappings."""
    out_phases: dict[str, dict] = {}
    meta_rates: dict[str, dict] = {}
    for phase, r_off in (("singles", 10), ("song", 40)):
        kl_e, kr_e, d4_e, t_old = streams[phase]
        t_new = permute_targets(t_old, perm)
        r = run_v2_episode_with_dn(
            kl_e, kr_e, d4_e, t_old,
            seed=seed, rng_seed=seed * 100 + r_off,
            training=False, init_state=state, cfg=cfg, connectomes=connectomes,
        )
        out_phases[phase] = compute_perseveration_metrics(seed, phase, r["downs"], t_old, t_new, perm=perm)
        meta_rates[phase] = dict(
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            cgmp_mean=round(r["cgmp_mean"], 5),
            da_pam_uM=round(r["da_pam_mean_uM"], 5),
            da_ppl1_uM=round(r["da_ppl1_mean_uM"], 5),
            mean_hold_ms=[round(x, 2) for x in r["mean_hold_ms"]],
        )
    return out_phases, meta_rates


def _run_reversal_chain(
    seed: int,
    cond_name: str,
    patch: dict,
    connectomes=None,
    passes: tuple[int, ...] = REVERSAL_PASSES,
    perm: tuple[int, ...] = REVERSAL_PERM,
    return_phase_a_state: bool = False,
) -> dict:
    """Run Phase A (`singles_train + practice`) + Phase B Passes 1..3 for one `(seed, condition)`."""
    t0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    cfg = dict(DEFAULT_V2_UNIFIED_CFG, **patch)

    streams = {}
    for ph in ("singles_train", "singles", "practice", "song"):
        kl, kr, d4, t_k, _, _ = load_any_bilateral_stream(seed, ph)
        streams[ph] = (kl, kr, d4, t_k)

    kl_st, kr_st, d4_st, t_st_old = streams["singles_train"]
    kl_pr, kr_pr, d4_pr, t_pr_old = streams["practice"]
    t_st_new = permute_targets(t_st_old, perm)
    t_pr_new = permute_targets(t_pr_old, perm)

    # Phase A: Normal mapping
    tr_a = run_v2_episode_with_dn(
        kl_st, kr_st, d4_st, t_st_old,
        seed=seed, rng_seed=seed * 100 + 1,
        training=True, init_state=None, cfg=cfg, connectomes=connectomes,
    )
    pr_a = run_v2_episode_with_dn(
        kl_pr, kr_pr, d4_pr, t_pr_old,
        seed=seed, rng_seed=seed * 100 + 30,
        training=True, init_state=tr_a["state"], cfg=cfg, connectomes=connectomes,
    )
    ev_a, meta_a = _eval_reversal_checkpoint(seed, pr_a["state"], cfg, connectomes, streams, perm=perm)

    # Explicit Phase A (normal) & Pass 0 (immediate post-remap drop, before any Phase B training)
    phase_a_row = {
        ph: dict(
            lazer_acc=ev_a[ph]["old_mapping_acc"],
            exact_keys=ev_a[ph]["old_mapping_exact_keys"],
            utility=ev_a[ph]["old_mapping_utility"],
            first_hit=ev_a[ph]["old_mapping_first_hit"],
            total_downs=ev_a[ph]["total_downs"],
            meta=meta_a[ph],
        )
        for ph in ("singles", "song")
    }
    pass0_row = {
        ph: dict(ev_a[ph], meta=meta_a[ph])
        for ph in ("singles", "song")
    }

    # Phase B: Remapped training across passes 1..3
    cur_state = pr_a["state"]
    pass_rows = {"pass_0_post_remap": pass0_row}
    train_telemetry = {
        "phase_a": dict(
            singles_train_wall_s=tr_a["wall_s"],
            practice_wall_s=pr_a["wall_s"],
            singles_train_da_uM=[round(tr_a["da_pam_mean_uM"], 5), round(tr_a["da_ppl1_mean_uM"], 5)],
            practice_cgmp_mean=round(pr_a["cgmp_mean"], 5),
        )
    }

    for p in passes:
        tr_b = run_v2_episode_with_dn(
            kl_st, kr_st, d4_st, t_st_new,
            seed=seed, rng_seed=seed * 100 + 1000 * p + 1,
            training=True, init_state=cur_state, cfg=cfg, connectomes=connectomes,
        )
        pr_b = run_v2_episode_with_dn(
            kl_pr, kr_pr, d4_pr, t_pr_new,
            seed=seed, rng_seed=seed * 100 + 1000 * p + 30,
            training=True, init_state=tr_b["state"], cfg=cfg, connectomes=connectomes,
        )
        cur_state = pr_b["state"]
        ev_b, meta_b = _eval_reversal_checkpoint(seed, cur_state, cfg, connectomes, streams, perm=perm)
        pass_rows[f"pass_{p}"] = {
            ph: dict(ev_b[ph], meta=meta_b[ph])
            for ph in ("singles", "song")
        }
        train_telemetry[f"pass_{p}"] = dict(
            singles_train_wall_s=tr_b["wall_s"],
            practice_wall_s=pr_b["wall_s"],
            singles_train_da_uM=[round(tr_b["da_pam_mean_uM"], 5), round(tr_b["da_ppl1_mean_uM"], 5)],
            singles_train_cgmp_mean=round(tr_b["cgmp_mean"], 5),
            practice_cgmp_mean=round(pr_b["cgmp_mean"], 5),
        )

    out = dict(
        seed=int(seed),
        condition=cond_name,
        phase_a=phase_a_row,
        reversal_passes=pass_rows,
        train_telemetry=train_telemetry,
        wall_s=round(time.perf_counter() - t0, 2),
    )
    if return_phase_a_state:
        out["_phase_a_state"] = [np.asarray(x, dtype=np.float64) for x in pr_a["state"]]
    return out


def _reversal_chain_worker(task: tuple) -> tuple[str, int, dict]:
    cond_name, patch, seed, return_state = task
    conns = load_v2_connectomes()
    res = _run_reversal_chain(
        int(seed), cond_name, patch, connectomes=conns, return_phase_a_state=return_state,
    )
    return cond_name, int(seed), res


def _mean_metric_dicts(dicts: list[dict]) -> dict:
    keys = [k for k in dicts[0].keys() if k != "meta"]
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts]
        if vals[0] is None:
            out[k] = None
        elif isinstance(vals[0], (int, float)):
            out[k] = round(float(np.mean(vals)), 5)
    return out


def aggregate_reversal_study(per_cond_seed: dict, seeds=DEV_SEEDS) -> dict:
    """Aggregate 3-seed means & SEMs across WT vs NOS KO vs fumin KO."""
    agg = {}
    for cond_name, _ in REVERSAL_CONDITIONS:
        seed_rows = [per_cond_seed[cond_name][str(int(s))] for s in seeds]
        phase_a_mean = {
            ph: _mean_metric_dicts([r["phase_a"][ph] for r in seed_rows])
            for ph in ("singles", "song")
        }
        passes_mean = {}
        for pkey in ("pass_0_post_remap", "pass_1", "pass_2", "pass_3"):
            passes_mean[pkey] = {
                ph: _mean_metric_dicts([r["reversal_passes"][pkey][ph] for r in seed_rows])
                for ph in ("singles", "song")
            }
        # Reversal recovery delta (Pass 3 minus Pass 0)
        recovery_delta = {}
        for ph in ("singles", "song"):
            p0 = passes_mean["pass_0_post_remap"][ph]
            p3 = passes_mean["pass_3"][ph]
            recovery_delta[ph] = dict(
                new_acc_gain=round(p3["new_mapping_acc"] - p0["new_mapping_acc"], 5),
                new_exact_gain=round(p3["new_mapping_exact_keys"] - p0["new_mapping_exact_keys"], 5),
                old_acc_drop=round(p0["old_mapping_acc"] - p3["old_mapping_acc"], 5),
                strict_persev_drop=round(p0["strict_perseveration_rate"] - p3["strict_perseveration_rate"], 5),
                final_new_minus_old_acc=round(p3["new_minus_old_acc"], 5),
            )
        agg[cond_name] = dict(
            phase_a=phase_a_mean,
            reversal_passes=passes_mean,
            recovery_pass0_to_pass3=recovery_delta,
        )
    return agg


# ---------------------------------------------------------------------------
# 4. Experiment 2: Speed Scaling (`1.0x` to `3.0x`) Across 3 Biological Motor Layers
# ---------------------------------------------------------------------------

def resample_stream_causal(arr: np.ndarray, speed: float, n_out: int) -> np.ndarray:
    """Linearly resample a time-series `[N, C]` at compression factor `speed >= 1.0`.

    At `speed == 1.0`, output is bit-identical to `arr[:n_out]`.
    """
    n_in = int(arr.shape[0])
    if speed == 1.0 and n_out <= n_in:
        return np.ascontiguousarray(arr[:n_out], dtype=np.float64)
    u = np.arange(n_out, dtype=np.float64) * float(speed)
    i0 = np.minimum(np.floor(u).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    alpha = (u - i0)[:, None]
    out = (1.0 - alpha) * arr[i0].astype(np.float64) + alpha * arr[i1].astype(np.float64)
    return np.ascontiguousarray(out, dtype=np.float64)


def make_speed_scaled_song_inputs(seed: int, speed: float, audio_mode: str = "sync") -> dict:
    """Construct time-compressed visual, auditory, and target streams for unseen `song` at `speed`."""
    kl, kr, d4, t_orig, _, _ = load_any_bilateral_stream(seed, "song")
    n_orig = int(kl.shape[0])
    n_frames_s = int(math.ceil(n_orig / float(speed)))
    dur_ms_s = n_frames_s * 5

    kl_s = resample_stream_causal(kl, speed, n_frames_s)
    kr_s = resample_stream_causal(kr, speed, n_frames_s)
    d4_s = resample_stream_causal(d4, speed, n_frames_s)

    pcm_orig = jon_audio.waveform(n_orig * 5, seed)
    band_orig = compute_auditory_6band_1ms(pcm_orig)
    aud_orig = pack_phase_control_audio(band_orig, audio_mode)
    aud_s = resample_stream_causal(aud_orig, speed, dur_ms_s)

    targets_scaled = [np.asarray(t, dtype=np.float64) / float(speed) for t in t_orig]
    return dict(
        kl=kl_s,
        kr=kr_s,
        d4=d4_s,
        aud_band=aud_s,
        targets_scaled=targets_scaled,
        n_frames=n_frames_s,
        dur_s=float(dur_ms_s * 0.001),
    )


def compute_fusion_and_hold_metrics(downs_per_key, ups_per_key, targets_per_key) -> dict:
    """Measure hold durations and tetanic fusion (long holds >= 100 ms & multi-target holds)."""
    all_holds: list[float] = []
    long_holds = 0
    total_presses = 0
    fused_targets = 0
    total_targets = 0

    for k in range(4):
        dk = np.asarray(downs_per_key[k], dtype=np.float64)
        uk = np.asarray(ups_per_key[k], dtype=np.float64)
        tk = np.asarray(targets_per_key[k], dtype=np.float64)
        total_targets += len(tk)
        if len(dk) > 0 and len(uk) == len(dk):
            holds = uk - dk
            all_holds.extend(holds.tolist())
            long_holds += int((holds >= FUSED_HOLD_THRESHOLD_MS).sum())
            total_presses += len(dk)
            # Multi-target fusion: target occurs while key is already held from an earlier press
            for t in tk:
                already_held = np.any((dk < t - 5.0) & (uk >= t))
                if already_held:
                    fused_targets += 1

    return dict(
        mean_hold_ms=float(np.mean(all_holds)) if all_holds else 0.0,
        max_hold_ms=float(np.max(all_holds)) if all_holds else 0.0,
        fused_press_rate=float(long_holds / total_presses) if total_presses else 0.0,
        multi_target_fusion_rate=float(fused_targets / total_targets) if total_targets else 0.0,
        total_presses=int(total_presses),
    )


def compute_dn_fidelity_metrics(dn_spikes_1ms: np.ndarray, targets_scaled, dur_s: float) -> dict:
    """Measure brain DN spike rate and note-locked fidelity before any VNC/body bottleneck."""
    n_ms = int(dn_spikes_1ms.shape[0])
    dn_hz_4 = [float(dn_spikes_1ms[:, k].sum() / max(dur_s, 1e-6)) for k in range(4)]
    covered = 0
    on_window_spikes = 0
    total_spikes = int(dn_spikes_1ms.sum())
    total_targets = 0
    for k in range(4):
        sp_times = np.flatnonzero(dn_spikes_1ms[:, k]).astype(np.float64) + 1.0
        for t in targets_scaled[k]:
            total_targets += 1
            in_win = (sp_times >= float(t) - 80.0) & (sp_times <= float(t) + 20.0)
            if np.any(in_win):
                covered += 1
        # Union over targets on key k for on-window spike fraction
        if len(sp_times) > 0 and len(targets_scaled[k]) > 0:
            t_arr = np.asarray(targets_scaled[k], dtype=np.float64)
            dist = np.abs(sp_times[:, None] - (t_arr[None, :] - 30.0))
            on_window_spikes += int((dist.min(axis=1) <= 50.0).sum())

    return dict(
        dn_hz_mean=float(np.mean(dn_hz_4)),
        dn_hz_4keys=[round(x, 3) for x in dn_hz_4],
        dn_target_coverage=float(covered / max(total_targets, 1)),
        dn_on_window_frac=float(on_window_spikes / max(total_spikes, 1)),
        n_ms=n_ms,
    )


def _score_motor_layer_at_speed(
    seed: int,
    speed: float,
    dur_s: float,
    downs,
    ups,
    targets_scaled,
    *,
    dn_hz_mean: float,
    vnc_mn_hz: float,
    peak_contact_n: float = 0.0,
    thorax_tilt_deg: float = 0.0,
    max_abs_pitch_deg: float = 0.0,
    max_abs_roll_deg: float = 0.0,
    an_spikes: int | None = None,
) -> dict:
    sc_fixed = score_four_keys_general(
        seed, "song", downs, targets_scaled, speed=speed, window_mode="fixed_ms",
    )
    sc_scaled = score_four_keys_general(
        seed, "song", downs, targets_scaled, speed=speed, window_mode="scaled",
    )
    fus = compute_fusion_and_hold_metrics(downs, ups, targets_scaled)
    target_nps = float(sc_fixed["notes"] / max(dur_s, 1e-6))

    row = dict(
        speed=float(speed),
        dur_s=round(dur_s, 3),
        target_nps=round(target_nps, 3),
        # Fixed-ms OD9 windows (harder physical timing)
        lazer_acc_fixed=round(sc_fixed["lazer_acc"], 5),
        exact_keys_fixed=round(sc_fixed["exact_keys"], 5),
        utility_fixed=round(sc_fixed["utility"], 5),
        effective_nps_fixed=round(float(sc_fixed["first_hit_count"] / max(dur_s, 1e-6)), 3),
        misses_fixed=int(sc_fixed["misses"]),
        median_abs_ms_fixed=round(sc_fixed["median_abs_ms"], 2) if sc_fixed["median_abs_ms"] is not None else None,
        mean_dt_ms_fixed=round(sc_fixed["mean_dt_ms"], 2) if sc_fixed["mean_dt_ms"] is not None else None,
        # Speed-scaled rhythmic windows (pure frequency/motor ceiling)
        lazer_acc_scaled=round(sc_scaled["lazer_acc"], 5),
        exact_keys_scaled=round(sc_scaled["exact_keys"], 5),
        utility_scaled=round(sc_scaled["utility"], 5),
        effective_nps_scaled=round(float(sc_scaled["first_hit_count"] / max(dur_s, 1e-6)), 3),
        misses_scaled=int(sc_scaled["misses"]),
        mean_dt_ms_scaled=round(sc_scaled["mean_dt_ms"], 2) if sc_scaled["mean_dt_ms"] is not None else None,
        # Motor & fusion telemetry
        raw_press_nps=round(float(sc_fixed["total_downs"] / max(dur_s, 1e-6)), 3),
        total_downs=int(sc_fixed["total_downs"]),
        dn_hz=round(dn_hz_mean, 3),
        vnc_mn_hz=round(vnc_mn_hz, 3),
        mean_hold_ms=round(fus["mean_hold_ms"], 2),
        max_hold_ms=round(fus["max_hold_ms"], 2),
        fused_press_rate=round(fus["fused_press_rate"], 5),
        multi_target_fusion_rate=round(fus["multi_target_fusion_rate"], 5),
        peak_contact_n=round(float(peak_contact_n), 3),
        peak_contact_real_uN=round(float(peak_contact_n * MODEL_N_TO_REAL_UN), 1),
        thorax_tilt_deg=round(float(thorax_tilt_deg), 3),
        max_abs_pitch_deg=round(float(max_abs_pitch_deg), 3),
        max_abs_roll_deg=round(float(max_abs_roll_deg), 3),
    )
    if an_spikes is not None:
        row["an_spikes"] = int(an_spikes)
        row["an_hz_per_cell"] = round(float(an_spikes / (121.0 * max(dur_s, 1e-6))), 3)
    return row


def eval_speed_scaling_one_seed(
    seed: int,
    trained_state,
    *,
    speeds: tuple[float, ...] = SPEEDS,
    connectomes=None,
    manc_conn=None,
    ro_sel=None,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
) -> dict:
    """Evaluate one trained Level 5 v2 seed across `speeds` and all 3 motor layers (+ compliant on 7201)."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if manc_conn is None:
        manc_conn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    if ro_sel is None:
        ro_sel, _ = compute_selective_ensemble_readout(manc_conn, MANC_VNC_PARAMS)

    n_manc_flex_mn = int((manc_conn["mn_role"] != 2).sum())
    layers: dict[str, dict] = {
        "coba_20_1d": {},
        "manc_1394_1d": {},
        "manc_1394_mujoco_3d_tethered": {},
    }
    if int(seed) == 7201:
        layers["manc_1394_mujoco_3d_compliant"] = {}
    brain_telemetry: dict[str, dict] = {}

    for sp in speeds:
        sp_key = f"{sp:.2f}x"
        inp = make_speed_scaled_song_inputs(seed, sp, audio_mode="sync")
        dur_s = inp["dur_s"]
        t_scaled = inp["targets_scaled"]

        # 1. Level 5 v2 Brain + 20-neuron 1D COBA VNC
        r_v2 = run_v2_episode_with_dn(
            inp["kl"], inp["kr"], inp["d4"], t_scaled,
            seed=seed, rng_seed=seed * 100 + 40,
            training=False, init_state=trained_state, cfg=cfg, connectomes=connectomes,
            aud_band_override=inp["aud_band"], capture_dn=True,
        )
        dn_sp = r_v2["dn_spikes_1ms"]
        dn_fid = compute_dn_fidelity_metrics(dn_sp, t_scaled, dur_s)
        brain_telemetry[sp_key] = dict(
            dn_fid,
            kcgd_hz=round(r_v2["kcgd_hz"], 3),
            kcabp_hz=round(r_v2["kcabp_hz"], 3),
            aud_hz=round(r_v2["aud_hz"], 3),
            lal_in_hz_mean=round(r_v2["lal_in_hz_mean"], 3),
        )
        coba_flex_sp = sum(r_v2["vnc_spikes"]["mn_slow"]) + sum(r_v2["vnc_spikes"]["mn_fast"])
        coba_mn_hz = float(coba_flex_sp / (8.0 * max(dur_s, 1e-6)))
        layers["coba_20_1d"][sp_key] = _score_motor_layer_at_speed(
            seed, sp, dur_s, r_v2["downs"], r_v2["ups"], t_scaled,
            dn_hz_mean=dn_fid["dn_hz_mean"], vnc_mn_hz=coba_mn_hz,
        )

        # 2. Literal 1,394-neuron MANC v1.2.3 VNC (1D) driven by identical 1 ms DN spikes
        r_m1d = simulate_manc_vnc(manc_conn, dn_sp, readout_w=ro_sel)
        m1d_mn_hz = float(sum(r_m1d["mn_spikes_by_leg"]) / (max(n_manc_flex_mn, 1) * max(dur_s, 1e-6)))
        layers["manc_1394_1d"][sp_key] = _score_motor_layer_at_speed(
            seed, sp, dur_s, r_m1d["downs"], r_m1d["ups"], t_scaled,
            dn_hz_mean=dn_fid["dn_hz_mean"], vnc_mn_hz=m1d_mn_hz,
            an_spikes=int(r_m1d["an_spikes"]),
        )

        # 3. Literal MANC v1.2.3 VNC + 3D Articulated MuJoCo Fly (`tethered`)
        r_m3t = simulate_manc_embodied(dn_sp, conn=manc_conn, mode="tethered", readout_w=ro_sel)
        m3t_mn_hz = float(sum(r_m3t["mn_spikes_by_leg"]) / (max(n_manc_flex_mn, 1) * max(dur_s, 1e-6)))
        layers["manc_1394_mujoco_3d_tethered"][sp_key] = _score_motor_layer_at_speed(
            seed, sp, dur_s, r_m3t["downs"], r_m3t["ups"], t_scaled,
            dn_hz_mean=dn_fid["dn_hz_mean"], vnc_mn_hz=m3t_mn_hz,
            peak_contact_n=float(max(r_m3t["peak_contact_n"])),
            an_spikes=int(r_m3t["an_spikes"]),
        )

        # 4. Seed 7201 `compliant` 2-DoF Thorax
        if int(seed) == 7201:
            r_m3c = simulate_manc_embodied(dn_sp, conn=manc_conn, mode="compliant", readout_w=ro_sel)
            m3c_mn_hz = float(sum(r_m3c["mn_spikes_by_leg"]) / (max(n_manc_flex_mn, 1) * max(dur_s, 1e-6)))
            tilt = max(float(r_m3c["max_abs_pitch_deg"]), float(r_m3c["max_abs_roll_deg"]))
            layers["manc_1394_mujoco_3d_compliant"][sp_key] = _score_motor_layer_at_speed(
                seed, sp, dur_s, r_m3c["downs"], r_m3c["ups"], t_scaled,
                dn_hz_mean=dn_fid["dn_hz_mean"], vnc_mn_hz=m3c_mn_hz,
                peak_contact_n=float(max(r_m3c["peak_contact_n"])),
                thorax_tilt_deg=tilt,
                max_abs_pitch_deg=float(r_m3c["max_abs_pitch_deg"]),
                max_abs_roll_deg=float(r_m3c["max_abs_roll_deg"]),
                an_spikes=int(r_m3c["an_spikes"]),
            )

    return dict(
        seed=int(seed),
        brain_telemetry=brain_telemetry,
        layers=layers,
    )


def _speed_worker(task: tuple) -> tuple[str, dict]:
    seed, trained_state, speeds = task
    conns = load_v2_connectomes()
    manc_conn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(manc_conn, MANC_VNC_PARAMS)
    res = eval_speed_scaling_one_seed(
        int(seed), trained_state, speeds=speeds, connectomes=conns, manc_conn=manc_conn, ro_sel=ro_sel,
    )
    return str(int(seed)), res


def _train_wt_phase_a_worker(seed: int) -> tuple[str, list[np.ndarray]]:
    conns = load_v2_connectomes()
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(int(seed), "singles_train")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(int(seed), "practice")
    tr = run_v2_episode_with_dn(
        kl_st, kr_st, d4_st, t_st, seed=int(seed), rng_seed=int(seed) * 100 + 1,
        training=True, init_state=None, cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=conns,
    )
    pr = run_v2_episode_with_dn(
        kl_pr, kr_pr, d4_pr, t_pr, seed=int(seed), rng_seed=int(seed) * 100 + 30,
        training=True, init_state=tr["state"], cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=conns,
    )
    return str(int(seed)), [np.asarray(x, dtype=np.float64) for x in pr["state"]]


def aggregate_speed_study(per_seed_speed: dict, speeds: tuple[float, ...] = SPEEDS, seeds=DEV_SEEDS) -> dict:
    """Aggregate 3-seed means across speeds & motor layers and identify the primary bottleneck layer."""
    mean_layers: dict[str, dict] = {}
    for lkey in ("coba_20_1d", "manc_1394_1d", "manc_1394_mujoco_3d_tethered"):
        mean_layers[lkey] = {}
        for sp in speeds:
            sp_key = f"{sp:.2f}x"
            rows = [per_seed_speed[str(int(s))]["layers"][lkey][sp_key] for s in seeds]
            mean_layers[lkey][sp_key] = _mean_metric_dicts(rows)

    brain_mean = {}
    for sp in speeds:
        sp_key = f"{sp:.2f}x"
        rows = [per_seed_speed[str(int(s))]["brain_telemetry"][sp_key] for s in seeds]
        brain_mean[sp_key] = dict(
            dn_hz_mean=round(float(np.mean([r["dn_hz_mean"] for r in rows])), 3),
            dn_target_coverage=round(float(np.mean([r["dn_target_coverage"] for r in rows])), 5),
            dn_on_window_frac=round(float(np.mean([r["dn_on_window_frac"] for r in rows])), 5),
            kcgd_hz=round(float(np.mean([r["kcgd_hz"] for r in rows])), 3),
            kcabp_hz=round(float(np.mean([r["kcabp_hz"] for r in rows])), 3),
            aud_hz=round(float(np.mean([r["aud_hz"] for r in rows])), 3),
            lal_in_hz_mean=round(float(np.mean([r["lal_in_hz_mean"] for r in rows])), 3),
        )

    # Quantitative layer-by-layer bottleneck attribution
    bottleneck = {}
    for lkey in ("coba_20_1d", "manc_1394_1d", "manc_1394_mujoco_3d_tethered"):
        base_acc_f = mean_layers[lkey]["1.00x"]["lazer_acc_fixed"]
        base_acc_s = mean_layers[lkey]["1.00x"]["lazer_acc_scaled"]
        half_speed_fixed = None
        half_speed_scaled = None
        peak_eff_nps_fixed = max(mean_layers[lkey][f"{sp:.2f}x"]["effective_nps_fixed"] for sp in speeds)
        peak_eff_nps_scaled = max(mean_layers[lkey][f"{sp:.2f}x"]["effective_nps_scaled"] for sp in speeds)
        peak_speed_fixed = max(speeds, key=lambda sp: mean_layers[lkey][f"{sp:.2f}x"]["effective_nps_fixed"])
        for sp in speeds:
            r = mean_layers[lkey][f"{sp:.2f}x"]
            if half_speed_fixed is None and r["lazer_acc_fixed"] < 0.70 * base_acc_f:
                half_speed_fixed = float(sp)
            if half_speed_scaled is None and r["lazer_acc_scaled"] < 0.70 * base_acc_s:
                half_speed_scaled = float(sp)
        bottleneck[lkey] = dict(
            acc_1x_fixed=base_acc_f,
            acc_3x_fixed=mean_layers[lkey]["3.00x"]["lazer_acc_fixed"],
            acc_1x_scaled=base_acc_s,
            acc_3x_scaled=mean_layers[lkey]["3.00x"]["lazer_acc_scaled"],
            peak_effective_nps_fixed=peak_eff_nps_fixed,
            peak_effective_nps_speed=float(peak_speed_fixed),
            peak_effective_nps_scaled=peak_eff_nps_scaled,
            speed_below_70pct_baseline_fixed=half_speed_fixed,
            speed_below_70pct_baseline_scaled=half_speed_scaled,
            fused_press_rate_1x=mean_layers[lkey]["1.00x"]["fused_press_rate"],
            fused_press_rate_3x=mean_layers[lkey]["3.00x"]["fused_press_rate"],
        )

    # Identify first layer to degrade below 70% of its 1.0x accuracy (or largest relative drop at 1.5x/2.0x)
    layer_labels = ("coba_20_1d", "manc_1394_1d", "manc_1394_mujoco_3d_tethered")
    # Also check Brain DN target coverage 70% threshold
    brain_base_cov = brain_mean["1.00x"]["dn_target_coverage"]
    brain_half_cov = None
    for sp in speeds:
        if brain_half_cov is None and brain_mean[f"{sp:.2f}x"]["dn_target_coverage"] < 0.70 * brain_base_cov:
            brain_half_cov = float(sp)

    def _first_break(mode_key: str):
        candidates = []
        if brain_half_cov is not None:
            candidates.append(("brain_vpn_kc_mb_lal", brain_half_cov))
        for lk in layer_labels:
            sb = bottleneck[lk][mode_key]
            if sb is not None:
                candidates.append((lk, sb))
        if not candidates:
            return None
        min_sp = min(sp for _, sp in candidates)
        return [nm for nm, sp in candidates if sp == min_sp]

    drops_at_2x = {
        "brain_dn_coverage": (
            (brain_mean["1.00x"]["dn_target_coverage"] - brain_mean["2.00x"]["dn_target_coverage"])
            / max(brain_mean["1.00x"]["dn_target_coverage"], 1e-6)
        ),
        "coba_20_1d_fixed": (
            (mean_layers["coba_20_1d"]["1.00x"]["lazer_acc_fixed"] - mean_layers["coba_20_1d"]["2.00x"]["lazer_acc_fixed"])
            / max(mean_layers["coba_20_1d"]["1.00x"]["lazer_acc_fixed"], 1e-6)
        ),
        "manc_1394_1d_fixed": (
            (mean_layers["manc_1394_1d"]["1.00x"]["lazer_acc_fixed"] - mean_layers["manc_1394_1d"]["2.00x"]["lazer_acc_fixed"])
            / max(mean_layers["manc_1394_1d"]["1.00x"]["lazer_acc_fixed"], 1e-6)
        ),
        "manc_3d_tethered_fixed": (
            (mean_layers["manc_1394_mujoco_3d_tethered"]["1.00x"]["lazer_acc_fixed"] - mean_layers["manc_1394_mujoco_3d_tethered"]["2.00x"]["lazer_acc_fixed"])
            / max(mean_layers["manc_1394_mujoco_3d_tethered"]["1.00x"]["lazer_acc_fixed"], 1e-6)
        ),
        "coba_20_1d_scaled": (
            (mean_layers["coba_20_1d"]["1.00x"]["lazer_acc_scaled"] - mean_layers["coba_20_1d"]["2.00x"]["lazer_acc_scaled"])
            / max(mean_layers["coba_20_1d"]["1.00x"]["lazer_acc_scaled"], 1e-6)
        ),
        "manc_1394_1d_scaled": (
            (mean_layers["manc_1394_1d"]["1.00x"]["lazer_acc_scaled"] - mean_layers["manc_1394_1d"]["2.00x"]["lazer_acc_scaled"])
            / max(mean_layers["manc_1394_1d"]["1.00x"]["lazer_acc_scaled"], 1e-6)
        ),
        "manc_3d_tethered_scaled": (
            (mean_layers["manc_1394_mujoco_3d_tethered"]["1.00x"]["lazer_acc_scaled"] - mean_layers["manc_1394_mujoco_3d_tethered"]["2.00x"]["lazer_acc_scaled"])
            / max(mean_layers["manc_1394_mujoco_3d_tethered"]["1.00x"]["lazer_acc_scaled"], 1e-6)
        ),
    }

    return dict(
        speeds=[float(sp) for sp in speeds],
        brain_mean=brain_mean,
        layers_mean=mean_layers,
        compliant_7201=per_seed_speed.get("7201", {}).get("layers", {}).get("manc_1394_mujoco_3d_compliant", {}),
        bottleneck_summary=bottleneck,
        brain_speed_below_70pct_cov=brain_half_cov,
        first_breaking_layer_fixed=_first_break("speed_below_70pct_baseline_fixed"),
        first_breaking_layer_scaled=_first_break("speed_below_70pct_baseline_scaled"),
        relative_drop_at_2x={k: round(float(v), 4) for k, v in drops_at_2x.items()},
    )


# ---------------------------------------------------------------------------
# 5. Report Rendering & CLI Orchestration
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    rev = summary["experiment_1_reversal"]["mean_3seed"]
    spd = summary["experiment_2_speed_scaling"]
    sp_m = spd["layers_mean"]
    bm = spd["brain_mean"]
    comp = spd["compliant_7201"]

    lines = [
        "# Level 5 v2 Biological Stress & Plasticity Suite (`level5-v2-stress-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_v2_reversal_and_speed.py) · [Tests](../../tests/test_level5_v2_reversal_and_speed.py)",
        "",
        "Two closed-loop stress & plasticity experiments on the unmodified **Level 5 v2 Unified Brain** (`level5_v2_unified.py`), **Literal 1,394-Neuron `MANC v1.2.3` VNC** (`manc_v12_vnc.py`), and **3D Articulated MuJoCo Fly** (`manc_embodied_fly.py`) across dev seeds `7201–7203`:",
        "",
        "## 1. Experiment 1 — Mid-Life Key-Remap Reversal Learning (`WT` vs `NOS` KO vs `fumin` `dDAT` KO)",
        "",
        f"- **Protocol:** Strict single-pass `singles_train + practice` under normal `(J, D, K, F)` mapping (`Phase A`), then cyclic 4-key permutation `{REVERSAL_PERM}` (`J->D->K->F->J`, 0 fixed points) across 1, 2, and 3 reversal passes (`Phase B`), evaluated on held-out `singles` & `song`.",
        "",
        "### Held-Out `singles` Reversal Trajectory (`3-Seed Mean`)",
        "",
        "| Condition | Phase A Acc / Exact | Pass 0 Drop (`New` Acc / `Old` Persev) | Pass 1 `New` / `Old` Acc (Strict Persev) | Pass 2 `New` / `Old` Acc (Strict Persev) | **Pass 3 `New` / `Old` Acc (Exact / Utility / Persev)** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cond_name, _ in REVERSAL_CONDITIONS:
        c = rev[cond_name]
        pa = c["phase_a"]["singles"]
        p0 = c["reversal_passes"]["pass_0_post_remap"]["singles"]
        p1 = c["reversal_passes"]["pass_1"]["singles"]
        p2 = c["reversal_passes"]["pass_2"]["singles"]
        p3 = c["reversal_passes"]["pass_3"]["singles"]
        lines.append(
            f"| `{cond_name}` | {pa['lazer_acc']*100:.2f}% / {pa['exact_keys']*100:.2f}% | "
            f"{p0['new_mapping_acc']*100:.2f}% / {p0['strict_perseveration_rate']*100:.2f}% | "
            f"{p1['new_mapping_acc']*100:.2f}% / {p1['old_mapping_acc']*100:.2f}% ({p1['strict_perseveration_rate']*100:.1f}%) | "
            f"{p2['new_mapping_acc']*100:.2f}% / {p2['old_mapping_acc']*100:.2f}% ({p2['strict_perseveration_rate']*100:.1f}%) | "
            f"**{p3['new_mapping_acc']*100:.2f}%** / {p3['old_mapping_acc']*100:.2f}% ({p3['new_mapping_exact_keys']*100:.1f}% / {p3['new_mapping_utility']:+.3f} / {p3['strict_perseveration_rate']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "### Held-Out `song` Reversal Trajectory (`3-Seed Mean`)",
        "",
        "| Condition | Phase A Acc / Exact | Pass 0 Drop (`New` Acc / `Old` Persev) | Pass 1 `New` / `Old` Acc (Strict Persev) | Pass 2 `New` / `Old` Acc (Strict Persev) | **Pass 3 `New` / `Old` Acc (Exact / Utility / Persev)** |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cond_name, _ in REVERSAL_CONDITIONS:
        c = rev[cond_name]
        pa = c["phase_a"]["song"]
        p0 = c["reversal_passes"]["pass_0_post_remap"]["song"]
        p1 = c["reversal_passes"]["pass_1"]["song"]
        p2 = c["reversal_passes"]["pass_2"]["song"]
        p3 = c["reversal_passes"]["pass_3"]["song"]
        lines.append(
            f"| `{cond_name}` | {pa['lazer_acc']*100:.2f}% / {pa['exact_keys']*100:.2f}% | "
            f"{p0['new_mapping_acc']*100:.2f}% / {p0['strict_perseveration_rate']*100:.2f}% | "
            f"{p1['new_mapping_acc']*100:.2f}% / {p1['old_mapping_acc']*100:.2f}% ({p1['strict_perseveration_rate']*100:.1f}%) | "
            f"{p2['new_mapping_acc']*100:.2f}% / {p2['old_mapping_acc']*100:.2f}% ({p2['strict_perseveration_rate']*100:.1f}%) | "
            f"**{p3['new_mapping_acc']*100:.2f}%** / {p3['old_mapping_acc']*100:.2f}% ({p3['new_mapping_exact_keys']*100:.1f}% / {p3['new_mapping_utility']:+.3f} / {p3['strict_perseveration_rate']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "## 2. Experiment 2 — Superhuman Speed / High-BPM Biological Bottleneck Mapping (`1.0x`–`3.0x` Unseen `song`)",
        "",
        "All 3 motor layers are driven by the **exact same `1 ms` Level 5 v2 brain DN spike trains** at each speed (`1.0x–3.0x`).",
        "",
        "### Brain (`VPN/KC/MB/LAL`) & 3-Layer Motor Scaling (`3-Seed Mean`, Fixed-ms OD9 vs Speed-Scaled Windows)",
        "",
        "| Speed | Target NPS | Brain DN Hz (Cov) | `COBA-20 1D` Fixed / Scaled Acc (Eff NPS, Hold, Fused) | `MANC-1394 1D` Fixed / Scaled Acc (Eff NPS, MN Hz, Fused) | `MANC-1394 + 3D MuJoCo Tethered` Fixed / Scaled Acc (Eff NPS, Contact, Hold, Fused) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for sp in spd["speeds"]:
        sk = f"{sp:.2f}x"
        b = bm[sk]
        c1 = sp_m["coba_20_1d"][sk]
        m1 = sp_m["manc_1394_1d"][sk]
        m3 = sp_m["manc_1394_mujoco_3d_tethered"][sk]
        lines.append(
            f"| `{sk}` | {c1['target_nps']:.2f} | {b['dn_hz_mean']:.2f} Hz ({b['dn_target_coverage']*100:.1f}%) | "
            f"{c1['lazer_acc_fixed']*100:.1f}% / {c1['lazer_acc_scaled']*100:.1f}% ({c1['effective_nps_fixed']:.2f} NPS, {c1['mean_hold_ms']:.1f} ms, {c1['fused_press_rate']*100:.1f}%) | "
            f"{m1['lazer_acc_fixed']*100:.1f}% / {m1['lazer_acc_scaled']*100:.1f}% ({m1['effective_nps_fixed']:.2f} NPS, {m1['vnc_mn_hz']:.2f} Hz, {m1['fused_press_rate']*100:.1f}%) | "
            f"{m3['lazer_acc_fixed']*100:.1f}% / {m3['lazer_acc_scaled']*100:.1f}% ({m3['effective_nps_fixed']:.2f} NPS, {m3['peak_contact_n']:.1f} N, {m3['mean_hold_ms']:.1f} ms, {m3['fused_press_rate']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "### Seed `7201` `MANC-1394 + 3D MuJoCo Compliant` 2-DoF Thorax Speed Scaling",
        "",
        "| Speed | Target NPS | Fixed Acc / Exact | Scaled Acc / Exact | Eff NPS (Fixed / Scaled) | MN Hz | Hold (`ms`) | Fused Press Rate | Peak Contact (`N`) | Max Thorax Tilt (`°`) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sp in spd["speeds"]:
        sk = f"{sp:.2f}x"
        r = comp[sk]
        lines.append(
            f"| `{sk}` | {r['target_nps']:.2f} | {r['lazer_acc_fixed']*100:.1f}% / {r['exact_keys_fixed']*100:.1f}% | "
            f"{r['lazer_acc_scaled']*100:.1f}% / {r['exact_keys_scaled']*100:.1f}% | "
            f"{r['effective_nps_fixed']:.2f} / {r['effective_nps_scaled']:.2f} | "
            f"{r['vnc_mn_hz']:.2f} | {r['mean_hold_ms']:.1f} | {r['fused_press_rate']*100:.1f}% | "
            f"{r['peak_contact_n']:.2f} | {r['thorax_tilt_deg']:.2f}° |"
        )

    bn = spd["bottleneck_summary"]
    rd = spd["relative_drop_at_2x"]
    lines.extend([
        "",
        "### Biological Layer Bottleneck Attribution",
        "",
        f"- **First layer below 70% of `1.00x` accuracy (`fixed_ms` / `scaled`):** fixed-ms=`{spd['first_breaking_layer_fixed']}`, speed-scaled=`{spd['first_breaking_layer_scaled']}` (Brain DN coverage <70% speed=`{spd['brain_speed_below_70pct_cov']}`).",
        f"- **Relative accuracy/coverage drop at `2.00x` vs `1.00x` (fixed-ms | scaled):** Brain DN coverage `{rd['brain_dn_coverage']*100:+.1f}%`, `COBA-20 1D` `{rd['coba_20_1d_fixed']*100:+.1f}% | {rd['coba_20_1d_scaled']*100:+.1f}%`, `MANC-1394 1D` `{rd['manc_1394_1d_fixed']*100:+.1f}% | {rd['manc_1394_1d_scaled']*100:+.1f}%`, `MANC-1394 + 3D MuJoCo` `{rd['manc_3d_tethered_fixed']*100:+.1f}% | {rd['manc_3d_tethered_scaled']*100:+.1f}%`.",
        f"- **Peak achieved `effective_nps` (fixed-ms):** `COBA-20 1D` = `{bn['coba_20_1d']['peak_effective_nps_fixed']:.2f} NPS` (@ `{bn['coba_20_1d']['peak_effective_nps_speed']:.2f}x`), `MANC-1394 1D` = `{bn['manc_1394_1d']['peak_effective_nps_fixed']:.2f} NPS` (@ `{bn['manc_1394_1d']['peak_effective_nps_speed']:.2f}x`), `MANC-1394 + 3D MuJoCo` = `{bn['manc_1394_mujoco_3d_tethered']['peak_effective_nps_fixed']:.2f} NPS` (@ `{bn['manc_1394_mujoco_3d_tethered']['peak_effective_nps_speed']:.2f}x`).",
        f"- **Tetanic fusion (`fused_press_rate`, holds >= 100 ms) from `1.00x` -> `3.00x`:** `COBA-20 1D` `{bn['coba_20_1d']['fused_press_rate_1x']*100:.1f}% -> {bn['coba_20_1d']['fused_press_rate_3x']*100:.1f}%`, `MANC-1394 1D` `{bn['manc_1394_1d']['fused_press_rate_1x']*100:.1f}% -> {bn['manc_1394_1d']['fused_press_rate_3x']*100:.1f}%`, `MANC-1394 + 3D MuJoCo` `{bn['manc_1394_mujoco_3d_tethered']['fused_press_rate_1x']*100:.1f}% -> {bn['manc_1394_mujoco_3d_tethered']['fused_press_rate_3x']*100:.1f}%`.",
        "",
        "## Verification",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_reversal_and_speed.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(
    out: Path = OUT,
    *,
    seeds: tuple[int, ...] = DEV_SEEDS,
    speeds: tuple[float, ...] = SPEEDS,
    max_workers: int = MAX_CPU_WORKERS,
    exp2_only: bool = False,
) -> dict:
    t0 = time.perf_counter()
    workers = min(int(max_workers), MAX_CPU_WORKERS)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    if exp2_only:
        wt_states = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for s_key, st in pool.map(_train_wt_phase_a_worker, [int(s) for s in seeds]):
                wt_states[s_key] = st
                print(f"[Exp2 WT Phase A trained] seed={s_key}", flush=True)
        rev_section = None
    else:
        # Run Experiment 1 across all 3 conditions x 3 seeds (`max_workers=2`, CPU only)
        tasks = []
        for cond_name, patch in REVERSAL_CONDITIONS:
            for s in seeds:
                tasks.append((cond_name, patch, int(s), cond_name == "WT_intact"))

        per_cond_seed: dict[str, dict] = {c: {} for c, _ in REVERSAL_CONDITIONS}
        wt_states = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for cond_name, seed, res in pool.map(_reversal_chain_worker, tasks):
                if cond_name == "WT_intact":
                    wt_states[str(seed)] = res.pop("_phase_a_state")
                per_cond_seed[cond_name][str(seed)] = res
                p0 = res["reversal_passes"]["pass_0_post_remap"]["singles"]
                p3 = res["reversal_passes"]["pass_3"]["singles"]
                print(
                    f"[Exp1 {cond_name:16s} seed={seed}] ({res['wall_s']:.1f}s) | "
                    f"PhaseA singles={res['phase_a']['singles']['lazer_acc']*100:.1f}% | "
                    f"Pass0 new={p0['new_mapping_acc']*100:.1f}% | "
                    f"Pass3 new={p3['new_mapping_acc']*100:.1f}% old={p3['old_mapping_acc']*100:.1f}% "
                    f"persev={p3['strict_perseveration_rate']*100:.1f}%",
                    flush=True,
                )

        rev_section = dict(
            permutation=list(REVERSAL_PERM),
            passes=list(REVERSAL_PASSES),
            conditions=[c for c, _ in REVERSAL_CONDITIONS],
            mean_3seed=aggregate_reversal_study(per_cond_seed, seeds=seeds),
            per_seed=per_cond_seed,
        )

    # Experiment 2: Speed Scaling (`1.0x..3.0x`) using exact WT Phase A trained states
    sp_tasks = [(int(s), wt_states[str(int(s))], speeds) for s in seeds]
    per_seed_speed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s_key, res in pool.map(_speed_worker, sp_tasks):
            per_seed_speed[s_key] = res
            print(
                f"[Exp2 speed seed={s_key}] "
                + " | ".join(
                    f"{sp:.2f}x: C={res['layers']['coba_20_1d'][f'{sp:.2f}x']['lazer_acc_fixed']*100:.1f}% "
                    f"M1={res['layers']['manc_1394_1d'][f'{sp:.2f}x']['lazer_acc_fixed']*100:.1f}% "
                    f"M3={res['layers']['manc_1394_mujoco_3d_tethered'][f'{sp:.2f}x']['lazer_acc_fixed']*100:.1f}%"
                    for sp in speeds
                ),
                flush=True,
            )

    speed_section = aggregate_speed_study(per_seed_speed, speeds=speeds, seeds=seeds)
    speed_section["per_seed"] = per_seed_speed

    if exp2_only:
        return dict(
            study="level5-v2-stress-001-exp2",
            seeds=[int(s) for s in seeds],
            experiment_2_speed_scaling=speed_section,
            wall_s=round(time.perf_counter() - t0, 2),
        )

    summary = dict(
        study="level5-v2-stress-001",
        seeds=[int(s) for s in seeds],
        max_workers=workers,
        experiment_1_reversal=rev_section,
        experiment_2_speed_scaling=speed_section,
        wall_s=round(time.perf_counter() - t0, 2),
    )
    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-v2-stress-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=[int(s) for s in seeds],
        max_workers=workers,
        reversal_permutation=list(REVERSAL_PERM),
        reversal_passes=list(REVERSAL_PASSES),
        reversal_conditions=[c for c, _ in REVERSAL_CONDITIONS],
        speeds=[float(sp) for sp in speeds],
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
        wall_s=summary["wall_s"],
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    exp2_flag = "--exp2-only" in sys.argv[1:]
    res = run_study(exp2_only=exp2_flag)
    print(f"Completed level5-v2-stress-001 in {res['wall_s']}s", flush=True)
