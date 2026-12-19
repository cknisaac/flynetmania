"""Level 5 Upgrade D: Live Closed-Loop Unified Level 5 Brain + 3D Articulated MuJoCo Fly Legs.

Couples the exact 100% conductance-based (COBA) Unified Level 5 biological brain
(`synapses/level5_unified_bio.py`) directly to the validated 3D articulated MuJoCo
Drosophila biomechanical rig (`synapses/embodied_fly_leg.py`, MuJoCo 4.2.0,
NeuroMechFly v2 proportions, real 3D FeCO proprioception + Campaniform Sensilla
`<touch>` load sensors, tethered and compliant 2-DoF thorax) DURING BOTH learning
(`singles_train + practice`) and evaluation (`singles`, `chords`, `song`).

Causal closed-loop architecture (zero invented biology, zero parameter retuning):
  1. Brain forward (`_brain_frame_prepare_5ms` + 5 x `_brain_substep_1ms`):
     Runs exact 1 ms Spiking VPN -> 423 COBA KCs (295 KCg-d + 128 KCab-p) + DPM +
     APL + 24 JO Audio -> 17 COBA-2C MBONs -> 8 COBA-2C FBN/SMP -> 2 Relays ->
     18 COBA-2C LAL/PS INs -> 4 COBA-2C DNs, producing 1 ms DN spike trains.
  2. COBA VNC + 3D MuJoCo (`_coba_vnc_4leg_ctrl_step` + `mj_step` + `_update_feco_4leg`):
     On every 1 ms step, live 3D `femur_tibia` `jointpos`/`jointvel` FeCO sensors
     feed into the COBA VNC (`MN_ext` + `IN_inh`), `coba_vnc_premotor_step_1ms`
     computes slow/fast flexor and extensor forces driving MuJoCo leg joint
     torques, `mj_step` advances 1 ms of 3D contact physics, and `<touch>` sensors
     record Campaniform Sensilla normal contact forces.
  3. 3D Switch Contact -> OD9 Judge -> Molecular Plasticity (`_brain_frame_plasticity_5ms`):
     On the 5 ms (200 Hz) polling clock, real 3D MuJoCo keycap slide travel
     (`s_key_pos / key_travel >= 0.45`, hysteresis release `<= 0.25`) triggers
     key-down/up events fed into `judge()`, driving live PAM/PPL1 DA bursts,
     Dop1R1/Dop1R2, Rutabaga AC1, dunce PDE4, PKA, and DPM 5-HT consolidation.

Because `DN -> VNC` has a 5 ms cervical connective delay and nothing upstream of the
VNC reads MuJoCo/FeCO within a 5 ms frame, stepping the brain in 5 ms causal blocks
synchronized with 5 x 1 ms VNC+MuJoCo substeps (`step_mode="5ms"`) is 100%
mathematically bit-exact to 1 ms interleaved stepping (`step_mode="1ms"`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
from numba import njit
import numpy as np

from behavior.analysis import audit
from behavior.core import UTILITY, WINDOWS, judge
from behavior.records import replay_score
from behavior.screens import sha, write
from vision.registration import CACHE
from . import jon_audio
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    LEFT_MBON_POL,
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
    KC_G_VPN_TO_KC,
    SPIKING_VPN_PARAMS,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .deep_mb_biochem import MOLECULAR_PARAMS
from .embodied_fly_leg import (
    EMBODIED_CFG,
    KEY_NAMES,
    LEG_NAMES,
    MODEL_N_TO_REAL_UN,
    _update_feco_4leg,
    get_fly_model,
)
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    CONNECTOME_NPZ,
    CV_F_E,
    CV_F_F,
    CV_F_S,
    CV_FECO_POS,
    CV_FECO_VEL,
    CV_X_JOINT,
    DEFAULT_UNIFIED_CFG,
    coba_vnc_premotor_step_1ms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    run_unified_level5_episode,
    unified_423kc_dpm_apl_step_1ms,
    unified_fbn8_step_1ms,
    unified_lal_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-embodied-001")

# Flat scalar layout for Numba step functions (avoids returning dozens of scalars)
SF_V_MIN_ALL = 0
SF_V_MAX_ALL = 1
SF_DPM_5HT_ACC_L = 2
SF_DPM_5HT_ACC_R = 3
SF_S_MBL0_AVG = 4
SF_VD_M20 = 5
SF_VS_M20 = 6
SF_AHP_M20 = 7
SF_S_M20 = 8
SF_VD_LAL = 9
SF_VS_LAL = 10
SF_AHP_LAL = 11
SF_S_LAL = 12
SF_KC_VIS_ACTIVE = 13
SF_G_DPM_M11 = 14
SF_KCABP_M11_EXC = 15
N_SCALARS_F = 16

SI_KC_SP_G = 0
SI_KC_SP_A = 1
SI_AUD_SP_TOT = 2
SI_REF_M20 = 3
SI_REF_LAL = 4
SI_ANY_DN_CD = 5
SI_STEP_MS = 6
N_SCALARS_I = 7


# ---------------------------------------------------------------------------
# 1. Exact Modular @njit Kernels (1D / 1ms Embodied / 5ms Causal-Chunked)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _brain_frame_prepare_5ms(
    f,
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    aud_gains,
    is_global_da, rate,
    vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
    q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
    q_rate, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    w_slow_l, w_slow_r, w_slow_ab,
    # Mutable episode state arrays
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
    v_g, r_g, sf_g, s_g, ca_g, g_exc_g, buf_g,
    v_a, r_a, sf_a, s_a, ca_a, g_drv_a, buf_a,
    s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
    ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
    dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
    rcam_g, rcam_a,
    et_l, ew_l, et_r, ew_r, et_a, ew_a,
    aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
    ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
    dn_fired_f, sf_arr, si_arr,
):
    u_l = 147
    u_r = 148
    u_ab = 128
    n_aud = len(aud_gains)
    sub = 5
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]

    # 1a) Causal onset adaptation for 295 bilateral spiking VPNs
    for u in range(u_l):
        xi = x_kc_l[f, u]
        if xi < 0.0:
            xi = 0.0
        tr = xi - g_vpn_ad * ad[u]
        gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
        ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
    for u in range(u_r):
        idx = u_l + u
        xi = x_kc_r[f, u]
        if xi < 0.0:
            xi = 0.0
        tr = xi - g_vpn_ad * ad[idx]
        gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
        ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

    # 1b) Direct spiking VPN -> DN pool
    csum = 0.0
    for k in range(4):
        rk = dn4_vis[f, k]
        ok = dn_ad[k] - rk
        if ok < 0.0:
            ok = 0.0
        dn_ad[k] = q_dn_ad * dn_ad[k] + (1.0 - q_dn_ad) * rk
        nk = ok / dn4_scales[k]
        if nk > 2.5:
            nk = 2.5
        dn_on[k] = nk
        csum += nk
    cmean = csum * 0.25
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    for k in range(4):
        blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
        if is_global_da:
            r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + (1.0 - q_rate) * blend_k
        base_idx = k * 4
        for p in range(4):
            g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

    # 1c) 5 x 1 ms substeps: Spiking VPN -> 423 KCs + DPM + APL & 24 JO Audio
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    kc_sp_g = si_arr[SI_KC_SP_G]
    kc_sp_a = si_arr[SI_KC_SP_A]
    aud_sp_tot = si_arr[SI_AUD_SP_TOT]

    for s_i in range(sub):
        _, mn_v, mx_v = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
        if mn_v < v_min_all:
            v_min_all = mn_v
        if mx_v > v_max_all:
            v_max_all = mx_v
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
        if mn_k < v_min_all:
            v_min_all = mn_k
        if mx_k > v_max_all:
            v_max_all = mx_k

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
            if mn_a < v_min_all:
                v_min_all = mn_a
            if mx_a > v_max_all:
                v_max_all = mx_a

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all
    si_arr[SI_KC_SP_G] = kc_sp_g
    si_arr[SI_KC_SP_A] = kc_sp_a
    si_arr[SI_AUD_SP_TOT] = aud_sp_tot
    sf_arr[SF_DPM_5HT_ACC_L] += dpm_5ht[0]
    sf_arr[SF_DPM_5HT_ACC_R] += dpm_5ht[1]

    # Presynaptic Ca2+/Calmodulin -> CaM-primed AC1
    act_kc_tot = 0
    if rate > 0.0:
        for u in range(295):
            cau = ca_g[u]
            if s_g[u] > 0.05:
                act_kc_tot += 1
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
    sf_arr[SF_KC_VIS_ACTIVE] = 1.0 if act_kc_tot >= 4 else 0.0

    # 2) Dendritic conductances onto 17 COBA-2C MBONs
    g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
    kcabp_m11_inh = 0.0
    if kcabp_scale > 0.0:
        kcabp_m11_exc = g_kcabp_mbon11_ns * (float(s_a.sum()) / 128.0)
    else:
        kcabp_m11_exc = 0.0

    for m in range(7):
        mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_l[m]
        for u in range(u_l):
            if bin_l[m, u] > 0.0:
                xk = s_g[u] * kc_syn_scale
                if rate > 0.0:
                    et_l[m, u] *= q_tap
                    ew_l[m, u] *= q_wait
                if xk > 1e-8 or is_global_da:
                    wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                    wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                    du = dend_l[m, u] * xk
                    mp += wpe * du
                    mn += wne * du
                    du_sum += du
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
        h_eff = pol * h_l[m] * du_sum if is_global_da else 0.0
        if pol > 0.0:
            ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
        else:
            ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
        if m == 0:
            ge_mbl[0] += kcabp_m11_exc
            gi_mbl[0] += g_dpm_m11 + kcabp_m11_inh

    for r in range(4):
        mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_r[r]
        for u in range(u_r):
            if bin_r[r, u] > 0.0:
                xk = s_g[u_l + u] * kc_syn_scale
                if rate > 0.0:
                    et_r[r, u] *= q_tap
                    ew_r[r, u] *= q_wait
                if xk > 1e-8 or is_global_da:
                    wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                    wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                    du = dend_r[r, u] * xk
                    mp += wpe * du
                    mn += wne * du
                    du_sum += du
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
        h_eff = pol * h_r[r] * du_sum if is_global_da else 0.0
        if pol > 0.0:
            ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
        else:
            ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)

    for a in range(6):
        mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_ab[a]
        if kcabp_scale > 0.0:
            for u in range(u_ab):
                if bin_ab[a, u] > 0.0:
                    xk = s_a[u] * kc_syn_scale
                    if rate > 0.0:
                        et_a[a, u] *= q_tap
                        ew_a[a, u] *= q_wait
                    if xk > 1e-8 or is_global_da:
                        wpe = (1.0 - ws) * wpf_a[a, u] + ws * wps_a[a, u]
                        wne = (1.0 - ws) * wnf_a[a, u] + ws * wns_a[a, u]
                        du = dend_ab[a, u] * xk
                        mp += wpe * du
                        mn += wne * du
                        du_sum += du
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
        h_eff = pol * h_ab[a] * du_sum if is_global_da else 0.0
        if pol > 0.0:
            ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kcabp_ab_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbab[a] = g_kcabp_ab_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
        else:
            ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kcabp_ab_exc_ns * h_eff if h_eff > 0.0 else 0.0)
            gi_mbab[a] = g_kcabp_ab_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)

    for k in range(4):
        dn_fired_f[k] = 0


@njit(cache=True)
def _brain_substep_1ms(
    f,
    bg_exc_sp, bg_inh_sp,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs, lal_coeffs, in_coba_coeffs,
    q_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    # State
    v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot,
    s17,
    vd_dn, vs_dn, ahp_dn, ref_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    dn_fired_f, sf_arr, si_arr,
    dn_out_row,
):
    sub = 5
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]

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
                    if w_jm > 0.0:
                        ce += g_x * w_jm * sj
                    else:
                        ci += g_x * (-w_jm) * sj
        vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
            vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
            ge_mbl[m] + ce, gi_mbl[m] + ci, 0.0, 0.0, mbon_coba_coeffs,
        )
        if sp:
            s_mbl[m] += 1.0
            sp_mbl[m] += 1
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
                    if w_jm > 0.0:
                        ce += g_ab_m2m_ns * w_jm * sj
                    else:
                        ci += g_ab_m2m_ns * (-w_jm) * sj
        vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
            vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r],
            ge_mbr[r] + ce, gi_mbr[r] + ci, 0.0, 0.0, mbon_coba_coeffs,
        )
        if sp:
            s_mbr[r] += 1.0
            sp_mbr[r] += 1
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
                    if w_jm > 0.0:
                        ce += g_ab_m2m_ns * w_jm * sj
                    else:
                        ci += g_ab_m2m_ns * (-w_jm) * sj
        vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], sp = coba_2c_step_1ms(
            vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a],
            ge_mbab[a] + ce, gi_mbab[a] + ci, 0.0, 0.0, mbon_coba_coeffs,
        )
        if sp:
            s_mbab[a] += 1.0
            sp_mbab[a] += 1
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

    s_m20 = sf_arr[SF_S_M20] * q_syn
    vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
        sf_arr[SF_VD_M20], sf_arr[SF_VS_M20], sf_arr[SF_AHP_M20], int(si_arr[SI_REF_M20]),
        g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
        g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
    )
    if sp:
        s_m20 += 1.0
    sf_arr[SF_VD_M20] = vd_m20; sf_arr[SF_VS_M20] = vs_m20; sf_arr[SF_AHP_M20] = ahp_m20
    si_arr[SI_REF_M20] = ref_m20; sf_arr[SF_S_M20] = s_m20

    s_lal = sf_arr[SF_S_LAL] * q_syn
    vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
        sf_arr[SF_VD_LAL], sf_arr[SF_VS_LAL], sf_arr[SF_AHP_LAL], int(si_arr[SI_REF_LAL]),
        g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
        g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
        0.0, 0.0, mbon_coba_coeffs,
    )
    if sp:
        s_lal += 1.0
    sf_arr[SF_VD_LAL] = vd_lal; sf_arr[SF_VS_LAL] = vs_lal; sf_arr[SF_AHP_LAL] = ahp_lal
    si_arr[SI_REF_LAL] = ref_lal; sf_arr[SF_S_LAL] = s_lal

    if enable_lal:
        _, mn_in, mx_in = unified_lal_step_1ms(
            vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
            s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp,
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
            ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0]
            gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0] + g_dn_inh_lal[0]
        elif k == 1:
            ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1]
            gi_d = s_bgi[1] + g_dn_inh_lal[1]
        elif k == 2:
            ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2]
            gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
        else:
            ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal + g_dn_exc_dir[3]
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
        dn_out_row[k] = float(sp)

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all


@njit(cache=True)
def _brain_frame_post_substeps(
    q_mbon, s_mbl, s_fbn8, s_fbn8_avg, dn_fired_f, is_global_da, gda_cd_frames, sf_arr, si_arr,
):
    sf_arr[SF_S_MBL0_AVG] = q_mbon * sf_arr[SF_S_MBL0_AVG] + (1.0 - q_mbon) * s_mbl[0]
    for fi in range(8):
        s_fbn8_avg[fi] = q_mbon * s_fbn8_avg[fi] + (1.0 - q_mbon) * s_fbn8[fi]
    if is_global_da:
        any_dn_now = (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0
        if any_dn_now:
            si_arr[SI_ANY_DN_CD] = gda_cd_frames
        elif si_arr[SI_ANY_DN_CD] > 0:
            si_arr[SI_ANY_DN_CD] -= 1


@njit(cache=True)
def _brain_frame_forward_5ms(
    f,
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    bg_exc_sp, bg_inh_sp,
    aud_gains,
    is_global_da, rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs, lal_coeffs, in_coba_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns, g_vis_dn_ns,
    q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
    q_rate, q_syn, q_mbon, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal, gda_cd_frames,
    w_slow_l, w_slow_r, w_slow_ab,
    # Mutable episode state
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
    v_g, r_g, sf_g, s_g, ca_g, g_exc_g, buf_g,
    v_a, r_a, sf_a, s_a, ca_a, g_drv_a, buf_a,
    s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
    ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
    dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
    rcam_g, rcam_a,
    et_l, ew_l, et_r, ew_r, et_a, ew_a,
    aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, s_fbn8_avg, fbn_sp_tot,
    s17,
    vd_dn, vs_dn, ahp_dn, ref_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    dn_fired_f, sf_arr, si_arr,
    dn_spikes_5x4,
):
    _brain_frame_prepare_5ms(
        f,
        x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
        dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
        w_shared_kc_to_kcabp,
        kcgd_indptr, kcgd_indices, kcgd_w,
        kcabp_indptr, kcabp_indices, kcabp_w,
        kcgd_to_dpm_w, dpm_to_kcgd_w,
        kcabp_to_dpm_w, dpm_to_kcabp_w,
        aud_gains,
        is_global_da, rate,
        vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
        g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
        g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
        g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
        g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
        g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
        dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
        q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
        k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
        q_rate, g_mbon_base_ns, g_ab_base_ns,
        g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
        g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
        w_slow_l, w_slow_r, w_slow_ab,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
        v_g, r_g, sf_g, s_g, ca_g, g_exc_g, buf_g,
        v_a, r_a, sf_a, s_a, ca_a, g_drv_a, buf_a,
        s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
        ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
        dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
        rcam_g, rcam_a,
        et_l, ew_l, et_r, ew_r, et_a, ew_a,
        aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
        ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
        dn_fired_f, sf_arr, si_arr,
    )
    for s_i in range(5):
        _brain_substep_1ms(
            f,
            bg_exc_sp, bg_inh_sp,
            m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
            lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
            vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs, lal_coeffs, in_coba_coeffs,
            q_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
            g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
            g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
            g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
            g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
            g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
            g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
            g_bg_exc_ns, g_bg_inh_ns, enable_lal,
            v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
            vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
            vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
            vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
            vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot,
            s17,
            vd_dn, vs_dn, ahp_dn, ref_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
            vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
            g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
            dn_fired_f, sf_arr, si_arr,
            dn_spikes_5x4[s_i],
        )
    _brain_frame_post_substeps(
        q_mbon, s_mbl, s_fbn8, s_fbn8_avg, dn_fired_f, is_global_da, gda_cd_frames, sf_arr, si_arr,
    )


@njit(cache=True)
def _coba_vnc_4leg_ctrl_step(
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    feco_pos, feco_vel,
    step_vnc,
    dn_row,
    vnc_coeffs,
    ctrl_out,
    spike_counts,
    sf_arr,
    g_coxa, g_ft, f_sat,
    inject_feco,
):
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    for k in range(4):
        if inject_feco:
            vnc_st[k, CV_FECO_POS] = feco_pos[k]
            vnc_st[k, CV_FECO_VEL] = feco_vel[k]
        _, sp_ie, sp_ii, sp_ms, sp_mf, sp_me, mn_v, mx_v = coba_vnc_premotor_step_1ms(
            vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
            step_vnc, dn_row[k], vnc_coeffs,
        )
        if mn_v < v_min_all:
            v_min_all = mn_v
        if mx_v > v_max_all:
            v_max_all = mx_v
        spike_counts[k, 0] += sp_ie
        spike_counts[k, 1] += sp_ii
        spike_counts[k, 2] += sp_ms
        spike_counts[k, 3] += sp_mf
        spike_counts[k, 4] += sp_me
        f_net = (vnc_st[k, CV_F_S] + vnc_st[k, CV_F_F]) - vnc_st[k, CV_F_E]
        f_eff = f_sat * math.tanh(f_net / f_sat) if f_net > 0.0 else f_net
        ctrl_out[2 * k] = g_coxa * f_eff
        ctrl_out[2 * k + 1] = g_ft * f_eff
    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all


@njit(cache=True)
def _coba_vnc_5ms_1d_step(
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    dn_spikes_5x4, vnc_coeffs, spike_counts, sf_arr, si_arr,
):
    step_ms = si_arr[SI_STEP_MS]
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    for s_i in range(5):
        for k in range(4):
            _, sp_ie, sp_ii, sp_ms, sp_mf, sp_me, mn_v, mx_v = coba_vnc_premotor_step_1ms(
                vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                step_ms, dn_spikes_5x4[s_i, k], vnc_coeffs,
            )
            if mn_v < v_min_all: v_min_all = mn_v
            if mx_v > v_max_all: v_max_all = mx_v
            spike_counts[k, 0] += sp_ie
            spike_counts[k, 1] += sp_ii
            spike_counts[k, 2] += sp_ms
            spike_counts[k, 3] += sp_mf
            spike_counts[k, 4] += sp_me
        step_ms += 1
    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all
    si_arr[SI_STEP_MS] = step_ms


@njit(cache=True)
def _brain_frame_plasticity_5ms(
    f, n_frames,
    switch_val,
    x_on, x_off, min_rel,
    bin_l, bin_r, bin_ab,
    fbn8_to_dan_signed, kcgd_to_dan_w, kcabp_to_dan_w,
    tonic_pam, tonic_ppl1,
    targets_flat, targets_starts,
    is_global_da, rate,
    n_aud, audio_scale, kcabp_scale,
    gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
    q_rate, alpha_p,
    cost, omission_drive, miss_drive,
    c_wait, k_inh, q_wait,
    g_mbon11_to_ppl101, g_kc_to_dan, g_fbn_to_dan, fbn_dan_scale,
    q_da, gamma_uM, da_burst_uM, da_ves_u, q_ves,
    ec50_d1, n1, q_des, d1_des_frac,
    ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
    k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    w_max, w_mid,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
    # State
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    s_g, s_a, dpm_5ht,
    rcam_g, rcam_a,
    et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
    et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
    et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
    aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
    aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
    aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
    c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1, ves_pam, ves_ppl1,
    r_dn_hz, r_vis_dn_ema, p_dn,
    gsp, gsn, gd1p, gd1n, d2_boost,
    s_fbn8_avg,
    pressed, last_up, downs, ups, n_down, n_up,
    j_ptr, emitted_k, new_down_k, dn_fired_f,
    sf_arr, si_arr,
):
    u_l = 147
    u_r = 148
    u_ab = 128
    dt = 0.005
    t = (f + 1) * 5
    kc_vis_active = sf_arr[SF_KC_VIS_ACTIVE]
    any_dn_cd = si_arr[SI_ANY_DN_CD]
    s_mbl0_avg = sf_arr[SF_S_MBL0_AVG]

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

    # 6) Environment OD9 judge (strictly outside the fly)
    for k in range(4):
        emitted_k[k] = 0.0
        st_idx = targets_starts[k]
        en_idx = targets_starts[k + 1]
        ev = new_down_k[k] == 1
        if st_idx + j_ptr[k] < en_idx:
            target = targets_flat[st_idx + j_ptr[k]]
            if t - target > WINDOWS[4]:
                outc = 5
            elif ev:
                outc = judge(t - target)
            else:
                outc = -1
            if outc >= 0:
                emitted_k[k] = UTILITY[outc]
                j_ptr[k] += 1

    # 7) Molecular Rutabaga AC1 / dunce PDE / Dop1R1-Dop1R2 / DPM 5-HT + FBN/SMP->DAN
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
        if m11_sup < 0.55:
            m11_sup = 0.55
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
        c_pam[0] = c_pam[0] * q_da + gamma_uM * tonic_pam[f, 0] + kc_da_pam
        c_ppl1[0] = c_ppl1[0] * q_da + gamma_uM * tonic_ppl1[f, 0] * m11_sup + kc_da_ppl1
        ves_pam[0] = 1.0 - q_ves * (1.0 - ves_pam[0])
        ves_ppl1[0] = 1.0 - q_ves * (1.0 - ves_ppl1[0])
        if any_pos > 0.0:
            net_p = any_pos - cost
            if net_p > 0.0:
                rel = da_burst_uM * net_p * (1.0 + fbn_mod_pam) * ves_pam[0]
                if rel < 0.0: rel = 0.0
                ves_pam[0] *= 1.0 - da_ves_u
                c_pam[0] += rel
        neg_s = any_neg + any_om
        if neg_s > 0.0:
            rel = da_burst_uM * neg_s * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[0]
            if rel < 0.0: rel = 0.0
            ves_ppl1[0] *= 1.0 - da_ves_u
            c_ppl1[0] += rel
        for k in range(1, 4):
            c_pam[k] = c_pam[0]
            c_ppl1[k] = c_ppl1[0]
    else:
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
        pk = p_dn[kd]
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
                dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                wp = wpf_a[a, u] + dp
                wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                wn = wnf_a[a, u] + dn
                wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                wps_a[a, u] = qc * wps_a[a, u] + (1.0 - qc) * wpf_a[a, u]
                wns_a[a, u] = qc * wns_a[a, u] + (1.0 - qc) * wnf_a[a, u]


# ---------------------------------------------------------------------------
# 2. Closed-Loop Episode Runner (1D VNC / 3D MuJoCo Tethered & Compliant)
# ---------------------------------------------------------------------------

def _init_weights_and_homeo(init_state, bconn, uconn, w_max: float, n_aud: int):
    w_mid = 0.5 * w_max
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
        ) = [np.array(a, dtype=np.float64, copy=True) for a in init_state]
    return (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    )


def run_level5_embodied_episode(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg=DEFAULT_UNIFIED_CFG,
    unified_conn=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    real_tonic_da: bool = True,
    embodied: bool = True,
    mode: str = "tethered",
    step_mode: str = "5ms",
    ablate_feco: bool = False,
    mujoco_cfg: dict | None = None,
    record_traces: bool = False,
):
    """Run one complete 4-key episode with Unified Level 5 Brain live-coupled to 3D MuJoCo (or 1D VNC).

    Args:
        embodied: If True, couples COBA VNC live to the 3D MuJoCo fly (`mode`).
                  If False, runs exact 1D VNC switch (bit-identical to `level5_unified_bio`).
        mode: `"tethered"` or `"compliant"` (2-DoF thorax suspension).
        step_mode: `"5ms"` (5 ms causal block synchronization, bit-exact to `"1ms"`) or `"1ms"`.
        ablate_feco: Ablate 3D FeCO proprioception into COBA VNC.
        record_traces: Store 5 ms physical keycap travel, `<touch>` load, FeCO, and tilt traces.
    """
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    if step_mode not in ("5ms", "1ms"):
        raise ValueError(f"Unknown step_mode {step_mode!r}")
    if embodied and mode not in ("tethered", "compliant"):
        raise ValueError(f"Unknown mode {mode!r}")
    is_global = regime == "global_da"

    t_wall0 = time.perf_counter()
    bconn = load_bilateral_connectome()
    uconn = load_unified_connectome() if unified_conn is None else unified_conn

    n = int(kc_l.shape[0])
    dur_ms = n * 5
    dt = 0.005
    u_l, u_r, u_ab = 147, 148, 128
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])
    n_in = int(uconn["lal_w_in_dn"].shape[0])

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
    if real_tonic_da:
        if is_global:
            tp = sample_real_tonic_da(n, rng)
            tn = sample_real_tonic_da(n, rng)
            tonic_pam = np.column_stack([tp] * 4)
            tonic_ppl1 = np.column_stack([tn] * 4)
        else:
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
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=ablate_feco)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0

    # Precomputed decay/biochem constants matching level5_unified_bio.py bit-for-bit
    e_l = float(mbon_coba_coeffs[CC_E_L])
    tau_vpn_ad_s = float(cfg["tau_vpn_ad_s"])
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    tau_aud_ad_s = float(cfg["tau_aud_ad_s"])
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
    q_dn_ad = math.exp(-dt / 0.25)
    q_ca_1ms = math.exp(-1.0 / float(cfg["tau_ca_ms"]))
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
    da_lam = float(LAMBDA)
    q_da = math.exp(-da_lam * dt)
    tau_ves = float(cfg["gda_tau_ves_rec_s"]) if is_global else float(cfg["tau_ves_rec_s"])
    q_ves = math.exp(-dt / tau_ves)
    q_des = math.exp(-5.0 / float(cfg["tau_d1_des_ms"]))
    q_gq_up = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_up_s"]))
    q_gq_dn = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_dn_s"]))
    k_dunce = float(cfg["k_dunce"])
    q_camp = math.exp(-k_dunce * dt / float(cfg["tau_camp_s"]))
    q_syn = math.exp(-1.0 / float(cfg["tau_syn_ms"]))
    q_mbon = math.exp(-dt / float(cfg["tau_mbon_s"]))
    q_rate = math.exp(-dt / float(cfg["gda_damped_tau_rate_s"]))
    alpha_p = 1.0 - math.exp(-dt / float(cfg["gda_tau_p_s"]))

    gamma_uM = float(MOLECULAR_PARAMS["gamma_uM_per_spike"])
    ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"])
    n1 = float(MOLECULAR_PARAMS["n_d1"])
    ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
    gq_basal = float(MOLECULAR_PARAMS["gq_basal"])
    c0_da = 11.7 * gamma_uM / da_lam
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)

    # Allocate runtime brain arrays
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

    c_pam = np.full(4, c0_da, dtype=np.float64)
    c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64)
    d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64)
    gq_ppl1 = np.full(4, g2_0, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)

    r_dn_hz = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)
    p_dn = np.full(4, 0.02, dtype=np.float64)

    vd_mbl = np.full(7, e_l, dtype=np.float64)
    vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64)
    ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64)
    ge_mbl = np.zeros(7, dtype=np.float64)
    gi_mbl = np.zeros(7, dtype=np.float64)
    sp_mbl = np.zeros(7, dtype=np.int64)

    vd_mbr = np.full(4, e_l, dtype=np.float64)
    vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64)
    ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64)
    ge_mbr = np.zeros(4, dtype=np.float64)
    gi_mbr = np.zeros(4, dtype=np.float64)
    sp_mbr = np.zeros(4, dtype=np.int64)

    vd_mbab = np.full(6, e_l, dtype=np.float64)
    vs_mbab = np.full(6, e_l, dtype=np.float64)
    ahp_mbab = np.zeros(6, dtype=np.float64)
    ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float64)
    ge_mbab = np.zeros(6, dtype=np.float64)
    gi_mbab = np.zeros(6, dtype=np.float64)
    sp_mbab = np.zeros(6, dtype=np.int64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float64)
    vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64)
    ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64)
    s_fbn_prev = np.zeros(8, dtype=np.float64)
    s_fbn8_avg = np.zeros(8, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)

    s17 = np.zeros(17, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64)
    gsn = np.zeros(4, dtype=np.float64)
    gd1p = np.zeros(4, dtype=np.float64)
    gd1n = np.zeros(4, dtype=np.float64)
    d2_boost = np.zeros(4, dtype=np.float64)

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
    switch_val = np.zeros(4, dtype=np.float64)
    vnc_spikes = np.zeros((4, 5), dtype=np.int64)

    sf_arr = np.zeros(N_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0
    sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l
    sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_SCALARS_I, dtype=np.int64)

    # Packed parameter tuple slices for brain forward / plasticity
    dn4_scales = np.asarray(cfg["dn4_scales"], dtype=np.float64)
    w_slow_l = np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64)
    w_slow_r = np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64)
    w_slow_ab = np.asarray(AB_W_SLOW_MIX, dtype=np.float64)
    tau_cons_l = np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64)
    tau_cons_r = np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64)
    tau_cons_ab = np.asarray(AB_TAU_CONS_S, dtype=np.float64)

    # Unpack connectome arrays locally for tight Numba loops
    dend_l = bconn["dend_l"]; bin_l = bconn["bin_l"]
    dend_r = bconn["dend_r"]; bin_r = bconn["bin_r"]
    dend_ab = uconn["dend_ab"]; bin_ab = uconn["bin_ab"]
    w_shared_kc_to_kcabp = uconn["w_shared_kc_to_kcabp"]
    kcgd_indptr = uconn["kcgd_indptr"]; kcgd_indices = uconn["kcgd_indices"]; kcgd_w = uconn["kcgd_w"]
    kcabp_indptr = uconn["kcabp_indptr"]; kcabp_indices = uconn["kcabp_indices"]; kcabp_w = uconn["kcabp_w"]
    kcgd_to_dpm_w = uconn["kcgd_to_dpm_w"]; dpm_to_kcgd_w = uconn["dpm_to_kcgd_w"]
    kcabp_to_dpm_w = uconn["kcabp_to_dpm_w"]; dpm_to_kcabp_w = uconn["dpm_to_kcabp_w"]
    m17_to_m17_signed = uconn["m17_to_m17_signed"]
    m17_to_fbn8_signed = uconn["m17_to_fbn8_signed"]
    fbn8_to_fbn8_signed = uconn["fbn8_to_fbn8_signed"]
    fbn8_to_dan_signed = uconn["fbn8_to_dan_signed"]
    kcgd_to_dan_w = uconn["kcgd_to_dan_w"]; kcabp_to_dan_w = uconn["kcabp_to_dan_w"]
    lal_w_dn_in = uconn["lal_w_dn_in"]; lal_w_in_dn = uconn["lal_w_in_dn"]
    lal_w_in_in = uconn["lal_w_in_in"]; lal_w_mb_in = uconn["lal_w_mb_in"]
    lal_w_rl_in = uconn["lal_w_rl_in"]; lal_w_dn_dn = uconn["lal_w_dn_dn"]

    g_vpn_drive_ns = float(cfg["g_vpn_drive_ns"])
    g_vpn_ad = float(cfg["g_vpn_ad"])
    kc_syn_scale = float(cfg["kc_syn_scale"])
    g_kcabp_drive_ns = float(cfg["g_kcabp_drive_ns"])
    g_kc_kc_ns = float(cfg["g_kc_kc_ns"]) * kc_kc_scale
    g_kcabp_rec_ns = float(cfg["g_kcabp_rec_ns"]) * kcabp_scale
    g_dpm_to_kc_ns = float(cfg["g_dpm_to_kc_ns"]) * dpm_scale
    g_dpm_to_kcabp_ns = float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale
    g_dpm_to_apl = float(cfg["g_dpm_to_apl"]) * dpm_scale
    g_dpm_to_mbon11_ns = float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale
    g_aud_drive_ns = float(cfg["g_aud_drive_ns"])
    g_aud_ad = float(cfg["g_aud_ad"])
    aud_syn_scale = float(cfg["aud_syn_scale"])
    g_aud_mbon_exc_ns = float(cfg["g_aud_mbon_exc_ns"])
    g_aud_mbon_inh_ns = float(cfg["g_aud_mbon_inh_ns"])
    dn4_own_mix = float(cfg["dn4_own_mix"])
    g_vpn_dn_drive_ns = float(cfg["g_vpn_dn_drive_ns"])
    g_vis_dn_ns = float(cfg["g_vis_dn_ns"])
    g_mbon_base_ns = float(cfg["g_mbon_base_ns"])
    g_ab_base_ns = float(cfg["g_ab_base_ns"])
    g_kc_mbon_exc_ns = float(cfg["g_kc_mbon_exc_ns"])
    g_kc_mbon_inh_ns = float(cfg["g_kc_mbon_inh_ns"])
    g_kcabp_ab_exc_ns = float(cfg["g_kcabp_ab_exc_ns"])
    g_kcabp_ab_inh_ns = float(cfg["g_kcabp_ab_inh_ns"])
    g_kcabp_mbon11_ns = float(cfg["g_kcabp_mbon11_ns"])
    g_m2m_ns = float(cfg["g_m2m_ns"])
    g_ab_m2m_ns = float(cfg["g_ab_m2m_ns"])
    g_fbn_base_ns = float(cfg["g_fbn_base_ns"])
    g_m17_fbn_ns = float(cfg["g_m17_fbn_ns"])
    g_fbn_fbn_ns = float(cfg["g_fbn_fbn_ns"])
    g_m20_base_ns = float(cfg["g_m20_base_ns"])
    g_05L_m20_ns = float(cfg["g_mbon05L_to_m20_ns"])
    g_05R_m20_ns = float(cfg["g_mbon05R_to_m20_ns"])
    g_09L_m20_ns = float(cfg["g_mbon09L_to_m20_ns"])
    g_lal_base_ns = float(cfg["g_lal_base_ns"])
    g_32L_lal_ns = float(cfg["g_mbon32L_to_lal_ns"])
    g_32R_lal_ns = float(cfg["g_mbon32R_to_lal_ns"])
    g_27L_lal_ns = float(cfg["g_mbon27L_to_lal_ns"])
    g_dn0_base_ns = float(cfg["g_dn0_base_ns"])
    g_m20_dn0_ns = float(cfg["g_m20_to_dn0_ns"])
    g_dn1_base_ns = float(cfg["g_dn1_base_ns"])
    g_35L_dn1_ns = float(cfg["g_mbon35L_to_dn1_ns"])
    g_09R_dn1_ns = float(cfg["g_mbon09R_to_dn1_ns"])
    g_dn2_base_ns = float(cfg["g_dn2_base_ns"])
    g_27L_dn2_ns = float(cfg["g_mbon27L_to_dn2_ns"])
    g_27R_dn2_ns = float(cfg["g_mbon27R_to_dn2_ns"])
    g_32L_dn2_ns = float(cfg["g_mbon32L_to_dn2_ns"])
    g_dn3_base_ns = float(cfg["g_dn3_base_ns"])
    g_lal_dn3_ns = float(cfg["g_lal_to_dn3_ns"])
    g_32L_dn3_ns = float(cfg["g_mbon32L_to_dn3_ns"])
    g_bg_exc_ns = float(cfg["g_bg_exc_ns"])
    g_bg_inh_ns = float(cfg["g_bg_inh_ns"])
    enable_lal = bool(cfg["enable_lal"])
    gda_cd_frames = int(cfg["gda_cd_frames"])
    gda_k_vis_target = float(cfg["gda_k_vis_target"])
    gda_eta_h_syn = float(cfg["gda_damped_eta_h_syn"])
    gda_h_min = float(cfg["gda_h_syn_min"])
    gda_h_max = float(cfg["gda_h_syn_max"])
    cost = float(cfg["cost"])
    omission_drive = float(cfg["gda_omission_drive"]) if is_global else float(cfg["omission_drive"])
    miss_drive = float(cfg["gda_miss_drive"]) if is_global else float(cfg["miss_drive"])
    c_wait = float(cfg["c_wait"])
    k_inh = float(cfg["k_inh"])
    g_mbon11_to_ppl101 = float(cfg["g_mbon11_to_ppl101"])
    g_kc_to_dan = float(cfg["g_kc_to_dan"])
    g_fbn_to_dan = float(cfg["g_fbn_to_dan"])
    fbn_dan_scale = float(cfg["fbn_dan_scale"])
    da_burst_uM = float(cfg["gda_da_burst_uM"]) if is_global else float(cfg["da_burst_uM"])
    da_ves_u = float(cfg["gda_da_ves_u"]) if is_global else float(cfg["da_ves_u"])
    d1_des_frac = float(cfg["d1_des_frac"])
    dop1r2_homeo_gain = float(cfg["dop1r2_homeo_gain"])
    k_rut = float(cfg["k_rut"])
    k_basal_ac = float(cfg["k_basal_ac"])
    theta_pka = float(cfg["theta_pka"])
    k_5ht = float(cfg["k_5ht"])
    dpm_cons_leak = float(cfg["dpm_cons_leak"])
    ltm_anchor_rate = float(cfg["gda_ltm_anchor_rate"]) if is_global else float(cfg["ltm_anchor_rate"])
    ltm_anchor_rate_ab = float(cfg["ltm_anchor_rate_ab"])
    homeo_rate = float(cfg["gda_homeo_rate"]) if is_global else float(cfg["homeo_rate"])
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])

    # Setup 3D MuJoCo if embodied=True
    if embodied:
        p_mj = dict(EMBODIED_CFG)
        if mujoco_cfg is not None:
            p_mj.update(mujoco_cfg)
        mj_model = get_fly_model(mode=mode, cfg=mujoco_cfg)
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mj_data)
        ctrl = mj_data.ctrl
        sdata = mj_data.sensordata
        ft_p_adr = np.array(
            [mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_pos_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        ft_v_adr = np.array(
            [mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_vel_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        key_adr = np.array(
            [mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_key_pos_{k}")] for k in KEY_NAMES],
            dtype=np.int64,
        )
        load_adr = np.array(
            [mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        is_compliant = mode == "compliant"
        if is_compliant:
            tp_adr = int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pitch")])
            tr_adr = int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_roll")])
        else:
            tp_adr = -1
            tr_adr = -1

        feco_pos = np.zeros(4, dtype=np.float64)
        feco_vel = np.zeros(4, dtype=np.float64)
        a_feco = 1.0 - math.exp(-1.0 / float(COBA_VNC_PARAMS["tau_feco_ms"]))
        g_coxa = float(p_mj["gain_coxa_nm"])
        g_ft = float(p_mj["gain_ft_nm"])
        f_sat = float(p_mj["sarcomere_f_sat"])
        pos_scale = float(p_mj["feco_pos_scale"])
        vel_scale = float(p_mj["feco_vel_scale"])
        inv_travel = 1.0 / float(p_mj["key_travel_m"])
        x_on = float(p_mj["key_actuation_norm"])
        x_off = float(p_mj["key_release_norm"])
        warmup_ms = int(p_mj["warmup_ms"])

        zero_dn = np.zeros(4, dtype=np.float64)
        warm_spikes = np.zeros((4, 5), dtype=np.int64)
        warm_sf = np.zeros(N_SCALARS_F, dtype=np.float64)
        warm_sf[SF_V_MIN_ALL] = 0.0
        warm_sf[SF_V_MAX_ALL] = -100.0
        for w in range(warmup_ms):
            _coba_vnc_4leg_ctrl_step(
                vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
                feco_pos, feco_vel, w, zero_dn, vnc_coeffs, ctrl, warm_spikes,
                warm_sf, g_coxa, g_ft, f_sat, not ablate_feco,
            )
            mujoco.mj_step(mj_model, mj_data)
            _update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)

        si_arr[SI_STEP_MS] = warmup_ms
        base_pitch_deg = math.degrees(float(sdata[tp_adr])) if is_compliant else 0.0
        base_roll_deg = math.degrees(float(sdata[tr_adr])) if is_compliant else 0.0
        k0, k1, k2, k3 = int(key_adr[0]), int(key_adr[1]), int(key_adr[2]), int(key_adr[3])
        l0, l1, l2, l3 = int(load_adr[0]), int(load_adr[1]), int(load_adr[2]), int(load_adr[3])
    else:
        x_on = float(COBA_VNC_PARAMS["x_on"])
        x_off = float(COBA_VNC_PARAMS["x_off"])
        is_compliant = False
        base_pitch_deg = 0.0
        base_roll_deg = 0.0

    # Physical MuJoCo telemetry accumulators
    peak_key_norm = np.full(4, -1e9 if embodied else 0.0, dtype=np.float64)
    peak_contact_n = np.zeros(4, dtype=np.float64)
    sum_contact_n = np.zeros(4, dtype=np.float64)
    contact_steps = np.zeros(4, dtype=np.int64)
    first_contact_ms = [-1, -1, -1, -1]
    first_actuation_1ms = [-1, -1, -1, -1]
    max_abs_pitch_deg = 0.0
    max_abs_roll_deg = 0.0

    key_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    cf_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    feco_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    tilt_5ms = np.empty((n, 2), dtype=np.float32) if (embodied and record_traces) else None

    for f in range(n):
        if step_mode == "5ms":
            _brain_frame_forward_5ms(
                f,
                kl_in, kr_in, d4_in, aud_band,
                dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
                w_shared_kc_to_kcabp,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                bg_exc, bg_inh,
                aud_gains,
                is_global, eff_rate,
                vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
                mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs, lal_coeffs, in_coba_coeffs,
                g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
                g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
                g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
                g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
                dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns, g_vis_dn_ns,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
                q_rate, q_syn, q_mbon, g_mbon_base_ns, g_ab_base_ns,
                g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
                g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
                g_m2m_ns, g_ab_m2m_ns,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
                g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
                g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
                g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
                g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
                g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
                g_bg_exc_ns, g_bg_inh_ns, enable_lal, gda_cd_frames,
                w_slow_l, w_slow_r, w_slow_ab,
                wpf_l, wnf_l, wps_l, wns_l,
                wpf_r, wnf_r, wps_r, wns_r,
                wpf_a, wnf_a, wps_a, wns_a,
                awpf_l, awnf_l, awps_l, awns_l,
                awpf_r, awnf_r, awps_r, awns_r,
                awpf_a, awnf_a, awps_a, awns_a,
                h_l, h_r, h_ab,
                ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g, buf_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a, buf_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
                dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
                rcam_g, rcam_a,
                et_l, ew_l, et_r, ew_r, et_a, ew_a,
                aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
                vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
                vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
                vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, s_fbn8_avg, fbn_sp_tot,
                s17,
                vd_dn, vs_dn, ahp_dn, ref_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
                vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                dn_fired_f, sf_arr, si_arr,
                dn_spikes_5x4,
            )
            if not embodied:
                _coba_vnc_5ms_1d_step(
                    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
                    dn_spikes_5x4, vnc_coeffs, vnc_spikes, sf_arr, si_arr,
                )
                for k in range(4):
                    switch_val[k] = vnc_st[k, CV_X_JOINT]
            else:
                step_base = f * 5
                for s_i in range(5):
                    t_ms = step_base + s_i + 1
                    _coba_vnc_4leg_ctrl_step(
                        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
                        feco_pos, feco_vel, warmup_ms + step_base + s_i,
                        dn_spikes_5x4[s_i], vnc_coeffs, ctrl, vnc_spikes,
                        sf_arr, g_coxa, g_ft, f_sat, not ablate_feco,
                    )
                    mujoco.mj_step(mj_model, mj_data)
                    _update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)

                    kns = (sdata[k0] * inv_travel, sdata[k1] * inv_travel, sdata[k2] * inv_travel, sdata[k3] * inv_travel)
                    cfs = (sdata[l0], sdata[l1], sdata[l2], sdata[l3])
                    for k in range(4):
                        kn = kns[k]
                        cf = cfs[k]
                        if kn > peak_key_norm[k]:
                            peak_key_norm[k] = kn
                        if kn >= x_on and first_actuation_1ms[k] < 0:
                            first_actuation_1ms[k] = t_ms
                        if cf > 1e-4:
                            if first_contact_ms[k] < 0:
                                first_contact_ms[k] = t_ms
                            if cf > peak_contact_n[k]:
                                peak_contact_n[k] = cf
                            sum_contact_n[k] += cf
                            contact_steps[k] += 1
                    if is_compliant:
                        dp = math.degrees(sdata[tp_adr]) - base_pitch_deg
                        dr = math.degrees(sdata[tr_adr]) - base_roll_deg
                        if abs(dp) > max_abs_pitch_deg:
                            max_abs_pitch_deg = abs(dp)
                        if abs(dr) > max_abs_roll_deg:
                            max_abs_roll_deg = abs(dr)
                    else:
                        dp = 0.0
                        dr = 0.0
                for k in range(4):
                    switch_val[k] = kns[k]
                if record_traces:
                    key_5ms[f] = kns
                    cf_5ms[f] = cfs
                    feco_5ms[f] = feco_pos
                    tilt_5ms[f, 0] = dp
                    tilt_5ms[f, 1] = dr
        else:
            # Explicit 1 ms interleaved stepping reference mode
            _brain_frame_prepare_5ms(
                f,
                kl_in, kr_in, d4_in, aud_band,
                dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
                w_shared_kc_to_kcabp,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                aud_gains,
                is_global, eff_rate,
                vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
                g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
                g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
                g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
                g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
                dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
                q_rate, g_mbon_base_ns, g_ab_base_ns,
                g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
                g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
                w_slow_l, w_slow_r, w_slow_ab,
                wpf_l, wnf_l, wps_l, wns_l,
                wpf_r, wnf_r, wps_r, wns_r,
                wpf_a, wnf_a, wps_a, wns_a,
                awpf_l, awnf_l, awps_l, awns_l,
                awpf_r, awnf_r, awps_r, awns_r,
                awpf_a, awnf_a, awps_a, awns_a,
                h_l, h_r, h_ab,
                ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g, buf_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a, buf_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
                dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
                rcam_g, rcam_a,
                et_l, ew_l, et_r, ew_r, et_a, ew_a,
                aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
                ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
                dn_fired_f, sf_arr, si_arr,
            )
            step_base = f * 5
            for s_i in range(5):
                _brain_substep_1ms(
                    f,
                    bg_exc, bg_inh,
                    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                    vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs, lal_coeffs, in_coba_coeffs,
                    q_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
                    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
                    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
                    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
                    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
                    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
                    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
                    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
                    v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
                    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
                    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
                    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
                    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot,
                    s17,
                    vd_dn, vs_dn, ahp_dn, ref_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
                    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                    dn_fired_f, sf_arr, si_arr,
                    dn_spikes_5x4[s_i],
                )
                if not embodied:
                    _coba_vnc_4leg_ctrl_step(
                        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
                        np.zeros(4), np.zeros(4), step_base + s_i,
                        dn_spikes_5x4[s_i], vnc_coeffs, np.zeros(8), vnc_spikes,
                        sf_arr, 1.0, 1.0, 1.0, False,
                    )
                    for k in range(4):
                        switch_val[k] = vnc_st[k, CV_X_JOINT]
                else:
                    t_ms = step_base + s_i + 1
                    _coba_vnc_4leg_ctrl_step(
                        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
                        feco_pos, feco_vel, warmup_ms + step_base + s_i,
                        dn_spikes_5x4[s_i], vnc_coeffs, ctrl, vnc_spikes,
                        sf_arr, g_coxa, g_ft, f_sat, not ablate_feco,
                    )
                    mujoco.mj_step(mj_model, mj_data)
                    _update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)
                    kns = (sdata[k0] * inv_travel, sdata[k1] * inv_travel, sdata[k2] * inv_travel, sdata[k3] * inv_travel)
                    cfs = (sdata[l0], sdata[l1], sdata[l2], sdata[l3])
                    for k in range(4):
                        kn = kns[k]
                        cf = cfs[k]
                        if kn > peak_key_norm[k]:
                            peak_key_norm[k] = kn
                        if kn >= x_on and first_actuation_1ms[k] < 0:
                            first_actuation_1ms[k] = t_ms
                        if cf > 1e-4:
                            if first_contact_ms[k] < 0:
                                first_contact_ms[k] = t_ms
                            if cf > peak_contact_n[k]:
                                peak_contact_n[k] = cf
                            sum_contact_n[k] += cf
                            contact_steps[k] += 1
                    if is_compliant:
                        dp = math.degrees(sdata[tp_adr]) - base_pitch_deg
                        dr = math.degrees(sdata[tr_adr]) - base_roll_deg
                        if abs(dp) > max_abs_pitch_deg:
                            max_abs_pitch_deg = abs(dp)
                        if abs(dr) > max_abs_roll_deg:
                            max_abs_roll_deg = abs(dr)
                    else:
                        dp = 0.0
                        dr = 0.0
            _brain_frame_post_substeps(
                q_mbon, s_mbl, s_fbn8, s_fbn8_avg, dn_fired_f, is_global, gda_cd_frames, sf_arr, si_arr,
            )
            if embodied:
                for k in range(4):
                    switch_val[k] = kns[k]
                if record_traces:
                    key_5ms[f] = kns
                    cf_5ms[f] = cfs
                    feco_5ms[f] = feco_pos
                    tilt_5ms[f, 0] = dp
                    tilt_5ms[f, 1] = dr

        _brain_frame_plasticity_5ms(
            f, n,
            switch_val,
            x_on, x_off, min_rel,
            bin_l, bin_r, bin_ab,
            fbn8_to_dan_signed, kcgd_to_dan_w, kcabp_to_dan_w,
            tonic_pam, tonic_ppl1,
            t_flat, starts,
            is_global, eff_rate,
            n_aud, audio_scale, kcabp_scale,
            gda_k_vis_target, gda_eta_h_syn, gda_h_min, gda_h_max,
            q_rate, alpha_p,
            cost, omission_drive, miss_drive,
            c_wait, k_inh, q_wait,
            g_mbon11_to_ppl101, g_kc_to_dan, g_fbn_to_dan, fbn_dan_scale,
            q_da, gamma_uM, da_burst_uM, da_ves_u, q_ves,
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
            s_g, s_a, dpm_5ht,
            rcam_g, rcam_a,
            et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
            et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
            et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
            aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
            aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
            aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
            c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1, ves_pam, ves_ppl1,
            r_dn_hz, r_vis_dn_ema, p_dn,
            gsp, gsn, gd1p, gd1n, d2_boost,
            s_fbn8_avg,
            pressed, last_up, downs, ups, n_down, n_up,
            j_ptr, emitted_k, new_down_k, dn_fired_f,
            sf_arr, si_arr,
        )

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    downs_list = [downs[k, : n_down[k]].copy() for k in range(4)]
    ups_list = [ups[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs_list[k], ups_list[k], min_rel)

    dur = n * 0.005
    holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]
    mean_contact_active_n = [
        float(sum_contact_n[k] / contact_steps[k]) if contact_steps[k] > 0 else 0.0
        for k in range(4)
    ]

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
        embodied=bool(embodied),
        mode=mode if embodied else "1d_vnc",
        step_mode=step_mode,
        downs=downs_list,
        ups=ups_list,
        state=state_out,
        kcgd_hz=float(si_arr[SI_KC_SP_G] / (dur * 295.0)) if dur > 0 else 0.0,
        kcabp_hz=float(si_arr[SI_KC_SP_A] / (dur * 128.0)) if dur > 0 else 0.0,
        aud_hz=float(si_arr[SI_AUD_SP_TOT] / (dur * n_aud)) if dur > 0 else 0.0,
        dn_hz=[float(x) for x in (dn_sp_tot / dur)] if dur > 0 else [0.0] * 4,
        lal_in_hz_mean=float(np.mean(in_sp_tot / dur)) if dur > 0 else 0.0,
        fbn_hz=[float(x) for x in (fbn_sp_tot / dur)] if dur > 0 else [0.0] * 8,
        dpm_5ht_mean_lr=[float(sf_arr[SF_DPM_5HT_ACC_L] / max(n, 1)), float(sf_arr[SF_DPM_5HT_ACC_R] / max(n, 1))],
        mean_hold_ms=holds,
        v_min_mv=float(sf_arr[SF_V_MIN_ALL]),
        v_max_mv=float(sf_arr[SF_V_MAX_ALL]),
        wall_s=round(time.perf_counter() - t_wall0, 3),
        peak_key_norm=[float(x) for x in peak_key_norm],
        peak_contact_n=[float(x) for x in peak_contact_n],
        mean_contact_active_n=mean_contact_active_n,
        peak_contact_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in peak_contact_n],
        mean_contact_active_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in mean_contact_active_n],
        contact_ms=[int(x) for x in contact_steps],
        first_contact_ms=first_contact_ms,
        first_actuation_1ms=first_actuation_1ms,
        max_abs_pitch_deg=float(max_abs_pitch_deg),
        max_abs_roll_deg=float(max_abs_roll_deg),
        base_pitch_deg=float(base_pitch_deg),
        base_roll_deg=float(base_roll_deg),
        vnc_spikes=dict(
            in_exc=[int(vnc_spikes[k, 0]) for k in range(4)],
            in_inh=[int(vnc_spikes[k, 1]) for k in range(4)],
            mn_slow=[int(vnc_spikes[k, 2]) for k in range(4)],
            mn_fast=[int(vnc_spikes[k, 3]) for k in range(4)],
            mn_ext=[int(vnc_spikes[k, 4]) for k in range(4)],
        ),
    )
    if embodied and record_traces:
        out["key_5ms"] = key_5ms
        out["cf_5ms"] = cf_5ms
        out["feco_5ms"] = feco_5ms
        out["tilt_5ms"] = tilt_5ms
    return out


# ---------------------------------------------------------------------------
# 3. Open-Loop & Closed-Loop Verification Gates
# ---------------------------------------------------------------------------

def simulate_coba_vnc_mujoco(
    dn_spikes_1ms: np.ndarray,
    *,
    mode: str = "tethered",
    cfg: dict | None = None,
    ablate_feco: bool = False,
    record_1ms: bool = False,
):
    """Run open-loop COBA VNC (`level5_unified_bio.COBA_VNC_PARAMS`) <-> 3D MuJoCo legs."""
    p = dict(EMBODIED_CFG)
    if cfg is not None:
        p.update(cfg)
    dn = np.ascontiguousarray(dn_spikes_1ms, dtype=np.float64)
    n_ms = int(dn.shape[0])
    model = get_fly_model(mode=mode, cfg=cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=ablate_feco)
    st, neck, nmj_s, nmj_f, nmj_e = init_coba_vnc_state(4)
    feco_pos = np.zeros(4, dtype=np.float64)
    feco_vel = np.zeros(4, dtype=np.float64)
    a_feco = 1.0 - math.exp(-1.0 / float(COBA_VNC_PARAMS["tau_feco_ms"]))

    ft_p_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_pos_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    ft_v_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_vel_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    key_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_key_pos_{k}")] for k in KEY_NAMES],
        dtype=np.int64,
    )
    load_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    is_comp = mode == "compliant"
    tp_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pitch")]) if is_comp else -1
    tr_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_roll")]) if is_comp else -1

    g_coxa = float(p["gain_coxa_nm"])
    g_ft = float(p["gain_ft_nm"])
    f_sat = float(p["sarcomere_f_sat"])
    pos_scale = float(p["feco_pos_scale"])
    vel_scale = float(p["feco_vel_scale"])
    inv_travel = 1.0 / float(p["key_travel_m"])
    key_on = float(p["key_actuation_norm"])
    key_off = float(p["key_release_norm"])
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])
    warmup_ms = int(p["warmup_ms"])

    sf_arr = np.zeros(N_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0
    sf_arr[SF_V_MAX_ALL] = -100.0
    warm_counts = np.zeros((4, 5), dtype=np.int64)
    zero_dn = np.zeros(4, dtype=np.float64)
    for w in range(warmup_ms):
        _coba_vnc_4leg_ctrl_step(
            st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel, w, zero_dn, coeffs,
            data.ctrl, warm_counts, sf_arr, g_coxa, g_ft, f_sat, not ablate_feco,
        )
        mujoco.mj_step(model, data)
        _update_feco_4leg(data.sensordata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)

    base_p = math.degrees(float(data.sensordata[tp_adr])) if is_comp else 0.0
    base_r = math.degrees(float(data.sensordata[tr_adr])) if is_comp else 0.0
    spike_counts = np.zeros((4, 5), dtype=np.int64)
    pressed = [False, False, False, False]
    last_up = [-1000, -1000, -1000, -1000]
    downs_list: list[list[int]] = [[], [], [], []]
    ups_list: list[list[int]] = [[], [], [], []]
    peak_kn = np.zeros(4, dtype=np.float64)
    peak_cf = np.zeros(4, dtype=np.float64)
    first_act = [-1, -1, -1, -1]
    first_cf = [-1, -1, -1, -1]
    max_p = 0.0
    max_r = 0.0
    key_1ms = np.empty((n_ms, 4), dtype=np.float32) if record_1ms else None

    sdata = data.sensordata
    ctrl = data.ctrl
    for step in range(n_ms):
        t_ms = step + 1
        _coba_vnc_4leg_ctrl_step(
            st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel, warmup_ms + step,
            dn[step], coeffs, ctrl, spike_counts, sf_arr, g_coxa, g_ft, f_sat, not ablate_feco,
        )
        mujoco.mj_step(model, data)
        _update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)
        for k in range(4):
            kn = sdata[int(key_adr[k])] * inv_travel
            cf = sdata[int(load_adr[k])]
            if record_1ms:
                key_1ms[step, k] = kn
            if kn > peak_kn[k]:
                peak_kn[k] = kn
            if cf > peak_cf[k]:
                peak_cf[k] = cf
            if kn >= key_on and first_act[k] < 0:
                first_act[k] = t_ms
            if cf > 1e-4 and first_cf[k] < 0:
                first_cf[k] = t_ms
            if t_ms % 5 == 0:
                if (not pressed[k]) and kn >= key_on and (t_ms - last_up[k] >= min_rel) and (t_ms + 30 <= n_ms):
                    pressed[k] = True
                    downs_list[k].append(t_ms)
                elif pressed[k] and kn <= key_off:
                    pressed[k] = False
                    ups_list[k].append(t_ms)
                    last_up[k] = t_ms
        if is_comp:
            max_p = max(max_p, abs(math.degrees(sdata[tp_adr]) - base_p))
            max_r = max(max_r, abs(math.degrees(sdata[tr_adr]) - base_r))

    end_5ms = (n_ms // 5) * 5
    for k in range(4):
        if pressed[k]:
            ups_list[k].append(end_5ms)

    downs = [np.asarray(d, dtype=np.int64) for d in downs_list]
    ups = [np.asarray(u, dtype=np.int64) for u in ups_list]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], min_rel)

    out = dict(
        downs=downs,
        ups=ups,
        peak_key_norm=[float(x) for x in peak_kn],
        peak_contact_n=[float(x) for x in peak_cf],
        first_actuation_1ms=first_act,
        first_contact_ms=first_cf,
        max_abs_pitch_deg=float(max_p),
        max_abs_roll_deg=float(max_r),
        mn_ext_hz=[float(spike_counts[k, 4]) / (n_ms / 1000.0) for k in range(4)],
        v_bounds_mv=[float(sf_arr[SF_V_MIN_ALL]), float(sf_arr[SF_V_MAX_ALL])],
    )
    if record_1ms:
        out["key_1ms"] = key_1ms
    return out


def verify_gate1_1d_bit_exactness(uconn) -> dict:
    """Verify modularized engine in 1D mode matches `level5_unified_bio` bit-for-bit."""
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    kl_s = np.array(kl[:n_sub], dtype=np.float64)
    kr_s = np.array(kr[:n_sub], dtype=np.float64)
    d4_s = np.array(d4[:n_sub], dtype=np.float64)
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    checks = {}
    for regime in ("compartment_da", "global_da"):
        ref = run_unified_level5_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=777, regime=regime, training=True, unified_conn=uconn,
        )
        mod = run_level5_embodied_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=777, regime=regime, training=True,
            unified_conn=uconn, embodied=False, step_mode="5ms",
        )
        downs_eq = all(np.array_equal(ref["downs"][k], mod["downs"][k]) for k in range(4))
        ups_eq = all(np.array_equal(ref["ups"][k], mod["ups"][k]) for k in range(4))
        state_eq = all(np.array_equal(a, b) for a, b in zip(ref["state"], mod["state"]))
        rates_eq = (
            ref["kcgd_hz"] == mod["kcgd_hz"]
            and ref["kcabp_hz"] == mod["kcabp_hz"]
            and ref["dn_hz"] == mod["dn_hz"]
            and ref["v_min_mv"] == mod["v_min_mv"]
            and ref["v_max_mv"] == mod["v_max_mv"]
        )
        checks[regime] = bool(downs_eq and ups_eq and state_eq and rates_eq)
    passed = all(checks.values())
    return dict(passed=passed, checks=checks)


def verify_gate2_chunk5ms_vs_1ms_equivalence(uconn) -> dict:
    """Verify 5 ms causal chunking vs 1 ms interleaved stepping is bit-exact in live 3D MuJoCo."""
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400  # 2.0 s closed-loop episode
    kl_s = np.array(kl[:n_sub], dtype=np.float64)
    kr_s = np.array(kr[:n_sub], dtype=np.float64)
    d4_s = np.array(d4[:n_sub], dtype=np.float64)
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    # Warmup JIT before timing
    _ = run_level5_embodied_episode(
        kl_s[:20], kr_s[:20], d4_s[:20], [t[t <= 100] for t in t_sub],
        seed=7201, rng_seed=1, training=True, unified_conn=uconn, embodied=True, mode="tethered", step_mode="5ms",
    )
    _ = run_level5_embodied_episode(
        kl_s[:20], kr_s[:20], d4_s[:20], [t[t <= 100] for t in t_sub],
        seed=7201, rng_seed=1, training=True, unified_conn=uconn, embodied=True, mode="tethered", step_mode="1ms",
    )

    modes_out = {}
    for mname in ("tethered", "compliant"):
        r5 = run_level5_embodied_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=888, training=True,
            unified_conn=uconn, embodied=True, mode=mname, step_mode="5ms",
        )
        r1 = run_level5_embodied_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=888, training=True,
            unified_conn=uconn, embodied=True, mode=mname, step_mode="1ms",
        )
        downs_eq = all(np.array_equal(r5["downs"][k], r1["downs"][k]) for k in range(4))
        ups_eq = all(np.array_equal(r5["ups"][k], r1["ups"][k]) for k in range(4))
        state_eq = all(np.array_equal(a, b) for a, b in zip(r5["state"], r1["state"]))
        phys_eq = (
            r5["peak_contact_n"] == r1["peak_contact_n"]
            and r5["peak_key_norm"] == r1["peak_key_norm"]
            and r5["max_abs_pitch_deg"] == r1["max_abs_pitch_deg"]
            and r5["max_abs_roll_deg"] == r1["max_abs_roll_deg"]
        )
        modes_out[mname] = dict(
            bit_exact=bool(downs_eq and ups_eq and state_eq and phys_eq),
            wall_5ms_s=r5["wall_s"],
            wall_1ms_s=r1["wall_s"],
            speedup=round(r1["wall_s"] / max(r5["wall_s"], 1e-6), 2),
        )
    passed = all(v["bit_exact"] for v in modes_out.values())
    return dict(passed=passed, modes=modes_out)


def verify_gate3_real_3d_keycap_actuation() -> dict:
    """Verify open-loop COBA VNC <-> 3D MuJoCo keycap actuation, FeCO release, and compliant tilt."""
    dn1 = np.zeros((1000, 4), dtype=np.float64)
    dn1[499, 0] = 1.0  # spike at t=500 ms on L1 / key_J
    r1 = simulate_coba_vnc_mujoco(dn1, mode="tethered", record_1ms=True)
    r1_nf = simulate_coba_vnc_mujoco(dn1, mode="tethered", ablate_feco=True)

    lat_1ms = int(r1["first_actuation_1ms"][0] - 500)
    lat_poll = int(r1["downs"][0][0] - 500) if len(r1["downs"][0]) else -1
    cf_lat = int(r1["first_contact_ms"][0] - 500)
    hold_ms = int(r1["ups"][0][0] - r1["downs"][0][0]) if len(r1["downs"][0]) else -1
    hold_nf = int(r1_nf["ups"][0][0] - r1_nf["downs"][0][0]) if len(r1_nf["downs"][0]) else -1
    post_rel_max = float(r1["key_1ms"][int(r1["ups"][0][0]):, 0].max()) if len(r1["ups"][0]) else 1.0

    dn_burst = np.zeros((1500, 4), dtype=np.float64)
    dn_burst[300:800:20, 0] = 1.0
    rb = simulate_coba_vnc_mujoco(dn_burst, mode="tethered")
    burst_hold = int(rb["ups"][0][0] - rb["downs"][0][0]) if len(rb["downs"][0]) else -1

    dn_quad = np.zeros((1000, 4), dtype=np.float64)
    dn_quad[499, :] = 1.0
    rq_teth = simulate_coba_vnc_mujoco(dn_quad, mode="tethered")
    rq_comp = simulate_coba_vnc_mujoco(dn_quad, mode="compliant")

    passed = bool(
        len(r1["downs"][0]) == 1
        and sum(len(r1["downs"][k]) for k in (1, 2, 3)) == 0
        and 20 <= lat_1ms <= 35
        and 20 <= lat_poll <= 35
        and 15 <= cf_lat < lat_1ms
        and 25 <= hold_ms <= 65
        and hold_ms < hold_nf
        and post_rel_max < 0.45
        and r1["peak_contact_n"][0] > 10.0
        and len(rb["downs"][0]) == 1
        and burst_hold >= 480
        and all(len(rq_teth["downs"][k]) == 1 for k in range(4))
        and all(len(rq_comp["downs"][k]) == 1 for k in range(4))
        and rq_teth["max_abs_pitch_deg"] == 0.0
        and rq_comp["max_abs_pitch_deg"] > 1.5
    )
    return dict(
        passed=passed,
        actuation_latency_1ms=lat_1ms,
        actuation_latency_poll_ms=lat_poll,
        contact_onset_ms=cf_lat,
        natural_hold_ms=hold_ms,
        feco_ablated_hold_ms=hold_nf,
        post_release_max_key_norm=round(post_rel_max, 5),
        peak_contact_n=round(r1["peak_contact_n"][0], 3),
        burst_500ms_hold_ms=burst_hold,
        quad_compliant_pitch_deg=round(rq_comp["max_abs_pitch_deg"], 3),
    )


def verify_gate4_zero_spontaneous(uconn) -> dict:
    """Verify zero spontaneous MuJoCo key presses on 5 s blank & steady stripe in live closed loop."""
    cfg_silent = dict(DEFAULT_UNIFIED_CFG, audio_scale=0.0)
    n_blank = 1000  # 5.0 s
    blank_res = {}
    for mname in ("tethered", "compliant"):
        r = run_level5_embodied_episode(
            np.zeros((n_blank, 147), dtype=np.float64),
            np.zeros((n_blank, 148), dtype=np.float64),
            np.zeros((n_blank, 4), dtype=np.float64),
            [np.empty(0, dtype=np.int64) for _ in range(4)],
            seed=7201,
            rng_seed=99,
            training=False,
            visual_off=True,
            cfg=cfg_silent,
            unified_conn=uconn,
            embodied=True,
            mode=mname,
            step_mode="5ms",
        )
        blank_res[mname] = dict(
            downs=sum(len(d) for d in r["downs"]),
            max_contact_n=round(max(r["peak_contact_n"]), 5),
            max_key_norm=round(max(r["peak_key_norm"]), 5),
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    # Steady stripe (constant visual frame after t=0) over 400 frames = 2.0 s -> 0 steady presses >= 0.5 s
    kl_st, kr_st, d4_st, _, _, _ = load_any_bilateral_stream(7201, "singles")
    idx_active = int(np.argmax(np.sum(np.asarray(kl_st[:300]), axis=1)))
    n_str = 400
    kl_const = np.repeat(np.asarray(kl_st[idx_active:idx_active + 1], dtype=np.float64), n_str, axis=0)
    kr_const = np.repeat(np.asarray(kr_st[idx_active:idx_active + 1], dtype=np.float64), n_str, axis=0)
    d4_const = np.repeat(np.asarray(d4_st[idx_active:idx_active + 1], dtype=np.float64), n_str, axis=0)
    r_str = run_level5_embodied_episode(
        kl_const, kr_const, d4_const, [np.empty(0, dtype=np.int64) for _ in range(4)],
        seed=7201, rng_seed=100, training=False, cfg=cfg_silent, unified_conn=uconn,
        embodied=True, mode="tethered", step_mode="5ms",
    )
    steady_downs = sum(int((d >= 500).sum()) for d in r_str["downs"])

    passed = bool(
        all(v["downs"] == 0 and v["max_contact_n"] == 0.0 for v in blank_res.values())
        and steady_downs == 0
    )
    return dict(passed=passed, blank=blank_res, steady_stripe_ge05s_downs=steady_downs)


def verify_all_embodied_gates(uconn) -> dict:
    g1 = verify_gate1_1d_bit_exactness(uconn)
    g2 = verify_gate2_chunk5ms_vs_1ms_equivalence(uconn)
    g3 = verify_gate3_real_3d_keycap_actuation()
    g4 = verify_gate4_zero_spontaneous(uconn)
    gates = dict(
        gate1_1d_bit_exactness=g1["passed"],
        gate2_chunk5ms_vs_1ms=g2["passed"],
        gate3_real_3d_keycap_actuation=g3["passed"],
        gate4_zero_spontaneous=g4["passed"],
    )
    return dict(
        all_passed=all(gates.values()),
        gates=gates,
        details=dict(
            gate1_1d_bit_exactness=g1,
            gate2_chunk5ms_vs_1ms=g2,
            gate3_real_3d_keycap_actuation=g3,
            gate4_zero_spontaneous=g4,
        ),
    )


# ---------------------------------------------------------------------------
# 4. Timing & Embodied Adaptation Evaluation
# ---------------------------------------------------------------------------

def score_four_keys_embodied(seed: int, phase: str, res: dict, targets_per_key, *, rotate: bool = False) -> dict:
    """Compute OD9 4-key metrics, signed timing error (`mean_dt_ms`), and 3D MuJoCo physics."""
    downs_per_key = res["downs"]
    if rotate:
        downs = [downs_per_key[(k - 1) % 4] for k in range(4)]
    else:
        downs = list(downs_per_key)

    meta = dict(
        kcgd_hz=round(res["kcgd_hz"], 3),
        kcabp_hz=round(res["kcabp_hz"], 3),
        aud_hz=round(res["aud_hz"], 3),
        dn_hz=[round(x, 3) for x in res["dn_hz"]],
        lal_in_hz_mean=round(res["lal_in_hz_mean"], 3),
        mean_hold_ms=round(
            float(np.mean([h for h in res["mean_hold_ms"] if h > 0.0]))
            if any(h > 0.0 for h in res["mean_hold_ms"])
            else 0.0,
            2,
        ),
        v_bounds_mv=[round(res["v_min_mv"], 3), round(res["v_max_mv"], 3)],
        wall_s=res["wall_s"],
    )
    row = score_four_keys(seed, phase, downs_per_key, targets_per_key, rotate=rotate, meta_rates=meta)

    hit_offsets = []
    first_hit_offsets = []
    for k in range(4):
        t = targets_per_key[k]
        d = downs[k]
        j = replay_score(d, t, np.empty(0, dtype=np.int64), 2, 0)
        a = audit(t, d, j)
        hit_offsets.extend(a["offsets"][a["hit"]].tolist())
        first_hit_offsets.extend(a["offsets"][a["first_hit"]].tolist())

    row["n_hits"] = int(len(hit_offsets))
    row["n_first_hits"] = int(len(first_hit_offsets))
    row["mean_dt_ms"] = round(float(np.mean(hit_offsets)), 2) if hit_offsets else None
    row["median_dt_ms"] = round(float(np.median(hit_offsets)), 2) if hit_offsets else None
    row["first_hit_mean_dt_ms"] = round(float(np.mean(first_hit_offsets)), 2) if first_hit_offsets else None
    row["signed_sd_ms"] = round(float(np.std(hit_offsets)), 2) if hit_offsets else None

    if res["embodied"]:
        active_cf = [x for x in res["mean_contact_active_n"] if x > 0.0]
        mean_cf_n = float(np.mean(active_cf)) if active_cf else 0.0
        row["peak_contact_n"] = round(float(max(res["peak_contact_n"])), 3)
        row["mean_contact_active_n"] = round(mean_cf_n, 3)
        row["peak_contact_real_uN"] = round(float(max(res["peak_contact_real_uN"])), 1)
        row["mean_contact_active_real_uN"] = round(mean_cf_n * MODEL_N_TO_REAL_UN, 1)
        row["max_abs_pitch_deg"] = round(float(res["max_abs_pitch_deg"]), 3)
        row["max_abs_roll_deg"] = round(float(res["max_abs_roll_deg"]), 3)
    return row


def evaluate_seed_embodied_vs_1d(
    seed: int,
    cfg: dict,
    uconn: dict,
    *,
    mode: str = "tethered",
    include_1d_arms: bool = True,
) -> dict:
    """Compare 1D-trained->3D-transferred vs live embodied-trained in 3D MuJoCo on one seed."""
    t_seed0 = time.perf_counter()
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, emb=True):
        return run_level5_embodied_episode(
            kl, kr, d4, t_k,
            seed=seed, rng_seed=rseed, regime="compartment_da",
            training=train_flag, init_state=st, cfg=cfg, unified_conn=uconn,
            visual_off=voff, audio_mode="sync",
            embodied=emb, mode=mode, step_mode="5ms",
        )

    out = dict(seed=int(seed), mode=mode, train_wall_s={})

    # 1) 1D baseline training (singles_train -> practice)
    if include_1d_arms:
        tr_1d = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True, emb=False)
        pr_1d = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr_1d["state"], emb=False)
        out["train_wall_s"]["1d_singles_train"] = tr_1d["wall_s"]
        out["train_wall_s"]["1d_practice"] = pr_1d["wall_s"]
        out["1d_baseline"] = {}
        out["1d_to_3d_zeroshot"] = {}
    else:
        tr_1d = None
        pr_1d = None

    # 2) Live closed-loop 3D embodied training (singles_train -> practice)
    tr_3d = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True, emb=True)
    pr_3d = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr_3d["state"], emb=True)
    out["train_wall_s"]["3d_singles_train"] = tr_3d["wall_s"]
    out["train_wall_s"]["3d_practice"] = pr_3d["wall_s"]
    out["embodied_trained"] = {}

    eval_specs = (
        ("singles", kl_si, kr_si, d4_si, t_si, 10, "singles", tr_1d, tr_3d),
        ("chords_post", kl_ch, kr_ch, d4_ch, t_ch, 35, "chords", pr_1d, pr_3d),
        ("song", kl_sg, kr_sg, d4_sg, t_sg, 40, "song", pr_1d, pr_3d),
    )

    for ph_key, kl_e, kr_e, d4_e, t_e, r_off, sc_ph, st1d_ep, st3d_ep in eval_specs:
        rseed = seed * 100 + r_off

        if include_1d_arms:
            r_1d = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=st1d_ep["state"], emb=False)
            out["1d_baseline"][ph_key] = dict(
                trained=score_four_keys_embodied(seed, sc_ph, r_1d, t_e),
                rotated=score_four_keys_embodied(seed, sc_ph, r_1d, t_e, rotate=True),
            )

            r_zs = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=st1d_ep["state"], emb=True)
            r_zs_voff = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=st1d_ep["state"], voff=True, emb=True)
            out["1d_to_3d_zeroshot"][ph_key] = dict(
                trained=score_four_keys_embodied(seed, sc_ph, r_zs, t_e),
                rotated=score_four_keys_embodied(seed, sc_ph, r_zs, t_e, rotate=True),
                visual_off=score_four_keys_embodied(seed, sc_ph, r_zs_voff, t_e),
            )

        r_emb_init = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=None, emb=True) if ph_key in ("singles", "song") else None
        r_emb = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=st3d_ep["state"], emb=True)
        r_emb_voff = run_ep(kl_e, kr_e, d4_e, t_e, rseed, False, st=st3d_ep["state"], voff=True, emb=True)
        ph_dict = dict(
            trained=score_four_keys_embodied(seed, sc_ph, r_emb, t_e),
            rotated=score_four_keys_embodied(seed, sc_ph, r_emb, t_e, rotate=True),
            visual_off=score_four_keys_embodied(seed, sc_ph, r_emb_voff, t_e),
        )
        if r_emb_init is not None:
            ph_dict["initial"] = score_four_keys_embodied(seed, sc_ph, r_emb_init, t_e)
        out["embodied_trained"][ph_key] = ph_dict

    out["seed_wall_s"] = round(time.perf_counter() - t_seed0, 2)
    return out


def _aggregate_arms(per_seed: dict, seeds, condition: str, phases=("singles", "chords_post", "song"), arms=("trained", "rotated", "visual_off")) -> dict:
    agg = {}
    for ph in phases:
        agg[ph] = {}
        for arm in arms:
            rows = [per_seed[str(s)][condition][ph][arm] for s in seeds if arm in per_seed[str(s)][condition][ph]]
            if not rows:
                continue
            ch_tot = int(sum(r["chords"] for r in rows))
            ch_fg = int(sum(r["chord_all_fg_count"] for r in rows))
            ch_ex = int(sum(r["chord_exact_count"] for r in rows))
            dts = [r["mean_dt_ms"] for r in rows if r["mean_dt_ms"] is not None]
            med_dts = [r["median_dt_ms"] for r in rows if r["median_dt_ms"] is not None]
            fh_dts = [r["first_hit_mean_dt_ms"] for r in rows if r["first_hit_mean_dt_ms"] is not None]
            med_abs = [r["median_abs_ms"] for r in rows if r["median_abs_ms"] is not None]
            entry = dict(
                lazer_acc=round(float(np.mean([r["lazer_acc"] for r in rows])), 6),
                exact_keys=round(float(np.mean([r["exact_keys"] for r in rows])), 6),
                first_great_per_note=round(float(np.mean([r["first_great_per_note"] for r in rows])), 6),
                utility=round(float(np.mean([r["utility"] for r in rows])), 6),
                total_downs=round(float(np.mean([r["total_downs"] for r in rows])), 2),
                mean_dt_ms=round(float(np.mean(dts)), 2) if dts else None,
                median_dt_ms=round(float(np.mean(med_dts)), 2) if med_dts else None,
                first_hit_mean_dt_ms=round(float(np.mean(fh_dts)), 2) if fh_dts else None,
                median_abs_ms=round(float(np.mean(med_abs)), 2) if med_abs else None,
                chords_total=ch_tot,
                chord_all_first_great=round(float(ch_fg / ch_tot), 6) if ch_tot else None,
                chord_exact_keys=round(float(ch_ex / ch_tot), 6) if ch_tot else None,
            )
            if "peak_contact_n" in rows[0]:
                entry["peak_contact_n"] = round(float(np.mean([r["peak_contact_n"] for r in rows])), 3)
                entry["max_abs_pitch_deg"] = round(float(np.mean([r["max_abs_pitch_deg"] for r in rows])), 3)
                entry["max_abs_roll_deg"] = round(float(np.mean([r["max_abs_roll_deg"] for r in rows])), 3)
            agg[ph][arm] = entry
    return agg


def render_readme(summary: dict) -> str:
    g = summary["gates"]
    gd = summary["gate_details"]
    seeds = summary["tethered_seeds"]
    t_agg = summary["tethered_3seed_mean"]

    lines = [
        "# Level 5 Upgrade D: Live Closed-Loop Unified Brain + 3D MuJoCo Fly Legs (`level5-embodied-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_embodied_closed_loop.py) · [Tests](../../tests/test_level5_embodied_closed_loop.py)",
        "",
        "Couples the exact 100% conductance-based (`COBA`) Unified Level 5 biological brain (`synapses/level5_unified_bio.py`) **live** to the 3D articulated MuJoCo *Drosophila melanogaster* legs (`synapses/embodied_fly_leg.py`, NeuroMechFly v2 proportions, real 3D `FeCO` proprioception + Campaniform Sensilla `<touch>` load sensors) **during both training (`singles_train + practice`) and evaluation (`singles`, `chords_post`, `song`)** with **zero invented biology or parameter retuning**.",
        "",
        "## 1. Verification Gates (`all_passed = " + str(summary["all_passed"]) + "`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `1d_bit_exactness` | **{'PASS' if g['gate1_1d_bit_exactness'] else 'FAIL'}** | `compartment_da={gd['gate1_1d_bit_exactness']['checks']['compartment_da']}`, `global_da={gd['gate1_1d_bit_exactness']['checks']['global_da']}` vs `level5_unified_bio` |",
        f"| 2. `chunk5ms_vs_1ms` | **{'PASS' if g['gate2_chunk5ms_vs_1ms'] else 'FAIL'}** | Tethered exact={gd['gate2_chunk5ms_vs_1ms']['modes']['tethered']['bit_exact']} (`{gd['gate2_chunk5ms_vs_1ms']['modes']['tethered']['speedup']}x`), Compliant exact={gd['gate2_chunk5ms_vs_1ms']['modes']['compliant']['bit_exact']} (`{gd['gate2_chunk5ms_vs_1ms']['modes']['compliant']['speedup']}x`) |",
        f"| 3. `real_3d_keycap_actuation` | **{'PASS' if g['gate3_real_3d_keycap_actuation'] else 'FAIL'}** | `act={gd['gate3_real_3d_keycap_actuation']['actuation_latency_1ms']} ms` (`{gd['gate3_real_3d_keycap_actuation']['actuation_latency_poll_ms']} ms` poll), `hold={gd['gate3_real_3d_keycap_actuation']['natural_hold_ms']} ms` (no-FeCO `{gd['gate3_real_3d_keycap_actuation']['feco_ablated_hold_ms']} ms`), `peak={gd['gate3_real_3d_keycap_actuation']['peak_contact_n']} N`, quad tilt `{gd['gate3_real_3d_keycap_actuation']['quad_compliant_pitch_deg']} deg` |",
        f"| 4. `zero_spontaneous` | **{'PASS' if g['gate4_zero_spontaneous'] else 'FAIL'}** | Blank 5 s tethered/compliant: `{gd['gate4_zero_spontaneous']['blank']['tethered']['downs']}/{gd['gate4_zero_spontaneous']['blank']['compliant']['downs']}` presses (`0.0 N`); steady stripe >= 0.5 s: `{gd['gate4_zero_spontaneous']['steady_stripe_ge05s_downs']}` presses |",
        "",
        f"## 2. Tethered 3D MuJoCo Adaptation (Dev Seeds `{seeds[0]}–{seeds[-1]}` Mean)",
        "",
        "| Task | Condition | Arm | osu!lazer Acc | Exact Keys | Utility | Mean `dt` (`ms`) | Med `dt` (`ms`) | First-Hit `dt` (`ms`) | Peak Contact (`N`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ph in ("singles", "chords_post", "song"):
        for cond, label in (
            ("1d_baseline", "1D Trained -> 1D Eval"),
            ("1d_to_3d_zeroshot", "1D Trained -> 3D Zero-Shot"),
            ("embodied_trained", "3D Embodied-Trained -> 3D"),
        ):
            for arm in ("trained", "rotated", "visual_off"):
                if arm not in t_agg[cond][ph]:
                    continue
                r = t_agg[cond][ph][arm]
                ex = r["chord_exact_keys"] if ph == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
                dt_s = f"{r['mean_dt_ms']:+.2f}" if r["mean_dt_ms"] is not None else "—"
                mdt_s = f"{r['median_dt_ms']:+.2f}" if r["median_dt_ms"] is not None else "—"
                fdt_s = f"{r['first_hit_mean_dt_ms']:+.2f}" if r["first_hit_mean_dt_ms"] is not None else "—"
                cf_s = f"{r['peak_contact_n']:.2f}" if "peak_contact_n" in r else "—"
                lines.append(
                    f"| `{ph}` | {label} | `{arm}` | **{r['lazer_acc']*100:.2f}%** | **{ex*100:.2f}%** | "
                    f"{r['utility']:+.3f} | {dt_s} | {mdt_s} | {fdt_s} | {cf_s} |"
                )

    if "compliant_7201" in summary:
        c7 = summary["compliant_7201"]
        lines.extend([
            "",
            "## 3. Seed `7201` Compliant 2-DoF Thorax Suspension (Live 3D Training + Eval)",
            "",
            "| Task | Condition | Arm | osu!lazer Acc | Exact Keys | Mean `dt` (`ms`) | Peak Contact (`N`) | Max Tilt P/R (`deg`) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for ph in ("singles", "chords_post", "song"):
            for cond, label in (
                ("1d_to_3d_zeroshot", "1D Trained -> 3D Compliant Zero-Shot"),
                ("embodied_trained", "3D Compliant-Trained -> 3D Compliant"),
            ):
                for arm in ("trained", "rotated", "visual_off"):
                    r = c7[cond][ph][arm]
                    ex = r["chord_exact_keys"] if ph == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
                    dt_s = f"{r['mean_dt_ms']:+.2f}" if r["mean_dt_ms"] is not None else "—"
                    lines.append(
                        f"| `{ph}` | {label} | `{arm}` | **{r['lazer_acc']*100:.2f}%** | **{ex*100:.2f}%** | "
                        f"{dt_s} | {r['peak_contact_n']:.2f} | {r['max_abs_pitch_deg']:.2f}/{r['max_abs_roll_deg']:.2f} |"
                    )

    lines.extend([
        "",
        "## 4. Runtime Measurements",
        "",
    ])
    for s in seeds:
        tw = summary["tethered_per_seed"][str(s)]["train_wall_s"]
        sw = summary["tethered_per_seed"][str(s)]["seed_wall_s"]
        lines.append(
            f"- Seed `{s}` (`tethered`): `1D singles_train={tw['1d_singles_train']:.1f}s`, "
            f"`3D singles_train={tw['3d_singles_train']:.1f}s`, `3D practice={tw['3d_practice']:.1f}s`, "
            f"full seed=`{sw:.1f}s`."
        )
    if "compliant_7201" in summary:
        cw = summary["compliant_7201"]["train_wall_s"]
        lines.append(
            f"- Seed `7201` (`compliant`): `3D singles_train={cw['3d_singles_train']:.1f}s`, "
            f"`3D practice={cw['3d_practice']:.1f}s`, full seed=`{summary['compliant_7201']['seed_wall_s']:.1f}s`."
        )

    lines.extend([
        "",
        "## Replay & Verification",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_embodied_closed_loop --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_embodied_closed_loop.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def _worker_eval_job(job: tuple[int, str, Path]) -> tuple[int, str, dict]:
    seed, mode, cache = job
    uconn = load_unified_connectome(CONNECTOME_NPZ, cache=cache)
    res = evaluate_seed_embodied_vs_1d(seed, DEFAULT_UNIFIED_CFG, uconn, mode=mode, include_1d_arms=True)
    return seed, mode, res


def run_study(
    out: Path = OUT,
    seeds=LANE_SEEDS,
    verify: bool = False,
    pilot_only: bool = False,
    cache: Path = CACHE,
) -> dict:
    t0 = time.perf_counter()
    uconn = load_unified_connectome(CONNECTOME_NPZ, cache=cache)
    gate_res = verify_all_embodied_gates(uconn)
    print(f"4 Embodied gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_passed']} | {gate_res['gates']}", flush=True)
    if not gate_res["all_passed"]:
        raise RuntimeError(f"Open-loop/bridge gates failed: {gate_res['gates']}")

    run_seeds = (int(seeds[0]),) if pilot_only else tuple(int(s) for s in seeds)
    jobs = [(s, "tethered", cache) for s in run_seeds] + [(7201, "compliant", cache)]
    print(f"Running {len(jobs)} closed-loop jobs across {min(4, len(jobs))} worker processes...", flush=True)

    results_map: dict[tuple[int, str], dict] = {}
    if pilot_only:
        for job in jobs:
            s, m, r = _worker_eval_job(job)
            results_map[(s, m)] = r
    else:
        with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            for s, m, r in pool.map(_worker_eval_job, jobs):
                results_map[(s, m)] = r

    tethered_per_seed = {}
    for seed in run_seeds:
        res = results_map[(seed, "tethered")]
        tethered_per_seed[str(seed)] = res
        print(f"[Seed {seed} tethered] wall={res['seed_wall_s']:.1f}s | train={res['train_wall_s']}", flush=True)
        for ph in ("singles", "chords_post", "song"):
            r1d = res["1d_baseline"][ph]["trained"]
            rzs = res["1d_to_3d_zeroshot"][ph]["trained"]
            rem = res["embodied_trained"][ph]["trained"]
            print(
                f"  [{ph:11s}] 1D: {r1d['lazer_acc']*100:5.1f}%/{r1d['exact_keys']*100:5.1f}% (dt={r1d['mean_dt_ms']}) | "
                f"1D->3D: {rzs['lazer_acc']*100:5.1f}%/{rzs['exact_keys']*100:5.1f}% (dt={rzs['mean_dt_ms']}) | "
                f"3D-train: {rem['lazer_acc']*100:5.1f}%/{rem['exact_keys']*100:5.1f}% (dt={rem['mean_dt_ms']})",
                flush=True,
            )

    compliant_7201 = results_map[(7201, "compliant")]
    print(f"[Seed 7201 compliant] wall={compliant_7201['seed_wall_s']:.1f}s | train={compliant_7201['train_wall_s']}", flush=True)
    for ph in ("singles", "chords_post", "song"):
        rzs = compliant_7201["1d_to_3d_zeroshot"][ph]["trained"]
        rem = compliant_7201["embodied_trained"][ph]["trained"]
        print(
            f"  [compliant {ph:11s}] 1D->3D: {rzs['lazer_acc']*100:5.1f}%/{rzs['exact_keys']*100:5.1f}% (dt={rzs['mean_dt_ms']}) | "
            f"3D-train: {rem['lazer_acc']*100:5.1f}%/{rem['exact_keys']*100:5.1f}% (dt={rem['mean_dt_ms']}, tilt={rem['max_abs_pitch_deg']:.2f}/{rem['max_abs_roll_deg']:.2f}deg)",
            flush=True,
        )

    tethered_3seed_mean = dict(
        {
            "1d_baseline": _aggregate_arms(tethered_per_seed, run_seeds, "1d_baseline", arms=("trained", "rotated")),
            "1d_to_3d_zeroshot": _aggregate_arms(tethered_per_seed, run_seeds, "1d_to_3d_zeroshot", arms=("trained", "rotated", "visual_off")),
            "embodied_trained": _aggregate_arms(tethered_per_seed, run_seeds, "embodied_trained", arms=("initial", "trained", "rotated", "visual_off")),
        }
    )

    summary = dict(
        study="level5-embodied-001",
        tethered_seeds=list(run_seeds),
        all_passed=gate_res["all_passed"],
        gates=gate_res["gates"],
        gate_details=gate_res["details"],
        tethered_3seed_mean=tethered_3seed_mean,
        tethered_per_seed=tethered_per_seed,
        compliant_7201=compliant_7201,
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived["gates"] == summary["gates"]
        assert archived["tethered_3seed_mean"] == summary["tethered_3seed_mean"]
        return summary

    if not pilot_only:
        out.mkdir(parents=True, exist_ok=True)
        write(out / "summary.json", summary)
        write(out / "study.json", dict(
            name="level5-embodied-001",
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            mujoco_version=mujoco.__version__,
            tethered_seeds=list(run_seeds),
            compliant_seed=7201,
            connectome_npz=str(CONNECTOME_NPZ),
            connectome_sha256=sha(CONNECTOME_NPZ),
            coba_vnc_params=COBA_VNC_PARAMS,
            embodied_cfg=EMBODIED_CFG,
            default_unified_cfg=DEFAULT_UNIFIED_CFG,
            wall_s=round(time.perf_counter() - t0, 2),
        ))
        (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    pilot_flag = "--pilot" in sys.argv[1:]
    res = run_study(verify=verify_flag, pilot_only=pilot_flag)
    print(f"Completed level5-embodied-001 (all_passed={res['all_passed']})", flush=True)
    if not res["all_passed"]:
        raise SystemExit(1)
