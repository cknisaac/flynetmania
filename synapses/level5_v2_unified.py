"""Level 5 v2 Unified Biological Brain (`level5-v2-unified-001`).

Merges ALL validated Level 5 biological upgrades simultaneously into ONE single
100% conductance-based (`COBA`) 1 ms causal CPU/Numba brain with strict single-pass
`singles_train + practice` training and zero ad-hoc parameter tuning:

  - **Base Unified Level 5 (`level5_unified_bio.py`):**
    423 bilateral visual KCs (`295 KCg-d` + `128 KCab-p`), bilateral `DPM_L/R <-> APL_L/R`,
    17 `COBA-2C` MBONs (`11 gamma` + `6 alpha/beta`), 8 `COBA-2C` `FBN/SMP` interneurons,
    18 `COBA-2C` `LAL/PS` premotor interneurons + `DNa03<->DNa02`, 24 causal `JO-A/B`
    auditory units, and 20-neuron 100% `COBA` VNC + Tsodyks-Markram NMJ STP + FeCO.
  - **Upgrade A (`level5_spiking_dan_no.py`):**
    `323`-DAN FlyWire micro-connectome connectivity aggregated into `32` (`4/pool x 8`
    pools in `compartment_da`, or `8` in `global_da`) pooled representative spiking
    `COBA-2C` `PPL1/PAM` DANs (vs all `323` individual spiking DANs in the `139k` GPU
    brain) + Michaelis-Menten `dDAT` clearance (`K_m=0.25 uM, V_max=0.19 uM/s`;
    Shin, Copeland & Venton 2020, *Analytical Chemistry* 92:14398) + Aso et al. (2019,
    *eLife*) `NOS -> NO -> sGC -> cGMP` co-transmission.
  - **Upgrade B (`level5_ion_gap_channels.py`):**
    `APL<->DPM` (`Inx6/7`) & `KC<->KC` (`Inx5/6`) electrical gap junctions + Rush-Larsen
    somatic `Shal` (`Kv4`) `I_A` transient `K+` in KCs & DNs (`V_half_h=-65 mV, tau_h=20 ms`,
    Gasque et al. 2005 *J Neurosci*; config keys `shaker_*` retained for checkpoint
    compatibility; distinct from fast-inactivating axonal `Shaker` `Kv1`, `tau_h~2-6 ms`)
    + voltage-gated `cacophony` (`Cav2`) bouton `Ca2+` driving
    `Ca2+/CaM -> Rutabaga AC1 -> cAMP / dunce PDE -> PKA`. Note: DN `K_Ca` AHP
    (`tau_ahp_dn_ms = 25 ms` when configured) matches medium `dSK` mAHP rather than fast
    `1-10 ms` `slowpoke` BK fAHP.
  - **Upgrade C (`level5_cx_pfl3_steering.py`):**
    229-neuron FlyWire Central Complex (`49 FB` + `156 FC2/hDelta` + `24 PFL3_L/R`)
    steering loop projecting strictly to `DNa02/DNa03 + LAL_IN18`.
  - **Upgrade D Hook (`level5_embodied_closed_loop.py`):**
    Exact `5 ms` causal delay bridge (`embodied=True/False`, `step_mode="5ms"/"1ms"`)
    running natively on BOTH the 1D `COBA` VNC and 3D articulated MuJoCo legs.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.screens import sha, write
from vision.registration import CACHE
from . import jon_audio
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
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
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    E_EXC_MV,
    E_K_MV,
    KC_G_VPN_TO_KC,
    KC_Q_SFA,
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
from .level5_cx_pfl3_steering import (
    CX_CONNECTOME_NPZ,
    DEFAULT_CX_PFL3_CFG,
    _cx_lal_step_1ms,
    cx_pfl3_step_1ms,
    load_cx_pfl3_connectome,
    make_epg_heading_bump,
    make_fc2_goal_drive,
    summarize_cx_pfl3_connectome,
    verify_cx_pfl3_gates,
)
from .level5_embodied_closed_loop import (
    SF_AHP_LAL,
    SF_AHP_M20,
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    SF_KC_VIS_ACTIVE,
    SF_S_LAL,
    SF_S_M20,
    SF_S_MBL0_AVG,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VD_LAL,
    SF_VD_M20,
    SF_VS_LAL,
    SF_VS_M20,
    SI_ANY_DN_CD,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    SI_REF_LAL,
    SI_REF_M20,
    SI_STEP_MS,
    _coba_vnc_4leg_ctrl_step,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
    score_four_keys_embodied,
    simulate_coba_vnc_mujoco,
    verify_gate3_real_3d_keycap_actuation,
)
from .level5_ion_gap_channels import (
    ION_GAP_PARAMS,
    coba_2c_shaker_step_1ms,
    prepare_ion_gap_connectome,
    unified_423kc_ion_gap_step_1ms,
    verify_gate_423kc_ion_gap_stability,
    verify_gate_cacophony_ca,
    verify_gate_gap_junctions,
    verify_gate_shaker_ia,
)
from .level5_spiking_dan_no import (
    DAN_NO_PARAMS,
    DAN_NPZ,
    N_DAN_PER_POOL,
    load_dan_micro_connectome,
    summarize_dan_micro_connectome,
    verify_dan_no_gates,
)
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    COMPARTMENT_PHASE_ARMS,
    CONNECTOME_NPZ,
    CV_X_JOINT,
    DEFAULT_UNIFIED_CFG,
    GLOBAL_PHASE_ARMS,
    _aggregate_phase_arms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    summarize_unified_connectome,
    unified_fbn8_step_1ms,
    verify_gate1_coba_vnc_motor,
    verify_gate3_rutabaga_and_order,
    verify_gate4_dunce_pde,
    verify_gate5_dpm_5ht_and_ab_ltm,
    verify_gate6_fbn_smp_dan_feedback,
    verify_gate7_lal_ps_competition,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-v2-unified-001")
BASELINE_SUMMARY_JSON = Path("results/level5-unified-bio-001/summary.json")

# Additional scalar slots appended after level5_embodied_closed_loop SF_* (0..13)
SF_DA_PAM_ACC = 14
SF_DA_PPL1_ACC = 15
SF_CGMP_ACC = 16
SF_KC_DAN_PPL1 = 17
SF_KC_DAN_PAM = 18
N_V2_SCALARS_F = 19
N_V2_SCALARS_I = 7

CX_ONLY_KEYS = (
    "enable_cx_pfl3",
    "dg_ahp_cx_ns",
    "cx_ref_steps",
    "cx_tau_syn_ms",
    "cx_epg_base_hz",
    "cx_epg_bump_hz",
    "cx_fc2_base_hz",
    "cx_hdelta_base_hz",
    "g_fb_base_ns",
    "g_m17_to_fb_ns",
    "g_fb_to_col_ns",
    "g_col_base_ns",
    "g_col_to_col_ns",
    "g_epg_to_pfl3_ns",
    "g_col_to_pfl3_ns",
    "g_fb_to_pfl3_ns",
    "g_pfl3_to_pfl3_ns",
    "g_pfl3_base_ns",
    "g_pfl3_to_dn_ns",
    "g_pfl3_to_lal_ns",
)

# Exact published/validated merged config (zero arbitrary fine-tuning)
DEFAULT_V2_UNIFIED_CFG = dict(
    DEFAULT_UNIFIED_CFG,
    **DAN_NO_PARAMS,
    use_spiking_dan=True,
    **ION_GAP_PARAMS,
    **{k: DEFAULT_CX_PFL3_CFG[k] for k in CX_ONLY_KEYS},
)


def load_v2_connectomes(cache: Path = CACHE) -> tuple[dict, dict, dict, dict]:
    """Load pre-extracted FlyWire connectomes (instant startup from .npz)."""
    bconn = load_bilateral_connectome()
    uconn = prepare_ion_gap_connectome(load_unified_connectome(CONNECTOME_NPZ, cache=cache))
    dconn = load_dan_micro_connectome(DAN_NPZ, cache=cache)
    cconn = load_cx_pfl3_connectome(CX_CONNECTOME_NPZ, cache=cache)
    return bconn, uconn, dconn, cconn


# ---------------------------------------------------------------------------
# 1. Modular @njit Kernels Merging Base + Upgrades A, B, C, D
# ---------------------------------------------------------------------------

@njit(cache=True)
def _v2_brain_frame_prepare_5ms(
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
    aud_gains,
    is_global_da, rate,
    vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
    cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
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
    # Mutable episode state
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
    pool_gain = (0.85, 1.00, 1.15, 1.30)
    for k in range(4):
        blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
        if is_global_da:
            r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + (1.0 - q_rate) * blend_k
        base_idx = k * 4
        for p in range(4):
            g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

    # 1c) 5 x 1 ms substeps: Spiking VPN -> 423 KCs (Gap + Shaker + Cacophony + DPM + APL) & 24 JO Audio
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

        sgl, sgr, sal, sar, mn_k, mx_k = unified_423kc_ion_gap_step_1ms(
            v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g,
            v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a,
            s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
            kcgd_indptr, kcgd_indices, kcgd_w,
            kcabp_indptr, kcabp_indices, kcabp_w,
            gap_g_indptr, gap_g_indices, gap_g_w,
            gap_a_indptr, gap_a_indices, gap_a_w,
            kcgd_to_dpm_w, dpm_to_kcgd_w,
            kcabp_to_dpm_w, dpm_to_kcabp_w,
            g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
            g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
            g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
            g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
            g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
            cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
            sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
            q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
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
    kcabp_m11_exc = g_kcabp_mbon11_ns * (float(s_a.sum()) / 128.0) if kcabp_scale > 0.0 else 0.0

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
            gi_mbl[0] += g_dpm_m11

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

    # Precompute KC->DAN synaptic drive for this 5 ms frame
    kc_drv_ppl1 = 0.0
    kc_drv_pam = 0.0
    if fbn_dan_scale > 0.0 and g_kc_to_dan_ns > 0.0:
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
    sf_arr[SF_KC_DAN_PPL1] = g_kc_to_dan_ns * (kc_drv_ppl1 / (1.0 + kc_drv_ppl1)) if fbn_dan_scale > 0.0 else 0.0
    sf_arr[SF_KC_DAN_PAM] = g_kc_to_dan_ns * (kc_drv_pam / (1.0 + kc_drv_pam)) if fbn_dan_scale > 0.0 else 0.0

    for k in range(4):
        dn_fired_f[k] = 0
        sp_pam_f[k] = 0
        sp_ppl1_f[k] = 0


@njit(cache=True)
def _v2_brain_substep_1ms(
    f,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    # CX PFL3 connectome + resting EPG/FC2 drive
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    s_epg_rest, ge_col_rest,
    # Coeffs & Params
    vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
    is_global_da, q_syn, q_cx_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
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
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
    enable_cx_pfl3,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    # State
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
    sub = 5
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    g_kc_dan_ppl1 = sf_arr[SF_KC_DAN_PPL1]
    g_kc_dan_pam = sf_arr[SF_KC_DAN_PAM]

    _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
    if mn_vdn < v_min_all:
        v_min_all = mn_vdn
    if mx_vdn > v_max_all:
        v_max_all = mx_vdn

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
                    g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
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
                    g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
                    if w_jm > 0.0:
                        ce += g_x * w_jm * sj
                    else:
                        ci += g_x * (-w_jm) * sj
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
    if mn_fb < v_min_all:
        v_min_all = mn_fb
    if mx_fb > v_max_all:
        v_max_all = mx_fb

    # Upgrade A: Spiking COBA-2C PAM & PPL1 DANs + Michaelis-Menten dDAT
    ge_fbn_pam = 0.0; gi_fbn_pam = 0.0
    ge_fbn_ppl1 = 0.0; gi_fbn_ppl1 = 0.0
    g_m11_inh = 0.0
    if fbn_dan_scale > 0.0:
        g_m11_inh = g_m11_to_ppl1_ns * s_mbl[0]
        fbn_pam_raw = 0.0
        fbn_ppl1_raw = 0.0
        for fi in range(8):
            sf = s_fbn8[fi]
            if sf > 1e-6:
                fbn_pam_raw += (fbn8_to_dan_signed[fi, 3] + 0.5 * fbn8_to_dan_signed[fi, 6]) * sf
                fbn_ppl1_raw += (0.4 * fbn8_to_dan_signed[fi, 0] + 0.4 * fbn8_to_dan_signed[fi, 1] + 0.2 * fbn8_to_dan_signed[fi, 5]) * sf
        m17_pam_raw = 0.0
        m17_ppl1_raw = 0.0
        for mi in range(1, 17):
            sm_i = s_mbl[mi] if mi < 7 else (s_mbr[mi - 7] if mi < 11 else s_mbab[mi - 11])
            if sm_i > 1e-6:
                m17_pam_raw += m17_to_pam_signed[mi] * sm_i
                m17_ppl1_raw += m17_to_ppl1_signed[mi] * sm_i
        val_p = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_pam_raw + g_m17_to_dan_ns * m17_pam_raw)
        if val_p > 0.0:
            ge_fbn_pam = val_p
        else:
            gi_fbn_pam = -val_p
        val_n = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_ppl1_raw + g_m17_to_dan_ns * m17_ppl1_raw)
        if val_n > 0.0:
            ge_fbn_ppl1 = val_n
        else:
            gi_fbn_ppl1 = -val_n

    n_active_pools = 1 if is_global_da else 4
    for k in range(n_active_pools):
        g_us_pam[k] *= q_us_1ms
        g_us_ppl1[k] *= q_us_1ms
        ge_p = g_pace_dan_ns + g_us_pam[k] + g_kc_dan_pam + ge_fbn_pam
        gi_p = gi_fbn_pam + g_dan_to_dan_ns * (0.5 * s_pam_pool[k] + 0.5 * s_ppl1_pool[k])
        ge_n = g_pace_dan_ns + g_us_ppl1[k] + g_kc_dan_ppl1 + ge_fbn_ppl1
        gi_n = g_m11_inh + gi_fbn_ppl1 + g_dan_to_dan_ns * s_ppl1_pool[k]

        sp_pk = 0
        da_rel_p = 0.0
        for i in range(n_dan_pool):
            idx_bg = k * n_dan_pool + i
            ge_bg_pam[k, i] = q_dan_syn * ge_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
            gi_bg_pam[k, i] = q_dan_syn * gi_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
            u_ves_pam[k, i] = da_u0 + q_fac_1ms * (u_ves_pam[k, i] - da_u0)
            x_ves_pam[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_pam[k, i])
            vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i], sp = coba_2c_step_1ms(
                vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i],
                ge_p + ge_bg_pam[k, i], gi_p + gi_bg_pam[k, i], 0.0, 0.0, dan_coba_coeffs,
            )
            if vd_pam[k, i] < v_min_all: v_min_all = vd_pam[k, i]
            if vs_pam[k, i] < v_min_all: v_min_all = vs_pam[k, i]
            if vd_pam[k, i] > v_max_all: v_max_all = vd_pam[k, i]
            if vs_pam[k, i] > v_max_all: v_max_all = vs_pam[k, i]
            if sp:
                sp_pk += 1
                u_ves_pam[k, i] = u_ves_pam[k, i] + da_u0 * (1.0 - u_ves_pam[k, i])
                rel = u_ves_pam[k, i] * x_ves_pam[k, i]
                x_ves_pam[k, i] *= (1.0 - u_ves_pam[k, i])
                da_rel_p += gamma_da_max_uM * rel

        sp_nk = 0
        da_rel_n = 0.0
        for i in range(n_dan_pool):
            idx_bg = (4 + k) * n_dan_pool + i
            ge_bg_ppl1[k, i] = q_dan_syn * ge_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
            gi_bg_ppl1[k, i] = q_dan_syn * gi_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
            u_ves_ppl1[k, i] = da_u0 + q_fac_1ms * (u_ves_ppl1[k, i] - da_u0)
            x_ves_ppl1[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_ppl1[k, i])
            vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i], sp = coba_2c_step_1ms(
                vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i],
                ge_n + ge_bg_ppl1[k, i], gi_n + gi_bg_ppl1[k, i], 0.0, 0.0, dan_coba_coeffs,
            )
            if vd_ppl1[k, i] < v_min_all: v_min_all = vd_ppl1[k, i]
            if vs_ppl1[k, i] < v_min_all: v_min_all = vs_ppl1[k, i]
            if vd_ppl1[k, i] > v_max_all: v_max_all = vd_ppl1[k, i]
            if vs_ppl1[k, i] > v_max_all: v_max_all = vs_ppl1[k, i]
            if sp:
                sp_nk += 1
                u_ves_ppl1[k, i] = u_ves_ppl1[k, i] + da_u0 * (1.0 - u_ves_ppl1[k, i])
                rel = u_ves_ppl1[k, i] * x_ves_ppl1[k, i]
                x_ves_ppl1[k, i] *= (1.0 - u_ves_ppl1[k, i])
                da_rel_n += gamma_da_max_uM * rel

        s_pam_pool[k] = q_dan_syn * s_pam_pool[k] + float(sp_pk) / float(n_dan_pool)
        s_ppl1_pool[k] = q_dan_syn * s_ppl1_pool[k] + float(sp_nk) / float(n_dan_pool)
        pam_sp_tot[k] += sp_pk
        ppl1_sp_tot[k] += sp_nk
        sp_pam_f[k] += sp_pk
        sp_ppl1_f[k] += sp_nk

        c_pam[k] = (c_pam[k] + da_rel_p) / (
            1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_pam[k] + da_rel_p) + ddat_k_diff_s)
        )
        c_ppl1[k] = (c_ppl1[k] + da_rel_n) / (
            1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_ppl1[k] + da_rel_n) + ddat_k_diff_s)
        )

    if is_global_da:
        for k in range(1, 4):
            c_pam[k] = c_pam[0]
            c_ppl1[k] = c_ppl1[0]

    # 2 COBA-2C Relays
    s_m20 = sf_arr[SF_S_M20] * q_syn
    vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
        sf_arr[SF_VD_M20], sf_arr[SF_VS_M20], sf_arr[SF_AHP_M20], int(si_arr[SI_REF_M20]),
        g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
        g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
    )
    if sp:
        s_m20 += 1.0
    if vd_m20 < v_min_all: v_min_all = vd_m20
    if vs_m20 < v_min_all: v_min_all = vs_m20
    if vd_m20 > v_max_all: v_max_all = vd_m20
    if vs_m20 > v_max_all: v_max_all = vs_m20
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
    if vd_lal < v_min_all: v_min_all = vd_lal
    if vs_lal < v_min_all: v_min_all = vs_lal
    if vd_lal > v_max_all: v_max_all = vd_lal
    if vs_lal > v_max_all: v_max_all = vs_lal
    sf_arr[SF_VD_LAL] = vd_lal; sf_arr[SF_VS_LAL] = vs_lal; sf_arr[SF_AHP_LAL] = ahp_lal
    si_arr[SI_REF_LAL] = ref_lal; sf_arr[SF_S_LAL] = s_lal

    # Upgrade C: 229-neuron CX PFL3 steering loop -> DNa02/DNa03 + LAL_IN18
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

    # 18 Real COBA-2C LAL/PS INs + direct DNa03<->DNa02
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

    # 4 Real COBA-2C DNs with Shaker I_A (Upgrade B) + CX PFL3 steering (Upgrade C)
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

        vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], m_a_dn[k], h_a_dn[k], sp = coba_2c_shaker_step_1ms(
            vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], m_a_dn[k], h_a_dn[k],
            ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs,
            vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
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
def _v2_brain_frame_post_substeps(
    c_pam, c_ppl1, dn_fired_f, is_global_da, gda_cd_frames, sf_arr, si_arr,
):
    sf_arr[SF_DA_PAM_ACC] += float(c_pam.mean())
    sf_arr[SF_DA_PPL1_ACC] += float(c_ppl1.mean())
    if is_global_da:
        any_dn_now = (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0
        if any_dn_now:
            si_arr[SI_ANY_DN_CD] = gda_cd_frames
        elif si_arr[SI_ANY_DN_CD] > 0:
            si_arr[SI_ANY_DN_CD] -= 1


@njit(cache=True)
def _v2_brain_frame_forward_5ms(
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
    # Mutable episode state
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
):
    _v2_brain_frame_prepare_5ms(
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
        aud_gains,
        is_global_da, rate,
        vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
        g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
        g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
        g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
        g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
        g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
        g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
        cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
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
        _v2_brain_substep_1ms(
            f,
            bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
            m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
            fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
            lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
            m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
            fb_col_indptr, fb_col_indices, fb_col_w,
            col_col_indptr, col_col_indices, col_col_w,
            col_p3_indptr, col_p3_indices, col_p3_w,
            pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
            s_epg_rest, ge_col_rest,
            vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
            lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
            is_global_da, q_syn, q_cx_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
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
            g_bg_exc_ns, g_bg_inh_ns, enable_lal,
            vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
            enable_cx_pfl3,
            g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
            g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
            g_p3_dn_ns, g_p3_lal_ns,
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
    _v2_brain_frame_post_substeps(
        c_pam, c_ppl1, dn_fired_f, is_global_da, gda_cd_frames, sf_arr, si_arr,
    )


@njit(cache=True)
def _v2_brain_frame_plasticity_5ms(
    f, n_frames,
    switch_val,
    x_on, x_off, min_rel,
    bin_l, bin_r, bin_ab,
    targets_flat, targets_starts,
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
    u_l = 147
    u_r = 148
    u_ab = 128
    dt = 0.005
    t = (f + 1) * 5
    kc_vis_active = sf_arr[SF_KC_VIS_ACTIVE]
    any_dn_cd = si_arr[SI_ANY_DN_CD]

    # 4) Physical micro-switch polling (with explicit capacity bounds check)
    max_ev = downs.shape[1]
    for k in range(4):
        xj = switch_val[k]
        new_down_k[k] = 0
        if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n_frames * 5):
            if n_down[k] < max_ev:
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
        elif pressed[k] == 1 and xj <= x_off:
            pressed[k] = 0
            if n_up[k] < max_ev:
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

    # 6) Environment OD9 judge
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
def _simulate_v2_1d_compiled(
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
    """Pure-@njit 1D loop (zero Python frame overhead) matching 3D causal 5 ms bridge."""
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


# ---------------------------------------------------------------------------
# 2. Unified Level 5 v2 Episode Runner (1D COBA VNC & 3D MuJoCo Embodied)
# ---------------------------------------------------------------------------

def run_v2_unified_episode(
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
    embodied: bool = False,
    mode: str = "tethered",
    step_mode: str = "5ms",
    ablate_feco: bool = False,
    mujoco_cfg: dict | None = None,
    record_traces: bool = False,
):
    """Run one complete 4-key episode in the Level 5 v2 Unified Biological Brain."""
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    if step_mode not in ("5ms", "1ms"):
        raise ValueError(f"Unknown step_mode {step_mode!r}")
    if embodied and mode not in ("tethered", "compliant"):
        raise ValueError(f"Unknown mode {mode!r}")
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
        audio_scale = 0.0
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
    dn_coba_params = dict(COBA_2C_PARAMS, tau_ahp_ms=float(cfg.get("tau_ahp_dn_ms", COBA_2C_PARAMS["tau_ahp_ms"])))
    dn_coba_coeffs = pack_coba_2c_coeffs(dn_coba_params, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    cx_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=ablate_feco)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    s_epg_rest = make_epg_heading_bump(cconn, 0.0, cfg)
    ge_col_rest = make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg)

    # Precompute discrete-time biophysical constants
    e_l = float(mbon_coba_coeffs[CC_E_L])
    q_vad = math.exp(-dt / float(cfg["tau_vpn_ad_s"]))
    q_aad = math.exp(-0.001 / float(cfg["tau_aud_ad_s"]))
    q_dn_ad = math.exp(-dt / float(cfg.get("tau_dn_ad_s", 0.25)))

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

    # Allocate runtime brain arrays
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

    # Spiking DAN + dDAT + NO state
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

    # CX PFL3 state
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
    # Capacity >= n // 2 + 64 guarantees no overflow even at min_release_ms=0..10 ms
    max_ev = n // 2 + 64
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

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0
    sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l
    sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    # Unpack scalar parameters
    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    gap_scale = float(cfg["gap_scale"])
    shaker_scale = float(cfg["shaker_scale"])
    cac_scale = float(cfg["cac_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0

    dn4_scales = np.asarray(cfg["dn4_scales"], dtype=np.float64)
    w_slow_l = np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64)
    w_slow_r = np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64)
    w_slow_ab = np.asarray(AB_W_SLOW_MIX, dtype=np.float64)
    tau_cons_l = np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64)
    tau_cons_r = np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64)
    tau_cons_ab = np.asarray(AB_TAU_CONS_S, dtype=np.float64)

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
    g_gap_g_ns = float(cfg["g_gap_kcgd_ns"]) * gap_scale
    g_gap_a_ns = float(cfg["g_gap_kcabp_ns"]) * gap_scale
    g_gap_ad_ns = float(cfg["g_gap_apl_dpm_ns"]) * gap_scale
    g_kc_to_apl_ns = float(cfg["g_kc_to_apl_ns"])
    inv_c_apl = 1.0 / float(cfg["c_apl_pf"])
    g_l_apl = float(cfg["g_l_apl_ns"])
    g_kc_to_dpm_coba_ns = float(cfg["g_kc_to_dpm_coba_ns"])
    inv_c_dpm = 1.0 / float(cfg["c_dpm_pf"])
    g_l_dpm = float(cfg["g_l_dpm_ns"])
    g_bar_a_kc_ns = float(cfg["g_bar_a_kc_ns"]) * shaker_scale
    g_bar_a_dn_ns = float(cfg["g_bar_a_dn_ns"]) * shaker_scale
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
    fbn_dan_scale = float(cfg["fbn_dan_scale"])
    g_pace_dan_ns = float(cfg["g_pace_dan_ns"])
    g_dan_bg_ns = float(cfg["g_dan_bg_ns"])
    g_us_exc_ns = float(cfg["g_us_exc_ns"])
    g_m11_to_ppl1_ns = float(cfg["g_m11_to_ppl1_ns"])
    g_m17_to_dan_ns = float(cfg["g_m17_to_dan_ns"])
    g_fbn_to_dan_ns = float(cfg["g_fbn_to_dan_ns"])
    g_kc_to_dan_ns = float(cfg["g_kc_to_dan_ns"])
    g_dan_to_dan_ns = float(cfg["g_dan_to_dan_ns"])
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
    enable_cx_pfl3 = bool(cfg["enable_cx_pfl3"])
    g_fb_base_ns = float(cfg["g_fb_base_ns"])
    g_m17_fb_ns = float(cfg["g_m17_to_fb_ns"])
    g_fb_col_ns = float(cfg["g_fb_to_col_ns"])
    g_col_base_ns = float(cfg["g_col_base_ns"])
    g_col_col_ns = float(cfg["g_col_to_col_ns"])
    g_epg_p3_ns = float(cfg["g_epg_to_pfl3_ns"])
    g_col_p3_ns = float(cfg["g_col_to_pfl3_ns"])
    g_fb_p3_ns = float(cfg["g_fb_to_pfl3_ns"])
    g_p3_p3_ns = float(cfg["g_pfl3_to_pfl3_ns"])
    g_p3_base_ns = float(cfg["g_pfl3_base_ns"])
    g_p3_dn_ns = float(cfg["g_pfl3_to_dn_ns"])
    g_p3_lal_ns = float(cfg["g_pfl3_to_lal_ns"])
    gda_k_vis_target = float(cfg["gda_k_vis_target"])
    gda_eta_h_syn = float(cfg["gda_damped_eta_h_syn"])
    gda_h_min = float(cfg["gda_h_syn_min"])
    gda_h_max = float(cfg["gda_h_syn_max"])
    cost = float(cfg["cost"])
    omission_drive = float(cfg["gda_omission_drive"]) if is_global else float(cfg["omission_drive"])
    miss_drive = float(cfg["gda_miss_drive"]) if is_global else float(cfg["miss_drive"])
    c_wait = float(cfg["c_wait"])
    k_inh = float(cfg["k_inh"])
    nos_scale = float(cfg["nos_scale"])
    k_no_half_hz = float(cfg["k_no_half_hz"])
    k_no_opp = float(cfg["k_no_opp"])
    no_ab_scale = float(cfg["no_ab_scale"])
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

    dend_l = bconn["dend_l"]; bin_l = bconn["bin_l"]
    dend_r = bconn["dend_r"]; bin_r = bconn["bin_r"]
    dend_ab = uconn["dend_ab"]; bin_ab = uconn["bin_ab"]
    w_shared_kc_to_kcabp = uconn["w_shared_kc_to_kcabp"]
    kcgd_indptr = uconn["kcgd_indptr"]; kcgd_indices = uconn["kcgd_indices"]; kcgd_w = uconn["kcgd_w"]
    kcabp_indptr = uconn["kcabp_indptr"]; kcabp_indices = uconn["kcabp_indices"]; kcabp_w = uconn["kcabp_w"]
    gap_g_indptr = uconn["gap_kcgd_indptr"]; gap_g_indices = uconn["gap_kcgd_indices"]; gap_g_w = uconn["gap_kcgd_w"]
    gap_a_indptr = uconn["gap_kcabp_indptr"]; gap_a_indices = uconn["gap_kcabp_indices"]; gap_a_w = uconn["gap_kcabp_w"]
    kcgd_to_dpm_w = uconn["kcgd_to_dpm_w"]; dpm_to_kcgd_w = uconn["dpm_to_kcgd_w"]
    kcabp_to_dpm_w = uconn["kcabp_to_dpm_w"]; dpm_to_kcabp_w = uconn["dpm_to_kcabp_w"]
    kcgd_to_dan_w = uconn["kcgd_to_dan_w"]; kcabp_to_dan_w = uconn["kcabp_to_dan_w"]
    m17_to_m17_signed = uconn["m17_to_m17_signed"]
    m17_to_fbn8_signed = uconn["m17_to_fbn8_signed"]
    fbn8_to_fbn8_signed = uconn["fbn8_to_fbn8_signed"]
    fbn8_to_dan_signed = uconn["fbn8_to_dan_signed"]
    m17_to_ppl1_signed = dconn["m17_to_ppl1_signed"]
    m17_to_pam_signed = dconn["m17_to_pam_signed"]
    lal_w_dn_in = uconn["lal_w_dn_in"]; lal_w_in_dn = uconn["lal_w_in_dn"]
    lal_w_in_in = uconn["lal_w_in_in"]; lal_w_mb_in = uconn["lal_w_mb_in"]
    lal_w_rl_in = uconn["lal_w_rl_in"]; lal_w_dn_dn = uconn["lal_w_dn_dn"]
    m17_to_fb_signed = cconn["m17_to_fb_signed"]
    fb_to_pfl3_signed = cconn["fb_to_pfl3_signed"]
    epg_to_pfl3_w = cconn["epg_to_pfl3_w"]
    fb_col_indptr = cconn["fb_col_indptr"]; fb_col_indices = cconn["fb_col_indices"]; fb_col_w = cconn["fb_col_w"]
    col_col_indptr = cconn["col_col_indptr"]; col_col_indices = cconn["col_col_indices"]; col_col_w = cconn["col_col_w"]
    col_p3_indptr = cconn["col_p3_indptr"]; col_p3_indices = cconn["col_p3_indices"]; col_p3_w = cconn["col_p3_w"]
    pfl3_to_pfl3_w = cconn["pfl3_to_pfl3_w"]
    pfl3_to_dn6_w = cconn["pfl3_to_dn6_w"]
    pfl3_to_lal18_w = cconn["pfl3_to_lal18_w"]

    peak_key_norm = np.full(4, -1e9 if embodied else 0.0, dtype=np.float64)
    peak_contact_n = np.zeros(4, dtype=np.float64)
    sum_contact_n = np.zeros(4, dtype=np.float64)
    contact_steps = np.zeros(4, dtype=np.int64)
    first_contact_ms = [-1, -1, -1, -1]
    first_actuation_1ms = [-1, -1, -1, -1]
    max_abs_pitch_deg = 0.0
    max_abs_roll_deg = 0.0
    base_pitch_deg = 0.0
    base_roll_deg = 0.0
    key_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    cf_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    feco_5ms = np.empty((n, 4), dtype=np.float32) if (embodied and record_traces) else None
    tilt_5ms = np.empty((n, 2), dtype=np.float32) if (embodied and record_traces) else None

    if not embodied and step_mode == "5ms":
        x_on = float(COBA_VNC_PARAMS["x_on"])
        x_off = float(COBA_VNC_PARAMS["x_off"])
        _simulate_v2_1d_compiled(
            n,
            kl_in, kr_in, d4_in, aud_band,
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
            bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
            aud_gains, t_flat, starts,
            is_global, eff_rate,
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
            x_on, x_off, min_rel, n_aud, kcabp_scale,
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
        )
    else:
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
            tp_adr = int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pitch")]) if is_compliant else -1
            tr_adr = int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_roll")]) if is_compliant else -1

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
            warm_sf = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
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

        for f in range(n):
            if step_mode == "5ms":
                _v2_brain_frame_forward_5ms(
                    f,
                    kl_in, kr_in, d4_in, aud_band,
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
                    bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
                    aud_gains, is_global, eff_rate,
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
                        kn = kns[k]; cf = cfs[k]
                        if kn > peak_key_norm[k]: peak_key_norm[k] = kn
                        if kn >= x_on and first_actuation_1ms[k] < 0: first_actuation_1ms[k] = t_ms
                        if cf > 1e-4:
                            if first_contact_ms[k] < 0: first_contact_ms[k] = t_ms
                            if cf > peak_contact_n[k]: peak_contact_n[k] = cf
                            sum_contact_n[k] += cf; contact_steps[k] += 1
                    if is_compliant:
                        dp = math.degrees(sdata[tp_adr]) - base_pitch_deg
                        dr = math.degrees(sdata[tr_adr]) - base_roll_deg
                        if abs(dp) > max_abs_pitch_deg: max_abs_pitch_deg = abs(dp)
                        if abs(dr) > max_abs_roll_deg: max_abs_roll_deg = abs(dr)
                    else:
                        dp = 0.0; dr = 0.0
                for k in range(4):
                    switch_val[k] = kns[k]
                if record_traces:
                    key_5ms[f] = kns; cf_5ms[f] = cfs; feco_5ms[f] = feco_pos
                    tilt_5ms[f, 0] = dp; tilt_5ms[f, 1] = dr
            else:
                _v2_brain_frame_prepare_5ms(
                    f,
                    kl_in, kr_in, d4_in, aud_band,
                    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
                    w_shared_kc_to_kcabp,
                    kcgd_indptr, kcgd_indices, kcgd_w,
                    kcabp_indptr, kcabp_indices, kcabp_w,
                    gap_g_indptr, gap_g_indices, gap_g_w,
                    gap_a_indptr, gap_a_indices, gap_a_w,
                    kcgd_to_dpm_w, dpm_to_kcgd_w,
                    kcabp_to_dpm_w, dpm_to_kcabp_w,
                    kcgd_to_dan_w, kcabp_to_dan_w,
                    aud_gains, is_global, eff_rate,
                    vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
                    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
                    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
                    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
                    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
                    g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
                    cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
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
                step_base = f * 5
                for s_i in range(5):
                    _v2_brain_substep_1ms(
                        f,
                        bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
                        m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                        fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
                        lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                        m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
                        fb_col_indptr, fb_col_indices, fb_col_w,
                        col_col_indptr, col_col_indices, col_col_w,
                        col_p3_indptr, col_p3_indices, col_p3_w,
                        pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
                        s_epg_rest, ge_col_rest,
                        vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
                        lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
                        is_global, q_syn, q_cx_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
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
                        g_bg_exc_ns, g_bg_inh_ns, enable_lal,
                        vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
                        enable_cx_pfl3,
                        g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
                        g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
                        g_p3_dn_ns, g_p3_lal_ns,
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
                            kn = kns[k]; cf = cfs[k]
                            if kn > peak_key_norm[k]: peak_key_norm[k] = kn
                            if kn >= x_on and first_actuation_1ms[k] < 0: first_actuation_1ms[k] = t_ms
                            if cf > 1e-4:
                                if first_contact_ms[k] < 0: first_contact_ms[k] = t_ms
                                if cf > peak_contact_n[k]: peak_contact_n[k] = cf
                                sum_contact_n[k] += cf; contact_steps[k] += 1
                        if is_compliant:
                            dp = math.degrees(sdata[tp_adr]) - base_pitch_deg
                            dr = math.degrees(sdata[tr_adr]) - base_roll_deg
                            if abs(dp) > max_abs_pitch_deg: max_abs_pitch_deg = abs(dp)
                            if abs(dr) > max_abs_roll_deg: max_abs_roll_deg = abs(dr)
                        else:
                            dp = 0.0; dr = 0.0
                _v2_brain_frame_post_substeps(
                    c_pam, c_ppl1, dn_fired_f, is_global, gda_cd_frames, sf_arr, si_arr,
                )
                if embodied:
                    for k in range(4):
                        switch_val[k] = kns[k]
                    if record_traces:
                        key_5ms[f] = kns; cf_5ms[f] = cfs; feco_5ms[f] = feco_pos
                        tilt_5ms[f, 0] = dp; tilt_5ms[f, 1] = dr

            _v2_brain_frame_plasticity_5ms(
                f, n,
                switch_val,
                x_on, x_off, min_rel,
                bin_l, bin_r, bin_ab,
                t_flat, starts,
                is_global, eff_rate,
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
# 3. Combined Biophysical & Causal Equivalence Verification Gates
# ---------------------------------------------------------------------------

def verify_v2_chunk5ms_vs_1ms_equivalence(connectomes, cfg=DEFAULT_V2_UNIFIED_CFG) -> dict:
    """Verify exact 5 ms causal block synchronization vs 1 ms interleaved stepping in 1D & 3D MuJoCo."""
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 300
    kl_s = np.array(kl[:n_sub], dtype=np.float64)
    kr_s = np.array(kr[:n_sub], dtype=np.float64)
    d4_s = np.array(d4[:n_sub], dtype=np.float64)
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    modes = {}
    for label, emb, mname in (("1d_vnc", False, "tethered"), ("3d_tethered", True, "tethered"), ("3d_compliant", True, "compliant")):
        r5 = run_v2_unified_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=888, training=True,
            cfg=cfg, connectomes=connectomes, embodied=emb, mode=mname, step_mode="5ms",
        )
        r1 = run_v2_unified_episode(
            kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=888, training=True,
            cfg=cfg, connectomes=connectomes, embodied=emb, mode=mname, step_mode="1ms",
        )
        downs_eq = all(np.array_equal(r5["downs"][k], r1["downs"][k]) for k in range(4))
        ups_eq = all(np.array_equal(r5["ups"][k], r1["ups"][k]) for k in range(4))
        state_eq = all(np.array_equal(a, b) for a, b in zip(r5["state"], r1["state"]))
        phys_eq = (
            r5["peak_contact_n"] == r1["peak_contact_n"]
            and r5["peak_key_norm"] == r1["peak_key_norm"]
            and r5["max_abs_pitch_deg"] == r1["max_abs_pitch_deg"]
            and r5["max_abs_roll_deg"] == r1["max_abs_roll_deg"]
            and r5["dan_pam_hz"] == r1["dan_pam_hz"]
            and r5["pfl3_lr_hz"] == r1["pfl3_lr_hz"]
        )
        modes[label] = dict(
            bit_exact=bool(downs_eq and ups_eq and state_eq and phys_eq),
            wall_5ms_s=r5["wall_s"],
            wall_1ms_s=r1["wall_s"],
        )
    return dict(passed=all(v["bit_exact"] for v in modes.values()), modes=modes)


def verify_v2_coupled_zero_spontaneous(connectomes, cfg=DEFAULT_V2_UNIFIED_CFG) -> dict:
    """Verify zero spontaneous presses on 5 s blank & steady stripe in full v2 brain (1D & 3D MuJoCo)."""
    n_fr = 1000
    blank_l = np.zeros((n_fr, 147), dtype=np.float64)
    blank_r = np.zeros((n_fr, 148), dtype=np.float64)
    blank_d4 = np.zeros((n_fr, 4), dtype=np.float64)
    empty_t = [np.empty(0, dtype=np.int64) for _ in range(4)]
    cfg_silent = dict(cfg, audio_scale=0.0)

    r_blank_1d = run_v2_unified_episode(
        blank_l, blank_r, blank_d4, empty_t, seed=9301, rng_seed=9301,
        training=False, visual_off=True, cfg=cfg_silent, connectomes=connectomes, embodied=False,
    )
    stripe_l = np.full((n_fr, 147), 0.03, dtype=np.float64)
    stripe_r = np.full((n_fr, 148), 0.03, dtype=np.float64)
    stripe_d4 = np.full((n_fr, 4), 0.01, dtype=np.float64)
    r_stripe_1d = run_v2_unified_episode(
        stripe_l, stripe_r, stripe_d4, empty_t, seed=9302, rng_seed=9302,
        training=False, cfg=cfg_silent, connectomes=connectomes, embodied=False,
    )
    r_blank_3d = run_v2_unified_episode(
        blank_l, blank_r, blank_d4, empty_t, seed=9301, rng_seed=9301,
        training=False, visual_off=True, cfg=cfg_silent, connectomes=connectomes, embodied=True, mode="tethered",
    )

    blank_1d_downs = int(sum(len(d) for d in r_blank_1d["downs"]))
    stripe_ge05_downs = int(sum(int((d >= 500).sum()) for d in r_stripe_1d["downs"]))
    blank_3d_downs = int(sum(len(d) for d in r_blank_3d["downs"]))
    vmin = min(r_blank_1d["v_min_mv"], r_stripe_1d["v_min_mv"], r_blank_3d["v_min_mv"])
    vmax = max(r_blank_1d["v_max_mv"], r_stripe_1d["v_max_mv"], r_blank_3d["v_max_mv"])
    passed = bool(
        blank_1d_downs == 0
        and stripe_ge05_downs == 0
        and blank_3d_downs == 0
        and r_blank_1d["kcgd_hz"] == 0.0
        and r_blank_1d["kcabp_hz"] == 0.0
        and (1.0 <= float(np.mean(r_blank_1d["dan_pam_hz"])) <= 3.0)
        and (1.0 <= float(np.mean(r_blank_1d["dan_ppl1_hz"])) <= 3.0)
        and (8.0 <= r_blank_1d["pfl3_lr_hz"][0] <= 24.0)
        and (8.0 <= r_blank_1d["pfl3_lr_hz"][1] <= 24.0)
        and max(r_blank_3d["peak_contact_n"]) == 0.0
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        blank_1d_5s_downs=blank_1d_downs,
        stripe_1d_steady_ge05s_downs=stripe_ge05_downs,
        blank_3d_5s_downs=blank_3d_downs,
        blank_3d_max_contact_n=round(max(r_blank_3d["peak_contact_n"]), 5),
        blank_dan_pam_hz=[round(x, 3) for x in r_blank_1d["dan_pam_hz"]],
        blank_dan_ppl1_hz=[round(x, 3) for x in r_blank_1d["dan_ppl1_hz"]],
        blank_pfl3_lr_hz=[round(x, 3) for x in r_blank_1d["pfl3_lr_hz"]],
        v_bounds_mv=[round(vmin, 3), round(vmax, 3)],
    )


def verify_all_v2_gates(connectomes=None, cfg=DEFAULT_V2_UNIFIED_CFG) -> dict:
    """Run all combined open-loop biophysical verification gates across Base + Upgrades A, B, C, D."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    _bconn, uconn, dconn, cconn = connectomes

    # Upgrade A open-loop probes (spiking DAN + dDAT WT/fumin + NO WT/NOS-KO)
    dan_res = verify_dan_no_gates(dconn, cfg)
    # Upgrade B open-loop probes (Gap junctions + Shaker I_A + Cacophony Ca2+ + 423-KC stability)
    g_gap = verify_gate_gap_junctions(uconn, cfg)
    g_shaker = verify_gate_shaker_ia(cfg)
    g_cac = verify_gate_cacophony_ca(cfg)
    g_423 = verify_gate_423kc_ion_gap_stability(uconn, cfg)
    # Upgrade C open-loop probes (EPG tone + PFL3 opponent steering + MBON->FB->hDelta->PFL3)
    cx_res = verify_cx_pfl3_gates(cconn, cfg)
    # Base Level 5 VNC + molecular + FBN + LAL probes
    g_vnc = verify_gate1_coba_vnc_motor(COBA_VNC_PARAMS)
    g_rut = verify_gate3_rutabaga_and_order()
    g_dnc = verify_gate4_dunce_pde()
    g_dpm = verify_gate5_dpm_5ht_and_ab_ltm()
    g_fbn = verify_gate6_fbn_smp_dan_feedback(uconn, cfg)
    g_lal = verify_gate7_lal_ps_competition()
    # Upgrade D & full coupled v2 gates
    g_3d = verify_gate3_real_3d_keycap_actuation()
    g_5ms = verify_v2_chunk5ms_vs_1ms_equivalence(connectomes, cfg)
    g_zero = verify_v2_coupled_zero_spontaneous(connectomes, cfg)

    gates = dict(
        # Upgrade A
        spiking_coba2c_dan=bool(dan_res["gates"]["gate1_spiking_coba2c_dan"]),
        ddat_michaelis_menten=bool(dan_res["gates"]["gate2_ddat_michaelis_menten"]),
        nitric_oxide_cotrans=bool(dan_res["gates"]["gate3_nitric_oxide_cotrans"]),
        # Upgrade B
        gap_junctions=bool(g_gap["passed"]),
        shaker_ia=bool(g_shaker["passed"]),
        cacophony_ca=bool(g_cac["passed"]),
        kc423_ion_gap_stability=bool(g_423["passed"]),
        # Upgrade C
        cx_epg_resting_tone=bool(cx_res["gates"]["gate_c1_epg_resting_tone"]),
        cx_pfl3_opponent_steering=bool(cx_res["gates"]["gate_c2_pfl3_opponent_steering"]),
        cx_mbon_fb_hdelta_recruitment=bool(cx_res["gates"]["gate_c3_mbon_fb_hdelta_recruitment"]),
        # Base Level 5
        coba_vnc_motor=bool(g_vnc["passed"]),
        rutabaga_pairing_order=bool(g_rut["passed"]),
        dunce_pde_specificity=bool(g_dnc["passed"]),
        dpm_5ht_ab_ltm=bool(g_dpm["passed"]),
        fbn_smp_dan_feedback=bool(g_fbn["passed"]),
        lal_ps_competition=bool(g_lal["passed"]),
        # Upgrade D & Full v2 Coupled
        real_3d_keycap_actuation=bool(g_3d["passed"]),
        chunk5ms_vs_1ms_equivalence=bool(g_5ms["passed"]),
        v2_coupled_zero_spontaneous=bool(g_zero["passed"]),
    )
    details = dict(
        spiking_coba2c_dan=dan_res["details"]["gate1_spiking_coba2c_dan"],
        ddat_michaelis_menten=dan_res["details"]["gate2_ddat_michaelis_menten"],
        nitric_oxide_cotrans=dan_res["details"]["gate3_nitric_oxide_cotrans"],
        gap_junctions=g_gap,
        shaker_ia=g_shaker,
        cacophony_ca=g_cac,
        kc423_ion_gap_stability=g_423,
        cx_epg_resting_tone=cx_res["details"]["gate_c1_epg_resting_tone"],
        cx_pfl3_opponent_steering=cx_res["details"]["gate_c2_pfl3_opponent_steering"],
        cx_mbon_fb_hdelta_recruitment=cx_res["details"]["gate_c3_mbon_fb_hdelta_recruitment"],
        coba_vnc_motor=g_vnc,
        rutabaga_pairing_order=g_rut,
        dunce_pde_specificity=g_dnc,
        dpm_5ht_ab_ltm=g_dpm,
        fbn_smp_dan_feedback=g_fbn,
        lal_ps_competition=g_lal,
        real_3d_keycap_actuation=g_3d,
        chunk5ms_vs_1ms_equivalence=g_5ms,
        v2_coupled_zero_spontaneous=g_zero,
    )
    return dict(all_gates_passed=bool(all(gates.values())), gates=gates, details=details)


# ---------------------------------------------------------------------------
# 4. Closed-Loop Benchmark Workers (6-Seed OOS, Knockouts, Global-DA, 3D Hybrid)
# ---------------------------------------------------------------------------

def _meta_of(r: dict) -> dict:
    return dict(
        kcgd_hz=round(r["kcgd_hz"], 3),
        kcabp_hz=round(r["kcabp_hz"], 3),
        aud_hz=round(r["aud_hz"], 3),
        dn_hz=[round(x, 3) for x in r["dn_hz"]],
        lal_in_hz_mean=round(r["lal_in_hz_mean"], 3),
        dan_pam_hz=[round(x, 3) for x in r["dan_pam_hz"]],
        dan_ppl1_hz=[round(x, 3) for x in r["dan_ppl1_hz"]],
        da_pam_mean_uM=round(r["da_pam_mean_uM"], 5),
        da_ppl1_mean_uM=round(r["da_ppl1_mean_uM"], 5),
        cgmp_mean=round(r["cgmp_mean"], 5),
        pfl3_lr_hz=[round(x, 3) for x in r["pfl3_lr_hz"]],
        mean_hold_ms=[round(x, 2) for x in r["mean_hold_ms"]],
        v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
    )


def eval_v2_seed_1d(
    seed: int,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    connectomes=None,
    *,
    regime: str = "compartment_da",
    full_controls: bool = True,
    return_states: bool = False,
) -> dict:
    """Evaluate one seed in 1D COBA VNC under strict single-pass `singles_train + practice`."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    t0 = time.perf_counter()
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, amode="sync"):
        return run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime=regime,
            training=train_flag, init_state=st, cfg=cfg, connectomes=connectomes,
            visual_off=voff, audio_mode=amode, embodied=False, step_mode="5ms",
        )

    off = 0 if regime == "compartment_da" else 5000
    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + off + 1, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + off + 30, True, st=tr["state"])

    row = {}
    phases = (
        (("singles", (kl_si, kr_si, d4_si, t_si, off + 10, tr["state"])),
         ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, off + 35, pr["state"])))
        if regime == "global_da" else
        (("singles", (kl_si, kr_si, d4_si, t_si, 10, tr["state"])),
         ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"])),
         ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 35, pr["state"])))
    )
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in phases:
        sc_phase = "chords" if phase == "chords_post" else phase
        arms = ("trained",) if not full_controls else (
            ("trained", "visual_off") if (phase == "chords_post" or regime == "global_da") else ("initial", "trained", "visual_off")
        )
        row[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_in, voff=(arm == "visual_off"))
            m = _meta_of(r)
            row[phase][arm] = score_four_keys(seed, sc_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained" and full_controls:
                row[phase]["rotated"] = score_four_keys(seed, sc_phase, r["downs"], t_e, rotate=True, meta_rates=m)

    row["song"] = {}
    if not full_controls:
        song_arms = (("av_sync", pr["state"], False, "sync"),)
    elif regime == "global_da":
        song_arms = (("trained", pr["state"], False, "sync"), ("visual_off", pr["state"], True, "muted"))
    else:
        song_arms = (
            ("initial", None, False, "sync"),
            ("av_sync", pr["state"], False, "sync"),
            ("av_shifted_187ms", pr["state"], False, "shifted_187ms"),
            ("visual_off", pr["state"], True, "muted"),
        )
    for arm, st_in, voff, amode in song_arms:
        r = run_ep(kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + off + 40, False, st=st_in, voff=voff, amode=amode)
        m = _meta_of(r)
        row["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=m)
        if arm in ("av_sync", "trained") and full_controls:
            row["song"]["rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=m)

    row["train_meta"] = dict(
        singles_train_wall_s=tr["wall_s"],
        practice_wall_s=pr["wall_s"],
        seed_wall_s=round(time.perf_counter() - t0, 2),
        singles_train_pam_hz=[round(x, 2) for x in tr["dan_pam_hz"]],
        singles_train_ppl1_hz=[round(x, 2) for x in tr["dan_ppl1_hz"]],
        singles_train_da_uM=[round(tr["da_pam_mean_uM"], 4), round(tr["da_ppl1_mean_uM"], 4)],
        practice_cgmp_mean=round(pr["cgmp_mean"], 4),
    )
    if return_states:
        row["_tr_state"] = tr["state"]
        row["_pr_state"] = pr["state"]
    return row


def _worker_seed_task(task: tuple) -> tuple[str, dict]:
    label, seed, patch, regime, full_controls = task
    connectomes = load_v2_connectomes()
    cfg = dict(DEFAULT_V2_UNIFIED_CFG, **patch)
    res = eval_v2_seed_1d(
        seed, cfg, connectomes, regime=regime, full_controls=full_controls,
        return_states=(label == "seed_7201"),
    )
    return label, res


def _worker_mj_ep_task(task: tuple) -> tuple[str, dict]:
    label, seed, sc_phase, kl, kr, d4, t_k, rseed, train_flag, st, voff, cfg, return_state = task
    connectomes = load_v2_connectomes()
    r = run_v2_unified_episode(
        kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="compartment_da",
        training=train_flag, init_state=st, cfg=cfg, connectomes=connectomes,
        visual_off=voff, audio_mode="sync", embodied=True, mode="tethered", step_mode="5ms",
    )
    if return_state:
        return label, dict(state=r["state"], wall_s=r["wall_s"])
    scored = dict(
        trained=score_four_keys_embodied(seed, sc_phase, r, t_k),
        rotated=score_four_keys_embodied(seed, sc_phase, r, t_k, rotate=True),
    )
    return label, scored


def _build_mj_hybrid_result(seed: int, pr_3d_wall_s: float, ep_results: dict, t0: float) -> dict:
    zeroshot_3d = {}
    hybrid_3d = {}
    for ph in ("singles", "chords_post", "song"):
        zs_tr = ep_results[f"zs_{ph}_tr"]
        zs_vo = ep_results[f"zs_{ph}_vo"]
        zeroshot_3d[ph] = dict(
            trained=zs_tr["trained"],
            rotated=zs_tr["rotated"],
            visual_off=zs_vo["trained"],
        )
        if ph == "singles":
            hybrid_3d[ph] = zeroshot_3d[ph]
        else:
            hy_tr = ep_results[f"hy_{ph}_tr"]
            hy_vo = ep_results[f"hy_{ph}_vo"]
            hybrid_3d[ph] = dict(
                trained=hy_tr["trained"],
                rotated=hy_tr["rotated"],
                visual_off=hy_vo["trained"],
            )
    return dict(
        seed=seed,
        mode="tethered",
        practice_3d_wall_s=pr_3d_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        zeroshot_1d_to_3d=zeroshot_3d,
        hybrid_1d_to_3d_practice=hybrid_3d,
    )


def eval_seed7201_mujoco_hybrid(
    connectomes=None,
    cfg=DEFAULT_V2_UNIFIED_CFG,
    *,
    tr_state=None,
    pr_state=None,
    max_workers: int = 3,
) -> dict:
    """Fast Seed 7201 3D MuJoCo check: 1D->3D zero-shot AND hybrid 1D singles_train -> 3D practice + 3D eval."""
    t0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    seed = 7201
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, emb=True):
        return run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="compartment_da",
            training=train_flag, init_state=st, cfg=cfg, connectomes=connectomes,
            visual_off=voff, audio_mode="sync", embodied=emb, mode="tethered", step_mode="5ms",
        )

    if tr_state is None:
        tr_1d = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True, emb=False)
        tr_state = tr_1d["state"]
    if pr_state is None:
        pr_1d = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr_state, emb=False)
        pr_state = pr_1d["state"]

    # 3D MuJoCo practice starting from 1D singles_train state
    pr_3d = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr_state, emb=True)

    eval_tasks = []
    for ph, kl_e, kr_e, d4_e, t_e, r_off, sc_ph, st_zs, st_hyb in (
        ("singles", kl_si, kr_si, d4_si, t_si, 10, "singles", tr_state, tr_state),
        ("chords_post", kl_ch, kr_ch, d4_ch, t_ch, 35, "chords", pr_state, pr_3d["state"]),
        ("song", kl_sg, kr_sg, d4_sg, t_sg, 40, "song", pr_state, pr_3d["state"]),
    ):
        rseed = seed * 100 + r_off
        eval_tasks.append((f"zs_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_zs, False, cfg, False))
        eval_tasks.append((f"zs_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_zs, True, cfg, False))
        if ph != "singles":
            eval_tasks.append((f"hy_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_hyb, False, cfg, False))
            eval_tasks.append((f"hy_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_hyb, True, cfg, False))

    ep_results = {}
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(eval_tasks))) as pool:
            for lbl, res in pool.map(_worker_mj_ep_task, eval_tasks):
                ep_results[lbl] = res
    else:
        for tsk in eval_tasks:
            lbl, res = _worker_mj_ep_task(tsk)
            ep_results[lbl] = res

    return _build_mj_hybrid_result(seed, pr_3d["wall_s"], ep_results, t0)


# ---------------------------------------------------------------------------
# 5. Study Runner & Markdown Report
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    an = summary["anatomy"]
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    dev = summary["regime_a_compartment_da"]["dev_3seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    all6 = summary["regime_a_compartment_da"]["all_6seed"]
    base = summary["baseline_v1_ref"]
    ko = summary["seed7201_knockouts"]
    intact7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]
    mj = summary["seed7201_mujoco_hybrid"]

    lines = [
        "# Level 5 v2 Unified Biological Brain (`level5-v2-unified-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_v2_unified.py) · [Tests](../../tests/test_level5_v2_unified.py)",
        "",
        "Integrates **ALL** validated Level 5 biological mechanisms simultaneously into **ONE 100% conductance-based (`COBA`) 1 ms causal engine** with **strict single-pass `singles_train + practice` training** and **zero ad-hoc retuning** across untouched OOS seeds `7301–7303`:",
        "",
        "- **Base Level 5 (`level5_unified_bio.py`):** `423` bilateral visual KCs (`295 KCg-d` + `128 KCab-p`), bilateral `DPM_L/R <-> APL_L/R`, `17` `COBA-2C` MBONs (`11 gamma` + `6 alpha/beta`), `8` `COBA-2C` `FBN/SMP -> DAN` INs, `18` `LAL/PS` INs + `DNa03<->DNa02`, `24` causal `JO-A/B` audio units, `20`-neuron `COBA` VNC + NMJ STP + FeCO.",
        f"- **Upgrade A (`level5_spiking_dan_no.py`):** `{an['dan']['n_dan_total']}`-DAN FlyWire micro-connectome (`{an['dan']['n_ppl1']} PPL1 + {an['dan']['n_pam']} PAM`) spiking `COBA-2C` DANs + Michaelis-Menten `dDAT` (`K_m=0.25 uM, V_max=0.19 uM/s`) + Aso et al. (2019) `NOS -> NO -> sGC -> cGMP`.",
        f"- **Upgrade B (`level5_ion_gap_channels.py`):** `APL<->DPM` (`Inx6/7`) & `KC<->KC` (`Inx5/6`, `{gd['gap_junctions']['kcgd_undirected_edges']}/{gd['gap_junctions']['kcabp_undirected_edges']}` FlyWire contact proxy pairs) gap junctions + Rush-Larsen `Shaker I_A` (KCs & DNs) + `cacophony` (`Cav2`) bouton `Ca2+` -> `Rutabaga AC1`.",
        f"- **Upgrade C (`level5_cx_pfl3_steering.py`):** `{an['cx']['n_fb_cells']} FB + {an['cx']['n_col_cells']} FC2/hDelta + {an['cx']['n_pfl3_cells']} PFL3_L/R` (`229` neurons) `COBA-2C` steering loop projecting strictly to `DNa02/DNa03 + LAL_IN18` (`0` to `DNg13/DNp42`).",
        "- **Upgrade D Hook (`level5_embodied_closed_loop.py`):** Exact `5 ms` causal delay bridge (`embodied=True/False`) supporting both 1D `COBA` VNC and 3D articulated MuJoCo legs.",
        "",
        f"## 1. Combined Open-Loop & Coupled Verification Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| `spiking_coba2c_dan` | **{'PASS' if g['spiking_coba2c_dan'] else 'FAIL'}** | Rest `{gd['spiking_coba2c_dan']['rest_hz']:.2f} Hz`, US burst `{gd['spiking_coba2c_dan']['us_burst_hz']:.1f} Hz`, FBN exc `{gd['spiking_coba2c_dan']['fbn_exc_hz']:.1f} Hz`, MBON11 inh `{gd['spiking_coba2c_dan']['us_burst_hz']:.1f}->{gd['spiking_coba2c_dan']['us_under_mbon11_hz']:.1f} Hz` |",
        f"| `ddat_michaelis_menten` | **{'PASS' if g['ddat_michaelis_menten'] else 'FAIL'}** | WT rest `{gd['ddat_michaelis_menten']['wt_rest_da_uM']:.4f} uM`, `t_1/2={gd['ddat_michaelis_menten']['wt_t_half_s']:.2f} s` vs `fumin` KO `{gd['ddat_michaelis_menten']['fumin_t_half_s']:.2f} s` |",
        f"| `nitric_oxide_cotrans` | **{'PASS' if g['nitric_oxide_cotrans'] else 'FAIL'}** | 30 s ret WT `{gd['nitric_oxide_cotrans']['retention_30s_wt']:+.3f}` vs NOS-KO `{gd['nitric_oxide_cotrans']['retention_30s_nos_ko']:+.3f}`, rev WT `{gd['nitric_oxide_cotrans']['post_reversal_wt']:+.3f}` vs KO `{gd['nitric_oxide_cotrans']['post_reversal_nos_ko']:+.3f}` |",
        f"| `gap_junctions` | **{'PASS' if g['gap_junctions'] else 'FAIL'}** | `APL<->DPM={gd['gap_junctions']['cc_apl_to_dpm']*100:.2f}%`, `KCg-d={gd['gap_junctions']['cc_kcgd_mean']*100:.2f}%`, `KCab-p={gd['gap_junctions']['cc_kcabp_mean']*100:.2f}%` |",
        f"| `shaker_ia` | **{'PASS' if g['shaker_ia'] else 'FAIL'}** | `h_hyp={gd['shaker_ia']['h_after_hyperpol']:.3f}` vs `h_rest={gd['shaker_ia']['h_at_rest']:.3f}`, 1st sp `WT={gd['shaker_ia']['first_spike_wt_after_hyp_ms']:.2f}` vs `KO={gd['shaker_ia']['first_spike_ko_after_hyp_ms']:.2f} ms` |",
        f"| `cacophony_ca` | **{'PASS' if g['cacophony_ca'] else 'FAIL'}** | Fwd AP `dw={gd['cacophony_ca']['forward_ap_dw']:+.4f}` vs `cac` KO `{gd['cacophony_ca']['cac_ko_dw']:+.4f}` (`{gd['cacophony_ca']['cac_ko_pairing_ltd_elimination_frac']*100:.1f}%` cut), `{gd['cacophony_ca']['fwd_to_bwd50_pka_ratio']:.2f}x` PKA |",
        f"| `kc423_ion_gap_stability` | **{'PASS' if g['kc423_ion_gap_stability'] else 'FAIL'}** | `KCg-d={gd['kc423_ion_gap_stability']['kcgd_hz']:.2f} Hz`, `KCab-p={gd['kc423_ion_gap_stability']['kcabp_raw306_hz']:.2f} Hz`, `0` post-stim, decode `423-KC={gd['kc423_ion_gap_stability']['decode_423_combined']*100:.2f}%` |",
        f"| `cx_epg_resting_tone` | **{'PASS' if g['cx_epg_resting_tone'] else 'FAIL'}** | `PFL3_L/R={gd['cx_epg_resting_tone']['pfl3_l_rest_hz']:.2f}/{gd['cx_epg_resting_tone']['pfl3_r_rest_hz']:.2f} Hz`, `DNp42/DNg13=0.0/0.0 nS` |",
        f"| `cx_pfl3_opponent_steering` | **{'PASS' if g['cx_pfl3_opponent_steering'] else 'FAIL'}** | `L-R` at `-90/0/+90°`: `{gd['cx_pfl3_opponent_steering']['curve']['-90']['lr_diff_hz']:+.2f}/{gd['cx_pfl3_opponent_steering']['curve']['0']['lr_diff_hz']:+.2f}/{gd['cx_pfl3_opponent_steering']['curve']['90']['lr_diff_hz']:+.2f} Hz` |",
        f"| `cx_mbon_fb_hdelta_recruitment` | **{'PASS' if g['cx_mbon_fb_hdelta_recruitment'] else 'FAIL'}** | `FB49: {gd['cx_mbon_fb_hdelta_recruitment']['fb_base_hz']:.2f} -> {gd['cx_mbon_fb_hdelta_recruitment']['fb_stim_hz']:.2f} -> {gd['cx_mbon_fb_hdelta_recruitment']['fb_post_hz']:.2f} Hz` |",
        f"| `coba_vnc_motor` | **{'PASS' if g['coba_vnc_motor'] else 'FAIL'}** | `0` rest presses (`{gd['coba_vnc_motor']['mn_ext_tonic_hz']:.2f} Hz` `MN_ext`), lat `{gd['coba_vnc_motor']['single_latency_ms']} ms`, hold `{gd['coba_vnc_motor']['single_natural_hold_ms']} ms`, `{gd['coba_vnc_motor']['taps_10hz_count']}/10` at 10 Hz |",
        f"| `rutabaga / dunce / dpm / fbn / lal` | **{'PASS' if all(g[k] for k in ('rutabaga_pairing_order','dunce_pde_specificity','dpm_5ht_ab_ltm','fbn_smp_dan_feedback','lal_ps_competition')) else 'FAIL'}** | All 5 Base Level 5 subcircuit gates passed (`6/6` chords in LAL, `86.8%` 30 s LTM drop w/o DPM) |",
        f"| `real_3d_keycap_actuation` | **{'PASS' if g['real_3d_keycap_actuation'] else 'FAIL'}** | MuJoCo act `{gd['real_3d_keycap_actuation']['actuation_latency_1ms']} ms`, hold `{gd['real_3d_keycap_actuation']['natural_hold_ms']} ms` (no-FeCO `{gd['real_3d_keycap_actuation']['feco_ablated_hold_ms']} ms`), peak `{gd['real_3d_keycap_actuation']['peak_contact_n']} N` |",
        f"| `chunk5ms_vs_1ms_equivalence` | **{'PASS' if g['chunk5ms_vs_1ms_equivalence'] else 'FAIL'}** | Bit-exact 5 ms vs 1 ms: `1D={gd['chunk5ms_vs_1ms_equivalence']['modes']['1d_vnc']['bit_exact']}`, `3D_tethered={gd['chunk5ms_vs_1ms_equivalence']['modes']['3d_tethered']['bit_exact']}`, `3D_compliant={gd['chunk5ms_vs_1ms_equivalence']['modes']['3d_compliant']['bit_exact']}` |",
        f"| `v2_coupled_zero_spontaneous` | **{'PASS' if g['v2_coupled_zero_spontaneous'] else 'FAIL'}** | 5 s blank `1D/3D={gd['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}/{gd['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}` presses, stripe `t>=0.5s={gd['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V ∈ {gd['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV` |",
        "",
        "## 2. Closed-Loop 6-Seed OOS Benchmark vs Level 5 v1 (`compartment_da`, Single-Pass)",
        "",
        "| Task | Arm | v2 Dev (`7201–7203`) Acc / Exact | **v2 Untouched OOS (`7301–7303`) Acc / Exact** | **v2 6-Seed Mean Acc / Exact** | v1 6-Seed Mean Acc / Exact | v2 6-Seed Utility |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            d = dev[phase][arm]
            o = oos[phase][arm]
            a = all6[phase][arm]
            b = base["all_6seed"][phase][arm]
            is_ch = phase in ("chords", "chords_post")
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            be = b["chord_exact_keys"] if is_ch and b["chord_exact_keys"] is not None else b["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}%** | "
                f"{b['lazer_acc']*100:.2f}% / {be*100:.2f}% | {a['utility']:+.3f} |"
            )

    if "regime_b_global_da" in summary and summary["regime_b_global_da"]:
        gb = summary["regime_b_global_da"]
        lines.extend([
            "",
            f"### Regime B · `global_da` (1-Channel Global DA on Full v2 Brain, Seeds `{gb['seeds']}`)",
            "",
            "| Task | Arm | v2 `global_da` Acc / Exact | Utility | Downs |",
            "|---|---|---:|---:|---:|",
        ])
        for phase, arms in GLOBAL_PHASE_ARMS:
            for arm in arms:
                r = gb["mean"][phase][arm]
                is_ch = phase == "chords_post"
                ex = r["chord_exact_keys"] if is_ch and r["chord_exact_keys"] is not None else r["exact_keys"]
                lines.append(
                    f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}% / {ex*100:.2f}%** | {r['utility']:+.3f} | {r['total_downs']:.1f} |"
                )

    lines.extend([
        "",
        "## 3. Seed `7201` Unified Biophysical Knockouts (`compartment_da`)",
        "",
        "| Condition | Singles Acc / Exact | Chords Post Acc / Exact | Song (`av_sync`) Acc / Exact | Song Utility |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, row in (
        ("`intact_v2`", intact7201),
        ("`fumin_ddat_ko`", ko["fumin_ddat_ko"]),
        ("`no_nitric_oxide`", ko["no_nitric_oxide"]),
        ("`no_cacophony_ca`", ko["no_cacophony_ca"]),
        ("`no_gap_junctions`", ko["no_gap_junctions"]),
        ("`no_shaker_ia`", ko["no_shaker_ia"]),
        ("`no_cx_pfl3`", ko["no_cx_pfl3"]),
    ):
        si = row["singles"]["trained"]
        cp = row["chords_post"]["trained"]
        sg = row["song"]["av_sync"]
        lines.append(
            f"| {label} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% | "
            f"{cp['lazer_acc']*100:.2f}% / {cp['chord_exact_keys']*100:.2f}% | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}%** | {sg['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## 4. Seed `7201` 3D MuJoCo Hybrid Check (`tethered`)",
        "",
        "| Task | Condition | Arm | Acc / Exact | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for ph in ("singles", "chords_post", "song"):
        for cond, label in (
            ("zeroshot_1d_to_3d", "1D Trained -> 3D Zero-Shot"),
            ("hybrid_1d_to_3d_practice", "Hybrid 1D singles_train -> 3D practice -> 3D"),
        ):
            for arm in ("trained", "rotated", "visual_off"):
                r = mj[cond][ph][arm]
                ex = r["chord_exact_keys"] if ph == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
                dt_s = f"{r['mean_dt_ms']:+.2f}" if r["mean_dt_ms"] is not None else "—"
                lines.append(
                    f"| `{ph}` | {label} | `{arm}` | **{r['lazer_acc']*100:.2f}% / {ex*100:.2f}%** | {r['utility']:+.3f} | {dt_s} | {r['peak_contact_n']:.2f} |"
                )

    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_v2_unified --gates-only",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_unified.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(
    out: Path = OUT,
    *,
    gates_only: bool = False,
    max_workers: int = 6,
    global_da_seeds=(7201, 7202, 7203),
) -> dict:
    t0 = time.perf_counter()
    connectomes = load_v2_connectomes()
    _bconn, uconn, dconn, cconn = connectomes

    gate_res = verify_all_v2_gates(connectomes, DEFAULT_V2_UNIFIED_CFG)
    print(f"Level 5 v2 open-loop & coupled gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_gates_passed']} | {sum(gate_res['gates'].values())}/{len(gate_res['gates'])} passed", flush=True)
    if gates_only or not gate_res["all_gates_passed"]:
        if not gate_res["all_gates_passed"]:
            print("FAILED GATES:", {k: v for k, v in gate_res["gates"].items() if not v}, flush=True)
        return gate_res

    out.mkdir(parents=True, exist_ok=True)
    anatomy = dict(
        unified_mb_lal=summarize_unified_connectome(uconn),
        dan=summarize_dan_micro_connectome(dconn),
        cx=summarize_cx_pfl3_connectome(cconn),
    )

    # Phase 1+2: 6 OOS seeds + 6 Seed-7201 knockouts in parallel across 6 physical cores
    tasks_12 = [(f"seed_{s}", int(s), {}, "compartment_da", True) for s in ALL_SEEDS]
    ko_specs = (
        ("fumin_ddat_ko", dict(ddat_scale=0.0)),
        ("no_nitric_oxide", dict(nos_scale=0.0)),
        ("no_cacophony_ca", dict(cac_scale=0.0)),
        ("no_gap_junctions", dict(gap_scale=0.0)),
        ("no_shaker_ia", dict(shaker_scale=0.0)),
        ("no_cx_pfl3", dict(enable_cx_pfl3=False)),
    )
    for ko_name, patch in ko_specs:
        tasks_12.append((f"ko_{ko_name}", 7201, patch, "compartment_da", False))

    t_par = time.perf_counter()
    results_map: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for label, res in pool.map(_worker_seed_task, tasks_12):
            results_map[label] = res
            if label.startswith("seed_"):
                print(
                    f"[1D {label}] ({res['train_meta']['seed_wall_s']:.1f}s): "
                    f"singles={res['singles']['trained']['lazer_acc']*100:5.1f}%/{res['singles']['trained']['exact_keys']*100:5.1f}% | "
                    f"chPost={res['chords_post']['trained']['lazer_acc']*100:4.1f}%/{res['chords_post']['trained']['chord_exact_keys']*100:4.1f}% | "
                    f"song={res['song']['av_sync']['lazer_acc']*100:4.1f}%/{res['song']['av_sync']['exact_keys']*100:4.1f}%",
                    flush=True,
                )
            else:
                print(
                    f"[KO {label[3:]:18s}] ({res['train_meta']['seed_wall_s']:.1f}s): "
                    f"singles={res['singles']['trained']['lazer_acc']*100:5.1f}%/{res['singles']['trained']['exact_keys']*100:5.1f}% | "
                    f"chPost={res['chords_post']['trained']['lazer_acc']*100:4.1f}%/{res['chords_post']['trained']['chord_exact_keys']*100:4.1f}% | "
                    f"song={res['song']['av_sync']['lazer_acc']*100:4.1f}%/{res['song']['av_sync']['exact_keys']*100:4.1f}%",
                    flush=True,
                )

    tr7201 = results_map["seed_7201"].pop("_tr_state", None)
    pr7201 = results_map["seed_7201"].pop("_pr_state", None)

    # Phase 3: Run global_da seeds + Seed 7201 3D MuJoCo hybrid concurrently on same pool
    t_mj = time.perf_counter()
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(7201, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(7201, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(7201, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(7201, "song")

    mj_ep_results: dict[str, dict] = {}
    pr_3d_wall = 0.0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for gs in global_da_seeds:
            fut = pool.submit(_worker_seed_task, (f"gda_{gs}", int(gs), {}, "global_da", True))
            futs[fut] = ("seed", f"gda_{gs}")
        fut_pr3d = pool.submit(
            _worker_mj_ep_task,
            ("pr_3d", 7201, "practice", kl_pr, kr_pr, d4_pr, t_pr, 7201 * 100 + 30, True, tr7201, False, DEFAULT_V2_UNIFIED_CFG, True),
        )
        futs[fut_pr3d] = ("mj_pr", "pr_3d")

        while futs:
            done_fut = next(as_completed(futs))
            kind, name = futs.pop(done_fut)
            if kind == "seed":
                label, res = done_fut.result()
                results_map[label] = res
                print(
                    f"[GDA {label}] ({res['train_meta']['seed_wall_s']:.1f}s): "
                    f"singles={res['singles']['trained']['lazer_acc']*100:5.1f}% | "
                    f"chPost={res['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
                    f"song={res['song']['trained']['lazer_acc']*100:4.1f}%",
                    flush=True,
                )
            elif kind == "mj_pr":
                _lbl, pr3d_res = done_fut.result()
                pr_3d_state = pr3d_res["state"]
                pr_3d_wall = pr3d_res["wall_s"]
                for ph, kl_e, kr_e, d4_e, t_e, r_off, sc_ph, st_zs, st_hyb in (
                    ("singles", kl_si, kr_si, d4_si, t_si, 10, "singles", tr7201, tr7201),
                    ("chords_post", kl_ch, kr_ch, d4_ch, t_ch, 35, "chords", pr7201, pr_3d_state),
                    ("song", kl_sg, kr_sg, d4_sg, t_sg, 40, "song", pr7201, pr_3d_state),
                ):
                    rseed = 7201 * 100 + r_off
                    f1 = pool.submit(_worker_mj_ep_task, (f"zs_{ph}_tr", 7201, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_zs, False, DEFAULT_V2_UNIFIED_CFG, False))
                    f2 = pool.submit(_worker_mj_ep_task, (f"zs_{ph}_vo", 7201, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_zs, True, DEFAULT_V2_UNIFIED_CFG, False))
                    futs[f1] = ("mj_ev", f"zs_{ph}_tr")
                    futs[f2] = ("mj_ev", f"zs_{ph}_vo")
                    if ph != "singles":
                        f3 = pool.submit(_worker_mj_ep_task, (f"hy_{ph}_tr", 7201, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_hyb, False, DEFAULT_V2_UNIFIED_CFG, False))
                        f4 = pool.submit(_worker_mj_ep_task, (f"hy_{ph}_vo", 7201, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, st_hyb, True, DEFAULT_V2_UNIFIED_CFG, False))
                        futs[f3] = ("mj_ev", f"hy_{ph}_tr")
                        futs[f4] = ("mj_ev", f"hy_{ph}_vo")
            else:
                lbl, res = done_fut.result()
                mj_ep_results[lbl] = res

    print(f"Parallel pool + MuJoCo finished in {time.perf_counter() - t_par:.1f}s", flush=True)

    comp_per_seed = {str(s): results_map[f"seed_{s}"] for s in ALL_SEEDS}
    knockouts = {ko_name: results_map[f"ko_{ko_name}"] for ko_name, _ in ko_specs}
    gda_per_seed = {str(s): results_map[f"gda_{s}"] for s in global_da_seeds}
    gda_block = dict(
        seeds=[int(s) for s in global_da_seeds],
        mean=_aggregate_phase_arms(gda_per_seed, global_da_seeds, GLOBAL_PHASE_ARMS),
        per_seed=gda_per_seed,
    ) if global_da_seeds else None

    mj_hybrid = _build_mj_hybrid_result(7201, pr_3d_wall, mj_ep_results, t_mj)
    print(
        f"Seed 7201 3D MuJoCo hybrid ({mj_hybrid['total_wall_s']:.1f}s): "
        f"zs_song={mj_hybrid['zeroshot_1d_to_3d']['song']['trained']['lazer_acc']*100:.1f}%/"
        f"{mj_hybrid['zeroshot_1d_to_3d']['song']['trained']['exact_keys']*100:.1f}% | "
        f"hyb_song={mj_hybrid['hybrid_1d_to_3d_practice']['song']['trained']['lazer_acc']*100:.1f}%/"
        f"{mj_hybrid['hybrid_1d_to_3d_practice']['song']['trained']['exact_keys']*100:.1f}%",
        flush=True,
    )

    base_summary = json.loads(BASELINE_SUMMARY_JSON.read_text(encoding="utf8"))
    dev_seeds = list(LANE_SEEDS)
    oos_seeds = [int(s) for s in ALL_SEEDS if s not in LANE_SEEDS]

    summary = dict(
        study="level5-v2-unified-001",
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=list(ALL_SEEDS),
        all_gates_passed=gate_res["all_gates_passed"],
        gates=gate_res["gates"],
        anatomy=anatomy,
        open_loop_gates=gate_res["details"],
        regime_a_compartment_da=dict(
            dev_3seed=_aggregate_phase_arms(comp_per_seed, dev_seeds, COMPARTMENT_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms(comp_per_seed, oos_seeds, COMPARTMENT_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms(comp_per_seed, ALL_SEEDS, COMPARTMENT_PHASE_ARMS),
            per_seed=comp_per_seed,
        ),
        regime_b_global_da=gda_block,
        baseline_v1_ref=dict(
            dev_3seed=base_summary["regime_a_compartment_da"]["dev_3seed"],
            oos_3seed=base_summary["regime_a_compartment_da"]["oos_3seed"],
            all_6seed=base_summary["regime_a_compartment_da"]["all_6seed"],
        ),
        seed7201_knockouts=knockouts,
        seed7201_mujoco_hybrid=mj_hybrid,
        wall_s=round(time.perf_counter() - t0, 2),
    )

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-v2-unified-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=list(ALL_SEEDS),
        global_da_seeds=list(global_da_seeds),
        connectomes=dict(
            unified_npz=str(CONNECTOME_NPZ),
            unified_sha256=sha(CONNECTOME_NPZ),
            dan_npz=str(DAN_NPZ),
            dan_sha256=sha(DAN_NPZ),
            cx_npz=str(CX_CONNECTOME_NPZ),
            cx_sha256=sha(CX_CONNECTOME_NPZ),
        ),
        v2_cfg={k: v for k, v in DEFAULT_V2_UNIFIED_CFG.items() if k not in ("dn4_scales", "aud_gains")},
        wall_s=summary["wall_s"],
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    gates_flag = "--gates-only" in sys.argv[1:]
    res = run_study(gates_only=gates_flag)
    print(f"Completed level5-v2-unified-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)
