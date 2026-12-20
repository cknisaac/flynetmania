"""Spaced-Repetition Multi-Pass Training for Level 5 v2 Unified Biological Brain (`level5-v2-trained-001`).

Implements causal multi-pass spaced-repetition training strictly on `singles_train` and
`practice` (zero test-split leakage) using Level 5 v2's 100% conductance-based (`COBA`)
1 ms spiking engine (`synapses/level5_v2_unified.py`), coupled with biophysical
inter-session rest & consolidation (`rest_consolidation_step`):

  - During rest intervals (`60-120 s`), Michaelis-Menten `dDAT` clears residual phasic
    DA back to resting tone (`~0.104 uM`), `NOS -> NO -> sGC -> cGMP` relaxes (`tau=18 s`),
    `Dop1R1` desensitization & `Ca2+/CaM/cAMP/PKA` relax cleanly below threshold, and
    `DPM` 5-HT activity consolidates labile `w_fast` traces into stable `alpha/beta` &
    `gamma` LTM (`w_slow`) under exact `level5_v2_unified` ODE dynamics.
  - Regime A (`compartment_da`): 8-pass spaced schedule (`7 x [singles_train -> rest ->
    practice -> rest] + singles_train -> rest`) with developmental/spaced plasticity-rate
    annealing `(8.0, 6.5, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)` locked from Dev (`7201-7203`)
    and evaluated with ZERO retuning on untouched OOS (`7301-7303`).
  - Regime B (`global_da`): 6-pass spaced schedule (`6 x [singles_train -> rest ->
    practice -> rest]`) with annealed `gda_rate` & `gda_damped_eta_h_syn` across all 6 seeds.
  - Saves compact trained weights (`trained_v2_weights.npz`) and runs Seed `7201` 3D
    MuJoCo zero-shot, 3D MuJoCo hybrid practice calibration, and `MANC v1.2.3` + 3D
    MuJoCo zero-shot transfer via `MancEmbodiedBody`.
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

from behavior.analysis import audit
from behavior.records import replay_score
from behavior.screens import sha, write
from . import jon_audio
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from .bio_fly_bilateral import RIGHT_MBON_TAU_CONS_S, RIGHT_MBON_W_SLOW_MIX
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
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
    SF_VD_LAL,
    SF_VD_M20,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VS_LAL,
    SF_VS_M20,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
    score_four_keys_embodied,
)
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import (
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
from .level5_v2_unified import (
    CX_CONNECTOME_NPZ,
    DEFAULT_V2_UNIFIED_CFG,
    N_V2_SCALARS_F,
    N_V2_SCALARS_I,
    _meta_of,
    _v2_brain_frame_forward_5ms,
    _v2_brain_frame_plasticity_5ms,
    load_v2_connectomes,
    run_v2_unified_episode,
)
from .manc_embodied_fly import MancEmbodiedBody, _score_embodied
from .manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, MANC_VNC_PARAMS, compute_selective_ensemble_readout, load_manc_v12_connectome
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-v2-trained-001")
SINGLE_PASS_SUMMARY_JSON = Path("results/level5-v2-unified-001/summary.json")
WEIGHTS_NPZ = OUT / "trained_v2_weights.npz"

TRAIN_SPLITS = ("singles_train", "practice")
EVAL_SPLITS = ("singles", "chords", "song")

# Locked schedules determined strictly on Dev (7201-7203) before touching OOS (7301-7303)
REGIME_A_SCHEDULE = dict(
    n_passes=8,
    rate_schedule=(8.0, 6.5, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5),
    end_on="singles_train",  # 7 x [singles_train -> rest -> practice -> rest] + Pass 8 singles_train -> rest
    eval_passes=(1, 2, 4, 6, 8),
    rest=dict(rest_s=120.0, dpm_5ht_rest=0.55, rest_anchor_scale=0.80, rest_homeo_scale=1.0),
)

REGIME_B_SCHEDULE = dict(
    n_passes=6,
    rate_schedule=(12.0, 9.5, 7.5, 5.5, 4.0, 3.0),
    eta_h_schedule=(0.0020, 0.0015, 0.0011, 0.0008, 0.0006, 0.0004),
    end_on="practice",  # 6 x [singles_train -> rest -> practice -> rest]
    eval_passes=(1, 2, 4, 6),
    rest=dict(rest_s=60.0, dpm_5ht_rest=0.50, rest_anchor_scale=1.0, rest_homeo_scale=1.0),
)

STATE_NAMES = (
    "kc_wpf_l", "kc_wnf_l", "kc_wps_l", "kc_wns_l",
    "kc_wpf_r", "kc_wnf_r", "kc_wps_r", "kc_wns_r",
    "kc_wpf_a", "kc_wnf_a", "kc_wps_a", "kc_wns_a",
    "aud_wpf_l", "aud_wnf_l", "aud_wps_l", "aud_wns_l",
    "aud_wpf_r", "aud_wnf_r", "aud_wps_r", "aud_wns_r",
    "aud_wpf_a", "aud_wnf_a", "aud_wps_a", "aud_wns_a",
    "h_l", "h_r", "h_ab",
)


# ---------------------------------------------------------------------------
# 1. Biophysical Inter-Trial Rest & Consolidation
# ---------------------------------------------------------------------------

def rest_consolidation_step(
    state: tuple[np.ndarray, ...],
    bconn: dict,
    uconn: dict,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    *,
    rest_s: float = 120.0,
    dpm_5ht_rest: float = 0.55,
    rest_anchor_scale: float = 0.80,
    rest_homeo_scale: float = 1.0,
    is_global: bool = False,
) -> tuple[np.ndarray, ...]:
    """Integrate Level 5 v2's exact resting DPM 5-HT consolidation & homeostatic ODEs.

    During an inter-session rest interval of `rest_s` seconds with zero visual/audio
    stimuli:
      - `dDAT` Michaelis-Menten clearance relaxes phasic DA back to resting tone (~0.104 uM),
      - `NOS -> NO -> sGC -> cGMP` relaxes to 0 (`tau_cgmp = 18 s`),
      - `Dop1R1` desensitization, `Ca2+/CaM`, and `cAMP/PKA` relax below `theta_pka`,
      - `DPM` 5-HT tone (`dpm_5ht_rest`) consolidates `w_fast -> w_slow` across all
        `gamma` and `alpha/beta` synapses via `qc = exp(-dt * g_5ht / tau_cons)`.
    """
    copied = [np.array(x, dtype=np.float64, copy=True) for x in state]
    (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    ) = copied

    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    k_5ht = float(cfg["k_5ht"])
    leak = float(cfg["dpm_cons_leak"])
    g_5ht = leak + (1.0 - leak) * (dpm_5ht_rest / (dpm_5ht_rest + k_5ht) if dpm_5ht_rest > 0.0 else 0.0)
    anc_g = (float(cfg["gda_ltm_anchor_rate"]) if is_global else float(cfg["ltm_anchor_rate"])) * rest_anchor_scale
    anc_ab = float(cfg["ltm_anchor_rate_ab"]) * rest_anchor_scale
    hom = (float(cfg["gda_homeo_rate"]) if is_global else float(cfg["homeo_rate"])) * rest_homeo_scale

    n_steps = max(1, int(round(rest_s / 0.05)))
    dt = float(rest_s) / float(n_steps)

    def _evolve_pair(wf: np.ndarray, ws: np.ndarray, mask: np.ndarray | None, tau_vec, anc_rate: float) -> None:
        for idx in range(len(tau_vec)):
            qc = math.exp(-dt * g_5ht / float(tau_vec[idx]))
            wfi = wf[idx]
            wsi = ws[idx]
            for _ in range(n_steps):
                wfi = wfi + dt * (hom * (w_mid - wfi) + anc_rate * (wsi - wfi))
                np.clip(wfi, 0.0, w_max, out=wfi)
                wsi = qc * wsi + (1.0 - qc) * wfi
            if mask is not None:
                wf[idx] = wfi * mask[idx]
                ws[idx] = wsi * mask[idx]
            else:
                wf[idx] = wfi
                ws[idx] = wsi

    bin_l = bconn["bin_l"]
    bin_r = bconn["bin_r"]
    bin_ab = uconn["bin_ab"]

    _evolve_pair(wpf_l, wps_l, bin_l, GAMMA_TAU_CONS_S, anc_g)
    _evolve_pair(wnf_l, wns_l, bin_l, GAMMA_TAU_CONS_S, anc_g)
    _evolve_pair(wpf_r, wps_r, bin_r, RIGHT_MBON_TAU_CONS_S, anc_g)
    _evolve_pair(wnf_r, wns_r, bin_r, RIGHT_MBON_TAU_CONS_S, anc_g)
    _evolve_pair(wpf_a, wps_a, bin_ab, AB_TAU_CONS_S, anc_ab)
    _evolve_pair(wnf_a, wns_a, bin_ab, AB_TAU_CONS_S, anc_ab)

    _evolve_pair(awpf_l, awps_l, None, GAMMA_TAU_CONS_S, anc_g)
    _evolve_pair(awnf_l, awns_l, None, GAMMA_TAU_CONS_S, anc_g)
    _evolve_pair(awpf_r, awps_r, None, RIGHT_MBON_TAU_CONS_S, anc_g)
    _evolve_pair(awnf_r, awns_r, None, RIGHT_MBON_TAU_CONS_S, anc_g)
    _evolve_pair(awpf_a, awps_a, None, AB_TAU_CONS_S, anc_ab)
    _evolve_pair(awnf_a, awns_a, None, AB_TAU_CONS_S, anc_ab)

    return tuple(copied)


# ---------------------------------------------------------------------------
# 2. Scoring, Weight Serialization, & 1 ms DN Extractor for MANC Transfer
# ---------------------------------------------------------------------------

def score_1d_with_timing(seed: int, phase: str, res: dict, targets_per_key, *, rotate: bool = False) -> dict:
    """Compute OD9 4-key metrics, mean signed timing offset (`mean_dt_ms`), and neural rates."""
    meta = _meta_of(res)
    row = score_four_keys(seed, phase, res["downs"], targets_per_key, rotate=rotate, meta_rates=meta)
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


def save_trained_weights_npz(
    path: Path,
    comp_states: dict[int, tuple[np.ndarray, ...]],
    gda_states: dict[int, tuple[np.ndarray, ...]] | None = None,
) -> Path:
    """Save compact float32/float64 synaptic weight states for all seeds (< 10 MB)."""
    payload: dict[str, np.ndarray] = {}
    payload["seeds"] = np.array(sorted(comp_states.keys()), dtype=np.int64)
    payload["state_names"] = np.array(STATE_NAMES)
    for seed, st in comp_states.items():
        for name, arr in zip(STATE_NAMES, st):
            payload[f"s{int(seed)}_{name}"] = np.asarray(arr, dtype=np.float32)
    if gda_states:
        payload["gda_seeds"] = np.array(sorted(gda_states.keys()), dtype=np.int64)
        for seed, st in gda_states.items():
            for name, arr in zip(STATE_NAMES, st):
                payload[f"gda_s{int(seed)}_{name}"] = np.asarray(arr, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_trained_weights_npz(
    path: Path = WEIGHTS_NPZ,
    seed: int = 7201,
    regime: str = "compartment_da",
) -> tuple[np.ndarray, ...]:
    """Load a seed's trained 27-tuple synaptic state as float64 ready for `run_v2_unified_episode`."""
    prefix = f"gda_s{int(seed)}_" if regime == "global_da" else f"s{int(seed)}_"
    with np.load(path, allow_pickle=False) as z:
        return tuple(np.asarray(z[f"{prefix}{name}"], dtype=np.float64) for name in STATE_NAMES)


@njit(cache=True)
def _eval_v2_1d_record_dn_compiled(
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
    is_global_da,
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
    dn_spikes_5x4, switch_val, sf_arr, si_arr, dn_spikes_1ms_out,
):
    """Bit-exact 1D eval loop recording 1 ms DN spikes for downstream MANC/3D replay."""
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
            aud_gains, is_global_da, 0.0,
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
        base = f * 5
        for s_i in range(5):
            for k in range(4):
                dn_spikes_1ms_out[base + s_i, k] = int(dn_spikes_5x4[s_i, k] > 0.5)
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
            is_global_da, 0.0,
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


def extract_v2_eval_dn_spikes(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    init_state,
    connectomes,
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    regime: str = "compartment_da",
    visual_off: bool = False,
    audio_mode: str = "sync",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract bit-exact 1 ms DN spikes `(n_frames*5, 4)` from trained Level 5 v2 brain."""
    bconn, uconn, dconn, cconn = connectomes
    is_global = regime == "global_da"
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
    dn_spikes_1ms_out = np.zeros((dur_ms, 4), dtype=np.int8)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0; sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l; sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    kcabp_scale = float(cfg["kcabp_scale"])
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])
    _eval_v2_1d_record_dn_compiled(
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
        aud_gains, t_flat, starts, is_global,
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
        dn_spikes_5x4, switch_val, sf_arr, si_arr, dn_spikes_1ms_out,
    )
    downs_list = [downs[k, : n_down[k]].copy() for k in range(4)]
    for k in range(4):
        ups_k = ups[k, : n_up[k]].copy()
        if pressed[k] == 1:
            ups_k = np.append(ups_k, n * 5)
        verify_switch_events(downs_list[k], ups_k, min_rel)
    return dn_spikes_1ms_out, downs_list


# ---------------------------------------------------------------------------
# 3. Spaced-Repetition Training & Evaluation Worker
# ---------------------------------------------------------------------------

def _eval_full_controls_1d(
    seed: int,
    state: tuple[np.ndarray, ...],
    pass1_tr_state: tuple[np.ndarray, ...],
    cfg: dict,
    connectomes,
    regime: str,
) -> dict:
    """Evaluate final trained state across all held-out tasks & negative controls."""
    is_global = regime == "global_da"
    off = 5000 if is_global else 0
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def _run(kl, kr, d4, t_k, r_off, st_in, voff=False, amode="sync"):
        return run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=seed * 100 + off + r_off,
            regime=regime, training=False, init_state=st_in, cfg=cfg,
            connectomes=connectomes, visual_off=voff, audio_mode=amode, embodied=False,
        )

    out: dict = {}
    phase_specs = (
        (("singles", "singles", kl_si, kr_si, d4_si, t_si, 10, state),
         ("chords_post", "chords", kl_ch, kr_ch, d4_ch, t_ch, 35, state))
        if is_global else
        (("singles", "singles", kl_si, kr_si, d4_si, t_si, 10, state),
         ("chords", "chords", kl_ch, kr_ch, d4_ch, t_ch, 20, pass1_tr_state),
         ("chords_post", "chords", kl_ch, kr_ch, d4_ch, t_ch, 35, state))
    )
    for phase, sc_phase, kl_e, kr_e, d4_e, t_e, r_off, st_tr in phase_specs:
        arms = ("trained", "visual_off") if (phase == "chords_post" or is_global) else ("initial", "trained", "visual_off")
        out[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = _run(kl_e, kr_e, d4_e, t_e, r_off, st_in, voff=(arm == "visual_off"))
            out[phase][arm] = score_1d_with_timing(seed, sc_phase, r, t_e)
            if arm == "trained":
                out[phase]["rotated"] = score_1d_with_timing(seed, sc_phase, r, t_e, rotate=True)

    out["song"] = {}
    song_arms = (
        (("trained", state, False, "sync"), ("visual_off", state, True, "muted"))
        if is_global else
        (("initial", None, False, "sync"),
         ("av_sync", state, False, "sync"),
         ("av_shifted_187ms", state, False, "shifted_187ms"),
         ("visual_off", state, True, "muted"))
    )
    for arm, st_in, voff, amode in song_arms:
        r = _run(kl_sg, kr_sg, d4_sg, t_sg, 40, st_in, voff=voff, amode=amode)
        out["song"][arm] = score_1d_with_timing(seed, "song", r, t_sg)
        if arm in ("av_sync", "trained"):
            out["song"]["rotated"] = score_1d_with_timing(seed, "song", r, t_sg, rotate=True)
    return out


def _eval_curve_point_1d(seed: int, state: tuple[np.ndarray, ...], cfg: dict, connectomes, regime: str) -> dict:
    """Evaluate a pass checkpoint on held-out `singles`, `chords_post`, and `song` (trained + rotated)."""
    is_global = regime == "global_da"
    off = 5000 if is_global else 0
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")
    song_key = "trained" if is_global else "av_sync"
    pt: dict = {}
    for ph, sc_ph, kl, kr, d4, t_k, r_off, arm_k in (
        ("singles", "singles", kl_si, kr_si, d4_si, t_si, 10, "trained"),
        ("chords_post", "chords", kl_ch, kr_ch, d4_ch, t_ch, 35, "trained"),
        ("song", "song", kl_sg, kr_sg, d4_sg, t_sg, 40, song_key),
    ):
        r = run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=seed * 100 + off + r_off,
            regime=regime, training=False, init_state=state, cfg=cfg,
            connectomes=connectomes, visual_off=False, audio_mode="sync", embodied=False,
        )
        pt[ph] = {
            arm_k: score_1d_with_timing(seed, sc_ph, r, t_k),
            "rotated": score_1d_with_timing(seed, sc_ph, r, t_k, rotate=True),
        }
    return pt


def train_spaced_seed(
    seed: int,
    *,
    regime: str = "compartment_da",
    schedule: dict | None = None,
    connectomes=None,
) -> dict:
    """Train one seed via spaced repetition strictly on `singles_train` and `practice`."""
    t0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    is_global = regime == "global_da"
    if schedule is None:
        schedule = REGIME_B_SCHEDULE if is_global else REGIME_A_SCHEDULE

    n_passes = int(schedule["n_passes"])
    rate_sched = schedule["rate_schedule"]
    eta_sched = schedule.get("eta_h_schedule")
    end_on = schedule["end_on"]
    eval_passes = set(schedule["eval_passes"])
    rest_kw = dict(schedule["rest"])
    off = 5000 if is_global else 0

    # Strict train/test split: ONLY load training splits here
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")

    st = None
    pass1_tr_state = None
    learning_curve = []

    for p in range(1, n_passes + 1):
        patch = {"gda_rate" if is_global else "rate": float(rate_sched[min(p - 1, len(rate_sched) - 1)])}
        if is_global and eta_sched is not None:
            patch["gda_damped_eta_h_syn"] = float(eta_sched[min(p - 1, len(eta_sched) - 1)])
        cfg_p = dict(DEFAULT_V2_UNIFIED_CFG, **patch)

        tr = run_v2_unified_episode(
            kl_st, kr_st, d4_st, t_st, seed=seed, rng_seed=seed * 100 + off + p * 10 + 1,
            regime=regime, training=True, init_state=st, cfg=cfg_p, connectomes=connectomes,
        )
        st = rest_consolidation_step(tr["state"], bconn, uconn, cfg_p, is_global=is_global, **rest_kw)
        if p == 1:
            pass1_tr_state = st

        run_pr_this_pass = (p < n_passes) or (end_on == "practice")
        if run_pr_this_pass:
            pr = run_v2_unified_episode(
                kl_pr, kr_pr, d4_pr, t_pr, seed=seed, rng_seed=seed * 100 + off + p * 10 + 5,
                regime=regime, training=True, init_state=st, cfg=cfg_p, connectomes=connectomes,
            )
            st = rest_consolidation_step(pr["state"], bconn, uconn, cfg_p, is_global=is_global, **rest_kw)

        if p in eval_passes and p < n_passes:
            pt = _eval_curve_point_1d(seed, st, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)
            learning_curve.append(dict(pass_num=p, metrics=pt, wall_s=round(time.perf_counter() - t0, 1)))

    # Final full evaluation with negative controls (`initial`, `rotated`, `visual_off`, `av_shifted_187ms`)
    final_eval = _eval_full_controls_1d(seed, st, pass1_tr_state, DEFAULT_V2_UNIFIED_CFG, connectomes, regime)
    song_key = "trained" if is_global else "av_sync"
    learning_curve.append(dict(
        pass_num=n_passes,
        metrics={
            "singles": {"trained": final_eval["singles"]["trained"], "rotated": final_eval["singles"]["rotated"]},
            "chords_post": {"trained": final_eval["chords_post"]["trained"], "rotated": final_eval["chords_post"]["rotated"]},
            "song": {song_key: final_eval["song"][song_key], "rotated": final_eval["song"]["rotated"]},
        },
        wall_s=round(time.perf_counter() - t0, 1),
    ))
    final_eval["learning_curve"] = learning_curve
    final_eval["train_meta"] = dict(
        regime=regime,
        n_passes=n_passes,
        end_on=end_on,
        seed_wall_s=round(time.perf_counter() - t0, 2),
    )
    return dict(seed=int(seed), regime=regime, eval=final_eval, final_state=st)


def _worker_spaced_seed(task: tuple[int, str]) -> tuple[int, str, dict]:
    seed, regime = task
    connectomes = load_v2_connectomes()
    res = train_spaced_seed(int(seed), regime=regime, connectomes=connectomes)
    si = res["eval"]["singles"]["trained"]
    ch = res["eval"]["chords_post"]["trained"]
    sg_k = "trained" if regime == "global_da" else "av_sync"
    sg = res["eval"]["song"][sg_k]
    print(
        f"[{regime[:4].upper()} seed_{seed}] ({res['eval']['train_meta']['seed_wall_s']:.1f}s) "
        f"si={si['lazer_acc']*100:5.2f}/{si['exact_keys']*100:5.2f} | "
        f"chPost={ch['lazer_acc']*100:5.2f}/{ch['chord_exact_keys']*100:5.2f} | "
        f"song={sg['lazer_acc']*100:5.2f}/{sg['exact_keys']*100:5.2f}",
        flush=True,
    )
    return int(seed), regime, res


# ---------------------------------------------------------------------------
# 4. Seed 7201 3D MuJoCo Hybrid Calibration + Zero-Shot + MANC v1.2.3 Transfer
# ---------------------------------------------------------------------------

def _worker_mj_and_manc_task(task: tuple) -> tuple[str, dict]:
    kind = task[0]
    if kind == "mj_ep":
        _, label, seed, sc_phase, kl, kr, d4, t_k, rseed, train_flag, st, voff, return_state = task
        connectomes = load_v2_connectomes()
        r = run_v2_unified_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="compartment_da",
            training=train_flag, init_state=st, cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=connectomes,
            visual_off=voff, audio_mode="sync", embodied=True, mode="tethered", step_mode="5ms",
        )
        if return_state:
            return label, dict(state=r["state"], wall_s=r["wall_s"])
        return label, dict(
            trained=score_four_keys_embodied(seed, sc_phase, r, t_k),
            rotated=score_four_keys_embodied(seed, sc_phase, r, t_k, rotate=True),
        )
    elif kind == "manc_ep":
        _, label, seed, sc_phase, kl, kr, d4, t_k, rseed, st, voff = task
        connectomes = load_v2_connectomes()
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)
        dn_1ms, _downs_1d = extract_v2_eval_dn_spikes(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, init_state=st,
            connectomes=connectomes, cfg=DEFAULT_V2_UNIFIED_CFG, regime="compartment_da",
            visual_off=voff, audio_mode="muted" if voff else "sync",
        )
        body = MancEmbodiedBody(conn=mconn, mode="tethered", readout_w=ro_sel)
        n_frames = len(dn_1ms) // 5
        t_m0 = time.perf_counter()
        for f in range(n_frames):
            body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
        wall_m = time.perf_counter() - t_m0
        m_res = body.get_metrics()
        m_res["ms_per_sim_s"] = round((wall_m * 1000.0) / max(len(dn_1ms) * 0.001, 1e-6), 2)
        return label, dict(
            trained=_score_embodied(seed, sc_phase, m_res, t_k),
            rotated=_score_embodied(seed, sc_phase, m_res, t_k, rotate=True),
        )
    raise ValueError(f"Unknown task kind {kind!r}")


def eval_seed7201_embodied_and_manc(
    spaced_state_7201: tuple[np.ndarray, ...],
    *,
    max_workers: int = 4,
) -> dict:
    """Evaluate Seed 7201 spaced-trained state on 3D MuJoCo zero-shot, 3D hybrid practice, and MANC v1.2.3."""
    t0 = time.perf_counter()
    seed = 7201
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    # Step 1: Run 3D MuJoCo practice calibration from 1D spaced-trained state
    _, pr_3d = _worker_mj_and_manc_task((
        "mj_ep", "pr_3d", seed, "practice", kl_pr, kr_pr, d4_pr, t_pr,
        seed * 100 + 30, True, spaced_state_7201, False, True,
    ))
    connectomes = load_v2_connectomes()
    bconn, uconn, _, _ = connectomes
    hyb_state = rest_consolidation_step(
        pr_3d["state"], bconn, uconn, DEFAULT_V2_UNIFIED_CFG,
        is_global=False, **REGIME_A_SCHEDULE["rest"],
    )

    tasks = []
    for ph, sc_ph, kl_e, kr_e, d4_e, t_e, r_off in (
        ("singles", "singles", kl_si, kr_si, d4_si, t_si, 10),
        ("chords_post", "chords", kl_ch, kr_ch, d4_ch, t_ch, 35),
        ("song", "song", kl_sg, kr_sg, d4_sg, t_sg, 40),
    ):
        rseed = seed * 100 + r_off
        tasks.append(("mj_ep", f"zs3d_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, spaced_state_7201, False, False))
        tasks.append(("mj_ep", f"zs3d_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, spaced_state_7201, True, False))
        tasks.append(("mj_ep", f"hy3d_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, hyb_state, False, False))
        tasks.append(("mj_ep", f"hy3d_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, False, hyb_state, True, False))
        tasks.append(("manc_ep", f"manc_{ph}_tr", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, spaced_state_7201, False))
        tasks.append(("manc_ep", f"manc_{ph}_vo", seed, sc_ph, kl_e, kr_e, d4_e, t_e, rseed, spaced_state_7201, True))

    ep_results = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as pool:
        for lbl, res in pool.map(_worker_mj_and_manc_task, tasks):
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
        mode="tethered",
        practice_3d_wall_s=pr_3d["wall_s"],
        total_wall_s=round(time.perf_counter() - t0, 2),
        zeroshot_1d_to_3d=_pack("zs3d"),
        hybrid_1d_to_3d_practice=_pack("hy3d"),
        manc_v123_3d_zeroshot=_pack("manc"),
    )


# ---------------------------------------------------------------------------
# 5. Report Rendering & Full Study Runner
# ---------------------------------------------------------------------------

def _aggregate_phase_arms_with_dt(per_seed: dict, seeds, phase_arms) -> dict:
    agg = _aggregate_phase_arms(per_seed, seeds, phase_arms)
    for phase, arms in phase_arms:
        for arm in arms:
            dts = [
                per_seed[str(int(s))][phase][arm].get("mean_dt_ms")
                for s in seeds
                if per_seed[str(int(s))][phase][arm].get("mean_dt_ms") is not None
            ]
            agg[phase][arm]["mean_dt_ms"] = round(float(np.mean(dts)), 2) if dts else None
    return agg


def _aggregate_learning_curves(per_seed: dict, seeds, phase_arms) -> list[dict]:
    n_pts = len(per_seed[str(int(seeds[0]))]["learning_curve"])
    agg_curve = []
    for idx in range(n_pts):
        p_num = per_seed[str(int(seeds[0]))]["learning_curve"][idx]["pass_num"]
        per_seed_pt = {
            str(int(s)): per_seed[str(int(s))]["learning_curve"][idx]["metrics"]
            for s in seeds
        }
        agg_curve.append(dict(
            pass_num=p_num,
            mean=_aggregate_phase_arms_with_dt(per_seed_pt, seeds, phase_arms),
        ))
    return agg_curve


def render_readme(summary: dict) -> str:
    dev = summary["regime_a_compartment_da"]["dev_3seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    all6 = summary["regime_a_compartment_da"]["all_6seed"]
    sp_ref = summary["single_pass_v2_ref"]
    gb_dev = summary["regime_b_global_da"]["dev_3seed"]
    gb_oos = summary["regime_b_global_da"]["oos_3seed"]
    gb_all6 = summary["regime_b_global_da"]["all_6seed"]
    gb_sp = summary["single_pass_v2_global_da_ref"]
    mj = summary["seed7201_embodied_transfer"]

    lines = [
        "# Level 5 v2 Spaced-Repetition Training Campaign (`level5-v2-trained-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](trained_v2_weights.npz) · [Implementation](../../synapses/level5_v2_spaced_training.py) · [Tests](../../tests/test_level5_v2_spaced_training.py)",
        "",
        "Full-compute multi-pass spaced-repetition training of the flagship 100% conductance-based (`COBA`, 1 ms) Level 5 v2 biological brain (`synapses/level5_v2_unified.py`) strictly on `singles_train` and `practice` (zero test-split leakage), with biophysical inter-session rest consolidation (`rest_consolidation_step`: `dDAT` clearance, `NOS/NO/cGMP` decay, `Dop1R1/cAMP/PKA` reset, and `DPM` 5-HT `w_fast -> w_slow` LTM transfer).",
        "",
        "- **Schedule locked on Dev (`7201–7203`) with ZERO retuning on untouched OOS (`7301–7303`)**:",
        f"  - **Regime A (`compartment_da`):** `{REGIME_A_SCHEDULE['n_passes']}`-pass spaced schedule (`7 x [singles_train -> rest -> practice -> rest] + singles_train -> rest`), annealed `rate = {list(REGIME_A_SCHEDULE['rate_schedule'])}`.",
        f"  - **Regime B (`global_da`, 1-channel DA, zero per-key wires & zero hand-WTA):** `{REGIME_B_SCHEDULE['n_passes']}`-pass spaced schedule (`6 x [singles_train -> rest -> practice -> rest]`), annealed `gda_rate = {list(REGIME_B_SCHEDULE['rate_schedule'])}`.",
        "",
        "## 1. Regime A (`compartment_da`) 6-Seed Spaced-Trained vs Single-Pass Baseline",
        "",
        "| Task | Arm | Spaced Dev (`7201–7203`) Acc / Exact | **Spaced Untouched OOS (`7301–7303`) Acc / Exact** | **Spaced 6-Seed Acc / Exact** | Single-Pass 6-Seed Acc / Exact | 6-Seed Gain (`Acc` / `Exact`) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            d = dev[phase][arm]
            o = oos[phase][arm]
            a = all6[phase][arm]
            b = sp_ref["all_6seed"][phase][arm]
            is_ch = phase in ("chords", "chords_post")
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            be = b["chord_exact_keys"] if is_ch and b["chord_exact_keys"] is not None else b["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}%** | "
                f"{b['lazer_acc']*100:.2f}% / {be*100:.2f}% | "
                f"{(a['lazer_acc']-b['lazer_acc'])*100:+.2f}% / {(ae-be)*100:+.2f}% |"
            )

    lines.extend([
        "",
        "### Regime A Pass-by-Pass 6-Seed Learning Curve (`all_6seed`)",
        "",
        "| Pass | `singles` Acc / Exact (rot) | `chords_post` Acc / Exact (rot) | `song` Acc / Exact (rot) |",
        "|---:|---:|---:|---:|",
    ])
    for pt in summary["regime_a_compartment_da"]["learning_curve_6seed"]:
        m = pt["mean"]
        si, sir = m["singles"]["trained"], m["singles"]["rotated"]
        ch, chr_ = m["chords_post"]["trained"], m["chords_post"]["rotated"]
        sg, sgr = m["song"]["av_sync"], m["song"]["rotated"]
        lines.append(
            f"| {pt['pass_num']} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% ({sir['lazer_acc']*100:.1f}%) | "
            f"{ch['lazer_acc']*100:.2f}% / {ch['chord_exact_keys']*100:.2f}% ({chr_['lazer_acc']*100:.1f}%) | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}%** ({sgr['lazer_acc']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "## 2. Regime B (`global_da`, 1-Channel Animal-Level DA) 6-Seed Spaced vs Single-Pass",
        "",
        "| Task | Arm | Spaced Dev (`7201–7203`) Acc / Exact | **Spaced Untouched OOS (`7301–7303`) Acc / Exact** | **Spaced 6-Seed Acc / Exact** | Single-Pass Dev (`7201–7203`) Acc / Exact |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for phase, arms in GLOBAL_PHASE_ARMS:
        for arm in arms:
            d = gb_dev[phase][arm]
            o = gb_oos[phase][arm]
            a = gb_all6[phase][arm]
            b = gb_sp[phase][arm]
            is_ch = phase == "chords_post"
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            be = b["chord_exact_keys"] if is_ch and b["chord_exact_keys"] is not None else b["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}%** | "
                f"{b['lazer_acc']*100:.2f}% / {be*100:.2f}% |"
            )

    lines.extend([
        "",
        "### Regime B Pass-by-Pass 6-Seed Learning Curve (`all_6seed`)",
        "",
        "| Pass | `singles` Acc / Exact (rot) | `chords_post` Acc / Exact (rot) | `song` Acc / Exact (rot) |",
        "|---:|---:|---:|---:|",
    ])
    for pt in summary["regime_b_global_da"]["learning_curve_6seed"]:
        m = pt["mean"]
        si, sir = m["singles"]["trained"], m["singles"]["rotated"]
        ch, chr_ = m["chords_post"]["trained"], m["chords_post"]["rotated"]
        sg, sgr = m["song"]["trained"], m["song"]["rotated"]
        lines.append(
            f"| {pt['pass_num']} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% ({sir['lazer_acc']*100:.1f}%) | "
            f"{ch['lazer_acc']*100:.2f}% / {ch['chord_exact_keys']*100:.2f}% ({chr_['lazer_acc']*100:.1f}%) | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}%** ({sgr['lazer_acc']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "## 3. Seed `7201` 3D MuJoCo Embodied & `MANC v1.2.3` Transfer (`tethered`)",
        "",
        "| Task | Condition | Arm | Acc / Exact | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for ph in ("singles", "chords_post", "song"):
        for cond, label in (
            ("zeroshot_1d_to_3d", "1D Spaced -> 3D Zero-Shot"),
            ("hybrid_1d_to_3d_practice", "1D Spaced -> 3D Practice -> 3D"),
            ("manc_v123_3d_zeroshot", "1D Spaced -> MANC v1.2.3 + 3D Zero-Shot"),
        ):
            for arm in ("trained", "rotated", "visual_off"):
                r = mj[cond][ph][arm]
                ex = r["chord_exact_keys"] if ph == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
                dt_s = f"{r['mean_dt_ms']:+.2f}" if r.get("mean_dt_ms") is not None else "—"
                lines.append(
                    f"| `{ph}` | {label} | `{arm}` | **{r['lazer_acc']*100:.2f}% / {ex*100:.2f}%** | {r['utility']:+.3f} | {dt_s} | {r['peak_contact_n']:.2f} |"
                )

    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_spaced_training.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, *, max_workers: int = 4) -> dict:
    """Run the full-compute 6-seed Regime A + Regime B spaced-repetition campaign & embodied transfer."""
    if max_workers > 4:
        raise ValueError(f"CPU budget requires max_workers <= 4, got {max_workers}")
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)

    tasks = [(int(s), "compartment_da") for s in ALL_SEEDS] + [(int(s), "global_da") for s in ALL_SEEDS]
    comp_per_seed: dict[str, dict] = {}
    comp_states: dict[int, tuple[np.ndarray, ...]] = {}
    gda_per_seed: dict[str, dict] = {}
    gda_states: dict[int, tuple[np.ndarray, ...]] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for seed, regime, res in pool.map(_worker_spaced_seed, tasks):
            if regime == "compartment_da":
                comp_per_seed[str(seed)] = res["eval"]
                comp_states[seed] = res["final_state"]
            else:
                gda_per_seed[str(seed)] = res["eval"]
                gda_states[seed] = res["final_state"]

    weights_path = save_trained_weights_npz(out / "trained_v2_weights.npz", comp_states, gda_states)
    mj_transfer = eval_seed7201_embodied_and_manc(comp_states[7201], max_workers=max_workers)

    sp_summary = json.loads(SINGLE_PASS_SUMMARY_JSON.read_text(encoding="utf8"))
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

    summary = dict(
        study="level5-v2-trained-001",
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=list(ALL_SEEDS),
        train_splits=list(TRAIN_SPLITS),
        eval_splits=list(EVAL_SPLITS),
        schedules=dict(compartment_da=REGIME_A_SCHEDULE, global_da=REGIME_B_SCHEDULE),
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        regime_a_compartment_da=dict(
            dev_3seed=_aggregate_phase_arms_with_dt(comp_per_seed, dev_seeds, COMPARTMENT_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms_with_dt(comp_per_seed, oos_seeds, COMPARTMENT_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms_with_dt(comp_per_seed, ALL_SEEDS, COMPARTMENT_PHASE_ARMS),
            learning_curve_dev=_aggregate_learning_curves(comp_per_seed, dev_seeds, comp_curve_arms),
            learning_curve_oos=_aggregate_learning_curves(comp_per_seed, oos_seeds, comp_curve_arms),
            learning_curve_6seed=_aggregate_learning_curves(comp_per_seed, ALL_SEEDS, comp_curve_arms),
            per_seed=comp_per_seed,
        ),
        regime_b_global_da=dict(
            seeds=list(ALL_SEEDS),
            dev_3seed=_aggregate_phase_arms_with_dt(gda_per_seed, dev_seeds, GLOBAL_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms_with_dt(gda_per_seed, oos_seeds, GLOBAL_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms_with_dt(gda_per_seed, ALL_SEEDS, GLOBAL_PHASE_ARMS),
            learning_curve_dev=_aggregate_learning_curves(gda_per_seed, dev_seeds, gda_curve_arms),
            learning_curve_oos=_aggregate_learning_curves(gda_per_seed, oos_seeds, gda_curve_arms),
            learning_curve_6seed=_aggregate_learning_curves(gda_per_seed, ALL_SEEDS, gda_curve_arms),
            per_seed=gda_per_seed,
        ),
        single_pass_v2_ref=dict(
            dev_3seed=sp_summary["regime_a_compartment_da"]["dev_3seed"],
            oos_3seed=sp_summary["regime_a_compartment_da"]["oos_3seed"],
            all_6seed=sp_summary["regime_a_compartment_da"]["all_6seed"],
        ),
        single_pass_v2_global_da_ref=sp_summary["regime_b_global_da"]["mean"],
        seed7201_embodied_transfer=mj_transfer,
        wall_s=round(time.perf_counter() - t0, 2),
    )

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-v2-trained-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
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
    res = run_study(max_workers=4)
    print(f"Completed level5-v2-trained-001 in {res['wall_s']:.1f}s", flush=True)
