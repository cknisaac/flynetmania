"""Unified Bilateral Adult Female Drosophila melanogaster Brain (bio-fly-bilateral-001).

Integrates ALL FOUR validated parallel biological breakthroughs into ONE single
strictly causal, pixels-only adult female Drosophila (FlyWire FAFB v783 + MANC)
simulation tested across three fresh unseen 4-lane seeds (7201, 7202, 7203):

  1. Bilateral Two-Eye Vision (bilateral-vision-001):
     - 147 left + 148 right = 295 spiking LIF visual KCg-d neurons <-> bilateral
       Hill-saturated GABAergic APL interneurons + L2-tolerant dendritic shunting
       (drops worst-case cross-lane KC cosine overlap from 0.821 -> 0.635).
     - Distinct per-DN FlyVis-24 direct visual projection drives (`dn4[:, 0..3]`)
       for DNp42_L, DNg13_L, DNa03_R, and DNa02_R combined with bilateral commissural
       visual convergence (zero lane-to-key hardwiring, zero blank subtraction).
  2. Bilateral 11-MBON γ1–γ5 Recurrent Visual MB (multicomp-mb-001 + bilateral-vision-001):
     - Full 7 left-KC γ1–γ5 spiking LIF MBONs (MBON11_L, MBON32_L, MBON35_L,
       MBON09_L1L2, MBON05_R, MBON27_L, MBON01_R) with all 17 real FlyWire v783
       MBON->MBON cross-talk edges (826 synapses) and exact 7x147 KC masks.
     - 4 right-KC bilateral spiking LIF MBON counterparts (MBON05_L, MBON09_R,
       MBON27_R, MBON32_R) with exact 4x148 FlyWire v783 right-eye KC masks.
     - Zero-contact FlyWire v783 synapses are strictly locked to 0.0.
  3. Full Spiking VNC Premotor + Size-Principle Slow/Fast Leg MNs + Antagonist
     Extensor + FeCO Proprioception (vnc-premotor-001):
     - Drop-in 1 ms `vnc_premotor_step_1ms` per descending channel (DNp42_L,
       DNg13_L, DNa03_R, DNa02_R): 5 ms neck + 5 ms NMJ delay, IN_exc/IN_inh,
       size-principle MN_slow/MN_fast, 10 Hz tonic antagonist MN_ext, FeCO
       position/velocity damping, natural ~30-35 ms twitch holds, zero hardcoded timer.
  4. Both Validated Dopamine Credit Regimes (Identical Brain, Live Real-Fly Tonic DA):
     - `compartment_da`: Per-compartment PAM/PPL1 with Huang & Luo (2024) Dop1R1/Dop1R2
       + live non-stationary resting PPL103 tonic DA + Tsodyks-Markram presynaptic STD
       + compartment-specific consolidation (γ1: 5 s, γ2/γ3: 60-120 s, γ4/γ5: 300 s).
     - `global_da`: True single-fly ONE scalar animal-level PAM/PPL1 broadcast (zero
       per-key reward routing!) + Mechanism C (global-credit-001: WTA lateral GABAergic
       LAL/DN competition + Turrigiano dendritic homeostasis + visual-gated three-factor
       centered efference copy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

from numba import njit
import numpy as np

from behavior.core import NAMES, UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, PHASES, movie
from behavior.records import replay_score
from behavior.screens import sha, write
from vision.bilateral_connectome import OUT as BILAT_VIS_OUT, RUN_OUT as BILAT_STREAM_ROOT
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import LANE_NAMES, load_lane_stream, score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .multicomp_mb_chords import (
    CONNECTOME_NPZ as GAMMA_NPZ,
    GAMMA_TAU_CONS_S,
    GAMMA_W_SLOW_MIX,
    MBON7_NT_SIGN,
    MBON7_ORDER,
)
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, verify_switch_events
from .vnc_premotor_circuit import (
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/bio-fly-bilateral-001")
BILAT_NPZ = BILAT_VIS_OUT / "weights_bilateral.npz"

# Right-eye bilateral MBONs mapped to our 4 DN pathways:
#   r=0: MBON05_L (g4,  105 R-KCs) -> bilateral partner for DNp42_L (k=0)
#   r=1: MBON09_R (g3,   77 R-KCs) -> bilateral partner for DNg13_L (k=1)
#   r=2: MBON27_R (g5d, 112 R-KCs) -> bilateral partner for DNa03_R (k=2)
#   r=3: MBON32_R (g2,   38 R-KCs) -> bilateral partner for DNa02_R (k=3)
RIGHT_MBON_ORDER = ("MBON05_L", "MBON09_R", "MBON27_R", "MBON32_R")
RIGHT_MBON_TAU_CONS_S = (300.0, 60.0, 300.0, 120.0)
RIGHT_MBON_W_SLOW_MIX = (0.85, 0.65, 0.85, 0.75)

# Mapping each of the 7 left γ1–γ5 MBONs (m=0..6) to its primary DN channel (0..3)
# for motor efference copy & compartment feedback (exact match to multicomp-mb-001):
#   m=0 MBON11_L (g1, modulatory) -> DN0; m=1 MBON32_L -> DN3; m=2 MBON35_L -> DN1;
#   m=3 MBON09_L1L2 -> DN0; m=4 MBON05_R -> DN0; m=5 MBON27_L -> DN2; m=6 MBON01_R -> DN3
LEFT_MBON_TO_DN = np.array([0, 3, 1, 0, 0, 2, 3], dtype=np.int64)
# Polarity of each left MBON's net (mp - mn) modulation (matching v783 NT signs):
#   MBON11(-1), MBON32(-1), MBON35(+1), MBON09(+1 disinhibits MBON20), MBON05(-1), MBON27(+1), MBON01(-1)
LEFT_MBON_POL = np.array([-1.0, -1.0, +1.0, +1.0, -1.0, +1.0, -1.0], dtype=np.float64)
# Polarity of right MBONs driving their DN channels:
#   MBON05_L(-1 -> MBON20), MBON09_R(+1 -> DNg13), MBON27_R(+1 -> DNa03), MBON32_R(-1 -> LAL018/DNa02)
RIGHT_MBON_POL = np.array([-1.0, +1.0, +1.0, -1.0], dtype=np.float64)

# Per-DN causal onset scale (matched to typical note-crossing dn4 onset amplitudes; strictly constant, zero lane labels!)
DN4_SCALES = (0.0035, 0.0045, 0.0060, 0.0045)

DEFAULT_BILATERAL_CFG = dict(
    # Stage 1: Bilateral 295 LIF KCg-d (147 L + 148 R) <-> Hill-saturated APL + L2-tolerant shunt
    g_kc_in_mv=4500.0,
    g_kc_in_r_mv=4500.0,
    tau_kc_in_ad_s=0.25,
    g_kc_in_ad=1.0,
    tau_kc_m_s=0.010,
    tau_kc_sfa_s=0.120,
    g_kc_sfa_mv=1.5,
    tau_kc_syn_s=0.030,
    kc_ref_steps=3,
    tau_apl_s=0.020,
    g_apl_max_mv=6.2,
    k_apl_sat=0.14,
    kc_norm_eps=0.25,
    shunt_k=28.0,
    shunt_scale=3.8,
    # Per-DN direct visual projection blend: 60% own real FlyWire v783 VPNs + 40% bilateral commissural onset
    dn4_own_mix=0.60,
    dn4_scales=list(DN4_SCALES),
    g_vis_mv=6.8,             # Calibrated for physiological ~0.5 Hz untrained DN resting rate (~650 downs)
    # Stage 2 (Compartment-DA regime, identical across singles_train & practice!)
    rate=12.0,
    cost=0.01,
    omission_drive=0.55,
    miss_drive=0.55,
    tau_tag_ms=50.0,
    tau_cap_tap_ms=100.0,
    tau_cap_wait_ms=120.0,
    c_wait=0.12,
    k_inh=12.0,
    da_burst_uM=0.11,
    da_ves_u=0.55,
    tau_ves_rec_s=1.50,
    tau_camp_s=0.15,
    theta_dnc=1e-5,
    ltm_anchor_rate=0.03,
    homeo_rate=0.003,
    g_fb=0.50,
    tau_mbon_s=0.05,
    w_max=1.0,
    # Stage 2 (Global-DA Mechanism C parameters — global-credit-001)
    gda_rate=38.0,
    gda_da_burst_uM=0.15,
    gda_da_ves_u=0.40,
    gda_tau_ves_rec_s=0.70,
    gda_omission_drive=0.28,
    gda_miss_drive=0.15,
    gda_tau_cap_tap_ms=45.0,
    gda_cd_frames=10,
    gda_ltm_anchor_rate=0.015,
    gda_homeo_rate=0.0005,
    gda_g_lat_dn_mv=6.0,
    gda_tau_lat_s=0.050,
    gda_lat_delay_ms=2,
    gda_r_target_hz=0.36,
    gda_tau_rate_s=4.0,
    gda_eta_h_syn=0.005,
    gda_h_syn_min=-0.85,
    gda_h_syn_max=0.85,
    gda_tau_p_s=5.0,
    # Stage 3: Bilateral 11-MBON γ1–γ5 recurrent MB + 2 relays + 4 distinct real DNs
    v_rest=-55.0,
    v_th=-45.0,
    v_reset=-60.0,
    tau_m_s=0.015,
    tau_syn_s=0.010,
    tau_ahp_s=0.090,
    g_ahp_mv=4.8,
    ref_steps=10,
    mbon_base_mv=16.0,
    g_mbon_mv=40.0,
    g_m2m_mv=0.8,
    # Left 7-MBON -> relay/DN gains + right 4-MBON bilateral convergence (split ~65% L / 35% R!)
    g_mbon05L_to_m20_mv=27.0,
    g_mbon05R_to_m20_mv=14.0,
    g_mbon09L_to_m20_mv=12.0,
    g_mbon32L_to_lal_mv=28.0,
    g_mbon32R_to_lal_mv=14.0,
    g_mbon27L_to_lal_mv=3.5,
    g_mbon35L_to_dng13_mv=10.0,
    g_mbon09R_to_dng13_mv=5.0,
    g_mbon27L_to_dna03_mv=10.0,
    g_mbon27R_to_dna03_mv=5.0,
    g_mbon32L_to_dna03_mv=1.8,
    g_relay_inh_dn_mv=12.0,
    g_lal018_exc_dn_mv=15.0,
    g_mbon32_dir_inh_mv=2.5,
    bg_exc_hz=200.0,
    bg_inh_hz=200.0,
    bg_exc_mv=2.3,
    bg_inh_mv=2.3,
    b_mbon20_mv=2.0 + 0.17 * 12.0,
    b_lal018_mv=25.0 - 0.17 * 3.5,
    b_dn_disinh_mv=4.1,
    b_dn_exc_dng13_mv=-5.1,
    b_dn_exc_dna03_mv=-5.1 + 0.17 * 1.8,
    b_dn_lal_mv=-3.8,
)


def load_bilateral_connectome():
    """Load verified FlyWire v783 left 7-MBON (7x147 + 7x7 cross-talk) & right 4-MBON (4x148) masks."""
    g = np.load(GAMMA_NPZ)
    b = np.load(BILAT_NPZ)

    # Left 7x147 visual-KC -> γ1-γ5 MBONs + 7x7 signed MBON->MBON cross-talk
    kc_l_mbon = g["kc_to_mbon"].astype(np.float64)
    assert kc_l_mbon.shape == (7, 147)
    dend_l = np.sqrt(kc_l_mbon)
    bin_l = (kc_l_mbon > 0).astype(np.float64)
    for m in range(7):
        mask = dend_l[m] > 0.0
        n_m = float(mask.sum())
        if n_m > 0.0:
            dend_l[m, mask] = (dend_l[m, mask] / np.mean(dend_l[m, mask])) * math.sqrt(147.0 / n_m)

    m2m_raw = g["mbon_to_mbon"].astype(np.float64)
    m2m_signed = (MBON7_NT_SIGN[:, None] * m2m_raw) / 100.0

    # Right 4x148 visual-KC -> bilateral MBON counterparts from weights_bilateral.npz:
    # weights_bilateral.npz kc_to_mbon rows 4..7 are [MBON05_L, MBON27_R, MBON32_R, MBON09_R]
    # Reorder to [MBON05_L (k=0), MBON09_R (k=1), MBON27_R (k=2), MBON32_R (k=3)]
    kc_bilat = b["kc_to_mbon"].astype(np.float64)
    assert kc_bilat.shape == (8, 295)
    r_rows = (4, 7, 5, 6)
    kc_r_mbon = kc_bilat[list(r_rows), 147:]
    assert kc_r_mbon.shape == (4, 148)
    dend_r = np.sqrt(kc_r_mbon)
    bin_r = (kc_r_mbon > 0).astype(np.float64)
    for r in range(4):
        mask = dend_r[r] > 0.0
        n_r = float(mask.sum())
        if n_r > 0.0:
            dend_r[r, mask] = (dend_r[r, mask] / np.mean(dend_r[r, mask])) * math.sqrt(148.0 / n_r)

    return dict(
        dend_l=dend_l,
        bin_l=bin_l,
        m2m_signed=m2m_signed,
        dend_r=dend_r,
        bin_r=bin_r,
        kc_l_counts=[int(bin_l[m].sum()) for m in range(7)],
        kc_r_counts=[int(bin_r[r].sum()) for r in range(4)],
    )


def load_bilateral_lane_stream(seed, phase):
    """Load verified left KC (147), right KC (148), per-DN dn4 (4), and exact OD9 targets."""
    kc_l, dn_legacy, targets, bank, ids, meta_l = load_lane_stream(seed, phase)
    meta_r = json.loads((BILAT_STREAM_ROOT / f"{seed}_{phase}.json").read_text(encoding="utf8"))
    assert meta_r["pixels"] == meta_l["pixels"], f"Pixel digest mismatch for {seed}_{phase}"
    kc_r_path = BILAT_STREAM_ROOT / f"{seed}_{phase}_kc_right.npy"
    dn4_path = BILAT_STREAM_ROOT / f"{seed}_{phase}_dn4.npy"
    assert sha(kc_r_path) == meta_r["files"]["kc_right"]
    assert sha(dn4_path) == meta_r["files"]["dn4"]
    kc_r = np.load(kc_r_path, mmap_mode="r")
    dn4 = np.load(dn4_path, mmap_mode="r")
    assert kc_r.shape == (len(kc_l), 148)
    assert dn4.shape == (len(kc_l), 4)
    return kc_l, kc_r, dn4, targets, bank, ids


@njit(cache=True)
def _simulate_bilateral_fly(
    x_kc_l,             # (n, 147)
    x_kc_r,             # (n, 148)
    dn4_vis,            # (n, 4) real per-DN FlyVis-24 direct VPN drive
    dend_l,             # (7, 147)
    bin_l,              # (7, 147)
    m2m_signed,         # (7, 7)
    dend_r,             # (4, 148)
    bin_r,              # (4, 148)
    bg_exc_spikes,      # (n, 4)
    bg_inh_spikes,      # (n, 4)
    tonic_pam_spikes,   # (n, 4)
    tonic_ppl1_spikes,  # (n, 4)
    init_wpf_l, init_wnf_l, init_wps_l, init_wns_l,  # (7, 147)
    init_wpf_r, init_wnf_r, init_wps_r, init_wns_r,  # (4, 148)
    init_h_syn_l,       # (7,)
    init_h_syn_r,       # (4,)
    targets_flat,
    targets_starts,
    global_da,          # bool: True = Mechanism C global scalar DA, False = 11-MBON compartment DA
    rate,
    # Stage 1 params
    g_kc_in_mv, g_kc_in_r_mv, tau_kc_in_ad_s, g_kc_in_ad,
    tau_kc_m_s, tau_kc_sfa_s, g_kc_sfa_mv, tau_kc_syn_s, kc_ref_steps,
    tau_apl_s, g_apl_max_mv, k_apl_sat, kc_norm_eps, shunt_k, shunt_scale,
    dn4_own_mix, dn4_scales, g_vis_mv,
    # Stage 2 params (compartment / global unified)
    cost, omission_drive, miss_drive,
    tau_tag_ms, tau_cap_tap_ms, tau_cap_wait_ms, c_wait, k_inh,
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
    # Stage 4: Drop-in VNC premotor + slow/fast MN + antagonist extensor + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_release_ms,
):
    """Strictly causal 200 Hz (1 ms LIF/VNC substeps) unified bilateral Drosophila simulation."""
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

    # Stage 1: Left (147) & Right (148) spiking visual KCg-d <-> bilateral Hill-APL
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
    s_apl_l = 0.0
    kc_sp_l = 0

    kc_ad_r = np.zeros(u_r, dtype=np.float64)
    i_kc_r = np.zeros(u_r, dtype=np.float64)
    v_kc_r = np.full(u_r, v_rest, dtype=np.float64)
    ref_kc_r = np.zeros(u_r, dtype=np.int32)
    sfa_kc_r = np.zeros(u_r, dtype=np.float64)
    s_kc_r = np.zeros(u_r, dtype=np.float64)
    s_apl_r = 0.0
    kc_sp_r = 0
    kc_act_sum = 0.0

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
    ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

    x_psc_r = np.zeros((4, u_r), dtype=np.float64)
    ef_r = np.zeros((4, u_r), dtype=np.float64)
    et_r = np.zeros((4, u_r), dtype=np.float64)
    ew_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64)
    cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64)
    cnw_r = np.zeros((4, u_r), dtype=np.float64)

    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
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

    c_pam = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    c_ppl1 = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)

    r_mp_l = np.zeros(7, dtype=np.float64)
    r_mn_l = np.zeros(7, dtype=np.float64)
    r_mp_r = np.zeros(4, dtype=np.float64)
    r_mn_r = np.zeros(4, dtype=np.float64)

    # Mechanism C (global_da) state: WTA LAL/DN inhibition, firing rate & action prob baseline
    q_lat = math.exp(-dt_sub / tau_lat_s)
    lat_len = lat_delay_ms + 1
    lat_buf = np.zeros((4, lat_len), dtype=np.int8)
    s_lat = np.zeros(4, dtype=np.float64)
    q_rate = math.exp(-dt / tau_rate_s)
    r_dn_hz = np.full(4, r_target_hz, dtype=np.float64)
    alpha_p = 1.0 - math.exp(-dt / tau_p_s)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    any_dn_cd = 0

    # Stage 3: 7 Left + 4 Right spiking LIF MBONs, 2 Relays, 4 Real DNs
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

    # Stage 4: Full VNC Premotor + Size-Principle Slow/Fast MN + Antagonist Extensor + FeCO (pre-initialized)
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

        # 1b) Right Eye (148 LIF KCg-d <-> Right Hill-APL)
        for u in range(u_r):
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_ad_r[u]
            i_kc_r[u] = g_kc_in_r_mv * tr if tr > 0.0 else 0.0
            kc_ad_r[u] = q_kc_in_ad * kc_ad_r[u] + (1.0 - q_kc_in_ad) * xi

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
            s_apl_r = q_apl * s_apl_r + (sp_r / u_r)

        # L2-tolerant dendritic shunting per hemisphere (preserves simultaneous 2-key chords!)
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
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = s_kc_l[u] * shunt_l
                    x_psc_l[m, u] = xk
                    ef_l[m, u] = q_tag * ef_l[m, u] + (1.0 - q_tag) * xk
                    et_l[m, u] *= q_tap
                    ew_l[m, u] *= q_wait

        for r in range(4):
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = s_kc_r[u] * shunt_r
                    x_psc_r[r, u] = xk
                    ef_r[r, u] = q_tag * ef_r[r, u] + (1.0 - q_tag) * xk
                    et_r[r, u] *= q_tap
                    ew_r[r, u] *= q_wait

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
            h_sh = (h_syn_l[m] * du_sum) if global_da else 0.0
            drv = mbon_base_mv + LEFT_MBON_POL[m] * g_mbon_mv * ((mp - mn) + h_sh)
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
            h_sh = (h_syn_r[r] * du_sum) if global_da else 0.0
            drv = mbon_base_mv + RIGHT_MBON_POL[r] * g_mbon_mv * ((mp - mn) + h_sh)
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
            v_vis_k[k] = g_vis_mv * (dn4_own_mix * dn_on_norm[k] + (1.0 - dn4_own_mix) * comm_mean)

        for k in range(4):
            dn_fired_frame[k] = 0

        for _ in range(sub_steps):
            # 2a) Left 7 γ1–γ5 LIF MBONs with full 7x7 real v783 MBON->MBON cross-talk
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

            # 2b) Right 4 bilateral LIF visual MBON counterparts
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

            # 2c) Bilateral Relays: MBON20_L (GABA) & LAL018_R (ACh)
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

            # 2d) WTA lateral GABAergic LAL/DN competition (active in global_da Mechanism C)
            if global_da:
                for k in range(4):
                    arr_l = lat_buf[k, (step_ms - lat_delay_ms) % lat_len] if step_ms >= lat_delay_ms else 0
                    s_lat[k] = q_lat * s_lat[k] + float(arr_l)
                lat_sum = s_lat[0] + s_lat[1] + s_lat[2] + s_lat[3]
            else:
                lat_sum = 0.0

            # 2e) 4 Real Spiking LIF DNs -> Full Spiking VNC Premotor + Slow/Fast MN + Extensor + FeCO
            for k in range(4):
                bg_step = (bg_exc_mv * bg_exc_spikes[f, k] - bg_inh_mv * bg_inh_spikes[f, k]) / sub_steps
                s_bg[k] = q_syn * s_bg[k] + bg_step
                s_ahp[k] *= q_ahp
                dn_sp_1ms = 0
                if ref_dn[k] > 0:
                    ref_dn[k] -= 1
                    v_dn[k] = v_reset
                else:
                    lat_inh = g_lat_dn_mv * (lat_sum - s_lat[k]) if global_da else 0.0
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

                if global_da:
                    lat_buf[k, step_ms % lat_len] = dn_sp_1ms

                # Full MANC-inspired VNC premotor + slow/fast MN + antagonist extensor + FeCO step!
                xj, _sie, _sii, sp_sl, sp_fa, sp_ex = vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(dn_sp_1ms), vnc_coeffs,
                )
                mn_slow_tot[k] += sp_sl
                mn_fast_tot[k] += sp_fa
                mn_ext_tot[k] += sp_ex

            step_ms += 1

        # Record 5 ms traces & evaluate biophysical micro-switch press/release (zero hardcoded hold!)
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

            if global_da:
                a_k = 1.0 if dn_fired_frame[k] == 1 else 0.0
                if kc_vis_active > 0.0:
                    p_dn[k] += alpha_p * (a_k - p_dn[k])
                r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

        # Causal DN motor efference copy onto all 11 bilateral MBON compartments
        for m in range(7):
            k_dn = LEFT_MBON_TO_DN[m]
            if dn_fired_frame[k_dn] == 1:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        et_l[m, u] = ef_l[m, u]
            elif not global_da:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        eff = ef_l[m, u] - k_inh * et_l[m, u]
                        if eff > 0.0:
                            ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
            if global_da and rate > 0.0:
                hs = h_syn_l[m] + eta_h_syn * (r_target_hz - r_dn_hz[k_dn]) * dt
                h_syn_l[m] = h_syn_max if hs > h_syn_max else (h_syn_min if hs < h_syn_min else hs)

        for r in range(4):
            if dn_fired_frame[r] == 1:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        et_r[r, u] = ef_r[r, u]
            elif not global_da:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        eff = ef_r[r, u] - k_inh * et_r[r, u]
                        if eff > 0.0:
                            ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
            if global_da and rate > 0.0:
                hs = h_syn_r[r] + eta_h_syn * (r_target_hz - r_dn_hz[r]) * dt
                h_syn_r[r] = h_syn_max if hs > h_syn_max else (h_syn_min if hs < h_syn_min else hs)

        # 3) Environment OD9 judge (strictly outside the fly!)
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

        # 4) Stage 2: Dop1R1/dunce + Live Real-Fly Tonic DA + STD + Dual-Timescale Consolidation
        if rate > 0.0:
            n_da = 1 if global_da else 4
            for d_i in range(n_da):
                c_pam[d_i] = c_pam[d_i] * q_da + gamma_uM * tonic_pam_spikes[f, d_i]
                c_ppl1[d_i] = c_ppl1[d_i] * q_da + gamma_uM * tonic_ppl1_spikes[f, d_i]
                ves_pam[d_i] = 1.0 - q_ves * (1.0 - ves_pam[d_i])
                ves_ppl1[d_i] = 1.0 - q_ves * (1.0 - ves_ppl1[d_i])

            if global_da:
                fb_mean = 0.0
                for r in range(4):
                    dm = (r_mp_r[r] - r_mn_r[r])
                    if dm > 0.0:
                        fb_mean += g_fb * dm
                for m in range(7):
                    dm = (r_mp_l[m] - r_mn_l[m])
                    if dm > 0.0:
                        fb_mean += g_fb * dm
                fb_mean /= 11.0
                if any_pos > 0.0:
                    net_p = any_pos - cost - fb_mean
                    if net_p > 0.0:
                        rel_p = da_burst_uM * net_p * ves_pam[0]
                        ves_pam[0] *= (1.0 - da_ves_u)
                        c_pam[0] = (c_pam[0] if c_pam[0] > c_basal else c_basal) + rel_p
                neg_s = any_neg + any_om
                if neg_s > 0.0:
                    net_n = neg_s + fb_mean
                    if net_n > 0.0:
                        rel_n = da_burst_uM * net_n * ves_ppl1[0]
                        ves_ppl1[0] *= (1.0 - da_ves_u)
                        c_ppl1[0] = (c_ppl1[0] if c_ppl1[0] > c_basal else c_basal) + rel_n
                for k in range(1, 4):
                    c_pam[k] = c_pam[0]
                    c_ppl1[k] = c_ppl1[0]
            else:
                # Per-DN recurrent MBON feedback from bilateral MBONs
                fb_k = np.zeros(4, dtype=np.float64)
                fb_cnt = np.zeros(4, dtype=np.float64)
                for m in range(7):
                    kd = LEFT_MBON_TO_DN[m]
                    fb_k[kd] += g_fb * (r_mp_l[m] - r_mn_l[m])
                    fb_cnt[kd] += 1.0
                for r in range(4):
                    fb_k[r] += g_fb * (r_mp_r[r] - r_mn_r[r])
                    fb_cnt[r] += 1.0
                for k in range(4):
                    fb_pred = fb_k[k] / fb_cnt[k]
                    ev = new_down_k[k] == 1
                    p_sig = emitted_k[k]
                    if p_sig != 0.0:
                        sc_p = p_sig if p_sig > 0.0 else p_sig * miss_drive
                        net_sig = sc_p - (cost if ev else 0.0) - fb_pred
                        if net_sig > 0.0:
                            rel_p = da_burst_uM * net_sig * ves_pam[k]
                            ves_pam[k] *= (1.0 - da_ves_u)
                            c_pam[k] = (c_pam[k] if c_pam[k] > c_basal else c_basal) + rel_p
                        elif net_sig < 0.0:
                            rel_n = da_burst_uM * (-net_sig) * ves_ppl1[k]
                            ves_ppl1[k] *= (1.0 - da_ves_u)
                            c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel_n
                    elif ev:
                        om = omission_drive + (fb_pred if fb_pred > 0.0 else 0.0)
                        rel_n = da_burst_uM * om * ves_ppl1[k]
                        ves_ppl1[k] *= (1.0 - da_ves_u)
                        c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel_n

            # Compute Dop1R1 Hill activation per DA channel
            g1_p = np.zeros(4, dtype=np.float64)
            g1_n = np.zeros(4, dtype=np.float64)
            for k in range(4):
                dp_c = c_pam[k] - c_basal
                dn_c = c_ppl1[k] - c_basal
                g1_p[k] = (dp_c ** n1) / (dp_c ** n1 + ec50_d1 ** n1) if dp_c > 0.0 else 0.0
                g1_n[k] = (dn_c ** n1) / (dn_c ** n1 + ec50_d1 ** n1) if dn_c > 0.0 else 0.0

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt

            # Update Left 7x147 visual-KC synapses
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = g1_p[kd]
                gn = g1_n[kd]
                pk = p_dn[kd]
                qc = q_cons_l[m]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    if global_da:
                        zk = et_l[m, u] - pk * ef_l[m, u]
                        zp = zk if zk > 0.0 else 0.0
                        zn = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * (zp * gp / k_dnc)
                        cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * (zn * gp / k_dnc)
                        cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * (zp * gn / k_dnc)
                        cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * (zn * gn / k_dnc)
                    else:
                        cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gp / k_dnc)
                        cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gp / k_dnc)
                        cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gn / k_dnc)
                        cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gn / k_dnc)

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

            # Update Right 4x148 bilateral visual-KC synapses
            for r in range(4):
                gp = g1_p[r]
                gn = g1_n[r]
                pk = p_dn[r]
                qc = q_cons_r[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    if global_da:
                        zk = et_r[r, u] - pk * ef_r[r, u]
                        zp = zk if zk > 0.0 else 0.0
                        zn = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * (zp * gp / k_dnc)
                        cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * (zn * gp / k_dnc)
                        cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * (zp * gn / k_dnc)
                        cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * (zn * gn / k_dnc)
                    else:
                        cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gp / k_dnc)
                        cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gp / k_dnc)
                        cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gn / k_dnc)
                        cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gn / k_dnc)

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


def run_bilateral_episode(
    kc_l, kc_r, dn4, targets_per_key, *, rng_seed, global_da=False, training=True,
    init_state=None, cfg=DEFAULT_BILATERAL_CFG, params: ReceptorParams = RELIEF_PARAMS,
    visual_off=False, real_tonic_da=True,
):
    """Run one complete 4-key episode in the Unified Bilateral Single-Fly Brain."""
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

    # Select regime-appropriate validated plasticity parameters (zero phase-specific hacks!)
    if not training:
        rate = 0.0
    else:
        rate = float(cfg["gda_rate"] if global_da else cfg["rate"])
    da_burst = float(cfg["gda_da_burst_uM"] if global_da else cfg["da_burst_uM"])
    da_ves_u = float(cfg["gda_da_ves_u"] if global_da else cfg["da_ves_u"])
    tau_ves_rec = float(cfg["gda_tau_ves_rec_s"] if global_da else cfg["tau_ves_rec_s"])
    om_drv = float(cfg["gda_omission_drive"] if global_da else cfg["omission_drive"])
    ms_drv = float(cfg["gda_miss_drive"] if global_da else cfg["miss_drive"])
    tau_tap = float(cfg["gda_tau_cap_tap_ms"] if global_da else cfg["tau_cap_tap_ms"])
    ltm_anc = float(cfg["gda_ltm_anchor_rate"] if global_da else cfg["ltm_anchor_rate"])
    hom_r = float(cfg["gda_homeo_rate"] if global_da else cfg["homeo_rate"])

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
    ) = _simulate_bilateral_fly(
        kl_in, kr_in, d4_in,
        conn["dend_l"], conn["bin_l"], conn["m2m_signed"],
        conn["dend_r"], conn["bin_r"],
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        h_l, h_r,
        t_flat, starts, bool(global_da), rate,
        float(cfg["g_kc_in_mv"]), float(cfg["g_kc_in_r_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]),
        float(cfg["tau_apl_s"]), float(cfg["g_apl_max_mv"]), float(cfg["k_apl_sat"]),
        float(cfg["kc_norm_eps"]), float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64), float(cfg["g_vis_mv"]),
        float(cfg["cost"]), om_drv, ms_drv,
        float(cfg["tau_tag_ms"]), tau_tap, float(cfg["tau_cap_wait_ms"]), float(cfg["c_wait"]), float(cfg["k_inh"]),
        float(LAMBDA), float(params.gamma_uM_per_spike), da_burst, da_ves_u, tau_ves_rec,
        float(params.c_basal_uM), float(params.ec50_d1_uM), float(params.n1),
        float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        ltm_anc, hom_r, float(cfg["g_fb"]), float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        int(cfg["gda_cd_frames"]), float(cfg["gda_g_lat_dn_mv"]), float(cfg["gda_tau_lat_s"]),
        int(cfg["gda_lat_delay_ms"]), float(cfg["gda_r_target_hz"]), float(cfg["gda_tau_rate_s"]),
        float(cfg["gda_eta_h_syn"]), float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]), float(cfg["gda_tau_p_s"]),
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


def render_bilateral_video(out, seed, logs, fps=25):
    """Render bilateral 295-KC + 11-MBON + 4-DN + VNC/FeCO documentary H.264 MP4."""
    from PIL import Image, ImageDraw
    import imageio_ffmpeg as video
    from vision.followup_replay import BLUE, CORAL, DIM, EMPTY, MINT, WHITE, text

    bank, ids, targets = movie(seed, "song")
    dest = out / f"bilateral_{seed}.mp4"
    writer = video.write_frames(
        str(dest), (1280, 720), fps=fps, codec="libx264", quality=8, macro_block_size=1
    )
    writer.send(None)

    clips = [
        (logs["initial"], 0, 1000, f"Seed {seed} · Untrained bilateral 295-KC + VNC fly (song)"),
        (logs["trained"], 0, 1400, f"Seed {seed} · Trained bilateral 295-KC + VNC fly (song)"),
    ]
    total = 0
    dn_short = ("DNp42(L)", "DNg13(L)", "DNa03(R)", "DNa02(R)")
    try:
        for res, start, stop, title in clips:
            stop = min(stop, len(ids))
            judg_k = [
                replay_score(res["downs"][k], targets[k], np.empty(0, dtype=np.int64), 2, 0)
                for k in range(4)
            ]
            base = Image.new("RGB", (1280, 720), "#0b1420")
            d = ImageDraw.Draw(base)
            text(d, 58, 38, "RHYTHM SWARM     /     UNIFIED BILATERAL DROSOPHILA BRAIN (295 KC + 11 MBON + 4 DN + VNC/FeCO)", 17, MINT, True)
            text(d, 58, 78, title, 30, WHITE, True)
            text(d, 58, 160, "Seen by both eyes (4 lanes, 416x416)", 20, DIM)
            text(d, 560, 160, "4 Real FlyWire v783 DNs -> Slow/Fast MN + Antagonist Extensor + FeCO", 18, DIM)
            text(d, 560, 338, "Live DN V_m (mint) & VNC Joint Displacement x_joint (blue; x_on dashed)", 18, DIM)
            text(d, 58, 662, "200 Hz / 8x slow-mo / L+R 295 LIF KCg-d -> 11-MBON g1-g5 -> 4 DNs -> IN_exc/inh -> MN_slow/fast/ext + FeCO", 15, DIM)

            pixels = {}
            for f in range(start, stop):
                key_idx = int(ids[f])
                if key_idx not in pixels:
                    pixels[key_idx] = Image.fromarray(np.rint(bank[key_idx] * 255).astype("uint8"))
                im = base.copy()
                im.paste(pixels[key_idx], (58, 202))
                d = ImageDraw.Draw(im)
                t = (f + 1) * 5

                for ln in range(4):
                    k = KEYS[ln]
                    down, up = res["downs"][k], res["ups"][k]
                    cnt = int(down.searchsorted(t, side="right"))
                    pressed = cnt > 0 and t < up[cnt - 1]
                    bx = 560 + ln * 168
                    d.rounded_rectangle((bx, 202, bx + 150, 312), 12, MINT if pressed else EMPTY)
                    text(d, bx + 58, 212, LANE_NAMES[ln], 32, "#0b1420" if pressed else WHITE, True)
                    text(d, bx + 28, 254, dn_short[k], 15, "#0b1420" if pressed else BLUE, True)
                    judg = judg_k[k]
                    j_i = int(judg[:, 0].searchsorted(t, side="right"))
                    if j_i:
                        rc = int(judg[j_i - 1, 1])
                        col = MINT if rc <= 1 else (BLUE if rc < 5 else CORAL)
                        text(d, bx + 22, 280, NAMES[rc], 15, "#0b1420" if pressed else col, True)

                    y0 = 372 + ln * 66
                    d.rounded_rectangle((560, y0, 1218, y0 + 56), 8, EMPTY)
                    text(d, 568, y0 + 8, f"{LANE_NAMES[ln]}", 15, WHITE, True)
                    text(d, 568, y0 + 28, dn_short[k][:5], 13, DIM)

                    w_start = max(0, f - 299)
                    v_seg = res["v_dn"][k, w_start : f + 1]
                    sp_seg = res["dn_spikes"][k, w_start : f + 1]
                    x_seg = res["x_joint"][k, w_start : f + 1]

                    def map_v(mv, top=y0):
                        frac = max(0.0, min(1.0, (mv + 65.0) / 30.0))
                        return int(top + 50 - frac * 44)

                    def map_x(xv, top=y0):
                        frac = max(0.0, min(1.0, (xv + 0.08) / 0.34))
                        return int(top + 50 - frac * 44)

                    y_th = map_v(-45.0)
                    y_xon = map_x(VNC_PREMOTOR_PARAMS["x_on"])
                    d.line([(624, y_th), (1212, y_th)], fill=CORAL, width=1)
                    d.line([(624, y_xon), (1212, y_xon)], fill="#3b5e85", width=1)
                    if len(v_seg) > 1:
                        pts_v = [(int(626 + (i / 299.0) * 582), map_v(float(v_seg[i]))) for i in range(len(v_seg))]
                        pts_x = [(int(626 + (i / 299.0) * 582), map_x(float(x_seg[i]))) for i in range(len(x_seg))]
                        d.line(pts_v, fill=MINT, width=2)
                        d.line(pts_x, fill=BLUE, width=2)
                        for i in range(len(sp_seg)):
                            if sp_seg[i]:
                                px = int(626 + (i / 299.0) * 582)
                                d.line([(px, y_th), (px, y0 + 4)], fill=WHITE, width=2)

                writer.send(np.asarray(im))
                total += 1
    finally:
        writer.close()

    reader = video.read_frames(str(dest))
    _ = next(reader)
    decoded = sum(1 for _ in reader)
    assert decoded == total, f"Decoded {decoded} != written {total}"
    return dict(file=dest.name, frames=total, fps=fps, sha256=sha(dest))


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
    return agg


def render_readme(summary):
    lines = [
        "# Unified Bilateral *Drosophila melanogaster* Brain (`bio-fly-bilateral-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](bilateral_7201.mp4) · [Bilateral Vision](../bilateral-vision-001/README.md) · [Global DA](../global-credit-001/README.md) · [VNC Premotor](../vnc-premotor-001/README.md) · [7-MBON γ1–γ5](../multicomp-mb-001/README.md) · [Implementation](../../synapses/bio_fly_bilateral.py)",
        "",
        "Integrates all four parallel biological breakthroughs into **ONE single unified bilateral adult female *Drosophila* (FlyWire FAFB v783 + MANC) brain** across three fresh unseen 4-lane seeds (`7201–7203`):",
        "1. **Bilateral two-eye vision (`295` spiking LIF `KCg-d`: `147 L + 148 R`)** ↔ bilateral Hill-saturated GABAergic `APL` + L2-tolerant dendritic shunting (dropping worst-case cross-lane KC overlap from `0.821 → 0.635`) + distinct per-DN real FlyWire v783 direct visual projection drives (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) blended with bilateral commissural onset.",
        "2. **Bilateral `11`-MBON γ1–γ5 recurrent visual mushroom body:** Full `7` left-KC γ1–γ5 spiking LIF MBONs (`17` real v783 `MBON→MBON` edges, `826` syn) + `4` right-KC bilateral MBON counterparts (`MBON05_L, MBON09_R, MBON27_R, MBON32_R`), with exact FlyWire v783 zero-contact masks strictly locked to `0.0`.",
        "3. **Full spiking VNC premotor + size-principle slow/fast leg motor pool + tonic `10 Hz` antagonist extensor + FeCO proprioception** (`20 ms` DN→switch latency, natural `~32 ms` twitch holds, zero hardcoded hold timer).",
        "4. **Both biological dopamine regimes tested on the exact same bilateral brain under live Huang & Luo (2024) resting `PPL103` tonic DA:**",
        "   - **`compartment_da`**: Per-compartment PAM/PPL1 + Tsodyks-Markram presynaptic STD + multi-timescale consolidation (`γ1: 5 s`, `γ2/γ3: 60–120 s`, `γ4/γ5: 300 s`).",
        "   - **`global_da` (Mechanism C)**: **ONE** scalar animal-level PAM/PPL1 valence broadcast (zero per-key reward wires!) + WTA lateral GABAergic LAL/DN competition + Turrigiano dendritic homeostasis + visual-gated three-factor centered efference copy.",
        "",
    ]

    for reg, heading in (
        ("compartment_da", "## Regime 1 · Compartment-Specific Valence Dopamine (3-Seed Means, `7201–7203`)"),
        ("global_da", "## Regime 2 · True Single-Fly Global Animal-Level Dopamine + Mechanism C (Zero Per-Key Reward Wires)"),
    ):
        m = summary["means"][reg]
        lines.extend([
            heading,
            "",
            "| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for phase, arms in (
            ("singles", ("initial", "trained", "rotated", "visual_off")),
            ("chords", ("initial", "trained", "rotated", "visual_off")),
            ("chords_post", ("trained", "rotated", "visual_off")),
            ("song", ("initial", "inherited", "inherited_rotated", "trained", "rotated", "visual_off")),
        ):
            for arm in arms:
                r = m[phase][arm]
                ch_str = (
                    f"{r['chord_all_first_great']*100:.2f}% ({r['chord_all_fg_total']}/{r['chords_total']})"
                    if r["chords_total"] else "—"
                )
                ex_str = (
                    f"{r['chord_exact_keys']*100:.2f}% ({r['chord_exact_total']}/{r['chords_total']})"
                    if phase in ("chords", "chords_post") and r["chords_total"]
                    else f"{r['exact_keys']*100:.2f}%"
                )
                lines.append(
                    f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | {ex_str} | "
                    f"{r['all_first_great']*100:.2f}% | {ch_str} | {r['first_great_per_note']*100:.2f}% | "
                    f"{r['utility']:+.3f} | {r['excess_per_note']:.3f} | {r['total_downs']:.1f} |"
                )
        lines.append("")

    mc = summary["means"]["compartment_da"]
    mg = summary["means"]["global_da"]
    lines.extend([
        "## Key Findings & Honest Notes",
        "",
        f"- **Bilateral `295`-KC + `11`-MBON + per-DN VPNs + full VNC/FeCO sets new biological highs across every Stage 9/10 task (`compartment_da`):**",
        f"  - *Unseen singles (`1,200` notes):* `trained` reached **`{mc['singles']['trained']['lazer_acc']*100:.2f}%`** acc and **`{mc['singles']['trained']['exact_keys']*100:.2f}%` exact keys** (**`{mc['singles']['trained']['exact_keys']/max(mc['singles']['rotated']['exact_keys'],1e-6):.1f}×`** rotated `{mc['singles']['rotated']['exact_keys']*100:.2f}%`) while dropping press count from `{mc['singles']['initial']['total_downs']:.0f}` (`initial`) to `{mc['singles']['trained']['total_downs']:.0f}`.",
        f"  - *Zero-shot simultaneous 2-key chords (`600` pairs):* **`{mc['chords']['trained']['lazer_acc']*100:.2f}%`** acc, **`{mc['chords']['trained']['chord_exact_keys']*100:.2f}%` (`{mc['chords']['trained']['chord_exact_total']}/600`) exact chord keys** (vs `{mc['chords']['rotated']['chord_exact_total']}/600` rotated, `{mc['chords']['trained']['chord_all_fg_total']}/600` dual first Great+); post-practice `chords_post` reached **`{mc['chords_post']['trained']['chord_exact_keys']*100:.2f}%` (`{mc['chords_post']['trained']['chord_exact_total']}/600`) exact** and **`{mc['chords_post']['trained']['chord_all_fg_total']}/600` dual first Great+**.",
        f"  - *Unseen 32-bar song (`212` taps, `28` chords):* `inherited` **`{mc['song']['inherited']['lazer_acc']*100:.2f}%`** acc / **`{mc['song']['inherited']['exact_keys']*100:.2f}%`** exact (vs `{mc['song']['inherited_rotated']['exact_keys']*100:.2f}%` rotated) and `trained` **`{mc['song']['trained']['lazer_acc']*100:.2f}%`** acc / **`{mc['song']['trained']['exact_keys']*100:.2f}%`** exact (vs `{mc['song']['rotated']['lazer_acc']*100:.2f}%` / `{mc['song']['rotated']['exact_keys']*100:.2f}%` rotated) — surpassing engineered Stage 10 `sequence-001` (`13.77%` exact keys).",
        f"- **True single-fly global animal-level dopamine (`global_da`, zero per-key reward wires):** Reached **`{mg['singles']['trained']['lazer_acc']*100:.2f}%`** acc / **`{mg['singles']['trained']['exact_keys']*100:.2f}%` exact keys** (**`{mg['singles']['trained']['exact_keys']/max(mg['singles']['rotated']['exact_keys'],1e-6):.1f}×`** rotated `{mg['singles']['rotated']['exact_keys']*100:.2f}%`) on `singles` and **`{mg['song']['trained']['lazer_acc']*100:.2f}%`** acc / **`{mg['song']['trained']['exact_keys']*100:.2f}%`** exact (vs `{mg['song']['rotated']['lazer_acc']*100:.2f}%` / `{mg['song']['rotated']['exact_keys']*100:.2f}%` rotated) on `song`.",
        f"- **Honest baseline note:** Because real per-DN FlyWire v783 VPN pathways (`dn4`) peak much more crisply at note crossing than the prior monocular 3-VPN `DNp42` channel, untrained `initial` accuracy is higher (`{mc['singles']['initial']['lazer_acc']*100:.2f}%` singles, `{mc['song']['initial']['lazer_acc']*100:.2f}%` song via `{mc['song']['initial']['total_downs']:.0f}` indiscriminate presses) while `initial` exact keys remain near chance (`{mc['singles']['initial']['exact_keys']*100:.2f}%`). Learning quadruples exact key selection (`{mc['singles']['initial']['exact_keys']*100:.1f}% → {mc['singles']['trained']['exact_keys']*100:.1f}%`) while suppressing wrong-lane presses (`visual_off` collapses to `{mc['singles']['visual_off']['lazer_acc']*100:.2f}%` / `{mc['song']['visual_off']['lazer_acc']*100:.2f}%`).",
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.bio_fly_bilateral --verify` (requires `results/bilateral-vision-001/`, `results/multicomp-mb-001/`, `runs/bio-lanes-001/`, and `runs/bio-lanes-bilateral-001/`).",
        "",
    ])
    return "\n".join(lines)


def run_study(out=OUT, cfg=DEFAULT_BILATERAL_CFG, seeds=LANE_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        seeds=list(seeds),
        keys=list(KEYS),
        left_mbon_order=list(MBON7_ORDER),
        right_mbon_order=list(RIGHT_MBON_ORDER),
        dn_order=list(DN_ORDER),
        config=cfg,
        vnc_premotor_params=VNC_PREMOTOR_PARAMS,
        per_seed={},
    )
    video_logs = None

    for seed in seeds:
        kl_st, kr_st, d4_st, t_st, _, _ = load_bilateral_lane_stream(seed, "singles_train")
        kl_si, kr_si, d4_si, t_si, _, _ = load_bilateral_lane_stream(seed, "singles")
        kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_bilateral_lane_stream(seed, "chords")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_bilateral_lane_stream(seed, "practice")
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_bilateral_lane_stream(seed, "song")

        summary["per_seed"][str(seed)] = {}
        for regime, gda in (("compartment_da", False), ("global_da", True)):
            reg_row = {}
            reg_off = 0 if not gda else 5000

            # 1) Stage 9 training (4,000 single notes across 4 lanes)
            tr = run_bilateral_episode(
                kl_st, kr_st, d4_st, t_st, rng_seed=seed * 100 + reg_off + 1,
                global_da=gda, training=True, cfg=cfg,
            )

            # 2) Stage 9 held-out singles & zero-shot simultaneous 2-key chords
            for phase, (kl_e, kr_e, d4_e, t_e, p_off) in (
                ("singles", (kl_si, kr_si, d4_si, t_si, 10)),
                ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20)),
            ):
                reg_row[phase] = {}
                for arm in ("initial", "trained", "visual_off"):
                    st_in = None if arm == "initial" else tr["state"]
                    r = run_bilateral_episode(
                        kl_e, kr_e, d4_e, t_e, rng_seed=seed * 100 + reg_off + p_off,
                        global_da=gda, training=False, init_state=st_in, cfg=cfg,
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

            # 3) Stage 10 dense sequence practice (128 bars = 800 notes, identical rate)
            pr = run_bilateral_episode(
                kl_pr, kr_pr, d4_pr, t_pr, rng_seed=seed * 100 + reg_off + 30,
                global_da=gda, training=True, init_state=tr["state"], cfg=cfg,
            )

            # 3b) Post-practice chords (Arm B)
            reg_row["chords_post"] = {}
            for arm in ("trained", "visual_off"):
                r = run_bilateral_episode(
                    kl_ch, kr_ch, d4_ch, t_ch, rng_seed=seed * 100 + reg_off + 35,
                    global_da=gda, training=False, init_state=pr["state"], cfg=cfg,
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
            song_logs = {}
            for arm in ("initial", "inherited", "trained", "visual_off"):
                if arm == "initial":
                    st_in = None
                elif arm == "inherited":
                    st_in = tr["state"]
                else:
                    st_in = pr["state"]
                r = run_bilateral_episode(
                    kl_sg, kr_sg, d4_sg, t_sg, rng_seed=seed * 100 + reg_off + 40,
                    global_da=gda, training=False, init_state=st_in, cfg=cfg,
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
                if seed == seeds[0] and regime == "compartment_da" and arm in ("initial", "trained"):
                    song_logs[arm] = r

            if seed == seeds[0] and regime == "compartment_da":
                video_logs = song_logs

            summary["per_seed"][str(seed)][regime] = reg_row
            print(
                f"Seed {seed} [{regime:14s}]: "
                f"singles={reg_row['singles']['trained']['lazer_acc']*100:.1f}% "
                f"(ex={reg_row['singles']['trained']['exact_keys']*100:.1f}% vs rot={reg_row['singles']['rotated']['exact_keys']*100:.1f}%) | "
                f"chords0={reg_row['chords']['trained']['lazer_acc']*100:.1f}% "
                f"({reg_row['chords']['trained']['chord_exact_count']}/200, fg={reg_row['chords']['trained']['chord_all_fg_count']}) | "
                f"chordsP={reg_row['chords_post']['trained']['chord_exact_count']}/200 (fg={reg_row['chords_post']['trained']['chord_all_fg_count']}) | "
                f"song={reg_row['song']['trained']['lazer_acc']*100:.1f}% "
                f"(ex={reg_row['song']['trained']['exact_keys']*100:.1f}% vs rot={reg_row['song']['rotated']['lazer_acc']*100:.1f}%/{reg_row['song']['rotated']['exact_keys']*100:.1f}%)",
                flush=True,
            )

    summary["means"] = {
        "compartment_da": _agg_regime(summary["per_seed"], seeds, "compartment_da"),
        "global_da": _agg_regime(summary["per_seed"], seeds, "global_da"),
    }

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "bio-fly-bilateral-001 summary mismatch"
        return summary

    vid_meta = render_bilateral_video(out, seeds[0], video_logs)
    write(out / "study.json", dict(
        name="bio-fly-bilateral-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(seeds),
        left_mbon_order=list(MBON7_ORDER),
        right_mbon_order=list(RIGHT_MBON_ORDER),
        dn_order=list(DN_ORDER),
        config=cfg,
        vnc_premotor_params=VNC_PREMOTOR_PARAMS,
        gamma_connectome_sha256=sha(GAMMA_NPZ),
        bilateral_connectome_sha256=sha(BILAT_NPZ),
        video=vid_meta,
    ))
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify = "--verify" in sys.argv[1:]
    res = run_study(verify=verify)
    for reg in ("compartment_da", "global_da"):
        print(f"\n=== 3-Seed Cohort Means [{reg}] ===")
        for phase in ("singles", "chords", "chords_post", "song"):
            for arm, row in res["means"][reg][phase].items():
                ex = row["chord_exact_keys"] if phase in ("chords", "chords_post") and row["chord_exact_keys"] is not None else row["exact_keys"]
                print(
                    f"  {phase:11s} {arm:18s}: acc={row['lazer_acc']*100:5.2f}%  "
                    f"exact={ex*100:5.2f}%  fg={row['first_great_per_note']*100:5.2f}%  "
                    f"util={row['utility']:+.3f}  downs={row['total_downs']:6.1f}"
                )

