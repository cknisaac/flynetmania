"""Unified single-fly 4-DN + spiking VNC muscle-twitch biological brain (bio-fly-4dn-001).

Replaces the 4x-cloned DNp42 model (bio-lanes-001) and hardcoded 40 ms key-hold timer
with ONE unified adult female Drosophila melanogaster (FlyWire FAFB v783) circuit:

  1. Shared whole-screen vision -> ONE spiking mushroom body:
     - 147 spiking LIF visual KCg-d neurons <-> ONE global GABAergic APL interneuron
       (1 ms integration, -55/-45/-60 mV, 3 ms refractory, per-KC SFA).
  2. Four distinct FlyWire v783 visual-KC MBON compartments with REAL per-KC synapse
     masks (zero-contact KCs are permanently 0) and REAL spiking LIF MBONs + relays:
     - Ch 0 (Key J): MBON05_R (g4, Glut, 111/147 KCs) -> LIF MBON20_L (GABA) -> LIF DNp42_L
     - Ch 1 (Key D): MBON35_L (g2, ACh,   36/147 KCs) -> direct (109 syn)   -> LIF DNg13_L
     - Ch 2 (Key K): MBON27_L (g5d, ACh, 109/147 KCs) -> direct (90 syn)    -> LIF DNa03_R
     - Ch 3 (Key F): MBON32_L (g2, GABA,  80/147 KCs) -> LIF LAL018_R (ACh) + direct GABA -> LIF DNa02_R
     Plus real FlyWire v783 MBON32_L (GABA) -> MBON27_L (ACh) (84 syn) lateral inhibition.
  3. Four spiking LIF VNC leg motor neurons (MN0..3) + 2nd-order neuromuscular twitch
     force ODEs (5 ms neck + 5 ms NMJ delay, tau_ca = 8 ms, tau_force = 22 ms,
     f_on = 0.16, f_off = 0.07; zero hardcoded 40 ms hold timer).
  4. Validated Huang & Luo (2024) Dop1R1/Dop1R2 + dunce PDE kinetics + live non-stationary
     real-fly resting PPL103 spike trains + Tsodyks-Markram presynaptic DAN vesicle
     short-term depression (STD) + dual-timescale consolidation (prevents dense 125-250 ms
     song miss barrages from saturating DA and erasing lane specificity).
  5. Evaluates BOTH reinforcement regimes on the exact same 3 fresh unseen seeds (7201-7203):
     - `global_da`: ONE shared animal-level PAM/PPL1 valence broadcast + causal DN motor
       efference copy (zero per-key reward routing!).
     - `compartment_da`: Per-compartment PAM/PPL1 channels (direct comparison to bio-lanes-001).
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
from behavior.lanes import KEYS, PHASES, events, movie
from behavior.screens import sha, write
from .bio_lanes_streams import LANE_SEEDS, ROOT as STREAM_ROOT
from .bio_lanes_study import LANE_NAMES, LAZER_WEIGHTS, load_lane_stream, score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .bio_od9_pilot import DN_VIS_SCALE
from .clearance import LAMBDA
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, MBON_ORDER, OUT as VNC_OUT, VNC_PARAMS, verify_switch_events

OUT = Path("results/bio-fly-4dn-001")
CONNECTOME_NPZ = VNC_OUT / "connectome_4dn.npz"

# Map internal key index (0..3 -> D,F,J,K in behavior.lanes) to our 4 real FlyWire v783 DNs.
# Zero lane-to-key hardwiring: all 4 DNs receive the exact same whole-screen visual signal!
KEY_TO_DN = DN_ORDER  # k=0..3 -> DNp42_L, DNg13_L, DNa03_R, DNa02_R
KEY_TO_MBON = MBON_ORDER

DEFAULT_FLY4DN_CFG = dict(
    # Plasticity & dual-timescale MB consolidation (SAME params for singles_train & practice, COMPART_DA & GLOBAL_DA!)
    rate=12.0,
    cost=0.01,
    omission_drive=0.55,    # Balanced all-or-none PPL1 aversive burst on wrong-key press (matches miss burst under n1=2!)
    miss_drive=0.55,        # Balanced PPL1 burst on missed note (1:1 with wrong-key press through quadratic Dop1R1!)
    # Stage 1: Shared 147 spiking LIF KCg-d <-> ONE GABAergic APL
    g_kc_in_mv=4500.0,
    tau_kc_in_ad_s=0.25,
    g_kc_in_ad=1.0,
    tau_kc_m_s=0.010,
    tau_kc_sfa_s=0.120,
    g_kc_sfa_mv=1.5,
    tau_kc_syn_s=0.030,
    kc_ref_steps=3,
    tau_apl_s=0.020,
    g_apl_inh_mv=22.0,
    kc_norm_eps=0.25,
    # Stage 2: Fast-tag / slow-capture / real-fly tonic DA / presynaptic STD / dual-timescale consolidation
    tau_tag_ms=50.0,
    tau_cap_tap_ms=100.0,
    tau_cap_wait_ms=120.0,
    c_wait=0.12,
    k_inh=12.0,
    da_burst_uM=0.11,
    da_ves_u=0.55,          # Tsodyks-Markram presynaptic vesicle release fraction (throttles dense-song DA barrages!)
    tau_ves_rec_s=1.50,     # 1.5 s vesicular pool recovery (recovers on spaced singles, depresses on 125-250 ms bursts)
    tau_camp_s=0.15,
    theta_dnc=1e-5,
    tau_cons_fast_s=2.0,
    tau_cons_slow_s=300.0,  # Physiological 5-min long-term MB consolidation (Aso & Rubin 2016/2020)
    w_slow_mix=0.80,        # Readout blends fast STM (20%) + slow consolidated LTM (80%)
    ltm_anchor_rate=0.03,   # Synaptic tagging & capture elastic pull toward consolidated LTM
    homeo_rate=0.003,
    g_fb=0.50,
    tau_mbon_s=0.05,
    w_max=1.0,
    # Stage 3: Spiking LIF MBONs, relays (MBON20, LAL018), real MBON32->MBON27 cross-talk, & 4 LIF DNs
    v_rest=-55.0,
    v_th=-45.0,
    v_reset=-60.0,
    tau_m_s=0.015,
    tau_syn_s=0.010,
    tau_ahp_s=0.090,
    g_ahp_mv=4.8,
    ref_steps=10,
    mbon_base_mv=16.0,
    g_mbon_mv=36.0,           # Full physiological MBON dynamic range (~5 Hz wrong lane -> ~65 Hz right lane)
    g_mbon32_to_27_mv=0.5,    # Real v783 MBON32 (GABA) -> MBON27 (ACh) 84-syn lateral inhibition
    b_mbon20_mv=2.0,          # Mild MBON20 resting bias so MBON05 spikes cleanly drive ~25 Hz MBON20
    g_mbon05_to_m20_mv=40.0,  # Spiking MBON05_R -> spiking MBON20_L (178 syn)
    b_lal018_mv=25.0,         # Tonic LAL018 excitability (disinhibited when GABAergic MBON32 drops)
    g_mbon32_to_lal_mv=42.0,  # Spiking GABAergic MBON32_L -> LAL018_R (133 syn)
    g_mbon_exc_dn_mv=15.0,    # Direct excitatory ACh MBON -> DN (MBON35->DNg13, MBON27->DNa03)
    g_relay_inh_dn_mv=12.0,   # GABAergic MBON20 -> DNp42 inhibition (166 syn)
    g_lal018_exc_dn_mv=15.0,  # Cholinergic LAL018 -> DNa02 excitation (221 syn)
    g_mbon32_dir_inh_mv=2.5,  # Direct 48-syn GABAergic MBON32 -> DNa02 inhibition
    g_vis_mv=8.8,
    bg_exc_hz=200.0,
    bg_inh_hz=200.0,
    bg_exc_mv=2.3,
    bg_inh_mv=2.3,
    b_dn_disinh_mv=4.1,       # Baseline for disinhibitory DNp42 (~0.5 Hz initial)
    b_dn_exc_mv=-5.1,         # Baseline for direct-ACh DNg13 / DNa03 (~0.5 Hz initial)
    b_dn_lal_mv=-3.8,         # Baseline for LAL018+MBON32-driven DNa02 (~0.5 Hz initial)
)


def load_connectome_masks(path=CONNECTOME_NPZ):
    """Load exact FlyWire v783 KCg-d -> MBON dendritic efficacy masks (4, 147).

    Zero where v783 has 0 contacts; homeostatic dendritic scaling keeps total
    postsynaptic gain matched across MBONs with 36 to 111 KCg-d partners.
    """
    d = np.load(path)
    kc_to_mbon = d["kc_to_mbon"].astype(np.float64)
    dend = np.sqrt(kc_to_mbon)
    for k in range(4):
        m = dend[k] > 0.0
        n_k = float(np.sum(m))
        if n_k > 0.0:
            # Homeostatic dendritic scaling: matched total postsynaptic drive across 36..111 KCs
            dend[k, m] = (dend[k, m] / np.mean(dend[k, m])) * math.sqrt(147.0 / n_k)
    return dend, (kc_to_mbon > 0).astype(np.float64)


@njit(cache=True)
def _simulate_unified_fly_4dn(
    x_kc,
    dn_vis,
    dend_mask,
    bin_mask,
    bg_exc_spikes,      # (n, 4)
    bg_inh_spikes,      # (n, 4)
    tonic_pam_spikes,   # (n, 4) — col 0 used for global_da
    tonic_ppl1_spikes,  # (n, 4) — col 0 used for global_da
    init_pos_f,         # (4, 147)
    init_neg_f,         # (4, 147)
    init_pos_s,         # (4, 147)
    init_neg_s,         # (4, 147)
    targets_flat,       # concatenated targets for all 4 keys
    targets_starts,     # (5,) CSR offsets for keys 0..3
    global_da,          # bool: True = 1 shared animal-level PAM/PPL1 + DN efference copy
    rate,
    cost,
    omission_drive,
    miss_drive,
    # Stage 1: shared 147 spiking LIF KCs <-> ONE APL
    g_kc_in_mv,
    tau_kc_in_ad_s,
    g_kc_in_ad,
    tau_kc_m_s,
    tau_kc_sfa_s,
    g_kc_sfa_mv,
    tau_kc_syn_s,
    kc_ref_steps,
    tau_apl_s,
    g_apl_inh_mv,
    kc_norm_eps,
    # Stage 2: plasticity + STD + dual-timescale consolidation
    tau_tag_ms,
    tau_cap_tap_ms,
    tau_cap_wait_ms,
    c_wait,
    k_inh,
    da_lam,
    gamma_uM,
    da_burst_uM,
    da_ves_u,
    tau_ves_rec_s,
    c_basal,
    ec50_d1,
    n1,
    tau_camp_s,
    k_dnc,
    theta_dnc,
    tau_cons_fast_s,
    tau_cons_slow_s,
    w_slow_mix,
    ltm_anchor_rate,
    homeo_rate,
    g_fb,
    tau_mbon_s,
    w_max,
    # Stage 3: Spiking MBONs, relays, 4 distinct DNs
    v_rest,
    v_th,
    v_reset,
    tau_m_s,
    tau_syn_s,
    tau_ahp_s,
    g_ahp_mv,
    ref_steps,
    mbon_base_mv,
    g_mbon_mv,
    g_mbon32_to_27_mv,
    b_mbon20_mv,
    g_mbon05_to_m20_mv,
    b_lal018_mv,
    g_mbon32_to_lal_mv,
    g_mbon_exc_dn_mv,
    g_relay_inh_dn_mv,
    g_lal018_exc_dn_mv,
    g_mbon32_dir_inh_mv,
    g_vis_mv,
    bg_exc_mv,
    bg_inh_mv,
    b_dn_disinh_mv,
    b_dn_exc_mv,
    b_dn_lal_mv,
    # Stage 4: VNC leg MN + 2nd-order muscle twitch switch (zero hardcoded 40 ms hold!)
    neck_delay_ms,
    nmj_delay_ms,
    tau_mn_m_s,
    tau_dn_syn_s,
    g_dn_to_mn_mv,
    mn_ref_steps,
    tau_ca_s,
    tau_force_s,
    f_on,
    f_off,
    min_release_ms,
):
    """Strictly causal 200 Hz (1 ms LIF/VNC substeps) unified single-fly 4-DN simulation."""
    n, units = x_kc.shape
    dt = 0.005
    sub_steps = 5
    dt_sub = dt / sub_steps  # 1 ms

    # Dual-timescale opponent weights per MBON compartment (strictly masked by FlyWire v783!)
    w_pf = init_pos_f.copy() * bin_mask
    w_nf = init_neg_f.copy() * bin_mask
    w_ps = init_pos_s.copy() * bin_mask
    w_ns = init_neg_s.copy() * bin_mask
    w_mid = 0.5 * w_max

    # Stage 1: ONE shared spiking KC population <-> ONE GABAergic APL
    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    q_dn_ad = math.exp(-dt / tau_kc_in_ad_s)

    kc_in_ad = np.zeros(units, dtype=np.float64)
    i_kc_frame = np.zeros(units, dtype=np.float64)
    v_kc = np.full(units, v_rest, dtype=np.float64)
    ref_kc = np.zeros(units, dtype=np.int32)
    sfa_kc = np.zeros(units, dtype=np.float64)
    s_kc = np.zeros(units, dtype=np.float64)
    s_apl = 0.0
    dn_ad = dn_vis[0] if n > 0 else 0.0
    kc_spikes_total = 0
    kc_active_sum = 0.0

    # Per-compartment locally normalized KC PSC & fast/capture/cAMP traces
    x_psc = np.zeros((4, units), dtype=np.float64)
    e_fast = np.zeros((4, units), dtype=np.float64)
    e_tap = np.zeros((4, units), dtype=np.float64)
    e_wait = np.zeros((4, units), dtype=np.float64)
    camp_pt = np.zeros((4, units), dtype=np.float64)
    camp_pw = np.zeros((4, units), dtype=np.float64)
    camp_nt = np.zeros((4, units), dtype=np.float64)
    camp_nw = np.zeros((4, units), dtype=np.float64)

    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)
    q_cons_f = math.exp(-dt / tau_cons_fast_s)
    q_cons_s = math.exp(-dt / tau_cons_slow_s)
    q_mbon = math.exp(-dt / tau_mbon_s)

    c_pam = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    c_ppl1 = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)
    r_mbon_pos = np.zeros(4, dtype=np.float64)
    r_mbon_neg = np.zeros(4, dtype=np.float64)

    # Stage 3: 4 Spiking LIF MBONs + 2 Spiking LIF Relays (MBON20_L, LAL018_R) + 4 Spiking LIF DNs
    a_m = 1.0 - math.exp(-dt_sub / tau_m_s)
    q_syn = math.exp(-dt_sub / tau_syn_s)
    q_ahp = math.exp(-dt_sub / tau_ahp_s)

    v_mbon = np.full(4, v_rest, dtype=np.float64)
    ref_mbon = np.zeros(4, dtype=np.int32)
    s_mbon = np.zeros(4, dtype=np.float64)
    mbon_spikes_tot = np.zeros(4, dtype=np.int64)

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
    dn_spikes_tot = np.zeros(4, dtype=np.int64)

    # Stage 4: 4 Spiking LIF VNC Leg Motor Neurons + 2nd-Order Muscle Twitch Switches
    a_mn = 1.0 - math.exp(-dt_sub / tau_mn_m_s)
    q_dn_syn = math.exp(-dt_sub / tau_dn_syn_s)
    q_ca = math.exp(-dt_sub / tau_ca_s)
    a_f = 1.0 - math.exp(-dt_sub / tau_force_s)

    neck_len = neck_delay_ms + 1
    nmj_len = nmj_delay_ms + 1
    neck_buf = np.zeros((4, neck_len), dtype=np.int8)
    nmj_buf = np.zeros((4, nmj_len), dtype=np.int8)

    v_mn = np.full(4, v_rest, dtype=np.float64)
    ref_mn = np.zeros(4, dtype=np.int32)
    s_dn_mn = np.zeros(4, dtype=np.float64)
    ca_mus = np.zeros(4, dtype=np.float64)
    force_mus = np.zeros(4, dtype=np.float64)
    mn_spikes_tot = np.zeros(4, dtype=np.int64)

    pressed = np.zeros(4, dtype=np.int8)
    last_up_ms = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    # Live traces for documentary video (5 ms resolution)
    v_dn_trace = np.empty((4, n), dtype=np.float32)
    force_trace = np.empty((4, n), dtype=np.float32)
    dn_sp_out = np.zeros((4, n), dtype=np.int8)

    # Per-key OD9 environment judges (strictly outside the fly!)
    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)

    # Per-frame scratch
    mbon_drive = np.zeros(4, dtype=np.float64)
    dn_fired_frame = np.zeros(4, dtype=np.int8)
    any_dn_cd = 0  # Animal-level ascending corollary-discharge window (frames, 250 ms = 50 frames)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

        # 1) Stage 1: ONE shared spiking visual KC population <-> ONE GABAergic APL
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_in_ad[u]
            i_kc_frame[u] = g_kc_in_mv * tr if tr > 0.0 else 0.0
            kc_in_ad[u] = q_kc_in_ad * kc_in_ad[u] + (1.0 - q_kc_in_ad) * xi

        for _ in range(sub_steps):
            sp_frac = 0.0
            inh_apl = g_apl_inh_mv * s_apl
            for u in range(units):
                s_kc[u] *= q_kc_syn
                sfa_kc[u] *= q_kc_sfa
                if ref_kc[u] > 0:
                    ref_kc[u] -= 1
                    v_kc[u] = v_reset
                else:
                    i_u = i_kc_frame[u] - inh_apl - g_kc_sfa_mv * sfa_kc[u]
                    v_kc[u] += a_kc_m * ((v_rest + i_u) - v_kc[u])
                    if v_kc[u] >= v_th:
                        v_kc[u] = v_reset
                        ref_kc[u] = kc_ref_steps
                        s_kc[u] += 1.0
                        sfa_kc[u] += 1.0
                        sp_frac += 1.0
                        kc_spikes_total += 1
            s_apl = q_apl * s_apl + (sp_frac / units)

        # Shared axon-level presynaptic KC PSC vector (identical across γ1..γ5 compartments!)
        sq_all = kc_norm_eps * kc_norm_eps
        active_u = 0
        for u in range(units):
            val = s_kc[u]
            if val > 0.05:
                active_u += 1
            sq_all += val * val
        kc_active_sum += active_u / units
        inv_all = 1.0 / math.sqrt(sq_all)

        for k in range(4):
            for u in range(units):
                if bin_mask[k, u] > 0.0:
                    xk = s_kc[u] * inv_all
                    x_psc[k, u] = xk
                    e_fast[k, u] = q_tag * e_fast[k, u] + (1.0 - q_tag) * xk
                    e_tap[k, u] *= q_tap
                    e_wait[k, u] *= q_wait

        # 2) Stage 3 & Stage 4: Readout MBONs (with real v783 dendritic weights) -> Relays -> 4 Distinct DNs -> VNC MNs
        for k in range(4):
            mp = 0.0
            mn = 0.0
            for u in range(units):
                if bin_mask[k, u] > 0.0:
                    wp_eff = (1.0 - w_slow_mix) * w_pf[k, u] + w_slow_mix * w_ps[k, u]
                    wn_eff = (1.0 - w_slow_mix) * w_nf[k, u] + w_slow_mix * w_ns[k, u]
                    du = dend_mask[k, u] * x_psc[k, u]
                    mp += wp_eff * du
                    mn += wn_eff * du
            r_mbon_pos[k] = q_mbon * r_mbon_pos[k] + (1.0 - q_mbon) * mp
            r_mbon_neg[k] = q_mbon * r_mbon_neg[k] + (1.0 - q_mbon) * mn
            # Sign mapping strictly matched to each pathway's FlyWire v783 neurotransmitter:
            #   k=0 (MBON05 -> GABA MBON20 -> DNp42): disinhibitory (higher mp -> lower MBON20)
            #   k=1 (MBON35 ACh -> DNg13):            direct excitatory (higher mp -> higher MBON35)
            #   k=2 (MBON27 ACh -> DNa03):            direct excitatory (higher mp -> higher MBON27)
            #   k=3 (MBON32 GABA -> LAL018 / DNa02):  disinhibitory (higher mp -> lower MBON32)
            if k == 0 or k == 3:
                drv = mbon_base_mv + g_mbon_mv * (mn - mp)
            else:
                drv = mbon_base_mv + g_mbon_mv * (mp - mn)
            mbon_drive[k] = drv if drv > 0.0 else 0.0

        dn_raw = dn_vis[f]
        dn_onset = dn_ad - dn_raw
        if dn_onset < 0.0:
            dn_onset = 0.0
        dn_ad = q_dn_ad * dn_ad + (1.0 - q_dn_ad) * dn_raw
        v_vis_mv = g_vis_mv * (dn_onset / DN_VIS_SCALE)

        for k in range(4):
            dn_fired_frame[k] = 0

        for _ in range(sub_steps):
            # 2a) 4 Spiking LIF visual MBONs (+ real v783 MBON32 [GABA] -> MBON27 [ACh] 84-syn lateral inhibition)
            for k in range(4):
                s_mbon[k] *= q_syn
                if ref_mbon[k] > 0:
                    ref_mbon[k] -= 1
                    v_mbon[k] = v_reset
                else:
                    i_mb = mbon_drive[k]
                    if k == 2:
                        # Real FlyWire v783 GABAergic lateral inhibition: MBON32_L -> MBON27_L (84 syn)
                        i_mb -= g_mbon32_to_27_mv * s_mbon[3]
                    v_mbon[k] += a_m * ((v_rest + i_mb) - v_mbon[k])
                    if v_mbon[k] >= v_th:
                        v_mbon[k] = v_reset
                        ref_mbon[k] = ref_steps
                        s_mbon[k] += 1.0
                        mbon_spikes_tot[k] += 1

            # 2b) 2 Spiking LIF Relays: GABAergic MBON20_L (driven by MBON05_R) & Cholinergic LAL018_R (inhibited by MBON32_L)
            s_m20 *= q_syn
            if ref_m20 > 0:
                ref_m20 -= 1
                v_m20 = v_reset
            else:
                # MBON05_R (k=0) -> MBON20_L (178 syn)
                v_m20 += a_m * ((v_rest + b_mbon20_mv + g_mbon05_to_m20_mv * s_mbon[0]) - v_m20)
                if v_m20 >= v_th:
                    v_m20 = v_reset
                    ref_m20 = ref_steps
                    s_m20 += 1.0

            s_lal *= q_syn
            if ref_lal > 0:
                ref_lal -= 1
                v_lal = v_reset
            else:
                # LAL018_R (tonically active, inhibited by GABAergic MBON32_L [133 syn])
                i_lal = b_lal018_mv - g_mbon32_to_lal_mv * s_mbon[3]
                if i_lal < 0.0:
                    i_lal = 0.0
                v_lal += a_m * ((v_rest + i_lal) - v_lal)
                if v_lal >= v_th:
                    v_lal = v_reset
                    ref_lal = ref_steps
                    s_lal += 1.0

            # 2c) 4 Distinct Spiking LIF DNs (DNp42_L, DNg13_L, DNa03_R, DNa02_R)
            for k in range(4):
                bg_step = (bg_exc_mv * bg_exc_spikes[f, k] - bg_inh_mv * bg_inh_spikes[f, k]) / sub_steps
                s_bg[k] = q_syn * s_bg[k] + bg_step
                s_ahp[k] *= q_ahp

                dn_sp_1ms = 0
                if ref_dn[k] > 0:
                    ref_dn[k] -= 1
                    v_dn[k] = v_reset
                else:
                    if k == 0:
                        # DNp42_L: disinhibited by GABAergic MBON20_L (166 syn)
                        i_dn = b_dn_disinh_mv + v_vis_mv + s_bg[k] - g_relay_inh_dn_mv * s_m20 - g_ahp_mv * s_ahp[k]
                    elif k == 1:
                        # DNg13_L: directly excited by cholinergic MBON35_L (109 syn)
                        i_dn = b_dn_exc_mv + v_vis_mv + s_bg[k] + g_mbon_exc_dn_mv * s_mbon[1] - g_ahp_mv * s_ahp[k]
                    elif k == 2:
                        # DNa03_R: directly excited by cholinergic MBON27_L (90 syn)
                        i_dn = b_dn_exc_mv + v_vis_mv + s_bg[k] + g_mbon_exc_dn_mv * s_mbon[2] - g_ahp_mv * s_ahp[k]
                    else:
                        # DNa02_R: excited by cholinergic LAL018_R (221 syn) + direct GABAergic MBON32_L (48 syn)
                        i_dn = (
                            b_dn_lal_mv + v_vis_mv + s_bg[k]
                            + g_lal018_exc_dn_mv * s_lal
                            - g_mbon32_dir_inh_mv * s_mbon[3]
                            - g_ahp_mv * s_ahp[k]
                        )
                    v_dn[k] += a_m * ((v_rest + i_dn) - v_dn[k])
                    if v_dn[k] >= v_th:
                        v_dn[k] = v_reset
                        ref_dn[k] = ref_steps
                        s_ahp[k] += 1.0
                        dn_sp_1ms = 1
                        dn_fired_frame[k] = 1
                        dn_spikes_tot[k] += 1

                # 2d) Stage 4: Cervical connective delay -> Spiking LIF VNC Leg MN -> NMJ delay -> Muscle Twitch Force
                neck_buf[k, step_ms % neck_len] = dn_sp_1ms
                dn_arr = neck_buf[k, (step_ms - neck_delay_ms) % neck_len] if step_ms >= neck_delay_ms else 0

                s_dn_mn[k] = q_dn_syn * s_dn_mn[k] + float(dn_arr)
                mn_fired = 0
                if ref_mn[k] > 0:
                    ref_mn[k] -= 1
                    v_mn[k] = v_reset
                else:
                    v_mn[k] += a_mn * ((v_rest + g_dn_to_mn_mv * s_dn_mn[k]) - v_mn[k])
                    if v_mn[k] >= v_th:
                        v_mn[k] = v_reset
                        ref_mn[k] = mn_ref_steps
                        mn_fired = 1
                        mn_spikes_tot[k] += 1

                nmj_buf[k, step_ms % nmj_len] = mn_fired
                nmj_arr = nmj_buf[k, (step_ms - nmj_delay_ms) % nmj_len] if step_ms >= nmj_delay_ms else 0
                ca_mus[k] = q_ca * ca_mus[k] + float(nmj_arr)
                force_mus[k] += a_f * (ca_mus[k] - force_mus[k])

            step_ms += 1

        # Record 5 ms traces & evaluate biophysical micro-switch press/release (zero hardcoded hold!)
        any_dn_now = (dn_fired_frame[0] + dn_fired_frame[1] + dn_fired_frame[2] + dn_fired_frame[3]) > 0
        if any_dn_now:
            any_dn_cd = 50  # 250 ms ascending motor corollary discharge across the fly
        elif any_dn_cd > 0:
            any_dn_cd -= 1

        for k in range(4):
            v_dn_trace[k, f] = v_dn[k]
            force_trace[k, f] = force_mus[k]
            dn_sp_out[k, f] = dn_fired_frame[k]
            new_down_k[k] = 0

            if pressed[k] == 0 and force_mus[k] >= f_on and (t - last_up_ms[k] >= min_release_ms) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and force_mus[k] <= f_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up_ms[k] = t

            # Causal DN motor efference copy onto THIS compartment's visual KC synapses
            if dn_fired_frame[k] == 1:
                for u in range(units):
                    if bin_mask[k, u] > 0.0:
                        e_tap[k, u] = e_fast[k, u]
                if global_da:
                    for u in range(units):
                        e_wait[k, u] = 0.0
            elif global_da and any_dn_cd > 0:
                # Animal acted recently: clear wait-exploration so global DA only credits the acting DN!
                for u in range(units):
                    e_wait[k, u] *= 0.85
            else:
                for u in range(units):
                    if bin_mask[k, u] > 0.0:
                        eff = e_fast[k, u] - k_inh * e_tap[k, u]
                        if eff > 0.0:
                            e_wait[k, u] += c_wait * (1.0 - q_wait) * eff

        # 3) Environment OD9 judge for each key (strictly outside the fly!)
        any_pos = 0.0
        any_neg = 0.0
        any_omission = 0.0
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
                # Scale miss utility (-1.0) to miss_drive so omission & wrong-press PPL1 bursts are balanced under n1=2!
                any_neg += (-emitted_k[k]) * miss_drive
            elif ev:
                any_omission += omission_drive

        # 4) Stage 2: Live real-fly resting tonic DA + Presynaptic STD + Dop1R1/dunce + Dual-Timescale Consolidation
        if rate > 0.0:
            # Update vesicle pools & tonic DA
            n_da = 1 if global_da else 4
            for d_i in range(n_da):
                c_pam[d_i] = c_pam[d_i] * q_da + gamma_uM * tonic_pam_spikes[f, d_i]
                c_ppl1[d_i] = c_ppl1[d_i] * q_da + gamma_uM * tonic_ppl1_spikes[f, d_i]
                ves_pam[d_i] = 1.0 - q_ves * (1.0 - ves_pam[d_i])
                ves_ppl1[d_i] = 1.0 - q_ves * (1.0 - ves_ppl1[d_i])

            if global_da:
                # ONE shared animal-level PAM/PPL1 valence signal!
                fb_mean = 0.0
                for k in range(4):
                    fb_mean += g_fb * (r_mbon_pos[k] - r_mbon_neg[k])
                fb_mean *= 0.25
                if any_pos > 0.0:
                    net_p = any_pos - cost - fb_mean
                    if net_p > 0.0:
                        rel_p = da_burst_uM * net_p * ves_pam[0]
                        ves_pam[0] *= (1.0 - da_ves_u)
                        c_pam[0] = (c_pam[0] if c_pam[0] > c_basal else c_basal) + rel_p
                if any_neg > 0.0 or any_omission > 0.0:
                    net_n = any_neg + any_omission + (fb_mean if fb_mean > 0.0 else 0.0)
                    if net_n > 0.0:
                        rel_n = da_burst_uM * net_n * ves_ppl1[0]
                        ves_ppl1[0] *= (1.0 - da_ves_u)
                        c_ppl1[0] = (c_ppl1[0] if c_ppl1[0] > c_basal else c_basal) + rel_n
                for k in range(1, 4):
                    c_pam[k] = c_pam[0]
                    c_ppl1[k] = c_ppl1[0]
            else:
                for k in range(4):
                    fb_pred = g_fb * (r_mbon_pos[k] - r_mbon_neg[k])
                    ev = new_down_k[k] == 1
                    p_sig = emitted_k[k]
                    if p_sig != 0.0:
                        scaled_p = p_sig if p_sig > 0.0 else p_sig * miss_drive
                        net_sig = scaled_p - (cost if ev else 0.0) - fb_pred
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

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt
            for k in range(4):
                dc_pam = c_pam[k] - c_basal
                dc_ppl1 = c_ppl1[k] - c_basal
                g1_pam = (dc_pam ** n1) / (dc_pam ** n1 + ec50_d1 ** n1) if dc_pam > 0.0 else 0.0
                g1_ppl1 = (dc_ppl1 ** n1) / (dc_ppl1 ** n1 + ec50_d1 ** n1) if dc_ppl1 > 0.0 else 0.0

                for u in range(units):
                    if bin_mask[k, u] <= 0.0:
                        continue
                    camp_pt[k, u] = q_camp * camp_pt[k, u] + (1.0 - q_camp) * (e_tap[k, u] * g1_pam / k_dnc)
                    camp_pw[k, u] = q_camp * camp_pw[k, u] + (1.0 - q_camp) * (e_wait[k, u] * g1_pam / k_dnc)
                    camp_nt[k, u] = q_camp * camp_nt[k, u] + (1.0 - q_camp) * (e_tap[k, u] * g1_ppl1 / k_dnc)
                    camp_nw[k, u] = q_camp * camp_nw[k, u] + (1.0 - q_camp) * (e_wait[k, u] * g1_ppl1 / k_dnc)

                    phi_pt = camp_pt[k, u] - theta_dnc
                    phi_pw = camp_pw[k, u] - theta_dnc
                    phi_nt = camp_nt[k, u] - theta_dnc
                    phi_nw = camp_nw[k, u] - theta_dnc

                    dp = 0.0
                    dn = 0.0
                    if phi_pt > 0.0:
                        dp += rate * phi_pt * (w_max - w_pf[k, u]) / w_max
                        dn -= rate * phi_pt * w_nf[k, u] / w_max
                    if phi_pw > 0.0 and not global_da:
                        # Under global_da, another key's hit must NOT punish non-acting keys!
                        dp -= rate * phi_pw * w_pf[k, u] / w_max
                        dn += rate * phi_pw * (w_max - w_nf[k, u]) / w_max
                    if phi_nt > 0.0:
                        dp -= rate * phi_nt * w_pf[k, u] / w_max
                        dn += rate * phi_nt * (w_max - w_nf[k, u]) / w_max
                    if phi_nw > 0.0 and (not global_da or any_dn_cd == 0):
                        # Gentle exploration drive strictly on missed visual patterns (zero during motor corollary window)
                        dp += rate * phi_nw * (w_max - w_pf[k, u]) / w_max
                        dn -= rate * phi_nw * w_nf[k, u] / w_max

                    dp += h_step * (w_mid - w_pf[k, u]) + anc_step * (w_ps[k, u] - w_pf[k, u])
                    dn += h_step * (w_mid - w_nf[k, u]) + anc_step * (w_ns[k, u] - w_nf[k, u])

                    wp = w_pf[k, u] + dp
                    w_pf[k, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = w_nf[k, u] + dn
                    w_nf[k, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)

                    # Dual-timescale MB consolidation (fast γ2 + slow consolidated γ4/γ5)
                    w_ps[k, u] = q_cons_s * w_ps[k, u] + (1.0 - q_cons_s) * w_pf[k, u]
                    w_ns[k, u] = q_cons_s * w_ns[k, u] + (1.0 - q_cons_s) * w_nf[k, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    kc_hz = kc_spikes_total / (n * 0.005 * units)
    kc_act = kc_active_sum / n
    return (
        downs, ups, n_down, n_up,
        w_pf, w_nf, w_ps, w_ns,
        v_dn_trace, force_trace, dn_sp_out,
        mbon_spikes_tot, dn_spikes_tot, mn_spikes_tot,
        kc_hz, kc_act,
    )


def run_unified_4dn_episode(
    kc, dn_vis, targets_per_key, *, rng_seed, rate, global_da=False,
    init_state=None, cfg=DEFAULT_FLY4DN_CFG, vnc=VNC_PARAMS,
    params: ReceptorParams = RELIEF_PARAMS, visual_off=False, real_tonic_da=True,
):
    """Run one complete 4-key episode inside ONE unified single-fly 4-DN + VNC brain."""
    dend_mask, bin_mask = load_connectome_masks()
    n, units = kc.shape
    w_max = float(cfg["w_max"])
    if init_state is None:
        wpf0 = np.full((4, units), 0.5 * w_max, dtype=np.float64) * bin_mask
        wnf0 = np.full((4, units), 0.5 * w_max, dtype=np.float64) * bin_mask
        wps0 = wpf0.copy()
        wns0 = wnf0.copy()
    else:
        wpf0, wnf0, wps0, wns0 = [np.asarray(a, dtype=np.float64) for a in init_state]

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

    kc_in = np.zeros_like(kc, dtype=np.float64) if visual_off else np.asarray(kc, dtype=np.float64)
    dn_in = np.zeros_like(dn_vis, dtype=np.float64) if visual_off else np.asarray(dn_vis, dtype=np.float64)

    (
        downs_mat, ups_mat, n_down, n_up,
        wpf, wnf, wps, wns,
        v_dn, force, dn_sp,
        mbon_tot, dn_tot, mn_tot,
        kc_hz, kc_act,
    ) = _simulate_unified_fly_4dn(
        kc_in, dn_in, dend_mask, bin_mask,
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf0, wnf0, wps0, wns0,
        t_flat, starts, bool(global_da),
        float(rate), float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
        float(cfg["g_apl_inh_mv"]), float(cfg["kc_norm_eps"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(LAMBDA), float(params.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(params.c_basal_uM), float(params.ec50_d1_uM), float(params.n1),
        float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        float(cfg["tau_cons_fast_s"]), float(cfg["tau_cons_slow_s"]), float(cfg["w_slow_mix"]),
        float(cfg["ltm_anchor_rate"]), float(cfg["homeo_rate"]), float(cfg["g_fb"]), float(cfg["tau_mbon_s"]), w_max,
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]),
        float(cfg["tau_m_s"]), float(cfg["tau_syn_s"]), float(cfg["tau_ahp_s"]),
        float(cfg["g_ahp_mv"]), int(cfg["ref_steps"]),
        float(cfg["mbon_base_mv"]), float(cfg["g_mbon_mv"]), float(cfg["g_mbon32_to_27_mv"]),
        float(cfg["b_mbon20_mv"]), float(cfg["g_mbon05_to_m20_mv"]),
        float(cfg["b_lal018_mv"]), float(cfg["g_mbon32_to_lal_mv"]),
        float(cfg["g_mbon_exc_dn_mv"]), float(cfg["g_relay_inh_dn_mv"]),
        float(cfg["g_lal018_exc_dn_mv"]), float(cfg["g_mbon32_dir_inh_mv"]),
        float(cfg["g_vis_mv"]), float(cfg["bg_exc_mv"]), float(cfg["bg_inh_mv"]),
        float(cfg["b_dn_disinh_mv"]), float(cfg["b_dn_exc_mv"]), float(cfg["b_dn_lal_mv"]),
        int(vnc["neck_delay_ms"]), int(vnc["nmj_delay_ms"]),
        float(vnc["tau_mn_m_s"]), float(vnc["tau_dn_syn_s"]), float(vnc["g_dn_to_mn_mv"]),
        int(vnc["mn_ref_steps"]), float(vnc["tau_ca_s"]), float(vnc["tau_force_s"]),
        float(vnc["f_on"]), float(vnc["f_off"]), int(vnc["min_release_ms"]),
    )

    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(vnc["min_release_ms"]))

    dur_s = n * 0.005
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        state=(wpf, wnf, wps, wns),
        v_dn=v_dn,
        force=force,
        dn_spikes=dn_sp,
        kc_hz=float(kc_hz),
        kc_active_frac=float(kc_act),
        mbon_hz=[float(mbon_tot[k] / dur_s) for k in range(4)],
        dn_hz=[float(dn_tot[k] / dur_s) for k in range(4)],
        mn_hz=[float(mn_tot[k] / dur_s) for k in range(4)],
        mean_hold_ms=holds,
    )


def render_4dn_video(out, seed, logs, fps=25):
    """Render 4-DN + VNC muscle-twitch documentary H.264 MP4 on the unseen 32-bar song."""
    from PIL import Image, ImageDraw
    import imageio_ffmpeg as video
    from behavior.records import replay_score
    from vision.followup_replay import BLUE, CORAL, DIM, EMPTY, MINT, WHITE, text

    bank, ids, targets = movie(seed, "song")
    dest = out / f"fly4dn_{seed}.mp4"
    writer = video.write_frames(
        str(dest), (1280, 720), fps=fps, codec="libx264", quality=8, macro_block_size=1
    )
    writer.send(None)

    # Precompute OD9 judgments per key for both clips (strictly documentary overlay outside the fly!)
    clips = [
        (logs["initial"], 0, 1000, f"Seed {seed} · Untrained unified 4-DN + VNC fly (song)"),
        (logs["trained"], 0, 1400, f"Seed {seed} · Trained unified 4-DN + VNC fly (song)"),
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
            text(d, 58, 40, "RHYTHM SWARM     /     UNIFIED SINGLE-FLY 4-DN + SPIKING VNC CIRCUIT", 19, MINT, True)
            text(d, 58, 80, title, 31, WHITE, True)
            text(d, 58, 162, "Seen by the fly (4 lanes, 416x416)", 21, DIM)
            text(d, 560, 162, "4 Real FlyWire v783 DNs -> VNC Muscle Twitch -> Keys", 20, DIM)
            text(d, 560, 340, "Live LIF DN V_m (mint) & VNC Muscle Twitch Force F (blue, F_on dashed)", 18, DIM)
            text(d, 58, 660, "200 Hz / 8x slow-mo / 147 LIF KCg-d -> 4 real MBONs -> DNp42/DNg13/DNa03/DNa02 -> LIF VNC MN -> muscle switch", 15, DIM)

            pixels = {}
            for f in range(start, stop):
                key_idx = int(ids[f])
                if key_idx not in pixels:
                    pixels[key_idx] = Image.fromarray(np.rint(bank[key_idx] * 255).astype("uint8"))
                im = base.copy()
                im.paste(pixels[key_idx], (58, 204))
                d = ImageDraw.Draw(im)
                t = (f + 1) * 5

                # Screen left-to-right order: lane 0..3 -> key k = KEYS[ln]
                for ln in range(4):
                    k = KEYS[ln]
                    down, up = res["downs"][k], res["ups"][k]
                    cnt = int(down.searchsorted(t, side="right"))
                    pressed = cnt > 0 and t < up[cnt - 1]
                    bx = 560 + ln * 168
                    d.rounded_rectangle((bx, 204, bx + 150, 314), 12, MINT if pressed else EMPTY)
                    text(d, bx + 58, 214, LANE_NAMES[ln], 32, "#0b1420" if pressed else WHITE, True)
                    text(d, bx + 28, 256, dn_short[k], 15, "#0b1420" if pressed else BLUE, True)
                    judg = judg_k[k]
                    j_i = int(judg[:, 0].searchsorted(t, side="right"))
                    if j_i:
                        rc = int(judg[j_i - 1, 1])
                        col = MINT if rc <= 1 else (BLUE if rc < 5 else CORAL)
                        text(d, bx + 22, 282, NAMES[rc], 15, "#0b1420" if pressed else col, True)

                    # Strip for DN V_m (mint) + VNC muscle force F (blue)
                    y0 = 374 + ln * 66
                    d.rounded_rectangle((560, y0, 1218, y0 + 56), 8, EMPTY)
                    text(d, 568, y0 + 8, f"{LANE_NAMES[ln]}", 15, WHITE, True)
                    text(d, 568, y0 + 28, dn_short[k][:5], 13, DIM)

                    w_start = max(0, f - 299)
                    v_seg = res["v_dn"][k, w_start : f + 1]
                    sp_seg = res["dn_spikes"][k, w_start : f + 1]
                    f_seg = res["force"][k, w_start : f + 1]

                    def map_v(mv, top=y0):
                        frac = max(0.0, min(1.0, (mv + 65.0) / 30.0))
                        return int(top + 50 - frac * 44)

                    def map_f(fv, top=y0):
                        frac = max(0.0, min(1.0, fv / 0.32))
                        return int(top + 50 - frac * 44)

                    y_th = map_v(-45.0)
                    y_fon = map_f(VNC_PARAMS["f_on"])
                    d.line([(624, y_th), (1212, y_th)], fill=CORAL, width=1)
                    d.line([(624, y_fon), (1212, y_fon)], fill="#3b5e85", width=1)
                    if len(v_seg) > 1:
                        pts_v = [(int(626 + (i / 299.0) * 582), map_v(float(v_seg[i]))) for i in range(len(v_seg))]
                        pts_f = [(int(626 + (i / 299.0) * 582), map_f(float(f_seg[i]))) for i in range(len(f_seg))]
                        d.line(pts_v, fill=MINT, width=2)
                        d.line(pts_f, fill=BLUE, width=2)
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
                mean_hold_ms=[float(np.mean([r["mean_hold_ms"][k] for r in rows])) for k in range(4)],
            )
    return agg


def render_readme(summary):
    lines = [
        "# Unified Single-Fly 4-DN + Spiking VNC Muscle-Twitch Study (`bio-fly-4dn-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](fly4dn_7201.mp4) · [Connectome & VNC audit](../vnc-motor-001/README.md) · [Implementation](../../synapses/bio_fly_4dn.py)",
        "",
        "Replaces the 4×-cloned `DNp42` architecture ([bio-lanes-001](../bio-lanes-001/README.md)) and hardcoded `40 ms` key-hold timer with **ONE single unified adult female *Drosophila melanogaster* (FlyWire FAFB v783) brain** tested on three fresh unseen 4-lane seeds (`7201–7203`):",
        "1. **One shared spiking visual mushroom body:** `147` spiking LIF `KCg-d` neurons ↔ ONE global GABAergic `APL` interneuron (`1 ms` integration, `6.9 Hz`, `17.3%` active).",
        "2. **Four distinct real visual-KC MBON compartments → four distinct real descending neurons** with exact FlyWire v783 `KCg-d → MBON` synapse masks (zero-contact KCs permanently `0`), real spiking LIF MBONs & relays, and real `MBON32_L (GABA) → MBON27_L (ACh)` (`84` syn) lateral inhibition:",
        "   - `DNp42_L` ← `MBON20_L (GABA)` ← `MBON05_R` (`γ4`, `111/147` KCs)",
        "   - `DNg13_L` ← `MBON35_L` (`γ2`, ACh, direct `109` syn, `36/147` KCs)",
        "   - `DNa03_R` ← `MBON27_L` (`γ5d`, ACh, direct `90` syn, `109/147` KCs)",
        "   - `DNa02_R` ← `LAL018_R (ACh)` + direct `MBON32_L (GABA)` (`γ2`, `80/147` KCs)",
        "3. **Spiking VNC leg motor neurons (`MN0..3`) + 2nd-order neuromuscular twitch switches** (`5 ms` neck + `5 ms` NMJ delay, `tau_ca = 8 ms`, `tau_force = 22 ms`, natural `~42 ms` single-twitch hold; zero hardcoded `40 ms` timer).",
        "4. **Validated Huang & Luo (2024) Dop1R1/Dop1R2 + live real-fly resting tonic DA** + Tsodyks-Markram presynaptic DAN vesicle STD + 5-min consolidated LTM (Aso & Rubin 2016/2020) — **identical parameters across `singles_train` and dense `practice`, and across both `compartment_da` and `global_da`.**",
        "",
    ]

    for reg, heading in (
        ("compartment_da", "## Regime 1 · Compartment-Specific Valence Dopamine (3-Seed Means, `7201–7203`)"),
        ("global_da", "## Regime 2 · True Single-Fly Global Animal-Level Dopamine + DN Efference Copy (Zero Per-Key Reward Routing)"),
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
            ("song", ("initial", "inherited", "inherited_rotated", "trained", "rotated", "visual_off")),
        ):
            for arm in arms:
                r = m[phase][arm]
                ch_str = (
                    f"{r['chord_all_first_great']*100:.2f}% ({r['chord_all_fg_total']}/{r['chords_total']})"
                    if r["chords_total"] else "—"
                )
                lines.append(
                    f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | {r['exact_keys']*100:.2f}% | "
                    f"{r['all_first_great']*100:.2f}% | {ch_str} | {r['first_great_per_note']*100:.2f}% | "
                    f"{r['utility']:+.3f} | {r['excess_per_note']:.3f} | {r['total_downs']:.1f} |"
                )
        lines.append("")

    lines.extend([
        "## Replay & Verification",
        "",
        "Run `python -m synapses.bio_fly_4dn --verify` (requires `results/vnc-motor-001/connectome_4dn.npz` and `runs/bio-lanes-001/`).",
        "",
    ])
    return "\n".join(lines)


def run_study(out=OUT, cfg=DEFAULT_FLY4DN_CFG, seeds=LANE_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        seeds=list(seeds),
        keys=list(KEYS),
        mbon_order=list(KEY_TO_MBON),
        dn_order=list(KEY_TO_DN),
        config=cfg,
        vnc_params=VNC_PARAMS,
        per_seed={},
    )
    video_logs = None

    for seed in seeds:
        kc_st, dn_st, t_st, _, _, _ = load_lane_stream(seed, "singles_train")
        kc_si, dn_si, t_si, _, _, _ = load_lane_stream(seed, "singles")
        kc_ch, dn_ch, t_ch, _, _, _ = load_lane_stream(seed, "chords")
        kc_pr, dn_pr, t_pr, _, _, _ = load_lane_stream(seed, "practice")
        kc_sg, dn_sg, t_sg, _, _, _ = load_lane_stream(seed, "song")

        summary["per_seed"][str(seed)] = {}
        for regime, gda in (("compartment_da", False), ("global_da", True)):
            reg_row = {}
            reg_off = 0 if not gda else 5000

            # 1) Stage 9 training (4,000 single notes across 4 lanes)
            tr = run_unified_4dn_episode(
                kc_st, dn_st, t_st, rng_seed=seed * 100 + reg_off + 1,
                rate=cfg["rate"], global_da=gda, cfg=cfg,
            )

            # 2) Stage 9 held-out singles & simultaneous 2-key chords
            for phase, (kc_e, dn_e, t_e, p_off) in (
                ("singles", (kc_si, dn_si, t_si, 10)),
                ("chords", (kc_ch, dn_ch, t_ch, 20)),
            ):
                reg_row[phase] = {}
                for arm in ("initial", "trained", "visual_off"):
                    st_in = None if arm == "initial" else tr["state"]
                    r = run_unified_4dn_episode(
                        kc_e, dn_e, t_e, rng_seed=seed * 100 + reg_off + p_off,
                        rate=0.0, global_da=gda, init_state=st_in, cfg=cfg,
                        visual_off=(arm == "visual_off"),
                    )
                    meta = dict(
                        kc_hz=r["kc_hz"],
                        mbon_hz=r["mbon_hz"],
                        dn_hz=r["dn_hz"],
                        mn_hz=r["mn_hz"],
                        mean_hold_ms=r["mean_hold_ms"],
                    )
                    reg_row[phase][arm] = score_four_keys(seed, phase, r["downs"], t_e, meta_rates=meta)
                    if arm == "trained":
                        reg_row[phase]["rotated"] = score_four_keys(seed, phase, r["downs"], t_e, rotate=True, meta_rates=meta)

            # 3) Stage 10 dense sequence practice (128 bars = 800 notes, SAME rate, inheriting singles state)
            pr = run_unified_4dn_episode(
                kc_pr, dn_pr, t_pr, rng_seed=seed * 100 + reg_off + 30,
                rate=cfg["rate"], global_da=gda, init_state=tr["state"], cfg=cfg,
            )

            # 4) Stage 10 held-out 32-bar song (212 taps, 28 two-note chords)
            reg_row["song"] = {}
            song_logs = {}
            for arm in ("initial", "inherited", "trained", "visual_off"):
                if arm == "initial":
                    st_in = None
                elif arm == "inherited":
                    st_in = tr["state"]
                else:
                    st_in = pr["state"]
                r = run_unified_4dn_episode(
                    kc_sg, dn_sg, t_sg, rng_seed=seed * 100 + reg_off + 40,
                    rate=0.0, global_da=gda, init_state=st_in, cfg=cfg,
                    visual_off=(arm == "visual_off"),
                )
                meta = dict(
                    kc_hz=r["kc_hz"],
                    mbon_hz=r["mbon_hz"],
                    dn_hz=r["dn_hz"],
                    mn_hz=r["mn_hz"],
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
                f"chords={reg_row['chords']['trained']['lazer_acc']*100:.1f}% "
                f"(ex={reg_row['chords']['trained']['chord_exact_keys']*100:.1f}% vs rot={reg_row['chords']['rotated']['chord_exact_keys']*100:.1f}%) | "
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
        assert archived == summary, "bio-fly-4dn-001 summary mismatch"
        return summary

    vid_meta = render_4dn_video(out, seeds[0], video_logs)
    write(out / "study.json", dict(
        name="bio-fly-4dn-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(seeds),
        mbon_order=list(KEY_TO_MBON),
        dn_order=list(KEY_TO_DN),
        config=cfg,
        vnc_params=VNC_PARAMS,
        connectome_sha256=sha(CONNECTOME_NPZ),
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
        for phase in ("singles", "chords", "song"):
            for arm, row in res["means"][reg][phase].items():
                print(
                    f"  {phase:7s} {arm:18s}: acc={row['lazer_acc']*100:5.2f}%  "
                    f"exact={row['exact_keys']*100:5.2f}%  fg={row['first_great_per_note']*100:5.2f}%  "
                    f"util={row['utility']:+.3f}  downs={row['total_downs']:6.1f}"
                )

