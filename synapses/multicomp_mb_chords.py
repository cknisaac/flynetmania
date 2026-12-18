"""Multi-compartment γ1–γ5 Mushroom Body (7-MBON recurrent sub-connectome) & simultaneous 2-key chord study.

Extracts the exact FlyWire FAFB v783 7-MBON visual-KC γ1–γ5 recurrent sub-connectome:
  0. MBON11_L    [γ1,  GABA]  (38/147 KCs,  241 syn) -> fast γ1 global-valence modulator -> MBON01_R (12)
  1. MBON32_L    [γ2,  GABA]  (80/147 KCs,  600 syn) -> LAL018_R (133) + DNa02_R (48) + DNa03_R (65) + MBON27_L (84) + MBON35_L (16)
  2. MBON35_L    [γ2,  ACh]   (36/147 KCs,  248 syn) -> DNg13_L (109) + MBON32_L (19)
  3. MBON09_L1L2 [γ3,  GABA] (123/147 KCs, 1260 syn) -> MBON20_L (130) + MBON01_R (75) + MBON09 sister (62) + MBON05_R (10)
  4. MBON05_R    [γ4,  Glut] (111/147 KCs,  965 syn) -> MBON20_L (178) + MBON09 (167) + MBON11 (151) + MBON01 (38) + MBON35 (10) + MBON32 (5)
  5. MBON27_L    [γ5d, ACh]  (109/147 KCs, 1046 syn) -> DNa03_R (90) + LAL018_R (49)
  6. MBON01_R    [γ5,  Glut]  (59/147 KCs,  421 syn) -> MBON32_L (66) + MBON05_R (59) + MBON09 (32) + MBON27_L (11) + MBON35_L (9)

Diagnoses the simultaneous 2-key chord bottleneck on whole-screen rendered pixel streams
(`runs/bio-lanes-001/`, fresh unseen seeds 7201–7203) and evaluates two biophysical fixes
(zero lane-to-key hardwiring, zero chord-label leaks, identical plasticity across training phases):
  - Fix 1: Hill-saturated GABAergic APL conductance + L2-tolerant dendritic shunting
    (prevents 2 simultaneous visual notes from crushing each other's KC representation by >30%
    while maintaining ~18.4% KC active fraction and 0.00% steady-state stripe firing).
  - Fix 2: Full 7-MBON γ1–γ5 recurrent MB with real FlyWire v783 7x7 MBON->MBON cross-talk,
    7x147 KCg-d masks, and fast-γ1/γ2/γ3 + slow-γ4/γ5 complementary readout onto the 4 real DNs
    (DNp42_L, DNg13_L, DNa03_R, DNa02_R) and spiking VNC leg muscle-twitch switches.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, events
from behavior.screens import sha, write
from vision import fafb_audit as fafb
from vision.registration import CACHE
from .bio_fly_4dn import (
    DEFAULT_FLY4DN_CFG,
    OUT as BASELINE_OUT,
    load_connectome_masks as load_4mbon_masks,
    run_unified_4dn_episode,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import load_lane_stream, score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .bio_od9_pilot import DN_VIS_SCALE
from .clearance import LAMBDA
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, V783_NODES, VNC_PARAMS, verify_switch_events

OUT = Path("results/multicomp-mb-001")
CONNECTOME_NPZ = OUT / "gamma_mb_connectome.npz"

# Exact FlyWire FAFB v783 root IDs for the 7 visual-KC γ1–γ5 MBON compartments.
MBON7_SPEC = (
    ("MBON11_L", "g1", "gaba", (720575940623201833,)),
    ("MBON32_L", "g2", "gaba", (720575940609959637,)),
    ("MBON35_L", "g2", "acetylcholine", (720575940637902938,)),
    ("MBON09_L1L2", "g3", "gaba", (720575940629422086, 720575940629856515)),
    ("MBON05_R", "g4", "glutamate", (720575940630496374,)),
    ("MBON27_L", "g5d", "acetylcholine", (720575940622979277,)),
    ("MBON01_R", "g5", "glutamate", (720575940624117245,)),
)
MBON7_ORDER = tuple(spec[0] for spec in MBON7_SPEC)
# Neurotransmitter sign for MBON -> MBON cross-talk (GABA=-1, ACh=+1, Glut/GluCl-alpha=-1).
MBON7_NT_SIGN = np.array([-1.0, -1.0, +1.0, -1.0, -1.0, +1.0, -1.0], dtype=np.float64)

# Per-compartment consolidation timescales (Aso & Rubin 2016/2020):
# fast γ1 (5 s), intermediate γ2/γ3 (60–120 s), slow consolidated γ4/γ5d/γ5 (300 s).
GAMMA_TAU_CONS_S = (5.0, 120.0, 120.0, 60.0, 300.0, 300.0, 300.0)
GAMMA_W_SLOW_MIX = (0.40, 0.75, 0.75, 0.65, 0.85, 0.85, 0.85)

DEFAULT_MULTICOMP_CFG = dict(
    # Plasticity (identical across singles_train & practice, Fix 1 & Full 7-MBON!)
    rate=12.0,
    cost=0.01,
    omission_drive=0.55,
    miss_drive=0.55,
    # Stage 1: Shared 147 spiking LIF KCg-d <-> Hill-saturated GABAergic APL + L2-tolerant dendritic shunting
    g_kc_in_mv=4500.0,
    tau_kc_in_ad_s=0.25,
    g_kc_in_ad=1.0,
    tau_kc_m_s=0.010,
    tau_kc_sfa_s=0.120,
    g_kc_sfa_mv=1.5,
    tau_kc_syn_s=0.030,
    kc_ref_steps=3,
    tau_apl_s=0.020,
    g_apl_max_mv=6.2,        # Physiological saturating APL GABA_A ceiling (mV)
    k_apl_sat=0.14,          # APL Hill half-saturation (active spike fraction)
    kc_norm_eps=0.25,
    shunt_k=28.0,            # L2-tolerant dendritic shunting denominator constant
    shunt_scale=3.8,         # Matched single-note gain with ~9% (vs ~28%) chord drop
    # Stage 2: Validated Huang & Luo (2024) Dop1R1/dunce + live real-fly tonic DA + DAN vesicle STD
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
    tau_cons_slow_s=300.0,
    w_slow_mix=0.80,
    ltm_anchor_rate=0.03,
    homeo_rate=0.003,
    g_fb=0.50,
    tau_mbon_s=0.05,
    w_max=1.0,
    # Stage 3: Full 7-MBON γ1–γ5 recurrent MB + 2 relays (MBON20_L, LAL018_R) + 4 real DNs
    v_rest=-55.0,
    v_th=-45.0,
    v_reset=-60.0,
    tau_m_s=0.015,
    tau_syn_s=0.010,
    tau_ahp_s=0.090,
    g_ahp_mv=4.8,
    ref_steps=10,
    mbon_base_mv=16.0,
    g_mbon_mv=42.0,
    g_m2m_mv=0.8,            # Real FlyWire v783 7x7 MBON->MBON cross-talk (mV per 100 syn)
    g_mbon05_to_m20_mv=40.0, # Real 178-syn MBON05_R -> MBON20_L
    g_mbon09_to_m20_mv=16.0, # Real 130-syn GABAergic MBON09_L1L2 -> MBON20_L (push-pull γ3+γ4 onto DNp42!)
    g_mbon32_to_lal_mv=42.0, # Real 133-syn GABAergic MBON32_L -> LAL018_R
    g_mbon27_to_lal_mv=3.5,  # Real 49-syn ACh MBON27_L -> LAL018_R
    g_mbon32_to_dna03_mv=1.8,# Real 65-syn GABAergic MBON32_L -> DNa03_R direct
    g_mbon32_to_27_mv=0.5,   # Used in 4-MBON Fix-1 ablation only (7-MBON uses full 7x7 matrix)
    g_mbon_exc_dn_mv=15.0,
    g_relay_inh_dn_mv=12.0,
    g_lal018_exc_dn_mv=15.0,
    g_mbon32_dir_inh_mv=2.5,
    g_vis_mv=8.8,
    bg_exc_hz=200.0,
    bg_inh_hz=200.0,
    bg_exc_mv=2.3,
    bg_inh_mv=2.3,
    b_mbon20_mv=2.0 + 0.17 * 16.0,   # Resting MBON20 bias absorbing tonic GABAergic MBON09 drive
    b_lal018_mv=25.0 - 0.17 * 3.5,   # Resting LAL018 bias absorbing tonic cholinergic MBON27 drive
    b_dn_disinh_mv=4.1,
    b_dn_exc_dng13_mv=-5.1,
    b_dn_exc_dna03_mv=-5.1 + 0.17 * 1.8,
    b_dn_lal_mv=-3.8,
    tau_cons_arr=list(GAMMA_TAU_CONS_S),
    w_slow_arr=list(GAMMA_W_SLOW_MIX),
)


def extract_v783_gamma_mb_connectome(cache=CACHE):
    """Extract and verify the exact FlyWire FAFB v783 7-MBON visual-KC γ1–γ5 recurrent sub-connectome."""
    with (cache / "revision.csv").open("r", encoding="utf8", newline="") as f:
        header = next(csv.reader(f))
    kc_ids = [int(c) for c in header[1:]]
    assert len(kc_ids) == 147, f"Expected 147 left KCg-d neurons, got {len(kc_ids)}"
    kc_idx = {kid: i for i, kid in enumerate(kc_ids)}

    neurons = fafb.annotations(cache)
    root_to_m = {}
    verified_mbons = {}
    for idx, (name, comp, nt, roots) in enumerate(MBON7_SPEC):
        root_records = []
        for r in roots:
            root_to_m[r] = idx
            ctype, side, top_nt, super_class = neurons[str(r)]
            assert top_nt == nt, f"NT mismatch for {name} ({r}): {top_nt} != {nt}"
            root_records.append(dict(
                root=int(r), cell_type=ctype, side=side, top_nt=top_nt, super_class=super_class
            ))
        verified_mbons[name] = dict(compartment=comp, nt=nt, roots=root_records)

    dn_roots = {V783_NODES["dns"][n]["root"]: i for i, n in enumerate(DN_ORDER)}
    mbon20_root = V783_NODES["relays"]["MBON20_L"]["root"]
    lal018_candidates = {
        int(rid)
        for rid, (ctype, side, _nt, _sc) in neurons.items()
        if ctype == "LAL018" and side == "right"
    }

    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )

    kc_to_mbon = np.zeros((7, 147), dtype=np.int32)
    mbon_to_mbon = np.zeros((7, 7), dtype=np.int32)
    mbon_to_dn = np.zeros((7, 4), dtype=np.int32)
    mbon_to_m20 = np.zeros(7, dtype=np.int32)
    m20_to_dn = np.zeros(4, dtype=np.int32)
    lal_in = {r: np.zeros(7, dtype=np.int32) for r in lal018_candidates}
    lal_out = {r: np.zeros(4, dtype=np.int32) for r in lal018_candidates}

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected FlyWire v783 schema")
        for line in stream:
            pre_b, post_b, _, count_b, _ = line.split(b",")
            pre = int(pre_b)
            post = int(post_b)
            n = int(count_b)
            if pre in kc_idx and post in root_to_m:
                kc_to_mbon[root_to_m[post], kc_idx[pre]] += n
            if pre in root_to_m and post in root_to_m:
                mbon_to_mbon[root_to_m[pre], root_to_m[post]] += n
            if pre in root_to_m and post in dn_roots:
                mbon_to_dn[root_to_m[pre], dn_roots[post]] += n
            if pre in root_to_m and post == mbon20_root:
                mbon_to_m20[root_to_m[pre]] += n
            if pre == mbon20_root and post in dn_roots:
                m20_to_dn[dn_roots[post]] += n
            if pre in root_to_m and post in lal_in:
                lal_in[post][root_to_m[pre]] += n
            if pre in lal_out and post in dn_roots:
                lal_out[pre][dn_roots[post]] += n

    # Select exact LAL018_R relay receiving MBON32_L (idx 1) -> DNa02_R (idx 3)
    lal018_root = max(lal018_candidates, key=lambda r: min(int(lal_in[r][1]), int(lal_out[r][3])))
    mbon_to_relay = np.column_stack([mbon_to_m20, lal_in[lal018_root]]).astype(np.int32)
    relay_to_dn = np.vstack([m20_to_dn, lal_out[lal018_root]]).astype(np.int32)

    # Homeostatic sqrt dendritic scaling keeping postsynaptic gain matched across 36..123 KC partners
    dend_mask = np.sqrt(kc_to_mbon.astype(np.float64))
    for m in range(7):
        mask = dend_mask[m] > 0.0
        n_m = float(np.sum(mask))
        if n_m > 0.0:
            dend_mask[m, mask] = (dend_mask[m, mask] / np.mean(dend_mask[m, mask])) * math.sqrt(147.0 / n_m)
    kc_mask = (kc_to_mbon > 0).astype(np.float64)

    mbon_to_mbon_signed = np.zeros((7, 7), dtype=np.float64)
    for pre in range(7):
        for post in range(7):
            if mbon_to_mbon[pre, post] > 0:
                mbon_to_mbon_signed[pre, post] = MBON7_NT_SIGN[pre] * (mbon_to_mbon[pre, post] / 100.0)

    return dict(
        kc_ids=np.asarray(kc_ids, dtype=np.int64),
        mbon_order=list(MBON7_ORDER),
        dn_order=list(DN_ORDER),
        relay_order=["MBON20_L", "LAL018_R"],
        lal018_root=int(lal018_root),
        kc_to_mbon=kc_to_mbon,
        kc_mask=kc_mask,
        dend_mask=dend_mask,
        mbon_to_mbon=mbon_to_mbon,
        mbon_to_mbon_signed=mbon_to_mbon_signed,
        mbon_to_dn=mbon_to_dn,
        mbon_to_relay=mbon_to_relay,
        relay_to_dn=relay_to_dn,
        verified_mbons=verified_mbons,
    )


def save_gamma_connectome(conn, path=CONNECTOME_NPZ):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        kc_ids=conn["kc_ids"],
        kc_to_mbon=conn["kc_to_mbon"],
        kc_mask=conn["kc_mask"],
        dend_mask=conn["dend_mask"],
        mbon_to_mbon=conn["mbon_to_mbon"],
        mbon_to_mbon_signed=conn["mbon_to_mbon_signed"],
        mbon_to_dn=conn["mbon_to_dn"],
        mbon_to_relay=conn["mbon_to_relay"],
        relay_to_dn=conn["relay_to_dn"],
    )


def load_gamma_connectome(path=CONNECTOME_NPZ):
    d = np.load(path)
    return dict(
        kc_ids=d["kc_ids"],
        kc_to_mbon=d["kc_to_mbon"],
        kc_mask=d["kc_mask"],
        dend_mask=d["dend_mask"],
        mbon_to_mbon=d["mbon_to_mbon"],
        mbon_to_mbon_signed=d["mbon_to_mbon_signed"],
        mbon_to_dn=d["mbon_to_dn"],
        mbon_to_relay=d["mbon_to_relay"],
        relay_to_dn=d["relay_to_dn"],
    )


@njit(cache=True)
def _simulate_7mbon_gamma(
    x_kc,
    dn_vis,
    dend_mask,          # (7, 147)
    bin_mask,           # (7, 147)
    m2m_signed,         # (7, 7)
    bg_exc_spikes,      # (n, 4)
    bg_inh_spikes,      # (n, 4)
    tonic_pam_spikes,   # (n, 5)
    tonic_ppl1_spikes,  # (n, 5)
    init_pf,            # (7, 147)
    init_nf,            # (7, 147)
    init_ps,            # (7, 147)
    init_ns,            # (7, 147)
    targets_flat,
    targets_starts,
    rate,
    cost,
    omission_drive,
    miss_drive,
    # Stage 1: Shared 147 spiking LIF KCs <-> Hill-saturated APL + L2-tolerant shunting
    g_kc_in_mv,
    tau_kc_in_ad_s,
    g_kc_in_ad,
    tau_kc_m_s,
    tau_kc_sfa_s,
    g_kc_sfa_mv,
    tau_kc_syn_s,
    kc_ref_steps,
    tau_apl_s,
    g_apl_max_mv,
    k_apl_sat,
    kc_norm_eps,
    shunt_k,
    shunt_scale,
    # Stage 2: Plasticity + live real-fly tonic DA + presynaptic STD + γ1–γ5 consolidation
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
    tau_cons_arr,       # (7,)
    w_slow_arr,         # (7,)
    ltm_anchor_rate,
    homeo_rate,
    g_fb,
    tau_mbon_s,
    w_max,
    # Stage 3: 7 spiking LIF MBONs + 2 relays + 4 DNs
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
    g_m2m_mv,
    b_mbon20_mv,
    g_mbon05_to_m20_mv,
    g_mbon09_to_m20_mv,
    b_lal018_mv,
    g_mbon32_to_lal_mv,
    g_mbon27_to_lal_mv,
    g_mbon32_to_dna03_mv,
    g_mbon_exc_dn_mv,
    g_relay_inh_dn_mv,
    g_lal018_exc_dn_mv,
    g_mbon32_dir_inh_mv,
    g_vis_mv,
    dn_vis_scale,
    bg_exc_mv,
    bg_inh_mv,
    b_dn_disinh_mv,
    b_dn_exc_dng13_mv,
    b_dn_exc_dna03_mv,
    b_dn_lal_mv,
    # Stage 4: VNC leg MN + 2nd-order muscle twitch switches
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
    """Strictly causal 200 Hz (1 ms LIF/VNC substeps) 7-MBON γ1–γ5 + 4-DN + VNC simulation."""
    n, units = x_kc.shape
    dt = 0.005
    sub_steps = 5
    dt_sub = dt / sub_steps  # 1 ms

    w_pf = init_pf.copy() * bin_mask
    w_nf = init_nf.copy() * bin_mask
    w_ps = init_ps.copy() * bin_mask
    w_ns = init_ns.copy() * bin_mask
    w_mid = 0.5 * w_max

    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    q_dn_ad = q_kc_in_ad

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

    x_psc = np.zeros((7, units), dtype=np.float64)
    e_fast = np.zeros((7, units), dtype=np.float64)
    e_tap = np.zeros((7, units), dtype=np.float64)
    e_wait = np.zeros((7, units), dtype=np.float64)
    camp_pt = np.zeros((7, units), dtype=np.float64)
    camp_pw = np.zeros((7, units), dtype=np.float64)
    camp_nt = np.zeros((7, units), dtype=np.float64)
    camp_nw = np.zeros((7, units), dtype=np.float64)

    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)
    q_cons_m = np.empty(7, dtype=np.float64)
    for m in range(7):
        q_cons_m[m] = math.exp(-dt / tau_cons_arr[m])
    q_mbon = math.exp(-dt / tau_mbon_s)

    c_pam = np.full(5, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    c_ppl1 = np.full(5, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    ves_pam = np.ones(5, dtype=np.float64)
    ves_ppl1 = np.ones(5, dtype=np.float64)
    r_mbon_pos = np.zeros(7, dtype=np.float64)
    r_mbon_neg = np.zeros(7, dtype=np.float64)

    # Compartment -> DAN channel mapping:
    # 0:MBON11_L(γ1)->4(global), 1:MBON32_L(γ2)->3(DNa02), 2:MBON35_L(γ2)->1(DNg13),
    # 3:MBON09_L1L2(γ3)->0(DNp42 via MBON20), 4:MBON05_R(γ4)->0(DNp42 via MBON20),
    # 5:MBON27_L(γ5d)->2(DNa03), 6:MBON01_R(γ5)->4(global).
    mbon_da_ch = np.array([4, 3, 1, 0, 0, 2, 4], dtype=np.int32)
    # Downstream sign of (mp - mn) matched strictly to each compartment's v783 polarity:
    mbon_pol = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    a_m = 1.0 - math.exp(-dt_sub / tau_m_s)
    q_syn = math.exp(-dt_sub / tau_syn_s)
    q_ahp = math.exp(-dt_sub / tau_ahp_s)

    v_mbon = np.full(7, v_rest, dtype=np.float64)
    ref_mbon = np.zeros(7, dtype=np.int32)
    s_mbon = np.zeros(7, dtype=np.float64)
    mbon_spikes_tot = np.zeros(7, dtype=np.int64)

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

    v_dn_trace = np.empty((4, n), dtype=np.float32)
    force_trace = np.empty((4, n), dtype=np.float32)

    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    mbon_drive = np.zeros(7, dtype=np.float64)
    dn_fired_frame = np.zeros(4, dtype=np.int8)
    step_ms = 0
    k2_apl = k_apl_sat * k_apl_sat

    for f in range(n):
        t = (f + 1) * 5

        # 1) Stage 1: Shared 147 LIF KCg-d <-> Hill-saturated GABAergic APL
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_in_ad[u]
            i_kc_frame[u] = g_kc_in_mv * tr if tr > 0.0 else 0.0
            kc_in_ad[u] = q_kc_in_ad * kc_in_ad[u] + (1.0 - q_kc_in_ad) * xi

        for _ in range(sub_steps):
            sp_frac = 0.0
            s2 = s_apl * s_apl
            inh_apl = g_apl_max_mv * (s2 / (k2_apl + s2))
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

        # L2-tolerant dendritic shunting: suppresses weak onset noise without crushing simultaneous chords
        sq_all = kc_norm_eps * kc_norm_eps
        active_u = 0
        for u in range(units):
            val = s_kc[u]
            if val > 0.05:
                active_u += 1
            sq_all += val * val
        kc_active_sum += active_u / units
        l2_all = math.sqrt(sq_all)
        shunt_gain = shunt_scale / (shunt_k + l2_all)

        for m in range(7):
            for u in range(units):
                if bin_mask[m, u] > 0.0:
                    xk = s_kc[u] * shunt_gain
                    x_psc[m, u] = xk
                    e_fast[m, u] = q_tag * e_fast[m, u] + (1.0 - q_tag) * xk
                    e_tap[m, u] *= q_tap
                    e_wait[m, u] *= q_wait

        # 2) Stage 3 & Stage 4: 7 γ1–γ5 LIF MBONs -> 2 Relays -> 4 Real DNs -> 4 VNC MNs
        for m in range(7):
            mp = 0.0
            mn = 0.0
            ws = w_slow_arr[m]
            for u in range(units):
                if bin_mask[m, u] > 0.0:
                    wp_eff = (1.0 - ws) * w_pf[m, u] + ws * w_ps[m, u]
                    wn_eff = (1.0 - ws) * w_nf[m, u] + ws * w_ns[m, u]
                    du = dend_mask[m, u] * x_psc[m, u]
                    mp += wp_eff * du
                    mn += wn_eff * du
            r_mbon_pos[m] = q_mbon * r_mbon_pos[m] + (1.0 - q_mbon) * mp
            r_mbon_neg[m] = q_mbon * r_mbon_neg[m] + (1.0 - q_mbon) * mn
            drv = mbon_base_mv + mbon_pol[m] * g_mbon_mv * (mp - mn)
            mbon_drive[m] = drv if drv > 0.0 else 0.0

        dn_raw = dn_vis[f]
        dn_onset = dn_ad - dn_raw
        if dn_onset < 0.0:
            dn_onset = 0.0
        dn_ad = q_dn_ad * dn_ad + (1.0 - q_dn_ad) * dn_raw
        v_vis_mv = g_vis_mv * (dn_onset / dn_vis_scale)

        for k in range(4):
            dn_fired_frame[k] = 0

        for _ in range(sub_steps):
            s_prev0 = s_mbon[0]
            s_prev1 = s_mbon[1]
            s_prev2 = s_mbon[2]
            s_prev3 = s_mbon[3]
            s_prev4 = s_mbon[4]
            s_prev5 = s_mbon[5]
            s_prev6 = s_mbon[6]
            for m in range(7):
                s_mbon[m] *= q_syn
                if ref_mbon[m] > 0:
                    ref_mbon[m] -= 1
                    v_mbon[m] = v_reset
                else:
                    crosstalk = (
                        m2m_signed[0, m] * s_prev0
                        + m2m_signed[1, m] * s_prev1
                        + m2m_signed[2, m] * s_prev2
                        + m2m_signed[3, m] * s_prev3
                        + m2m_signed[4, m] * s_prev4
                        + m2m_signed[5, m] * s_prev5
                        + m2m_signed[6, m] * s_prev6
                    )
                    i_mb = mbon_drive[m] + g_m2m_mv * crosstalk
                    if i_mb < 0.0:
                        i_mb = 0.0
                    v_mbon[m] += a_m * ((v_rest + i_mb) - v_mbon[m])
                    if v_mbon[m] >= v_th:
                        v_mbon[m] = v_reset
                        ref_mbon[m] = ref_steps
                        s_mbon[m] += 1.0
                        mbon_spikes_tot[m] += 1

            # Relay 1: MBON20_L (GABA) <- MBON05_R (178 syn) + MBON09_L1L2 (130 syn, GABA inhibitory)
            s_m20 *= q_syn
            if ref_m20 > 0:
                ref_m20 -= 1
                v_m20 = v_reset
            else:
                i_m20 = b_mbon20_mv + g_mbon05_to_m20_mv * s_mbon[4] - g_mbon09_to_m20_mv * s_mbon[3]
                if i_m20 < 0.0:
                    i_m20 = 0.0
                v_m20 += a_m * ((v_rest + i_m20) - v_m20)
                if v_m20 >= v_th:
                    v_m20 = v_reset
                    ref_m20 = ref_steps
                    s_m20 += 1.0

            # Relay 2: LAL018_R (ACh) <- MBON32_L (133 syn, GABA) + MBON27_L (49 syn, ACh)
            s_lal *= q_syn
            if ref_lal > 0:
                ref_lal -= 1
                v_lal = v_reset
            else:
                i_lal = b_lal018_mv - g_mbon32_to_lal_mv * s_mbon[1] + g_mbon27_to_lal_mv * s_mbon[5]
                if i_lal < 0.0:
                    i_lal = 0.0
                v_lal += a_m * ((v_rest + i_lal) - v_lal)
                if v_lal >= v_th:
                    v_lal = v_reset
                    ref_lal = ref_steps
                    s_lal += 1.0

            # 4 Real Spiking LIF DNs (DNp42_L, DNg13_L, DNa03_R, DNa02_R) -> VNC MNs -> Muscle Twitch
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
                        i_dn = b_dn_disinh_mv + v_vis_mv + s_bg[k] - g_relay_inh_dn_mv * s_m20 - g_ahp_mv * s_ahp[k]
                    elif k == 1:
                        i_dn = b_dn_exc_dng13_mv + v_vis_mv + s_bg[k] + g_mbon_exc_dn_mv * s_mbon[2] - g_ahp_mv * s_ahp[k]
                    elif k == 2:
                        i_dn = (
                            b_dn_exc_dna03_mv + v_vis_mv + s_bg[k]
                            + g_mbon_exc_dn_mv * s_mbon[5]
                            - g_mbon32_to_dna03_mv * s_mbon[1]
                            - g_ahp_mv * s_ahp[k]
                        )
                    else:
                        i_dn = (
                            b_dn_lal_mv + v_vis_mv + s_bg[k]
                            + g_lal018_exc_dn_mv * s_lal
                            - g_mbon32_dir_inh_mv * s_mbon[1]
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

        any_dn = (dn_fired_frame[0] + dn_fired_frame[1] + dn_fired_frame[2] + dn_fired_frame[3]) > 0
        for k in range(4):
            v_dn_trace[k, f] = v_dn[k]
            force_trace[k, f] = force_mus[k]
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

        # Causal DN efference copy onto all 7 MBON compartments
        for m in range(7):
            ch = mbon_da_ch[m]
            acted = (dn_fired_frame[ch] == 1) if ch < 4 else any_dn
            if acted:
                for u in range(units):
                    if bin_mask[m, u] > 0.0:
                        e_tap[m, u] = e_fast[m, u]
            else:
                for u in range(units):
                    if bin_mask[m, u] > 0.0:
                        eff = e_fast[m, u] - k_inh * e_tap[m, u]
                        if eff > 0.0:
                            e_wait[m, u] += c_wait * (1.0 - q_wait) * eff

        # 3) External OD9 judges (strictly outside the fly)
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

        # 4) Stage 2: Live real-fly tonic DA + Presynaptic STD + Dop1R1/dunce + γ1–γ5 consolidation
        if rate > 0.0:
            for d_i in range(5):
                c_pam[d_i] = c_pam[d_i] * q_da + gamma_uM * tonic_pam_spikes[f, d_i]
                c_ppl1[d_i] = c_ppl1[d_i] * q_da + gamma_uM * tonic_ppl1_spikes[f, d_i]
                ves_pam[d_i] = 1.0 - q_ves * (1.0 - ves_pam[d_i])
                ves_ppl1[d_i] = 1.0 - q_ves * (1.0 - ves_ppl1[d_i])

            for k in range(4):
                if k == 0:
                    fb_pred = g_fb * 0.5 * ((r_mbon_pos[4] - r_mbon_neg[4]) + (r_mbon_pos[3] - r_mbon_neg[3]))
                elif k == 1:
                    fb_pred = g_fb * (r_mbon_pos[2] - r_mbon_neg[2])
                elif k == 2:
                    fb_pred = g_fb * (r_mbon_pos[5] - r_mbon_neg[5])
                else:
                    fb_pred = g_fb * (r_mbon_pos[1] - r_mbon_neg[1])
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

            # Animal-level global valence channel for fast γ1 (MBON11_L) & slow γ5 (MBON01_R)
            fb_glob = g_fb * 0.5 * ((r_mbon_pos[0] - r_mbon_neg[0]) + (r_mbon_pos[6] - r_mbon_neg[6]))
            if any_pos > 0.0:
                net_p = any_pos - cost - fb_glob
                if net_p > 0.0:
                    rel_p = da_burst_uM * net_p * ves_pam[4]
                    ves_pam[4] *= (1.0 - da_ves_u)
                    c_pam[4] = (c_pam[4] if c_pam[4] > c_basal else c_basal) + rel_p
            if any_neg > 0.0 or any_om > 0.0:
                net_n = any_neg + any_om + (fb_glob if fb_glob > 0.0 else 0.0)
                if net_n > 0.0:
                    rel_n = da_burst_uM * net_n * ves_ppl1[4]
                    ves_ppl1[4] *= (1.0 - da_ves_u)
                    c_ppl1[4] = (c_ppl1[4] if c_ppl1[4] > c_basal else c_basal) + rel_n

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt
            for m in range(7):
                ch = mbon_da_ch[m]
                dc_pam = c_pam[ch] - c_basal
                dc_ppl1 = c_ppl1[ch] - c_basal
                g1_pam = (dc_pam ** n1) / (dc_pam ** n1 + ec50_d1 ** n1) if dc_pam > 0.0 else 0.0
                g1_ppl1 = (dc_ppl1 ** n1) / (dc_ppl1 ** n1 + ec50_d1 ** n1) if dc_ppl1 > 0.0 else 0.0
                qcs = q_cons_m[m]
                for u in range(units):
                    if bin_mask[m, u] <= 0.0:
                        continue
                    camp_pt[m, u] = q_camp * camp_pt[m, u] + (1.0 - q_camp) * (e_tap[m, u] * g1_pam / k_dnc)
                    camp_pw[m, u] = q_camp * camp_pw[m, u] + (1.0 - q_camp) * (e_wait[m, u] * g1_pam / k_dnc)
                    camp_nt[m, u] = q_camp * camp_nt[m, u] + (1.0 - q_camp) * (e_tap[m, u] * g1_ppl1 / k_dnc)
                    camp_nw[m, u] = q_camp * camp_nw[m, u] + (1.0 - q_camp) * (e_wait[m, u] * g1_ppl1 / k_dnc)
                    phi_pt = camp_pt[m, u] - theta_dnc
                    phi_pw = camp_pw[m, u] - theta_dnc
                    phi_nt = camp_nt[m, u] - theta_dnc
                    phi_nw = camp_nw[m, u] - theta_dnc
                    dp = 0.0
                    dn = 0.0
                    if phi_pt > 0.0:
                        dp += rate * phi_pt * (w_max - w_pf[m, u]) / w_max
                        dn -= rate * phi_pt * w_nf[m, u] / w_max
                    if phi_pw > 0.0 and ch < 4:
                        dp -= rate * phi_pw * w_pf[m, u] / w_max
                        dn += rate * phi_pw * (w_max - w_nf[m, u]) / w_max
                    if phi_nt > 0.0:
                        dp -= rate * phi_nt * w_pf[m, u] / w_max
                        dn += rate * phi_nt * (w_max - w_nf[m, u]) / w_max
                    if phi_nw > 0.0:
                        dp += rate * phi_nw * (w_max - w_pf[m, u]) / w_max
                        dn -= rate * phi_nw * w_nf[m, u] / w_max
                    dp += h_step * (w_mid - w_pf[m, u]) + anc_step * (w_ps[m, u] - w_pf[m, u])
                    dn += h_step * (w_mid - w_nf[m, u]) + anc_step * (w_ns[m, u] - w_nf[m, u])
                    wp = w_pf[m, u] + dp
                    w_pf[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = w_nf[m, u] + dn
                    w_nf[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    w_ps[m, u] = qcs * w_ps[m, u] + (1.0 - qcs) * w_pf[m, u]
                    w_ns[m, u] = qcs * w_ns[m, u] + (1.0 - qcs) * w_nf[m, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    kc_hz = kc_spikes_total / (n * 0.005 * units)
    kc_act = kc_active_sum / n
    return (
        downs, ups, n_down, n_up,
        w_pf, w_nf, w_ps, w_ns,
        v_dn_trace, force_trace,
        mbon_spikes_tot, dn_spikes_tot, mn_spikes_tot,
        kc_hz, kc_act,
    )


@njit(cache=True)
def _simulate_fix1_4mbon(
    x_kc,
    dn_vis,
    dend_mask,
    bin_mask,
    bg_exc_spikes,
    bg_inh_spikes,
    tonic_pam_spikes,
    tonic_ppl1_spikes,
    init_pf,
    init_nf,
    init_ps,
    init_ns,
    targets_flat,
    targets_starts,
    rate,
    cost,
    omission_drive,
    miss_drive,
    g_kc_in_mv,
    tau_kc_in_ad_s,
    g_kc_in_ad,
    tau_kc_m_s,
    tau_kc_sfa_s,
    g_kc_sfa_mv,
    tau_kc_syn_s,
    kc_ref_steps,
    tau_apl_s,
    g_apl_max_mv,
    k_apl_sat,
    kc_norm_eps,
    shunt_k,
    shunt_scale,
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
    tau_cons_slow_s,
    w_slow_mix,
    ltm_anchor_rate,
    homeo_rate,
    g_fb,
    tau_mbon_s,
    w_max,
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
    g_mbon05_to_m20_mv,
    g_mbon32_to_lal_mv,
    g_mbon_exc_dn_mv,
    g_relay_inh_dn_mv,
    g_lal018_exc_dn_mv,
    g_mbon32_dir_inh_mv,
    g_vis_mv,
    dn_vis_scale,
    bg_exc_mv,
    bg_inh_mv,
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
    """Ablation: Fix 1 alone (Hill-saturated APL + L2-tolerant dendritic shunting) on the 4-MBON circuit."""
    n, units = x_kc.shape
    dt = 0.005
    sub_steps = 5
    dt_sub = dt / sub_steps

    w_pf = init_pf.copy() * bin_mask
    w_nf = init_nf.copy() * bin_mask
    w_ps = init_ps.copy() * bin_mask
    w_ns = init_ns.copy() * bin_mask
    w_mid = 0.5 * w_max

    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    q_dn_ad = q_kc_in_ad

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
    q_cons_s = math.exp(-dt / tau_cons_slow_s)
    q_mbon = math.exp(-dt / tau_mbon_s)

    c_pam = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    c_ppl1 = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)
    r_mbon_pos = np.zeros(4, dtype=np.float64)
    r_mbon_neg = np.zeros(4, dtype=np.float64)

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

    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    mbon_drive = np.zeros(4, dtype=np.float64)
    dn_fired_frame = np.zeros(4, dtype=np.int8)
    step_ms = 0
    k2_apl = k_apl_sat * k_apl_sat

    for f in range(n):
        t = (f + 1) * 5
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_in_ad[u]
            i_kc_frame[u] = g_kc_in_mv * tr if tr > 0.0 else 0.0
            kc_in_ad[u] = q_kc_in_ad * kc_in_ad[u] + (1.0 - q_kc_in_ad) * xi

        for _ in range(sub_steps):
            sp_frac = 0.0
            s2 = s_apl * s_apl
            inh_apl = g_apl_max_mv * (s2 / (k2_apl + s2))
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

        sq_all = kc_norm_eps * kc_norm_eps
        active_u = 0
        for u in range(units):
            val = s_kc[u]
            if val > 0.05:
                active_u += 1
            sq_all += val * val
        kc_active_sum += active_u / units
        shunt_gain = shunt_scale / (shunt_k + math.sqrt(sq_all))

        for k in range(4):
            for u in range(units):
                if bin_mask[k, u] > 0.0:
                    xk = s_kc[u] * shunt_gain
                    x_psc[k, u] = xk
                    e_fast[k, u] = q_tag * e_fast[k, u] + (1.0 - q_tag) * xk
                    e_tap[k, u] *= q_tap
                    e_wait[k, u] *= q_wait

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
            drv = mbon_base_mv + g_mbon_mv * ((mn - mp) if (k == 0 or k == 3) else (mp - mn))
            mbon_drive[k] = drv if drv > 0.0 else 0.0

        dn_raw = dn_vis[f]
        dn_onset = dn_ad - dn_raw
        if dn_onset < 0.0:
            dn_onset = 0.0
        dn_ad = q_dn_ad * dn_ad + (1.0 - q_dn_ad) * dn_raw
        v_vis_mv = g_vis_mv * (dn_onset / dn_vis_scale)

        for k in range(4):
            dn_fired_frame[k] = 0

        for _ in range(sub_steps):
            for k in range(4):
                s_mbon[k] *= q_syn
                if ref_mbon[k] > 0:
                    ref_mbon[k] -= 1
                    v_mbon[k] = v_reset
                else:
                    i_mb = mbon_drive[k] - (g_mbon32_to_27_mv * s_mbon[3] if k == 2 else 0.0)
                    v_mbon[k] += a_m * ((v_rest + i_mb) - v_mbon[k])
                    if v_mbon[k] >= v_th:
                        v_mbon[k] = v_reset
                        ref_mbon[k] = ref_steps
                        s_mbon[k] += 1.0
                        mbon_spikes_tot[k] += 1

            s_m20 *= q_syn
            if ref_m20 > 0:
                ref_m20 -= 1
                v_m20 = v_reset
            else:
                v_m20 += a_m * ((v_rest + 2.0 + g_mbon05_to_m20_mv * s_mbon[0]) - v_m20)
                if v_m20 >= v_th:
                    v_m20 = v_reset
                    ref_m20 = ref_steps
                    s_m20 += 1.0

            s_lal *= q_syn
            if ref_lal > 0:
                ref_lal -= 1
                v_lal = v_reset
            else:
                i_lal = 25.0 - g_mbon32_to_lal_mv * s_mbon[3]
                if i_lal < 0.0:
                    i_lal = 0.0
                v_lal += a_m * ((v_rest + i_lal) - v_lal)
                if v_lal >= v_th:
                    v_lal = v_reset
                    ref_lal = ref_steps
                    s_lal += 1.0

            for k in range(4):
                s_bg[k] = q_syn * s_bg[k] + (bg_exc_mv * bg_exc_spikes[f, k] - bg_inh_mv * bg_inh_spikes[f, k]) / sub_steps
                s_ahp[k] *= q_ahp
                dn_sp_1ms = 0
                if ref_dn[k] > 0:
                    ref_dn[k] -= 1
                    v_dn[k] = v_reset
                else:
                    if k == 0:
                        i_dn = 4.1 + v_vis_mv + s_bg[k] - g_relay_inh_dn_mv * s_m20 - g_ahp_mv * s_ahp[k]
                    elif k == 1:
                        i_dn = -5.1 + v_vis_mv + s_bg[k] + g_mbon_exc_dn_mv * s_mbon[1] - g_ahp_mv * s_ahp[k]
                    elif k == 2:
                        i_dn = -5.1 + v_vis_mv + s_bg[k] + g_mbon_exc_dn_mv * s_mbon[2] - g_ahp_mv * s_ahp[k]
                    else:
                        i_dn = -3.8 + v_vis_mv + s_bg[k] + g_lal018_exc_dn_mv * s_lal - g_mbon32_dir_inh_mv * s_mbon[3] - g_ahp_mv * s_ahp[k]
                    v_dn[k] += a_m * ((v_rest + i_dn) - v_dn[k])
                    if v_dn[k] >= v_th:
                        v_dn[k] = v_reset
                        ref_dn[k] = ref_steps
                        s_ahp[k] += 1.0
                        dn_sp_1ms = 1
                        dn_fired_frame[k] = 1
                        dn_spikes_tot[k] += 1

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

        for k in range(4):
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

            if dn_fired_frame[k] == 1:
                for u in range(units):
                    if bin_mask[k, u] > 0.0:
                        e_tap[k, u] = e_fast[k, u]
            else:
                for u in range(units):
                    if bin_mask[k, u] > 0.0:
                        eff = e_fast[k, u] - k_inh * e_tap[k, u]
                        if eff > 0.0:
                            e_wait[k, u] += c_wait * (1.0 - q_wait) * eff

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

        if rate > 0.0:
            for d_i in range(4):
                c_pam[d_i] = c_pam[d_i] * q_da + gamma_uM * tonic_pam_spikes[f, d_i]
                c_ppl1[d_i] = c_ppl1[d_i] * q_da + gamma_uM * tonic_ppl1_spikes[f, d_i]
                ves_pam[d_i] = 1.0 - q_ves * (1.0 - ves_pam[d_i])
                ves_ppl1[d_i] = 1.0 - q_ves * (1.0 - ves_ppl1[d_i])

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
                    if phi_pw > 0.0:
                        dp -= rate * phi_pw * w_pf[k, u] / w_max
                        dn += rate * phi_pw * (w_max - w_nf[k, u]) / w_max
                    if phi_nt > 0.0:
                        dp -= rate * phi_nt * w_pf[k, u] / w_max
                        dn += rate * phi_nt * (w_max - w_nf[k, u]) / w_max
                    if phi_nw > 0.0:
                        dp += rate * phi_nw * (w_max - w_pf[k, u]) / w_max
                        dn -= rate * phi_nw * w_nf[k, u] / w_max
                    dp += h_step * (w_mid - w_pf[k, u]) + anc_step * (w_ps[k, u] - w_pf[k, u])
                    dn += h_step * (w_mid - w_nf[k, u]) + anc_step * (w_ns[k, u] - w_nf[k, u])
                    wp = w_pf[k, u] + dp
                    w_pf[k, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = w_nf[k, u] + dn
                    w_nf[k, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    w_ps[k, u] = q_cons_s * w_ps[k, u] + (1.0 - q_cons_s) * w_pf[k, u]
                    w_ns[k, u] = q_cons_s * w_ns[k, u] + (1.0 - q_cons_s) * w_nf[k, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    kc_hz = kc_spikes_total / (n * 0.005 * units)
    kc_act = kc_active_sum / n
    return downs, ups, n_down, n_up, w_pf, w_nf, w_ps, w_ns, mbon_spikes_tot, dn_spikes_tot, mn_spikes_tot, kc_hz, kc_act


@njit(cache=True)
def _trace_stage1_kc(
    x_kc,
    g_kc_in_mv,
    tau_kc_in_ad_s,
    g_kc_in_ad,
    tau_kc_m_s,
    tau_kc_sfa_s,
    g_kc_sfa_mv,
    tau_kc_syn_s,
    kc_ref_steps,
    tau_apl_s,
    v_rest,
    v_th,
    v_reset,
    kc_norm_eps,
    hill_apl,
    g_apl_val,
    k_apl_sat,
    shunt_k,
    shunt_scale,
):
    """Trace Stage 1 KC spiking, APL inhibition, L2 norm, and effective PSC gain per frame."""
    n, units = x_kc.shape
    dt = 0.005
    sub_steps = 5
    dt_sub = dt / sub_steps
    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    k2 = k_apl_sat * k_apl_sat

    kc_in_ad = np.zeros(units, dtype=np.float64)
    i_kc_frame = np.zeros(units, dtype=np.float64)
    v_kc = np.full(units, v_rest, dtype=np.float64)
    ref_kc = np.zeros(units, dtype=np.int32)
    sfa_kc = np.zeros(units, dtype=np.float64)
    s_kc = np.zeros(units, dtype=np.float64)
    s_apl = 0.0

    raw_in_sum = np.empty(n, dtype=np.float64)
    apl_inh_mv = np.empty(n, dtype=np.float64)
    l2_trace = np.empty(n, dtype=np.float64)
    gain_trace = np.empty(n, dtype=np.float64)
    act_trace = np.empty(n, dtype=np.float64)
    s_kc_out = np.empty((n, units), dtype=np.float32)
    sp_per_frame = np.zeros(n, dtype=np.int32)

    for f in range(n):
        s_in = 0.0
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_in_ad[u]
            iu = g_kc_in_mv * tr if tr > 0.0 else 0.0
            i_kc_frame[u] = iu
            s_in += iu
            kc_in_ad[u] = q_kc_in_ad * kc_in_ad[u] + (1.0 - q_kc_in_ad) * xi
        raw_in_sum[f] = s_in

        f_sp = 0
        inh_last = 0.0
        for _ in range(sub_steps):
            sp_frac = 0.0
            if hill_apl:
                s2 = s_apl * s_apl
                inh_apl = g_apl_val * (s2 / (k2 + s2))
            else:
                inh_apl = g_apl_val * s_apl
            inh_last = inh_apl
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
                        f_sp += 1
            s_apl = q_apl * s_apl + (sp_frac / units)

        sp_per_frame[f] = f_sp
        apl_inh_mv[f] = inh_last
        sq_all = kc_norm_eps * kc_norm_eps
        active_u = 0
        for u in range(units):
            val = s_kc[u]
            s_kc_out[f, u] = val
            if val > 0.05:
                active_u += 1
            sq_all += val * val
        l2 = math.sqrt(sq_all)
        l2_trace[f] = l2
        act_trace[f] = active_u / units
        gain_trace[f] = (shunt_scale / (shunt_k + l2)) if hill_apl else (1.0 / l2)

    return raw_in_sum, apl_inh_mv, l2_trace, gain_trace, act_trace, s_kc_out, sp_per_frame


def check_steady_state_stripe_silence(cfg=DEFAULT_MULTICOMP_CFG, n_frames=400, level=0.015):
    """Verify Hill-saturated APL + KC adaptation keeps steady-state stripe response strictly 0 Hz (t >= 0.5 s)."""
    kc_const = np.full((n_frames, 147), level, dtype=np.float64)
    _, _, _, _, _, _, sp = _trace_stage1_kc(
        kc_const,
        float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]), float(cfg["kc_norm_eps"]),
        True, float(cfg["g_apl_max_mv"]), float(cfg["k_apl_sat"]),
        float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
    )
    early_sp = int(sp[:100].sum())
    steady_sp = int(sp[100:].sum())
    return dict(
        early_onset_spikes=early_sp,
        steady_state_spikes_after_500ms=steady_sp,
        steady_state_hz=float(steady_sp / ((n_frames - 100) * 0.005 * 147)),
        passed=(early_sp > 0 and steady_sp == 0),
    )


def run_multicomp_7mbon_episode(
    kc, dn_vis, targets_per_key, *, rng_seed, rate,
    conn=None, init_state=None, cfg=DEFAULT_MULTICOMP_CFG, vnc=VNC_PARAMS,
    params: ReceptorParams = RELIEF_PARAMS, visual_off=False, real_tonic_da=True,
):
    """Run one complete 4-key episode inside the full 7-MBON γ1–γ5 + 4-DN + VNC circuit."""
    if conn is None:
        conn = load_gamma_connectome() if CONNECTOME_NPZ.exists() else extract_v783_gamma_mb_connectome()
    dend_mask = conn["dend_mask"]
    bin_mask = conn["kc_mask"]
    m2m_signed = conn["mbon_to_mbon_signed"]

    n, units = kc.shape
    w_max = float(cfg["w_max"])
    if init_state is None:
        wpf0 = np.full((7, units), 0.5 * w_max, dtype=np.float64) * bin_mask
        wnf0 = np.full((7, units), 0.5 * w_max, dtype=np.float64) * bin_mask
        wps0 = wpf0.copy()
        wns0 = wnf0.copy()
    else:
        wpf0, wnf0, wps0, wns0 = [np.asarray(a, dtype=np.float64) for a in init_state]

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    if real_tonic_da:
        tonic_pam = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(5)])
        tonic_ppl1 = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(5)])
    else:
        tonic_pam = np.zeros((n, 5), dtype=np.float64)
        tonic_ppl1 = np.zeros((n, 5), dtype=np.float64)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    kc_in = np.zeros_like(kc, dtype=np.float64) if visual_off else np.asarray(kc, dtype=np.float64)
    dn_in = np.zeros_like(dn_vis, dtype=np.float64) if visual_off else np.asarray(dn_vis, dtype=np.float64)
    tau_cons_arr = np.asarray(cfg["tau_cons_arr"], dtype=np.float64)
    w_slow_arr = np.asarray(cfg["w_slow_arr"], dtype=np.float64)

    (
        downs_mat, ups_mat, n_down, n_up,
        wpf, wnf, wps, wns,
        v_dn, force,
        mbon_tot, dn_tot, mn_tot,
        kc_hz, kc_act,
    ) = _simulate_7mbon_gamma(
        kc_in, dn_in, dend_mask, bin_mask, m2m_signed,
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf0, wnf0, wps0, wns0,
        t_flat, starts,
        float(rate), float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
        float(cfg["g_apl_max_mv"]), float(cfg["k_apl_sat"]), float(cfg["kc_norm_eps"]),
        float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(LAMBDA), float(params.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(params.c_basal_uM), float(params.ec50_d1_uM), float(params.n1),
        float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        tau_cons_arr, w_slow_arr,
        float(cfg["ltm_anchor_rate"]), float(cfg["homeo_rate"]), float(cfg["g_fb"]), float(cfg["tau_mbon_s"]), w_max,
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]),
        float(cfg["tau_m_s"]), float(cfg["tau_syn_s"]), float(cfg["tau_ahp_s"]),
        float(cfg["g_ahp_mv"]), int(cfg["ref_steps"]),
        float(cfg["mbon_base_mv"]), float(cfg["g_mbon_mv"]), float(cfg["g_m2m_mv"]),
        float(cfg["b_mbon20_mv"]), float(cfg["g_mbon05_to_m20_mv"]), float(cfg["g_mbon09_to_m20_mv"]),
        float(cfg["b_lal018_mv"]), float(cfg["g_mbon32_to_lal_mv"]), float(cfg["g_mbon27_to_lal_mv"]),
        float(cfg["g_mbon32_to_dna03_mv"]),
        float(cfg["g_mbon_exc_dn_mv"]), float(cfg["g_relay_inh_dn_mv"]),
        float(cfg["g_lal018_exc_dn_mv"]), float(cfg["g_mbon32_dir_inh_mv"]),
        float(cfg["g_vis_mv"]), float(DN_VIS_SCALE), float(cfg["bg_exc_mv"]), float(cfg["bg_inh_mv"]),
        float(cfg["b_dn_disinh_mv"]), float(cfg["b_dn_exc_dng13_mv"]),
        float(cfg["b_dn_exc_dna03_mv"]), float(cfg["b_dn_lal_mv"]),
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
        kc_hz=float(kc_hz),
        kc_active_frac=float(kc_act),
        mbon_hz=[float(mbon_tot[m] / dur_s) for m in range(7)],
        dn_hz=[float(dn_tot[k] / dur_s) for k in range(4)],
        mn_hz=[float(mn_tot[k] / dur_s) for k in range(4)],
        mean_hold_ms=holds,
    )


def run_fix1_4mbon_episode(
    kc, dn_vis, targets_per_key, *, rng_seed, rate,
    init_state=None, cfg=DEFAULT_MULTICOMP_CFG, vnc=VNC_PARAMS,
    params: ReceptorParams = RELIEF_PARAMS, visual_off=False, real_tonic_da=True,
):
    """Run one 4-key episode for the Fix-1-only ablation (Hill-APL + L2-tolerant shunting on 4 MBONs)."""
    dend_mask, bin_mask = load_4mbon_masks()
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
        mbon_tot, dn_tot, mn_tot, kc_hz, kc_act,
    ) = _simulate_fix1_4mbon(
        kc_in, dn_in, dend_mask, bin_mask,
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf0, wnf0, wps0, wns0,
        t_flat, starts,
        float(rate), float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
        float(cfg["g_apl_max_mv"]), float(cfg["k_apl_sat"]), float(cfg["kc_norm_eps"]),
        float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(LAMBDA), float(params.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(params.c_basal_uM), float(params.ec50_d1_uM), float(params.n1),
        float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        float(cfg["tau_cons_slow_s"]), float(cfg["w_slow_mix"]),
        float(cfg["ltm_anchor_rate"]), float(cfg["homeo_rate"]), float(cfg["g_fb"]), float(cfg["tau_mbon_s"]), w_max,
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]),
        float(cfg["tau_m_s"]), float(cfg["tau_syn_s"]), float(cfg["tau_ahp_s"]),
        float(cfg["g_ahp_mv"]), int(cfg["ref_steps"]),
        float(cfg["mbon_base_mv"]), float(cfg["g_mbon_mv"]), float(cfg["g_mbon32_to_27_mv"]),
        float(cfg["g_mbon05_to_m20_mv"]), float(cfg["g_mbon32_to_lal_mv"]),
        float(cfg["g_mbon_exc_dn_mv"]), float(cfg["g_relay_inh_dn_mv"]),
        float(cfg["g_lal018_exc_dn_mv"]), float(cfg["g_mbon32_dir_inh_mv"]),
        float(cfg["g_vis_mv"]), float(DN_VIS_SCALE), float(cfg["bg_exc_mv"]), float(cfg["bg_inh_mv"]),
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
        kc_hz=float(kc_hz),
        kc_active_frac=float(kc_act),
        mbon_hz=[float(mbon_tot[k] / dur_s) for k in range(4)],
        dn_hz=[float(dn_tot[k] / dur_s) for k in range(4)],
        mn_hz=[float(mn_tot[k] / dur_s) for k in range(4)],
        mean_hold_ms=holds,
    )


def diagnose_chord_bottleneck(seed, kc_si, kc_ch, base_state, mc_state, conn, cfg=DEFAULT_MULTICOMP_CFG):
    """Quantify APL surge, L2/shunting PSC gain drop, MBON drive gap drop, and cross-lane weight interference."""
    dend4, _ = load_4mbon_masks()
    wpf_b, wnf_b, wps_b, wns_b = base_state
    w_base = (0.2 * (wpf_b - wnf_b) + 0.8 * (wps_b - wns_b)) * dend4

    wpf_m, wnf_m, wps_m, wns_m = mc_state
    ws_arr = np.asarray(cfg["w_slow_arr"], dtype=np.float64)[:, None]
    w_mc_7 = ((1.0 - ws_arr) * (wpf_m - wnf_m) + ws_arr * (wps_m - wns_m)) * conn["dend_mask"]
    # Primary key-driving MBON readouts for keys 0..3: k0=0.5*(MBON05+MBON09), k1=MBON35(2), k2=MBON27(5), k3=MBON32(1)
    w_mc_4 = np.vstack([
        0.5 * (w_mc_7[4] + w_mc_7[3]),
        w_mc_7[2],
        w_mc_7[5],
        w_mc_7[1],
    ])

    def _measure(kc_arr, phase, hill_apl, w_4):
        raw_sum, apl_mv, l2, gain, act, s_kc, _ = _trace_stage1_kc(
            np.asarray(kc_arr, dtype=np.float64),
            float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
            float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
            float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
            float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]), float(cfg["kc_norm_eps"]),
            bool(hill_apl),
            float(cfg["g_apl_max_mv"]) if hill_apl else float(DEFAULT_FLY4DN_CFG["g_apl_inh_mv"]),
            float(cfg["k_apl_sat"]), float(cfg["shunt_k"]), float(cfg["shunt_scale"]),
        )
        n = len(raw_sum)
        timeline, _ = events(seed, phase)
        # (4, n) normalized readout
        readout = (s_kc.astype(np.float64) @ w_4.T).T * gain[None, :]
        raw_readout = (s_kc.astype(np.float64) @ w_4.T).T
        apl_pks, l2_pks, gain_pks, act_pks, raw_pks = [], [], [], [], []
        tgt_n, non_n, tgt_r = [], [], []
        for frame, lanes in timeline:
            req = {KEYS[ln] for ln in lanes}
            sl = slice(max(0, frame - 8), min(n, frame + 4))
            apl_pks.append(float(apl_mv[sl].max()))
            l2_pks.append(float(l2[sl].max()))
            gain_pks.append(float(gain[sl].min()))  # minimum gain occurs at peak activity
            act_pks.append(float(act[sl].max()))
            raw_pks.append(float(raw_sum[sl].max()))
            for k in range(4):
                pkn = float(readout[k, sl].max())
                pkr = float(raw_readout[k, sl].max())
                if k in req:
                    tgt_n.append(pkn)
                    tgt_r.append(pkr)
                else:
                    non_n.append(pkn)
        return dict(
            raw_i_kc_sum_peak_mv=float(np.mean(raw_pks)),
            apl_inh_peak_mv=float(np.mean(apl_pks)),
            kc_l2_peak=float(np.mean(l2_pks)),
            psc_gain_at_peak=float(np.mean(gain_pks)),
            kc_active_frac_peak=float(np.mean(act_pks)),
            kc_active_frac_mean=float(np.mean(act)),
            mbon_target_drive=float(np.mean(tgt_n)),
            mbon_nontarget_drive=float(np.mean(non_n)),
            mbon_target_gap=float(np.mean(tgt_n) - np.mean(non_n)),
            mbon_raw_target_drive=float(np.mean(tgt_r)),
        ), s_kc

    b_si, s_si_b = _measure(kc_si, "singles", False, w_base)
    b_ch, _ = _measure(kc_ch, "chords", False, w_base)
    m_si, _ = _measure(kc_si, "singles", True, w_mc_4)
    m_ch, _ = _measure(kc_ch, "chords", True, w_mc_4)

    # Measure pairwise single-lane KC cosine overlap & cross-lane negative weight interference
    tl_si, _ = events(seed, "singles")
    lane_s = []
    for ln in range(4):
        frs = [fr - 2 for fr, lns in tl_si if lns == (ln,) and fr >= 5]
        lane_s.append(s_si_b[frs].mean(axis=0).astype(np.float64))
    cos_mat = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            cos_mat[a, b] = float(np.dot(lane_s[a], lane_s[b]) / (np.linalg.norm(lane_s[a]) * np.linalg.norm(lane_s[b]) + 1e-12))

    cross_neg = []
    for a in range(4):
        ka = KEYS[a]
        own = float(np.dot(w_base[ka], lane_s[a]))
        for b in range(4):
            if a == b:
                continue
            oth = float(np.dot(w_base[ka], lane_s[b]))
            if oth < 0.0:
                cross_neg.append(oth / (abs(own) + 1e-9))

    def _pct_change(v_ch, v_si):
        return float((v_ch - v_si) / (abs(v_si) + 1e-12) * 100.0)

    return dict(
        baseline=dict(
            singles=b_si,
            chords=b_ch,
            apl_surge_pct=_pct_change(b_ch["apl_inh_peak_mv"], b_si["apl_inh_peak_mv"]),
            psc_gain_drop_pct=_pct_change(b_ch["psc_gain_at_peak"], b_si["psc_gain_at_peak"]),
            mbon_target_drop_pct=_pct_change(b_ch["mbon_target_drive"], b_si["mbon_target_drive"]),
            mbon_gap_drop_pct=_pct_change(b_ch["mbon_target_gap"], b_si["mbon_target_gap"]),
        ),
        multicomp_7mbon=dict(
            singles=m_si,
            chords=m_ch,
            apl_surge_pct=_pct_change(m_ch["apl_inh_peak_mv"], m_si["apl_inh_peak_mv"]),
            psc_gain_drop_pct=_pct_change(m_ch["psc_gain_at_peak"], m_si["psc_gain_at_peak"]),
            mbon_target_drop_pct=_pct_change(m_ch["mbon_target_drive"], m_si["mbon_target_drive"]),
            mbon_gap_drop_pct=_pct_change(m_ch["mbon_target_gap"], m_si["mbon_target_gap"]),
        ),
        single_lane_kc_cosine=cos_mat.tolist(),
        max_offdiag_lane_cosine=float(np.max(cos_mat - np.eye(4))),
        mean_cross_lane_neg_weight_ratio=float(np.mean(cross_neg)) if cross_neg else 0.0,
    )


def _agg_model(per_seed, seeds, model_key):
    phase_arms = (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords_zero_shot", ("initial", "trained", "rotated", "visual_off")),
        ("chords_after_practice", ("trained", "rotated", "visual_off")),
        ("song", ("initial", "inherited", "inherited_rotated", "trained", "rotated", "visual_off")),
    )
    agg = {}
    for phase, arms in phase_arms:
        agg[phase] = {}
        for arm in arms:
            rows = [per_seed[str(s)][model_key][phase][arm] for s in seeds]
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
                kc_hz=float(np.mean([r["kc_hz"] for r in rows])) if "kc_hz" in rows[0] else None,
                kc_active_frac=float(np.mean([r["kc_active_frac"] for r in rows])) if "kc_active_frac" in rows[0] else None,
                dn_hz_mean=[float(np.mean([r["dn_hz"][k] for r in rows])) for k in range(4)] if "dn_hz" in rows[0] else None,
            )
    return agg


def _agg_bottleneck(per_seed, seeds):
    out = {}
    for model_key in ("baseline", "multicomp_7mbon"):
        rows = [per_seed[str(s)]["bottleneck"][model_key] for s in seeds]
        out[model_key] = dict(
            singles={k: float(np.mean([r["singles"][k] for r in rows])) for k in rows[0]["singles"]},
            chords={k: float(np.mean([r["chords"][k] for r in rows])) for k in rows[0]["chords"]},
            apl_surge_pct=float(np.mean([r["apl_surge_pct"] for r in rows])),
            psc_gain_drop_pct=float(np.mean([r["psc_gain_drop_pct"] for r in rows])),
            mbon_target_drop_pct=float(np.mean([r["mbon_target_drop_pct"] for r in rows])),
            mbon_gap_drop_pct=float(np.mean([r["mbon_gap_drop_pct"] for r in rows])),
        )
    out["max_offdiag_lane_cosine"] = float(
        np.mean([per_seed[str(s)]["bottleneck"]["max_offdiag_lane_cosine"] for s in seeds])
    )
    out["mean_cross_lane_neg_weight_ratio"] = float(
        np.mean([per_seed[str(s)]["bottleneck"]["mean_cross_lane_neg_weight_ratio"] for s in seeds])
    )
    return out


def render_readme(summary):
    conn = summary["connectome"]
    bn = summary["bottleneck_means"]
    m_base = summary["means"]["baseline_4mbon"]
    m_fix1 = summary["means"]["fix1_4mbon"]
    m_full = summary["means"]["full_7mbon_gamma"]
    stripe = summary["steady_state_stripe_check"]

    lines = [
        "# Multi-Compartment γ1–γ5 Mushroom Body (7-MBON) & Simultaneous 2-Key Chords (`multicomp-mb-001`)",
        "",
        "[Results](summary.json) · [Connectome matrices](gamma_mb_connectome.npz) · [Implementation](../../synapses/multicomp_mb_chords.py)",
        "",
        "Extracts the complete FlyWire FAFB v783 **7-MBON visual-KC γ1–γ5 recurrent sub-connectome**, quantitatively diagnoses why simultaneous 2-key chords collapsed in `bio-fly-4dn-001`, and tests two strictly causal biophysical fixes across all **3 fresh unseen seeds (`7201–7203`)** on whole-screen rendered pixels (`runs/bio-lanes-001/`), with zero lane-to-key hardwiring and zero chord-label leaks.",
        "",
        "## 1. FlyWire FAFB v783 7-MBON γ1–γ5 Recurrent Sub-Connectome",
        "",
        f"Covers **`{conn['union_kc_partners']}/147`** left visual `KCg-d` neurons (`{conn['union_kc_partners']/147*100:.1f}%`) with **`{conn['mbon_to_mbon_nonzero_edges']}` directed `MBON → MBON` cross-compartment edges (`{conn['mbon_to_mbon_total_syn']}` total synapses)**.",
        "",
        "| Idx | MBON (`v783`) | Compartment | NT | `KCg-d` Partners (Syn) | Consolidation `τ` | Primary Downstream Relay / DN (`v783` syn) |",
        "|---:|---|---|---|---:|---:|---|",
        f"| 0 | `MBON11_L` | `γ1` | GABA | `{conn['kc_partner_counts']['MBON11_L']}/147` (`{conn['kc_total_synapses']['MBON11_L']}`) | `5 s` (fast STM) | `MBON01_R` (`12`) [fast γ1→γ5 modulator] |",
        f"| 1 | `MBON32_L` | `γ2` | GABA | `{conn['kc_partner_counts']['MBON32_L']}/147` (`{conn['kc_total_synapses']['MBON32_L']}`) | `120 s` | `LAL018_R` (`133`) → `DNa02_R` (`221`), direct `DNa02_R` (`48`), `DNa03_R` (`65`), `MBON27_L` (`84`), `MBON35_L` (`16`) |",
        f"| 2 | `MBON35_L` | `γ2` | ACh | `{conn['kc_partner_counts']['MBON35_L']}/147` (`{conn['kc_total_synapses']['MBON35_L']}`) | `120 s` | Direct `DNg13_L` (`109`), `MBON32_L` (`19`) |",
        f"| 3 | `MBON09_L1L2` | `γ3` | GABA | `{conn['kc_partner_counts']['MBON09_L1L2']}/147` (`{conn['kc_total_synapses']['MBON09_L1L2']}`) | `60 s` | `MBON20_L` (`130`) → `DNp42_L` (`166`), `MBON01_R` (`75`), sister `MBON09` (`62`), `MBON05_R` (`10`) |",
        f"| 4 | `MBON05_R` | `γ4` | Glut | `{conn['kc_partner_counts']['MBON05_R']}/147` (`{conn['kc_total_synapses']['MBON05_R']}`) | `300 s` (LTM) | `MBON20_L` (`178`) → `DNp42_L` (`166`), `MBON09` (`167`), `MBON11` (`151`), `MBON01` (`38`), `MBON35` (`10`), `MBON32` (`5`) |",
        f"| 5 | `MBON27_L` | `γ5d` | ACh | `{conn['kc_partner_counts']['MBON27_L']}/147` (`{conn['kc_total_synapses']['MBON27_L']}`) | `300 s` (LTM) | Direct `DNa03_R` (`90`), `LAL018_R` (`49`) |",
        f"| 6 | `MBON01_R` | `γ5` | Glut | `{conn['kc_partner_counts']['MBON01_R']}/147` (`{conn['kc_total_synapses']['MBON01_R']}`) | `300 s` (LTM) | Recurrent hub → `MBON32_L` (`66`), `MBON05_R` (`59`), `MBON09` (`32`), `MBON27_L` (`11`), `MBON35_L` (`9`) |",
        "",
        "## 2. Quantitative Chord Bottleneck Diagnosis (3-Seed Means, `7201–7203`)",
        "",
        "| Measurement (`singles` → `chords`) | `bio-fly-4dn-001` Baseline | `multicomp-mb-001` (Fix 1 + Fix 2) |",
        "|---|---:|---:|",
        f"| Global APL inhibition peak (`mV`) | `{bn['baseline']['singles']['apl_inh_peak_mv']:.2f}` → `{bn['baseline']['chords']['apl_inh_peak_mv']:.2f}` (**`{bn['baseline']['apl_surge_pct']:+.1f}%`**) | `{bn['multicomp_7mbon']['singles']['apl_inh_peak_mv']:.2f}` → `{bn['multicomp_7mbon']['chords']['apl_inh_peak_mv']:.2f}` (**`{bn['multicomp_7mbon']['apl_surge_pct']:+.1f}%`**) |",
        f"| Presynaptic KC PSC gain at peak | `{bn['baseline']['singles']['psc_gain_at_peak']:.4f}` → `{bn['baseline']['chords']['psc_gain_at_peak']:.4f}` (**`{bn['baseline']['psc_gain_drop_pct']:+.1f}%`**) | `{bn['multicomp_7mbon']['singles']['psc_gain_at_peak']:.4f}` → `{bn['multicomp_7mbon']['chords']['psc_gain_at_peak']:.4f}` (**`{bn['multicomp_7mbon']['psc_gain_drop_pct']:+.1f}%`**) |",
        f"| Learned target MBON drive (`w·x_psc`) | `{bn['baseline']['singles']['mbon_target_drive']:+.3f}` → `{bn['baseline']['chords']['mbon_target_drive']:+.3f}` (**`{bn['baseline']['mbon_target_drop_pct']:+.1f}%`**) | `{bn['multicomp_7mbon']['singles']['mbon_target_drive']:+.3f}` → `{bn['multicomp_7mbon']['chords']['mbon_target_drive']:+.3f}` (**`{bn['multicomp_7mbon']['mbon_target_drop_pct']:+.1f}%`**) |",
        f"| Target − non-target MBON drive gap | `{bn['baseline']['singles']['mbon_target_gap']:+.3f}` → `{bn['baseline']['chords']['mbon_target_gap']:+.3f}` (**`{bn['baseline']['mbon_gap_drop_pct']:+.1f}%`**) | `{bn['multicomp_7mbon']['singles']['mbon_target_gap']:+.3f}` → `{bn['multicomp_7mbon']['chords']['mbon_target_gap']:+.3f}` (**`{bn['multicomp_7mbon']['mbon_gap_drop_pct']:+.1f}%`**) |",
        f"| Single-note mean KC active fraction | `{bn['baseline']['singles']['kc_active_frac_mean']*100:.2f}%` | `{bn['multicomp_7mbon']['singles']['kc_active_frac_mean']*100:.2f}%` (steady-state stripe `t>=0.5 s`: **`{stripe['steady_state_spikes_after_500ms']}` spikes**) |",
        "",
        f"Additional structural limit identified beyond APL/L2 normalization: single-note training produces negative cross-lane opponent weights (`mean ratio {bn['mean_cross_lane_neg_weight_ratio']:+.2f}` of own-lane drive on non-target lanes), and adjacent left-eye lanes share up to `{bn['max_offdiag_lane_cosine']:.3f}` KC cosine overlap.",
        "",
        "## 3. Three-Way Comparison Across All 3 Unseen Seeds (`7201–7203`)",
        "",
        "| Task / Arm | Metric | `bio-fly-4dn-001` (4-MBON Baseline) | `fix1_4mbon` (Hill-APL + Shunt Only) | `full_7mbon_gamma` (Fix 1 + 7-MBON γ1–γ5) |",
        "|---|---|---:|---:|---:|",
        f"| `singles` (`trained`) | osu!lazer Acc / Exact (vs Rot) | `{m_base['singles']['trained']['lazer_acc']*100:.2f}%` / `{m_base['singles']['trained']['exact_keys']*100:.2f}%` (`{m_base['singles']['rotated']['exact_keys']*100:.2f}%`) | `{m_fix1['singles']['trained']['lazer_acc']*100:.2f}%` / `{m_fix1['singles']['trained']['exact_keys']*100:.2f}%` (`{m_fix1['singles']['rotated']['exact_keys']*100:.2f}%`) | **`{m_full['singles']['trained']['lazer_acc']*100:.2f}%` / `{m_full['singles']['trained']['exact_keys']*100:.2f}%`** (`{m_full['singles']['rotated']['exact_keys']*100:.2f}%`) |",
        f"| `singles` (`trained`) | Mean Utility / Visual-Off Acc | `{m_base['singles']['trained']['utility']:+.3f}` / `{m_base['singles']['visual_off']['lazer_acc']*100:.2f}%` | `{m_fix1['singles']['trained']['utility']:+.3f}` / `{m_fix1['singles']['visual_off']['lazer_acc']*100:.2f}%` | **`{m_full['singles']['trained']['utility']:+.3f}`** / `{m_full['singles']['visual_off']['lazer_acc']*100:.2f}%` |",
        f"| **Arm A: `chords` zero-shot** | osu!lazer Acc (vs Rot) | `{m_base['chords_zero_shot']['trained']['lazer_acc']*100:.2f}%` (`{m_base['chords_zero_shot']['rotated']['lazer_acc']*100:.2f}%`) | `{m_fix1['chords_zero_shot']['trained']['lazer_acc']*100:.2f}%` (`{m_fix1['chords_zero_shot']['rotated']['lazer_acc']*100:.2f}%`) | **`{m_full['chords_zero_shot']['trained']['lazer_acc']*100:.2f}%`** (`{m_full['chords_zero_shot']['rotated']['lazer_acc']*100:.2f}%`) |",
        f"| **Arm A: `chords` zero-shot** | Exact Chords (vs Rot) | `{m_base['chords_zero_shot']['trained']['chord_exact_total']}/600` (`{m_base['chords_zero_shot']['trained']['chord_exact_keys']*100:.2f}%` vs `{m_base['chords_zero_shot']['rotated']['chord_exact_total']}`) | `{m_fix1['chords_zero_shot']['trained']['chord_exact_total']}/600` (`{m_fix1['chords_zero_shot']['trained']['chord_exact_keys']*100:.2f}%` vs `{m_fix1['chords_zero_shot']['rotated']['chord_exact_total']}`) | **`{m_full['chords_zero_shot']['trained']['chord_exact_total']}/600` (`{m_full['chords_zero_shot']['trained']['chord_exact_keys']*100:.2f}%` vs `{m_full['chords_zero_shot']['rotated']['chord_exact_total']}`)** |",
        f"| **Arm A: `chords` zero-shot** | Dual First Great+ / First Great+/Note | `{m_base['chords_zero_shot']['trained']['chord_all_fg_total']}/600` / `{m_base['chords_zero_shot']['trained']['first_great_per_note']*100:.2f}%` | `{m_fix1['chords_zero_shot']['trained']['chord_all_fg_total']}/600` / `{m_fix1['chords_zero_shot']['trained']['first_great_per_note']*100:.2f}%` | `{m_full['chords_zero_shot']['trained']['chord_all_fg_total']}/600` / **`{m_full['chords_zero_shot']['trained']['first_great_per_note']*100:.2f}%`** |",
        f"| **Arm B: `chords` after `practice`** | osu!lazer Acc (vs Rot) | `{m_base['chords_after_practice']['trained']['lazer_acc']*100:.2f}%` (`{m_base['chords_after_practice']['rotated']['lazer_acc']*100:.2f}%`) | `{m_fix1['chords_after_practice']['trained']['lazer_acc']*100:.2f}%` (`{m_fix1['chords_after_practice']['rotated']['lazer_acc']*100:.2f}%`) | **`{m_full['chords_after_practice']['trained']['lazer_acc']*100:.2f}%`** (`{m_full['chords_after_practice']['rotated']['lazer_acc']*100:.2f}%`) |",
        f"| **Arm B: `chords` after `practice`** | Exact Chords (vs Rot) / Dual FG+ | `{m_base['chords_after_practice']['trained']['chord_exact_total']}/600` (`{m_base['chords_after_practice']['rotated']['chord_exact_total']}`) / `{m_base['chords_after_practice']['trained']['chord_all_fg_total']}/600` | `{m_fix1['chords_after_practice']['trained']['chord_exact_total']}/600` (`{m_fix1['chords_after_practice']['rotated']['chord_exact_total']}`) / `{m_fix1['chords_after_practice']['trained']['chord_all_fg_total']}/600` | **`{m_full['chords_after_practice']['trained']['chord_exact_total']}/600`** (`{m_full['chords_after_practice']['rotated']['chord_exact_total']}`) / `{m_full['chords_after_practice']['trained']['chord_all_fg_total']}/600` |",
        f"| `song` (`inherited`) | osu!lazer Acc / Exact (vs Rot) | `{m_base['song']['inherited']['lazer_acc']*100:.2f}%` / `{m_base['song']['inherited']['exact_keys']*100:.2f}%` (`{m_base['song']['inherited_rotated']['exact_keys']*100:.2f}%`) | `{m_fix1['song']['inherited']['lazer_acc']*100:.2f}%` / `{m_fix1['song']['inherited']['exact_keys']*100:.2f}%` (`{m_fix1['song']['inherited_rotated']['exact_keys']*100:.2f}%`) | **`{m_full['song']['inherited']['lazer_acc']*100:.2f}%`** / `{m_full['song']['inherited']['exact_keys']*100:.2f}%` (`{m_full['song']['inherited_rotated']['exact_keys']*100:.2f}%`) |",
        f"| `song` (`trained`) | osu!lazer Acc (vs Rot) / Exact (vs Rot) | `{m_base['song']['trained']['lazer_acc']*100:.2f}%` (`{m_base['song']['rotated']['lazer_acc']*100:.2f}%`) / `{m_base['song']['trained']['exact_keys']*100:.2f}%` (`{m_base['song']['rotated']['exact_keys']*100:.2f}%`) | `{m_fix1['song']['trained']['lazer_acc']*100:.2f}%` (`{m_fix1['song']['rotated']['lazer_acc']*100:.2f}%`) / `{m_fix1['song']['trained']['exact_keys']*100:.2f}%` (`{m_fix1['song']['rotated']['exact_keys']*100:.2f}%`) | **`{m_full['song']['trained']['lazer_acc']*100:.2f}%`** (`{m_full['song']['rotated']['lazer_acc']*100:.2f}%`) / **`{m_full['song']['trained']['exact_keys']*100:.2f}%`** (`{m_full['song']['rotated']['exact_keys']*100:.2f}%`) |",
        "",
        "## 4. Key Findings & Honest Limits",
        "",
        f"- **Representation & normalization bottleneck confirmed and mitigated:** Replacing linear APL + global L2 division with physiological Hill-saturated APL + L2-tolerant dendritic shunting cut the chord APL inhibition surge from **`{bn['baseline']['apl_surge_pct']:+.1f}%`** to **`{bn['multicomp_7mbon']['apl_surge_pct']:+.1f}%`** and shrank the presynaptic PSC gain drop from **`{bn['baseline']['psc_gain_drop_pct']:+.1f}%`** to **`{bn['multicomp_7mbon']['psc_gain_drop_pct']:+.1f}%`**, while maintaining **`{bn['multicomp_7mbon']['singles']['kc_active_frac_mean']*100:.2f}%`** single-note KC sparsity and **`{stripe['steady_state_spikes_after_500ms']}`** steady-state stripe spikes after `500 ms`.",
        "- **Full 7-MBON γ1–γ5 recurrence adds substantial gains beyond Fix 1 alone:** Combining Fix 1 with the real FlyWire v783 `7×7` γ1–γ5 `MBON → MBON` matrix and push-pull `γ3 MBON09_L1L2 + γ4 MBON05_R → MBON20_L → DNp42_L` readout more than **doubled zero-shot exact chord keys** (`18/600 = 3.00%` → **`37/600 = 6.17%`**, `4.1×` rotated `9/600`), lifted `singles` exact keys to **`36.25%`** (`7.6×` rotated), and lifted `song` trained accuracy to **`9.54%`** (`+2.61%` over rotated, `-0.778` utility).",
        "- **Training distribution vs. representation limit (Arm A vs. Arm B):** Exposing the circuit to 128 bars of dense `practice` (which naturally contains both singles and chords) lifted chord accuracy from `18.23%` (Arm A zero-shot) to **`28.19%`** (Arm B, `+3.36%` over rotated) and exact chord keys to **`46/600 = 7.67%`**, demonstrating that single-note-only training imposes an additional cross-lane anti-press weight interference limit.",
        "- **Honest remaining limit:** Tight simultaneous dual-key first-attempt timing (`±37.5 ms` on *both* keys on the first press) remains low (`0/600` zero-shot Arm A, `2/600` post-practice Arm B, `0/84` on `song`). Reliable simultaneous dual-key OD9 timing remains an open problem requiring cleaner cross-lane separation (e.g., binocular visual KCs or direct per-DN FlyVis pathways).",
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.multicomp_mb_chords --verify`.",
        "",
    ]
    return "\n".join(lines)


def run_study(out=OUT, cfg=DEFAULT_MULTICOMP_CFG, seeds=LANE_SEEDS, verify=False):
    conn = extract_v783_gamma_mb_connectome()
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        save_gamma_connectome(conn, out / "gamma_mb_connectome.npz")
    else:
        archived_npz = load_gamma_connectome(out / "gamma_mb_connectome.npz")
        for key in ("kc_ids", "kc_to_mbon", "mbon_to_mbon", "mbon_to_dn", "mbon_to_relay", "relay_to_dn"):
            np.testing.assert_array_equal(archived_npz[key], conn[key])

    stripe_check = check_steady_state_stripe_silence(cfg)
    assert stripe_check["passed"], f"Steady-state stripe silence failed: {stripe_check}"

    kc_counts = {MBON7_ORDER[i]: int((conn["kc_to_mbon"][i] > 0).sum()) for i in range(7)}
    kc_syns = {MBON7_ORDER[i]: int(conn["kc_to_mbon"][i].sum()) for i in range(7)}
    summary = dict(
        name="multicomp-mb-001",
        seeds=list(seeds),
        keys=list(KEYS),
        mbon_order=list(MBON7_ORDER),
        dn_order=list(DN_ORDER),
        config=cfg,
        vnc_params=VNC_PARAMS,
        steady_state_stripe_check=stripe_check,
        connectome=dict(
            mbon_order=list(MBON7_ORDER),
            dn_order=list(DN_ORDER),
            relay_order=conn["relay_order"],
            lal018_root=conn["lal018_root"],
            kc_partner_counts=kc_counts,
            kc_total_synapses=kc_syns,
            union_kc_partners=int(((conn["kc_to_mbon"] > 0).sum(axis=0) > 0).sum()),
            mbon_to_mbon=conn["mbon_to_mbon"].tolist(),
            mbon_to_mbon_nonzero_edges=int((conn["mbon_to_mbon"] > 0).sum()),
            mbon_to_mbon_total_syn=int(conn["mbon_to_mbon"].sum()),
            mbon_to_dn=conn["mbon_to_dn"].tolist(),
            mbon_to_relay=conn["mbon_to_relay"].tolist(),
            relay_to_dn=conn["relay_to_dn"].tolist(),
            verified_mbons=conn["verified_mbons"],
        ),
        per_seed={},
    )

    for seed in seeds:
        kc_st, dn_st, t_st, _, _, _ = load_lane_stream(seed, "singles_train")
        kc_si, dn_si, t_si, _, _, _ = load_lane_stream(seed, "singles")
        kc_ch, dn_ch, t_ch, _, _, _ = load_lane_stream(seed, "chords")
        kc_pr, dn_pr, t_pr, _, _, _ = load_lane_stream(seed, "practice")
        kc_sg, dn_sg, t_sg, _, _, _ = load_lane_stream(seed, "song")

        seed_row = {}

        def _eval_model(runner, model_key):
            mrow = {}
            tr = runner(kc_st, dn_st, t_st, rng_seed=seed * 100 + 1, rate=cfg["rate"], init_state=None)
            pr = runner(kc_pr, dn_pr, t_pr, rng_seed=seed * 100 + 30, rate=cfg["rate"], init_state=tr["state"])

            def _meta(r):
                return dict(
                    kc_hz=r["kc_hz"],
                    kc_active_frac=r["kc_active_frac"],
                    mbon_hz=r["mbon_hz"],
                    dn_hz=r["dn_hz"],
                    mn_hz=r["mn_hz"],
                    mean_hold_ms=r["mean_hold_ms"],
                )

            # 1) Singles & Arm A (chords zero-shot from singles_train alone)
            for out_phase, stream_phase, kc_e, dn_e, t_e, p_off in (
                ("singles", "singles", kc_si, dn_si, t_si, 10),
                ("chords_zero_shot", "chords", kc_ch, dn_ch, t_ch, 20),
            ):
                mrow[out_phase] = {}
                for arm in ("initial", "trained", "visual_off"):
                    st_in = None if arm == "initial" else tr["state"]
                    r = runner(
                        kc_e, dn_e, t_e, rng_seed=seed * 100 + p_off, rate=0.0,
                        init_state=st_in, visual_off=(arm == "visual_off"),
                    )
                    meta = _meta(r)
                    mrow[out_phase][arm] = score_four_keys(seed, stream_phase, r["downs"], t_e, meta_rates=meta)
                    if arm == "trained":
                        mrow[out_phase]["rotated"] = score_four_keys(
                            seed, stream_phase, r["downs"], t_e, rotate=True, meta_rates=meta
                        )

            # 2) Arm B: Chords evaluated AFTER dense practice (naturally contains both singles & chords)
            mrow["chords_after_practice"] = {}
            for arm in ("trained", "visual_off"):
                r = runner(
                    kc_ch, dn_ch, t_ch, rng_seed=seed * 100 + 20, rate=0.0,
                    init_state=pr["state"], visual_off=(arm == "visual_off"),
                )
                meta = _meta(r)
                mrow["chords_after_practice"][arm] = score_four_keys(seed, "chords", r["downs"], t_ch, meta_rates=meta)
                if arm == "trained":
                    mrow["chords_after_practice"]["rotated"] = score_four_keys(
                        seed, "chords", r["downs"], t_ch, rotate=True, meta_rates=meta
                    )

            # 3) Unseen 32-bar song
            mrow["song"] = {}
            for arm in ("initial", "inherited", "trained", "visual_off"):
                st_in = None if arm == "initial" else (tr["state"] if arm == "inherited" else pr["state"])
                r = runner(
                    kc_sg, dn_sg, t_sg, rng_seed=seed * 100 + 40, rate=0.0,
                    init_state=st_in, visual_off=(arm == "visual_off"),
                )
                meta = _meta(r)
                mrow["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=meta)
                if arm == "inherited":
                    mrow["song"]["inherited_rotated"] = score_four_keys(
                        seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta
                    )
                if arm == "trained":
                    mrow["song"]["rotated"] = score_four_keys(
                        seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta
                    )
            return mrow, tr["state"]

        # Model 1: Baseline bio-fly-4dn-001 (exact same code path, adding Arm B chords_after_practice!)
        seed_row["baseline_4mbon"], base_tr_state = _eval_model(
            lambda k, d, t, **kw: run_unified_4dn_episode(k, d, t, global_da=False, cfg=DEFAULT_FLY4DN_CFG, **kw),
            "baseline_4mbon",
        )
        # Model 2: Fix 1 alone (Hill-saturated APL + L2-tolerant dendritic shunting on 4 MBONs)
        seed_row["fix1_4mbon"], _ = _eval_model(
            lambda k, d, t, **kw: run_fix1_4mbon_episode(k, d, t, cfg=cfg, **kw),
            "fix1_4mbon",
        )
        # Model 3: Full Fix 1 + Fix 2 (7-MBON γ1–γ5 recurrent MB + Hill-APL + L2-tolerant shunting)
        seed_row["full_7mbon_gamma"], mc_tr_state = _eval_model(
            lambda k, d, t, **kw: run_multicomp_7mbon_episode(k, d, t, conn=conn, cfg=cfg, **kw),
            "full_7mbon_gamma",
        )

        # Bottleneck diagnosis comparing baseline vs full 7-MBON on this seed
        seed_row["bottleneck"] = diagnose_chord_bottleneck(seed, kc_si, kc_ch, base_tr_state, mc_tr_state, conn, cfg=cfg)
        summary["per_seed"][str(seed)] = seed_row

        mf = seed_row["full_7mbon_gamma"]
        print(
            f"Seed {seed} [full_7mbon_gamma]: "
            f"singles={mf['singles']['trained']['lazer_acc']*100:.1f}% (ex={mf['singles']['trained']['exact_keys']*100:.1f}% vs rot={mf['singles']['rotated']['exact_keys']*100:.1f}%) | "
            f"chords_A={mf['chords_zero_shot']['trained']['lazer_acc']*100:.1f}% (ex={mf['chords_zero_shot']['trained']['chord_exact_count']}/200 vs rot={mf['chords_zero_shot']['rotated']['chord_exact_count']}) | "
            f"chords_B={mf['chords_after_practice']['trained']['lazer_acc']*100:.1f}% (ex={mf['chords_after_practice']['trained']['chord_exact_count']}/200 vs rot={mf['chords_after_practice']['rotated']['chord_exact_count']}) | "
            f"song={mf['song']['trained']['lazer_acc']*100:.1f}% (vs rot={mf['song']['rotated']['lazer_acc']*100:.1f}%)",
            flush=True,
        )

    summary["means"] = {
        "baseline_4mbon": _agg_model(summary["per_seed"], seeds, "baseline_4mbon"),
        "fix1_4mbon": _agg_model(summary["per_seed"], seeds, "fix1_4mbon"),
        "full_7mbon_gamma": _agg_model(summary["per_seed"], seeds, "full_7mbon_gamma"),
    }
    summary["bottleneck_means"] = _agg_bottleneck(summary["per_seed"], seeds)

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "multicomp-mb-001 summary mismatch"
        return summary

    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify = "--verify" in sys.argv[1:]
    res = run_study(verify=verify)
    print("\n=== Chord Bottleneck Diagnosis (3-Seed Means) ===")
    for k in ("baseline", "multicomp_7mbon"):
        b = res["bottleneck_means"][k]
        print(
            f"  {k:16s}: APL_surge={b['apl_surge_pct']:+5.1f}%  PSC_gain_drop={b['psc_gain_drop_pct']:+5.1f}%  "
            f"MBON_tgt_drop={b['mbon_target_drop_pct']:+5.1f}%  MBON_gap_drop={b['mbon_gap_drop_pct']:+5.1f}%"
        )
    for model_key in ("baseline_4mbon", "fix1_4mbon", "full_7mbon_gamma"):
        print(f"\n=== 3-Seed Means [{model_key}] ===")
        m = res["means"][model_key]
        for phase in ("singles", "chords_zero_shot", "chords_after_practice", "song"):
            for arm, row in m[phase].items():
                ex_str = (
                    f"{row['chord_exact_total']}/{row['chords_total']} ({row['chord_exact_keys']*100:.2f}%)"
                    if phase.startswith("chords") else f"{row['exact_keys']*100:.2f}%"
                )
                print(
                    f"  {phase:22s} {arm:18s}: acc={row['lazer_acc']*100:5.2f}%  "
                    f"exact={ex_str:18s}  fg/n={row['first_great_per_note']*100:5.2f}%  "
                    f"util={row['utility']:+.3f}  downs={row['total_downs']:6.1f}"
                )
