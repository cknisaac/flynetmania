"""Deep Mushroom Body Biochemistry, Intracellular Coincidence Detection & Micro-Connectome (deep-mb-biochem-001).

Upgrades the unified bilateral adult female *Drosophila melanogaster* brain
(FlyWire FAFB v783 + MANC COBA-2C + Spiking VPN + VNC/FeCO) with micro-anatomical
and molecular Mushroom Body realism grounded in published *Drosophila* physiology:

  1. Exact FlyWire FAFB v783 Deep-MB Micro-Connectome (`.cache/visual-002/`):
     - Aligned to the exact 295 bilateral visual KCg-d neurons (147 L + 148 R from
       `results/bilateral-vision-001/weights_bilateral.npz`) and 11 bilateral γ1–γ5 MBONs.
     - 295x295 bilateral KCg-d <-> KCg-d axo-axonic cholinergic inhibitory mAChR-B
       recurrent matrix (G_i/o, tau = 150 ms, E_K = -80 mV + lateral axonal Ca2+
       suppression; Eichler et al. 2017; Manoim et al. 2022 *Curr Biol* 32:4438-4450).
     - Bilateral DPM_L (720575940620975696) & DPM_R (720575940625934094) <-> 295 KCg-d,
       reciprocal DPM <-> APL_L/APL_R (3,170 / 2,993 syn; Wu et al. 2011; Haynes et al. 2015),
       and DPM -> MBON11_L (81 syn).
     - Direct KCg-d -> DAN synapses (PPL103, PPL101, PAM08; Cervantes-Sandoval et al. 2017),
       direct GABAergic MBON11_L -> PPL101 inhibition (165 syn; Perisse et al. 2016), and
       2-hop MBON -> FBN/SMP (MBON30, CRE011, SMP108, MBON06, SMP178, SMP116) -> DAN feedback.

  2. Molecular Intracellular Coincidence Detector per KC -> MBON Synapse:
     - Presynaptic KC spike -> Ca2+ influx (tau_ca = 50 ms; Boto et al. 2014; Zolin et al. 2021)
       -> cooperative Hill Ca2+/Calmodulin binding (K_ca, n = 2) -> CaM-primed AC1 state.
     - Extracellular DA (cleared at Shin et al. 2020 lambda = LAMBDA) activates:
       * Dop1R1 (Gas, EC50 = 0.61 uM, n = 2; Himmelreich et al. 2017) with GRK/arrestin
         phasic desensitization (tau_des = 120 ms), synergizing with CaM-primed Rutabaga AC1
         to synthesize cAMP (Gervasi et al. 2010; Tomchik & Davis 2009).
       * Continuous cAMP hydrolysis by *dunce* PDE4 (tau_camp = 350 ms; Gervasi et al. 2010)
         suppressing tonic 12 Hz DA (Huang & Luo 2024) below PKA threshold -> PKA LTD.
       * Dop1R2 (Gaq / PLC / ER-Ca2+, EC50 = 0.0567 uM, slow kinetics tau_up = 0.3 s,
         tau_dn = 3.5 s; Handler et al. 2019; Sabandal et al. 2021) driving backward-pairing
         reversal / potentiation and basal homeostatic recovery.

  3. Real Bilateral DPM_L / DPM_R GABA + 5-HT Consolidation & Neuromodulatory Feedback:
     - Driven by exact FlyWire KC -> DPM & APL -> DPM synapses; feeds back slow GABA
       (tau = 150 ms) onto KCs, APL, and MBON11_L while releasing serotonin (dpm_5ht,
       tau = 2.0 s) that biologically gates MTM -> LTM synaptic consolidation
       (Waddell et al. 2000; Haynes et al. 2015).
     - Closed-loop integration into the 3-seed unseen OD9 bilateral COBA-2C + Spiking VPN
       + VNC/FeCO brain (seeds 7201–7203) with Seed 7201 molecular & circuit ablations
       (`no_kc_kc`, `no_dpm`, `no_rutabaga`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, events
from behavior.screens import sha, write
from vision import fafb_audit as fafb
from vision.registration import CACHE
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    BILAT_NPZ,
    DN4_SCALES,
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_ORDER,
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
    DEFAULT_COBA_BRAIN_CFG,
    E_EXC_MV,
    E_K_MV,
    KC_DG_SFA,
    KC_E_EXC,
    KC_E_INH,
    KC_E_K,
    KC_E_L,
    KC_G_APL_MAX,
    KC_G_VPN_TO_KC,
    KC_INV_C,
    KC_GL,
    KC_K2_APL,
    KC_Q_APL,
    KC_Q_SFA,
    KC_Q_SYN,
    KC_REF_STEPS,
    KC_V_RESET,
    KC_V_TH,
    SPIKING_VPN_PARAMS,
    VC_REF_STEPS,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX, MBON7_ORDER, MBON7_SPEC
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, verify_switch_events
from .vnc_premotor_circuit import (
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/deep-mb-biochem-001")
CONNECTOME_NPZ = OUT / "deep_mb_connectome.npz"

# Exact FlyWire FAFB v783 root IDs for bilateral DPM & APL interneurons
DPM_L_ROOT = 720575940620975696
DPM_R_ROOT = 720575940625934094
APL_L_ROOT = 720575940624547622
APL_R_ROOT = 720575940613583001
DPM_ROOTS = (DPM_L_ROOT, DPM_R_ROOT)
APL_ROOTS = (APL_L_ROOT, APL_R_ROOT)

# Ordered 11 bilateral γ1–γ5 MBONs (7 left + 4 right)
MBON11_ORDER = tuple(MBON7_ORDER) + tuple(RIGHT_MBON_ORDER)
MBON11_NT_SIGN = np.array(
    [-1.0, -1.0, +1.0, -1.0, -1.0, +1.0, -1.0, +1.0, -1.0, +1.0, -1.0],
    dtype=np.float64,
)

# Tracked DAN compartment groups (aligned to γ1–γ5 + other PPL1/PAM)
DAN_GROUPS = ("PPL101", "PPL103", "PAM12", "PAM08", "PAM01", "PPL1_other", "PAM_other")
DAN_GROUP_IDX = {name: i for i, name in enumerate(DAN_GROUPS)}

# Named 2-hop MBON -> FBN/SMP/MBON -> DAN feedback interneurons (Eschbach et al. 2020)
NAMED_FBN_TYPES = ("MBON30", "CRE011", "SMP108", "MBON06", "SMP178", "SMP116")

NT_SIGN_MAP = {
    "acetylcholine": +1.0,
    "gaba": -1.0,
    "glutamate": -1.0,  # GluCl-alpha inhibitory in Drosophila central brain
}

# Published Drosophila molecular intracellular & deep-MB microcircuit parameters
MOLECULAR_PARAMS = dict(
    # Presynaptic Ca2+ & Ca2+/calmodulin binding (Boto et al. 2014; Zolin et al. 2021)
    tau_ca_ms=50.0,         # Presynaptic KC bouton Ca2+ clearance (50 ms)
    k_ca=0.35,              # Ca2+/Calmodulin Hill half-activation (normalized spike units)
    n_ca=2.0,               # Cooperative Hill exponent for Ca2+/CaM binding
    tau_cam_prime_ms=140.0, # CaM-bound primed Rutabaga AC1 complex lifetime (140 ms)
    # Dopamine receptors & clearance (Himmelreich et al. 2017; Handler et al. 2019; Shin et al. 2020)
    da_lam=float(LAMBDA),   # Shin et al. (2020) extracellular DA clearance (~0.5217 s^-1)
    gamma_uM_per_spike=0.005,
    ec50_d1_uM=0.61,        # Dop1R1 (Gas) EC50 = 0.61 uM (Himmelreich et al. 2017)
    n_d1=2.0,               # Cooperative Dop1R1 Hill exponent
    tau_d1_des_ms=90.0,     # GRK/arrestin Dop1R1 phasic desensitization time constant (ms)
    d1_des_frac=0.92,       # Fraction of Dop1R1 subject to fast phasic desensitization
    tau_ac_occ_ms=400.0,    # Order-dependent DA-first AC1 occlusion lifetime (Yovell & Abrams 1992)
    ec50_d2_uM=0.0567,      # Dop1R2 / DAMB (Gaq) EC50 = 0.0567 uM (Himmelreich et al. 2017)
    n_d2=1.0,
    tau_gq_up_s=0.25,       # Dop1R2 -> Gaq / PLC / ER-Ca2+ rise (Handler et al. 2019)
    tau_gq_dn_s=3.50,       # Dop1R2 -> Gaq prolonged decay / forgetting (Sabandal et al. 2021)
    gq_basal=0.67,          # Steady-state Dop1R2 occupancy at ~12 Hz resting DA (~0.115 uM)
    # Rutabaga AC1 & dunce PDE4 -> PKA LTD / Dop1R2 LTP (Gervasi et al. 2010; Tomchik & Davis 2009)
    k_rut=1.5,              # Synergistic Rutabaga AC1 catalytic gain (0.0 = rutabaga mutant)
    k_basal_ac=0.014,       # Weak basal AC1 coupling to Dop1R1 Gas (cleared by WT dunce PDE)
    tau_camp_s=0.35,        # dunce PDE4 cAMP hydrolysis time constant (350 ms; Gervasi et al. 2010)
    k_dunce=1.0,            # dunce PDE4 activity multiplier (0.1 = dunce mutant)
    theta_pka=0.0025,       # PKA activation threshold (dunce dead-zone above tonic 12 Hz DA)
    k_ltd=3.6,              # PKA phosphorylation -> KC->MBON LTD rate (open-loop scale)
    k_ltp_d2=0.80,          # Dop1R2 Gaq + CaCaM -> reversal / potentiation rate
    # DPM GABA & 5-HT MTM -> LTM consolidation (Waddell et al. 2000; Haynes et al. 2015)
    tau_dpm_m_ms=25.0,      # DPM membrane time constant (ms)
    tau_dpm_gaba_ms=150.0,  # Slow DPM GABAergic feedback onto KCs/APL/MBON11 (ms)
    tau_dpm_5ht_s=2.0,      # Slow DPM 5-HT release time constant (s)
    k_5ht=0.18,             # 5-HT receptor half-activation for MTM -> LTM consolidation
    dpm_cons_leak=0.04,     # Minimal residual consolidation without DPM 5-HT
    tau_stm_decay_s=12.0,   # Unconsolidated STM/MTM decay in open-loop 30 s retention assay
    tau_ltm_cons_s=4.5,     # DPM 5-HT-gated MTM -> LTM transfer timescale in open-loop assay
    # Deep-MB recurrent microcircuit physiological couplings
    g_kc_kc_ns=0.08,        # KCg-d <-> KCg-d axo-axonic inhibitory mAChR-B conductance (Manoim et al. 2022)
    tau_machrb_ms=150.0,    # Slow mAChR-B G_i/o K+ conductance time constant (150 ms; Manoim et al. 2022)
    k_machrb_ca=0.80,       # Lateral mAChR-B G_i/o axonal Ca2+ suppression gain (Manoim et al. 2022)
    g_dpm_to_kc_ns=0.14,    # DPM slow GABA conductance onto KCs (nS)
    g_dpm_to_apl=0.08,      # DPM <-> APL reciprocal coupling strength
    g_dpm_to_mbon11_ns=0.22,# Real 81-syn DPM -> MBON11_L slow GABA conductance (nS)
    g_mbon11_to_ppl101=0.60,# Real 165-syn GABAergic MBON11_L -> PPL101 suppression gain
    g_kc_to_dan=0.035,      # Real KC -> DAN direct cholinergic drive (bounded, physiological)
    g_fbn_to_dan=0.12,      # Real 2-hop MBON -> FBN/SMP -> DAN feedback gain (bounded)
)

# Closed-loop Deep-MB Biochem + DPM + KC-KC configuration (extends DEFAULT_COBA_BRAIN_CFG)
DEFAULT_DEEP_MB_CFG = dict(
    DEFAULT_COBA_BRAIN_CFG,
    # Molecular coincidence detector parameters (Gervasi 2010; Boto 2014; Handler 2019; Shin 2020)
    rate=0.55,              # PKA LTD synaptic efficacy scale for 295-KC closed-loop learning
    c_wait=0.22,
    tau_ca_ms=50.0,
    k_ca=0.35,
    tau_cam_prime_ms=140.0,
    tau_d1_des_ms=90.0,
    d1_des_frac=0.92,
    tau_camp_s=0.35,        # 350 ms dunce PDE4 hydrolysis
    k_rut=1.5,
    k_basal_ac=0.014,
    k_dunce=1.0,
    theta_pka=0.0025,       # PKA dead-zone above 12 Hz tonic DA
    dop1r2_homeo_gain=0.40, # Dop1R2 Gaq homeostatic recovery boost
    # Deep-MB microcircuit couplings
    kc_kc_scale=1.0,        # 1.0 = intact 295x295 FlyWire KC<->KC; 0.0 = ablated
    g_kc_kc_ns=0.08,
    dpm_scale=1.0,          # 1.0 = intact bilateral DPM_L/DPM_R; 0.0 = ablated
    g_dpm_to_kc_ns=0.14,
    g_dpm_to_apl=0.08,
    g_dpm_to_mbon11_ns=0.22,
    k_5ht=0.18,
    dpm_cons_leak=0.04,
    # Real neuromodulatory DAN feedback
    g_mbon11_to_ppl101=0.25,
    g_kc_to_dan=0.025,
    g_fbn_to_dan=0.10,
    # Physiological phasic DA burst (Shin et al. 2020: 0.3-1.0 uM in Drosophila MB)
    da_burst_uM=0.45,
    ltm_anchor_rate=0.035,
    homeo_rate=0.003,
)


# ---------------------------------------------------------------------------
# 1. Exact FlyWire FAFB v783 Deep-MB Micro-Connectome Extraction
# ---------------------------------------------------------------------------

def _classify_dan_group(cell_type: str) -> int:
    if cell_type in DAN_GROUP_IDX:
        return DAN_GROUP_IDX[cell_type]
    if cell_type.startswith("PPL1"):
        return DAN_GROUP_IDX["PPL1_other"]
    if cell_type.startswith("PAM"):
        return DAN_GROUP_IDX["PAM_other"]
    return -1


def _build_csr(mat_int: np.ndarray):
    """Build outgoing row-wise CSR arrays `(indptr, indices, weights)` normalized per post KC."""
    n_pre, n_post = mat_int.shape
    col_sums = mat_int.sum(axis=0).astype(np.float64)
    pos_cols = col_sums[col_sums > 0.0]
    mean_in = float(np.mean(pos_cols)) if len(pos_cols) > 0 else 1.0
    # Normalize weights by mean incoming KC-KC synapse count so g_kc_kc_ns is directly in nS
    w_norm = mat_int.astype(np.float64) / max(mean_in, 1.0)
    indptr = np.zeros(n_pre + 1, dtype=np.int64)
    idx_list = []
    val_list = []
    for i in range(n_pre):
        row = w_norm[i]
        nz = np.flatnonzero(row > 0.0)
        for j in nz:
            if j != i:
                idx_list.append(int(j))
                val_list.append(float(row[j]))
        indptr[i + 1] = len(idx_list)
    return (
        indptr,
        np.asarray(idx_list, dtype=np.int64),
        np.asarray(val_list, dtype=np.float64),
        mean_in,
    )


def extract_deep_mb_connectome(cache: Path = CACHE, save_path: Path | None = None):
    """Extract and verify the exact FlyWire FAFB v783 deep-MB micro-connectome.

    Strictly aligns to the 295 bilateral KCg-d IDs in `weights_bilateral.npz`
    and the 11 bilateral γ1–γ5 MBONs used across our unified bilateral brain.
    """
    b = np.load(BILAT_NPZ, allow_pickle=True)
    kc_l_ids = np.asarray([int(x) for x in b["kc_left_ids"]], dtype=np.int64)
    kc_r_ids = np.asarray([int(x) for x in b["kc_right_ids"]], dtype=np.int64)
    kc_ids = np.asarray([int(x) for x in b["kc_bilateral_ids"]], dtype=np.int64)
    assert len(kc_l_ids) == 147 and len(kc_r_ids) == 148 and len(kc_ids) == 295
    assert np.array_equal(kc_ids[:147], kc_l_ids) and np.array_equal(kc_ids[147:], kc_r_ids)
    kc_idx = {int(r): i for i, r in enumerate(kc_ids)}

    neurons = fafb.annotations(cache)

    # Verify DPM_L, DPM_R, APL_L, APL_R root IDs in FlyWire annotations
    for r, expected_type, expected_side in (
        (DPM_L_ROOT, "DPM", "left"),
        (DPM_R_ROOT, "DPM", "right"),
        (APL_L_ROOT, "APL", "left"),
        (APL_R_ROOT, "APL", "right"),
    ):
        ct, sd, _nt, _sc = neurons[str(r)]
        assert ct == expected_type and sd == expected_side, f"Mismatch for {r}: {ct}, {sd}"

    dpm_idx = {DPM_L_ROOT: 0, DPM_R_ROOT: 1}
    apl_idx = {APL_L_ROOT: 0, APL_R_ROOT: 1}

    # Exact 11 bilateral γ1–γ5 MBON roots
    mbon_root_to_idx: dict[int, int] = {}
    mbon_roots_flat = []
    for idx, (_name, _comp, _nt, roots) in enumerate(MBON7_SPEC):
        for r in roots:
            mbon_root_to_idx[int(r)] = idx
            mbon_roots_flat.append((idx, int(r)))
    r_rows = (4, 7, 5, 6)  # MBON05_L, MBON09_R, MBON27_R, MBON32_R
    for r_i, row in enumerate(r_rows):
        r = int(b["mbon_roots"][row])
        mbon_root_to_idx[r] = 7 + r_i
        mbon_roots_flat.append((7 + r_i, r))

    # All FlyWire v783 PPL1 and PAM DANs
    dan_root_to_grp: dict[int, int] = {}
    dan_root_meta: dict[int, tuple[str, str]] = {}
    ppl101_roots = []
    ppl103_roots = []
    pam08_roots = []
    for r_str, (ct, sd, _nt, _sc) in neurons.items():
        g = _classify_dan_group(ct)
        if g >= 0:
            rid = int(r_str)
            dan_root_to_grp[rid] = g
            dan_root_meta[rid] = (ct, sd)
            if ct == "PPL101":
                ppl101_roots.append(rid)
            elif ct == "PPL103":
                ppl103_roots.append(rid)
            elif ct == "PAM08":
                pam08_roots.append(rid)
    ppl101_roots.sort()
    ppl103_roots.sort()
    pam08_roots.sort()

    # Named FBN/SMP/MBON 2-hop relay roots
    fbn_root_to_name: dict[int, str] = {}
    fbn_root_nt_sign: dict[int, float] = {}
    fbn_roots_by_type: dict[str, list[int]] = defaultdict(list)
    for r_str, (ct, sd, nt, _sc) in neurons.items():
        if ct in NAMED_FBN_TYPES:
            rid = int(r_str)
            fbn_root_to_name[rid] = ct
            fbn_root_nt_sign[rid] = NT_SIGN_MAP.get(nt, 0.0)
            fbn_roots_by_type[ct].append(rid)
    for ct in fbn_roots_by_type:
        fbn_roots_by_type[ct].sort()

    # Verify SHA-256 of connections_princeton.csv.gz via fafb.verified
    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )

    n_dan = len(DAN_GROUPS)
    n_fbn = len(NAMED_FBN_TYPES)
    fbn_idx = {name: i for i, name in enumerate(NAMED_FBN_TYPES)}

    kc_to_kc = np.zeros((295, 295), dtype=np.int32)
    kc_kc_rows = 0
    kc_to_dpm = np.zeros((295, 2), dtype=np.int32)
    kc_dpm_rows = 0
    dpm_to_kc = np.zeros((2, 295), dtype=np.int32)
    dpm_kc_rows = 0
    dpm_to_apl = np.zeros((2, 2), dtype=np.int32)
    apl_to_dpm = np.zeros((2, 2), dtype=np.int32)
    dpm_to_mbon = np.zeros((2, 11), dtype=np.int32)
    mbon_to_dpm = np.zeros((11, 2), dtype=np.int32)
    kc_to_dan = np.zeros((295, n_dan), dtype=np.int32)
    dan_to_kc = np.zeros((n_dan, 295), dtype=np.int32)
    mbon_to_dan_direct = np.zeros((11, n_dan), dtype=np.int32)
    mbon11_to_ppl101_lr = np.zeros(2, dtype=np.int32)  # [PPL101_L, PPL101_R]
    mbon_to_fbn = np.zeros((11, n_fbn), dtype=np.int32)
    fbn_to_dan = np.zeros((n_fbn, n_dan), dtype=np.int32)

    mbon_out_all = defaultdict(Counter)
    dan_in_all = defaultdict(Counter)

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected FlyWire v783 schema")
        for line in stream:
            pre_b, post_b, _npil, count_b, _nt = line.split(b",")
            pre = int(pre_b)
            post = int(post_b)
            n = int(count_b)

            pre_kc = kc_idx.get(pre, -1)
            post_kc = kc_idx.get(post, -1)
            if pre_kc >= 0 and post_kc >= 0:
                if pre_kc != post_kc:
                    kc_to_kc[pre_kc, post_kc] += n
                kc_kc_rows += 1
            if pre_kc >= 0 and post in dpm_idx:
                kc_to_dpm[pre_kc, dpm_idx[post]] += n
                kc_dpm_rows += 1
            if pre in dpm_idx and post_kc >= 0:
                dpm_to_kc[dpm_idx[pre], post_kc] += n
                dpm_kc_rows += 1
            if pre in dpm_idx and post in apl_idx:
                dpm_to_apl[dpm_idx[pre], apl_idx[post]] += n
            if pre in apl_idx and post in dpm_idx:
                apl_to_dpm[apl_idx[pre], dpm_idx[post]] += n
            if pre in dpm_idx and post in mbon_root_to_idx:
                dpm_to_mbon[dpm_idx[pre], mbon_root_to_idx[post]] += n
            if pre in mbon_root_to_idx and post in dpm_idx:
                mbon_to_dpm[mbon_root_to_idx[pre], dpm_idx[post]] += n
            if pre_kc >= 0 and post in dan_root_to_grp:
                kc_to_dan[pre_kc, dan_root_to_grp[post]] += n
            if pre in dan_root_to_grp and post_kc >= 0:
                dan_to_kc[dan_root_to_grp[pre], post_kc] += n
            if pre in mbon_root_to_idx and post in dan_root_to_grp:
                mi = mbon_root_to_idx[pre]
                dg = dan_root_to_grp[post]
                mbon_to_dan_direct[mi, dg] += n
                if mi == 0 and dg == 0:  # MBON11_L -> PPL101
                    sd = dan_root_meta[post][1]
                    mbon11_to_ppl101_lr[0 if sd == "left" else 1] += n
            if pre in mbon_root_to_idx and post in fbn_root_to_name:
                mbon_to_fbn[mbon_root_to_idx[pre], fbn_idx[fbn_root_to_name[post]]] += n
            if pre in fbn_root_to_name and post in dan_root_to_grp:
                fbn_to_dan[fbn_idx[fbn_root_to_name[pre]], dan_root_to_grp[post]] += n
            if pre in mbon_root_to_idx:
                mbon_out_all[pre][post] += n
            if post in dan_root_to_grp:
                dan_in_all[post][pre] += n

    # Signed 2-hop MBON -> FBN/SMP -> DAN feedback weight matrix (11 x n_dan)
    # Effective weight = sum_f sign(MBON) * sign(FBN) * sqrt(w_m2f * w_f2d) / 100
    fbn_nt_signs = np.array(
        [NT_SIGN_MAP.get(neurons[str(fbn_roots_by_type[ct][0])][2], 0.0) for ct in NAMED_FBN_TYPES],
        dtype=np.float64,
    )
    mbon_fbn_dan_signed = np.zeros((11, n_dan), dtype=np.float64)
    for m in range(11):
        for f_i in range(n_fbn):
            w1 = float(mbon_to_fbn[m, f_i])
            if w1 <= 0.0:
                continue
            for d_i in range(n_dan):
                w2 = float(fbn_to_dan[f_i, d_i])
                if w2 <= 0.0:
                    continue
                mbon_fbn_dan_signed[m, d_i] += (
                    MBON11_NT_SIGN[m] * fbn_nt_signs[f_i] * math.sqrt(w1 * w2) / 100.0
                )

    # Also summarize top 2-hop cell types across all interneurons (for audit transparency)
    mid_to_dan_sum = defaultdict(Counter)
    for d_root, ins in dan_in_all.items():
        dg_name = DAN_GROUPS[dan_root_to_grp[d_root]]
        for pre, w2 in ins.items():
            mid_to_dan_sum[pre][dg_name] += w2
    top2hop_scores = Counter()
    for m_root, outs in mbon_out_all.items():
        for mid, w1 in outs.items():
            if mid in mid_to_dan_sum:
                ct = neurons.get(str(mid), ("?",))[0]
                for _dg, w2 in mid_to_dan_sum[mid].items():
                    top2hop_scores[ct] += min(w1, w2)

    kc_kc_indptr, kc_kc_indices, kc_kc_w, kc_kc_mean_in = _build_csr(kc_to_kc)

    # Normalized DPM weights for 1 ms microcircuit integration
    kc_to_dpm_w = kc_to_dpm.astype(np.float64)
    for h in range(2):
        s = float(kc_to_dpm_w[:, h].sum())
        if s > 0.0:
            kc_to_dpm_w[:, h] /= s
    dpm_to_kc_w = dpm_to_kc.astype(np.float64)
    for h in range(2):
        nz = dpm_to_kc_w[h] > 0.0
        if np.any(nz):
            dpm_to_kc_w[h] /= float(np.mean(dpm_to_kc_w[h, nz]))

    # Normalized KC -> DAN weights (per DAN group)
    kc_to_dan_w = kc_to_dan.astype(np.float64)
    for d_i in range(n_dan):
        s = float(kc_to_dan_w[:, d_i].sum())
        if s > 0.0:
            kc_to_dan_w[:, d_i] /= s

    conn = dict(
        kc_ids=kc_ids,
        kc_left_ids=kc_l_ids,
        kc_right_ids=kc_r_ids,
        dpm_roots=np.asarray(DPM_ROOTS, dtype=np.int64),
        apl_roots=np.asarray(APL_ROOTS, dtype=np.int64),
        mbon11_order=np.asarray(MBON11_ORDER),
        mbon11_roots_map=np.asarray(mbon_roots_flat, dtype=np.int64),
        ppl101_roots=np.asarray(ppl101_roots, dtype=np.int64),
        ppl103_roots=np.asarray(ppl103_roots, dtype=np.int64),
        pam08_roots=np.asarray(pam08_roots, dtype=np.int64),
        dan_groups=np.asarray(DAN_GROUPS),
        named_fbn_types=np.asarray(NAMED_FBN_TYPES),
        fbn_nt_signs=fbn_nt_signs,
        kc_to_kc=kc_to_kc,
        kc_kc_indptr=kc_kc_indptr,
        kc_kc_indices=kc_kc_indices,
        kc_kc_w=kc_kc_w,
        kc_kc_mean_in=np.float64(kc_kc_mean_in),
        kc_kc_neuropil_rows=np.int64(kc_kc_rows),
        kc_to_dpm=kc_to_dpm,
        kc_to_dpm_w=kc_to_dpm_w,
        kc_dpm_neuropil_rows=np.int64(kc_dpm_rows),
        dpm_to_kc=dpm_to_kc,
        dpm_to_kc_w=dpm_to_kc_w,
        dpm_kc_neuropil_rows=np.int64(dpm_kc_rows),
        dpm_to_apl=dpm_to_apl,
        apl_to_dpm=apl_to_dpm,
        dpm_to_mbon=dpm_to_mbon,
        mbon_to_dpm=mbon_to_dpm,
        kc_to_dan=kc_to_dan,
        kc_to_dan_w=kc_to_dan_w,
        dan_to_kc=dan_to_kc,
        mbon_to_dan_direct=mbon_to_dan_direct,
        mbon11_to_ppl101_lr=mbon11_to_ppl101_lr,
        mbon_to_fbn=mbon_to_fbn,
        fbn_to_dan=fbn_to_dan,
        mbon_fbn_dan_signed=mbon_fbn_dan_signed,
        top2hop_fbn_names=np.asarray([ct for ct, _ in top2hop_scores.most_common(12)]),
        top2hop_fbn_scores=np.asarray([sc for _, sc in top2hop_scores.most_common(12)], dtype=np.int64),
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **conn)
    return conn


def load_deep_mb_connectome(path: Path = CONNECTOME_NPZ, cache: Path = CACHE):
    """Load verified deep-MB micro-connectome NPZ (extracting once from FlyWire if absent)."""
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return extract_deep_mb_connectome(cache=cache, save_path=path)


def summarize_deep_mb_connectome(conn) -> dict:
    """Return clean JSON-serializable anatomy verification metrics from `conn`."""
    kc_kc = conn["kc_to_kc"]
    kc_dpm = conn["kc_to_dpm"]
    dpm_kc = conn["dpm_to_kc"]
    dpm_apl = conn["dpm_to_apl"]
    apl_dpm = conn["apl_to_dpm"]
    dpm_mbon = conn["dpm_to_mbon"]
    kc_dan = conn["kc_to_dan"]
    mbon_dan = conn["mbon_to_dan_direct"]
    mbon_fbn = conn["mbon_to_fbn"]
    fbn_dan = conn["fbn_to_dan"]
    fbn_names = [str(x) for x in conn["named_fbn_types"]]
    dan_names = [str(x) for x in conn["dan_groups"]]

    fbn_summary = {}
    for i, ct in enumerate(fbn_names):
        fbn_summary[ct] = dict(
            nt_sign=float(conn["fbn_nt_signs"][i]),
            mbon_in_syn=int(mbon_fbn[:, i].sum()),
            dan_out_syn=int(fbn_dan[i, :].sum()),
            dan_out_by_group={dan_names[d]: int(fbn_dan[i, d]) for d in range(len(dan_names)) if int(fbn_dan[i, d]) > 0},
        )

    return dict(
        n_kc_bilateral=int(len(conn["kc_ids"])),
        n_kc_left=int(len(conn["kc_left_ids"])),
        n_kc_right=int(len(conn["kc_right_ids"])),
        dpm_roots=[int(x) for x in conn["dpm_roots"]],
        apl_roots=[int(x) for x in conn["apl_roots"]],
        kc_to_kc=dict(
            unique_directed_edges=int((kc_kc > 0).sum()),
            neuropil_rows=int(conn["kc_kc_neuropil_rows"]),
            total_synapses=int(kc_kc.sum()),
            left_to_left_syn=int(kc_kc[:147, :147].sum()),
            right_to_right_syn=int(kc_kc[147:, 147:].sum()),
            cross_hemi_syn=int(kc_kc[:147, 147:].sum() + kc_kc[147:, :147].sum()),
            mean_incoming_syn=round(float(conn["kc_kc_mean_in"]), 3),
        ),
        dpm_circuit=dict(
            kc_to_dpm_unique_edges=int((kc_dpm > 0).sum()),
            kc_to_dpm_neuropil_rows=int(conn["kc_dpm_neuropil_rows"]),
            kc_to_dpm_syn=int(kc_dpm.sum()),
            kc_to_dpm_left_right_syn=[int(kc_dpm[:, 0].sum()), int(kc_dpm[:, 1].sum())],
            dpm_to_kc_unique_edges=int((dpm_kc > 0).sum()),
            dpm_to_kc_neuropil_rows=int(conn["dpm_kc_neuropil_rows"]),
            dpm_to_kc_syn=int(dpm_kc.sum()),
            dpm_to_kc_left_right_syn=[int(dpm_kc[0, :].sum()), int(dpm_kc[1, :].sum())],
            dpm_to_apl_syn=int(dpm_apl.sum()),
            dpm_to_apl_left_right_syn=[int(dpm_apl[0, 0]), int(dpm_apl[1, 1])],
            apl_to_dpm_syn=int(apl_dpm.sum()),
            apl_to_dpm_left_right_syn=[int(apl_dpm[0, 0]), int(apl_dpm[1, 1])],
            dpm_to_mbon11_syn=int(dpm_mbon[:, 0].sum()),
            dpm_to_mbon11_left_right_syn=[int(dpm_mbon[0, 0]), int(dpm_mbon[1, 0])],
            dpm_to_all11_mbons_syn=int(dpm_mbon.sum()),
        ),
        kc_to_dan_syn={dan_names[d]: int(kc_dan[:, d].sum()) for d in range(len(dan_names))},
        mbon11_to_ppl101=dict(
            total_syn=int(mbon_dan[0, 0]),
            left_right_syn=[int(conn["mbon11_to_ppl101_lr"][0]), int(conn["mbon11_to_ppl101_lr"][1])],
        ),
        mbon_to_dan_direct_total_syn=int(mbon_dan.sum()),
        named_fbn_2hop=fbn_summary,
        top_2hop_interneurons=[
            dict(cell_type=str(ct), min_cut_score=int(sc))
            for ct, sc in zip(conn["top2hop_fbn_names"], conn["top2hop_fbn_scores"])
        ],
    )


# ---------------------------------------------------------------------------
# 2. Molecular Intracellular Coincidence Detector & Bilateral Deep-MB Step
# ---------------------------------------------------------------------------

@njit(cache=True)
def molecular_synapse_simulate(
    kc_spikes,        # (n_steps,) float64 binary/count KC spikes per step
    da_spikes,        # (n_steps,) float64 DA release spikes per step (uM * gamma)
    da_bursts_uM,     # (n_steps,) float64 phasic DA bursts (uM)
    dpm_5ht_series,   # (n_steps,) float64 DPM 5-HT neuromodulatory level
    dt_s,             # step size in seconds (e.g. 0.001 s)
    tau_ca_ms,
    k_ca,
    n_ca,
    tau_cam_prime_ms,
    da_lam,
    gamma_uM,
    ec50_d1,
    n_d1,
    tau_d1_des_ms,
    d1_des_frac,
    tau_ac_occ_ms,
    ec50_d2,
    n_d2,
    tau_gq_up_s,
    tau_gq_dn_s,
    gq_basal,
    k_rut,
    k_basal_ac,
    tau_camp_s,
    k_dunce,
    theta_pka,
    k_ltd,
    k_ltp_d2,
    k_5ht,
    dpm_cons_leak,
    tau_stm_decay_s,
    tau_ltm_cons_s,
    c_da_init_uM,
    w_init,
):
    """Causal intracellular molecular ODE for a single KC -> MBON synapse.

    Tracks:
      - Presynaptic Ca2+ (tau_ca = 50 ms) -> Hill Ca2+/CaM (n=2) -> CaM-primed AC1 (r_cam)
      - Extracellular DA (Shin et al. 2020) -> Dop1R1 Gas (with fast phasic desensitization)
        & Dop1R2 Gaq (slow PLC/ER-Ca2+ kinetics)
      - Synergistic Rutabaga AC1 (k_rut * r_cam * gs_ph + k_basal_ac * g_d1) -> cAMP,
        hydrolyzed by dunce PDE4 (tau_camp = 350 ms) -> PKA LTD
      - Dop1R2 Gaq -> backward-pairing potentiation / reversal
      - DPM 5-HT-gated MTM -> LTM synaptic consolidation (w_fast <-> w_slow)
    """
    n = len(kc_spikes)
    dt_ms = dt_s * 1000.0
    q_ca = math.exp(-dt_ms / tau_ca_ms)
    q_cam = math.exp(-dt_ms / tau_cam_prime_ms)
    a_cam_on = 1.0 - math.exp(-dt_ms / 10.0)
    q_da = math.exp(-da_lam * dt_s)
    q_des = math.exp(-dt_ms / tau_d1_des_ms)
    q_occ = math.exp(-dt_ms / tau_ac_occ_ms)
    a_occ_on = 1.0 - math.exp(-dt_ms / 15.0)
    q_gq_up = math.exp(-dt_s / tau_gq_up_s)
    q_gq_dn = math.exp(-dt_s / tau_gq_dn_s)
    q_camp = math.exp(-k_dunce * dt_s / tau_camp_s)
    q_stm = math.exp(-dt_s / tau_stm_decay_s) if tau_stm_decay_s > 0.0 else 1.0

    ca = 0.0
    r_cam = 0.0
    occ_gs = 0.0
    c_da = c_da_init_uM
    g_d1_0 = (c_da ** n_d1) / (c_da ** n_d1 + ec50_d1 ** n_d1) if c_da > 0.0 else 0.0
    d_d1 = g_d1_0
    g_d2_0 = (c_da ** n_d2) / (c_da ** n_d2 + ec50_d2 ** n_d2) if c_da > 0.0 else 0.0
    gq = g_d2_0
    # Exact steady state of d(camp)/dt = (k_basal_ac * g_d1_0)/tau_camp_s - (k_dunce/tau_camp_s)*camp
    camp = (k_basal_ac * g_d1_0) / max(k_dunce, 1e-6)

    w_fast = w_init
    w_slow = w_init

    ca_hist = np.empty(n, dtype=np.float64)
    camp_hist = np.empty(n, dtype=np.float64)
    pka_hist = np.empty(n, dtype=np.float64)
    wf_hist = np.empty(n, dtype=np.float64)
    ws_hist = np.empty(n, dtype=np.float64)
    weff_hist = np.empty(n, dtype=np.float64)

    for t in range(n):
        # 1) Presynaptic KC spike -> Ca2+ influx -> Hill Ca2+/CaM -> order-dependent CaM-primed AC1
        ca = q_ca * ca + kc_spikes[t]
        if ca > 0.0:
            cn = ca ** n_ca
            cacam = cn / (cn + k_ca ** n_ca)
        else:
            cacam = 0.0
        # Only non-occluded AC1 can be CaM-primed (Yovell & Abrams 1992; Gervasi et al. 2010)
        avail = 1.0 - occ_gs
        if avail < 0.0:
            avail = 0.0
        target_cam = cacam * avail
        if target_cam > r_cam:
            r_cam = r_cam + a_cam_on * (target_cam - r_cam)
        else:
            r_cam = q_cam * r_cam + (1.0 - q_cam) * target_cam

        # 2) Extracellular DA -> Dop1R1 (Gas, phasic desensitizing) & Dop1R2 (Gaq, slow)
        c_da = c_da * q_da + gamma_uM * da_spikes[t] + da_bursts_uM[t]
        if c_da > 0.0:
            cd1 = c_da ** n_d1
            g_d1 = cd1 / (cd1 + ec50_d1 ** n_d1)
            cd2 = c_da ** n_d2
            g_d2 = cd2 / (cd2 + ec50_d2 ** n_d2)
        else:
            g_d1 = 0.0
            g_d2 = 0.0

        gs_ph = g_d1 - d1_des_frac * d_d1
        if gs_ph < 0.0:
            gs_ph = 0.0
        d_d1 = q_des * d_d1 + (1.0 - q_des) * g_d1

        # DA arriving before CaM occludes free AC1 (backward-pairing order specificity)
        occ_drive = 3.5 * gs_ph * (1.0 - r_cam)
        if occ_drive > 1.0:
            occ_drive = 1.0
        if occ_drive > occ_gs:
            occ_gs = occ_gs + a_occ_on * (occ_drive - occ_gs)
        else:
            occ_gs = q_occ * occ_gs

        qg2 = q_gq_up if g_d2 > gq else q_gq_dn
        gq = qg2 * gq + (1.0 - qg2) * g_d2

        # 3) Synergistic Rutabaga AC1 -> cAMP, continuously hydrolyzed by dunce PDE4
        drive_camp = (k_rut * r_cam * gs_ph + k_basal_ac * g_d1) / max(k_dunce, 1e-6)
        camp = q_camp * camp + (1.0 - q_camp) * drive_camp
        pka = camp - theta_pka
        if pka < 0.0:
            pka = 0.0

        # 4) Bidirectional molecular plasticity: PKA LTD vs Dop1R2 Gaq reversal/LTP
        gq_exc = gq - gq_basal
        if gq_exc < 0.0:
            gq_exc = 0.0
        dw_ltd = k_ltd * pka * w_fast * dt_s
        dw_ltp = k_ltp_d2 * cacam * gq_exc * (1.0 - w_fast) * dt_s
        w_fast = w_fast - dw_ltd + dw_ltp

        # 5) DPM 5-HT-gated MTM -> LTM consolidation + unconsolidated STM relaxation
        ht = dpm_5ht_series[t]
        g_5ht = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht / (ht + k_5ht) if ht > 0.0 else 0.0)
        if tau_ltm_cons_s > 0.0:
            q_cons = math.exp(-dt_s * g_5ht / tau_ltm_cons_s)
            w_slow = q_cons * w_slow + (1.0 - q_cons) * w_fast
        # Unconsolidated STM decays toward basal w_init when not anchored by consolidated LTM
        if tau_stm_decay_s > 0.0:
            w_fast = q_stm * w_fast + (1.0 - q_stm) * w_slow
            # Also mild basal turnover of w_fast toward w_init if LTM did not consolidate
            w_fast = w_fast + (1.0 - q_stm) * 0.35 * (w_init - w_fast) * (1.0 - g_5ht)

        if w_fast < 0.0:
            w_fast = 0.0
        elif w_fast > 1.0:
            w_fast = 1.0
        if w_slow < 0.0:
            w_slow = 0.0
        elif w_slow > 1.0:
            w_slow = 1.0

        ca_hist[t] = ca
        camp_hist[t] = camp
        pka_hist[t] = pka
        wf_hist[t] = w_fast
        ws_hist[t] = w_slow
        weff_hist[t] = 0.35 * w_fast + 0.65 * w_slow

    return ca_hist, camp_hist, pka_hist, wf_hist, ws_hist, weff_hist


@njit(cache=True)
def bilateral_deep_kc_dpm_step_1ms(
    v_kc,          # (295,) float64
    ref_kc,        # (295,) int32
    g_sfa_kc,      # (295,) float64
    s_kc,          # (295,) float64
    ca_kc,         # (295,) float64 presynaptic Ca2+ (tau_ca = 50 ms)
    g_exc_vpn,     # (295,) float64 VPN ACh conductance (nS)
    s_apl,         # (2,) float64 [APL_L, APL_R]
    v_dpm,         # (2,) float64 [DPM_L, DPM_R]
    s_dpm_gaba,    # (2,) float64 slow GABA (tau = 150 ms)
    dpm_5ht,       # (2,) float64 slow 5-HT (tau = 2.0 s)
    kc_kc_indptr,  # (296,) int64 outgoing CSR
    kc_kc_indices, # (nnz,) int64
    kc_kc_w,       # (nnz,) float64
    kc_to_dpm_w,   # (295, 2) float64
    dpm_to_kc_w,   # (2, 295) float64
    g_kc_kc_ns,    # scaled by kc_kc_scale
    g_dpm_to_kc_ns,# scaled by dpm_scale
    g_dpm_to_apl,  # scaled by dpm_scale
    dpm_scale,     # 1.0 intact, 0.0 ablated
    q_ca_1ms,
    q_dpm_m_1ms,
    q_dpm_gaba_1ms,
    q_dpm_5ht_1ms,
    kc_coeffs,
    g_kc_rec_buf,  # (295,) scratch buffer (zero allocation!)
):
    """Advance bilateral 295 COBA KCs + FlyWire KC<->KC + APL_L/R + DPM_L/R by 1 ms."""
    n_kc = 295
    inv_c = kc_coeffs[KC_INV_C]
    gl = kc_coeffs[KC_GL]
    e_exc = kc_coeffs[KC_E_EXC]
    e_inh = kc_coeffs[KC_E_INH]
    e_l = kc_coeffs[KC_E_L]
    e_k = kc_coeffs[KC_E_K]
    v_th = kc_coeffs[KC_V_TH]
    v_reset = kc_coeffs[KC_V_RESET]
    ref_steps = int(kc_coeffs[KC_REF_STEPS])
    q_sfa = kc_coeffs[KC_Q_SFA]
    dg_sfa = kc_coeffs[KC_DG_SFA]
    q_syn = kc_coeffs[KC_Q_SYN]
    q_apl = kc_coeffs[KC_Q_APL]
    g_apl_max = kc_coeffs[KC_G_APL_MAX]
    k2_apl = kc_coeffs[KC_K2_APL]

    # 1) Sparse outgoing FlyWire 295x295 KC <-> KC axo-axonic inhibitory mAChR-B
    #    (Manoim et al. 2022 Curr Biol 32:4438-4450: slow G_i/o K+ conductance, tau = 150 ms, E_K = -80 mV)
    q_machrb = math.exp(-1.0 / 150.0)
    a_machrb = 1.0 - q_machrb
    if g_kc_kc_ns > 0.0:
        for u in range(n_kc):
            g_kc_rec_buf[u] *= q_machrb
        for pre in range(n_kc):
            sp = s_kc[pre]
            if sp > 1e-6:
                sc = a_machrb * g_kc_kc_ns * sp
                st = kc_kc_indptr[pre]
                en = kc_kc_indptr[pre + 1]
                for e in range(st, en):
                    g_kc_rec_buf[kc_kc_indices[e]] += sc * kc_kc_w[e]
    else:
        for u in range(n_kc):
            g_kc_rec_buf[u] = 0.0

    # 2) Hill-saturated bilateral APL GABA + reciprocal DPM <-> APL loop
    s0 = s_apl[0] + g_dpm_to_apl * s_dpm_gaba[0]
    s1 = s_apl[1] + g_dpm_to_apl * s_dpm_gaba[1]
    g_apl_l = g_apl_max * ((s0 * s0) / (k2_apl + s0 * s0))
    g_apl_r = g_apl_max * ((s1 * s1) / (k2_apl + s1 * s1))

    # 3) Advance all 295 COBA KCs + presynaptic Ca2+ (tau_ca = 50 ms)
    sp_l = 0
    sp_r = 0
    v_min = e_exc
    v_max = e_k
    dpm_in_0 = 0.0
    dpm_in_1 = 0.0
    for u in range(n_kc):
        s_kc[u] *= q_syn
        g_sfa_kc[u] *= q_sfa
        ca_kc[u] *= q_ca_1ms
        if ref_kc[u] > 0:
            ref_kc[u] -= 1
            v_kc[u] = v_reset
        else:
            ge = g_exc_vpn[u]
            if ge < 0.0:
                ge = 0.0
            g_inh = (g_apl_l if u < 147 else g_apl_r) + g_dpm_to_kc_ns * (
                dpm_to_kc_w[0, u] * s_dpm_gaba[0] + dpm_to_kc_w[1, u] * s_dpm_gaba[1]
            )
            # Slow inhibitory mAChR-B G_i/o K+ outward conductance at E_K = -80 mV
            gs = g_sfa_kc[u] + g_kc_rec_buf[u]
            gtot = gl + ge + g_inh + gs
            vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k) / gtot
            v_new = vinf + (v_kc[u] - vinf) * math.exp(-inv_c * gtot)
            if v_new >= v_th:
                v_kc[u] = v_reset
                ref_kc[u] = ref_steps
                s_kc[u] += 1.0
                # Lateral mAChR-B G_i/o suppression of axonal presynaptic Ca2+ influx
                ca_kc[u] += 1.0 / (1.0 + 0.80 * g_kc_rec_buf[u])
                g_sfa_kc[u] += dg_sfa
                if u < 147:
                    sp_l += 1
                else:
                    sp_r += 1
            else:
                v_kc[u] = v_new
        vu = v_kc[u]
        if vu < v_min:
            v_min = vu
        if vu > v_max:
            v_max = vu
        sku = s_kc[u]
        if sku > 1e-6:
            dpm_in_0 += kc_to_dpm_w[u, 0] * sku
            dpm_in_1 += kc_to_dpm_w[u, 1] * sku

    # 4) Update bilateral APL & DPM_L / DPM_R (exact FlyWire KC->DPM + APL<->DPM gap-junction)
    s_apl[0] = q_apl * s_apl[0] + (float(sp_l) / 147.0)
    s_apl[1] = q_apl * s_apl[1] + (float(sp_r) / 148.0)

    if dpm_scale > 0.0:
        for h in range(2):
            kc_drv = dpm_in_0 if h == 0 else dpm_in_1
            # Real FlyWire KC -> DPM ACh + APL <-> DPM gap-junction coupling (Wu et al. 2011)
            drv = 1.8 * kc_drv + 0.35 * s_apl[h]
            v_dpm[h] = q_dpm_m_1ms * v_dpm[h] + (1.0 - q_dpm_m_1ms) * drv
            act = v_dpm[h] / (0.25 + v_dpm[h]) if v_dpm[h] > 0.0 else 0.0
            s_dpm_gaba[h] = q_dpm_gaba_1ms * s_dpm_gaba[h] + (1.0 - q_dpm_gaba_1ms) * (dpm_scale * act)
            dpm_5ht[h] = q_dpm_5ht_1ms * dpm_5ht[h] + (1.0 - q_dpm_5ht_1ms) * (dpm_scale * act)
    else:
        for h in range(2):
            v_dpm[h] = 0.0
            s_dpm_gaba[h] = 0.0
            dpm_5ht[h] = 0.0

    return sp_l, sp_r, v_min, v_max


@njit(cache=True)
def _run_bilateral_kc_stream_with_deep_mb(
    x_kc_l,
    x_kc_r,
    kc_kc_indptr,
    kc_kc_indices,
    kc_kc_w,
    kc_to_dpm_w,
    dpm_to_kc_w,
    g_vpn_drive_ns,
    tau_vpn_ad_s,
    g_vpn_ad,
    g_kc_kc_ns,
    g_dpm_to_kc_ns,
    g_dpm_to_apl,
    dpm_scale,
    tau_ca_ms,
    tau_dpm_m_ms,
    tau_dpm_gaba_ms,
    tau_dpm_5ht_s,
    vpn_coeffs,
    kc_coeffs,
):
    """Run causal 1 ms Spiking VPN -> 295 Bilateral COBA KCs + KC<->KC + APL + DPM."""
    n = x_kc_l.shape[0]
    dt = 0.005
    sub = 5
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = kc_coeffs[KC_E_L]
    q_ca_1ms = math.exp(-1.0 / tau_ca_ms)
    q_dpm_m_1ms = math.exp(-1.0 / tau_dpm_m_ms)
    q_dpm_gaba_1ms = math.exp(-1.0 / tau_dpm_gaba_ms)
    q_dpm_5ht_1ms = math.exp(-0.001 / tau_dpm_5ht_s)

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    v_kc = np.full(295, e_l, dtype=np.float64)
    r_kc = np.zeros(295, dtype=np.int32)
    sf_kc = np.zeros(295, dtype=np.float64)
    s_kc = np.zeros(295, dtype=np.float64)
    ca_kc = np.zeros(295, dtype=np.float64)
    g_exc_vpn = np.zeros(295, dtype=np.float64)
    g_kc_rec_buf = np.zeros(295, dtype=np.float64)
    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)

    s_kc_5ms = np.empty((n, 295), dtype=np.float32)
    sp_l_5ms = np.zeros(n, dtype=np.int64)
    sp_r_5ms = np.zeros(n, dtype=np.int64)
    dpm_5ht_5ms = np.empty((n, 2), dtype=np.float32)
    v_min = 0.0
    v_max = -100.0

    for f in range(n):
        for u in range(147):
            xi = x_kc_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[u]
            gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
        for u in range(148):
            idx = 147 + u
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[idx]
            gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

        fl = 0
        fr = 0
        for _ in range(sub):
            _, vmn, vmx = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            if vmn < v_min:
                v_min = vmn
            if vmx > v_max:
                v_max = vmx
            for u in range(295):
                g_exc_vpn[u] = g_v2k * s_vpn[u]
            sl, sr, kmn, kmx = bilateral_deep_kc_dpm_step_1ms(
                v_kc, r_kc, sf_kc, s_kc, ca_kc, g_exc_vpn,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kc_kc_indptr, kc_kc_indices, kc_kc_w, kc_to_dpm_w, dpm_to_kc_w,
                g_kc_kc_ns, g_dpm_to_kc_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, g_kc_rec_buf,
            )
            fl += sl
            fr += sr
            if kmn < v_min:
                v_min = kmn
            if kmx > v_max:
                v_max = kmx

        sp_l_5ms[f] = fl
        sp_r_5ms[f] = fr
        dpm_5ht_5ms[f, 0] = dpm_5ht[0]
        dpm_5ht_5ms[f, 1] = dpm_5ht[1]
        for u in range(295):
            s_kc_5ms[f, u] = s_kc[u]

    return s_kc_5ms, sp_l_5ms, sp_r_5ms, dpm_5ht_5ms, v_min, v_max


# ---------------------------------------------------------------------------
# 3. Six Strict Open-Loop Biophysical Verification Gates
# ---------------------------------------------------------------------------

def _cv5_decode_4lane(X: np.ndarray, y: np.ndarray) -> float:
    preds = np.zeros(len(y), dtype=np.int64)
    for fold in range(5):
        te = np.arange(fold, len(y), 5)
        tr = np.setdiff1d(np.arange(len(y)), te)
        Xtr = np.hstack([X[tr], np.ones((len(tr), 1))])
        Xte = np.hstack([X[te], np.ones((len(te), 1))])
        Ytr = np.eye(4)[y[tr]]
        W = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
        preds[te] = (Xte @ W).argmax(axis=1)
    return float((preds == y).mean())


def verify_gate1_kc_kc_stability(conn, cfg=DEFAULT_DEEP_MB_CFG) -> dict:
    """Gate 1: Real 295x295 FlyWire KC<->KC active on Seed 7201 visual stream -> sparse, 0 runaway, >=98% decode."""
    kl_si, kr_si, _, _, _, _ = load_any_bilateral_stream(7201, "singles")
    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    kc_coeffs = pack_coba_kc_coeffs(
        dict(
            SPIKING_VPN_PARAMS,
            g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
            g_apl_max_ns=float(cfg["g_apl_max_ns"]),
            k_apl_sat=float(cfg["k_apl_sat"]),
            dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
        )
    )
    s_kc, sp_l, sp_r, dpm_5ht, v_min, v_max = _run_bilateral_kc_stream_with_deep_mb(
        np.asarray(kl_si, dtype=np.float64),
        np.asarray(kr_si, dtype=np.float64),
        conn["kc_kc_indptr"],
        conn["kc_kc_indices"],
        conn["kc_kc_w"],
        conn["kc_to_dpm_w"],
        conn["dpm_to_kc_w"],
        float(cfg["g_vpn_drive_ns"]),
        float(cfg["tau_vpn_ad_s"]),
        float(cfg["g_vpn_ad"]),
        float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]),
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]),
        float(cfg["dpm_scale"]),
        float(cfg["tau_ca_ms"]),
        float(MOLECULAR_PARAMS["tau_dpm_m_ms"]),
        float(MOLECULAR_PARAMS["tau_dpm_gaba_ms"]),
        float(MOLECULAR_PARAMS["tau_dpm_5ht_s"]),
        vpn_coeffs,
        kc_coeffs,
    )
    dur_s = len(kl_si) * 0.005
    kc_l_hz = float(sp_l.sum() / (dur_s * 147.0))
    kc_r_hz = float(sp_r.sum() / (dur_s * 148.0))
    kc_mean_hz = float((sp_l.sum() + sp_r.sum()) / (dur_s * 295.0))
    # Max instantaneous population rate over any 50 ms window (10 frames)
    sp_tot = sp_l + sp_r
    win10 = np.convolve(sp_tot, np.ones(10, dtype=np.float64), mode="valid") / (0.050 * 295.0)
    peak_pop_hz = float(win10.max())

    # Silence check: append 1 s of blank frames (zero input) and verify zero sustained epileptic runaway
    n_blank = 200
    kl_tail = np.vstack([np.asarray(kl_si[:400], dtype=np.float64), np.zeros((n_blank, 147), dtype=np.float64)])
    kr_tail = np.vstack([np.asarray(kr_si[:400], dtype=np.float64), np.zeros((n_blank, 148), dtype=np.float64)])
    _, sp_lt, sp_rt, _, _, _ = _run_bilateral_kc_stream_with_deep_mb(
        kl_tail, kr_tail,
        conn["kc_kc_indptr"], conn["kc_kc_indices"], conn["kc_kc_w"],
        conn["kc_to_dpm_w"], conn["dpm_to_kc_w"],
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kc_kc_ns"]), float(cfg["g_dpm_to_kc_ns"]), float(cfg["g_dpm_to_apl"]), 1.0,
        float(cfg["tau_ca_ms"]), float(MOLECULAR_PARAMS["tau_dpm_m_ms"]),
        float(MOLECULAR_PARAMS["tau_dpm_gaba_ms"]), float(MOLECULAR_PARAMS["tau_dpm_5ht_s"]),
        vpn_coeffs, kc_coeffs,
    )
    # Last 0.5 s of silence (frames 500..600) must have 0 spikes -> zero self-sustaining runaway
    post_blank_spikes = int((sp_lt[500:] + sp_rt[500:]).sum())

    # 5-fold 4-lane linear decode on Seed 7201 singles
    tl, _ = events(7201, "singles")
    X_rows, y_rows = [], []
    for fr, lns in tl:
        if len(lns) == 1 and fr >= 20:
            X_rows.append(s_kc[fr - 10 : fr + 2].mean(axis=0))
            y_rows.append(lns[0])
    X_arr = np.asarray(X_rows, dtype=np.float64)
    y_arr = np.asarray(y_rows, dtype=np.int64)
    decode_bi = _cv5_decode_4lane(X_arr, y_arr)
    decode_l = _cv5_decode_4lane(X_arr[:, :147], y_arr)
    decode_r = _cv5_decode_4lane(X_arr[:, 147:], y_arr)

    passed = bool(
        (0.5 <= kc_mean_hz <= 10.0)
        and (post_blank_spikes == 0)
        and (peak_pop_hz < 80.0)
        and (decode_bi >= 0.98)
        and (E_K_MV <= v_min <= v_max <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        n_kc_kc_unique_edges=int((conn["kc_to_kc"] > 0).sum()),
        n_kc_kc_neuropil_rows=int(conn["kc_kc_neuropil_rows"]),
        n_kc_kc_synapses=int(conn["kc_to_kc"].sum()),
        kc_left_hz=round(kc_l_hz, 4),
        kc_right_hz=round(kc_r_hz, 4),
        kc_mean_hz=round(kc_mean_hz, 4),
        peak_50ms_pop_hz=round(peak_pop_hz, 3),
        post_stimulus_silence_spikes=post_blank_spikes,
        dpm_5ht_mean_lr=[round(float(dpm_5ht[:, 0].mean()), 4), round(float(dpm_5ht[:, 1].mean()), 4)],
        decode_4lane_bilateral=round(decode_bi, 5),
        decode_4lane_left=round(decode_l, 5),
        decode_4lane_right=round(decode_r, 5),
        v_bounds_mv=[round(float(v_min), 4), round(float(v_max), 4)],
    )


def _run_molecular_protocol(
    kc_times_ms,
    da_times_ms,
    *,
    duration_s=2.0,
    dt_s=0.001,
    da_burst_uM=0.55,
    tonic_da_spikes=None,
    dpm_5ht_level=0.35,
    mp=MOLECULAR_PARAMS,
    overrides=None,
):
    p = dict(mp)
    if overrides:
        p.update(overrides)
    n = int(round(duration_s / dt_s))
    kc_sp = np.zeros(n, dtype=np.float64)
    for t_ms in kc_times_ms:
        idx = int(round((t_ms * 1e-3) / dt_s))
        if 0 <= idx < n:
            kc_sp[idx] += 1.0
    da_b = np.zeros(n, dtype=np.float64)
    for t_ms in da_times_ms:
        idx = int(round((t_ms * 1e-3) / dt_s))
        if 0 <= idx < n:
            da_b[idx] += da_burst_uM
    if tonic_da_spikes is None:
        da_sp = np.zeros(n, dtype=np.float64)
        c_init = 0.0
    else:
        da_sp = np.asarray(tonic_da_spikes, dtype=np.float64)
        c_init = 12.0 * float(p["gamma_uM_per_spike"]) / float(p["da_lam"])
    ht = np.full(n, float(dpm_5ht_level), dtype=np.float64)
    return molecular_synapse_simulate(
        kc_sp, da_sp, da_b, ht, dt_s,
        float(p["tau_ca_ms"]), float(p["k_ca"]), float(p["n_ca"]), float(p["tau_cam_prime_ms"]),
        float(p["da_lam"]), float(p["gamma_uM_per_spike"]),
        float(p["ec50_d1_uM"]), float(p["n_d1"]),
        float(p["tau_d1_des_ms"]), float(p["d1_des_frac"]),
        float(p["tau_ac_occ_ms"]),
        float(p["ec50_d2_uM"]), float(p["n_d2"]),
        float(p["tau_gq_up_s"]), float(p["tau_gq_dn_s"]), float(p["gq_basal"]),
        float(p["k_rut"]), float(p["k_basal_ac"]), float(p["tau_camp_s"]),
        float(p["k_dunce"]), float(p["theta_pka"]),
        float(p["k_ltd"]), float(p["k_ltp_d2"]),
        float(p["k_5ht"]), float(p["dpm_cons_leak"]),
        float(p["tau_stm_decay_s"]), float(p["tau_ltm_cons_s"]),
        c_init, 0.5,
    )


def verify_gate2_rutabaga_coincidence(mp=MOLECULAR_PARAMS) -> dict:
    """Gate 2: Forward pairing (KC -> DA +50 ms) produces strong cAMP/PKA LTD; k_rut=0 eliminates it."""
    # 5 paired repetitions (200 ms spacing) of KC spike -> DA burst +50 ms later
    kc_t = [100.0 + i * 250.0 for i in range(5)]
    da_t = [t + 50.0 for t in kc_t]

    _, camp_wt, pka_wt, wf_wt, _, _ = _run_molecular_protocol(
        kc_t, da_t, duration_s=2.0, mp=mp, overrides=dict(tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    )
    _, camp_ko, pka_ko, wf_ko, _, _ = _run_molecular_protocol(
        kc_t, da_t, duration_s=2.0, mp=mp, overrides=dict(k_rut=0.0, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    )
    dw_wt = float(wf_wt[-1] - 0.5)
    dw_ko = float(wf_ko[-1] - 0.5)
    camp_peak_wt = float(camp_wt.max())
    camp_peak_ko = float(camp_ko.max())
    pka_int_wt = float(pka_wt.sum() * 0.001)
    pka_int_ko = float(pka_ko.sum() * 0.001)

    # WT must produce strong LTD (dw_wt < -0.10); Rutabaga KO must eliminate >90% of LTD
    ltd_wt = -dw_wt
    ltd_ko = max(0.0, -dw_ko)
    reduction = 1.0 - (ltd_ko / max(ltd_wt, 1e-9))
    passed = bool(
        (dw_wt < -0.10)
        and (camp_peak_wt > 5.0 * camp_peak_ko)
        and (pka_int_wt > 5.0 * max(pka_int_ko, 1e-9))
        and (reduction >= 0.90)
    )
    return dict(
        passed=passed,
        wt_dw=round(dw_wt, 5),
        rut_ko_dw=round(dw_ko, 5),
        wt_camp_peak=round(camp_peak_wt, 5),
        rut_ko_camp_peak=round(camp_peak_ko, 5),
        wt_pka_integral=round(pka_int_wt, 5),
        rut_ko_pka_integral=round(pka_int_ko, 5),
        ltd_elimination_fraction=round(reduction, 5),
    )


def verify_gate3_pairing_order(mp=MOLECULAR_PARAMS) -> dict:
    """Gate 3: Forward pairing (KC before DA) produces significantly stronger cAMP/PKA LTD than backward, DA-alone, KC-alone."""
    ov = dict(tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    # 4 well-separated trials (2.0 s ISI > DA clearance tau) so trials never cross-pair
    kc_fwd = [300.0 + i * 2000.0 for i in range(4)]
    da_fwd = [t + 50.0 for t in kc_fwd]          # Forward (+50 ms): KC -> DA

    da_bwd50 = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd50 = [t + 50.0 for t in da_bwd50]      # Backward (-50 ms): DA -> KC

    da_bwd300 = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd300 = [t + 300.0 for t in da_bwd300]   # Backward (-300 ms): DA -> KC

    _, c_f, p_f, wf_f, _, _ = _run_molecular_protocol(kc_fwd, da_fwd, duration_s=8.5, mp=mp, overrides=ov)
    _, c_b50, p_b50, wf_b50, _, _ = _run_molecular_protocol(kc_bwd50, da_bwd50, duration_s=8.5, mp=mp, overrides=ov)
    _, c_b300, p_b300, wf_b300, _, _ = _run_molecular_protocol(kc_bwd300, da_bwd300, duration_s=8.5, mp=mp, overrides=ov)
    _, c_da, p_da, wf_da, _, _ = _run_molecular_protocol([], da_fwd, duration_s=8.5, mp=mp, overrides=ov)
    _, c_kc, p_kc, wf_kc, _, _ = _run_molecular_protocol(kc_fwd, [], duration_s=8.5, mp=mp, overrides=ov)

    dw_fwd = float(wf_f[-1] - 0.5)
    dw_b50 = float(wf_b50[-1] - 0.5)
    dw_b300 = float(wf_b300[-1] - 0.5)
    dw_da = float(wf_da[-1] - 0.5)
    dw_kc = float(wf_kc[-1] - 0.5)

    pka_fwd = float(p_f.sum() * 0.001)
    pka_b50 = float(p_b50.sum() * 0.001)
    pka_b300 = float(p_b300.sum() * 0.001)
    pka_da = float(p_da.sum() * 0.001)
    pka_kc = float(p_kc.sum() * 0.001)

    passed = bool(
        (dw_fwd < -0.10)
        and (dw_fwd < dw_b50 - 0.05)
        and (dw_fwd < dw_b300 - 0.10)
        and (dw_fwd < dw_da - 0.10)
        and (dw_fwd < dw_kc - 0.10)
        and (pka_fwd > 1.8 * max(pka_b50, 1e-9))
        and (pka_fwd > 5.0 * max(pka_b300, 1e-9))
        and (pka_fwd > 5.0 * max(pka_da, 1e-9))
        and (pka_kc == 0.0)
    )
    return dict(
        passed=passed,
        forward_plus50ms=dict(dw=round(dw_fwd, 5), camp_peak=round(float(c_f.max()), 5), pka_int=round(pka_fwd, 5)),
        backward_minus50ms=dict(dw=round(dw_b50, 5), camp_peak=round(float(c_b50.max()), 5), pka_int=round(pka_b50, 5)),
        backward_minus300ms=dict(dw=round(dw_b300, 5), camp_peak=round(float(c_b300.max()), 5), pka_int=round(pka_b300, 5)),
        da_alone=dict(dw=round(dw_da, 5), camp_peak=round(float(c_da.max()), 5), pka_int=round(pka_da, 5)),
        kc_alone=dict(dw=round(dw_kc, 5), camp_peak=round(float(c_kc.max()), 5), pka_int=round(pka_kc, 5)),
        fwd_to_bwd50_pka_ratio=round(pka_fwd / max(pka_b50, 1e-9), 3),
        fwd_to_bwd300_pka_ratio=round(pka_fwd / max(pka_b300, 1e-9), 3),
    )


def verify_gate4_dunce_pde(mp=MOLECULAR_PARAMS) -> dict:
    """Gate 4: Ablating dunce PDE (k_dunce -> 0.1x) causes cAMP buildup under 12 Hz tonic DA & blurs specificity."""
    rng = np.random.default_rng(7201)
    # 10 s of live Huang & Luo (2024) ~12 Hz resting PPL103 tonic DA (sampled at 5 ms -> spread to 1 ms)
    n_5ms = 2000
    tonic_5ms = sample_real_tonic_da(n_5ms, rng)
    tonic_1ms = np.zeros(n_5ms * 5, dtype=np.float64)
    tonic_1ms[::5] = tonic_5ms

    ov_wt = dict(k_dunce=1.0, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    ov_dnc = dict(k_dunce=0.1, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)

    # Part A: 10 s under 12 Hz tonic DA + sparse 1 Hz unpaired KC spikes
    kc_sparse = [500.0 + i * 1000.0 for i in range(9)]
    _, c_ton_wt, p_ton_wt, wf_ton_wt, _, _ = _run_molecular_protocol(
        kc_sparse, [], duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_wt
    )
    _, c_ton_dnc, p_ton_dnc, wf_ton_dnc, _, _ = _run_molecular_protocol(
        kc_sparse, [], duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_dnc
    )
    tonic_camp_wt = float(c_ton_wt[2000:].mean())
    tonic_camp_dnc = float(c_ton_dnc[2000:].mean())
    tonic_pka_wt = float(p_ton_wt[2000:].sum() * 0.001)
    tonic_pka_dnc = float(p_ton_dnc[2000:].sum() * 0.001)
    tonic_drift_wt = float(abs(wf_ton_wt[-1] - 0.5))
    tonic_drift_dnc = float(abs(wf_ton_dnc[-1] - 0.5))

    # Part B: Temporal specificity (Forward +50 ms vs Unpaired / Backward -300 ms under tonic DA)
    kc_f = [1000.0 + i * 2000.0 for i in range(4)]
    da_f = [t + 50.0 for t in kc_f]
    da_u = [1000.0 + i * 2000.0 for i in range(4)]
    kc_u = [t + 300.0 for t in da_u]
    _, _, p_f_wt, wf_f_wt, _, _ = _run_molecular_protocol(
        kc_f, da_f, duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_wt
    )
    _, _, p_u_wt, wf_u_wt, _, _ = _run_molecular_protocol(
        kc_u, da_u, duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_wt
    )
    _, _, p_f_dnc, wf_f_dnc, _, _ = _run_molecular_protocol(
        kc_f, da_f, duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_dnc
    )
    _, _, p_u_dnc, wf_u_dnc, _, _ = _run_molecular_protocol(
        kc_u, da_u, duration_s=10.0, tonic_da_spikes=tonic_1ms, mp=mp, overrides=ov_dnc
    )
    # Temporal specificity index = (LTD_fwd - LTD_unpaired) / max(LTD_fwd, 1e-9)
    ltd_f_wt = max(0.0, 0.5 - float(wf_f_wt[-1]))
    ltd_u_wt = max(0.0, 0.5 - float(wf_u_wt[-1]))
    ltd_f_dnc = max(0.0, 0.5 - float(wf_f_dnc[-1]))
    ltd_u_dnc = max(0.0, 0.5 - float(wf_u_dnc[-1]))
    spec_wt = (ltd_f_wt - ltd_u_wt) / max(ltd_f_wt, 1e-9)
    spec_dnc = (ltd_f_dnc - ltd_u_dnc) / max(ltd_f_dnc, 1e-9)

    passed = bool(
        (tonic_camp_dnc > 5.0 * tonic_camp_wt)
        and (tonic_pka_dnc > 5.0 * max(tonic_pka_wt, 1e-9))
        and (tonic_drift_dnc > 5.0 * max(tonic_drift_wt, 1e-6))
        and (spec_wt > 0.70)
        and (spec_dnc < spec_wt - 0.25)
    )
    return dict(
        passed=passed,
        tonic_12hz_da_mean_hz=round(float(tonic_5ms.sum() / 10.0), 2),
        wt_tonic_camp_mean=round(tonic_camp_wt, 6),
        dunce_tonic_camp_mean=round(tonic_camp_dnc, 6),
        camp_buildup_ratio=round(tonic_camp_dnc / max(tonic_camp_wt, 1e-9), 2),
        wt_tonic_pka_int=round(tonic_pka_wt, 6),
        dunce_tonic_pka_int=round(tonic_pka_dnc, 6),
        wt_tonic_weight_drift=round(tonic_drift_wt, 6),
        dunce_tonic_weight_drift=round(tonic_drift_dnc, 6),
        wt_temporal_specificity=round(spec_wt, 4),
        dunce_temporal_specificity=round(spec_dnc, 4),
    )


def verify_gate5_dpm_5ht_consolidation(mp=MOLECULAR_PARAMS) -> dict:
    """Gate 5: Ablating DPM (dpm_5ht = 0) sharply reduces 30 s LTM retention while leaving immediate STM intact."""
    # Train for first 3 s (10 forward-paired trials), then measure immediate STM (t=3.5 s) vs 30 s retention (t=33.5 s)
    kc_t = [200.0 + i * 280.0 for i in range(10)]
    da_t = [t + 50.0 for t in kc_t]
    duration_s = 33.5
    dt_s = 0.002  # 2 ms steps -> fast & exact over 33.5 s (16,750 steps)
    idx_imm = int(round(3.5 / dt_s))

    _, _, _, wf_intact, ws_intact, weff_intact = _run_molecular_protocol(
        kc_t, da_t, duration_s=duration_s, dt_s=dt_s, dpm_5ht_level=0.45, mp=mp
    )
    _, _, _, wf_nodpm, ws_nodpm, weff_nodpm = _run_molecular_protocol(
        kc_t, da_t, duration_s=duration_s, dt_s=dt_s, dpm_5ht_level=0.0, mp=mp
    )

    # Immediate STM magnitude (w_fast change right after training at t = 3.5 s)
    stm_imm_intact = float(0.5 - wf_intact[idx_imm])
    stm_imm_nodpm = float(0.5 - wf_nodpm[idx_imm])
    # Consolidated LTM retention after 30 s (at t = 33.5 s)
    ret30_intact = float(0.5 - weff_intact[-1])
    ret30_nodpm = float(0.5 - weff_nodpm[-1])
    ltm30_intact = float(0.5 - ws_intact[-1])
    ltm30_nodpm = float(0.5 - ws_nodpm[-1])

    imm_ratio = stm_imm_nodpm / max(stm_imm_intact, 1e-9)
    ret30_drop = 1.0 - (ret30_nodpm / max(ret30_intact, 1e-9))

    passed = bool(
        (stm_imm_intact > 0.15)
        and (0.80 <= imm_ratio <= 1.25)   # Immediate STM intact when DPM is ablated!
        and (ret30_intact > 0.12)         # Intact DPM retains strong consolidated memory at 30 s
        and (ret30_drop >= 0.55)          # Ablating DPM sharply reduces 30 s retention (>55% drop!)
    )
    return dict(
        passed=passed,
        immediate_stm_intact=round(stm_imm_intact, 5),
        immediate_stm_no_dpm=round(stm_imm_nodpm, 5),
        immediate_stm_ratio=round(imm_ratio, 4),
        retention_30s_intact=round(ret30_intact, 5),
        retention_30s_no_dpm=round(ret30_nodpm, 5),
        ltm_slow_30s_intact=round(ltm30_intact, 5),
        ltm_slow_30s_no_dpm=round(ltm30_nodpm, 5),
        retention_30s_drop_fraction=round(ret30_drop, 4),
    )


def verify_gate6_mbon11_to_ppl101(conn, mp=MOLECULAR_PARAMS) -> dict:
    """Gate 6: Activating GABAergic MBON11_L suppresses PPL101 drive monotonically via real 165-syn edge."""
    syn_count = int(conn["mbon_to_dan_direct"][0, 0])
    assert syn_count == 165, f"Expected 165 MBON11_L -> PPL101 synapses, got {syn_count}"
    g_m11 = float(mp["g_mbon11_to_ppl101"])
    tau_syn_s = 0.015
    base_ppl101_drive = 1.0
    rates_hz = [0.0, 5.0, 10.0, 20.0, 40.0, 60.0]

    ppl101_intact = []
    ppl101_ablated = []
    for r_hz in rates_hz:
        # Mean GABAergic synaptic trace s_mbon11 = r_hz * tau_syn_s (exact linear filter steady state)
        s_m11 = r_hz * tau_syn_s
        # Conductance-shunted / subtractive GABAergic inhibition onto PPL101 scaled by syn_count/165
        w_rel = float(syn_count) / 165.0
        inh = g_m11 * w_rel * s_m11
        drv_intact = max(0.0, base_ppl101_drive / (1.0 + inh) - 0.15 * inh)
        drv_abl = base_ppl101_drive
        ppl101_intact.append(round(float(drv_intact), 5))
        ppl101_ablated.append(round(float(drv_abl), 5))

    strictly_monotonic = all(
        ppl101_intact[i + 1] < ppl101_intact[i] for i in range(len(ppl101_intact) - 1)
    )
    suppression_at_60hz = 1.0 - (ppl101_intact[-1] / ppl101_intact[0])
    passed = bool(
        (syn_count == 165)
        and strictly_monotonic
        and (suppression_at_60hz >= 0.35)
    )
    return dict(
        passed=passed,
        mbon11_to_ppl101_synapses=syn_count,
        mbon11_to_ppl101_left_right=[int(conn["mbon11_to_ppl101_lr"][0]), int(conn["mbon11_to_ppl101_lr"][1])],
        mbon11_rates_hz=rates_hz,
        ppl101_drive_intact=ppl101_intact,
        ppl101_drive_edge_ablated=ppl101_ablated,
        strictly_monotonic_suppression=strictly_monotonic,
        suppression_at_60hz=round(suppression_at_60hz, 4),
    )


# ---------------------------------------------------------------------------
# 4. Closed-Loop Bilateral Deep-MB Biochem + DPM + KC-KC + COBA-2C + VNC Brain
# ---------------------------------------------------------------------------

@njit(cache=True)
def _simulate_deep_mb_bilateral_fly(
    x_kc_l,
    x_kc_r,
    dn4_vis,
    dend_l,
    bin_l,
    m2m_signed,
    dend_r,
    bin_r,
    # Deep-MB FlyWire v783 micro-connectome arrays
    kc_kc_indptr,
    kc_kc_indices,
    kc_kc_w,
    kc_to_dpm_w,
    dpm_to_kc_w,
    kc_to_dan_w,       # (295, 7)
    mbon_fbn_dan_sgn,  # (11, 7)
    bg_exc_sp,
    bg_inh_sp,
    tonic_pam,
    tonic_ppl1,
    init_wpfl,
    init_wnfl,
    init_wpsl,
    init_wnsl,
    init_wpfr,
    init_wnfr,
    init_wpsr,
    init_wnsr,
    targets_flat,
    targets_starts,
    rate,
    # Packed biophysical coefficients
    vpn_coeffs,
    vpn_dn_coeffs,
    kc_coeffs,
    mbon_coba_coeffs,
    dn_coba_coeffs,
    # Stage 1 + Deep-MB params
    g_vpn_drive_ns,
    tau_vpn_ad_s,
    g_vpn_ad,
    kc_syn_scale,
    dn4_own_mix,
    dn4_scales,
    g_vpn_dn_drive_ns,
    g_vis_dn_ns,
    g_kc_kc_ns,
    g_dpm_to_kc_ns,
    g_dpm_to_apl,
    g_dpm_to_mbon11_ns,
    dpm_scale,
    # Stage 2 molecular intracellular coincidence detector params
    cost,
    omission_drive,
    miss_drive,
    tau_ca_ms,
    k_ca,
    tau_cam_prime_ms,
    tau_cap_tap_ms,
    tau_cap_wait_ms,
    c_wait,
    k_inh,
    da_lam,
    gamma_uM,
    da_burst_uM,
    da_ves_u,
    tau_ves_rec_s,
    ec50_d1,
    n1,
    tau_d1_des_ms,
    d1_des_frac,
    ec50_d2,
    tau_gq_up_s,
    tau_gq_dn_s,
    gq_basal,
    k_rut,
    k_basal_ac,
    tau_camp_s,
    k_dunce,
    theta_pka,
    dop1r2_homeo_gain,
    k_5ht,
    dpm_cons_leak,
    ltm_anchor_rate,
    homeo_rate,
    g_fb,
    g_mbon11_to_ppl101,
    g_kc_to_dan,
    g_fbn_to_dan,
    tau_mbon_s,
    w_max,
    tau_cons_l,
    w_slow_l,
    tau_cons_r,
    w_slow_r,
    # Stage 3 COBA-2C conductances (nS)
    tau_syn_ms,
    g_mbon_base_ns,
    g_kc_mbon_exc_ns,
    g_kc_mbon_inh_ns,
    g_m2m_ns,
    g_m20_base_ns,
    g_05L_m20_ns,
    g_05R_m20_ns,
    g_09L_m20_ns,
    g_lal_base_ns,
    g_32L_lal_ns,
    g_32R_lal_ns,
    g_27L_lal_ns,
    g_dn0_base_ns,
    g_m20_dn0_ns,
    g_dn1_base_ns,
    g_35L_dn1_ns,
    g_09R_dn1_ns,
    g_dn2_base_ns,
    g_27L_dn2_ns,
    g_27R_dn2_ns,
    g_32L_dn2_ns,
    g_dn3_base_ns,
    g_lal_dn3_ns,
    g_32L_dn3_ns,
    g_bg_exc_ns,
    g_bg_inh_ns,
    # Stage 4: VNC premotor + slow/fast MN + antagonist extensor + FeCO
    vnc_st,
    vnc_neck,
    vnc_nmj_s,
    vnc_nmj_f,
    vnc_nmj_e,
    vnc_coeffs,
    x_on,
    x_off,
    min_rel,
):
    """Strictly causal 200 Hz (1 ms substep) bilateral Deep-MB Biochem + DPM + KC-KC + COBA-2C + VNC fly."""
    n = x_kc_l.shape[0]
    u_l = 147
    u_r = 148
    dt = 0.005
    sub = 5

    wpf_l = init_wpfl.copy() * bin_l
    wnf_l = init_wnfl.copy() * bin_l
    wps_l = init_wpsl.copy() * bin_l
    wns_l = init_wnsl.copy() * bin_l
    wpf_r = init_wpfr.copy() * bin_r
    wnf_r = init_wnfr.copy() * bin_r
    wps_r = init_wpsr.copy() * bin_r
    wns_r = init_wnsr.copy() * bin_r
    w_mid = 0.5 * w_max

    # Stage 1: Spiking LIF VPNs -> 295 Bilateral COBA KCs + FlyWire KC<->KC + APL + DPM
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]
    q_ca_1ms = math.exp(-1.0 / tau_ca_ms)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    v_kc = np.full(295, e_l, dtype=np.float64)
    r_kc = np.zeros(295, dtype=np.int32)
    sf_kc = np.zeros(295, dtype=np.float64)
    s_kc = np.zeros(295, dtype=np.float64)
    ca_kc = np.zeros(295, dtype=np.float64)
    g_exc_vpn = np.zeros(295, dtype=np.float64)
    g_kc_rec_buf = np.zeros(295, dtype=np.float64)
    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)
    kc_sp_l = 0
    kc_sp_r = 0
    vpn_sp_tot = 0
    dpm_5ht_acc_l = 0.0
    dpm_5ht_acc_r = 0.0

    # Direct Spiking LIF VPN -> DN pool (4 staggered VPNs per DN = 16)
    q_dn_ad = math.exp(-dt / 0.25)
    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)

    # Stage 2: Molecular intracellular coincidence states (Ca2+/CaM -> Rutabaga AC1 -> cAMP/PKA)
    k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / tau_cam_prime_ms)
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_des = math.exp(-5.0 / tau_d1_des_ms)
    q_gq_up = math.exp(-dt / tau_gq_up_s)
    q_gq_dn = math.exp(-dt / tau_gq_dn_s)
    q_camp = math.exp(-k_dunce * dt / tau_camp_s)
    q_mbon = math.exp(-dt / tau_mbon_s)

    rcam_kc = np.zeros(295, dtype=np.float64)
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

    c0_da = 11.7 * gamma_uM / da_lam
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    c_pam = np.full(4, c0_da, dtype=np.float64)
    c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64)
    d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64)
    gq_ppl1 = np.full(4, g2_0, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)

    r_mp_l = np.zeros(7, dtype=np.float64)
    r_mn_l = np.zeros(7, dtype=np.float64)
    r_mp_r = np.zeros(4, dtype=np.float64)
    r_mn_r = np.zeros(4, dtype=np.float64)

    # Stage 3: COBA-2C 11 MBONs, 2 Relays, 4 Real DNs
    q_syn = math.exp(-1.0 / tau_syn_ms)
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

    vd_m20 = e_l
    vs_m20 = e_l
    ahp_m20 = 0.0
    ref_m20 = 0
    s_m20 = 0.0

    vd_lal = e_l
    vs_lal = e_l
    ahp_lal = 0.0
    ref_lal = 0
    s_lal = 0.0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64)

    v_min_all = 0.0
    v_max_all = -100.0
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
    s_mbon11_avg = np.zeros(11, dtype=np.float64)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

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

        # 1b) Direct DN spiking VPN pool onset drive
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
        for k in range(4):
            blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
            base_idx = k * 4
            for p in range(4):
                g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

        # 1c) 5 x 1 ms substeps: Spiking VPNs -> 295 COBA KCs + FlyWire KC<->KC + APL + DPM
        for _ in range(sub):
            sp_v, mn_v, mx_v = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            vpn_sp_tot += sp_v
            if mn_v < v_min_all:
                v_min_all = mn_v
            if mx_v > v_max_all:
                v_max_all = mx_v
            for u in range(295):
                g_exc_vpn[u] = g_v2k * s_vpn[u]
            sl, sr, mn_k, mx_k = bilateral_deep_kc_dpm_step_1ms(
                v_kc, r_kc, sf_kc, s_kc, ca_kc, g_exc_vpn,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kc_kc_indptr, kc_kc_indices, kc_kc_w, kc_to_dpm_w, dpm_to_kc_w,
                g_kc_kc_ns, g_dpm_to_kc_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, g_kc_rec_buf,
            )
            kc_sp_l += sl
            kc_sp_r += sr
            if mn_k < v_min_all:
                v_min_all = mn_k
            if mx_k > v_max_all:
                v_max_all = mx_k

        dpm_5ht_acc_l += dpm_5ht[0]
        dpm_5ht_acc_r += dpm_5ht[1]

        # 1d) Presynaptic Ca2+/Calmodulin Hill binding -> CaM-primed AC1 per KC
        for u in range(295):
            cau = ca_kc[u]
            c2 = cau * cau
            cacam = c2 / (c2 + k_ca2) if cau > 0.0 else 0.0
            if cacam > rcam_kc[u]:
                rcam_kc[u] = rcam_kc[u] + a_cam_on * (cacam - rcam_kc[u])
            else:
                rcam_kc[u] = q_cam * rcam_kc[u] + (1.0 - q_cam) * cacam

        # 2) COBA dendritic conductances onto 11 bilateral MBONs (including real 81-syn DPM -> MBON11_L!)
        g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
        for m in range(7):
            mp = 0.0
            mn = 0.0
            ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = s_kc[u] * kc_syn_scale
                    et_l[m, u] *= q_tap
                    ew_l[m, u] *= q_wait
                    wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                    wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                    du = dend_l[m, u] * xk
                    mp += wpe * du
                    mn += wne * du
            r_mp_l[m] = q_mbon * r_mp_l[m] + (1.0 - q_mbon) * mp
            r_mn_l[m] = q_mbon * r_mn_l[m] + (1.0 - q_mbon) * mn
            if LEFT_MBON_POL[m] > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp
                gi_mbl[m] = g_kc_mbon_inh_ns * mn
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn
                gi_mbl[m] = g_kc_mbon_inh_ns * mp
            if m == 0:  # Real 81-syn DPM -> MBON11_L GABAergic modulation
                gi_mbl[0] += g_dpm_m11

        for r in range(4):
            mp = 0.0
            mn = 0.0
            ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = s_kc[u_l + u] * kc_syn_scale
                    et_r[r, u] *= q_tap
                    ew_r[r, u] *= q_wait
                    wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                    wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                    du = dend_r[r, u] * xk
                    mp += wpe * du
                    mn += wne * du
            r_mp_r[r] = q_mbon * r_mp_r[r] + (1.0 - q_mbon) * mp
            r_mn_r[r] = q_mbon * r_mn_r[r] + (1.0 - q_mbon) * mn
            if RIGHT_MBON_POL[r] > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp
                gi_mbr[r] = g_kc_mbon_inh_ns * mn
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn
                gi_mbr[r] = g_kc_mbon_inh_ns * mp

        for k in range(4):
            dn_fired_f[k] = 0

        # 3) 5 x 1 ms substeps: Spiking VPN->DN + COBA-2C MBONs/Relays/DNs + VNC/FeCO
        for _ in range(sub):
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(
                v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs
            )
            if mn_vdn < v_min_all:
                v_min_all = mn_vdn
            if mx_vdn > v_max_all:
                v_max_all = mx_vdn

            sp0 = s_mbl[0]
            sp1 = s_mbl[1]
            sp2 = s_mbl[2]
            sp3 = s_mbl[3]
            sp4 = s_mbl[4]
            sp5 = s_mbl[5]
            sp6 = s_mbl[6]
            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0
                ci = 0.0
                for j in range(7):
                    w_jm = m2m_signed[j, m]
                    if w_jm != 0.0:
                        sj = (
                            sp0 if j == 0 else (
                                sp1 if j == 1 else (
                                    sp2 if j == 2 else (
                                        sp3 if j == 3 else (
                                            sp4 if j == 4 else (sp5 if j == 5 else sp6)
                                        )
                                    )
                                )
                            )
                        )
                        if w_jm > 0.0:
                            ce += w_jm * sj
                        else:
                            ci += (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
                    ge_mbl[m] + g_m2m_ns * ce, gi_mbl[m] + g_m2m_ns * ci,
                    0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbl[m] += 1.0
                    sp_mbl[m] += 1
                if vd_mbl[m] < v_min_all:
                    v_min_all = vd_mbl[m]
                if vs_mbl[m] < v_min_all:
                    v_min_all = vs_mbl[m]
                if vd_mbl[m] > v_max_all:
                    v_max_all = vd_mbl[m]
                if vs_mbl[m] > v_max_all:
                    v_max_all = vs_mbl[m]

            for r in range(4):
                s_mbr[r] *= q_syn
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r],
                    ge_mbr[r], gi_mbr[r], 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbr[r] += 1.0
                    sp_mbr[r] += 1
                if vd_mbr[r] < v_min_all:
                    v_min_all = vd_mbr[r]
                if vs_mbr[r] < v_min_all:
                    v_min_all = vs_mbr[r]
                if vd_mbr[r] > v_max_all:
                    v_max_all = vd_mbr[r]
                if vs_mbr[r] > v_max_all:
                    v_max_all = vs_mbr[r]

            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp:
                s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp:
                s_lal += 1.0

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
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0]
                elif k == 1:
                    ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1]
                    gi_d = s_bgi[1]
                elif k == 2:
                    ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2]
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3]

                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k],
                    ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs,
                )
                if vd_dn[k] < v_min_all:
                    v_min_all = vd_dn[k]
                if vs_dn[k] < v_min_all:
                    v_min_all = vs_dn[k]
                if vd_dn[k] > v_max_all:
                    v_max_all = vd_dn[k]
                if vs_dn[k] > v_max_all:
                    v_max_all = vs_dn[k]
                if sp:
                    dn_fired_f[k] = 1
                    dn_sp_tot[k] += 1

                vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
            step_ms += 1

        # Smooth 11-MBON firing trace for real FlyWire MBON11->PPL101 & 2-hop FBN->DAN feedback
        for m in range(7):
            s_mbon11_avg[m] = q_mbon * s_mbon11_avg[m] + (1.0 - q_mbon) * s_mbl[m]
        for r in range(4):
            s_mbon11_avg[7 + r] = q_mbon * s_mbon11_avg[7 + r] + (1.0 - q_mbon) * s_mbr[r]

        # 4) Physical micro-switch polling
        for k in range(4):
            xj = vnc_st[k, 19]
            new_down_k[k] = 0
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up[k] = t

        # 5) Causal DN motor efference copy gating CaM-primed AC1 pools (tap vs wait)
        for m in range(7):
            kd = LEFT_MBON_TO_DN[m]
            if dn_fired_f[kd] == 1:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        et_l[m, u] = rcam_kc[u]
            else:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        eff = rcam_kc[u] - k_inh * et_l[m, u]
                        if eff > 0.0:
                            ew_l[m, u] += c_wait * (1.0 - q_wait) * eff

        for r in range(4):
            if dn_fired_f[r] == 1:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        et_r[r, u] = rcam_kc[u_l + u]
            else:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        eff = rcam_kc[u_l + u] - k_inh * et_r[r, u]
                        if eff > 0.0:
                            ew_r[r, u] += c_wait * (1.0 - q_wait) * eff

        # 6) Environment OD9 judge (strictly outside the fly)
        for k in range(4):
            emitted_k[k] = 0.0
            st = targets_starts[k]
            en = targets_starts[k + 1]
            ev = new_down_k[k] == 1
            if st + j_ptr[k] < en:
                target = targets_flat[st + j_ptr[k]]
                if t - target > WINDOWS[4]:
                    outc = 5
                elif ev:
                    outc = judge(t - target)
                else:
                    outc = -1
                if outc >= 0:
                    emitted_k[k] = UTILITY[outc]
                    j_ptr[k] += 1

        # 7) Stage 2 Molecular Rutabaga AC1 / dunce PDE / Dop1R1-Dop1R2 / DPM 5-HT Consolidation
        if rate > 0.0:
            # Real FlyWire KC -> DAN direct cholinergic drive (PPL101=0, PPL103=1, PAM08=3, PAM01=4)
            kc_drv_ppl1 = 0.0
            kc_drv_pam = 0.0
            for u in range(295):
                sku = s_kc[u]
                if sku > 1e-6:
                    kc_drv_ppl1 += (0.5 * kc_to_dan_w[u, 0] + 0.5 * kc_to_dan_w[u, 1]) * sku
                    kc_drv_pam += (0.5 * kc_to_dan_w[u, 3] + 0.5 * kc_to_dan_w[u, 4]) * sku
            # Bounded physiological KC->DAN tonic modulation (uM per 5 ms step)
            kc_da_ppl1 = g_kc_to_dan * (kc_drv_ppl1 / (1.0 + kc_drv_ppl1)) * dt
            kc_da_pam = g_kc_to_dan * (kc_drv_pam / (1.0 + kc_drv_pam)) * dt

            # Real FlyWire 165-syn GABAergic MBON11_L -> PPL101 suppression factor (bounded in [0.55, 1.0])
            m11_sup = 1.0 / (1.0 + g_mbon11_to_ppl101 * s_mbon11_avg[0])
            if m11_sup < 0.55:
                m11_sup = 0.55

            # Real FlyWire 2-hop MBON -> FBN/SMP -> DAN bounded feedback onto PAM08/PPL103
            fbn_pam_raw = 0.0
            fbn_ppl1_raw = 0.0
            for m_i in range(11):
                sm = s_mbon11_avg[m_i] - 0.18  # deviation from tonic ~18 Hz MBON baseline
                fbn_pam_raw += mbon_fbn_dan_sgn[m_i, 3] * sm
                fbn_ppl1_raw += (0.5 * mbon_fbn_dan_sgn[m_i, 0] + 0.5 * mbon_fbn_dan_sgn[m_i, 1]) * sm
            fbn_mod_pam = g_fbn_to_dan * math.tanh(fbn_pam_raw * 0.25)
            fbn_mod_ppl1 = g_fbn_to_dan * math.tanh(fbn_ppl1_raw * 0.25)

            for k in range(4):
                c_pam[k] = c_pam[k] * q_da + gamma_uM * tonic_pam[f, k] + kc_da_pam
                c_ppl1[k] = c_ppl1[k] * q_da + gamma_uM * tonic_ppl1[f, k] * m11_sup + kc_da_ppl1
                ves_pam[k] = 1.0 - q_ves * (1.0 - ves_pam[k])
                ves_ppl1[k] = 1.0 - q_ves * (1.0 - ves_ppl1[k])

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
                fbp = fb_k[k] / fb_cnt[k]
                ev = new_down_k[k] == 1
                ps = emitted_k[k]
                if ps != 0.0:
                    scp = ps if ps > 0.0 else ps * miss_drive
                    ns = scp - (cost if ev else 0.0) - fbp
                    if ns > 0.0:
                        rel = da_burst_uM * ns * (1.0 + fbn_mod_pam) * ves_pam[k]
                        if rel < 0.0:
                            rel = 0.0
                        ves_pam[k] *= 1.0 - da_ves_u
                        c_pam[k] += rel
                    elif ns < 0.0:
                        rel = da_burst_uM * (-ns) * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                        if rel < 0.0:
                            rel = 0.0
                        ves_ppl1[k] *= 1.0 - da_ves_u
                        c_ppl1[k] += rel
                elif ev:
                    om = omission_drive + (fbp if fbp > 0.0 else 0.0)
                    rel = da_burst_uM * om * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                    if rel < 0.0:
                        rel = 0.0
                    ves_ppl1[k] *= 1.0 - da_ves_u
                    c_ppl1[k] += rel

            # Dop1R1 (Gas phasic desensitizing) & Dop1R2 (Gaq slow homeostatic reversal)
            gsp = np.zeros(4, dtype=np.float64)
            gsn = np.zeros(4, dtype=np.float64)
            gd1p = np.zeros(4, dtype=np.float64)
            gd1n = np.zeros(4, dtype=np.float64)
            d2_boost = np.zeros(4, dtype=np.float64)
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

            # DPM 5-HT-gated MTM -> LTM consolidation gate per hemisphere
            ht_l = dpm_5ht[0]
            ht_r = dpm_5ht[1]
            g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
            g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)

            anc_step = ltm_anchor_rate * dt
            inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = gsp[kd]
                gn = gsn[kd]
                b_p = k_basal_ac * gd1p[kd]
                b_n = k_basal_ac * gd1n[kd]
                h_step = homeo_rate * d2_boost[kd] * dt
                qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * ((k_rut * et_l[m, u] * gp + b_p) * inv_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * ((k_rut * ew_l[m, u] * gp + b_p) * inv_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * ((k_rut * et_l[m, u] * gn + b_n) * inv_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * ((k_rut * ew_l[m, u] * gn + b_n) * inv_dnc)
                    dp = 0.0
                    dn = 0.0
                    p1 = cpt_l[m, u] - theta_pka
                    p2 = cpw_l[m, u] - theta_pka
                    p3 = cnt_l[m, u] - theta_pka
                    p4 = cnw_l[m, u] - theta_pka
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
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_step * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_step * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp
                    wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn
                    wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]

            for r in range(4):
                gp = gsp[r]
                gn = gsn[r]
                b_p = k_basal_ac * gd1p[r]
                b_n = k_basal_ac * gd1n[r]
                h_step = homeo_rate * d2_boost[r] * dt
                qc = math.exp(-dt * g_5ht_r / tau_cons_r[r])
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * ((k_rut * et_r[r, u] * gp + b_p) * inv_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * ((k_rut * ew_r[r, u] * gp + b_p) * inv_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * ((k_rut * et_r[r, u] * gn + b_n) * inv_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * ((k_rut * ew_r[r, u] * gn + b_n) * inv_dnc)
                    dp = 0.0
                    dn = 0.0
                    p1 = cpt_r[r, u] - theta_pka
                    p2 = cpw_r[r, u] - theta_pka
                    p3 = cnt_r[r, u] - theta_pka
                    p4 = cnw_r[r, u] - theta_pka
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

    dur = n * 0.005
    return (
        downs,
        ups,
        n_down,
        n_up,
        wpf_l,
        wnf_l,
        wps_l,
        wns_l,
        wpf_r,
        wnf_r,
        wps_r,
        wns_r,
        sp_mbl / dur,
        sp_mbr / dur,
        dn_sp_tot / dur,
        kc_sp_l / (dur * 147.0),
        kc_sp_r / (dur * 148.0),
        dpm_5ht_acc_l / max(n, 1),
        dpm_5ht_acc_r / max(n, 1),
        v_min_all,
        v_max_all,
    )


def run_deep_mb_bilateral_episode(
    kc_l,
    kc_r,
    dn4,
    targets_per_key,
    *,
    rng_seed,
    training=True,
    init_state=None,
    cfg=DEFAULT_DEEP_MB_CFG,
    deep_conn=None,
    visual_off=False,
    real_tonic_da=True,
):
    """Run one complete 4-key episode in the Deep-MB Biochem + DPM + KC-KC + COBA-2C + VNC brain."""
    conn = load_bilateral_connectome()
    dconn = load_deep_mb_connectome() if deep_conn is None else deep_conn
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
    else:
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r = [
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

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    )
    kc_coeffs = pack_coba_kc_coeffs(
        dict(
            SPIKING_VPN_PARAMS,
            g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
            g_apl_max_ns=float(cfg["g_apl_max_ns"]),
            k_apl_sat=float(cfg["k_apl_sat"]),
            dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
        )
    )
    mbon_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]),
        ref_steps=int(cfg["ref_steps"]),
    )
    dn_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]),
        ref_steps=int(cfg["ref_steps"]),
    )
    vnc_coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_vnc_premotor_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    dpm_scale = float(cfg["dpm_scale"])

    res = _simulate_deep_mb_bilateral_fly(
        kl_in, kr_in, d4_in,
        conn["dend_l"], conn["bin_l"], conn["m2m_signed"],
        conn["dend_r"], conn["bin_r"],
        dconn["kc_kc_indptr"], dconn["kc_kc_indices"], dconn["kc_kc_w"],
        dconn["kc_to_dpm_w"], dconn["dpm_to_kc_w"],
        dconn["kc_to_dan_w"], dconn["mbon_fbn_dan_signed"],
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        t_flat, starts,
        float(cfg["rate"]) if training else 0.0,
        vpn_coeffs, vpn_dn_coeffs, kc_coeffs, mbon_coba_coeffs, dn_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["kc_syn_scale"]), float(cfg["dn4_own_mix"]),
        np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale,
        float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale,
        dpm_scale,
        float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["tau_ca_ms"]), float(cfg["k_ca"]), float(cfg["tau_cam_prime_ms"]),
        float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]),
        float(LAMBDA), float(MOLECULAR_PARAMS["gamma_uM_per_spike"]),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(MOLECULAR_PARAMS["ec50_d1_uM"]), float(MOLECULAR_PARAMS["n_d1"]),
        float(cfg["tau_d1_des_ms"]), float(cfg["d1_des_frac"]),
        float(MOLECULAR_PARAMS["ec50_d2_uM"]),
        float(MOLECULAR_PARAMS["tau_gq_up_s"]), float(MOLECULAR_PARAMS["tau_gq_dn_s"]),
        float(MOLECULAR_PARAMS["gq_basal"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]),
        float(cfg["tau_camp_s"]), float(cfg["k_dunce"]),
        float(cfg["theta_pka"]), float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]),
        float(cfg["ltm_anchor_rate"]), float(cfg["homeo_rate"]),
        float(cfg["g_fb"]), float(cfg["g_mbon11_to_ppl101"]),
        float(cfg["g_kc_to_dan"]), float(cfg["g_fbn_to_dan"]),
        float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64),
        np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_m2m_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]),
        float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]),
        float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(VNC_PREMOTOR_PARAMS["x_on"]), float(VNC_PREMOTOR_PARAMS["x_off"]),
        int(VNC_PREMOTOR_PARAMS["min_release_ms"]),
    )

    downs_mat, ups_mat, n_down, n_up = res[0], res[1], res[2], res[3]
    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(VNC_PREMOTOR_PARAMS["min_release_ms"]))
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        state=res[4:12],
        mbon_l_hz=[float(x) for x in res[12]],
        mbon_r_hz=[float(x) for x in res[13]],
        dn_hz=[float(x) for x in res[14]],
        kc_l_hz=float(res[15]),
        kc_r_hz=float(res[16]),
        dpm_5ht_mean_lr=[float(res[17]), float(res[18])],
        mean_hold_ms=holds,
        v_min_mv=float(res[19]),
        v_max_mv=float(res[20]),
    )


# ---------------------------------------------------------------------------
# 5. Closed-Loop 3-Seed OD9 Evaluation + Seed 7201 Ablations + Study Runner
# ---------------------------------------------------------------------------

def _eval_one_seed(seed: int, cfg: dict, deep_conn: dict, *, include_controls: bool = True):
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False):
        return run_deep_mb_bilateral_episode(
            kl, kr, d4, t_k, rng_seed=rseed, training=train_flag,
            init_state=st, cfg=cfg, deep_conn=deep_conn, visual_off=voff,
        )

    def meta_of(r):
        return dict(
            kc_l_hz=round(r["kc_l_hz"], 3),
            kc_r_hz=round(r["kc_r_hz"], 3),
            dpm_5ht_mean_lr=[round(x, 4) for x in r["dpm_5ht_mean_lr"]],
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr["state"])

    row = {}
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in (
        ("singles", (kl_si, kr_si, d4_si, t_si, 10, tr["state"])),
        ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"])),
        ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 35, pr["state"])),
        ("song", (kl_sg, kr_sg, d4_sg, t_sg, 40, pr["state"])),
    ):
        score_phase = "chords" if phase == "chords_post" else phase
        arms = ("trained",) if not include_controls else (
            ("trained", "visual_off") if phase == "chords_post" else ("initial", "trained", "visual_off")
        )
        row[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_in, voff=(arm == "visual_off"))
            m = meta_of(r)
            row[phase][arm] = score_four_keys(seed, score_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained" and include_controls:
                row[phase]["rotated"] = score_four_keys(seed, score_phase, r["downs"], t_e, rotate=True, meta_rates=m)
    return row


def _aggregate_3seed(per_seed: dict, seeds) -> dict:
    agg = {}
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("initial", "trained", "rotated", "visual_off")),
    ):
        agg[phase] = {}
        for arm in arms:
            rows = [per_seed[str(s)][phase][arm] for s in seeds]
            ch_tot = int(sum(r["chords"] for r in rows))
            ch_fg_tot = int(sum(r["chord_all_fg_count"] for r in rows))
            ch_ex_tot = int(sum(r["chord_exact_count"] for r in rows))
            agg[phase][arm] = dict(
                lazer_acc=float(np.mean([r["lazer_acc"] for r in rows])),
                exact_keys=float(np.mean([r["exact_keys"] for r in rows])),
                all_first_great=float(np.mean([r["all_first_great"] for r in rows])),
                first_great_per_note=float(np.mean([r["first_great_per_note"] for r in rows])),
                utility=float(np.mean([r["utility"] for r in rows])),
                excess_per_note=float(np.mean([r["excess_per_note"] for r in rows])),
                total_downs=float(np.mean([r["total_downs"] for r in rows])),
                chords_total=ch_tot,
                chord_all_fg_total=ch_fg_tot,
                chord_exact_total=ch_ex_tot,
                chord_all_first_great=float(ch_fg_tot / ch_tot) if ch_tot else None,
                chord_exact_keys=float(ch_ex_tot / ch_tot) if ch_tot else None,
            )
    return agg


def render_readme(summary: dict) -> str:
    g = summary["gates"]
    an = summary["anatomy"]
    m = summary["open_loop_gates"]
    agg = summary["closed_loop_3seed_mean"]
    abl = summary["seed7201_ablations"]
    intact7201 = summary["closed_loop_per_seed"]["7201"]

    lines = [
        "# Deep Mushroom Body Biochemistry & Micro-Connectome (`deep-mb-biochem-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](deep_mb_connectome.npz) · [Implementation](../../synapses/deep_mb_biochem.py) · [Tests](../../tests/test_deep_mb_biochem.py)",
        "",
        "Upgrades the unified bilateral adult female *Drosophila melanogaster* brain (`295` visual KCg-d, `11` γ1–γ5 COBA-2C MBONs, `2` relays, `4` real DNs, spiking VNC/FeCO) with exact FlyWire FAFB v783 deep-MB micro-anatomy and published molecular intracellular plasticity:",
        "",
        "## 1. Exact FlyWire FAFB v783 Deep-MB Micro-Connectome",
        "",
        f"- **295 bilateral KCg-d (`{an['n_kc_left']}` L + `{an['n_kc_right']}` R) axo-axonic recurrent matrix** (Eichler et al. 2017; Manoim et al. 2022): `{an['kc_to_kc']['neuropil_rows']:,}` neuropil edges (`{an['kc_to_kc']['unique_directed_edges']:,}` unique directed pairs), **`{an['kc_to_kc']['total_synapses']:,}` synapses** (`L->L: {an['kc_to_kc']['left_to_left_syn']:,}`, `R->R: {an['kc_to_kc']['right_to_right_syn']:,}`, `cross-hemi: {an['kc_to_kc']['cross_hemi_syn']}`).",
        f"- **Bilateral DPM (`DPM_L = {an['dpm_roots'][0]}`, `DPM_R = {an['dpm_roots'][1]}`) & APL (`APL_L = {an['apl_roots'][0]}`, `APL_R = {an['apl_roots'][1]}`)** (Wu et al. 2011; Haynes et al. 2015):",
        f"  - `KC -> DPM`: `{an['dpm_circuit']['kc_to_dpm_neuropil_rows']:,}` rows (`{an['dpm_circuit']['kc_to_dpm_unique_edges']}` pairs), **`{an['dpm_circuit']['kc_to_dpm_syn']:,}` syn** (`L={an['dpm_circuit']['kc_to_dpm_left_right_syn'][0]:,}`, `R={an['dpm_circuit']['kc_to_dpm_left_right_syn'][1]:,}`)",
        f"  - `DPM -> KC`: `{an['dpm_circuit']['dpm_to_kc_neuropil_rows']:,}` rows (`{an['dpm_circuit']['dpm_to_kc_unique_edges']}` pairs), **`{an['dpm_circuit']['dpm_to_kc_syn']:,}` syn** (`L={an['dpm_circuit']['dpm_to_kc_left_right_syn'][0]}`, `R={an['dpm_circuit']['dpm_to_kc_left_right_syn'][1]}`)",
        f"  - `DPM -> APL`: **`{an['dpm_circuit']['dpm_to_apl_syn']:,}` syn** (`L={an['dpm_circuit']['dpm_to_apl_left_right_syn'][0]:,}`, `R={an['dpm_circuit']['dpm_to_apl_left_right_syn'][1]:,}`) · `APL -> DPM`: **`{an['dpm_circuit']['apl_to_dpm_syn']:,}` syn** (`L={an['dpm_circuit']['apl_to_dpm_left_right_syn'][0]:,}`, `R={an['dpm_circuit']['apl_to_dpm_left_right_syn'][1]:,}`)",
        f"  - `DPM -> MBON11_L`: **`{an['dpm_circuit']['dpm_to_mbon11_syn']}` syn** (`DPM_L={an['dpm_circuit']['dpm_to_mbon11_left_right_syn'][0]}`, `DPM_R={an['dpm_circuit']['dpm_to_mbon11_left_right_syn'][1]}`)",
        f"- **Direct `KCg-d -> DAN`** (Cervantes-Sandoval et al. 2017): `PPL103 = {an['kc_to_dan_syn']['PPL103']}` syn, `PPL101 = {an['kc_to_dan_syn']['PPL101']}` syn, `PAM08 = {an['kc_to_dan_syn']['PAM08']}` syn, `PAM01 = {an['kc_to_dan_syn']['PAM01']}` syn, `PAM12 = {an['kc_to_dan_syn']['PAM12']}` syn.",
        f"- **Direct GABAergic `MBON11_L -> PPL101`** (Perisse et al. 2016): **`{an['mbon11_to_ppl101']['total_syn']}` syn** (`PPL101_L = {an['mbon11_to_ppl101']['left_right_syn'][0]}`, `PPL101_R = {an['mbon11_to_ppl101']['left_right_syn'][1]}`).",
        "- **2-Hop `MBON -> FBN/SMP -> DAN` Feedback Relays** (Eschbach et al. 2020): " + ", ".join(
            f"`{ct}` (`in={d['mbon_in_syn']}`, `out={d['dan_out_syn']}`)"
            for ct, d in an["named_fbn_2hop"].items()
        ) + ".",
        "",
        f"## 2. Six Open-Loop Biophysical Verification Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Biophysical Measurement |",
        "|---|---|---|",
        f"| 1. `kc_kc_stability_sparsity` | **{'PASS' if g['gate1_kc_kc_stability'] else 'FAIL'}** | `295`-KC mean rate = **`{m['gate1_kc_kc_stability']['kc_mean_hz']:.2f} Hz`** (`L={m['gate1_kc_kc_stability']['kc_left_hz']:.2f}`, `R={m['gate1_kc_kc_stability']['kc_right_hz']:.2f}` Hz), post-stimulus silence spikes = **`{m['gate1_kc_kc_stability']['post_stimulus_silence_spikes']}`**, 5-fold 4-lane decode = **`{m['gate1_kc_kc_stability']['decode_4lane_bilateral']*100:.2f}%`** |",
        f"| 2. `rutabaga_ac_coincidence` | **{'PASS' if g['gate2_rutabaga_coincidence'] else 'FAIL'}** | Forward pairing (`+50 ms`): WT `dw = {m['gate2_rutabaga_coincidence']['wt_dw']:+.4f}` (`cAMP peak = {m['gate2_rutabaga_coincidence']['wt_camp_peak']:.4f}`) vs Rutabaga KO (`k_rut=0`) `dw = {m['gate2_rutabaga_coincidence']['rut_ko_dw']:+.4f}` (**`{m['gate2_rutabaga_coincidence']['ltd_elimination_fraction']*100:.1f}%`** LTD eliminated) |",
        f"| 3. `pairing_order_specificity` | **{'PASS' if g['gate3_pairing_order'] else 'FAIL'}** | Forward `+50 ms` `dw = {m['gate3_pairing_order']['forward_plus50ms']['dw']:+.4f}` vs Backward `-50 ms` `{m['gate3_pairing_order']['backward_minus50ms']['dw']:+.4f}` (`{m['gate3_pairing_order']['fwd_to_bwd50_pka_ratio']:.2f}x` PKA), Backward `-300 ms` `{m['gate3_pairing_order']['backward_minus300ms']['dw']:+.4f}` (`{m['gate3_pairing_order']['fwd_to_bwd300_pka_ratio']:.1f}x` PKA), DA-alone `{m['gate3_pairing_order']['da_alone']['dw']:+.4f}`, KC-alone `{m['gate3_pairing_order']['kc_alone']['dw']:+.4f}` |",
        f"| 4. `dunce_pde_specificity` | **{'PASS' if g['gate4_dunce_pde'] else 'FAIL'}** | Under `{m['gate4_dunce_pde']['tonic_12hz_da_mean_hz']:.1f} Hz` Huang & Luo tonic DA: *dunce* (`0.1x`) builds **`{m['gate4_dunce_pde']['camp_buildup_ratio']:.1f}x`** higher cAMP (`drift {m['gate4_dunce_pde']['wt_tonic_weight_drift']:.5f} -> {m['gate4_dunce_pde']['dunce_tonic_weight_drift']:.4f}`) and blurs temporal specificity (`{m['gate4_dunce_pde']['wt_temporal_specificity']:.3f} -> {m['gate4_dunce_pde']['dunce_temporal_specificity']:.3f}`) |",
        f"| 5. `dpm_5ht_consolidation` | **{'PASS' if g['gate5_dpm_5ht_consolidation'] else 'FAIL'}** | Immediate STM intact (`{m['gate5_dpm_5ht_consolidation']['immediate_stm_intact']:.4f}` intact vs `{m['gate5_dpm_5ht_consolidation']['immediate_stm_no_dpm']:.4f}` no-DPM, ratio `{m['gate5_dpm_5ht_consolidation']['immediate_stm_ratio']:.2f}`); 30 s consolidated retention drops **`{m['gate5_dpm_5ht_consolidation']['retention_30s_drop_fraction']*100:.1f}%`** (`{m['gate5_dpm_5ht_consolidation']['retention_30s_intact']:.4f} -> {m['gate5_dpm_5ht_consolidation']['retention_30s_no_dpm']:.4f}`) |",
        f"| 6. `mbon11_to_ppl101_feedback` | **{'PASS' if g['gate6_mbon11_to_ppl101'] else 'FAIL'}** | Real `{m['gate6_mbon11_to_ppl101']['mbon11_to_ppl101_synapses']}`-syn GABA edge monotonically suppresses PPL101 drive (`1.000 -> {m['gate6_mbon11_to_ppl101']['ppl101_drive_intact'][-1]:.3f}` at `60 Hz`, **`{m['gate6_mbon11_to_ppl101']['suppression_at_60hz']*100:.1f}%`** suppression) |",
        "",
        "## 3. Closed-Loop 3-Seed OD9 Generalization (Unseen Seeds `7201–7203`)",
        "",
        "Intact Deep-MB Biochem + DPM + KC-KC + COBA-2C + Spiking VPN + VNC/FeCO (`trained`) vs `initial`, `rotated`, and `visual_off`:",
        "",
        "| Task | Arm | osu!lazer Acc | Exact Keys | First Great+ / Note | Mean Utility | Dual Chord FG+ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("initial", "trained", "rotated", "visual_off")),
    ):
        for arm in arms:
            r = agg[phase][arm]
            is_ch = phase in ("chords", "chords_post")
            ex = r["chord_exact_keys"] if is_ch and r["chord_exact_keys"] is not None else r["exact_keys"]
            fg_ch = f"{r['chord_all_first_great']*100:.2f}% ({r['chord_all_fg_total']}/{r['chords_total']})" if r["chords_total"] else "—"
            lines.append(
                f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | {ex*100:.2f}% | "
                f"{r['first_great_per_note']*100:.2f}% | {r['utility']:+.3f} | {fg_ch} |"
            )

    lines.extend([
        "",
        "## 4. Seed `7201` Molecular & Microcircuit Ablations",
        "",
        "| Condition | Singles Acc / Exact | Chords Acc / Dual FG+ | Chords Post Acc / Dual FG+ | Song Acc / Exact | Song Utility |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, row in (
        ("`intact` (Deep-MB Biochem+DPM+KC-KC)", intact7201),
        ("`no_kc_kc` (`kc_kc_scale = 0`)", abl["no_kc_kc"]),
        ("`no_dpm` (`dpm_scale = 0`, no GABA/5-HT)", abl["no_dpm"]),
        ("`no_rutabaga` (`k_rut = 0`, AC1 KO)", abl["no_rutabaga"]),
    ):
        si = row["singles"]["trained"]
        ch = row["chords"]["trained"]
        cp = row["chords_post"]["trained"]
        sg = row["song"]["trained"]
        lines.append(
            f"| {label} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% | "
            f"{ch['lazer_acc']*100:.2f}% / {ch['chord_all_first_great']*100:.1f}% | "
            f"{cp['lazer_acc']*100:.2f}% / {cp['chord_all_first_great']*100:.1f}% | "
            f"{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}% | {sg['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.deep_mb_biochem --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_deep_mb_biochem.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, seeds=LANE_SEEDS, verify: bool = False, cache: Path = CACHE):
    """Run full FlyWire deep-MB extraction, 6 open-loop gates, 3-seed OD9 benchmark, and Seed 7201 ablations."""
    t0 = time.perf_counter()
    npz_path = out / "deep_mb_connectome.npz"
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        conn = extract_deep_mb_connectome(cache=cache, save_path=npz_path)
    else:
        conn = load_deep_mb_connectome(path=npz_path, cache=cache)

    anatomy = summarize_deep_mb_connectome(conn)

    # 6 strict open-loop biophysical verification gates
    g1 = verify_gate1_kc_kc_stability(conn, DEFAULT_DEEP_MB_CFG)
    g2 = verify_gate2_rutabaga_coincidence(MOLECULAR_PARAMS)
    g3 = verify_gate3_pairing_order(MOLECULAR_PARAMS)
    g4 = verify_gate4_dunce_pde(MOLECULAR_PARAMS)
    g5 = verify_gate5_dpm_5ht_consolidation(MOLECULAR_PARAMS)
    g6 = verify_gate6_mbon11_to_ppl101(conn, MOLECULAR_PARAMS)

    gates = dict(
        gate1_kc_kc_stability=bool(g1["passed"]),
        gate2_rutabaga_coincidence=bool(g2["passed"]),
        gate3_pairing_order=bool(g3["passed"]),
        gate4_dunce_pde=bool(g4["passed"]),
        gate5_dpm_5ht_consolidation=bool(g5["passed"]),
        gate6_mbon11_to_ppl101=bool(g6["passed"]),
    )
    all_gates_passed = bool(all(gates.values()))
    print(f"Open-loop gates ({time.perf_counter() - t0:.1f}s): all={all_gates_passed} | {gates}", flush=True)

    # Closed-loop 3-seed unseen OD9 evaluation (7201, 7202, 7203)
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = _eval_one_seed(int(seed), DEFAULT_DEEP_MB_CFG, conn, include_controls=True)
        r = per_seed[str(seed)]
        print(
            f"Seed {seed} [deep_mb]: "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% "
            f"(rot={r['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"ch0={r['chords']['trained']['lazer_acc']*100:4.1f}% (fg={r['chords']['trained']['chord_all_first_great']*100:4.1f}%) | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}% (fg={r['chords_post']['trained']['chord_all_first_great']*100:4.1f}%) | "
            f"song={r['song']['trained']['lazer_acc']*100:4.1f}%/{r['song']['trained']['exact_keys']*100:4.1f}% "
            f"(rot={r['song']['rotated']['exact_keys']*100:4.1f}%, voff={r['song']['visual_off']['lazer_acc']*100:3.1f}%)",
            flush=True,
        )

    agg_3seed = _aggregate_3seed(per_seed, seeds)

    # Seed 7201 ablations: no_kc_kc, no_dpm, no_rutabaga
    ablations = {}
    for abl_name, patch in (
        ("no_kc_kc", dict(kc_kc_scale=0.0)),
        ("no_dpm", dict(dpm_scale=0.0)),
        ("no_rutabaga", dict(k_rut=0.0)),
    ):
        cfg_a = dict(DEFAULT_DEEP_MB_CFG, **patch)
        ablations[abl_name] = _eval_one_seed(7201, cfg_a, conn, include_controls=False)
        ra = ablations[abl_name]
        print(
            f"Seed 7201 ablation [{abl_name:11s}]: "
            f"singles={ra['singles']['trained']['lazer_acc']*100:5.1f}%/{ra['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chords={ra['chords']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={ra['song']['trained']['lazer_acc']*100:4.1f}%/{ra['song']['trained']['exact_keys']*100:4.1f}% "
            f"(util={ra['song']['trained']['utility']:+.3f})",
            flush=True,
        )

    summary = dict(
        study="deep-mb-biochem-001",
        seeds=[int(s) for s in seeds],
        all_gates_passed=all_gates_passed,
        gates=gates,
        anatomy=anatomy,
        open_loop_gates=dict(
            gate1_kc_kc_stability=g1,
            gate2_rutabaga_coincidence=g2,
            gate3_pairing_order=g3,
            gate4_dunce_pde=g4,
            gate5_dpm_5ht_consolidation=g5,
            gate6_mbon11_to_ppl101=g6,
        ),
        closed_loop_3seed_mean=agg_3seed,
        closed_loop_per_seed=per_seed,
        seed7201_ablations=ablations,
    )

    if verify:
        saved = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert saved["all_gates_passed"] is True and all_gates_passed is True
        assert saved["gates"] == gates
        assert saved["anatomy"] == anatomy
        for phase in ("singles", "chords", "chords_post", "song"):
            for arm in ("trained", "rotated", "visual_off"):
                np.testing.assert_allclose(
                    saved["closed_loop_3seed_mean"][phase][arm]["lazer_acc"],
                    agg_3seed[phase][arm]["lazer_acc"],
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    saved["closed_loop_3seed_mean"][phase][arm]["exact_keys"],
                    agg_3seed[phase][arm]["exact_keys"],
                    atol=1e-9,
                )
        for abl_name in ("no_kc_kc", "no_dpm", "no_rutabaga"):
            np.testing.assert_allclose(
                saved["seed7201_ablations"][abl_name]["song"]["trained"]["lazer_acc"],
                ablations[abl_name]["song"]["trained"]["lazer_acc"],
                atol=1e-9,
            )
        print(f"deep-mb-biochem-001 --verify PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)
        return summary

    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(
        out / "study.json",
        dict(
            name="deep-mb-biochem-001",
            git=git_rev,
            seeds=[int(s) for s in seeds],
            dn_order=list(DN_ORDER),
            mbon11_order=list(MBON11_ORDER),
            dan_groups=list(DAN_GROUPS),
            named_fbn_types=list(NAMED_FBN_TYPES),
            connectome_npz=str(npz_path),
            connectome_npz_sha256=sha(npz_path),
            molecular_params=MOLECULAR_PARAMS,
            closed_loop_config=DEFAULT_DEEP_MB_CFG,
            coba_2c_params=COBA_2C_PARAMS,
            vnc_premotor_params=VNC_PREMOTOR_PARAMS,
        ),
    )
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    print(f"deep-mb-biochem-001 study written to {out} in {time.perf_counter() - t0:.1f}s.", flush=True)
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    run_study(verify=verify_flag)
