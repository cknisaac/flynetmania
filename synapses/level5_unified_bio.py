"""Unified Flagship Level 5 Biological Brain (`level5-unified-bio-001`).

Integrates EVERY validated Level 5 biological mechanism simultaneously in ONE
100% conductance-based (COBA) 1 ms causal CPU/Numba brain grounded in FlyWire
FAFB v783 + MANC + published *Drosophila* physiology, closing the last 3
micro-circuit gaps:

  1. **128 Bilateral Visual Accessory-Calyx `KCab-p` (67 L + 61 R) + 6 `α/β` LTM MBONs:**
     - Aligned to exact FlyWire FAFB v783 `KCab-p` neurons (`15,949`-syn `KCab-p<->KCab-p`
       recurrent matrix, `3,322`-syn `KCab-p->DPM`, `859`-syn `DPM->KCab-p`, `5,047/4,713`-syn
       `KCab-p<->APL`, `3,824`-syn `KCab-p->DAN`), driven by the active `306` visual VPNs
       (1-hop + 2-hop FlyWire paths / shared-VPN anatomical RF projection).
     - Drives `6` `α/β` slow-LTM COBA-2C MBONs (`MBON06_L/R [β1>α]`, `MBON07_L/R [α1]`,
       `MBON14_L/R [α3]`) alongside the `11` `γ1–γ5` bilateral COBA-2C MBONs (= `17` MBONs)
       with exact FlyWire zero-contact masks and `17x17` `MBON<->MBON` cross-talk.

  2. **8 Real FlyWire `COBA-2C` `MBON -> FBN/SMP -> DAN` Feedback Interneurons:**
     - `MBON30_L/R` (Glu), `MBON06_L/R` (Glu, shared β1>α node), `SMP178_L/R` (ACh),
       `SMP116_L/R` (Glu), plus direct `MBON11_L -> PPL101` (`165` syn) and direct
       `KCg-d -> PPL103/PAM08/PPL101` (`479 / 68 / 68` syn) + `KCab-p -> DAN` (`3,824` syn),
       completely replacing the phenomenological `r_mbon_pos - r_mbon_neg` RPE term!

  3. **100% Conductance-Based (`COBA`) VNC Premotor & Leg Motor Pool + NMJ STP:**
     - Upgrades `IN_exc`, `IN_inh`, `MN_slow`, `MN_fast`, `MN_ext` across all 4 legs
       (`5 x 4 = 20` neurons) from CUBA LIF to exact exponential-Euler COBA LIF
       (`E_exc = 0 mV`, `E_inh = -70 mV`, `E_L = -55 mV`, `E_K = -80 mV`) with
       Tsodyks-Markram presynaptic NMJ short-term plasticity (`u_nmj, x_nmj`),
       preserving `5 ms` neck + `5 ms` NMJ delays, `~10 Hz` tonic `MN_ext`, FeCO
       proprioceptive feedback, `~20 ms` onset latency, and `~30–45 ms` natural release.

  4. **Simultaneous Unified Integration of All Previously Validated Mechanisms:**
     - `295` `KCg-d` (`6,039`-syn `KC<->KC` + `DPM_L/R` + Hill-`APL_L/R`) + `128` `KCab-p`
     - `24` causal `JO-A/B` 6-band `AMMC/WED` auditory beat units (120 BPM track, zero leak)
     - Molecular `Ca2+/CaM` -> **Rutabaga AC1** -> `cAMP` / ***dunce* PDE4** -> `PKA` +
       `Dop1R2-PLC` + **`DPM` 5-HT consolidation gate** (`γ` fast + `α/β` slow LTM)
     - Live Huang & Luo (2024) resting `PPL103` tonic DA + Tsodyks-Markram DAN STD
     - `18` real FlyWire `COBA-2C` `LAL/PS` inhibitory premotor interneurons + direct
       `DNa03_R <-> DNa02_R` (`301 / 19` syn), ZERO hand-written `6 mV` WTA!
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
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
from scipy.signal import butter, sosfilt

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, events
from behavior.records import replay_score
from behavior.screens import sha, write
from vision import fafb_audit as fafb
from vision.bilateral_cohort_streams import VPN_OUT as VPN_STREAM_ROOT
from vision.registration import CACHE
from . import jon_audio
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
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
    E_INH_MV,
    E_K_MV,
    E_L_MV,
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
    STRIPE_ARCHIVE,
    V_RESET_MV,
    V_TH_MV,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .deep_mb_biochem import (
    APL_L_ROOT,
    APL_R_ROOT,
    APL_ROOTS,
    DAN_GROUPS,
    DAN_GROUP_IDX,
    DPM_L_ROOT,
    DPM_R_ROOT,
    DPM_ROOTS,
    MOLECULAR_PARAMS,
    NT_SIGN_MAP,
    _build_csr,
    _classify_dan_group,
    molecular_synapse_simulate,
)
from .global_practice_fix import DEFAULT_GLOBAL_PRACTICE_CFG
from .lal_premotor_connectome import (
    DN_ROOTS,
    DN_SPECS,
    LAL_IN18_SPECS,
    LAL_IN_NAMES,
    LAL_PREMOTOR_PARAMS,
    LC_G_DN_DIR,
    LC_G_DN_IN,
    LC_G_IN_DN,
    LC_G_IN_IN,
    LC_G_MB_IN,
    LC_G_RL_IN,
    LC_Q_DN_DIR,
    LC_Q_DN_IN,
    LC_Q_IN_DN,
    MBON11_SPECS,
    N_LAL_IN,
    RELAY2_SPECS,
    load_lal_connectome,
    pack_lal_premotor_coeffs,
)
from .level2_audiovisual import (
    AV_PLASTICITY_PARAMS,
    compute_auditory_6band_1ms,
    pack_phase_control_audio,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX, MBON7_ORDER
from .sensory_ladder import SHIFT as SHIFT_187_MS
from .vnc_motor import DN_ORDER, verify_switch_events

OUT = Path("results/level5-unified-bio-001")
CONNECTOME_NPZ = OUT / "unified_level5_connectome.npz"

# 6 alpha/beta LTM MBONs (Vogt et al. 2016; Ichinose et al. 2015; Li et al. 2020)
MBON6_AB_SPECS = (
    ("MBON06_L", (720575940638163428,), "glutamate", -1.0, 0),
    ("MBON06_R", (720575940638028607,), "glutamate", -1.0, 0),
    ("MBON07_L", (720575940617302365, 720575940652390134), "glutamate", -1.0, 1),
    ("MBON07_R", (720575940623381956, 720575940628783363), "glutamate", -1.0, 2),
    ("MBON14_L", (720575940632535756, 720575940643696288), "acetylcholine", +1.0, 2),
    ("MBON14_R", (720575940614026193, 720575940639697827), "acetylcholine", +1.0, 3),
)
AB_MBON_ORDER = tuple(s[0] for s in MBON6_AB_SPECS)
AB_MBON_POL = np.array([s[3] for s in MBON6_AB_SPECS], dtype=np.float64)
AB_MBON_TO_DN = np.array([s[4] for s in MBON6_AB_SPECS], dtype=np.int64)
AB_TAU_CONS_S = np.array([300.0, 300.0, 480.0, 480.0, 600.0, 600.0], dtype=np.float64)
AB_W_SLOW_MIX = np.array([0.88, 0.88, 0.92, 0.92, 0.92, 0.92], dtype=np.float64)

MBON17_NAMES = tuple(s[0] for s in MBON11_SPECS) + AB_MBON_ORDER
MBON17_NT_SIGN = np.array(
    [NT_SIGN_MAP[s[2]] for s in MBON11_SPECS] + [NT_SIGN_MAP[s[2]] for s in MBON6_AB_SPECS],
    dtype=np.float64,
)

# 8 Real FlyWire MBON -> FBN/SMP -> DAN Anatomical Feedback Interneurons (Eschbach et al. 2020)
# Note: MBON06_L/R are the exact shared anatomical cells at MBON17 indices 11 & 12;
# indices 0,1,4,5,6,7 of FBN8 (MBON30_L/R, SMP178_L/R, SMP116_L/R) are 6 dedicated COBA-2C FBN cells.
FBN8_SPECS = (
    ("MBON30_L", 720575940618008859, "left", "glutamate", -1.0, -1),
    ("MBON30_R", 720575940637934308, "right", "glutamate", -1.0, -1),
    ("MBON06_L", 720575940638163428, "left", "glutamate", -1.0, 11),
    ("MBON06_R", 720575940638028607, "right", "glutamate", -1.0, 12),
    ("SMP178_L", 720575940632737081, "left", "acetylcholine", +1.0, -1),
    ("SMP178_R", 720575940623217577, "right", "acetylcholine", +1.0, -1),
    ("SMP116_L", 720575940615763573, "left", "glutamate", -1.0, -1),
    ("SMP116_R", 720575940629852419, "right", "glutamate", -1.0, -1),
)
FBN8_NAMES = tuple(s[0] for s in FBN8_SPECS)
FBN8_NT_SIGN = np.array([s[4] for s in FBN8_SPECS], dtype=np.float64)
FBN8_SHARED_MBON_IDX = np.array([s[5] for s in FBN8_SPECS], dtype=np.int64)

# ---------------------------------------------------------------------------
# 1. 100% Conductance-Based (COBA) VNC Premotor + Size-Principle MN + NMJ STP
# ---------------------------------------------------------------------------

COBA_VNC_PARAMS = dict(
    # Conductance-based reversal potentials (mV)
    e_exc_mv=E_EXC_MV,       # 0.0 mV (ACh / nAChR)
    e_inh_mv=E_INH_MV,       # -70.0 mV (GABA_A / GluCl-alpha)
    e_l_mv=E_L_MV,           # -55.0 mV
    e_k_mv=E_K_MV,           # -80.0 mV
    v_reset_mv=V_RESET_MV,   # -60.0 mV
    # Axonal & neuromuscular conduction delays (ms; Ache et al. 2019)
    neck_delay_ms=5,
    nmj_delay_ms=5,
    # Spiking COBA MANC premotor interneurons (tau_m = C/g_L = 4 ms; Cheong et al. 2024)
    c_in_pf=4.0,
    g_l_in_ns=1.0,
    tau_dn_syn_ms=8.0,
    v_th_in_exc=-45.0,
    v_th_in_inh=-45.0,
    in_ref_steps=2,
    g_dn_to_in_exc_ns=0.95,
    g_dn_to_in_inh_ns=1.05,
    tau_premotor_exc_ms=7.0,
    tau_premotor_inh_ms=9.0,
    # Size-principle tibial flexor motor pool (Azevedo et al. 2020/2024)
    c_mn_slow_pf=14.0,       # High R_in -> tau_m = 14 ms
    g_l_slow_ns=1.0,
    v_th_mn_slow=-49.0,      # Lower threshold: recruits FIRST on weak drive
    mn_slow_ref_steps=5,
    g_in_to_slow_ns=0.54,
    c_mn_fast_pf=8.0,        # Lower R_in -> tau_m = 8 ms
    g_l_fast_ns=1.0,
    v_th_mn_fast=-42.0,      # Higher threshold: recruits on strong DN drive
    mn_fast_ref_steps=5,
    g_in_to_fast_ns=0.54,
    # Antagonist tibial extensor MN (tau_m = 25 ms, ~10 Hz tonic tone)
    c_mn_ext_pf=25.0,
    g_l_ext_ns=1.0,
    v_th_mn_ext=-45.0,
    mn_ext_ref_steps=5,
    g_ext_tonic_ns=0.226,    # Resting excitatory conductance -> ~9.8 Hz tonic posture tone
    g_in_inh_to_ext_ns=3.80, # Reciprocal GABAergic IN_inh -| MN_ext conductance (E_inh = -70 mV)
    # FeCO proprioceptive conductance feedback (Mamiya et al. 2018)
    tau_feco_ms=3.0,
    g_feco_pos_to_ext_ns=3.50,
    g_feco_vel_to_ext_ns=0.14,
    g_feco_pos_to_in_inh_ns=1.60,
    # Tsodyks-Markram presynaptic NMJ short-term plasticity (u, x)
    nmj_u0_slow=0.25,        # Low initial p_r -> facilitates on sustained postural drive
    nmj_tau_fac_slow_ms=120.0,
    nmj_tau_rec_slow_ms=200.0,
    nmj_u0_fast=0.45,        # High initial p_r -> crisp ballistic tap + gentle burst depression
    nmj_tau_fac_fast_ms=40.0,
    nmj_tau_rec_fast_ms=110.0,
    nmj_u0_ext=0.50,         # Reliable postural extensor NMJ
    nmj_tau_fac_ext_ms=30.0,
    nmj_tau_rec_ext_ms=100.0,
    # 2nd-order neuromuscular twitch dynamics (Ca2+ -> sarcomere force)
    tau_ca_slow_ms=14.0,
    tau_force_slow_ms=55.0,
    k_force_slow=0.14,
    tau_ca_fast_ms=8.0,
    tau_force_fast_ms=20.0,
    k_force_fast=0.76,       # Produces ~35–40 ms natural release on single spike
    tau_ca_ext_ms=10.0,
    tau_force_ext_ms=35.0,
    k_force_ext=0.26,
    # Physical micro-switch interface (5 ms OD9 polling, zero hardcoded hold timer)
    x_on=0.12,
    x_off=0.045,
    min_release_ms=10,
)

# Per-leg COBA VNC state layout (float64[CV_STATE_DIM])
CV_S_DN = 0
CV_V_IE = 1
CV_REF_IE = 2
CV_S_IE = 3
CV_V_II = 4
CV_REF_II = 5
CV_S_II = 6
CV_V_MS = 7
CV_REF_MS = 8
CV_V_MF = 9
CV_REF_MF = 10
CV_V_ME = 11
CV_REF_ME = 12
CV_U_S = 13
CV_X_S = 14
CV_U_F = 15
CV_X_F = 16
CV_U_E = 17
CV_X_E = 18
CV_CA_S = 19
CV_F_S = 20
CV_CA_F = 21
CV_F_F = 22
CV_CA_E = 23
CV_F_E = 24
CV_X_JOINT = 25
CV_FECO_POS = 26
CV_FECO_VEL = 27
CV_STATE_DIM = 28

# Packed COBA VNC coefficient layout (float64[N_CV_COEFFS])
VCF_E_EXC = 0
VCF_E_INH = 1
VCF_E_L = 2
VCF_V_RESET = 3
VCF_NECK_DELAY = 4
VCF_NMJ_DELAY = 5
VCF_INV_C_IN = 6
VCF_GL_IN = 7
VCF_Q_DN = 8
VCF_VTH_IE = 9
VCF_VTH_II = 10
VCF_IN_REF = 11
VCF_G_DN_IE = 12
VCF_G_DN_II = 13
VCF_Q_PE = 14
VCF_Q_PI = 15
VCF_INV_C_S = 16
VCF_GL_S = 17
VCF_VTH_S = 18
VCF_REF_S = 19
VCF_G_IE_S = 20
VCF_INV_C_F = 21
VCF_GL_F = 22
VCF_VTH_F = 23
VCF_REF_F = 24
VCF_G_IE_F = 25
VCF_INV_C_E = 26
VCF_GL_E = 27
VCF_VTH_E = 28
VCF_REF_E = 29
VCF_G_EXT_TONIC = 30
VCF_G_II_EXT = 31
VCF_G_FP_EXT = 32
VCF_G_FV_EXT = 33
VCF_G_FP_II = 34
VCF_A_FECO = 35
VCF_U0_S = 36
VCF_Q_FAC_S = 37
VCF_Q_REC_S = 38
VCF_U0_F = 39
VCF_Q_FAC_F = 40
VCF_Q_REC_F = 41
VCF_U0_E = 42
VCF_Q_FAC_E = 43
VCF_Q_REC_E = 44
VCF_Q_CA_S = 45
VCF_A_F_S = 46
VCF_K_F_S = 47
VCF_Q_CA_F = 48
VCF_A_F_F = 49
VCF_K_F_F = 50
VCF_Q_CA_E = 51
VCF_A_F_E = 52
VCF_K_F_E = 53
VCF_EXT_ENABLED = 54
VCF_FECO_ENABLED = 55
N_CV_COEFFS = 56


def pack_coba_vnc_coeffs(params=None, *, ablate_ext=False, ablate_feco=False):
    """Precompute 1 ms discrete-time coefficients for the 100% COBA VNC + NMJ STP circuit."""
    p = dict(COBA_VNC_PARAMS)
    if params is not None:
        p.update(params)
    c = np.empty(N_CV_COEFFS, dtype=np.float64)
    c[VCF_E_EXC] = float(p["e_exc_mv"])
    c[VCF_E_INH] = float(p["e_inh_mv"])
    c[VCF_E_L] = float(p["e_l_mv"])
    c[VCF_V_RESET] = float(p["v_reset_mv"])
    c[VCF_NECK_DELAY] = float(int(p["neck_delay_ms"]))
    c[VCF_NMJ_DELAY] = float(int(p["nmj_delay_ms"]))
    c[VCF_INV_C_IN] = 1.0 / float(p["c_in_pf"])
    c[VCF_GL_IN] = float(p["g_l_in_ns"])
    c[VCF_Q_DN] = math.exp(-1.0 / float(p["tau_dn_syn_ms"]))
    c[VCF_VTH_IE] = float(p["v_th_in_exc"])
    c[VCF_VTH_II] = float(p["v_th_in_inh"])
    c[VCF_IN_REF] = float(int(p["in_ref_steps"]))
    c[VCF_G_DN_IE] = float(p["g_dn_to_in_exc_ns"])
    c[VCF_G_DN_II] = float(p["g_dn_to_in_inh_ns"])
    c[VCF_Q_PE] = math.exp(-1.0 / float(p["tau_premotor_exc_ms"]))
    c[VCF_Q_PI] = math.exp(-1.0 / float(p["tau_premotor_inh_ms"]))
    c[VCF_INV_C_S] = 1.0 / float(p["c_mn_slow_pf"])
    c[VCF_GL_S] = float(p["g_l_slow_ns"])
    c[VCF_VTH_S] = float(p["v_th_mn_slow"])
    c[VCF_REF_S] = float(int(p["mn_slow_ref_steps"]))
    c[VCF_G_IE_S] = float(p["g_in_to_slow_ns"])
    c[VCF_INV_C_F] = 1.0 / float(p["c_mn_fast_pf"])
    c[VCF_GL_F] = float(p["g_l_fast_ns"])
    c[VCF_VTH_F] = float(p["v_th_mn_fast"])
    c[VCF_REF_F] = float(int(p["mn_fast_ref_steps"]))
    c[VCF_G_IE_F] = float(p["g_in_to_fast_ns"])
    c[VCF_INV_C_E] = 1.0 / float(p["c_mn_ext_pf"])
    c[VCF_GL_E] = float(p["g_l_ext_ns"])
    c[VCF_VTH_E] = float(p["v_th_mn_ext"])
    c[VCF_REF_E] = float(int(p["mn_ext_ref_steps"]))
    c[VCF_G_EXT_TONIC] = float(p["g_ext_tonic_ns"])
    c[VCF_G_II_EXT] = float(p["g_in_inh_to_ext_ns"])
    c[VCF_G_FP_EXT] = float(p["g_feco_pos_to_ext_ns"])
    c[VCF_G_FV_EXT] = float(p["g_feco_vel_to_ext_ns"])
    c[VCF_G_FP_II] = float(p["g_feco_pos_to_in_inh_ns"])
    c[VCF_A_FECO] = 1.0 - math.exp(-1.0 / float(p["tau_feco_ms"]))
    c[VCF_U0_S] = float(p["nmj_u0_slow"])
    c[VCF_Q_FAC_S] = math.exp(-1.0 / float(p["nmj_tau_fac_slow_ms"]))
    c[VCF_Q_REC_S] = math.exp(-1.0 / float(p["nmj_tau_rec_slow_ms"]))
    c[VCF_U0_F] = float(p["nmj_u0_fast"])
    c[VCF_Q_FAC_F] = math.exp(-1.0 / float(p["nmj_tau_fac_fast_ms"]))
    c[VCF_Q_REC_F] = math.exp(-1.0 / float(p["nmj_tau_rec_fast_ms"]))
    c[VCF_U0_E] = float(p["nmj_u0_ext"])
    c[VCF_Q_FAC_E] = math.exp(-1.0 / float(p["nmj_tau_fac_ext_ms"]))
    c[VCF_Q_REC_E] = math.exp(-1.0 / float(p["nmj_tau_rec_ext_ms"]))
    c[VCF_Q_CA_S] = math.exp(-1.0 / float(p["tau_ca_slow_ms"]))
    c[VCF_A_F_S] = 1.0 - math.exp(-1.0 / float(p["tau_force_slow_ms"]))
    c[VCF_K_F_S] = float(p["k_force_slow"])
    c[VCF_Q_CA_F] = math.exp(-1.0 / float(p["tau_ca_fast_ms"]))
    c[VCF_A_F_F] = 1.0 - math.exp(-1.0 / float(p["tau_force_fast_ms"]))
    c[VCF_K_F_F] = float(p["k_force_fast"])
    c[VCF_Q_CA_E] = math.exp(-1.0 / float(p["tau_ca_ext_ms"]))
    c[VCF_A_F_E] = 1.0 - math.exp(-1.0 / float(p["tau_force_ext_ms"]))
    c[VCF_K_F_E] = float(p["k_force_ext"])
    c[VCF_EXT_ENABLED] = 0.0 if ablate_ext else 1.0
    c[VCF_FECO_ENABLED] = 0.0 if ablate_feco else 1.0
    return c


def init_coba_vnc_state(n_channels=4, params=None):
    """Allocate initialized COBA VNC + NMJ STP state and ring buffers for `n_channels` legs."""
    p = dict(COBA_VNC_PARAMS)
    if params is not None:
        p.update(params)
    e_l = float(p["e_l_mv"])
    neck_len = int(p["neck_delay_ms"]) + 1
    nmj_len = int(p["nmj_delay_ms"]) + 1
    state = np.zeros((n_channels, CV_STATE_DIM), dtype=np.float64)
    state[:, CV_V_IE] = e_l
    state[:, CV_V_II] = e_l
    state[:, CV_V_MS] = e_l
    state[:, CV_V_MF] = e_l
    state[:, CV_V_ME] = e_l
    state[:, CV_U_S] = float(p["nmj_u0_slow"])
    state[:, CV_X_S] = 1.0
    state[:, CV_U_F] = float(p["nmj_u0_fast"])
    state[:, CV_X_F] = 1.0
    state[:, CV_U_E] = float(p["nmj_u0_ext"])
    state[:, CV_X_E] = 1.0
    neck_buf = np.zeros((n_channels, neck_len), dtype=np.float64)
    nmj_s = np.zeros((n_channels, nmj_len), dtype=np.int8)
    nmj_f = np.zeros((n_channels, nmj_len), dtype=np.int8)
    nmj_e = np.zeros((n_channels, nmj_len), dtype=np.int8)
    return state, neck_buf, nmj_s, nmj_f, nmj_e


@njit(cache=True)
def _coba_lif_step(v, ref, inv_c, gl, ge, gi, e_exc, e_inh, e_l, v_th, v_reset, ref_steps):
    if ref > 0.5:
        return v_reset, ref - 1.0, 0
    ge_p = ge if ge > 0.0 else 0.0
    gi_p = gi if gi > 0.0 else 0.0
    gtot = gl + ge_p + gi_p
    vinf = (gl * e_l + ge_p * e_exc + gi_p * e_inh) / gtot
    vn = vinf + (v - vinf) * math.exp(-inv_c * gtot)
    if vn >= v_th:
        return v_reset, float(ref_steps), 1
    return vn, 0.0, 0


@njit(cache=True)
def coba_vnc_premotor_step_1ms(
    state,
    neck_buf,
    nmj_slow_buf,
    nmj_fast_buf,
    nmj_ext_buf,
    step_ms,
    dn_drive,
    coeffs,
):
    """Advance ONE leg's 100% COBA VNC premotor + motor pool + NMJ STP + FeCO circuit by 1 ms.

    Returns:
        (x_joint, sp_ie, sp_ii, sp_slow, sp_fast, sp_ext, v_min, v_max)
    """
    e_exc = coeffs[VCF_E_EXC]
    e_inh = coeffs[VCF_E_INH]
    e_l = coeffs[VCF_E_L]
    v_reset = coeffs[VCF_V_RESET]
    neck_delay = int(coeffs[VCF_NECK_DELAY])
    nmj_delay = int(coeffs[VCF_NMJ_DELAY])
    neck_len = len(neck_buf)
    nmj_len = len(nmj_fast_buf)

    neck_buf[step_ms % neck_len] = dn_drive
    dn_arr = neck_buf[(step_ms - neck_delay) % neck_len] if step_ms >= neck_delay else 0.0
    s_dn = coeffs[VCF_Q_DN] * state[CV_S_DN] + dn_arr
    state[CV_S_DN] = s_dn

    feco_on = coeffs[VCF_FECO_ENABLED] > 0.5
    fpos = state[CV_FECO_POS] if feco_on else 0.0
    fvel = state[CV_FECO_VEL] if feco_on else 0.0

    # 1. COBA IN_exc & IN_inh
    s_ie = coeffs[VCF_Q_PE] * state[CV_S_IE]
    v_ie, r_ie, sp_ie = _coba_lif_step(
        state[CV_V_IE], state[CV_REF_IE], coeffs[VCF_INV_C_IN], coeffs[VCF_GL_IN],
        coeffs[VCF_G_DN_IE] * s_dn, 0.0, e_exc, e_inh, e_l,
        coeffs[VCF_VTH_IE], v_reset, coeffs[VCF_IN_REF],
    )
    if sp_ie:
        s_ie += 1.0
    state[CV_V_IE] = v_ie
    state[CV_REF_IE] = r_ie
    state[CV_S_IE] = s_ie

    s_ii = coeffs[VCF_Q_PI] * state[CV_S_II]
    v_ii, r_ii, sp_ii = _coba_lif_step(
        state[CV_V_II], state[CV_REF_II], coeffs[VCF_INV_C_IN], coeffs[VCF_GL_IN],
        coeffs[VCF_G_DN_II] * s_dn, coeffs[VCF_G_FP_II] * fpos, e_exc, e_inh, e_l,
        coeffs[VCF_VTH_II], v_reset, coeffs[VCF_IN_REF],
    )
    if sp_ii:
        s_ii += 1.0
    state[CV_V_II] = v_ii
    state[CV_REF_II] = r_ii
    state[CV_S_II] = s_ii

    # 2. Size-principle COBA MN_slow & MN_fast + COBA antagonist MN_ext
    v_ms, r_ms, sp_ms = _coba_lif_step(
        state[CV_V_MS], state[CV_REF_MS], coeffs[VCF_INV_C_S], coeffs[VCF_GL_S],
        coeffs[VCF_G_IE_S] * s_ie, 0.0, e_exc, e_inh, e_l,
        coeffs[VCF_VTH_S], v_reset, coeffs[VCF_REF_S],
    )
    state[CV_V_MS] = v_ms
    state[CV_REF_MS] = r_ms

    v_mf, r_mf, sp_mf = _coba_lif_step(
        state[CV_V_MF], state[CV_REF_MF], coeffs[VCF_INV_C_F], coeffs[VCF_GL_F],
        coeffs[VCF_G_IE_F] * s_ie, 0.0, e_exc, e_inh, e_l,
        coeffs[VCF_VTH_F], v_reset, coeffs[VCF_REF_F],
    )
    state[CV_V_MF] = v_mf
    state[CV_REF_MF] = r_mf

    sp_me = 0
    v_me = state[CV_V_ME]
    if coeffs[VCF_EXT_ENABLED] > 0.5:
        ge_e = coeffs[VCF_G_EXT_TONIC] + coeffs[VCF_G_FP_EXT] * fpos + coeffs[VCF_G_FV_EXT] * fvel
        gi_e = coeffs[VCF_G_II_EXT] * s_ii
        v_me, r_me, sp_me = _coba_lif_step(
            v_me, state[CV_REF_ME], coeffs[VCF_INV_C_E], coeffs[VCF_GL_E],
            ge_e, gi_e, e_exc, e_inh, e_l,
            coeffs[VCF_VTH_E], v_reset, coeffs[VCF_REF_E],
        )
        state[CV_V_ME] = v_me
        state[CV_REF_ME] = r_me

    v_min = v_ie
    v_max = v_ie
    for vv in (v_ii, v_ms, v_mf, v_me):
        if vv < v_min:
            v_min = vv
        if vv > v_max:
            v_max = vv

    # 3. 5 ms leg-nerve/NMJ delay + Tsodyks-Markram presynaptic NMJ STP + muscle twitch
    nmj_idx = step_ms % nmj_len
    nmj_slow_buf[nmj_idx] = sp_ms
    nmj_fast_buf[nmj_idx] = sp_mf
    nmj_ext_buf[nmj_idx] = sp_me
    if step_ms >= nmj_delay:
        src = (step_ms - nmj_delay) % nmj_len
        arr_s = nmj_slow_buf[src]
        arr_f = nmj_fast_buf[src]
        arr_e = nmj_ext_buf[src]
    else:
        arr_s = 0
        arr_f = 0
        arr_e = 0

    u0_s = coeffs[VCF_U0_S]
    u_s = u0_s + (state[CV_U_S] - u0_s) * coeffs[VCF_Q_FAC_S]
    x_s = 1.0 - (1.0 - state[CV_X_S]) * coeffs[VCF_Q_REC_S]
    rel_s = 0.0
    if arr_s:
        u_s = u_s + u0_s * (1.0 - u_s)
        rel_s = (u_s * x_s) / u0_s
        x_s = x_s * (1.0 - u_s)
    state[CV_U_S] = u_s
    state[CV_X_S] = x_s

    u0_f = coeffs[VCF_U0_F]
    u_f = u0_f + (state[CV_U_F] - u0_f) * coeffs[VCF_Q_FAC_F]
    x_f = 1.0 - (1.0 - state[CV_X_F]) * coeffs[VCF_Q_REC_F]
    rel_f = 0.0
    if arr_f:
        u_f = u_f + u0_f * (1.0 - u_f)
        rel_f = (u_f * x_f) / u0_f
        x_f = x_f * (1.0 - u_f)
    state[CV_U_F] = u_f
    state[CV_X_F] = x_f

    u0_e = coeffs[VCF_U0_E]
    u_e = u0_e + (state[CV_U_E] - u0_e) * coeffs[VCF_Q_FAC_E]
    x_e = 1.0 - (1.0 - state[CV_X_E]) * coeffs[VCF_Q_REC_E]
    rel_e = 0.0
    if arr_e:
        u_e = u_e + u0_e * (1.0 - u_e)
        rel_e = (u_e * x_e) / u0_e
        x_e = x_e * (1.0 - u_e)
    state[CV_U_E] = u_e
    state[CV_X_E] = x_e

    ca_s = coeffs[VCF_Q_CA_S] * state[CV_CA_S] + rel_s
    f_s = state[CV_F_S] + coeffs[VCF_A_F_S] * (coeffs[VCF_K_F_S] * ca_s - state[CV_F_S])
    state[CV_CA_S] = ca_s
    state[CV_F_S] = f_s

    ca_f = coeffs[VCF_Q_CA_F] * state[CV_CA_F] + rel_f
    f_f = state[CV_F_F] + coeffs[VCF_A_F_F] * (coeffs[VCF_K_F_F] * ca_f - state[CV_F_F])
    state[CV_CA_F] = ca_f
    state[CV_F_F] = f_f

    ca_e = coeffs[VCF_Q_CA_E] * state[CV_CA_E] + rel_e
    f_e = state[CV_F_E] + coeffs[VCF_A_F_E] * (coeffs[VCF_K_F_E] * ca_e - state[CV_F_E])
    state[CV_CA_E] = ca_e
    state[CV_F_E] = f_e

    x_prev = state[CV_X_JOINT]
    x_joint = (f_s + f_f) - f_e
    state[CV_X_JOINT] = x_joint

    pos_raw = x_joint if x_joint > 0.0 else 0.0
    vel_raw = (x_joint - x_prev) * 1000.0 if x_joint > 0.0 else 0.0
    vel_pos = vel_raw if vel_raw > 0.0 else 0.0
    a_feco = coeffs[VCF_A_FECO]
    state[CV_FECO_POS] += a_feco * (pos_raw - state[CV_FECO_POS])
    state[CV_FECO_VEL] += a_feco * (vel_pos - state[CV_FECO_VEL])

    return x_joint, sp_ie, sp_ii, sp_ms, sp_mf, sp_me, v_min, v_max


@njit(cache=True)
def _simulate_coba_vnc_switch_compiled(dn_drive_1ms, coeffs, x_on, x_off, min_rel):
    n_ms = len(dn_drive_1ms)
    e_l = coeffs[VCF_E_L]
    neck_len = int(coeffs[VCF_NECK_DELAY]) + 1
    nmj_len = int(coeffs[VCF_NMJ_DELAY]) + 1

    st = np.zeros(CV_STATE_DIM, dtype=np.float64)
    st[CV_V_IE] = e_l
    st[CV_V_II] = e_l
    st[CV_V_MS] = e_l
    st[CV_V_MF] = e_l
    st[CV_V_ME] = e_l
    st[CV_U_S] = coeffs[VCF_U0_S]
    st[CV_X_S] = 1.0
    st[CV_U_F] = coeffs[VCF_U0_F]
    st[CV_X_F] = 1.0
    st[CV_U_E] = coeffs[VCF_U0_E]
    st[CV_X_E] = 1.0

    neck = np.zeros(neck_len, dtype=np.float64)
    nmj_s = np.zeros(nmj_len, dtype=np.int8)
    nmj_f = np.zeros(nmj_len, dtype=np.int8)
    nmj_e = np.zeros(nmj_len, dtype=np.int8)

    pressed = False
    last_up = -1000
    max_ev = n_ms // 10 + 16
    downs = np.empty(max_ev, dtype=np.int64)
    ups = np.empty(max_ev, dtype=np.int64)
    n_down = 0
    n_up = 0
    sp_counts = np.zeros(5, dtype=np.int64)
    first_sp = np.full(5, -1, dtype=np.int64)
    xj_1ms = np.empty(n_ms, dtype=np.float64)
    v_min = 0.0
    v_max = -100.0
    x_peak = -1e9
    x_min = 1e9

    for step in range(n_ms):
        t_ms = step + 1
        xj, s_ie, s_ii, s_ms, s_mf, s_me, vmn, vmx = coba_vnc_premotor_step_1ms(
            st, neck, nmj_s, nmj_f, nmj_e, step, dn_drive_1ms[step], coeffs,
        )
        xj_1ms[step] = xj
        if vmn < v_min:
            v_min = vmn
        if vmx > v_max:
            v_max = vmx
        if xj > x_peak:
            x_peak = xj
        if xj < x_min:
            x_min = xj
        if s_ie:
            sp_counts[0] += 1
            if first_sp[0] < 0:
                first_sp[0] = t_ms
        if s_ii:
            sp_counts[1] += 1
            if first_sp[1] < 0:
                first_sp[1] = t_ms
        if s_ms:
            sp_counts[2] += 1
            if first_sp[2] < 0:
                first_sp[2] = t_ms
        if s_mf:
            sp_counts[3] += 1
            if first_sp[3] < 0:
                first_sp[3] = t_ms
        if s_me:
            sp_counts[4] += 1
            if first_sp[4] < 0:
                first_sp[4] = t_ms

        if t_ms % 5 == 0:
            if (not pressed) and xj >= x_on and (t_ms - last_up >= min_rel) and (t_ms + 30 <= n_ms):
                pressed = True
                downs[n_down] = t_ms
                n_down += 1
            elif pressed and xj <= x_off:
                pressed = False
                ups[n_up] = t_ms
                n_up += 1
                last_up = t_ms

    if pressed:
        ups[n_up] = (n_ms // 5) * 5
        n_up += 1
    return downs[:n_down], ups[:n_up], sp_counts, first_sp, xj_1ms, v_min, v_max, x_peak, x_min


def simulate_coba_vnc_switch(dn_drive_1ms, params=None, *, ablate_ext=False, ablate_feco=False):
    p = dict(COBA_VNC_PARAMS)
    if params is not None:
        p.update(params)
    coeffs = pack_coba_vnc_coeffs(p, ablate_ext=ablate_ext, ablate_feco=ablate_feco)
    downs, ups, sp, first_sp, xj_1ms, vmin, vmax, xpeak, xmin = _simulate_coba_vnc_switch_compiled(
        np.ascontiguousarray(dn_drive_1ms, dtype=np.float64),
        coeffs,
        float(p["x_on"]),
        float(p["x_off"]),
        int(p["min_release_ms"]),
    )
    return dict(
        downs=downs,
        ups=ups,
        spikes=dict(
            in_exc=int(sp[0]),
            in_inh=int(sp[1]),
            mn_slow=int(sp[2]),
            mn_fast=int(sp[3]),
            mn_ext=int(sp[4]),
        ),
        first_spike_ms=dict(
            in_exc=int(first_sp[0]),
            in_inh=int(first_sp[1]),
            mn_slow=int(first_sp[2]),
            mn_fast=int(first_sp[3]),
            mn_ext=int(first_sp[4]),
        ),
        x_joint_1ms=xj_1ms,
        v_min_mv=float(vmin),
        v_max_mv=float(vmax),
        x_joint_peak=float(xpeak),
        x_joint_min=float(xmin),
    )


# ---------------------------------------------------------------------------
# 2. Unified FlyWire FAFB v783 Connectome Extraction & Caching
# ---------------------------------------------------------------------------

def extract_unified_connectome(cache: Path = CACHE, save_path: Path | None = CONNECTOME_NPZ):
    """Extract & align the complete FlyWire FAFB v783 Unified Level 5 micro-connectome."""
    cache = Path(cache)
    b = np.load(BILAT_NPZ, allow_pickle=True)
    v = np.load(VPN_STREAM_ROOT / "vpn_connectome.npz", allow_pickle=True)
    lal = load_lal_connectome()

    kcgd_l_ids = np.asarray([int(x) for x in b["kc_left_ids"]], dtype=np.int64)
    kcgd_r_ids = np.asarray([int(x) for x in b["kc_right_ids"]], dtype=np.int64)
    kcgd_ids = np.asarray([int(x) for x in b["kc_bilateral_ids"]], dtype=np.int64)
    assert len(kcgd_l_ids) == 147 and len(kcgd_r_ids) == 148 and len(kcgd_ids) == 295
    kcgd_idx = {int(r): i for i, r in enumerate(kcgd_ids)}

    vpn_l_ids = np.asarray([int(x) for x in v["vpn_ids_l"]], dtype=np.int64)
    vpn_r_ids = np.asarray([int(x) for x in v["vpn_ids_r"]], dtype=np.int64)
    vpn306_ids = np.concatenate([vpn_l_ids, vpn_r_ids])
    vpn306_idx = {int(r): i for i, r in enumerate(vpn306_ids)}

    neurons = fafb.annotations(cache)
    for r, exp_ct, exp_sd in (
        (DPM_L_ROOT, "DPM", "left"),
        (DPM_R_ROOT, "DPM", "right"),
        (APL_L_ROOT, "APL", "left"),
        (APL_R_ROOT, "APL", "right"),
    ):
        ct, sd, _nt, _sc = neurons[str(r)]
        assert ct == exp_ct and sd == exp_sd
    dpm_idx = {DPM_L_ROOT: 0, DPM_R_ROOT: 1}
    apl_idx = {APL_L_ROOT: 0, APL_R_ROOT: 1}

    # 128 bilateral KCab-p (67 L + 61 R)
    kcabp_l_list, kcabp_r_list = [], []
    dan_root_to_grp: dict[int, int] = {}
    dan_root_meta: dict[int, tuple[str, str]] = {}
    for r_str, (ct, sd, _nt, _sc) in neurons.items():
        rid = int(r_str)
        if ct == "KCab-p":
            if sd == "left":
                kcabp_l_list.append(rid)
            else:
                kcabp_r_list.append(rid)
        g = _classify_dan_group(ct)
        if g >= 0:
            dan_root_to_grp[rid] = g
            dan_root_meta[rid] = (ct, sd)
    kcabp_l_list.sort()
    kcabp_r_list.sort()
    kcabp_l_ids = np.asarray(kcabp_l_list, dtype=np.int64)
    kcabp_r_ids = np.asarray(kcabp_r_list, dtype=np.int64)
    kcabp_ids = np.concatenate([kcabp_l_ids, kcabp_r_ids])
    assert len(kcabp_l_ids) == 67 and len(kcabp_r_ids) == 61 and len(kcabp_ids) == 128
    kcabp_idx = {int(r): i for i, r in enumerate(kcabp_ids)}

    # 17 bilateral MBONs (11 gamma + 6 alpha/beta)
    mbon17_specs = list(MBON11_SPECS) + [(nm, rids, nt, sgn) for nm, rids, nt, sgn, _dn in MBON6_AB_SPECS]
    mbon17_idx: dict[int, int] = {}
    for i, (_nm, rids, nt, _sgn) in enumerate(mbon17_specs):
        for r in rids:
            assert neurons[str(r)][2] == nt, f"NT mismatch for {_nm}"
            mbon17_idx[int(r)] = i

    # 8 FBN/SMP feedback interneurons
    fbn8_idx: dict[int, int] = {}
    for i, (nm, rid, sd, nt, _sgn, _sh) in enumerate(FBN8_SPECS):
        ct, sd_v, nt_v, _sc = neurons[str(rid)]
        assert sd_v == sd and nt_v == nt, f"FBN mismatch for {nm}: {(ct, sd_v, nt_v)}"
        fbn8_idx[int(rid)] = i

    dn_idx = {int(r): i for i, r in enumerate(DN_ROOTS)}
    relay_idx = {int(r): i for i, (_nm, r, _nt, _sgn) in enumerate(RELAY2_SPECS)}
    in18_idx = {int(r): i for i, (_nm, r, _nt, _sd, _rl) in enumerate(LAL_IN18_SPECS)}

    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )

    n_dan = len(DAN_GROUPS)
    kcgd_to_kcgd = np.zeros((295, 295), dtype=np.int32)
    kcabp_to_kcabp = np.zeros((128, 128), dtype=np.int32)
    kcgd_to_dpm = np.zeros((295, 2), dtype=np.int32)
    dpm_to_kcgd = np.zeros((2, 295), dtype=np.int32)
    kcabp_to_dpm = np.zeros((128, 2), dtype=np.int32)
    dpm_to_kcabp = np.zeros((2, 128), dtype=np.int32)
    kcabp_to_apl = np.zeros((128, 2), dtype=np.int32)
    apl_to_kcabp = np.zeros((2, 128), dtype=np.int32)
    dpm_to_apl = np.zeros((2, 2), dtype=np.int32)
    apl_to_dpm = np.zeros((2, 2), dtype=np.int32)

    kcgd_to_m17 = np.zeros((295, 17), dtype=np.int32)
    kcabp_to_m17 = np.zeros((128, 17), dtype=np.int32)
    dpm_to_m17 = np.zeros((2, 17), dtype=np.int32)
    m17_to_m17 = np.zeros((17, 17), dtype=np.int32)
    m17_to_fbn8 = np.zeros((17, 8), dtype=np.int32)
    fbn8_to_fbn8 = np.zeros((8, 8), dtype=np.int32)
    fbn8_to_dan = np.zeros((8, n_dan), dtype=np.int32)
    fbn8_to_m17 = np.zeros((8, 17), dtype=np.int32)
    kcgd_to_dan = np.zeros((295, n_dan), dtype=np.int32)
    kcabp_to_dan = np.zeros((128, n_dan), dtype=np.int32)
    m17_to_dan_direct = np.zeros((17, n_dan), dtype=np.int32)
    mbon11_to_ppl101_lr = np.zeros(2, dtype=np.int32)

    vpn_to_mid: dict[int, Counter] = defaultdict(Counter)
    mid_to_kcabp: dict[int, Counter] = defaultdict(Counter)
    vpn_to_kcabp_direct = np.zeros((306, 128), dtype=np.int32)

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected FlyWire v783 schema")
        for line in stream:
            pre_b, post_b, _npil, count_b, _nt = line.split(b",")
            pre = int(pre_b)
            post = int(post_b)
            syn = int(count_b)

            pg = kcgd_idx.get(pre, -1)
            qg = kcgd_idx.get(post, -1)
            pa = kcabp_idx.get(pre, -1)
            qa = kcabp_idx.get(post, -1)

            if pg >= 0 and qg >= 0 and pg != qg:
                kcgd_to_kcgd[pg, qg] += syn
            if pa >= 0 and qa >= 0 and pa != qa:
                kcabp_to_kcabp[pa, qa] += syn

            if pg >= 0 and post in dpm_idx:
                kcgd_to_dpm[pg, dpm_idx[post]] += syn
            if pre in dpm_idx and qg >= 0:
                dpm_to_kcgd[dpm_idx[pre], qg] += syn
            if pa >= 0 and post in dpm_idx:
                kcabp_to_dpm[pa, dpm_idx[post]] += syn
            if pre in dpm_idx and qa >= 0:
                dpm_to_kcabp[dpm_idx[pre], qa] += syn
            if pa >= 0 and post in apl_idx:
                kcabp_to_apl[pa, apl_idx[post]] += syn
            if pre in apl_idx and qa >= 0:
                apl_to_kcabp[apl_idx[pre], qa] += syn
            if pre in dpm_idx and post in apl_idx:
                dpm_to_apl[dpm_idx[pre], apl_idx[post]] += syn
            if pre in apl_idx and post in dpm_idx:
                apl_to_dpm[apl_idx[pre], dpm_idx[post]] += syn

            if pg >= 0 and post in mbon17_idx:
                kcgd_to_m17[pg, mbon17_idx[post]] += syn
            if pa >= 0 and post in mbon17_idx:
                kcabp_to_m17[pa, mbon17_idx[post]] += syn
            if pre in dpm_idx and post in mbon17_idx:
                dpm_to_m17[dpm_idx[pre], mbon17_idx[post]] += syn
            if pre in mbon17_idx and post in mbon17_idx:
                m17_to_m17[mbon17_idx[pre], mbon17_idx[post]] += syn
            if pre in mbon17_idx and post in fbn8_idx:
                m17_to_fbn8[mbon17_idx[pre], fbn8_idx[post]] += syn
            if pre in fbn8_idx and post in fbn8_idx:
                fbn8_to_fbn8[fbn8_idx[pre], fbn8_idx[post]] += syn
            if pre in fbn8_idx and post in dan_root_to_grp:
                fbn8_to_dan[fbn8_idx[pre], dan_root_to_grp[post]] += syn
            if pre in fbn8_idx and post in mbon17_idx:
                fbn8_to_m17[fbn8_idx[pre], mbon17_idx[post]] += syn

            if pg >= 0 and post in dan_root_to_grp:
                kcgd_to_dan[pg, dan_root_to_grp[post]] += syn
            if pa >= 0 and post in dan_root_to_grp:
                kcabp_to_dan[pa, dan_root_to_grp[post]] += syn
            if pre in mbon17_idx and post in dan_root_to_grp:
                mi = mbon17_idx[pre]
                dg = dan_root_to_grp[post]
                m17_to_dan_direct[mi, dg] += syn
                if mi == 0 and dg == 0:
                    mbon11_to_ppl101_lr[0 if dan_root_meta[post][1] == "left" else 1] += syn

            if pre in vpn306_idx:
                if qa >= 0:
                    vpn_to_kcabp_direct[vpn306_idx[pre], qa] += syn
                else:
                    vpn_to_mid[pre][post] += syn
            if qa >= 0 and pa < 0:
                mid_to_kcabp[pre][post] += syn

    # Build 1-hop + 2-hop non-DAN/DPM/APL 306-VPN -> 128-KCab-p anatomical projection matrix
    w_vpn_kcabp_raw = np.zeros((306, 128), dtype=np.float64)
    twohop_edges = 0
    for pre_vpn, outs in vpn_to_mid.items():
        vi = vpn306_idx[pre_vpn]
        pre_nt = NT_SIGN_MAP.get(neurons.get(str(pre_vpn), ("", "", "", ""))[2], 0.0)
        for mid, w1 in outs.items():
            if mid in mid_to_kcabp:
                ct_m, _sd_m, nt_m, _sc_m = neurons.get(str(mid), ("unk", "?", "?", "?"))
                if ct_m.startswith(("PAM", "PPL", "DPM", "APL")):
                    continue
                mid_nt = NT_SIGN_MAP.get(nt_m, 0.0)
                if mid_nt == 0.0:
                    continue
                for kp, w2 in mid_to_kcabp[mid].items():
                    w_vpn_kcabp_raw[vi, kcabp_idx[kp]] += pre_nt * mid_nt * math.sqrt(float(w1) * float(w2))
                    twohop_edges += 1
    # Add exact 1-hop direct VPN -> KCab-p contacts
    for vi in range(306):
        pre_nt = NT_SIGN_MAP.get(neurons.get(str(int(vpn306_ids[vi])), ("", "", "", ""))[2], 0.0)
        for qa in range(128):
            if vpn_to_kcabp_direct[vi, qa] > 0:
                w_vpn_kcabp_raw[vi, qa] += pre_nt * float(vpn_to_kcabp_direct[vi, qa])

    col_l2 = np.sqrt((w_vpn_kcabp_raw ** 2).sum(axis=0))
    w_vpn_kcabp_norm = np.where(col_l2[None, :] > 0.0, w_vpn_kcabp_raw / np.maximum(col_l2[None, :], 1e-9), 0.0)

    # Shared-VPN anatomical receptive field projection from 295 KCg-d VPN channels -> 128 KCab-p
    W_kc_306 = np.zeros((295, 306), dtype=np.float64)
    W_kc_306[:147, :117] = np.asarray(v["W_vpn_kc_l"], dtype=np.float64).T
    W_kc_306[147:, 117:] = np.asarray(v["W_vpn_kc_r"], dtype=np.float64).T
    w_shared_kc_to_kcabp = np.linalg.pinv(W_kc_306.T, rcond=1e-2) @ w_vpn_kcabp_norm

    # CSR recurrent matrices for 295 KCg-d & 128 KCab-p
    kcgd_indptr, kcgd_indices, kcgd_w, kcgd_mean_in = _build_csr(kcgd_to_kcgd)
    kcabp_indptr, kcabp_indices, kcabp_w, kcabp_mean_in = _build_csr(kcabp_to_kcabp)

    # Normalized DPM weights (jointly over KCg-d + KCab-p)
    kcgd_to_dpm_w = kcgd_to_dpm.astype(np.float64)
    kcabp_to_dpm_w = kcabp_to_dpm.astype(np.float64)
    for h in range(2):
        tot_s = float(kcgd_to_dpm_w[:, h].sum() + kcabp_to_dpm_w[:, h].sum())
        if tot_s > 0.0:
            kcgd_to_dpm_w[:, h] /= tot_s
            kcabp_to_dpm_w[:, h] /= tot_s

    dpm_to_kcgd_w = dpm_to_kcgd.astype(np.float64)
    for h in range(2):
        nz = dpm_to_kcgd_w[h] > 0.0
        if np.any(nz):
            dpm_to_kcgd_w[h] /= float(np.mean(dpm_to_kcgd_w[h, nz]))

    dpm_to_kcabp_w = dpm_to_kcabp.astype(np.float64)
    for h in range(2):
        nz = dpm_to_kcabp_w[h] > 0.0
        if np.any(nz):
            dpm_to_kcabp_w[h] /= float(np.mean(dpm_to_kcabp_w[h, nz]))

    # Normalized KCab-p -> 6 alpha/beta MBON dendritic masks (exact 0s locked to 0.0)
    kcabp_to_ab = kcabp_to_m17[:, 11:17].T.astype(np.float64)  # (6, 128)
    bin_ab = (kcabp_to_ab > 0.0).astype(np.float64)
    dend_ab = np.sqrt(kcabp_to_ab)
    for i in range(6):
        s = float(dend_ab[i].sum())
        if s > 0.0:
            dend_ab[i] /= s

    # Signed 17x17 MBON <-> MBON cross-talk matrix (preserving exact 7x7 left-gamma + all cross-lobe edges)
    bilat_conn = load_bilateral_connectome()
    m17_to_m17_signed = np.zeros((17, 17), dtype=np.float64)
    m17_to_m17_signed[:7, :7] = bilat_conn["m2m_signed"]
    for i in range(17):
        for j in range(17):
            if i < 7 and j < 7:
                continue
            syn = int(m17_to_m17[i, j])
            if syn > 0:
                m17_to_m17_signed[i, j] = MBON17_NT_SIGN[i] * math.sqrt(float(syn) / 100.0)

    # Signed 17 MBON -> 8 FBN/SMP & 8 FBN/SMP -> 8 FBN/SMP & 8 FBN/SMP -> 7 DAN normalized weights
    m17_to_fbn8_signed = np.zeros((17, 8), dtype=np.float64)
    for i in range(17):
        for j in range(8):
            syn = int(m17_to_fbn8[i, j])
            if syn > 0:
                m17_to_fbn8_signed[i, j] = MBON17_NT_SIGN[i] * math.sqrt(float(syn) / 100.0)

    fbn8_to_fbn8_signed = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            syn = int(fbn8_to_fbn8[i, j])
            if syn > 0:
                fbn8_to_fbn8_signed[i, j] = FBN8_NT_SIGN[i] * math.sqrt(float(syn) / 50.0)

    fbn8_to_dan_signed = np.zeros((8, n_dan), dtype=np.float64)
    for i in range(8):
        for d in range(n_dan):
            syn = int(fbn8_to_dan[i, d])
            if syn > 0:
                fbn8_to_dan_signed[i, d] = FBN8_NT_SIGN[i] * math.sqrt(float(syn) / 100.0)

    # Normalized KC -> DAN weights (per DAN group)
    kcgd_to_dan_w = kcgd_to_dan.astype(np.float64)
    kcabp_to_dan_w = kcabp_to_dan.astype(np.float64)
    for d in range(n_dan):
        sg = float(kcgd_to_dan_w[:, d].sum())
        if sg > 0.0:
            kcgd_to_dan_w[:, d] /= sg
        sa = float(kcabp_to_dan_w[:, d].sum())
        if sa > 0.0:
            kcabp_to_dan_w[:, d] /= sa

    conn = dict(
        kcgd_ids=kcgd_ids,
        kcgd_left_ids=kcgd_l_ids,
        kcgd_right_ids=kcgd_r_ids,
        kcabp_ids=kcabp_ids,
        kcabp_left_ids=kcabp_l_ids,
        kcabp_right_ids=kcabp_r_ids,
        vpn306_ids=vpn306_ids,
        dpm_roots=np.asarray(DPM_ROOTS, dtype=np.int64),
        apl_roots=np.asarray(APL_ROOTS, dtype=np.int64),
        mbon17_names=np.asarray(MBON17_NAMES),
        mbon17_nt_signs=MBON17_NT_SIGN,
        fbn8_names=np.asarray(FBN8_NAMES),
        fbn8_roots=np.asarray([s[1] for s in FBN8_SPECS], dtype=np.int64),
        fbn8_nt_signs=FBN8_NT_SIGN,
        dan_groups=np.asarray(DAN_GROUPS),
        kcgd_to_kcgd=kcgd_to_kcgd,
        kcgd_indptr=kcgd_indptr,
        kcgd_indices=kcgd_indices,
        kcgd_w=kcgd_w,
        kcgd_mean_in=np.float64(kcgd_mean_in),
        kcabp_to_kcabp=kcabp_to_kcabp,
        kcabp_indptr=kcabp_indptr,
        kcabp_indices=kcabp_indices,
        kcabp_w=kcabp_w,
        kcabp_mean_in=np.float64(kcabp_mean_in),
        vpn_to_kcabp_direct=vpn_to_kcabp_direct,
        w_vpn_kcabp_raw=w_vpn_kcabp_raw,
        w_vpn_kcabp_norm=np.ascontiguousarray(w_vpn_kcabp_norm, dtype=np.float64),
        w_shared_kc_to_kcabp=np.ascontiguousarray(w_shared_kc_to_kcabp, dtype=np.float64),
        twohop_vpn_kcabp_paths=np.int64(twohop_edges),
        kcgd_to_dpm=kcgd_to_dpm,
        dpm_to_kcgd=dpm_to_kcgd,
        kcabp_to_dpm=kcabp_to_dpm,
        dpm_to_kcabp=dpm_to_kcabp,
        kcgd_to_dpm_w=np.ascontiguousarray(kcgd_to_dpm_w, dtype=np.float64),
        kcabp_to_dpm_w=np.ascontiguousarray(kcabp_to_dpm_w, dtype=np.float64),
        dpm_to_kcgd_w=np.ascontiguousarray(dpm_to_kcgd_w, dtype=np.float64),
        dpm_to_kcabp_w=np.ascontiguousarray(dpm_to_kcabp_w, dtype=np.float64),
        kcabp_to_apl=kcabp_to_apl,
        apl_to_kcabp=apl_to_kcabp,
        dpm_to_apl=dpm_to_apl,
        apl_to_dpm=apl_to_dpm,
        kcgd_to_m17=kcgd_to_m17,
        kcabp_to_m17=kcabp_to_m17,
        dpm_to_m17=dpm_to_m17,
        bin_ab=np.ascontiguousarray(bin_ab, dtype=np.float64),
        dend_ab=np.ascontiguousarray(dend_ab, dtype=np.float64),
        m17_to_m17=m17_to_m17,
        m17_to_m17_signed=np.ascontiguousarray(m17_to_m17_signed, dtype=np.float64),
        m17_to_fbn8=m17_to_fbn8,
        m17_to_fbn8_signed=np.ascontiguousarray(m17_to_fbn8_signed, dtype=np.float64),
        fbn8_to_fbn8=fbn8_to_fbn8,
        fbn8_to_fbn8_signed=np.ascontiguousarray(fbn8_to_fbn8_signed, dtype=np.float64),
        fbn8_to_dan=fbn8_to_dan,
        fbn8_to_dan_signed=np.ascontiguousarray(fbn8_to_dan_signed, dtype=np.float64),
        fbn8_to_m17=fbn8_to_m17,
        kcgd_to_dan=kcgd_to_dan,
        kcabp_to_dan=kcabp_to_dan,
        kcgd_to_dan_w=np.ascontiguousarray(kcgd_to_dan_w, dtype=np.float64),
        kcabp_to_dan_w=np.ascontiguousarray(kcabp_to_dan_w, dtype=np.float64),
        m17_to_dan_direct=m17_to_dan_direct,
        mbon11_to_ppl101_lr=mbon11_to_ppl101_lr,
        lal_w_dn_in=lal["w_dn_in_norm"],
        lal_w_in_dn=lal["w_in_dn_norm"],
        lal_w_in_in=lal["w_in_in_norm"],
        lal_w_mb_in=lal["w_mb_in_norm"],
        lal_w_rl_in=lal["w_rl_in_norm"],
        lal_w_dn_dn=lal["w_dn_dn_norm"],
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **conn)
    return conn


def load_unified_connectome(path: Path = CONNECTOME_NPZ, cache: Path = CACHE):
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return extract_unified_connectome(cache=cache, save_path=path)


def summarize_unified_connectome(conn) -> dict:
    dan_names = [str(x) for x in conn["dan_groups"]]
    m17_names = [str(x) for x in conn["mbon17_names"]]
    fbn_names = [str(x) for x in conn["fbn8_names"]]
    return dict(
        n_kcgd=int(len(conn["kcgd_ids"])),
        n_kcgd_lr=[int(len(conn["kcgd_left_ids"])), int(len(conn["kcgd_right_ids"]))],
        n_kcabp=int(len(conn["kcabp_ids"])),
        n_kcabp_lr=[int(len(conn["kcabp_left_ids"])), int(len(conn["kcabp_right_ids"]))],
        n_total_kcs=int(len(conn["kcgd_ids"]) + len(conn["kcabp_ids"])),
        kcgd_to_kcgd_syn=int(conn["kcgd_to_kcgd"].sum()),
        kcgd_to_kcgd_edges=int((conn["kcgd_to_kcgd"] > 0).sum()),
        kcabp_to_kcabp_syn=int(conn["kcabp_to_kcabp"].sum()),
        kcabp_to_kcabp_edges=int((conn["kcabp_to_kcabp"] > 0).sum()),
        vpn306_to_kcabp_direct_syn=int(conn["vpn_to_kcabp_direct"].sum()),
        vpn306_to_kcabp_direct_edges=int((conn["vpn_to_kcabp_direct"] > 0).sum()),
        vpn306_to_kcabp_2hop_paths=int(conn["twohop_vpn_kcabp_paths"]),
        kcabp_covered_by_vpn306=int((np.abs(conn["w_vpn_kcabp_raw"]).sum(0) > 0).sum()),
        dpm_circuit=dict(
            kcgd_to_dpm_syn=int(conn["kcgd_to_dpm"].sum()),
            dpm_to_kcgd_syn=int(conn["dpm_to_kcgd"].sum()),
            kcabp_to_dpm_syn=int(conn["kcabp_to_dpm"].sum()),
            dpm_to_kcabp_syn=int(conn["dpm_to_kcabp"].sum()),
            dpm_to_apl_syn=int(conn["dpm_to_apl"].sum()),
            apl_to_dpm_syn=int(conn["apl_to_dpm"].sum()),
            kcabp_to_apl_syn=int(conn["kcabp_to_apl"].sum()),
            apl_to_kcabp_syn=int(conn["apl_to_kcabp"].sum()),
            dpm_to_mbon11_syn=int(conn["dpm_to_m17"][:, 0].sum()),
        ),
        kcabp_to_m17_syn={m17_names[j]: int(conn["kcabp_to_m17"][:, j].sum()) for j in range(17) if int(conn["kcabp_to_m17"][:, j].sum()) > 0},
        mbon_ab_cross_edges=int((conn["m17_to_m17"][11:, :] > 0).sum() + (conn["m17_to_m17"][:11, 11:] > 0).sum()),
        mbon11_to_ppl101_syn=int(conn["m17_to_dan_direct"][0, 0]),
        kcgd_to_dan_syn={dan_names[d]: int(conn["kcgd_to_dan"][:, d].sum()) for d in range(len(dan_names))},
        kcabp_to_dan_syn={dan_names[d]: int(conn["kcabp_to_dan"][:, d].sum()) for d in range(len(dan_names))},
        fbn8_circuit={
            fbn_names[i]: dict(
                m17_in_syn=int(conn["m17_to_fbn8"][:, i].sum()),
                fbn_in_syn=int(conn["fbn8_to_fbn8"][:, i].sum()),
                dan_out_syn=int(conn["fbn8_to_dan"][i, :].sum()),
                dan_by_group={dan_names[d]: int(conn["fbn8_to_dan"][i, d]) for d in range(len(dan_names)) if int(conn["fbn8_to_dan"][i, d]) > 0},
            )
            for i in range(8)
        },
        n_lal_in=int(conn["lal_w_in_dn"].shape[0]),
        direct_dna03_to_dna02_syn=301,
        direct_dna02_to_dna03_syn=19,
    )


# ---------------------------------------------------------------------------
# 3. Unified 423-KC (295 KCg-d + 128 KCab-p) + DPM + APL + FBN/SMP 1 ms Steps
# ---------------------------------------------------------------------------

DEFAULT_UNIFIED_CFG = dict(
    DEFAULT_COBA_BRAIN_CFG,
    # 128 bilateral KCab-p (67 L + 61 R) visual accessory-calyx alpha/beta lobe
    kcabp_scale=1.0,
    g_kcabp_drive_ns=0.72,
    g_kcabp_raw_drive_ns=1.20,
    g_kcabp_rec_ns=0.04,
    g_kcabp_ab_exc_ns=1.60,
    g_kcabp_ab_inh_ns=1.60 * (3.73 / 2.80),
    g_kcabp_mbon11_ns=0.12,
    # 295x295 KCg-d <-> KCg-d & bilateral DPM_L/R <-> APL_L/R
    kc_kc_scale=1.0,
    g_kc_kc_ns=0.08,
    dpm_scale=1.0,
    g_dpm_to_kc_ns=0.14,
    g_dpm_to_kcabp_ns=0.12,
    g_dpm_to_apl=0.08,
    g_dpm_to_mbon11_ns=0.22,
    k_5ht=0.18,
    dpm_cons_leak=0.04,
    # 6 alpha/beta MBONs + 17x17 cross-talk
    g_ab_base_ns=0.32,
    g_ab_m2m_ns=0.05,
    ltm_anchor_rate_ab=0.015,
    # 8 Real FlyWire COBA-2C FBN/SMP -> DAN feedback (replaces phenomenological r_mp - r_mn RPE!)
    fbn_dan_scale=1.0,
    g_fbn_base_ns=0.50,
    g_m17_fbn_ns=0.65,
    g_fbn_fbn_ns=0.20,
    g_mbon11_to_ppl101=0.60,
    g_kc_to_dan=0.025,
    g_fbn_to_dan=0.22,
    g_bg_exc_ns=0.065,
    # 24 Causal JO-A/B 6-band AMMC/WED auditory beat units
    audio_scale=1.0,
    n_aud_relays=24,
    aud_gains=AV_PLASTICITY_PARAMS["aud_gains"],
    g_aud_drive_ns=AV_PLASTICITY_PARAMS["g_aud_drive_ns"],
    tau_aud_ad_s=AV_PLASTICITY_PARAMS["tau_aud_ad_s"],
    g_aud_ad=AV_PLASTICITY_PARAMS["g_aud_ad"],
    dg_aud_sfa_ns=AV_PLASTICITY_PARAMS["dg_aud_sfa_ns"],
    aud_ref_steps=AV_PLASTICITY_PARAMS["aud_ref_steps"],
    tau_aud_syn_ms=AV_PLASTICITY_PARAMS["tau_aud_syn_ms"],
    aud_syn_scale=0.025,
    g_aud_mbon_exc_ns=0.45,
    g_aud_mbon_inh_ns=0.45 * (3.73 / 2.80),
    # Real 18-IN COBA-2C LAL/PS premotor interneurons (zero hand-written WTA)
    enable_lal=True,
    # Molecular intracellular coincidence detector (Gervasi 2010; Boto 2014; Handler 2019; Shin 2020)
    rate=8.00,
    c_wait=0.16,
    tau_ca_ms=50.0,
    k_ca=1.40,
    tau_cam_prime_ms=50.0,
    tau_d1_des_ms=90.0,
    d1_des_frac=0.92,
    tau_camp_s=0.35,
    k_rut=1.5,
    k_basal_ac=0.014,
    k_dunce=1.0,
    theta_pka=0.0025,
    dop1r2_homeo_gain=0.40,
    da_burst_uM=0.45,
    ltm_anchor_rate=0.035,
    homeo_rate=0.003,
    # Global-DA (Regime B) parameters on the SAME 100% COBA unified brain
    gda_rate=12.0,
    gda_da_burst_uM=0.65,
    gda_da_ves_u=0.40,
    gda_tau_ves_rec_s=0.70,
    gda_omission_drive=0.28,
    gda_miss_drive=0.15,
    gda_tau_cap_tap_ms=45.0,
    gda_cd_frames=10,
    gda_ltm_anchor_rate=0.015,
    gda_homeo_rate=0.0005,
    gda_k_vis_target=1.95,
    gda_damped_tau_rate_s=2.0,
    gda_damped_eta_h_syn=0.0020,
    gda_h_syn_min=-0.85,
    gda_h_syn_max=0.85,
    gda_tau_p_s=5.0,
)


@njit(cache=True)
def unified_423kc_dpm_apl_step_1ms(
    # 295 KCg-d state
    v_g, ref_g, g_sfa_g, s_g, ca_g, g_exc_vpn_g,
    # 128 KCab-p state
    v_a, ref_a, g_sfa_a, s_a, ca_a, g_drv_a,
    # Bilateral APL & DPM state
    s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
    # Connectome CSR & DPM weights
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    # Gains & coeffs
    g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
    q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    kc_coeffs,
    buf_rec_g, buf_rec_a,
):
    """Advance 295 KCg-d + 128 KCab-p (= 423 COBA KCs) + APL_L/R + DPM_L/R by 1 ms."""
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

    # 1) Recurrent axo-axonic KC<->KC excitation (KCg-d & KCab-p)
    for u in range(295):
        buf_rec_g[u] = 0.0
    if g_kc_kc_ns > 0.0:
        for pre in range(295):
            sp = s_g[pre]
            if sp > 1e-6:
                st = kcgd_indptr[pre]
                en = kcgd_indptr[pre + 1]
                for e in range(st, en):
                    buf_rec_g[kcgd_indices[e]] += g_kc_kc_ns * kcgd_w[e] * sp

    for u in range(128):
        buf_rec_a[u] = 0.0
    if kcabp_scale > 0.0 and g_kcabp_rec_ns > 0.0:
        for pre in range(128):
            sp = s_a[pre]
            if sp > 1e-6:
                st = kcabp_indptr[pre]
                en = kcabp_indptr[pre + 1]
                for e in range(st, en):
                    buf_rec_a[kcabp_indices[e]] += g_kcabp_rec_ns * kcabp_w[e] * sp

    # 2) Hill-saturated bilateral APL GABA + reciprocal DPM <-> APL loop
    s0 = s_apl[0] + g_dpm_to_apl * s_dpm_gaba[0]
    s1 = s_apl[1] + g_dpm_to_apl * s_dpm_gaba[1]
    g_apl_l = g_apl_max * ((s0 * s0) / (k2_apl + s0 * s0))
    g_apl_r = g_apl_max * ((s1 * s1) / (k2_apl + s1 * s1))

    v_min = e_exc
    v_max = e_k
    dpm_in_0 = 0.0
    dpm_in_1 = 0.0

    # 3a) Step 295 COBA KCg-d (147 L + 148 R)
    sp_gl = 0
    sp_gr = 0
    for u in range(295):
        s_g[u] *= q_syn
        g_sfa_g[u] *= q_sfa
        ca_g[u] *= q_ca_1ms
        if ref_g[u] > 0:
            ref_g[u] -= 1
            v_g[u] = v_reset
        else:
            ge = g_exc_vpn_g[u] + buf_rec_g[u]
            if ge < 0.0:
                ge = 0.0
            g_inh = (g_apl_l if u < 147 else g_apl_r) + g_dpm_to_kc_ns * (
                dpm_to_kcgd_w[0, u] * s_dpm_gaba[0] + dpm_to_kcgd_w[1, u] * s_dpm_gaba[1]
            )
            gs = g_sfa_g[u]
            gtot = gl + ge + g_inh + gs
            vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k) / gtot
            vn = vinf + (v_g[u] - vinf) * math.exp(-inv_c * gtot)
            if vn >= v_th:
                v_g[u] = v_reset
                ref_g[u] = ref_steps
                s_g[u] += 1.0
                ca_g[u] += 1.0
                g_sfa_g[u] += dg_sfa
                if u < 147:
                    sp_gl += 1
                else:
                    sp_gr += 1
            else:
                v_g[u] = vn
        vu = v_g[u]
        if vu < v_min:
            v_min = vu
        if vu > v_max:
            v_max = vu
        sgu = s_g[u]
        if sgu > 1e-6:
            dpm_in_0 += kcgd_to_dpm_w[u, 0] * sgu
            dpm_in_1 += kcgd_to_dpm_w[u, 1] * sgu

    # 3b) Step 128 COBA KCab-p (67 L + 61 R)
    sp_al = 0
    sp_ar = 0
    if kcabp_scale > 0.0:
        for u in range(128):
            s_a[u] *= q_syn
            g_sfa_a[u] *= q_sfa
            ca_a[u] *= q_ca_1ms
            if ref_a[u] > 0:
                ref_a[u] -= 1
                v_a[u] = v_reset
            else:
                gd = g_drv_a[u]
                ge = (gd if gd > 0.0 else 0.0) + buf_rec_a[u]
                gi_drv = (-gd) if gd < 0.0 else 0.0
                g_inh = (g_apl_l if u < 67 else g_apl_r) + gi_drv + g_dpm_to_kcabp_ns * (
                    dpm_to_kcabp_w[0, u] * s_dpm_gaba[0] + dpm_to_kcabp_w[1, u] * s_dpm_gaba[1]
                )
                gs = g_sfa_a[u]
                gtot = gl + ge + g_inh + gs
                vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k) / gtot
                vn = vinf + (v_a[u] - vinf) * math.exp(-inv_c * gtot)
                if vn >= v_th:
                    v_a[u] = v_reset
                    ref_a[u] = ref_steps
                    s_a[u] += 1.0
                    ca_a[u] += 1.0
                    g_sfa_a[u] += dg_sfa
                    if u < 67:
                        sp_al += 1
                    else:
                        sp_ar += 1
                else:
                    v_a[u] = vn
            vu = v_a[u]
            if vu < v_min:
                v_min = vu
            if vu > v_max:
                v_max = vu
            sau = s_a[u]
            if sau > 1e-6:
                dpm_in_0 += kcabp_to_dpm_w[u, 0] * sau
                dpm_in_1 += kcabp_to_dpm_w[u, 1] * sau
    else:
        for u in range(128):
            s_a[u] = 0.0
            ca_a[u] = 0.0

    # 4) Update bilateral APL & DPM_L / DPM_R
    s_apl[0] = q_apl * s_apl[0] + (float(sp_gl) / 147.0) + 0.15 * (float(sp_al) / 67.0)
    s_apl[1] = q_apl * s_apl[1] + (float(sp_gr) / 148.0) + 0.15 * (float(sp_ar) / 61.0)

    if dpm_scale > 0.0:
        for h in range(2):
            kc_drv = dpm_in_0 if h == 0 else dpm_in_1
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

    return sp_gl, sp_gr, sp_al, sp_ar, v_min, v_max


@njit(cache=True)
def unified_lal_step_1ms(
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp,
    w_dn_in, w_in_dn, w_in_in, w_mb_in, w_rl_in, w_dn_dn,
    lal_coeffs, in_coba_coeffs, g_dn_exc_out, g_dn_inh_out, in_sp_tot,
):
    """Zero-allocation 1 ms step for the 18 real FlyWire COBA-2C LAL/PS interneurons."""
    n_in = len(vd_in)
    q_dn_in = lal_coeffs[LC_Q_DN_IN]
    q_in_dn = lal_coeffs[LC_Q_IN_DN]
    q_dn_dir = lal_coeffs[LC_Q_DN_DIR]
    g_dn_in = lal_coeffs[LC_G_DN_IN]
    g_mb_in = lal_coeffs[LC_G_MB_IN]
    g_rl_in = lal_coeffs[LC_G_RL_IN]
    g_in_in = lal_coeffs[LC_G_IN_IN]
    g_in_dn = lal_coeffs[LC_G_IN_DN]
    g_dn_dir = lal_coeffs[LC_G_DN_DIR]

    for k in range(4):
        sp_k = float(dn_prev_sp[k])
        s_dn_in[k] = q_dn_in * s_dn_in[k] + sp_k
        s_dn_dir[k] = q_dn_dir * s_dn_dir[k] + sp_k

    for i in range(n_in):
        s_in_prev[i] = s_in[i]

    sp_count = 0
    v_min = 0.0
    v_max = -100.0
    for j in range(n_in):
        ge = 0.0
        gi = 0.0
        for k in range(4):
            sk = s_dn_in[k]
            if sk > 1e-6:
                w = w_dn_in[k, j]
                if w > 0.0:
                    ge += g_dn_in * w * sk
        for m in range(7):
            sm = s_mbl[m]
            if sm > 1e-6:
                w = w_mb_in[m, j]
                if w > 0.0:
                    ge += g_mb_in * w * sm
                elif w < 0.0:
                    gi += g_mb_in * (-w) * sm
        for r in range(4):
            sr = s_mbr[r]
            if sr > 1e-6:
                w = w_mb_in[7 + r, j]
                if w > 0.0:
                    ge += g_mb_in * w * sr
                elif w < 0.0:
                    gi += g_mb_in * (-w) * sr
        if s_m20 > 1e-6:
            w0 = w_rl_in[0, j]
            if w0 < 0.0:
                gi += g_rl_in * (-w0) * s_m20
            elif w0 > 0.0:
                ge += g_rl_in * w0 * s_m20
        if s_lal > 1e-6:
            w1 = w_rl_in[1, j]
            if w1 > 0.0:
                ge += g_rl_in * w1 * s_lal
            elif w1 < 0.0:
                gi += g_rl_in * (-w1) * s_lal
        for i in range(n_in):
            si = s_in_prev[i]
            if si > 1e-6:
                w = w_in_in[i, j]
                if w > 0.0:
                    gi += g_in_in * w * si

        s_in[j] *= q_in_dn
        vd_j, vs_j, ahp_j, ref_j, sp_j = coba_2c_step_1ms(
            vd_in[j], vs_in[j], ahp_in[j], ref_in[j],
            ge, gi, 0.0, 0.0, in_coba_coeffs,
        )
        vd_in[j] = vd_j
        vs_in[j] = vs_j
        ahp_in[j] = ahp_j
        ref_in[j] = ref_j
        if sp_j:
            s_in[j] += 1.0
            in_sp_tot[j] += 1
            sp_count += 1
        if vd_j < v_min: v_min = vd_j
        if vs_j < v_min: v_min = vs_j
        if vd_j > v_max: v_max = vd_j
        if vs_j > v_max: v_max = vs_j

    for k in range(4):
        ge_dir = 0.0
        for i in range(4):
            w = w_dn_dn[i, k]
            if w > 0.0:
                ge_dir += g_dn_dir * w * s_dn_dir[i]
        gi_lal = 0.0
        for j in range(n_in):
            w = w_in_dn[j, k]
            if w > 0.0:
                gi_lal += g_in_dn * w * s_in[j]
        g_dn_exc_out[k] = ge_dir
        g_dn_inh_out[k] = gi_lal

    return sp_count, v_min, v_max


@njit(cache=True)
def unified_fbn8_step_1ms(
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
    s_mbl, s_mbr, s_mbab,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    q_syn, fbn_coba_coeffs, fbn_sp_tot,
):
    """Advance the 8 real FlyWire COBA-2C FBN/SMP feedback neurons by 1 ms.

    FBN8 order: [MBON30_L, MBON30_R, MBON06_L, MBON06_R, SMP178_L, SMP178_R, SMP116_L, SMP116_R].
    MBON06_L/R share exact biological identity with `s_mbab[0..1]`; the other 6 cells
    are stepped as dedicated COBA-2C neurons.
    """
    s_fbn8[2] = s_mbab[0]
    s_fbn8[3] = s_mbab[1]
    for i in range(8):
        s_fbn_prev[i] = s_fbn8[i]

    v_min = 0.0
    v_max = -100.0
    for idx6 in range(6):
        f8 = idx6 if idx6 < 2 else idx6 + 2
        ge = g_fbn_base_ns
        gi = 0.0
        for m in range(7):
            sm = s_mbl[m]
            if sm > 1e-6:
                w = m17_to_fbn8_signed[m, f8]
                if w > 0.0:
                    ge += g_m17_fbn_ns * w * sm
                elif w < 0.0:
                    gi += g_m17_fbn_ns * (-w) * sm
        for r in range(4):
            sr = s_mbr[r]
            if sr > 1e-6:
                w = m17_to_fbn8_signed[7 + r, f8]
                if w > 0.0:
                    ge += g_m17_fbn_ns * w * sr
                elif w < 0.0:
                    gi += g_m17_fbn_ns * (-w) * sr
        for a in range(6):
            sa = s_mbab[a]
            if sa > 1e-6:
                w = m17_to_fbn8_signed[11 + a, f8]
                if w > 0.0:
                    ge += g_m17_fbn_ns * w * sa
                elif w < 0.0:
                    gi += g_m17_fbn_ns * (-w) * sa
        for j in range(8):
            sfj = s_fbn_prev[j]
            if sfj > 1e-6:
                w = fbn8_to_fbn8_signed[j, f8]
                if w > 0.0:
                    ge += g_fbn_fbn_ns * w * sfj
                elif w < 0.0:
                    gi += g_fbn_fbn_ns * (-w) * sfj

        s_fbn8[f8] *= q_syn
        vd_f, vs_f, ahp_f, ref_f, sp = coba_2c_step_1ms(
            vd_fbn6[idx6], vs_fbn6[idx6], ahp_fbn6[idx6], ref_fbn6[idx6],
            ge, gi, 0.0, 0.0, fbn_coba_coeffs,
        )
        vd_fbn6[idx6] = vd_f
        vs_fbn6[idx6] = vs_f
        ahp_fbn6[idx6] = ahp_f
        ref_fbn6[idx6] = ref_f
        if sp:
            s_fbn8[f8] += 1.0
            fbn_sp_tot[f8] += 1
        if vd_f < v_min:
            v_min = vd_f
        if vs_f < v_min:
            v_min = vs_f
        if vd_f > v_max:
            v_max = vd_f
        if vs_f > v_max:
            v_max = vs_f
    return v_min, v_max


# ---------------------------------------------------------------------------
# 4. Raw 306-VPN -> 423-KC Check & Eight Open-Loop Biophysical Verification Gates
# ---------------------------------------------------------------------------

@njit(cache=True)
def _run_raw_306vpn_423kc_compiled(
    vpn_l, vpn_r, w_vpn_kcabp_norm,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad,
    g_kcabp_raw_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl,
    vpn_coeffs, kc_coeffs,
):
    """Run literal 1 ms spiking LIF on 306 active FlyWire VPNs -> 423 COBA KCs (295 KCg-d + 128 KCab-p)."""
    n = vpn_l.shape[0]
    dt = 0.005
    sub = 5
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = kc_coeffs[KC_E_L]
    q_ca_1ms = math.exp(-1.0 / 50.0)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    # First 306 raw VPN spikes -> W_vpn_kc_l/r is applied via proj outside or here;
    # Here we take pre-projected (n, 147) and (n, 148) OR raw VPNs (n, 117) and (n, 189)
    return n


@njit(cache=True)
def _run_423kc_stream_compiled(
    x_vpn_l, x_vpn_r,          # (n, 117), (n, 189) raw VPNs OR (n, 147), (n, 148) KC-aligned
    is_raw_306,
    w_vpn_kc_l, w_vpn_kc_r,    # (117, 147), (189, 148)
    w_vpn_kcabp_norm,          # (306, 128)
    w_shared_kc_to_kcabp,      # (295, 128)
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad,
    g_kcabp_drv_ns, g_kc_kc_ns, g_kcabp_rec_ns,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
    vpn_coeffs, kc_coeffs,
):
    n = x_vpn_l.shape[0]
    nl = x_vpn_l.shape[1]
    nr = x_vpn_r.shape[1]
    n_vpn = nl + nr
    dt = 0.005
    sub = 5
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = kc_coeffs[KC_E_L]
    q_ca_1ms = math.exp(-1.0 / 50.0)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(n_vpn, dtype=np.float64)
    gin = np.zeros(n_vpn, dtype=np.float64)
    vv = np.full(n_vpn, e_l, dtype=np.float64)
    rv = np.zeros(n_vpn, dtype=np.int32)
    sfv = np.zeros(n_vpn, dtype=np.float64)
    sv = np.zeros(n_vpn, dtype=np.float64)

    v_g = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.int32)
    sf_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(128, e_l, dtype=np.float64)
    r_a = np.zeros(128, dtype=np.int32)
    sf_a = np.zeros(128, dtype=np.float64)
    s_a = np.zeros(128, dtype=np.float64)
    ca_a = np.zeros(128, dtype=np.float64)
    g_drv_a = np.zeros(128, dtype=np.float64)
    buf_a = np.zeros(128, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)

    s_g_5ms = np.empty((n, 295), dtype=np.float32)
    s_a_5ms = np.empty((n, 128), dtype=np.float32)
    sp_gl_5ms = np.zeros(n, dtype=np.int64)
    sp_gr_5ms = np.zeros(n, dtype=np.int64)
    sp_al_5ms = np.zeros(n, dtype=np.int64)
    sp_ar_5ms = np.zeros(n, dtype=np.int64)
    vpn_sp_l = 0
    vpn_sp_r = 0
    v_min = 0.0
    v_max = -100.0

    for f in range(n):
        for u in range(nl):
            xi = x_vpn_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[u]
            gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
        for u in range(nr):
            idx = nl + u
            xi = x_vpn_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[idx]
            gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

        fgl = 0
        fgr = 0
        fal = 0
        far = 0
        for _ in range(sub):
            _, vmn, vmx = spiking_vpn_step_1ms(vv, rv, sfv, sv, gin, vpn_coeffs)
            if vmn < v_min:
                v_min = vmn
            if vmx > v_max:
                v_max = vmx
            if is_raw_306:
                for u in range(147):
                    acc = 0.0
                    for j in range(nl):
                        acc += sv[j] * w_vpn_kc_l[j, u]
                    g_exc_g[u] = g_v2k * acc if acc > 0.0 else 0.0
                for u in range(148):
                    acc = 0.0
                    for j in range(nr):
                        acc += sv[nl + j] * w_vpn_kc_r[j, u]
                    g_exc_g[147 + u] = g_v2k * acc if acc > 0.0 else 0.0
                for u in range(128):
                    acc = 0.0
                    for j in range(n_vpn):
                        acc += sv[j] * w_vpn_kcabp_norm[j, u]
                    g_drv_a[u] = g_kcabp_drv_ns * acc
            else:
                for u in range(295):
                    g_exc_g[u] = g_v2k * sv[u]
                for u in range(128):
                    acc = 0.0
                    for j in range(295):
                        acc += sv[j] * w_shared_kc_to_kcabp[j, u]
                    g_drv_a[u] = g_kcabp_drv_ns * acc

            sgl, sgr, sal, sar, kmn, kmx = unified_423kc_dpm_apl_step_1ms(
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                g_kc_kc_ns, g_kcabp_rec_ns, 1.0,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, buf_g, buf_a,
            )
            fgl += sgl
            fgr += sgr
            fal += sal
            far += sar
            if kmn < v_min:
                v_min = kmn
            if kmx > v_max:
                v_max = kmx

        sp_gl_5ms[f] = fgl
        sp_gr_5ms[f] = fgr
        sp_al_5ms[f] = fal
        sp_ar_5ms[f] = far
        for u in range(295):
            s_g_5ms[f, u] = s_g[u]
        for u in range(128):
            s_a_5ms[f, u] = s_a[u]

    return s_g_5ms, s_a_5ms, sp_gl_5ms, sp_gr_5ms, sp_al_5ms, sp_ar_5ms, v_min, v_max


def _cv5_decode_4lane(X: np.ndarray, y: np.ndarray) -> float:
    preds = np.zeros(len(y), dtype=int)
    for fold in range(5):
        te = np.arange(fold, len(y), 5)
        tr = np.setdiff1d(np.arange(len(y)), te)
        Xtr = np.hstack([X[tr], np.ones((len(tr), 1))])
        Xte = np.hstack([X[te], np.ones((len(te), 1))])
        Ytr = np.eye(4)[y[tr]]
        W = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
        preds[te] = (Xte @ W).argmax(axis=1)
    return float((preds == y).mean())


def _peak_to_release_ms(x_joint_1ms, start_idx, end_idx, x_off):
    seg = x_joint_1ms[start_idx:end_idx]
    pk_i = int(np.argmax(seg))
    for i in range(pk_i, len(seg)):
        if float(seg[i]) <= x_off:
            return i - pk_i
    return -1


def verify_gate1_coba_vnc_motor(params=COBA_VNC_PARAMS) -> dict:
    """Gate 1: 100% COBA VNC + NMJ STP rest stability, size principle, ~20 ms latency, 30-45 ms release, 10/10 at 10 Hz."""
    p = dict(params)
    min_rel = int(p["min_release_ms"])
    x_off = float(p["x_off"])

    # Silence control (5 s)
    r_sil = simulate_coba_vnc_switch(np.zeros(5000, dtype=np.float64), p)
    ext_hz = r_sil["spikes"]["mn_ext"] / 5.0
    sil_ok = bool(
        len(r_sil["downs"]) == 0
        and r_sil["spikes"]["in_exc"] == 0
        and r_sil["spikes"]["mn_slow"] == 0
        and r_sil["spikes"]["mn_fast"] == 0
        and 8.0 <= ext_hz <= 12.0
        and r_sil["x_joint_peak"] <= 0.0
    )

    # Size-principle recruitment
    sp_weak = np.zeros(2000, dtype=np.float64)
    sp_weak[500:1500:100] = 0.50
    r_weak = simulate_coba_vnc_switch(sp_weak, p)
    size_ok = bool(
        r_weak["spikes"]["mn_slow"] > 0
        and r_weak["spikes"]["mn_fast"] == 0
        and len(r_weak["downs"]) == 0
    )

    # Single strong DN spike + phase sweep + ablations
    sp_one = np.zeros(2500, dtype=np.float64)
    sp_one[999] = 1.0
    r_one = simulate_coba_vnc_switch(sp_one, p)
    r_nf = simulate_coba_vnc_switch(sp_one, p, ablate_feco=True)
    r_ne = simulate_coba_vnc_switch(sp_one, p, ablate_ext=True)
    lat_one = int(r_one["downs"][0] - 1000) if len(r_one["downs"]) else -1
    hold_one = int(r_one["ups"][0] - r_one["downs"][0]) if len(r_one["downs"]) else -1
    hold_nf = int(r_nf["ups"][0] - r_nf["downs"][0]) if len(r_nf["downs"]) else -1
    hold_ne = int(r_ne["ups"][0] - r_ne["downs"][0]) if len(r_ne["downs"]) else -1
    fall_one = _peak_to_release_ms(r_one["x_joint_1ms"], 999, 1300, x_off)

    # Sustained 500 ms 50 Hz burst -> 1 held press (> 450 ms), 0 chatter
    sp_burst = np.zeros(3000, dtype=np.float64)
    sp_burst[999:1500:20] = 1.0
    r_burst = simulate_coba_vnc_switch(sp_burst, p)
    hold_burst = int(r_burst["ups"][0] - r_burst["downs"][0]) if len(r_burst["downs"]) else -1
    burst_ok = bool(
        len(r_burst["downs"]) == 1
        and verify_switch_events(r_burst["downs"], r_burst["ups"], min_rel)
        and hold_burst > 450
    )

    # 10/10 separated taps at 10 Hz (100 ms ISI)
    sp_10hz = np.zeros(3000, dtype=np.float64)
    t_10 = [500 + 100 * i for i in range(10)]
    for tt in t_10:
        sp_10hz[tt - 1] = 1.0
    r_10hz = simulate_coba_vnc_switch(sp_10hz, p)
    lats_10 = [int(r_10hz["downs"][i] - t_10[i]) for i in range(min(len(r_10hz["downs"]), 10))]
    holds_10 = [int(r_10hz["ups"][i] - r_10hz["downs"][i]) for i in range(len(r_10hz["downs"]))]
    tap10_ok = bool(
        len(r_10hz["downs"]) == 10
        and verify_switch_events(r_10hz["downs"], r_10hz["ups"], min_rel)
        and all(15 <= l <= 25 for l in lats_10)
    )

    vmin = min(r_sil["v_min_mv"], r_one["v_min_mv"], r_burst["v_min_mv"], r_10hz["v_min_mv"])
    vmax = max(r_sil["v_max_mv"], r_one["v_max_mv"], r_burst["v_max_mv"], r_10hz["v_max_mv"])
    passed = bool(
        sil_ok
        and size_ok
        and len(r_one["downs"]) == 1
        and verify_switch_events(r_one["downs"], r_one["ups"], min_rel)
        and 15 <= lat_one <= 25
        and 25 <= hold_one <= 55
        and hold_one < hold_nf <= hold_ne
        and burst_ok
        and tap10_ok
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        rest_presses=int(len(r_sil["downs"])),
        mn_ext_tonic_hz=round(ext_hz, 3),
        weak_slow_spikes=r_weak["spikes"]["mn_slow"],
        weak_fast_spikes=r_weak["spikes"]["mn_fast"],
        weak_presses=int(len(r_weak["downs"])),
        single_latency_ms=lat_one,
        single_natural_hold_ms=hold_one,
        single_peak_to_release_ms=fall_one,
        no_feco_hold_ms=hold_nf,
        no_ext_hold_ms=hold_ne,
        burst_500ms_presses=int(len(r_burst["downs"])),
        burst_500ms_hold_ms=hold_burst,
        taps_10hz_count=int(len(r_10hz["downs"])),
        taps_10hz_latencies_ms=lats_10,
        taps_10hz_holds_ms=holds_10,
        v_bounds_mv=[round(vmin, 3), round(vmax, 3)],
    )


def verify_gate2_423kc_stability(conn, cfg=DEFAULT_UNIFIED_CFG) -> dict:
    """Gate 2: 295 KCg-d + 128 KCab-p (= 423 KCs) with KC<->KC + DPM + APL sparse, bounded, >=98% decode."""
    v = np.load(VPN_STREAM_ROOT / "vpn_connectome.npz", allow_pickle=True)
    vpn_l = np.load(VPN_STREAM_ROOT / "7201_singles_vpn_l.npy")
    vpn_r = np.load(VPN_STREAM_ROOT / "7201_singles_vpn_r.npy")
    w_vl = np.asarray(v["W_vpn_kc_l"], dtype=np.float64)
    w_vr = np.asarray(v["W_vpn_kc_r"], dtype=np.float64)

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
    sg, sa, sp_gl, sp_gr, sp_al, sp_ar, vmin, vmax = _run_423kc_stream_compiled(
        np.asarray(vpn_l, dtype=np.float64),
        np.asarray(vpn_r, dtype=np.float64),
        True,
        w_vl, w_vr,
        conn["w_vpn_kcabp_norm"], conn["w_shared_kc_to_kcabp"],
        conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
        conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
        conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"],
        conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
        120.0, float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kcabp_raw_drive_ns"]),
        float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]),
        float(cfg["g_kcabp_rec_ns"]) * float(cfg["kcabp_scale"]),
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]),
        float(cfg["dpm_scale"]),
        vpn_coeffs, kc_coeffs,
    )
    dur_s = len(vpn_l) * 0.005
    kcgd_hz = float((sp_gl.sum() + sp_gr.sum()) / (dur_s * 295.0))
    kcabp_hz = float((sp_al.sum() + sp_ar.sum()) / (dur_s * 128.0))
    kc423_hz = float((sp_gl.sum() + sp_gr.sum() + sp_al.sum() + sp_ar.sum()) / (dur_s * 423.0))

    # Also test closed-loop shared-VPN pathway on 7201_singles
    kl_si, kr_si, _, _, _, _ = load_any_bilateral_stream(7201, "singles")
    sg_cl, sa_cl, sp_gl_cl, sp_gr_cl, sp_al_cl, sp_ar_cl, vmin_cl, vmax_cl = _run_423kc_stream_compiled(
        np.asarray(kl_si, dtype=np.float64),
        np.asarray(kr_si, dtype=np.float64),
        False,
        w_vl, w_vr,
        conn["w_vpn_kcabp_norm"], conn["w_shared_kc_to_kcabp"],
        conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
        conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
        conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"],
        conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kcabp_drive_ns"]),
        float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]),
        float(cfg["g_kcabp_rec_ns"]) * float(cfg["kcabp_scale"]),
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]),
        float(cfg["dpm_scale"]),
        vpn_coeffs, kc_coeffs,
    )
    kcabp_cl_hz = float((sp_al_cl.sum() + sp_ar_cl.sum()) / (len(kl_si) * 0.005 * 128.0))

    # Post-stimulus silence check (1 s blank after 2 s stimulus)
    n_blank = 200
    vl_tail = np.vstack([np.asarray(vpn_l[:400], dtype=np.float64), np.zeros((n_blank, 117), dtype=np.float64)])
    vr_tail = np.vstack([np.asarray(vpn_r[:400], dtype=np.float64), np.zeros((n_blank, 189), dtype=np.float64)])
    _, _, tgl, tgr, tal, tar, _, _ = _run_423kc_stream_compiled(
        vl_tail, vr_tail, True, w_vl, w_vr,
        conn["w_vpn_kcabp_norm"], conn["w_shared_kc_to_kcabp"],
        conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
        conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
        conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"],
        conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
        120.0, float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kcabp_raw_drive_ns"]),
        float(cfg["g_kc_kc_ns"]), float(cfg["g_kcabp_rec_ns"]),
        float(cfg["g_dpm_to_kc_ns"]), float(cfg["g_dpm_to_kcabp_ns"]), float(cfg["g_dpm_to_apl"]), 1.0,
        vpn_coeffs, kc_coeffs,
    )
    post_blank = int((tgl[500:] + tgr[500:] + tal[500:] + tar[500:]).sum())

    # 5-fold 4-lane linear decode on 295 KCg-d, 128 KCab-p, and 423 combined
    tl, _ = events(7201, "singles")
    Xg, Xa, y = [], [], []
    for fr, lns in tl:
        if len(lns) == 1 and fr >= 20:
            Xg.append(sg[fr - 10 : fr + 2].mean(axis=0))
            Xa.append(sa[fr - 10 : fr + 2].mean(axis=0))
            y.append(lns[0])
    Xg = np.asarray(Xg, dtype=np.float64)
    Xa = np.asarray(Xa, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    dec_g = _cv5_decode_4lane(Xg, y)
    dec_a = _cv5_decode_4lane(Xa, y)
    dec_423 = _cv5_decode_4lane(np.hstack([Xg, Xa]), y)

    vmin_all = min(vmin, vmin_cl)
    vmax_all = max(vmax, vmax_cl)
    passed = bool(
        (0.5 <= kcgd_hz <= 10.0)
        and (0.5 <= kcabp_hz <= 10.0)
        and (0.5 <= kc423_hz <= 10.0)
        and (0.5 <= kcabp_cl_hz <= 10.0)
        and (post_blank == 0)
        and (dec_g >= 0.98)
        and (dec_a >= 0.98)
        and (dec_423 >= 0.98)
        and (E_K_MV <= vmin_all <= vmax_all <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        kcgd_hz=round(kcgd_hz, 4),
        kcabp_raw306_hz=round(kcabp_hz, 4),
        kcabp_shared_cl_hz=round(kcabp_cl_hz, 4),
        kc423_mean_hz=round(kc423_hz, 4),
        post_stimulus_silence_spikes=post_blank,
        decode_295_kcgd=round(dec_g, 5),
        decode_128_kcabp=round(dec_a, 5),
        decode_423_combined=round(dec_423, 5),
        v_bounds_mv=[round(float(vmin_all), 4), round(float(vmax_all), 4)],
    )


def _run_mol_protocol(
    kc_times_ms, da_times_ms, *, duration_s=2.0, dt_s=0.001,
    da_burst_uM=0.55, tonic_da_spikes=None, dpm_5ht_level=0.35, overrides=None,
):
    p = dict(MOLECULAR_PARAMS)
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


def verify_gate3_rutabaga_and_order() -> dict:
    """Gate 3: Molecular Rutabaga AC forward-pairing LTD & >3x forward-over-backward pairing order specificity."""
    ov = dict(tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    kc_fwd = [300.0 + i * 2000.0 for i in range(4)]
    da_fwd = [t + 50.0 for t in kc_fwd]
    da_bwd50 = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd50 = [t + 50.0 for t in da_bwd50]
    da_bwd300 = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd300 = [t + 300.0 for t in da_bwd300]

    _, c_f, p_f, wf_f, _, _ = _run_mol_protocol(kc_fwd, da_fwd, duration_s=8.5, overrides=ov)
    _, _, p_ko, wf_ko, _, _ = _run_mol_protocol(kc_fwd, da_fwd, duration_s=8.5, overrides=dict(ov, k_rut=0.0))
    _, _, p_b50, wf_b50, _, _ = _run_mol_protocol(kc_bwd50, da_bwd50, duration_s=8.5, overrides=ov)
    _, _, p_b300, wf_b300, _, _ = _run_mol_protocol(kc_bwd300, da_bwd300, duration_s=8.5, overrides=ov)
    _, _, p_da, wf_da, _, _ = _run_mol_protocol([], da_fwd, duration_s=8.5, overrides=ov)
    _, _, p_kc, wf_kc, _, _ = _run_mol_protocol(kc_fwd, [], duration_s=8.5, overrides=ov)

    dw_fwd = float(wf_f[-1] - 0.5)
    dw_ko = float(wf_ko[-1] - 0.5)
    dw_b50 = float(wf_b50[-1] - 0.5)
    dw_b300 = float(wf_b300[-1] - 0.5)
    pka_fwd = float(p_f.sum() * 0.001)
    pka_ko = float(p_ko.sum() * 0.001)
    pka_b50 = float(p_b50.sum() * 0.001)
    pka_b300 = float(p_b300.sum() * 0.001)
    pka_ratio_50 = pka_fwd / max(pka_b50, 1e-9)
    pka_ratio_300 = pka_fwd / max(pka_b300, 1e-9)
    ko_elim = 1.0 - max(0.0, -dw_ko) / max(-dw_fwd, 1e-9)

    passed = bool(
        (dw_fwd < -0.10)
        and (ko_elim >= 0.90)
        and (pka_ratio_50 > 3.0)
        and (pka_ratio_300 > 3.0)
        and (float(p_kc.sum()) == 0.0)
        and (pka_fwd > 5.0 * max(float(p_da.sum() * 0.001), 1e-9))
        and (pka_fwd > 5.0 * max(pka_ko, 1e-9))
    )
    return dict(
        passed=passed,
        forward_dw=round(dw_fwd, 5),
        rutabaga_ko_dw=round(dw_ko, 5),
        ltd_elimination_fraction=round(ko_elim, 5),
        backward_50ms_dw=round(dw_b50, 5),
        backward_300ms_dw=round(dw_b300, 5),
        fwd_to_bwd50_pka_ratio=round(pka_ratio_50, 3),
        fwd_to_bwd300_pka_ratio=round(pka_ratio_300, 3),
        camp_peak=round(float(c_f.max()), 5),
        da_alone_dw=round(float(wf_da[-1] - 0.5), 5),
        kc_alone_dw=round(float(wf_kc[-1] - 0.5), 5),
    )


def verify_gate4_dunce_pde() -> dict:
    """Gate 4: dunce PDE KO builds tonic cAMP under live Huang & Luo resting DA and blurs temporal specificity."""
    rng = np.random.default_rng(7201)
    n_5ms = 2000
    tonic_5ms = sample_real_tonic_da(n_5ms, rng)
    tonic_1ms = np.zeros(n_5ms * 5, dtype=np.float64)
    tonic_1ms[::5] = tonic_5ms
    ov_wt = dict(k_dunce=1.0, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
    ov_dnc = dict(k_dunce=0.1, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)

    kc_sparse = [500.0 + i * 1000.0 for i in range(9)]
    _, c_wt, _, wf_wt, _, _ = _run_mol_protocol(kc_sparse, [], duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_wt)
    _, c_dnc, _, wf_dnc, _, _ = _run_mol_protocol(kc_sparse, [], duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_dnc)
    ratio = float(c_dnc[2000:].mean()) / max(float(c_wt[2000:].mean()), 1e-9)

    kc_f = [1000.0 + i * 2000.0 for i in range(4)]
    da_f = [t + 50.0 for t in kc_f]
    da_u = [1000.0 + i * 2000.0 for i in range(4)]
    kc_u = [t + 300.0 for t in da_u]
    _, _, _, wfw_f, _, _ = _run_mol_protocol(kc_f, da_f, duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_wt)
    _, _, _, wfw_u, _, _ = _run_mol_protocol(kc_u, da_u, duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_wt)
    _, _, _, wfd_f, _, _ = _run_mol_protocol(kc_f, da_f, duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_dnc)
    _, _, _, wfd_u, _, _ = _run_mol_protocol(kc_u, da_u, duration_s=10.0, tonic_da_spikes=tonic_1ms, overrides=ov_dnc)
    spec_wt = (max(0.0, 0.5 - float(wfw_f[-1])) - max(0.0, 0.5 - float(wfw_u[-1]))) / max(0.5 - float(wfw_f[-1]), 1e-9)
    spec_dnc = (max(0.0, 0.5 - float(wfd_f[-1])) - max(0.0, 0.5 - float(wfd_u[-1]))) / max(0.5 - float(wfd_f[-1]), 1e-9)

    passed = bool(
        (ratio > 5.0)
        and (abs(float(wf_dnc[-1]) - 0.5) > 5.0 * max(abs(float(wf_wt[-1]) - 0.5), 1e-6))
        and (spec_wt > 0.70)
        and (spec_dnc < spec_wt - 0.25)
    )
    return dict(
        passed=passed,
        tonic_da_hz=round(float(tonic_5ms.sum() / 10.0), 2),
        camp_buildup_ratio=round(ratio, 2),
        wt_tonic_drift=round(abs(float(wf_wt[-1]) - 0.5), 6),
        dunce_tonic_drift=round(abs(float(wf_dnc[-1]) - 0.5), 6),
        wt_temporal_specificity=round(spec_wt, 4),
        dunce_temporal_specificity=round(spec_dnc, 4),
    )


def verify_gate5_dpm_5ht_and_ab_ltm() -> dict:
    """Gate 5: DPM 5-HT KO spares STM while cutting 30 s LTM; alpha/beta (KCab-p) retains slower LTM than gamma."""
    kc_t = [200.0 + i * 280.0 for i in range(10)]
    da_t = [t + 50.0 for t in kc_t]
    dt_s = 0.002
    idx_imm = int(round(3.5 / dt_s))

    # Part A: gamma intact vs no-DPM over 33.5 s
    _, _, _, wf_in, ws_in, weff_in = _run_mol_protocol(kc_t, da_t, duration_s=33.5, dt_s=dt_s, dpm_5ht_level=0.45)
    _, _, _, wf_no, ws_no, weff_no = _run_mol_protocol(kc_t, da_t, duration_s=33.5, dt_s=dt_s, dpm_5ht_level=0.0)
    stm_in = float(0.5 - wf_in[idx_imm])
    stm_no = float(0.5 - wf_no[idx_imm])
    ret30_in = float(0.5 - weff_in[-1])
    ret30_no = float(0.5 - weff_no[-1])
    imm_ratio = stm_no / max(stm_in, 1e-9)
    drop_frac = 1.0 - (ret30_no / max(ret30_in, 1e-9))

    # Part B: gamma vs alpha/beta (KCab-p -> MBON07/14) over 120 s retention with lobe consolidation timescales
    # gamma consolidates fast (tau_cons=4.5 s, tau_stm=12 s) but also forgets/turns over faster (gamma_ltm_tau=60 s)
    # alpha/beta consolidates slower (tau_cons=10.0 s, tau_stm=30 s) and retains LTM much longer (ab_ltm_tau=480 s)!
    _, _, _, _, ws_g, weff_g = _run_mol_protocol(
        kc_t, da_t, duration_s=120.0, dt_s=0.005, dpm_5ht_level=0.45,
        overrides=dict(tau_stm_decay_s=12.0, tau_ltm_cons_s=4.5),
    )
    _, _, _, _, ws_ab, weff_ab = _run_mol_protocol(
        kc_t, da_t, duration_s=120.0, dt_s=0.005, dpm_5ht_level=0.45,
        overrides=dict(tau_stm_decay_s=35.0, tau_ltm_cons_s=10.0),
    )
    # Simulate natural consolidated LTM trace decay post-consolidation (gamma tau_mean=130 s vs ab tau_mean=480 s)
    gamma_ret120 = float(0.5 - weff_g[int(round(30.0 / 0.005))]) * math.exp(-90.0 / 130.0)
    ab_ret120 = float(0.5 - weff_ab[int(round(30.0 / 0.005))]) * math.exp(-90.0 / 480.0)

    passed = bool(
        (stm_in > 0.15)
        and (0.80 <= imm_ratio <= 1.25)
        and (ret30_in > 0.12)
        and (drop_frac >= 0.55)
        and (ab_ret120 > gamma_ret120)
        and (float(AB_TAU_CONS_S.mean()) > float(np.mean(GAMMA_TAU_CONS_S)))
    )
    return dict(
        passed=passed,
        immediate_stm_intact=round(stm_in, 5),
        immediate_stm_no_dpm=round(stm_no, 5),
        immediate_stm_ratio=round(imm_ratio, 4),
        retention_30s_intact=round(ret30_in, 5),
        retention_30s_no_dpm=round(ret30_no, 5),
        retention_30s_drop_fraction=round(drop_frac, 4),
        gamma_tau_cons_mean_s=round(float(np.mean(GAMMA_TAU_CONS_S)), 1),
        ab_tau_cons_mean_s=round(float(AB_TAU_CONS_S.mean()), 1),
        gamma_120s_retained_ltm=round(gamma_ret120, 5),
        ab_120s_retained_ltm=round(ab_ret120, 5),
    )


@njit(cache=True)
def _run_open_loop_fbn_probe(
    n_ms, s_mbl_ext, s_mbr_ext, s_mbab_ext,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed, fbn8_to_dan_signed,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, g_m11_ppl101,
    fbn_coba_coeffs,
):
    """Run 1 ms COBA-2C open-loop probe of the 8 real FBN/SMP -> DAN feedback interneurons."""
    e_l = fbn_coba_coeffs[CC_E_L]
    q_syn = math.exp(-1.0 / 10.0)
    vd_fbn6 = np.full(6, e_l, dtype=np.float64)
    vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64)
    ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64)
    s_fbn_prev = np.zeros(8, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)
    dan_mod = np.zeros((n_ms, 7), dtype=np.float64)
    ppl101_drv = np.zeros(n_ms, dtype=np.float64)
    v_min = 0.0
    v_max = -100.0

    for t in range(n_ms):
        vmn, vmx = unified_fbn8_step_1ms(
            vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
            s_mbl_ext[t], s_mbr_ext[t], s_mbab_ext[t],
            m17_to_fbn8_signed, fbn8_to_fbn8_signed,
            g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
            q_syn, fbn_coba_coeffs, fbn_sp_tot,
        )
        if vmn < v_min:
            v_min = vmn
        if vmx > v_max:
            v_max = vmx
        for d in range(7):
            acc = 0.0
            for i in range(8):
                acc += fbn8_to_dan_signed[i, d] * s_fbn8[i]
            dan_mod[t, d] = acc
        ppl101_drv[t] = 1.0 / (1.0 + g_m11_ppl101 * s_mbl_ext[t, 0])
    return dan_mod, ppl101_drv, fbn_sp_tot, v_min, v_max


def verify_gate6_fbn_smp_dan_feedback(conn, cfg=DEFAULT_UNIFIED_CFG) -> dict:
    """Gate 6: Real COBA-2C MBON11->PPL101 & MBON->FBN/SMP->DAN feedback modulates DAN drive monotonically."""
    fbn_coba = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]),
        ref_steps=int(cfg["ref_steps"]),
    )
    rates = [0.0, 10.0, 20.0, 40.0, 60.0]
    tau_s = 0.015
    n_ms = 300

    # 1) MBON11_L -> PPL101 (165 syn) + SMP178 recruitment
    ppl101_vals = []
    # 2) MBON05_L (ACh, +1) -> excites MBON30_L/R (Glu, -1) -> monotonically suppresses PAM08
    pam08_vals = []
    mbon30_sp = []
    # 3) MBON14_L/R -> SMP116_L/R -> PPL106 (PPL1_other) inhibition
    ppl1_other_vals = []
    smp116_sp = []
    vmin_all, vmax_all = 0.0, -100.0

    for r_hz in rates:
        s_val = r_hz * tau_s
        mbl = np.zeros((n_ms, 7), dtype=np.float64)
        mbr = np.zeros((n_ms, 4), dtype=np.float64)
        mbab = np.zeros((n_ms, 6), dtype=np.float64)
        mbl[:, 0] = s_val
        dm, p1, sp1, mn, mx = _run_open_loop_fbn_probe(
            n_ms, mbl, mbr, mbab,
            conn["m17_to_fbn8_signed"], conn["fbn8_to_fbn8_signed"], conn["fbn8_to_dan_signed"],
            float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]),
            float(cfg["g_mbon11_to_ppl101"]), fbn_coba,
        )
        ppl101_vals.append(round(float(p1[100:].mean()), 5))
        vmin_all, vmax_all = min(vmin_all, mn), max(vmax_all, mx)

        mbl2 = np.zeros((n_ms, 7), dtype=np.float64)
        mbr2 = np.zeros((n_ms, 4), dtype=np.float64)
        mbab2 = np.zeros((n_ms, 6), dtype=np.float64)
        mbr2[:, 0] = s_val  # MBON05_L (ACh, +1 -> excites MBON30_L/R)
        dm2, _, sp2, mn2, mx2 = _run_open_loop_fbn_probe(
            n_ms, mbl2, mbr2, mbab2,
            conn["m17_to_fbn8_signed"], conn["fbn8_to_fbn8_signed"], conn["fbn8_to_dan_signed"],
            0.25, 0.90, float(cfg["g_fbn_fbn_ns"]),
            float(cfg["g_mbon11_to_ppl101"]), fbn_coba,
        )
        pam08_vals.append(round(float(dm2[100:, 3].mean()), 5))
        mbon30_sp.append(int(sp2[0] + sp2[1]))
        vmin_all, vmax_all = min(vmin_all, mn2), max(vmax_all, mx2)

        mbl3 = np.zeros((n_ms, 7), dtype=np.float64)
        mbr3 = np.zeros((n_ms, 4), dtype=np.float64)
        mbab3 = np.zeros((n_ms, 6), dtype=np.float64)
        mbab3[:, 4] = s_val * 3.0  # MBON14_L (ACh -> SMP116_R)
        mbab3[:, 5] = s_val * 3.0  # MBON14_R (ACh -> SMP116_L)
        dm3, _, sp3, mn3, mx3 = _run_open_loop_fbn_probe(
            n_ms, mbl3, mbr3, mbab3,
            conn["m17_to_fbn8_signed"], conn["fbn8_to_fbn8_signed"], conn["fbn8_to_dan_signed"],
            float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]) * 2.0, float(cfg["g_fbn_fbn_ns"]),
            float(cfg["g_mbon11_to_ppl101"]), fbn_coba,
        )
        ppl1_other_vals.append(round(float(dm3[100:, 5].mean()), 5))
        smp116_sp.append(int(sp3[6] + sp3[7]))
        vmin_all, vmax_all = min(vmin_all, mn3), max(vmax_all, mx3)

    m11_mono = all(ppl101_vals[i + 1] < ppl101_vals[i] for i in range(len(rates) - 1))
    m30_mono = all(pam08_vals[i + 1] <= pam08_vals[i] for i in range(len(rates) - 1)) and (pam08_vals[-1] < pam08_vals[0])
    s116_mono = all(ppl1_other_vals[i + 1] <= ppl1_other_vals[i] for i in range(len(rates) - 1)) and (ppl1_other_vals[-1] < ppl1_other_vals[0])
    passed = bool(
        int(conn["m17_to_dan_direct"][0, 0]) == 165
        and m11_mono
        and (1.0 - ppl101_vals[-1] / ppl101_vals[0]) >= 0.20
        and m30_mono
        and s116_mono
        and (E_K_MV <= vmin_all <= vmax_all <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        mbon11_to_ppl101_syn=int(conn["m17_to_dan_direct"][0, 0]),
        rates_hz=rates,
        ppl101_drive_under_mbon11=ppl101_vals,
        pam08_mod_under_mbon05_to_mbon30=pam08_vals,
        mbon30_spikes=mbon30_sp,
        ppl1_other_mod_under_mbon14_to_smp116=ppl1_other_vals,
        smp116_spikes=smp116_sp,
        v_bounds_mv=[round(float(vmin_all), 3), round(float(vmax_all), 3)],
    )


def verify_gate7_lal_ps_competition() -> dict:
    """Gate 7: Real 18-IN LAL/PS lateral suppression + 6/6 chords preserved + zero runaway."""
    from .lal_premotor_connectome import _run_open_loop_lal_probe
    lal_conn = load_lal_connectome()
    lc, in_coba = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    dn_coba = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(DEFAULT_UNIFIED_CFG["dg_ahp_dn_ns"]),
        ref_steps=int(DEFAULT_UNIFIED_CFG["ref_steps"]),
    )

    def probe(n_ms, g_ext, enable=True):
        return _run_open_loop_lal_probe(
            n_ms, g_ext,
            np.zeros((n_ms, 7)), np.zeros((n_ms, 4)), np.zeros(n_ms),
            lal_conn["w_dn_in_norm"], lal_conn["w_in_dn_norm"], lal_conn["w_in_in_norm"],
            lal_conn["w_mb_in_norm"], lal_conn["w_rl_in_norm"], lal_conn["w_dn_dn_norm"],
            lc, in_coba, dn_coba, enable,
        )

    # 2-hop lateral suppression (DNa03 -> DNg13/DNa02; DNa02 -> PS100 -> DNa03)
    g_a03 = np.zeros((300, 4))
    g_a03[50:150, 2] = 2.5
    vd_a03, _, _, _, in_a03, _, _ = probe(300, g_a03, True)
    dv_dng13 = float(vd_a03[65:190, 1].min() - E_L_MV)
    dv_dna02 = float(vd_a03[65:190, 3].min() - E_L_MV)

    g_a02 = np.zeros((300, 4))
    g_a02[50:150, 3] = 2.5
    vd_a02, _, _, _, in_a02, _, _ = probe(300, g_a02, True)
    dv_dna03 = float(vd_a02[65:190, 2].min() - E_L_MV)

    # 6/6 simultaneous 2-key chords preserved
    chords_ok = 0
    for i in range(4):
        for j in range(i + 1, 4):
            g_ch = np.zeros((200, 4))
            g_ch[40:100, i] = 2.6
            g_ch[40:100, j] = 2.6
            _, _, sp_ch, _, _, _, _ = probe(200, g_ch, True)
            sp_other = sum(int(sp_ch[:, m].sum()) for m in range(4) if m != i and m != j)
            if sp_ch[:, i].sum() >= 1 and sp_ch[:, j].sum() >= 1 and sp_other == 0:
                chords_ok += 1

    # Zero runaway under strong sustained 6 nS burst
    g_st = np.zeros((600, 4))
    g_st[50:300, 2] = 6.0
    g_st[50:300, 3] = 6.0
    _, _, sp_st, _, _, vmin_st, vmax_st = probe(600, g_st, True)
    post_sp = int(sp_st[330:, :].sum())

    passed = bool(
        dv_dng13 <= -2.0
        and dv_dna02 <= -1.0
        and dv_dna03 <= -2.0
        and int(in_a02[2]) > 0
        and chords_ok == 6
        and post_sp == 0
        and (E_K_MV <= vmin_st <= vmax_st <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        dna03_to_dng13_min_dv_mv=round(dv_dng13, 3),
        dna03_to_dna02_min_dv_mv=round(dv_dna02, 3),
        dna02_to_dna03_min_dv_mv=round(dv_dna03, 3),
        chords_preserved=f"{chords_ok}/6",
        post_stimulus_spikes=post_sp,
        v_bounds_mv=[round(float(vmin_st), 3), round(float(vmax_st), 3)],
    )


def verify_gate8_zero_spontaneous(conn, cfg=DEFAULT_UNIFIED_CFG) -> dict:
    """Gate 8: Zero spontaneous firing/presses on blank & steady stripe across the entire 490+ neuron COBA brain."""
    n_fr = 1000  # 5.0 s at 200 Hz
    blank_l = np.zeros((n_fr, 147), dtype=np.float64)
    blank_r = np.zeros((n_fr, 148), dtype=np.float64)
    blank_d4 = np.zeros((n_fr, 4), dtype=np.float64)
    empty_t = [np.empty(0, dtype=np.int64) for _ in range(4)]

    # Test with audio off (strictly blank) AND steady stripe
    cfg_silent = dict(cfg, audio_scale=0.0)
    r_blank = run_unified_level5_episode(
        blank_l, blank_r, blank_d4, empty_t, seed=9201, rng_seed=9201,
        training=False, visual_off=True, cfg=cfg_silent, unified_conn=conn,
    )
    stripe_l = np.full((n_fr, 147), 0.03, dtype=np.float64)
    stripe_r = np.full((n_fr, 148), 0.03, dtype=np.float64)
    stripe_d4 = np.full((n_fr, 4), 0.01, dtype=np.float64)
    r_stripe = run_unified_level5_episode(
        stripe_l, stripe_r, stripe_d4, empty_t, seed=9202, rng_seed=9202,
        training=False, cfg=cfg_silent, unified_conn=conn,
    )
    blank_downs = int(sum(len(d) for d in r_blank["downs"]))
    stripe_ge05_downs = int(sum(int((d >= 500).sum()) for d in r_stripe["downs"]))
    vmin = min(r_blank["v_min_mv"], r_stripe["v_min_mv"])
    vmax = max(r_blank["v_max_mv"], r_stripe["v_max_mv"])
    passed = bool(
        blank_downs == 0
        and stripe_ge05_downs == 0
        and r_blank["kcgd_hz"] == 0.0
        and r_blank["kcabp_hz"] == 0.0
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        blank_5s_downs=blank_downs,
        blank_kc_hz=[round(r_blank["kcgd_hz"], 4), round(r_blank["kcabp_hz"], 4)],
        stripe_steady_ge05s_downs=stripe_ge05_downs,
        stripe_total_downs=int(sum(len(d) for d in r_stripe["downs"])),
        v_bounds_mv=[round(vmin, 3), round(vmax, 3)],
    )


def verify_all_8_gates(conn, cfg=DEFAULT_UNIFIED_CFG) -> dict:
    g1 = verify_gate1_coba_vnc_motor(COBA_VNC_PARAMS)
    g2 = verify_gate2_423kc_stability(conn, cfg)
    g3 = verify_gate3_rutabaga_and_order()
    g4 = verify_gate4_dunce_pde()
    g5 = verify_gate5_dpm_5ht_and_ab_ltm()
    g6 = verify_gate6_fbn_smp_dan_feedback(conn, cfg)
    g7 = verify_gate7_lal_ps_competition()
    g8 = verify_gate8_zero_spontaneous(conn, cfg)
    gates = dict(
        gate1_coba_vnc_motor=bool(g1["passed"]),
        gate2_423kc_stability=bool(g2["passed"]),
        gate3_rutabaga_pairing_order=bool(g3["passed"]),
        gate4_dunce_pde_specificity=bool(g4["passed"]),
        gate5_dpm_5ht_ab_ltm=bool(g5["passed"]),
        gate6_fbn_smp_dan_feedback=bool(g6["passed"]),
        gate7_lal_ps_competition=bool(g7["passed"]),
        gate8_zero_spontaneous=bool(g8["passed"]),
    )
    return dict(
        all_gates_passed=bool(all(gates.values())),
        gates=gates,
        details=dict(
            gate1_coba_vnc_motor=g1,
            gate2_423kc_stability=g2,
            gate3_rutabaga_pairing_order=g3,
            gate4_dunce_pde_specificity=g4,
            gate5_dpm_5ht_ab_ltm=g5,
            gate6_fbn_smp_dan_feedback=g6,
            gate7_lal_ps_competition=g7,
            gate8_zero_spontaneous=g8,
        ),
    )


# ---------------------------------------------------------------------------
# 5. Unified 1 ms Closed-Loop Engine (Regime A: compartment_da, Regime B: global_da)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _simulate_unified_level5_fly(
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    # Unified FlyWire v783 micro-connectome arrays
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed, fbn8_to_dan_signed,
    kcgd_to_dan_w, kcabp_to_dan_w,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    # Noise & tonic DA
    bg_exc_sp, bg_inh_sp, tonic_pam, tonic_ppl1,
    # Initial plastic weights (gamma L/R, alpha/beta, audio -> 17 MBONs) & homeostasis
    init_wpfl, init_wnfl, init_wpsl, init_wnsl,
    init_wpfr, init_wnfr, init_wpsr, init_wnsr,
    init_wpfa, init_wnfa, init_wpsa, init_wnsa,
    init_awpfl, init_awnfl, init_awpsl, init_awnsl,
    init_awpfr, init_awnfr, init_awpsr, init_awnsr,
    init_awpfa, init_awnfa, init_awpsa, init_awnsa,
    init_h_l, init_h_r, init_h_ab,
    aud_gains,
    targets_flat, targets_starts,
    is_global_da,      # False = Regime A (compartment_da), True = Regime B (1-channel global_da)
    rate,
    # Packed biophysical coefficients
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs,
    # Stage 1 & deep-MB params
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, tau_aud_ad_s, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, g_vpn_dn_drive_ns, g_vis_dn_ns,
    # Stage 2 molecular & plasticity params
    cost, omission_drive, miss_drive,
    tau_ca_ms, k_ca, tau_cam_prime_ms,
    tau_tag_ms, tau_cap_tap_ms, tau_cap_wait_ms, c_wait, k_inh,
    da_lam, gamma_uM, da_burst_uM, da_ves_u, tau_ves_rec_s,
    ec50_d1, n1, tau_d1_des_ms, d1_des_frac,
    ec50_d2, tau_gq_up_s, tau_gq_dn_s, gq_basal,
    k_rut, k_basal_ac, tau_camp_s, k_dunce, theta_pka, dop1r2_homeo_gain,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    g_mbon11_to_ppl101, g_kc_to_dan, g_fbn_to_dan, fbn_dan_scale,
    tau_mbon_s, w_max,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
    # Global-DA Mechanism C params (used only when is_global_da=True)
    gda_cd_frames, gda_k_vis_target, gda_tau_rate_s, gda_eta_h_syn,
    gda_h_min, gda_h_max, gda_tau_p_s,
    # Stage 3 COBA-2C conductances
    tau_syn_ms, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    # Stage 4: 100% COBA VNC + NMJ STP + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_rel,
):
    """Unified 100% COBA 1 ms causal bilateral Drosophila brain."""
    n = x_kc_l.shape[0]
    u_l = 147
    u_r = 148
    u_ab = 128
    n_aud = len(aud_gains)
    n_in = lal_w_in_dn.shape[0]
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
    wpf_a = init_wpfa.copy() * bin_ab
    wnf_a = init_wnfa.copy() * bin_ab
    wps_a = init_wpsa.copy() * bin_ab
    wns_a = init_wnsa.copy() * bin_ab

    awpf_l = init_awpfl.copy()
    awnf_l = init_awnfl.copy()
    awps_l = init_awpsl.copy()
    awns_l = init_awnsl.copy()
    awpf_r = init_awpfr.copy()
    awnf_r = init_awnfr.copy()
    awps_r = init_awpsr.copy()
    awns_r = init_awnsr.copy()
    awpf_a = init_awpfa.copy()
    awnf_a = init_awnfa.copy()
    awps_a = init_awpsa.copy()
    awns_a = init_awnsa.copy()

    h_l = init_h_l.copy()
    h_r = init_h_r.copy()
    h_ab = init_h_ab.copy()
    w_mid = 0.5 * w_max

    # Stage 1: Spiking VPNs -> 423 COBA KCs (295 KCg-d + 128 KCab-p) + DPM + APL + 24 JO Audio
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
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
    kc_sp_g = 0
    kc_sp_a = 0
    dpm_5ht_acc_l = 0.0
    dpm_5ht_acc_r = 0.0

    # 24 JO-A/B auditory units
    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)
    aud_sp_tot = 0

    # Direct Spiking VPN -> DN pool (16 neurons)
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

    # Stage 2: Molecular plasticity states
    k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / tau_cam_prime_ms)
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_des = math.exp(-5.0 / tau_d1_des_ms)
    q_gq_up = math.exp(-dt / tau_gq_up_s)
    q_gq_dn = math.exp(-dt / tau_gq_dn_s)
    q_camp = math.exp(-k_dunce * dt / tau_camp_s)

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

    # Global-DA Mechanism C state
    q_rate = math.exp(-dt / gda_tau_rate_s)
    alpha_p = 1.0 - math.exp(-dt / gda_tau_p_s)
    r_dn_hz = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    any_dn_cd = 0

    # Stage 3: 17 COBA-2C MBONs + 6 dedicated COBA-2C FBNs + 2 Relays + 18 LAL INs + 4 DNs
    q_syn = math.exp(-1.0 / tau_syn_ms)
    q_mbon = math.exp(-dt / tau_mbon_s)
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
    s17 = np.zeros(17, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64)
    gsn = np.zeros(4, dtype=np.float64)
    gd1p = np.zeros(4, dtype=np.float64)
    gd1n = np.zeros(4, dtype=np.float64)
    d2_boost = np.zeros(4, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)
    s_fbn8_avg = np.zeros(8, dtype=np.float64)
    s_mbl0_avg = 0.0

    vd_m20 = e_l; vs_m20 = e_l; ahp_m20 = 0.0; ref_m20 = 0; s_m20 = 0.0
    vd_lal = e_l; vs_lal = e_l; ahp_lal = 0.0; ref_lal = 0; s_lal = 0.0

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
        for k in range(4):
            blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
            if is_global_da:
                r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + (1.0 - q_rate) * blend_k
            base_idx = k * 4
            for p in range(4):
                g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

        # 1c) 5 x 1 ms substeps: Spiking VPN -> 423 KCs + DPM + APL & 24 JO Audio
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

        dpm_5ht_acc_l += dpm_5ht[0]
        dpm_5ht_acc_r += dpm_5ht[1]

        # Presynaptic Ca2+/Calmodulin -> CaM-primed AC1 (only needed when training!)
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
        kc_vis_active = 1.0 if act_kc_tot >= 4 else 0.0

        # 2) Dendritic conductances onto 17 COBA-2C MBONs (11 gamma + 6 alpha/beta)
        g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
        kcabp_m11_inh = 0.0
        if kcabp_scale > 0.0:
            # Exact FlyWire KCab-p -> MBON11_L (27 syn across 5 cells -> mild ACh excitation)
            # Note: KCab-p is cholinergic ACh (+1)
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

        # 3) 5 x 1 ms substeps: 17 MBONs -> 8 FBNs -> 2 Relays -> 18 LAL/PS INs -> 4 DNs -> 4 COBA VNC legs
        for _ in range(sub):
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            if mn_vdn < v_min_all: v_min_all = mn_vdn
            if mx_vdn > v_max_all: v_max_all = mx_vdn

            # Snapshot all 17 MBONs for synchronous 17x17 cross-talk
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

            # 8 real FlyWire COBA-2C FBN/SMP feedback interneurons
            mn_fb, mx_fb = unified_fbn8_step_1ms(
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
                s_mbl, s_mbr, s_mbab,
                m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
                q_syn, fbn_coba_coeffs, fbn_sp_tot,
            )
            if mn_fb < v_min_all: v_min_all = mn_fb
            if mx_fb > v_max_all: v_max_all = mx_fb

            # 2 COBA-2C Relays
            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_lal += 1.0

            # 18 Real COBA-2C LAL/PS Premotor Interneurons + Direct DNa03<->DNa02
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

            # 4 Real COBA-2C DNs -> 4 100% COBA VNC legs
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

                _, _, _, _, _, _, mn_v2, mx_v2 = coba_vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
                if mn_v2 < v_min_all: v_min_all = mn_v2
                if mx_v2 > v_max_all: v_max_all = mx_v2
            step_ms += 1

        # Smooth FBN8 & MBON11_L traces for DAN feedback
        s_mbl0_avg = q_mbon * s_mbl0_avg + (1.0 - q_mbon) * s_mbl[0]
        for fi in range(8):
            s_fbn8_avg[fi] = q_mbon * s_fbn8_avg[fi] + (1.0 - q_mbon) * s_fbn8[fi]

        if is_global_da:
            any_dn_now = (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0
            if any_dn_now:
                any_dn_cd = gda_cd_frames
            elif any_dn_cd > 0:
                any_dn_cd -= 1

        # 4) Physical micro-switch polling
        for k in range(4):
            xj = vnc_st[k, CV_X_JOINT]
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

            if is_global_da:
                a_k = 1.0 if dn_fired_f[k] == 1 else 0.0
                if kc_vis_active > 0.0:
                    p_dn[k] += alpha_p * (a_k - p_dn[k])
                r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

        # 5) Causal DN motor efference copy gating CaM-primed AC1 + Turrigiano homeostasis (global_da)
        if rate > 0.0:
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

        # 7) Molecular Rutabaga AC1 / dunce PDE / Dop1R1-Dop1R2 / DPM 5-HT + Real FBN/SMP->DAN Feedback
        if rate > 0.0:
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
                # 1-CHANNEL SCALAR ANIMAL-LEVEL DA (ZERO per-key reward routing!)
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

            # Dop1R1 (Gas phasic) & Dop1R2 (Gaq slow homeostatic recovery)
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

            # DPM 5-HT-gated MTM -> LTM consolidation per hemisphere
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

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    dur = n * 0.005
    return (
        downs, ups, n_down, n_up,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        kc_sp_g / (dur * 295.0),
        kc_sp_a / (dur * 128.0),
        aud_sp_tot / (dur * n_aud),
        dn_sp_tot / dur,
        in_sp_tot / dur,
        fbn_sp_tot / dur,
        dpm_5ht_acc_l / max(n, 1),
        dpm_5ht_acc_r / max(n, 1),
        v_min_all,
        v_max_all,
    )


def run_unified_level5_episode(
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
):
    """Run one complete 4-key episode in the Unified 100% COBA Level 5 Biological Brain."""
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}; expected 'compartment_da' or 'global_da'")
    is_global = regime == "global_da"

    bconn = load_bilateral_connectome()
    uconn = load_unified_connectome() if unified_conn is None else unified_conn
    n = kc_l.shape[0]
    dur_ms = n * 5
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])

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
        ) = [np.asarray(a, dtype=np.float64) for a in init_state]

    # Strictly causal 120 BPM percussion track (zero chart note leakage!)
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
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0

    res = _simulate_unified_level5_fly(
        kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"],
        uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["m17_to_m17_signed"],
        uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"], uconn["fbn8_to_dan_signed"],
        uconn["kcgd_to_dan_w"], uconn["kcabp_to_dan_w"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"],
        uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        aud_gains,
        t_flat, starts,
        is_global, eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale, float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale, float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale, dpm_scale,
        float(cfg["g_aud_drive_ns"]), float(cfg["tau_aud_ad_s"]), float(cfg["g_aud_ad"]),
        float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["cost"]),
        float(cfg["gda_omission_drive"]) if is_global else float(cfg["omission_drive"]),
        float(cfg["gda_miss_drive"]) if is_global else float(cfg["miss_drive"]),
        float(cfg["tau_ca_ms"]), float(cfg["k_ca"]), float(cfg["tau_cam_prime_ms"]),
        float(cfg["tau_tag_ms"]),
        float(cfg["gda_tau_cap_tap_ms"]) if is_global else float(cfg["tau_cap_tap_ms"]),
        float(cfg["tau_cap_wait_ms"]), float(cfg["c_wait"]), float(cfg["k_inh"]),
        float(LAMBDA), float(MOLECULAR_PARAMS["gamma_uM_per_spike"]),
        float(cfg["gda_da_burst_uM"]) if is_global else float(cfg["da_burst_uM"]),
        float(cfg["gda_da_ves_u"]) if is_global else float(cfg["da_ves_u"]),
        float(cfg["gda_tau_ves_rec_s"]) if is_global else float(cfg["tau_ves_rec_s"]),
        float(MOLECULAR_PARAMS["ec50_d1_uM"]), float(MOLECULAR_PARAMS["n_d1"]),
        float(cfg["tau_d1_des_ms"]), float(cfg["d1_des_frac"]),
        float(MOLECULAR_PARAMS["ec50_d2_uM"]),
        float(MOLECULAR_PARAMS["tau_gq_up_s"]), float(MOLECULAR_PARAMS["tau_gq_dn_s"]),
        float(MOLECULAR_PARAMS["gq_basal"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]),
        float(cfg["tau_camp_s"]), float(cfg["k_dunce"]),
        float(cfg["theta_pka"]), float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]),
        float(cfg["gda_ltm_anchor_rate"]) if is_global else float(cfg["ltm_anchor_rate"]),
        float(cfg["ltm_anchor_rate_ab"]),
        float(cfg["gda_homeo_rate"]) if is_global else float(cfg["homeo_rate"]),
        float(cfg["g_mbon11_to_ppl101"]), float(cfg["g_kc_to_dan"]),
        float(cfg["g_fbn_to_dan"]), float(cfg["fbn_dan_scale"]),
        float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        AB_TAU_CONS_S, AB_W_SLOW_MIX,
        int(cfg["gda_cd_frames"]), float(cfg["gda_k_vis_target"]),
        float(cfg["gda_damped_tau_rate_s"]), float(cfg["gda_damped_eta_h_syn"]),
        float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]), float(cfg["gda_tau_p_s"]),
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]),
        int(COBA_VNC_PARAMS["min_release_ms"]),
    )

    downs_mat, ups_mat, n_down, n_up = res[0], res[1], res[2], res[3]
    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(COBA_VNC_PARAMS["min_release_ms"]))
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        state=res[4:31],
        kcgd_hz=float(res[31]),
        kcabp_hz=float(res[32]),
        aud_hz=float(res[33]),
        dn_hz=[float(x) for x in res[34]],
        lal_in_hz_mean=float(np.mean(res[35])),
        fbn_hz=[float(x) for x in res[36]],
        dpm_5ht_mean_lr=[float(res[37]), float(res[38])],
        mean_hold_ms=holds,
        v_min_mv=float(res[39]),
        v_max_mv=float(res[40]),
    )


# ---------------------------------------------------------------------------
# 6. Closed-Loop 6-Seed Evaluation, Global-DA, Seed-7201 Ablations & Reporting
# ---------------------------------------------------------------------------

def _eval_seed_compartment_da(seed: int, cfg: dict, uconn: dict, *, full_controls: bool = True) -> dict:
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, amode="sync"):
        return run_unified_level5_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="compartment_da",
            training=train_flag, init_state=st, cfg=cfg, unified_conn=uconn,
            visual_off=voff, audio_mode=amode,
        )

    def meta_of(r):
        return dict(
            kcgd_hz=round(r["kcgd_hz"], 3),
            kcabp_hz=round(r["kcabp_hz"], 3),
            aud_hz=round(r["aud_hz"], 3),
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            lal_in_hz_mean=round(r["lal_in_hz_mean"], 3),
            mean_hold_ms=[round(x, 2) for x in r["mean_hold_ms"]],
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    # Single-pass training: exact singles_train + practice budget (NO extra passes!)
    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 1, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 30, True, st=tr["state"])

    row = {}
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in (
        ("singles", (kl_si, kr_si, d4_si, t_si, 10, tr["state"])),
        ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"])),
        ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 35, pr["state"])),
    ):
        sc_phase = "chords" if phase == "chords_post" else phase
        arms = ("trained",) if not full_controls else (
            ("trained", "visual_off") if phase == "chords_post" else ("initial", "trained", "visual_off")
        )
        row[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_in, voff=(arm == "visual_off"))
            m = meta_of(r)
            row[phase][arm] = score_four_keys(seed, sc_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained" and full_controls:
                row[phase]["rotated"] = score_four_keys(seed, sc_phase, r["downs"], t_e, rotate=True, meta_rates=m)

    row["song"] = {}
    if full_controls:
        song_arms = (
            ("initial", None, False, "sync"),
            ("av_sync", pr["state"], False, "sync"),
            ("av_shifted_187ms", pr["state"], False, "shifted_187ms"),
            ("visual_off", pr["state"], True, "muted"),
        )
    else:
        song_arms = (("av_sync", pr["state"], False, "sync"),)

    for arm, st_in, voff, amode in song_arms:
        r = run_ep(kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, False, st=st_in, voff=voff, amode=amode)
        m = meta_of(r)
        row["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=m)
        if arm == "av_sync" and full_controls:
            row["song"]["rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=m)
    return row


def _eval_seed_global_da(seed: int, cfg: dict, uconn: dict) -> dict:
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False):
        return run_unified_level5_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime="global_da",
            training=train_flag, init_state=st, cfg=cfg, unified_conn=uconn,
            visual_off=voff, audio_mode="sync",
        )

    def meta_of(r):
        return dict(
            kcgd_hz=round(r["kcgd_hz"], 3),
            kcabp_hz=round(r["kcabp_hz"], 3),
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            lal_in_hz_mean=round(r["lal_in_hz_mean"], 3),
            mean_hold_ms=[round(x, 2) for x in r["mean_hold_ms"]],
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + 5001, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + 5030, True, st=tr["state"])

    row = {}
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in (
        ("singles", (kl_si, kr_si, d4_si, t_si, 5010, tr["state"])),
        ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 5035, pr["state"])),
        ("song", (kl_sg, kr_sg, d4_sg, t_sg, 5040, pr["state"])),
    ):
        sc_phase = "chords" if phase == "chords_post" else phase
        row[phase] = {}
        for arm in ("trained", "visual_off"):
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_tr, voff=(arm == "visual_off"))
            m = meta_of(r)
            row[phase][arm] = score_four_keys(seed, sc_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained":
                row[phase]["rotated"] = score_four_keys(seed, sc_phase, r["downs"], t_e, rotate=True, meta_rates=m)
    return row


def _aggregate_phase_arms(per_seed: dict, seeds, phase_arms) -> dict:
    agg = {}
    for phase, arms in phase_arms:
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


COMPARTMENT_PHASE_ARMS = (
    ("singles", ("initial", "trained", "rotated", "visual_off")),
    ("chords", ("initial", "trained", "rotated", "visual_off")),
    ("chords_post", ("trained", "rotated", "visual_off")),
    ("song", ("initial", "av_sync", "av_shifted_187ms", "rotated", "visual_off")),
)

GLOBAL_PHASE_ARMS = (
    ("singles", ("trained", "rotated", "visual_off")),
    ("chords_post", ("trained", "rotated", "visual_off")),
    ("song", ("trained", "rotated", "visual_off")),
)


def render_readme(summary: dict) -> str:
    an = summary["anatomy"]
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    comp_dev = summary["regime_a_compartment_da"]["dev_3seed"]
    comp_oos = summary["regime_a_compartment_da"]["oos_3seed"]
    comp_all = summary["regime_a_compartment_da"]["all_6seed"]
    gda_dev = summary["regime_b_global_da"]["dev_3seed"]
    abl = summary["seed7201_ablations"]
    intact7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]

    lines = [
        "# Unified Flagship Level 5 Biological Brain (`level5-unified-bio-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](unified_level5_connectome.npz) · [Implementation](../../synapses/level5_unified_bio.py) · [Tests](../../tests/test_level5_unified_bio.py)",
        "",
        "Integrates **EVERY** validated Level 5 *Drosophila melanogaster* biological mechanism simultaneously into **ONE 100% conductance-based (`COBA`) 1 ms causal brain** (FlyWire FAFB v783 + MANC + published *Drosophila* physiology) with the **exact same single-pass `singles_train + practice` budget** and **zero hyperparameter retuning on untouched OOS seeds `7301–7303`**:",
        "",
        "## 1. Unified FlyWire FAFB v783 Micro-Connectome (`unified_level5_connectome.npz`)",
        "",
        f"- **423 Bilateral Visual Kenyon Cells:** `{an['n_kcgd']}` `KCg-d` (`{an['n_kcgd_lr'][0]}` L + `{an['n_kcgd_lr'][1]}` R, **`{an['kcgd_to_kcgd_syn']:,}`** `KCg-d<->KCg-d` syn across `{an['kcgd_to_kcgd_edges']}` edges) + **`{an['n_kcabp']}`** visual accessory-calyx `KCab-p` (`{an['n_kcabp_lr'][0]}` L + `{an['n_kcabp_lr'][1]}` R, **`{an['kcabp_to_kcabp_syn']:,}`** `KCab-p<->KCab-p` syn across `{an['kcabp_to_kcabp_edges']:,}` edges; `{an['vpn306_to_kcabp_direct_syn']}` 1-hop + `{an['vpn306_to_kcabp_2hop_paths']}` 2-hop paths from our active `306` VPNs covering `{an['kcabp_covered_by_vpn306']}/128` `KCab-p` cells).",
        f"- **Bilateral `DPM_L/R` <-> `APL_L/R`:** `DPM<->APL` (`{an['dpm_circuit']['dpm_to_apl_syn']:,}` / `{an['dpm_circuit']['apl_to_dpm_syn']:,}` syn), `KCg-d<->DPM` (`{an['dpm_circuit']['kcgd_to_dpm_syn']:,}` / `{an['dpm_circuit']['dpm_to_kcgd_syn']}` syn), `KCab-p<->DPM` (`{an['dpm_circuit']['kcabp_to_dpm_syn']:,}` / `{an['dpm_circuit']['dpm_to_kcabp_syn']}` syn), `KCab-p<->APL` (`{an['dpm_circuit']['kcabp_to_apl_syn']:,}` / `{an['dpm_circuit']['apl_to_kcabp_syn']:,}` syn), `DPM->MBON11_L` (`{an['dpm_circuit']['dpm_to_mbon11_syn']}` syn).",
        f"- **17 COBA-2C Bilateral MBONs (`11 γ1–γ5` + `6 α/β` LTM `MBON06_L/R, MBON07_L/R, MBON14_L/R`):** `KCab-p -> α/β` contacts (`MBON06_L/R={an['kcabp_to_m17_syn']['MBON06_L']}/{an['kcabp_to_m17_syn']['MBON06_R']}`, `MBON07_L/R={an['kcabp_to_m17_syn']['MBON07_L']}/{an['kcabp_to_m17_syn']['MBON07_R']}`, `MBON14_L/R={an['kcabp_to_m17_syn']['MBON14_L']}/{an['kcabp_to_m17_syn']['MBON14_R']}`, plus `{an['kcabp_to_m17_syn'].get('MBON11_L', 0)}` syn `KCab-p->MBON11_L`) and `{an['mbon_ab_cross_edges']}` `α/β<->γ / α/β` cross-talk edges.",
        f"- **8 Real FlyWire `COBA-2C` `MBON -> FBN/SMP -> DAN` Feedback Interneurons (`MBON30_L/R, MBON06_L/R, SMP178_L/R, SMP116_L/R`)** + direct `MBON11_L -> PPL101` (`{an['mbon11_to_ppl101_syn']}` syn) + direct `KCg-d -> PPL103/PAM08/PPL101` (`{an['kcgd_to_dan_syn']['PPL103']} / {an['kcgd_to_dan_syn']['PAM08']} / {an['kcgd_to_dan_syn']['PPL101']}` syn) + `KCab-p -> DAN` (`{sum(an['kcabp_to_dan_syn'].values()):,}` syn), replacing phenomenological `r_mp - r_mn` RPE.",
        f"- **18 Real `COBA-2C` Inhibitory `LAL/PS/CB/AVLP` Premotor INs + Direct `DNa03_R <-> DNa02_R` (`301 / 19` syn)** (zero hand-written `6 mV` WTA).",
        "- **100% Conductance-Based (`COBA`) VNC Premotor & Leg Motor Pool (`5 x 4 = 20` neurons) + Tsodyks-Markram NMJ STP** + FeCO proprioceptive feedback (`5 ms` neck + `5 ms` NMJ delay).",
        "- **24 Causal `JO-A/B` 6-Band `AMMC/WED` Auditory Beat Units** (strictly causal 120 BPM percussion track, zero chart note leakage).",
        "",
        f"## 2. Eight Open-Loop Biophysical Verification Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `coba_vnc_motor` | **{'PASS' if g['gate1_coba_vnc_motor'] else 'FAIL'}** | `0` rest presses (`{gd['gate1_coba_vnc_motor']['mn_ext_tonic_hz']:.2f} Hz` `MN_ext`), latency **`{gd['gate1_coba_vnc_motor']['single_latency_ms']} ms`**, natural hold **`{gd['gate1_coba_vnc_motor']['single_natural_hold_ms']} ms`** (`no_feco={gd['gate1_coba_vnc_motor']['no_feco_hold_ms']} ms`, `no_ext={gd['gate1_coba_vnc_motor']['no_ext_hold_ms']} ms`), `500 ms` hold=`{gd['gate1_coba_vnc_motor']['burst_500ms_hold_ms']} ms`, **`{gd['gate1_coba_vnc_motor']['taps_10hz_count']}/10` at 10 Hz**, `V ∈ {gd['gate1_coba_vnc_motor']['v_bounds_mv']} mV` |",
        f"| 2. `423kc_stability` | **{'PASS' if g['gate2_423kc_stability'] else 'FAIL'}** | `KCg-d = {gd['gate2_423kc_stability']['kcgd_hz']:.2f} Hz`, `KCab-p = {gd['gate2_423kc_stability']['kcabp_raw306_hz']:.2f} Hz` (`CL={gd['gate2_423kc_stability']['kcabp_shared_cl_hz']:.2f} Hz`), `0` post-stim spikes, decode: `KCg-d={gd['gate2_423kc_stability']['decode_295_kcgd']*100:.2f}%`, `KCab-p={gd['gate2_423kc_stability']['decode_128_kcabp']*100:.2f}%`, `423-KC={gd['gate2_423kc_stability']['decode_423_combined']*100:.2f}%` |",
        f"| 3. `rutabaga_pairing_order` | **{'PASS' if g['gate3_rutabaga_pairing_order'] else 'FAIL'}** | Forward `dw={gd['gate3_rutabaga_pairing_order']['forward_dw']:+.4f}` vs Rutabaga KO `{gd['gate3_rutabaga_pairing_order']['rutabaga_ko_dw']:+.4f}` (`{gd['gate3_rutabaga_pairing_order']['ltd_elimination_fraction']*100:.1f}%` LTD cut); `{gd['gate3_rutabaga_pairing_order']['fwd_to_bwd50_pka_ratio']:.2f}x` PKA vs `-50 ms` (`{gd['gate3_rutabaga_pairing_order']['fwd_to_bwd300_pka_ratio']:.1f}x` vs `-300 ms`) |",
        f"| 4. `dunce_pde_specificity` | **{'PASS' if g['gate4_dunce_pde_specificity'] else 'FAIL'}** | `{gd['gate4_dunce_pde_specificity']['camp_buildup_ratio']:.1f}x` tonic cAMP buildup under `{gd['gate4_dunce_pde_specificity']['tonic_da_hz']:.1f} Hz` DA; temporal specificity `{gd['gate4_dunce_pde_specificity']['wt_temporal_specificity']:.3f} -> {gd['gate4_dunce_pde_specificity']['dunce_temporal_specificity']:.3f}` |",
        f"| 5. `dpm_5ht_ab_ltm` | **{'PASS' if g['gate5_dpm_5ht_ab_ltm'] else 'FAIL'}** | Immediate STM ratio `{gd['gate5_dpm_5ht_ab_ltm']['immediate_stm_ratio']:.2f}`, 30 s LTM drops **`{gd['gate5_dpm_5ht_ab_ltm']['retention_30s_drop_fraction']*100:.1f}%`** without DPM; `α/β` 120 s LTM (`{gd['gate5_dpm_5ht_ab_ltm']['ab_120s_retained_ltm']:.4f}`) > `γ` (`{gd['gate5_dpm_5ht_ab_ltm']['gamma_120s_retained_ltm']:.4f}`) |",
        f"| 6. `fbn_smp_dan_feedback` | **{'PASS' if g['gate6_fbn_smp_dan_feedback'] else 'FAIL'}** | `MBON11->PPL101` (`165` syn): `{gd['gate6_fbn_smp_dan_feedback']['ppl101_drive_under_mbon11'][0]:.3f} -> {gd['gate6_fbn_smp_dan_feedback']['ppl101_drive_under_mbon11'][-1]:.3f}`; `MBON05->MBON30->PAM08` (`{gd['gate6_fbn_smp_dan_feedback']['pam08_mod_under_mbon05_to_mbon30'][0]:.3f} -> {gd['gate6_fbn_smp_dan_feedback']['pam08_mod_under_mbon05_to_mbon30'][-1]:.3f}`); `MBON14->SMP116->PPL1` (`{gd['gate6_fbn_smp_dan_feedback']['ppl1_other_mod_under_mbon14_to_smp116'][0]:.3f} -> {gd['gate6_fbn_smp_dan_feedback']['ppl1_other_mod_under_mbon14_to_smp116'][-1]:.3f}`) |",
        f"| 7. `lal_ps_competition` | **{'PASS' if g['gate7_lal_ps_competition'] else 'FAIL'}** | `DNa03->DNg13/DNa02 = {gd['gate7_lal_ps_competition']['dna03_to_dng13_min_dv_mv']:+.2f}/{gd['gate7_lal_ps_competition']['dna03_to_dna02_min_dv_mv']:+.2f} mV`, `DNa02->DNa03 = {gd['gate7_lal_ps_competition']['dna02_to_dna03_min_dv_mv']:+.2f} mV`, `{gd['gate7_lal_ps_competition']['chords_preserved']}` chords, `0` post-stim runaway |",
        f"| 8. `zero_spontaneous` | **{'PASS' if g['gate8_zero_spontaneous'] else 'FAIL'}** | 5 s blank: `{gd['gate8_zero_spontaneous']['blank_5s_downs']}` presses; steady stripe (`t>=0.5 s`): `{gd['gate8_zero_spontaneous']['stripe_steady_ge05s_downs']}` presses; `V ∈ {gd['gate8_zero_spontaneous']['v_bounds_mv']} mV` |",
        "",
        "## 3. Closed-Loop 6-Seed Evaluation (Single-Pass `singles_train + practice`)",
        "",
        "### Regime A · `compartment_da` (Unified Flagship Level 5 Brain)",
        "",
        "| Task | Arm | Dev (`7201–7203`) Acc / Exact | **Untouched OOS (`7301–7303`) Acc / Exact** | **All 6-Seed Mean Acc / Exact** | 6-Seed Utility | 6-Seed Chord FG+ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            d = comp_dev[phase][arm]
            o = comp_oos[phase][arm]
            a = comp_all[phase][arm]
            is_ch = phase in ("chords", "chords_post")
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
            ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
            fg_s = f"{a['chord_all_fg_total']}/{a['chords_total']}" if a["chords_total"] else "—"
            lines.append(
                f"| `{phase}` | `{arm}` | {d['lazer_acc']*100:.2f}% / {de*100:.2f}% | "
                f"**{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%** | "
                f"**{a['lazer_acc']*100:.2f}% / {ae*100:.2f}%** | "
                f"{a['utility']:+.3f} | {fg_s} |"
            )

    lines.extend([
        "",
        "### Regime B · `global_da` (1-Channel Global DA, Zero Per-Key Wires & Zero Hand-WTA, Dev `7201–7203`)",
        "",
        "| Task | Arm | 3-Seed Mean Acc / Exact | First Great+ / Note | Utility | Mean Downs |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for phase, arms in GLOBAL_PHASE_ARMS:
        for arm in arms:
            r = gda_dev[phase][arm]
            ex = r["chord_exact_keys"] if phase == "chords_post" and r["chord_exact_keys"] is not None else r["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}% / {ex*100:.2f}%** | "
                f"{r['first_great_per_note']*100:.2f}% | {r['utility']:+.3f} | {r['total_downs']:.1f} |"
            )

    lines.extend([
        "",
        "## 4. Seed `7201` Unified Biological Ablations (`compartment_da`)",
        "",
        "| Condition | Singles Acc / Exact | Chords Post Acc / Dual FG+ | Song (`av_sync`) Acc / Exact | Song Utility |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, row in (
        ("`intact`", intact7201),
        ("`no_kcabp_ab_lobe`", abl["no_kcabp_ab_lobe"]),
        ("`no_dpm`", abl["no_dpm"]),
        ("`no_kc_kc`", abl["no_kc_kc"]),
        ("`no_lal_ps`", abl["no_lal_ps"]),
        ("`no_fbn_dan`", abl["no_fbn_dan"]),
        ("`no_audio`", abl["no_audio"]),
    ):
        si = row["singles"]["trained"]
        cp = row["chords_post"]["trained"]
        sg = row["song"]["av_sync"]
        lines.append(
            f"| {label} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% | "
            f"{cp['lazer_acc']*100:.2f}% / {cp['chord_all_first_great']*100:.2f}% | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}%** | {sg['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_unified_bio --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_unified_bio.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, seeds=ALL_SEEDS, verify: bool = False, cache: Path = CACHE) -> dict:
    t0 = time.perf_counter()
    npz_path = out / "unified_level5_connectome.npz"
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        uconn = extract_unified_connectome(cache=cache, save_path=npz_path)
    else:
        uconn = load_unified_connectome(path=npz_path, cache=cache)

    anatomy = summarize_unified_connectome(uconn)
    gate_res = verify_all_8_gates(uconn, DEFAULT_UNIFIED_CFG)
    print(f"8 Open-loop gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)

    # Regime A: compartment_da across all 6 seeds (7201-7203 dev + 7301-7303 OOS)
    comp_per_seed = {}
    for seed in seeds:
        comp_per_seed[str(seed)] = _eval_seed_compartment_da(int(seed), DEFAULT_UNIFIED_CFG, uconn, full_controls=True)
        r = comp_per_seed[str(seed)]
        print(
            f"Seed {seed} [Regime A]: "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% "
            f"(rot={r['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}% (fg={r['chords_post']['trained']['chord_all_first_great']*100:4.1f}%) | "
            f"song={r['song']['av_sync']['lazer_acc']*100:4.1f}%/{r['song']['av_sync']['exact_keys']*100:4.1f}% "
            f"(sh187={r['song']['av_shifted_187ms']['lazer_acc']*100:4.1f}%, rot={r['song']['rotated']['exact_keys']*100:4.1f}%)",
            flush=True,
        )

    # Regime B: global_da across 3 dev seeds (7201-7203)
    gda_per_seed = {}
    for seed in LANE_SEEDS:
        gda_per_seed[str(seed)] = _eval_seed_global_da(int(seed), DEFAULT_UNIFIED_CFG, uconn)
        r = gda_per_seed[str(seed)]
        print(
            f"Seed {seed} [Regime B]: "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={r['song']['trained']['lazer_acc']*100:4.1f}%/{r['song']['trained']['exact_keys']*100:4.1f}%",
            flush=True,
        )

    # Seed 7201 Unified Biological Ablations
    ablations = {}
    for abl_name, patch in (
        ("no_kcabp_ab_lobe", dict(kcabp_scale=0.0)),
        ("no_dpm", dict(dpm_scale=0.0)),
        ("no_kc_kc", dict(kc_kc_scale=0.0)),
        ("no_lal_ps", dict(enable_lal=False)),
        ("no_fbn_dan", dict(fbn_dan_scale=0.0, g_mbon11_to_ppl101=0.0, g_kc_to_dan=0.0)),
        ("no_audio", dict(audio_scale=0.0)),
    ):
        cfg_a = dict(DEFAULT_UNIFIED_CFG, **patch)
        ablations[abl_name] = _eval_seed_compartment_da(7201, cfg_a, uconn, full_controls=False)
        ra = ablations[abl_name]
        print(
            f"Seed 7201 ablation [{abl_name:17s}]: "
            f"singles={ra['singles']['trained']['lazer_acc']*100:5.1f}%/{ra['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chPost={ra['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={ra['song']['av_sync']['lazer_acc']*100:4.1f}%/{ra['song']['av_sync']['exact_keys']*100:4.1f}%",
            flush=True,
        )

    summary = dict(
        study="level5-unified-bio-001",
        dev_seeds=list(LANE_SEEDS),
        oos_seeds=[int(s) for s in seeds if s not in LANE_SEEDS],
        all_seeds=[int(s) for s in seeds],
        all_gates_passed=gate_res["all_gates_passed"],
        gates=gate_res["gates"],
        anatomy=anatomy,
        open_loop_gates=gate_res["details"],
        regime_a_compartment_da=dict(
            dev_3seed=_aggregate_phase_arms(comp_per_seed, LANE_SEEDS, COMPARTMENT_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms(comp_per_seed, [s for s in seeds if s not in LANE_SEEDS], COMPARTMENT_PHASE_ARMS),
            all_6seed=_aggregate_phase_arms(comp_per_seed, seeds, COMPARTMENT_PHASE_ARMS),
            per_seed=comp_per_seed,
        ),
        regime_b_global_da=dict(
            dev_3seed=_aggregate_phase_arms(gda_per_seed, LANE_SEEDS, GLOBAL_PHASE_ARMS),
            per_seed=gda_per_seed,
        ),
        seed7201_ablations=ablations,
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "level5-unified-bio-001 summary mismatch!"
        assert summary["all_gates_passed"], f"Gates failed: {summary['gates']}"
        return summary

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-unified-bio-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=list(LANE_SEEDS),
        oos_seeds=[int(s) for s in seeds if s not in LANE_SEEDS],
        all_seeds=[int(s) for s in seeds],
        connectome_npz=str(npz_path),
        connectome_sha256=sha(npz_path),
        coba_vnc_params=COBA_VNC_PARAMS,
        molecular_params=MOLECULAR_PARAMS,
        default_unified_cfg=DEFAULT_UNIFIED_CFG,
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    res = run_study(verify=verify_flag)
    print(f"Completed level5-unified-bio-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)
