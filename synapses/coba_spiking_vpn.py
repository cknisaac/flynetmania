"""Conductance-Based Two-Compartment (COBA-2C) Dendritic Biophysics & Spiking Lobula/VPN
Projection Layer (`spiking-vpn-coba-001`).

Closes the last two stylized point-LIF / rate-VPN approximations in the adult female
*Drosophila melanogaster* FlyWire FAFB v783 + MANC rhythm-swarm brain using pure CPU
+ Numba 1 ms causal semi-implicit / exponential-Euler integration:

  1. **Spiking Lobula/VPN Projection Layer (`1 ms` LIF VPNs):**
     - `spiking_vpn_step_1ms` & `spiking_vpn_layer`: Converts 200 Hz graded lobula/FlyVis
       visual streams `(T, N_vpn)` into true 1 ms binary presynaptic spike trains via
       causal onset adaptation (`tau_ad = 100 ms`, `g_ad = 1.15`) + conductance-based
       LIF with K+ spike-frequency adaptation (`E_K = -80 mV`, `tau_sfa = 120 ms`).
     - Fires at physiological rates (`5–45 Hz` on visual onset) and strictly `0` spikes
       on steady-state stationary stripes (`t >= 0.5 s`).
     - Supports both direct raw VPN streams `(T, N_vpn)` (e.g., `254` right-eye VPNs
       projected via FlyWire v783 `proj_to_kc_right`) and spiking-afferent KC/DN
       frontends on archived `runs/bio-lanes-001/` + `runs/bio-lanes-bilateral-001/`.

  2. **Conductance-Based Two-Compartment (COBA-2C) Neurons (`coba_2c_step_1ms`):**
     Grounded in *Drosophila* single-neuron electrophysiology (Gouwens & Wilson 2009;
     Turner et al. 2008; Hige et al. 2015; Rayshubskiy et al. 2024):
     - **Dendritic compartment (`V_d`):** Receives synaptic conductances `g_exc(t)`
       (`E_exc = 0.0 mV`, ACh), `g_inh(t)` (`E_inh = -70.0 mV`, GABA / GluCl-alpha),
       leak `g_L,d` (`E_L = -55.0 mV`), and axial coupling `g_c (V_s - V_d)`.
       Because `g_exc` and `g_inh` enter `G_d = g_L,d + g_exc + g_inh + g_c`, divisive
       dendritic shunting and sublinear 2-lane chord compression emerge naturally from
       Ohm's law (replacing the artificial L2 division formula on MBON dendrites!).
     - **Somatic / Spike-Initiation Zone compartment (`V_s`):** Coupled to dendrite via
       `g_c (V_d - V_s)`, with `V_th = -45.0 mV`, `V_reset = -60.0 mV`, absolute
       refractory period, and true conductance-based K+ AHP `g_ahp(t)(E_K - V_s)`
       (`E_K = -80.0 mV`, `tau_ahp = 90 ms`).
     - **Unconditionally stable 1 ms 2x2 semi-implicit Backward-Euler / exact exp-Euler:**
       By the M-matrix inverse-positivity theorem, guarantees `E_K <= V_d, V_s <= E_exc`
       for ANY non-negative conductance magnitude (and `E_inh <= V_d` when `g_ahp = 0`).

Drop-in `@njit` primitives exported for the unified 6-seed brain:
  - `pack_coba_2c_coeffs`, `coba_2c_step_1ms`
  - `pack_spiking_vpn_coeffs`, `spiking_vpn_step_1ms`, `spiking_vpn_layer`
  - `pack_coba_kc_coeffs`, `coba_kc_step_1ms`, `spiking_vpn_to_coba_kc_stream`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, events
from behavior.screens import write
from vision.bilateral_connectome import evaluate_4lane_decode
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
    load_bilateral_lane_stream,
)
from .bio_lanes_study import score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX, MBON7_ORDER
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .vnc_motor import DN_ORDER, verify_switch_events
from .vnc_premotor_circuit import (
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/spiking-vpn-coba-001")
STRIPE_ARCHIVE = Path("results/visual-delay-001/activity_0.npz")

# Reversal potentials & spike constants (mV)
E_EXC_MV = 0.0    # Cholinergic ACh / nAChR
E_INH_MV = -70.0  # GABA_A / GluCl-alpha Cl-
E_L_MV = -55.0    # Resting leak potential
E_K_MV = -80.0    # K+ AHP / SFA reversal potential
V_TH_MV = -45.0   # SIZ spike threshold
V_RESET_MV = -60.0

# 1) COBA-2C neuron biophysical parameters (pF, nS, mV, ms)
# Note: (nS * mV) * ms / pF = mV identically (unit factor = 1.0).
COBA_2C_PARAMS = dict(
    c_d_pf=15.0,       # Dendritic membrane capacitance (pF); tau_d,0 = 15 ms
    c_s_pf=15.0,       # Somatic/SIZ membrane capacitance (pF); tau_s,0 = 15 ms
    g_l_d_ns=1.0,      # Dendritic leak conductance (nS)
    g_l_s_ns=1.0,      # Somatic/SIZ leak conductance (nS)
    g_c_ns=2.0,        # Dendrite-SIZ axial coupling conductance (nS)
    e_exc_mv=E_EXC_MV,
    e_inh_mv=E_INH_MV,
    e_l_mv=E_L_MV,
    e_k_mv=E_K_MV,
    v_th_mv=V_TH_MV,
    v_reset_mv=V_RESET_MV,
    tau_ahp_ms=90.0,   # K+ AHP conductance decay time constant (ms)
    dg_ahp_ns=0.65,    # K+ AHP conductance increment per somatic spike (nS)
    ref_steps=10,      # Absolute somatic refractory period (ms)
)

# Packed COBA-2C coefficient indices (float64[N_COBA_COEFFS])
CC_INV_CD = 0
CC_INV_CS = 1
CC_GLD = 2
CC_GLS = 3
CC_GC = 4
CC_E_EXC = 5
CC_E_INH = 6
CC_E_L = 7
CC_E_K = 8
CC_V_TH = 9
CC_V_RESET = 10
CC_REF_STEPS = 11
CC_Q_AHP = 12
CC_DG_AHP = 13
N_COBA_COEFFS = 14


def pack_coba_2c_coeffs(params=None, *, dg_ahp_ns=None, ref_steps=None):
    """Pack COBA-2C 1 ms integration coefficients into a flat float64 array."""
    p = dict(COBA_2C_PARAMS)
    if params is not None:
        p.update(params)
    if dg_ahp_ns is not None:
        p["dg_ahp_ns"] = float(dg_ahp_ns)
    if ref_steps is not None:
        p["ref_steps"] = int(ref_steps)
    c = np.empty(N_COBA_COEFFS, dtype=np.float64)
    c[CC_INV_CD] = 1.0 / float(p["c_d_pf"])
    c[CC_INV_CS] = 1.0 / float(p["c_s_pf"])
    c[CC_GLD] = float(p["g_l_d_ns"])
    c[CC_GLS] = float(p["g_l_s_ns"])
    c[CC_GC] = float(p["g_c_ns"])
    c[CC_E_EXC] = float(p["e_exc_mv"])
    c[CC_E_INH] = float(p["e_inh_mv"])
    c[CC_E_L] = float(p["e_l_mv"])
    c[CC_E_K] = float(p["e_k_mv"])
    c[CC_V_TH] = float(p["v_th_mv"])
    c[CC_V_RESET] = float(p["v_reset_mv"])
    c[CC_REF_STEPS] = float(int(p["ref_steps"]))
    c[CC_Q_AHP] = math.exp(-1.0 / float(p["tau_ahp_ms"]))
    c[CC_DG_AHP] = float(p["dg_ahp_ns"])
    return c


@njit(cache=True)
def coba_2c_step_1ms(
    v_d,
    v_s,
    g_ahp,
    ref,
    g_d_exc,
    g_d_inh,
    g_s_exc,
    g_s_inh,
    coeffs,
):
    """Advance ONE two-compartment conductance-based (COBA-2C) neuron by 1 ms.

    Uses unconditionally stable 2x2 semi-implicit Backward Euler when active and exact
    exponential Euler for dendritic evolution during somatic refractory + K+ AHP decay.
    Analytically guarantees `E_K <= V_d, V_s <= E_exc` for ANY non-negative conductances
    (and `E_inh <= V_d <= E_exc` whenever `g_ahp == 0` and initial voltages are in range).

    Returns:
        (v_d_new, v_s_new, g_ahp_new, ref_new, spiked)
    """
    ge_d = g_d_exc if g_d_exc > 0.0 else 0.0
    gi_d = g_d_inh if g_d_inh > 0.0 else 0.0
    ge_s = g_s_exc if g_s_exc > 0.0 else 0.0
    gi_s = g_s_inh if g_s_inh > 0.0 else 0.0

    inv_cd = coeffs[CC_INV_CD]
    inv_cs = coeffs[CC_INV_CS]
    gld = coeffs[CC_GLD]
    gls = coeffs[CC_GLS]
    gc = coeffs[CC_GC]
    e_exc = coeffs[CC_E_EXC]
    e_inh = coeffs[CC_E_INH]
    e_l = coeffs[CC_E_L]
    e_k = coeffs[CC_E_K]
    v_th = coeffs[CC_V_TH]
    v_reset = coeffs[CC_V_RESET]
    ref_steps = int(coeffs[CC_REF_STEPS])
    g_ahp_n = coeffs[CC_Q_AHP] * g_ahp

    if ref > 0:
        v_s_n = v_reset
        ref_n = ref - 1
        spiked = 0
        gd = gld + ge_d + gi_d + gc
        id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh + gc * v_reset
        vd_inf = id_tot / gd
        v_d_n = vd_inf + (v_d - vd_inf) * math.exp(-inv_cd * gd)
    else:
        gd = gld + ge_d + gi_d + gc
        id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh
        gs = gls + ge_s + gi_s + g_ahp_n + gc
        is_tot = gls * e_l + ge_s * e_exc + gi_s * e_inh + g_ahp_n * e_k

        # Coupled 2x2 semi-implicit Backward Euler (M-matrix: det > 1, A^{-1} >= 0)
        a11 = 1.0 + inv_cd * gd
        a12 = -inv_cd * gc
        a21 = -inv_cs * gc
        a22 = 1.0 + inv_cs * gs
        rhs_d = v_d + inv_cd * id_tot
        rhs_s = v_s + inv_cs * is_tot
        det = a11 * a22 - a12 * a21
        v_d_n = (a22 * rhs_d - a12 * rhs_s) / det
        v_s_n = (-a21 * rhs_d + a11 * rhs_s) / det

        if v_s_n >= v_th:
            v_s_n = v_reset
            ref_n = ref_steps
            g_ahp_n += coeffs[CC_DG_AHP]
            spiked = 1
        else:
            ref_n = 0
            spiked = 0

    return v_d_n, v_s_n, g_ahp_n, ref_n, spiked


# 2) Spiking Lobula/VPN Projection Layer + COBA Visual KC Parameters
SPIKING_VPN_PARAMS = dict(
    # Spiking 1 ms LIF lobula/VPN neurons (conductance-based with K+ SFA)
    c_vpn_pf=8.0,
    g_l_vpn_ns=1.0,
    e_exc_mv=E_EXC_MV,
    e_l_mv=E_L_MV,
    e_k_mv=E_K_MV,
    v_th_mv=V_TH_MV,
    v_reset_mv=V_RESET_MV,
    vpn_ref_steps=4,
    tau_vpn_ad_s=0.10,       # 100 ms causal onset adaptation (silences steady stripes by 0.5 s)
    g_vpn_ad=1.15,           # > 1.0 for strictly zero steady-state non-negative stripe drive
    g_vpn_drive_ns=260.0,    # Onset-to-ACh conductance gain for KC-projecting VPNs
    tau_vpn_sfa_ms=120.0,    # K+ SFA decay (caps onset firing to physiological 5-45 Hz)
    dg_vpn_sfa_ns=0.55,      # K+ SFA conductance per VPN spike (nS)
    tau_vpn_syn_ms=15.0,     # Presynaptic VPN -> KC ACh EPSC decay (ms)
    # Direct VPN -> DN spiking pool (4 staggered VPNs per DN channel = 16 spiking VPNs)
    dn_vpn_pool_size=4,
    dn_vpn_pool_gains=(0.85, 1.00, 1.15, 1.30),
    tau_dn_ad_s=0.25,        # Causal OFF-onset adaptation for real NT-signed dn4 drives
    g_vpn_dn_drive_ns=1.35,  # Normalized dn4 onset -> VPN conductance gain (nS)
    dg_vpn_dn_sfa_ns=0.50,
    dn_vpn_ref_steps=5,
    tau_vpn_dn_syn_ms=12.0,  # Presynaptic VPN -> DN ACh EPSC decay (ms)
    # Conductance-based visual KCs (driven exclusively by 1 ms VPN spikes + Hill-APL GABA)
    c_kc_pf=10.0,
    g_l_kc_ns=1.0,
    e_inh_mv=E_INH_MV,
    kc_ref_steps=3,
    g_vpn_to_kc_ns=0.75,     # VPN spike trace -> KC dendritic ACh conductance (nS)
    g_apl_max_ns=1.50,       # Hill-saturated bilateral GABAergic APL max conductance (nS)
    k_apl_sat=0.12,          # Hill half-saturation constant
    tau_apl_ms=20.0,         # APL GABAergic feedback time constant (ms)
    tau_kc_sfa_ms=120.0,     # KC K+ SFA decay (ms)
    dg_kc_sfa_ns=0.35,       # KC K+ SFA increment per spike (nS)
    tau_kc_syn_ms=30.0,      # KC -> MBON cholinergic synaptic decay (ms)
)

# Packed VPN 1 ms step coefficients (float64[N_VPN_COEFFS])
VC_INV_C = 0
VC_GL = 1
VC_E_EXC = 2
VC_E_L = 3
VC_E_K = 4
VC_V_TH = 5
VC_V_RESET = 6
VC_REF_STEPS = 7
VC_Q_SFA = 8
VC_DG_SFA = 9
VC_Q_SYN = 10
N_VPN_COEFFS = 11


def pack_spiking_vpn_coeffs(params=None, *, dg_sfa_ns=None, ref_steps=None, tau_syn_ms=None):
    """Pack 1 ms spiking LIF VPN integration coefficients into a flat float64 array."""
    p = dict(SPIKING_VPN_PARAMS)
    if params is not None:
        p.update(params)
    if dg_sfa_ns is not None:
        p["dg_vpn_sfa_ns"] = float(dg_sfa_ns)
    if ref_steps is not None:
        p["vpn_ref_steps"] = int(ref_steps)
    if tau_syn_ms is not None:
        p["tau_vpn_syn_ms"] = float(tau_syn_ms)
    c = np.empty(N_VPN_COEFFS, dtype=np.float64)
    c[VC_INV_C] = 1.0 / float(p["c_vpn_pf"])
    c[VC_GL] = float(p["g_l_vpn_ns"])
    c[VC_E_EXC] = float(p["e_exc_mv"])
    c[VC_E_L] = float(p["e_l_mv"])
    c[VC_E_K] = float(p["e_k_mv"])
    c[VC_V_TH] = float(p["v_th_mv"])
    c[VC_V_RESET] = float(p["v_reset_mv"])
    c[VC_REF_STEPS] = float(int(p["vpn_ref_steps"]))
    c[VC_Q_SFA] = math.exp(-1.0 / float(p["tau_vpn_sfa_ms"]))
    c[VC_DG_SFA] = float(p["dg_vpn_sfa_ns"])
    c[VC_Q_SYN] = math.exp(-1.0 / float(p["tau_vpn_syn_ms"]))
    return c


# Packed COBA KC + Hill-APL 1 ms step coefficients (float64[N_KC_COEFFS])
KC_INV_C = 0
KC_GL = 1
KC_E_EXC = 2
KC_E_INH = 3
KC_E_L = 4
KC_E_K = 5
KC_V_TH = 6
KC_V_RESET = 7
KC_REF_STEPS = 8
KC_Q_SFA = 9
KC_DG_SFA = 10
KC_Q_SYN = 11
KC_Q_APL = 12
KC_G_APL_MAX = 13
KC_K2_APL = 14
KC_G_VPN_TO_KC = 15
N_KC_COEFFS = 16


def pack_coba_kc_coeffs(params=None):
    """Pack 1 ms COBA visual KC + Hill-APL integration coefficients."""
    p = dict(SPIKING_VPN_PARAMS)
    if params is not None:
        p.update(params)
    c = np.empty(N_KC_COEFFS, dtype=np.float64)
    c[KC_INV_C] = 1.0 / float(p["c_kc_pf"])
    c[KC_GL] = float(p["g_l_kc_ns"])
    c[KC_E_EXC] = float(p["e_exc_mv"])
    c[KC_E_INH] = float(p["e_inh_mv"])
    c[KC_E_L] = float(p["e_l_mv"])
    c[KC_E_K] = float(p["e_k_mv"])
    c[KC_V_TH] = float(p["v_th_mv"])
    c[KC_V_RESET] = float(p["v_reset_mv"])
    c[KC_REF_STEPS] = float(int(p["kc_ref_steps"]))
    c[KC_Q_SFA] = math.exp(-1.0 / float(p["tau_kc_sfa_ms"]))
    c[KC_DG_SFA] = float(p["dg_kc_sfa_ns"])
    c[KC_Q_SYN] = math.exp(-1.0 / float(p["tau_kc_syn_ms"]))
    c[KC_Q_APL] = math.exp(-1.0 / float(p["tau_apl_ms"]))
    c[KC_G_APL_MAX] = float(p["g_apl_max_ns"])
    k_sat = float(p["k_apl_sat"])
    c[KC_K2_APL] = k_sat * k_sat
    c[KC_G_VPN_TO_KC] = float(p["g_vpn_to_kc_ns"])
    return c


@njit(cache=True)
def spiking_vpn_step_1ms(v_vpn, ref_vpn, g_sfa, s_vpn, g_in_exc, coeffs):
    """Advance an array of spiking lobula/VPN LIF neurons by 1 ms in-place (exact exp-Euler).

    Mutates `v_vpn`, `ref_vpn`, `g_sfa`, and `s_vpn` in-place with zero heap allocation
    for direct drop-in inside any 1 ms substep loop.

    Returns:
        (sp_count, v_min, v_max)
    """
    n_u = len(v_vpn)
    inv_c = coeffs[VC_INV_C]
    gl = coeffs[VC_GL]
    e_exc = coeffs[VC_E_EXC]
    e_l = coeffs[VC_E_L]
    e_k = coeffs[VC_E_K]
    v_th = coeffs[VC_V_TH]
    v_reset = coeffs[VC_V_RESET]
    ref_steps = int(coeffs[VC_REF_STEPS])
    q_sfa = coeffs[VC_Q_SFA]
    dg_sfa = coeffs[VC_DG_SFA]
    q_syn = coeffs[VC_Q_SYN]

    sp_count = 0
    v_min = e_exc
    v_max = e_k
    for u in range(n_u):
        s_vpn[u] *= q_syn
        g_sfa[u] *= q_sfa
        if ref_vpn[u] > 0:
            ref_vpn[u] -= 1
            v_vpn[u] = v_reset
        else:
            ge = g_in_exc[u] if g_in_exc[u] > 0.0 else 0.0
            gs = g_sfa[u]
            gtot = gl + ge + gs
            vinf = (gl * e_l + ge * e_exc + gs * e_k) / gtot
            v_new = vinf + (v_vpn[u] - vinf) * math.exp(-inv_c * gtot)
            if v_new >= v_th:
                v_vpn[u] = v_reset
                ref_vpn[u] = ref_steps
                s_vpn[u] += 1.0
                g_sfa[u] += dg_sfa
                sp_count += 1
            else:
                v_vpn[u] = v_new
        vu = v_vpn[u]
        if vu < v_min:
            v_min = vu
        if vu > v_max:
            v_max = vu
    return sp_count, v_min, v_max


@njit(cache=True)
def coba_kc_step_1ms(v_kc, ref_kc, g_sfa, s_kc, s_apl, g_exc_in, coeffs):
    """Advance a hemisphere of COBA visual KCs <-> Hill-saturated GABAergic APL by 1 ms.

    Mutates `v_kc`, `ref_kc`, `g_sfa`, and `s_kc` in-place with zero allocation.

    Returns:
        (s_apl_new, sp_count, v_min, v_max)
    """
    n_u = len(v_kc)
    inv_c = coeffs[KC_INV_C]
    gl = coeffs[KC_GL]
    e_exc = coeffs[KC_E_EXC]
    e_inh = coeffs[KC_E_INH]
    e_l = coeffs[KC_E_L]
    e_k = coeffs[KC_E_K]
    v_th = coeffs[KC_V_TH]
    v_reset = coeffs[KC_V_RESET]
    ref_steps = int(coeffs[KC_REF_STEPS])
    q_sfa = coeffs[KC_Q_SFA]
    dg_sfa = coeffs[KC_DG_SFA]
    q_syn = coeffs[KC_Q_SYN]
    q_apl = coeffs[KC_Q_APL]
    g_apl_max = coeffs[KC_G_APL_MAX]
    k2_apl = coeffs[KC_K2_APL]

    s2 = s_apl * s_apl
    g_apl = g_apl_max * (s2 / (k2_apl + s2))

    sp_count = 0
    v_min = e_exc
    v_max = e_k
    for u in range(n_u):
        s_kc[u] *= q_syn
        g_sfa[u] *= q_sfa
        if ref_kc[u] > 0:
            ref_kc[u] -= 1
            v_kc[u] = v_reset
        else:
            ge = g_exc_in[u] if g_exc_in[u] > 0.0 else 0.0
            gs = g_sfa[u]
            gtot = gl + ge + g_apl + gs
            vinf = (gl * e_l + ge * e_exc + g_apl * e_inh + gs * e_k) / gtot
            v_new = vinf + (v_kc[u] - vinf) * math.exp(-inv_c * gtot)
            if v_new >= v_th:
                v_kc[u] = v_reset
                ref_kc[u] = ref_steps
                s_kc[u] += 1.0
                g_sfa[u] += dg_sfa
                sp_count += 1
            else:
                v_kc[u] = v_new
        vu = v_kc[u]
        if vu < v_min:
            v_min = vu
        if vu > v_max:
            v_max = vu

    s_apl_new = q_apl * s_apl + (float(sp_count) / float(n_u))
    return s_apl_new, sp_count, v_min, v_max


@njit(cache=True)
def spiking_vpn_layer(
    x_vpn,
    g_drive_ns,
    tau_ad_s,
    g_ad,
    polarity,
    coeffs,
    init_ad_to_first=False,
):
    """Run the strictly causal 1 ms spiking LIF Lobula/VPN projection layer on `(T, N_vpn)`.

    Works directly on ANY 200 Hz (5 ms frame) raw VPN stream `(T, N_vpn)` or pre-projected
    sensory stream:
      - `polarity = +1.0`: positive-onset VPNs (`xi = max(x, 0)`, `tr = xi - g_ad * ad`).
      - `polarity = -1.0`: OFF-sensitive negative-onset VPNs (`tr = ad - x`, e.g. `dn4`).

    Returns:
        (s_vpn_5ms[T, N_vpn], sp_counts_5ms[T], v_min, v_max)
    """
    n_frames, n_u = x_vpn.shape
    dt = 0.005
    sub_steps = 5
    q_ad = math.exp(-dt / tau_ad_s)
    e_l = coeffs[VC_E_L]
    e_exc = coeffs[VC_E_EXC]
    e_k = coeffs[VC_E_K]

    ad = np.zeros(n_u, dtype=np.float64)
    if init_ad_to_first and n_frames > 0:
        for u in range(n_u):
            val0 = x_vpn[0, u]
            ad[u] = (val0 if val0 > 0.0 else 0.0) if polarity > 0.0 else val0

    g_in = np.zeros(n_u, dtype=np.float64)
    v_vpn = np.full(n_u, e_l, dtype=np.float64)
    ref_vpn = np.zeros(n_u, dtype=np.int32)
    g_sfa = np.zeros(n_u, dtype=np.float64)
    s_vpn = np.zeros(n_u, dtype=np.float64)

    s_vpn_out = np.empty((n_frames, n_u), dtype=np.float32)
    sp_per_frame = np.zeros(n_frames, dtype=np.int64)
    v_min = e_exc
    v_max = e_k

    for f in range(n_frames):
        for u in range(n_u):
            raw = x_vpn[f, u]
            if polarity > 0.0:
                xi = raw if raw > 0.0 else 0.0
                tr = xi - g_ad * ad[u]
                ad[u] = q_ad * ad[u] + (1.0 - q_ad) * xi
            else:
                tr = ad[u] - raw
                ad[u] = q_ad * ad[u] + (1.0 - q_ad) * raw
            g_in[u] = g_drive_ns * tr if tr > 0.0 else 0.0

        f_sp = 0
        for _ in range(sub_steps):
            sp, vmin_s, vmax_s = spiking_vpn_step_1ms(
                v_vpn, ref_vpn, g_sfa, s_vpn, g_in, coeffs
            )
            f_sp += sp
            if vmin_s < v_min:
                v_min = vmin_s
            if vmax_s > v_max:
                v_max = vmax_s

        sp_per_frame[f] = f_sp
        for u in range(n_u):
            s_vpn_out[f, u] = s_vpn[u]

    return s_vpn_out, sp_per_frame, v_min, v_max


@njit(cache=True)
def _spiking_vpn_to_coba_kc_compiled(
    x_in,
    proj_matrix,
    use_proj,
    g_drive_ns,
    tau_ad_s,
    g_ad,
    vpn_coeffs,
    kc_coeffs,
):
    """Strictly causal 1 ms Spiking LIF VPN -> (optional W_proj) -> COBA Visual KCs."""
    n_frames, n_vpn = x_in.shape
    n_kc = proj_matrix.shape[1] if use_proj else n_vpn
    dt = 0.005
    sub_steps = 5
    q_ad = math.exp(-dt / tau_ad_s)
    e_l = vpn_coeffs[VC_E_L]
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]

    ad = np.zeros(n_vpn, dtype=np.float64)
    g_in = np.zeros(n_vpn, dtype=np.float64)
    v_vpn = np.full(n_vpn, e_l, dtype=np.float64)
    ref_vpn = np.zeros(n_vpn, dtype=np.int32)
    g_sfa_v = np.zeros(n_vpn, dtype=np.float64)
    s_vpn = np.zeros(n_vpn, dtype=np.float64)

    v_kc = np.full(n_kc, e_l, dtype=np.float64)
    ref_kc = np.zeros(n_kc, dtype=np.int32)
    g_sfa_k = np.zeros(n_kc, dtype=np.float64)
    s_kc = np.zeros(n_kc, dtype=np.float64)
    g_kc_exc = np.zeros(n_kc, dtype=np.float64)
    s_apl = 0.0

    s_vpn_5ms = np.empty((n_frames, n_vpn), dtype=np.float32)
    s_kc_5ms = np.empty((n_frames, n_kc), dtype=np.float32)
    vpn_sp_5ms = np.zeros(n_frames, dtype=np.int64)
    kc_sp_5ms = np.zeros(n_frames, dtype=np.int64)
    v_min = 0.0
    v_max = -100.0

    for f in range(n_frames):
        for j in range(n_vpn):
            xi = x_in[f, j]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_ad * ad[j]
            g_in[j] = g_drive_ns * tr if tr > 0.0 else 0.0
            ad[j] = q_ad * ad[j] + (1.0 - q_ad) * xi

        vsp_f = 0
        ksp_f = 0
        for _ in range(sub_steps):
            sp_v, vmn, vmx = spiking_vpn_step_1ms(
                v_vpn, ref_vpn, g_sfa_v, s_vpn, g_in, vpn_coeffs
            )
            vsp_f += sp_v
            if vmn < v_min:
                v_min = vmn
            if vmx > v_max:
                v_max = vmx

            if use_proj:
                for u in range(n_kc):
                    acc = 0.0
                    for j in range(n_vpn):
                        acc += s_vpn[j] * proj_matrix[j, u]
                    g_kc_exc[u] = g_v2k * acc if acc > 0.0 else 0.0
            else:
                for u in range(n_kc):
                    g_kc_exc[u] = g_v2k * s_vpn[u]

            s_apl, sp_k, kmn, kmx = coba_kc_step_1ms(
                v_kc, ref_kc, g_sfa_k, s_kc, s_apl, g_kc_exc, kc_coeffs
            )
            ksp_f += sp_k
            if kmn < v_min:
                v_min = kmn
            if kmx > v_max:
                v_max = kmx

        vpn_sp_5ms[f] = vsp_f
        kc_sp_5ms[f] = ksp_f
        for j in range(n_vpn):
            s_vpn_5ms[f, j] = s_vpn[j]
        for u in range(n_kc):
            s_kc_5ms[f, u] = s_kc[u]

    return s_vpn_5ms, s_kc_5ms, vpn_sp_5ms, kc_sp_5ms, v_min, v_max


def spiking_vpn_to_coba_kc_stream(x_in, params=None, proj_matrix=None):
    """Run causal 1 ms Spiking LIF VPN -> COBA Visual KCs on `(T, N_vpn)` or `(T, N_kc)`."""
    p = dict(SPIKING_VPN_PARAMS)
    if params is not None:
        p.update(params)
    x_arr = np.ascontiguousarray(x_in, dtype=np.float64)
    vpn_coeffs = pack_spiking_vpn_coeffs(p)
    kc_coeffs = pack_coba_kc_coeffs(p)
    if proj_matrix is not None:
        proj = np.ascontiguousarray(proj_matrix, dtype=np.float64)
        use_proj = True
    else:
        proj = np.zeros((1, 1), dtype=np.float64)
        use_proj = False
    s_vpn, s_kc, vpn_sp, kc_sp, v_min, v_max = _spiking_vpn_to_coba_kc_compiled(
        x_arr,
        proj,
        use_proj,
        float(p["g_vpn_drive_ns"]),
        float(p["tau_vpn_ad_s"]),
        float(p["g_vpn_ad"]),
        vpn_coeffs,
        kc_coeffs,
    )
    return dict(
        s_vpn_5ms=s_vpn,
        s_kc_5ms=s_kc,
        vpn_sp_5ms=vpn_sp,
        kc_sp_5ms=kc_sp,
        v_min_mv=float(v_min),
        v_max_mv=float(v_max),
    )


# 3) Full Closed-Loop Bilateral 295-KC / 11-MBON / 2-Relay / 4-DN COBA-2C + Spiking-VPN + VNC/FeCO Config
DEFAULT_COBA_BRAIN_CFG = dict(
    # Stage 1: Spiking LIF VPNs -> COBA Visual KCs (147 L + 148 R = 295)
    g_vpn_drive_ns=260.0,
    tau_vpn_ad_s=0.10,
    g_vpn_ad=1.15,
    dg_vpn_sfa_ns=0.55,
    g_vpn_to_kc_ns=0.75,
    g_apl_max_ns=1.50,
    k_apl_sat=0.12,
    dg_kc_sfa_ns=0.35,
    kc_syn_scale=0.10,       # Fixed per-synapse KC -> MBON conductance quantum (NO L2 shunt!)
    # Direct Spiking LIF VPN -> DN pool (4 staggered VPNs per DN channel = 16 spiking VPNs)
    dn4_own_mix=0.60,
    dn4_scales=list(DN4_SCALES),
    g_vpn_dn_drive_ns=1.35,
    g_vis_dn_ns=0.70,
    # Stage 2: Huang & Luo (2024) Dop1R1/dunce + Live Tonic DA + STD + Consolidation
    rate=14.0,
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
    # Stage 3: Conductance-Based Two-Compartment (COBA-2C) 11 MBONs, 2 Relays, 4 Real DNs (nS)
    # Balanced at V_d = -40 mV threshold ((E_exc - V_d)/(V_d - E_inh) = 40/30 = 1.333)
    tau_syn_ms=10.0,
    ref_steps=10,
    dg_ahp_mbon_ns=0.0,
    dg_ahp_dn_ns=0.65,       # True conductance-based somatic K+ AHP (E_K = -80 mV, tau = 90 ms)
    g_mbon_base_ns=0.66,     # ~20 Hz tonic MBON firing at rest
    g_kc_mbon_exc_ns=2.80,
    g_kc_mbon_inh_ns=3.73,
    g_m2m_ns=0.05,           # 17 real FlyWire v783 MBON->MBON cross-talk edges (signed ACh/GABA)
    # Relays: MBON20_L (GABA) & LAL018_R (ACh)
    g_m20_base_ns=0.20,
    g_mbon05L_to_m20_ns=2.40,
    g_mbon05R_to_m20_ns=1.20,
    g_mbon09L_to_m20_ns=1.00,
    g_lal_base_ns=1.15,
    g_mbon32L_to_lal_ns=2.80,
    g_mbon32R_to_lal_ns=1.40,
    g_mbon27L_to_lal_ns=0.30,
    # 4 Real DNs: DNp42_L, DNg13_L, DNa03_R, DNa02_R
    g_dn0_base_ns=0.58,
    g_m20_to_dn0_ns=2.60,
    g_dn1_base_ns=0.00,
    g_mbon35L_to_dn1_ns=0.95,
    g_mbon09R_to_dn1_ns=0.48,
    g_dn2_base_ns=0.00,
    g_mbon27L_to_dn2_ns=1.20,
    g_mbon27R_to_dn2_ns=0.60,
    g_mbon32L_to_dn2_ns=0.38,
    g_dn3_base_ns=0.00,
    g_lal_to_dn3_ns=1.25,
    g_mbon32L_to_dn3_ns=0.55,
    # Background Poisson dendritic bombardment (200 Hz exc + 200 Hz inh)
    bg_exc_hz=200.0,
    bg_inh_hz=200.0,
    g_bg_exc_ns=0.08,
    g_bg_inh_ns=0.45,
)


@njit(cache=True)
def _simulate_coba_bilateral_fly(
    x_kc_l,
    x_kc_r,
    dn4_vis,
    dend_l,
    bin_l,
    m2m_signed,
    dend_r,
    bin_r,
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
    # Stage 1 params
    g_vpn_drive_ns,
    tau_vpn_ad_s,
    g_vpn_ad,
    kc_syn_scale,
    dn4_own_mix,
    dn4_scales,
    g_vpn_dn_drive_ns,
    g_vis_dn_ns,
    # Stage 2 plasticity params
    cost,
    omission_drive,
    miss_drive,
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
    ltm_anchor_rate,
    homeo_rate,
    g_fb,
    tau_mbon_s,
    w_max,
    tau_cons_l,
    w_slow_l,
    tau_cons_r,
    w_slow_r,
    # Stage 3 COBA-2C synaptic conductances (nS)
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
    # Stage 4: Track 3 drop-in VNC premotor + slow/fast MN + antagonist extensor + FeCO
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
    """Strictly causal 200 Hz (1 ms substeps) Spiking-VPN + COBA-2C + VNC/FeCO bilateral fly."""
    n = x_kc_l.shape[0]
    u_l = x_kc_l.shape[1]
    u_r = x_kc_r.shape[1]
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

    # Stage 1: Spiking LIF VPNs -> COBA Visual KCs (147 L + 148 R)
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]

    ad_l = np.zeros(u_l, dtype=np.float64)
    gin_l = np.zeros(u_l, dtype=np.float64)
    vv_l = np.full(u_l, e_l, dtype=np.float64)
    rv_l = np.zeros(u_l, dtype=np.int32)
    sfv_l = np.zeros(u_l, dtype=np.float64)
    sv_l = np.zeros(u_l, dtype=np.float64)
    vk_l = np.full(u_l, e_l, dtype=np.float64)
    rk_l = np.zeros(u_l, dtype=np.int32)
    sfk_l = np.zeros(u_l, dtype=np.float64)
    sk_l = np.zeros(u_l, dtype=np.float64)
    gk_exc_l = np.zeros(u_l, dtype=np.float64)
    s_apl_l = 0.0
    vpn_sp_l = 0
    kc_sp_l = 0

    ad_r = np.zeros(u_r, dtype=np.float64)
    gin_r = np.zeros(u_r, dtype=np.float64)
    vv_r = np.full(u_r, e_l, dtype=np.float64)
    rv_r = np.zeros(u_r, dtype=np.int32)
    sfv_r = np.zeros(u_r, dtype=np.float64)
    sv_r = np.zeros(u_r, dtype=np.float64)
    vk_r = np.full(u_r, e_l, dtype=np.float64)
    rk_r = np.zeros(u_r, dtype=np.int32)
    sfk_r = np.zeros(u_r, dtype=np.float64)
    sk_r = np.zeros(u_r, dtype=np.float64)
    gk_exc_r = np.zeros(u_r, dtype=np.float64)
    s_apl_r = 0.0
    vpn_sp_r = 0
    kc_sp_r = 0

    # Direct Spiking LIF VPN -> DN pool (4 staggered VPNs per DN channel = 16 spiking VPNs)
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
    vdn_sp_tot = np.zeros(4, dtype=np.int64)

    # Stage 2: Plasticity eligibility traces
    ef_l = np.zeros((7, u_l), dtype=np.float64)
    et_l = np.zeros((7, u_l), dtype=np.float64)
    ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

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
    q_cons_l = np.exp(-dt / tau_cons_l)
    q_cons_r = np.exp(-dt / tau_cons_r)

    c_pam = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
    c_ppl1 = np.full(4, 11.7 * gamma_uM / da_lam, dtype=np.float64)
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
    sp_m20 = 0

    vd_lal = e_l
    vs_lal = e_l
    ahp_lal = 0.0
    ref_lal = 0
    s_lal = 0.0
    sp_lal = 0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64)

    mn_slow_tot = np.zeros(4, dtype=np.int64)
    mn_fast_tot = np.zeros(4, dtype=np.int64)
    mn_ext_tot = np.zeros(4, dtype=np.int64)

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

        # 1a) Causal onset adaptation for KC-projecting spiking VPNs (L + R)
        for u in range(u_l):
            xi = x_kc_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad_l[u]
            gin_l[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad_l[u] = q_vad * ad_l[u] + (1.0 - q_vad) * xi

        for u in range(u_r):
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad_r[u]
            gin_r[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad_r[u] = q_vad * ad_r[u] + (1.0 - q_vad) * xi

        # 1b) Causal OFF-onset adaptation for direct DN-projecting spiking VPN pools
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

        # 1c) 5 x 1 ms substeps: Spiking LIF VPNs -> COBA Visual KCs <-> Hill-APL
        for _ in range(sub):
            sp_vl, mn_vl, mx_vl = spiking_vpn_step_1ms(
                vv_l, rv_l, sfv_l, sv_l, gin_l, vpn_coeffs
            )
            vpn_sp_l += sp_vl
            if mn_vl < v_min_all:
                v_min_all = mn_vl
            if mx_vl > v_max_all:
                v_max_all = mx_vl
            for u in range(u_l):
                gk_exc_l[u] = g_v2k * sv_l[u]
            s_apl_l, sp_kl, mn_kl, mx_kl = coba_kc_step_1ms(
                vk_l, rk_l, sfk_l, sk_l, s_apl_l, gk_exc_l, kc_coeffs
            )
            kc_sp_l += sp_kl
            if mn_kl < v_min_all:
                v_min_all = mn_kl
            if mx_kl > v_max_all:
                v_max_all = mx_kl

            sp_vr, mn_vr, mx_vr = spiking_vpn_step_1ms(
                vv_r, rv_r, sfv_r, sv_r, gin_r, vpn_coeffs
            )
            vpn_sp_r += sp_vr
            if mn_vr < v_min_all:
                v_min_all = mn_vr
            if mx_vr > v_max_all:
                v_max_all = mx_vr
            for u in range(u_r):
                gk_exc_r[u] = g_v2k * sv_r[u]
            s_apl_r, sp_kr, mn_kr, mx_kr = coba_kc_step_1ms(
                vk_r, rk_r, sfk_r, sk_r, s_apl_r, gk_exc_r, kc_coeffs
            )
            kc_sp_r += sp_kr
            if mn_kr < v_min_all:
                v_min_all = mn_kr
            if mx_kr > v_max_all:
                v_max_all = mx_kr

        # 2) Direct COBA dendritic conductances onto 11 MBONs (NO ad-hoc L2 shunt!)
        for m in range(7):
            mp = 0.0
            mn = 0.0
            ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = sk_l[u] * kc_syn_scale
                    ef_l[m, u] = q_tag * ef_l[m, u] + (1.0 - q_tag) * xk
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

        for r in range(4):
            mp = 0.0
            mn = 0.0
            ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = sk_r[u] * kc_syn_scale
                    ef_r[r, u] = q_tag * ef_r[r, u] + (1.0 - q_tag) * xk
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
            # 3a) Spiking LIF VPN -> DN pool (16 neurons = 4 per DN)
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(
                v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs
            )
            if mn_vdn < v_min_all:
                v_min_all = mn_vdn
            if mx_vdn > v_max_all:
                v_max_all = mx_vdn
            for k in range(4):
                base_idx = k * 4
                for p in range(4):
                    if r_vdn[base_idx + p] == int(vpn_dn_coeffs[VC_REF_STEPS]):
                        vdn_sp_tot[k] += 1

            # 3b) Left 7 COBA-2C MBONs + 17 real v783 MBON->MBON cross-talk edges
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
                    vd_mbl[m],
                    vs_mbl[m],
                    ahp_mbl[m],
                    ref_mbl[m],
                    ge_mbl[m] + g_m2m_ns * ce,
                    gi_mbl[m] + g_m2m_ns * ci,
                    0.0,
                    0.0,
                    mbon_coba_coeffs,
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

            # 3c) Right 4 COBA-2C bilateral visual MBONs
            for r in range(4):
                s_mbr[r] *= q_syn
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r],
                    vs_mbr[r],
                    ahp_mbr[r],
                    ref_mbr[r],
                    ge_mbr[r],
                    gi_mbr[r],
                    0.0,
                    0.0,
                    mbon_coba_coeffs,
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

            # 3d) COBA-2C Relays: MBON20_L (GABA) & LAL018_R (ACh)
            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20,
                vs_m20,
                ahp_m20,
                ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3],
                0.0,
                0.0,
                mbon_coba_coeffs,
            )
            if sp:
                s_m20 += 1.0
                sp_m20 += 1
            if vd_m20 < v_min_all:
                v_min_all = vd_m20
            if vs_m20 < v_min_all:
                v_min_all = vs_m20
            if vd_m20 > v_max_all:
                v_max_all = vd_m20
            if vs_m20 > v_max_all:
                v_max_all = vs_m20

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal,
                vs_lal,
                ahp_lal,
                ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0,
                0.0,
                mbon_coba_coeffs,
            )
            if sp:
                s_lal += 1.0
                sp_lal += 1
            if vd_lal < v_min_all:
                v_min_all = vd_lal
            if vs_lal < v_min_all:
                v_min_all = vs_lal
            if vd_lal > v_max_all:
                v_max_all = vd_lal
            if vs_lal > v_max_all:
                v_max_all = vs_lal

            # 3e) 4 COBA-2C Real DNs -> Drop-in Track 3 VNC Premotor + Slow/Fast MN + Extensor + FeCO
            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (
                    s_vdn_each[base_idx]
                    + s_vdn_each[base_idx + 1]
                    + s_vdn_each[base_idx + 2]
                    + s_vdn_each[base_idx + 3]
                )
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0]
                elif k == 1:
                    ge_d = (
                        g_dn1_base_ns
                        + g_vis
                        + s_bge[1]
                        + g_35L_dn1_ns * s_mbl[2]
                        + g_09R_dn1_ns * s_mbr[1]
                    )
                    gi_d = s_bgi[1]
                elif k == 2:
                    ge_d = (
                        g_dn2_base_ns
                        + g_vis
                        + s_bge[2]
                        + g_27L_dn2_ns * s_mbl[5]
                        + g_27R_dn2_ns * s_mbr[2]
                    )
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3]

                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k],
                    vs_dn[k],
                    ahp_dn[k],
                    ref_dn[k],
                    ge_d,
                    gi_d,
                    0.0,
                    0.0,
                    dn_coba_coeffs,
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

                _, _, _, sp_sl, sp_fa, sp_ex = vnc_premotor_step_1ms(
                    vnc_st[k],
                    vnc_neck[k],
                    vnc_nmj_s[k],
                    vnc_nmj_f[k],
                    vnc_nmj_e[k],
                    step_ms,
                    float(sp),
                    vnc_coeffs,
                )
                mn_slow_tot[k] += sp_sl
                mn_fast_tot[k] += sp_fa
                mn_ext_tot[k] += sp_ex

            step_ms += 1

        # 4) Physical micro-switch polling (200 Hz, zero hardcoded hold timer)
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

        # 5) Causal DN motor efference copy onto all 11 bilateral MBON compartments
        for m in range(7):
            kd = LEFT_MBON_TO_DN[m]
            if dn_fired_f[kd] == 1:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        et_l[m, u] = ef_l[m, u]
            else:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        eff = ef_l[m, u] - k_inh * et_l[m, u]
                        if eff > 0.0:
                            ew_l[m, u] += c_wait * (1.0 - q_wait) * eff

        for r in range(4):
            if dn_fired_f[r] == 1:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        et_r[r, u] = ef_r[r, u]
            else:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        eff = ef_r[r, u] - k_inh * et_r[r, u]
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

        # 7) Stage 2 Dop1R1/dunce + live real-fly tonic DA + STD + consolidation
        if rate > 0.0:
            for k in range(4):
                c_pam[k] = c_pam[k] * q_da + gamma_uM * tonic_pam[f, k]
                c_ppl1[k] = c_ppl1[k] * q_da + gamma_uM * tonic_ppl1[f, k]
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
                        rel = da_burst_uM * ns * ves_pam[k]
                        ves_pam[k] *= 1.0 - da_ves_u
                        c_pam[k] = (c_pam[k] if c_pam[k] > c_basal else c_basal) + rel
                    elif ns < 0.0:
                        rel = da_burst_uM * (-ns) * ves_ppl1[k]
                        ves_ppl1[k] *= 1.0 - da_ves_u
                        c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel
                elif ev:
                    om = omission_drive + (fbp if fbp > 0.0 else 0.0)
                    rel = da_burst_uM * om * ves_ppl1[k]
                    ves_ppl1[k] *= 1.0 - da_ves_u
                    c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel

            g1p = np.zeros(4, dtype=np.float64)
            g1n = np.zeros(4, dtype=np.float64)
            for k in range(4):
                dp_c = c_pam[k] - c_basal
                dn_c = c_ppl1[k] - c_basal
                g1p[k] = (dp_c ** n1) / (dp_c ** n1 + ec50_d1 ** n1) if dp_c > 0.0 else 0.0
                g1n[k] = (dn_c ** n1) / (dn_c ** n1 + ec50_d1 ** n1) if dn_c > 0.0 else 0.0

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = g1p[kd]
                gn = g1n[kd]
                qc = q_cons_l[m]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gp / k_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gp / k_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gn / k_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gn / k_dnc)
                    dp = 0.0
                    dn = 0.0
                    p1 = cpt_l[m, u] - theta_dnc
                    p2 = cpw_l[m, u] - theta_dnc
                    p3 = cnt_l[m, u] - theta_dnc
                    p4 = cnw_l[m, u] - theta_dnc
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
                gp = g1p[r]
                gn = g1n[r]
                qc = q_cons_r[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gp / k_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gp / k_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gn / k_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gn / k_dnc)
                    dp = 0.0
                    dn = 0.0
                    p1 = cpt_r[r, u] - theta_dnc
                    p2 = cpw_r[r, u] - theta_dnc
                    p3 = cnt_r[r, u] - theta_dnc
                    p4 = cnw_r[r, u] - theta_dnc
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
        sp_m20 / dur,
        sp_lal / dur,
        dn_sp_tot / dur,
        vdn_sp_tot / (dur * 4.0),
        vpn_sp_l / (dur * u_l),
        vpn_sp_r / (dur * u_r),
        kc_sp_l / (dur * u_l),
        kc_sp_r / (dur * u_r),
        mn_slow_tot / dur,
        mn_fast_tot / dur,
        mn_ext_tot / dur,
        v_min_all,
        v_max_all,
    )


def run_coba_bilateral_episode(
    kc_l,
    kc_r,
    dn4,
    targets_per_key,
    *,
    rng_seed,
    training=True,
    init_state=None,
    cfg=DEFAULT_COBA_BRAIN_CFG,
    params: ReceptorParams = RELIEF_PARAMS,
    visual_off=False,
    real_tonic_da=True,
):
    """Run one complete 4-key episode in the Spiking-VPN + COBA-2C + VNC/FeCO bilateral brain."""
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

    vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]),
    )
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

    res = _simulate_coba_bilateral_fly(
        kl_in,
        kr_in,
        d4_in,
        conn["dend_l"],
        conn["bin_l"],
        conn["m2m_signed"],
        conn["dend_r"],
        conn["bin_r"],
        bg_exc,
        bg_inh,
        tonic_pam,
        tonic_ppl1,
        wpf_l,
        wnf_l,
        wps_l,
        wns_l,
        wpf_r,
        wnf_r,
        wps_r,
        wns_r,
        t_flat,
        starts,
        float(cfg["rate"]) if training else 0.0,
        vpn_coeffs,
        vpn_dn_coeffs,
        kc_coeffs,
        mbon_coba_coeffs,
        dn_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]),
        float(cfg["tau_vpn_ad_s"]),
        float(cfg["g_vpn_ad"]),
        float(cfg["kc_syn_scale"]),
        float(cfg["dn4_own_mix"]),
        np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]),
        float(cfg["g_vis_dn_ns"]),
        float(cfg["cost"]),
        float(cfg["omission_drive"]),
        float(cfg["miss_drive"]),
        float(cfg["tau_tag_ms"]),
        float(cfg["tau_cap_tap_ms"]),
        float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]),
        float(cfg["k_inh"]),
        float(LAMBDA),
        float(params.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]),
        float(cfg["da_ves_u"]),
        float(cfg["tau_ves_rec_s"]),
        float(params.c_basal_uM),
        float(params.ec50_d1_uM),
        float(params.n1),
        float(cfg["tau_camp_s"]),
        float(params.k_dnc),
        float(cfg["theta_dnc"]),
        float(cfg["ltm_anchor_rate"]),
        float(cfg["homeo_rate"]),
        float(cfg["g_fb"]),
        float(cfg["tau_mbon_s"]),
        w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64),
        np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        float(cfg["tau_syn_ms"]),
        float(cfg["g_mbon_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]),
        float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_m2m_ns"]),
        float(cfg["g_m20_base_ns"]),
        float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]),
        float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]),
        float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]),
        float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]),
        float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]),
        float(cfg["g_mbon35L_to_dn1_ns"]),
        float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]),
        float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]),
        float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]),
        float(cfg["g_lal_to_dn3_ns"]),
        float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]),
        float(cfg["g_bg_inh_ns"]),
        vnc_st,
        vnc_neck,
        vnc_nmj_s,
        vnc_nmj_f,
        vnc_nmj_e,
        vnc_coeffs,
        float(VNC_PREMOTOR_PARAMS["x_on"]),
        float(VNC_PREMOTOR_PARAMS["x_off"]),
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
        mbon20_hz=float(res[14]),
        lal018_hz=float(res[15]),
        dn_hz=[float(x) for x in res[16]],
        vpn_dn_hz=[float(x) for x in res[17]],
        vpn_l_hz=float(res[18]),
        vpn_r_hz=float(res[19]),
        kc_l_hz=float(res[20]),
        kc_r_hz=float(res[21]),
        mn_slow_hz=[float(x) for x in res[22]],
        mn_fast_hz=[float(x) for x in res[23]],
        mn_ext_hz=[float(x) for x in res[24]],
        mean_hold_ms=holds,
        v_min_mv=float(res[25]),
        v_max_mv=float(res[26]),
    )


# ---------------------------------------------------------------------------
# Biophysical Verification Gates
# ---------------------------------------------------------------------------

@njit(cache=True)
def _run_coba_trace(g_d_exc_arr, g_d_inh_arr, g_s_exc_arr, g_s_inh_arr, coeffs):
    n = len(g_d_exc_arr)
    e_l = coeffs[CC_E_L]
    vd = e_l
    vs = e_l
    ahp = 0.0
    ref = 0
    vd_out = np.empty(n, dtype=np.float64)
    vs_out = np.empty(n, dtype=np.float64)
    ahp_out = np.empty(n, dtype=np.float64)
    sp_out = np.zeros(n, dtype=np.int8)
    for t in range(n):
        vd, vs, ahp, ref, sp = coba_2c_step_1ms(
            vd,
            vs,
            ahp,
            ref,
            g_d_exc_arr[t],
            g_d_inh_arr[t],
            g_s_exc_arr[t],
            g_s_inh_arr[t],
            coeffs,
        )
        vd_out[t] = vd
        vs_out[t] = vs
        ahp_out[t] = ahp
        sp_out[t] = sp
    return vd_out, vs_out, ahp_out, sp_out


def verify_voltage_reversal_bounds():
    """Gate 1: Even under extreme 10x (and 100x) exc/inh bursts, E_K <= V_d, V_s <= E_exc."""
    coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=0.80, ref_steps=5)
    n = 400
    zeros = np.zeros(n, dtype=np.float64)
    scenarios = {}
    all_ok = True
    for name, ge_d, gi_d, ge_s, gi_s in (
        ("extreme_10x_exc", 20.0, 0.0, 20.0, 0.0),
        ("extreme_10x_inh", 0.0, 20.0, 0.0, 20.0),
        ("extreme_10x_exc_inh_burst", 20.0, 20.0, 10.0, 10.0),
        ("extreme_100x_exc_inh_stress", 200.0, 200.0, 200.0, 200.0),
    ):
        ge_da = np.zeros(n, dtype=np.float64)
        gi_da = np.zeros(n, dtype=np.float64)
        ge_sa = np.zeros(n, dtype=np.float64)
        gi_sa = np.zeros(n, dtype=np.float64)
        ge_da[50:250] = ge_d
        gi_da[50:250] = gi_d
        ge_sa[50:250] = ge_s
        gi_sa[50:250] = gi_s
        vd, vs, ahp, sp = _run_coba_trace(ge_da, gi_da, ge_sa, gi_sa, coeffs)
        finite = bool(np.isfinite(vd).all() and np.isfinite(vs).all())
        vd_min, vd_max = float(vd.min()), float(vd.max())
        vs_min, vs_max = float(vs.min()), float(vs.max())
        in_bounds = (
            finite
            and (E_K_MV <= vd_min <= vd_max <= E_EXC_MV)
            and (E_K_MV <= vs_min <= vs_max <= E_EXC_MV)
        )
        all_ok = all_ok and in_bounds
        scenarios[name] = dict(
            vd_min_mv=round(vd_min, 6),
            vd_max_mv=round(vd_max, 6),
            vs_min_mv=round(vs_min, 6),
            vs_max_mv=round(vs_max, 6),
            spikes=int(sp.sum()),
            ahp_peak_ns=round(float(ahp.max()), 6),
            within_ek_eexc=in_bounds,
        )
    # Also verify pure post-spike K+ AHP hyperpolarization stays >= E_K (-80 mV)
    ge_burst = np.zeros(n, dtype=np.float64)
    ge_burst[20:150] = 30.0
    vd_a, vs_a, ahp_a, sp_a = _run_coba_trace(ge_burst, zeros, zeros, zeros, coeffs)
    ahp_ok = bool(
        E_K_MV <= float(vs_a.min()) < V_RESET_MV
        and float(vd_a.min()) >= E_K_MV
        and float(vd_a.max()) <= E_EXC_MV
        and int(sp_a.sum()) >= 5
    )
    all_ok = all_ok and ahp_ok
    scenarios["post_burst_k_ahp"] = dict(
        vd_min_mv=round(float(vd_a.min()), 6),
        vs_min_mv=round(float(vs_a.min()), 6),
        spikes=int(sp_a.sum()),
        ahp_peak_ns=round(float(ahp_a.max()), 6),
        hyperpolarized_below_vreset_and_ge_ek=ahp_ok,
    )
    return dict(passed=bool(all_ok), scenarios=scenarios)


def verify_natural_coba_shunting_sublinearity():
    """Gate 2: Natural Ohm's-law 2-lane chord sublinearity (< 1.75) & divisive E_inh=-70 mV shunting."""
    # Passive subthreshold/non-spiking dendritic probe (v_th=0.0 isolates pure Ohm's-law dendritic biophysics)
    # AND live spiking neuron (v_th=-45.0) both verified!
    c_live = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=0.0, ref_steps=10)
    c_dend = pack_coba_2c_coeffs(dict(COBA_2C_PARAMS, v_th_mv=0.0), dg_ahp_ns=0.0, ref_steps=10)
    n = 150
    z = np.zeros(n, dtype=np.float64)

    # 1-lane single (g_exc = 1.0 nS) vs 2-lane chord (g_exc = 2.0 nS)
    g1 = np.full(n, 1.0, dtype=np.float64)
    g2 = np.full(n, 2.0, dtype=np.float64)
    vd1_d, vs1_d, _, _ = _run_coba_trace(g1, z, z, z, c_dend)
    vd2_d, vs2_d, _, _ = _run_coba_trace(g2, z, z, z, c_dend)
    dv1_dend = float(vd1_d[-1] - E_L_MV)
    dv2_dend = float(vd2_d[-1] - E_L_MV)
    ratio_dend = dv2_dend / dv1_dend

    # Also test subthreshold single (0.6 nS) vs chord (1.2 nS) in LIVE spiking neuron (v_th=-45 mV)
    g1_sub = np.full(n, 0.60, dtype=np.float64)
    g2_sub = np.full(n, 1.20, dtype=np.float64)
    vd1_l, vs1_l, _, sp1_l = _run_coba_trace(g1_sub, z, z, z, c_live)
    vd2_l, vs2_l, _, sp2_l = _run_coba_trace(g2_sub, z, z, z, c_live)
    dv1_live = float(vd1_l[-1] - E_L_MV)
    dv2_live = float(vd2_l[-50:].mean() - E_L_MV)
    ratio_live = dv2_live / dv1_live

    # Divisive shunting: add g_inh = 2.0 nS at E_inh = -70 mV alongside g_exc = 1.0 nS
    gi_shunt = np.full(n, 2.0, dtype=np.float64)
    vd_sh, _, _, _ = _run_coba_trace(g1, gi_shunt, z, z, c_dend)
    dv_shunted = float(vd_sh[-1] - E_L_MV)
    shunt_reduction = 1.0 - (dv_shunted / dv1_dend)

    # Pure massive inhibition (g_inh = 200 nS, 100x) -> V_d approaches -70 mV without going below -70 mV!
    gi_huge = np.full(n, 200.0, dtype=np.float64)
    vd_inh, vs_inh, _, _ = _run_coba_trace(z, gi_huge, z, z, c_live)
    min_vd_inh = float(vd_inh.min())
    min_vs_inh = float(vs_inh.min())

    # Effective dendritic time-constant shortening under synaptic conductance
    # Compare time to reach 63.2% of steady-state delta V_d for small g_exc=0.1 vs shunted g_exc=1.0+g_inh=2.0
    g_small = np.full(n, 0.1, dtype=np.float64)
    vd_sm, _, _, _ = _run_coba_trace(g_small, z, z, z, c_dend)
    t63_small = int(np.argmax((vd_sm - E_L_MV) >= 0.632 * (vd_sm[-1] - E_L_MV)))
    t63_shunt = int(np.argmax((vd_sh - E_L_MV) >= 0.632 * (vd_sh[-1] - E_L_MV)))

    passed = bool(
        (1.0 < ratio_dend < 1.75)
        and (1.0 < ratio_live < 1.75)
        and (shunt_reduction >= 0.50)
        and (min_vd_inh >= E_INH_MV)
        and (min_vs_inh >= E_INH_MV)
        and (min_vd_inh < -69.0)
        and (t63_shunt < t63_small)
    )
    return dict(
        passed=passed,
        single_1ns_dv_mv=round(dv1_dend, 4),
        chord_2ns_dv_mv=round(dv2_dend, 4),
        chord_to_single_ratio=round(ratio_dend, 4),
        live_subthresh_0p6_vs_1p2_ratio=round(ratio_live, 4),
        live_0p6_spikes=int(sp1_l.sum()),
        live_1p2_spikes=int(sp2_l.sum()),
        shunted_dv_mv=round(dv_shunted, 4),
        divisive_shunt_reduction=round(shunt_reduction, 4),
        extreme_inh_200ns_min_vd_mv=round(min_vd_inh, 6),
        extreme_inh_200ns_min_vs_mv=round(min_vs_inh, 6),
        tau_eff_small_g_ms=t63_small,
        tau_eff_shunted_g_ms=t63_shunt,
    )


def verify_spiking_vpn_sensory_fidelity():
    """Gate 3: Spiking LIF VPN -> COBA KCs >= 95% 4-lane decode, 5-45 Hz onset, 0 steady stripe spikes."""
    kl_si, kr_si, _, _, _, _ = load_bilateral_lane_stream(7201, "singles")
    ev, _ = events(7201, "singles")
    dur_s = len(kl_si) * 0.005

    res_l = spiking_vpn_to_coba_kc_stream(kl_si, SPIKING_VPN_PARAMS)
    res_r = spiking_vpn_to_coba_kc_stream(kr_si, SPIKING_VPN_PARAMS)

    # Active visual-onset window around each note (f - 25 .. f + 15 = 200 ms per note)
    onset_mask = np.zeros(len(kl_si), dtype=bool)
    for f, _ in ev:
        onset_mask[max(0, f - 25) : min(len(kl_si), f + 15)] = True
    on_dur_s = float(onset_mask.sum()) * 0.005

    vpn_l_mean_hz = float(res_l["vpn_sp_5ms"].sum()) / (dur_s * 147.0)
    vpn_r_mean_hz = float(res_r["vpn_sp_5ms"].sum()) / (dur_s * 148.0)
    vpn_l_onset_hz = float(res_l["vpn_sp_5ms"][onset_mask].sum()) / (on_dur_s * 147.0)
    vpn_r_onset_hz = float(res_r["vpn_sp_5ms"][onset_mask].sum()) / (on_dur_s * 148.0)
    kc_l_mean_hz = float(res_l["kc_sp_5ms"].sum()) / (dur_s * 147.0)
    kc_r_mean_hz = float(res_r["kc_sp_5ms"].sum()) / (dur_s * 148.0)

    # 5-fold linear ridge 4-lane decode on COBA visual KCs (driven solely by 1 ms VPN spikes)
    dec = evaluate_4lane_decode(res_l["s_kc_5ms"], res_r["s_kc_5ms"], ev)
    dec_l = dec["kc_left_147"]["hit_window_pm10"]["mean"]
    dec_r = dec["kc_right_148"]["hit_window_pm10"]["mean"]
    dec_bi = dec["kc_bilateral_295"]["hit_window_pm10"]["mean"]
    dec_bi_t0 = dec["kc_bilateral_295"]["single_frame_t0"]["mean"]

    # Steady-state stationary stripe tests (t >= 0.5 s => frame >= 100):
    # 1) Synthetic constant stationary stripe (0.03 drive for 5.0 s)
    const_stripe = np.full((1000, 147), 0.03, dtype=np.float64)
    r_cs = spiking_vpn_to_coba_kc_stream(const_stripe, SPIKING_VPN_PARAMS)
    cs_vpn_onset = int(r_cs["vpn_sp_5ms"][:100].sum())
    cs_vpn_steady = int(r_cs["vpn_sp_5ms"][100:].sum())
    cs_kc_steady = int(r_cs["kc_sp_5ms"][100:].sum())

    # 2) Archived visual-delay-001/activity_0.npz stationary stripes (all 3 mixes: 818, 819, 820)
    archived_stripes = {}
    archived_steady_ok = True
    if STRIPE_ARCHIVE.exists():
        with np.load(STRIPE_ARCHIVE) as z:
            for mk in sorted(z.keys()):
                ra = spiking_vpn_to_coba_kc_stream(z[mk].astype(np.float64), SPIKING_VPN_PARAMS)
                v_on = int(ra["vpn_sp_5ms"][:100].sum())
                v_st = int(ra["vpn_sp_5ms"][100:].sum())
                k_st = int(ra["kc_sp_5ms"][100:].sum())
                archived_stripes[mk] = dict(
                    vpn_onset_spikes_lt05s=v_on,
                    vpn_steady_spikes_ge05s=v_st,
                    kc_steady_spikes_ge05s=k_st,
                )
                if v_st != 0 or k_st != 0:
                    archived_steady_ok = False

    # 3) Direct raw VPN `(T, 254)` -> FlyWire v783 `proj_to_kc_right (254, 148)` -> COBA KCs check
    with np.load(BILAT_NPZ) as wb:
        proj_r = np.maximum(wb["proj_to_kc_right"].astype(np.float64), 0.0)
    raw_vpn_demo = np.zeros((400, proj_r.shape[0]), dtype=np.float64)
    raw_vpn_demo[40:120, :80] = 0.025  # 400 ms visual onset pulse on 80 raw right-eye VPNs
    raw_vpn_demo[120:, :80] = 0.025    # held steady beyond t = 0.5 s (frame 100)
    r_raw = spiking_vpn_to_coba_kc_stream(raw_vpn_demo, SPIKING_VPN_PARAMS, proj_matrix=proj_r)
    raw_onset_hz = float(r_raw["vpn_sp_5ms"][40:100].sum()) / (0.30 * 80.0)
    raw_steady_vpn = int(r_raw["vpn_sp_5ms"][150:].sum())
    raw_kc_active = int((r_raw["s_kc_5ms"].max(axis=0) > 0.05).sum())

    passed = bool(
        (dec_bi >= 0.95)
        and (dec_l >= 0.95)
        and (dec_r >= 0.95)
        and (5.0 <= vpn_l_onset_hz <= 45.0)
        and (5.0 <= vpn_r_onset_hz <= 45.0)
        and (5.0 <= raw_onset_hz <= 45.0)
        and (cs_vpn_onset > 0)
        and (cs_vpn_steady == 0)
        and (cs_kc_steady == 0)
        and archived_steady_ok
        and (raw_steady_vpn == 0)
        and (raw_kc_active > 0)
        and (E_K_MV <= res_l["v_min_mv"] <= res_l["v_max_mv"] <= E_EXC_MV)
        and (E_K_MV <= res_r["v_min_mv"] <= res_r["v_max_mv"] <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        decode_7201_singles=dict(
            kc_left_147_hit_pm10=round(dec_l, 6),
            kc_right_148_hit_pm10=round(dec_r, 6),
            kc_bilateral_295_hit_pm10=round(dec_bi, 6),
            kc_bilateral_295_single_frame_t0=round(dec_bi_t0, 6),
        ),
        rates_7201_singles=dict(
            vpn_left_mean_hz=round(vpn_l_mean_hz, 4),
            vpn_right_mean_hz=round(vpn_r_mean_hz, 4),
            vpn_left_onset_hz=round(vpn_l_onset_hz, 4),
            vpn_right_onset_hz=round(vpn_r_onset_hz, 4),
            kc_left_mean_hz=round(kc_l_mean_hz, 4),
            kc_right_mean_hz=round(kc_r_mean_hz, 4),
        ),
        stripe_controls=dict(
            synthetic_constant=dict(
                vpn_onset_spikes_lt05s=cs_vpn_onset,
                vpn_steady_spikes_ge05s=cs_vpn_steady,
                kc_steady_spikes_ge05s=cs_kc_steady,
            ),
            archived_visual_delay_001=archived_stripes,
        ),
        raw_254_vpn_connectome_check=dict(
            n_vpn=int(proj_r.shape[0]),
            n_kc=int(proj_r.shape[1]),
            active_vpn_onset_hz=round(raw_onset_hz, 4),
            steady_vpn_spikes=raw_steady_vpn,
            active_coba_kcs=raw_kc_active,
        ),
        voltage_bounds_mv=dict(
            left=[round(res_l["v_min_mv"], 4), round(res_l["v_max_mv"], 4)],
            right=[round(res_r["v_min_mv"], 4), round(res_r["v_max_mv"], 4)],
        ),
    )


def verify_strict_causality():
    """Gate 5: Future perturbations must not alter any past state across all 3 layers."""
    # 1) COBA-2C step causality
    c = pack_coba_2c_coeffs(COBA_2C_PARAMS)
    n = 300
    cut = 150
    ge_a = np.zeros(n, dtype=np.float64)
    ge_a[30:100] = 1.2
    ge_b = ge_a.copy()
    ge_b[cut:] = 25.0
    z = np.zeros(n, dtype=np.float64)
    vda, vsa, ahpa, spa = _run_coba_trace(ge_a, z, z, z, c)
    vdb, vsb, ahpb, spb = _run_coba_trace(ge_b, z, z, z, c)
    coba_ok = bool(
        np.array_equal(vda[:cut], vdb[:cut])
        and np.array_equal(vsa[:cut], vsb[:cut])
        and np.array_equal(ahpa[:cut], ahpb[:cut])
        and np.array_equal(spa[:cut], spb[:cut])
        and not np.array_equal(vda[cut:], vdb[cut:])
    )

    # 2) Spiking VPN -> COBA KC stream causality
    rng = np.random.default_rng(42)
    xa = rng.uniform(0.0, 0.03, size=(200, 16))
    xb = xa.copy()
    xb[100:] = 0.08
    ra = spiking_vpn_to_coba_kc_stream(xa, SPIKING_VPN_PARAMS)
    rb = spiking_vpn_to_coba_kc_stream(xb, SPIKING_VPN_PARAMS)
    vpn_kc_ok = bool(
        np.array_equal(ra["s_vpn_5ms"][:100], rb["s_vpn_5ms"][:100])
        and np.array_equal(ra["s_kc_5ms"][:100], rb["s_kc_5ms"][:100])
        and np.array_equal(ra["vpn_sp_5ms"][:100], rb["vpn_sp_5ms"][:100])
        and np.array_equal(ra["kc_sp_5ms"][:100], rb["kc_sp_5ms"][:100])
    )

    # 3) Full closed-loop bilateral COBA-2C + Spiking-VPN + VNC/FeCO causality
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_bilateral_lane_stream(7201, "song")
    n_sub = 800
    f_cut = 400
    t_cut_ms = f_cut * 5
    kl_a = np.array(kl_sg[:n_sub], dtype=np.float64)
    kr_a = np.array(kr_sg[:n_sub], dtype=np.float64)
    d4_a = np.array(d4_sg[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy()
    kr_b = kr_a.copy()
    d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0
    kr_b[f_cut:] = 0.0
    d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]
    ea = run_coba_bilateral_episode(kl_a, kr_a, d4_a, t_sub, rng_seed=999, training=True)
    eb = run_coba_bilateral_episode(kl_b, kr_b, d4_b, t_sub, rng_seed=999, training=True)
    brain_ok = True
    for k in range(4):
        da_pre = ea["downs"][k][ea["downs"][k] <= t_cut_ms]
        db_pre = eb["downs"][k][eb["downs"][k] <= t_cut_ms]
        if not np.array_equal(da_pre, db_pre):
            brain_ok = False

    return dict(
        passed=bool(coba_ok and vpn_kc_ok and brain_ok),
        coba_2c_causal=coba_ok,
        spiking_vpn_kc_causal=vpn_kc_ok,
        closed_loop_brain_causal=brain_ok,
    )


def run_seed7201_coba_benchmark(cfg=DEFAULT_COBA_BRAIN_CFG):
    """Gate 4: Full closed-loop Spiking-VPN + COBA-2C + VNC/FeCO benchmark on Seed 7201."""
    seed = 7201
    kl_st, kr_st, d4_st, t_st, _, _ = load_bilateral_lane_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_bilateral_lane_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_bilateral_lane_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_bilateral_lane_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_bilateral_lane_stream(seed, "song")

    v_min_global = 0.0
    v_max_global = -100.0

    def _track_v(res):
        nonlocal v_min_global, v_max_global
        v_min_global = min(v_min_global, res["v_min_mv"])
        v_max_global = max(v_max_global, res["v_max_mv"])

    def _meta(res):
        return dict(
            vpn_l_hz=round(res["vpn_l_hz"], 4),
            vpn_r_hz=round(res["vpn_r_hz"], 4),
            vpn_dn_hz=[round(x, 4) for x in res["vpn_dn_hz"]],
            kc_l_hz=round(res["kc_l_hz"], 4),
            kc_r_hz=round(res["kc_r_hz"], 4),
            mbon_l_hz_mean=round(float(np.mean(res["mbon_l_hz"])), 3),
            mbon_r_hz_mean=round(float(np.mean(res["mbon_r_hz"])), 3),
            mbon20_hz=round(res["mbon20_hz"], 3),
            lal018_hz=round(res["lal018_hz"], 3),
            dn_hz=[round(x, 4) for x in res["dn_hz"]],
            mn_slow_hz=[round(x, 4) for x in res["mn_slow_hz"]],
            mn_fast_hz=[round(x, 4) for x in res["mn_fast_hz"]],
            mn_ext_hz=[round(x, 4) for x in res["mn_ext_hz"]],
            mean_hold_ms=[round(x, 2) for x in res["mean_hold_ms"]],
            v_bounds_mv=[round(res["v_min_mv"], 4), round(res["v_max_mv"], 4)],
        )

    # 1) Stage 9 training (4,000 single notes)
    tr = run_coba_bilateral_episode(
        kl_st, kr_st, d4_st, t_st, rng_seed=seed * 100 + 1, training=True, cfg=cfg
    )
    _track_v(tr)

    tasks = {}
    # 2) Held-out singles & zero-shot simultaneous 2-key chords
    for phase, (kl_e, kr_e, d4_e, t_e, p_off) in (
        ("singles", (kl_si, kr_si, d4_si, t_si, 10)),
        ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20)),
    ):
        tasks[phase] = {}
        for arm in ("initial", "trained", "visual_off"):
            st_in = None if arm == "initial" else tr["state"]
            r = run_coba_bilateral_episode(
                kl_e,
                kr_e,
                d4_e,
                t_e,
                rng_seed=seed * 100 + p_off,
                training=False,
                init_state=st_in,
                cfg=cfg,
                visual_off=(arm == "visual_off"),
            )
            _track_v(r)
            meta = _meta(r)
            tasks[phase][arm] = score_four_keys(seed, phase, r["downs"], t_e, meta_rates=meta)
            if arm == "trained":
                tasks[phase]["rotated"] = score_four_keys(
                    seed, phase, r["downs"], t_e, rotate=True, meta_rates=meta
                )

    # 3) Stage 10 dense practice (128 bars = 800 notes) & held-out 32-bar song
    pr = run_coba_bilateral_episode(
        kl_pr,
        kr_pr,
        d4_pr,
        t_pr,
        rng_seed=seed * 100 + 30,
        training=True,
        init_state=tr["state"],
        cfg=cfg,
    )
    _track_v(pr)

    tasks["song"] = {}
    for arm in ("initial", "inherited", "trained", "visual_off"):
        if arm == "initial":
            st_in = None
        elif arm == "inherited":
            st_in = tr["state"]
        else:
            st_in = pr["state"]
        r = run_coba_bilateral_episode(
            kl_sg,
            kr_sg,
            d4_sg,
            t_sg,
            rng_seed=seed * 100 + 40,
            training=False,
            init_state=st_in,
            cfg=cfg,
            visual_off=(arm == "visual_off"),
        )
        _track_v(r)
        meta = _meta(r)
        tasks["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=meta)
        if arm == "inherited":
            tasks["song"]["inherited_rotated"] = score_four_keys(
                seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta
            )
        if arm == "trained":
            tasks["song"]["rotated"] = score_four_keys(
                seed, "song", r["downs"], t_sg, rotate=True, meta_rates=meta
            )

    # Gate checks across all 3 tasks (singles, zero-shot chords, song)
    si = tasks["singles"]
    ch = tasks["chords"]
    sg = tasks["song"]
    all_beat_rotated = bool(
        (si["trained"]["lazer_acc"] > si["rotated"]["lazer_acc"] + 0.10)
        and (si["trained"]["exact_keys"] > si["rotated"]["exact_keys"] * 3.0)
        and (ch["trained"]["lazer_acc"] > ch["rotated"]["lazer_acc"] + 0.05)
        and (ch["trained"]["chord_exact_keys"] > ch["rotated"]["chord_exact_keys"] * 1.5)
        and (sg["trained"]["lazer_acc"] > sg["rotated"]["lazer_acc"] + 0.10)
        and (sg["trained"]["exact_keys"] > sg["rotated"]["exact_keys"] * 3.0)
    )
    all_vis_off_lt_1pct = bool(
        (si["visual_off"]["lazer_acc"] < 0.01)
        and (ch["visual_off"]["lazer_acc"] < 0.01)
        and (sg["visual_off"]["lazer_acc"] < 0.01)
    )
    v_bounds_ok = bool(E_K_MV <= v_min_global <= v_max_global <= E_EXC_MV)

    return dict(
        passed=bool(all_beat_rotated and all_vis_off_lt_1pct and v_bounds_ok),
        seed=seed,
        all_tasks_beat_rotated=all_beat_rotated,
        all_visual_off_lt_1pct=all_vis_off_lt_1pct,
        closed_loop_voltage_bounds_mv=[round(v_min_global, 4), round(v_max_global, 4)],
        closed_loop_voltage_bounds_ok=v_bounds_ok,
        tasks=tasks,
    )


def render_readme(summary):
    g = summary["gates"]
    vb = summary["measurements"]["voltage_reversal_bounds"]
    sh = summary["measurements"]["natural_coba_shunting_sublinearity"]
    sf = summary["measurements"]["spiking_vpn_sensory_fidelity"]
    cl = summary["measurements"]["closed_loop_coba_learning_seed7201"]
    ca = summary["measurements"]["strict_causality"]
    tasks = cl["tasks"]

    lines = [
        "# Conductance-Based Two-Compartment (COBA-2C) Dendritic Biophysics & Spiking Lobula/VPN Layer (`spiking-vpn-coba-001`)",
        "",
        "[Summary JSON](summary.json) · [Implementation](../../synapses/coba_spiking_vpn.py) · [Tests](../../tests/test_coba_spiking_vpn.py)",
        "",
        "Closes the final two stylized point-LIF / rate-VPN approximations in the adult female *Drosophila melanogaster* FlyWire FAFB v783 + MANC rhythm-swarm brain using pure CPU + Numba `1 ms` causal semi-implicit / exact exponential-Euler integration:",
        "",
        "1. **Spiking Lobula/VPN Projection Layer (`spiking_vpn_step_1ms`, `spiking_vpn_layer`):** Converts graded 200 Hz visual streams `(T, N_vpn)` into true `1 ms` binary presynaptic spike trains via causal onset adaptation (`tau_ad = 100 ms`, `g_ad = 1.15`) + conductance-based LIF with K+ spike-frequency adaptation (`E_K = -80 mV`, `tau_sfa = 120 ms`). Replaces rate-VPN inputs on both `VPN -> KC` (`295` bilateral afferents) and `VPN -> DN` (`16` staggered spiking VPNs across the 4 real DN pathways).",
        "2. **Conductance-Based Two-Compartment (COBA-2C) Neurons (`coba_2c_step_1ms`):** Separate dendritic (`V_d`: ACh `E_exc = 0 mV`, GABA/GluCl-alpha `E_inh = -70 mV`, leak `E_L = -55 mV`, axial coupling `g_c = 2 nS`) and somatic/SIZ (`V_s`: `V_th = -45 mV`, `V_reset = -60 mV`, true conductance-based K+ AHP `E_K = -80 mV`, `tau_ahp = 90 ms`) compartments integrated with unconditionally stable 2x2 semi-implicit Backward Euler / exact exp-Euler. **Divisive dendritic shunting and sublinear 2-lane chord saturation emerge naturally from Ohm's law** with zero artificial L2 division formula on the MBON dendrites.",
        "",
        "## Verification Gates (`all_gates_passed = " + str(summary["all_gates_passed"]) + "`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| `voltage_reversal_bounds` | **{'PASS' if g['voltage_reversal_bounds'] else 'FAIL'}** | `10x`/`100x` bursts stay strictly inside `[-80, 0] mV` (`[{vb['scenarios']['extreme_10x_exc_inh_burst']['vd_min_mv']:.2f}, {vb['scenarios']['extreme_10x_exc_inh_burst']['vd_max_mv']:.2f}] mV`); closed-loop Seed 7201: `[{cl['closed_loop_voltage_bounds_mv'][0]:.2f}, {cl['closed_loop_voltage_bounds_mv'][1]:.2f}] mV` |",
        f"| `natural_coba_shunting_sublinearity` | **{'PASS' if g['natural_coba_shunting_sublinearity'] else 'FAIL'}** | 2x chord/single dendritic ratio = **`{sh['chord_to_single_ratio']:.3f}`** (`< 1.75`); `g_inh = 2 nS` shunts `V_d` by **`{sh['divisive_shunt_reduction']*100:.1f}%`**; `200 nS` pure `g_inh` min `V_d = {sh['extreme_inh_200ns_min_vd_mv']:.3f} mV >= -70.0 mV`; `tau_eff`: `{sh['tau_eff_small_g_ms']} ms -> {sh['tau_eff_shunted_g_ms']} ms` |",
        f"| `spiking_vpn_sensory_fidelity` | **{'PASS' if g['spiking_vpn_sensory_fidelity'] else 'FAIL'}** | 4-lane linear decode on `7201_singles`: **`{sf['decode_7201_singles']['kc_bilateral_295_hit_pm10']*100:.2f}%`** (`L: {sf['decode_7201_singles']['kc_left_147_hit_pm10']*100:.2f}%`, `R: {sf['decode_7201_singles']['kc_right_148_hit_pm10']*100:.2f}%`); VPN onset rates `L={sf['rates_7201_singles']['vpn_left_onset_hz']:.2f} Hz`, `R={sf['rates_7201_singles']['vpn_right_onset_hz']:.2f} Hz` (`5-45 Hz`); **`0`** steady-state stripe spikes (`t >= 0.5 s`) across synthetic & archived `visual-delay-001` stripes |",
        f"| `closed_loop_coba_learning_seed7201` | **{'PASS' if g['closed_loop_coba_learning_seed7201'] else 'FAIL'}** | Beats `rotated` and `visual_off (< 1%)` on all 3 tasks (`singles`, zero-shot `chords`, unseen `song`) with full Track 3 VNC/FeCO motor plant |",
        f"| `strict_causality` | **{'PASS' if g['strict_causality'] else 'FAIL'}** | Bit-identical pre-cutout traces across `coba_2c_step_1ms` (`{ca['coba_2c_causal']}`), `spiking_vpn_to_coba_kc` (`{ca['spiking_vpn_kc_causal']}`), and full closed-loop brain (`{ca['closed_loop_brain_causal']}`) |",
        "",
        "## Seed `7201` Closed-Loop Benchmark (Spiking-VPN + COBA-2C + Track 3 VNC/FeCO)",
        "",
        "Zero artificial L2 dendritic division, zero rate-VPN drives, zero hardcoded hold timer (`295` COBA KCs, `11` COBA-2C bilateral MBONs with `17` real v783 cross-talk edges, `2` COBA-2C relays, `4` COBA-2C DNs with somatic K+ AHP, Track 3 `vnc_premotor_step_1ms`):",
        "",
        "| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | Mean Utility | Total Downs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("song", ("initial", "inherited", "inherited_rotated", "trained", "rotated", "visual_off")),
    ):
        for arm in arms:
            r = tasks[phase][arm]
            ch_str = (
                f"{r['chord_all_first_great']*100:.2f}% ({r['chord_all_fg_count']}/{r['chords']})"
                if r["chords"]
                else "—"
            )
            ex_str = (
                f"{r['chord_exact_keys']*100:.2f}% ({r['chord_exact_count']}/{r['chords']})"
                if phase == "chords" and r["chords"]
                else f"{r['exact_keys']*100:.2f}%"
            )
            lines.append(
                f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | {ex_str} | "
                f"{r['all_first_great']*100:.2f}% | {ch_str} | {r['utility']:+.3f} | {r['total_downs']} |"
            )

    lines.extend([
        "",
        "## Drop-In `@njit` API for the Unified 6-Seed Brain",
        "",
        "- `pack_coba_2c_coeffs(params=None, dg_ahp_ns=None, ref_steps=None)` & `coba_2c_step_1ms(v_d, v_s, g_ahp, ref, g_d_exc, g_d_inh, g_s_exc, g_s_inh, coeffs)`",
        "- `pack_spiking_vpn_coeffs(params=None, ...)` & `spiking_vpn_step_1ms(v_vpn, ref_vpn, g_sfa, s_vpn, g_in_exc, coeffs)` & `spiking_vpn_layer(x_vpn, g_drive_ns, tau_ad_s, g_ad, polarity, coeffs, init_ad_to_first=False)`",
        "- `pack_coba_kc_coeffs(params=None)` & `coba_kc_step_1ms(v_kc, ref_kc, g_sfa, s_kc, s_apl, g_exc_in, coeffs)` & `spiking_vpn_to_coba_kc_stream(x_in, params=None, proj_matrix=None)`",
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe -m synapses.coba_spiking_vpn --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_coba_spiking_vpn.py -q",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_coba_spiking_vpn_audit(out=OUT, verify=False):
    """Run all 5 biophysical verification gates and Seed 7201 closed-loop benchmark."""
    t0 = time.perf_counter()
    g_bounds = verify_voltage_reversal_bounds()
    g_shunt = verify_natural_coba_shunting_sublinearity()
    g_sensory = verify_spiking_vpn_sensory_fidelity()
    g_closed = run_seed7201_coba_benchmark(DEFAULT_COBA_BRAIN_CFG)
    g_causal = verify_strict_causality()

    gates = dict(
        voltage_reversal_bounds=bool(g_bounds["passed"]),
        natural_coba_shunting_sublinearity=bool(g_shunt["passed"]),
        spiking_vpn_sensory_fidelity=bool(g_sensory["passed"]),
        closed_loop_coba_learning_seed7201=bool(g_closed["passed"]),
        strict_causality=bool(g_causal["passed"]),
    )
    all_passed = bool(all(gates.values()))

    summary = dict(
        study="spiking-vpn-coba-001",
        all_gates_passed=all_passed,
        gates=gates,
        coba_2c_params=COBA_2C_PARAMS,
        spiking_vpn_params=SPIKING_VPN_PARAMS,
        closed_loop_config=DEFAULT_COBA_BRAIN_CFG,
        left_mbon_order=list(MBON7_ORDER),
        right_mbon_order=list(RIGHT_MBON_ORDER),
        dn_order=list(DN_ORDER),
        keys=list(KEYS),
        measurements=dict(
            voltage_reversal_bounds=g_bounds,
            natural_coba_shunting_sublinearity=g_shunt,
            spiking_vpn_sensory_fidelity=g_sensory,
            closed_loop_coba_learning_seed7201=g_closed,
            strict_causality=g_causal,
        ),
    )

    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        write(out / "summary.json", summary)
        (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    else:
        saved = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert saved["all_gates_passed"] is True
        assert all_passed is True
        assert saved["gates"] == gates
        for phase in ("singles", "chords", "song"):
            for arm in ("trained", "rotated", "visual_off"):
                np.testing.assert_allclose(
                    saved["measurements"]["closed_loop_coba_learning_seed7201"]["tasks"][phase][arm]["lazer_acc"],
                    g_closed["tasks"][phase][arm]["lazer_acc"],
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    saved["measurements"]["closed_loop_coba_learning_seed7201"]["tasks"][phase][arm]["exact_keys"],
                    g_closed["tasks"][phase][arm]["exact_keys"],
                    atol=1e-9,
                )

    dt_s = time.perf_counter() - t0
    si = g_closed["tasks"]["singles"]
    ch = g_closed["tasks"]["chords"]
    sg = g_closed["tasks"]["song"]
    print(
        f"spiking-vpn-coba-001 ({dt_s:.1f}s): all_gates_passed={all_passed} | gates={gates}\n"
        f"  Decode 7201_singles: bi={g_sensory['decode_7201_singles']['kc_bilateral_295_hit_pm10']*100:.2f}% "
        f"| Shunt ratio={g_shunt['chord_to_single_ratio']:.3f}\n"
        f"  Seed 7201 singles: trained={si['trained']['lazer_acc']*100:.2f}% ({si['trained']['exact_keys']*100:.2f}% exact) "
        f"vs rot={si['rotated']['lazer_acc']*100:.2f}% ({si['rotated']['exact_keys']*100:.2f}%) "
        f"vs voff={si['visual_off']['lazer_acc']*100:.2f}%\n"
        f"  Seed 7201 chords:  trained={ch['trained']['lazer_acc']*100:.2f}% ({ch['trained']['chord_exact_keys']*100:.2f}% exact) "
        f"vs rot={ch['rotated']['lazer_acc']*100:.2f}% ({ch['rotated']['chord_exact_keys']*100:.2f}%) "
        f"vs voff={ch['visual_off']['lazer_acc']*100:.2f}%\n"
        f"  Seed 7201 song:    trained={sg['trained']['lazer_acc']*100:.2f}% ({sg['trained']['exact_keys']*100:.2f}% exact) "
        f"vs rot={sg['rotated']['lazer_acc']*100:.2f}% ({sg['rotated']['exact_keys']*100:.2f}%) "
        f"vs voff={sg['visual_off']['lazer_acc']*100:.2f}%",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--verify"]
    run_coba_spiking_vpn_audit(Path(args[0]) if args else OUT, verify=verify_flag)
