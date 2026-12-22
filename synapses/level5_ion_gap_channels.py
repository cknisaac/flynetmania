"""Level 5 Upgrade B: Electrical Gap Junctions (Innexin) + Active Ion Channels (Somatic Shal/Kv4 I_A & Cacophony Cav2).

Extends the Unified Level 5 Biological Brain (`synapses/level5_unified_bio.py`, kept strictly read-only)
with biophysically grounded *Drosophila melanogaster* mechanisms:

1. **Electrical Gap Junctions (`Innexin`: `APL<->DPM` `Inx6/Inx7` & `KC<->KC` `Inx5/Inx6`) + Inhibitory `mAChR-B` Chemical `KC<->KC`:**
   - `APL<->DPM` heterotypic `Inx6/Inx7` gap junctions (Wu et al., 2011, *Current Biology* 21:848-854;
     `Inx7` in APL, `Inx6` in DPM) modeled via true ohmic coupling `I_gap = g_gap * (V_j - V_i)` between
     ipsilateral COBA membrane compartments `APL_L/R` (`C=20 pF, g_L=1.0 nS`) and `DPM_L/R` (`C=25 pF, g_L=1.0 nS`),
     with `g_gap_apl_dpm = 0.035 nS` yielding `~3.4%` bidirectional electrical coupling (`1-5%` range).
   - `KC<->KC` `Inx5/Inx6` axo-axonic electrical gap junctions (Liu et al., 2016, *eLife* 5:e13238; small
     physiological coupling coefficient `~1-5%`) carry fast depolarizing lateral synchronization, while
     chemical axo-axonic `KC<->KC` ACh acts via slow inhibitory `mAChR-B` (`G_i/o`, `tau = 150 ms`, `E_K = -80 mV`,
     plus lateral axonal `Ca2+` suppression; Manoim et al., 2022, *Curr. Biol.* 32:4438-4450).
   - **Anatomical proxy note:** Electron microscopy (FlyWire FAFB v783) cannot resolve gap junctions directly;
     we explicitly use symmetrized FlyWire `KCg-d<->KCg-d` (`737` undirected pairs from `6,039` syn) and
     `KCab-p<->KCab-p` (`1,652` undirected pairs from `15,949` syn) contact adjacency from
     `results/level5-unified-bio-001/unified_level5_connectome.npz` as the anatomical apposition proxy,
     with `g_gap_kcgd = 0.025 nS` and `g_gap_kcabp = 0.015 nS` (`CC ~ 1.3-2.4%`, zero runaway).

2. **Somatic `Shal` (`Kv4`) `I_A` Transient Voltage-Gated K+ Channel** (exported parameter keys retain
   `shaker_*` prefix for backward compatibility):
   - Grounded in *Drosophila* somatic `Shal` (`Kv4`) electrophysiology (Gasque et al., 2005, *J. Neurosci.*
     25:2348-2358; Solc & Aldrich, 1988, *J. Neurosci.* 8:2556-2570; Baker & Salkoff, 1990, *Neuron* 4:129-140;
     Gu & O'Dowd, 2006, *J. Neurosci.* 26:265-272; Turner et al., 2008, *J. Neurophysiol.* 99:734-746):
     somatic `Shal` (`Kv4`) dominates the somatodendritic `I_A` current with hyperpolarized inactivation
     `V_half_h = -65.0 mV`, `tau_h = 20.0 ms` (whereas `Shaker`/`Kv1` is primarily axonal).
   - Hodgkin-Huxley gating `I_A = g_bar_A * m_A^3 * h_A * (V - E_K)` with `E_K = -80.0 mV`,
     `V_half_m = -40.0 mV`, `k_m = 8.0 mV` (so macroscopic `m_inf^3` half-activation is `-29.2 mV ~ -30 mV`),
     `tau_m = 1.5 ms`, `V_half_h = -65.0 mV`, `k_h = 6.0 mV`, `tau_h = 20.0 ms`, `g_bar_A = 7.0 nS` in KCs
     (and `6.0 nS` in DNs), integrated stably via exponential Rush-Larsen + exact exponential-Euler at
     `dt = 0.50 ms` (verified convergent across `dt = 0.25, 0.50, 1.00 ms`).

3. **`cacophony` (`Dmca1A`, Cav2) Voltage-Gated Ca2+ Channel in KC Presynaptic Boutons:**
   - Grounded in Kawasaki et al. (2002, *J. Neurosci.* 22:5856-5863) and Ryglewski et al. (2012,
     *J. Physiol.* 590:809-822): HVA activation `m_Ca^2`, `V_half_Ca = -18.0 mV`, `k_Ca = 6.0 mV`,
     `tau_m_Ca = 1.0 ms`, `E_Ca = +80.0 mV`, `I_Ca = g_bar_Ca * m_Ca^2 * (E_Ca - V_bouton)`.
   - Tracks bouton voltage `V_bouton` (`V_soma` subthreshold; `1.0 ms` axonal AP excursion to `+15.0 mV`
     followed by `2.0 ms` repolarization at `V_reset = -60.0 mV`), driving continuous intracellular Ca2+
     influx (`tau_ca = 50.0 ms`) into the `Ca2+/CaM -> Rutabaga AC1` molecular synapse instead of a pure
     spike-delta impulse.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import events
from behavior.screens import sha, write
from vision.bilateral_cohort_streams import VPN_OUT as VPN_STREAM_ROOT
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
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .coba_spiking_vpn import (
    CC_DG_AHP,
    CC_E_EXC,
    CC_E_INH,
    CC_E_K,
    CC_E_L,
    CC_GC,
    CC_GLD,
    CC_GLS,
    CC_INV_CD,
    CC_INV_CS,
    CC_Q_AHP,
    CC_REF_STEPS,
    CC_V_RESET,
    CC_V_TH,
    COBA_2C_PARAMS,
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
    KC_GL,
    KC_INV_C,
    KC_K2_APL,
    KC_Q_APL,
    KC_Q_SFA,
    KC_Q_SYN,
    KC_REF_STEPS,
    KC_V_RESET,
    KC_V_TH,
    SPIKING_VPN_PARAMS,
    V_RESET_MV,
    V_TH_MV,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .deep_mb_biochem import MOLECULAR_PARAMS, molecular_synapse_simulate
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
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
    OUT as BASELINE_OUT,
    _aggregate_phase_arms,
    _cv5_decode_4lane,
    coba_vnc_premotor_step_1ms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    unified_fbn8_step_1ms,
    unified_lal_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-ion-gap-001")

# Published Drosophila biophysical parameters for Upgrade B
ION_GAP_PARAMS = dict(
    # 1. Electrical Gap Junctions (Wu et al. 2011 Curr. Biol.; Liu et al. 2016 eLife)
    gap_scale=1.0,
    g_gap_apl_dpm_ns=0.035,   # Inx6/Inx7 heterotypic APL<->DPM gap conductance (CC ~ 3.38%)
    g_gap_kcgd_ns=0.025,      # Inx5/Inx6 KCg-d<->KCg-d gap conductance (pairwise CC ~ 2.2%)
    g_gap_kcabp_ns=0.015,     # Inx5/Inx6 KCab-p<->KCab-p gap conductance (pairwise CC ~ 1.1-1.5%)
    c_apl_pf=20.0,            # Non-spiking APL membrane capacitance (tau_m = 20 ms at g_L = 1.0 nS)
    g_l_apl_ns=1.0,
    g_kc_to_apl_ns=2.0,       # KC->APL ACh conductance gain onto APL COBA compartment
    c_dpm_pf=25.0,            # Non-spiking DPM membrane capacitance (tau_m = 25 ms at g_L = 1.0 nS)
    g_l_dpm_ns=1.0,
    g_kc_to_dpm_coba_ns=0.40, # KC->DPM ACh conductance gain onto DPM COBA compartment
    g_apl_to_dpm_chem_ns=0.0, # Purely electrical APL->DPM depolarization + chemical KC->DPM
    # 1b. Inhibitory mAChR-B chemical KC<->KC (Manoim et al. 2022 Curr Biol 32:4438-4450)
    tau_machrb_ms=150.0,      # Slow mAChR-B G_i/o K+ conductance time constant (ms)
    k_machrb_ca=0.80,         # Lateral axonal Ca2+ suppression gain via G_i/o Cav2 inhibition
    # 2. Somatic Shal (Kv4) I_A Transient K+ Channel (Gasque et al. 2005 J Neurosci 25:2348;
    #    Solc & Aldrich 1988; Gu & O'Dowd 2006). Parameter keys retain `shaker_*` for backward compatibility.
    shaker_scale=1.0,
    g_bar_a_kc_ns=7.0,        # KC somatic Shal (Kv4) I_A maximal conductance (nS; ~100-500 pA peak at +40 mV)
    g_bar_a_dn_ns=6.0,        # DN somatic Shal (Kv4) I_A maximal conductance (nS)
    shaker_v_half_m_mv=-40.0, # Single-gate V_1/2 -> macroscopic m^3 V_1/2 = -29.2 mV (~ -30 mV)
    shaker_k_m_mv=8.0,
    shaker_tau_m_ms=1.5,      # Activation tau_m in [1, 2] ms
    shaker_v_half_h_mv=-65.0, # Somatic Shal (Kv4) inactivation V_1/2 = -65 mV (Gasque et al. 2005)
    shaker_k_h_mv=6.0,
    shaker_tau_h_ms=20.0,     # Somatic Shal (Kv4) inactivation tau_h in [15, 30] ms (Gasque et al. 2005)
    kc_substeps_per_ms=1,     # dt_kc = 1.00 ms (Rush-Larsen; verified convergent with 0.25 & 0.50 ms)
    # 3. Cacophony (Dmca1A, Cav2) Bouton Ca2+ Channel (Kawasaki et al. 2002; Ryglewski et al. 2012)
    cac_scale=1.0,
    cac_v_half_mv=-18.0,      # HVA half-activation (-20 to -15 mV)
    cac_k_mv=6.0,             # Boltzmann slope ~6 mV
    cac_tau_m_ms=1.0,         # HVA activation tau ~1 ms
    e_ca_mv=80.0,             # Ca2+ reversal potential (+60 to +120 mV)
    v_ap_peak_mv=15.0,        # Bouton AP peak excursion during 1 ms axonal action potential
    g_bar_ca_ns=0.40,         # Presynaptic bouton Cav2 maximal conductance (nS)
    # Normalization of bouton Ca2+ integral per 1 ms AP to Rutabaga k_ca units (34.4273 mV*ms at dt=1.0 ms)
    cac_ca_per_mv_ms=1.0 / 34.4273,
)

DEFAULT_ION_GAP_CFG = dict(DEFAULT_UNIFIED_CFG, **ION_GAP_PARAMS)


# ---------------------------------------------------------------------------
# 1. Symmetrized FlyWire Contact Proxy for Electrical Gap Junctions
# ---------------------------------------------------------------------------

def build_symmetric_gap_csr(mat_int: np.ndarray):
    """Build symmetric undirected CSR contact proxy from FlyWire EM apposition matrix.

    Note: Electron microscopy (FlyWire FAFB v783) cannot resolve gap junctions directly;
    symmetrized axo-axonic contact adjacency `0.5 * (W + W^T)` is used as the anatomical
    apposition proxy for `Inx5/Inx6` electrical synapses (Liu et al. 2016).
    """
    n = mat_int.shape[0]
    sym = 0.5 * (mat_int.astype(np.float64) + mat_int.astype(np.float64).T)
    np.fill_diagonal(sym, 0.0)
    nz = sym[sym > 0.0]
    mean_sqrt = float(np.sqrt(nz).mean()) if len(nz) > 0 else 1.0
    indptr = np.zeros(n + 1, dtype=np.int64)
    idx_list = []
    val_list = []
    for i in range(n):
        cols = np.flatnonzero(sym[i] > 0.0)
        for j in cols:
            idx_list.append(int(j))
            val_list.append(float(math.sqrt(sym[i, j]) / mean_sqrt))
        indptr[i + 1] = len(idx_list)
    return indptr, np.asarray(idx_list, dtype=np.int64), np.asarray(val_list, dtype=np.float64)


def prepare_ion_gap_connectome(uconn: dict) -> dict:
    """Add symmetrized KC<->KC gap-junction CSR arrays to unified connectome dict."""
    if "gap_kcgd_indptr" in uconn and "gap_kcabp_indptr" in uconn:
        return uconn
    out = dict(uconn)
    gp, gi, gw = build_symmetric_gap_csr(uconn["kcgd_to_kcgd"])
    ap, ai, aw = build_symmetric_gap_csr(uconn["kcabp_to_kcabp"])
    out["gap_kcgd_indptr"] = gp
    out["gap_kcgd_indices"] = gi
    out["gap_kcgd_w"] = gw
    out["gap_kcabp_indptr"] = ap
    out["gap_kcabp_indices"] = ai
    out["gap_kcabp_w"] = aw
    return out


# ---------------------------------------------------------------------------
# 2. Rush-Larsen Shaker (I_A), Cacophony (Cav2), and 423-KC + APL/DPM Step
# ---------------------------------------------------------------------------

@njit(cache=True)
def shaker_rush_larsen_step(v_mv, m_a, h_a, v_half_m, k_m, q_m, v_half_h, k_h, q_h, g_bar_a):
    """Advance somatic Shal (Kv4) I_A gating `(m_A, h_A)` via Rush-Larsen (symbol preserved for compatibility)."""
    m_inf = 1.0 / (1.0 + math.exp(-(v_mv - v_half_m) / k_m))
    h_inf = 1.0 / (1.0 + math.exp((v_mv - v_half_h) / k_h))
    m_n = m_inf + (m_a - m_inf) * q_m
    h_n = h_inf + (h_a - h_inf) * q_h
    g_a = g_bar_a * (m_n * m_n * m_n) * h_n
    return m_n, h_n, g_a


@njit(cache=True)
def cacophony_bouton_step(v_bouton, m_ca, ca_conc, v_half_ca, k_ca_v, q_m_ca, e_ca, q_ca_conc, ca_scale, g_ca_scale):
    """Advance presynaptic bouton cacophony (Dmca1A, Cav2) channel and intracellular Ca2+."""
    m_inf = 1.0 / (1.0 + math.exp(-(v_bouton - v_half_ca) / k_ca_v))
    m_n = m_inf + (m_ca - m_inf) * q_m_ca
    drive = g_ca_scale * (m_n * m_n) * (e_ca - v_bouton)
    if drive < 0.0:
        drive = 0.0
    ca_n = q_ca_conc * ca_conc + ca_scale * drive
    return m_n, ca_n, drive


@njit(cache=True)
def _fast_shaker_step(vu, m_a, h_a, e_l, v_reset, m0_a_el, h0_a_el, m0_a_rst, h0_a_rst, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a, g_bar_a):
    if abs(vu - e_l) < 1e-12:
        mn = m0_a_el + (m_a - m0_a_el) * qm_a
        hn = h0_a_el + (h_a - h0_a_el) * qh_a
        return mn, hn, g_bar_a * (mn * mn * mn) * hn
    if abs(vu - v_reset) < 1e-12:
        mn = m0_a_rst + (m_a - m0_a_rst) * qm_a
        hn = h0_a_rst + (h_a - h0_a_rst) * qh_a
        return mn, hn, g_bar_a * (mn * mn * mn) * hn
    return shaker_rush_larsen_step(vu, m_a, h_a, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a, g_bar_a)


@njit(cache=True)
def _fast_cacophony_step(v_bouton, m_ca, ca_conc, e_l, v_reset, v_ap_peak, m0_ca_el, m0_ca_rst, m0_ca_ap, v_half_ca, k_ca_v, qm_ca, e_ca, q_ca_conc, ca_scale, cac_scale):
    if abs(v_bouton - e_l) < 1e-12:
        mc = m0_ca_el + (m_ca - m0_ca_el) * qm_ca
        drv = cac_scale * (mc * mc) * (e_ca - e_l)
        return mc, q_ca_conc * ca_conc + ca_scale * (drv if drv > 0.0 else 0.0)
    if abs(v_bouton - v_ap_peak) < 1e-12:
        mc = m0_ca_ap + (m_ca - m0_ca_ap) * qm_ca
        drv = cac_scale * (mc * mc) * (e_ca - v_ap_peak)
        return mc, q_ca_conc * ca_conc + ca_scale * (drv if drv > 0.0 else 0.0)
    if abs(v_bouton - v_reset) < 1e-12:
        mc = m0_ca_rst + (m_ca - m0_ca_rst) * qm_ca
        drv = cac_scale * (mc * mc) * (e_ca - v_reset)
        return mc, q_ca_conc * ca_conc + ca_scale * (drv if drv > 0.0 else 0.0)
    mc, ca_n, _ = cacophony_bouton_step(v_bouton, m_ca, ca_conc, v_half_ca, k_ca_v, qm_ca, e_ca, q_ca_conc, ca_scale, cac_scale)
    return mc, ca_n


@njit(cache=True)
def coba_2c_shaker_step_1ms(
    v_d, v_s, g_ahp, ref, m_a, h_a,
    g_d_exc, g_d_inh, g_s_exc, g_s_inh,
    coeffs, v_half_m, k_m, q_m, v_half_h, k_h, q_h, g_bar_a,
):
    """Advance COBA-2C neuron (e.g. DN) by 1 ms with somatic Shal (Kv4) I_A via Rush-Larsen + M-matrix."""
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

    m_n, h_n, g_a = shaker_rush_larsen_step(v_s, m_a, h_a, v_half_m, k_m, q_m, v_half_h, k_h, q_h, g_bar_a)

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
        gs = gls + ge_s + gi_s + g_ahp_n + g_a + gc
        is_tot = gls * e_l + ge_s * e_exc + gi_s * e_inh + (g_ahp_n + g_a) * e_k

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

    return v_d_n, v_s_n, g_ahp_n, ref_n, m_n, h_n, spiked


@njit(cache=True)
def unified_423kc_ion_gap_step_1ms(
    # 295 KCg-d state
    v_g, v_g_prev, ref_g, g_sfa_g, s_g, m_ag, h_ag, m_cag, ca_g, g_exc_vpn_g,
    # 128 KCab-p state
    v_a, v_a_prev, ref_a, g_sfa_a, s_a, m_aa, h_aa, m_caa, ca_a, g_drv_a,
    # Bilateral APL & DPM COBA + slow chemical state
    s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
    # Chemical & Gap-junction CSR + DPM weights
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    gap_g_indptr, gap_g_indices, gap_g_w,
    gap_a_indptr, gap_a_indices, gap_a_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    # Chemical gains
    g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
    # Gap-junction & ion-channel parameters
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
    cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
    sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
    q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    kc_coeffs,
    buf_rec_g, buf_rec_a,
):
    """Advance 295 KCg-d + 128 KCab-p + APL_L/R + DPM_L/R by 1 ms with gap junctions, Shaker I_A & Cacophony Ca2+."""
    inv_c = kc_coeffs[KC_INV_C]
    gl = kc_coeffs[KC_GL]
    e_exc = kc_coeffs[KC_E_EXC]
    e_inh = kc_coeffs[KC_E_INH]
    e_l = kc_coeffs[KC_E_L]
    e_k = kc_coeffs[KC_E_K]
    v_th = kc_coeffs[KC_V_TH]
    v_reset = kc_coeffs[KC_V_RESET]
    ref_ms = float(int(kc_coeffs[KC_REF_STEPS]))
    dg_sfa = kc_coeffs[KC_DG_SFA]
    q_syn = kc_coeffs[KC_Q_SYN]
    q_apl = kc_coeffs[KC_Q_APL]
    g_apl_max = kc_coeffs[KC_G_APL_MAX]
    k2_apl = kc_coeffs[KC_K2_APL]

    # 1) Slow inhibitory chemical mAChR-B KC<->KC conductance (Manoim et al. 2022: G_i/o, tau = 150 ms, E_K = -80 mV)
    q_machrb = math.exp(-1.0 / 150.0)
    a_machrb = 1.0 - q_machrb
    for u in range(295):
        s_g[u] *= q_syn
        buf_rec_g[u] = (buf_rec_g[u] * q_machrb) if g_kc_kc_ns > 0.0 else 0.0
    if g_kc_kc_ns > 0.0:
        for pre in range(295):
            sp = s_g[pre]
            if sp > 1e-6:
                sc = a_machrb * g_kc_kc_ns * sp
                st = kcgd_indptr[pre]
                en = kcgd_indptr[pre + 1]
                for e in range(st, en):
                    buf_rec_g[kcgd_indices[e]] += sc * kcgd_w[e]

    for u in range(128):
        if kcabp_scale > 0.0:
            s_a[u] *= q_syn
            buf_rec_a[u] = (buf_rec_a[u] * q_machrb) if g_kcabp_rec_ns > 0.0 else 0.0
        else:
            s_a[u] = 0.0
            ca_a[u] = 0.0
            buf_rec_a[u] = 0.0
    if kcabp_scale > 0.0 and g_kcabp_rec_ns > 0.0:
        for pre in range(128):
            sp = s_a[pre]
            if sp > 1e-6:
                sc = a_machrb * g_kcabp_rec_ns * sp
                st = kcabp_indptr[pre]
                en = kcabp_indptr[pre + 1]
                for e in range(st, en):
                    buf_rec_a[kcabp_indices[e]] += sc * kcabp_w[e]

    # 2) Hill-saturated bilateral APL GABA conductance (driven by COBA V_apl + DPM)
    dv_apl_0 = v_apl_mv[0] - e_l
    dv_apl_1 = v_apl_mv[1] - e_l
    act_apl_0 = (dv_apl_0 / 125.0) if dv_apl_0 > 0.0 else 0.0
    act_apl_1 = (dv_apl_1 / 125.0) if dv_apl_1 > 0.0 else 0.0
    # Combine graded COBA APL depolarization with fast KC-APL trace
    s0 = 0.5 * (s_apl[0] + act_apl_0) + g_dpm_to_apl * s_dpm_gaba[0]
    s1 = 0.5 * (s_apl[1] + act_apl_1) + g_dpm_to_apl * s_dpm_gaba[1]
    g_apl_l = g_apl_max * ((s0 * s0) / (k2_apl + s0 * s0))
    g_apl_r = g_apl_max * ((s1 * s1) / (k2_apl + s1 * s1))

    v_min = e_exc
    v_max = e_k
    sp_gl = 0
    sp_gr = 0
    sp_al = 0
    sp_ar = 0

    # Precompute exact resting/reset/AP Boltzmann steady states to avoid redundant exp() calls
    m0_a_el = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a_el = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_a_rst = 1.0 / (1.0 + math.exp(-(v_reset - vhm_a) / km_a))
    h0_a_rst = 1.0 / (1.0 + math.exp((v_reset - vhh_a) / kh_a))
    m0_ca_el = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))
    m0_ca_rst = 1.0 / (1.0 + math.exp(-(v_reset - v_half_ca) / k_ca_v))
    m0_ca_ap = 1.0 / (1.0 + math.exp(-(v_ap_peak - v_half_ca) / k_ca_v))

    # 3) Sub-millisecond / 1 ms Rush-Larsen + Exponential-Euler step for 423 KCs
    for _sk in range(sub_kc):
        for u in range(295):
            v_g_prev[u] = v_g[u]
        if kcabp_scale > 0.0:
            for u in range(128):
                v_a_prev[u] = v_a[u]

        for u in range(295):
            g_sfa_g[u] *= q_sfa_kc
            vu = v_g_prev[u]
            if g_bar_a_kc_ns > 0.0:
                m_ag[u], h_ag[u], ga = _fast_shaker_step(
                    vu, m_ag[u], h_ag[u], e_l, v_reset,
                    m0_a_el, h0_a_el, m0_a_rst, h0_a_rst,
                    vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a, g_bar_a_kc_ns,
                )
            else:
                ga = 0.0

            if ref_g[u] > 1e-9:
                # First 1.0 ms of refractory = axonal AP peak for bouton cacophony, soma stays at v_reset
                v_bouton = v_ap_peak if ref_g[u] > (ref_ms - 1.0 - 1e-9) else v_reset
                ref_g[u] -= dt_kc
                if ref_g[u] < 1e-9:
                    ref_g[u] = 0.0
                v_g[u] = v_reset
            else:
                ge = g_exc_vpn_g[u]
                if ge < 0.0:
                    ge = 0.0
                g_inh = (g_apl_l if u < 147 else g_apl_r) + g_dpm_to_kc_ns * (
                    dpm_to_kcgd_w[0, u] * s_dpm_gaba[0] + dpm_to_kcgd_w[1, u] * s_dpm_gaba[1]
                )
                # Slow inhibitory mAChR-B G_i/o K+ conductance acts at E_K = -80 mV
                gs = g_sfa_g[u] + ga + buf_rec_g[u]
                ggap_sum = 0.0
                igap_sum = 0.0
                if g_gap_g_ns > 0.0:
                    st_g = gap_g_indptr[u]
                    en_g = gap_g_indptr[u + 1]
                    for e in range(st_g, en_g):
                        gg = g_gap_g_ns * gap_g_w[e]
                        ggap_sum += gg
                        igap_sum += gg * v_g_prev[gap_g_indices[e]]
                gtot = gl + ge + g_inh + gs + ggap_sum
                vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k + igap_sum) / gtot
                vn = vinf + (vu - vinf) * math.exp(-(dt_kc * inv_c) * gtot)
                if vn >= v_th:
                    v_g[u] = v_reset
                    ref_g[u] = ref_ms
                    v_bouton = v_ap_peak
                    s_g[u] += 1.0
                    g_sfa_g[u] += dg_sfa
                    if u < 147:
                        sp_gl += 1
                    else:
                        sp_gr += 1
                else:
                    v_g[u] = vn
                    v_bouton = vn

            if cac_scale > 0.0:
                # Lateral mAChR-B G_i/o inhibition of presynaptic Cav2 (cacophony) Ca2+ influx
                cac_eff = cac_scale / (1.0 + 0.80 * buf_rec_g[u])
                m_cag[u], ca_g[u] = _fast_cacophony_step(
                    v_bouton, m_cag[u], ca_g[u], e_l, v_reset, v_ap_peak,
                    m0_ca_el, m0_ca_rst, m0_ca_ap,
                    v_half_ca, k_ca_v, qm_ca, e_ca, q_ca_kc, cac_ca_dt_scale, cac_eff,
                )
            else:
                ca_g[u] = 0.0

            vu_n = v_g[u]
            if vu_n < v_min:
                v_min = vu_n
            if vu_n > v_max:
                v_max = vu_n

        if kcabp_scale > 0.0:
            for u in range(128):
                g_sfa_a[u] *= q_sfa_kc
                vu = v_a_prev[u]
                if g_bar_a_kc_ns > 0.0:
                    m_aa[u], h_aa[u], ga = _fast_shaker_step(
                        vu, m_aa[u], h_aa[u], e_l, v_reset,
                        m0_a_el, h0_a_el, m0_a_rst, h0_a_rst,
                        vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a, g_bar_a_kc_ns,
                    )
                else:
                    ga = 0.0

                if ref_a[u] > 1e-9:
                    v_bouton = v_ap_peak if ref_a[u] > (ref_ms - 1.0 - 1e-9) else v_reset
                    ref_a[u] -= dt_kc
                    if ref_a[u] < 1e-9:
                        ref_a[u] = 0.0
                    v_a[u] = v_reset
                else:
                    gd = g_drv_a[u]
                    ge = gd if gd > 0.0 else 0.0
                    gi_drv = (-gd) if gd < 0.0 else 0.0
                    g_inh = (g_apl_l if u < 67 else g_apl_r) + gi_drv + g_dpm_to_kcabp_ns * (
                        dpm_to_kcabp_w[0, u] * s_dpm_gaba[0] + dpm_to_kcabp_w[1, u] * s_dpm_gaba[1]
                    )
                    # Slow inhibitory mAChR-B G_i/o K+ conductance acts at E_K = -80 mV
                    gs = g_sfa_a[u] + ga + buf_rec_a[u]
                    ggap_sum = 0.0
                    igap_sum = 0.0
                    if g_gap_a_ns > 0.0:
                        st_a = gap_a_indptr[u]
                        en_a = gap_a_indptr[u + 1]
                        for e in range(st_a, en_a):
                            gg = g_gap_a_ns * gap_a_w[e]
                            ggap_sum += gg
                            igap_sum += gg * v_a_prev[gap_a_indices[e]]
                    gtot = gl + ge + g_inh + gs + ggap_sum
                    vinf = (gl * e_l + ge * e_exc + g_inh * e_inh + gs * e_k + igap_sum) / gtot
                    vn = vinf + (vu - vinf) * math.exp(-(dt_kc * inv_c) * gtot)
                    if vn >= v_th:
                        v_a[u] = v_reset
                        ref_a[u] = ref_ms
                        v_bouton = v_ap_peak
                        s_a[u] += 1.0
                        g_sfa_a[u] += dg_sfa
                        if u < 67:
                            sp_al += 1
                        else:
                            sp_ar += 1
                    else:
                        v_a[u] = vn
                        v_bouton = vn

                if cac_scale > 0.0:
                    cac_eff = cac_scale / (1.0 + 0.80 * buf_rec_a[u])
                    m_caa[u], ca_a[u] = _fast_cacophony_step(
                        v_bouton, m_caa[u], ca_a[u], e_l, v_reset, v_ap_peak,
                        m0_ca_el, m0_ca_rst, m0_ca_ap,
                        v_half_ca, k_ca_v, qm_ca, e_ca, q_ca_kc, cac_ca_dt_scale, cac_eff,
                    )
                else:
                    ca_a[u] = 0.0

                vu_n = v_a[u]
                if vu_n < v_min:
                    v_min = vu_n
                if vu_n > v_max:
                    v_max = vu_n

    # 4) Update bilateral APL_L/R <-> DPM_L/R COBA compartments + Inx6/Inx7 electrical gap junctions
    s_apl[0] = q_apl * s_apl[0] + (float(sp_gl) / 147.0) + 0.15 * (float(sp_al) / 67.0)
    s_apl[1] = q_apl * s_apl[1] + (float(sp_gr) / 148.0) + 0.15 * (float(sp_ar) / 61.0)

    dpm_in_0 = 0.0
    dpm_in_1 = 0.0
    for u in range(295):
        sgu = s_g[u]
        if sgu > 1e-6:
            dpm_in_0 += kcgd_to_dpm_w[u, 0] * sgu
            dpm_in_1 += kcgd_to_dpm_w[u, 1] * sgu
    if kcabp_scale > 0.0:
        for u in range(128):
            sau = s_a[u]
            if sau > 1e-6:
                dpm_in_0 += kcabp_to_dpm_w[u, 0] * sau
                dpm_in_1 += kcabp_to_dpm_w[u, 1] * sau

    for h in range(2):
        va_prev = v_apl_mv[h]
        vd_prev = v_dpm_mv[h]
        ge_apl = g_kc_to_apl_ns * s_apl[h]
        gt_apl = g_l_apl + ge_apl + g_gap_ad_ns
        vinf_apl = (g_l_apl * e_l + ge_apl * e_exc + g_gap_ad_ns * vd_prev) / gt_apl
        v_apl_mv[h] = vinf_apl + (va_prev - vinf_apl) * math.exp(-inv_c_apl * gt_apl)

        if dpm_scale > 0.0:
            kc_drv = dpm_in_0 if h == 0 else dpm_in_1
            drv = 1.8 * kc_drv + 0.35 * s_apl[h]
            ge_dpm = g_kc_to_dpm_coba_ns * drv
            gt_dpm = g_l_dpm + ge_dpm + g_gap_ad_ns
            vinf_dpm = (g_l_dpm * e_l + ge_dpm * e_exc + g_gap_ad_ns * va_prev) / gt_dpm
            v_dpm_mv[h] = vinf_dpm + (vd_prev - vinf_dpm) * math.exp(-inv_c_dpm * gt_dpm)
            v_dpm[h] = q_dpm_m_1ms * v_dpm[h] + (1.0 - q_dpm_m_1ms) * drv
            # Electrical depolarization from APL<->DPM gap junction also contributes gently to DPM drive
            dv_gap = (v_dpm_mv[h] - e_l) * 0.025
            v_eff = v_dpm[h] + (dv_gap if dv_gap > 0.0 else 0.0)
            act = v_eff / (0.25 + v_eff) if v_eff > 0.0 else 0.0
            s_dpm_gaba[h] = q_dpm_gaba_1ms * s_dpm_gaba[h] + (1.0 - q_dpm_gaba_1ms) * (dpm_scale * act)
            dpm_5ht[h] = q_dpm_5ht_1ms * dpm_5ht[h] + (1.0 - q_dpm_5ht_1ms) * (dpm_scale * act)
        else:
            v_dpm_mv[h] = e_l
            v_dpm[h] = 0.0
            s_dpm_gaba[h] = 0.0
            dpm_5ht[h] = 0.0

        if v_apl_mv[h] < v_min:
            v_min = v_apl_mv[h]
        if v_apl_mv[h] > v_max:
            v_max = v_apl_mv[h]
        if v_dpm_mv[h] < v_min:
            v_min = v_dpm_mv[h]
        if v_dpm_mv[h] > v_max:
            v_max = v_dpm_mv[h]

    return sp_gl, sp_gr, sp_al, sp_ar, v_min, v_max


# ---------------------------------------------------------------------------
# 3. Open-Loop Biophysical Verification Gates (Upgrade B + 423-KC + Silence)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _probe_apl_dpm_coupling(g_gap_ad_ns, inject_target, i_inj_pa, n_ms=200):
    """Measure bidirectional APL<->DPM electrical coupling coefficient in COBA compartments."""
    e_l = E_L_MV
    va = e_l
    vd = e_l
    g_l = 1.0
    inv_ca = 1.0 / 20.0
    inv_cd = 1.0 / 25.0
    for _ in range(n_ms):
        va_p = va
        vd_p = vd
        ia = i_inj_pa if inject_target == 0 else 0.0
        id_ = i_inj_pa if inject_target == 1 else 0.0
        gt_a = g_l + g_gap_ad_ns
        vinf_a = (g_l * e_l + g_gap_ad_ns * vd_p + ia) / gt_a
        va = vinf_a + (va_p - vinf_a) * math.exp(-inv_ca * gt_a)
        gt_d = g_l + g_gap_ad_ns
        vinf_d = (g_l * e_l + g_gap_ad_ns * va_p + id_) / gt_d
        vd = vinf_d + (vd_p - vinf_d) * math.exp(-inv_cd * gt_d)
    dva = va - e_l
    dvd = vd - e_l
    return dva, dvd


@njit(cache=True)
def _probe_kc_network_coupling(indptr, indices, weights, n_kc, g_gap_ns, src_idx, i_inj_pa=5.0, n_ms=120):
    """Measure pairwise KC<->KC electrical coupling coefficient in the FlyWire-apposed KC network."""
    e_l = E_L_MV
    gl = 1.0
    inv_c = 0.1
    dt = 0.5
    v = np.full(n_kc, e_l, dtype=np.float64)
    vp = np.full(n_kc, e_l, dtype=np.float64)
    for _ in range(n_ms * 2):
        for i in range(n_kc):
            vp[i] = v[i]
        for i in range(n_kc):
            gg_sum = 0.0
            ig_sum = 0.0
            for e in range(indptr[i], indptr[i + 1]):
                gg = g_gap_ns * weights[e]
                gg_sum += gg
                ig_sum += gg * vp[indices[e]]
            iext = i_inj_pa if i == src_idx else 0.0
            gtot = gl + gg_sum
            vinf = (gl * e_l + ig_sum + iext) / gtot
            v[i] = vinf + (vp[i] - vinf) * math.exp(-(dt * inv_c) * gtot)
    return v - e_l


def verify_gate_gap_junctions(uconn: dict, cfg=DEFAULT_ION_GAP_CFG) -> dict:
    """Gate B1: APL<->DPM (Inx6/Inx7) & KC<->KC (Inx5/Inx6) electrical coupling in 1-5% physiological range."""
    conn = prepare_ion_gap_connectome(uconn)
    g_ad = float(cfg["g_gap_apl_dpm_ns"]) * float(cfg["gap_scale"])
    g_kcgd = float(cfg["g_gap_kcgd_ns"]) * float(cfg["gap_scale"])
    g_kcabp = float(cfg["g_gap_kcabp_ns"]) * float(cfg["gap_scale"])

    dva1, dvd1 = _probe_apl_dpm_coupling(g_ad, 0, 5.0)
    cc_apl_to_dpm = float(dvd1 / dva1) if abs(dva1) > 1e-9 else 0.0
    dva2, dvd2 = _probe_apl_dpm_coupling(g_ad, 1, 5.0)
    cc_dpm_to_apl = float(dva2 / dvd2) if abs(dvd2) > 1e-9 else 0.0
    dva_ko, dvd_ko = _probe_apl_dpm_coupling(0.0, 0, 5.0)
    cc_ad_ko = float(dvd_ko / dva_ko) if abs(dva_ko) > 1e-9 else 0.0

    # Measure KCg-d & KCab-p pairwise coupling on connected hubs
    deg_g = np.diff(conn["gap_kcgd_indptr"])
    src_g = int(np.argmax(deg_g > 2))
    dv_g = _probe_kc_network_coupling(conn["gap_kcgd_indptr"], conn["gap_kcgd_indices"], conn["gap_kcgd_w"], 295, g_kcgd, src_g)
    nbrs_g = conn["gap_kcgd_indices"][conn["gap_kcgd_indptr"][src_g] : conn["gap_kcgd_indptr"][src_g + 1]]
    cc_kcgd_mean = float(np.mean(dv_g[nbrs_g] / dv_g[src_g]))
    dv_g_ko = _probe_kc_network_coupling(conn["gap_kcgd_indptr"], conn["gap_kcgd_indices"], conn["gap_kcgd_w"], 295, 0.0, src_g)
    cc_kcgd_ko = float(np.mean(dv_g_ko[nbrs_g] / dv_g_ko[src_g]))

    deg_a = np.diff(conn["gap_kcabp_indptr"])
    src_a = int(np.argmax(deg_a > 5))
    dv_a = _probe_kc_network_coupling(conn["gap_kcabp_indptr"], conn["gap_kcabp_indices"], conn["gap_kcabp_w"], 128, g_kcabp, src_a)
    nbrs_a = conn["gap_kcabp_indices"][conn["gap_kcabp_indptr"][src_a] : conn["gap_kcabp_indptr"][src_a + 1]]
    cc_kcabp_mean = float(np.mean(dv_a[nbrs_a] / dv_a[src_a]))

    passed = bool(
        0.01 <= cc_apl_to_dpm <= 0.05
        and 0.01 <= cc_dpm_to_apl <= 0.05
        and 0.01 <= cc_kcgd_mean <= 0.05
        and 0.01 <= cc_kcabp_mean <= 0.05
        and cc_ad_ko == 0.0
        and cc_kcgd_ko == 0.0
    )
    return dict(
        passed=passed,
        cc_apl_to_dpm=round(cc_apl_to_dpm, 5),
        cc_dpm_to_apl=round(cc_dpm_to_apl, 5),
        cc_apl_dpm_ko=round(cc_ad_ko, 5),
        cc_kcgd_mean=round(cc_kcgd_mean, 5),
        cc_kcgd_ko=round(cc_kcgd_ko, 5),
        cc_kcabp_mean=round(cc_kcabp_mean, 5),
        kcgd_undirected_edges=int(len(conn["gap_kcgd_indices"]) // 2),
        kcabp_undirected_edges=int(len(conn["gap_kcabp_indices"]) // 2),
    )


@njit(cache=True)
def _probe_shaker_kc(dt_ms, g_bar_a, g_inh_hold, g_exc_step, vhm, km, vhh, kh, tau_m, tau_h, hold_ms=100.0, total_ms=350.0):
    c = 10.0
    gl = 1.0
    el = E_L_MV
    ek = E_K_MV
    ei = E_INH_MV
    ee = E_EXC_MV
    vth = V_TH_MV
    vres = V_RESET_MV
    ref_ms = 3.0

    v = el
    m = 1.0 / (1.0 + math.exp(-(v - vhm) / km))
    h = 1.0 / (1.0 + math.exp((v - vhh) / kh))
    gsfa = 0.0
    ref_left = 0.0
    qm = math.exp(-dt_ms / tau_m)
    qh = math.exp(-dt_ms / tau_h)
    qsfa = math.exp(-dt_ms / 120.0)

    n_steps = int(round(total_ms / dt_ms))
    first_sp = -1.0
    sp_count = 0
    vmin = 0.0
    vmax = -100.0
    h_at_release = 0.0

    for s in range(n_steps):
        t = (s + 1) * dt_ms
        gi = g_inh_hold if t <= hold_ms else 0.0
        ge = g_exc_step if t > hold_ms else 0.0
        if abs(t - hold_ms) < 0.6 * dt_ms:
            h_at_release = h
        gsfa *= qsfa
        m, h, ga = shaker_rush_larsen_step(v, m, h, vhm, km, qm, vhh, kh, qh, g_bar_a)
        if ref_left > 1e-9:
            ref_left -= dt_ms
            if ref_left < 1e-9:
                ref_left = 0.0
            v = vres
        else:
            gtot = gl + ge + gi + gsfa + ga
            vinf = (gl * el + ge * ee + gi * ei + (gsfa + ga) * ek) / gtot
            v = vinf + (v - vinf) * math.exp(-(dt_ms / c) * gtot)
            if v >= vth:
                if first_sp < 0.0:
                    first_sp = t - hold_ms
                sp_count += 1
                v = vres
                ref_left = ref_ms
                gsfa += 0.35
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    return first_sp, sp_count, h_at_release, vmin, vmax


def verify_gate_shaker_ia(cfg=DEFAULT_ION_GAP_CFG) -> dict:
    """Gate B2: Shaker (I_A) de-inactivation delays first spike & Shaker KO causes hyperexcitability/broadening."""
    gba = float(cfg["g_bar_a_kc_ns"]) * float(cfg["shaker_scale"])
    vhm = float(cfg["shaker_v_half_m_mv"])
    km = float(cfg["shaker_k_m_mv"])
    vhh = float(cfg["shaker_v_half_h_mv"])
    kh = float(cfg["shaker_k_h_mv"])
    tm = float(cfg["shaker_tau_m_ms"])
    th = float(cfg["shaker_tau_h_ms"])

    # 1. Subthreshold hyperpolarization -> de-inactivation -> delayed first spike (dt = 0.5 ms)
    t1_wt_hyp, n_wt_hyp, h_hyp, vmin1, vmax1 = _probe_shaker_kc(0.5, gba, 3.0, 0.35, vhm, km, vhh, kh, tm, th)
    t1_wt_rst, n_wt_rst, h_rst, _, _ = _probe_shaker_kc(0.5, gba, 0.0, 0.35, vhm, km, vhh, kh, tm, th)
    t1_ko_hyp, n_ko_hyp, _, _, _ = _probe_shaker_kc(0.5, 0.0, 3.0, 0.35, vhm, km, vhh, kh, tm, th)

    # 2. Transient onset burst step (30 ms) -> Shaker KO hyperexcitability / broadened burst
    _, burst_wt, _, _, _ = _probe_shaker_kc(0.5, gba, 3.0, 0.50, vhm, km, vhh, kh, tm, th, hold_ms=100.0, total_ms=130.0)
    _, burst_ko, _, _, _ = _probe_shaker_kc(0.5, 0.0, 3.0, 0.50, vhm, km, vhh, kh, tm, th, hold_ms=100.0, total_ms=130.0)

    # 3. Rush-Larsen timestep convergence across dt = 0.25, 0.50, 1.00 ms
    t1_dt025, _, _, _, _ = _probe_shaker_kc(0.25, gba, 3.0, 0.35, vhm, km, vhh, kh, tm, th)
    t1_dt100, _, _, _, _ = _probe_shaker_kc(1.00, gba, 3.0, 0.35, vhm, km, vhh, kh, tm, th)

    passed = bool(
        h_hyp > 2.5 * h_rst
        and t1_wt_hyp > t1_wt_rst + 3.0
        and t1_wt_hyp > t1_ko_hyp + 1.5
        and burst_ko > burst_wt
        and abs(t1_wt_hyp - t1_dt025) <= 1.0
        and abs(t1_dt100 - t1_dt025) <= 1.5
        and (E_K_MV <= vmin1 <= vmax1 <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        h_after_hyperpol=round(float(h_hyp), 4),
        h_at_rest=round(float(h_rst), 4),
        first_spike_wt_after_hyp_ms=round(float(t1_wt_hyp), 2),
        first_spike_wt_from_rest_ms=round(float(t1_wt_rst), 2),
        first_spike_ko_after_hyp_ms=round(float(t1_ko_hyp), 2),
        burst_spikes_wt=int(burst_wt),
        burst_spikes_shaker_ko=int(burst_ko),
        dt_convergence_first_spike_ms=dict(dt_025=t1_dt025, dt_050=t1_wt_hyp, dt_100=t1_dt100),
        v_bounds_mv=[round(float(vmin1), 3), round(float(vmax1), 3)],
    )


def verify_gate_cacophony_ca(cfg=DEFAULT_ION_GAP_CFG) -> dict:
    """Gate B3: Voltage-gated cacophony (Dmca1A, Cav2) Ca2+ drives Rutabaga AC1 LTD; cac KO abolishes LTD."""
    vh_ca = float(cfg["cac_v_half_mv"])
    k_ca_v = float(cfg["cac_k_mv"])
    e_ca = float(cfg["e_ca_mv"])
    qm_ca = math.exp(-0.5 / float(cfg["cac_tau_m_ms"]))
    q_ca_conc = math.exp(-0.5 / float(MOLECULAR_PARAMS["tau_ca_ms"]))
    ca_scale = float(cfg["cac_ca_per_mv_ms"]) * 0.5

    # 1. Voltage-clamp HVA activation curve (-55 mV -> +15 mV)
    iv_ca = {}
    for v_clamp in (-55.0, -45.0, -30.0, -20.0, -10.0, 0.0, 15.0):
        m = 1.0 / (1.0 + math.exp(-(E_L_MV - vh_ca) / k_ca_v))
        ca = 0.0
        for _ in range(20):  # 10 ms clamp
            m, ca, drv = cacophony_bouton_step(v_clamp, m, ca, vh_ca, k_ca_v, qm_ca, e_ca, q_ca_conc, ca_scale, 1.0)
        iv_ca[str(int(v_clamp))] = round(float(ca), 5)

    # 2. Simulate 4 forward-paired APs (1 ms @ +15 mV -> 2 ms @ -60 mV) vs graded depolarization vs cac KO
    n_ms = 8500
    dt_s = 0.001
    qm_1ms = math.exp(-1.0 / float(cfg["cac_tau_m_ms"]))
    qc_1ms = math.exp(-1.0 / float(MOLECULAR_PARAMS["tau_ca_ms"]))
    ca_scale_1ms = float(cfg["cac_ca_per_mv_ms"]) * 1.0

    def sim_bouton_ca_trace(ap_times_ms, cac_scale_val, clamp_mv=None):
        v_trace = np.full(n_ms, E_L_MV, dtype=np.float64)
        if clamp_mv is not None:
            for t in ap_times_ms:
                v_trace[int(t) : int(t) + 20] = clamp_mv
        else:
            for t in ap_times_ms:
                v_trace[int(t)] = float(cfg["v_ap_peak_mv"])
                v_trace[int(t) + 1 : int(t) + 3] = V_RESET_MV
        m = 1.0 / (1.0 + math.exp(-(E_L_MV - vh_ca) / k_ca_v))
        ca = 0.0
        ca_in = np.zeros(n_ms, dtype=np.float64)
        for t in range(n_ms):
            m, ca, drv = cacophony_bouton_step(v_trace[t], m, ca, vh_ca, k_ca_v, qm_1ms, e_ca, qc_1ms, ca_scale_1ms, cac_scale_val)
            # Feed incremental Ca2+ entry into molecular_synapse_simulate (which applies its own tau_ca decay)
            ca_in[t] = ca_scale_1ms * drv
        return ca_in

    kc_fwd = [300.0 + i * 2000.0 for i in range(4)]
    da_fwd = [t + 50.0 for t in kc_fwd]
    da_bwd = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd = [t + 50.0 for t in da_bwd]

    def run_mol_with_ca(ca_in_series, da_times_ms):
        p = dict(MOLECULAR_PARAMS, tau_stm_decay_s=0.0, tau_ltm_cons_s=0.0)
        da_b = np.zeros(n_ms, dtype=np.float64)
        for tm in da_times_ms:
            da_b[int(tm)] += 0.55
        da_sp = np.zeros(n_ms, dtype=np.float64)
        ht = np.full(n_ms, 0.35, dtype=np.float64)
        return molecular_synapse_simulate(
            ca_in_series, da_sp, da_b, ht, dt_s,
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
            0.0, 0.0, 0.0, 0.5,
        )

    _, c_fwd, p_fwd, wf_fwd, _, _ = run_mol_with_ca(sim_bouton_ca_trace(kc_fwd, 1.0), da_fwd)
    _, _, p_bwd, wf_bwd, _, _ = run_mol_with_ca(sim_bouton_ca_trace(kc_bwd, 1.0), da_bwd)
    _, _, p_ko, wf_ko, _, _ = run_mol_with_ca(sim_bouton_ca_trace(kc_fwd, 0.0), da_fwd)
    _, _, p_da, wf_da, _, _ = run_mol_with_ca(np.zeros(n_ms, dtype=np.float64), da_fwd)
    _, _, p_dep, wf_dep, _, _ = run_mol_with_ca(sim_bouton_ca_trace(kc_fwd, 1.0, clamp_mv=-15.0), da_fwd)

    dw_fwd = float(wf_fwd[-1] - 0.5)
    dw_bwd = float(wf_bwd[-1] - 0.5)
    dw_ko = float(wf_ko[-1] - 0.5)
    dw_da = float(wf_da[-1] - 0.5)
    dw_dep = float(wf_dep[-1] - 0.5)
    pka_ratio = float(p_fwd.sum()) / max(float(p_bwd.sum()), 1e-9)
    ko_elim = 1.0 - max(0.0, -dw_ko) / max(-dw_fwd, 1e-9)
    pairing_ko_elim = 1.0 - max(0.0, -(dw_ko - dw_da)) / max(-(dw_fwd - dw_da), 1e-9)

    passed = bool(
        iv_ca["-55"] < 0.01
        and iv_ca["-10"] > 10.0 * iv_ca["-45"]
        and dw_fwd < -0.10
        and dw_dep < -0.10
        and pka_ratio > 3.0
        and ko_elim >= 0.80
        and pairing_ko_elim >= 0.95
    )
    return dict(
        passed=passed,
        bouton_ca_by_voltage_mv=iv_ca,
        forward_ap_dw=round(dw_fwd, 5),
        graded_depol_minus15mV_dw=round(dw_dep, 5),
        backward_50ms_dw=round(dw_bwd, 5),
        da_alone_dw=round(dw_da, 5),
        cac_ko_dw=round(dw_ko, 5),
        cac_ko_ltd_elimination_frac=round(ko_elim, 5),
        cac_ko_pairing_ltd_elimination_frac=round(pairing_ko_elim, 5),
        fwd_to_bwd50_pka_ratio=round(pka_ratio, 3),
        camp_peak=round(float(c_fwd.max()), 5),
    )


@njit(cache=True)
def _run_423kc_ion_gap_stream_compiled(
    x_vpn_l, x_vpn_r, is_raw_306,
    w_vpn_kc_l, w_vpn_kc_r, w_vpn_kcabp_norm, w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    gap_g_indptr, gap_g_indices, gap_g_w,
    gap_a_indptr, gap_a_indices, gap_a_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad,
    g_kcabp_drv_ns, g_kc_kc_ns, g_kcabp_rec_ns,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, vhm_a, km_a, tau_m_a, vhh_a, kh_a, tau_h_a,
    cac_scale, v_half_ca, k_ca_v, tau_m_ca, e_ca, v_ap_peak, cac_ca_per_mv_ms,
    sub_kc, vpn_coeffs, kc_coeffs,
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
    dt_kc = 1.0 / float(sub_kc)
    q_sfa_kc = math.pow(kc_coeffs[KC_Q_SFA], dt_kc)
    q_ca_kc = math.exp(-dt_kc / 50.0)
    qm_a = math.exp(-dt_kc / tau_m_a)
    qh_a = math.exp(-dt_kc / tau_h_a)
    qm_ca = math.exp(-dt_kc / tau_m_ca)
    cac_ca_dt_scale = cac_ca_per_mv_ms * dt_kc
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(n_vpn, dtype=np.float64)
    gin = np.zeros(n_vpn, dtype=np.float64)
    vv = np.full(n_vpn, e_l, dtype=np.float64)
    rv = np.zeros(n_vpn, dtype=np.int32)
    sfv = np.zeros(n_vpn, dtype=np.float64)
    sv = np.zeros(n_vpn, dtype=np.float64)

    m0_a = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_ca = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))

    v_g = np.full(295, e_l, dtype=np.float64)
    v_gp = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.float64)
    sf_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    m_ag = np.full(295, m0_a, dtype=np.float64)
    h_ag = np.full(295, h0_a, dtype=np.float64)
    m_cg = np.full(295, m0_ca, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(128, e_l, dtype=np.float64)
    v_ap = np.full(128, e_l, dtype=np.float64)
    r_a = np.zeros(128, dtype=np.float64)
    sf_a = np.zeros(128, dtype=np.float64)
    s_a = np.zeros(128, dtype=np.float64)
    m_aa = np.full(128, m0_a, dtype=np.float64)
    h_aa = np.full(128, h0_a, dtype=np.float64)
    m_ca = np.full(128, m0_ca, dtype=np.float64)
    ca_a = np.zeros(128, dtype=np.float64)
    g_drv_a = np.zeros(128, dtype=np.float64)
    buf_a = np.zeros(128, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_apl_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)

    s_g_5ms = np.empty((n, 295), dtype=np.float32)
    s_a_5ms = np.empty((n, 128), dtype=np.float32)
    sp_gl_5ms = np.zeros(n, dtype=np.int64)
    sp_gr_5ms = np.zeros(n, dtype=np.int64)
    sp_al_5ms = np.zeros(n, dtype=np.int64)
    sp_ar_5ms = np.zeros(n, dtype=np.int64)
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

        fgl = 0; fgr = 0; fal = 0; far = 0
        for _ in range(sub):
            _, vmn, vmx = spiking_vpn_step_1ms(vv, rv, sfv, sv, gin, vpn_coeffs)
            if vmn < v_min: v_min = vmn
            if vmx > v_max: v_max = vmx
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

            sgl, sgr, sal, sar, kmn, kmx = unified_423kc_ion_gap_step_1ms(
                v_g, v_gp, r_g, sf_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g,
                v_a, v_ap, r_a, sf_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a,
                s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                gap_g_indptr, gap_g_indices, gap_g_w,
                gap_a_indptr, gap_a_indices, gap_a_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                g_kc_kc_ns, g_kcabp_rec_ns, 1.0,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
                g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
                g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
                g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
                cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
                sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
                q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, buf_g, buf_a,
            )
            fgl += sgl; fgr += sgr; fal += sal; far += sar
            if kmn < v_min: v_min = kmn
            if kmx > v_max: v_max = kmx

        sp_gl_5ms[f] = fgl; sp_gr_5ms[f] = fgr
        sp_al_5ms[f] = fal; sp_ar_5ms[f] = far
        for u in range(295): s_g_5ms[f, u] = s_g[u]
        for u in range(128): s_a_5ms[f, u] = s_a[u]

    return s_g_5ms, s_a_5ms, sp_gl_5ms, sp_gr_5ms, sp_al_5ms, sp_ar_5ms, v_min, v_max


def verify_gate_423kc_ion_gap_stability(uconn: dict, cfg=DEFAULT_ION_GAP_CFG) -> dict:
    """Gate B4: 423 KCs + gap junctions + Shaker + Cacophony remain sparse, zero runaway, >=98% 4-lane decode."""
    conn = prepare_ion_gap_connectome(uconn)
    v = np.load(VPN_STREAM_ROOT / "vpn_connectome.npz", allow_pickle=True)
    vpn_l = np.asarray(np.load(VPN_STREAM_ROOT / "7201_singles_vpn_l.npy"), dtype=np.float64)
    vpn_r = np.asarray(np.load(VPN_STREAM_ROOT / "7201_singles_vpn_r.npy"), dtype=np.float64)
    w_vl = np.asarray(v["W_vpn_kc_l"], dtype=np.float64)
    w_vr = np.asarray(v["W_vpn_kc_r"], dtype=np.float64)

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    ))

    gap_sc = float(cfg["gap_scale"])
    shk_sc = float(cfg["shaker_scale"])
    cac_sc = float(cfg["cac_scale"])

    sg, sa, sp_gl, sp_gr, sp_al, sp_ar, vmin, vmax = _run_423kc_ion_gap_stream_compiled(
        vpn_l, vpn_r, True, w_vl, w_vr, conn["w_vpn_kcabp_norm"], conn["w_shared_kc_to_kcabp"],
        conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
        conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
        conn["gap_kcgd_indptr"], conn["gap_kcgd_indices"], conn["gap_kcgd_w"],
        conn["gap_kcabp_indptr"], conn["gap_kcabp_indices"], conn["gap_kcabp_w"],
        conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"], conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
        120.0, float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kcabp_raw_drive_ns"]),
        float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]),
        float(cfg["g_kcabp_rec_ns"]) * float(cfg["kcabp_scale"]),
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]),
        float(cfg["dpm_scale"]),
        float(cfg["g_gap_kcgd_ns"]) * gap_sc,
        float(cfg["g_gap_kcabp_ns"]) * gap_sc,
        float(cfg["g_gap_apl_dpm_ns"]) * gap_sc,
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * shk_sc,
        float(cfg["shaker_v_half_m_mv"]), float(cfg["shaker_k_m_mv"]), float(cfg["shaker_tau_m_ms"]),
        float(cfg["shaker_v_half_h_mv"]), float(cfg["shaker_k_h_mv"]), float(cfg["shaker_tau_h_ms"]),
        cac_sc, float(cfg["cac_v_half_mv"]), float(cfg["cac_k_mv"]), float(cfg["cac_tau_m_ms"]),
        float(cfg["e_ca_mv"]), float(cfg["v_ap_peak_mv"]), float(cfg["cac_ca_per_mv_ms"]),
        int(cfg["kc_substeps_per_ms"]), vpn_coeffs, kc_coeffs,
    )
    dur_s = len(vpn_l) * 0.005
    kcgd_hz = float((sp_gl.sum() + sp_gr.sum()) / (dur_s * 295.0))
    kcabp_hz = float((sp_al.sum() + sp_ar.sum()) / (dur_s * 128.0))
    kc423_hz = float((sp_gl.sum() + sp_gr.sum() + sp_al.sum() + sp_ar.sum()) / (dur_s * 423.0))

    # Post-stimulus silence check (1 s blank after 2 s stimulus)
    n_blank = 200
    vl_tail = np.vstack([vpn_l[:400], np.zeros((n_blank, 117), dtype=np.float64)])
    vr_tail = np.vstack([vpn_r[:400], np.zeros((n_blank, 189), dtype=np.float64)])
    _, _, tgl, tgr, tal, tar, _, _ = _run_423kc_ion_gap_stream_compiled(
        vl_tail, vr_tail, True, w_vl, w_vr, conn["w_vpn_kcabp_norm"], conn["w_shared_kc_to_kcabp"],
        conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
        conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
        conn["gap_kcgd_indptr"], conn["gap_kcgd_indices"], conn["gap_kcgd_w"],
        conn["gap_kcabp_indptr"], conn["gap_kcabp_indices"], conn["gap_kcabp_w"],
        conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"], conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
        120.0, float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]),
        float(cfg["g_kcabp_raw_drive_ns"]),
        float(cfg["g_kc_kc_ns"]), float(cfg["g_kcabp_rec_ns"]),
        float(cfg["g_dpm_to_kc_ns"]), float(cfg["g_dpm_to_kcabp_ns"]), float(cfg["g_dpm_to_apl"]), 1.0,
        float(cfg["g_gap_kcgd_ns"]) * gap_sc,
        float(cfg["g_gap_kcabp_ns"]) * gap_sc,
        float(cfg["g_gap_apl_dpm_ns"]) * gap_sc,
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * shk_sc,
        float(cfg["shaker_v_half_m_mv"]), float(cfg["shaker_k_m_mv"]), float(cfg["shaker_tau_m_ms"]),
        float(cfg["shaker_v_half_h_mv"]), float(cfg["shaker_k_h_mv"]), float(cfg["shaker_tau_h_ms"]),
        cac_sc, float(cfg["cac_v_half_mv"]), float(cfg["cac_k_mv"]), float(cfg["cac_tau_m_ms"]),
        float(cfg["e_ca_mv"]), float(cfg["v_ap_peak_mv"]), float(cfg["cac_ca_per_mv_ms"]),
        int(cfg["kc_substeps_per_ms"]), vpn_coeffs, kc_coeffs,
    )
    post_blank = int((tgl[500:] + tgr[500:] + tal[500:] + tar[500:]).sum())

    # 5-fold 4-lane linear decode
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

    passed = bool(
        (0.5 <= kcgd_hz <= 10.0)
        and (0.5 <= kcabp_hz <= 10.0)
        and (0.5 <= kc423_hz <= 10.0)
        and (post_blank == 0)
        and (dec_g >= 0.98)
        and (dec_a >= 0.98)
        and (dec_423 >= 0.98)
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        kcgd_hz=round(kcgd_hz, 4),
        kcabp_raw306_hz=round(kcabp_hz, 4),
        kc423_mean_hz=round(kc423_hz, 4),
        post_stimulus_silence_spikes=post_blank,
        decode_295_kcgd=round(dec_g, 5),
        decode_128_kcabp=round(dec_a, 5),
        decode_423_combined=round(dec_423, 5),
        v_bounds_mv=[round(float(vmin), 4), round(float(vmax), 4)],
    )


# ---------------------------------------------------------------------------
# 4. Closed-Loop Upgrade B Engine (Gap Junctions + Shaker I_A + Cacophony Ca2+)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _simulate_ion_gap_level5_fly(
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    gap_g_indptr, gap_g_indices, gap_g_w,
    gap_a_indptr, gap_a_indices, gap_a_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed, fbn8_to_dan_signed,
    kcgd_to_dan_w, kcabp_to_dan_w,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    bg_exc_sp, bg_inh_sp, tonic_pam, tonic_ppl1,
    init_wpfl, init_wnfl, init_wpsl, init_wnsl,
    init_wpfr, init_wnfr, init_wpsr, init_wnsr,
    init_wpfa, init_wnfa, init_wpsa, init_wnsa,
    init_awpfl, init_awnfl, init_awpsl, init_awnsl,
    init_awpfr, init_awnfr, init_awpsr, init_awnsr,
    init_awpfa, init_awnfa, init_awpsa, init_awnsa,
    init_h_l, init_h_r, init_h_ab,
    aud_gains,
    targets_flat, targets_starts,
    is_global_da, rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs,
    # Stage 1 & Upgrade B params
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, g_bar_a_dn_ns, vhm_a, km_a, tau_m_a, vhh_a, kh_a, tau_h_a,
    cac_scale, v_half_ca, k_ca_v, tau_m_ca, e_ca, v_ap_peak, cac_ca_per_mv_ms,
    sub_kc,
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
    # Stage 4: COBA VNC + NMJ STP + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_rel,
):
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

    awpf_l = init_awpfl.copy(); awnf_l = init_awnfl.copy(); awps_l = init_awpsl.copy(); awns_l = init_awnsl.copy()
    awpf_r = init_awpfr.copy(); awnf_r = init_awnfr.copy(); awps_r = init_awpsr.copy(); awns_r = init_awnsr.copy()
    awpf_a = init_awpfa.copy(); awnf_a = init_awnfa.copy(); awps_a = init_awpsa.copy(); awns_a = init_awnsa.copy()

    h_l = init_h_l.copy(); h_r = init_h_r.copy(); h_ab = init_h_ab.copy()
    w_mid = 0.5 * w_max

    q_vad = math.exp(-dt / tau_vpn_ad_s)
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]
    dt_kc = 1.0 / float(sub_kc)
    q_sfa_kc = math.pow(kc_coeffs[KC_Q_SFA], dt_kc)
    q_ca_kc = math.exp(-dt_kc / tau_ca_ms)
    qm_a = math.exp(-dt_kc / tau_m_a)
    qh_a = math.exp(-dt_kc / tau_h_a)
    qm_a_1ms = math.exp(-1.0 / tau_m_a)
    qh_a_1ms = math.exp(-1.0 / tau_h_a)
    qm_ca = math.exp(-dt_kc / tau_m_ca)
    cac_ca_dt_scale = cac_ca_per_mv_ms * dt_kc
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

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
    sf_g = np.zeros(295, dtype=np.float64)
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
    sf_a = np.zeros(u_ab, dtype=np.float64)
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
    kc_sp_g = 0
    kc_sp_a = 0
    dpm_5ht_acc_l = 0.0
    dpm_5ht_acc_r = 0.0

    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)
    aud_sp_tot = 0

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
    acpt_l = np.zeros((7, n_aud), dtype=np.float64); acpw_l = np.zeros((7, n_aud), dtype=np.float64); acnt_l = np.zeros((7, n_aud), dtype=np.float64); acnw_l = np.zeros((7, n_aud), dtype=np.float64)
    aef_r = np.zeros((4, n_aud), dtype=np.float64); aet_r = np.zeros((4, n_aud), dtype=np.float64); aew_r = np.zeros((4, n_aud), dtype=np.float64)
    acpt_r = np.zeros((4, n_aud), dtype=np.float64); acpw_r = np.zeros((4, n_aud), dtype=np.float64); acnt_r = np.zeros((4, n_aud), dtype=np.float64); acnw_r = np.zeros((4, n_aud), dtype=np.float64)
    aef_a = np.zeros((6, n_aud), dtype=np.float64); aet_a = np.zeros((6, n_aud), dtype=np.float64); aew_a = np.zeros((6, n_aud), dtype=np.float64)
    acpt_a = np.zeros((6, n_aud), dtype=np.float64); acpw_a = np.zeros((6, n_aud), dtype=np.float64); acnt_a = np.zeros((6, n_aud), dtype=np.float64); acnw_a = np.zeros((6, n_aud), dtype=np.float64)

    c0_da = 11.7 * gamma_uM / da_lam
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    c_pam = np.full(4, c0_da, dtype=np.float64); c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64); d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64); gq_ppl1 = np.full(4, g2_0, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64); ves_ppl1 = np.ones(4, dtype=np.float64)

    q_rate = math.exp(-dt / gda_tau_rate_s)
    alpha_p = 1.0 - math.exp(-dt / gda_tau_p_s)
    r_dn_hz = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    any_dn_cd = 0

    q_syn = math.exp(-1.0 / tau_syn_ms)
    q_mbon = math.exp(-dt / tau_mbon_s)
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
    s_fbn8 = np.zeros(8, dtype=np.float64); s_fbn_prev = np.zeros(8, dtype=np.float64); s17 = np.zeros(17, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64); gsn = np.zeros(4, dtype=np.float64); gd1p = np.zeros(4, dtype=np.float64); gd1n = np.zeros(4, dtype=np.float64); d2_boost = np.zeros(4, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64); s_fbn8_avg = np.zeros(8, dtype=np.float64); s_mbl0_avg = 0.0

    vd_m20 = e_l; vs_m20 = e_l; ahp_m20 = 0.0; ref_m20 = 0; s_m20 = 0.0
    vd_lal = e_l; vs_lal = e_l; ahp_lal = 0.0; ref_lal = 0; s_lal = 0.0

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

        for s_i in range(sub):
            _, mn_v, mx_v = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            if mn_v < v_min_all: v_min_all = mn_v
            if mx_v > v_max_all: v_max_all = mx_v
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
                v_g, v_gp, r_g, sf_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g,
                v_a, v_ap, r_a, sf_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a,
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
            if mn_k < v_min_all: v_min_all = mn_k
            if mx_k > v_max_all: v_max_all = mx_k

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
                if mn_a < v_min_all: v_min_all = mn_a
                if mx_a > v_max_all: v_max_all = mx_a

        dpm_5ht_acc_l += dpm_5ht[0]
        dpm_5ht_acc_r += dpm_5ht[1]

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
                        mp += wpe * du; mn += wne * du; du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_l[m, ua] = q_tag * aef_l[m, ua] + (1.0 - q_tag) * xa
                        aet_l[m, ua] *= q_tap; aew_l[m, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_l[m, ua] + ws * awps_l[m, ua]
                        awne = (1.0 - ws) * awnf_l[m, ua] + ws * awns_l[m, ua]
                        amp += awpe * xa; amn += awne * xa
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
                        et_r[r, u] *= q_tap; ew_r[r, u] *= q_wait
                    if xk > 1e-8 or is_global_da:
                        wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                        wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                        du = dend_r[r, u] * xk
                        mp += wpe * du; mn += wne * du; du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_r[r, ua] = q_tag * aef_r[r, ua] + (1.0 - q_tag) * xa
                        aet_r[r, ua] *= q_tap; aew_r[r, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_r[r, ua] + ws * awps_r[r, ua]
                        awne = (1.0 - ws) * awnf_r[r, ua] + ws * awns_r[r, ua]
                        amp += awpe * xa; amn += awne * xa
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
                            et_a[a, u] *= q_tap; ew_a[a, u] *= q_wait
                        if xk > 1e-8 or is_global_da:
                            wpe = (1.0 - ws) * wpf_a[a, u] + ws * wps_a[a, u]
                            wne = (1.0 - ws) * wnf_a[a, u] + ws * wns_a[a, u]
                            du = dend_ab[a, u] * xk
                            mp += wpe * du; mn += wne * du; du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_a[a, ua] = q_tag * aef_a[a, ua] + (1.0 - q_tag) * xa
                        aet_a[a, ua] *= q_tap; aew_a[a, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_a[a, ua] + ws * awps_a[a, ua]
                        awne = (1.0 - ws) * awnf_a[a, ua] + ws * awns_a[a, ua]
                        amp += awpe * xa; amn += awne * xa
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

        for _ in range(sub):
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            if mn_vdn < v_min_all: v_min_all = mn_vdn
            if mx_vdn > v_max_all: v_max_all = mx_vdn

            for m in range(7): s17[m] = s_mbl[m]
            for r in range(4): s17[7 + r] = s_mbr[r]
            for a in range(6): s17[11 + a] = s_mbab[a]

            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, m]
                        if w_jm != 0.0:
                            g_x = g_m2m_ns if j < 7 else g_ab_m2m_ns
                            if w_jm > 0.0: ce += g_x * w_jm * sj
                            else: ci += g_x * (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], ge_mbl[m] + ce, gi_mbl[m] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbl[m] += 1.0; sp_mbl[m] += 1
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
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], ge_mbr[r] + ce, gi_mbr[r] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbr[r] += 1.0; sp_mbr[r] += 1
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
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], sp = coba_2c_step_1ms(
                    vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], ge_mbab[a] + ce, gi_mbab[a] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbab[a] += 1.0; sp_mbab[a] += 1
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
                    g_dn_exc_dir[k] = 0.0; g_dn_inh_lal[k] = 0.0

            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (s_vdn_each[base_idx] + s_vdn_each[base_idx + 1] + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3])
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

                _, _, _, _, _, _, mn_v2, mx_v2 = coba_vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
                if mn_v2 < v_min_all: v_min_all = mn_v2
                if mx_v2 > v_max_all: v_max_all = mx_v2
            step_ms += 1

        s_mbl0_avg = q_mbon * s_mbl0_avg + (1.0 - q_mbon) * s_mbl[0]
        for fi in range(8):
            s_fbn8_avg[fi] = q_mbon * s_fbn8_avg[fi] + (1.0 - q_mbon) * s_fbn8[fi]

        if is_global_da:
            any_dn_now = (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0
            if any_dn_now: any_dn_cd = gda_cd_frames
            elif any_dn_cd > 0: any_dn_cd -= 1

        for k in range(4):
            xj = vnc_st[k, CV_X_JOINT]
            new_down_k[k] = 0
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1; downs[k, n_down[k]] = t; n_down[k] += 1; new_down_k[k] = 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0; ups[k, n_up[k]] = t; n_up[k] += 1; last_up[k] = t

            if is_global_da:
                a_k = 1.0 if dn_fired_f[k] == 1 else 0.0
                if kc_vis_active > 0.0:
                    p_dn[k] += alpha_p * (a_k - p_dn[k])
                r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

        if rate > 0.0:
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                if dn_fired_f[kd] == 1:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0: et_l[m, u] = rcam_g[u]
                    for ua in range(n_aud): aet_l[m, ua] = aef_l[m, ua]
                elif not is_global_da:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0:
                            eff = rcam_g[u] - k_inh * et_l[m, u]
                            if eff > 0.0: ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                        if effa > 0.0: aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa
                if is_global_da:
                    rt = gda_k_vis_target * r_vis_dn_ema[kd]
                    hs = h_l[m] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
                    h_l[m] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            for r in range(4):
                if dn_fired_f[r] == 1:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0: et_r[r, u] = rcam_g[u_l + u]
                    for ua in range(n_aud): aet_r[r, ua] = aef_r[r, ua]
                elif not is_global_da:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0:
                            eff = rcam_g[u_l + u] - k_inh * et_r[r, u]
                            if eff > 0.0: ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                        if effa > 0.0: aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa
                if is_global_da:
                    rt = gda_k_vis_target * r_vis_dn_ema[r]
                    hs = h_r[r] + gda_eta_h_syn * (rt - r_dn_hz[r]) * dt
                    h_r[r] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            if kcabp_scale > 0.0:
                for a in range(6):
                    kd = AB_MBON_TO_DN[a]
                    if dn_fired_f[kd] == 1:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0: et_a[a, u] = rcam_a[u]
                        for ua in range(n_aud): aet_a[a, ua] = aef_a[a, ua]
                    elif not is_global_da:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0:
                                eff = rcam_a[u] - k_inh * et_a[a, u]
                                if eff > 0.0: ew_a[a, u] += c_wait * (1.0 - q_wait) * eff
                        for ua in range(n_aud):
                            effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                            if effa > 0.0: aew_a[a, ua] += c_wait * (1.0 - q_wait) * effa
                    if is_global_da:
                        rt = gda_k_vis_target * r_vis_dn_ema[kd]
                        hs = h_ab[a] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
                        h_ab[a] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            for k in range(4):
                emitted_k[k] = 0.0
                st = targets_starts[k]; en = targets_starts[k + 1]
                ev = new_down_k[k] == 1
                if st + j_ptr[k] < en:
                    target = targets_flat[st + j_ptr[k]]
                    if t - target > WINDOWS[4]: outc = 5
                    elif ev: outc = judge(t - target)
                    else: outc = -1
                    if outc >= 0:
                        emitted_k[k] = UTILITY[outc]; j_ptr[k] += 1

            kc_drv_ppl1 = 0.0; kc_drv_pam = 0.0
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
                if m11_sup < 0.55: m11_sup = 0.55
                fbn_pam_raw = 0.0; fbn_ppl1_raw = 0.0
                for fi in range(8):
                    sf = s_fbn8_avg[fi] - 0.12
                    fbn_pam_raw += (fbn8_to_dan_signed[fi, 3] + 0.5 * fbn8_to_dan_signed[fi, 6]) * sf
                    fbn_ppl1_raw += (0.4 * fbn8_to_dan_signed[fi, 0] + 0.4 * fbn8_to_dan_signed[fi, 1] + 0.2 * fbn8_to_dan_signed[fi, 5]) * sf
                fbn_mod_pam = fbn_dan_scale * g_fbn_to_dan * math.tanh(fbn_pam_raw * 0.40)
                fbn_mod_ppl1 = fbn_dan_scale * g_fbn_to_dan * math.tanh(fbn_ppl1_raw * 0.40)
            else:
                m11_sup = 1.0; fbn_mod_pam = 0.0; fbn_mod_ppl1 = 0.0

            if is_global_da:
                any_pos = 0.0; any_neg = 0.0; any_om = 0.0
                for k in range(4):
                    ps = emitted_k[k]; ev = new_down_k[k] == 1
                    if ps > 0.0: any_pos += ps
                    elif ps < 0.0: any_neg += (-ps) * miss_drive
                    elif ev: any_om += omission_drive
                c_pam[0] = c_pam[0] * q_da + gamma_uM * tonic_pam[f, 0] + kc_da_pam
                c_ppl1[0] = c_ppl1[0] * q_da + gamma_uM * tonic_ppl1[f, 0] * m11_sup + kc_da_ppl1
                ves_pam[0] = 1.0 - q_ves * (1.0 - ves_pam[0])
                ves_ppl1[0] = 1.0 - q_ves * (1.0 - ves_ppl1[0])
                if any_pos > 0.0:
                    net_p = any_pos - cost
                    if net_p > 0.0:
                        rel = da_burst_uM * net_p * (1.0 + fbn_mod_pam) * ves_pam[0]
                        if rel < 0.0: rel = 0.0
                        ves_pam[0] *= 1.0 - da_ves_u; c_pam[0] += rel
                neg_s = any_neg + any_om
                if neg_s > 0.0:
                    rel = da_burst_uM * neg_s * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[0]
                    if rel < 0.0: rel = 0.0
                    ves_ppl1[0] *= 1.0 - da_ves_u; c_ppl1[0] += rel
                for k in range(1, 4): c_pam[k] = c_pam[0]; c_ppl1[k] = c_ppl1[0]
            else:
                for k in range(4):
                    c_pam[k] = c_pam[k] * q_da + gamma_uM * tonic_pam[f, k] + kc_da_pam
                    c_ppl1[k] = c_ppl1[k] * q_da + gamma_uM * tonic_ppl1[f, k] * m11_sup + kc_da_ppl1
                    ves_pam[k] = 1.0 - q_ves * (1.0 - ves_pam[k])
                    ves_ppl1[k] = 1.0 - q_ves * (1.0 - ves_ppl1[k])
                for k in range(4):
                    ev = new_down_k[k] == 1; ps = emitted_k[k]
                    if ps != 0.0:
                        scp = ps if ps > 0.0 else ps * miss_drive
                        ns = scp - (cost if ev else 0.0)
                        if ns > 0.0:
                            rel = da_burst_uM * ns * (1.0 + fbn_mod_pam) * ves_pam[k]
                            if rel < 0.0: rel = 0.0
                            ves_pam[k] *= 1.0 - da_ves_u; c_pam[k] += rel
                        elif ns < 0.0:
                            rel = da_burst_uM * (-ns) * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                            if rel < 0.0: rel = 0.0
                            ves_ppl1[k] *= 1.0 - da_ves_u; c_ppl1[k] += rel
                    elif ev:
                        rel = da_burst_uM * omission_drive * m11_sup * (1.0 + fbn_mod_ppl1) * ves_ppl1[k]
                        if rel < 0.0: rel = 0.0
                        ves_ppl1[k] *= 1.0 - da_ves_u; c_ppl1[k] += rel

            for k in range(4):
                cp = c_pam[k]; cn = c_ppl1[k]
                gp1 = (cp ** n1) / (cp ** n1 + ec50_d1 ** n1) if cp > 0.0 else 0.0
                gn1 = (cn ** n1) / (cn ** n1 + ec50_d1 ** n1) if cn > 0.0 else 0.0
                gd1p[k] = gp1; gd1n[k] = gn1
                ph_p = gp1 - d1_des_frac * d1_des_pam[k]; ph_p = ph_p if ph_p > 0.0 else 0.0
                ph_n = gn1 - d1_des_frac * d1_des_ppl1[k]; ph_n = ph_n if ph_n > 0.0 else 0.0
                gsp[k] = ph_p; gsn[k] = ph_n
                d1_des_pam[k] = q_des * d1_des_pam[k] + (1.0 - q_des) * gp1
                d1_des_ppl1[k] = q_des * d1_des_ppl1[k] + (1.0 - q_des) * gn1
                gp2 = cp / (cp + ec50_d2) if cp > 0.0 else 0.0
                gn2 = cn / (cn + ec50_d2) if cn > 0.0 else 0.0
                q2p = q_gq_up if gp2 > gq_pam[k] else q_gq_dn
                q2n = q_gq_up if gn2 > gq_ppl1[k] else q_gq_dn
                gq_pam[k] = q2p * gq_pam[k] + (1.0 - q2p) * gp2
                gq_ppl1[k] = q2n * gq_ppl1[k] + (1.0 - q2n) * gn2
                exc2 = 0.5 * ((gq_pam[k] - gq_basal) + (gq_ppl1[k] - gq_basal))
                d2_boost[k] = 1.0 + dop1r2_homeo_gain * (exc2 if exc2 > 0.0 else 0.0)

            ht_l = dpm_5ht[0]; ht_r = dpm_5ht[1]; ht_m = 0.5 * (ht_l + ht_r)
            g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
            g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)
            g_5ht_m = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > 0.0 else 0.0)
            anc_g = ltm_anchor_rate * dt; anc_ab = ltm_anchor_rate_ab * dt
            inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = gsp[kd]; gn = gsn[kd]
                b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
                h_step = homeo_rate * d2_boost[kd] * dt
                qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
                pk = p_dn[kd]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0: continue
                    if is_global_da:
                        zk = et_l[m, u] - pk * rcam_g[u]
                        zt = zk if zk > 0.0 else 0.0
                        zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    else:
                        zt = et_l[m, u]; zw = ew_l[m, u]
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_l[m, u] - theta_pka; p2 = cpw_l[m, u] - theta_pka
                    p3 = cnt_l[m, u] - theta_pka; p4 = cnw_l[m, u] - theta_pka
                    if p1 > 0.0: dp += rate * p1 * (w_max - wpf_l[m, u]) / w_max; dn -= rate * p1 * wnf_l[m, u] / w_max
                    if p2 > 0.0: dp -= rate * p2 * wpf_l[m, u] / w_max; dn += rate * p2 * (w_max - wnf_l[m, u]) / w_max
                    if p3 > 0.0: dp -= rate * p3 * wpf_l[m, u] / w_max; dn += rate * p3 * (w_max - wnf_l[m, u]) / w_max
                    if p4 > 0.0: dp += rate * p4 * (w_max - wpf_l[m, u]) / w_max; dn -= rate * p4 * wnf_l[m, u] / w_max
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_g * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_g * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp; wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn; wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]
                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        if is_global_da:
                            zk = aet_l[m, ua] - pk * aef_l[m, ua]
                            zt = zk if zk > 0.0 else 0.0; zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = aet_l[m, ua]; zw = aew_l[m, ua]
                        acpt_l[m, ua] = q_camp * acpt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_l[m, ua] = q_camp * acpw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_l[m, ua] = q_camp * acnt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_l[m, ua] = q_camp * acnw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_l[m, ua] - theta_pka; p2 = acpw_l[m, ua] - theta_pka
                        p3 = acnt_l[m, ua] - theta_pka; p4 = acnw_l[m, ua] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - awpf_l[m, ua]) / w_max; dn -= rate * p1 * awnf_l[m, ua] / w_max
                        if p2 > 0.0: dp -= rate * p2 * awpf_l[m, ua] / w_max; dn += rate * p2 * (w_max - awnf_l[m, ua]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * awpf_l[m, ua] / w_max; dn += rate * p3 * (w_max - awnf_l[m, ua]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - awpf_l[m, ua]) / w_max; dn -= rate * p4 * awnf_l[m, ua] / w_max
                        dp += h_step * (w_mid - awpf_l[m, ua]) + anc_g * (awps_l[m, ua] - awpf_l[m, ua])
                        dn += h_step * (w_mid - awnf_l[m, ua]) + anc_g * (awns_l[m, ua] - awnf_l[m, ua])
                        wp = awpf_l[m, ua] + dp; awpf_l[m, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_l[m, ua] + dn; awnf_l[m, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        awps_l[m, ua] = qc * awps_l[m, ua] + (1.0 - qc) * awpf_l[m, ua]
                        awns_l[m, ua] = qc * awns_l[m, ua] + (1.0 - qc) * awnf_l[m, ua]

            for r in range(4):
                gp = gsp[r]; gn = gsn[r]
                b_p = k_basal_ac * gd1p[r]; b_n = k_basal_ac * gd1n[r]
                h_step = homeo_rate * d2_boost[r] * dt
                qc = math.exp(-dt * g_5ht_r / tau_cons_r[r])
                pk = p_dn[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0: continue
                    if is_global_da:
                        zk = et_r[r, u] - pk * rcam_g[u_l + u]
                        zt = zk if zk > 0.0 else 0.0; zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    else:
                        zt = et_r[r, u]; zw = ew_r[r, u]
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_r[r, u] - theta_pka; p2 = cpw_r[r, u] - theta_pka
                    p3 = cnt_r[r, u] - theta_pka; p4 = cnw_r[r, u] - theta_pka
                    if p1 > 0.0: dp += rate * p1 * (w_max - wpf_r[r, u]) / w_max; dn -= rate * p1 * wnf_r[r, u] / w_max
                    if p2 > 0.0: dp -= rate * p2 * wpf_r[r, u] / w_max; dn += rate * p2 * (w_max - wnf_r[r, u]) / w_max
                    if p3 > 0.0: dp -= rate * p3 * wpf_r[r, u] / w_max; dn += rate * p3 * (w_max - wnf_r[r, u]) / w_max
                    if p4 > 0.0: dp += rate * p4 * (w_max - wpf_r[r, u]) / w_max; dn -= rate * p4 * wnf_r[r, u] / w_max
                    dp += h_step * (w_mid - wpf_r[r, u]) + anc_g * (wps_r[r, u] - wpf_r[r, u])
                    dn += h_step * (w_mid - wnf_r[r, u]) + anc_g * (wns_r[r, u] - wnf_r[r, u])
                    wp = wpf_r[r, u] + dp; wpf_r[r, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_r[r, u] + dn; wnf_r[r, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_r[r, u] = qc * wps_r[r, u] + (1.0 - qc) * wpf_r[r, u]
                    wns_r[r, u] = qc * wns_r[r, u] + (1.0 - qc) * wnf_r[r, u]
                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        if is_global_da:
                            zk = aet_r[r, ua] - pk * aef_r[r, ua]
                            zt = zk if zk > 0.0 else 0.0; zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = aet_r[r, ua]; zw = aew_r[r, ua]
                        acpt_r[r, ua] = q_camp * acpt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_r[r, ua] = q_camp * acpw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_r[r, ua] = q_camp * acnt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_r[r, ua] = q_camp * acnw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_r[r, ua] - theta_pka; p2 = acpw_r[r, ua] - theta_pka
                        p3 = acnt_r[r, ua] - theta_pka; p4 = acnw_r[r, ua] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - awpf_r[r, ua]) / w_max; dn -= rate * p1 * awnf_r[r, ua] / w_max
                        if p2 > 0.0: dp -= rate * p2 * awpf_r[r, ua] / w_max; dn += rate * p2 * (w_max - awnf_r[r, ua]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * awpf_r[r, ua] / w_max; dn += rate * p3 * (w_max - awnf_r[r, ua]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - awpf_r[r, ua]) / w_max; dn -= rate * p4 * awnf_r[r, ua] / w_max
                        dp += h_step * (w_mid - awpf_r[r, ua]) + anc_g * (awps_r[r, ua] - awpf_r[r, ua])
                        dn += h_step * (w_mid - awnf_r[r, ua]) + anc_g * (awns_r[r, ua] - awnf_r[r, ua])
                        wp = awpf_r[r, ua] + dp; awpf_r[r, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_r[r, ua] + dn; awnf_r[r, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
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
                        if bin_ab[a, u] <= 0.0: continue
                        if is_global_da:
                            zk = et_a[a, u] - pk * rcam_a[u]
                            zt = zk if zk > 0.0 else 0.0; zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = et_a[a, u]; zw = ew_a[a, u]
                        cpt_a[a, u] = q_camp * cpt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        cpw_a[a, u] = q_camp * cpw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        cnt_a[a, u] = q_camp * cnt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        cnw_a[a, u] = q_camp * cnw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = cpt_a[a, u] - theta_pka; p2 = cpw_a[a, u] - theta_pka
                        p3 = cnt_a[a, u] - theta_pka; p4 = cnw_a[a, u] - theta_pka
                        if p1 > 0.0: dp += rate * p1 * (w_max - wpf_a[a, u]) / w_max; dn -= rate * p1 * wnf_a[a, u] / w_max
                        if p2 > 0.0: dp -= rate * p2 * wpf_a[a, u] / w_max; dn += rate * p2 * (w_max - wnf_a[a, u]) / w_max
                        if p3 > 0.0: dp -= rate * p3 * wpf_a[a, u] / w_max; dn += rate * p3 * (w_max - wnf_a[a, u]) / w_max
                        if p4 > 0.0: dp += rate * p4 * (w_max - wpf_a[a, u]) / w_max; dn -= rate * p4 * wnf_a[a, u] / w_max
                        dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                        dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                        wp = wpf_a[a, u] + dp; wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = wnf_a[a, u] + dn; wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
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


def run_ion_gap_level5_episode(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg=DEFAULT_ION_GAP_CFG,
    unified_conn=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
    real_tonic_da: bool = True,
):
    """Run one complete 4-key episode in the Level 5 Upgrade B (Innexin + Shaker + Cacophony) brain."""
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    is_global = regime == "global_da"

    bconn = load_bilateral_connectome()
    uconn = prepare_ion_gap_connectome(load_unified_connectome() if unified_conn is None else unified_conn)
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
        h_l = np.zeros(7, dtype=np.float64); h_r = np.zeros(4, dtype=np.float64); h_ab = np.zeros(6, dtype=np.float64)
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
            tp = sample_real_tonic_da(n, rng); tn = sample_real_tonic_da(n, rng)
            tonic_pam = np.column_stack([tp] * 4); tonic_ppl1 = np.column_stack([tn] * 4)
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
    from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    gap_scale = float(cfg["gap_scale"])
    shaker_scale = float(cfg["shaker_scale"])
    cac_scale = float(cfg["cac_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0

    res = _simulate_ion_gap_level5_fly(
        kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"],
        uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["gap_kcgd_indptr"], uconn["gap_kcgd_indices"], uconn["gap_kcgd_w"],
        uconn["gap_kcabp_indptr"], uconn["gap_kcabp_indices"], uconn["gap_kcabp_w"],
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
        aud_gains, t_flat, starts, is_global, eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * kc_kc_scale, float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale, float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale, float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale, dpm_scale,
        float(cfg["g_gap_kcgd_ns"]) * gap_scale, float(cfg["g_gap_kcabp_ns"]) * gap_scale, float(cfg["g_gap_apl_dpm_ns"]) * gap_scale,
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * shaker_scale, float(cfg["g_bar_a_dn_ns"]) * shaker_scale,
        float(cfg["shaker_v_half_m_mv"]), float(cfg["shaker_k_m_mv"]), float(cfg["shaker_tau_m_ms"]),
        float(cfg["shaker_v_half_h_mv"]), float(cfg["shaker_k_h_mv"]), float(cfg["shaker_tau_h_ms"]),
        cac_scale, float(cfg["cac_v_half_mv"]), float(cfg["cac_k_mv"]), float(cfg["cac_tau_m_ms"]),
        float(cfg["e_ca_mv"]), float(cfg["v_ap_peak_mv"]), float(cfg["cac_ca_per_mv_ms"]),
        int(cfg["kc_substeps_per_ms"]),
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


def verify_gate_zero_spontaneous(uconn: dict, cfg=DEFAULT_ION_GAP_CFG) -> dict:
    """Gate B5: Zero spontaneous firing/presses on 5 s blank & steady stripe across the full brain."""
    n_fr = 1000
    blank_l = np.zeros((n_fr, 147), dtype=np.float64)
    blank_r = np.zeros((n_fr, 148), dtype=np.float64)
    blank_d4 = np.zeros((n_fr, 4), dtype=np.float64)
    empty_t = [np.empty(0, dtype=np.int64) for _ in range(4)]
    cfg_silent = dict(cfg, audio_scale=0.0)

    r_blank = run_ion_gap_level5_episode(
        blank_l, blank_r, blank_d4, empty_t, seed=9201, rng_seed=9201,
        training=False, visual_off=True, cfg=cfg_silent, unified_conn=uconn,
    )
    stripe_l = np.full((n_fr, 147), 0.03, dtype=np.float64)
    stripe_r = np.full((n_fr, 148), 0.03, dtype=np.float64)
    stripe_d4 = np.full((n_fr, 4), 0.01, dtype=np.float64)
    r_stripe = run_ion_gap_level5_episode(
        stripe_l, stripe_r, stripe_d4, empty_t, seed=9202, rng_seed=9202,
        training=False, cfg=cfg_silent, unified_conn=uconn,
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


def verify_all_ion_gap_gates(uconn: dict, cfg=DEFAULT_ION_GAP_CFG) -> dict:
    conn = prepare_ion_gap_connectome(uconn)
    g1 = verify_gate_gap_junctions(conn, cfg)
    g2 = verify_gate_shaker_ia(cfg)
    g3 = verify_gate_cacophony_ca(cfg)
    g4 = verify_gate_423kc_ion_gap_stability(conn, cfg)
    g5 = verify_gate_zero_spontaneous(conn, cfg)
    gates = dict(
        gate1_gap_junctions=bool(g1["passed"]),
        gate2_shaker_ia=bool(g2["passed"]),
        gate3_cacophony_ca=bool(g3["passed"]),
        gate4_423kc_ion_gap_stability=bool(g4["passed"]),
        gate5_zero_spontaneous=bool(g5["passed"]),
    )
    return dict(
        all_gates_passed=bool(all(gates.values())),
        gates=gates,
        details=dict(
            gate1_gap_junctions=g1,
            gate2_shaker_ia=g2,
            gate3_cacophony_ca=g3,
            gate4_423kc_ion_gap_stability=g4,
            gate5_zero_spontaneous=g5,
        ),
    )


# ---------------------------------------------------------------------------
# 5. Closed-Loop Benchmark vs Baseline `level5_unified_bio.py` & Knockouts
# ---------------------------------------------------------------------------

def _eval_seed_ion_gap(seed: int, cfg: dict, uconn: dict, *, full_controls: bool = True) -> dict:
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, amode="sync"):
        return run_ion_gap_level5_episode(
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


def render_readme(summary: dict) -> str:
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    dev = summary["dev_3seed"]
    base_dev = summary["baseline_dev_3seed"]
    abl = summary["seed7201_knockouts"]
    intact7201 = summary["per_seed"]["7201"]
    oos = summary.get("oos_3seed")

    lines = [
        "# Level 5 Upgrade B: Electrical Gap Junctions + Shaker `I_A` + Cacophony `Ca_V2` (`level5-ion-gap-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_ion_gap_channels.py) · [Tests](../../tests/test_level5_ion_gap_channels.py)",
        "",
        "Extends the Unified Level 5 COBA Brain (`synapses/level5_unified_bio.py`, kept strictly read-only) with three published *Drosophila* biophysical mechanisms:",
        "",
        "## 1. Grounded *Drosophila* Electrophysiology & Anatomical Proxy",
        "",
        "1. **Electrical Gap Junctions (`Innexin`):**",
        "   - **`APL<->DPM` (`Inx6/Inx7`):** Wu et al. (2011, *Current Biology* 21:848–854) heterotypic `Inx7` (APL) / `Inx6` (DPM) gap junctions (`I_gap = g_gap * (V_j - V_i)`, `g_gap = 0.035 nS`, `g_L = 1.0 nS`, `C_APL = 20 pF`, `C_DPM = 25 pF`, steady-state `CC = 3.38%`).",
        f"   - **`KC<->KC` (`Inx5/Inx6`):** Liu et al. (2016, *eLife* 5:e13238) axo-axonic KC gap junctions (`g_gap = 0.025 nS` for `KCg-d`, `0.015 nS` for `KCab-p`). **Anatomical proxy note:** EM (FlyWire FAFB v783) cannot resolve gap junctions directly; symmetrized FlyWire `KCg-d<->KCg-d` (`{gd['gate1_gap_junctions']['kcgd_undirected_edges']}` undirected pairs) and `KCab-p<->KCab-p` (`{gd['gate1_gap_junctions']['kcabp_undirected_edges']:,}` undirected pairs) contact adjacency in `unified_level5_connectome.npz` is used as the anatomical apposition proxy.",
        "2. **`Shaker` (`I_A`) Transient K+ Channel:**",
        "   - Solc & Aldrich (1988, *J. Neurosci.* 8:2556–2570); Baker & Salkoff (1990, *Neuron* 4:129–140); Gasque et al. (2005, *J. Neurosci.* 25:2348–2358); Gu & O'Dowd (2006, *J. Neurosci.* 26:265–272); Turner et al. (2008, *J. Neurophysiol.* 99:734–746).",
        "   - `I_A = g_bar_A * m_A^3 * h_A * (V - E_K)` with `E_K = -80 mV`, `V_half,m = -40 mV`, `k_m = 8 mV` (macroscopic `m^3` midpoint `-29.2 mV`), `tau_m = 1.5 ms`, `V_half,h = -65 mV`, `k_h = 6 mV`, `tau_h = 20 ms`, `g_bar_A = 7.0 nS` in KCs (`6.0 nS` in DNs), integrated via Rush-Larsen + exponential-Euler at `dt = 1.00 ms` (verified convergent against `dt = 0.25 ms` and `0.50 ms`).",
        "3. **`cacophony` (`Dmca1A`, `Ca_V2`) Voltage-Gated Ca2+ Channel:**",
        "   - Kawasaki et al. (2002, *J. Neurosci.* 22:5856–5863); Ryglewski et al. (2012, *J. Physiol.* 590:809–822).",
        "   - HVA bouton channel `I_Ca = g_bar_Ca * m_Ca^2 * (E_Ca - V_bouton)` with `V_half = -18 mV`, `k = 6 mV`, `tau_m = 1.0 ms`, `E_Ca = +80 mV`, driven by `V_bouton` (`1.0 ms` axonal AP excursion to `+15 mV` -> `2.0 ms` reset at `-60 mV`), feeding intracellular `Ca2+` (`tau_Ca = 50 ms`) into `Ca2+/CaM -> Rutabaga AC1`.",
        "",
        f"## 2. Five Open-Loop Biophysical Verification Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `gap_junctions` | **{'PASS' if g['gate1_gap_junctions'] else 'FAIL'}** | `APL->DPM={gd['gate1_gap_junctions']['cc_apl_to_dpm']*100:.2f}%`, `DPM->APL={gd['gate1_gap_junctions']['cc_dpm_to_apl']*100:.2f}%`, `KCg-d={gd['gate1_gap_junctions']['cc_kcgd_mean']*100:.2f}%`, `KCab-p={gd['gate1_gap_junctions']['cc_kcabp_mean']*100:.2f}%` (KO `0.00%`) |",
        f"| 2. `shaker_ia` | **{'PASS' if g['gate2_shaker_ia'] else 'FAIL'}** | `h_hyp={gd['gate2_shaker_ia']['h_after_hyperpol']:.3f}` vs `h_rest={gd['gate2_shaker_ia']['h_at_rest']:.3f}`; 1st spike `WT_hyp={gd['gate2_shaker_ia']['first_spike_wt_after_hyp_ms']:.2f} ms` vs `KO={gd['gate2_shaker_ia']['first_spike_ko_after_hyp_ms']:.2f} ms`; burst `WT={gd['gate2_shaker_ia']['burst_spikes_wt']}` vs `KO={gd['gate2_shaker_ia']['burst_spikes_shaker_ko']}` |",
        f"| 3. `cacophony_ca` | **{'PASS' if g['gate3_cacophony_ca'] else 'FAIL'}** | `Ca(-55)={gd['gate3_cacophony_ca']['bouton_ca_by_voltage_mv']['-55']:.4f}` -> `Ca(0)={gd['gate3_cacophony_ca']['bouton_ca_by_voltage_mv']['0']:.3f}`; fwd AP `dw={gd['gate3_cacophony_ca']['forward_ap_dw']:+.4f}` vs `cac` KO `{gd['gate3_cacophony_ca']['cac_ko_dw']:+.4f}` (`{gd['gate3_cacophony_ca']['cac_ko_pairing_ltd_elimination_frac']*100:.1f}%` pairing LTD cut); `{gd['gate3_cacophony_ca']['fwd_to_bwd50_pka_ratio']:.2f}x` PKA order |",
        f"| 4. `423kc_ion_gap_stability` | **{'PASS' if g['gate4_423kc_ion_gap_stability'] else 'FAIL'}** | `KCg-d={gd['gate4_423kc_ion_gap_stability']['kcgd_hz']:.2f} Hz`, `KCab-p={gd['gate4_423kc_ion_gap_stability']['kcabp_raw306_hz']:.2f} Hz`, `0` post-stim spikes, decode `423-KC={gd['gate4_423kc_ion_gap_stability']['decode_423_combined']*100:.2f}%`, `V in {gd['gate4_423kc_ion_gap_stability']['v_bounds_mv']}` |",
        f"| 5. `zero_spontaneous` | **{'PASS' if g['gate5_zero_spontaneous'] else 'FAIL'}** | 5 s blank: `{gd['gate5_zero_spontaneous']['blank_5s_downs']}` presses; steady stripe (`t>=0.5 s`): `{gd['gate5_zero_spontaneous']['stripe_steady_ge05s_downs']}` presses; `V in {gd['gate5_zero_spontaneous']['v_bounds_mv']}` |",
        "",
        "## 3. Closed-Loop Benchmark vs Baseline `level5_unified_bio.py` (Single-Pass `singles_train + practice`)",
        "",
        "| Task | Arm | Baseline Dev (`7201–7203`) Acc / Exact | **Upgrade B Dev (`7201–7203`) Acc / Exact** | Dev Utility (Base -> UpgB) |" + (" **Upgrade B OOS (`7301–7303`) Acc / Exact** |" if oos else ""),
        "|---|---|---:|---:|---:|" + ("---:|" if oos else ""),
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            bd = base_dev[phase][arm]
            ud = dev[phase][arm]
            is_ch = phase in ("chords", "chords_post")
            be = bd["chord_exact_keys"] if is_ch and bd["chord_exact_keys"] is not None else bd["exact_keys"]
            ue = ud["chord_exact_keys"] if is_ch and ud["chord_exact_keys"] is not None else ud["exact_keys"]
            row_str = (
                f"| `{phase}` | `{arm}` | {bd['lazer_acc']*100:.2f}% / {be*100:.2f}% | "
                f"**{ud['lazer_acc']*100:.2f}% / {ue*100:.2f}%** | {bd['utility']:+.3f} -> {ud['utility']:+.3f} |"
            )
            if oos:
                uo = oos[phase][arm]
                uoe = uo["chord_exact_keys"] if is_ch and uo["chord_exact_keys"] is not None else uo["exact_keys"]
                row_str += f" **{uo['lazer_acc']*100:.2f}% / {uoe*100:.2f}%** |"
            lines.append(row_str)

    lines.extend([
        "",
        "## 4. Seed `7201` Upgrade B Knockouts (`compartment_da`)",
        "",
        "| Condition | Singles Acc / Exact | Chords Post Acc / Exact | Song (`av_sync`) Acc / Exact | Song Utility |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, row in (
        ("`intact`", intact7201),
        ("`no_gap_junctions`", abl["no_gap_junctions"]),
        ("`no_shaker_ia`", abl["no_shaker_ia"]),
        ("`no_cacophony_ca`", abl["no_cacophony_ca"]),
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
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_ion_gap_channels --gates-only",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_ion_gap_channels.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, include_oos: bool = False, gates_only: bool = False) -> dict:
    t0 = time.perf_counter()
    uconn = prepare_ion_gap_connectome(load_unified_connectome())
    gate_res = verify_all_ion_gap_gates(uconn, DEFAULT_ION_GAP_CFG)
    print(f"5 Upgrade-B Open-loop gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)
    if gates_only:
        return gate_res

    out.mkdir(parents=True, exist_ok=True)
    seeds = list(ALL_SEEDS) if include_oos else list(LANE_SEEDS)
    per_seed = {}
    for seed in seeds:
        ts = time.perf_counter()
        per_seed[str(seed)] = _eval_seed_ion_gap(int(seed), DEFAULT_ION_GAP_CFG, uconn, full_controls=True)
        r = per_seed[str(seed)]
        print(
            f"Seed {seed} ({time.perf_counter()-ts:.1f}s): "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% "
            f"(rot={r['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}%/{r['chords_post']['trained']['chord_exact_keys']*100:4.1f}% | "
            f"song={r['song']['av_sync']['lazer_acc']*100:4.1f}%/{r['song']['av_sync']['exact_keys']*100:4.1f}%",
            flush=True,
        )

    knockouts = {}
    for ko_name, patch in (
        ("no_gap_junctions", dict(gap_scale=0.0)),
        ("no_shaker_ia", dict(shaker_scale=0.0)),
        ("no_cacophony_ca", dict(cac_scale=0.0)),
    ):
        ts = time.perf_counter()
        cfg_k = dict(DEFAULT_ION_GAP_CFG, **patch)
        knockouts[ko_name] = _eval_seed_ion_gap(7201, cfg_k, uconn, full_controls=False)
        rk = knockouts[ko_name]
        print(
            f"Seed 7201 KO [{ko_name:17s}] ({time.perf_counter()-ts:.1f}s): "
            f"singles={rk['singles']['trained']['lazer_acc']*100:5.1f}%/{rk['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chPost={rk['chords_post']['trained']['lazer_acc']*100:4.1f}%/{rk['chords_post']['trained']['chord_exact_keys']*100:4.1f}% | "
            f"song={rk['song']['av_sync']['lazer_acc']*100:4.1f}%/{rk['song']['av_sync']['exact_keys']*100:4.1f}%",
            flush=True,
        )

    baseline_summary = json.loads((BASELINE_OUT / "summary.json").read_text(encoding="utf8"))
    summary = dict(
        study="level5-ion-gap-001",
        dev_seeds=list(LANE_SEEDS),
        oos_seeds=[int(s) for s in seeds if s not in LANE_SEEDS],
        all_seeds=seeds,
        all_gates_passed=gate_res["all_gates_passed"],
        gates=gate_res["gates"],
        open_loop_gates=gate_res["details"],
        baseline_dev_3seed=baseline_summary["regime_a_compartment_da"]["dev_3seed"],
        dev_3seed=_aggregate_phase_arms(per_seed, LANE_SEEDS, COMPARTMENT_PHASE_ARMS),
        per_seed=per_seed,
        seed7201_knockouts=knockouts,
    )
    if include_oos:
        oos_list = [int(s) for s in seeds if s not in LANE_SEEDS]
        summary["oos_3seed"] = _aggregate_phase_arms(per_seed, oos_list, COMPARTMENT_PHASE_ARMS)
        summary["all_6seed"] = _aggregate_phase_arms(per_seed, seeds, COMPARTMENT_PHASE_ARMS)
        summary["baseline_oos_3seed"] = baseline_summary["regime_a_compartment_da"]["oos_3seed"]

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-ion-gap-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=list(LANE_SEEDS),
        oos_seeds=[int(s) for s in seeds if s not in LANE_SEEDS],
        all_seeds=seeds,
        connectome_npz=str(CONNECTOME_NPZ),
        connectome_sha256=sha(CONNECTOME_NPZ),
        ion_gap_params=ION_GAP_PARAMS,
        default_ion_gap_cfg=DEFAULT_ION_GAP_CFG,
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    gates_flag = "--gates-only" in sys.argv[1:]
    oos_flag = "--all-6seed" in sys.argv[1:]
    res = run_study(include_oos=oos_flag, gates_only=gates_flag)
    print(f"Completed level5-ion-gap-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)
