"""Pure-Bio Level 5 Closed-Loop Brain (`pure-bio-level5-001`).

Simultaneously resolves four major biophysical audit items (`P0-2`, `P0-3`, `P1-4`, `P1-5`)
in a single unified 100% conductance-based (COBA) RTX 3080 CUDA SRAM + Numba engine
grounded in FlyWire FAFB v783 + published *Drosophila melanogaster* physiology:

  1. **`P0-2` — Inhibitory `mAChR-B` `KC <-> KC` Lateral Coupling (Manoim et al. 2022, *Curr. Biol.* 32:4438-4450):**
     - Replaces fast excitatory chemical `nAChR` `KC <-> KC` coupling with slow inhibitory
       `G_i/o`-coupled muscarinic `mAChR-B` (`tau_machrb = 150.0 ms`, `K+` outward conductance
       at `E_K = -80 mV`, PLUS lateral axonal `G_i/o` suppression of `cacophony` `Cav2` `Ca2+`
       influx). Fast depolarizing lateral `KC <-> KC` synchronization is strictly electrical
       via `Inx5/Inx6` gap junctions (Liu et al. 2016).

  2. **`P0-3a` — Strict Dale's Law at `KC -> MBON` (`gi_from_kc == 0.0` exact):**
     - Every cholinergic `KC -> MBON` (and `Aud -> MBON`) synapse carries a **single
       non-negative excitatory synaptic weight** `w_kc_mbon >= 0` (`w_fast, w_slow in [0, w_max]`)
       driving **ONLY excitatory `nAChR` conductance `ge_m17` (`E_exc = 0 mV`)** — ZERO
       inhibitory `gi_m17` from KCs, ZERO `wn` negative weights, ZERO hidden channel bias
       (`h17 == 0.0`).
     - Valence opposition (`approach` vs `avoid` / press vs suppress) emerges **100% from the
       real FlyWire FAFB v783 `17` MBON downstream neurotransmitters & polarities**
       (`LEFT_MBON_POL`, `RIGHT_MBON_POL`, `AB_MBON_POL`: excitatory `ACh` vs inhibitory
       `GABA`/`Glu` MBONs onto `DNs`, `MBON20`, and `LAL018`).

  3. **`P0-3b` & `P0-3c` — True Handler et al. (2019, *Cell* 178:60-75) `Dop1R1` LTD + `Dop1R2` LTP + `occ_gs` AC1 Occlusion:**
     - `Dop1R1` (`G_as` -> `Rutabaga` AC1 -> `cAMP` / *dunce* PDE4 -> `PKA`) drives **STRICTLY
       synaptic depression (`dw_ltd <= 0.0`)** on forward pairing (`KC Ca2+/CaM` preceding `DA`,
       gated by non-occluded AC1 `1 - occ_gs`).
     - `Dop1R2` (`G_aq` -> PLC / IP3 / ER-Ca2+, `EC50 = 0.0567 uM`, `tau_up = 0.25 s`,
       `tau_dn = 3.50 s`) drives **STRICTLY synaptic potentiation / recovery (`dw_ltp >= 0.0`)**.
     - `occ_gs` (`tau_ac_occ = 400 ms`) actively occludes `Rutabaga` AC1 in both open-loop and
       closed-loop when `DA` arrives before `KC Ca2+/CaM`, enforcing pairing-order specificity.

  4. **`P1-4` & `P1-5` — Somatic `Shal` (`Kv4`) `I_A` + Split `slowpoke` BK fAHP (`tau_bk = 3.0 ms`) & `dSK` mAHP (`tau_dsk = 25.0 ms`) on DNs:**
     - Accurate somatic `Shal` (`Kv4`) `I_A` (`V_half_h = -65 mV`, `tau_h = 20 ms`; Gasque et al.
       2005 *J. Neurosci.* 25:2348) alongside `cacophony` (`Cav2`) bouton `Ca2+`, `dDAT`
       (Shin et al. 2020 *Anal. Chem.*), `NOS -> NO -> sGC -> cGMP` (Aso et al. 2019), and
       explicitly split fast `slowpoke` BK (`KCa1.1`, `tau_bk = 3.0 ms`) + medium `dSK`
       (`KCa2`, `tau_dsk = 25.0 ms`) `K_Ca` AHP conductances on all 4 descending neurons.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence

from numba import njit, prange
import numpy as np
import torch

from behavior.core import UTILITY, WINDOWS
from behavior.lanes import events
from behavior.screens import sha, write
from vision.bilateral_cohort_streams import VPN_OUT as VPN_STREAM_ROOT
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
)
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
    E_K_MV,
    E_L_MV,
    KC_E_L,
    KC_G_APL_MAX,
    SPIKING_VPN_PARAMS,
    V_RESET_MV,
    V_TH_MV,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
)
from .complete_cns_pinnacle import TRAIN_SLUGS
from .deep_mb_biochem import MOLECULAR_PARAMS, bilateral_deep_kc_dpm_step_1ms, load_deep_mb_connectome
from .level5_ion_gap_channels import (
    DEFAULT_ION_GAP_CFG,
    ION_GAP_PARAMS,
    prepare_ion_gap_connectome,
    shaker_rush_larsen_step,
    unified_423kc_ion_gap_step_1ms,
    verify_gate_423kc_ion_gap_stability,
    verify_gate_cacophony_ca,
    verify_gate_gap_junctions,
    verify_gate_shaker_ia,
)
from .level5_spiking_dan_no import verify_dan_no_gates
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    CONNECTOME_NPZ,
    _cv5_decode_4lane,
    init_coba_vnc_state,
)
from .level5_v2_cuda_sram import _V2_SRAM_CUDA_BODY
from .level5_v2_fast_engine import (
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    _AB_MBON_POL_F32,
    _AB_MBON_TO_DN_I32,
    _COFF_F32,
    _COFF_F32_NAMES,
    _COFF_I32,
    _COFF_I32_NAMES,
    _DACC_OFF,
    _FCFG_OFF,
    _FCFG_STRIDE,
    _FSTATE_OFF,
    _FSTATE_STRIDE,
    _ICFG_OFF,
    _ICFG_STRIDE,
    _ISTATE_OFF,
    _ISTATE_STRIDE,
    _LEFT_MBON_POL_F32,
    _LEFT_MBON_TO_DN_I32,
    _MAX_AUD_GPU,
    _MAX_COL_GPU,
    _MAX_DAN_POOL_GPU,
    _MAX_FB_GPU,
    _MAX_IN_GPU,
    _NECK_LEN_GPU,
    _NMJ_LEN_GPU,
    _N_EA_GPU,
    _N_EL_GPU,
    _N_ER_GPU,
    _RIGHT_MBON_POL_F32,
    _SPCNT_OFF,
    _SPCNT_STRIDE,
    _build_cuda_defines,
    _match_targets_ln_ends,
    _pack_episode_fcfg_icfg,
    prepare_fast_connectomes,
)
from .level5_v2_fast_trainer import OsuGpuStreamBank
from .level5_v2_unified import DEFAULT_V2_UNIFIED_CFG, load_v2_connectomes
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .osu_5k_challenger import (
    _score_episode_challenger,
    _strip_private_eval_arrays,
    _summarize_multispeed_challenger,
    get_optic_v7_eff_fast,
    load_optic_v7_pool_caches,
)
from .osu_accuracy_limit import PREC_U6_A, PREC_U6_B, PREC_W5_OD9, PREC_W5_TIGHT
from .osu_mania_fly_arena import parse_osu_4k, synthesize_chart_audio_1ms
from .osu_miss_limit import LIMIT_STAGE1_U6, LIMIT_STAGE1_W5, LIMIT_STAGE2_U6, LIMIT_STAGE2_W5, _ensure_shared_bank
from .osu_miss_reduction import _summarize_pool_evals
from .osu_optic_lobe_v7 import OPTIC_V7_DIR, compute_optic_v7_streams, load_cached_optic_v7_stream
from .osu_pinnacle import (
    OPTIC_V8_PINNACLE_CFG,
    PINNACLE_V8_CFG,
    build_pinnacle_v8_cfg,
)
from .osu_sub10_miss_goal import _attach_mean_hold_ms
from .osu_user_pool_multispeed import ANCHOR_SPEEDS, _fmt_pct, load_cached_speed_stream, speed_tag
from .osu_user_pool_trainer import POOL_DIR, UNSEEN_MAP_PATH, USER_POOL_MAPS
from .vnc_motor import verify_switch_events


# ---------------------------------------------------------------------------
# 0. Constants, Pure-Bio Extended State/Config Layout & Default Config
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/pure-bio-level5-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "pure_bio_l5_weights.npz"
PRIOR_PINNACLE_SUMMARY = Path("results/osu-pinnacle-001/summary.json")
PRIOR_GLOBAL_DA_SUMMARY = Path("results/global-da-pinnacle-001/summary.json")
UNSEEN_EVAL_SPEEDS: tuple[float, ...] = (20.0, 28.0, 30.0)
HELD_OUT_POOL_SLUGS: tuple[str, ...] = tuple(s for s, _, _ in USER_POOL_MAPS if s not in TRAIN_SLUGS)

# Pure-Bio extra float config slots (appended cleanly after _FCFG_STRIDE)
_PB_FCFG_EXTRA: dict[str, int] = {
    "q_machrb_1ms": _FCFG_STRIDE + 0,
    "k_machrb_ca": _FCFG_STRIDE + 1,
    "q_bk_dn_1ms": _FCFG_STRIDE + 2,
    "dg_bk_dn_ns": _FCFG_STRIDE + 3,
    "rate_ltp": _FCFG_STRIDE + 4,
    "q_occ_5ms": _FCFG_STRIDE + 5,
    "a_occ_on_5ms": _FCFG_STRIDE + 6,
    "gq_ref_d2": _FCFG_STRIDE + 7,
}
PURE_FCFG_STRIDE: int = _FCFG_STRIDE + len(_PB_FCFG_EXTRA)

# Pure-Bio extra float state slots (appended cleanly after _FSTATE_STRIDE)
_PB_FS_MACHRB_KC: int = _FSTATE_STRIDE
_PB_FS_BK_DN: int = _PB_FS_MACHRB_KC + 423
_PB_FS_OCC_L: int = _PB_FS_BK_DN + 4
_PB_FS_OCC_R: int = _PB_FS_OCC_L + _N_EL_GPU
_PB_FS_OCC_A: int = _PB_FS_OCC_R + _N_ER_GPU
_PB_FS_OCC_AUD: int = _PB_FS_OCC_A + _N_EA_GPU
_PB_FS_DIAG: int = _PB_FS_OCC_AUD + 17 * _MAX_AUD_GPU  # [max_gi_from_kc, max_dw_ltd, min_dw_ltp, max_occ_gs]
PURE_FSTATE_STRIDE: int = _PB_FS_DIAG + 4

# Default Pure-Bio Level 5 configuration (all P0-2, P0-3, P1-4, P1-5 fixes active)
PURE_BIO_L5_PATCH: dict[str, Any] = {
    # P0-2: Inhibitory mAChR-B KC<->KC (Manoim et al. 2022)
    "tau_machrb_ms": 150.0,
    "k_machrb_ca": 0.80,
    "g_kc_kc_ns": 0.08,
    "g_kcabp_rec_ns": 0.04,
    # P0-3a: Strict Dale's Law at KC->MBON (single non-negative w >= 0, ZERO gi from KCs!)
    "g_kc_mbon_inh_ns": 0.0,
    "g_kcabp_ab_inh_ns": 0.0,
    "g_aud_mbon_inh_ns": 0.0,
    "g_kc_mbon_exc_ns": 1.25,     # Physiological unshunted COBA-2C MBON excitatory gain (no fake gi_kc shunt!)
    "g_kcabp_ab_exc_ns": 0.90,
    "g_aud_mbon_exc_ns": 0.22,
    "g_mbon_base_ns": 0.12,
    "g_ab_base_ns": 0.10,
    "w_init_frac": 0.45,
    "gda_damped_eta_h_syn": 0.0,  # Zero hidden channel bias (h17 == 0.0 exact)
    # P0-3b & P0-3c: True Handler et al. (2019) Dop1R1 LTD + Dop1R2 LTP + occ_gs AC1 occlusion
    "rate": 120.0,                # Dop1R1 (G_as -> Rutabaga AC1 -> PKA) strictly LTD scale
    "rate_ltp": 0.25,             # Dop1R2 (G_aq -> PLC/ER-Ca2+) strictly LTP / recovery scale
    "gda_rate": 180.0,            # global_da Dop1R1 LTD scale
    "gda_rate_ltp": 1.20,         # global_da Dop1R2 LTP scale
    "tau_ac_occ_ms": 400.0,       # Order-dependent DA-before-CaM AC1 occlusion lifetime (ms)
    "theta_d2": 0.03,             # Dop1R2 dead-zone above resting tonic DA occupancy
    "gda_tau_cap_tap_ms": 30.0,
    "gda_miss_drive": 0.0,
    "gda_omission_drive": 0.60,
    "gda_cd_frames": 6,
    # P1-5: Split slowpoke BK fAHP (tau_bk = 3.0 ms) + dSK mAHP (tau_dsk = 25.0 ms) on DNs
    "tau_bk_dn_ms": 3.0,
    "dg_bk_dn_ns": 0.70,
    "tau_ahp_dn_ms": 25.0,        # dSK mAHP (tau_dsk = 25.0 ms)
    "dg_ahp_dn_ns": 0.25,
    # Downstream FlyWire MBON -> Relay/DN operating point calibrated for Strict Dale's Law
    "g_dn0_base_ns": 0.56,
    "g_m20_base_ns": 0.44,
    "g_mbon05L_to_m20_ns": 2.1,
    "g_mbon05R_to_m20_ns": 1.05,
    "g_mbon09L_to_m20_ns": 6.0,
    "g_m20_to_dn0_ns": 3.0,
    "g_lal_base_ns": 0.88,
    "g_mbon32L_to_lal_ns": 1.00,
    "g_mbon32R_to_lal_ns": 0.50,
    "g_mbon27L_to_lal_ns": 0.35,
    "g_lal_to_dn3_ns": 1.42,
    "g_mbon32L_to_dn3_ns": 0.55,
    "g_mbon35L_to_dn1_ns": 0.80,
    "g_mbon09R_to_dn1_ns": 0.40,
    "g_mbon27L_to_dn2_ns": 0.92,
    "g_mbon27R_to_dn2_ns": 0.46,
    "g_mbon32L_to_dn2_ns": 0.45,
}


def build_pure_bio_cfg(patch: dict | None = None, **overrides: Any) -> dict[str, Any]:
    """Build a Pure-Bio Level 5 config on top of `PINNACLE_V8_CFG`."""
    cfg = build_pinnacle_v8_cfg(PURE_BIO_L5_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    # Enforce hard Pure-Bio invariants
    cfg["g_kc_mbon_inh_ns"] = 0.0
    cfg["g_kcabp_ab_inh_ns"] = 0.0
    cfg["g_aud_mbon_inh_ns"] = 0.0
    cfg["gda_damped_eta_h_syn"] = 0.0
    cfg["tau_bk_dn_ms"] = 3.0
    cfg["tau_ahp_dn_ms"] = 25.0
    cfg["tau_machrb_ms"] = 150.0
    return cfg


PURE_BIO_L5_CFG: dict[str, Any] = build_pure_bio_cfg()


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. Pure-Bio Single Non-Negative Weights (Strict Dale's Law) & Rest Consolidation
# ---------------------------------------------------------------------------

def init_pure_bio_weights(
    init_state: dict[str, np.ndarray] | None,
    bconn: dict[str, Any],
    uconn: dict[str, Any],
    w_max: float = 1.25,
    n_aud: int = 24,
    w_init_frac: float = 0.5,
) -> dict[str, np.ndarray]:
    """Initialize strictly non-negative single cholinergic weights (`wf, ws >= 0`, NO `wn`)."""
    bin_l = np.asarray(bconn["bin_l"], dtype=np.float64)
    bin_r = np.asarray(bconn["bin_r"], dtype=np.float64)
    bin_ab = np.asarray(uconn["bin_ab"], dtype=np.float64)
    if init_state is None:
        w0 = float(w_init_frac) * float(w_max)
        wf_l = np.full((7, 147), w0, dtype=np.float64) * bin_l
        wf_r = np.full((4, 148), w0, dtype=np.float64) * bin_r
        wf_a = np.full((6, 128), w0, dtype=np.float64) * bin_ab
        awf_l = np.full((7, n_aud), w0, dtype=np.float64)
        awf_r = np.full((4, n_aud), w0, dtype=np.float64)
        awf_a = np.full((6, n_aud), w0, dtype=np.float64)
        return dict(
            wf_l=wf_l, ws_l=wf_l.copy(),
            wf_r=wf_r, ws_r=wf_r.copy(),
            wf_a=wf_a, ws_a=wf_a.copy(),
            awf_l=awf_l, aws_l=awf_l.copy(),
            awf_r=awf_r, aws_r=awf_r.copy(),
            awf_a=awf_a, aws_a=awf_a.copy(),
        )
    out = {k: np.asarray(init_state[k], dtype=np.float64).copy() for k in (
        "wf_l", "ws_l", "wf_r", "ws_r", "wf_a", "ws_a",
        "awf_l", "aws_l", "awf_r", "aws_r", "awf_a", "aws_a",
    )}
    out["wf_l"] *= bin_l; out["ws_l"] *= bin_l
    out["wf_r"] *= bin_r; out["ws_r"] *= bin_r
    out["wf_a"] *= bin_ab; out["ws_a"] *= bin_ab
    for k, v in out.items():
        if float(np.min(v)) < 0.0:
            raise ValueError(f"Pure-Bio Dale's Law violation: negative weight in {k}")
    return out


def save_pure_bio_weights_npz(
    path: Path,
    weights: dict[str, np.ndarray],
    *,
    regime: str,
    cfg: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save strictly non-negative single cholinergic weights (`< 2 MB`, typically `< 20 KB`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for k in (
        "wf_l", "ws_l", "wf_r", "ws_r", "wf_a", "ws_a",
        "awf_l", "aws_l", "awf_r", "aws_r", "awf_a", "aws_a",
    ):
        arr = np.asarray(weights[k], dtype=np.float32)
        assert float(np.min(arr)) >= 0.0, f"Negative weight in {k}"
        payload[k] = arr
    info = dict(
        format="pure-bio-level5-v2",
        regime=str(regime),
        dales_law_strict=True,
        handler2019_strict=True,
        machrb_inhibitory_kc_kc=True,
        split_bk_dsk_ahp=True,
        cfg=cfg,
        meta=meta or {},
    )
    payload["metadata_json"] = np.asarray(json.dumps(info, sort_keys=True))
    np.savez_compressed(path, **payload)
    return path


def load_pure_bio_weights_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load Pure-Bio single non-negative cholinergic weights and metadata."""
    z = np.load(path, allow_pickle=False)
    weights = {
        k: np.asarray(z[k], dtype=np.float64)
        for k in (
            "wf_l", "ws_l", "wf_r", "ws_r", "wf_a", "ws_a",
            "awf_l", "aws_l", "awf_r", "aws_r", "awf_a", "aws_a",
        )
    }
    for k, v in weights.items():
        assert float(np.min(v)) >= 0.0, f"Dale's Law violation on load in {k}"
    meta = json.loads(str(z["metadata_json"]))
    return weights, meta


@njit(parallel=True, cache=True)
def _evolve_pure_bio_rest(
    wf: np.ndarray,
    ws: np.ndarray,
    qc_mat: np.ndarray,
    hom_vec: np.ndarray,
    anc_vec: np.ndarray,
    w_mid: float,
    w_max: float,
    dt: float,
    n_steps: int,
    mask: np.ndarray,
    has_mask: bool,
) -> None:
    B, M, U = wf.shape
    for bm in prange(B * M):
        b = bm // M
        m = bm % M
        qc = qc_mat[b, m]
        one_m_qc = 1.0 - qc
        hom = hom_vec[b]
        anc = anc_vec[b]
        for u in range(U):
            wfi = wf[b, m, u]
            wsi = ws[b, m, u]
            for _ in range(n_steps):
                wfi = wfi + dt * (hom * (w_mid - wfi) + anc * (wsi - wfi))
                if wfi < 0.0:
                    wfi = 0.0
                elif wfi > w_max:
                    wfi = w_max
                wsi = qc * wsi + one_m_qc * wfi
            if has_mask:
                mk = mask[m, u]
                wf[b, m, u] = wfi * mk
                ws[b, m, u] = wsi * mk
            else:
                wf[b, m, u] = wfi
                ws[b, m, u] = wsi


def pure_bio_batch_rest_consolidation(
    states: Sequence[dict[str, np.ndarray]],
    bconn: dict[str, Any],
    uconn: dict[str, Any],
    cfgs: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    rest_s: float = 120.0,
    dpm_5ht_rest: float = 0.55,
    rest_anchor_scale: float = 0.80,
    rest_homeo_scale: float = 1.0,
    is_global: bool = False,
) -> list[dict[str, np.ndarray]]:
    """DPM 5-HT-gated MTM -> LTM rest consolidation for single non-negative Pure-Bio weights."""
    B = len(states)
    if B == 0:
        return []
    cfg_list = [cfgs] * B if isinstance(cfgs, dict) else list(cfgs)
    w_max = float(cfg_list[0]["w_max"])
    w_mid = 0.5 * w_max
    n_steps = max(1, int(round(float(rest_s) / 0.05)))
    dt = float(rest_s) / float(n_steps)

    hom_vec = np.empty(B, dtype=np.float64)
    anc_g_vec = np.empty(B, dtype=np.float64)
    anc_ab_vec = np.empty(B, dtype=np.float64)
    g5_vec = np.empty(B, dtype=np.float64)
    for b, c in enumerate(cfg_list):
        k_5ht = float(c["k_5ht"])
        leak = float(c["dpm_cons_leak"])
        g5_vec[b] = leak + (1.0 - leak) * (dpm_5ht_rest / (dpm_5ht_rest + k_5ht) if dpm_5ht_rest > 0.0 else 0.0)
        anc_g_vec[b] = (float(c["gda_ltm_anchor_rate"]) if is_global else float(c["ltm_anchor_rate"])) * float(rest_anchor_scale)
        anc_ab_vec[b] = float(c["ltm_anchor_rate_ab"]) * float(rest_anchor_scale)
        hom_vec[b] = (float(c["gda_homeo_rate"]) if is_global else float(c["homeo_rate"])) * float(rest_homeo_scale)

    tau_l = np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64)
    tau_r = np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64)
    tau_a = np.asarray(AB_TAU_CONS_S, dtype=np.float64)
    qc_l = np.exp(-dt * g5_vec[:, None] / tau_l[None, :])
    qc_r = np.exp(-dt * g5_vec[:, None] / tau_r[None, :])
    qc_a = np.exp(-dt * g5_vec[:, None] / tau_a[None, :])

    bin_l = np.asarray(bconn["bin_l"], dtype=np.float64)
    bin_r = np.asarray(bconn["bin_r"], dtype=np.float64)
    bin_ab = np.asarray(uconn["bin_ab"], dtype=np.float64)
    dummy = np.empty((1, 1), dtype=np.float64)

    keys = ("wf_l", "ws_l", "wf_r", "ws_r", "wf_a", "ws_a", "awf_l", "aws_l", "awf_r", "aws_r", "awf_a", "aws_a")
    stacked = {k: np.stack([np.asarray(st[k], dtype=np.float64) for st in states], axis=0).copy() for k in keys}
    for kf, ks, qcm, ancv, mask, hm in (
        ("wf_l", "ws_l", qc_l, anc_g_vec, bin_l, True),
        ("wf_r", "ws_r", qc_r, anc_g_vec, bin_r, True),
        ("wf_a", "ws_a", qc_a, anc_ab_vec, bin_ab, True),
        ("awf_l", "aws_l", qc_l, anc_g_vec, dummy, False),
        ("awf_r", "aws_r", qc_r, anc_g_vec, dummy, False),
        ("awf_a", "aws_a", qc_a, anc_ab_vec, dummy, False),
    ):
        _evolve_pure_bio_rest(stacked[kf], stacked[ks], qcm, hom_vec, ancv, w_mid, w_max, dt, n_steps, mask, hm)
    return [{k: stacked[k][b].copy() for k in keys} for b in range(B)]


# ---------------------------------------------------------------------------
# 2. Pure-Bio RTX 3080 CUDA SRAM Shared-Stream Kernel (`PureBioLevel5GPU`)
# ---------------------------------------------------------------------------

def _build_pure_bio_cuda_defines() -> str:
    base = _build_cuda_defines()
    extra = [
        f"#undef FCFG_STRIDE",
        f"#define FCFG_STRIDE {PURE_FCFG_STRIDE}",
        f"#undef FSTATE_STRIDE",
        f"#define FSTATE_STRIDE {PURE_FSTATE_STRIDE}",
    ]
    for name, off in _PB_FCFG_EXTRA.items():
        extra.append(f"#define FC_{name} {off}")
    extra.extend([
        f"#define FS_machrb_kc {_PB_FS_MACHRB_KC}",
        f"#define FS_bk_dn {_PB_FS_BK_DN}",
        f"#define FS_occ_gs_l {_PB_FS_OCC_L}",
        f"#define FS_occ_gs_r {_PB_FS_OCC_R}",
        f"#define FS_occ_gs_a {_PB_FS_OCC_A}",
        f"#define FS_occ_gs_aud {_PB_FS_OCC_AUD}",
        f"#define FS_pb_diag {_PB_FS_DIAG}",
    ])
    return base + "\n" + "\n".join(extra) + "\n"


def _build_pure_bio_cuda_body() -> str:
    """Derive Pure-Bio Level 5 CUDA SRAM Shared-Stream kernel cleanly from `_V2_SRAM_CUDA_BODY`."""
    src = _V2_SRAM_CUDA_BODY

    replacements = [
        # 1. Shared-stream signature & indexing
        (
            "__global__ __launch_bounds__(512, 1) void v2_sram_chunk_kernel(",
            "__global__ __launch_bounds__(512, 1) void v2_pure_bio_shared_chunk_kernel(",
        ),
        (
            "    const int* __restrict__ chunk_meta,\n    int max_t_flat\n) {",
            "    const int* __restrict__ chunk_meta,\n    int max_t_flat,\n"
            "    int shared_kc_aud,\n    int shared_dn_tonic\n) {",
        ),
        (
            "        const size_t in_idx = (size_t)b * in_stride + (size_t)(in_frame_base + cf);",
            "        const size_t in_idx = (size_t)b * in_stride + (size_t)(in_frame_base + cf);\n"
            "        const size_t in_idx_ka = shared_kc_aud ? (size_t)(in_frame_base + cf) : in_idx;\n"
            "        const size_t in_idx_dt = shared_dn_tonic ? (size_t)(in_frame_base + cf) : in_idx;",
        ),
        (
            "                xi = tid < 147\n"
            "                    ? in_kc_l[in_idx * 147 + tid]\n"
            "                    : in_kc_r[in_idx * 148 + (tid - 147)];",
            "                xi = tid < 147\n"
            "                    ? in_kc_l[in_idx_ka * 147 + tid]\n"
            "                    : in_kc_r[in_idx_ka * 148 + (tid - 147)];",
        ),
        (
            "                float tk = in_tonic4[in_idx * 4 + k];",
            "                float tk = in_tonic4[in_idx_dt * 4 + k];",
        ),
        (
            "            float rk = visual_off ? 0.0f : in_dn4[in_idx * 4 + k];",
            "            float rk = visual_off ? 0.0f : in_dn4[in_idx_dt * 4 + k];",
        ),
        (
            "                    int ms_idx = (in_frame_base + cf) * 5 + s_i;\n"
            "                    float xa = in_aud[((size_t)b * in_stride * 5 + ms_idx) * 6 + (ua % 6)];",
            "                    int ms_idx = (in_frame_base + cf) * 5 + s_i;\n"
            "                    size_t aud_base = shared_kc_aud ? (size_t)ms_idx : ((size_t)b * in_stride * 5 + (size_t)ms_idx);\n"
            "                    float xa = in_aud[aud_base * 6 + (ua % 6)];",
        ),
        # 2. Extra SRAM variables for mAChR-B (423), split BK DN (4), Dop1R2 gq_exc (8), diagnostics
        (
            "    __shared__ float s_ma_kc[423], s_ha_kc[423], s_mc_kc[423], s_ca_kc[423], s_drv_kc[423], s_rcam_kc[423];",
            "    __shared__ float s_ma_kc[423], s_ha_kc[423], s_mc_kc[423], s_ca_kc[423], s_drv_kc[423], s_rcam_kc[423], s_machrb_kc[423];",
        ),
        (
            "    __shared__ float s_vd_dn[4], s_vs_dn[4], s_ahp_dn[4], s_m_a_dn[4], s_h_a_dn[4], s_s_bge[4], s_s_bgi[4];",
            "    __shared__ float s_vd_dn[4], s_vs_dn[4], s_ahp_dn[4], s_bk_dn[4], s_m_a_dn[4], s_h_a_dn[4], s_s_bge[4], s_s_bgi[4];\n"
            "    __shared__ float s_gq_exc_p[4], s_gq_exc_n[4];",
        ),
        # 3. Load s_machrb_kc, s_bk_dn & init diagnostic registers at entry
        (
            "        s_rcam_kc[tid] = fs[FS_rcam_g + tid];",
            "        s_rcam_kc[tid] = fs[FS_rcam_g + tid];\n"
            "        s_machrb_kc[tid] = fs[FS_machrb_kc + tid];",
        ),
        (
            "        s_rcam_kc[tid] = fs[FS_rcam_a + a];",
            "        s_rcam_kc[tid] = fs[FS_rcam_a + a];\n"
            "        s_machrb_kc[tid] = fs[FS_machrb_kc + tid];",
        ),
        (
            "        s_ahp_dn[tid] = fs[FS_ahp_dn + tid];",
            "        s_ahp_dn[tid] = fs[FS_ahp_dn + tid];\n"
            "        s_bk_dn[tid] = fs[FS_bk_dn + tid];",
        ),
        (
            "    float v_min_th = (float)dacc[DA_v_min_all];\n"
            "    float v_max_th = (float)dacc[DA_v_max_all];",
            "    float v_min_th = (float)dacc[DA_v_min_all];\n"
            "    float v_max_th = (float)dacc[DA_v_max_all];\n"
            "    float th_max_gi_kc = fs[FS_pb_diag + 0];\n"
            "    float th_max_dw_ltd = fs[FS_pb_diag + 1];\n"
            "    float th_min_dw_ltp = fs[FS_pb_diag + 2];\n"
            "    float th_max_occ = fs[FS_pb_diag + 3];",
        ),
        # 4. P0-2: Inhibitory mAChR-B KC<->KC (tau = 150 ms, E_K = -80 mV + lateral Ca2+ suppression)
        (
            "            // Recurrent CSR buf_kc for ALL 423 KCs (single unified path)\n"
            "            float buf_kc_loc = 0.0f;\n"
            "            if (tid < 295) {\n"
            "                if (f_g_kc_kc > 0.0f) {\n"
            "                    float acc = 0.0f;\n"
            "                    int st = kcgd_in_p[tid], en = kcgd_in_p[tid + 1];\n"
            "                    for (int e = st; e < en; ++e) {\n"
            "                        float sp = s_s_kc[kcgd_in_i[e]];\n"
            "                        if (sp > 1e-6f) acc += sp * kcgd_in_w[e];\n"
            "                    }\n"
            "                    buf_kc_loc = f_g_kc_kc * acc;\n"
            "                }\n"
            "            } else if (tid < 423 && f_kcabp_scale > 0.0f && f_g_kcabp_rec > 0.0f) {\n"
            "                int a = tid - 295;\n"
            "                float acc = 0.0f;\n"
            "                int st = kcabp_in_p[a], en = kcabp_in_p[a + 1];\n"
            "                for (int e = st; e < en; ++e) {\n"
            "                    float sp = s_s_kc[295 + kcabp_in_i[e]];\n"
            "                    if (sp > 1e-6f) acc += sp * kcabp_in_w[e];\n"
            "                }\n"
            "                buf_kc_loc = f_g_kcabp_rec * acc;\n"
            "            }",
            "            // P0-2: Slow inhibitory mAChR-B KC<->KC (Manoim et al. 2022: G_i/o, tau = 150 ms, E_K = -80 mV)\n"
            "            float q_mb = s_fc[FC_q_machrb_1ms];\n"
            "            float a_mb = 1.0f - q_mb;\n"
            "            float g_mb_loc = 0.0f;\n"
            "            if (tid < 295) {\n"
            "                if (f_g_kc_kc > 0.0f) {\n"
            "                    float acc = 0.0f;\n"
            "                    int st = kcgd_in_p[tid], en = kcgd_in_p[tid + 1];\n"
            "                    for (int e = st; e < en; ++e) {\n"
            "                        float sp = s_s_kc[kcgd_in_i[e]];\n"
            "                        if (sp > 1e-6f) acc += sp * kcgd_in_w[e];\n"
            "                    }\n"
            "                    g_mb_loc = q_mb * s_machrb_kc[tid] + a_mb * f_g_kc_kc * acc;\n"
            "                }\n"
            "                s_machrb_kc[tid] = g_mb_loc;\n"
            "            } else if (tid < 423) {\n"
            "                if (f_kcabp_scale > 0.0f && f_g_kcabp_rec > 0.0f) {\n"
            "                    int a = tid - 295;\n"
            "                    float acc = 0.0f;\n"
            "                    int st = kcabp_in_p[a], en = kcabp_in_p[a + 1];\n"
            "                    for (int e = st; e < en; ++e) {\n"
            "                        float sp = s_s_kc[295 + kcabp_in_i[e]];\n"
            "                        if (sp > 1e-6f) acc += sp * kcabp_in_w[e];\n"
            "                    }\n"
            "                    g_mb_loc = q_mb * s_machrb_kc[tid] + a_mb * f_g_kcabp_rec * acc;\n"
            "                }\n"
            "                s_machrb_kc[tid] = g_mb_loc;\n"
            "            }",
        ),
        (
            "                        if (!is_ab) {\n"
            "                            ge = s_drv_kc[tid] + buf_kc_loc;\n"
            "                            if (ge < 0.0f) ge = 0.0f;\n"
            "                            g_inh = (u < 147 ? g_apl_l : g_apl_r)\n"
            "                                + f_g_dpm_kc * (dpm_to_kcgd_w0[u] * s_dpm_gaba[0] + dpm_to_kcgd_w1[u] * s_dpm_gaba[1]);\n"
            "                        } else {\n"
            "                            float gd = s_drv_kc[tid];\n"
            "                            ge = (gd > 0.0f ? gd : 0.0f) + buf_kc_loc;\n"
            "                            float gi_drv = gd < 0.0f ? (-gd) : 0.0f;\n"
            "                            g_inh = (u < 67 ? g_apl_l : g_apl_r) + gi_drv\n"
            "                                + f_g_dpm_kcabp * (dpm_to_kcabp_w0[u] * s_dpm_gaba[0] + dpm_to_kcabp_w1[u] * s_dpm_gaba[1]);\n"
            "                        }\n"
            "                        float gs = gsfa + ga;",
            "                        if (!is_ab) {\n"
            "                            ge = s_drv_kc[tid];\n"
            "                            if (ge < 0.0f) ge = 0.0f;\n"
            "                            g_inh = (u < 147 ? g_apl_l : g_apl_r)\n"
            "                                + f_g_dpm_kc * (dpm_to_kcgd_w0[u] * s_dpm_gaba[0] + dpm_to_kcgd_w1[u] * s_dpm_gaba[1]);\n"
            "                        } else {\n"
            "                            float gd = s_drv_kc[tid];\n"
            "                            ge = (gd > 0.0f ? gd : 0.0f);\n"
            "                            float gi_drv = gd < 0.0f ? (-gd) : 0.0f;\n"
            "                            g_inh = (u < 67 ? g_apl_l : g_apl_r) + gi_drv\n"
            "                                + f_g_dpm_kcabp * (dpm_to_kcabp_w0[u] * s_dpm_gaba[0] + dpm_to_kcabp_w1[u] * s_dpm_gaba[1]);\n"
            "                        }\n"
            "                        float gs = gsfa + ga + g_mb_loc;",
        ),
        (
            "                        float drv = f_cac_scale * (mc * mc) * (f_e_ca - v_bouton);",
            "                        float cac_eff = f_cac_scale / (1.0f + s_fc[FC_k_machrb_ca] * g_mb_loc);\n"
            "                        float drv = cac_eff * (mc * mc) * (f_e_ca - v_bouton);",
        ),
        # 5. P0-3a: Strict Dale's Law at KC->MBON (single non-negative w >= 0, ZERO gi from KCs!)
        (
            "            if (m < 17 && lane16 == 0) {\n"
            "                float pol = m17_pol[m];\n"
            "                float h_eff = is_global ? (pol * s_h17[m] * du_sum) : 0.0f;\n"
            "                float g_base = (m < 11) ? s_fc[FC_g_mbon_base_ns] : s_fc[FC_g_ab_base_ns];\n"
            "                float g_ke = (m < 11) ? s_fc[FC_g_kc_mbon_exc_ns] : s_fc[FC_g_kcabp_ab_exc_ns];\n"
            "                float g_ki = (m < 11) ? s_fc[FC_g_kc_mbon_inh_ns] : s_fc[FC_g_kcabp_ab_inh_ns];\n"
            "                float g_e, g_i;\n"
            "                if (pol > 0.0f) {\n"
            "                    g_e = g_base + g_ke * mp + f_g_aud_m_e * amp + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);\n"
            "                    g_i = g_ki * mn + f_g_aud_m_i * amn + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);\n"
            "                } else {\n"
            "                    g_e = g_base + g_ke * mn + f_g_aud_m_e * amn + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);\n"
            "                    g_i = g_ki * mp + f_g_aud_m_i * amp + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);\n"
            "                }\n"
            "                if (m == 0) {\n"
            "                    float kcm11 = f_kcabp_scale > 0.0f ? s_fc[FC_g_kcabp_mbon11_ns] * (sh_sa_sum / 128.0f) : 0.0f;\n"
            "                    float gdpm11 = f_g_dpm_m11 * (0.926f * s_dpm_gaba[0] + 0.074f * s_dpm_gaba[1]);\n"
            "                    g_e += kcm11; g_i += gdpm11;\n"
            "                }\n"
            "                ge_m17[m] = g_e; gi_m17[m] = g_i;\n"
            "            }",
            "            if (m < 17 && lane16 == 0) {\n"
            "                float g_base = (m < 11) ? s_fc[FC_g_mbon_base_ns] : s_fc[FC_g_ab_base_ns];\n"
            "                float g_ke = (m < 11) ? s_fc[FC_g_kc_mbon_exc_ns] : s_fc[FC_g_kcabp_ab_exc_ns];\n"
            "                // P0-3a STRICT DALE'S LAW: Cholinergic KC->MBON drives ONLY ge_m17 (E_exc = 0 mV)!\n"
            "                float g_e = g_base + g_ke * mp + f_g_aud_m_e * amp;\n"
            "                float gi_from_kc = 0.0f;\n"
            "                th_max_gi_kc = fmaxf(th_max_gi_kc, gi_from_kc);\n"
            "                float g_i = gi_from_kc;\n"
            "                if (m == 0) {\n"
            "                    float kcm11 = f_kcabp_scale > 0.0f ? s_fc[FC_g_kcabp_mbon11_ns] * (sh_sa_sum / 128.0f) : 0.0f;\n"
            "                    float gdpm11 = f_g_dpm_m11 * (0.926f * s_dpm_gaba[0] + 0.074f * s_dpm_gaba[1]);\n"
            "                    g_e += kcm11; g_i += gdpm11;\n"
            "                }\n"
            "                ge_m17[m] = g_e; gi_m17[m] = g_i;\n"
            "            }",
        ),
        # 6. P1-5: Split slowpoke BK fAHP (tau_bk = 3.0 ms) + dSK mAHP (tau_dsk = 25.0 ms) on DNs
        (
            "                float g_ahp_n = dc[CC_Q_AHP] * s_ahp_dn[tid];\n"
            "                int rf = (int)s_ref_dn[tid], sp = 0;\n"
            "                float vd_n, vs_n;\n"
            "                if (rf > 0) {\n"
            "                    vs_n = dn_vrst; rf -= 1;\n"
            "                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;\n"
            "                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei + dn_gc * dn_vrst;\n"
            "                    float vd_inf = idt / gd;\n"
            "                    vd_n = vd_inf + (vd_cur - vd_inf) * expf(-dn_icd * gd);\n"
            "                } else {\n"
            "                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;\n"
            "                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei;\n"
            "                    float gs = dn_gls + g_ahp_n + ga_dn + dn_gc;\n"
            "                    float ist = dn_gls * dn_el + (g_ahp_n + ga_dn) * dn_ek;\n"
            "                    float a11 = 1.0f + dn_icd * gd, a12 = -dn_icd * dn_gc;\n"
            "                    float a21 = -dn_ics * dn_gc, a22 = 1.0f + dn_ics * gs;\n"
            "                    float rhs_d = vd_cur + dn_icd * idt, rhs_s = vs_cur + dn_ics * ist;\n"
            "                    float det = a11 * a22 - a12 * a21;\n"
            "                    vd_n = (a22 * rhs_d - a12 * rhs_s) / det;\n"
            "                    vs_n = (-a21 * rhs_d + a11 * rhs_s) / det;\n"
            "                    if (vs_n >= dn_vth) {\n"
            "                        vs_n = dn_vrst; rf = dn_ref; g_ahp_n += dc[CC_DG_AHP]; sp = 1;\n"
            "                    } else rf = 0;\n"
            "                }\n"
            "                s_vd_dn[tid] = vd_n; s_vs_dn[tid] = vs_n; s_ahp_dn[tid] = g_ahp_n; s_ref_dn[tid] = (short)rf;",
            "                float g_dsk_n = dc[CC_Q_AHP] * s_ahp_dn[tid];\n"
            "                float g_bk_n = s_fc[FC_q_bk_dn_1ms] * s_bk_dn[tid];\n"
            "                float g_ahp_tot = g_dsk_n + g_bk_n;\n"
            "                int rf = (int)s_ref_dn[tid], sp = 0;\n"
            "                float vd_n, vs_n;\n"
            "                if (rf > 0) {\n"
            "                    vs_n = dn_vrst; rf -= 1;\n"
            "                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;\n"
            "                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei + dn_gc * dn_vrst;\n"
            "                    float vd_inf = idt / gd;\n"
            "                    vd_n = vd_inf + (vd_cur - vd_inf) * expf(-dn_icd * gd);\n"
            "                } else {\n"
            "                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;\n"
            "                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei;\n"
            "                    float gs = dn_gls + g_ahp_tot + ga_dn + dn_gc;\n"
            "                    float ist = dn_gls * dn_el + (g_ahp_tot + ga_dn) * dn_ek;\n"
            "                    float a11 = 1.0f + dn_icd * gd, a12 = -dn_icd * dn_gc;\n"
            "                    float a21 = -dn_ics * dn_gc, a22 = 1.0f + dn_ics * gs;\n"
            "                    float rhs_d = vd_cur + dn_icd * idt, rhs_s = vs_cur + dn_ics * ist;\n"
            "                    float det = a11 * a22 - a12 * a21;\n"
            "                    vd_n = (a22 * rhs_d - a12 * rhs_s) / det;\n"
            "                    vs_n = (-a21 * rhs_d + a11 * rhs_s) / det;\n"
            "                    if (vs_n >= dn_vth) {\n"
            "                        vs_n = dn_vrst; rf = dn_ref;\n"
            "                        g_dsk_n += dc[CC_DG_AHP];\n"
            "                        g_bk_n += s_fc[FC_dg_bk_dn_ns];\n"
            "                        sp = 1;\n"
            "                    } else rf = 0;\n"
            "                }\n"
            "                s_vd_dn[tid] = vd_n; s_vs_dn[tid] = vs_n;\n"
            "                s_ahp_dn[tid] = g_dsk_n; s_bk_dn[tid] = g_bk_n; s_ref_dn[tid] = (short)rf;",
        ),
        # 7. Store Dop1R2 gq_exc_p / gq_exc_n & strictly keep s_h17 == 0.0
        (
            "                    float exc2 = 0.5f * ((gqp - s_fc[FC_gq_basal]) + (gqn - s_fc[FC_gq_basal]));\n"
            "                    s_d2_boost[tid] = 1.0f + s_fc[FC_dop1r2_homeo_gain] * (exc2 > 0.0f ? exc2 : 0.0f);\n"
            "                }\n"
            "                if (is_global && tid < 17) {\n"
            "                    int kd = (tid < 7) ? edge_kd_l[mptr_l[tid]] : (tid < 11 ? (tid - 7) : edge_kd_a[mptr_a[tid - 11]]);\n"
            "                    float rt = s_fc[FC_gda_k_vis_target] * s_r_vis_dn_ema[kd];\n"
            "                    float hs = s_h17[tid] + s_fc[FC_gda_eta_h_syn] * (rt - s_r_dn_hz[kd]) * 0.005f;\n"
            "                    float hmin = s_fc[FC_gda_h_min], hmax = s_fc[FC_gda_h_max];\n"
            "                    s_h17[tid] = hs > hmax ? hmax : (hs < hmin ? hmin : hs);\n"
            "                }",
            "                    float gq_ref = s_fc[FC_gq_ref_d2];\n"
            "                    s_gq_exc_p[tid] = gqp > gq_ref ? (gqp - gq_ref) : 0.0f;\n"
            "                    s_gq_exc_n[tid] = gqn > gq_ref ? (gqn - gq_ref) : 0.0f;\n"
            "                    float exc2 = 0.5f * (s_gq_exc_p[tid] + s_gq_exc_n[tid]);\n"
            "                    s_d2_boost[tid] = 1.0f + s_fc[FC_dop1r2_homeo_gain] * exc2;\n"
            "                }\n"
            "                if (tid < 17) s_h17[tid] = 0.0f;",
        ),
        # 8. P0-3b & P0-3c: True Handler et al. (2019) Dop1R1 LTD + Dop1R2 LTP + occ_gs AC1 occlusion
        (
            "        for (int gidx = tid; gidx < tot_edges; gidx += 512) {\n"
            "            int m, kd, off_et, off_ew, off_cpt, off_cpw, off_cnt, off_cnw, off_wpf, off_wnf, off_wps, off_wns;\n"
            "            float rcu, anc_val, no_dt_val;\n"
            "            bool skip = false;\n"
            "\n"
            "            if (gidx < n_el) {\n"
            "                int e = gidx;\n"
            "                m = edge_m_l[e]; kd = edge_kd_l[e];\n"
            "                rcu = s_rcam_kc[edge_u_l[e]];\n"
            "                off_et = FS_et_l + e; off_ew = FS_ew_l + e;\n"
            "                off_cpt = FS_cpt_l + e; off_cpw = FS_cpw_l + e; off_cnt = FS_cnt_l + e; off_cnw = FS_cnw_l + e;\n"
            "                off_wpf = FS_wpf_l + e; off_wnf = FS_wnf_l + e; off_wps = FS_wps_l + e; off_wns = FS_wns_l + e;\n"
            "                anc_val = anc_g; no_dt_val = no_dt_g;\n"
            "            } else if (gidx < n_el + n_er) {\n"
            "                int e = gidx - n_el;\n"
            "                kd = edge_m_r[e]; m = 7 + kd;\n"
            "                rcu = s_rcam_kc[edge_u_r[e]];\n"
            "                off_et = FS_et_r + e; off_ew = FS_ew_r + e;\n"
            "                off_cpt = FS_cpt_r + e; off_cpw = FS_cpw_r + e; off_cnt = FS_cnt_r + e; off_cnw = FS_cnw_r + e;\n"
            "                off_wpf = FS_wpf_r + e; off_wnf = FS_wnf_r + e; off_wps = FS_wps_r + e; off_wns = FS_wns_r + e;\n"
            "                anc_val = anc_g; no_dt_val = no_dt_g;\n"
            "            } else if (gidx < n_el + n_er + n_ea_act) {\n"
            "                int e = gidx - (n_el + n_er);\n"
            "                m = 11 + edge_m_a[e]; kd = edge_kd_a[e];\n"
            "                rcu = s_rcam_kc[295 + edge_u_a[e]];\n"
            "                off_et = FS_et_a + e; off_ew = FS_ew_a + e;\n"
            "                off_cpt = FS_cpt_a + e; off_cpw = FS_cpw_a + e; off_cnt = FS_cnt_a + e; off_cnw = FS_cnw_a + e;\n"
            "                off_wpf = FS_wpf_a + e; off_wnf = FS_wnf_a + e; off_wps = FS_wps_a + e; off_wns = FS_wns_a + e;\n"
            "                anc_val = anc_ab; no_dt_val = no_dt_ab;\n"
            "            } else {\n"
            "                int idx = gidx - (n_el + n_er + n_ea_act);\n"
            "                m = idx / n_aud;\n"
            "                if (m >= 11 && f_kcabp_scale <= 0.0f) skip = true;\n"
            "                kd = (m < 7) ? edge_kd_l[mptr_l[m]] : (m < 11 ? (m - 7) : edge_kd_a[mptr_a[m - 11]]);\n"
            "                rcu = fs[FS_aef_17 + idx];\n"
            "                off_et = FS_aet_17 + idx; off_ew = FS_aew_17 + idx;\n"
            "                off_cpt = FS_acpt_17 + idx; off_cpw = FS_acpw_17 + idx; off_cnt = FS_acnt_17 + idx; off_cnw = FS_acnw_17 + idx;\n"
            "                off_wpf = FS_awpf_17 + idx; off_wnf = FS_awnf_17 + idx; off_wps = FS_awps_17 + idx; off_wns = FS_awns_17 + idx;\n"
            "                anc_val = (m < 11) ? anc_g : anc_ab;\n"
            "                no_dt_val = (m < 11) ? no_dt_g : no_dt_ab;\n"
            "            }\n"
            "\n"
            "            if (!skip) {\n"
            "                float et_v = fs[off_et], ew_v = fs[off_ew];\n"
            "                if (dn_fired_f[kd] == 1) { et_v = rcu; fs[off_et] = et_v; }\n"
            "                else if (!is_global) {\n"
            "                    float eff = rcu - f_kinh * et_v;\n"
            "                    if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[off_ew] = ew_v; }\n"
            "                }\n"
            "                float zt, zw;\n"
            "                if (is_global) {\n"
            "                    float zk = et_v - s_p_dn[kd] * rcu;\n"
            "                    zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;\n"
            "                } else { zt = et_v; zw = ew_v; }\n"
            "                float kr_gp = sh_kr_gp[kd], kr_gn = sh_kr_gn[kd], bp = sh_bp[kd], bn = sh_bn[kd];\n"
            "                float c1 = q_camp * fs[off_cpt] + one_m_qcamp * (kr_gp * zt + bp);\n"
            "                float c2 = q_camp * fs[off_cpw] + one_m_qcamp * (kr_gp * zw + bp);\n"
            "                float c3 = q_camp * fs[off_cnt] + one_m_qcamp * (kr_gn * zt + bn);\n"
            "                float c4 = q_camp * fs[off_cnw] + one_m_qcamp * (kr_gn * zw + bn);\n"
            "                fs[off_cpt] = c1; fs[off_cpw] = c2; fs[off_cnt] = c3; fs[off_cnw] = c4;\n"
            "                float wpc = fs[off_wpf], wnc = fs[off_wnf], dp = 0.0f, dn = 0.0f;\n"
            "                float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;\n"
            "                if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }\n"
            "                if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }\n"
            "                if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }\n"
            "                if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }\n"
            "                if (no_dt_val > 0.0f) {\n"
            "                    float nog = no_dt_val * (0.25f + 0.75f * rcu);\n"
            "                    float cgp = s_cgmp_dan[kd], cgn = s_cgmp_dan[4 + kd];\n"
            "                    dp += nog * (cgn * (w_max - wpc) - cgp * wpc);\n"
            "                    dn += nog * (cgp * (w_max - wnc) - cgn * wnc);\n"
            "                }\n"
            "                float hs = homeo_dt * s_d2_boost[kd];\n"
            "                float wps_v = fs[off_wps], wns_v = fs[off_wns];\n"
            "                dp += hs * (w_mid - wpc) + anc_val * (wps_v - wpc);\n"
            "                dn += hs * (w_mid - wnc) + anc_val * (wns_v - wnc);\n"
            "                float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));\n"
            "                float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));\n"
            "                float qc = sh_qc[m];\n"
            "                fs[off_wpf] = wp; fs[off_wnf] = wn;\n"
            "                fs[off_wps] = qc * wps_v + (1.0f - qc) * wp;\n"
            "                fs[off_wns] = qc * wns_v + (1.0f - qc) * wn;\n"
            "            }\n"
            "        }",
            "        const float f_rate_ltp = s_fc[FC_rate_ltp];\n"
            "        const float q_occ = s_fc[FC_q_occ_5ms];\n"
            "        const float a_occ_on = s_fc[FC_a_occ_on_5ms];\n"
            "        for (int gidx = tid; gidx < tot_edges; gidx += 512) {\n"
            "            int m, kd, off_et, off_ew, off_cpt, off_cpw, off_occ, off_wpf, off_wps;\n"
            "            float rcu, anc_val, no_dt_val;\n"
            "            bool skip = false;\n"
            "\n"
            "            if (gidx < n_el) {\n"
            "                int e = gidx;\n"
            "                m = edge_m_l[e]; kd = edge_kd_l[e];\n"
            "                rcu = s_rcam_kc[edge_u_l[e]];\n"
            "                off_et = FS_et_l + e; off_ew = FS_ew_l + e;\n"
            "                off_cpt = FS_cpt_l + e; off_cpw = FS_cpw_l + e; off_occ = FS_occ_gs_l + e;\n"
            "                off_wpf = FS_wpf_l + e; off_wps = FS_wps_l + e;\n"
            "                anc_val = anc_g; no_dt_val = no_dt_g;\n"
            "            } else if (gidx < n_el + n_er) {\n"
            "                int e = gidx - n_el;\n"
            "                kd = edge_m_r[e]; m = 7 + kd;\n"
            "                rcu = s_rcam_kc[edge_u_r[e]];\n"
            "                off_et = FS_et_r + e; off_ew = FS_ew_r + e;\n"
            "                off_cpt = FS_cpt_r + e; off_cpw = FS_cpw_r + e; off_occ = FS_occ_gs_r + e;\n"
            "                off_wpf = FS_wpf_r + e; off_wps = FS_wps_r + e;\n"
            "                anc_val = anc_g; no_dt_val = no_dt_g;\n"
            "            } else if (gidx < n_el + n_er + n_ea_act) {\n"
            "                int e = gidx - (n_el + n_er);\n"
            "                m = 11 + edge_m_a[e]; kd = edge_kd_a[e];\n"
            "                rcu = s_rcam_kc[295 + edge_u_a[e]];\n"
            "                off_et = FS_et_a + e; off_ew = FS_ew_a + e;\n"
            "                off_cpt = FS_cpt_a + e; off_cpw = FS_cpw_a + e; off_occ = FS_occ_gs_a + e;\n"
            "                off_wpf = FS_wpf_a + e; off_wps = FS_wps_a + e;\n"
            "                anc_val = anc_ab; no_dt_val = no_dt_ab;\n"
            "            } else {\n"
            "                int idx = gidx - (n_el + n_er + n_ea_act);\n"
            "                m = idx / n_aud;\n"
            "                if (m >= 11 && f_kcabp_scale <= 0.0f) skip = true;\n"
            "                kd = (m < 7) ? edge_kd_l[mptr_l[m]] : (m < 11 ? (m - 7) : edge_kd_a[mptr_a[m - 11]]);\n"
            "                rcu = fs[FS_aef_17 + idx];\n"
            "                off_et = FS_aet_17 + idx; off_ew = FS_aew_17 + idx;\n"
            "                off_cpt = FS_acpt_17 + idx; off_cpw = FS_acpw_17 + idx; off_occ = FS_occ_gs_aud + idx;\n"
            "                off_wpf = FS_awpf_17 + idx; off_wps = FS_awps_17 + idx;\n"
            "                anc_val = (m < 11) ? anc_g : anc_ab;\n"
            "                no_dt_val = (m < 11) ? no_dt_g : no_dt_ab;\n"
            "            }\n"
            "\n"
            "            if (!skip) {\n"
            "                float et_v = fs[off_et], ew_v = fs[off_ew];\n"
            "                if (dn_fired_f[kd] == 1) { et_v = rcu; ew_v = 0.0f; fs[off_et] = et_v; fs[off_ew] = 0.0f; }\n"
            "                else if (!is_global) {\n"
            "                    float eff = rcu - f_kinh * et_v;\n"
            "                    if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[off_ew] = ew_v; }\n"
            "                }\n"
            "                float zt, zw;\n"
            "                if (is_global) {\n"
            "                    float zk = et_v - s_p_dn[kd] * rcu;\n"
            "                    zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;\n"
            "                } else { zt = et_v; zw = ew_v; }\n"
            "\n"
            "                // P0-3b & P0-3c: True Handler et al. (2019) Dop1R1 (strictly LTD) + Dop1R2 (strictly LTP) + occ_gs!\n"
            "                // PAM reward only follows a hit (zt), never a wait (zw); PPL1 follows false tap (zt) or miss (zw).\n"
            "                float pol = m17_pol[m];\n"
            "                float kr_ltd_t, kr_ltd_w, gs_ltd_ph, gq_ltp_t, gq_ltp_w, cg_ltp, cg_ltd;\n"
            "                if (pol < 0.0f) {\n"
            "                    // Avoid MBON: HIT (zt*PAM) & MISS (zw*PPL1) -> Dop1R1 LTD; FALSE TAP (zt*PPL1) -> Dop1R2 LTP\n"
            "                    kr_ltd_t = sh_kr_gp[kd];\n"
            "                    kr_ltd_w = sh_kr_gn[kd];\n"
            "                    gs_ltd_ph = fmaxf(s_gsp[kd], s_gsn[kd]);\n"
            "                    gq_ltp_t = s_gq_exc_n[kd]; gq_ltp_w = 0.0f;\n"
            "                    cg_ltp = s_cgmp_dan[4 + kd]; cg_ltd = s_cgmp_dan[kd];\n"
            "                } else {\n"
            "                    // Approach MBON: FALSE TAP (zt*PPL1) -> Dop1R1 LTD; HIT (zt*PAM) & MISS (zw*PPL1) -> Dop1R2 LTP\n"
            "                    kr_ltd_t = sh_kr_gn[kd];\n"
            "                    kr_ltd_w = 0.0f;\n"
            "                    gs_ltd_ph = s_gsn[kd];\n"
            "                    gq_ltp_t = s_gq_exc_p[kd]; gq_ltp_w = s_gq_exc_n[kd];\n"
            "                    cg_ltp = s_cgmp_dan[kd]; cg_ltd = s_cgmp_dan[4 + kd];\n"
            "                }\n"
            "\n"
            "                // Order-dependent DA-before-CaM AC1 occlusion (occ_gs, tau = 400 ms)\n"
            "                float occ_v = fs[off_occ];\n"
            "                float occ_drv = fminf(1.0f, 3.5f * gs_ltd_ph * fmaxf(0.0f, 1.0f - rcu));\n"
            "                if (occ_drv > occ_v) occ_v = occ_v + a_occ_on * (occ_drv - occ_v);\n"
            "                else occ_v = q_occ * occ_v;\n"
            "                fs[off_occ] = occ_v;\n"
            "                th_max_occ = fmaxf(th_max_occ, occ_v);\n"
            "                float avail = fmaxf(0.0f, 1.0f - occ_v);\n"
            "\n"
            "                // Dop1R1 -> G_as -> Rutabaga AC1 -> cAMP / dunce PDE4 -> PKA -> STRICTLY LTD (dw_ltd <= 0)\n"
            "                // dunce PDE4 buffers basal G_as-only cAMP; Rutabaga AC1 coincidence (Ca2+/CaM * G_as * (1-occ_gs))\n"
            "                // drives above-basal synaptic cAMP above th_pka (Tomchik & Davis 2009; Handler et al. 2019).\n"
            "                float c1 = q_camp * fs[off_cpt] + one_m_qcamp * (kr_ltd_t * (zt * avail));\n"
            "                float c2 = q_camp * fs[off_cpw] + one_m_qcamp * (kr_ltd_w * (zw * avail));\n"
            "                fs[off_cpt] = c1; fs[off_cpw] = c2;\n"
            "                float p1 = c1 - th_pka, p2 = c2 - th_pka;\n"
            "                float pka_ltd = (p1 > 0.0f ? p1 : 0.0f) + (p2 > 0.0f ? p2 : 0.0f);\n"
            "                float wpc = fs[off_wpf];\n"
            "                float dw_ltd = -f_rate * pka_ltd * (wpc * inv_wmax);\n"
            "                th_max_dw_ltd = fmaxf(th_max_dw_ltd, dw_ltd);\n"
            "\n"
            "                // Dop1R2 -> G_aq -> PLC/ER-Ca2+ -> STRICTLY LTP / recovery (dw_ltp >= 0)\n"
            "                float d2_drv = zt * gq_ltp_t + zw * gq_ltp_w;\n"
            "                float dw_ltp = f_rate_ltp * d2_drv * ((w_max - wpc) * inv_wmax);\n"
            "                th_min_dw_ltp = fminf(th_min_dw_ltp, dw_ltp);\n"
            "\n"
            "                float dp = dw_ltd + dw_ltp;\n"
            "                if (no_dt_val > 0.0f) {\n"
            "                    dp += no_dt_val * (zt * (cg_ltp * (w_max - wpc) - cg_ltd * wpc)\n"
            "                                     + zw * (cg_ltd * (w_max - wpc) - cg_ltp * wpc));\n"
            "                }\n"
            "                float hs = homeo_dt * s_d2_boost[kd];\n"
            "                float wps_v = fs[off_wps];\n"
            "                dp += hs * (w_mid - wpc) + anc_val * (wps_v - wpc);\n"
            "                float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));\n"
            "                float qc = sh_qc[m];\n"
            "                fs[off_wpf] = wp;\n"
            "                fs[off_wps] = qc * wps_v + (1.0f - qc) * wp;\n"
            "            }\n"
            "        }",
        ),
        # 9. Write back s_machrb_kc, s_bk_dn & Pure-Bio live diagnostics at chunk exit
        (
            "        fs[FS_rcam_g + tid] = s_rcam_kc[tid];",
            "        fs[FS_rcam_g + tid] = s_rcam_kc[tid];\n"
            "        fs[FS_machrb_kc + tid] = s_machrb_kc[tid];",
        ),
        (
            "        fs[FS_rcam_a + a] = s_rcam_kc[tid];",
            "        fs[FS_rcam_a + a] = s_rcam_kc[tid];\n"
            "        fs[FS_machrb_kc + tid] = s_machrb_kc[tid];",
        ),
        (
            "        fs[FS_ahp_dn + tid] = s_ahp_dn[tid];",
            "        fs[FS_ahp_dn + tid] = s_ahp_dn[tid];\n"
            "        fs[FS_bk_dn + tid] = s_bk_dn[tid];",
        ),
        (
            "        if (tid == 0) {\n"
            "            dacc[DA_v_min_all] = (double)mn;\n"
            "            dacc[DA_v_max_all] = (double)mx;\n"
            "        }\n"
            "    }\n"
            "}",
            "        if (tid == 0) {\n"
            "            dacc[DA_v_min_all] = (double)mn;\n"
            "            dacc[DA_v_max_all] = (double)mx;\n"
            "        }\n"
            "    }\n"
            "    __syncthreads();\n"
            "    // Reduce Pure-Bio live diagnostics [max_gi_from_kc, max_dw_ltd, min_dw_ltp, max_occ_gs]\n"
            "    float d0w = warp_reduce_max_f(th_max_gi_kc);\n"
            "    float d1w = warp_reduce_max_f(th_max_dw_ltd);\n"
            "    float d2w = warp_reduce_min_f(th_min_dw_ltp);\n"
            "    float d3w = warp_reduce_max_f(th_max_occ);\n"
            "    if ((tid & 31) == 0) {\n"
            "        int w = tid >> 5;\n"
            "        red0[w] = d0w;\n"
            "        red0[16 + w] = d1w;\n"
            "        red0[32 + w] = d2w;\n"
            "        red0[48 + w] = d3w;\n"
            "    }\n"
            "    __syncthreads();\n"
            "    if (tid == 0) {\n"
            "        float m0 = red0[0], m1 = red0[16], m2 = red0[32], m3 = red0[48];\n"
            "        for (int w = 1; w < 16; ++w) {\n"
            "            m0 = fmaxf(m0, red0[w]);\n"
            "            m1 = fmaxf(m1, red0[16 + w]);\n"
            "            m2 = fminf(m2, red0[32 + w]);\n"
            "            m3 = fmaxf(m3, red0[48 + w]);\n"
            "        }\n"
            "        fs[FS_pb_diag + 0] = m0;\n"
            "        fs[FS_pb_diag + 1] = m1;\n"
            "        fs[FS_pb_diag + 2] = m2;\n"
            "        fs[FS_pb_diag + 3] = m3;\n"
            "    }\n"
            "}",
        ),
    ]

    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f"Pure-Bio CUDA transform snippet not found:\n{old[:200]!r}")
        src = src.replace(old, new, 1)
    return src


@lru_cache(maxsize=2)
def _compile_pure_bio_cuda_kernel():
    body = _build_pure_bio_cuda_body()
    helpers, kernel_src = body.split('extern "C"', 1)
    n_coff = len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES)
    return torch.cuda._compile_kernel(
        'extern "C"' + kernel_src,
        "v2_pure_bio_shared_chunk_kernel",
        header_code=_build_pure_bio_cuda_defines() + f"#define N_COFF {n_coff}\n" + helpers,
        nvcc_options=["--use_fast_math"],
    )


class PureBioLevel5GPU:
    """Pure-Bio Level 5 Shared-Stream RTX 3080 CUDA Engine (`B = 1..64`).

    Enforces ALL Pure-Bio biophysical invariants simultaneously on GPU:
      - `P0-2`: Inhibitory `mAChR-B` `KC <-> KC` (`tau = 150 ms`, `E_K = -80 mV`, lateral `Ca2+` suppression)
      - `P0-3a`: Strict Dale's Law at `KC -> MBON` (`gi_from_kc == 0.0`, single non-negative `w >= 0`, `h17 == 0.0`)
      - `P0-3b`/`P0-3c`: Handler et al. (2019) `Dop1R1` strictly LTD (`dw_ltd <= 0`) + `Dop1R2` strictly LTP (`dw_ltp >= 0`) + `occ_gs` AC1 occlusion
      - `P1-4`: Somatic `Shal` (`Kv4`) `I_A`
      - `P1-5`: Split `slowpoke` BK fAHP (`tau_bk = 3.0 ms`) + `dSK` mAHP (`tau_dsk = 25.0 ms`) on DNs
    """

    def __init__(
        self,
        batch_size: int,
        connectomes=None,
        fast_conn: dict[str, Any] | None = None,
        *,
        chunk_frames: int = 1000,
        steps_per_launch: int | None = None,
        device: str = "cuda",
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for PureBioLevel5GPU")
        self.B = int(batch_size)
        self.chunk_frames = int(chunk_frames)
        self.steps_per_launch = int(chunk_frames) if steps_per_launch is None else int(steps_per_launch)
        self.device = torch.device(device)
        self.fast_conn = fast_conn if fast_conn is not None else prepare_fast_connectomes(connectomes)
        fc = self.fast_conn
        assert fc["n_fb"] <= _MAX_FB_GPU and fc["n_col"] <= _MAX_COL_GPU and fc["n_in"] <= _MAX_IN_GPU

        self._edge_kd_l = _LEFT_MBON_TO_DN_I32[fc["edge_m_l"]].astype(np.int32)
        self._edge_kd_a = _AB_MBON_TO_DN_I32[fc["edge_m_a"]].astype(np.int32)
        m17_pol = np.concatenate([_LEFT_MBON_POL_F32, _RIGHT_MBON_POL_F32, _AB_MBON_POL_F32]).astype(np.float32)

        i32_map = {
            "mptr_l": fc["mptr_l"], "edge_u_l": fc["edge_u_l"], "edge_m_l": fc["edge_m_l"], "edge_kd_l": self._edge_kd_l,
            "mptr_r": fc["mptr_r"], "edge_u_r": fc["edge_u_r"], "edge_m_r": fc["edge_m_r"],
            "mptr_a": fc["mptr_a"], "edge_u_a": fc["edge_u_a"], "edge_m_a": fc["edge_m_a"], "edge_kd_a": self._edge_kd_a,
            "kcgd_in_p": fc["kcgd_in_p"], "kcgd_in_i": fc["kcgd_in_i"],
            "kcabp_in_p": fc["kcabp_in_p"], "kcabp_in_i": fc["kcabp_in_i"],
            "gap_g_p": fc["gap_g_p"], "gap_g_i": fc["gap_g_i"],
            "gap_a_p": fc["gap_a_p"], "gap_a_i": fc["gap_a_i"],
            "m17_m17_in_p": fc["m17_m17_in_p"], "m17_m17_in_i": fc["m17_m17_in_i"],
            "m17_fbn6_in_p": fc["m17_fbn6_in_p"], "m17_fbn6_in_i": fc["m17_fbn6_in_i"],
            "fbn8_fbn6_in_p": fc["fbn8_fbn6_in_p"], "fbn8_fbn6_in_i": fc["fbn8_fbn6_in_i"],
            "m17_fb_in_p": fc["m17_fb_in_p"], "m17_fb_in_i": fc["m17_fb_in_i"],
            "fb_col_in_p": fc["fb_col_in_p"], "fb_col_in_i": fc["fb_col_in_i"],
            "col_col_in_p": fc["col_col_in_p"], "col_col_in_i": fc["col_col_in_i"],
            "col_p3_in_p": fc["col_p3_in_p"], "col_p3_in_i": fc["col_p3_in_i"],
            "fb_p3_in_p": fc["fb_p3_in_p"], "fb_p3_in_i": fc["fb_p3_in_i"],
            "p3_p3_in_p": fc["p3_p3_in_p"], "p3_p3_in_i": fc["p3_p3_in_i"],
            "p3_dn6_in_p": fc["p3_dn6_in_p"], "p3_dn6_in_i": fc["p3_dn6_in_i"],
            "p3_lal18_in_p": fc["p3_lal18_in_p"], "p3_lal18_in_i": fc["p3_lal18_in_i"],
            "lal_dn_in_p": fc["lal_dn_in_p"], "lal_dn_in_i": fc["lal_dn_in_i"],
            "lal_mb_in_p": fc["lal_mb_in_p"], "lal_mb_in_i": fc["lal_mb_in_i"],
            "lal_in_in_p": fc["lal_in_in_p"], "lal_in_in_i": fc["lal_in_in_i"],
            "lal_in_dn_p": fc["lal_in_dn_p"], "lal_in_dn_i": fc["lal_in_dn_i"],
        }
        f32_map = {
            "edge_dend_l": fc["edge_dend_l"], "edge_dend_r": fc["edge_dend_r"], "edge_dend_a": fc["edge_dend_a"],
            "w_shared_kcabp": fc["w_shared_kcabp"], "kcgd_in_w": fc["kcgd_in_w"], "kcabp_in_w": fc["kcabp_in_w"],
            "gap_g_w": fc["gap_g_w"], "gap_a_w": fc["gap_a_w"],
            "kcgd_to_dpm_w0": fc["kcgd_to_dpm_w0"], "kcgd_to_dpm_w1": fc["kcgd_to_dpm_w1"],
            "dpm_to_kcgd_w0": fc["dpm_to_kcgd_w0"], "dpm_to_kcgd_w1": fc["dpm_to_kcgd_w1"],
            "kcabp_to_dpm_w0": fc["kcabp_to_dpm_w0"], "kcabp_to_dpm_w1": fc["kcabp_to_dpm_w1"],
            "dpm_to_kcabp_w0": fc["dpm_to_kcabp_w0"], "dpm_to_kcabp_w1": fc["dpm_to_kcabp_w1"],
            "kcgd_dan_ppl1": fc["kcgd_dan_ppl1"], "kcgd_dan_pam": fc["kcgd_dan_pam"],
            "kcabp_dan_ppl1": fc["kcabp_dan_ppl1"], "kcabp_dan_pam": fc["kcabp_dan_pam"],
            "m17_m17_in_w": fc["m17_m17_in_w"], "m17_fbn6_in_w": fc["m17_fbn6_in_w"], "fbn8_fbn6_in_w": fc["fbn8_fbn6_in_w"],
            "fbn8_dan_pam": fc["fbn8_dan_pam"], "fbn8_dan_ppl1": fc["fbn8_dan_ppl1"],
            "m17_pam_w": fc["m17_pam_w"], "m17_ppl1_w": fc["m17_ppl1_w"],
            "m17_fb_in_w": fc["m17_fb_in_w"], "fb_col_in_w": fc["fb_col_in_w"], "col_col_in_w": fc["col_col_in_w"],
            "col_p3_in_w": fc["col_p3_in_w"], "fb_p3_in_w": fc["fb_p3_in_w"], "p3_p3_in_w": fc["p3_p3_in_w"],
            "p3_dn6_in_w": fc["p3_dn6_in_w"], "p3_lal18_in_w": fc["p3_lal18_in_w"],
            "lal_dn_in_w": fc["lal_dn_in_w"], "lal_mb_in_w": fc["lal_mb_in_w"],
            "lal_in_in_w": fc["lal_in_in_w"], "lal_in_dn_w": fc["lal_in_dn_w"],
            "lal_rl_in": fc["lal_rl_in"].reshape(-1), "lal_dn_dn": fc["lal_dn_dn"].reshape(-1),
            "m17_pol": m17_pol,
        }

        i32_parts, f32_parts = [], []
        coff = np.zeros(len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES), dtype=np.int32)
        cur = 0
        for name in _COFF_I32_NAMES:
            arr = np.ascontiguousarray(i32_map[name], dtype=np.int32).reshape(-1)
            coff[_COFF_I32[name]] = cur
            i32_parts.append(arr)
            cur += len(arr)
        cur = 0
        for name in _COFF_F32_NAMES:
            arr = np.ascontiguousarray(f32_map[name], dtype=np.float32).reshape(-1)
            coff[_COFF_F32[name]] = cur
            f32_parts.append(arr)
            cur += len(arr)

        self.d_ci32 = torch.from_numpy(np.concatenate(i32_parts)).to(self.device)
        self.d_cf32 = torch.from_numpy(np.concatenate(f32_parts)).to(self.device)
        self.d_coff = torch.from_numpy(coff).to(self.device)

        B, C = self.B, self.chunk_frames
        self.d_fstate = torch.zeros((B, PURE_FSTATE_STRIDE), dtype=torch.float32, device=self.device)
        self.d_istate = torch.zeros((B, _ISTATE_STRIDE), dtype=torch.int32, device=self.device)
        self.d_dacc = torch.zeros((B, 7), dtype=torch.float64, device=self.device)
        self.d_spcnt = torch.zeros((B, _SPCNT_STRIDE), dtype=torch.int64, device=self.device)
        self.d_fcfg = torch.zeros((B, PURE_FCFG_STRIDE), dtype=torch.float32, device=self.device)
        self.d_icfg = torch.zeros((B, _ICFG_STRIDE), dtype=torch.int32, device=self.device)

        self._n_launches = (C + self.steps_per_launch - 1) // self.steps_per_launch
        self.d_launch_metas = [
            torch.tensor([0, C, i * self.steps_per_launch, self.steps_per_launch, 0, C, C], dtype=torch.int32, device=self.device)
            for i in range(self._n_launches)
        ]

        self._sh_cap_frames = 0
        self._sh_has_aud = False
        self._sh_kc_l = self._sh_kc_r = self._sh_aud = None
        self._sh_dn_cap_frames = 0
        self._sh_dn_has_ton = False
        self._sh_dn4 = self._sh_ton4 = None
        self._pa_cap_frames = 0
        self._pa_has_dn4 = self._pa_has_ton = False
        self._pa_dn4 = self._pa_ton4 = self._pa_out_ev = None
        self._dummy_ton4 = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        self._dummy_aud = torch.zeros((5, 6), dtype=torch.float32, device=self.device)

        self._kernel = _compile_pure_bio_cuda_kernel()
        self._graphs: dict[tuple[int, ...], torch.cuda.CUDAGraph] = {}
        self._graph_max_t_flat = -1
        self.d_targets = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((B, 1), dtype=torch.int32, device=self.device)

    def _ensure_targets(self, max_t_flat: int) -> None:
        max_t = max(int(max_t_flat), 1)
        if max_t <= self._graph_max_t_flat:
            return
        self.d_targets = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self._graph_max_t_flat = max_t
        self._graphs.clear()

    def _ensure_per_arm_out_and_dt(self, max_frames: int, *, need_dn4_per_arm: bool, need_ton4_per_arm: bool) -> None:
        nf = max(int(max_frames), 1)
        if (
            self._pa_cap_frames < nf
            or (need_dn4_per_arm and not self._pa_has_dn4)
            or (need_ton4_per_arm and not self._pa_has_ton)
            or self._pa_out_ev is None
        ):
            self._pa_dn4 = self._pa_ton4 = self._pa_out_ev = None
            self._graphs.clear()
            self._pa_out_ev = torch.empty((self.B, nf), dtype=torch.uint8, device=self.device)
            if need_dn4_per_arm:
                self._pa_dn4 = torch.empty((self.B, nf, 4), dtype=torch.float32, device=self.device)
                self._pa_ton4 = torch.empty((self.B, nf if need_ton4_per_arm else 1, 4), dtype=torch.float32, device=self.device)
            else:
                self._pa_dn4 = torch.empty((self.B, 1, 4), dtype=torch.float32, device=self.device)
                self._pa_ton4 = torch.empty((self.B, 1, 4), dtype=torch.float32, device=self.device)
            self._pa_cap_frames = nf
            self._pa_has_dn4 = bool(need_dn4_per_arm)
            self._pa_has_ton = bool(need_dn4_per_arm and need_ton4_per_arm)

    def _ensure_shared_kc_aud_buffers(self, max_frames: int, *, need_aud: bool) -> None:
        nf = max(int(max_frames), 1)
        if self._sh_cap_frames < nf or (need_aud and not self._sh_has_aud):
            self._sh_kc_l = self._sh_kc_r = self._sh_aud = None
            self._graphs.clear()
            self._sh_kc_l = torch.empty((nf, 147), dtype=torch.float32, device=self.device)
            self._sh_kc_r = torch.empty((nf, 148), dtype=torch.float32, device=self.device)
            self._sh_aud = torch.empty(((nf if need_aud else 1) * 5, 6), dtype=torch.float32, device=self.device)
            self._sh_cap_frames = nf
            self._sh_has_aud = bool(need_aud)

    def _ensure_shared_dn_ton_buffers(self, max_frames: int, *, need_ton4: bool) -> None:
        nf = max(int(max_frames), 1)
        if self._sh_dn_cap_frames < nf or (need_ton4 and not self._sh_dn_has_ton):
            self._sh_dn4 = self._sh_ton4 = None
            self._graphs.clear()
            self._sh_dn4 = torch.empty((nf, 4), dtype=torch.float32, device=self.device)
            self._sh_ton4 = torch.empty((nf if need_ton4 else 1, 4), dtype=torch.float32, device=self.device)
            self._sh_dn_cap_frames = nf
            self._sh_dn_has_ton = bool(need_ton4)

    def _get_or_capture_graph(
        self, d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out, *, shared_kc_aud: int, shared_dn_tonic: int
    ) -> torch.cuda.CUDAGraph:
        key = (
            d_kc_l.data_ptr(), d_kc_r.data_ptr(), d_dn4.data_ptr(), d_ton4.data_ptr(),
            d_aud.data_ptr(), d_out.data_ptr(), self.d_targets.data_ptr(), self.d_target_ln_end.data_ptr(),
            self._graph_max_t_flat, int(shared_kc_aud), int(shared_dn_tonic),
        )
        g = self._graphs.get(key)
        if g is not None:
            return g
        torch.cuda.synchronize(self.device)
        for meta in self.d_launch_metas:
            meta[0] = 0; meta[1] = 0
            self._kernel(
                grid=(self.B, 1, 1), block=(512, 1, 1),
                args=[
                    self.d_ci32, self.d_cf32, self.d_coff,
                    self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                    self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                    d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                    meta, self._graph_max_t_flat, int(shared_kc_aud), int(shared_dn_tonic),
                ],
            )
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for meta in self.d_launch_metas:
                self._kernel(
                    grid=(self.B, 1, 1), block=(512, 1, 1),
                    args=[
                        self.d_ci32, self.d_cf32, self.d_coff,
                        self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                        self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                        d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                        meta, self._graph_max_t_flat, int(shared_kc_aud), int(shared_dn_tonic),
                    ],
                )
        torch.cuda.synchronize(self.device)
        self._graphs[key] = g
        return g

    def _pack_episode_states(
        self,
        episodes: Sequence[dict[str, Any]],
        n_frames_list: list[int],
        has_ton4_list: list[bool],
        aud_active_list: list[bool],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        fc = self.fast_conn
        bconn, uconn, _dconn, _cconn = fc["connectomes"]
        em_l, eu_l = fc["edge_m_l"], fc["edge_u_l"]
        em_r, eu_r = fc["edge_m_r"], fc["edge_u_r"] - 147
        em_a, eu_a = fc["edge_m_a"], fc["edge_u_a"]

        fstate_h = np.zeros((self.B, PURE_FSTATE_STRIDE), dtype=np.float32)
        istate_h = np.zeros((self.B, _ISTATE_STRIDE), dtype=np.int32)
        dacc_h = np.zeros((self.B, 7), dtype=np.float64)
        dacc_h[:, _DACC_OFF["v_min_all"]] = 0.0
        dacc_h[:, _DACC_OFF["v_max_all"]] = -100.0
        fcfg_h = np.zeros((self.B, PURE_FCFG_STRIDE), dtype=np.float32)
        icfg_h = np.zeros((self.B, _ICFG_STRIDE), dtype=np.int32)

        t_match_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        t_flats, t_ln_ends = [], []

        for b, ep in enumerate(episodes):
            cfg = build_pure_bio_cfg(ep.get("cfg", PURE_BIO_L5_CFG))
            regime = ep.get("regime", "compartment_da")
            if regime not in ("compartment_da", "global_da"):
                raise ValueError(f"Unknown regime {regime!r}")
            is_global = regime == "global_da"
            training = bool(ep.get("training", True))
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            ablate_feco = bool(ep.get("ablate_feco", False))
            seed = int(ep["seed"])
            rng_seed = int(ep["rng_seed"])
            shaping_w5 = ep.get("shaping_windows_5", OD9_WINDOWS_5)
            shaping_u6 = ep.get("shaping_utility_6", OD9_UTILITY_6)
            ln_tail_w5 = ep.get("ln_tail_windows_5", None)
            sub_kc = int(cfg["kc_substeps_per_ms"]) if ep.get("kc_substeps_per_ms") is None else int(ep["kc_substeps_per_ms"])

            nf = n_frames_list[b]
            tpk = ep["targets_per_key"]
            ln_iv = ep.get("ln_intervals_per_key")
            tkey = (id(tpk), id(ln_iv))
            cached_t = t_match_cache.get(tkey)
            if cached_t is None:
                cached_t = _match_targets_ln_ends(tpk, ln_iv)
                t_match_cache[tkey] = cached_t
            tf, tln, t_st = cached_t
            t_flats.append(tf); t_ln_ends.append(tln)

            fcfg_base, icfg_b, ge_epg_b, ge_col_b = _pack_episode_fcfg_icfg(
                n_frames=nf, seed=seed, rng_seed=rng_seed, regime=regime, training=training,
                cfg=cfg, fast_conn=fc, visual_off=visual_off, audio_mode=audio_mode,
                audio_off=(audio_off or not aud_active_list[b]),
                shaping_windows_5=shaping_w5, shaping_utility_6=shaping_u6,
                ln_tail_windows_5=ln_tail_w5, has_tonic4=has_ton4_list[b],
                kc_substeps_per_ms=sub_kc, ablate_feco=ablate_feco, t_starts=t_st,
            )
            fcfg_h[b, :_FCFG_STRIDE] = fcfg_base
            icfg_h[b] = icfg_b

            # Resting DA & Dop1R2 occupancy for exact resting baseline gq_ref_d2
            n_dan_pool = int(cfg["n_dan_per_pool"])
            da_u0 = float(cfg["da_u0"])
            gamma_da_max = float(cfg["gamma_da_max_uM"])
            ddat_scale = float(cfg["ddat_scale"])
            ddat_vmax = float(cfg["ddat_vmax_uM_s"])
            ddat_km = float(cfg["ddat_km_uM"])
            ddat_kd = float(cfg["ddat_k_diff_s"])
            q_in_rest = float(n_dan_pool) * 2.0 * (gamma_da_max * da_u0)
            lam_lin = (ddat_scale * ddat_vmax / ddat_km) + ddat_kd
            c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
            ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"])
            n1 = float(MOLECULAR_PARAMS["n_d1"])
            ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
            g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
            g2_0 = c0_da / (c0_da + ec50_d2)

            tau_machrb = float(cfg.get("tau_machrb_ms", 150.0))
            tau_bk = float(cfg.get("tau_bk_dn_ms", 3.0))
            tau_occ = float(cfg.get("tau_ac_occ_ms", 400.0))
            rate_ltp = (float(cfg.get("gda_rate_ltp", 0.28)) if is_global else float(cfg.get("rate_ltp", 0.12))) if training else 0.0

            fcfg_h[b, _PB_FCFG_EXTRA["q_machrb_1ms"]] = np.float32(math.exp(-1.0 / tau_machrb))
            fcfg_h[b, _PB_FCFG_EXTRA["k_machrb_ca"]] = np.float32(float(cfg.get("k_machrb_ca", 0.80)))
            fcfg_h[b, _PB_FCFG_EXTRA["q_bk_dn_1ms"]] = np.float32(math.exp(-1.0 / tau_bk))
            fcfg_h[b, _PB_FCFG_EXTRA["dg_bk_dn_ns"]] = np.float32(float(cfg.get("dg_bk_dn_ns", 0.70)))
            fcfg_h[b, _PB_FCFG_EXTRA["rate_ltp"]] = np.float32(rate_ltp)
            fcfg_h[b, _PB_FCFG_EXTRA["q_occ_5ms"]] = np.float32(math.exp(-5.0 / tau_occ))
            fcfg_h[b, _PB_FCFG_EXTRA["a_occ_on_5ms"]] = np.float32(1.0 - math.exp(-5.0 / 15.0))
            fcfg_h[b, _PB_FCFG_EXTRA["gq_ref_d2"]] = np.float32(g2_0 + float(cfg.get("theta_d2", 0.03)))

            w_max = float(cfg["w_max"])
            n_aud = int(cfg["n_aud_relays"])
            w_init_frac = float(cfg.get("w_init_frac", 0.5))
            weights = init_pure_bio_weights(ep.get("init_state"), bconn, uconn, w_max, n_aud, w_init_frac=w_init_frac)

            fs_b = fstate_h[b]
            is_b = istate_h[b]
            e_l = float(fcfg_base[_FCFG_OFF["mbon_coba_coeffs"] + CC_E_L])
            m0a = float(fcfg_base[_FCFG_OFF["m0_a_el"]])
            h0a = float(fcfg_base[_FCFG_OFF["h0_a_el"]])
            m0c = float(fcfg_base[_FCFG_OFF["m0_ca_el"]])
            for k in ("v_vpn", "v_g", "v_gp"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = e_l
            fs_b[_FSTATE_OFF["m_ag"]:_FSTATE_OFF["m_ag"] + 295] = m0a
            fs_b[_FSTATE_OFF["h_ag"]:_FSTATE_OFF["h_ag"] + 295] = h0a
            fs_b[_FSTATE_OFF["m_cg"]:_FSTATE_OFF["m_cg"] + 295] = m0c
            for k in ("v_a", "v_ap"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 128] = e_l
            fs_b[_FSTATE_OFF["m_aa"]:_FSTATE_OFF["m_aa"] + 128] = m0a
            fs_b[_FSTATE_OFF["h_aa"]:_FSTATE_OFF["h_aa"] + 128] = h0a
            fs_b[_FSTATE_OFF["m_ca"]:_FSTATE_OFF["m_ca"] + 128] = m0c
            fs_b[_FSTATE_OFF["v_apl_mv"]:_FSTATE_OFF["v_apl_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_dpm_mv"]:_FSTATE_OFF["v_dpm_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_aud"]:_FSTATE_OFF["v_aud"] + _MAX_AUD_GPU] = e_l
            fs_b[_FSTATE_OFF["v_vdn"]:_FSTATE_OFF["v_vdn"] + 16] = e_l
            for k in ("vd_m17", "vs_m17"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 17] = e_l
            for k in ("vd_fbn6", "vs_fbn6"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 6] = e_l
            for k in ("vd_fb", "vs_fb"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_fb"]] = e_l
            for k in ("vd_col", "vs_col"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_col"]] = e_l
            for k in ("vd_p3", "vs_p3"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 24] = e_l
            for k in ("vd_in", "vs_in"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_in"]] = e_l
            for k in ("vd_dn", "vs_dn"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 4] = e_l
            fs_b[_FSTATE_OFF["m_a_dn"]:_FSTATE_OFF["m_a_dn"] + 4] = m0a
            fs_b[_FSTATE_OFF["h_a_dn"]:_FSTATE_OFF["h_a_dn"] + 4] = h0a
            fs_b[_FSTATE_OFF["ge_epg_p3_const"]:_FSTATE_OFF["ge_epg_p3_const"] + 24] = ge_epg_b
            fs_b[_FSTATE_OFF["ge_col_rest"]:_FSTATE_OFF["ge_col_rest"] + fc["n_col"]] = ge_col_b
            fs_b[_FSTATE_OFF["relay_st"] + 1] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 2] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 5] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 6] = e_l

            fs_b[_FSTATE_OFF["vd_dan"]:_FSTATE_OFF["vd_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["vs_dan"]:_FSTATE_OFF["vs_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["u_ves_dan"]:_FSTATE_OFF["u_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = da_u0
            fs_b[_FSTATE_OFF["x_ves_dan"]:_FSTATE_OFF["x_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = 1.0
            fs_b[_FSTATE_OFF["c_dan"]:_FSTATE_OFF["c_dan"] + 8] = c0_da
            fs_b[_FSTATE_OFF["d1_des_dan"]:_FSTATE_OFF["d1_des_dan"] + 8] = g1_0
            fs_b[_FSTATE_OFF["gq_dan"]:_FSTATE_OFF["gq_dan"] + 8] = g2_0
            fs_b[_FSTATE_OFF["nos_dan"]:_FSTATE_OFF["nos_dan"] + 8] = 2.0
            fs_b[_FSTATE_OFF["p_dn"]:_FSTATE_OFF["p_dn"] + 4] = 0.02

            vnc_st64, vnc_nk64, _ns, _nf, _ne = init_coba_vnc_state(4)
            fs_b[_FSTATE_OFF["vnc_st"]:_FSTATE_OFF["vnc_st"] + 4 * 28] = vnc_st64.astype(np.float32).reshape(-1)
            fs_b[_FSTATE_OFF["vnc_neck"]:_FSTATE_OFF["vnc_neck"] + 4 * _NECK_LEN_GPU] = vnc_nk64.astype(np.float32).reshape(-1)
            is_b[_ISTATE_OFF["last_up"]:_ISTATE_OFF["last_up"] + 4] = -1000
            is_b[_ISTATE_OFF["active_ln_end"]:_ISTATE_OFF["active_ln_end"] + 4] = -1

            # Pack ONLY single non-negative cholinergic weights into wpf/wps (wnf/wns strictly 0.0!)
            fs_b[_FSTATE_OFF["wpf_l"]:_FSTATE_OFF["wpf_l"] + _N_EL_GPU] = weights["wf_l"][em_l, eu_l].astype(np.float32)
            fs_b[_FSTATE_OFF["wps_l"]:_FSTATE_OFF["wps_l"] + _N_EL_GPU] = weights["ws_l"][em_l, eu_l].astype(np.float32)
            fs_b[_FSTATE_OFF["wpf_r"]:_FSTATE_OFF["wpf_r"] + _N_ER_GPU] = weights["wf_r"][em_r, eu_r].astype(np.float32)
            fs_b[_FSTATE_OFF["wps_r"]:_FSTATE_OFF["wps_r"] + _N_ER_GPU] = weights["ws_r"][em_r, eu_r].astype(np.float32)
            fs_b[_FSTATE_OFF["wpf_a"]:_FSTATE_OFF["wpf_a"] + _N_EA_GPU] = weights["wf_a"][em_a, eu_a].astype(np.float32)
            fs_b[_FSTATE_OFF["wps_a"]:_FSTATE_OFF["wps_a"] + _N_EA_GPU] = weights["ws_a"][em_a, eu_a].astype(np.float32)
            awf_17 = np.concatenate([weights["awf_l"], weights["awf_r"], weights["awf_a"]], axis=0).astype(np.float32).reshape(-1)
            aws_17 = np.concatenate([weights["aws_l"], weights["aws_r"], weights["aws_a"]], axis=0).astype(np.float32).reshape(-1)
            fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + len(awf_17)] = awf_17
            fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + len(aws_17)] = aws_17

        max_t_flat = max(max(len(x) for x in t_flats), 1)
        self._ensure_targets(max_t_flat)
        t_mat = np.zeros((self.B, self._graph_max_t_flat), dtype=np.int32)
        tln_mat = np.full((self.B, self._graph_max_t_flat), -1, dtype=np.int32)
        if len(t_match_cache) == 1:
            L = len(t_flats[0])
            if L > 0:
                t_mat[:, :L] = t_flats[0]; tln_mat[:, :L] = t_ln_ends[0]
        else:
            for b in range(self.B):
                L = len(t_flats[b])
                if L > 0:
                    t_mat[b, :L] = t_flats[b]; tln_mat[b, :L] = t_ln_ends[b]

        self.d_fstate.copy_(torch.from_numpy(fstate_h), non_blocking=False)
        self.d_istate.copy_(torch.from_numpy(istate_h), non_blocking=False)
        self.d_dacc.copy_(torch.from_numpy(dacc_h), non_blocking=False)
        self.d_spcnt.zero_()
        self.d_fcfg.copy_(torch.from_numpy(fcfg_h), non_blocking=False)
        self.d_icfg.copy_(torch.from_numpy(icfg_h), non_blocking=False)
        self.d_targets.copy_(torch.from_numpy(t_mat), non_blocking=False)
        self.d_target_ln_end.copy_(torch.from_numpy(tln_mat), non_blocking=False)
        return fcfg_h, icfg_h, max_t_flat

    def _unpack_results(
        self,
        episodes: Sequence[dict[str, Any]],
        n_frames_list: list[int],
        icfg_h: np.ndarray,
        ev_all: np.ndarray | None,
        replay_times: list[float],
        t_wall0: float,
        *,
        skip_scoring: bool,
    ) -> list[dict[str, Any]]:
        fc = self.fast_conn
        em_l, eu_l = fc["edge_m_l"], fc["edge_u_l"]
        em_r, eu_r = fc["edge_m_r"], fc["edge_u_r"] - 147
        em_a, eu_a = fc["edge_m_a"], fc["edge_u_a"]
        torch.cuda.synchronize(self.device)
        fstate_out = self.d_fstate.cpu().numpy()
        dacc_out = None if skip_scoring else self.d_dacc.cpu().numpy()
        spcnt_out = None if skip_scoring else self.d_spcnt.cpu().numpy()
        wall_tot = time.perf_counter() - t_wall0
        max_replay = round(max(replay_times), 4) if replay_times else 0.0

        def _scatter(shape: tuple[int, int], em: np.ndarray, eu: np.ndarray, vals: np.ndarray) -> np.ndarray:
            out = np.zeros(shape, dtype=np.float64)
            out[em, eu] = vals.astype(np.float64)
            return out

        results: list[dict[str, Any]] = []
        for b, ep in enumerate(episodes):
            cfg = build_pure_bio_cfg(ep.get("cfg", PURE_BIO_L5_CFG))
            nf = n_frames_list[b]
            dur = max(nf * 0.005, 1e-6)
            n_aud = int(cfg["n_aud_relays"])
            n_dan_pool = int(cfg["n_dan_per_pool"])
            min_rel = int(icfg_h[b, _ICFG_OFF["min_rel"]])

            if not skip_scoring and ev_all is not None:
                ev_b = ev_all[b, :nf]
                downs_list, ups_list = [], []
                for k in range(4):
                    dk = (np.flatnonzero(ev_b & (1 << k)) + 1) * 5
                    uk = (np.flatnonzero(ev_b & (1 << (4 + k))) + 1) * 5
                    verify_switch_events(dk, uk, min_rel)
                    downs_list.append(dk.astype(np.int64))
                    ups_list.append(uk.astype(np.int64))
                holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]
            else:
                downs_list = ups_list = None
                holds = [0.0, 0.0, 0.0, 0.0]

            fs_b = fstate_out[b]
            n_aw = 17 * n_aud
            awf_17 = fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + n_aw].reshape(17, n_aud).astype(np.float64)
            aws_17 = fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + n_aw].reshape(17, n_aud).astype(np.float64)
            state_out = dict(
                wf_l=_scatter((7, 147), em_l, eu_l, fs_b[_FSTATE_OFF["wpf_l"]:_FSTATE_OFF["wpf_l"] + _N_EL_GPU]),
                ws_l=_scatter((7, 147), em_l, eu_l, fs_b[_FSTATE_OFF["wps_l"]:_FSTATE_OFF["wps_l"] + _N_EL_GPU]),
                wf_r=_scatter((4, 148), em_r, eu_r, fs_b[_FSTATE_OFF["wpf_r"]:_FSTATE_OFF["wpf_r"] + _N_ER_GPU]),
                ws_r=_scatter((4, 148), em_r, eu_r, fs_b[_FSTATE_OFF["wps_r"]:_FSTATE_OFF["wps_r"] + _N_ER_GPU]),
                wf_a=_scatter((6, 128), em_a, eu_a, fs_b[_FSTATE_OFF["wpf_a"]:_FSTATE_OFF["wpf_a"] + _N_EA_GPU]),
                ws_a=_scatter((6, 128), em_a, eu_a, fs_b[_FSTATE_OFF["wps_a"]:_FSTATE_OFF["wps_a"] + _N_EA_GPU]),
                awf_l=awf_17[:7].copy(), aws_l=aws_17[:7].copy(),
                awf_r=awf_17[7:11].copy(), aws_r=aws_17[7:11].copy(),
                awf_a=awf_17[11:17].copy(), aws_a=aws_17[11:17].copy(),
            )
            diag = fs_b[_PB_FS_DIAG:_PB_FS_DIAG + 4]
            h17_max = float(np.max(np.abs(fs_b[_FSTATE_OFF["h17"]:_FSTATE_OFF["h17"] + 17])))
            pb_diag = dict(
                gi_from_kc_max=float(diag[0]),
                dop1r1_ltd_max_dw=float(diag[1]),
                dop1r2_ltp_min_dw=float(diag[2]),
                occ_gs_max=float(diag[3]),
                max_abs_h17=h17_max,
                w_min=float(min(float(np.min(v)) for v in state_out.values())),
            )

            row: dict[str, Any] = dict(
                engine="pure_bio_cuda_sram",
                batch_size=self.B,
                max_chunk_replay_s=max_replay,
                downs=downs_list,
                ups=ups_list,
                state=state_out,
                pure_bio_diag=pb_diag,
                wall_s=round(wall_tot, 4),
            )
            if not skip_scoring and spcnt_out is not None and dacc_out is not None:
                sp = spcnt_out[b]
                da = dacc_out[b]
                dn_sp = sp[_SPCNT_OFF["dn"]:_SPCNT_OFF["dn"] + 4]
                pam_sp = sp[_SPCNT_OFF["pam"]:_SPCNT_OFF["pam"] + 4]
                ppl1_sp = sp[_SPCNT_OFF["ppl1"]:_SPCNT_OFF["ppl1"] + 4]
                row.update(
                    kcgd_hz=float(sp[_SPCNT_OFF["kc_g"]] / (dur * 295.0)),
                    kcabp_hz=float(sp[_SPCNT_OFF["kc_a"]] / (dur * 128.0)),
                    aud_hz=float(sp[_SPCNT_OFF["aud"]] / (dur * n_aud)),
                    dn_hz=[float(x) for x in (dn_sp / dur)],
                    dan_pam_hz=[float(x) for x in (pam_sp / (dur * float(n_dan_pool)))],
                    dan_ppl1_hz=[float(x) for x in (ppl1_sp / (dur * float(n_dan_pool)))],
                    dan_pam_spikes=[int(x) for x in pam_sp],
                    dan_ppl1_spikes=[int(x) for x in ppl1_sp],
                    da_pam_mean_uM=float(da[_DACC_OFF["da_pam_acc"]] / max(nf, 1)),
                    da_ppl1_mean_uM=float(da[_DACC_OFF["da_ppl1_acc"]] / max(nf, 1)),
                    cgmp_mean=float(da[_DACC_OFF["cgmp_acc"]] / max(nf, 1)),
                    dpm_5ht_mean_lr=[float(da[_DACC_OFF["dpm_5ht_l"]] / max(nf, 1)), float(da[_DACC_OFF["dpm_5ht_r"]] / max(nf, 1))],
                    mean_hold_ms=holds,
                    v_min_mv=float(da[_DACC_OFF["v_min_all"]]),
                    v_max_mv=float(da[_DACC_OFF["v_max_all"]]),
                )
            results.append(row)
        return results

    def run_shared_gpu_tensors(
        self,
        episodes: Sequence[dict[str, Any]],
        *,
        d_kc_l: torch.Tensor,
        d_kc_r: torch.Tensor,
        d_aud: torch.Tensor | None,
        n_frames: int,
        dn4_per_arm: Sequence[np.ndarray] | np.ndarray | torch.Tensor | None = None,
        tonic4_per_arm: Sequence[np.ndarray | None] | np.ndarray | torch.Tensor | None = None,
        dn4_shared: np.ndarray | torch.Tensor | None = None,
        tonic4_shared: np.ndarray | torch.Tensor | None = None,
        skip_scoring: bool = False,
    ) -> list[dict[str, Any]]:
        t_wall0 = time.perf_counter()
        if len(episodes) != self.B:
            raise ValueError(f"Expected {self.B} episodes, got {len(episodes)}")
        nf = int(n_frames)
        n_frames_list = [nf] * self.B
        use_shared_dt = (dn4_shared is not None) and (tonic4_per_arm is None)

        has_ton4_list, aud_active_list = [], []
        for b, ep in enumerate(episodes):
            cfg = build_pure_bio_cfg(ep.get("cfg", PURE_BIO_L5_CFG))
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            audio_scale = float(cfg["audio_scale"])
            aud_active_list.append(
                not (visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"))
                and d_aud is not None
            )
            ton_av = (tonic4_shared is not None) if use_shared_dt else (
                (tonic4_per_arm is not None and (isinstance(tonic4_per_arm, (np.ndarray, torch.Tensor)) or tonic4_per_arm[b] is not None))
                or (tonic4_shared is not None)
            )
            has_ton4_list.append(bool(ton_av and not visual_off and (
                float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
                or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
                or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
            )))

        _fcfg_h, icfg_h, _max_t = self._pack_episode_states(episodes, n_frames_list, has_ton4_list, aud_active_list)
        need_tonic4 = any(has_ton4_list)
        d_aud_arg = d_aud if d_aud is not None else self._dummy_aud

        if use_shared_dt:
            self._ensure_per_arm_out_and_dt(nf, need_dn4_per_arm=False, need_ton4_per_arm=False)
            if isinstance(dn4_shared, torch.Tensor) and dn4_shared.device == self.device and dn4_shared.dtype == torch.float32 and dn4_shared.is_contiguous():
                d_dn4 = dn4_shared
            else:
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=need_tonic4)
                arr_d = np.ascontiguousarray(dn4_shared, dtype=np.float32).copy()
                self._sh_dn4[:nf].copy_(torch.from_numpy(arr_d), non_blocking=True)
                d_dn4 = self._sh_dn4
            if not need_tonic4:
                d_ton4 = self._dummy_ton4
            elif isinstance(tonic4_shared, torch.Tensor) and tonic4_shared.device == self.device and tonic4_shared.dtype == torch.float32 and tonic4_shared.is_contiguous():
                d_ton4 = tonic4_shared
            else:
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=True)
                arr_t = np.ascontiguousarray(tonic4_shared, dtype=np.float32).copy()
                self._sh_ton4[:nf].copy_(torch.from_numpy(arr_t), non_blocking=True)
                d_ton4 = self._sh_ton4
            shared_dn_tonic = 1
        else:
            self._ensure_per_arm_out_and_dt(nf, need_dn4_per_arm=True, need_ton4_per_arm=need_tonic4)
            if dn4_per_arm is None:
                arr_d = np.ascontiguousarray(dn4_shared, dtype=np.float32).copy()
                td_s = torch.from_numpy(arr_d).to(self.device, non_blocking=True)
                self._pa_dn4[:, :nf].copy_(td_s.unsqueeze(0).expand(self.B, nf, 4), non_blocking=True)
            else:
                t_cache: dict[int, torch.Tensor] = {}
                for b in range(self.B):
                    arr = dn4_per_arm[b]
                    td = t_cache.get(id(arr))
                    if td is None:
                        td = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32).copy()).to(self.device, non_blocking=True)
                        t_cache[id(arr)] = td
                    self._pa_dn4[b, :nf].copy_(td, non_blocking=True)
            if need_tonic4:
                if tonic4_per_arm is not None:
                    t_cache_t: dict[int, torch.Tensor] = {}
                    for b in range(self.B):
                        arr = tonic4_per_arm[b]
                        if arr is None:
                            continue
                        td = t_cache_t.get(id(arr))
                        if td is None:
                            td = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32).copy()).to(self.device, non_blocking=True)
                            t_cache_t[id(arr)] = td
                        self._pa_ton4[b, :nf].copy_(td, non_blocking=True)
                elif tonic4_shared is not None:
                    tt_s = torch.from_numpy(np.ascontiguousarray(tonic4_shared, dtype=np.float32).copy()).to(self.device, non_blocking=True)
                    self._pa_ton4[:, :nf].copy_(tt_s.unsqueeze(0).expand(self.B, nf, 4), non_blocking=True)
            d_dn4 = self._pa_dn4
            d_ton4 = self._pa_ton4
            shared_dn_tonic = 0

        cap_frames = self._pa_cap_frames
        graph = self._get_or_capture_graph(
            d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud_arg, self._pa_out_ev,
            shared_kc_aud=1, shared_dn_tonic=shared_dn_tonic,
        )
        C = self.chunk_frames
        replay_times: list[float] = []
        for f0 in range(0, nf, C):
            cur_len = min(C, nf - f0)
            for i, meta in enumerate(self.d_launch_metas):
                meta[0] = f0; meta[1] = cur_len
                meta[2] = i * self.steps_per_launch; meta[3] = self.steps_per_launch
                meta[4] = f0; meta[5] = cap_frames; meta[6] = cap_frames
            t_r0 = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize(self.device)
            replay_times.append(time.perf_counter() - t_r0)

        ev_all = None if skip_scoring else self._pa_out_ev[:, :nf].cpu().numpy()
        return self._unpack_results(episodes, n_frames_list, icfg_h, ev_all, replay_times, t_wall0, skip_scoring=skip_scoring)

    def run_shared_batch(
        self,
        episodes: Sequence[dict[str, Any]],
        *,
        kc_l: np.ndarray | torch.Tensor,
        kc_r: np.ndarray | torch.Tensor,
        aud_band: np.ndarray | torch.Tensor | None = None,
        dn4_per_arm=None,
        tonic4_per_arm=None,
        dn4_shared=None,
        tonic4_shared=None,
        skip_scoring: bool = False,
    ) -> list[dict[str, Any]]:
        nf = int(kc_l.shape[0])
        need_aud = aud_band is not None
        kl_res = isinstance(kc_l, torch.Tensor) and kc_l.device == self.device and kc_l.dtype == torch.float32 and kc_l.is_contiguous()
        kr_res = isinstance(kc_r, torch.Tensor) and kc_r.device == self.device and kc_r.dtype == torch.float32 and kc_r.is_contiguous()
        aud_res = isinstance(aud_band, torch.Tensor) and aud_band.device == self.device and aud_band.dtype == torch.float32 and aud_band.is_contiguous()
        if not (kl_res and kr_res) or (need_aud and not aud_res):
            self._ensure_shared_kc_aud_buffers(nf, need_aud=need_aud and not aud_res)
        if kl_res:
            d_kl = kc_l
        else:
            self._sh_kc_l[:nf].copy_(torch.from_numpy(np.ascontiguousarray(kc_l, dtype=np.float32).copy()), non_blocking=True)
            d_kl = self._sh_kc_l
        if kr_res:
            d_kr = kc_r
        else:
            self._sh_kc_r[:nf].copy_(torch.from_numpy(np.ascontiguousarray(kc_r, dtype=np.float32).copy()), non_blocking=True)
            d_kr = self._sh_kc_r
        if not need_aud:
            d_aud = None
        elif aud_res:
            d_aud = aud_band
        else:
            self._sh_aud[:nf * 5].copy_(torch.from_numpy(np.ascontiguousarray(aud_band, dtype=np.float32).copy()), non_blocking=True)
            d_aud = self._sh_aud
        return self.run_shared_gpu_tensors(
            episodes, d_kc_l=d_kl, d_kc_r=d_kr, d_aud=d_aud, n_frames=nf,
            dn4_per_arm=dn4_per_arm, tonic4_per_arm=tonic4_per_arm,
            dn4_shared=dn4_shared, tonic4_shared=tonic4_shared, skip_scoring=skip_scoring,
        )


# ---------------------------------------------------------------------------
# 3. Strict Pure-Bio Biophysical Verification Gates (Open-Loop & Closed-Loop)
# ---------------------------------------------------------------------------

_DA_LAM_F64: float = float(MOLECULAR_PARAMS["da_lam"])
_EC50_D1_F64: float = float(MOLECULAR_PARAMS["ec50_d1_uM"])
_EC50_D2_F64: float = float(MOLECULAR_PARAMS["ec50_d2_uM"])


@njit(cache=True)
def pure_bio_handler2019_synapse_sim(
    kc_spikes: np.ndarray,
    da_bursts_uM: np.ndarray,
    dt_s: float,
    w_init: float,
    c_da_init_uM: float,
    k_rut: float,
    k_ltd: float,
    k_ltp_d2: float,
    tau_ac_occ_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-synapse Handler et al. (2019) molecular ODE: Dop1R1 LTD + Dop1R2 LTP + occ_gs."""
    n = len(kc_spikes)
    dt_ms = dt_s * 1000.0
    q_ca = math.exp(-dt_ms / 50.0)
    k_ca = 0.35
    q_cam = math.exp(-dt_ms / 140.0)
    a_cam_on = 1.0 - math.exp(-dt_ms / 10.0)
    q_da = math.exp(-_DA_LAM_F64 * dt_s)
    ec50_d1 = _EC50_D1_F64
    ec50_d2 = _EC50_D2_F64
    q_des = math.exp(-dt_ms / 90.0)
    d1_des_frac = 0.92
    q_occ = math.exp(-dt_ms / tau_ac_occ_ms)
    a_occ_on = 1.0 - math.exp(-dt_ms / 15.0)
    q_gq_up = math.exp(-dt_s / 0.25)
    q_gq_dn = math.exp(-dt_s / 3.50)
    q_camp = math.exp(-dt_s / 0.35)
    k_basal_ac = 0.014
    theta_pka = 0.0025

    ca = 0.0; r_cam = 0.0; occ_gs = 0.0
    c_da = c_da_init_uM
    g_d1_0 = (c_da * c_da) / (c_da * c_da + ec50_d1 * ec50_d1) if c_da > 0.0 else 0.0
    d_d1 = g_d1_0
    g_d2_0 = c_da / (c_da + ec50_d2) if c_da > 0.0 else 0.0
    gq = g_d2_0
    gq_ref = g_d2_0 + 0.015
    camp = k_basal_ac * g_d1_0
    w = w_init

    w_hist = np.empty(n, dtype=np.float64)
    dw_ltd_hist = np.empty(n, dtype=np.float64)
    dw_ltp_hist = np.empty(n, dtype=np.float64)
    pka_hist = np.empty(n, dtype=np.float64)
    gq_exc_hist = np.empty(n, dtype=np.float64)
    occ_hist = np.empty(n, dtype=np.float64)

    for t in range(n):
        ca = q_ca * ca + kc_spikes[t]
        cacam = (ca * ca) / (ca * ca + k_ca * k_ca) if ca > 0.0 else 0.0
        avail = 1.0 - occ_gs
        if avail < 0.0:
            avail = 0.0
        target_cam = cacam * avail
        if target_cam > r_cam:
            r_cam = r_cam + a_cam_on * (target_cam - r_cam)
        else:
            r_cam = q_cam * r_cam + (1.0 - q_cam) * target_cam

        c_da = c_da * q_da + da_bursts_uM[t]
        g_d1 = (c_da * c_da) / (c_da * c_da + ec50_d1 * ec50_d1) if c_da > 0.0 else 0.0
        g_d2 = c_da / (c_da + ec50_d2) if c_da > 0.0 else 0.0
        gs_ph = g_d1 - d1_des_frac * d_d1
        if gs_ph < 0.0:
            gs_ph = 0.0
        d_d1 = q_des * d_d1 + (1.0 - q_des) * g_d1

        occ_drv = 3.5 * gs_ph * (1.0 - r_cam)
        if occ_drv > 1.0:
            occ_drv = 1.0
        if occ_drv > occ_gs:
            occ_gs = occ_gs + a_occ_on * (occ_drv - occ_gs)
        else:
            occ_gs = q_occ * occ_gs

        qg2 = q_gq_up if g_d2 > gq else q_gq_dn
        gq = qg2 * gq + (1.0 - qg2) * g_d2

        # Above-basal Rutabaga AC1 coincidence cAMP (dunce PDE4 buffers sub-threshold basal G_as-only cAMP)
        camp = q_camp * camp + (1.0 - q_camp) * (k_rut * r_cam * gs_ph)
        pka = camp - theta_pka
        if pka < 0.0:
            pka = 0.0

        gq_exc = gq - gq_ref
        if gq_exc < 0.0:
            gq_exc = 0.0

        # STRICT Handler et al. (2019): Dop1R1 -> strictly LTD (<=0), Dop1R2 -> strictly LTP (>=0)
        dw_ltd = -k_ltd * pka * w * dt_s
        dw_ltp = +k_ltp_d2 * cacam * gq_exc * (1.0 - w) * dt_s
        w = w + dw_ltd + dw_ltp
        if w < 0.0:
            w = 0.0
        elif w > 1.0:
            w = 1.0

        w_hist[t] = w
        dw_ltd_hist[t] = dw_ltd
        dw_ltp_hist[t] = dw_ltp
        pka_hist[t] = pka
        gq_exc_hist[t] = gq_exc
        occ_hist[t] = occ_gs

    return w_hist, dw_ltd_hist, dw_ltp_hist, pka_hist, gq_exc_hist, occ_hist


def verify_gate_handler2019_pairing_order(
    connectomes=None,
    fast_conn: dict | None = None,
    cfg: dict[str, Any] = PURE_BIO_L5_CFG,
) -> dict[str, Any]:
    """Gate P2: Open-loop + Closed-loop Handler et al. (2019) forward LTD / backward LTP + occ_gs."""
    dt_s = 0.001
    n = 8500
    c_rest = 0.030  # Resting tonic DA (~30 nM, matching spiking DAN rest)
    w0 = 0.45

    def _run_ol(kc_ms, da_ms, *, k_rut=1.5, k_ltd=4.5, k_ltp_d2=1.40):
        kc = np.zeros(n, dtype=np.float64)
        da = np.zeros(n, dtype=np.float64)
        for tm in kc_ms:
            kc[int(tm)] += 1.0
        for tm in da_ms:
            da[int(tm)] += 0.55
        return pure_bio_handler2019_synapse_sim(kc, da, dt_s, w0, c_rest, k_rut, k_ltd, k_ltp_d2, 400.0)

    kc_fwd = [300.0 + i * 2000.0 for i in range(4)]
    da_fwd = [t + 50.0 for t in kc_fwd]       # Forward (+50 ms): KC -> DA
    da_bwd = [300.0 + i * 2000.0 for i in range(4)]
    kc_bwd = [t + 150.0 for t in da_bwd]      # Backward (-150 ms): DA -> KC

    wf, ltf, lpf, pkf, _gqf, ocf = _run_ol(kc_fwd, da_fwd)
    wb, ltb, lpb, pkb, _gqb, ocb = _run_ol(kc_bwd, da_bwd)
    w_d1ko, _, _, _, _, _ = _run_ol(kc_fwd, da_fwd, k_rut=0.0)
    w_d2ko, _, _, _, _, _ = _run_ol(kc_bwd, da_bwd, k_ltp_d2=0.0)
    w_kc_only, _, _, pk_kc, _, _ = _run_ol(kc_fwd, [])

    dw_fwd = float(wf[-1] - w0)
    dw_bwd = float(wb[-1] - w0)
    dw_d1ko = float(w_d1ko[-1] - w0)
    dw_d2ko = float(w_d2ko[-1] - w0)
    dw_kc = float(w_kc_only[-1] - w0)
    max_dw_ltd_ol = float(max(ltf.max(), ltb.max()))
    min_dw_ltp_ol = float(min(lpf.min(), lpb.min()))
    occ_bwd_peak = float(ocb.max())
    pka_fwd_int = float(pkf.sum() * dt_s)
    pka_bwd_int = float(pkb.sum() * dt_s)

    # Closed-loop check on PureBioLevel5GPU (strictly active training episode)
    cl_ok = True
    cl_diag: dict[str, Any] = {"skipped_no_cuda": True}
    if torch.cuda.is_available():
        if connectomes is None:
            connectomes = load_v2_connectomes()
        if fast_conn is None:
            fast_conn = prepare_fast_connectomes(connectomes)
        rng = np.random.default_rng(201901)
        nf = 240
        kl = np.zeros((nf, 147), dtype=np.float32)
        kr = np.zeros((nf, 148), dtype=np.float32)
        d4 = np.full((nf, 4), 0.25, dtype=np.float32)
        t4 = np.zeros((nf, 4), dtype=np.float32)
        for f0, ln in ((15, 0), (55, 1), (95, 2), (135, 3), (175, 0)):
            d4[f0:f0 + 8, ln] = 0.0
            kl[f0:f0 + 8] = rng.random((8, 147), dtype=np.float32) * 0.45
            kr[f0:f0 + 8] = rng.random((8, 148), dtype=np.float32) * 0.45
        targets = [
            np.array([115], dtype=np.int64),
            np.array([315], dtype=np.int64),
            np.array([515], dtype=np.int64),
            np.array([715], dtype=np.int64),
        ]
        eng = PureBioLevel5GPU(1, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=nf)
        res = eng.run_shared_batch(
            [dict(targets_per_key=targets, seed=7201, rng_seed=7201, regime="compartment_da", training=True, cfg=cfg, audio_off=True)],
            kc_l=kl, kc_r=kr, dn4_shared=d4, tonic4_shared=t4,
        )[0]
        cl_diag = dict(res["pure_bio_diag"], skipped_no_cuda=False, dn_hz=res["dn_hz"])
        cl_ok = bool(
            cl_diag["gi_from_kc_max"] == 0.0
            and cl_diag["dop1r1_ltd_max_dw"] <= 0.0
            and cl_diag["dop1r2_ltp_min_dw"] >= 0.0
            and cl_diag["occ_gs_max"] > 0.0
            and cl_diag["w_min"] >= 0.0
            and cl_diag["max_abs_h17"] == 0.0
        )
        del eng
        torch.cuda.empty_cache()

    passed = bool(
        dw_fwd < -0.10
        and dw_bwd > 0.02
        and dw_d1ko > -0.01
        and dw_d2ko <= 0.0
        and abs(dw_kc) < 1e-9
        and max_dw_ltd_ol <= 0.0
        and min_dw_ltp_ol >= 0.0
        and occ_bwd_peak > 0.50
        and pka_fwd_int > 4.0 * max(pka_bwd_int, 1e-9)
        and cl_ok
    )
    return dict(
        passed=passed,
        open_loop=dict(
            forward_plus50ms_dw=round(dw_fwd, 5),
            backward_minus150ms_dw=round(dw_bwd, 5),
            dop1r1_rut_ko_fwd_dw=round(dw_d1ko, 5),
            dop1r2_ko_bwd_dw=round(dw_d2ko, 5),
            kc_alone_dw=round(dw_kc, 6),
            max_dw_ltd=max_dw_ltd_ol,
            min_dw_ltp=min_dw_ltp_ol,
            occ_gs_bwd_peak=round(occ_bwd_peak, 4),
            fwd_to_bwd_pka_ratio=round(pka_fwd_int / max(pka_bwd_int, 1e-9), 2),
        ),
        closed_loop=cl_diag,
    )


def verify_gate_dales_law_kc_mbon(
    connectomes=None,
    fast_conn: dict | None = None,
    cfg: dict[str, Any] = PURE_BIO_L5_CFG,
) -> dict[str, Any]:
    """Gate P1: Strict Dale's Law (`gi_from_kc == 0.0`, single `w >= 0`) & FlyWire downstream valence opposition."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)
    bconn, uconn, _, _ = connectomes

    # Verify valence opposition directly via real FlyWire MBON downstream NTs on PureBioLevel5GPU:
    # Depressing avoid MBONs (MBON05/MBON32 -> w=0) MUST increase DN0/DN3 rate vs w=w_max;
    # Depressing approach MBONs (MBON35/MBON27 -> w=0) MUST decrease DN1/DN2 rate vs w=w_max!
    rng = np.random.default_rng(30301)
    nf = 200
    kl = rng.random((nf, 147), dtype=np.float32) * 0.40
    kr = rng.random((nf, 148), dtype=np.float32) * 0.40
    d4 = np.full((nf, 4), 0.20, dtype=np.float32)
    for f0 in range(10, nf, 25):
        d4[f0:f0 + 6, :] = 0.0
    t4 = np.zeros((nf, 4), dtype=np.float32)
    targets = [np.empty(0, dtype=np.int64) for _ in range(4)]

    w_max = float(cfg["w_max"])
    # State A: High approach (pol>0 -> w_max), Depressed avoid (pol<0 -> 0.0)
    st_press = init_pure_bio_weights(None, bconn, uconn, w_max=w_max, w_init_frac=0.0)
    # State B: Depressed approach (pol>0 -> 0.0), High avoid (pol<0 -> w_max)
    st_supp = init_pure_bio_weights(None, bconn, uconn, w_max=w_max, w_init_frac=0.0)
    for m in range(7):
        if LEFT_MBON_POL[m] > 0:
            st_press["wf_l"][m] = w_max * bconn["bin_l"][m]
            st_press["ws_l"][m] = w_max * bconn["bin_l"][m]
        else:
            st_supp["wf_l"][m] = w_max * bconn["bin_l"][m]
            st_supp["ws_l"][m] = w_max * bconn["bin_l"][m]
    for r in range(4):
        if RIGHT_MBON_POL[r] > 0:
            st_press["wf_r"][r] = w_max * bconn["bin_r"][r]
            st_press["ws_r"][r] = w_max * bconn["bin_r"][r]
        else:
            st_supp["wf_r"][r] = w_max * bconn["bin_r"][r]
            st_supp["ws_r"][r] = w_max * bconn["bin_r"][r]
    for a in range(6):
        if AB_MBON_POL[a] > 0:
            st_press["wf_a"][a] = w_max * uconn["bin_ab"][a]
            st_press["ws_a"][a] = w_max * uconn["bin_ab"][a]
        else:
            st_supp["wf_a"][a] = w_max * uconn["bin_ab"][a]
            st_supp["ws_a"][a] = w_max * uconn["bin_ab"][a]

    eng = PureBioLevel5GPU(2, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=nf)
    res_p, res_s = eng.run_shared_batch(
        [
            dict(targets_per_key=targets, seed=7201, rng_seed=7201, regime="compartment_da", training=False, init_state=st_press, cfg=cfg, audio_off=True),
            dict(targets_per_key=targets, seed=7201, rng_seed=7201, regime="compartment_da", training=False, init_state=st_supp, cfg=cfg, audio_off=True),
        ],
        kc_l=kl, kc_r=kr, dn4_shared=d4, tonic4_shared=t4,
    )
    del eng
    torch.cuda.empty_cache()

    dn_press = res_p["dn_hz"]
    dn_supp = res_s["dn_hz"]
    all_4_dn_higher = all(dn_press[k] > dn_supp[k] for k in range(4))
    gi_zero = (res_p["pure_bio_diag"]["gi_from_kc_max"] == 0.0 and res_s["pure_bio_diag"]["gi_from_kc_max"] == 0.0)
    w_nonneg = (res_p["pure_bio_diag"]["w_min"] >= 0.0 and res_s["pure_bio_diag"]["w_min"] >= 0.0)
    h17_zero = (res_p["pure_bio_diag"]["max_abs_h17"] == 0.0 and res_s["pure_bio_diag"]["max_abs_h17"] == 0.0)

    passed = bool(gi_zero and w_nonneg and h17_zero and all_4_dn_higher)
    return dict(
        passed=passed,
        gi_from_kc_max=max(res_p["pure_bio_diag"]["gi_from_kc_max"], res_s["pure_bio_diag"]["gi_from_kc_max"]),
        w_min=min(res_p["pure_bio_diag"]["w_min"], res_s["pure_bio_diag"]["w_min"]),
        max_abs_h17=max(res_p["pure_bio_diag"]["max_abs_h17"], res_s["pure_bio_diag"]["max_abs_h17"]),
        dn_hz_approach_high_avoid_depressed=[round(x, 2) for x in dn_press],
        dn_hz_approach_depressed_avoid_high=[round(x, 2) for x in dn_supp],
        all_4_dn_valence_opposition=all_4_dn_higher,
    )


def verify_gate_machrb_kc_kc(uconn: dict | None = None, cfg: dict[str, Any] = PURE_BIO_L5_CFG) -> dict[str, Any]:
    """Gate P3: Inhibitory mAChR-B KC<->KC (Manoim et al. 2022) hyperpolarizes, suppresses Ca2+, sharpens sparsity."""
    if uconn is None:
        _, uconn, _, _ = load_v2_connectomes()
    conn = prepare_ion_gap_connectome(uconn)
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    ))
    e_l = float(kc_coeffs[KC_E_L])

    # 1. Direct polarity probe: drive presynaptic KC hub (zero APL, zero DPM, zero gap) -> postsynaptic KCs MUST hyperpolarize!
    kcgd_mat = conn["kcgd_to_kcgd"]
    out_deg = (kcgd_mat > 0).sum(axis=1)
    src = int(np.argmax(out_deg))
    targets_post = np.flatnonzero(kcgd_mat[src] > 0)
    assert len(targets_post) > 0

    def _run_polarity(g_kc_kc_val: float, g_gap_val: float, g_src_drive: float = 2.5, probe_ca: bool = True):
        v_g = np.full(295, e_l, dtype=np.float64); v_gp = v_g.copy()
        r_g = np.zeros(295, dtype=np.float64); sf_g = np.zeros(295, dtype=np.float64)
        s_g = np.zeros(295, dtype=np.float64); m_ag = np.zeros(295, dtype=np.float64)
        h_ag = np.ones(295, dtype=np.float64); m_cg = np.zeros(295, dtype=np.float64)
        ca_g = np.zeros(295, dtype=np.float64); g_exc_g = np.zeros(295, dtype=np.float64)
        buf_g = np.zeros(295, dtype=np.float64)
        v_a = np.full(128, e_l, dtype=np.float64); v_ap = v_a.copy()
        r_a = np.zeros(128, dtype=np.float64); sf_a = np.zeros(128, dtype=np.float64)
        s_a = np.zeros(128, dtype=np.float64); m_aa = np.zeros(128, dtype=np.float64)
        h_aa = np.ones(128, dtype=np.float64); m_ca = np.zeros(128, dtype=np.float64)
        ca_a = np.zeros(128, dtype=np.float64); g_drv_a = np.zeros(128, dtype=np.float64)
        buf_a = np.zeros(128, dtype=np.float64)
        s_apl = np.zeros(2, dtype=np.float64); v_apl = np.full(2, e_l, dtype=np.float64)
        v_dpm_mv = np.full(2, e_l, dtype=np.float64); v_dpm = np.zeros(2, dtype=np.float64)
        s_dpm_g = np.zeros(2, dtype=np.float64); dpm_5 = np.zeros(2, dtype=np.float64)
        kc_no_apl = kc_coeffs.copy()
        kc_no_apl[KC_G_APL_MAX] = 0.0  # g_apl_max = 0 to isolate pure KC<->KC interaction
        qm_ca = math.exp(-1.0 / 1.0); q_ca = math.exp(-1.0 / 50.0)
        q_dm = math.exp(-1.0 / 25.0); q_dg = math.exp(-1.0 / 150.0); q_ht = math.exp(-0.001 / 2.0)

        g_exc_g[src] = g_src_drive
        buf_t0 = 0.0; buf_t150 = 0.0; dv_post = 0.0; ca_post_tgt = 0.0
        for step in range(360):
            if step == 100:
                g_exc_g[src] = 0.0
                if probe_ca:
                    g_exc_g[targets_post[0]] = 2.5
            elif step == 105:
                g_exc_g[targets_post[0]] = 0.0
            unified_423kc_ion_gap_step_1ms(
                v_g, v_gp, r_g, sf_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g,
                v_a, v_ap, r_a, sf_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a,
                s_apl, v_apl, v_dpm_mv, v_dpm, s_dpm_g, dpm_5,
                conn["kcgd_indptr"], conn["kcgd_indices"], conn["kcgd_w"],
                conn["kcabp_indptr"], conn["kcabp_indices"], conn["kcabp_w"],
                conn["gap_kcgd_indptr"], conn["gap_kcgd_indices"], conn["gap_kcgd_w"],
                conn["gap_kcabp_indptr"], conn["gap_kcabp_indices"], conn["gap_kcabp_w"],
                conn["kcgd_to_dpm_w"], conn["dpm_to_kcgd_w"], conn["kcabp_to_dpm_w"], conn["dpm_to_kcabp_w"],
                g_kc_kc_val, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                g_gap_val, 0.0, 0.0,
                0.0, 1.0 / 20.0, 1.0, 0.0, 1.0 / 25.0, 1.0,
                0.0, -40.0, 8.0, 0.5, -65.0, 6.0, 0.95,
                1.0, -18.0, 6.0, qm_ca, 80.0, 15.0, 1.0 / 34.4273,
                1, 1.0, math.exp(-1.0 / 120.0), q_ca, q_dm, q_dg, q_ht,
                kc_no_apl, buf_g, buf_a,
            )
            if step == 99:
                dv_post = float(np.mean(v_g[targets_post] - e_l))
            if step == 105:
                ca_post_tgt = float(ca_g[targets_post[0]])
            if step == 200:
                buf_t0 = float(np.mean(buf_g[targets_post]))
            if step == 350:
                buf_t150 = float(np.mean(buf_g[targets_post]))
        return dv_post, ca_post_tgt, buf_t0, buf_t150

    dv_machrb, ca_intact, b0, b150 = _run_polarity(0.50, 0.0, g_src_drive=2.5, probe_ca=True)
    dv_ko, ca_ko, _, _ = _run_polarity(0.0, 0.0, g_src_drive=2.5, probe_ca=True)
    # Subthreshold depolarization on src (0.18 nS -> V_src ~ -46.5 mV > -55 mV) isolates pure ohmic Inx5/6 depolarization
    dv_gap, _, _, _ = _run_polarity(0.0, 0.025, g_src_drive=0.18, probe_ca=False)
    decay_ratio = b150 / max(b0, 1e-12)  # pure passive decay over 150 ms == exp(-1) = 0.3679!

    # 2. Full 423-KC stability & sparsity sharpening check on Seed 7201
    g4_on = verify_gate_423kc_ion_gap_stability(conn, dict(DEFAULT_ION_GAP_CFG, g_kc_kc_ns=0.08, g_kcabp_rec_ns=0.04))
    g4_off = verify_gate_423kc_ion_gap_stability(conn, dict(DEFAULT_ION_GAP_CFG, g_kc_kc_ns=0.0, g_kcabp_rec_ns=0.0))

    passed = bool(
        dv_machrb < -0.05                    # Chemical mAChR-B strictly hyperpolarizes postsynaptic KCs!
        and abs(dv_ko) < 1e-9                # KO = 0 mV
        and dv_gap > 0.01                    # Electrical Inx5/Inx6 gap junctions strictly depolarize!
        and ca_intact < ca_ko                # Lateral mAChR-B suppresses axonal Ca2+ influx!
        and 0.30 <= decay_ratio <= 0.55      # Slow tau_machrb ~ 150 ms decay kinetics!
        and g4_on["passed"] is True
        and g4_on["kc423_mean_hz"] <= g4_off["kc423_mean_hz"]
        and g4_on["decode_423_combined"] >= 0.98
        and g4_on["post_stimulus_silence_spikes"] == 0
    )
    return dict(
        passed=passed,
        dv_machrb_chem_mv=round(dv_machrb, 5),
        dv_chem_ko_mv=round(dv_ko, 6),
        dv_inx56_gap_mv=round(dv_gap, 5),
        ca_post_machrb_intact=round(ca_intact, 5),
        ca_post_machrb_ko=round(ca_ko, 5),
        machrb_150ms_decay_ratio=round(decay_ratio, 4),
        kc423_hz_machrb_on=g4_on["kc423_mean_hz"],
        kc423_hz_machrb_off=g4_off["kc423_mean_hz"],
        decode_423_machrb_on=g4_on["decode_423_combined"],
        post_stimulus_silence_spikes=g4_on["post_stimulus_silence_spikes"],
    )


@njit(cache=True)
def _probe_split_bk_dsk_dn(cc: np.ndarray, g_exc_ns: float, g_s_exc_ns: float, dg_bk_ns: float, tau_bk_ms: float, dg_dsk_ns: float, n_ms: int = 200):
    """Single-DN COBA-2C probe with split slowpoke BK fAHP (3 ms) + dSK mAHP (25 ms)."""
    icd = cc[CC_INV_CD]; ics = cc[CC_INV_CS]; gld = cc[CC_GLD]; gls = cc[CC_GLS]; gc = cc[CC_GC]
    ee = cc[CC_E_EXC]; ei = cc[CC_E_INH]; el = cc[CC_E_L]; ek = cc[CC_E_K]
    vth = cc[CC_V_TH]; vrst = cc[CC_V_RESET]; ref_st = int(cc[CC_REF_STEPS])
    q_dsk = cc[CC_Q_AHP]; q_bk = math.exp(-1.0 / tau_bk_ms)

    vd = el; vs = el; g_dsk = 0.0; g_bk = 0.0; rf = 0
    sp_times = np.empty(n_ms, dtype=np.int64)
    n_sp = 0; vmin = 0.0; vmax = -100.0
    for t in range(n_ms):
        g_dsk *= q_dsk
        g_bk *= q_bk
        if rf > 0:
            vs = vrst; rf -= 1
            gd = gld + g_exc_ns + gc
            vinf = (gld * el + g_exc_ns * ee + gc * vrst) / gd
            vd = vinf + (vd - vinf) * math.exp(-icd * gd)
        else:
            gd = gld + g_exc_ns + gc
            idt = gld * el + g_exc_ns * ee
            g_tot_k = g_dsk + g_bk
            gs = gls + g_s_exc_ns + g_tot_k + gc
            ist = gls * el + g_s_exc_ns * ee + g_tot_k * ek
            a11 = 1.0 + icd * gd; a12 = -icd * gc
            a21 = -ics * gc; a22 = 1.0 + ics * gs
            det = a11 * a22 - a12 * a21
            rhs_d = vd + icd * idt; rhs_s = vs + ics * ist
            vd = (a22 * rhs_d - a12 * rhs_s) / det
            vs = (-a21 * rhs_d + a11 * rhs_s) / det
            if vs >= vth:
                vs = vrst; rf = ref_st
                g_dsk += dg_dsk_ns; g_bk += dg_bk_ns
                sp_times[n_sp] = t; n_sp += 1
        if vd < vmin: vmin = vd
        if vs < vmin: vmin = vs
        if vd > vmax: vmax = vd
        if vs > vmax: vmax = vs
    return sp_times[:n_sp], vmin, vmax


def verify_gate_split_bk_dsk_ahp(cfg: dict[str, Any] = PURE_BIO_L5_CFG) -> dict[str, Any]:
    """Gate P4: Split slowpoke BK fAHP (`tau_bk = 3.0 ms`) + dSK mAHP (`tau_dsk = 25.0 ms`) on DNs."""
    tau_bk = float(cfg["tau_bk_dn_ms"])
    tau_dsk = float(cfg["tau_ahp_dn_ms"])
    dg_bk = float(cfg["dg_bk_dn_ns"])
    dg_dsk = float(cfg["dg_ahp_dn_ns"])

    # Exact decay kinetics check
    bk_3ms_ratio = math.exp(-3.0 / tau_bk)
    dsk_25ms_ratio = math.exp(-25.0 / tau_dsk)
    bk_25ms_ratio = math.exp(-25.0 / tau_bk)

    # Functional separation probes:
    #   (a) Fast somatic-burst doublet probe (ref=1 ms, g_s=0.90 nS): slowpoke BK (tau=3 ms) lengthens immediate first ISI
    #   (b) Moderate sustained dendritic drive (2.2 nS, 200 ms): medium dSK (tau=25 ms) regulates sustained firing rate
    p_dsk = dict(COBA_2C_PARAMS, tau_ahp_ms=tau_dsk)
    cc_fast = pack_coba_2c_coeffs(p_dsk, dg_ahp_ns=dg_dsk, ref_steps=1)
    cc_wt = pack_coba_2c_coeffs(p_dsk, dg_ahp_ns=dg_dsk, ref_steps=2)
    cc_dsk_ko = pack_coba_2c_coeffs(p_dsk, dg_ahp_ns=0.0, ref_steps=2)
    sp_hi_wt, vmin, vmax = _probe_split_bk_dsk_dn(cc_fast, 0.0, 0.90, dg_bk, tau_bk, dg_dsk, n_ms=60)
    sp_hi_bk_ko, _, _ = _probe_split_bk_dsk_dn(cc_fast, 0.0, 0.90, 0.0, tau_bk, dg_dsk, n_ms=60)
    sp_wt, _, _ = _probe_split_bk_dsk_dn(cc_wt, 2.2, 0.0, dg_bk, tau_bk, dg_dsk, n_ms=200)
    sp_bk_ko, _, _ = _probe_split_bk_dsk_dn(cc_wt, 2.2, 0.0, 0.0, tau_bk, dg_dsk, n_ms=200)
    sp_dsk_ko, _, _ = _probe_split_bk_dsk_dn(cc_dsk_ko, 2.2, 0.0, dg_bk, tau_bk, 0.0, n_ms=200)

    isi1_wt = int(sp_hi_wt[1] - sp_hi_wt[0]) if len(sp_hi_wt) >= 2 else 999
    isi1_bk_ko = int(sp_hi_bk_ko[1] - sp_hi_bk_ko[0]) if len(sp_hi_bk_ko) >= 2 else 999

    passed = bool(
        abs(tau_bk - 3.0) < 1e-9
        and abs(tau_dsk - 25.0) < 1e-9
        and abs(bk_3ms_ratio - math.exp(-1.0)) < 1e-6
        and abs(dsk_25ms_ratio - math.exp(-1.0)) < 1e-6
        and bk_25ms_ratio < 0.001
        and isi1_wt > isi1_bk_ko             # BK fAHP lengthens immediate first ISI (prevents rapid doublets)
        and len(sp_dsk_ko) > len(sp_wt)      # dSK mAHP regulates sustained 200 ms rate
        and len(sp_bk_ko) >= len(sp_wt)
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        tau_bk_ms=tau_bk,
        tau_dsk_ms=tau_dsk,
        dg_bk_dn_ns=dg_bk,
        dg_dsk_dn_ns=dg_dsk,
        bk_3ms_ratio=round(bk_3ms_ratio, 5),
        dsk_25ms_ratio=round(dsk_25ms_ratio, 5),
        first_isi_wt_ms=isi1_wt,
        first_isi_bk_ko_ms=isi1_bk_ko,
        spikes_200ms_wt=int(len(sp_wt)),
        spikes_200ms_bk_ko=int(len(sp_bk_ko)),
        spikes_200ms_dsk_ko=int(len(sp_dsk_ko)),
        v_bounds_mv=[round(float(vmin), 3), round(float(vmax), 3)],
    )


def verify_gate_pure_bio_zero_spontaneous(
    connectomes=None,
    fast_conn: dict | None = None,
    cfg: dict[str, Any] = PURE_BIO_L5_CFG,
    weights: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Gate P5: Strictly `0 / 0 / 0` presses on 5 s Blank, Steady, and Slow-Ramp screens in Pure-Bio Level 5."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)
    nf = 1000  # 5.0 s at 200 Hz
    kl_zero = np.zeros((nf, 147), dtype=np.float32)
    kr_zero = np.zeros((nf, 148), dtype=np.float32)

    # 1. Blank (all zeros)
    d4_blank = np.zeros((nf, 4), dtype=np.float32)
    t4_blank = np.zeros((nf, 4), dtype=np.float32)
    # 2. Steady uniform illumination (constant dn4=0.5, tonic4=0.0)
    d4_steady = np.full((nf, 4), 0.5, dtype=np.float32)
    t4_steady = np.zeros((nf, 4), dtype=np.float32)
    # 3. Slow brightness ramp (0.0 -> 0.5 linearly over 5 s, no note crossing)
    d4_ramp = np.repeat(np.linspace(0.0, 0.5, nf, dtype=np.float32)[:, None], 4, axis=1)
    t4_ramp = np.zeros((nf, 4), dtype=np.float32)

    targets = [np.empty(0, dtype=np.int64) for _ in range(4)]
    eng = PureBioLevel5GPU(3, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=nf)
    res_list = eng.run_shared_batch(
        [
            dict(targets_per_key=targets, seed=7201, rng_seed=9101, regime="compartment_da", training=False, init_state=weights, cfg=cfg, audio_off=True),
            dict(targets_per_key=targets, seed=7201, rng_seed=9102, regime="compartment_da", training=False, init_state=weights, cfg=cfg, audio_off=True),
            dict(targets_per_key=targets, seed=7201, rng_seed=9103, regime="compartment_da", training=False, init_state=weights, cfg=cfg, audio_off=True),
        ],
        kc_l=kl_zero, kc_r=kr_zero,
        dn4_per_arm=[d4_blank, d4_steady, d4_ramp],
        tonic4_per_arm=[t4_blank, t4_steady, t4_ramp],
    )
    del eng
    torch.cuda.empty_cache()

    blank_downs = int(sum(len(d) for d in res_list[0]["downs"]))
    steady_downs = int(sum(len(d) for d in res_list[1]["downs"]))
    ramp_downs = int(sum(len(d) for d in res_list[2]["downs"]))
    vmin = min(r["v_min_mv"] for r in res_list)
    vmax = max(r["v_max_mv"] for r in res_list)
    gi_max = max(r["pure_bio_diag"]["gi_from_kc_max"] for r in res_list)

    passed = bool(
        blank_downs == 0
        and steady_downs == 0
        and ramp_downs == 0
        and gi_max == 0.0
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
    )
    return dict(
        passed=passed,
        blank_5s_downs=blank_downs,
        steady_5s_downs=steady_downs,
        ramp_5s_downs=ramp_downs,
        gi_from_kc_max=gi_max,
        v_bounds_mv=[round(float(vmin), 3), round(float(vmax), 3)],
    )


def verify_gate_pure_bio_global_da_invariance(
    connectomes=None,
    fast_conn: dict | None = None,
    cfg: dict[str, Any] = PURE_BIO_L5_CFG,
) -> dict[str, Any]:
    """Gate P6: Pure 1-channel `global_da` invariance (single PAM/PPL1 pool, zero h17, strict Dale's Law)."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)
    rng = np.random.default_rng(40402)
    nf = 240
    kl = np.zeros((nf, 147), dtype=np.float32)
    kr = np.zeros((nf, 148), dtype=np.float32)
    d4 = np.full((nf, 4), 0.25, dtype=np.float32)
    t4 = np.zeros((nf, 4), dtype=np.float32)
    for f0, ln in ((15, 0), (50, 1), (85, 2), (120, 3), (155, 0), (190, 2)):
        d4[f0:f0 + 8, ln] = 0.0
        kl[f0:f0 + 8] = rng.random((8, 147), dtype=np.float32) * 0.45
        kr[f0:f0 + 8] = rng.random((8, 148), dtype=np.float32) * 0.45
    targets = [
        np.array([115], dtype=np.int64),
        np.array([290, 500], dtype=np.int64),
        np.array([990], dtype=np.int64),
        np.array([640], dtype=np.int64),
    ]
    eng = PureBioLevel5GPU(1, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=nf)
    res = eng.run_shared_batch(
        [dict(targets_per_key=targets, seed=7201, rng_seed=7201, regime="global_da", training=True, cfg=cfg, audio_off=True)],
        kc_l=kl, kc_r=kr, dn4_shared=d4, tonic4_shared=t4,
    )[0]
    del eng
    torch.cuda.empty_cache()

    pam_sp = res["dan_pam_spikes"]
    ppl1_sp = res["dan_ppl1_spikes"]
    diag = res["pure_bio_diag"]
    single_pool_ok = bool(pam_sp[0] > 0 and ppl1_sp[0] > 0 and sum(pam_sp[1:]) == 0 and sum(ppl1_sp[1:]) == 0)
    passed = bool(
        single_pool_ok
        and diag["gi_from_kc_max"] == 0.0
        and diag["max_abs_h17"] == 0.0
        and diag["dop1r1_ltd_max_dw"] <= 0.0
        and diag["dop1r2_ltp_min_dw"] >= 0.0
        and diag["w_min"] >= 0.0
    )
    return dict(
        passed=passed,
        pam_spikes=pam_sp,
        ppl1_spikes=ppl1_sp,
        single_pool_only=single_pool_ok,
        pure_bio_diag=diag,
    )


def verify_all_pure_bio_gates(
    connectomes=None,
    fast_conn: dict | None = None,
    cfg: dict[str, Any] = PURE_BIO_L5_CFG,
    weights: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run all Pure-Bio biophysical verification gates (P0-2, P0-3, P1-4, P1-5, dDAT/NO, 0/0/0)."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)
    _bconn, uconn, dconn, _cconn = connectomes
    conn_ig = prepare_ion_gap_connectome(uconn)

    g_p1 = verify_gate_dales_law_kc_mbon(connectomes, fast_conn, cfg)
    g_p2 = verify_gate_handler2019_pairing_order(connectomes, fast_conn, cfg)
    g_p3 = verify_gate_machrb_kc_kc(uconn, cfg)
    g_p4 = verify_gate_split_bk_dsk_ahp(cfg)
    g_p5 = verify_gate_pure_bio_zero_spontaneous(connectomes, fast_conn, cfg, weights=weights)
    g_p6 = verify_gate_pure_bio_global_da_invariance(connectomes, fast_conn, cfg)
    g_gap = verify_gate_gap_junctions(conn_ig, DEFAULT_ION_GAP_CFG)
    g_shal = verify_gate_shaker_ia(DEFAULT_ION_GAP_CFG)
    g_cac = verify_gate_cacophony_ca(DEFAULT_ION_GAP_CFG)
    g_dan = verify_dan_no_gates(dconn)

    gates = {
        "P1_dales_law_kc_mbon": bool(g_p1["passed"]),
        "P2_handler2019_pairing_order": bool(g_p2["passed"]),
        "P3_machrb_inhibitory_kc_kc": bool(g_p3["passed"]),
        "P4_split_bk_3ms_dsk_25ms_ahp": bool(g_p4["passed"]),
        "P5_zero_spontaneous_blank_steady_ramp": bool(g_p5["passed"]),
        "P6_global_da_single_pool_invariance": bool(g_p6["passed"]),
        "B1_inx56_inx67_gap_junctions": bool(g_gap["passed"]),
        "B2_somatic_shal_kv4_ia": bool(g_shal["passed"]),
        "B3_cacophony_cav2_bouton_ca": bool(g_cac["passed"]),
        "A_spiking_dan_ddat_nos_cgmp": bool(g_dan["all_gates_passed"]),
    }
    return dict(
        all_gates_passed=bool(all(gates.values())),
        n_passed=int(sum(gates.values())),
        n_total=int(len(gates)),
        gates=gates,
        details=dict(
            P1_dales_law_kc_mbon=g_p1,
            P2_handler2019_pairing_order=g_p2,
            P3_machrb_inhibitory_kc_kc=g_p3,
            P4_split_bk_3ms_dsk_25ms_ahp=g_p4,
            P5_zero_spontaneous_blank_steady_ramp=g_p5,
            P6_global_da_single_pool_invariance=g_p6,
            B1_inx56_inx67_gap_junctions=g_gap,
            B2_somatic_shal_kv4_ia=g_shal,
            B3_cacophony_cav2_bouton_ca=g_cac,
            A_spiking_dan_ddat_nos_cgmp=g_dan["gates"],
        ),
    )


# ---------------------------------------------------------------------------
# 4. 100% From-Scratch (`w = None`) GPU Training Sweep & Full Benchmark
# ---------------------------------------------------------------------------

def _build_pure_bio_sweep_arms() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 16 `compartment_da` arms and 16 pure 1-channel `global_da` arms (all `w = None`)."""
    # (name, g_mbon_base, g_kc_exc, rate_ltd, rate_ltp, dg_bk, dg_dsk, g_vis_dn, extra)
    comp_rows = [
        ("pb_c01_e125_r100_l25",   0.12, 1.25, 100.0, 0.25, 0.70, 0.25, 0.70, {"g_mbon35L_to_dn1_ns": 0.76, "g_mbon09R_to_dn1_ns": 0.38}),
        ("pb_c02_e125_r120_l25",   0.12, 1.25, 120.0, 0.25, 0.70, 0.25, 0.70, {"g_mbon35L_to_dn1_ns": 0.80, "g_mbon09R_to_dn1_ns": 0.40}),
        ("pb_c03_e125_r140_l20",   0.12, 1.25, 140.0, 0.20, 0.70, 0.25, 0.70, {"g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
        ("pb_c04_e125_r160_l30",   0.12, 1.25, 160.0, 0.30, 0.70, 0.25, 0.70, {"g_mbon35L_to_dn1_ns": 0.86, "g_mbon09R_to_dn1_ns": 0.43}),
        ("pb_c05_e110_r120_l25",   0.12, 1.10, 120.0, 0.25, 0.70, 0.25, 0.70, {"g_kcabp_ab_exc_ns": 0.80, "g_mbon35L_to_dn1_ns": 0.86, "g_mbon09R_to_dn1_ns": 0.43}),
        ("pb_c06_e140_r120_l25",   0.12, 1.40, 120.0, 0.25, 0.70, 0.25, 0.70, {"g_kcabp_ab_exc_ns": 1.00, "g_mbon35L_to_dn1_ns": 0.74, "g_mbon09R_to_dn1_ns": 0.37}),
        ("pb_c07_e125_m20_48_w38", 0.12, 1.25, 130.0, 0.25, 0.70, 0.25, 0.70, {"w_init_frac": 0.38, "g_m20_base_ns": 0.48, "g_m20_to_dn0_ns": 3.2, "g_mbon09L_to_m20_ns": 6.5, "g_mbon35L_to_dn1_ns": 0.88, "g_mbon09R_to_dn1_ns": 0.44}),
        ("pb_c08_e125_m20_48_w42", 0.12, 1.25, 140.0, 0.22, 0.70, 0.25, 0.70, {"w_init_frac": 0.42, "g_m20_base_ns": 0.48, "g_m20_to_dn0_ns": 3.2, "g_mbon09L_to_m20_ns": 6.5, "g_mbon35L_to_dn1_ns": 0.90, "g_mbon09R_to_dn1_ns": 0.45}),
        ("pb_c09_e125_m32_45_w45", 0.12, 1.25, 130.0, 0.25, 0.70, 0.25, 0.70, {"g_mbon32L_to_dn3_ns": 0.45, "g_mbon32L_to_lal_ns": 0.88, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
        ("pb_c10_e125_m32_65_w45", 0.12, 1.25, 150.0, 0.20, 0.70, 0.25, 0.70, {"g_mbon32L_to_dn3_ns": 0.65, "g_mbon32L_to_lal_ns": 1.15, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
        ("pb_c11_e125_bk55_d26",   0.12, 1.25, 130.0, 0.25, 0.55, 0.26, 0.70, {"g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
        ("pb_c12_e125_bk85_d23",   0.12, 1.25, 130.0, 0.25, 0.85, 0.23, 0.70, {"g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
        ("pb_c13_e130_r150_l18",   0.10, 1.30, 150.0, 0.18, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.42, "g_m20_to_dn0_ns": 2.8, "g_mbon32L_to_dn3_ns": 0.48, "g_mbon35L_to_dn1_ns": 0.86, "g_mbon09R_to_dn1_ns": 0.43}),
        ("pb_c14_e130_r110_l35",   0.10, 1.30, 110.0, 0.35, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.42, "g_m20_to_dn0_ns": 2.8, "g_mbon32L_to_dn3_ns": 0.48, "g_mbon35L_to_dn1_ns": 0.86, "g_mbon09R_to_dn1_ns": 0.43}),
        ("pb_c15_e120_w35_dn1hi",  0.10, 1.20, 130.0, 0.25, 0.65, 0.25, 0.70, {"w_init_frac": 0.35, "g_m20_base_ns": 0.46, "g_m20_to_dn0_ns": 3.0, "g_mbon09L_to_m20_ns": 6.5, "g_mbon35L_to_dn1_ns": 0.94, "g_mbon09R_to_dn1_ns": 0.47, "g_mbon27L_to_dn2_ns": 1.00}),
        ("pb_c16_e125_w50_bal",    0.12, 1.25, 140.0, 0.22, 0.65, 0.25, 0.70, {"w_init_frac": 0.50, "g_m20_base_ns": 0.40, "g_m20_to_dn0_ns": 2.7, "g_mbon32L_to_dn3_ns": 0.48, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42}),
    ]
    comp_specs = []
    for nm, gmb, gke, rl, rltp, dbk, ddsk, gvd, ex in comp_rows:
        comp_specs.append(dict(
            name=nm, g_mbon_base_ns=gmb, g_kc_mbon_exc_ns=gke,
            rate=rl, rate_ltp=rltp, dg_bk_dn_ns=dbk, dg_ahp_dn_ns=ddsk,
            g_vis_dn_ns=gvd, **ex,
        ))

    gda_rows = [
        ("pb_g01_e125_r160_l100",  0.12, 1.25, 160.0, 1.00, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon32L_to_lal_ns": 0.80, "g_mbon35L_to_dn1_ns": 0.80, "g_mbon09R_to_dn1_ns": 0.40, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g02_e125_r200_l140",  0.12, 1.25, 200.0, 1.40, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon32L_to_lal_ns": 0.80, "g_mbon35L_to_dn1_ns": 0.82, "g_mbon09R_to_dn1_ns": 0.41, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g03_e125_r240_l180",  0.12, 1.25, 240.0, 1.80, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon32L_to_lal_ns": 0.80, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g04_e125_r280_l220",  0.12, 1.25, 280.0, 2.20, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon32L_to_lal_ns": 0.80, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.62}),
        ("pb_g05_e125_r220_l100",  0.12, 1.25, 220.0, 1.00, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.42, "g_m20_to_dn0_ns": 2.8, "g_mbon32L_to_dn3_ns": 0.46, "g_mbon32L_to_lal_ns": 0.85, "g_mbon35L_to_dn1_ns": 0.82, "g_mbon09R_to_dn1_ns": 0.41, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g06_e125_r260_l140",  0.12, 1.25, 260.0, 1.40, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.42, "g_m20_to_dn0_ns": 2.8, "g_mbon32L_to_dn3_ns": 0.46, "g_mbon32L_to_lal_ns": 0.85, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g07_e110_r220_l150",  0.12, 1.10, 220.0, 1.50, 0.70, 0.25, 0.70, {"g_kcabp_ab_exc_ns": 0.80, "g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.44, "g_mbon35L_to_dn1_ns": 0.86, "g_mbon09R_to_dn1_ns": 0.43, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g08_e140_r240_l160",  0.12, 1.40, 240.0, 1.60, 0.70, 0.25, 0.70, {"g_kcabp_ab_exc_ns": 1.00, "g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.40, "g_mbon35L_to_dn1_ns": 0.74, "g_mbon09R_to_dn1_ns": 0.37, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g09_e125_w38_r220",   0.12, 1.25, 220.0, 1.50, 0.70, 0.25, 0.70, {"w_init_frac": 0.38, "g_m20_base_ns": 0.44, "g_m20_to_dn0_ns": 2.9, "g_mbon32L_to_dn3_ns": 0.44, "g_mbon35L_to_dn1_ns": 0.88, "g_mbon09R_to_dn1_ns": 0.44, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g10_e125_w42_r260",   0.12, 1.25, 260.0, 1.80, 0.70, 0.25, 0.70, {"w_init_frac": 0.42, "g_m20_base_ns": 0.44, "g_m20_to_dn0_ns": 2.9, "g_mbon32L_to_dn3_ns": 0.44, "g_mbon35L_to_dn1_ns": 0.88, "g_mbon09R_to_dn1_ns": 0.44, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g11_e125_bk55_d26",   0.12, 1.25, 240.0, 1.60, 0.55, 0.26, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g12_e125_bk85_d23",   0.12, 1.25, 240.0, 1.60, 0.85, 0.23, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g13_e125_m32_38_r240",0.12, 1.25, 240.0, 1.60, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.36, "g_m20_to_dn0_ns": 2.5, "g_mbon32L_to_dn3_ns": 0.38, "g_mbon32L_to_lal_ns": 0.72, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g14_e125_m32_50_r280",0.12, 1.25, 280.0, 1.80, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.40, "g_m20_to_dn0_ns": 2.7, "g_mbon32L_to_dn3_ns": 0.50, "g_mbon32L_to_lal_ns": 0.90, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
        ("pb_g15_e125_tcap25_r260",0.12, 1.25, 260.0, 1.80, 0.70, 0.25, 0.70, {"g_m20_base_ns": 0.38, "g_m20_to_dn0_ns": 2.6, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon35L_to_dn1_ns": 0.84, "g_mbon09R_to_dn1_ns": 0.42, "gda_tau_cap_tap_ms": 25.0, "gda_miss_drive": 0.0, "gda_omission_drive": 0.65}),
        ("pb_g16_e120_w35_dn1hi",  0.10, 1.20, 240.0, 1.60, 0.65, 0.25, 0.70, {"w_init_frac": 0.35, "g_m20_base_ns": 0.44, "g_m20_to_dn0_ns": 2.9, "g_mbon32L_to_dn3_ns": 0.42, "g_mbon35L_to_dn1_ns": 0.92, "g_mbon09R_to_dn1_ns": 0.46, "g_mbon27L_to_dn2_ns": 1.00, "gda_miss_drive": 0.0, "gda_omission_drive": 0.60}),
    ]
    gda_specs = []
    for nm, gmb, gke, rl, rltp, dbk, ddsk, gvd, ex in gda_rows:
        gda_specs.append(dict(
            name=nm, g_mbon_base_ns=gmb, g_kc_mbon_exc_ns=gke,
            gda_rate=rl, gda_rate_ltp=rltp, dg_bk_dn_ns=dbk, dg_ahp_dn_ns=ddsk,
            g_vis_dn_ns=gvd, **ex,
        ))
    return comp_specs, gda_specs


def _eval_single_pure_bio_map(
    eng: PureBioLevel5GPU,
    slug: str,
    speed: float,
    chart,
    enc: dict[str, Any],
    v7_enc: dict[str, Any],
    cfg: dict[str, Any],
    weights: dict[str, np.ndarray] | None,
    *,
    regime: str,
    seed: int,
    map_idx: int,
    v7_eff_cache: dict,
    ablate_mb: bool = False,
    visual_off: bool = False,
    d_kc_l: torch.Tensor | None = None,
    d_kc_r: torch.Tensor | None = None,
    d_aud: torch.Tensor | None = None,
) -> dict[str, Any]:
    cfg_e = build_pure_bio_cfg(cfg, kc_syn_scale=0.0 if ablate_mb else float(cfg["kc_syn_scale"]))
    dn4_eff, ton4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, speed, enc, v7_enc, cfg_e)
    lead = int(enc["lead_in_ms"])
    nf = int(enc["kc_l"].shape[0])
    ep = dict(
        targets_per_key=enc["targets_per_key"],
        ln_intervals_per_key=enc["ln_intervals_per_key"],
        seed=seed + map_idx,
        rng_seed=seed * 100 + map_idx * 7 + int(round(speed)),
        regime=regime,
        training=False,
        init_state=weights,
        cfg=cfg_e,
        visual_off=visual_off,
    )
    if d_kc_l is not None and d_kc_r is not None:
        res = eng.run_shared_gpu_tensors(
            [ep], d_kc_l=d_kc_l, d_kc_r=d_kc_r, d_aud=d_aud, n_frames=nf,
            dn4_shared=dn4_eff, tonic4_shared=ton4_eff,
        )[0]
    else:
        pcm = synthesize_chart_audio_1ms(chart, nf * 5, lead_in_ms=lead, seed=seed + map_idx) if enc.get("aud_band") is None else enc["aud_band"]
        res = eng.run_shared_batch(
            [ep], kc_l=enc["kc_l"], kc_r=enc["kc_r"],
            aud_band=pcm, dn4_shared=dn4_eff, tonic4_shared=ton4_eff,
        )[0]
    ev = _score_episode_challenger(chart, res, lead, float(speed))
    ev["slug"] = str(slug)
    ev["speed"] = float(speed)
    ev["pure_bio_diag"] = res["pure_bio_diag"]
    ev["v_min_mv"] = res["v_min_mv"]
    ev["v_max_mv"] = res["v_max_mv"]
    ev["kcgd_hz"] = res["kcgd_hz"]
    ev["kcabp_hz"] = res["kcabp_hz"]
    ev["dn_hz"] = res["dn_hz"]
    return ev


def _run_regime_sweep_from_scratch(
    regime: str,
    specs: list[dict[str, Any]],
    bank: OsuGpuStreamBank,
    v7_cache: dict,
    connectomes,
    fast_conn: dict[str, Any],
    *,
    seed: int = 7201,
) -> dict[str, Any]:
    """Train B=16 Pure-Bio arms 100% from scratch (`w = None`) strictly on `TRAIN_SLUGS` only."""
    t0 = time.perf_counter()
    bconn, uconn, _, _ = connectomes
    B = len(specs)
    is_global = regime == "global_da"
    cfgs = [build_pure_bio_cfg(sp) for sp in specs]
    arm_states: list[dict[str, np.ndarray] | None] = [None for _ in range(B)]
    v7_eff_cache: dict = {}

    eng = PureBioLevel5GPU(B, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=1000)

    # 8-pass progressive multi-speed shaping schedule strictly on TRAIN_SLUGS (w = None from scratch!)
    schedule = [
        (1, 28.0, 1.00, LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 0.25, 0.35),
        (2, 20.0, 1.00, LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 0.28, 0.38),
        (3, 28.0, 0.90, LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 0.35, 0.42),
        (4, 30.0, 0.85, LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 0.38, 0.45),
        (5, 25.0, 0.75, PREC_W5_OD9,     PREC_U6_A,       0.45, 0.50),
        (6, 28.0, 0.65, PREC_W5_OD9,     PREC_U6_A,       0.50, 0.52),
        (7, 20.0, 0.55, PREC_W5_TIGHT,   PREC_U6_B,       0.52, 0.55),
        (8, 28.0, 0.45, PREC_W5_TIGHT,   PREC_U6_B,       0.55, 0.55),
    ]

    for p_num, spd_p, r_mult, w5, u6, omit_p, miss_p in schedule:
        tp0 = time.perf_counter()
        for slug in TRAIN_SLUGS:
            mi, _star, _chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd_p))]
            v7_enc = v7_cache[(slug, float(spd_p))]
            d_kl, d_kr = bank.kc_gpu[(slug, float(spd_p))]
            nf = int(enc["frames"])
            _aud_np, d_aud = bank.get_audio(slug, aud_seed=seed + mi)
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd_p, enc, v7_enc, cfgs[b]) for b in range(B)]
            cfgs_p = []
            for b in range(B):
                if is_global:
                    cp = build_pure_bio_cfg(
                        cfgs[b],
                        gda_rate=float(cfgs[b]["gda_rate"]) * r_mult,
                        gda_rate_ltp=float(cfgs[b]["gda_rate_ltp"]) * r_mult,
                    )
                else:
                    cp = build_pure_bio_cfg(
                        cfgs[b],
                        rate=float(cfgs[b]["rate"]) * r_mult,
                        rate_ltp=float(cfgs[b]["rate_ltp"]) * r_mult,
                        omission_drive=omit_p,
                        miss_drive=miss_p,
                    )
                cfgs_p.append(cp)
            eps = [
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=seed + mi,
                    rng_seed=seed * 100 + p_num * 31 + b,
                    regime=regime,
                    training=True,
                    init_state=arm_states[b],
                    cfg=cfgs_p[b],
                    shaping_windows_5=w5,
                    shaping_utility_6=u6,
                )
                for b in range(B)
            ]
            res_b = eng.run_shared_gpu_tensors(
                eps, d_kc_l=d_kl, d_kc_r=d_kr, d_aud=d_aud, n_frames=nf,
                dn4_per_arm=[p[0] for p in pairs],
                tonic4_per_arm=[p[1] for p in pairs],
                skip_scoring=True,
            )
            arm_states = pure_bio_batch_rest_consolidation(
                [r["state"] for r in res_b], bconn, uconn, cfgs_p,
                rest_s=120.0, dpm_5ht_rest=0.55, rest_anchor_scale=0.80, rest_homeo_scale=1.0,
                is_global=is_global,
            )
        print(f"  [Pure-Bio {regime}] Pass {p_num}/{len(schedule)} (S={int(spd_p)}) done in {time.perf_counter()-tp0:.1f}s", flush=True)

    # Evaluate all B=16 trained arms on the 3 TRAIN_SLUGS at S=28 (for selection without peeking at held-out!)
    # AND also check 0/0/0 blank/steady/ramp gate on top arms!
    arm_train_evals: list[list[dict]] = [[] for _ in range(B)]
    for slug in TRAIN_SLUGS:
        mi, _star, chart = bank.chart_by_slug[slug]
        enc = bank.pool_streams[(slug, 28.0)]
        v7_enc = v7_cache[(slug, 28.0)]
        lead = int(enc["lead_in_ms"])
        d_kl, d_kr = bank.kc_gpu[(slug, 28.0)]
        nf = int(enc["frames"])
        _aud_np, d_aud = bank.get_audio(slug, aud_seed=seed + mi)
        pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc, v7_enc, cfgs[b]) for b in range(B)]
        eps = [
            dict(
                targets_per_key=enc["targets_per_key"],
                ln_intervals_per_key=enc["ln_intervals_per_key"],
                seed=seed + mi,
                rng_seed=seed * 100 + mi * 7 + 28,
                regime=regime,
                training=False,
                init_state=arm_states[b],
                cfg=cfgs[b],
            )
            for b in range(B)
        ]
        res_b = eng.run_shared_gpu_tensors(
            eps, d_kc_l=d_kl, d_kc_r=d_kr, d_aud=d_aud, n_frames=nf,
            dn4_per_arm=[p[0] for p in pairs],
            tonic4_per_arm=[p[1] for p in pairs],
        )
        for b in range(B):
            ev = _score_episode_challenger(chart, res_b[b], lead, 28.0)
            ev["slug"] = str(slug)
            ev["pure_bio_diag"] = res_b[b]["pure_bio_diag"]
            arm_train_evals[b].append(ev)

    del eng
    torch.cuda.empty_cache()

    leaderboard = []
    for b in range(B):
        s_tr = _summarize_pool_evals(arm_train_evals[b])
        leaderboard.append(dict(
            arm_idx=b,
            name=specs[b]["name"],
            train_s28_acc=round(float(s_tr["combined_lazer_acc"]), 6),
            train_s28_exact=round(float(s_tr["exact_keys"]), 6),
            train_s28_miss=round(float(s_tr["miss_rate"]), 6),
            train_s28_excess=round(float(s_tr["excess_per_note"]), 6),
            gi_from_kc_max=max(e["pure_bio_diag"]["gi_from_kc_max"] for e in arm_train_evals[b]),
        ))
    leaderboard.sort(key=lambda r: (r["train_s28_acc"], r["train_s28_exact"], -r["train_s28_miss"]), reverse=True)

    # Pick top arm passing 0/0/0 blank/steady/ramp gate
    winner_idx = leaderboard[0]["arm_idx"]
    for row in leaderboard[:6]:
        bi = row["arm_idx"]
        gz = verify_gate_pure_bio_zero_spontaneous(connectomes, fast_conn, cfgs[bi], weights=arm_states[bi])
        row["zero_spontaneous_passed"] = bool(gz["passed"])
        if gz["passed"]:
            winner_idx = bi
            break

    print(
        f"  [Pure-Bio {regime}] Winner={specs[winner_idx]['name']} "
        f"train_S28_acc={leaderboard[0]['train_s28_acc']*100:.2f}% "
        f"(elapsed {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        regime=regime,
        winner_name=specs[winner_idx]["name"],
        winner_cfg=cfgs[winner_idx],
        winner_weights=arm_states[winner_idx],
        leaderboard=leaderboard,
        wall_s=round(time.perf_counter() - t0, 1),
    )


def _eval_7map_s28_with_controls(
    cfg: dict[str, Any],
    weights: dict[str, np.ndarray],
    regime: str,
    bank: OsuGpuStreamBank,
    v7_cache: dict,
    connectomes,
    fast_conn: dict[str, Any],
    *,
    seed: int = 7201,
) -> dict[str, Any]:
    """Evaluate a Pure-Bio brain on all 7 maps at S=28 with Naive, MB-Ablated, Rotated, and visual_off controls (B=4 batched)."""
    eng = PureBioLevel5GPU(4, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=1000)
    v7_eff_cache: dict = {}
    cfg_main = build_pure_bio_cfg(cfg)
    cfg_ab = build_pure_bio_cfg(cfg, kc_syn_scale=0.0)
    tr_evals, nv_evals, ab_evals, vo_evals = [], [], [], []
    for slug, _fname, _star in USER_POOL_MAPS:
        mi, _st, chart = bank.chart_by_slug[slug]
        enc = bank.pool_streams[(slug, 28.0)]
        v7_enc = v7_cache[(slug, 28.0)]
        lead = int(enc["lead_in_ms"])
        d_kl, d_kr = bank.kc_gpu[(slug, 28.0)]
        nf = int(enc["frames"])
        _aud_np, d_aud = bank.get_audio(slug, aud_seed=seed + mi)
        dn4_eff, ton4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc, v7_enc, cfg_main)
        base_ep = dict(
            targets_per_key=enc["targets_per_key"],
            ln_intervals_per_key=enc["ln_intervals_per_key"],
            seed=seed + mi,
            rng_seed=seed * 100 + mi * 7 + 28,
            regime=regime,
            training=False,
        )
        eps = [
            dict(base_ep, init_state=weights, cfg=cfg_main, visual_off=False),
            dict(base_ep, init_state=None,    cfg=cfg_main, visual_off=False),
            dict(base_ep, init_state=weights, cfg=cfg_ab,   visual_off=False),
            dict(base_ep, init_state=weights, cfg=cfg_main, visual_off=True),
        ]
        res4 = eng.run_shared_gpu_tensors(
            eps, d_kc_l=d_kl, d_kc_r=d_kr, d_aud=d_aud, n_frames=nf,
            dn4_shared=dn4_eff, tonic4_shared=ton4_eff,
        )
        for lst, r in zip((tr_evals, nv_evals, ab_evals, vo_evals), res4):
            ev = _score_episode_challenger(chart, r, lead, 28.0)
            ev["slug"] = str(slug)
            ev["speed"] = 28.0
            ev["pure_bio_diag"] = r["pure_bio_diag"]
            ev["v_min_mv"] = r["v_min_mv"]
            ev["v_max_mv"] = r["v_max_mv"]
            ev["kcgd_hz"] = r["kcgd_hz"]
            ev["kcabp_hz"] = r["kcabp_hz"]
            ev["dn_hz"] = r["dn_hz"]
            lst.append(ev)
    del eng
    torch.cuda.empty_cache()

    s_tr = _summarize_pool_evals(tr_evals)
    s_nv = _summarize_pool_evals(nv_evals)
    s_ab = _summarize_pool_evals(ab_evals)
    s_vo = _summarize_pool_evals(vo_evals)
    tr_train = _summarize_pool_evals([e for e in tr_evals if e["slug"] in TRAIN_SLUGS])
    tr_held = _summarize_pool_evals([e for e in tr_evals if e["slug"] in HELD_OUT_POOL_SLUGS])

    return dict(
        trained=s_tr,
        trained_on_train_slugs=tr_train,
        trained_on_held_out_slugs=tr_held,
        naive=s_nv,
        mb_ablated=s_ab,
        visual_off=s_vo,
        delta_vs_naive_acc=round(float(s_tr["combined_lazer_acc"] - s_nv["combined_lazer_acc"]), 6),
        delta_vs_ablated_acc=round(float(s_tr["combined_lazer_acc"] - s_ab["combined_lazer_acc"]), 6),
        per_map=[_strip_private_eval_arrays(e) for e in tr_evals],
    )


def _eval_7map_4speed(
    cfg: dict[str, Any],
    weights: dict[str, np.ndarray],
    regime: str,
    bank: OsuGpuStreamBank,
    v7_cache: dict,
    connectomes,
    fast_conn: dict[str, Any],
    *,
    speeds: Sequence[float] = ANCHOR_SPEEDS,
    seed: int = 7201,
) -> dict[str, Any]:
    """Evaluate a Pure-Bio brain across all 7 maps x 4 anchor speeds (`64,204` judgments)."""
    eng = PureBioLevel5GPU(1, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=1000)
    v7_eff_cache: dict = {}
    evals_by_speed: dict[float, list[dict]] = {}
    for spd in speeds:
        evs = []
        for slug, _fn, _st in USER_POOL_MAPS:
            mi, _star, chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            d_kl, d_kr = bank.kc_gpu[(slug, float(spd))]
            nf = int(enc["frames"])
            _aud_np, d_aud = bank.get_audio(slug, aud_seed=seed + mi)
            evs.append(_eval_single_pure_bio_map(eng, slug, float(spd), chart, enc, v7_enc, cfg, weights, regime=regime, seed=seed, map_idx=mi, v7_eff_cache=v7_eff_cache, d_kc_l=d_kl, d_kc_r=d_kr, d_aud=d_aud))
        evals_by_speed[float(spd)] = evs
    del eng
    torch.cuda.empty_cache()

    ms = _summarize_multispeed_challenger(evals_by_speed)
    return dict(
        speeds=[float(s) for s in speeds],
        overall=ms["overall"],
        per_speed=ms["per_speed"],
        per_speed_per_map={str(int(s)): [_strip_private_eval_arrays(e) for e in evs] for s, evs in evals_by_speed.items()},
    )


def _eval_unseen_once(
    cfg: dict[str, Any],
    weights: dict[str, np.ndarray],
    regime: str,
    connectomes,
    fast_conn: dict[str, Any],
    *,
    speeds: Sequence[float] = UNSEEN_EVAL_SPEEDS,
    seed: int = 7201,
) -> dict[str, Any]:
    """Evaluate ONCE-only blind `unseen_human_pick.osu` at `S = 20, 28, 30` (B=3 batched: Trained, Naive, visual_off)."""
    chart = parse_osu_4k(UNSEEN_MAP_PATH)
    eng = PureBioLevel5GPU(3, connectomes=connectomes, fast_conn=fast_conn, chunk_frames=1000)
    cfg_main = build_pure_bio_cfg(cfg)
    v7_eff_cache: dict = {}
    out: dict[str, Any] = {}
    for spd in speeds:
        sdir = (
            Path("runs/osu-user-maps/streams_s28")
            if int(round(float(spd))) == 28
            else Path("runs/osu-user-maps/streams_eval_interp")
        )
        enc = load_cached_speed_stream(
            chart,
            "unseen_human_pick",
            float(spd),
            streams_dir=sdir,
            verify_sha=False,
        )
        v7_enc = load_cached_optic_v7_stream(
            chart,
            "unseen_human_pick",
            float(spd),
            cache_dir=OPTIC_V7_DIR,
            verify_sha=False,
        )
        lead = int(enc["lead_in_ms"])
        nf = int(enc["kc_l"].shape[0])
        pcm = synthesize_chart_audio_1ms(chart, nf * 5, lead_in_ms=lead, seed=seed + 99) if enc.get("aud_band") is None else enc["aud_band"]
        dn4_eff, ton4_eff = get_optic_v7_eff_fast(v7_eff_cache, "unseen_human_pick", float(spd), enc, v7_enc, cfg_main)
        base_ep = dict(
            targets_per_key=enc["targets_per_key"],
            ln_intervals_per_key=enc["ln_intervals_per_key"],
            seed=seed + 99,
            rng_seed=seed * 100 + 99 * 7 + int(round(spd)),
            regime=regime,
            training=False,
            cfg=cfg_main,
        )
        res3 = eng.run_shared_batch(
            [
                dict(base_ep, init_state=weights, visual_off=False),
                dict(base_ep, init_state=None,    visual_off=False),
                dict(base_ep, init_state=weights, visual_off=True),
            ],
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], aud_band=pcm,
            dn4_shared=dn4_eff, tonic4_shared=ton4_eff,
        )
        evs = []
        for r in res3:
            ev = _score_episode_challenger(chart, r, lead, float(spd))
            ev["slug"] = "unseen_human_pick"
            ev["speed"] = float(spd)
            ev["pure_bio_diag"] = r["pure_bio_diag"]
            ev["dn_hz"] = r["dn_hz"]
            evs.append(_strip_private_eval_arrays(ev))
        out[str(int(spd))] = dict(trained=evs[0], naive=evs[1], visual_off=evs[2])
    del eng
    torch.cuda.empty_cache()
    return out


def _write_pure_bio_readme(summary: dict[str, Any], out_dir: Path) -> None:
    """Write publication-grade `results/pure-bio-level5-001/README.md`."""
    win_reg = summary["winning_regime"]
    w_s28 = summary[win_reg]["s28_7map"]
    w_4s = summary["winner_4speed"]["overall"]
    w_ps = summary["winner_4speed"]["per_speed"]
    c_s28 = summary["compartment_da"]["s28_7map"]
    g_s28 = summary["global_da"]["s28_7map"]
    p8 = summary["phase8_reference"]
    gates = summary["biophysical_gates"]
    gd = gates["details"]
    unseen = summary["unseen_human_pick_once"]

    lines = [
        "# Pure-Bio Level 5 Closed-Loop Brain (`pure-bio-level5-001`)",
        "",
        "[Summary JSON](summary.json) · [Weights](pure_bio_l5_weights.npz) · [Implementation](../../synapses/level5_pure_bio_v2.py) · [Tests](../../tests/test_level5_pure_bio_v2.py)",
        "",
        "100% pixels-only, strictly causal, **100% from-scratch (`w = None`) trained strictly on `TRAIN_SLUGS` (`01_aiae_nm`, `04_cc_omega`, `05_fd_another`)** Level 5 *Drosophila* brain resolving ALL four biophysical audit items (`P0-2`, `P0-3`, `P1-4`, `P1-5`) simultaneously:",
        "",
        "- **`P0-2` — Inhibitory `mAChR-B` `KC <-> KC` (`Manoim et al. 2022, Curr. Biol. 32:4438-4450`):** Chemical axo-axonic `KC <-> KC` ACh acts via slow `G_i/o`-coupled `mAChR-B` (`tau_machrb = 150 ms`, `E_K = -80 mV`, plus lateral axonal `Cav2` `Ca2+` suppression); fast depolarizing lateral synchronization is strictly electrical via `Inx5/Inx6` gap junctions (`Liu et al. 2016`).",
        "- **`P0-3a` — Strict Dale's Law at `KC -> MBON` (`gi_from_kc == 0.0` exact):** Single non-negative cholinergic weight `w_kc_mbon >= 0` driving ONLY excitatory `ge_m17` (`E_exc = 0 mV`), ZERO inhibitory `gi` from KCs, ZERO `wn` negative weights, ZERO hidden channel bias (`h17 == 0.0`). Valence opposition emerges 100% from real FlyWire FAFB v783 downstream MBON neurotransmitters (`ACh` vs `GABA`/`Glu`) onto `DNs`, `MBON20`, and `LAL018`.",
        "- **`P0-3b` & `P0-3c` — True `Handler et al. (2019, Cell 178:60-75)` Bidirectional Plasticity:** `Dop1R1` (`G_as` -> `Rutabaga` AC1 -> `cAMP` / *dunce* PDE4 -> `PKA`) drives **STRICTLY LTD (`dw_ltd <= 0.0`)**; `Dop1R2` (`G_aq` -> PLC/ER-Ca2+) drives **STRICTLY LTP/recovery (`dw_ltp >= 0.0`)**; `occ_gs` (`tau = 400 ms`) actively occludes `Rutabaga` AC1 on DA-before-CaM backward pairing in both open-loop and closed-loop.",
        "- **`P1-4` & `P1-5` — Somatic `Shal` (`Kv4`) `I_A` (`Gasque et al. 2005`) + Split `slowpoke` BK fAHP (`tau_bk = 3.0 ms`) & `dSK` mAHP (`tau_dsk = 25.0 ms`) on DNs.**",
        "",
        "## 1. Honest Head-to-Head Comparison: Pure-Bio Level 5 v2 vs. Phase 8 (`osu-pinnacle-001`)",
        "",
        "| Model / Regime (100% From Scratch `w = None`) | Dale's Law (`gi_kc=0`) | Handler 2019 (`D1<=0, D2>=0`) | `mAChR-B` `KC<->KC` | Split `BK 3ms + dSK 25ms` | `S=28` 7-Map Acc | `S=28` Exact | `S=28` Miss | `dNv` (`S=28`) | `dAb` (`S=28`) | 4-Speed Mean Acc |",
        "|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|",
        f"| Phase 8 `compartment_da` (`osu-pinnacle-001`) | No (`wn` inh) | No (`D1` bidir) | No (exc) | No (25 ms only) | {p8['s28_acc']*100:.2f}% | {p8['s28_exact']*100:.2f}% | {p8['s28_miss']*100:.2f}% | +{p8['d_nv_acc']*100:.2f} pp | +{p8['d_ab_acc']*100:.2f} pp | {p8['mean_4speed_acc']*100:.2f}% |",
        f"| **Pure-Bio v2 `compartment_da`** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **{c_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{c_s28['trained']['exact_keys']*100:.2f}%** | **{c_s28['trained']['miss_rate']*100:.2f}%** | **+{c_s28['delta_vs_naive_acc']*100:.2f} pp** | **+{c_s28['delta_vs_ablated_acc']*100:.2f} pp** | {w_4s['combined_lazer_acc']*100:.2f}% |" if win_reg == "compartment_da" else f"| **Pure-Bio v2 `compartment_da`** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **{c_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{c_s28['trained']['exact_keys']*100:.2f}%** | **{c_s28['trained']['miss_rate']*100:.2f}%** | **+{c_s28['delta_vs_naive_acc']*100:.2f} pp** | **+{c_s28['delta_vs_ablated_acc']*100:.2f} pp** | — |",
        f"| **Pure-Bio v2 `global_da` (1-Ch Scalar DA)** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **{g_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{g_s28['trained']['exact_keys']*100:.2f}%** | **{g_s28['trained']['miss_rate']*100:.2f}%** | **+{g_s28['delta_vs_naive_acc']*100:.2f} pp** | **+{g_s28['delta_vs_ablated_acc']*100:.2f} pp** | {w_4s['combined_lazer_acc']*100:.2f}% |" if win_reg == "global_da" else f"| **Pure-Bio v2 `global_da` (1-Ch Scalar DA)** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **{g_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{g_s28['trained']['exact_keys']*100:.2f}%** | **{g_s28['trained']['miss_rate']*100:.2f}%** | **+{g_s28['delta_vs_naive_acc']*100:.2f} pp** | **+{g_s28['delta_vs_ablated_acc']*100:.2f} pp** | — |",
        "",
        f"> **Zero-Leakage Generalization (`{win_reg}`, `S = 28`):** 3 `TRAIN_SLUGS` = **`{w_s28['trained_on_train_slugs']['combined_lazer_acc']*100:.2f}%`** (`Exact {w_s28['trained_on_train_slugs']['exact_keys']*100:.2f}%`); 4 NEVER-TRAINED pool maps (`02_fd_normal`, `03_aiae_hd`, `06_cc_insane`, `07_planet_shaper 6.03★`) = **`{w_s28['trained_on_held_out_slugs']['combined_lazer_acc']*100:.2f}%`** (`Exact {w_s28['trained_on_held_out_slugs']['exact_keys']*100:.2f}%`)!",
        "",
        f"## 2. Strict Pure-Bio Biophysical Verification Gates ({gates['n_passed']}/{gates['n_total']} PASS)",
        "",
        "| Gate | Status | Key Verified Measurements |",
        "|---|:---:|---|",
        f"| `P1_dales_law_kc_mbon` | **{'PASS' if gates['gates']['P1_dales_law_kc_mbon'] else 'FAIL'}** | `gi_from_kc_max={gd['P1_dales_law_kc_mbon']['gi_from_kc_max']}`, `w_min={gd['P1_dales_law_kc_mbon']['w_min']}`, `h17_max={gd['P1_dales_law_kc_mbon']['max_abs_h17']}`, 4/4 DN valence opposition=`{gd['P1_dales_law_kc_mbon']['all_4_dn_valence_opposition']}` |",
        f"| `P2_handler2019_pairing_order` | **{'PASS' if gates['gates']['P2_handler2019_pairing_order'] else 'FAIL'}** | Open-loop fwd `+50ms dw={gd['P2_handler2019_pairing_order']['open_loop']['forward_plus50ms_dw']:+.4f}` (strictly LTD), bwd `-150ms dw={gd['P2_handler2019_pairing_order']['open_loop']['backward_minus150ms_dw']:+.4f}` (strictly LTP), `occ_gs_peak={gd['P2_handler2019_pairing_order']['open_loop']['occ_gs_bwd_peak']}`; Closed-loop `max_dw_ltd={gd['P2_handler2019_pairing_order']['closed_loop']['dop1r1_ltd_max_dw']}`, `min_dw_ltp={gd['P2_handler2019_pairing_order']['closed_loop']['dop1r2_ltp_min_dw']}`, `occ_gs_max={gd['P2_handler2019_pairing_order']['closed_loop']['occ_gs_max']:.3f}` |",
        f"| `P3_machrb_inhibitory_kc_kc` | **{'PASS' if gates['gates']['P3_machrb_inhibitory_kc_kc'] else 'FAIL'}** | Chem `mAChR-B dV={gd['P3_machrb_inhibitory_kc_kc']['dv_machrb_chem_mv']:+.4f} mV` (inhibitory), Gap `Inx5/6 dV={gd['P3_machrb_inhibitory_kc_kc']['dv_inx56_gap_mv']:+.4f} mV` (depol), `Ca2+` `{gd['P3_machrb_inhibitory_kc_kc']['ca_post_machrb_ko']:.4f} -> {gd['P3_machrb_inhibitory_kc_kc']['ca_post_machrb_intact']:.4f}`, `150ms` decay=`{gd['P3_machrb_inhibitory_kc_kc']['machrb_150ms_decay_ratio']}`, 423-KC decode=`{gd['P3_machrb_inhibitory_kc_kc']['decode_423_machrb_on']*100:.2f}%` |",
        f"| `P4_split_bk_3ms_dsk_25ms_ahp` | **{'PASS' if gates['gates']['P4_split_bk_3ms_dsk_25ms_ahp'] else 'FAIL'}** | `tau_bk={gd['P4_split_bk_3ms_dsk_25ms_ahp']['tau_bk_ms']} ms` (`3ms ratio={gd['P4_split_bk_3ms_dsk_25ms_ahp']['bk_3ms_ratio']}`), `tau_dsk={gd['P4_split_bk_3ms_dsk_25ms_ahp']['tau_dsk_ms']} ms` (`25ms ratio={gd['P4_split_bk_3ms_dsk_25ms_ahp']['dsk_25ms_ratio']}`), `ISI1 WT={gd['P4_split_bk_3ms_dsk_25ms_ahp']['first_isi_wt_ms']} ms > BK-KO={gd['P4_split_bk_3ms_dsk_25ms_ahp']['first_isi_bk_ko_ms']} ms` |",
        f"| `P5_zero_spontaneous_blank_steady_ramp` | **{'PASS' if gates['gates']['P5_zero_spontaneous_blank_steady_ramp'] else 'FAIL'}** | Blank=`{gd['P5_zero_spontaneous_blank_steady_ramp']['blank_5s_downs']}`, Steady=`{gd['P5_zero_spontaneous_blank_steady_ramp']['steady_5s_downs']}`, Ramp=`{gd['P5_zero_spontaneous_blank_steady_ramp']['ramp_5s_downs']}`, `V in {gd['P5_zero_spontaneous_blank_steady_ramp']['v_bounds_mv']} mV` |",
        f"| `P6_global_da_single_pool_invariance` | **{'PASS' if gates['gates']['P6_global_da_single_pool_invariance'] else 'FAIL'}** | `PAM_sp={gd['P6_global_da_single_pool_invariance']['pam_spikes']}`, `PPL1_sp={gd['P6_global_da_single_pool_invariance']['ppl1_spikes']}`, `gi_kc=0.0`, `h17=0.0` |",
        f"| `B1..B3 + A` (`Inx5/6/7`, `Shal Kv4`, `Cav2`, `dDAT/NO`) | **{'PASS' if all(gates['gates'][k] for k in ('B1_inx56_inx67_gap_junctions', 'B2_somatic_shal_kv4_ia', 'B3_cacophony_cav2_bouton_ca', 'A_spiking_dan_ddat_nos_cgmp')) else 'FAIL'}** | All upstream Level 5 channel, gap-junction, `dDAT`, and `NOS->NO->cGMP` gates PASS |",
        "",
        "## 3. Mushroom Body Necessity & Controls (`7-Map S = 28`)",
        "",
        "| Regime & Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | Rotated | `visual_off` | Delta vs Trained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `compartment_da` · Naive (`w = None`) | {c_s28['naive']['miss_rate']*100:.2f}% ({c_s28['naive']['total_misses']}) | {c_s28['naive']['combined_lazer_acc']*100:.2f}% | {c_s28['naive']['exact_keys']*100:.2f}% | {c_s28['naive']['downs_per_note']:.2f} | — | — | -{c_s28['delta_vs_naive_acc']*100:.2f} pp |",
        f"| `compartment_da` · MB-Ablated (`kc_syn_scale = 0.0`) | {c_s28['mb_ablated']['miss_rate']*100:.2f}% ({c_s28['mb_ablated']['total_misses']}) | {c_s28['mb_ablated']['combined_lazer_acc']*100:.2f}% | {c_s28['mb_ablated']['exact_keys']*100:.2f}% | {c_s28['mb_ablated']['downs_per_note']:.2f} | — | — | -{c_s28['delta_vs_ablated_acc']*100:.2f} pp |",
        f"| **`compartment_da` · Trained Pure-Bio** | **{c_s28['trained']['miss_rate']*100:.2f}% ({c_s28['trained']['total_misses']})** | **{c_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{c_s28['trained']['exact_keys']*100:.2f}%** | **{c_s28['trained']['downs_per_note']:.2f}** | {c_s28['trained']['rotated_lazer_acc']*100:.2f}% | {c_s28['visual_off']['combined_lazer_acc']*100:.2f}% | +0.00 pp |",
        f"| `global_da` · Naive (`w = None`) | {g_s28['naive']['miss_rate']*100:.2f}% ({g_s28['naive']['total_misses']}) | {g_s28['naive']['combined_lazer_acc']*100:.2f}% | {g_s28['naive']['exact_keys']*100:.2f}% | {g_s28['naive']['downs_per_note']:.2f} | — | — | -{g_s28['delta_vs_naive_acc']*100:.2f} pp |",
        f"| `global_da` · MB-Ablated (`kc_syn_scale = 0.0`) | {g_s28['mb_ablated']['miss_rate']*100:.2f}% ({g_s28['mb_ablated']['total_misses']}) | {g_s28['mb_ablated']['combined_lazer_acc']*100:.2f}% | {g_s28['mb_ablated']['exact_keys']*100:.2f}% | {g_s28['mb_ablated']['downs_per_note']:.2f} | — | — | -{g_s28['delta_vs_ablated_acc']*100:.2f} pp |",
        f"| **`global_da` · Trained Pure-Bio (1-Ch Scalar DA)** | **{g_s28['trained']['miss_rate']*100:.2f}% ({g_s28['trained']['total_misses']})** | **{g_s28['trained']['combined_lazer_acc']*100:.2f}%** | **{g_s28['trained']['exact_keys']*100:.2f}%** | **{g_s28['trained']['downs_per_note']:.2f}** | {g_s28['trained']['rotated_lazer_acc']*100:.2f}% | {g_s28['visual_off']['combined_lazer_acc']*100:.2f}% | +0.00 pp |",
        "",
        f"## 4. Winner (`{win_reg}`) Full 4-Speed Scoreboard (`S = 20, 25, 28, 30`, `64,204` Judgments)",
        "",
        "| Speed | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Peak Combo | LN Cov | `Conc LN` | `dn/n` | `mean_dt` | Rotated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spd_k in ("20", "25", "28", "30"):
        sp = w_ps[spd_k]
        lines.append(
            f"| `S = {spd_k}` | {sp['miss_rate']*100:.2f}% ({sp['total_misses']}) | **{sp['combined_lazer_acc']*100:.2f}%** | "
            f"{sp['exact_keys']*100:.2f}% | {sp['share_300_plus']*100:.2f}% | {sp['max_combo_peak']:,} | "
            f"{sp['ln_hold_coverage']*100:.2f}% | {sp['concurrent_ln_retention']*100:.2f}% | "
            f"{sp['downs_per_note']:.2f} | {sp['mean_dt_ms']:+.2f} ms | {sp['rotated_lazer_acc']*100:.2f}% |"
        )
    lines.append(
        f"| **4-Speed Mean** | **{w_4s['miss_rate']*100:.2f}% ({w_4s['total_misses']})** | **{w_4s['combined_lazer_acc']*100:.2f}%** | "
        f"**{w_4s['exact_keys']*100:.2f}%** | **{w_4s['share_300_plus']*100:.2f}%** | **{w_4s['max_combo_peak']:,}** | "
        f"**{w_4s['ln_hold_coverage']*100:.2f}%** | **{w_4s['concurrent_ln_retention']*100:.2f}%** | "
        f"**{w_4s['downs_per_note']:.2f}** | **{w_4s['mean_dt_ms']:+.2f} ms** | {w_4s['rotated_lazer_acc']*100:.2f}% |"
    )

    lines.extend([
        "",
        "## 5. ONCE-Only Blind `unseen_human_pick.osu` (`S = 20, 28, 30`)",
        "",
        "| Speed | **Pure-Bio Acc / Exact** | Miss (`Misses`) | Max Combo | `LN Cov` | `dn/n` | Naive (`Delta`) | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spd_k in ("20", "28", "30"):
        u = unseen[spd_k]
        tr = u["trained"]["trained"]
        rot = u["trained"]["rotated"]
        nv = u["naive"]["trained"]
        vo = u["visual_off"]["trained"]
        jc = tr["judgment_counts"]
        tr_misses = int(jc[5])
        tr_miss_rate = tr_misses / max(int(sum(jc)), 1)
        tr_dn = float(tr["total_downs"]) / max(int(tr["notes"]), 1)
        d_nv = (tr["combined_lazer_acc"] - nv["combined_lazer_acc"]) * 100.0
        lines.append(
            f"| `S = {spd_k}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{tr_miss_rate*100:.2f}% ({tr_misses}) | {tr['max_combo']} | {tr['ln_hold_coverage']*100:.2f}% | "
            f"{tr_dn:.2f} | {nv['combined_lazer_acc']*100:.2f}% (**{d_nv:+.2f} pp**) | "
            f"{rot['combined_lazer_acc']*100:.2f}% | {vo['combined_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Verification & Replay",
        "",
        "```powershell",
        '$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_pure_bio_v2 --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_deep_mb_biochem.py tests/test_level5_ion_gap_channels.py tests/test_level5_pure_bio_v2.py -v",
        "```",
        "",
    ])
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf8")


def run_pure_bio_study(
    *,
    pool_dir: Path = POOL_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
    skip_unseen: bool = False,
) -> dict[str, Any]:
    """Run the complete Pure-Bio Level 5 study: gates, from-scratch sweeps, 7-map + 4-speed + unseen eval."""
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== Pure-Bio Level 5 Closed-Loop Study (`pure-bio-level5-001`) ===", flush=True)

    connectomes = load_v2_connectomes()
    fast_conn = prepare_fast_connectomes(connectomes)

    # 1. Verify all Pure-Bio biophysical gates on default config first
    print("[Stage 1/5] Running Pure-Bio biophysical verification gates...", flush=True)
    g0 = verify_all_pure_bio_gates(connectomes, fast_conn, PURE_BIO_L5_CFG)
    print(f"  Gates: {g0['n_passed']}/{g0['n_total']} PASS -> {g0['gates']}", flush=True)
    if not g0["all_gates_passed"]:
        raise RuntimeError(f"Pure-Bio baseline biophysical gates failed: {g0}")

    # 2. Load shared VRAM stream bank & optic v7 caches
    print("[Stage 2/5] Loading 7-map x 4-speed stream bank & optic v7 caches...", flush=True)
    bank = _ensure_shared_bank(None, pool_dir=pool_dir, conns=connectomes, fconn=fast_conn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    # 3. 100% from-scratch (w = None) GPU sweeps strictly on TRAIN_SLUGS for BOTH compartment_da & global_da
    comp_specs, gda_specs = _build_pure_bio_sweep_arms()
    print("[Stage 3/5] Training B=16 Pure-Bio `compartment_da` arms from scratch (w=None, TRAIN_SLUGS only)...", flush=True)
    comp_sweep = _run_regime_sweep_from_scratch("compartment_da", comp_specs, bank, v7_cache, connectomes, fast_conn, seed=seed)
    print("[Stage 3/5] Training B=16 Pure-Bio `global_da` (1-Ch scalar DA) arms from scratch (w=None, TRAIN_SLUGS only)...", flush=True)
    gda_sweep = _run_regime_sweep_from_scratch("global_da", gda_specs, bank, v7_cache, connectomes, fast_conn, seed=seed)

    # 4. Evaluate BOTH winners on full 7-map S=28 with Naive, MB-Ablated, Rotated, visual_off
    print("[Stage 4/5] Evaluating both Pure-Bio winners on full 7-map S=28 + controls...", flush=True)
    comp_s28 = _eval_7map_s28_with_controls(comp_sweep["winner_cfg"], comp_sweep["winner_weights"], "compartment_da", bank, v7_cache, connectomes, fast_conn, seed=seed)
    gda_s28 = _eval_7map_s28_with_controls(gda_sweep["winner_cfg"], gda_sweep["winner_weights"], "global_da", bank, v7_cache, connectomes, fast_conn, seed=seed)
    print(
        f"  compartment_da S=28 7-map: {comp_s28['trained']['combined_lazer_acc']*100:.2f}% "
        f"(Exact {comp_s28['trained']['exact_keys']*100:.2f}%, Miss {comp_s28['trained']['miss_rate']*100:.2f}%, "
        f"dn/n {comp_s28['trained']['downs_per_note']:.2f}, "
        f"dNv={comp_s28['delta_vs_naive_acc']*100:+.2f} pp, dAb={comp_s28['delta_vs_ablated_acc']*100:+.2f} pp)",
        flush=True,
    )
    print(
        f"  global_da      S=28 7-map: {gda_s28['trained']['combined_lazer_acc']*100:.2f}% "
        f"(Exact {gda_s28['trained']['exact_keys']*100:.2f}%, Miss {gda_s28['trained']['miss_rate']*100:.2f}%, "
        f"dn/n {gda_s28['trained']['downs_per_note']:.2f}, "
        f"dNv={gda_s28['delta_vs_naive_acc']*100:+.2f} pp, dAb={gda_s28['delta_vs_ablated_acc']*100:+.2f} pp)",
        flush=True,
    )
    if skip_unseen:
        for lbl, res_s28, sw in (("compartment_da", comp_s28, comp_sweep), ("global_da", gda_s28, gda_sweep)):
            print(f"  [{lbl}] Per-lane hit rate (7-map S=28): {res_s28['trained']['per_lane_hit_rate']}", flush=True)
            print(f"  [{lbl}] Naive={res_s28['naive']['combined_lazer_acc']*100:.2f}% (per-lane={res_s28['naive']['per_lane_hit_rate']}), Ablated={res_s28['mb_ablated']['combined_lazer_acc']*100:.2f}%, Rotated={res_s28['trained']['rotated_lazer_acc']*100:.2f}%, VO={res_s28['visual_off']['combined_lazer_acc']*100:.2f}%", flush=True)
            print(f"  [{lbl}] Top-5 TRAIN_SLUGS leaderboard:", flush=True)
            for row in sw["leaderboard"][:5]:
                print(f"    {row}", flush=True)
            for pm in res_s28["per_map"]:
                pt = pm["trained"]
                jc = pt["judgment_counts"]
                mr = jc[5] / max(sum(jc), 1)
                dn = pt["total_downs"] / max(pt["notes"], 1)
                print(
                    f"    {pm['slug']:18s}: acc={pt['combined_lazer_acc']*100:6.2f}% "
                    f"exact={pt['exact_keys']*100:6.2f}% miss={mr*100:5.2f}% "
                    f"dn/n={dn:.2f} dn_hz={[round(x,1) for x in pm['dn_hz']]} "
                    f"pb={pm['pure_bio_diag']}",
                    flush=True,
                )
        return dict(compartment_da=comp_s28, global_da=gda_s28)

    # Select overall winner (highest S=28 7-map acc) and evaluate full 4-speed + ONCE-only unseen_human_pick
    if comp_s28["trained"]["combined_lazer_acc"] >= gda_s28["trained"]["combined_lazer_acc"]:
        win_regime = "compartment_da"
        win_sweep = comp_sweep
    else:
        win_regime = "global_da"
        win_sweep = gda_sweep

    print(f"[Stage 5/5] Evaluating winner (`{win_regime}`: {win_sweep['winner_name']}) on 7-map x 4-speed + ONCE-only unseen_human_pick + final gates...", flush=True)
    win_4speed = _eval_7map_4speed(win_sweep["winner_cfg"], win_sweep["winner_weights"], win_regime, bank, v7_cache, connectomes, fast_conn, speeds=ANCHOR_SPEEDS, seed=seed)
    unseen_once = _eval_unseen_once(win_sweep["winner_cfg"], win_sweep["winner_weights"], win_regime, connectomes, fast_conn, speeds=UNSEEN_EVAL_SPEEDS, seed=seed)
    final_gates = verify_all_pure_bio_gates(connectomes, fast_conn, win_sweep["winner_cfg"], weights=win_sweep["winner_weights"])

    # Save weights NPZ (< 2 MB)
    weights_path = save_pure_bio_weights_npz(
        out_dir / "pure_bio_l5_weights.npz",
        win_sweep["winner_weights"],
        regime=win_regime,
        cfg=win_sweep["winner_cfg"],
        meta=dict(
            winner_name=win_sweep["winner_name"],
            train_slugs=list(TRAIN_SLUGS),
            seed=seed,
            git_rev=_safe_git_rev(),
        ),
    )

    # Load Phase 8 reference numbers honestly for comparison
    p8_ref = dict(s28_acc=0.996278, s28_exact=0.995927, s28_miss=0.004299, d_nv_acc=0.459866, d_ab_acc=0.477200, mean_4speed_acc=0.9883)
    if PRIOR_PINNACLE_SUMMARY.exists():
        p8j = json.loads(PRIOR_PINNACLE_SUMMARY.read_text(encoding="utf8"))
        p8_s28 = p8j["best_scratch_multispeed"]["per_speed"]["28"]
        p8_mb = p8j["best_scratch_mb_s28"]
        p8_ref = dict(
            s28_acc=round(float(p8_s28["combined_lazer_acc"]), 6),
            s28_exact=round(float(p8_s28["exact_keys"]), 6),
            s28_miss=round(float(p8_s28["miss_rate"]), 6),
            d_nv_acc=round(float(p8_mb["d_nv_acc"]), 6),
            d_ab_acc=round(float(p8_mb["d_ab_acc"]), 6),
            mean_4speed_acc=round(float(p8j["best_scratch_multispeed"]["overall"]["combined_lazer_acc"]), 6),
        )

    summary = dict(
        study="pure-bio-level5-001",
        git_rev=_safe_git_rev(),
        train_slugs=list(TRAIN_SLUGS),
        held_out_pool_slugs=list(HELD_OUT_POOL_SLUGS),
        anchor_speeds=[float(s) for s in ANCHOR_SPEEDS],
        unseen_eval_speeds=[float(s) for s in UNSEEN_EVAL_SPEEDS],
        winning_regime=win_regime,
        winning_arm=win_sweep["winner_name"],
        winning_cfg=win_sweep["winner_cfg"],
        weights_npz=str(weights_path).replace("\\", "/"),
        weights_npz_bytes=int(weights_path.stat().st_size),
        weights_npz_sha256=sha(weights_path),
        biophysical_gates=final_gates,
        phase8_reference=p8_ref,
        compartment_da=dict(
            winner_name=comp_sweep["winner_name"],
            winner_cfg=comp_sweep["winner_cfg"],
            sweep_leaderboard=comp_sweep["leaderboard"],
            sweep_wall_s=comp_sweep["wall_s"],
            s28_7map=comp_s28,
        ),
        global_da=dict(
            winner_name=gda_sweep["winner_name"],
            winner_cfg=gda_sweep["winner_cfg"],
            sweep_leaderboard=gda_sweep["leaderboard"],
            sweep_wall_s=gda_sweep["wall_s"],
            s28_7map=gda_s28,
        ),
        winner_4speed=win_4speed,
        unseen_human_pick_once=unseen_once,
        total_wall_s=round(time.perf_counter() - t_all, 1),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    _write_pure_bio_readme(summary, out_dir)
    print(f"=== Pure-Bio Level 5 Study DONE in {summary['total_wall_s']:.1f}s -> {out_dir} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-Bio Level 5 Closed-Loop Brain (`pure-bio-level5-001`)")
    parser.add_argument("--verify-gates", action="store_true", help="Run all Pure-Bio biophysical verification gates")
    parser.add_argument("--run-study", action="store_true", help="Run full from-scratch training & benchmark study")
    parser.add_argument("--sweep-only", action="store_true", help="Run from-scratch sweep & 7-map S=28 diagnostics WITHOUT touching unseen_human_pick")
    args = parser.parse_args()
    if args.verify_gates:
        res = verify_all_pure_bio_gates()
        print(json.dumps(res, indent=2))
        if not res["all_gates_passed"]:
            raise SystemExit(1)
    elif args.sweep_only:
        run_pure_bio_study(skip_unseen=True)
    elif args.run_study:
        run_pure_bio_study(skip_unseen=False)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
