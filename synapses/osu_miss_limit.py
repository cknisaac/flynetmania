"""Phase 6A Biological Miss-Rate Limit Campaign (`osu-miss-limit-001`).

100% pixels-only, strictly causal *Drosophila* optic-lobe + Mushroom Body + VNC
recalibration building on Phase 5 (`osu-sub10-miss-goal-001`: `16.80%` 4-speed miss /
`75.53%` Acc / `59.76%` Exact) powered by Fast Trainer v3 (`Level5V2SharedStreamGPU`,
`OsuGpuStreamBank`, Numba `@njit` lamina filters, `batch_rest_consolidation`, and
parallel `verify_candidates_parallel`):
  1. **Fix #1 — Anti-Early-Steal Shaping + MB Coincidence Gating**:
     - Strictly caps ALL training shaping windows inside OD9 (`<= 124.5 ms`) so
       `[-161.5, -124.5 ms]` presses ALWAYS receive `PPL1` aversive punishment (`-1.0`),
       never `PAM` reward.
     - Sweeps `dn4_w` in `[0.00, 0.01, 0.02]` (keeping 100% of `FlyVis` `423-KC`
       feeding the Mushroom Body), and calibrates `g_kc_mbon_exc_ns` (`6.0-8.0`),
       `g_mbon_base_ns` (`0.50-0.58`), `g_bg_inh_ns` (`0.54-0.62`), `k_inh` (`12-18`),
       `cost` (`0.012-0.022`), and `omission_drive` (`0.18-0.32`).
  2. **Fix #2 — Speed-Invariant `L3/Tm9` Tap-vs-LN Discrimination**:
     - Sweeps `asym_l3` `tau_rise_ms` in `[38.0, 50.0, 62.0]` paired with
       `tonic_hold_thresh` in `[0.35, 0.39, 0.43]` (plus `0.36-0.37` boundary),
       sharper `tau_mi1_ms` in `[10.0, 13.0, 16.0]`, crisp `tau_fall_ms = 5.0`, and
       `off_gain` in `[1.5, 2.2]`.
  3. **Fix #3 — Dense `< 120 ms` Bursts & `06_cc_insane` Overlapping LN Heads**:
     - Sweeps `g_lc10_dn_ns` in `[0.8, 1.5, 2.5]` + `g_lc10_vnc_sustain` in
       `[0.24, 0.30, 0.36]` + balanced `dn4_scales` across `k0..k3` + premotor
       `g_mbon32L_to_dn3_ns` / `g_mbon35L_to_dn1_ns` / `g_m20_to_dn0_ns` (`g_lal_to_dn3_ns = 1.30`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_fast_engine import (
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    prepare_fast_connectomes,
    run_v2_fast_cpu,
)
from .level5_v2_fast_trainer import (
    Level5V2SharedStreamGPU,
    OsuGpuStreamBank,
    batch_rest_consolidation,
    fast_asym_l3_sustain,
    fast_compute_dn4_eff,
    verify_all_v2_gates_fast,
    verify_candidates_parallel,
)
from .level5_v2_spaced_training import load_trained_weights_npz, save_trained_weights_npz
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes
from .manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ
from .osu_lamina_miss_goal import (
    HARD_AND_LN_SLUGS,
    STAGE_A_SLUGS,
    STAGE_A_SPEEDS,
    _make_goal_pass,
)
from .osu_mania_fly_arena import (
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    OD9_WINDOWS,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_mi1_bandpass_goal import DENSE_PRIORITY_SLUGS, MANC_GOAL_TARGETS
from .osu_miss_reduction import _summarize_pool_evals
from .osu_precision_push import (
    STAGE2_PREC_U6,
    STAGE3_PREC_U6,
    _score_episode_precision,
    _summarize_multispeed_precision,
)
from .osu_sub10_miss_goal import (
    SUB10_MISS_GOAL_CFG,
    _aggregate_autopsies_v5,
    _attach_mean_hold_ms,
    _worker_manc_3d_sub10,
    build_sub10_cfg,
    compute_miss_autopsy_v5,
)
from .osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    _fmt_pct,
    _rot_speeds,
    _safe_git_rev,
    load_cached_speed_stream,
    speed_tag,
)
from .osu_user_pool_trainer import (
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


# ---------------------------------------------------------------------------
# Constants, Paths, OD9-Bounded Shaping Windows & Locked Config Defaults
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-miss-limit-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "miss_limit_20_30_weights.npz"
PRIOR_SUB10_SUMMARY_JSON = Path("results/osu-sub10-miss-goal-001/summary.json")
PRIOR_SUB10_WEIGHTS_NPZ = Path("results/osu-sub10-miss-goal-001/sub10_miss_20_30_weights.npz")
PRIOR_MI1_WEIGHTS_NPZ = Path("results/osu-mi1-bandpass-goal-001/mi1_bandpass_20_30_weights.npz")
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\spaceseal\.gemini\antigravity\brain\31d880f8-8c26-4add-a794-dc3f5a02197d\scratch"
)

# Strictly OD9-bounded shaping windows (<= 124.5 ms!): [-161.5, -124.5 ms] ALWAYS gets PPL1 (-1.0)
LIMIT_STAGE1_W5: tuple[float, ...] = (18.0, 42.0, 74.0, 100.0, 120.0)
LIMIT_STAGE1_U6: tuple[float, ...] = (1.0, 0.96, 0.85, 0.62, 0.35, -1.0)
LIMIT_STAGE2_W5: tuple[float, ...] = (16.5, 38.5, 70.0, 96.0, 118.0)
LIMIT_STAGE2_U6: tuple[float, ...] = (1.0, 0.90, 0.64, 0.34, 0.14, -1.0)
LIMIT_STAGE3_W5: tuple[float, ...] = tuple(float(x) for x in OD9_WINDOWS[:5])  # (15.5, 37.5, 70.5, 100.5, 124.5)
LIMIT_STAGE3_U6: tuple[float, ...] = tuple(float(x) for x in OD9_UTILITY_6)
LIMIT_STAGE3_PREC_U6: tuple[float, ...] = tuple(float(x) for x in STAGE3_PREC_U6)

# Locked winning config matching Stage C winner `c0_wm12_o28_m68` (`a05_tr38_ahp26_vad30_d01`)
MISS_LIMIT_PATCH: dict = {
    "dn4_w": 0.01,
    "l1_w": 0.132,
    "tau_mi1_ms": 13.0,
    "tau_rise_ms": 38.0,
    "tau_fall_ms": 5.0,
    "off_gain": 1.6,
    "tau_off_ms": 10.0,
    "dn4_scales": [0.0045, 0.0049, 0.0078, 0.0033],
    "dn4_own_mix": 0.99,
    "g_vis_dn_ns": 0.70,
    "g_vpn_dn_drive_ns": 1.54,
    "tau_vpn_ad_s": 0.030,
    "g_vpn_ad": 0.90,
    "dg_vpn_sfa_ns": 0.18,
    "dg_kc_sfa_ns": 0.22,
    "g_apl_max_ns": 1.50,
    "dg_ahp_dn_ns": 0.26,
    "ref_steps": 10,
    "g_lc10_dn_ns": 0.8,
    "g_lc10_vnc_sustain": 0.34,
    "tonic_hold_thresh": 0.34,
    "g_lal_to_dn3_ns": 1.30,
    "g_mbon32L_to_dn3_ns": 1.35,
    "g_mbon35L_to_dn1_ns": 1.90,
    "g_m20_to_dn0_ns": 3.30,
    "g_mbon_base_ns": 0.53,
    "g_bg_inh_ns": 0.58,
    "k_inh": 15.0,
    "cost": 0.016,
    "g_kc_mbon_exc_ns": 7.5,
    "g_kc_mbon_inh_ns": 7.5 * (3.73 / 2.80),
    "g_kcabp_ab_exc_ns": 5.1,
    "g_kcabp_ab_inh_ns": 5.1 * (3.73 / 2.80),
    "homeo_rate": 0.0012,
    "ltm_anchor_rate": 0.025,
}


def build_miss_limit_cfg(patch: dict | None = None, **overrides) -> dict:
    """Build a biophysical config on top of `SUB10_MISS_GOAL_CFG` with Phase 6A patch."""
    cfg = build_sub10_cfg(MISS_LIMIT_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


MISS_LIMIT_CFG: dict = build_miss_limit_cfg()


# ---------------------------------------------------------------------------
# Fast Cached Numba Filters & Shared GPU Bank Helpers
# ---------------------------------------------------------------------------

def get_dn4_eff_fast(
    cache: dict[tuple, np.ndarray],
    slug: str,
    spd: float,
    enc: dict,
    dn4_w: float,
    l1_w: float,
    tau_mi1_ms: float,
) -> np.ndarray:
    """Memoize Numba `fast_compute_dn4_eff` per `(slug, speed, dn4_w, l1_w, tau_mi1_ms)`."""
    key = (
        slug,
        round(float(spd), 4),
        round(float(dn4_w), 6),
        round(float(l1_w), 6),
        round(float(tau_mi1_ms), 4),
    )
    arr = cache.get(key)
    if arr is None:
        arr = fast_compute_dn4_eff(
            enc["dn4"], enc["tonic4"], float(dn4_w), float(l1_w), tau_mi1_ms=float(tau_mi1_ms)
        )
        cache[key] = arr
    return arr


def get_tonic4_eff_fast(
    cache: dict[tuple, np.ndarray],
    slug: str,
    spd: float,
    enc: dict,
    cfg: dict,
) -> np.ndarray:
    """Memoize Numba `fast_asym_l3_sustain` per `(slug, speed, tau_rise, tau_fall, off_gain, tau_off)`."""
    tr = float(cfg["tau_rise_ms"])
    tf = float(cfg["tau_fall_ms"])
    og = float(cfg["off_gain"])
    to = float(cfg["tau_off_ms"])
    key = (slug, round(float(spd), 4), round(tr, 3), round(tf, 3), round(og, 4), round(to, 3))
    arr = cache.get(key)
    if arr is None:
        arr = fast_asym_l3_sustain(
            enc["tonic4"], tau_rise_ms=tr, tau_fall_ms=tf, off_gain=og, tau_off_ms=to
        )
        cache[key] = arr
    return arr


def _ensure_shared_bank(
    bank: OsuGpuStreamBank | None = None,
    *,
    pool_dir: Path = POOL_DIR,
    conns=None,
    fconn=None,
    seed: int = 7201,
) -> OsuGpuStreamBank:
    """Create or reuse the persistent `OsuGpuStreamBank` holding all 7x4 streams in VRAM."""
    if bank is not None:
        return bank
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    b = OsuGpuStreamBank(
        pool_dir=pool_dir,
        speeds=ANCHOR_SPEEDS,
        verify_sha=True,
        audio_seed_base=seed,
        preload_gpu=True,
        connectomes=conns,
        fast_conn=fconn,
        chunk_frames=1000,
    )
    # Pre-cache eval audio (seed 8200 + mi) on GPU as well
    for mi, (slug, _star, _ch) in enumerate(b.pool_charts):
        b.get_audio(slug, aud_seed=8200 + mi)
    return b


# ---------------------------------------------------------------------------
# Stage A: B = 48 One-Shot Shared-VRAM Sweep (Fixes #1 + #2 + #3)
# ---------------------------------------------------------------------------

# Key order: (k0=L1/D, k1=L3/F, k2=L0/J, k3=L2/K). Smaller scale = stronger drive.
_SC_P5 = [0.0054, 0.0051, 0.0082, 0.0036]
_SC_BAL_A = [0.0048, 0.0051, 0.0082, 0.0034]
_SC_BAL_B = [0.0045, 0.0049, 0.0078, 0.0033]
_SC_LIGHT = [0.0056, 0.0054, 0.0086, 0.0038]

_R_INH = 3.73 / 2.80


def _mb(exc: float, ab_exc: float, base: float, bgi: float, k_inh: float = 14.0, cost: float = 0.015) -> dict:
    return {
        "g_kc_mbon_exc_ns": float(exc),
        "g_kc_mbon_inh_ns": float(exc) * _R_INH,
        "g_kcabp_ab_exc_ns": float(ab_exc),
        "g_kcabp_ab_inh_ns": float(ab_exc) * _R_INH,
        "g_mbon_base_ns": float(base),
        "g_bg_inh_ns": float(bgi),
        "k_inh": float(k_inh),
        "cost": float(cost),
    }


def _build_stage_a_specs() -> list[dict]:
    """32 focused anti-early-steal & double-tap-cutting configs within `tonic_gate`-safe bounds."""
    specs: list[dict] = []

    # Group 1 (01..16): Verified double-tap-cutting AHP/VPN-ad/vis70 + tr=38..45 grid
    g1 = [
        ("a01_tr38_ahp28_vad32_v70", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a02_tr42_ahp30_vad34_v70", 0.00, 0.135, 13.0, 42.0, 1.5, 0.33, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.034, 0.30, 0.20, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a03_tr45_ahp32_vad36_v72", 0.01, 0.132, 13.0, 45.0, 1.4, 0.32, 0.8, 0.34, _SC_BAL_A, 0.72, 1.52, 0.036, 0.32, 0.20, 0.24, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.51, 0.61, 17.0, 0.020)),
        ("a04_tr38_ahp28_vad32_d00", 0.00, 0.134, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_B, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("a05_tr38_ahp26_vad30_d01", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_B, 0.70, 1.54, 0.030, 0.26, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.5, 5.1, 0.53, 0.58, 15.0, 0.016)),
        ("a06_tr38_ahp30_vad34_d02", 0.02, 0.130, 13.0, 38.0, 1.5, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.034, 0.30, 0.19, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a07_tr35_ahp28_vad32_d01", 0.01, 0.132, 13.0, 35.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a08_tr34_ahp28_vad32_d00", 0.00, 0.134, 13.0, 34.0, 1.7, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("a09_tr38_ahp28_mi14_v70", 0.01, 0.122, 14.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a10_tr38_ahp28_mi12_v70", 0.01, 0.144, 12.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a11_tr42_ahp28_vad32_lc15", 0.01, 0.132, 13.0, 42.0, 1.5, 0.33, 1.5, 0.32, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a12_tr45_ahp28_vad32_lc15", 0.00, 0.134, 13.0, 45.0, 1.4, 0.32, 1.5, 0.32, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("a13_tr38_ahp30_vad32_kc80", 0.00, 0.134, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.68, 1.52, 0.032, 0.30, 0.19, 0.22, 1.30, 1.85, 3.25, _mb(8.0, 5.4, 0.51, 0.60, 16.0, 0.018)),
        ("a14_tr38_ahp32_vad34_kc80", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.68, 1.52, 0.034, 0.32, 0.20, 0.23, 1.30, 1.85, 3.25, _mb(8.0, 5.4, 0.50, 0.62, 17.0, 0.020)),
        ("a15_tr42_ahp30_vad34_scP5", 0.01, 0.132, 13.0, 42.0, 1.5, 0.33, 0.8, 0.34, _SC_P5, 0.70, 1.54, 0.034, 0.30, 0.19, 0.22, 1.30, 1.85, 3.20, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a16_tr38_ahp28_vad32_scL", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_LIGHT, 0.72, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
    ]

    # Group 2 (17..32): Run 1 top Stage B survivors + precision/anti-double-tap variants
    g2 = [
        ("a17_r1_a46_lc08_s34_tr38", 0.01, 0.132, 13.0, 38.0, 1.5, 0.34, 0.8, 0.34, _SC_BAL_B, 0.68, 1.56, 0.028, 0.24, 0.17, 0.21, 1.35, 1.90, 3.30, _mb(7.4, 5.0, 0.53, 0.58, 15.0, 0.016)),
        ("a18_r1_a46_v70_ahp27_vad31", 0.01, 0.132, 13.0, 38.0, 1.5, 0.34, 0.8, 0.34, _SC_BAL_B, 0.70, 1.54, 0.031, 0.27, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.4, 5.0, 0.52, 0.60, 16.0, 0.018)),
        ("a19_r1_a31_tr38_th34_og16", 0.00, 0.145, 13.0, 38.0, 1.6, 0.34, 1.5, 0.32, _SC_BAL_B, 0.68, 1.56, 0.028, 0.25, 0.18, 0.22, 1.30, 1.85, 3.20, _mb(7.5, 5.1, 0.54, 0.58, 14.0, 0.015)),
        ("a20_r1_a31_ahp28_vad32_v70", 0.00, 0.145, 13.0, 38.0, 1.6, 0.34, 1.5, 0.32, _SC_BAL_B, 0.70, 1.54, 0.032, 0.28, 0.19, 0.22, 1.30, 1.85, 3.25, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a21_r1_a37_tr34_pm1", 0.01, 0.130, 13.0, 34.0, 1.7, 0.34, 0.8, 0.24, _SC_BAL_A, 0.68, 1.56, 0.028, 0.25, 0.18, 0.22, 1.25, 1.85, 3.20, _mb(7.4, 5.0, 0.53, 0.58, 15.0, 0.016)),
        ("a22_r1_a37_ahp28_vad32_v70", 0.01, 0.130, 13.0, 34.0, 1.7, 0.34, 0.8, 0.28, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.25, 1.85, 3.20, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a23_tr38_ahp29_vad33_lc20", 0.01, 0.132, 13.0, 38.0, 1.5, 0.34, 2.0, 0.32, _SC_BAL_A, 0.70, 1.54, 0.033, 0.29, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a24_tr42_ahp29_vad33_lc20", 0.00, 0.135, 13.0, 42.0, 1.5, 0.33, 2.0, 0.32, _SC_BAL_A, 0.70, 1.54, 0.033, 0.29, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("a25_mi16_l110_tr38_ahp28", 0.01, 0.110, 16.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a26_mi16_l112_tr45_ahp30", 0.00, 0.112, 16.0, 45.0, 1.4, 0.32, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.034, 0.30, 0.19, 0.22, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("a27_tr38_ahp32_vad36_v72", 0.00, 0.134, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.72, 1.52, 0.036, 0.32, 0.20, 0.24, 1.35, 1.90, 3.30, _mb(7.8, 5.3, 0.51, 0.61, 17.0, 0.020)),
        ("a28_tr34_ahp32_vad35_v72", 0.01, 0.132, 13.0, 34.0, 1.7, 0.34, 0.8, 0.34, _SC_BAL_A, 0.72, 1.52, 0.035, 0.32, 0.20, 0.24, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.51, 0.61, 17.0, 0.020)),
        ("a29_tr38_ahp28_vad32_k18", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.4, 5.0, 0.50, 0.62, 18.0, 0.022)),
        ("a30_tr42_ahp28_vad32_k18", 0.00, 0.135, 13.0, 42.0, 1.5, 0.33, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.4, 5.0, 0.50, 0.62, 18.0, 0.022)),
        ("a31_tr38_ahp26_vad30_mi11", 0.01, 0.158, 11.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.030, 0.26, 0.18, 0.22, 1.35, 1.90, 3.30, _mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("a32_tr38_ahp28_vad32_aud22", 0.01, 0.132, 13.0, 38.0, 1.6, 0.34, 0.8, 0.34, _SC_BAL_A, 0.70, 1.54, 0.032, 0.28, 0.18, 0.22, 1.35, 1.90, 3.30, {**_mb(7.6, 5.2, 0.52, 0.60, 16.0, 0.018), "aud_syn_scale": 0.22, "g_aud_mbon_exc_ns": 0.90, "g_aud_mbon_inh_ns": 0.90 * _R_INH}),
    ]

    for nm, dw, lw, mi, tr, og, th, lc_dn, lc_s, sc, gvis, gvpn, tvad, ahp, vsfa, ksfa, m32, m35, m20, mb in g1 + g2:
        specs.append({
            "name": nm, "dn4_w": dw, "l1_w": lw, "tau_mi1_ms": mi,
            "tau_rise_ms": tr, "tau_fall_ms": 5.0, "off_gain": og, "tau_off_ms": 10.0,
            "tonic_hold_thresh": th, "g_lc10_dn_ns": lc_dn, "g_lc10_vnc_sustain": lc_s,
            "dn4_scales": sc, "g_vis_dn_ns": gvis, "g_vpn_dn_drive_ns": gvpn,
            "tau_vpn_ad_s": tvad, "dg_ahp_dn_ns": ahp, "dg_vpn_sfa_ns": vsfa, "dg_kc_sfa_ns": ksfa,
            "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": m32, "g_mbon35L_to_dn1_ns": m35, "g_m20_to_dn0_ns": m20,
            **mb,
        })

    assert len(specs) == 32
    return specs


STAGE_A_SPECS: list[dict] = _build_stage_a_specs()


def run_stage_a(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Evaluate 48 Phase-6A configurations for Trained (`sub10_miss`), Naive, and MB-Ablated on `OsuGpuStreamBank` (`S=20, 28`)."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, seed=seed)

    st_prior = load_trained_weights_npz(PRIOR_SUB10_WEIGHTS_NPZ, seed=seed)
    B = len(STAGE_A_SPECS)
    cfgs = [build_miss_limit_cfg(spec) for spec in STAGE_A_SPECS]
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    arm_tr_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_nv_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_ab_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_tr_autopsy: list[list[dict]] = [[] for _ in range(B)]
    max_chunk_replay_s = 0.0

    for spd in STAGE_A_SPEEDS:
        for slug in STAGE_A_SLUGS:
            mi, _star, chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])

            dn4_list = [
                get_dn4_eff_fast(dn4_cache, slug, spd, enc, cfgs[b]["dn4_w"], cfgs[b]["l1_w"], cfgs[b]["tau_mi1_ms"])
                for b in range(B)
            ]
            t4_list = [
                get_tonic4_eff_fast(t4_cache, slug, spd, enc, cfgs[b])
                for b in range(B)
            ]

            for label, use_st, ablate, dest in (
                ("trained", True, False, arm_tr_evals),
                ("naive", False, False, arm_nv_evals),
                ("ablated", True, True, arm_ab_evals),
            ):
                eps = [
                    dict(
                        targets_per_key=enc["targets_per_key"],
                        ln_intervals_per_key=enc["ln_intervals_per_key"],
                        seed=8200 + mi,
                        rng_seed=8200 + mi,
                        training=False,
                        visual_off=False,
                        init_state=st_prior if use_st else None,
                        cfg=dict(cfgs[b], kc_syn_scale=0.0) if ablate else cfgs[b],
                    )
                    for b in range(B)
                ]
                res_b = bank.run_shared_batch(
                    (slug, float(spd)),
                    eps,
                    dn4_per_arm=dn4_list,
                    tonic4_per_arm=t4_list,
                    aud_seed=8200 + mi,
                    skip_scoring=False,
                )
                max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
                for b in range(B):
                    dest[b].append(_score_episode_precision(chart, res_b[b], lead, spd, include_rotated=True))
                    if label == "trained":
                        arm_tr_autopsy[b].append(
                            compute_miss_autopsy_v5(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                        )
            print(f"  [Stage A] {slug} S={int(spd)} (B={B} trained + naive + ablated) done", flush=True)

    rows = []
    for b, spec in enumerate(STAGE_A_SPECS):
        tr_sm = _summarize_pool_evals(arm_tr_evals[b])
        nv_sm = _summarize_pool_evals(arm_nv_evals[b])
        ab_sm = _summarize_pool_evals(arm_ab_evals[b])
        au_sm = _aggregate_autopsies_v5(arm_tr_autopsy[b])
        tr_pr = [r["trained"]["precision"] for r in arm_tr_evals[b]]
        mean_dt = float(np.mean([p["mean_dt_ms"] for p in tr_pr if p.get("mean_dt_ms") is not None]))
        mean_hold = float(np.mean([r["trained"]["mean_hold_ms"] for r in arm_tr_evals[b]]))

        d_nv_acc = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        d_nv_miss = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        d_ab_acc = float(tr_sm["combined_lazer_acc"] - ab_sm["combined_lazer_acc"])
        d_ab_miss = float(ab_sm["miss_rate"] - tr_sm["miss_rate"])
        rot_margin = float(tr_sm["combined_lazer_acc"] - tr_sm["rotated_lazer_acc"])

        map_s28 = {}
        for idx_s, slug in enumerate(STAGE_A_SLUGS):
            ev28 = arm_tr_evals[b][len(STAGE_A_SLUGS) + idx_s]["trained"]
            ev20 = arm_tr_evals[b][idx_s]["trained"]
            au28 = arm_tr_autopsy[b][len(STAGE_A_SLUGS) + idx_s]
            au20 = arm_tr_autopsy[b][idx_s]
            map_s28[slug] = dict(
                s28_acc=round(ev28["combined_lazer_acc"], 4),
                s28_miss=int(ev28["misses"]),
                s28_miss_rate=round(ev28["misses"] / max(sum(ev28["judgment_counts"]), 1), 4),
                s20_acc=round(ev20["combined_lazer_acc"], 4),
                s20_miss=int(ev20["misses"]),
                s20_still_held=au20["miss_causes"]["same_still_held"],
                s28_early_stolen=au28["miss_causes"]["early_stolen"],
                s28_still_held=au28["miss_causes"]["same_still_held"],
            )

        rows.append(
            dict(
                name=spec["name"],
                spec=spec,
                trained=dict(
                    acc=round(tr_sm["combined_lazer_acc"], 6),
                    exact=round(tr_sm["exact_keys"], 6),
                    miss_rate=round(tr_sm["miss_rate"], 6),
                    total_misses=int(tr_sm["total_misses"]),
                    dn_n=round(tr_sm["downs_per_note"], 4),
                    ln_cov=round(tr_sm["ln_hold_coverage"], 4),
                    mean_hold_ms=round(mean_hold, 2),
                    mean_dt_ms=round(mean_dt, 2),
                    rotated_acc=round(tr_sm["rotated_lazer_acc"], 6),
                    rot_margin=round(rot_margin, 6),
                    per_lane=tr_sm["per_lane_hit_rate"],
                    gap_hit_rate=au_sm["gap_hit_rate"],
                    miss_causes=au_sm["miss_causes"],
                    judgment_counts=tr_sm["judgment_counts"],
                ),
                naive=dict(
                    acc=round(nv_sm["combined_lazer_acc"], 6),
                    miss_rate=round(nv_sm["miss_rate"], 6),
                    total_misses=int(nv_sm["total_misses"]),
                    dn_n=round(nv_sm["downs_per_note"], 4),
                ),
                mb_ablated=dict(
                    acc=round(ab_sm["combined_lazer_acc"], 6),
                    miss_rate=round(ab_sm["miss_rate"], 6),
                    total_misses=int(ab_sm["total_misses"]),
                    dn_n=round(ab_sm["downs_per_note"], 4),
                ),
                mb_acc_gain_vs_naive=round(d_nv_acc, 6),
                mb_miss_drop_vs_naive=round(d_nv_miss, 6),
                mb_acc_gain_vs_ablated=round(d_ab_acc, 6),
                mb_miss_drop_vs_ablated=round(d_ab_miss, 6),
                maps=map_s28,
            )
        )

    eligible = [
        r for r in rows
        if r["mb_acc_gain_vs_naive"] >= 0.10
        and r["mb_miss_drop_vs_naive"] >= 0.12
        and r["mb_acc_gain_vs_ablated"] >= 0.12
        and r["mb_miss_drop_vs_ablated"] >= 0.14
        and r["trained"]["dn_n"] <= 1.35
        and r["trained"]["rot_margin"] >= 0.45
        and r["trained"]["ln_cov"] >= 0.40
    ]
    if not eligible:
        eligible = [
            r for r in rows
            if r["mb_acc_gain_vs_naive"] >= 0.10
            and r["mb_miss_drop_vs_naive"] >= 0.12
            and r["mb_acc_gain_vs_ablated"] >= 0.12
            and r["mb_miss_drop_vs_ablated"] >= 0.14
            and r["trained"]["dn_n"] <= 1.42
            and r["trained"]["ln_cov"] >= 0.30
        ]
    if not eligible:
        eligible = rows

    ranked = sorted(
        eligible,
        key=lambda r: (
            -round(r["trained"]["miss_rate"], 6),
            round(r["trained"]["acc"], 6),
            round(r["trained"]["exact"], 6),
        ),
        reverse=True,
    )
    top6 = [r["name"] for r in ranked[:6]]
    for i, r in enumerate(ranked[:8]):
        mc = r["trained"]["miss_causes"]
        print(
            f"  [A #{i+1}] {r['name']}: miss={r['trained']['miss_rate']*100:.2f}% ({r['trained']['total_misses']:,}) "
            f"acc={r['trained']['acc']*100:.2f}% dn/n={r['trained']['dn_n']:.2f} "
            f"stolen={mc['early_stolen']} held={mc['same_still_held']} "
            f"dNv=+{r['mb_acc_gain_vs_naive']*100:.1f}pp dAb=+{r['mb_acc_gain_vs_ablated']*100:.1f}pp",
            flush=True,
        )

    out = dict(
        stage="A",
        wall_s=round(time.perf_counter() - t0, 2),
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        top6=top6,
        ranked=ranked,
        all_rows=rows,
    )
    write(scratch_dir / "stage_a.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage B & Final: Fast Parallel 19/19 Gates + dn4_eff + tonic4 + Shared-VRAM Parity
# ---------------------------------------------------------------------------

def verify_miss_limit_gates_and_parity(
    *,
    conns=None,
    fconn: dict | None = None,
    init_state=None,
    cfg: dict | None = None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Verify `19/19` biophysical gates (`verify_all_v2_gates_fast`), `dn4_eff`/`asym_l3`, `tonic4`, & Shared-GPU vs CPU parity."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(PRIOR_SUB10_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = MISS_LIMIT_CFG

    gate_rep = verify_all_v2_gates_fast(
        cfg,
        connectomes=conns,
        max_workers=6,
        fast_fail=False,
        check_dn4_eff_blank=True,
        check_tonic=True,
        init_state=init_state,
        pool_dir=pool_dir,
        streams_dir=streams_dir,
    )

    ch_ai = parse_osu_4k(pool_dir / "01_aiae_nm.osu")
    enc_ai = load_cached_speed_stream(ch_ai, "01_aiae_nm", 28.0, streams_dir=streams_dir, verify_sha=False)
    ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    enc_om = load_cached_speed_stream(ch_om, "04_cc_omega", 28.0, streams_dir=streams_dir, verify_sha=False)

    dw = float(cfg["dn4_w"])
    lw = float(cfg["l1_w"])
    tau_mi1 = float(cfg["tau_mi1_ms"])
    tau_rise = float(cfg["tau_rise_ms"])
    tau_fall = float(cfg["tau_fall_ms"])
    off_gain = float(cfg["off_gain"])
    tau_off = float(cfg["tau_off_ms"])

    gpu1 = bank.get_engine(1) if bank is not None else Level5V2SharedStreamGPU(
        1, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
    )

    parity = {}
    for slug, ch, enc in (("01_aiae_nm", ch_ai, enc_ai), ("04_cc_omega", ch_om, enc_om)):
        lead = int(enc["lead_in_ms"])
        dur_ms = int(enc["frames"]) * 5
        aud = synthesize_chart_audio_1ms(ch, dur_ms, lead_in_ms=lead, seed=8200).astype(np.float32)
        dn4_eff = fast_compute_dn4_eff(enc["dn4"], enc["tonic4"], dw, lw, tau_mi1_ms=tau_mi1)
        t4_eff = fast_asym_l3_sustain(
            enc["tonic4"], tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_gain, tau_off_ms=tau_off
        )
        rc = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], dn4_eff, enc["targets_per_key"],
            seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud,
            tonic4=t4_eff, ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        rg = gpu1.run_shared_batch(
            [dict(
                targets_per_key=enc["targets_per_key"],
                ln_intervals_per_key=enc["ln_intervals_per_key"],
                seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            )],
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], aud_band=aud,
            dn4_shared=dn4_eff, tonic4_shared=t4_eff, skip_scoring=False,
        )[0]
        sc = score_osu_4k(ch, rc["downs"], rc["ups"], lead_in_ms=lead)
        sg = score_osu_4k(ch, rg["downs"], rg["ups"], lead_in_ms=lead)
        c_acc = float(sc["combined_lazer_acc"])
        g_acc = float(sg["combined_lazer_acc"])
        parity[slug] = dict(
            cpu_acc=round(c_acc, 6),
            cuda_shared_acc=round(g_acc, 6),
            abs_diff=round(abs(c_acc - g_acc), 6),
        )

    parity_ok = all(v["abs_diff"] < 0.03 for v in parity.values())
    dn4_eff_gate = gate_rep.get("dn4_eff_gate", {"passed": False})
    tonic_gate = gate_rep.get("tonic_gate", {"passed": False})
    return dict(
        all_19_gates_passed=bool(gate_rep["all_19_gates_passed"]),
        gates_19=gate_rep["gates"],
        v2_coupled_zero_spontaneous=gate_rep["details"]["v2_coupled_zero_spontaneous"],
        tonic_gate=tonic_gate,
        dn4_eff_gate=dn4_eff_gate,
        cuda_vs_cpu_parity=parity,
        parity_ok=parity_ok,
        gate_wall_s=gate_rep["wall_s"],
        passed=bool(
            gate_rep["all_19_gates_passed"]
            and tonic_gate.get("passed", False)
            and dn4_eff_gate.get("passed", False)
            and parity_ok
        ),
    )


def run_stage_b(
    *,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Screen Top 6 Stage A configs concurrently via `verify_candidates_parallel` (6 cores, `fast_fail=True`)."""
    t0 = time.perf_counter()
    stage_a_path = scratch_dir / "stage_a.json"
    if not stage_a_path.exists():
        raise FileNotFoundError(f"Run Stage A first: missing {stage_a_path}")
    sa = json.loads(stage_a_path.read_text(encoding="utf8"))
    top6_names = sa["top6"]
    spec_map = {s["name"]: s for s in STAGE_A_SPECS}
    top6_specs = [spec_map[nm] for nm in top6_names]
    top6_cfgs = [build_miss_limit_cfg(sp) for sp in top6_specs]

    st_prior = load_trained_weights_npz(PRIOR_SUB10_WEIGHTS_NPZ, seed=seed)
    reports = verify_candidates_parallel(
        top6_cfgs,
        max_workers=6,
        fast_fail=True,
        check_dn4_eff_blank=True,
        check_tonic=True,
        init_state=st_prior,
        pool_dir=POOL_DIR,
        streams_dir=STREAMS_S28_DIR,
    )

    results = []
    passing = []
    for name, spec, rep in zip(top6_names, top6_specs, reports):
        ok19 = bool(rep.get("all_19_gates_passed", False))
        ok_dn4 = bool(rep.get("dn4_eff_gate", {}).get("passed", False))
        ok_ton = bool(rep.get("tonic_gate", {}).get("passed", False))
        ok_all = bool(rep.get("all_gates_passed", False))
        print(
            f"  [Stage B] {name}: 19/19={ok19} | dn4_eff={ok_dn4} | tonic={ok_ton} | "
            f"all={ok_all} ({rep.get('wall_s', 0.0):.1f}s)",
            flush=True,
        )
        results.append(dict(name=name, spec=spec, report=rep))
        if ok_all:
            passing.append(name)

    top4_passing = passing[:4]
    out = dict(
        stage="B",
        wall_s=round(time.perf_counter() - t0, 2),
        passing=passing,
        top4_passing=top4_passing,
        results=results,
    )
    write(scratch_dir / "stage_b.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage C & Stage D: B = 32 Multi-Speed Biological Training & Round-2 Polish
# ---------------------------------------------------------------------------

def _eval_mb_necessity_s28_fast(
    arm_states: list,
    arm_cfgs: list[dict],
    bank: OsuGpuStreamBank,
) -> list[dict]:
    """Evaluate S=28 Trained vs Naive (`w=None`) vs MB-Ablated (`kc_syn_scale=0.0`) for all `B` arms."""
    B = len(arm_states)
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}
    per_arm = [dict(tr=[], nv=[], ab=[]) for _ in range(B)]

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        enc28 = bank.pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_list = [
            get_dn4_eff_fast(dn4_cache, slug, 28.0, enc28, arm_cfgs[b]["dn4_w"], arm_cfgs[b]["l1_w"], arm_cfgs[b]["tau_mi1_ms"])
            for b in range(B)
        ]
        t4_list = [
            get_tonic4_eff_fast(t4_cache, slug, 28.0, enc28, arm_cfgs[b])
            for b in range(B)
        ]
        for mode_k, use_st, ablate in (("tr", True, False), ("nv", False, False), ("ab", True, True)):
            eps = [
                dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    init_state=arm_states[b] if use_st else None,
                    cfg=dict(arm_cfgs[b], kc_syn_scale=0.0) if ablate else arm_cfgs[b],
                )
                for b in range(B)
            ]
            res_b = bank.run_shared_batch(
                (slug, 28.0),
                eps,
                dn4_per_arm=dn4_list,
                tonic4_per_arm=t4_list,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            for b in range(B):
                per_arm[b][mode_k].append(_score_episode_precision(chart, res_b[b], lead, 28.0, include_rotated=True))

    out = []
    for b in range(B):
        tr_sm = _summarize_pool_evals(per_arm[b]["tr"])
        nv_sm = _summarize_pool_evals(per_arm[b]["nv"])
        ab_sm = _summarize_pool_evals(per_arm[b]["ab"])
        d_nv_acc = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        d_nv_miss = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        d_ab_acc = float(tr_sm["combined_lazer_acc"] - ab_sm["combined_lazer_acc"])
        d_ab_miss = float(ab_sm["miss_rate"] - tr_sm["miss_rate"])
        out.append(
            dict(
                tr_acc=round(tr_sm["combined_lazer_acc"], 6),
                nv_acc=round(nv_sm["combined_lazer_acc"], 6),
                ab_acc=round(ab_sm["combined_lazer_acc"], 6),
                tr_miss=round(tr_sm["miss_rate"], 6),
                nv_miss=round(nv_sm["miss_rate"], 6),
                ab_miss=round(ab_sm["miss_rate"], 6),
                d_nv_acc=round(d_nv_acc, 6),
                d_nv_miss=round(d_nv_miss, 6),
                d_ab_acc=round(d_ab_acc, 6),
                d_ab_miss=round(d_ab_miss, 6),
                mb_ok=bool(d_nv_acc >= 0.10 and d_nv_miss >= 0.12 and d_ab_acc >= 0.12 and d_ab_miss >= 0.14),
            )
        )
    return out


def _train_and_eval_arms_multispeed_fast(
    arm_specs: list[dict],
    bank: OsuGpuStreamBank,
    init_lookup: dict[str, tuple[np.ndarray, ...] | None],
    conns,
    *,
    seed: int = 7201,
    tag_prefix: str = "Stage C",
) -> dict:
    """Train `B` arms concurrently on `OsuGpuStreamBank` + `Level5V2SharedStreamGPU` across 7 maps x 4 speeds."""
    t_sweep0 = time.perf_counter()
    bconn, uconn, _, _ = conns
    n_arms = len(arm_specs)
    arm_states = [init_lookup[a["init_weights"]] for a in arm_specs]
    arm_cfgs = [build_miss_limit_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = 0.0

    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    for p_idx in range(max_passes):
        tp0 = time.perf_counter()
        for mi, (slug, star, chart) in enumerate(bank.pool_charts):
            active_idx = []
            for b, arm in enumerate(arm_specs):
                if p_idx < len(arm["schedule"]):
                    s_filt = arm["schedule"][p_idx].get("slugs")
                    if s_filt is None or slug in s_filt:
                        active_idx.append(b)
            if not active_idx:
                continue

            eps = []
            cfgs_p = []
            spds_p = []
            dn4_list = []
            t4_list = []
            all_final_pass = all(p_idx == len(arm_specs[b]["schedule"]) - 1 for b in active_idx)
            skip_sc = not all_final_pass

            for b in active_idx:
                arm_steps[b] += 1
                ps = arm_specs[b]["schedule"][p_idx]
                spd = float(ps["speeds_per_map"][mi])
                spds_p.append(spd)
                enc = bank.pool_streams[(slug, spd)]
                cfg_p = dict(
                    arm_cfgs[b],
                    rate=float(ps["rate"]),
                    omission_drive=float(ps["omission_drive"]),
                    miss_drive=float(ps["miss_drive"]),
                )
                cfgs_p.append(cfg_p)
                dn4_list.append(
                    get_dn4_eff_fast(dn4_cache, slug, spd, enc, cfg_p["dn4_w"], cfg_p["l1_w"], cfg_p["tau_mi1_ms"])
                )
                t4_list.append(get_tonic4_eff_fast(t4_cache, slug, spd, enc, cfg_p))
                eps.append(
                    dict(
                        targets_per_key=enc["targets_per_key"],
                        ln_intervals_per_key=enc["ln_intervals_per_key"],
                        seed=seed + mi,
                        rng_seed=int(seed) * 1000 + arm_steps[b] * 17,
                        training=True,
                        init_state=arm_states[b],
                        cfg=cfg_p,
                        shaping_windows_5=ps["windows_5"],
                        shaping_utility_6=ps["utility_6"],
                    )
                )

            # All arms share (slug, spd) when speeds_per_map[mi] matches across active arms
            if len({round(s, 3) for s in spds_p}) == 1:
                spd0 = spds_p[0]
                res_b = bank.run_shared_batch(
                    (slug, spd0),
                    eps,
                    dn4_per_arm=dn4_list,
                    tonic4_per_arm=t4_list,
                    aud_seed=seed + mi,
                    skip_scoring=skip_sc,
                )
            else:
                # Heterogeneous speed fallback (pack into Level5V2SharedStreamGPU.run_batch)
                eng_het = bank.get_engine(len(active_idx))
                aud_np, _ = bank.get_audio(slug, aud_seed=seed + mi)
                het_eps = []
                for loc_i, b in enumerate(active_idx):
                    enc_i = bank.pool_streams[(slug, spds_p[loc_i])]
                    het_eps.append(
                        dict(
                            eps[loc_i],
                            kc_l=enc_i["kc_l"],
                            kc_r=enc_i["kc_r"],
                            dn4=dn4_list[loc_i],
                            tonic4=t4_list[loc_i],
                            aud_band=aud_np,
                        )
                    )
                res_b = eng_het.run_batch(het_eps, skip_scoring=skip_sc)

            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            lead = int(bank.pool_streams[(slug, 28.0)]["lead_in_ms"])

            rest_states = batch_rest_consolidation(
                [r["state"] for r in res_b],
                bconn,
                uconn,
                cfgs_p,
                rest_s=120.0,
                dpm_5ht_rest=0.55,
                rest_anchor_scale=0.80,
                rest_homeo_scale=1.0,
            )

            for loc_i, b in enumerate(active_idx):
                ps = arm_specs[b]["schedule"][p_idx]
                arm_states[b] = rest_states[loc_i]
                if not skip_sc and res_b[loc_i]["downs"] is not None:
                    sc = score_osu_4k(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                    arm_logs[b].append(
                        dict(
                            pass_num=int(ps["pass"]),
                            stage=ps["stage"],
                            slug=slug,
                            stars=star,
                            scroll_speed=spds_p[loc_i],
                            lazer_acc=round(sc["combined_lazer_acc"], 5),
                            exact_keys=round(sc["exact_keys"], 5),
                            ln_hold_coverage=round(sc["ln_hold_coverage"], 5) if sc["ln_hold_coverage"] is not None else None,
                            misses=int(sc["misses"]),
                            downs_per_note=round(sc["total_downs"] / len(chart.notes), 4),
                            wall_s=float(res_b[loc_i]["wall_s"]),
                        )
                    )
                else:
                    arm_logs[b].append(
                        dict(
                            pass_num=int(ps["pass"]),
                            stage=ps["stage"],
                            slug=slug,
                            stars=star,
                            scroll_speed=spds_p[loc_i],
                            skip_scoring=True,
                            wall_s=float(res_b[loc_i]["wall_s"]),
                        )
                    )

        print(
            f"  [{tag_prefix}] Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s "
            f"(max_replay={max_chunk_replay_s:.4f}s)",
            flush=True,
        )

    sweep_wall_s = round(time.perf_counter() - t_sweep0, 2)

    per_arm_by_speed: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]
    per_arm_autopsy: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]

    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
            enc = bank.pool_streams[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            dn4_list = [
                get_dn4_eff_fast(dn4_cache, slug, spd, enc, arm_cfgs[b]["dn4_w"], arm_cfgs[b]["l1_w"], arm_cfgs[b]["tau_mi1_ms"])
                for b in range(n_arms)
            ]
            t4_list = [get_tonic4_eff_fast(t4_cache, slug, spd, enc, arm_cfgs[b]) for b in range(n_arms)]
            eps = [
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=False,
                    init_state=arm_states[b],
                    cfg=arm_cfgs[b],
                )
                for b in range(n_arms)
            ]
            res_b = bank.run_shared_batch(
                (slug, float(spd)),
                eps,
                dn4_per_arm=dn4_list,
                tonic4_per_arm=t4_list,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            for b in range(n_arms):
                per_arm_by_speed[b][spd].append(
                    _score_episode_precision(chart, res_b[b], lead, spd, include_rotated=True)
                )
                per_arm_autopsy[b][spd].append(
                    compute_miss_autopsy_v5(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                )

    arm_summaries = [_summarize_multispeed_precision(evs) for evs in per_arm_by_speed]
    mb_checks = _eval_mb_necessity_s28_fast(arm_states, arm_cfgs, bank)

    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["downs_per_note"] <= 1.35
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.50
    ]
    if not eligible:
        eligible = [
            b for b, ms in enumerate(arm_summaries)
            if mb_checks[b]["mb_ok"]
            and ms["overall"]["downs_per_note"] <= 1.35
            and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.49
        ]
    if not eligible:
        eligible = [b for b, ms in enumerate(arm_summaries) if mb_checks[b]["mb_ok"] and ms["overall"]["downs_per_note"] <= 1.38]
    if not eligible:
        eligible = list(range(n_arms))

    win_idx = max(
        eligible,
        key=lambda b: (
            -round(float(arm_summaries[b]["overall"]["miss_rate"]), 6),
            round(float(arm_summaries[b]["overall"]["combined_lazer_acc"]), 6),
            round(float(arm_summaries[b]["overall"]["exact_keys"]), 6),
            round(float(arm_summaries[b]["overall"]["share_300_plus"]), 6),
        ),
    )

    return dict(
        sweep_wall_s=sweep_wall_s,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        win_idx=win_idx,
        arm_states=arm_states,
        arm_cfgs=arm_cfgs,
        arm_logs=arm_logs,
        arm_summaries=arm_summaries,
        mb_checks=mb_checks,
        per_arm_by_speed=per_arm_by_speed,
        per_arm_autopsy=per_arm_autopsy,
    )


def _schedule_12pass_limit(omit_hi: float = 0.28, miss_hi: float = 0.72) -> list[dict]:
    """12-pass strictly OD9-bounded (`<= 124.5 ms`) schedule with `S=20` & `05/06/07` focus."""
    o0 = max(0.16, omit_hi - 0.08)
    o1 = max(0.18, omit_hi - 0.04)
    return [
        _make_goal_pass(1, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 11.0, o0, miss_hi, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 9.5, o0, miss_hi * 0.96, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_s20_hard", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 8.2, o0, miss_hi * 0.98, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 7.2, o1, miss_hi * 0.90, _rot_speeds(2)),
        _make_goal_pass(5, "stage1_dense0567", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 6.2, o1, miss_hi * 0.90, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "stage2_tighten", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 5.0, o1, miss_hi * 0.68, _rot_speeds(0, offset=1)),
        _make_goal_pass(7, "stage2_s20_0567", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.0, omit_hi * 0.90, miss_hi * 0.65, (20.0,) * 7, slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(8, "stage2_hard_focus", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 3.2, omit_hi * 0.94, miss_hi * 0.55, _rot_speeds(1, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_U6, 2.3, omit_hi, miss_hi * 0.40, _rot_speeds(2, offset=1)),
        _make_goal_pass(10, "stage3_dense_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 1.6, omit_hi, miss_hi * 0.34, _rot_speeds(3, offset=1), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(11, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 1.1, omit_hi, miss_hi * 0.30, _rot_speeds(0, offset=2)),
        _make_goal_pass(12, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.7, omit_hi, miss_hi * 0.26, _rot_speeds(1, offset=2)),
    ]


def _schedule_16pass_limit(omit_hi: float = 0.28, miss_hi: float = 0.76, dense_extra: bool = True) -> list[dict]:
    """16-pass strictly OD9-bounded (`<= 124.5 ms`) deep training schedule."""
    o0 = max(0.16, omit_hi - 0.10)
    o1 = max(0.18, omit_hi - 0.06)
    o2 = max(0.20, omit_hi - 0.03)
    return [
        _make_goal_pass(1, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 13.0, o0, miss_hi, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 11.5, o0, miss_hi * 0.96, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_s20_hard", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 10.0, o0, miss_hi * 0.98, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "stage1_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 8.8, o1, miss_hi * 0.90, _rot_speeds(2)),
        _make_goal_pass(5, "stage1_dense0567", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 7.8, o1, miss_hi * 0.92, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "stage1_s20_0567", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 6.8, o1, miss_hi * 0.88, (20.0,) * 7, slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(7, "stage1_s25_0567", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 5.8, o1, miss_hi * 0.84, (25.0,) * 7, slugs=DENSE_PRIORITY_SLUGS if dense_extra else HARD_AND_LN_SLUGS),
        _make_goal_pass(8, "stage2_tighten", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.9, o2, miss_hi * 0.68, _rot_speeds(0, offset=1)),
        _make_goal_pass(9, "stage2_hard_focus", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.1, o2, miss_hi * 0.64, _rot_speeds(1, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(10, "stage2_dense0567", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 3.4, o2, miss_hi * 0.58, _rot_speeds(2, offset=1), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(11, "stage2_s20_hard", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 2.7, omit_hi * 0.96, miss_hi * 0.48, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(12, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_U6, 2.1, omit_hi, miss_hi * 0.38, _rot_speeds(3, offset=1)),
        _make_goal_pass(13, "stage3_hard_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 1.5, omit_hi, miss_hi * 0.33, _rot_speeds(0, offset=2), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(14, "stage3_dense_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 1.1, omit_hi, miss_hi * 0.29, _rot_speeds(1, offset=2), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(15, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.85, omit_hi, miss_hi * 0.26, _rot_speeds(2, offset=2)),
        _make_goal_pass(16, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.65, omit_hi, miss_hi * 0.24, _rot_speeds(3, offset=2)),
    ]


def build_stage_c_arm_specs(top4_specs: list[dict]) -> list[dict]:
    """Build 32 Stage C arms across Top 4 `19/19`-gate Stage B configs, `naive` vs `sub10_miss` init, `12-16` passes & `omission`/`miss`/`cost`."""
    cfgs_4 = [dict(top4_specs[i % len(top4_specs)]) for i in range(4)]
    specs: list[dict] = []

    # First 24 arms: 4 configs x 6 variants (naive 16p, warm 16p, naive 12p, warm 12p, naive omit=0.22/0.30, warm omit=0.28/0.32)
    for idx_c, cfg_p in enumerate(cfgs_4):
        cname = cfg_p["name"]
        specs.extend([
            {
                "name": f"c{idx_c}_nv16_o26_m76",
                "label": f"{cname} | 16p Naive (w=None, omit=0.26, miss=0.76)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.023},
                "schedule": _schedule_16pass_limit(omit_hi=0.26, miss_hi=0.76),
            },
            {
                "name": f"c{idx_c}_nv16_o20_m82",
                "label": f"{cname} | 16p Naive Miss-Push (w=None, omit=0.20, miss=0.82)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.023},
                "schedule": _schedule_16pass_limit(omit_hi=0.20, miss_hi=0.82),
            },
            {
                "name": f"c{idx_c}_wm16_o26_m72",
                "label": f"{cname} | 16p Warm (sub10_miss, omit=0.26, miss=0.72)",
                "cfg_name": cname,
                "init_weights": "sub10_miss",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_16pass_limit(omit_hi=0.26, miss_hi=0.72),
            },
            {
                "name": f"c{idx_c}_wm16_o30_m66",
                "label": f"{cname} | 16p Warm Anti-Steal (sub10_miss, omit=0.30, miss=0.66)",
                "cfg_name": cname,
                "init_weights": "sub10_miss",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_16pass_limit(omit_hi=0.30, miss_hi=0.66),
            },
            {
                "name": f"c{idx_c}_nv12_o24_m76",
                "label": f"{cname} | 12p Naive (w=None, omit=0.24, miss=0.76)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_12pass_limit(omit_hi=0.24, miss_hi=0.76),
            },
            {
                "name": f"c{idx_c}_wm12_o28_m68",
                "label": f"{cname} | 12p Warm (sub10_miss, omit=0.28, miss=0.68)",
                "cfg_name": cname,
                "init_weights": "sub10_miss",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_12pass_limit(omit_hi=0.28, miss_hi=0.68),
            },
        ])

    # Remaining 8 arms: targeted anti-double-tap / MB / cost / k_inh / omission variants on top 2 configs
    c0, c1 = cfgs_4[0], cfgs_4[1]
    specs.extend([
        {
            "name": "c_x1_c0_nv14_ahp30_vad34",
            "label": f"{c0['name']} | 14p Naive Anti-DoubleTap (ahp=0.30, vad=0.034, omit=0.26)",
            "cfg_name": c0["name"], "init_weights": "naive", "cfg_patch": c0,
            "cfg_overrides": {"dg_ahp_dn_ns": 0.30, "tau_vpn_ad_s": 0.034, "cost": 0.018, "k_inh": 16.0, "homeo_rate": 0.0011, "ltm_anchor_rate": 0.023},
            "schedule": _schedule_16pass_limit(omit_hi=0.26, miss_hi=0.76)[:12] + [
                _make_goal_pass(13, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.9, 0.26, 0.22, _rot_speeds(2, offset=2)),
                _make_goal_pass(14, "stage3_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.65, 0.26, 0.20, _rot_speeds(3, offset=2)),
            ],
        },
        {
            "name": "c_x2_c0_nv12_v71_ahp29",
            "label": f"{c0['name']} | 12p Naive Crisp-Vis (vis=0.71, vpn=1.53, ahp=0.29, omit=0.25)",
            "cfg_name": c0["name"], "init_weights": "naive", "cfg_patch": c0,
            "cfg_overrides": {"g_vis_dn_ns": 0.71, "g_vpn_dn_drive_ns": 1.53, "dg_ahp_dn_ns": 0.29, "tau_vpn_ad_s": 0.033, "homeo_rate": 0.0012, "ltm_anchor_rate": 0.024},
            "schedule": _schedule_12pass_limit(omit_hi=0.25, miss_hi=0.78),
        },
        {
            "name": "c_x3_c0_wm12_c020_ahp30",
            "label": f"{c0['name']} | 12p Warm Tight-Gate (ahp=0.30, cost=0.020, k_inh=16, omit=0.30)",
            "cfg_name": c0["name"], "init_weights": "sub10_miss", "cfg_patch": c0,
            "cfg_overrides": {"dg_ahp_dn_ns": 0.30, "tau_vpn_ad_s": 0.034, "cost": 0.020, "k_inh": 16.0, "homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
            "schedule": _schedule_12pass_limit(omit_hi=0.30, miss_hi=0.68),
        },
        {
            "name": "c_x4_c0_nv16_kc80_ab54",
            "label": f"{c0['name']} | 16p Naive Strong-MB (kc=8.0, ab=5.4, ahp=0.28, omit=0.25)",
            "cfg_name": c0["name"], "init_weights": "naive", "cfg_patch": c0,
            "cfg_overrides": {
                "dg_ahp_dn_ns": 0.28, "tau_vpn_ad_s": 0.032,
                "g_kc_mbon_exc_ns": 8.0, "g_kc_mbon_inh_ns": 8.0 * _R_INH,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * _R_INH,
                "homeo_rate": 0.0011, "ltm_anchor_rate": 0.023,
            },
            "schedule": _schedule_16pass_limit(omit_hi=0.25, miss_hi=0.76),
        },
        {
            "name": "c_x5_c1_nv12_v71_ahp29",
            "label": f"{c1['name']} | 12p Naive Crisp-Vis (vis=0.71, vpn=1.53, ahp=0.29, omit=0.25)",
            "cfg_name": c1["name"], "init_weights": "naive", "cfg_patch": c1,
            "cfg_overrides": {"g_vis_dn_ns": 0.71, "g_vpn_dn_drive_ns": 1.53, "dg_ahp_dn_ns": 0.29, "tau_vpn_ad_s": 0.033, "homeo_rate": 0.0012, "ltm_anchor_rate": 0.024},
            "schedule": _schedule_12pass_limit(omit_hi=0.25, miss_hi=0.78),
        },
        {
            "name": "c_x6_c1_nv16_c018_k16",
            "label": f"{c1['name']} | 16p Naive Anti-Steal (cost=0.018, k_inh=16, ahp=0.28, omit=0.28)",
            "cfg_name": c1["name"], "init_weights": "naive", "cfg_patch": c1,
            "cfg_overrides": {"dg_ahp_dn_ns": 0.28, "cost": 0.018, "k_inh": 16.0, "homeo_rate": 0.0011, "ltm_anchor_rate": 0.023},
            "schedule": _schedule_16pass_limit(omit_hi=0.28, miss_hi=0.74),
        },
        {
            "name": "c_x7_c1_wm12_c020_ahp30",
            "label": f"{c1['name']} | 12p Warm Tight-Gate (ahp=0.30, cost=0.020, k_inh=16, omit=0.30)",
            "cfg_name": c1["name"], "init_weights": "sub10_miss", "cfg_patch": c1,
            "cfg_overrides": {"dg_ahp_dn_ns": 0.30, "tau_vpn_ad_s": 0.034, "cost": 0.020, "k_inh": 16.0, "homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
            "schedule": _schedule_12pass_limit(omit_hi=0.30, miss_hi=0.68),
        },
        {
            "name": "c_x8_c0_nv12_sc_balA_o26",
            "label": f"{c0['name']} | 12p Naive Balanced (ahp=0.28, vad=0.033, omit=0.26, miss=0.78)",
            "cfg_name": c0["name"], "init_weights": "naive", "cfg_patch": c0,
            "cfg_overrides": {"dg_ahp_dn_ns": 0.28, "tau_vpn_ad_s": 0.033, "homeo_rate": 0.0012, "ltm_anchor_rate": 0.024},
            "schedule": _schedule_12pass_limit(omit_hi=0.26, miss_hi=0.78),
        },
    ])
    assert len(specs) == 32
    return specs


def run_stage_c(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Run Stage C B=32 multi-speed (`S=20,25,28,30`) deep biological training sweep."""
    t0 = time.perf_counter()
    stage_b_path = scratch_dir / "stage_b.json"
    if not stage_b_path.exists():
        raise FileNotFoundError(f"Run Stage B first: missing {stage_b_path}")
    sb = json.loads(stage_b_path.read_text(encoding="utf8"))
    passing_specs = [r["spec"] for r in sb["results"] if r["report"].get("all_gates_passed")]
    if not passing_specs:
        raise RuntimeError("No Stage B configs passed 19/19 biophysical gates!")

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)

    arm_specs = build_stage_c_arm_specs(passing_specs[:4])
    st_sub10 = load_trained_weights_npz(PRIOR_SUB10_WEIGHTS_NPZ, seed=seed)
    st_mi1 = load_trained_weights_npz(PRIOR_MI1_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"sub10_miss": st_sub10, "mi1_bandpass": st_mi1, "naive": None}

    res = _train_and_eval_arms_multispeed_fast(
        arm_specs, bank, init_lookup, conns, seed=seed, tag_prefix="Stage C"
    )

    win_idx = res["win_idx"]
    win_spec = arm_specs[win_idx]
    win_state = res["arm_states"][win_idx]
    win_cfg = res["arm_cfgs"][win_idx]
    save_trained_weights_npz(scratch_dir / "stage_c_winner.npz", {seed: win_state})

    arm_rows = [
        dict(
            name=arm_specs[b]["name"],
            label=arm_specs[b]["label"],
            cfg_name=arm_specs[b]["cfg_name"],
            init_weights=arm_specs[b]["init_weights"],
            n_passes=len(arm_specs[b]["schedule"]),
            n_episodes=len(res["arm_logs"][b]),
            cfg_overrides=arm_specs[b]["cfg_overrides"],
            mb_necessity_s28=res["mb_checks"][b],
            multispeed=res["arm_summaries"][b],
        )
        for b in range(len(arm_specs))
    ]

    win_map_breakdown = {}
    for mi, (slug, _star, _ch) in enumerate(bank.pool_charts):
        win_map_breakdown[slug] = {}
        for spd in ANCHOR_SPEEDS:
            sk = f"{int(round(spd))}"
            ev = res["per_arm_by_speed"][win_idx][spd][mi]["trained"]
            au = res["per_arm_autopsy"][win_idx][spd][mi]
            win_map_breakdown[slug][sk] = dict(
                acc=ev["combined_lazer_acc"],
                exact=ev["exact_keys"],
                misses=ev["misses"],
                notes=ev["notes"],
                lns=ev["lns"],
                dn_n=ev["downs_per_note"],
                ln_cov=ev["ln_hold_coverage"],
                mean_hold_ms=ev["mean_hold_ms"],
                mean_dt_ms=ev["precision"]["mean_dt_ms"],
                per_lane={L: ev["breakdown"]["per_lane"][L]["hit_rate"] for L in ("L0", "L1", "L2", "L3")},
                gap_hit_rate=au["gap_hit_rate"],
                miss_causes=au["miss_causes"],
            )

    ov = res["arm_summaries"][win_idx]["overall"]
    print(
        f"  [Stage C Winner] {win_spec['name']}: miss={ov['miss_rate']*100:.2f}% ({ov['total_misses']:,}) "
        f"acc={ov['combined_lazer_acc']*100:.2f}% exact={ov['exact_keys']*100:.2f}% dn/n={ov['downs_per_note']:.2f}",
        flush=True,
    )

    out = dict(
        stage="C",
        wall_s=round(time.perf_counter() - t0, 2),
        sweep_wall_s=res["sweep_wall_s"],
        max_chunk_replay_s=res["max_chunk_replay_s"],
        winning_idx=win_idx,
        winning_arm=win_spec["name"],
        winning_spec=win_spec,
        winning_cfg=win_cfg,
        winning_mb_s28=res["mb_checks"][win_idx],
        winning_multispeed=res["arm_summaries"][win_idx],
        winning_map_breakdown=win_map_breakdown,
        winning_logs=res["arm_logs"][win_idx],
        arms=arm_rows,
        arm_specs=arm_specs,
    )
    write(scratch_dir / "stage_c.json", out)
    return out


def build_stage_d_arm_specs(win_cfg: dict) -> list[dict]:
    """Build 32 Round-2 MB-gated polish arms around Stage C winner targeting remaining miss buckets."""
    keep_keys = (
        "dn4_w", "l1_w", "tau_mi1_ms", "tau_rise_ms", "tau_fall_ms", "off_gain", "tau_off_ms",
        "dn4_scales", "dn4_own_mix", "g_vis_dn_ns", "g_vpn_dn_drive_ns",
        "tau_vpn_ad_s", "g_vpn_ad", "dg_vpn_sfa_ns", "dg_kc_sfa_ns", "g_apl_max_ns",
        "dg_ahp_dn_ns", "ref_steps", "g_lc10_dn_ns", "g_lc10_vnc_sustain", "tonic_hold_thresh",
        "g_lal_to_dn3_ns", "g_mbon32L_to_dn3_ns", "g_mbon35L_to_dn1_ns", "g_m20_to_dn0_ns",
        "g_mbon_base_ns", "g_bg_inh_ns", "k_inh", "cost",
        "g_kc_mbon_exc_ns", "g_kc_mbon_inh_ns", "g_kcabp_ab_exc_ns", "g_kcabp_ab_inh_ns",
        "aud_syn_scale", "g_aud_mbon_exc_ns", "g_aud_mbon_inh_ns",
    )
    base_patch = {k: win_cfg[k] for k in keep_keys if k in win_cfg}
    lw = float(win_cfg["l1_w"])
    mi = float(win_cfg["tau_mi1_ms"])
    tr = float(win_cfg["tau_rise_ms"])
    th = float(win_cfg["tonic_hold_thresh"])
    lc_dn = float(win_cfg["g_lc10_dn_ns"])
    lc_s = float(win_cfg["g_lc10_vnc_sustain"])
    sc = list(win_cfg["dn4_scales"])
    kc_e = float(win_cfg["g_kc_mbon_exc_ns"])
    ab_e = float(win_cfg["g_kcabp_ab_exc_ns"])
    mb_b = float(win_cfg["g_mbon_base_ns"])
    bgi = float(win_cfg["g_bg_inh_ns"])
    ki = float(win_cfg["k_inh"])
    cst = float(win_cfg["cost"])

    def _r2_sched(omit: float = 0.26, miss: float = 0.48, lr_s: float = 1.0, s20_extra: bool = True) -> list[dict]:
        passes = [
            _make_goal_pass(1, "r2_od9_miss", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 4.5 * lr_s, omit * 0.72, miss + 0.18, _rot_speeds(0)),
            _make_goal_pass(2, "r2_s20_dense", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 3.8 * lr_s, omit * 0.75, miss + 0.16, (20.0,) * 7, slugs=DENSE_PRIORITY_SLUGS),
            _make_goal_pass(3, "r2_tighten", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 3.0 * lr_s, omit * 0.85, miss + 0.08, _rot_speeds(1)),
            _make_goal_pass(4, "r2_hard_focus", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 2.3 * lr_s, omit * 0.88, miss + 0.06, _rot_speeds(2), slugs=HARD_AND_LN_SLUGS),
        ]
        if s20_extra:
            passes.append(
                _make_goal_pass(5, "r2_s20_hard", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 1.8 * lr_s, omit * 0.90, miss + 0.04, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS)
            )
        passes.extend([
            _make_goal_pass(len(passes) + 1, "r2_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_U6, 1.3 * lr_s, omit, miss * 0.65, _rot_speeds(3)),
            _make_goal_pass(len(passes) + 2, "r2_od9_polish", LIMIT_STAGE3_W5, LIMIT_STAGE3_PREC_U6, 0.75 * lr_s, omit + 0.02, miss * 0.50, _rot_speeds(0, offset=2)),
        ])
        return passes

    sc_boost = [round(sc[0] * 0.94, 5), round(sc[1] * 0.96, 5), round(sc[2] * 0.98, 5), round(sc[3] * 0.94, 5)]
    sc_k0 = [round(sc[0] * 0.90, 5), sc[1], sc[2], round(sc[3] * 0.96, 5)]
    sc_light = [round(x * 1.04, 5) for x in sc]

    variants = [
        ("d01_gentle_core", {}, (0.26, 0.46, 0.85)),
        ("d02_miss_push", {"cost": max(0.012, cst - 0.002)}, (0.22, 0.54, 1.0)),
        ("d03_antisteal_omit", {"cost": min(0.022, cst + 0.002), "k_inh": min(18.0, ki + 1.5)}, (0.30, 0.42, 1.0)),
        ("d04_dn4w00", {"dn4_w": 0.00, "l1_w": round(lw * 1.03, 4)}, (0.26, 0.48, 1.0)),
        ("d05_dn4w02", {"dn4_w": 0.02, "l1_w": round(lw * 0.98, 4)}, (0.26, 0.48, 1.0)),
        ("d06_l1_up10", {"l1_w": round(lw * 1.10, 4)}, (0.26, 0.48, 1.0)),
        ("d07_l1_dn08", {"l1_w": round(lw * 0.92, 4)}, (0.26, 0.48, 1.0)),
        ("d08_mi1_crisp", {"tau_mi1_ms": max(10.0, mi - 2.5), "l1_w": round(lw * mi / max(10.0, mi - 2.5), 4)}, (0.26, 0.48, 1.0)),
        ("d09_tr_up_th_dn", {"tau_rise_ms": min(46.0, tr + 5.0), "tonic_hold_thresh": round(max(0.32, th - 0.01), 3)}, (0.26, 0.48, 1.0)),
        ("d10_tr_dn_th_dn", {"tau_rise_ms": max(30.0, tr - 5.0), "tonic_hold_thresh": round(max(0.32, th - 0.01), 3)}, (0.26, 0.48, 1.0)),
        ("d11_th_up01", {"tonic_hold_thresh": round(min(0.35, th + 0.01), 3)}, (0.26, 0.48, 1.0)),
        ("d12_th_dn02", {"tonic_hold_thresh": round(max(0.32, th - 0.02), 3)}, (0.26, 0.48, 1.0)),
        ("d13_off_crisp", {"off_gain": 1.6, "tau_fall_ms": 5.0, "tau_off_ms": 9.0}, (0.26, 0.48, 1.0)),
        ("d14_lc08_s34", {"g_lc10_dn_ns": 0.8, "g_lc10_vnc_sustain": 0.34}, (0.26, 0.48, 1.0)),
        ("d15_lc20_s32", {"g_lc10_dn_ns": 2.0, "g_lc10_vnc_sustain": 0.32}, (0.26, 0.48, 1.0)),
        ("d16_lc_s_up", {"g_lc10_dn_ns": max(0.8, lc_dn - 0.4), "g_lc10_vnc_sustain": min(0.36, lc_s + 0.04)}, (0.26, 0.48, 1.0)),
        ("d17_sc_boost", {"dn4_scales": sc_boost}, (0.25, 0.50, 1.0)),
        ("d18_sc_k0", {"dn4_scales": sc_k0}, (0.25, 0.50, 1.0)),
        ("d19_sc_light", {"dn4_scales": sc_light}, (0.26, 0.48, 1.0)),
        ("d20_mb_tight", {"g_mbon_base_ns": max(0.50, mb_b - 0.02), "g_bg_inh_ns": min(0.62, bgi + 0.02)}, (0.26, 0.48, 1.0)),
        ("d21_mb_open", {"g_mbon_base_ns": min(0.58, mb_b + 0.02), "g_bg_inh_ns": max(0.54, bgi - 0.02)}, (0.24, 0.50, 1.0)),
        ("d22_kc_up", {"g_kc_mbon_exc_ns": min(8.2, kc_e + 0.5), "g_kc_mbon_inh_ns": min(8.2, kc_e + 0.5) * _R_INH, "g_kcabp_ab_exc_ns": min(5.6, ab_e + 0.35), "g_kcabp_ab_inh_ns": min(5.6, ab_e + 0.35) * _R_INH}, (0.26, 0.48, 1.0)),
        ("d23_kc_dn", {"g_kc_mbon_exc_ns": max(6.0, kc_e - 0.5), "g_kc_mbon_inh_ns": max(6.0, kc_e - 0.5) * _R_INH, "g_kcabp_ab_exc_ns": max(4.2, ab_e - 0.35), "g_kcabp_ab_inh_ns": max(4.2, ab_e - 0.35) * _R_INH}, (0.26, 0.48, 1.0)),
        ("d24_premotor_up", {"g_mbon32L_to_dn3_ns": 1.38, "g_mbon35L_to_dn1_ns": 1.92, "g_m20_to_dn0_ns": 3.35}, (0.26, 0.48, 1.0)),
        ("d25_vis_up_vpn_dn", {"g_vis_dn_ns": 0.70, "g_vpn_dn_drive_ns": 1.54}, (0.26, 0.48, 1.0)),
        ("d26_vis_dn_kc_up", {"g_vis_dn_ns": 0.62, "g_kc_mbon_exc_ns": min(8.2, kc_e + 0.4), "g_kc_mbon_inh_ns": min(8.2, kc_e + 0.4) * _R_INH}, (0.26, 0.48, 1.0)),
        ("d27_ahp_vad_up", {"dg_ahp_dn_ns": min(0.35, round(float(win_cfg["dg_ahp_dn_ns"]) + 0.03, 3)), "tau_vpn_ad_s": min(0.038, round(float(win_cfg["tau_vpn_ad_s"]) + 0.003, 4))}, (0.26, 0.48, 1.0)),
        ("d28_aud22", {"aud_syn_scale": 0.22, "g_aud_mbon_exc_ns": 0.90, "g_aud_mbon_inh_ns": 0.90 * _R_INH}, (0.26, 0.48, 1.0)),
        ("d29_lr_hi", {}, (0.25, 0.50, 1.25)),
        ("d30_lr_lo", {}, (0.27, 0.44, 0.65)),
        ("d31_combo_s20_dense", {"dn4_scales": sc_boost, "g_lc10_dn_ns": 0.8, "g_lc10_vnc_sustain": 0.34, "off_gain": 2.1, "tau_fall_ms": 5.0}, (0.24, 0.52, 1.0)),
        ("d32_combo_antisteal", {"dn4_w": 0.00, "g_mbon_base_ns": max(0.50, mb_b - 0.02), "g_bg_inh_ns": min(0.62, bgi + 0.02), "cost": min(0.022, cst + 0.002)}, (0.30, 0.44, 1.0)),
    ]

    arms = []
    for nm, ov, (om, ms, lrs) in variants:
        arms.append(
            {
                "name": nm,
                "label": f"R2 {nm}",
                "init_weights": "stage_c_winner",
                "cfg_patch": base_patch,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024, **ov},
                "schedule": _r2_sched(omit=om, miss=ms, lr_s=lrs),
            }
        )
    assert len(arms) == 32
    return arms


def run_stage_d(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Run Stage D Round-2 B=32 miss-autopsy polish sweep and compare strictly against Stage C winner."""
    t0 = time.perf_counter()
    sc_path = scratch_dir / "stage_c.json"
    st_c_path = scratch_dir / "stage_c_winner.npz"
    if not sc_path.exists() or not st_c_path.exists():
        raise FileNotFoundError("Run Stage C first")
    sc = json.loads(sc_path.read_text(encoding="utf8"))
    st_c = load_trained_weights_npz(st_c_path, seed=seed)
    c_ov = sc["winning_multispeed"]["overall"]

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)

    arm_specs = build_stage_d_arm_specs(sc["winning_cfg"])
    init_lookup = {"stage_c_winner": st_c}
    res = _train_and_eval_arms_multispeed_fast(
        arm_specs, bank, init_lookup, conns, seed=seed, tag_prefix="Stage D"
    )

    d_win_idx = res["win_idx"]
    d_ov = res["arm_summaries"][d_win_idx]["overall"]
    d_cfg = res["arm_cfgs"][d_win_idx]
    d_state = res["arm_states"][d_win_idx]
    d_mb = res["mb_checks"][d_win_idx]

    d_gates = verify_miss_limit_gates_and_parity(
        conns=conns, fconn=fconn, init_state=d_state, cfg=d_cfg, pool_dir=pool_dir, bank=bank
    )

    c_mb_ok = bool(sc.get("winning_mb_s28", {}).get("mb_ok", False))
    strictly_beats_c = bool(
        d_gates["passed"]
        and d_mb["mb_ok"]
        and (
            (not c_mb_ok)
            or (d_ov["miss_rate"] < c_ov["miss_rate"] - 1e-4)
            or (
                abs(d_ov["miss_rate"] - c_ov["miss_rate"]) <= 1e-4
                and d_ov["combined_lazer_acc"] > c_ov["combined_lazer_acc"] + 1e-4
            )
        )
        and d_ov["downs_per_note"] <= 1.35
        and (d_ov["combined_lazer_acc"] - d_ov["rotated_lazer_acc"]) >= 0.50
    )

    if strictly_beats_c:
        save_trained_weights_npz(scratch_dir / "stage_d_winner.npz", {seed: d_state})

    print(
        f"  [Stage D] Best={arm_specs[d_win_idx]['name']} miss={d_ov['miss_rate']*100:.2f}% "
        f"(vs C={c_ov['miss_rate']*100:.2f}%) acc={d_ov['combined_lazer_acc']*100:.2f}% "
        f"gates={d_gates['passed']} mb={d_mb['mb_ok']} -> adopted={strictly_beats_c}",
        flush=True,
    )

    arm_rows = [
        dict(
            name=arm_specs[b]["name"],
            label=arm_specs[b]["label"],
            n_passes=len(arm_specs[b]["schedule"]),
            n_episodes=len(res["arm_logs"][b]),
            cfg_overrides=arm_specs[b]["cfg_overrides"],
            mb_necessity_s28=res["mb_checks"][b],
            multispeed=res["arm_summaries"][b],
        )
        for b in range(len(arm_specs))
    ]
    out = dict(
        stage="D",
        wall_s=round(time.perf_counter() - t0, 2),
        sweep_wall_s=res["sweep_wall_s"],
        max_chunk_replay_s=res["max_chunk_replay_s"],
        stage_c_miss_rate=c_ov["miss_rate"],
        stage_c_acc=c_ov["combined_lazer_acc"],
        d_win_idx=d_win_idx,
        d_win_arm=arm_specs[d_win_idx]["name"],
        d_win_miss_rate=d_ov["miss_rate"],
        d_win_acc=d_ov["combined_lazer_acc"],
        d_win_mb=d_mb,
        d_gates_passed=d_gates["passed"],
        adopted_round2=strictly_beats_c,
        d_win_cfg=d_cfg,
        d_win_spec=arm_specs[d_win_idx],
        d_win_logs=res["arm_logs"][d_win_idx],
        arms=arm_rows,
    )
    write(scratch_dir / "stage_d.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage E: Complete Final Audit, MB Necessity Controls, Unseen & MANC 3D Replays
# ---------------------------------------------------------------------------

def _eval_single_brain_multispeed_fast(
    bank: OsuGpuStreamBank,
    state,
    cfg: dict,
    *,
    include_visual_off: bool = True,
) -> tuple[dict[float, list[dict]], dict[float, list[dict]] | None, dict[float, list[dict]], float]:
    """Evaluate one brain across all 7 maps x 4 anchor speeds (+ optional visual_off) & miss autopsy."""
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    by_speed: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    by_speed_vo: dict[float, list[dict]] | None = {s: [] for s in ANCHOR_SPEEDS} if include_visual_off else None
    by_speed_autopsy: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    max_replay = 0.0

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        lead = int(bank.pool_streams[(slug, 28.0)]["lead_in_ms"])
        for spd in ANCHOR_SPEEDS:
            enc = bank.pool_streams[(slug, float(spd))]
            dn4_eff = get_dn4_eff_fast(dn4_cache, slug, spd, enc, cfg["dn4_w"], cfg["l1_w"], cfg["tau_mi1_ms"])
            t4_eff = get_tonic4_eff_fast(t4_cache, slug, spd, enc, cfg)
            res_b = bank.run_shared_batch(
                (slug, float(spd)),
                [dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=False,
                    init_state=state,
                    cfg=cfg,
                )],
                dn4_shared=dn4_eff,
                tonic4_shared=t4_eff,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            max_replay = max(max_replay, float(res_b[0]["max_chunk_replay_s"]))
            by_speed[spd].append(_score_episode_precision(chart, res_b[0], lead, spd, include_rotated=True))
            by_speed_autopsy[spd].append(
                compute_miss_autopsy_v5(chart, res_b[0]["downs"], res_b[0]["ups"], lead_in_ms=lead)
            )
        if include_visual_off and by_speed_vo is not None:
            enc28 = bank.pool_streams[(slug, 28.0)]
            dn4_28 = get_dn4_eff_fast(dn4_cache, slug, 28.0, enc28, cfg["dn4_w"], cfg["l1_w"], cfg["tau_mi1_ms"])
            t4_28 = get_tonic4_eff_fast(t4_cache, slug, 28.0, enc28, cfg)
            res_vo = bank.run_shared_batch(
                (slug, 28.0),
                [dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=True,
                    init_state=state,
                    cfg=cfg,
                )],
                dn4_shared=dn4_28,
                tonic4_shared=t4_28,
                audio_off=True,
                skip_scoring=False,
            )
            vo_scored = _score_episode_precision(chart, res_vo[0], lead, 28.0, include_rotated=False)
            for spd in ANCHOR_SPEEDS:
                by_speed_vo[spd].append(vo_scored)

    return by_speed, by_speed_vo, by_speed_autopsy, max_replay


def _eval_chart_speed_ladder_fast(
    slug: str,
    chart: OsuChart,
    speeds: tuple[float, ...],
    win_state,
    win_cfg: dict,
    gpu2: Level5V2SharedStreamGPU,
    *,
    audio_seed: int,
) -> dict[str, dict]:
    """Evaluate winner (trained, rotated, visual_off) across `speeds` on one chart with Shared-GPU engine."""
    dw = float(win_cfg["dn4_w"])
    lw = float(win_cfg["l1_w"])
    tau_mi1 = float(win_cfg["tau_mi1_ms"])
    tau_rise = float(win_cfg["tau_rise_ms"])
    tau_fall = float(win_cfg["tau_fall_ms"])
    off_gain = float(win_cfg["off_gain"])
    tau_off = float(win_cfg["tau_off_ms"])
    out: dict[str, dict] = {}
    aud_cached: np.ndarray | None = None

    for spd in speeds:
        enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
        if aud_cached is None:
            dur_ms = int(enc["frames"]) * 5
            aud_cached = synthesize_chart_audio_1ms(
                chart, dur_ms, lead_in_ms=int(enc["lead_in_ms"]), seed=audio_seed
            ).astype(np.float32)
        dn4_eff = fast_compute_dn4_eff(enc["dn4"], enc["tonic4"], dw, lw, tau_mi1_ms=tau_mi1)
        t4_eff = fast_asym_l3_sustain(
            enc["tonic4"], tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_gain, tau_off_ms=tau_off
        )
        res2 = gpu2.run_shared_batch(
            [
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=audio_seed, rng_seed=audio_seed, training=False, visual_off=False,
                    init_state=win_state, cfg=win_cfg,
                ),
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=audio_seed, rng_seed=audio_seed, training=False, visual_off=True,
                    init_state=win_state, cfg=win_cfg,
                ),
            ],
            kc_l=enc["kc_l"],
            kc_r=enc["kc_r"],
            aud_band=aud_cached,
            dn4_shared=dn4_eff,
            tonic4_shared=t4_eff,
            skip_scoring=False,
        )
        lead = int(enc["lead_in_ms"])
        post_ev = _score_episode_precision(chart, res2[0], lead, spd, include_rotated=True)
        post_ev["visual_off"] = _score_episode_precision(chart, res2[1], lead, spd, include_rotated=False)["trained"]
        out[f"{int(round(spd))}"] = dict(
            scroll_speed=float(spd),
            approach_ms=round(scroll_speed_geometry(spd)[0], 2),
            post=post_ev,
        )
    return out


def render_readme(summary: dict) -> str:
    gate = summary["biophysical_gates"]
    mb_ctrl = summary["mb_necessity_s28"]
    post_ms = summary["winner_multispeed"]
    p_ov = post_ms["overall"]
    prior_s5 = summary["prior_sub10_overall"]
    prior_s5_s28 = summary["prior_sub10_s28"]
    wc = summary["winning_cfg"]

    lines = [
        "# Phase 6A Biological Miss-Rate Limit Push (`osu-miss-limit-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](miss_limit_20_30_weights.npz) · [Implementation](../../synapses/osu_miss_limit.py) · [Tests](../../tests/test_osu_miss_limit.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* optic-lobe (`dn4_w={wc['dn4_w']}`, `tau_mi1={wc['tau_mi1_ms']}ms`, `asym_l3({wc['tau_rise_ms']}/{wc['tau_fall_ms']}ms, off={wc['off_gain']})`) + OD9-bounded (`<=124.5ms`) anti-early-steal Mushroom Body coincidence gating + decoupled `LC10` (`{wc['g_lc10_dn_ns']}nS / sustain={wc['g_lc10_vnc_sustain']}`) across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`) via Fast Trainer v3 (`Level5V2SharedStreamGPU`, `chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`).",
        "",
        "## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Config (`{summary['winning_arm']}`)**: `dn4_w = {wc['dn4_w']}`, `l1_w = {wc['l1_w']}`, `tau_mi1_ms = {wc['tau_mi1_ms']}`, `asym_l3 = ({wc['tau_rise_ms']}, {wc['tau_fall_ms']}, off_gain={wc['off_gain']})`, `tonic_hold_thresh = {wc['tonic_hold_thresh']}`, `g_lc10_dn_ns = {wc['g_lc10_dn_ns']}`, `g_lc10_vnc_sustain = {wc['g_lc10_vnc_sustain']}`, `g_mbon_base_ns = {wc['g_mbon_base_ns']}`, `g_bg_inh_ns = {wc['g_bg_inh_ns']}`, `g_kc_mbon_exc_ns = {wc['g_kc_mbon_exc_ns']}`, `k_inh = {wc['k_inh']}`, `cost = {wc['cost']}`, `dn4_scales = {wc['dn4_scales']}`.",
        f"- **`verify_all_v2_gates_fast(winning_cfg)`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **`dn4_eff` & `asym_l3` Blank/Steady-Stripe Gate**: `passed = {gate['dn4_eff_gate']['passed']}` (blank exact zero=`{gate['dn4_eff_gate']['blank_exact_zero']}`, blank presses=`{gate['dn4_eff_gate']['blank_presses']}`, steady=`{gate['dn4_eff_gate']['steady_ge05s_presses']}`, ramp-steady=`{gate['dn4_eff_gate']['ramp_ge05s_presses']}`).",
        f"- **`tonic4` Gate**: `passed = {gate['tonic_gate']['passed']}`, `04_cc_omega` hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`**.",
        f"- **Shared-VRAM GPU vs Fast CPU Parity**: `01_aiae_nm` `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['01_aiae_nm']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
        "",
        "### Mushroom Body (`423-KC -> 17-MBON`) Necessity Controls (`7-Map S = 28`)",
        "",
        "| Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | `mean_dt` | Delta Acc vs Winner |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tr28 = mb_ctrl["trained"]
    nv28 = mb_ctrl["naive"]
    ab28 = mb_ctrl["mb_ablated"]
    for lbl, row in (("Naive (`w = None`)", nv28), ("MB-Ablated (`kc_syn_scale = 0.0`)", ab28), ("**Trained Winner**", tr28)):
        d_acc = (row["combined_lazer_acc"] - tr28["combined_lazer_acc"]) * 100.0
        lines.append(
            f"| {lbl} | {row['miss_rate']*100:.2f}% ({row['total_misses']:,}) | "
            f"**{row['combined_lazer_acc']*100:.2f}%** | {row['exact_keys']*100:.2f}% | "
            f"{row['downs_per_note']:.2f} | {row['mean_dt_ms']:+.2f} ms | {d_acc:+.2f} pp |"
        )

    lines.extend([
        "",
        "## 2. Before (`osu-sub10-miss-goal-001`) vs. After (`osu-miss-limit-001`) Scoreboard",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_hold` | `mean_dt` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `sub10-miss` (`S=28`) | {prior_s5_s28['miss_rate']*100:.2f}% ({prior_s5_s28['total_misses']:,}) | {prior_s5_s28['combined_lazer_acc']*100:.2f}% | {prior_s5_s28['exact_keys']*100:.2f}% | {prior_s5_s28['share_300_plus']*100:.2f}% | {_fmt_pct(prior_s5_s28['tap_lazer_acc'])} | {_fmt_pct(prior_s5_s28['ln_hold_coverage'])} | {prior_s5_s28['downs_per_note']:.2f} | {prior_s5_s28.get('mean_hold_ms', 0.0):.1f} ms | {prior_s5_s28['mean_dt_ms']:+.2f} ms | {prior_s5_s28['rotated_lazer_acc']*100:.2f}% | {prior_s5_s28['visual_off_lazer_acc']*100:.2f}% | `{prior_s5_s28['judgment_counts']}` |",
        f"| `sub10-miss` (4-Speed Mean) | {prior_s5['miss_rate']*100:.2f}% ({prior_s5['total_misses']:,}) | {prior_s5['combined_lazer_acc']*100:.2f}% | {prior_s5['exact_keys']*100:.2f}% | {prior_s5['share_300_plus']*100:.2f}% | {_fmt_pct(prior_s5['tap_lazer_acc'])} | {_fmt_pct(prior_s5['ln_hold_coverage'])} | {prior_s5['downs_per_note']:.2f} | {prior_s5.get('mean_hold_ms', 0.0):.1f} ms | {prior_s5['mean_dt_ms']:+.2f} ms | {prior_s5['rotated_lazer_acc']*100:.2f}% | {prior_s5['visual_off_lazer_acc']*100:.2f}% | `{prior_s5['judgment_counts']}` |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **`miss-limit` (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm['tap_lazer_acc'])} | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['downs_per_note']:.2f} | {pm['mean_hold_ms']:.1f} ms | {pm['mean_dt_ms']:+.2f} ms | {pm['rotated_lazer_acc']*100:.2f}% | "
            f"{pm['visual_off_lazer_acc']*100:.2f}% | `{pm['judgment_counts']}` |"
        )
    lines.append(
        f"| **`miss-limit` (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | "
        f"**{p_ov['share_300_plus']*100:.2f}%** | **{_fmt_pct(p_ov['tap_lazer_acc'])}** | **{_fmt_pct(p_ov['ln_hold_coverage'])}** | "
        f"**{p_ov['downs_per_note']:.2f}** | **{p_ov['mean_hold_ms']:.1f} ms** | **{p_ov['mean_dt_ms']:+.2f} ms** | {p_ov['rotated_lazer_acc']*100:.2f}% | "
        f"{p_ov['visual_off_lazer_acc']*100:.2f}% | `{p_ov['judgment_counts']}` |"
    )

    lines.extend([
        "",
        "## 3. Per-Map Breakdown (`01_aiae_nm` .. `07_planet_shaper`, 4-Speed Mean & Gap Autopsy)",
        "",
        "| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `L0 / L1 / L2 / L3` | `<120` / `120-250` / `>=250` Hit% | `held` / `stolen` / `tails` | LN Cov | `dn/n` | `hold_ms` |",
        "|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        m28 = row["speeds"]["28"]["post"]["trained"]
        m4 = row["four_speed_mean"]
        au4 = row["autopsy_4spd"]
        lstr = "/".join(f"{m4['per_lane'][f'L{L}']*100:.0f}" for L in range(4))
        glt = au4["gap_hit_rate"]["lt120"] * 100.0
        g120 = au4["gap_hit_rate"]["120_250"] * 100.0
        g250 = au4["gap_hit_rate"]["ge250"] * 100.0
        sh = au4["miss_causes"]["same_still_held"]
        es = au4["miss_causes"]["early_stolen"]
        lt = au4["miss_causes"]["late_ln_tails"]
        sub5 = " (<=5%)" if m4["miss_rate"] <= 0.05 else ""
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`){sub5} | "
            f"{m28['miss_rate']*100:.2f}% ({m28['misses']:,}) | {m28['combined_lazer_acc']*100:.2f}% / {m28['exact_keys']*100:.2f}% | "
            f"**{m4['miss_rate']*100:.2f}% ({m4['total_misses']:,})** | **{m4['combined_lazer_acc']*100:.2f}% / {m4['exact_keys']*100:.2f}%** | "
            f"`{lstr}` | {glt:.1f}% / **{g120:.1f}%** / {g250:.1f}% | {sh} / {es} / {lt} | {_fmt_pct(m4['ln_hold_coverage'])} | {m4['downs_per_note']:.2f} | {m4['mean_hold_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## 4. Blind Speed Interpolation (`S = 22, 27`) on `01_aiae_nm` & `04_cc_omega`",
        "",
        "| Map | Speed | **Winner Acc / Exact** | Miss Rate (`Misses`) | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]
            p_tr = row["post"]["trained"]
            p_rot = row["post"]["rotated"]
            p_vo = row["post"]["visual_off"]
            mr_i = p_tr["misses"] / max(sum(p_tr["judgment_counts"]), 1)
            lines.append(
                f"| `{slug}` | `S = {sk}` | **{p_tr['combined_lazer_acc']*100:.2f}% / {p_tr['exact_keys']*100:.2f}%** | "
                f"{mr_i*100:.2f}% ({p_tr['misses']:,}) | {p_tr['share_300_plus']*100:.2f}% | "
                f"{_fmt_pct(p_tr['tap_lazer_acc'])} | {_fmt_pct(p_tr['ln_hold_coverage'])} | "
                f"{p_tr['downs_per_note']:.2f} | {p_tr['precision']['mean_dt_ms']:+.2f} ms | "
                f"{p_rot['combined_lazer_acc']*100:.2f}% | {p_vo['combined_lazer_acc']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 5. Blind Unseen Chart x Full Speed Ladder (`unseen_human_pick.osu`, Evaluated ONCE)",
        "",
        "| Speed | **Winner Acc / Exact** | Miss Rate (`Misses`) | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]
        p_tr = row["post"]["trained"]
        p_rot = row["post"]["rotated"]
        p_vo = row["post"]["visual_off"]
        mr_u = p_tr["misses"] / max(sum(p_tr["judgment_counts"]), 1)
        lines.append(
            f"| `S = {sk}` | **{p_tr['combined_lazer_acc']*100:.2f}% / {p_tr['exact_keys']*100:.2f}%** | "
            f"{mr_u*100:.2f}% ({p_tr['misses']:,}) | {p_tr['share_300_plus']*100:.2f}% | "
            f"{_fmt_pct(p_tr['tap_lazer_acc'])} | {_fmt_pct(p_tr['ln_hold_coverage'])} | "
            f"{p_tr['downs_per_note']:.2f} | {p_tr['precision']['mean_dt_ms']:+.2f} ms | "
            f"{p_rot['combined_lazer_acc']*100:.2f}% | {p_vo['combined_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Replay",
        "",
        "| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Tap Acc | LN Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in MANC_GOAL_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        tr = ev["trained"]
        rf = ev["ref_1d"]
        ro = ev["rotated"]
        lines.append(
            f"| `{slug}` (`S = {int(round(spd))}`) | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{rf['combined_lazer_acc']*100:.2f}% | {ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"{_fmt_pct(tr['tap_lazer_acc'])} | {_fmt_pct(tr['ln_hold_coverage'])} | "
            f"{tr['misses']:,} | `{tr['peak_contact_n']:.2f} N` | `{tr['ms_per_sim_s']:.1f}` |"
        )

    lines.extend([
        "",
        "## 7. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_miss_limit --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_miss_limit.py -v",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_stage_e(
    *,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
    study_wall_s: float | None = None,
) -> dict:
    """Run complete Stage E final audit, MB necessity controls, blind unseen & MANC 3D replays."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = json.loads((scratch_dir / "stage_c.json").read_text(encoding="utf8"))
    sd = json.loads((scratch_dir / "stage_d.json").read_text(encoding="utf8"))
    sa = json.loads((scratch_dir / "stage_a.json").read_text(encoding="utf8"))
    sb = json.loads((scratch_dir / "stage_b.json").read_text(encoding="utf8"))

    if sd["adopted_round2"]:
        win_arm = sd["d_win_arm"]
        win_cfg = dict(sd["d_win_cfg"])
        win_spec = sd["d_win_spec"]
        win_logs = sd["d_win_logs"]
        win_state = load_trained_weights_npz(scratch_dir / "stage_d_winner.npz", seed=seed)
        selected_stage = "D"
    else:
        win_arm = sc["winning_arm"]
        win_cfg = dict(sc["winning_cfg"])
        win_spec = sc["winning_spec"]
        win_logs = sc["winning_logs"]
        win_state = load_trained_weights_npz(scratch_dir / "stage_c_winner.npz", seed=seed)
        selected_stage = "C"

    weights_path = save_trained_weights_npz(out_dir / "miss_limit_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)

    print("[E 1/5] Verifying 19/19 biophysical gates, dn4_eff/asym_l3 gate, tonic4 gate & Shared-GPU parity...", flush=True)
    gates_report = verify_miss_limit_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg,
        pool_dir=pool_dir, streams_dir=STREAMS_S28_DIR, bank=bank,
    )
    if not gates_report["passed"]:
        raise RuntimeError(f"Final winner biophysical gate/parity failure: {gates_report}")

    print("[E 2/5] Running MB Necessity Controls (Naive vs MB-Ablated kc_syn_scale=0.0 vs Trained Winner at S=28)...", flush=True)
    cfg_ablated = dict(win_cfg, kc_syn_scale=0.0)
    mb_evals = dict(trained=[], naive=[], mb_ablated=[])
    max_chunk_replay_s = max(float(sc["max_chunk_replay_s"]), float(sd["max_chunk_replay_s"]))
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        enc28 = bank.pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_eff = get_dn4_eff_fast(dn4_cache, slug, 28.0, enc28, win_cfg["dn4_w"], win_cfg["l1_w"], win_cfg["tau_mi1_ms"])
        t4_eff = get_tonic4_eff_fast(t4_cache, slug, 28.0, enc28, win_cfg)
        res3 = bank.run_shared_batch(
            (slug, 28.0),
            [
                dict(targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     seed=8200 + mi, rng_seed=8200 + mi, training=False, init_state=win_state, cfg=win_cfg),
                dict(targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     seed=8200 + mi, rng_seed=8200 + mi, training=False, init_state=None, cfg=win_cfg),
                dict(targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     seed=8200 + mi, rng_seed=8200 + mi, training=False, init_state=win_state, cfg=cfg_ablated),
            ],
            dn4_shared=dn4_eff,
            tonic4_shared=t4_eff,
            aud_seed=8200 + mi,
            skip_scoring=False,
        )
        max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res3))
        for k_nm, r_i in zip(("trained", "naive", "mb_ablated"), res3):
            mb_evals[k_nm].append(_score_episode_precision(chart, r_i, lead, 28.0, include_rotated=True))

    mb_necessity_s28 = {}
    for k_nm, evs in mb_evals.items():
        sm = _summarize_pool_evals(evs)
        dts = [e["trained"]["precision"]["mean_dt_ms"] for e in evs if e["trained"]["precision"]["mean_dt_ms"] is not None]
        sm["mean_dt_ms"] = round(float(np.mean(dts)), 2) if dts else None
        sm["mean_hold_ms"] = round(float(np.mean([e["trained"]["mean_hold_ms"] for e in evs])), 2)
        mb_necessity_s28[k_nm] = sm

    print("[E 3/5] Evaluating 7-Map x 4-Anchor-Speed (20, 25, 28, 30) + visual_off + blind S=22, 27...", flush=True)
    win_by_speed, win_vo_by_speed, win_autopsy_by_speed, mr1 = _eval_single_brain_multispeed_fast(
        bank, win_state, win_cfg, include_visual_off=True
    )
    max_chunk_replay_s = max(max_chunk_replay_s, mr1)
    winner_ms = _summarize_multispeed_precision(win_by_speed, win_vo_by_speed)
    _attach_mean_hold_ms(winner_ms, win_by_speed)
    winner_autopsy_4spd = _aggregate_autopsies_v5(
        [au for spd in ANCHOR_SPEEDS for au in win_autopsy_by_speed[spd]]
    )
    autopsy_by_speed = {
        f"{int(round(spd))}": _aggregate_autopsies_v5(win_autopsy_by_speed[spd])
        for spd in ANCHOR_SPEEDS
    }

    gpu2 = bank.get_engine(2)
    chart_map = {slug: ch for slug, _st, ch in bank.pool_charts}
    interp_controls: dict[str, dict] = {}
    for idx_i, slug in enumerate(INTERP_SLUGS):
        interp_controls[slug] = _eval_chart_speed_ladder_fast(
            slug, chart_map[slug], INTERP_SPEEDS, win_state, win_cfg, gpu2, audio_seed=9401 + idx_i
        )

    print("[E 4/5] Evaluating untouched unseen_human_pick.osu ONCE across S=20..30...", flush=True)
    unseen_chart = parse_osu_4k(unseen_path)
    unseen_speed_ladder = _eval_chart_speed_ladder_fast(
        "unseen_human_pick", unseen_chart, UNSEEN_SPEED_LADDER, win_state, win_cfg, gpu2, audio_seed=9601
    )

    print("[E 5/5] Running MANC v1.2.3 (1,394 neurons) + 3D MuJoCo replays & archiving...", flush=True)
    manc_tasks = [(slug, spd, win_state, win_cfg, str(pool_dir)) for slug, spd in MANC_GOAL_TARGETS]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(MANC_GOAL_TARGETS)) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_sub10, manc_tasks))

    map_rows: list[dict] = []
    sub5_maps: list[str] = []
    for mi, (slug, star, chart) in enumerate(bank.pool_charts):
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        by_spd_detail: dict[str, dict] = {}
        evs_4, vos_4, aus_4 = [], [], []
        for spd in ANCHOR_SPEEDS:
            sk = f"{int(round(spd))}"
            p_ev = win_by_speed[spd][mi]
            p_au = win_autopsy_by_speed[spd][mi]
            p_vo = win_vo_by_speed[spd][mi]["trained"] if win_vo_by_speed else None
            p_ev["trained"]["miss_rate"] = round(
                p_ev["trained"]["misses"] / max(sum(p_ev["trained"]["judgment_counts"]), 1), 6
            )
            by_spd_detail[sk] = dict(scroll_speed=float(spd), post=dict(p_ev, visual_off=p_vo, autopsy=p_au))
            evs_4.append(p_ev)
            aus_4.append(p_au)
            if p_vo is not None:
                vos_4.append(p_vo)

        sm4 = _summarize_pool_evals(evs_4)
        dts4 = [e["trained"]["precision"]["mean_dt_ms"] for e in evs_4 if e["trained"]["precision"]["mean_dt_ms"] is not None]
        sm4["mean_dt_ms"] = round(float(np.mean(dts4)), 2) if dts4 else None
        sm4["mean_hold_ms"] = round(float(np.mean([e["trained"]["mean_hold_ms"] for e in evs_4])), 2)
        sm4["visual_off_lazer_acc"] = float(np.mean([v["combined_lazer_acc"] for v in vos_4])) if vos_4 else None
        sm4["per_lane"] = sm4["per_lane_hit_rate"]
        au4 = _aggregate_autopsies_v5(aus_4)
        if sm4["miss_rate"] <= 0.05:
            sub5_maps.append(slug)

        map_rows.append(
            dict(
                slug=slug,
                stars=star,
                title=chart.title,
                version=chart.version,
                bpm=round(chart.bpm, 2),
                frames=int(bank.pool_streams[(slug, 28.0)]["frames"]),
                duration_s=round(int(bank.pool_streams[(slug, 28.0)]["frames"]) * 0.005, 2),
                notes=len(chart.notes),
                taps=n_taps,
                lns=n_lns,
                speeds=by_spd_detail,
                four_speed_mean=sm4,
                autopsy_4spd=au4,
            )
        )

    prior_sub10_json = json.loads(PRIOR_SUB10_SUMMARY_JSON.read_text(encoding="utf8"))

    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    stage_e_wall_s = round(time.perf_counter() - t0, 2)
    total_wall = round(study_wall_s, 2) if study_wall_s is not None else round(
        float(sa["wall_s"]) + float(sb["wall_s"]) + float(sc["wall_s"]) + float(sd["wall_s"]) + stage_e_wall_s, 2
    )

    summary = dict(
        study="osu-miss-limit-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        engine="Level5V2SharedStreamGPU",
        chunk_frames=1000,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        kc_substeps_per_ms=1,
        selected_stage=selected_stage,
        winning_arm=win_arm,
        winning_init_weights=win_spec.get("init_weights", "stage_c_winner"),
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        stage_e_wall_s=stage_e_wall_s,
        total_wall_s=total_wall,
        total_notes_per_speed=int(total_notes_per_speed),
        total_judged_per_speed=int(total_judged_per_speed),
        total_judged_4speed=int(total_judged_per_speed * len(ANCHOR_SPEEDS)),
        sub5_miss_maps=sub5_maps,
        biophysical_gates=gates_report,
        mb_necessity_s28=mb_necessity_s28,
        prior_sub10_overall=prior_sub10_json["winner_multispeed"]["overall"],
        prior_sub10_s28=prior_sub10_json["winner_multispeed"]["per_speed"]["28"],
        winner_multispeed=winner_ms,
        winner_autopsy_4spd=winner_autopsy_4spd,
        winner_autopsy_by_speed=autopsy_by_speed,
        stage_a_top6=sa["top6"],
        stage_a_rows=sa["ranked"],
        stage_b_passing=sb["passing"],
        stage_c_arms=sc["arms"],
        stage_d_summary=dict(
            adopted_round2=sd["adopted_round2"],
            d_win_arm=sd["d_win_arm"],
            d_win_miss_rate=sd["d_win_miss_rate"],
            d_win_acc=sd["d_win_acc"],
            arms=sd["arms"],
        ),
        maps=map_rows,
        winning_practice_logs=win_logs,
        interp_controls=interp_controls,
        unseen_speed_ladder=unseen_speed_ladder,
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-miss-limit-001",
            git=_safe_git_rev(),
            anchor_speeds=list(ANCHOR_SPEEDS),
            interp_speeds=list(INTERP_SPEEDS),
            unseen_speed_ladder=list(UNSEEN_SPEED_LADDER),
            engine="Level5V2SharedStreamGPU",
            chunk_frames=1000,
            max_chunk_replay_s=round(max_chunk_replay_s, 4),
            kc_substeps_per_ms=1,
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            pool_maps=[dict(slug=s, filename=f, stars=st) for s, f, st in USER_POOL_MAPS],
            stage_a_specs=STAGE_A_SPECS,
            stage_c_arm_specs=sc["arm_specs"],
            selected_stage=selected_stage,
            winning_arm=win_arm,
            winning_cfg=win_cfg,
            connectomes=dict(
                unified_npz=str(CONNECTOME_NPZ),
                dan_npz=str(DAN_NPZ),
                cx_npz=str(CX_CONNECTOME_NPZ),
                manc_npz=str(MANC_CONNECTOME_NPZ),
            ),
            weights_npz=str(weights_path),
            weights_sha256=summary["weights_sha256"],
            wall_s=summary["total_wall_s"],
        ),
    )
    (out_dir / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Osu!mania Phase 6A Biological Miss-Rate Limit Push")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (B=32 Shared-VRAM sweep)")
    parser.add_argument("--stage-b", action="store_true", help="Run Stage B (parallel 19/19 gates on Top 6)")
    parser.add_argument("--stage-c", action="store_true", help="Run Stage C (B=32 multi-speed deep training)")
    parser.add_argument("--stage-d", action="store_true", help="Run Stage D (B=32 Round-2 polish)")
    parser.add_argument("--stage-e", action="store_true", help="Run Stage E (Final audit, unseen & MANC 3D)")
    parser.add_argument("--run-study", action="store_true", help="Run Stages A -> B -> C -> D -> E with single OsuGpuStreamBank")
    args = parser.parse_args(argv)

    if args.run_study:
        t_all = time.perf_counter()
        print("[Phase 6A] Loading 7x4 OsuGpuStreamBank into VRAM ONCE...", flush=True)
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        bank = _ensure_shared_bank(None, pool_dir=POOL_DIR, conns=conns, fconn=fconn, seed=7201)
        print(f"[Phase 6A] OsuGpuStreamBank loaded in {bank.init_wall_s:.2f}s ({bank.vram_bytes/1e9:.2f} GB VRAM)", flush=True)

        run_stage_a(bank=bank)
        run_stage_b()
        run_stage_c(bank=bank)
        run_stage_d(bank=bank)
        res = run_stage_e(bank=bank, study_wall_s=time.perf_counter() - t_all)
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "max_chunk_replay_s": res["max_chunk_replay_s"],
            "winning_arm": res["winning_arm"],
            "overall": res["winner_multispeed"]["overall"],
            "sub5_miss_maps": res["sub5_miss_maps"],
        }, indent=2))
        return 0
    if args.stage_a:
        res = run_stage_a()
        print(json.dumps({"top6": res["top6"], "wall_s": res["wall_s"]}, indent=2))
        return 0
    if args.stage_b:
        res = run_stage_b()
        print(json.dumps({"passing": res["passing"], "wall_s": res["wall_s"]}, indent=2))
        return 0
    if args.stage_c:
        res = run_stage_c()
        print(json.dumps({"winning_arm": res["winning_arm"], "overall": res["winning_multispeed"]["overall"]}, indent=2))
        return 0
    if args.stage_d:
        res = run_stage_d()
        print(json.dumps({"adopted_round2": res["adopted_round2"], "d_win_arm": res["d_win_arm"], "d_win_miss_rate": res["d_win_miss_rate"], "d_win_acc": res["d_win_acc"]}, indent=2))
        return 0
    if args.stage_e:
        res = run_stage_e()
        print(json.dumps({"study": res["study"], "winning_arm": res["winning_arm"], "overall": res["winner_multispeed"]["overall"]}, indent=2))
        return 0

    parser.error("Specify --stage-a/b/c/d/e or --run-study")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
