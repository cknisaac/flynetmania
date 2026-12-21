"""Phase 4 Biological Miss-Rate & OD9 Accuracy Push (`osu-mi1-bandpass-goal-001`).

100% pixels-only, strictly causal *Drosophila* optic-lobe band-pass upgrade on top of
`osu-lamina-miss-goal-001` (`27.21%` miss / `67.33%` Acc at `S=28`, `30.30%` miss /
`64.81%` Acc 4-speed mean) fixing the 4 measured miss-autopsy bottlenecks:
  1. **Lever #1 — `L1 -> Mi1/Tm3` Band-Pass ON-Transient (Behnia et al. 2014 *Nature*)**:
       `ema_mi1 = causal_ema(tonic4, tau_mi1_ms)`
       `mi1_on = np.maximum(0.0, tonic4 - ema_mi1)`
       `dn4_eff = (dn4_w * dn4 - l1_w * mi1_on).astype(np.float32)`
     Eliminates the `120-250 ms` `dn_ad (tau=250 ms)` adaptation blind spot (`-21 to -30 pp`)
     caused by sustained `tonic4` during LN bodies and dense streams, and closes `S=20` vs `S=30`.
  2. **Lever #2 — Rebalanced `L2 (K / k3 / DN3)` & `L3 (F / k1 / DN1)` Premotor Drive**:
     Rebalances per-key `dn4_scales` and tests modest physiological boosts to
     `g_lal_to_dn3_ns`, `g_mbon32L_to_dn3_ns`, and `g_mbon35L_to_dn1_ns`, strictly
     verified with `19/19` biophysical gates.
  3. **Lever #3 — `L2 -> Tm1/Tm2` OFF-Transient Cut-Off (Silies et al. 2013 *Neuron*)**:
       `off_l2 = np.maximum(0.0, causal_ema(tonic4, tau_off_ms) - tonic4)`
       `tonic4_eff = np.maximum(0.0, tonic4 - off_gain * off_l2).astype(np.float32)`
     Adopted only if Stage A shows reduced `same_STILL_HELD` & misses without hurting `LN Cov`.
  4. **Lever #4 — Dense-Map (`04..07`) & `S = 20` Weighted Deep Biological Shaping**:
     `10-14` progressive passes across all 7 real `.osu` maps x 4 anchor speeds (`20, 25, 28, 30`)
     via `Level5V2CudaSRAM` (`chunk_frames = 1000`, `max_chunk_replay_s < 0.5 s`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from numba import njit
import numpy as np

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_cuda_sram import Level5V2CudaSRAM
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import load_trained_weights_npz, save_trained_weights_npz
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes, verify_all_v2_gates
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_lamina_miss_goal import (
    GOAL_STAGE1_U6,
    GOAL_STAGE1_W5,
    GOAL_STAGE2_U6,
    HARD_AND_LN_SLUGS,
    LAMINA_GOAL_CFG,
    STAGE_A_SLUGS,
    STAGE_A_SPEEDS,
    _make_goal_pass,
    load_pool_streams_cached,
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
from .osu_miss_reduction import _summarize_pool_evals
from .osu_precision_push import (
    STAGE2_PREC_U6,
    STAGE3_PREC_U6,
    _score_episode_precision,
    _summarize_multispeed_precision,
)
from .osu_user_pool_champion import (
    STAGE1_U6,
    STAGE1_W5,
    STAGE2_U6,
    STAGE2_W5,
    STAGE3_U6,
    STAGE3_W5,
    verify_champion_tonic_gates,
)
from .osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    _fmt_pct,
    _rest_worker_fn,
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
# Constants, Paths & Locked Defaults (updated to final winner after Stages C/D)
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-mi1-bandpass-goal-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "mi1_bandpass_20_30_weights.npz"
PRIOR_LAMINA_SUMMARY_JSON = Path("results/osu-lamina-miss-goal-001/summary.json")
PRIOR_LAMINA_WEIGHTS_NPZ = Path("results/osu-lamina-miss-goal-001/lamina_goal_20_30_weights.npz")
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\spaceseal\.gemini\antigravity\brain\0d2918f6-e1b1-4559-862a-310aabb76731\scratch"
)

DENSE_PRIORITY_SLUGS: tuple[str, ...] = (
    "05_fd_another",
    "06_cc_insane",
    "07_planet_shaper",
)

MANC_GOAL_TARGETS: tuple[tuple[str, float], ...] = (
    ("01_aiae_nm", 20.0),
    ("01_aiae_nm", 25.0),
    ("01_aiae_nm", 30.0),
    ("04_cc_omega", 25.0),
    ("04_cc_omega", 28.0),
    ("05_fd_another", 28.0),
    ("06_cc_insane", 28.0),
)

# Locked winning config matching Stage D winner `d5_mbgate_v80_vpn154_kc80_fast`
MI1_BANDPASS_PATCH: dict = {
    "dn4_w": 0.35,
    "l1_w": 0.0682,
    "tau_mi1_ms": 28.0,
    "off_gain": 1.2,
    "tau_off_ms": 20.0,
    "dn4_scales": [0.00693, 0.0063, 0.00979, 0.0047],
    "dn4_own_mix": 0.98,
    "g_vis_dn_ns": 0.80,
    "g_vpn_dn_drive_ns": 1.54,
    "tau_vpn_ad_s": 0.030,
    "g_vpn_ad": 0.90,
    "dg_vpn_sfa_ns": 0.30,
    "dg_ahp_dn_ns": 0.30,
    "ref_steps": 10,
    "g_lc10_dn_ns": 12.0,
    "g_lc10_vnc_sustain": 0.12,
    "tonic_hold_thresh": 0.27,
    "g_lal_to_dn3_ns": 1.30,
    "g_mbon32L_to_dn3_ns": 1.15,
    "g_mbon35L_to_dn1_ns": 1.75,
    "g_kc_mbon_exc_ns": 8.0,
    "g_kc_mbon_inh_ns": 8.0 * (3.73 / 2.80),
    "g_kcabp_ab_exc_ns": 5.4,
    "g_kcabp_ab_inh_ns": 5.4 * (3.73 / 2.80),
    "homeo_rate": 0.0012,
    "ltm_anchor_rate": 0.025,
}


# ---------------------------------------------------------------------------
# Causal Optic-Lobe Band-Pass (Mi1 ON) & OFF-Release (Tm1/Tm2) Filters
# ---------------------------------------------------------------------------

@njit(cache=True)
def _causal_ema_2d(x: np.ndarray, tau_ms: float, dt_ms: float) -> np.ndarray:
    n_frames, n_lanes = x.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    if tau_ms <= 0.0:
        for f in range(n_frames):
            for k in range(n_lanes):
                out[f, k] = np.float32(x[f, k])
        return out
    q = float(np.exp(-dt_ms / tau_ms))
    one_m_q = 1.0 - q
    state = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            s = q * state[k] + one_m_q * float(x[f, k])
            state[k] = s
            out[f, k] = np.float32(s)
    return out


def causal_ema(x: np.ndarray, tau_ms: float, dt_ms: float = 5.0) -> np.ndarray:
    """Strictly causal exponential moving average over `(T, 4)` visual stream (`5 ms` frames)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return _causal_ema_2d(arr, float(tau_ms), float(dt_ms))


def compute_mi1_on(tonic4: np.ndarray, tau_mi1_ms: float = 25.0, dt_ms: float = 5.0) -> np.ndarray:
    """Strictly causal `L1 -> Mi1/Tm3` band-pass ON-transient (`ReLU(tonic4 - causal_ema(tonic4, tau))`)."""
    t4 = np.asarray(tonic4, dtype=np.float32)
    ema = causal_ema(t4, float(tau_mi1_ms), dt_ms=float(dt_ms))
    return np.maximum(np.float32(0.0), t4 - ema).astype(np.float32)


def compute_dn4_eff(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    dn4_w: float,
    l1_w: float,
    tau_mi1_ms: float = 25.0,
    dt_ms: float = 5.0,
) -> np.ndarray:
    """Strictly causal pixels-only two-channel lamina drive (`dn4_w * dn4 - l1_w * mi1_on`).

    - Identically `0.0` when `(dn4, tonic4) == (0, 0)` (blank screen / `visual_off`).
    - Converges to constant `dn4_w * dn4` on steady or ramp-then-steady screens -> `dn_ad - rk -> 0`.
    - Zero DC buildup during long note bodies -> rescues `120-250 ms` `dn_ad` blind spot.
    """
    mi1 = compute_mi1_on(tonic4, tau_mi1_ms=float(tau_mi1_ms), dt_ms=float(dt_ms))
    return (
        np.float32(dn4_w) * np.asarray(dn4, dtype=np.float32)
        - np.float32(l1_w) * mi1
    ).astype(np.float32)


def compute_tonic4_eff(
    tonic4: np.ndarray,
    off_gain: float = 0.0,
    tau_off_ms: float = 20.0,
    dt_ms: float = 5.0,
) -> np.ndarray:
    """Strictly causal `L2 -> Tm1/Tm2` OFF-transient cut-off sharpening LN release."""
    t4 = np.asarray(tonic4, dtype=np.float32)
    if float(off_gain) <= 0.0:
        return t4
    ema_off = causal_ema(t4, float(tau_off_ms), dt_ms=float(dt_ms))
    off_l2 = np.maximum(np.float32(0.0), ema_off - t4)
    return np.maximum(np.float32(0.0), t4 - np.float32(off_gain) * off_l2).astype(np.float32)


def build_mi1_cfg(patch: dict | None = None, **overrides) -> dict:
    """Build a biophysical config on top of `LAMINA_GOAL_CFG` with Mi1 band-pass patch."""
    cfg = dict(LAMINA_GOAL_CFG)
    cfg.update(MI1_BANDPASS_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


MI1_BANDPASS_GOAL_CFG: dict = build_mi1_cfg()


# ---------------------------------------------------------------------------
# Miss Autopsy Diagnostics (`120-250 ms` blind spot, `same_STILL_HELD`, `L0..L3`)
# ---------------------------------------------------------------------------

def compute_miss_autopsy(
    chart: OsuChart,
    downs_per_key,
    ups_per_key,
    *,
    lead_in_ms: int = 0,
) -> dict:
    """Diagnose note-head misses by same-lane gap (`<120`, `120-250`, `>=250 ms`), held state, and LN tails."""
    raw_d = [np.asarray(d, dtype=np.float64) - float(lead_in_ms) for d in downs_per_key]
    raw_u = [np.asarray(u, dtype=np.float64) - float(lead_in_ms) for u in ups_per_key]

    notes_by_key: list[list] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)

    # Precompute held intervals [(down, up), ...] per key
    intervals: list[list[tuple[float, float]]] = [[] for _ in range(4)]
    for k in range(4):
        dk = raw_d[k]
        uk = raw_u[k]
        u_ptr = 0
        for di, td in enumerate(dk):
            while u_ptr < len(uk) and uk[u_ptr] < td:
                u_ptr += 1
            if u_ptr < len(uk):
                tu = uk[u_ptr]
                u_ptr += 1
            elif di + 1 < len(dk):
                tu = dk[di + 1]
            else:
                tu = 1e12
            intervals[k].append((float(td), float(tu)))

    def _is_held_at(k: int, t_ms: float) -> bool:
        for td, tu in intervals[k]:
            if td < t_ms - 5.0 and tu > t_ms + 5.0:
                return True
        return False

    gap_bins = {
        "lt120": [0, 0],
        "120_250": [0, 0],
        "ge250": [0, 0],
    }
    miss_causes = {
        "total_head_misses": 0,
        "same_still_held": 0,
        "other_lane_held": 0,
        "late_ln_tails": 0,
    }
    lane_stats: dict[str, list[int]] = {f"L{L}": [0, 0] for L in range(4)}

    key_to_lane = {LANE_TO_KEY[L]: f"L{L}" for L in range(4)}

    for k in range(4):
        kn = notes_by_key[k]
        dk = raw_d[k]
        uk = raw_u[k]
        ln_lbl = key_to_lane[k]
        d_ptr = 0
        for ni, note in enumerate(kn):
            t_s = float(note.start_ms)
            while d_ptr < len(dk) and dk[d_ptr] < t_s - OD9_WINDOWS[5]:
                d_ptr += 1
            matched_idx = -1
            if d_ptr < len(dk) and dk[d_ptr] <= t_s + OD9_WINDOWS[4]:
                if ni + 1 < len(kn):
                    t_next = float(kn[ni + 1].start_ms)
                    if (
                        (t_next - t_s) < 250.0
                        and dk[d_ptr] > 0.5 * (t_s + t_next)
                        and abs(dk[d_ptr] - t_next) < abs(dk[d_ptr] - t_s)
                    ):
                        matched_idx = -1
                    else:
                        matched_idx = d_ptr
                        d_ptr += 1
                else:
                    matched_idx = d_ptr
                    d_ptr += 1

            hit = matched_idx >= 0
            lane_stats[ln_lbl][0] += int(hit)
            lane_stats[ln_lbl][1] += 1

            if ni > 0:
                prev_end = float(kn[ni - 1].end_ms if kn[ni - 1].is_ln else kn[ni - 1].start_ms)
                gap = t_s - prev_end
                bkey = "lt120" if gap < 120.0 else ("120_250" if gap < 250.0 else "ge250")
            else:
                bkey = "ge250"
            gap_bins[bkey][0] += int(hit)
            gap_bins[bkey][1] += 1

            if not hit:
                miss_causes["total_head_misses"] += 1
                if _is_held_at(k, t_s):
                    miss_causes["same_still_held"] += 1
                if any(_is_held_at(ok, t_s) for ok in range(4) if ok != k):
                    miss_causes["other_lane_held"] += 1
            elif note.is_ln:
                # Check late LN tail (> OD9_WINDOWS[4] = 151.5ms after end_ms)
                td_h = dk[matched_idx]
                idx_u = int(np.searchsorted(uk, td_h, side="left"))
                if idx_u < len(uk):
                    dt_t = float(uk[idx_u] - float(note.end_ms))
                    if dt_t > OD9_WINDOWS[4]:
                        miss_causes["late_ln_tails"] += 1

    return dict(
        gap_hit_rate={
            k: round(v[0] / max(v[1], 1), 6) for k, v in gap_bins.items()
        },
        gap_counts={k: list(v) for k, v in gap_bins.items()},
        miss_causes=miss_causes,
        per_lane={k: round(v[0] / max(v[1], 1), 6) for k, v in lane_stats.items()},
    )


def _aggregate_autopsies(autopsies: list[dict]) -> dict:
    gb = {"lt120": [0, 0], "120_250": [0, 0], "ge250": [0, 0]}
    mc = {"total_head_misses": 0, "same_still_held": 0, "other_lane_held": 0, "late_ln_tails": 0}
    for a in autopsies:
        for k in gb:
            gb[k][0] += int(a["gap_counts"][k][0])
            gb[k][1] += int(a["gap_counts"][k][1])
        for k in mc:
            mc[k] += int(a["miss_causes"][k])
    return dict(
        gap_hit_rate={k: round(v[0] / max(v[1], 1), 6) for k, v in gb.items()},
        gap_counts={k: list(v) for k, v in gb.items()},
        miss_causes=mc,
    )


# ---------------------------------------------------------------------------
# Stage A: 16-Arm Sweep of Levers #1 + #2 + #3 (Trained vs Naive vs MB-Ablated)
# ---------------------------------------------------------------------------

_BAL_A = [0.0072, 0.0068, 0.0092, 0.0056]
_BAL_B = [0.0070, 0.0065, 0.0095, 0.0050]
_BAL_C = [0.0074, 0.0070, 0.0090, 0.0060]

_LAL_BASE = {"g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 0.70, "g_mbon35L_to_dn1_ns": 1.30}
_LAL_MID = {"g_lal_to_dn3_ns": 1.32, "g_mbon32L_to_dn3_ns": 0.95, "g_mbon35L_to_dn1_ns": 1.55}
_LAL_HI = {"g_lal_to_dn3_ns": 1.34, "g_mbon32L_to_dn3_ns": 1.05, "g_mbon35L_to_dn1_ns": 1.65}

STAGE_A_SPECS: list[dict] = [
    # 1-4: Lever #1 (tau_mi1_ms x l1_w) + Lever #2 (bal_A + lal_mid, 19/19 safe)
    {"name": "mi01_t22_l48_bA_lmid", "tau_mi1_ms": 22.0, "l1_w": 0.048, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi02_t25_l55_bA_lmid", "tau_mi1_ms": 25.0, "l1_w": 0.055, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi03_t28_l55_bA_lmid", "tau_mi1_ms": 28.0, "l1_w": 0.055, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi04_t35_l48_bA_lmid", "tau_mi1_ms": 35.0, "l1_w": 0.048, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID},
    # 5-8: Stronger L1/Mi1 (0.062-0.068) + bal_A/bal_B + lal_hi
    {"name": "mi05_t25_l62_bA_lmid", "tau_mi1_ms": 25.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi06_t25_l65_bB_lhi", "tau_mi1_ms": 25.0, "l1_w": 0.065, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_B, **_LAL_HI},
    {"name": "mi07_t28_l62_bB_lhi", "tau_mi1_ms": 28.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_B, **_LAL_HI},
    {"name": "mi08_t28_l68_bB_lhi", "tau_mi1_ms": 28.0, "l1_w": 0.068, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_B, **_LAL_HI},
    # 9-12: Lever #3 (L2->Tm1/Tm2 OFF-transient off_gain=0.8 / 1.2)
    {"name": "mi09_t25_l55_off08_bA", "tau_mi1_ms": 25.0, "l1_w": 0.055, "dn4_w": 0.35, "off_gain": 0.8, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.26, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi10_t25_l62_off08_bA", "tau_mi1_ms": 25.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.8, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.26, "dn4_scales": _BAL_A, **_LAL_MID},
    {"name": "mi11_t25_l62_off12_bB_lhi", "tau_mi1_ms": 25.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 1.2, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.26, "dn4_scales": _BAL_B, **_LAL_HI},
    {"name": "mi12_t28_l62_off12_bB_th27", "tau_mi1_ms": 28.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 1.2, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.27, "dn4_scales": _BAL_B, **_LAL_HI},
    # 13-16: Stronger MB->DN readout + dn4_w=0.28 + OFF comparison
    {"name": "mi13_t25_l58_d28_bA_kc68", "tau_mi1_ms": 25.0, "l1_w": 0.058, "dn4_w": 0.28, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_A, **_LAL_MID, "g_kc_mbon_exc_ns": 6.8, "g_kc_mbon_inh_ns": 6.8 * (3.73 / 2.80), "g_vis_dn_ns": 0.86},
    {"name": "mi14_t25_l62_bB_kc70_lhi", "tau_mi1_ms": 25.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.0, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.24, "dn4_scales": _BAL_B, **_LAL_HI, "g_kc_mbon_exc_ns": 7.0, "g_kc_mbon_inh_ns": 7.0 * (3.73 / 2.80), "g_vis_dn_ns": 0.84},
    {"name": "mi15_t25_l62_off08_kc70_lhi", "tau_mi1_ms": 25.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.8, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.26, "dn4_scales": _BAL_B, **_LAL_HI, "g_kc_mbon_exc_ns": 7.0, "g_kc_mbon_inh_ns": 7.0 * (3.73 / 2.80), "g_vis_dn_ns": 0.84},
    {"name": "mi16_t28_l62_off08_kc70_lhi", "tau_mi1_ms": 28.0, "l1_w": 0.062, "dn4_w": 0.35, "off_gain": 0.8, "tau_off_ms": 20.0, "tonic_hold_thresh": 0.26, "dn4_scales": _BAL_B, **_LAL_HI, "g_kc_mbon_exc_ns": 7.0, "g_kc_mbon_inh_ns": 7.0 * (3.73 / 2.80), "g_vis_dn_ns": 0.84},
]


def get_dn4_eff(
    cache: dict[tuple, np.ndarray],
    slug: str,
    spd: float,
    enc: dict,
    dn4_w: float,
    l1_w: float,
    tau_mi1_ms: float,
) -> np.ndarray:
    """Memoize `compute_dn4_eff` per `(slug, speed, dn4_w, l1_w, tau_mi1_ms)` in memory."""
    key = (slug, round(float(spd), 4), round(float(dn4_w), 6), round(float(l1_w), 6), round(float(tau_mi1_ms), 4))
    if key not in cache:
        cache[key] = compute_dn4_eff(enc["dn4"], enc["tonic4"], dn4_w, l1_w, tau_mi1_ms=tau_mi1_ms)
    return cache[key]


def get_tonic4_eff(
    cache: dict[tuple, np.ndarray],
    slug: str,
    spd: float,
    enc: dict,
    off_gain: float,
    tau_off_ms: float,
) -> np.ndarray:
    """Memoize `compute_tonic4_eff` per `(slug, speed, off_gain, tau_off_ms)` in memory."""
    key = (slug, round(float(spd), 4), round(float(off_gain), 5), round(float(tau_off_ms), 4))
    if key not in cache:
        cache[key] = compute_tonic4_eff(enc["tonic4"], off_gain=off_gain, tau_off_ms=tau_off_ms)
    return cache[key]


def run_stage_a(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Evaluate 16 Mi1-bandpass + L2/L3 + OFF-release configs for Trained, Naive, and MB-Ablated on GPU."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, STAGE_A_SPEEDS, verify_sha=True)
    chart_lookup = {s: (st, ch) for s, st, ch in pool_charts}

    st_prior = load_trained_weights_npz(PRIOR_LAMINA_WEIGHTS_NPZ, seed=seed)
    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart) in enumerate(pool_charts):
        if slug not in STAGE_A_SLUGS:
            continue
        enc28 = pool_streams[(slug, 28.0)]
        eval_aud[slug] = synthesize_chart_audio_1ms(
            chart, int(enc28["frames"]) * 5, lead_in_ms=int(enc28["lead_in_ms"]), seed=8200 + mi
        ).astype(np.float32)

    B = len(STAGE_A_SPECS)
    gpu = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    cfgs = [build_mi1_cfg(spec) for spec in STAGE_A_SPECS]
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    arm_tr_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_nv_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_ab_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_tr_autopsy: list[list[dict]] = [[] for _ in range(B)]
    max_chunk_replay_s = 0.0

    for spd in STAGE_A_SPEEDS:
        for slug in STAGE_A_SLUGS:
            mi = [s for s, _, _ in pool_charts].index(slug)
            _star, chart = chart_lookup[slug]
            enc = pool_streams[(slug, spd)]
            lead = int(enc["lead_in_ms"])

            for label, use_st, ablate, dest in (
                ("trained", True, False, arm_tr_evals),
                ("naive", False, False, arm_nv_evals),
                ("ablated", True, True, arm_ab_evals),
            ):
                eps = []
                for b in range(B):
                    spec = STAGE_A_SPECS[b]
                    dn4_eff = get_dn4_eff(
                        dn4_cache, slug, spd, enc, spec["dn4_w"], spec["l1_w"], spec["tau_mi1_ms"]
                    )
                    t4_eff = get_tonic4_eff(
                        t4_cache, slug, spd, enc, spec["off_gain"], spec["tau_off_ms"]
                    )
                    cfg_b = dict(cfgs[b], kc_syn_scale=0.0) if ablate else cfgs[b]
                    eps.append(
                        dict(
                            kc_l=enc["kc_l"],
                            kc_r=enc["kc_r"],
                            dn4=dn4_eff,
                            tonic4=t4_eff,
                            targets_per_key=enc["targets_per_key"],
                            ln_intervals_per_key=enc["ln_intervals_per_key"],
                            aud_band=eval_aud[slug],
                            seed=8200 + mi,
                            rng_seed=8200 + mi,
                            training=False,
                            visual_off=False,
                            init_state=st_prior if use_st else None,
                            cfg=cfg_b,
                        )
                    )
                res_b = gpu.run_batch(eps)
                max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
                for b in range(B):
                    dest[b].append(_score_episode_precision(chart, res_b[b], lead, spd, include_rotated=True))
                    if label == "trained":
                        arm_tr_autopsy[b].append(
                            compute_miss_autopsy(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                        )
            print(f"  [Stage A] {slug} S={int(spd)} (trained + naive + ablated) done", flush=True)

    rows = []
    for b, spec in enumerate(STAGE_A_SPECS):
        tr_sm = _summarize_pool_evals(arm_tr_evals[b])
        nv_sm = _summarize_pool_evals(arm_nv_evals[b])
        ab_sm = _summarize_pool_evals(arm_ab_evals[b])
        au_sm = _aggregate_autopsies(arm_tr_autopsy[b])
        tr_pr = [r["trained"]["precision"] for r in arm_tr_evals[b]]
        mean_dt = float(np.mean([p["mean_dt_ms"] for p in tr_pr if p.get("mean_dt_ms") is not None]))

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
            map_s28[slug] = dict(
                s28_acc=round(ev28["combined_lazer_acc"], 4),
                s28_miss=int(ev28["misses"]),
                s20_acc=round(ev20["combined_lazer_acc"], 4),
                s20_miss=int(ev20["misses"]),
                s28_gap_120_250=au28["gap_hit_rate"]["120_250"],
                s28_gap_ge250=au28["gap_hit_rate"]["ge250"],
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
        and r["trained"]["dn_n"] <= 1.55
        and r["trained"]["rot_margin"] >= 0.35
    ]
    if not eligible:
        eligible = [r for r in rows if r["mb_acc_gain_vs_naive"] >= 0.08 and r["trained"]["dn_n"] <= 1.60]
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
    top3 = [r["name"] for r in ranked[:3]]
    out = dict(
        stage="A",
        wall_s=round(time.perf_counter() - t0, 2),
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        top3=top3,
        ranked=ranked,
        all_rows=rows,
    )
    write(scratch_dir / "stage_a.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage B & Final: Full 19/19 Biophysical Gates + dn4_eff Blank/Stripe + Parity
# ---------------------------------------------------------------------------

def verify_mi1_bandpass_gates_and_parity(
    *,
    conns=None,
    fconn: dict | None = None,
    init_state=None,
    cfg: dict | None = None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
) -> dict:
    """Verify 19/19 biophysical gates, `dn4_eff` blank/steady/ramp `0`-press gate, `tonic4` gate & parity."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(PRIOR_LAMINA_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = MI1_BANDPASS_GOAL_CFG

    dw = float(cfg.get("dn4_w", MI1_BANDPASS_PATCH["dn4_w"]))
    lw = float(cfg.get("l1_w", MI1_BANDPASS_PATCH["l1_w"]))
    tau_mi1 = float(cfg.get("tau_mi1_ms", MI1_BANDPASS_PATCH["tau_mi1_ms"]))
    off_gain = float(cfg.get("off_gain", MI1_BANDPASS_PATCH["off_gain"]))
    tau_off = float(cfg.get("tau_off_ms", MI1_BANDPASS_PATCH["tau_off_ms"]))

    # 1. All 19 V2 biophysical gates
    g19 = verify_all_v2_gates(conns, cfg)

    # 2. Load 04_cc_omega & 01_aiae_nm with dn4_eff & tonic4_eff
    ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    enc_om = load_cached_speed_stream(ch_om, "04_cc_omega", 28.0, streams_dir=streams_dir, verify_sha=False)
    om_t4_eff = compute_tonic4_eff(enc_om["tonic4"], off_gain=off_gain, tau_off_ms=tau_off)
    enc_om_eff = dict(
        enc_om,
        dn4=compute_dn4_eff(enc_om["dn4"], enc_om["tonic4"], dw, lw, tau_mi1_ms=tau_mi1),
        tonic4=om_t4_eff,
    )

    ch_ai = parse_osu_4k(pool_dir / "01_aiae_nm.osu")
    enc_ai = load_cached_speed_stream(ch_ai, "01_aiae_nm", 28.0, streams_dir=streams_dir, verify_sha=False)
    ai_t4_eff = compute_tonic4_eff(enc_ai["tonic4"], off_gain=off_gain, tau_off_ms=tau_off)
    enc_ai_eff = dict(
        enc_ai,
        dn4=compute_dn4_eff(enc_ai["dn4"], enc_ai["tonic4"], dw, lw, tau_mi1_ms=tau_mi1),
        tonic4=ai_t4_eff,
    )

    # 3. Tonic4 gate using dn4_eff & tonic4_eff
    tonic_gate = verify_champion_tonic_gates(
        connectomes=conns,
        fast_conn=fconn,
        init_state=init_state,
        cfg=cfg,
        omega_chart=ch_om,
        omega_enc=enc_om_eff,
    )

    # 4. Dedicated dn4_eff & tonic4_eff blank & steady/ramp-stripe zero-spontaneous gate
    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    t4_b = np.zeros((n5, 4), dtype=np.float32)
    dn4_eff_blank = compute_dn4_eff(d4_b, t4_b, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_blank = compute_tonic4_eff(t4_b, off_gain=off_gain, tau_off_ms=tau_off)
    blank_exact_zero = bool(
        np.array_equal(dn4_eff_blank, np.zeros((n5, 4), dtype=np.float32))
        and np.array_equal(t4_eff_blank, np.zeros((n5, 4), dtype=np.float32))
    )

    r_blank = run_v2_fast_cpu(
        kl_b, kr_b, dn4_eff_blank, t_empty,
        seed=9301, rng_seed=9301, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_eff_blank, kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    t4_s = np.full((n5, 4), 0.35, dtype=np.float32)
    dn4_eff_steady = compute_dn4_eff(d4_s, t4_s, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_steady = compute_tonic4_eff(t4_s, off_gain=off_gain, tau_off_ms=tau_off)
    r_steady = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_steady, t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_eff_steady, kc_substeps_per_ms=1,
    )
    steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_steady["downs"]))

    t4_ramp = np.full((n5, 4), 0.35, dtype=np.float32)
    t4_ramp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
    dn4_eff_ramp = compute_dn4_eff(d4_s, t4_ramp, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_ramp = compute_tonic4_eff(t4_ramp, off_gain=off_gain, tau_off_ms=tau_off)
    r_ramp = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_ramp, t_empty,
        seed=9303, rng_seed=9303, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_eff_ramp, kc_substeps_per_ms=1,
    )
    ramp_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_ramp["downs"]))

    dn4_eff_gate = dict(
        passed=bool(blank_exact_zero and blank_presses == 0 and steady_ge05s_presses == 0 and ramp_ge05s_presses == 0),
        blank_exact_zero=blank_exact_zero,
        blank_presses=blank_presses,
        steady_ge05s_presses=steady_ge05s_presses,
        ramp_ge05s_presses=ramp_ge05s_presses,
        v_min_mv=round(min(r_blank["v_min_mv"], r_steady["v_min_mv"], r_ramp["v_min_mv"]), 3),
        v_max_mv=round(max(r_blank["v_max_mv"], r_steady["v_max_mv"], r_ramp["v_max_mv"]), 3),
    )

    # 5. CUDA SRAM vs fast CPU parity on 01_aiae_nm & 04_cc_omega
    gpu2 = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    eps = []
    cpu_accs = {}
    for slug, ch, enc in (("01_aiae_nm", ch_ai, enc_ai_eff), ("04_cc_omega", ch_om, enc_om_eff)):
        dur_ms = int(enc["frames"]) * 5
        lead = int(enc["lead_in_ms"])
        aud = synthesize_chart_audio_1ms(ch, dur_ms, lead_in_ms=lead, seed=8200).astype(np.float32)
        rc = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], enc["dn4"], enc["targets_per_key"],
            seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud,
            tonic4=enc["tonic4"], ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        sc = score_osu_4k(ch, rc["downs"], rc["ups"], lead_in_ms=lead)
        cpu_accs[slug] = float(sc["combined_lazer_acc"])
        eps.append(dict(
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=enc["dn4"], tonic4=enc["tonic4"],
            targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
            aud_band=aud, seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
        ))
    rg = gpu2.run_batch(eps)
    parity = {}
    for (slug, ch, enc), r in zip((("01_aiae_nm", ch_ai, enc_ai_eff), ("04_cc_omega", ch_om, enc_om_eff)), rg):
        sg = score_osu_4k(ch, r["downs"], r["ups"], lead_in_ms=int(enc["lead_in_ms"]))
        g_acc = float(sg["combined_lazer_acc"])
        c_acc = cpu_accs[slug]
        parity[slug] = dict(
            cpu_acc=round(c_acc, 6),
            cuda_sram_acc=round(g_acc, 6),
            abs_diff=round(abs(c_acc - g_acc), 6),
        )

    parity_ok = all(v["abs_diff"] < 0.03 for v in parity.values())
    return dict(
        all_19_gates_passed=bool(g19["all_gates_passed"]),
        gates_19=g19["gates"],
        v2_coupled_zero_spontaneous=g19["details"]["v2_coupled_zero_spontaneous"],
        tonic_gate=tonic_gate,
        dn4_eff_gate=dn4_eff_gate,
        cuda_vs_cpu_parity=parity,
        parity_ok=parity_ok,
        passed=bool(g19["all_gates_passed"] and tonic_gate["passed"] and dn4_eff_gate["passed"] and parity_ok),
    )


def run_stage_b(
    *,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Verify full 19/19 biophysical gates + tonic4 + dn4_eff gate on Top 3 Stage A configs."""
    t0 = time.perf_counter()
    stage_a_path = scratch_dir / "stage_a.json"
    if not stage_a_path.exists():
        raise FileNotFoundError(f"Run Stage A first: missing {stage_a_path}")
    sa = json.loads(stage_a_path.read_text(encoding="utf8"))
    top3_names = sa["top3"]
    spec_map = {s["name"]: s for s in STAGE_A_SPECS}

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    st_prior = load_trained_weights_npz(PRIOR_LAMINA_WEIGHTS_NPZ, seed=seed)

    results = []
    passing = []
    for name in top3_names:
        spec = spec_map[name]
        cfg = build_mi1_cfg(spec)
        rep = verify_mi1_bandpass_gates_and_parity(
            conns=conns, fconn=fconn, init_state=st_prior, cfg=cfg,
        )
        print(
            f"  [Stage B] {name}: 19/19={rep['all_19_gates_passed']} | "
            f"tonic={rep['tonic_gate']['passed']} | dn4_eff={rep['dn4_eff_gate']['passed']} | "
            f"parity={rep['parity_ok']}",
            flush=True,
        )
        results.append(dict(name=name, spec=spec, report=rep))
        if rep["passed"]:
            passing.append(name)

    out = dict(stage="B", wall_s=round(time.perf_counter() - t0, 2), passing=passing, results=results)
    write(scratch_dir / "stage_b.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage C & Stage D: Multi-Speed Training Helpers + Sweeps (Lever #4)
# ---------------------------------------------------------------------------

def _eval_mb_necessity_s28_batch(
    arm_states: list,
    arm_cfgs: list[dict],
    pool_charts: list[tuple[str, float, OsuChart]],
    pool_streams: dict[tuple[str, float], dict],
    eval_aud: dict[str, np.ndarray],
    conns,
    fconn: dict,
) -> list[dict]:
    """Evaluate S=28 Trained vs Naive (`w=None`) vs MB-Ablated (`kc_syn_scale=0.0`) for all `B` arms."""
    B = len(arm_states)
    gpu = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}
    per_arm = [dict(tr=[], nv=[], ab=[]) for _ in range(B)]

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        for mode_k, use_st, ablate in (("tr", True, False), ("nv", False, False), ("ab", True, True)):
            eps = []
            for b in range(B):
                cfg_b = dict(arm_cfgs[b], kc_syn_scale=0.0) if ablate else arm_cfgs[b]
                dn4_eff = get_dn4_eff(
                    dn4_cache, slug, 28.0, enc28, cfg_b["dn4_w"], cfg_b["l1_w"], cfg_b["tau_mi1_ms"]
                )
                t4_eff = get_tonic4_eff(
                    t4_cache, slug, 28.0, enc28, cfg_b["off_gain"], cfg_b["tau_off_ms"]
                )
                eps.append(
                    dict(
                        kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=t4_eff,
                        targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                        aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                        init_state=arm_states[b] if use_st else None, cfg=cfg_b,
                    )
                )
            res_b = gpu.run_batch(eps)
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


def _train_and_eval_arms_multispeed(
    arm_specs: list[dict],
    pool_charts: list[tuple[str, float, OsuChart]],
    pool_streams: dict[tuple[str, float], dict],
    train_aud: dict[str, np.ndarray],
    eval_aud: dict[str, np.ndarray],
    init_lookup: dict[str, tuple[np.ndarray, ...] | None],
    conns,
    fconn: dict,
    *,
    seed: int = 7201,
    tag_prefix: str = "Stage C",
) -> dict:
    """Train `B` arms concurrently on `Level5V2CudaSRAM` across all 7 maps x 4 speeds and evaluate."""
    t_sweep0 = time.perf_counter()
    bconn, uconn, _, _ = conns
    n_arms = len(arm_specs)
    arm_states = [init_lookup[a["init_weights"]] for a in arm_specs]
    arm_cfgs = [build_mi1_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = 0.0

    gpu_cache: dict[int, Level5V2CudaSRAM] = {}
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    with ProcessPoolExecutor(max_workers=min(8, n_arms)) as rest_pool:
        for p_idx in range(max_passes):
            tp0 = time.perf_counter()
            for mi, (slug, star, chart) in enumerate(pool_charts):
                active_idx = []
                for b, arm in enumerate(arm_specs):
                    if p_idx < len(arm["schedule"]):
                        s_filt = arm["schedule"][p_idx].get("slugs")
                        if s_filt is None or slug in s_filt:
                            active_idx.append(b)
                if not active_idx:
                    continue

                B_act = len(active_idx)
                if B_act not in gpu_cache:
                    gpu_cache[B_act] = Level5V2CudaSRAM(
                        B_act, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
                    )
                gpu = gpu_cache[B_act]

                eps = []
                cfgs_p = []
                spds_p = []
                for b in active_idx:
                    arm_steps[b] += 1
                    ps = arm_specs[b]["schedule"][p_idx]
                    spd = float(ps["speeds_per_map"][mi])
                    spds_p.append(spd)
                    enc = pool_streams[(slug, spd)]
                    cfg_p = dict(
                        arm_cfgs[b],
                        rate=float(ps["rate"]),
                        omission_drive=float(ps["omission_drive"]),
                        miss_drive=float(ps["miss_drive"]),
                    )
                    cfgs_p.append(cfg_p)
                    dn4_eff = get_dn4_eff(
                        dn4_cache, slug, spd, enc, cfg_p["dn4_w"], cfg_p["l1_w"], cfg_p["tau_mi1_ms"]
                    )
                    t4_eff = get_tonic4_eff(
                        t4_cache, slug, spd, enc, cfg_p["off_gain"], cfg_p["tau_off_ms"]
                    )
                    eps.append(
                        dict(
                            kc_l=enc["kc_l"],
                            kc_r=enc["kc_r"],
                            dn4=dn4_eff,
                            tonic4=t4_eff,
                            targets_per_key=enc["targets_per_key"],
                            ln_intervals_per_key=enc["ln_intervals_per_key"],
                            aud_band=train_aud[slug],
                            seed=seed + mi,
                            rng_seed=int(seed) * 1000 + arm_steps[b] * 17,
                            training=True,
                            init_state=arm_states[b],
                            cfg=cfg_p,
                            shaping_windows_5=ps["windows_5"],
                            shaping_utility_6=ps["utility_6"],
                        )
                    )
                res_b = gpu.run_batch(eps)
                max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
                lead = int(pool_streams[(slug, 28.0)]["lead_in_ms"])

                rest_tasks = [
                    (
                        res_b[loc_i]["state"],
                        bconn,
                        uconn,
                        cfgs_p[loc_i],
                        arm_specs[b]["schedule"][p_idx]["rest"],
                    )
                    for loc_i, b in enumerate(active_idx)
                ]
                new_states = list(rest_pool.map(_rest_worker_fn, rest_tasks))

                for loc_i, b in enumerate(active_idx):
                    ps = arm_specs[b]["schedule"][p_idx]
                    arm_states[b] = new_states[loc_i]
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
            print(
                f"  [{tag_prefix}] Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s "
                f"(max_replay={max_chunk_replay_s:.4f}s)",
                flush=True,
            )

    sweep_wall_s = round(time.perf_counter() - t_sweep0, 2)

    if n_arms not in gpu_cache:
        gpu_cache[n_arms] = Level5V2CudaSRAM(
            n_arms, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
        )
    gpu_eval = gpu_cache[n_arms]
    per_arm_by_speed: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]
    per_arm_autopsy: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]

    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(pool_charts):
            enc = pool_streams[(slug, spd)]
            lead = int(enc["lead_in_ms"])
            eps = []
            for b in range(n_arms):
                dn4_eff = get_dn4_eff(
                    dn4_cache, slug, spd, enc, arm_cfgs[b]["dn4_w"], arm_cfgs[b]["l1_w"], arm_cfgs[b]["tau_mi1_ms"]
                )
                t4_eff = get_tonic4_eff(
                    t4_cache, slug, spd, enc, arm_cfgs[b]["off_gain"], arm_cfgs[b]["tau_off_ms"]
                )
                eps.append(
                    dict(
                        kc_l=enc["kc_l"],
                        kc_r=enc["kc_r"],
                        dn4=dn4_eff,
                        tonic4=t4_eff,
                        targets_per_key=enc["targets_per_key"],
                        ln_intervals_per_key=enc["ln_intervals_per_key"],
                        aud_band=eval_aud[slug],
                        seed=8200 + mi,
                        rng_seed=8200 + mi,
                        training=False,
                        visual_off=False,
                        init_state=arm_states[b],
                        cfg=arm_cfgs[b],
                    )
                )
            res_b = gpu_eval.run_batch(eps)
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            for b in range(n_arms):
                per_arm_by_speed[b][spd].append(
                    _score_episode_precision(chart, res_b[b], lead, spd, include_rotated=True)
                )
                per_arm_autopsy[b][spd].append(
                    compute_miss_autopsy(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                )

    arm_summaries = [_summarize_multispeed_precision(evs) for evs in per_arm_by_speed]
    mb_checks = _eval_mb_necessity_s28_batch(arm_states, arm_cfgs, pool_charts, pool_streams, eval_aud, conns, fconn)

    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["downs_per_note"] <= 1.55
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.40
    ]
    if not eligible:
        eligible = [
            b for b, ms in enumerate(arm_summaries)
            if mb_checks[b]["mb_ok"]
            and ms["overall"]["downs_per_note"] <= 1.55
            and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) > 0.25
        ]
    if not eligible:
        eligible = [b for b, ms in enumerate(arm_summaries) if ms["overall"]["downs_per_note"] <= 1.65]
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


def _schedule_10pass_dense_s20() -> list[dict]:
    """10-pass progressive schedule with dense-map (`04..07`) & `S=20` weighted Stage-1 Miss-First."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 10.0, 0.15, 0.68, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 8.5, 0.17, 0.64, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_s20_dense", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 7.5, 0.16, 0.68, (20.0,)*7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 6.5, 0.19, 0.55, _rot_speeds(2)),
        _make_goal_pass(5, "stage1_dense0567", STAGE1_W5, STAGE1_U6, 5.5, 0.18, 0.60, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 4.4, 0.22, 0.38, _rot_speeds(0, offset=2)),
        _make_goal_pass(7, "stage2_hard_focus", STAGE2_W5, STAGE2_U6, 3.4, 0.21, 0.40, _rot_speeds(1, offset=2), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.2, 0.25, 0.26, _rot_speeds(2)),
        _make_goal_pass(9, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.4, 0.27, 0.22, _rot_speeds(3)),
        _make_goal_pass(10, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 0.9, 0.28, 0.18, _rot_speeds(0)),
    ]


def _schedule_12pass_dense_s20() -> list[dict]:
    """12-pass deep schedule (tailored for naive `w=None` & warm init) with strong `S=20` & `05..07` weighting."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 12.0, 0.15, 0.72, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 10.5, 0.16, 0.68, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_s20_dense", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 9.0, 0.16, 0.72, (20.0,)*7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 8.0, 0.18, 0.62, _rot_speeds(2)),
        _make_goal_pass(5, "stage1_dense0567", STAGE1_W5, STAGE1_U6, 7.0, 0.18, 0.65, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "stage1_s20_0567", STAGE1_W5, STAGE1_U6, 6.0, 0.18, 0.62, (20.0,)*7, slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(7, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 4.8, 0.21, 0.44, _rot_speeds(0, offset=1)),
        _make_goal_pass(8, "stage2_hard_focus", STAGE2_W5, STAGE2_U6, 3.8, 0.21, 0.42, _rot_speeds(1, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "stage2_tighten", STAGE2_W5, STAGE2_PREC_U6, 2.8, 0.24, 0.30, _rot_speeds(2, offset=1)),
        _make_goal_pass(10, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.24, _rot_speeds(3, offset=1)),
        _make_goal_pass(11, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.3, 0.27, 0.20, _rot_speeds(0, offset=2)),
        _make_goal_pass(12, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 0.85, 0.28, 0.18, _rot_speeds(1, offset=2)),
    ]


def _schedule_14pass_deep_scratch() -> list[dict]:
    """14-pass deep schedule with extra `05/06/07` & `S=20` passes + fine OD9 `300+` polish."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 12.5, 0.15, 0.74, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 11.0, 0.16, 0.70, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_s20_dense", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 9.5, 0.16, 0.74, (20.0,)*7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 8.5, 0.18, 0.64, _rot_speeds(2)),
        _make_goal_pass(5, "stage1_dense0567", STAGE1_W5, STAGE1_U6, 7.5, 0.18, 0.66, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "stage1_s20_0567", STAGE1_W5, STAGE1_U6, 6.5, 0.18, 0.64, (20.0,)*7, slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(7, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 5.2, 0.20, 0.48, _rot_speeds(0, offset=1)),
        _make_goal_pass(8, "stage2_hard_focus", STAGE2_W5, GOAL_STAGE2_U6, 4.2, 0.21, 0.44, _rot_speeds(1, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "stage2_dense0567", STAGE2_W5, STAGE2_U6, 3.4, 0.22, 0.40, _rot_speeds(2, offset=1), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(10, "stage2_tighten", STAGE2_W5, STAGE2_PREC_U6, 2.6, 0.24, 0.30, _rot_speeds(3, offset=1)),
        _make_goal_pass(11, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.9, 0.26, 0.24, _rot_speeds(0, offset=2)),
        _make_goal_pass(12, "stage3_hard_polish", STAGE3_W5, STAGE3_PREC_U6, 1.4, 0.26, 0.22, _rot_speeds(1, offset=2), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(13, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.0, 0.28, 0.19, _rot_speeds(2, offset=2)),
        _make_goal_pass(14, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 0.7, 0.28, 0.17, _rot_speeds(3, offset=2)),
    ]


def build_stage_c_arm_specs(top3_specs: list[dict]) -> list[dict]:
    """Build 16 Stage C arms across top `19/19`-gate Stage B configs, naive vs warm init, and 10/12/14 passes."""
    cfgs_3 = [dict(top3_specs[i % len(top3_specs)]) for i in range(3)]
    specs: list[dict] = []

    for cfg_p in cfgs_3:
        cname = cfg_p["name"]
        specs.append(
            {
                "name": f"c_{cname}_warm_10p",
                "label": f"{cname} | 10-pass Dense+S20 Miss-First (lamina_goal init)",
                "cfg_name": cname,
                "init_weights": "lamina_goal",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_10pass_dense_s20(),
            }
        )
        specs.append(
            {
                "name": f"c_{cname}_warm_12p",
                "label": f"{cname} | 12-pass Deep Dense+S20 (lamina_goal init)",
                "cfg_name": cname,
                "init_weights": "lamina_goal",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_12pass_dense_s20(),
            }
        )
        specs.append(
            {
                "name": f"c_{cname}_naive_12p",
                "label": f"{cname} | 12-pass From-Scratch (naive w=None)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_12pass_dense_s20(),
            }
        )
        specs.append(
            {
                "name": f"c_{cname}_naive_14p",
                "label": f"{cname} | 14-pass Deep From-Scratch (naive w=None)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_14pass_deep_scratch(),
            }
        )

    # 4 extra high-leverage arms on #1 config
    best_p = cfgs_3[0]
    bname = best_p["name"]
    specs.extend(
        [
            {
                "name": f"c_{bname}_warm_14p",
                "label": f"{bname} | 14-pass Deep Dense+S20 (lamina_goal init)",
                "cfg_name": bname,
                "init_weights": "lamina_goal",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_14pass_deep_scratch(),
            },
            {
                "name": f"c_{bname}_naive_14p_kc74",
                "label": f"{bname} | 14-pass From-Scratch MB-Boost kc=7.4 (naive w=None)",
                "cfg_name": bname,
                "init_weights": "naive",
                "cfg_patch": best_p,
                "cfg_overrides": {
                    "homeo_rate": 0.0012,
                    "ltm_anchor_rate": 0.025,
                    "g_kc_mbon_exc_ns": 7.4,
                    "g_kc_mbon_inh_ns": 7.4 * (3.73 / 2.80),
                    "g_kcabp_ab_exc_ns": 5.0,
                    "g_kcabp_ab_inh_ns": 5.0 * (3.73 / 2.80),
                },
                "schedule": _schedule_14pass_deep_scratch(),
            },
            {
                "name": f"c_{bname}_warm_12p_off0",
                "label": f"{bname} | 12-pass Pure Mi1 (off_gain=0.0, l1=0.065, lamina_goal init)",
                "cfg_name": bname,
                "init_weights": "lamina_goal",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.026, "off_gain": 0.0, "tonic_hold_thresh": 0.24, "l1_w": 0.065},
                "schedule": _schedule_12pass_dense_s20(),
            },
            {
                "name": f"c_{bname}_naive_14p_kinh14",
                "label": f"{bname} | 14-pass From-Scratch k_inh=14 (naive w=None)",
                "cfg_name": bname,
                "init_weights": "naive",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.024, "k_inh": 14.0, "cost": 0.013},
                "schedule": _schedule_14pass_deep_scratch(),
            },
        ]
    )
    assert len(specs) == 16
    return specs


def run_stage_c(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Run Stage C B=16 multi-speed (`S=20,25,28,30`) deep biological training sweep."""
    t0 = time.perf_counter()
    stage_b_path = scratch_dir / "stage_b.json"
    if not stage_b_path.exists():
        raise FileNotFoundError(f"Run Stage B first: missing {stage_b_path}")
    sb = json.loads(stage_b_path.read_text(encoding="utf8"))
    passing_specs = [r["spec"] for r in sb["results"] if r["report"]["passed"]]
    if not passing_specs:
        raise RuntimeError("No Stage B configs passed 19/19 biophysical gates!")

    arm_specs = build_stage_c_arm_specs(passing_specs)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, ANCHOR_SPEEDS, verify_sha=True)

    st_prior = load_trained_weights_npz(PRIOR_LAMINA_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"lamina_goal": st_prior, "naive": None}

    train_aud: dict[str, np.ndarray] = {}
    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        dur_ms = int(enc28["frames"]) * 5
        lead = int(enc28["lead_in_ms"])
        train_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed + mi).astype(np.float32)
        eval_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=8200 + mi).astype(np.float32)

    res = _train_and_eval_arms_multispeed(
        arm_specs, pool_charts, pool_streams, train_aud, eval_aud, init_lookup, conns, fconn,
        seed=seed, tag_prefix="Stage C",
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
    for mi, (slug, _star, _ch) in enumerate(pool_charts):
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
                mean_dt_ms=ev["precision"]["mean_dt_ms"],
                per_lane={L: ev["breakdown"]["per_lane"][L]["hit_rate"] for L in ("L0", "L1", "L2", "L3")},
                gap_hit_rate=au["gap_hit_rate"],
                miss_causes=au["miss_causes"],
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


# ---------------------------------------------------------------------------
# Stage D: Miss-Autopsy Round-2 B=8 Polish Sweep
# ---------------------------------------------------------------------------

def build_stage_d_arm_specs(win_cfg: dict) -> list[dict]:
    """Build 8 Round-2 MB-gated refinement arms around Stage C winner."""
    base_patch = {
        k: win_cfg[k]
        for k in (
            "dn4_w", "l1_w", "tau_mi1_ms", "off_gain", "tau_off_ms",
            "dn4_scales", "dn4_own_mix", "g_vis_dn_ns", "g_vpn_dn_drive_ns",
            "tau_vpn_ad_s", "g_vpn_ad", "dg_vpn_sfa_ns", "dg_ahp_dn_ns", "ref_steps",
            "g_lc10_dn_ns", "g_lc10_vnc_sustain", "tonic_hold_thresh",
            "g_lal_to_dn3_ns", "g_mbon32L_to_dn3_ns", "g_mbon35L_to_dn1_ns",
            "k_inh", "cost", "g_kc_mbon_exc_ns", "g_kc_mbon_inh_ns",
            "g_kcabp_ab_exc_ns", "g_kcabp_ab_inh_ns",
        )
        if k in win_cfg
    }
    r_inh = 3.73 / 2.80
    s_cur = list(win_cfg["dn4_scales"])
    s_l2_boost = [round(s_cur[0] * 0.99, 5), round(s_cur[1] * 0.97, 5), round(s_cur[2] * 1.03, 5), round(s_cur[3] * 0.94, 5)]
    lw_cur = float(win_cfg["l1_w"])

    def _r2_sched(omit: float = 0.21, miss: float = 0.34, lr_scale: float = 1.0) -> list[dict]:
        return [
            _make_goal_pass(1, "r2_stage1_miss", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 6.5 * lr_scale, omit * 0.72, miss + 0.24, _rot_speeds(0)),
            _make_goal_pass(2, "r2_s20_dense", STAGE1_W5, STAGE1_U6, 5.2 * lr_scale, omit * 0.75, miss + 0.22, (20.0,)*7, slugs=DENSE_PRIORITY_SLUGS),
            _make_goal_pass(3, "r2_stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 4.0 * lr_scale, omit * 0.85, miss + 0.14, _rot_speeds(1)),
            _make_goal_pass(4, "r2_hard_focus", STAGE2_W5, STAGE2_U6, 3.0 * lr_scale, omit * 0.85, miss + 0.14, _rot_speeds(2), slugs=HARD_AND_LN_SLUGS),
            _make_goal_pass(5, "r2_stage3_polish", STAGE3_W5, STAGE3_U6, 1.9 * lr_scale, omit, miss, _rot_speeds(3)),
            _make_goal_pass(6, "r2_stage3_polish", STAGE3_W5, STAGE3_PREC_U6, 1.0 * lr_scale, omit + 0.03, miss * 0.85, _rot_speeds(0, offset=2)),
        ]

    return [
        {
            "name": "d1_mbgate_v84_vpn158_kc74",
            "label": "R2 MB-Gated Sweet (vis=0.84, vpn=1.58, kc=7.4, ab=5.0, l1=0.064)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.10, "g_mbon35L_to_dn1_ns": 1.70,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.04, 4),
                "g_vis_dn_ns": 0.84, "g_vpn_dn_drive_ns": 1.58,
                "g_kc_mbon_exc_ns": 7.4, "g_kc_mbon_inh_ns": 7.4 * r_inh,
                "g_kcabp_ab_exc_ns": 5.0, "g_kcabp_ab_inh_ns": 5.0 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.34, lr_scale=1.1),
        },
        {
            "name": "d2_mbgate_v81_vpn156_kc78",
            "label": "R2 MB-Gated Core (vis=0.81, vpn=1.56, kc=7.8, ab=5.2, l1=0.066)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.12, "g_mbon35L_to_dn1_ns": 1.72,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.06, 4),
                "g_vis_dn_ns": 0.81, "g_vpn_dn_drive_ns": 1.56,
                "g_kc_mbon_exc_ns": 7.8, "g_kc_mbon_inh_ns": 7.8 * r_inh,
                "g_kcabp_ab_exc_ns": 5.2, "g_kcabp_ab_inh_ns": 5.2 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.34, lr_scale=1.15),
        },
        {
            "name": "d3_mbgate_v79_vpn154_kc80",
            "label": "R2 MB-Gated Firm (vis=0.79, vpn=1.54, kc=8.0, ab=5.4, l1=0.066)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.15, "g_mbon35L_to_dn1_ns": 1.75,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.06, 4),
                "g_vis_dn_ns": 0.79, "g_vpn_dn_drive_ns": 1.54,
                "g_kc_mbon_exc_ns": 8.0, "g_kc_mbon_inh_ns": 8.0 * r_inh,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.20, 0.36, lr_scale=1.2),
        },
        {
            "name": "d4_mbgate_v76_vpn150_kc84",
            "label": "R2 Strong MB-Gated (vis=0.76, vpn=1.50, kc=8.4, ab=5.6, l1=0.066)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.18, "g_mbon35L_to_dn1_ns": 1.78,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.06, 4),
                "g_vis_dn_ns": 0.76, "g_vpn_dn_drive_ns": 1.50,
                "g_kc_mbon_exc_ns": 8.4, "g_kc_mbon_inh_ns": 8.4 * r_inh,
                "g_kcabp_ab_exc_ns": 5.6, "g_kcabp_ab_inh_ns": 5.6 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.20, 0.38, lr_scale=1.25),
        },
        {
            "name": "d5_mbgate_v80_vpn154_kc80_fast",
            "label": "R2 MB-Gated Fast Recovery (vis=0.80, vpn=1.54, kc=8.0, ahp=0.30, l1=0.068)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.15, "g_mbon35L_to_dn1_ns": 1.75,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.10, 4),
                "g_vis_dn_ns": 0.80, "g_vpn_dn_drive_ns": 1.54,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 8.0, "g_kc_mbon_inh_ns": 8.0 * r_inh,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.35, lr_scale=1.15),
        },
        {
            "name": "d6_mbgate_v80_vpn155_kc80_lc13",
            "label": "R2 MB-Gated + LC10 LN Boost (13.5 nS, vis=0.80, kc=8.0)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.15, "g_mbon35L_to_dn1_ns": 1.75,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.05, 4),
                "g_vis_dn_ns": 0.80, "g_vpn_dn_drive_ns": 1.55,
                "g_kc_mbon_exc_ns": 8.0, "g_kc_mbon_inh_ns": 8.0 * r_inh,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * r_inh,
                "g_lc10_dn_ns": 13.5, "g_lc10_vnc_sustain": 0.13,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.35, lr_scale=1.15),
        },
        {
            "name": "d7_mbgate_v78_vpn152_kc82_aud22",
            "label": "R2 MB+Audio Gated (vis=0.78, kc=8.2, aud=0.22, mbon_aud=0.88)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.15, "g_mbon35L_to_dn1_ns": 1.75,
                "dn4_scales": s_l2_boost, "l1_w": round(lw_cur * 1.05, 4),
                "g_vis_dn_ns": 0.78, "g_vpn_dn_drive_ns": 1.52,
                "g_kc_mbon_exc_ns": 8.2, "g_kc_mbon_inh_ns": 8.2 * r_inh,
                "g_kcabp_ab_exc_ns": 5.5, "g_kcabp_ab_inh_ns": 5.5 * r_inh,
                "aud_syn_scale": 0.22, "g_aud_mbon_exc_ns": 0.88, "g_aud_mbon_inh_ns": 0.88 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.35, lr_scale=1.2),
        },
        {
            "name": "d8_mbgate_v82_vpn156_kc78_t24",
            "label": "R2 MB-Gated Crisp Mi1(24ms) (vis=0.82, vpn=1.56, kc=7.8, l1=0.068)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "tau_mi1_ms": 24.0, "l1_w": round(lw_cur * 1.10, 4),
                "g_lal_to_dn3_ns": 1.30, "g_mbon32L_to_dn3_ns": 1.12, "g_mbon35L_to_dn1_ns": 1.72,
                "dn4_scales": s_l2_boost,
                "g_vis_dn_ns": 0.82, "g_vpn_dn_drive_ns": 1.56,
                "g_kc_mbon_exc_ns": 7.8, "g_kc_mbon_inh_ns": 7.8 * r_inh,
                "g_kcabp_ab_exc_ns": 5.2, "g_kcabp_ab_inh_ns": 5.2 * r_inh,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.025,
            },
            "schedule": _r2_sched(0.21, 0.34, lr_scale=1.15),
        },
    ]


def run_stage_d(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Run Stage D Round-2 B=8 MB-gated polish sweep and compare strictly against Stage C winner."""
    t0 = time.perf_counter()
    sc_path = scratch_dir / "stage_c.json"
    st_c_path = scratch_dir / "stage_c_winner.npz"
    if not sc_path.exists() or not st_c_path.exists():
        raise FileNotFoundError("Run Stage C first")
    sc = json.loads(sc_path.read_text(encoding="utf8"))
    st_c = load_trained_weights_npz(st_c_path, seed=seed)
    c_ov = sc["winning_multispeed"]["overall"]

    arm_specs = build_stage_d_arm_specs(sc["winning_cfg"])
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, ANCHOR_SPEEDS, verify_sha=True)
    init_lookup = {"stage_c_winner": st_c}

    train_aud: dict[str, np.ndarray] = {}
    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        dur_ms = int(enc28["frames"]) * 5
        lead = int(enc28["lead_in_ms"])
        train_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed + mi).astype(np.float32)
        eval_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=8200 + mi).astype(np.float32)

    res = _train_and_eval_arms_multispeed(
        arm_specs, pool_charts, pool_streams, train_aud, eval_aud, init_lookup, conns, fconn,
        seed=seed, tag_prefix="Stage D",
    )

    d_win_idx = res["win_idx"]
    d_ov = res["arm_summaries"][d_win_idx]["overall"]
    d_cfg = res["arm_cfgs"][d_win_idx]
    d_state = res["arm_states"][d_win_idx]
    d_mb = res["mb_checks"][d_win_idx]

    d_gates = verify_mi1_bandpass_gates_and_parity(
        conns=conns, fconn=fconn, init_state=d_state, cfg=d_cfg, pool_dir=pool_dir,
    )

    c_mb_ok = bool(sc.get("winning_mb_s28", {}).get("mb_ok", False))
    strictly_beats_c = bool(
        d_gates["passed"]
        and d_mb["mb_ok"]
        and (
            (not c_mb_ok)
            or (d_ov["miss_rate"] < c_ov["miss_rate"] - 1e-4)
            or (abs(d_ov["miss_rate"] - c_ov["miss_rate"]) <= 1e-4 and d_ov["combined_lazer_acc"] > c_ov["combined_lazer_acc"])
        )
        and d_ov["downs_per_note"] <= 1.55
        and (d_ov["combined_lazer_acc"] - d_ov["rotated_lazer_acc"]) >= 0.40
    )

    if strictly_beats_c:
        save_trained_weights_npz(scratch_dir / "stage_d_winner.npz", {seed: d_state})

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

def _worker_manc_3d_mi1(task: tuple[str, float, tuple[np.ndarray, ...], dict, str]) -> tuple[str, dict]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay on `(slug, scroll_speed)` with `Mi1` band-pass."""
    slug, spd, state, cfg, pool_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
    dn4_eff = compute_dn4_eff(
        enc["dn4"], enc["tonic4"], float(cfg["dn4_w"]), float(cfg["l1_w"]), tau_mi1_ms=float(cfg["tau_mi1_ms"])
    )
    t4_eff = compute_tonic4_eff(
        enc["tonic4"], off_gain=float(cfg["off_gain"]), tau_off_ms=float(cfg["tau_off_ms"])
    )

    r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100
    aud = synthesize_chart_audio_1ms(
        chart, int(enc["frames"]) * 5, lead_in_ms=int(enc["lead_in_ms"]), seed=r_seed
    ).astype(np.float32)

    res_1d = run_v2_fast_cpu(
        enc["kc_l"],
        enc["kc_r"],
        dn4_eff,
        enc["targets_per_key"],
        seed=r_seed,
        rng_seed=r_seed,
        training=False,
        init_state=state,
        cfg=cfg,
        connectomes=conns,
        fast_conn=fconn,
        aud_band=aud,
        tonic4=t4_eff,
        ln_intervals_per_key=enc["ln_intervals_per_key"],
        kc_substeps_per_ms=1,
        record_dn=True,
    )
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // 5
    body = MancEmbodiedBody(conn=mconn, mode="tethered", readout_w=ro_sel)
    t0 = time.perf_counter()
    for f in range(n_frames):
        body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
    m_wall = round(time.perf_counter() - t0, 3)
    m_res = body.get_metrics()

    lead = int(enc["lead_in_ms"])
    meta = dict(
        scroll_speed=float(spd),
        brain_wall_s=res_1d["wall_s"],
        manc_wall_s=m_wall,
        ms_per_sim_s=round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        peak_contact_n=round(float(np.max(m_res["peak_contact_n"])), 3),
        peak_contact_n_per_leg=[round(float(x), 3) for x in m_res["peak_contact_n"]],
        max_abs_pitch_deg=float(m_res["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(m_res["max_abs_roll_deg"]),
    )
    key = speed_tag(slug, spd)
    return key, dict(
        slug=slug,
        scroll_speed=float(spd),
        trained=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta),
        ref_1d=score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta),
        rotated=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta),
    )


def _eval_single_brain_multispeed_mi1(
    pool_charts: list[tuple[str, float, OsuChart]],
    pool_streams: dict[tuple[str, float], dict],
    eval_aud: dict[str, np.ndarray],
    state,
    cfg: dict,
    gpu_cache: dict[int, Level5V2CudaSRAM],
    conns,
    fconn: dict,
    *,
    include_visual_off: bool = True,
) -> tuple[dict[float, list[dict]], dict[float, list[dict]] | None, dict[float, list[dict]], float]:
    """Evaluate one brain across all 7 maps x 4 anchor speeds (+ optional visual_off) & miss autopsy."""
    B = len(ANCHOR_SPEEDS) + (1 if include_visual_off else 0)
    if B not in gpu_cache:
        gpu_cache[B] = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[B]

    dw = float(cfg["dn4_w"])
    lw = float(cfg["l1_w"])
    tau_mi1 = float(cfg["tau_mi1_ms"])
    off_gain = float(cfg["off_gain"])
    tau_off = float(cfg["tau_off_ms"])
    dn4_cache: dict[tuple, np.ndarray] = {}
    t4_cache: dict[tuple, np.ndarray] = {}

    by_speed: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    by_speed_vo: dict[float, list[dict]] | None = {s: [] for s in ANCHOR_SPEEDS} if include_visual_off else None
    by_speed_autopsy: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    max_replay = 0.0

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        eps = []
        for spd in ANCHOR_SPEEDS:
            enc = pool_streams[(slug, spd)]
            dn4_eff = get_dn4_eff(dn4_cache, slug, spd, enc, dw, lw, tau_mi1)
            t4_eff = get_tonic4_eff(t4_cache, slug, spd, enc, off_gain, tau_off)
            eps.append(
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=dn4_eff,
                    tonic4=t4_eff,
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=eval_aud[slug],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=False,
                    init_state=state,
                    cfg=cfg,
                )
            )
        if include_visual_off:
            enc28 = pool_streams[(slug, 28.0)]
            dn4_eff28 = get_dn4_eff(dn4_cache, slug, 28.0, enc28, dw, lw, tau_mi1)
            t4_eff28 = get_tonic4_eff(t4_cache, slug, 28.0, enc28, off_gain, tau_off)
            eps.append(
                dict(
                    kc_l=enc28["kc_l"],
                    kc_r=enc28["kc_r"],
                    dn4=dn4_eff28,
                    tonic4=t4_eff28,
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    aud_band=None,
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=True,
                    init_state=state,
                    cfg=cfg,
                )
            )
        res_b = gpu.run_batch(eps)
        max_replay = max(max_replay, max(float(r["max_chunk_replay_s"]) for r in res_b))
        lead = int(pool_streams[(slug, 28.0)]["lead_in_ms"])
        for si, spd in enumerate(ANCHOR_SPEEDS):
            by_speed[spd].append(_score_episode_precision(chart, res_b[si], lead, spd, include_rotated=True))
            by_speed_autopsy[spd].append(
                compute_miss_autopsy(chart, res_b[si]["downs"], res_b[si]["ups"], lead_in_ms=lead)
            )
        if include_visual_off and by_speed_vo is not None:
            vo_scored = _score_episode_precision(chart, res_b[-1], lead, 28.0, include_rotated=False)
            for spd in ANCHOR_SPEEDS:
                by_speed_vo[spd].append(vo_scored)

    return by_speed, by_speed_vo, by_speed_autopsy, max_replay


def _eval_chart_speed_ladder_mi1(
    slug: str,
    chart: OsuChart,
    speeds: tuple[float, ...],
    win_state,
    win_cfg: dict,
    gpu_cache: dict[int, Level5V2CudaSRAM],
    conns,
    fconn: dict,
    *,
    audio_seed: int,
) -> dict[str, dict]:
    """Evaluate winner (trained, rotated, visual_off) across `speeds` on one chart with `Mi1` band-pass."""
    if 2 not in gpu_cache:
        gpu_cache[2] = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[2]
    dw = float(win_cfg["dn4_w"])
    lw = float(win_cfg["l1_w"])
    tau_mi1 = float(win_cfg["tau_mi1_ms"])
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
        dn4_eff = compute_dn4_eff(enc["dn4"], enc["tonic4"], dw, lw, tau_mi1_ms=tau_mi1)
        t4_eff = compute_tonic4_eff(enc["tonic4"], off_gain=off_gain, tau_off_ms=tau_off)
        res2 = gpu.run_batch(
            [
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=dn4_eff,
                    tonic4=t4_eff,
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=aud_cached,
                    seed=audio_seed,
                    rng_seed=audio_seed,
                    training=False,
                    visual_off=False,
                    init_state=win_state,
                    cfg=win_cfg,
                ),
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=dn4_eff,
                    tonic4=t4_eff,
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=None,
                    seed=audio_seed,
                    rng_seed=audio_seed,
                    training=False,
                    visual_off=True,
                    init_state=win_state,
                    cfg=win_cfg,
                ),
            ]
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
    prior_lam = summary["prior_lamina_overall"]
    prior_lam_s28 = summary["prior_lamina_s28"]
    wc = summary["winning_cfg"]

    lines = [
        "# Phase 4 Biological `Mi1/Tm3` Band-Pass & Premotor Rebalance (`osu-mi1-bandpass-goal-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](mi1_bandpass_20_30_weights.npz) · [Implementation](../../synapses/osu_mi1_bandpass_goal.py) · [Tests](../../tests/test_osu_mi1_bandpass_goal.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* optic-lobe `L1 -> Mi1/Tm3` band-pass ON-transient + `L2/L3` premotor rebalance across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`) via `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`).",
        "",
        "## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Config (`{summary['winning_arm']}`)**: `tau_mi1_ms = {wc['tau_mi1_ms']}`, `l1_w = {wc['l1_w']}`, `dn4_w = {wc['dn4_w']}`, `off_gain = {wc['off_gain']}`, `dn4_scales = {wc['dn4_scales']}`, `g_lal_to_dn3_ns = {wc['g_lal_to_dn3_ns']}`, `g_mbon32L_to_dn3_ns = {wc['g_mbon32L_to_dn3_ns']}`, `g_mbon35L_to_dn1_ns = {wc['g_mbon35L_to_dn1_ns']}`.",
        f"- **`verify_all_v2_gates(winning_cfg)`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **`dn4_eff` Blank/Steady-Stripe Gate**: `passed = {gate['dn4_eff_gate']['passed']}` (blank exact zero=`{gate['dn4_eff_gate']['blank_exact_zero']}`, blank presses=`{gate['dn4_eff_gate']['blank_presses']}`, steady=`{gate['dn4_eff_gate']['steady_ge05s_presses']}`, ramp-steady=`{gate['dn4_eff_gate']['ramp_ge05s_presses']}`).",
        f"- **`tonic4` Gate**: `passed = {gate['tonic_gate']['passed']}`, `04_cc_omega` hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`**.",
        f"- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['01_aiae_nm']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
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
        "## 2. Before (`osu-lamina-miss-goal-001`) vs. After (`osu-mi1-bandpass-goal-001`) Scoreboard",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_dt` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `lamina-miss-goal` (`S=28`) | {prior_lam_s28['miss_rate']*100:.2f}% ({prior_lam_s28['total_misses']:,}) | {prior_lam_s28['combined_lazer_acc']*100:.2f}% | {prior_lam_s28['exact_keys']*100:.2f}% | {prior_lam_s28['share_300_plus']*100:.2f}% | {_fmt_pct(prior_lam_s28['tap_lazer_acc'])} | {_fmt_pct(prior_lam_s28['ln_hold_coverage'])} | {prior_lam_s28['downs_per_note']:.2f} | {prior_lam_s28['mean_dt_ms']:+.2f} ms | {prior_lam_s28['rotated_lazer_acc']*100:.2f}% | {prior_lam_s28['visual_off_lazer_acc']*100:.2f}% | `{prior_lam_s28['judgment_counts']}` |",
        f"| `lamina-miss-goal` (4-Speed Mean) | {prior_lam['miss_rate']*100:.2f}% ({prior_lam['total_misses']:,}) | {prior_lam['combined_lazer_acc']*100:.2f}% | {prior_lam['exact_keys']*100:.2f}% | {prior_lam['share_300_plus']*100:.2f}% | {_fmt_pct(prior_lam['tap_lazer_acc'])} | {_fmt_pct(prior_lam['ln_hold_coverage'])} | {prior_lam['downs_per_note']:.2f} | {prior_lam['mean_dt_ms']:+.2f} ms | {prior_lam['rotated_lazer_acc']*100:.2f}% | {prior_lam['visual_off_lazer_acc']*100:.2f}% | `{prior_lam['judgment_counts']}` |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **`mi1-bandpass` (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm['tap_lazer_acc'])} | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['downs_per_note']:.2f} | {pm['mean_dt_ms']:+.2f} ms | {pm['rotated_lazer_acc']*100:.2f}% | "
            f"{pm['visual_off_lazer_acc']*100:.2f}% | `{pm['judgment_counts']}` |"
        )
    lines.append(
        f"| **`mi1-bandpass` (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | "
        f"**{p_ov['share_300_plus']*100:.2f}%** | **{_fmt_pct(p_ov['tap_lazer_acc'])}** | **{_fmt_pct(p_ov['ln_hold_coverage'])}** | "
        f"**{p_ov['downs_per_note']:.2f}** | **{p_ov['mean_dt_ms']:+.2f} ms** | {p_ov['rotated_lazer_acc']*100:.2f}% | "
        f"{p_ov['visual_off_lazer_acc']*100:.2f}% | `{p_ov['judgment_counts']}` |"
    )

    lines.extend([
        "",
        "## 3. Per-Map Breakdown (`01_aiae_nm` .. `07_planet_shaper`, 4-Speed Mean & `120-250 ms` Gap Recovery)",
        "",
        "| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `L0 / L1 / L2 / L3` (4-Spd) | `120-250ms` / `>=250ms` Hit% | LN Cov | `dn/n` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        m28 = row["speeds"]["28"]["post"]["trained"]
        m4 = row["four_speed_mean"]
        au4 = row["autopsy_4spd"]
        lstr = "/".join(f"{m4['per_lane'][f'L{L}']*100:.0f}" for L in range(4))
        g120 = au4["gap_hit_rate"]["120_250"] * 100.0
        g250 = au4["gap_hit_rate"]["ge250"] * 100.0
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
            f"{m28['miss_rate']*100:.2f}% ({m28['misses']:,}) | {m28['combined_lazer_acc']*100:.2f}% / {m28['exact_keys']*100:.2f}% | "
            f"**{m4['miss_rate']*100:.2f}% ({m4['total_misses']:,})** | **{m4['combined_lazer_acc']*100:.2f}% / {m4['exact_keys']*100:.2f}%** | "
            f"`{lstr}` | **{g120:.1f}%** / {g250:.1f}% | {_fmt_pct(m4['ln_hold_coverage'])} | {m4['downs_per_note']:.2f} | "
            f"{m4['rotated_lazer_acc']*100:.2f}% | {m4['visual_off_lazer_acc']*100:.2f}% |"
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
        r".\.venv\Scripts\python.exe -m synapses.osu_mi1_bandpass_goal --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_mi1_bandpass_goal.py -v",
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

    weights_path = save_trained_weights_npz(out_dir / "mi1_bandpass_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, ANCHOR_SPEEDS, verify_sha=True)

    print("[E 1/5] Verifying 19/19 biophysical gates, dn4_eff gate, tonic4 gate & CUDA-vs-CPU parity...", flush=True)
    gates_report = verify_mi1_bandpass_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg,
        pool_dir=pool_dir, streams_dir=STREAMS_S28_DIR,
    )
    if not gates_report["passed"]:
        raise RuntimeError(f"Final winner biophysical gate/parity failure: {gates_report}")

    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        eval_aud[slug] = synthesize_chart_audio_1ms(
            chart, int(enc28["frames"]) * 5, lead_in_ms=int(enc28["lead_in_ms"]), seed=8200 + mi
        ).astype(np.float32)

    gpu_cache: dict[int, Level5V2CudaSRAM] = {}

    print("[E 2/5] Running MB Necessity Controls (Naive vs MB-Ablated kc_syn_scale=0.0 vs Trained Winner at S=28)...", flush=True)
    if 3 not in gpu_cache:
        gpu_cache[3] = Level5V2CudaSRAM(3, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu3 = gpu_cache[3]
    cfg_ablated = dict(win_cfg, kc_syn_scale=0.0)
    mb_evals = dict(trained=[], naive=[], mb_ablated=[])
    max_chunk_replay_s = max(float(sc["max_chunk_replay_s"]), float(sd["max_chunk_replay_s"]))

    dw = float(win_cfg["dn4_w"])
    lw = float(win_cfg["l1_w"])
    tau_mi1 = float(win_cfg["tau_mi1_ms"])
    off_gain = float(win_cfg["off_gain"])
    tau_off = float(win_cfg["tau_off_ms"])

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_eff = compute_dn4_eff(enc28["dn4"], enc28["tonic4"], dw, lw, tau_mi1_ms=tau_mi1)
        t4_eff = compute_tonic4_eff(enc28["tonic4"], off_gain=off_gain, tau_off_ms=tau_off)
        res3 = gpu3.run_batch(
            [
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=t4_eff,
                     targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                     init_state=win_state, cfg=win_cfg),
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=t4_eff,
                     targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                     init_state=None, cfg=win_cfg),
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=t4_eff,
                     targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                     init_state=win_state, cfg=cfg_ablated),
            ]
        )
        max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res3))
        for k_nm, r_i in zip(("trained", "naive", "mb_ablated"), res3):
            mb_evals[k_nm].append(_score_episode_precision(chart, r_i, lead, 28.0, include_rotated=True))

    mb_necessity_s28 = {}
    for k_nm, evs in mb_evals.items():
        sm = _summarize_pool_evals(evs)
        dts = [e["trained"]["precision"]["mean_dt_ms"] for e in evs if e["trained"]["precision"]["mean_dt_ms"] is not None]
        sm["mean_dt_ms"] = round(float(np.mean(dts)), 2) if dts else None
        mb_necessity_s28[k_nm] = sm

    print("[E 3/5] Evaluating 7-Map x 4-Anchor-Speed (20, 25, 28, 30) + visual_off + blind S=22, 27...", flush=True)
    win_by_speed, win_vo_by_speed, win_autopsy_by_speed, mr1 = _eval_single_brain_multispeed_mi1(
        pool_charts, pool_streams, eval_aud, win_state, win_cfg, gpu_cache, conns, fconn, include_visual_off=True
    )
    max_chunk_replay_s = max(max_chunk_replay_s, mr1)
    winner_ms = _summarize_multispeed_precision(win_by_speed, win_vo_by_speed)
    winner_autopsy_4spd = _aggregate_autopsies(
        [au for spd in ANCHOR_SPEEDS for au in win_autopsy_by_speed[spd]]
    )

    chart_map = {slug: ch for slug, _st, ch in pool_charts}
    interp_controls: dict[str, dict] = {}
    for idx_i, slug in enumerate(INTERP_SLUGS):
        interp_controls[slug] = _eval_chart_speed_ladder_mi1(
            slug, chart_map[slug], INTERP_SPEEDS, win_state, win_cfg, gpu_cache, conns, fconn,
            audio_seed=9401 + idx_i,
        )

    print("[E 4/5] Evaluating untouched unseen_human_pick.osu ONCE across S=20..30...", flush=True)
    unseen_chart = parse_osu_4k(unseen_path)
    unseen_speed_ladder = _eval_chart_speed_ladder_mi1(
        "unseen_human_pick", unseen_chart, UNSEEN_SPEED_LADDER, win_state, win_cfg, gpu_cache, conns, fconn,
        audio_seed=9601,
    )

    print("[E 5/5] Running MANC v1.2.3 (1,394 neurons) + 3D MuJoCo replays & archiving...", flush=True)
    manc_tasks = [(slug, spd, win_state, win_cfg, str(pool_dir)) for slug, spd in MANC_GOAL_TARGETS]
    with ProcessPoolExecutor(max_workers=len(MANC_GOAL_TARGETS)) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_mi1, manc_tasks))

    map_rows: list[dict] = []
    for mi, (slug, star, chart) in enumerate(pool_charts):
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        by_spd_detail: dict[str, dict] = {}
        evs_4 = []
        vos_4 = []
        aus_4 = []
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
        sm4["visual_off_lazer_acc"] = float(np.mean([v["combined_lazer_acc"] for v in vos_4])) if vos_4 else None
        sm4["per_lane"] = sm4["per_lane_hit_rate"]
        au4 = _aggregate_autopsies(aus_4)

        map_rows.append(
            dict(
                slug=slug,
                stars=star,
                title=chart.title,
                version=chart.version,
                bpm=round(chart.bpm, 2),
                frames=int(pool_streams[(slug, 28.0)]["frames"]),
                duration_s=round(int(pool_streams[(slug, 28.0)]["frames"]) * 0.005, 2),
                notes=len(chart.notes),
                taps=n_taps,
                lns=n_lns,
                speeds=by_spd_detail,
                four_speed_mean=sm4,
                autopsy_4spd=au4,
            )
        )

    prior_lam_json = json.loads(PRIOR_LAMINA_SUMMARY_JSON.read_text(encoding="utf8"))

    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    summary = dict(
        study="osu-mi1-bandpass-goal-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        engine="Level5V2CudaSRAM",
        chunk_frames=1000,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        kc_substeps_per_ms=1,
        selected_stage=selected_stage,
        winning_arm=win_arm,
        winning_init_weights=win_spec["init_weights"],
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        total_wall_s=round(time.perf_counter() - t0, 2),
        total_notes_per_speed=int(total_notes_per_speed),
        total_judged_per_speed=int(total_judged_per_speed),
        total_judged_4speed=int(total_judged_per_speed * len(ANCHOR_SPEEDS)),
        biophysical_gates=gates_report,
        mb_necessity_s28=mb_necessity_s28,
        prior_lamina_overall=prior_lam_json["winner_multispeed"]["overall"],
        prior_lamina_s28=prior_lam_json["winner_multispeed"]["per_speed"]["28"],
        winner_multispeed=winner_ms,
        winner_autopsy_4spd=winner_autopsy_4spd,
        stage_a_top3=sa["top3"],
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
            name="osu-mi1-bandpass-goal-001",
            git=_safe_git_rev(),
            anchor_speeds=list(ANCHOR_SPEEDS),
            interp_speeds=list(INTERP_SPEEDS),
            unseen_speed_ladder=list(UNSEEN_SPEED_LADDER),
            engine="Level5V2CudaSRAM",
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
    parser = argparse.ArgumentParser(description="Osu!mania Phase 4 Mi1 Band-Pass & Premotor Rebalance Campaign")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (B=16 Mi1/L2-L3/OFF sweep)")
    parser.add_argument("--stage-b", action="store_true", help="Run Stage B (19/19 biophysical gates on Top 3)")
    parser.add_argument("--stage-c", action="store_true", help="Run Stage C (B=16 multi-speed deep training sweep)")
    parser.add_argument("--stage-d", action="store_true", help="Run Stage D (Round-2 B=8 polish sweep)")
    parser.add_argument("--stage-e", action="store_true", help="Run Stage E (Final audit, MB controls, unseen, MANC 3D)")
    parser.add_argument("--run-study", action="store_true", help="Run Stages A -> B -> C -> D -> E end-to-end")
    args = parser.parse_args(argv)

    if args.run_study:
        run_stage_a()
        run_stage_b()
        run_stage_c()
        run_stage_d()
        res = run_stage_e()
        print(json.dumps({"study": res["study"], "winning_arm": res["winning_arm"], "overall": res["winner_multispeed"]["overall"]}, indent=2))
        return 0
    if args.stage_a:
        res = run_stage_a()
        print(json.dumps({"top3": res["top3"], "wall_s": res["wall_s"]}, indent=2))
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
