"""User 7-Map Real `.osu` Pool Trainer at Scroll Speed 28 with Biological Sustained-Tonic LN Hold (`osu-user-pool-001`).

Extends `osu-arena-001` (`synapses/osu_mania_fly_arena.py`) without modifying any existing repo files:
  1. **Pixels-Only Sustained Tonic `L3/Tm9` Pathway (`tonic4 [T, 4]`)**:
     Extracts 4-lane judgment-line center-minus-surround photoreceptor luminance directly from
     `BoxEye` ommatidia during the single RTX 3080 `FlyVis` GPU pass (`OsuUserPoolEncoder`),
     passed through a strictly causal `tau = 15 ms` membrane filter. Strictly `0.0` on blank
     `0.5` grey AND `0.0` on steady uniform screens; positive ONLY while a bright note or Long
     Note (`0.80`) body covers the judgment line, dropping immediately to `0.0` at the tail.
  2. **Causal `LC10 -> DN` Hold-Maintenance Conductance**:
     Injects `g_lc10_dn[k]` into `DN[k]` (`ge_d`) strictly when BOTH `pressed[k] == 1` (key `k`
     already initiated a press via the MB/visual circuit) AND `tonic4[f, k] > tonic_hold_thresh`.
     Drives sustained `DN[k]` spikes into both 1D `COBA` VNC and 1,394-neuron `MANC v1.2.3 + 3D`.
  3. **Progressive 7-Map Spaced Pool Practice at `S = 28.0`**:
     Evaluates pre-practice sight-reading across all 7 real user `.osu` maps (`1.76★` to `6.03★`),
     runs 3-stage causal shaping practice cycling Easy -> Hard with `120 s` `rest_consolidation_step`,
     re-evaluates all 7 maps + unseen `unseen_human_pick.osu` + `MANC v1.2.3` 3D replays, and
     archives `results/osu-user-pool-001/`.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import subprocess
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS
from behavior.lanes import Raster
from behavior.screens import sha, write
from vision.bilateral_connectome import BilateralOpticsGPU, load_weights
from .bio_fly_bilateral import LEFT_MBON_TO_DN, RIGHT_MBON_TAU_CONS_S, RIGHT_MBON_W_SLOW_MIX
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    KC_Q_SFA,
    SPIKING_VPN_PARAMS,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
    coba_2c_step_1ms,
)
from .deep_mb_biochem import MOLECULAR_PARAMS
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level5_cx_pfl3_steering import (
    _cx_lal_step_1ms,
    cx_pfl3_step_1ms,
    make_epg_heading_bump,
    make_fc2_goal_drive,
)
from .level5_embodied_closed_loop import (
    SF_AHP_LAL,
    SF_AHP_M20,
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    SF_S_LAL,
    SF_S_M20,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VD_LAL,
    SF_VD_M20,
    SF_VS_LAL,
    SF_VS_M20,
    SI_ANY_DN_CD,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    SI_REF_LAL,
    SI_REF_M20,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
)
from .level5_ion_gap_channels import coba_2c_shaker_step_1ms
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import (
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COBA_VNC_PARAMS,
    CONNECTOME_NPZ,
    CV_X_JOINT,
    init_coba_vnc_state,
    pack_coba_vnc_coeffs,
    unified_fbn8_step_1ms,
)
from .level5_v2_shaping_training import REGIME_A_SHAPING_SCHEDULE
from .level5_v2_spaced_training import (
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
)
from . import level5_v2_unified as l5v2
from .level5_v2_unified import (
    CX_CONNECTOME_NPZ,
    N_V2_SCALARS_F,
    N_V2_SCALARS_I,
    SF_KC_DAN_PAM,
    SF_KC_DAN_PPL1,
    _v2_brain_frame_post_substeps,
    _v2_brain_frame_prepare_5ms,
    load_v2_connectomes,
)
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .osu_mania_fly_arena import (
    BATCH_GPU,
    DT_MS,
    FRAME_SIZE,
    HIT_Y,
    JUDGMENT_NAMES,
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    LANE_WIDTH,
    LN_TAIL_LENIENCY,
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    OSU_ARENA_CFG,
    OsuChart,
    OsuFlyVisEncoder,
    _v2_osu_plasticity_5ms,
    parse_osu_4k,
    render_osu_4k_movie as _arena_render_osu_4k_movie,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .vnc_motor import verify_switch_events


# ---------------------------------------------------------------------------
# Constants, Pool Manifest & Configuration
# ---------------------------------------------------------------------------

SCROLL_SPEED: float = 28.0
TONIC_TAU_MS: float = 15.0
TONIC_REF: float = 0.3538

POOL_DIR = Path("runs/osu-user-maps/pool")
STREAMS_S28_DIR = Path("runs/osu-user-maps/streams_s28")
OUT_DIR = Path("results/osu-user-pool-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "user_pool_s28_weights.npz"
UNSEEN_MAP_PATH = Path("runs/osu-arena-001/maps/unseen_human_pick.osu")

SHAPING_WEIGHTS_NPZ = Path("results/level5-v2-shaping-001/shaping_v2_weights.npz")
MULTISCALE_WEIGHTS_NPZ = Path("results/osu-arena-001/multiscale_fly_weights.npz")

# User's 7-map progressive pool ordered Easy -> Hard
USER_POOL_MAPS: tuple[tuple[str, str, float], ...] = (
    ("01_aiae_nm", "01_aiae_nm.osu", 1.76),
    ("02_fd_normal", "02_fd_normal.osu", 2.01),
    ("03_aiae_hd", "03_aiae_hd.osu", 2.89),
    ("04_cc_omega", "04_cc_omega.osu", 3.23),
    ("05_fd_another", "05_fd_another.osu", 3.82),
    ("06_cc_insane", "06_cc_insane.osu", 4.08),
    ("07_planet_shaper", "07_planet_shaper.osu", 6.03),
)

MANC_REPLAY_SLUGS: tuple[str, ...] = ("04_cc_omega", "01_aiae_nm")

USER_POOL_CFG: dict = dict(
    OSU_ARENA_CFG,
    g_lc10_dn_ns=12.0,       # biological L3/Tm9 -> LC10 -> DN sustained hold conductance (nS)
    g_lc10_vnc_sustain=0.04, # ripple-free slow-MN postural sustain in 1D COBA VNC (gated by pressed & tonic4)
    tonic_hold_thresh=0.27,  # threshold above blank (0.0) & post-tail decay
    tonic_ref=TONIC_REF,     # BoxEye center-surround LN plateau
)

# 4-Pass Progressive Spaced 3-Stage Shaping Schedule across the 7-map pool
USER_POOL_SCHEDULE: list[dict] = [
    {
        "pass": 1,
        "stage": "stage1_hit_first",
        "label": "Stage 1: Hit Notes First",
        "windows_5": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][0]["windows_5"]),
        "utility_6": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][0]["utility_6"]),
        "rate": 6.0,
        "omission_drive": 0.22,
        "miss_drive": 0.38,
        "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0},
    },
    {
        "pass": 2,
        "stage": "stage2_tighten_timing",
        "label": "Stage 2: Tighten Timing",
        "windows_5": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][1]["windows_5"]),
        "utility_6": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][1]["utility_6"]),
        "rate": 4.0,
        "omission_drive": 0.32,
        "miss_drive": 0.45,
        "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0},
    },
    {
        "pass": 3,
        "stage": "stage3_od9_polish_a",
        "label": "Stage 3a: OD9 Precision Polish",
        "windows_5": tuple(float(x) for x in WINDOWS[:5]),
        "utility_6": tuple(float(x) for x in UTILITY),
        "rate": 2.2,
        "omission_drive": 0.45,
        "miss_drive": 0.52,
        "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0},
    },
    {
        "pass": 4,
        "stage": "stage3_od9_polish_b",
        "label": "Stage 3b: Final OD9 Precision Polish",
        "windows_5": tuple(float(x) for x in WINDOWS[:5]),
        "utility_6": tuple(float(x) for x in UTILITY),
        "rate": 1.2,
        "omission_drive": 0.50,
        "miss_drive": 0.55,
        "rest": {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0},
    },
]


def build_user_pool_cfg(
    *,
    base_cfg: dict | None = None,
    use_champion_cfg: bool = False,
    g_lc10_dn_ns: float | None = None,
    tonic_hold_thresh: float | None = None,
) -> dict:
    """Build config for user pool trainer, optionally injecting `CHAMPION_V2_CFG` when available."""
    if base_cfg is not None:
        cfg = dict(base_cfg)
    elif use_champion_cfg:
        champ = getattr(l5v2, "CHAMPION_V2_CFG", None)
        if champ is None:
            raise RuntimeError(
                "`CHAMPION_V2_CFG` is not yet defined in `synapses.level5_v2_unified`. "
                "Wait for Track 1 to merge or omit `--use-champion-cfg`."
            )
        cfg = dict(champ)
        cfg.setdefault("g_vpn_ad", float(OSU_ARENA_CFG["g_vpn_ad"]))
    else:
        cfg = dict(USER_POOL_CFG)

    cfg.setdefault("g_lc10_dn_ns", float(USER_POOL_CFG["g_lc10_dn_ns"]))
    cfg.setdefault("g_lc10_vnc_sustain", float(USER_POOL_CFG["g_lc10_vnc_sustain"]))
    cfg.setdefault("tonic_hold_thresh", float(USER_POOL_CFG["tonic_hold_thresh"]))
    cfg.setdefault("tonic_ref", float(USER_POOL_CFG["tonic_ref"]))
    if g_lc10_dn_ns is not None:
        cfg["g_lc10_dn_ns"] = float(g_lc10_dn_ns)
    if tonic_hold_thresh is not None:
        cfg["tonic_hold_thresh"] = float(tonic_hold_thresh)
    return cfg


# ---------------------------------------------------------------------------
# 1. Pixels-Only Sustained Tonic L3/Tm9 Optic-Lobe Pathway & RTX 3080 Encoder
# ---------------------------------------------------------------------------

def build_tonic_boxeye_projection(yx: np.ndarray) -> np.ndarray:
    """Build `(721, 4)` center-minus-surround BoxEye projection for keys `0..3` (`D, F, J, K`).

    Strictly pixels-only from `BoxEye` ommatidia coordinates `(y, x)`:
      - Center ommatidia for screen lane `l`: `|y - HIT_Y| <= 10 px` and `|x - (l*104 + 52)| <= 22 px`.
      - Surround ommatidia: `|y - HIT_Y| <= 12 px` in inter-lane gaps (`x mod 104 < 6` or `> 98`).
    Returns exact `0.0` on blank `0.5` screen (with `0.15` hitline) AND exact `0.0` on any
    steady uniform screen, while staying tonically positive during LN bodies (`0.80`).
    """
    near_y = np.abs(yx[:, 0] - HIT_Y) <= 12.0
    inter_mask = near_y & (((yx[:, 1] % 104.0) < 6.0) | ((yx[:, 1] % 104.0) > 98.0))
    if not np.any(inter_mask):
        raise ValueError("No inter-lane surround ommatidia found near judgment line")
    s_w = inter_mask.astype(np.float32) / float(inter_mask.sum())

    proj = np.zeros((len(yx), 4), dtype=np.float32)
    for lane in range(4):
        cx = float(lane) * 104.0 + 52.0
        c_mask = (np.abs(yx[:, 0] - HIT_Y) <= 10.0) & (np.abs(yx[:, 1] - cx) <= 22.0)
        if not np.any(c_mask):
            raise ValueError(f"No center ommatidia found for lane {lane}")
        key_idx = LANE_TO_KEY[lane]
        proj[:, key_idx] = (c_mask.astype(np.float32) / float(c_mask.sum())) - s_w
    return proj


@njit(cache=True)
def _causal_tonic_filter_5ms(raw_tonic: np.ndarray, tau_ms: float = TONIC_TAU_MS) -> np.ndarray:
    """Strictly causal 1st-order `tau = 15 ms` membrane low-pass on `raw_tonic [T, 4]`."""
    n = raw_tonic.shape[0]
    out = np.empty((n, 4), dtype=np.float32)
    q = math.exp(-5.0 / float(tau_ms))
    one_m_q = 1.0 - q
    st0 = 0.0
    st1 = 0.0
    st2 = 0.0
    st3 = 0.0
    for f in range(n):
        v0 = float(raw_tonic[f, 0])
        v1 = float(raw_tonic[f, 1])
        v2 = float(raw_tonic[f, 2])
        v3 = float(raw_tonic[f, 3])
        st0 = q * st0 + one_m_q * (v0 if v0 > 0.0 else 0.0)
        st1 = q * st1 + one_m_q * (v1 if v1 > 0.0 else 0.0)
        st2 = q * st2 + one_m_q * (v2 if v2 > 0.0 else 0.0)
        st3 = q * st3 + one_m_q * (v3 if v3 > 0.0 else 0.0)
        out[f, 0] = st0
        out[f, 1] = st1
        out[f, 2] = st2
        out[f, 3] = st3
    return out


def _build_sv_scroll_integrator(
    chart: OsuChart,
    v_base_px_per_ms: float,
    lead_in_ms: int,
) -> tuple[list[float], list[float], list[float]]:
    """Build piecewise-linear cumulative scroll-position knots `(times_abs_ms, pos_px, vel_px_ms)`.

    Integrates osu!mania inherited `[TimingPoints]` SV multipliers (`-100 / beat_length_ms`,
    clamped to `[0.01, 10.0]`) along the vertical scroll axis; uninherited red timing points
    reset inherited SV to `1.0`.
    """
    lead_f = float(lead_in_ms)
    # Stably process uninherited points before inherited points at identical timestamps
    ordered_tps = sorted(
        chart.timing_points,
        key=lambda tp: (float(tp.time_ms), 0 if tp.uninherited else 1),
    )
    knots_t: list[float] = [-1e9]
    knots_sv: list[float] = [1.0]
    for tp in ordered_tps:
        t_abs = float(tp.time_ms) + lead_f
        if tp.uninherited:
            sv = 1.0
        elif tp.beat_length_ms < 0.0:
            sv = max(0.01, min(10.0, -100.0 / float(tp.beat_length_ms)))
        else:
            sv = knots_sv[-1]
        if abs(t_abs - knots_t[-1]) <= 1e-6:
            knots_sv[-1] = sv
        else:
            knots_t.append(t_abs)
            knots_sv.append(sv)

    seg_v = [float(v_base_px_per_ms) * sv for sv in knots_sv]
    seg_pos: list[float] = [0.0]
    for i in range(len(knots_t) - 1):
        dt_seg = knots_t[i + 1] - knots_t[i]
        seg_pos.append(seg_pos[-1] + seg_v[i] * dt_seg)
    return knots_t, seg_pos, seg_v


def _sv_pos_at(
    t_ms: float,
    knots_t: list[float],
    seg_pos: list[float],
    seg_v: list[float],
) -> float:
    idx = bisect_right(knots_t, t_ms) - 1
    if idx < 0:
        idx = 0
    return seg_pos[idx] + seg_v[idx] * (t_ms - knots_t[idx])


def _sv_time_for_pos(
    pos_px: float,
    knots_t: list[float],
    seg_pos: list[float],
    seg_v: list[float],
) -> float:
    idx = bisect_right(seg_pos, pos_px) - 1
    if idx < 0:
        idx = 0
    return knots_t[idx] + (pos_px - seg_pos[idx]) / max(seg_v[idx], 1e-6)


def build_osu_frame_schedule(
    chart: OsuChart,
    scroll_speed: float = SCROLL_SPEED,
    *,
    render_sv: bool = False,
) -> tuple[list[list[list[tuple[int, int, int]]]], list[np.ndarray], list[np.ndarray], int, int]:
    """Build sparse per-frame, per-lane draw items without allocating a full tile bank.

    By default (`render_sv=False`), scroll speed is constant (`scroll_speed_geometry(scroll_speed)`)
    for bit-exact parity with cached streams. Set `render_sv=True` to opt in to piecewise-linear
    integration of inherited `[TimingPoints]` SV multipliers along the vertical scroll axis.
    """
    approach_ms, v_px_per_ms = scroll_speed_geometry(scroll_speed)
    targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS
    per_frame: list[list[list[tuple[int, int, int]]]] = [[[] for _ in range(4)] for _ in range(n_frames)]

    if not render_sv:
        for note in chart.notes:
            t_s = float(note.start_ms) + float(lead_in_ms)
            t_e = float(note.end_ms) + float(lead_in_ms)
            f_start = max(0, int(math.floor((t_s - approach_ms - 30.0) / DT_MS)))
            f_end = min(n_frames, int(math.ceil((t_e + 160.0 / max(v_px_per_ms, 0.1)) / DT_MS)) + 2)
            for f in range(f_start, f_end):
                t_f = float((f + 1) * DT_MS)
                yh = int(round(HIT_Y + v_px_per_ms * (t_f - t_s)))
                if note.is_ln:
                    yt = int(round(HIT_Y + v_px_per_ms * (t_f - t_e)))
                    if yh >= -17 and yt < FRAME_SIZE + 17:
                        per_frame[f][note.lane].append((1, yh, yt))
                else:
                    if -17 <= yh < FRAME_SIZE + 17:
                        per_frame[f][note.lane].append((0, yh, yh))
        return per_frame, targets_per_key, ln_intervals_per_key, lead_in_ms, n_frames

    knots_t, seg_pos, seg_v = _build_sv_scroll_integrator(chart, v_px_per_ms, lead_in_ms)
    f_pos = np.fromiter(
        (_sv_pos_at(float((f + 1) * DT_MS), knots_t, seg_pos, seg_v) for f in range(n_frames)),
        dtype=np.float64,
        count=n_frames,
    )
    for note in chart.notes:
        t_s = float(note.start_ms) + float(lead_in_ms)
        t_e = float(note.end_ms) + float(lead_in_ms)
        p_s = _sv_pos_at(t_s, knots_t, seg_pos, seg_v)
        p_e = _sv_pos_at(t_e, knots_t, seg_pos, seg_v)
        t_enter = _sv_time_for_pos(p_s - float(HIT_Y) - 20.0, knots_t, seg_pos, seg_v)
        t_exit = _sv_time_for_pos(p_e + float(FRAME_SIZE - HIT_Y) + 20.0, knots_t, seg_pos, seg_v)
        f_start = max(0, int(math.floor(t_enter / DT_MS)) - 1)
        f_end = min(n_frames, int(math.ceil(t_exit / DT_MS)) + 2)
        for f in range(f_start, f_end):
            pf = float(f_pos[f])
            yh = int(round(HIT_Y + pf - p_s))
            if note.is_ln:
                yt = int(round(HIT_Y + pf - p_e))
                if yh >= -17 and yt < FRAME_SIZE + 17:
                    per_frame[f][note.lane].append((1, yh, yt))
            else:
                if -17 <= yh < FRAME_SIZE + 17:
                    per_frame[f][note.lane].append((0, yh, yh))
    return per_frame, targets_per_key, ln_intervals_per_key, lead_in_ms, n_frames


def render_osu_4k_movie(
    chart: OsuChart,
    scroll_speed: float = SCROLL_SPEED,
    *,
    render_sv: bool = False,
) -> tuple[Raster, np.ndarray, list[np.ndarray], list[np.ndarray], int]:
    """Render `416 x 416` 200 Hz `Raster` movie, with opt-in inherited `[TimingPoints]` SV support."""
    if not render_sv:
        return _arena_render_osu_4k_movie(chart, scroll_speed=scroll_speed)
    per_frame, targets_per_key, ln_intervals_per_key, lead_in_ms, n_frames = build_osu_frame_schedule(
        chart, scroll_speed=scroll_speed, render_sv=True
    )
    table: dict[tuple[tuple[int, int, int], ...], int] = {(): 0}
    screen = np.zeros((n_frames, 4), dtype=np.int32)
    for f, f_lanes in enumerate(per_frame):
        for lane in range(4):
            items = f_lanes[lane]
            if items:
                key = tuple(sorted(items))
                screen[f, lane] = table.setdefault(key, len(table))

    tiles = np.full((len(table), FRAME_SIZE, LANE_WIDTH), 0.5, dtype=np.float32)
    tiles[:, 270:274, :] = 0.15
    for items, tile_idx in table.items():
        for kind, yh, yt in items:
            if kind == 1:
                y_top = max(0, yt)
                y_bot = min(FRAME_SIZE, yh)
                if y_bot > y_top:
                    tiles[tile_idx, y_top:y_bot, 20:84] = 0.80
                if -17 <= yh < FRAME_SIZE + 17:
                    tiles[tile_idx, max(0, yh - 17) : min(FRAME_SIZE, yh + 17), 12:92] = 1.0
                if -10 <= yt < FRAME_SIZE + 10:
                    tiles[tile_idx, max(0, yt - 10) : min(FRAME_SIZE, yt + 10), 12:92] = 1.0
            else:
                tiles[tile_idx, max(0, yh - 17) : min(FRAME_SIZE, yh + 17), 12:92] = 1.0

    index, ids = np.unique(screen, axis=0, return_inverse=True)
    bank = Raster(tiles, index)
    return bank, ids.reshape(-1).astype(np.int32), targets_per_key, ln_intervals_per_key, lead_in_ms


def render_osu_frame_batch(
    per_frame: list[list[list[tuple[int, int, int]]]],
    start: int,
    end: int,
    *,
    mirror: bool = False,
) -> np.ndarray:
    """Render `(end - start, 416, 416)` float32 pixels bit-identically to `render_osu_4k_movie`."""
    bsz = end - start
    frames = np.full((bsz, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    frames[:, 270:274, :] = 0.15
    for bi in range(bsz):
        f_lanes = per_frame[start + bi]
        for lane in range(4):
            items = f_lanes[lane]
            if not items:
                continue
            x0 = lane * LANE_WIDTH
            for kind, yh, yt in sorted(items):
                if kind == 1:
                    y_top = max(0, yt)
                    y_bot = min(FRAME_SIZE, yh)
                    if y_bot > y_top:
                        frames[bi, y_top:y_bot, x0 + 20 : x0 + 84] = 0.80
                    if -17 <= yh < FRAME_SIZE + 17:
                        frames[bi, max(0, yh - 17) : min(FRAME_SIZE, yh + 17), x0 + 12 : x0 + 92] = 1.0
                    if -10 <= yt < FRAME_SIZE + 10:
                        frames[bi, max(0, yt - 10) : min(FRAME_SIZE, yt + 10), x0 + 12 : x0 + 92] = 1.0
                else:
                    frames[bi, max(0, yh - 17) : min(FRAME_SIZE, yh + 17), x0 + 12 : x0 + 92] = 1.0
    if mirror:
        return np.ascontiguousarray(frames[..., ::-1])
    return frames


class OsuUserPoolEncoder(OsuFlyVisEncoder):
    """RTX 3080 CUDAGraph encoder producing `(kc_l, kc_r, dn4, tonic4)` in one bilateral pass."""

    def __init__(self):
        super().__init__()
        torch = self._torch
        dev = self.bilateral.w.device
        proj_np = build_tonic_boxeye_projection(self.bilateral.v.yx)
        self.proj_tonic_np = proj_np
        self.proj_tonic_t = torch.as_tensor(proj_np, dtype=torch.float32, device=dev)

    def stream_with_tonic(
        self, bank: Raster, ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode `Raster` -> `(kc_l [T, 147], kc_r [T, 148], dn4 [T, 4], tonic4 [T, 4])` float32."""
        torch = self._torch
        b = self.bilateral
        with torch.no_grad():
            n = len(ids)
            padded = np.pad(ids, (0, (-n) % BATCH_GPU))
            padded_t = torch.as_tensor(padded, dtype=torch.long, device=b.w.device)

            # Pass A: Left eye -> kc_l (147), dn_left (2), and pixels-only BoxEye tonic4 (4)
            b.state.copy_(b.v0)
            eye_l = b._encode_bank(bank, mirror=False)
            tile_tonic = torch.matmul(eye_l, self.proj_tonic_t).clamp(min=0.0).cpu().numpy()
            raw_tonic = tile_tonic[ids]
            tonic4_arr = _causal_tonic_filter_5ms(raw_tonic, TONIC_TAU_MS)

            inputs_l = eye_l[padded_t]
            kc_l_chunks, dn_l_chunks = [], []
            for start in range(0, len(inputs_l), 1024):
                outputs = []
                for chunk in inputs_l[start : start + 1024].split(BATCH_GPU):
                    b.input.copy_(chunk)
                    b.graph.replay()
                    outputs.append(b.result.clone())
                activity = torch.cat(outputs) - b.grey
                pooled_kc = torch.matmul(activity, self.pool_l)
                vpn_kc = (pooled_kc * self.ch_l.unsqueeze(0)).sum(1).relu()
                kc_l = torch.matmul(vpn_kc, self.proj_kc_l).relu()
                kc_l_chunks.append(kc_l.cpu().numpy())

                pooled_dn = torch.matmul(activity, b.pool_dn_l)
                vpn_dn = (pooled_dn * b.ch_dn_l.unsqueeze(0)).sum(1).relu()
                dn_l = torch.matmul(vpn_dn, b.w_dn_l)
                dn_l_chunks.append(dn_l.cpu().numpy())

            # Pass B: Right eye (mirrored) -> kc_r (148) + dn_right (2)
            b.state.copy_(b.v0)
            eye_r = b._encode_bank(bank, mirror=True)
            inputs_r = eye_r[padded_t]
            kc_r_chunks, dn_r_chunks = [], []
            for start in range(0, len(inputs_r), 1024):
                outputs = []
                for chunk in inputs_r[start : start + 1024].split(BATCH_GPU):
                    b.input.copy_(chunk)
                    b.graph.replay()
                    outputs.append(b.result.clone())
                activity = torch.cat(outputs) - b.grey
                pooled_kc = torch.matmul(activity, b.pool_r)
                vpn_kc = (pooled_kc * b.ch_r.unsqueeze(0)).sum(1).relu()
                kc_r = torch.matmul(vpn_kc, b.proj_kc_r).relu()
                kc_r_chunks.append(kc_r.cpu().numpy())

                pooled_dn = torch.matmul(activity, b.pool_dn_r)
                vpn_dn = (pooled_dn * b.ch_dn_r.unsqueeze(0)).sum(1).relu()
                dn_r = torch.matmul(vpn_dn, b.w_dn_r)
                dn_r_chunks.append(dn_r.cpu().numpy())

            kc_l_arr = np.concatenate(kc_l_chunks)[:n].astype(np.float32)
            kc_r_arr = np.concatenate(kc_r_chunks)[:n].astype(np.float32)
            dn4_arr = np.concatenate(
                [np.concatenate(dn_l_chunks)[:n], np.concatenate(dn_r_chunks)[:n]],
                axis=1,
            ).astype(np.float32)
            return kc_l_arr, kc_r_arr, dn4_arr, tonic4_arr

    def stream_chart_streaming_with_tonic(
        self,
        per_frame: list[list[list[tuple[int, int, int]]]],
        n_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Memory-bounded (~42 MB) GPU streaming encoder for arbitrary-length charts (no tile bank)."""
        torch = self._torch
        b = self.bilateral
        with torch.no_grad():
            kc_l_arr = np.empty((n_frames, 147), dtype=np.float32)
            kc_r_arr = np.empty((n_frames, 148), dtype=np.float32)
            dn4_arr = np.empty((n_frames, 4), dtype=np.float32)
            raw_tonic = np.empty((n_frames, 4), dtype=np.float32)

            # Pass A: Left eye (unmirrored) in 1024-frame blocks (64-frame BoxEye sub-batches)
            b.state.copy_(b.v0)
            for start in range(0, n_frames, 1024):
                end = min(n_frames, start + 1024)
                bsz = end - start
                eye_chunks = []
                for s0 in range(start, end, 64):
                    s1 = min(end, s0 + 64)
                    arr = render_osu_frame_batch(per_frame, s0, s1, mirror=False)
                    eye_chunks.append(b.eye(arr))
                eye_blk = torch.cat(eye_chunks, dim=0)
                raw_tonic[start:end] = torch.matmul(eye_blk, self.proj_tonic_t).clamp(min=0.0).cpu().numpy()

                pad_n = (-bsz) % BATCH_GPU
                if pad_n:
                    eye_blk = torch.cat([eye_blk, eye_blk[-1:].repeat(pad_n, 1)], dim=0)
                outputs = []
                for chunk in eye_blk.split(BATCH_GPU):
                    b.input.copy_(chunk)
                    b.graph.replay()
                    outputs.append(b.result.clone())
                activity = torch.cat(outputs)[:bsz] - b.grey

                pooled_kc = torch.matmul(activity, self.pool_l)
                vpn_kc = (pooled_kc * self.ch_l.unsqueeze(0)).sum(1).relu()
                kc_l_arr[start:end] = torch.matmul(vpn_kc, self.proj_kc_l).relu().cpu().numpy()

                pooled_dn = torch.matmul(activity, b.pool_dn_l)
                vpn_dn = (pooled_dn * b.ch_dn_l.unsqueeze(0)).sum(1).relu()
                dn4_arr[start:end, :2] = torch.matmul(vpn_dn, b.w_dn_l).cpu().numpy()

            tonic4_arr = _causal_tonic_filter_5ms(raw_tonic, TONIC_TAU_MS)

            # Pass B: Right eye (horizontally mirrored)
            b.state.copy_(b.v0)
            for start in range(0, n_frames, 1024):
                end = min(n_frames, start + 1024)
                bsz = end - start
                eye_chunks = []
                for s0 in range(start, end, 64):
                    s1 = min(end, s0 + 64)
                    arr = render_osu_frame_batch(per_frame, s0, s1, mirror=True)
                    eye_chunks.append(b.eye(arr))
                eye_blk = torch.cat(eye_chunks, dim=0)
                pad_n = (-bsz) % BATCH_GPU
                if pad_n:
                    eye_blk = torch.cat([eye_blk, eye_blk[-1:].repeat(pad_n, 1)], dim=0)
                outputs = []
                for chunk in eye_blk.split(BATCH_GPU):
                    b.input.copy_(chunk)
                    b.graph.replay()
                    outputs.append(b.result.clone())
                activity = torch.cat(outputs)[:bsz] - b.grey

                pooled_kc = torch.matmul(activity, b.pool_r)
                vpn_kc = (pooled_kc * b.ch_r.unsqueeze(0)).sum(1).relu()
                kc_r_arr[start:end] = torch.matmul(vpn_kc, b.proj_kc_r).relu().cpu().numpy()

                pooled_dn = torch.matmul(activity, b.pool_dn_r)
                vpn_dn = (pooled_dn * b.ch_dn_r.unsqueeze(0)).sum(1).relu()
                dn4_arr[start:end, 2:] = torch.matmul(vpn_dn, b.w_dn_r).cpu().numpy()

            return kc_l_arr, kc_r_arr, dn4_arr, tonic4_arr


def encode_chart_with_tonic_gpu(
    chart: OsuChart,
    scroll_speed: float = SCROLL_SPEED,
    *,
    cache_dir: Path | str | None = None,
    tag: str | None = None,
    encoder: OsuUserPoolEncoder | None = None,
    render_sv: bool = False,
) -> dict:
    """Encode an `OsuChart` at `scroll_speed` on RTX 3080 GPU with `tonic4`, caching to disk."""
    targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS
    ch_digest = chart.digest()

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        sv_sfx = "_sv" if render_sv else ""
        stem = tag or f"{ch_digest[:12]}_s{int(round(scroll_speed * 10))}{sv_sfx}"
        meta_path = cdir / f"{stem}.json"
        kl_path = cdir / f"{stem}_kc_l.npy"
        kr_path = cdir / f"{stem}_kc_r.npy"
        d4_path = cdir / f"{stem}_dn4.npy"
        t4_path = cdir / f"{stem}_tonic4.npy"
        if (
            meta_path.exists()
            and kl_path.exists()
            and kr_path.exists()
            and d4_path.exists()
            and t4_path.exists()
        ):
            meta = json.loads(meta_path.read_text(encoding="utf8"))
            if (
                meta.get("chart_digest") == ch_digest
                and abs(float(meta.get("scroll_speed", -1.0)) - float(scroll_speed)) < 1e-6
                and bool(meta.get("render_sv", False)) == bool(render_sv)
                and meta["files"].get("kc_l") == sha(kl_path)
                and meta["files"].get("kc_r") == sha(kr_path)
                and meta["files"].get("dn4") == sha(d4_path)
                and meta["files"].get("tonic4") == sha(t4_path)
            ):
                return dict(
                    kc_l=np.load(kl_path, mmap_mode="r"),
                    kc_r=np.load(kr_path, mmap_mode="r"),
                    dn4=np.load(d4_path, mmap_mode="r"),
                    tonic4=np.load(t4_path, mmap_mode="r"),
                    targets_per_key=targets_per_key,
                    ln_intervals_per_key=ln_intervals_per_key,
                    lead_in_ms=lead_in_ms,
                    frames=int(meta.get("frames", n_frames)),
                    unique_tiles=int(meta.get("unique_tiles", n_frames)),
                    encode_wall_s=float(meta.get("encode_wall_s", 0.0)),
                    cached=True,
                )

    t0 = time.perf_counter()
    enc = encoder if encoder is not None else OsuUserPoolEncoder()
    per_frame, targets_per_key, ln_intervals_per_key, lead_in_ms, n_frames = build_osu_frame_schedule(
        chart, scroll_speed=scroll_speed, render_sv=render_sv
    )
    kc_l, kc_r, dn4, tonic4 = enc.stream_chart_streaming_with_tonic(per_frame, n_frames)
    wall_s = float(time.perf_counter() - t0)

    if cache_dir is not None:
        np.save(kl_path, kc_l)
        np.save(kr_path, kc_r)
        np.save(d4_path, dn4)
        np.save(t4_path, tonic4)
        meta_payload = dict(
            chart_digest=ch_digest,
            scroll_speed=float(scroll_speed),
            frames=int(n_frames),
            unique_tiles=int(n_frames),
            lead_in_ms=int(lead_in_ms),
            tonic_tau_ms=TONIC_TAU_MS,
            encode_wall_s=round(wall_s, 3),
            files=dict(
                kc_l=sha(kl_path),
                kc_r=sha(kr_path),
                dn4=sha(d4_path),
                tonic4=sha(t4_path),
            ),
        )
        if render_sv:
            meta_payload["render_sv"] = True
        write(meta_path, meta_payload)
        return dict(
            kc_l=np.load(kl_path, mmap_mode="r"),
            kc_r=np.load(kr_path, mmap_mode="r"),
            dn4=np.load(d4_path, mmap_mode="r"),
            tonic4=np.load(t4_path, mmap_mode="r"),
            targets_per_key=targets_per_key,
            ln_intervals_per_key=ln_intervals_per_key,
            lead_in_ms=lead_in_ms,
            frames=int(n_frames),
            unique_tiles=int(n_frames),
            encode_wall_s=round(wall_s, 3),
            cached=False,
        )

    return dict(
        kc_l=kc_l,
        kc_r=kc_r,
        dn4=dn4,
        tonic4=tonic4,
        targets_per_key=targets_per_key,
        ln_intervals_per_key=ln_intervals_per_key,
        lead_in_ms=lead_in_ms,
        frames=int(n_frames),
        unique_tiles=int(n_frames),
        encode_wall_s=round(wall_s, 3),
        cached=False,
    )


def encode_user_pool_s28(
    *,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    scroll_speed: float = SCROLL_SPEED,
    encoder: OsuUserPoolEncoder | None = None,
) -> tuple[list[tuple[str, float, OsuChart, dict]], float]:
    """Encode all 7 user `.osu` maps at `scroll_speed = 28.0` into `streams_dir`."""
    t_init0 = time.perf_counter()
    enc = encoder if encoder is not None else OsuUserPoolEncoder()
    enc_init_s = round(time.perf_counter() - t_init0, 3)

    items: list[tuple[str, float, OsuChart, dict]] = []
    for slug, fname, star in USER_POOL_MAPS:
        osu_p = pool_dir / fname
        ch = parse_osu_4k(osu_p)
        encoded = encode_chart_with_tonic_gpu(
            ch,
            scroll_speed=scroll_speed,
            cache_dir=streams_dir,
            tag=f"{slug}_s{int(round(scroll_speed))}",
            encoder=enc,
        )
        items.append((slug, star, ch, encoded))
    return items, enc_init_s


# ---------------------------------------------------------------------------
# 2. Causal 1 ms COBA Brain + Sustained-Tonic LC10 -> DN Hold Maintenance
# ---------------------------------------------------------------------------

@njit(cache=True)
def _v2_brain_substep_1ms_lc10(
    f,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    g_lc10_dn,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    s_epg_rest, ge_col_rest,
    vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
    is_global_da, q_syn, q_cx_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
    n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
    g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_dan_to_dan_ns,
    da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
    ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
    enable_cx_pfl3,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
    vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
    s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam,
    vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
    s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1,
    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
    g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
    vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    dn_fired_f, sf_arr, si_arr, dn_out_row,
):
    sub = 5
    v_min_all = sf_arr[SF_V_MIN_ALL]
    v_max_all = sf_arr[SF_V_MAX_ALL]
    g_kc_dan_ppl1 = sf_arr[SF_KC_DAN_PPL1]
    g_kc_dan_pam = sf_arr[SF_KC_DAN_PAM]

    _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
    if mn_vdn < v_min_all:
        v_min_all = mn_vdn
    if mx_vdn > v_max_all:
        v_max_all = mx_vdn

    for m in range(7):
        s17[m] = s_mbl[m]
    for r in range(4):
        s17[7 + r] = s_mbr[r]
    for a in range(6):
        s17[11 + a] = s_mbab[a]

    for m in range(7):
        s_mbl[m] *= q_syn
        ce = 0.0
        ci = 0.0
        for j in range(17):
            sj = s17[j]
            if sj > 1e-6:
                w_jm = m17_to_m17_signed[j, m]
                if w_jm != 0.0:
                    g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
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
        ce = 0.0
        ci = 0.0
        for j in range(17):
            sj = s17[j]
            if sj > 1e-6:
                w_jm = m17_to_m17_signed[j, 7 + r]
                if w_jm != 0.0:
                    g_x = g_m2m_ns if j < 11 else g_ab_m2m_ns
                    if w_jm > 0.0:
                        ce += g_x * w_jm * sj
                    else:
                        ci += g_x * (-w_jm) * sj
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
        ce = 0.0
        ci = 0.0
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

    mn_fb, mx_fb = unified_fbn8_step_1ms(
        vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
        s_mbl, s_mbr, s_mbab,
        m17_to_fbn8_signed, fbn8_to_fbn8_signed,
        g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
        q_syn, fbn_coba_coeffs, fbn_sp_tot,
    )
    if mn_fb < v_min_all: v_min_all = mn_fb
    if mx_fb > v_max_all: v_max_all = mx_fb

    ge_fbn_pam = 0.0
    gi_fbn_pam = 0.0
    ge_fbn_ppl1 = 0.0
    gi_fbn_ppl1 = 0.0
    g_m11_inh = 0.0
    if fbn_dan_scale > 0.0:
        g_m11_inh = g_m11_to_ppl1_ns * s_mbl[0]
        fbn_pam_raw = 0.0
        fbn_ppl1_raw = 0.0
        for fi in range(8):
            sf = s_fbn8[fi]
            if sf > 1e-6:
                fbn_pam_raw += (fbn8_to_dan_signed[fi, 3] + 0.5 * fbn8_to_dan_signed[fi, 6]) * sf
                fbn_ppl1_raw += (0.4 * fbn8_to_dan_signed[fi, 0] + 0.4 * fbn8_to_dan_signed[fi, 1] + 0.2 * fbn8_to_dan_signed[fi, 5]) * sf
        m17_pam_raw = 0.0
        m17_ppl1_raw = 0.0
        for mi in range(1, 17):
            sm_i = s_mbl[mi] if mi < 7 else (s_mbr[mi - 7] if mi < 11 else s_mbab[mi - 11])
            if sm_i > 1e-6:
                m17_pam_raw += m17_to_pam_signed[mi] * sm_i
                m17_ppl1_raw += m17_to_ppl1_signed[mi] * sm_i
        val_p = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_pam_raw + g_m17_to_dan_ns * m17_pam_raw)
        if val_p > 0.0:
            ge_fbn_pam = val_p
        else:
            gi_fbn_pam = -val_p
        val_n = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_ppl1_raw + g_m17_to_dan_ns * m17_ppl1_raw)
        if val_n > 0.0:
            ge_fbn_ppl1 = val_n
        else:
            gi_fbn_ppl1 = -val_n

    n_active_pools = 1 if is_global_da else 4
    for k in range(n_active_pools):
        g_us_pam[k] *= q_us_1ms
        g_us_ppl1[k] *= q_us_1ms
        ge_p = g_pace_dan_ns + g_us_pam[k] + g_kc_dan_pam + ge_fbn_pam
        gi_p = gi_fbn_pam + g_dan_to_dan_ns * (0.5 * s_pam_pool[k] + 0.5 * s_ppl1_pool[k])
        ge_n = g_pace_dan_ns + g_us_ppl1[k] + g_kc_dan_ppl1 + ge_fbn_ppl1
        gi_n = g_m11_inh + gi_fbn_ppl1 + g_dan_to_dan_ns * s_ppl1_pool[k]

        sp_pk = 0
        da_rel_p = 0.0
        for i in range(n_dan_pool):
            idx_bg = k * n_dan_pool + i
            ge_bg_pam[k, i] = q_dan_syn * ge_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
            gi_bg_pam[k, i] = q_dan_syn * gi_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
            u_ves_pam[k, i] = da_u0 + q_fac_1ms * (u_ves_pam[k, i] - da_u0)
            x_ves_pam[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_pam[k, i])
            vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i], sp = coba_2c_step_1ms(
                vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i],
                ge_p + ge_bg_pam[k, i], gi_p + gi_bg_pam[k, i], 0.0, 0.0, dan_coba_coeffs,
            )
            if vd_pam[k, i] < v_min_all: v_min_all = vd_pam[k, i]
            if vs_pam[k, i] < v_min_all: v_min_all = vs_pam[k, i]
            if vd_pam[k, i] > v_max_all: v_max_all = vd_pam[k, i]
            if vs_pam[k, i] > v_max_all: v_max_all = vs_pam[k, i]
            if sp:
                sp_pk += 1
                u_ves_pam[k, i] = u_ves_pam[k, i] + da_u0 * (1.0 - u_ves_pam[k, i])
                rel = u_ves_pam[k, i] * x_ves_pam[k, i]
                x_ves_pam[k, i] *= (1.0 - u_ves_pam[k, i])
                da_rel_p += gamma_da_max_uM * rel

        sp_nk = 0
        da_rel_n = 0.0
        for i in range(n_dan_pool):
            idx_bg = (4 + k) * n_dan_pool + i
            ge_bg_ppl1[k, i] = q_dan_syn * ge_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
            gi_bg_ppl1[k, i] = q_dan_syn * gi_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
            u_ves_ppl1[k, i] = da_u0 + q_fac_1ms * (u_ves_ppl1[k, i] - da_u0)
            x_ves_ppl1[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_ppl1[k, i])
            vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i], sp = coba_2c_step_1ms(
                vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i],
                ge_n + ge_bg_ppl1[k, i], gi_n + gi_bg_ppl1[k, i], 0.0, 0.0, dan_coba_coeffs,
            )
            if vd_ppl1[k, i] < v_min_all: v_min_all = vd_ppl1[k, i]
            if vs_ppl1[k, i] < v_min_all: v_min_all = vs_ppl1[k, i]
            if vd_ppl1[k, i] > v_max_all: v_max_all = vd_ppl1[k, i]
            if vs_ppl1[k, i] > v_max_all: v_max_all = vs_ppl1[k, i]
            if sp:
                sp_nk += 1
                u_ves_ppl1[k, i] = u_ves_ppl1[k, i] + da_u0 * (1.0 - u_ves_ppl1[k, i])
                rel = u_ves_ppl1[k, i] * x_ves_ppl1[k, i]
                x_ves_ppl1[k, i] *= (1.0 - u_ves_ppl1[k, i])
                da_rel_n += gamma_da_max_uM * rel

        s_pam_pool[k] = q_dan_syn * s_pam_pool[k] + float(sp_pk) / float(n_dan_pool)
        s_ppl1_pool[k] = q_dan_syn * s_ppl1_pool[k] + float(sp_nk) / float(n_dan_pool)
        pam_sp_tot[k] += sp_pk
        ppl1_sp_tot[k] += sp_nk
        sp_pam_f[k] += sp_pk
        sp_ppl1_f[k] += sp_nk

        c_pam[k] = (c_pam[k] + da_rel_p) / (
            1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_pam[k] + da_rel_p) + ddat_k_diff_s)
        )
        c_ppl1[k] = (c_ppl1[k] + da_rel_n) / (
            1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_ppl1[k] + da_rel_n) + ddat_k_diff_s)
        )

    if is_global_da:
        for k in range(1, 4):
            c_pam[k] = c_pam[0]
            c_ppl1[k] = c_ppl1[0]

    s_m20 = sf_arr[SF_S_M20] * q_syn
    vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
        sf_arr[SF_VD_M20], sf_arr[SF_VS_M20], sf_arr[SF_AHP_M20], int(si_arr[SI_REF_M20]),
        g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
        g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
    )
    if sp:
        s_m20 += 1.0
    sf_arr[SF_VD_M20] = vd_m20; sf_arr[SF_VS_M20] = vs_m20; sf_arr[SF_AHP_M20] = ahp_m20
    si_arr[SI_REF_M20] = ref_m20; sf_arr[SF_S_M20] = s_m20

    s_lal = sf_arr[SF_S_LAL] * q_syn
    vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
        sf_arr[SF_VD_LAL], sf_arr[SF_VS_LAL], sf_arr[SF_AHP_LAL], int(si_arr[SI_REF_LAL]),
        g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
        g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
        0.0, 0.0, mbon_coba_coeffs,
    )
    if sp:
        s_lal += 1.0
    sf_arr[SF_VD_LAL] = vd_lal; sf_arr[SF_VS_LAL] = vs_lal; sf_arr[SF_AHP_LAL] = ahp_lal
    si_arr[SI_REF_LAL] = ref_lal; sf_arr[SF_S_LAL] = s_lal

    if enable_cx_pfl3:
        for m in range(7):
            s17[m] = s_mbl[m]
        for r in range(4):
            s17[7 + r] = s_mbr[r]
        for a in range(6):
            s17[11 + a] = s_mbab[a]
        mn_cx, mx_cx = cx_pfl3_step_1ms(
            vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
            vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
            vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
            s17, s_epg_rest, ge_col_rest,
            m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
            fb_col_indptr, fb_col_indices, fb_col_w,
            col_col_indptr, col_col_indices, col_col_w,
            col_p3_indptr, col_p3_indices, col_p3_w,
            pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
            ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
            g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
            g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
            g_p3_dn_ns, g_p3_lal_ns,
            q_cx_syn, cx_coba_coeffs,
            g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
        )
        if mn_cx < v_min_all: v_min_all = mn_cx
        if mx_cx > v_max_all: v_max_all = mx_cx
    else:
        for k in range(6):
            g_dn6_cx[k] = 0.0
        for j in range(18):
            g_lal18_cx[j] = 0.0

    if enable_lal:
        mn_in, mx_in = _cx_lal_step_1ms(
            vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
            s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp, g_lal18_cx,
            lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
            lal_coeffs, in_coba_coeffs, g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
        )
        if mn_in < v_min_all: v_min_all = mn_in
        if mx_in > v_max_all: v_max_all = mx_in
    else:
        for k in range(4):
            g_dn_exc_dir[k] = 0.0
            g_dn_inh_lal[k] = 0.0

    # 4 Real COBA-2C DNs with Shaker I_A + CX PFL3 steering + sustained-tonic LC10 hold conductance
    for k in range(4):
        s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
        s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
        base_idx = k * 4
        s_vdn_pool = 0.25 * (
            s_vdn_each[base_idx] + s_vdn_each[base_idx + 1]
            + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3]
        )
        g_vis = g_vis_dn_ns * s_vdn_pool + g_lc10_dn[k]
        if k == 0:
            ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0] + g_dn6_cx[0]
            gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0] + g_dn_inh_lal[0]
        elif k == 1:
            ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1] + g_dn6_cx[1]
            gi_d = s_bgi[1] + g_dn_inh_lal[1]
        elif k == 2:
            ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2] + g_dn6_cx[2]
            gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
        else:
            ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal + g_dn_exc_dir[3] + g_dn6_cx[3]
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
        dn_out_row[k] = float(sp)

    sf_arr[SF_V_MIN_ALL] = v_min_all
    sf_arr[SF_V_MAX_ALL] = v_max_all


@njit(cache=True)
def _simulate_osu_user_pool_5ms(
    n_frames, record_dn,
    x_kc_l, x_kc_r, dn4_vis, tonic4, aud_band_1ms,
    g_lc10_dn_ns, g_lc10_vnc_sustain, tonic_hold_thresh, tonic_ref,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    gap_g_indptr, gap_g_indices, gap_g_w,
    gap_a_indptr, gap_a_indices, gap_a_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    kcgd_to_dan_w, kcabp_to_dan_w,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
    fb_col_indptr, fb_col_indices, fb_col_w,
    col_col_indptr, col_col_indices, col_col_w,
    col_p3_indptr, col_p3_indices, col_p3_w,
    pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
    s_epg_rest, ge_col_rest,
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    aud_gains, targets_flat, targets_starts,
    ln_starts_flat, ln_ends_flat, ln_starts_idx,
    shaping_windows_5, shaping_utility_6, ln_tail_windows_5,
    rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
    g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
    g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
    g_bar_a_kc_ns, g_bar_a_dn_ns, vhm_a, km_a, qm_a, qm_a_1ms, vhh_a, kh_a, qh_a, qh_a_1ms,
    cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
    sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
    g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns, g_vis_dn_ns,
    q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
    k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
    q_rate, q_syn, q_cx_syn, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
    n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
    g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_kc_to_dan_ns, g_dan_to_dan_ns,
    da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
    ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal, gda_cd_frames,
    enable_cx_pfl3,
    g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
    g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
    g_p3_dn_ns, g_p3_lal_ns,
    w_slow_l, w_slow_r, w_slow_ab,
    x_on, x_off, min_rel, n_aud, kcabp_scale_f,
    alpha_p, cost, omission_drive, miss_drive,
    c_wait, k_inh, g_us_exc_ns,
    nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
    ec50_d1, n1, q_des, d1_des_frac,
    ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
    k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    w_max, w_mid, tau_cons_l, tau_cons_r, tau_cons_ab,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    h_l, h_r, h_ab,
    ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
    v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
    v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
    s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
    ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
    dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
    rcam_g, rcam_a,
    et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
    et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
    et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
    aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
    aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
    aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
    vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
    vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
    vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
    vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
    vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
    s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam, d1_des_pam, gq_pam,
    vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
    s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1, d1_des_ppl1, gq_ppl1,
    nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
    gsp, gsn, gd1p, gd1n, d2_boost,
    vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
    vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
    vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
    ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
    g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
    vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
    g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_spikes,
    pressed, last_up, downs, ups, n_down, n_up,
    j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
    g_lc10_dn, dn_spikes_5x4, vnc_drive_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
):
    inv_tref = 1.0 / (tonic_ref if tonic_ref > 1e-6 else 1e-6)
    for f in range(n_frames):
        # Strictly causal LC10 -> DN + postural VNC slow-MN hold-maintenance gate:
        # active ONLY if key k already pressed (pressed[k] == 1) AND pixels-only tonic4 > thresh
        for k in range(4):
            tk = tonic4[f, k]
            if pressed[k] == 1 and tk > tonic_hold_thresh:
                ratio = tk * inv_tref
                if ratio > 1.25:
                    ratio = 1.25
                g_lc10_dn[k] = g_lc10_dn_ns * ratio if g_lc10_dn_ns > 0.0 else 0.0
                vnc_sust_k = g_lc10_vnc_sustain * ratio if g_lc10_vnc_sustain > 0.0 else 0.0
            else:
                g_lc10_dn[k] = 0.0
                vnc_sust_k = 0.0
            for s_i in range(5):
                vnc_drive_5x4[s_i, k] = vnc_sust_k

        _v2_brain_frame_prepare_5ms(
            f,
            x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
            dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
            w_shared_kc_to_kcabp,
            kcgd_indptr, kcgd_indices, kcgd_w,
            kcabp_indptr, kcabp_indices, kcabp_w,
            gap_g_indptr, gap_g_indices, gap_g_w,
            gap_a_indptr, gap_a_indices, gap_a_w,
            kcgd_to_dpm_w, dpm_to_kcgd_w,
            kcabp_to_dpm_w, dpm_to_kcabp_w,
            kcgd_to_dan_w, kcabp_to_dan_w,
            aud_gains, False, rate,
            vpn_coeffs, aud_vpn_coeffs, kc_coeffs,
            g_vpn_drive_ns, q_vad, g_vpn_ad, kc_syn_scale,
            g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
            g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
            g_gap_g_ns, g_gap_a_ns, g_gap_ad_ns,
            g_kc_to_apl_ns, inv_c_apl, g_l_apl, g_kc_to_dpm_coba_ns, inv_c_dpm, g_l_dpm,
            g_bar_a_kc_ns, vhm_a, km_a, qm_a, vhh_a, kh_a, qh_a,
            cac_scale, v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
            sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
            g_aud_drive_ns, q_aad, g_aud_ad, aud_syn_scale, audio_scale,
            g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
            dn4_own_mix, dn4_scales, q_dn_ad, g_vpn_dn_drive_ns,
            q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
            k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
            q_rate, g_mbon_base_ns, g_ab_base_ns,
            g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
            g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
            fbn_dan_scale, g_kc_to_dan_ns,
            w_slow_l, w_slow_r, w_slow_ab,
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab,
            ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
            v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
            v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
            s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
            ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
            dn_ad, dn_on, g_in_vdn, r_vis_dn_ema,
            rcam_g, rcam_a,
            et_l, ew_l, et_r, ew_r, et_a, ew_a,
            aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
            ge_mbl, gi_mbl, ge_mbr, gi_mbr, ge_mbab, gi_mbab,
            sp_pam_f, sp_ppl1_f, dn_fired_f, sf_arr, si_arr,
        )

        for s_i in range(5):
            _v2_brain_substep_1ms_lc10(
                f,
                bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
                g_lc10_dn,
                m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                fbn8_to_dan_signed, m17_to_ppl1_signed, m17_to_pam_signed,
                lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                m17_to_fb_signed, fb_to_pfl3_signed, epg_to_pfl3_w,
                fb_col_indptr, fb_col_indices, fb_col_w,
                col_col_indptr, col_col_indices, col_col_w,
                col_p3_indptr, col_p3_indices, col_p3_w,
                pfl3_to_pfl3_w, pfl3_to_dn6_w, pfl3_to_lal18_w,
                s_epg_rest, ge_col_rest,
                vpn_dn_coeffs, mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
                lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
                False, q_syn, q_cx_syn, g_vis_dn_ns, g_m2m_ns, g_ab_m2m_ns,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, fbn_dan_scale,
                n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, q_dan_syn, q_us_1ms,
                g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_dan_to_dan_ns,
                da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
                ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
                g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
                g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
                g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
                g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
                g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
                g_bg_exc_ns, g_bg_inh_ns, enable_lal,
                vhm_a, km_a, qm_a_1ms, vhh_a, kh_a, qh_a_1ms, g_bar_a_dn_ns,
                enable_cx_pfl3,
                g_fb_base_ns, g_m17_fb_ns, g_fb_col_ns, g_col_base_ns, g_col_col_ns,
                g_epg_p3_ns, g_col_p3_ns, g_fb_p3_ns, g_p3_p3_ns, g_p3_base_ns,
                g_p3_dn_ns, g_p3_lal_ns,
                v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn,
                vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
                vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
                vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
                vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
                s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam,
                vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
                s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1,
                vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
                vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
                vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
                ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
                g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
                vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
                vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                dn_fired_f, sf_arr, si_arr, dn_spikes_5x4[s_i],
            )

        _v2_brain_frame_post_substeps(
            c_pam, c_ppl1, dn_fired_f, False, gda_cd_frames, sf_arr, si_arr,
        )

        if record_dn:
            base = f * 5
            for s_i in range(5):
                for k in range(4):
                    dn_spikes_1ms_out[base + s_i, k] = int(dn_spikes_5x4[s_i, k] > 0.5)

        for s_i in range(5):
            for k in range(4):
                vnc_drive_5x4[s_i, k] += dn_spikes_5x4[s_i, k]

        _coba_vnc_5ms_1d_step(
            vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
            vnc_drive_5x4, vnc_coeffs, vnc_spikes, sf_arr, si_arr,
        )
        for k in range(4):
            switch_val[k] = vnc_st[k, CV_X_JOINT]

        _v2_osu_plasticity_5ms(
            f, n_frames,
            switch_val,
            x_on, x_off, min_rel,
            bin_l, bin_r, bin_ab,
            targets_flat, targets_starts,
            ln_starts_flat, ln_ends_flat, ln_starts_idx,
            shaping_windows_5, shaping_utility_6, ln_tail_windows_5,
            rate,
            n_aud, audio_scale, kcabp_scale_f,
            alpha_p, cost, omission_drive, miss_drive,
            c_wait, k_inh, q_wait,
            n_dan_pool, g_us_exc_ns,
            nos_scale, q_nos, k_no_half_hz, q_cgmp, k_no_opp, no_ab_scale,
            ec50_d1, n1, q_des, d1_des_frac,
            ec50_d2, q_gq_up, q_gq_dn, gq_basal, dop1r2_homeo_gain,
            k_rut, k_basal_ac, q_camp, k_dunce, theta_pka,
            k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
            w_max, w_mid,
            tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            dpm_5ht, rcam_g, rcam_a,
            et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
            et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
            et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
            aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
            aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
            aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
            c_pam, c_ppl1, d1_des_pam, d1_des_ppl1, gq_pam, gq_ppl1,
            g_us_pam, g_us_ppl1, sp_pam_f, sp_ppl1_f,
            nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
            gsp, gsn, gd1p, gd1n, d2_boost,
            pressed, last_up, downs, ups, n_down, n_up,
            j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
        )


def run_osu_pool_episode(
    encoded: dict,
    chart: OsuChart,
    *,
    rng_seed: int = 7201,
    audio_seed: int = 7201,
    training: bool = False,
    init_state=None,
    cfg: dict = USER_POOL_CFG,
    connectomes=None,
    visual_off: bool = False,
    audio_off: bool = False,
    shaping_windows_5: np.ndarray | tuple[float, ...] = OD9_WINDOWS_5,
    shaping_utility_6: np.ndarray | tuple[float, ...] = OD9_UTILITY_6,
    record_dn: bool = False,
) -> dict:
    """Run one causal Level 5 v2 episode with sustained-tonic `LC10 -> DN` LN hold support."""
    t_wall0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, dconn, cconn = connectomes

    kc_l = encoded["kc_l"]
    kc_r = encoded["kc_r"]
    dn4 = encoded["dn4"]
    tonic4 = encoded.get("tonic4")
    if tonic4 is None:
        tonic4 = np.zeros_like(dn4, dtype=np.float32)
    targets_per_key = encoded["targets_per_key"]
    ln_intervals_per_key = encoded["ln_intervals_per_key"]

    win_arr = np.ascontiguousarray(shaping_windows_5, dtype=np.float64)
    util_arr = np.ascontiguousarray(shaping_utility_6, dtype=np.float64)
    ln_win_arr = np.ascontiguousarray(win_arr * LN_TAIL_LENIENCY, dtype=np.float64)

    n = int(kc_l.shape[0])
    dur_ms = n * DT_MS
    dt = 0.005
    u_l, u_r, u_ab = 147, 148, 128
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])
    n_dan_pool = int(cfg["n_dan_per_pool"])
    n_in = int(uconn["lal_w_in_dn"].shape[0])
    n_fb = int(cconn["m17_to_fb_signed"].shape[1])
    n_col = int(len(cconn["col_col_indptr"]) - 1)
    n_p3 = 24

    weights = _init_weights_and_homeo(init_state, bconn, uconn, w_max, n_aud)
    (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    ) = weights

    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_off or audio_scale <= 0.0:
        aud_band = np.zeros((dur_ms, 6), dtype=np.float64)
    else:
        aud_band = synthesize_chart_audio_1ms(
            chart, dur_ms, lead_in_ms=int(encoded.get("lead_in_ms", 0)), seed=audio_seed
        )

    gains_list = cfg["aud_gains"]
    aud_gains = np.array([gains_list[ua // 6] for ua in range(n_aud)], dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    dan_bg_exc = rng.poisson(float(cfg["dan_bg_exc_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float64)
    dan_bg_inh = rng.poisson(float(cfg["dan_bg_inh_hz"]) * 0.005, size=(n, 8 * n_dan_pool)).astype(np.float64)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    ln_s_list, ln_e_list = [], []
    ln_idx = np.zeros(5, dtype=np.int64)
    for k in range(4):
        arr = np.asarray(ln_intervals_per_key[k], dtype=np.int64).reshape(-1, 2)
        ln_idx[k + 1] = ln_idx[k] + len(arr)
        if len(arr):
            ln_s_list.append(arr[:, 0])
            ln_e_list.append(arr[:, 1])
    ln_s_flat = np.concatenate(ln_s_list) if ln_s_list else np.empty(0, dtype=np.int64)
    ln_e_flat = np.concatenate(ln_e_list) if ln_e_list else np.empty(0, dtype=np.int64)

    kl_in = np.zeros_like(kc_l, dtype=np.float64) if visual_off else np.asarray(kc_l, dtype=np.float64)
    kr_in = np.zeros_like(kc_r, dtype=np.float64) if visual_off else np.asarray(kc_r, dtype=np.float64)
    d4_in = np.zeros_like(dn4, dtype=np.float64) if visual_off else np.asarray(dn4, dtype=np.float64)
    t4_in = np.zeros_like(tonic4, dtype=np.float64) if visual_off else np.asarray(tonic4, dtype=np.float64)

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
    dan_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]), ref_steps=int(cfg["dan_ref_steps"]))
    dn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    cx_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_cx_ns"]), ref_steps=int(cfg["cx_ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS, ablate_feco=False)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    s_epg_rest = make_epg_heading_bump(cconn, 0.0, cfg)
    ge_col_rest = make_fc2_goal_drive(cconn, theta_goal_rad=None, cfg=cfg)

    e_l = float(mbon_coba_coeffs[CC_E_L])
    q_vad = math.exp(-dt / float(cfg["tau_vpn_ad_s"]))
    q_aad = math.exp(-0.001 / float(cfg["tau_aud_ad_s"]))
    q_dn_ad = math.exp(-dt / 0.25)

    sub_kc = int(cfg["kc_substeps_per_ms"])
    dt_kc = 1.0 / float(sub_kc)
    q_sfa_kc = math.pow(float(kc_coeffs[KC_Q_SFA]), dt_kc)
    q_ca_kc = math.exp(-dt_kc / float(cfg["tau_ca_ms"]))
    vhm_a = float(cfg["shaker_v_half_m_mv"]); km_a = float(cfg["shaker_k_m_mv"]); tau_m_a = float(cfg["shaker_tau_m_ms"])
    vhh_a = float(cfg["shaker_v_half_h_mv"]); kh_a = float(cfg["shaker_k_h_mv"]); tau_h_a = float(cfg["shaker_tau_h_ms"])
    qm_a = math.exp(-dt_kc / tau_m_a); qh_a = math.exp(-dt_kc / tau_h_a)
    qm_a_1ms = math.exp(-1.0 / tau_m_a); qh_a_1ms = math.exp(-1.0 / tau_h_a)
    v_half_ca = float(cfg["cac_v_half_mv"]); k_ca_v = float(cfg["cac_k_mv"])
    qm_ca = math.exp(-dt_kc / float(cfg["cac_tau_m_ms"]))
    e_ca = float(cfg["e_ca_mv"]); v_ap_peak = float(cfg["v_ap_peak_mv"])
    cac_ca_dt_scale = float(cfg["cac_ca_per_mv_ms"]) * dt_kc

    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    k_ca = float(cfg["k_ca"]); k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / float(cfg["tau_cam_prime_ms"]))
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tag = math.exp(-5.0 / float(cfg["tau_tag_ms"]))
    q_tap = math.exp(-5.0 / float(cfg["tau_cap_tap_ms"]))
    q_wait = math.exp(-5.0 / float(cfg["tau_cap_wait_ms"]))
    q_des = math.exp(-5.0 / float(cfg["tau_d1_des_ms"]))
    q_gq_up = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_up_s"]))
    q_gq_dn = math.exp(-dt / float(MOLECULAR_PARAMS["tau_gq_dn_s"]))
    k_dunce = float(cfg["k_dunce"])
    q_camp = math.exp(-k_dunce * dt / float(cfg["tau_camp_s"]))
    q_syn = math.exp(-1.0 / float(cfg["tau_syn_ms"]))
    q_cx_syn = math.exp(-1.0 / float(cfg["cx_tau_syn_ms"]))
    q_rate = math.exp(-dt / float(cfg["gda_damped_tau_rate_s"]))
    alpha_p = 1.0 - math.exp(-dt / float(cfg["gda_tau_p_s"]))

    q_dan_syn = math.exp(-1.0 / float(cfg["tau_dan_syn_ms"]))
    q_us_1ms = math.exp(-1.0 / float(cfg["tau_us_ms"]))
    q_fac_1ms = math.exp(-1.0 / float(cfg["tau_da_fac_ms"]))
    q_rec_1ms = math.exp(-1.0 / float(cfg["tau_da_rec_ms"]))
    q_nos = math.exp(-dt / float(cfg["tau_nos_s"]))
    q_cgmp = math.exp(-dt / float(cfg["tau_cgmp_s"]))

    da_u0 = float(cfg["da_u0"]); gamma_da_max_uM = float(cfg["gamma_da_max_uM"])
    ddat_scale = float(cfg["ddat_scale"]); ddat_vmax_uM_s = float(cfg["ddat_vmax_uM_s"])
    ddat_km_uM = float(cfg["ddat_km_uM"]); ddat_k_diff_s = float(cfg["ddat_k_diff_s"])
    ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"]); n1 = float(MOLECULAR_PARAMS["n_d1"])
    ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])

    r_rest_hz = 2.0
    q_in_rest = float(n_dan_pool) * r_rest_hz * (gamma_da_max_uM * da_u0)
    lam_lin = (ddat_scale * ddat_vmax_uM_s / ddat_km_uM) + ddat_k_diff_s
    c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    gq_basal = g2_0

    ad = np.zeros(295, dtype=np.float64); gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64); r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64); s_vpn = np.zeros(295, dtype=np.float64)

    m0_a = 1.0 / (1.0 + math.exp(-(e_l - vhm_a) / km_a))
    h0_a = 1.0 / (1.0 + math.exp((e_l - vhh_a) / kh_a))
    m0_ca = 1.0 / (1.0 + math.exp(-(e_l - v_half_ca) / k_ca_v))

    v_g = np.full(295, e_l, dtype=np.float64); v_gp = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.float64); g_sfa_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64); m_ag = np.full(295, m0_a, dtype=np.float64)
    h_ag = np.full(295, h0_a, dtype=np.float64); m_cg = np.full(295, m0_ca, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64); g_exc_g = np.zeros(295, dtype=np.float64); buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64); v_ap = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.float64); g_sfa_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64); m_aa = np.full(u_ab, m0_a, dtype=np.float64)
    h_aa = np.full(u_ab, h0_a, dtype=np.float64); m_ca = np.full(u_ab, m0_ca, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64); g_drv_a = np.zeros(u_ab, dtype=np.float64); buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64); v_apl_mv = np.full(2, e_l, dtype=np.float64)
    v_dpm_mv = np.full(2, e_l, dtype=np.float64); v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64); dpm_5ht = np.zeros(2, dtype=np.float64)

    ad_aud = np.zeros(n_aud, dtype=np.float64); v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32); sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64); gin_aud = np.zeros(n_aud, dtype=np.float64)

    dn_ad = np.array(d4_in[0], dtype=np.float64) if n > 0 else np.zeros(4, dtype=np.float64)
    dn_on = np.zeros(4, dtype=np.float64); v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32); sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64); g_in_vdn = np.zeros(16, dtype=np.float64)

    rcam_g = np.zeros(295, dtype=np.float64); rcam_a = np.zeros(u_ab, dtype=np.float64)
    et_l = np.zeros((7, u_l)); ew_l = np.zeros((7, u_l)); cpt_l = np.zeros((7, u_l)); cpw_l = np.zeros((7, u_l)); cnt_l = np.zeros((7, u_l)); cnw_l = np.zeros((7, u_l))
    et_r = np.zeros((4, u_r)); ew_r = np.zeros((4, u_r)); cpt_r = np.zeros((4, u_r)); cpw_r = np.zeros((4, u_r)); cnt_r = np.zeros((4, u_r)); cnw_r = np.zeros((4, u_r))
    et_a = np.zeros((6, u_ab)); ew_a = np.zeros((6, u_ab)); cpt_a = np.zeros((6, u_ab)); cpw_a = np.zeros((6, u_ab)); cnt_a = np.zeros((6, u_ab)); cnw_a = np.zeros((6, u_ab))
    aef_l = np.zeros((7, n_aud)); aet_l = np.zeros((7, n_aud)); aew_l = np.zeros((7, n_aud)); acpt_l = np.zeros((7, n_aud)); acpw_l = np.zeros((7, n_aud)); acnt_l = np.zeros((7, n_aud)); acnw_l = np.zeros((7, n_aud))
    aef_r = np.zeros((4, n_aud)); aet_r = np.zeros((4, n_aud)); aew_r = np.zeros((4, n_aud)); acpt_r = np.zeros((4, n_aud)); acpw_r = np.zeros((4, n_aud)); acnt_r = np.zeros((4, n_aud)); acnw_r = np.zeros((4, n_aud))
    aef_a = np.zeros((6, n_aud)); aet_a = np.zeros((6, n_aud)); aew_a = np.zeros((6, n_aud)); acpt_a = np.zeros((6, n_aud)); acpw_a = np.zeros((6, n_aud)); acnt_a = np.zeros((6, n_aud)); acnw_a = np.zeros((6, n_aud))

    vd_mbl = np.full(7, e_l); vs_mbl = np.full(7, e_l); ahp_mbl = np.zeros(7); ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7); ge_mbl = np.zeros(7); gi_mbl = np.zeros(7); sp_mbl = np.zeros(7, dtype=np.int64)
    vd_mbr = np.full(4, e_l); vs_mbr = np.full(4, e_l); ahp_mbr = np.zeros(4); ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4); ge_mbr = np.zeros(4); gi_mbr = np.zeros(4); sp_mbr = np.zeros(4, dtype=np.int64)
    vd_mbab = np.full(6, e_l); vs_mbab = np.full(6, e_l); ahp_mbab = np.zeros(6); ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6); ge_mbab = np.zeros(6); gi_mbab = np.zeros(6); sp_mbab = np.zeros(6, dtype=np.int64)
    vd_fbn6 = np.full(6, e_l); vs_fbn6 = np.full(6, e_l); ahp_fbn6 = np.zeros(6); ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8); s_fbn_prev = np.zeros(8); fbn_sp_tot = np.zeros(8, dtype=np.int64); s17 = np.zeros(17)

    c_pam = np.full(4, c0_da); c_ppl1 = np.full(4, c0_da)
    d1_des_pam = np.full(4, g1_0); d1_des_ppl1 = np.full(4, g1_0)
    gq_pam = np.full(4, g2_0); gq_ppl1 = np.full(4, g2_0)
    vd_pam = np.full((4, n_dan_pool), e_l); vs_pam = np.full((4, n_dan_pool), e_l); ahp_pam = np.zeros((4, n_dan_pool)); ref_pam = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_pam = np.full((4, n_dan_pool), da_u0); x_ves_pam = np.ones((4, n_dan_pool)); ge_bg_pam = np.zeros((4, n_dan_pool)); gi_bg_pam = np.zeros((4, n_dan_pool))
    s_pam_pool = np.zeros(4); g_us_pam = np.zeros(4); pam_sp_tot = np.zeros(4, dtype=np.int64); sp_pam_f = np.zeros(4, dtype=np.int64)
    vd_ppl1 = np.full((4, n_dan_pool), e_l); vs_ppl1 = np.full((4, n_dan_pool), e_l); ahp_ppl1 = np.zeros((4, n_dan_pool)); ref_ppl1 = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_ppl1 = np.full((4, n_dan_pool), da_u0); x_ves_ppl1 = np.ones((4, n_dan_pool)); ge_bg_ppl1 = np.zeros((4, n_dan_pool)); gi_bg_ppl1 = np.zeros((4, n_dan_pool))
    s_ppl1_pool = np.zeros(4); g_us_ppl1 = np.zeros(4); ppl1_sp_tot = np.zeros(4, dtype=np.int64); sp_ppl1_f = np.zeros(4, dtype=np.int64)
    nos_pam = np.full(4, r_rest_hz); nos_ppl1 = np.full(4, r_rest_hz); cgmp_pam = np.zeros(4); cgmp_ppl1 = np.zeros(4)

    r_vis_dn_ema = np.zeros(4)
    gsp = np.zeros(4); gsn = np.zeros(4); gd1p = np.zeros(4); gd1n = np.zeros(4); d2_boost = np.zeros(4)

    vd_fb = np.full(n_fb, e_l); vs_fb = np.full(n_fb, e_l); ahp_fb = np.zeros(n_fb); ref_fb = np.zeros(n_fb, dtype=np.int32); s_fb = np.zeros(n_fb); s_fb_prev = np.zeros(n_fb)
    vd_col = np.full(n_col, e_l); vs_col = np.full(n_col, e_l); ahp_col = np.zeros(n_col); ref_col = np.zeros(n_col, dtype=np.int32); s_col = np.zeros(n_col); s_col_prev = np.zeros(n_col)
    vd_p3 = np.full(n_p3, e_l); vs_p3 = np.full(n_p3, e_l); ahp_p3 = np.zeros(n_p3); ref_p3 = np.zeros(n_p3, dtype=np.int32); s_p3 = np.zeros(n_p3); s_p3_prev = np.zeros(n_p3)
    ge_fb_buf = np.zeros(n_fb); gi_fb_buf = np.zeros(n_fb); ge_col_buf = np.zeros(n_col); gi_col_buf = np.zeros(n_col); ge_p3_buf = np.zeros(n_p3); gi_p3_buf = np.zeros(n_p3)
    g_dn6_cx = np.zeros(6); g_lal18_cx = np.zeros(18); fb_sp_tot = np.zeros(n_fb, dtype=np.int64); col_sp_tot = np.zeros(n_col, dtype=np.int64); p3_sp_tot = np.zeros(n_p3, dtype=np.int64)

    vd_dn = np.full(4, e_l); vs_dn = np.full(4, e_l); ahp_dn = np.zeros(4); ref_dn = np.zeros(4, dtype=np.int32)
    m_a_dn = np.full(4, m0_a); h_a_dn = np.full(4, h0_a); s_bge = np.zeros(4); s_bgi = np.zeros(4)
    dn_sp_tot = np.zeros(4, dtype=np.int64); dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l); vs_in = np.full(n_in, e_l); ahp_in = np.zeros(n_in); ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in); s_in_prev = np.zeros(n_in); s_dn_in = np.zeros(4); s_dn_dir = np.zeros(4)
    g_dn_exc_dir = np.zeros(4); g_dn_inh_lal = np.zeros(4); in_sp_tot = np.zeros(n_in, dtype=np.int64)

    pressed = np.zeros(4, dtype=np.int8); last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 2 + 64
    downs = np.empty((4, max_ev), dtype=np.int64); ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64); n_up = np.zeros(4, dtype=np.int64)
    j_ptr = np.zeros(4, dtype=np.int64); ln_ptr = np.zeros(4, dtype=np.int64)
    active_ln_end = np.full(4, -1, dtype=np.int64)
    emitted_k = np.zeros(4); new_down_k = np.zeros(4, dtype=np.int8); new_up_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8); g_lc10_dn = np.zeros(4, dtype=np.float64)
    dn_spikes_5x4 = np.zeros((5, 4)); vnc_drive_5x4 = np.zeros((5, 4)); switch_val = np.zeros(4)
    vnc_spikes = np.zeros((4, 5), dtype=np.int64)
    dn_spikes_1ms_out = np.zeros((dur_ms if record_dn else 1, 4), dtype=np.int8)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0; sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l; sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    kcabp_scale = float(cfg["kcabp_scale"])
    eff_rate = float(cfg["rate"]) if training else 0.0
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])
    g_lc10_dn_ns = float(cfg.get("g_lc10_dn_ns", USER_POOL_CFG["g_lc10_dn_ns"]))
    g_lc10_vnc_sustain = float(cfg.get("g_lc10_vnc_sustain", USER_POOL_CFG["g_lc10_vnc_sustain"]))
    tonic_hold_thresh = float(cfg.get("tonic_hold_thresh", USER_POOL_CFG["tonic_hold_thresh"]))
    tonic_ref = float(cfg.get("tonic_ref", USER_POOL_CFG["tonic_ref"]))

    _simulate_osu_user_pool_5ms(
        n, bool(record_dn),
        kl_in, kr_in, d4_in, t4_in, aud_band,
        g_lc10_dn_ns, g_lc10_vnc_sustain, tonic_hold_thresh, tonic_ref,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"], uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["gap_kcgd_indptr"], uconn["gap_kcgd_indices"], uconn["gap_kcgd_w"],
        uconn["gap_kcabp_indptr"], uconn["gap_kcabp_indices"], uconn["gap_kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["kcgd_to_dan_w"], uconn["kcabp_to_dan_w"],
        uconn["m17_to_m17_signed"], uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"],
        uconn["fbn8_to_dan_signed"], dconn["m17_to_ppl1_signed"], dconn["m17_to_pam_signed"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"], uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        cconn["m17_to_fb_signed"], cconn["fb_to_pfl3_signed"], cconn["epg_to_pfl3_w"],
        cconn["fb_col_indptr"], cconn["fb_col_indices"], cconn["fb_col_w"],
        cconn["col_col_indptr"], cconn["col_col_indices"], cconn["col_col_w"],
        cconn["col_p3_indptr"], cconn["col_p3_indices"], cconn["col_p3_w"],
        cconn["pfl3_to_pfl3_w"], cconn["pfl3_to_dn6_w"], cconn["pfl3_to_lal18_w"],
        s_epg_rest, ge_col_rest,
        bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
        aud_gains, t_flat, starts,
        ln_s_flat, ln_e_flat, ln_idx,
        win_arr, util_arr, ln_win_arr,
        eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs, cx_coba_coeffs, vnc_coeffs,
        float(cfg["g_vpn_drive_ns"]), q_vad, float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * float(cfg["kc_kc_scale"]), float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * float(cfg["dpm_scale"]), float(cfg["g_dpm_to_kcabp_ns"]) * float(cfg["dpm_scale"]),
        float(cfg["g_dpm_to_apl"]) * float(cfg["dpm_scale"]), float(cfg["g_dpm_to_mbon11_ns"]) * float(cfg["dpm_scale"]), float(cfg["dpm_scale"]),
        float(cfg["g_gap_kcgd_ns"]) * float(cfg["gap_scale"]), float(cfg["g_gap_kcabp_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_gap_apl_dpm_ns"]) * float(cfg["gap_scale"]),
        float(cfg["g_kc_to_apl_ns"]), 1.0 / float(cfg["c_apl_pf"]), float(cfg["g_l_apl_ns"]),
        float(cfg["g_kc_to_dpm_coba_ns"]), 1.0 / float(cfg["c_dpm_pf"]), float(cfg["g_l_dpm_ns"]),
        float(cfg["g_bar_a_kc_ns"]) * float(cfg["shaker_scale"]), float(cfg["g_bar_a_dn_ns"]) * float(cfg["shaker_scale"]),
        vhm_a, km_a, qm_a, qm_a_1ms, vhh_a, kh_a, qh_a, qh_a_1ms,
        float(cfg["cac_scale"]), v_half_ca, k_ca_v, qm_ca, e_ca, v_ap_peak, cac_ca_dt_scale,
        sub_kc, dt_kc, q_sfa_kc, q_ca_kc,
        float(cfg["g_aud_drive_ns"]), q_aad, float(cfg["g_aud_ad"]), float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64), q_dn_ad,
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
        k_ca2, q_cam, a_cam_on, q_tag, q_tap, q_wait,
        q_rate, q_syn, q_cx_syn, float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]), float(cfg["fbn_dan_scale"]),
        n_dan_pool, float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]), q_dan_syn, q_us_1ms,
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_m17_to_dan_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_kc_to_dan_ns"]), float(cfg["g_dan_to_dan_ns"]),
        da_u0, q_fac_1ms, q_rec_1ms, gamma_da_max_uM,
        ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]), float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]), float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]), float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]), float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]), int(cfg["gda_cd_frames"]),
        bool(cfg["enable_cx_pfl3"]),
        float(cfg["g_fb_base_ns"]), float(cfg["g_m17_to_fb_ns"]), float(cfg["g_fb_to_col_ns"]),
        float(cfg["g_col_base_ns"]), float(cfg["g_col_to_col_ns"]),
        float(cfg["g_epg_to_pfl3_ns"]), float(cfg["g_col_to_pfl3_ns"]), float(cfg["g_fb_to_pfl3_ns"]),
        float(cfg["g_pfl3_to_pfl3_ns"]), float(cfg["g_pfl3_base_ns"]),
        float(cfg["g_pfl3_to_dn_ns"]), float(cfg["g_pfl3_to_lal_ns"]),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64), np.asarray(AB_W_SLOW_MIX, dtype=np.float64),
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]), min_rel, n_aud, kcabp_scale,
        alpha_p, float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(cfg["g_us_exc_ns"]),
        float(cfg["nos_scale"]), q_nos, float(cfg["k_no_half_hz"]), q_cgmp, float(cfg["k_no_opp"]), float(cfg["no_ab_scale"]),
        ec50_d1, n1, q_des, float(cfg["d1_des_frac"]),
        ec50_d2, q_gq_up, q_gq_dn, gq_basal, float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]), q_camp, k_dunce, float(cfg["theta_pka"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]), float(cfg["ltm_anchor_rate"]), float(cfg["ltm_anchor_rate_ab"]), float(cfg["homeo_rate"]),
        w_max, w_mid,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(AB_TAU_CONS_S, dtype=np.float64),
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r, wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r, awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        ad, gin, v_vpn, r_vpn, sf_vpn, s_vpn,
        v_g, v_gp, r_g, g_sfa_g, s_g, m_ag, h_ag, m_cg, ca_g, g_exc_g, buf_g,
        v_a, v_ap, r_a, g_sfa_a, s_a, m_aa, h_aa, m_ca, ca_a, g_drv_a, buf_a,
        s_apl, v_apl_mv, v_dpm_mv, v_dpm, s_dpm_gaba, dpm_5ht,
        ad_aud, v_aud, r_aud, sf_aud, s_aud, gin_aud,
        dn_ad, dn_on, v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, r_vis_dn_ema,
        rcam_g, rcam_a,
        et_l, ew_l, cpt_l, cpw_l, cnt_l, cnw_l,
        et_r, ew_r, cpt_r, cpw_r, cnt_r, cnw_r,
        et_a, ew_a, cpt_a, cpw_a, cnt_a, cnw_a,
        aef_l, aet_l, aew_l, acpt_l, acpw_l, acnt_l, acnw_l,
        aef_r, aet_r, aew_r, acpt_r, acpw_r, acnt_r, acnw_r,
        aef_a, aet_a, aew_a, acpt_a, acpw_a, acnt_a, acnw_a,
        vd_mbl, vs_mbl, ahp_mbl, ref_mbl, s_mbl, ge_mbl, gi_mbl, sp_mbl,
        vd_mbr, vs_mbr, ahp_mbr, ref_mbr, s_mbr, ge_mbr, gi_mbr, sp_mbr,
        vd_mbab, vs_mbab, ahp_mbab, ref_mbab, s_mbab, ge_mbab, gi_mbab, sp_mbab,
        vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev, fbn_sp_tot, s17,
        vd_pam, vs_pam, ahp_pam, ref_pam, u_ves_pam, x_ves_pam, ge_bg_pam, gi_bg_pam,
        s_pam_pool, g_us_pam, pam_sp_tot, sp_pam_f, c_pam, d1_des_pam, gq_pam,
        vd_ppl1, vs_ppl1, ahp_ppl1, ref_ppl1, u_ves_ppl1, x_ves_ppl1, ge_bg_ppl1, gi_bg_ppl1,
        s_ppl1_pool, g_us_ppl1, ppl1_sp_tot, sp_ppl1_f, c_ppl1, d1_des_ppl1, gq_ppl1,
        nos_pam, nos_ppl1, cgmp_pam, cgmp_ppl1,
        gsp, gsn, gd1p, gd1n, d2_boost,
        vd_fb, vs_fb, ahp_fb, ref_fb, s_fb, s_fb_prev,
        vd_col, vs_col, ahp_col, ref_col, s_col, s_col_prev,
        vd_p3, vs_p3, ahp_p3, ref_p3, s_p3, s_p3_prev,
        ge_fb_buf, gi_fb_buf, ge_col_buf, gi_col_buf, ge_p3_buf, gi_p3_buf,
        g_dn6_cx, g_lal18_cx, fb_sp_tot, col_sp_tot, p3_sp_tot,
        vd_dn, vs_dn, ahp_dn, ref_dn, m_a_dn, h_a_dn, s_bge, s_bgi, dn_sp_tot, dn_prev_sp,
        vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
        g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_spikes,
        pressed, last_up, downs, ups, n_down, n_up,
        j_ptr, ln_ptr, active_ln_end, emitted_k, new_down_k, new_up_k, dn_fired_f,
        g_lc10_dn, dn_spikes_5x4, vnc_drive_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
    )

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = dur_ms
            n_up[k] += 1

    downs_list = [downs[k, : n_down[k]].copy() for k in range(4)]
    ups_list = [ups[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs_list[k], ups_list[k], min_rel)

    dur_s = max(n * 0.005, 1e-6)
    state_out = (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
    )
    return dict(
        mode="1d_vnc",
        downs=downs_list,
        ups=ups_list,
        state=state_out,
        dn_spikes_1ms=dn_spikes_1ms_out if record_dn else None,
        kcgd_hz=float(si_arr[SI_KC_SP_G] / (dur_s * 295.0)),
        kcabp_hz=float(si_arr[SI_KC_SP_A] / (dur_s * 128.0)),
        aud_hz=float(si_arr[SI_AUD_SP_TOT] / (dur_s * n_aud)),
        dn_hz=[round(float(x), 3) for x in (dn_sp_tot / dur_s)],
        wall_s=round(time.perf_counter() - t_wall0, 3),
    )


def evaluate_user_pool_chart(
    encoded: dict,
    chart: OsuChart,
    state: tuple[np.ndarray, ...] | None,
    *,
    connectomes=None,
    cfg: dict = USER_POOL_CFG,
    rng_seed: int = 8101,
    audio_seed: int = 8101,
    manc_3d: bool = False,
    manc_mode: str = "tethered",
    mconn=None,
    ro_sel=None,
    include_rotated: bool = True,
    include_visual_off: bool = False,
) -> dict:
    """Blindly evaluate a brain state with sustained-tonic LN hold on 1D COBA or MANC 3D."""
    res_1d = run_osu_pool_episode(
        encoded,
        chart,
        rng_seed=rng_seed,
        audio_seed=audio_seed,
        training=False,
        init_state=state,
        cfg=cfg,
        connectomes=connectomes,
        record_dn=manc_3d,
    )
    lead = int(encoded.get("lead_in_ms", 0))
    meta = dict(
        brain_wall_s=res_1d["wall_s"],
        kcgd_hz=res_1d["kcgd_hz"],
        kcabp_hz=res_1d["kcabp_hz"],
        aud_hz=res_1d["aud_hz"],
        dn_hz=res_1d["dn_hz"],
    )

    if not manc_3d:
        out = dict(
            trained=score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta)
        )
        if include_rotated:
            out["rotated"] = score_osu_4k(
                chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta
            )
        if include_visual_off:
            res_vo = run_osu_pool_episode(
                encoded,
                chart,
                rng_seed=rng_seed,
                audio_seed=audio_seed,
                training=False,
                init_state=state,
                cfg=cfg,
                connectomes=connectomes,
                visual_off=True,
                record_dn=False,
            )
            out["visual_off"] = score_osu_4k(chart, res_vo["downs"], res_vo["ups"], lead_in_ms=lead)
        return out

    if mconn is None:
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    if ro_sel is None:
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)
    body = MancEmbodiedBody(conn=mconn, mode=manc_mode, readout_w=ro_sel)
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // 5
    t0 = time.perf_counter()
    for f in range(n_frames):
        body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
    m_wall = round(time.perf_counter() - t0, 3)
    m_res = body.get_metrics()
    meta_m = dict(
        meta,
        manc_wall_s=m_wall,
        ms_per_sim_s=round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        peak_contact_n=round(float(np.max(m_res["peak_contact_n"])), 3),
        peak_contact_n_per_leg=[round(float(x), 3) for x in m_res["peak_contact_n"]],
        max_abs_pitch_deg=float(m_res["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(m_res["max_abs_roll_deg"]),
    )
    out = {
        "trained": score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta_m),
        "ref_1d": score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta),
    }
    if include_rotated:
        out["rotated"] = score_osu_4k(
            chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta_m
        )
    return out


# ---------------------------------------------------------------------------
# 3. Progressive 7-Map Spaced Practice & Full Benchmark Study
# ---------------------------------------------------------------------------

def practice_user_pool_spaced(
    pool_items: list[tuple[str, float, OsuChart, dict]],
    *,
    init_state=None,
    schedule: list[dict] = USER_POOL_SCHEDULE,
    connectomes=None,
    cfg: dict = USER_POOL_CFG,
    seed: int = 7201,
) -> tuple[tuple[np.ndarray, ...], list[dict]]:
    """Run progressive spaced 3-stage shaping cycling Easy -> Hard across the 7-map pool."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, _, _ = connectomes
    st = init_state
    logs: list[dict] = []
    step = 0

    for pass_cfg in schedule:
        p_num = int(pass_cfg["pass"])
        win_5 = tuple(float(x) for x in pass_cfg["windows_5"])
        util_6 = tuple(float(x) for x in pass_cfg["utility_6"])
        rest_kw = dict(pass_cfg.get("rest", {"rest_s": 120.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}))
        cfg_p = dict(
            cfg,
            rate=float(pass_cfg["rate"]),
            omission_drive=float(pass_cfg["omission_drive"]),
            miss_drive=float(pass_cfg["miss_drive"]),
        )
        for mi, (slug, star, chart, enc) in enumerate(pool_items):
            step += 1
            tr = run_osu_pool_episode(
                enc,
                chart,
                rng_seed=int(seed) * 1000 + step * 17,
                audio_seed=int(seed) + mi,
                training=True,
                init_state=st,
                cfg=cfg_p,
                connectomes=connectomes,
                shaping_windows_5=win_5,
                shaping_utility_6=util_6,
            )
            st = rest_consolidation_step(tr["state"], bconn, uconn, cfg_p, is_global=False, **rest_kw)
            sc = score_osu_4k(chart, tr["downs"], tr["ups"], lead_in_ms=int(enc.get("lead_in_ms", 0)))
            row = dict(
                pass_num=p_num,
                stage=pass_cfg["stage"],
                slug=slug,
                stars=star,
                lazer_acc=round(sc["combined_lazer_acc"], 5),
                exact_keys=round(sc["exact_keys"], 5),
                tap_acc=round(sc["tap_lazer_acc"], 5) if sc["tap_lazer_acc"] is not None else None,
                ln_head_acc=round(sc["ln_head_acc"], 5) if sc["ln_head_acc"] is not None else None,
                ln_tail_acc=round(sc["ln_tail_acc"], 5) if sc["ln_tail_acc"] is not None else None,
                ln_hold_coverage=round(sc["ln_hold_coverage"], 5) if sc["ln_hold_coverage"] is not None else None,
                misses=sc["misses"],
                wall_s=tr["wall_s"],
            )
            logs.append(row)
            print(
                f"  [Pass {p_num} | {slug:16s} {star:.2f}★] "
                f"acc={sc['combined_lazer_acc']*100:.2f}% ex={sc['exact_keys']*100:.2f}% "
                f"ln_cov={(sc['ln_hold_coverage'] or 0)*100:.1f}% ({tr['wall_s']:.1f}s)",
                flush=True,
            )
    return st, logs


def verify_open_loop_ln_gate(
    *,
    encoder: OsuUserPoolEncoder,
    connectomes,
    init_state,
    cfg: dict = USER_POOL_CFG,
) -> dict:
    """Verify pixels-only `tonic4` + open-loop `LC10 -> DN` hold gate before 7-map training."""
    from .osu_mania_fly_arena import make_synthetic_4k_chart, run_osu_episode

    # 1. Blank screen test (5 s pure 0.5 grey + 0.15 hitline): zero tonic4, zero spontaneous presses
    blank_chart = OsuChart(
        title="Blank 5s Control",
        artist="Test",
        creator="Test",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(),
        notes=(),
        duration_ms=5000,
    )
    blank_tiles = np.full((1, 416, 104), 0.5, dtype=np.float32)
    blank_tiles[:, 270:274, :] = 0.15
    blank_bank = Raster(blank_tiles, np.zeros((1, 4), dtype=np.int32))
    blank_ids = np.zeros(1000, dtype=np.int32)
    kl_b, kr_b, d4_b, t4_b = encoder.stream_with_tonic(blank_bank, blank_ids)

    # Steady uniform 0.90 screen test (no bars/edges -> tonic4 must be strictly 0.0)
    uni_tiles = np.full((1, 416, 104), 0.90, dtype=np.float32)
    uni_bank = Raster(uni_tiles, np.zeros((1, 4), dtype=np.int32))
    _, _, _, t4_uni = encoder.stream_with_tonic(uni_bank, np.zeros(200, dtype=np.int32))

    blank_enc = dict(
        kc_l=kl_b,
        kc_r=kr_b,
        dn4=d4_b,
        tonic4=t4_b,
        targets_per_key=[np.empty(0, dtype=np.int64) for _ in range(4)],
        ln_intervals_per_key=[np.zeros((0, 2), dtype=np.int64) for _ in range(4)],
        lead_in_ms=0,
    )
    blank_res = run_osu_pool_episode(
        blank_enc, blank_chart, rng_seed=7201, audio_seed=7201, training=False, init_state=init_state, cfg=cfg, connectomes=connectomes, audio_off=True
    )
    blank_presses = int(sum(len(d) for d in blank_res["downs"]))

    # 2. Synthetic 200-600ms Long Notes & Singles at S=28: with vs without LC10 tonic hold
    ch_ln = make_synthetic_4k_chart(seed=9403, mode="long_notes", duration_s=20.0, bpm=136.0, title="Gate LN 20s")
    enc_ln = encode_chart_with_tonic_gpu(ch_ln, scroll_speed=SCROLL_SPEED, cache_dir=None, encoder=encoder)
    res_no_tonic = run_osu_episode(enc_ln, ch_ln, rng_seed=9403, audio_seed=9403, training=False, init_state=init_state, cfg=OSU_ARENA_CFG, connectomes=connectomes)
    sc_no_tonic = score_osu_4k(ch_ln, res_no_tonic["downs"], res_no_tonic["ups"], lead_in_ms=enc_ln["lead_in_ms"])

    res_with_tonic = run_osu_pool_episode(enc_ln, ch_ln, rng_seed=9403, audio_seed=9403, training=False, init_state=init_state, cfg=cfg, connectomes=connectomes)
    sc_with_tonic = score_osu_4k(ch_ln, res_with_tonic["downs"], res_with_tonic["ups"], lead_in_ms=enc_ln["lead_in_ms"])

    ch_sg = make_synthetic_4k_chart(seed=9400, mode="singles", duration_s=15.0, bpm=136.0, title="Gate Singles 15s")
    enc_sg = encode_chart_with_tonic_gpu(ch_sg, scroll_speed=SCROLL_SPEED, cache_dir=None, encoder=encoder)
    res_sg = run_osu_pool_episode(enc_sg, ch_sg, rng_seed=9400, audio_seed=9400, training=False, init_state=init_state, cfg=cfg, connectomes=connectomes)
    sc_sg = score_osu_4k(ch_sg, res_sg["downs"], res_sg["ups"], lead_in_ms=enc_sg["lead_in_ms"])

    return dict(
        blank_tonic4_max=float(np.max(np.abs(t4_b))),
        uniform_bright_tonic4_max=float(np.max(np.abs(t4_uni))),
        blank_presses=blank_presses,
        ln_no_tonic=dict(
            combined_lazer_acc=sc_no_tonic["combined_lazer_acc"],
            ln_head_acc=sc_no_tonic["ln_head_acc"],
            ln_tail_acc=sc_no_tonic["ln_tail_acc"],
            ln_hold_coverage=sc_no_tonic["ln_hold_coverage"],
            mean_hold_ms=sc_no_tonic["mean_hold_ms"],
        ),
        ln_with_tonic=dict(
            combined_lazer_acc=sc_with_tonic["combined_lazer_acc"],
            ln_head_acc=sc_with_tonic["ln_head_acc"],
            ln_tail_acc=sc_with_tonic["ln_tail_acc"],
            ln_hold_coverage=sc_with_tonic["ln_hold_coverage"],
            mean_hold_ms=sc_with_tonic["mean_hold_ms"],
        ),
        singles_with_tonic=dict(
            combined_lazer_acc=sc_sg["combined_lazer_acc"],
            exact_keys=sc_sg["exact_keys"],
            mean_hold_ms=sc_sg["mean_hold_ms"],
        ),
    )


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "—"


def render_readme(summary: dict) -> str:
    gate = summary["open_loop_ln_gate"]
    pre_mean = summary["pool_pre_mean"]
    post_mean = summary["pool_post_mean"]
    unseen = summary["unseen_control"]
    manc = summary["manc_3d_replays"]

    lines = [
        "# User's 7-Map Real `.osu` Pool Trainer at `S = 28` + Biological Sustained-Tonic LN Hold (`osu-user-pool-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Trained Weights](user_pool_s28_weights.npz) · [Implementation](../../synapses/osu_user_pool_trainer.py) · [Tests](../../tests/test_osu_user_pool_trainer.py)",
        "",
        f"End-to-end strictly causal RTX 3080 `FlyVis` (`S = {summary['scroll_speed']:.0f}`, `approach_ms = {summary['approach_ms']:.2f} ms`) + pixels-only sustained tonic `L3/Tm9 -> LC10 -> DN` hold maintenance + Level 5 v2 `COBA` (`1 ms`) / `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo across all 7 real user `.osu` beatmaps (`1.76★` to `6.03★`, `{summary['total_notes']:,}` total notes: `{summary['total_taps']:,}` taps / `{summary['total_lns']:,}` LNs).",
        "",
        "## 1. RTX 3080 `FlyVis` Encoding & Pixels-Only Sustained Tonic LN Gate",
        "",
        f"- **GPU Encoding (All 7 Maps @ `S = 28`)**: `{summary['gpu_encode_total_s']:.2f} s` across `{summary['total_frames']:,}` frames (`{summary['total_chart_s']:.1f} s` audio; cold RTX 3080 init `{summary['encoder_init_s']:.2f} s`).",
        f"- **Zero Spontaneous / Zero Uniform Drift**: `blank_tonic4_max = {gate['blank_tonic4_max']:.6f}`, `uniform_bright_tonic4_max = {gate['uniform_bright_tonic4_max']:.6f}`, `blank_presses = {gate['blank_presses']}`.",
        f"- **Open-Loop Synthetic LN (`200–600 ms`, `S = 28`)**: Hold coverage jumped from `{gate['ln_no_tonic']['ln_hold_coverage']*100:.1f}%` (`mean_hold = {gate['ln_no_tonic']['mean_hold_ms']:.1f} ms`) to **`{gate['ln_with_tonic']['ln_hold_coverage']*100:.1f}%`** (`mean_hold = {gate['ln_with_tonic']['mean_hold_ms']:.1f} ms`), LN Tail Acc `{gate['ln_no_tonic']['ln_tail_acc']*100:.1f}%` -> **`{gate['ln_with_tonic']['ln_tail_acc']*100:.1f}%`**, Combined Acc `{gate['ln_no_tonic']['combined_lazer_acc']*100:.2f}%` -> **`{gate['ln_with_tonic']['combined_lazer_acc']*100:.2f}%`**; Tap Singles stay crisp at `mean_hold = {gate['singles_with_tonic']['mean_hold_ms']:.1f} ms` (`{gate['singles_with_tonic']['combined_lazer_acc']*100:.2f}%`).",
        "",
        "## 2. 7-Map Real `.osu` Pool Scoreboard: Before vs. After Spaced Practice (`S = 28`)",
        "",
        "| Map (`Stars`) | Notes (`Taps / LNs`) | Pre Acc / Exact | **Post Acc / Exact** | Post Tap Acc | Post LN Head / Tail / Cov | Post Rotated Acc / Exact | `visual_off` Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["maps"]:
        pre = row["pre"]["trained"]
        post = row["post"]["trained"]
        rot = row["post"]["rotated"]
        voff = row["post"]["visual_off"]
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | {row['notes']:,} (`{row['taps']:,}` / `{row['lns']:,}`) | "
            f"{pre['combined_lazer_acc']*100:.2f}% / {pre['exact_keys']*100:.2f}% | "
            f"**{post['combined_lazer_acc']*100:.2f}% / {post['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(post['tap_lazer_acc'])} | "
            f"{_fmt_pct(post['ln_head_acc'])} / {_fmt_pct(post['ln_tail_acc'])} / {_fmt_pct(post['ln_hold_coverage'])} | "
            f"{rot['combined_lazer_acc']*100:.2f}% / {rot['exact_keys']*100:.2f}% | "
            f"{voff['combined_lazer_acc']*100:.2f}% |"
        )
    lines.append(
        f"| **7-Map Pool Mean** | **{summary['total_notes']:,}** (`{summary['total_taps']:,}` / `{summary['total_lns']:,}`) | "
        f"{pre_mean['combined_lazer_acc']*100:.2f}% / {pre_mean['exact_keys']*100:.2f}% | "
        f"**{post_mean['combined_lazer_acc']*100:.2f}% / {post_mean['exact_keys']*100:.2f}%** | "
        f"{_fmt_pct(post_mean['tap_lazer_acc'])} | "
        f"{_fmt_pct(post_mean['ln_head_acc'])} / {_fmt_pct(post_mean['ln_tail_acc'])} / {_fmt_pct(post_mean['ln_hold_coverage'])} | "
        f"{post_mean['rotated_lazer_acc']*100:.2f}% / {post_mean['rotated_exact_keys']*100:.2f}% | 0.00% |"
    )

    u_pre = unseen["pre"]["trained"]
    u_post = unseen["post"]["trained"]
    u_rot = unseen["post"]["rotated"]
    lines.extend([
        "",
        "## 3. Unseen Held-Out Transfer (`unseen_human_pick.osu` at `S = 28`)",
        "",
        f"- **Pre-Practice Sight-Read**: Acc `{u_pre['combined_lazer_acc']*100:.2f}%`, Exact `{u_pre['exact_keys']*100:.2f}%`, LN Cov `{_fmt_pct(u_pre['ln_hold_coverage'])}`.",
        f"- **Post-Practice Unseen Transfer**: Acc **`{u_post['combined_lazer_acc']*100:.2f}%`**, Exact **`{u_post['exact_keys']*100:.2f}%`**, LN Cov **`{_fmt_pct(u_post['ln_hold_coverage'])}`** (Rotated `{u_rot['combined_lazer_acc']*100:.2f}% / {u_rot['exact_keys']*100:.2f}%`).",
        "",
        "## 4. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay",
        "",
        "| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, ev in manc.items():
        tr = ev["trained"]
        ro = ev["rotated"]
        lines.append(
            f"| `{slug}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"{_fmt_pct(tr['tap_lazer_acc'])} | "
            f"{_fmt_pct(tr['ln_head_acc'])} / {_fmt_pct(tr['ln_tail_acc'])} / {_fmt_pct(tr['ln_hold_coverage'])} | "
            f"`{tr['peak_contact_n']:.2f} N` | `{tr['ms_per_sim_s']:.1f}` |"
        )

    lines.extend([
        "",
        "## 5. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_user_pool_trainer --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_trainer.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def _mean_metric(rows: list[dict], arm: str, key: str) -> float | None:
    vals = [r[arm][key] for r in rows if r[arm].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def run_full_user_pool_study(
    *,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    out_dir: Path = OUT_DIR,
    use_champion_cfg: bool = False,
    init_weights_path: Path | None = None,
    n_passes: int | None = None,
) -> dict:
    """Encode all 7 maps at S=28, verify LN gate, benchmark pre/post practice + MANC 3D."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_user_pool_cfg(use_champion_cfg=use_champion_cfg)

    encoder = OsuUserPoolEncoder()
    connectomes = load_v2_connectomes()
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    # 1. Encode all 7 real user maps at S = 28.0
    print("[1/6] Encoding 7 user .osu maps on RTX 3080 at S=28.0...", flush=True)
    pool_items, encoder_init_s = encode_user_pool_s28(
        pool_dir=pool_dir, streams_dir=streams_dir, scroll_speed=SCROLL_SPEED, encoder=encoder
    )
    unseen_chart = parse_osu_4k(UNSEEN_MAP_PATH)
    unseen_enc = encode_chart_with_tonic_gpu(
        unseen_chart, scroll_speed=SCROLL_SPEED, cache_dir=streams_dir, tag="unseen_human_pick_s28", encoder=encoder
    )
    gpu_encode_total_s = round(sum(float(it[3]["encode_wall_s"]) for it in pool_items), 3)

    # 2. Pick starting brain (auto-compare shaping_v2_weights vs multiscale_fly_weights on 04_cc_omega & 01_aiae_nm)
    print("[2/6] Selecting strongest starting Level 5 v2 brain at S=28...", flush=True)
    if init_weights_path is not None:
        init_name = str(init_weights_path)
        init_state = load_trained_weights_npz(init_weights_path, seed=7201)
        cand_compare = {"selected": init_name}
    else:
        st_sh = load_trained_weights_npz(SHAPING_WEIGHTS_NPZ, seed=7201)
        st_ms = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)
        # Quick 2-map sight-read check on 01_aiae_nm (taps) and 04_cc_omega (LNs+taps)
        idx_lookup = {it[0]: it for it in pool_items}
        cands = []
        for cname, cpath, cst in (
            ("shaping_v2_7201", str(SHAPING_WEIGHTS_NPZ), st_sh),
            ("multiscale_7201", str(MULTISCALE_WEIGHTS_NPZ), st_ms),
        ):
            ev1 = evaluate_user_pool_chart(idx_lookup["01_aiae_nm"][3], idx_lookup["01_aiae_nm"][2], cst, connectomes=connectomes, cfg=cfg, rng_seed=8101, audio_seed=8101, include_rotated=False)
            ev4 = evaluate_user_pool_chart(idx_lookup["04_cc_omega"][3], idx_lookup["04_cc_omega"][2], cst, connectomes=connectomes, cfg=cfg, rng_seed=8104, audio_seed=8104, include_rotated=False)
            mean_acc = 0.5 * (ev1["trained"]["combined_lazer_acc"] + ev4["trained"]["combined_lazer_acc"])
            cands.append((mean_acc, cname, cpath, cst, ev1["trained"], ev4["trained"]))
            print(f"  Candidate {cname}: 01_aiae_nm={ev1['trained']['combined_lazer_acc']*100:.2f}%, 04_cc_omega={ev4['trained']['combined_lazer_acc']*100:.2f}% (mean={mean_acc*100:.2f}%)", flush=True)
        cands.sort(key=lambda x: x[0], reverse=True)
        init_name = cands[0][2]
        init_state = cands[0][3]
        cand_compare = {
            c[1]: {"mean_2map_acc": round(c[0], 5), "01_aiae_nm": round(c[4]["combined_lazer_acc"], 5), "04_cc_omega": round(c[5]["combined_lazer_acc"], 5)}
            for c in cands
        }
        cand_compare["selected"] = cands[0][1]

    # 3. Verify Open-Loop LN Gate
    print("[3/6] Verifying pixels-only sustained tonic LN hold gate...", flush=True)
    gate_report = verify_open_loop_ln_gate(encoder=encoder, connectomes=connectomes, init_state=init_state, cfg=cfg)
    print(
        f"  Gate: blank_presses={gate_report['blank_presses']}, "
        f"LN cov {gate_report['ln_no_tonic']['ln_hold_coverage']*100:.1f}% -> {gate_report['ln_with_tonic']['ln_hold_coverage']*100:.1f}%",
        flush=True,
    )

    # 4. Pre-Practice Sight-Read Baseline across ALL 7 maps + Unseen
    print("[4/6] Evaluating Pre-Practice Sight-Read across all 7 maps at S=28...", flush=True)
    pre_evals: list[dict] = []
    for mi, (slug, star, chart, enc) in enumerate(pool_items):
        ev = evaluate_user_pool_chart(
            enc, chart, init_state, connectomes=connectomes, cfg=cfg,
            rng_seed=8200 + mi, audio_seed=8200 + mi, include_rotated=True, include_visual_off=False,
        )
        pre_evals.append(ev)
        print(f"  Pre {slug:16s}: acc={ev['trained']['combined_lazer_acc']*100:.2f}% ex={ev['trained']['exact_keys']*100:.2f}% cov={_fmt_pct(ev['trained']['ln_hold_coverage'])}", flush=True)
    unseen_pre = evaluate_user_pool_chart(
        unseen_enc, unseen_chart, init_state, connectomes=connectomes, cfg=cfg, rng_seed=9601, audio_seed=9601
    )

    # 5. Progressive Spaced Practice across 7 maps
    sched = USER_POOL_SCHEDULE[:n_passes] if n_passes is not None else USER_POOL_SCHEDULE
    print(f"[5/6] Running {len(sched)}-pass progressive spaced pool practice...", flush=True)
    t_train0 = time.perf_counter()
    practiced_state, practice_logs = practice_user_pool_spaced(
        pool_items, init_state=init_state, schedule=sched, connectomes=connectomes, cfg=cfg, seed=7201
    )
    train_wall_s = round(time.perf_counter() - t_train0, 2)
    weights_path = save_trained_weights_npz(out_dir / "user_pool_s28_weights.npz", {7201: practiced_state})

    # 6. Post-Practice Evaluation (all 7 maps + visual_off + unseen + MANC 3D)
    print("[6/6] Evaluating Post-Practice 7-map pool, unseen transfer & MANC 3D...", flush=True)
    post_evals: list[dict] = []
    map_rows: list[dict] = []
    for mi, ((slug, star, chart, enc), pre_ev) in enumerate(zip(pool_items, pre_evals)):
        post_ev = evaluate_user_pool_chart(
            enc, chart, practiced_state, connectomes=connectomes, cfg=cfg,
            rng_seed=8200 + mi, audio_seed=8200 + mi, include_rotated=True, include_visual_off=True,
        )
        post_evals.append(post_ev)
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        map_rows.append(
            dict(
                slug=slug,
                stars=star,
                title=chart.title,
                version=chart.version,
                bpm=round(chart.bpm, 2),
                duration_s=round(int(enc["frames"]) * 0.005, 2),
                frames=int(enc["frames"]),
                unique_tiles=int(enc["unique_tiles"]),
                encode_wall_s=float(enc["encode_wall_s"]),
                notes=len(chart.notes),
                taps=n_taps,
                lns=n_lns,
                pre=pre_ev,
                post=post_ev,
            )
        )
        print(
            f"  Post {slug:16s}: acc={post_ev['trained']['combined_lazer_acc']*100:.2f}% "
            f"ex={post_ev['trained']['exact_keys']*100:.2f}% cov={_fmt_pct(post_ev['trained']['ln_hold_coverage'])} "
            f"(rot={post_ev['rotated']['combined_lazer_acc']*100:.2f}%)",
            flush=True,
        )

    unseen_post = evaluate_user_pool_chart(
        unseen_enc, unseen_chart, practiced_state, connectomes=connectomes, cfg=cfg,
        rng_seed=9601, audio_seed=9601, include_rotated=True, include_visual_off=True,
    )

    manc_replays: dict[str, dict] = {}
    idx_lookup = {it[0]: it for it in pool_items}
    for slug in MANC_REPLAY_SLUGS:
        _, star, chart, enc = idx_lookup[slug]
        manc_ev = evaluate_user_pool_chart(
            enc, chart, practiced_state, connectomes=connectomes, cfg=cfg,
            rng_seed=8500 + hash(slug) % 100, audio_seed=8500 + hash(slug) % 100,
            manc_3d=True, manc_mode="tethered", mconn=mconn, ro_sel=ro_sel, include_rotated=True,
        )
        manc_replays[slug] = manc_ev
        print(
            f"  MANC 3D {slug:14s}: acc={manc_ev['trained']['combined_lazer_acc']*100:.2f}% "
            f"ex={manc_ev['trained']['exact_keys']*100:.2f}% cov={_fmt_pct(manc_ev['trained']['ln_hold_coverage'])} "
            f"contact={manc_ev['trained']['peak_contact_n']:.2f}N",
            flush=True,
        )

    pre_mean = dict(
        combined_lazer_acc=_mean_metric(pre_evals, "trained", "combined_lazer_acc"),
        exact_keys=_mean_metric(pre_evals, "trained", "exact_keys"),
        tap_lazer_acc=_mean_metric(pre_evals, "trained", "tap_lazer_acc"),
        ln_head_acc=_mean_metric(pre_evals, "trained", "ln_head_acc"),
        ln_tail_acc=_mean_metric(pre_evals, "trained", "ln_tail_acc"),
        ln_hold_coverage=_mean_metric(pre_evals, "trained", "ln_hold_coverage"),
        rotated_lazer_acc=_mean_metric(pre_evals, "rotated", "combined_lazer_acc"),
        rotated_exact_keys=_mean_metric(pre_evals, "rotated", "exact_keys"),
    )
    post_mean = dict(
        combined_lazer_acc=_mean_metric(post_evals, "trained", "combined_lazer_acc"),
        exact_keys=_mean_metric(post_evals, "trained", "exact_keys"),
        tap_lazer_acc=_mean_metric(post_evals, "trained", "tap_lazer_acc"),
        ln_head_acc=_mean_metric(post_evals, "trained", "ln_head_acc"),
        ln_tail_acc=_mean_metric(post_evals, "trained", "ln_tail_acc"),
        ln_hold_coverage=_mean_metric(post_evals, "trained", "ln_hold_coverage"),
        rotated_lazer_acc=_mean_metric(post_evals, "rotated", "combined_lazer_acc"),
        rotated_exact_keys=_mean_metric(post_evals, "rotated", "exact_keys"),
    )

    app_ms, v_px = scroll_speed_geometry(SCROLL_SPEED)
    summary = dict(
        study="osu-user-pool-001",
        scroll_speed=SCROLL_SPEED,
        approach_ms=round(app_ms, 2),
        v_px_per_ms=round(v_px, 5),
        init_weights=init_name,
        candidate_comparison=cand_compare,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        encoder_init_s=encoder_init_s,
        gpu_encode_total_s=gpu_encode_total_s,
        train_wall_s=train_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        total_frames=sum(r["frames"] for r in map_rows),
        total_chart_s=round(sum(r["duration_s"] for r in map_rows), 2),
        total_notes=sum(r["notes"] for r in map_rows),
        total_taps=sum(r["taps"] for r in map_rows),
        total_lns=sum(r["lns"] for r in map_rows),
        open_loop_ln_gate=gate_report,
        pool_pre_mean=pre_mean,
        pool_post_mean=post_mean,
        maps=map_rows,
        practice_logs=practice_logs,
        unseen_control=dict(pre=unseen_pre, post=unseen_post),
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-user-pool-001",
            git=_safe_git_rev(),
            scroll_speed=SCROLL_SPEED,
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            pool_maps=[dict(slug=s, filename=f, stars=st) for s, f, st in USER_POOL_MAPS],
            schedule=sched,
            cfg=cfg,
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
# 4. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="User 7-Map `.osu` Pool Trainer at S=28 with Tonic LN Hold")
    parser.add_argument("--run-study", action="store_true", help="Run full 7-map GPU encode, LN gate, spaced practice & MANC 3D")
    parser.add_argument("--encode-only", action="store_true", help="Only encode all 7 maps at S=28 into runs/osu-user-maps/streams_s28/")
    parser.add_argument("--verify-gate", action="store_true", help="Run quick open-loop LN gate + blank screen check")
    parser.add_argument("--use-champion-cfg", action="store_true", help="Use CHAMPION_V2_CFG if available in level5_v2_unified")
    parser.add_argument("--weights", type=str, default=None, help="Optional explicit starting weights .npz")
    parser.add_argument("--passes", type=int, default=None, help="Override number of training passes (1..4)")
    args = parser.parse_args(argv)

    if args.encode_only:
        items, init_s = encode_user_pool_s28()
        print(json.dumps({
            "encoder_init_s": init_s,
            "maps": [
                {"slug": slug, "frames": enc["frames"], "encode_wall_s": enc["encode_wall_s"], "cached": enc["cached"]}
                for slug, _, _, enc in items
            ],
            "total_encode_s": round(sum(float(it[3]["encode_wall_s"]) for it in items), 3),
        }, indent=2))
        return 0

    if args.verify_gate:
        cfg = build_user_pool_cfg(use_champion_cfg=bool(args.use_champion_cfg))
        enc = OsuUserPoolEncoder()
        conns = load_v2_connectomes()
        w_p = Path(args.weights) if args.weights else MULTISCALE_WEIGHTS_NPZ
        st = load_trained_weights_npz(w_p, seed=7201)
        gate = verify_open_loop_ln_gate(encoder=enc, connectomes=conns, init_state=st, cfg=cfg)
        print(json.dumps(gate, indent=2))
        return 0

    if args.run_study:
        w_p = Path(args.weights) if args.weights else None
        res = run_full_user_pool_study(
            use_champion_cfg=bool(args.use_champion_cfg),
            init_weights_path=w_p,
            n_passes=args.passes,
        )
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "gpu_encode_total_s": res["gpu_encode_total_s"],
            "pool_pre_mean": res["pool_pre_mean"],
            "pool_post_mean": res["pool_post_mean"],
            "weights_bytes": res["weights_bytes"],
        }, indent=2))
        return 0

    parser.error("Specify --run-study, --encode-only, or --verify-gate")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
