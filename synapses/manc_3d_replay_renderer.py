"""3D MuJoCo NeuroMechFly v2 + 4K osu!mania Falling-Notes Split-Screen Replay Renderer.

Renders high-polish `1280x720` @ `60 fps` H.264/AAC MP4 showcase replays of our Phase 8
Connectome Pinnacle brain (`FAFB v783` 2 kHz convergent background + `slowpoke` BK AHP +
Optic Lobe v7: `T4/T5 -> VS` speed compensation + `L1/Mi1` ON + `LC10` LN hold + `L2 OFF`
extensor-snap) — with full backwards compatibility for Phase 7, Phase 6B (`L1/Mi1+L3`),
and earlier phases — coupled live to the literal `MANC v1.2.3` (`1,394`-neuron COBA VNC)
+ 3D MuJoCo NeuroMechFly v2 biomechanical rig (`MancEmbodiedBody`), running **strictly on CPU**
(never initializing `torch.cuda` so RTX 3080 GPU training can run concurrently in parallel).

Layout (`1280 x 720` @ `60 fps`):
  - **Left (`420 x 720`)**: 4K osu!mania falling-note highway (`J | D | K | F`, exact
    `S = 28` scroll geometry `approach_ms = 490 ms`), outer (`J/F`) vs inner (`D/K`)
    colors, Long Note bodies + end caps, glowing receptor bar driven by physical MuJoCo
    keycap presses, live Combo counter & floating OD9 judgment popups.
  - **Top-Right (`860 x 440`)**: Live 3D MuJoCo NeuroMechFly v2 viewport (`mujoco.Renderer`)
    showing all 4 articulated playing legs + 4 mechanical keycaps with physical depression
    and contact highlights, plus brain/VNC overlay badge.
  - **Bottom-Right (`860 x 280`)**: Live Biological Neural & Scoreboard HUD with running
    `Accuracy %`, `Combo`, `300+ / 300 / 200 / 100 / 50 / Miss` tally bar, and `~3 s`
    scrolling oscilloscope traces for the 4 leg DNs (`DNa02_R`, `DNa03_R`, `DNp42_L`,
    `DNg13_L`), `MANC` VNC IN/MN bursts, and physical keycap contact forces (`N`).

CLI Usage:
  python -m synapses.manc_3d_replay_renderer --showcase
  python -m synapses.manc_3d_replay_renderer --map 05_fd_another --start-s 90 --duration-s 45
  python -m synapses.manc_3d_replay_renderer --map 05_fd_another --full
  python -m synapses.manc_3d_replay_renderer --map path/to/chart.osu --weights results/osu-accuracy-limit-001/accuracy_limit_20_30_weights.npz --full
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave

import imageio_ffmpeg as ffmpeg_io
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .embodied_fly_leg import (
    KEY_NAMES,
    LEG_NAMES,
    LEG_SPECS,
    build_fly_mjcf_xml,
)
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_fast_trainer import (
    fast_asym_l3_sustain,
    fast_compute_dn4_eff,
    fast_compute_tonic4_eff,
)
from .level5_v2_spaced_training import load_trained_weights_npz
from .level5_v2_unified import load_v2_connectomes
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    PLAYING_DN_NAMES,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_5k_challenger import (
    CHALLENGER_V7_CFG,
    WEIGHTS_OUT_NPZ as CHALLENGER_V7_WEIGHTS_NPZ,
    compute_combo_and_ln_metrics,
    extract_optic_v7_cfg,
)
from .osu_accuracy_limit import (
    ACCURACY_LIMIT_CFG,
    WEIGHTS_OUT_NPZ as ACCURACY_LIMIT_WEIGHTS_NPZ,
)
from .osu_lamina_miss_goal import LAMINA_GOAL_CFG
from .osu_mania_fly_arena import (
    KEY_TO_LANE,
    LANE_NAMES,
    LANE_TO_KEY,
    LAZER_WEIGHTS,
    LN_TAIL_WINDOWS,
    OD9_WINDOWS,
    OsuChart,
    OsuNote,
    TimingPoint,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_mi1_bandpass_goal import MI1_BANDPASS_GOAL_CFG
from .osu_miss_limit import MISS_LIMIT_CFG
from .osu_miss_reduction import MISS_REDUCED_CFG, WEIGHTS_OUT_NPZ as MISS_REDUCED_WEIGHTS_NPZ
from .osu_optic_lobe_v7 import (
    OPTIC_V7_DIR,
    compute_optic_v7_streams,
    extract_multistrip_from_chart,
    load_cached_optic_v7_stream,
)
from .osu_pinnacle import (
    PINNACLE_V8_CFG,
    WEIGHTS_OUT_NPZ as PINNACLE_V8_WEIGHTS_NPZ,
    extract_optic_v8_cfg,
)
from .osu_sub10_miss_goal import SUB10_MISS_GOAL_CFG
from .osu_user_pool_champion import load_cached_s28_stream
from .osu_user_pool_multispeed import build_multispeed_cfg
from .osu_user_pool_trainer import POOL_DIR, SCROLL_SPEED, STREAMS_S28_DIR, USER_POOL_MAPS


# ---------------------------------------------------------------------------
# Constants & Visual Palette
# ---------------------------------------------------------------------------

OUT_REPLAYS_DIR = Path("runs/replays")
USER_MAPS_ROOT = Path("runs/osu-user-maps")

VIDEO_W = 1280
VIDEO_H = 720
LEFT_W = 420
RIGHT_W = VIDEO_W - LEFT_W  # 860
MJ_H = 440
HUD_H = VIDEO_H - MJ_H      # 280
VIDEO_FPS = 60

# Left highway geometry (490 px fall height => exact 1.00 px/ms at S=28 approach_ms=490 ms)
HW_X0 = 18
HW_X1 = LEFT_W - 18         # 402
HW_W = HW_X1 - HW_X0        # 384 (96 px per lane)
LANE_PX = HW_W // 4         # 96
HW_TOP_Y = 64
HW_JUDGE_Y = 554
HW_APPROACH_PX = float(HW_JUDGE_Y - HW_TOP_Y)  # 490.0 px
HW_KEYCAP_Y1 = 656

# Colors
BG_DARK = (9, 13, 21)
PANEL_BG = (14, 20, 32)
PANEL_ALT = (18, 26, 40)
BORDER_COL = (40, 56, 80)
TEXT_MAIN = (238, 244, 252)
TEXT_DIM = (142, 160, 188)
TEXT_MUTED = (92, 108, 134)

# Distinct high-contrast outer (J/F) vs inner (D/K) osu!mania lane colors
LANE_COLORS: tuple[tuple[int, int, int], ...] = (
    (48, 224, 255),   # Lane 0 (J, outer): Electric Cyan
    (255, 184, 52),   # Lane 1 (D, inner): Warm Amber-Gold
    (255, 184, 52),   # Lane 2 (K, inner): Warm Amber-Gold
    (48, 224, 255),   # Lane 3 (F, outer): Electric Cyan
)
LANE_COLORS_BRIGHT: tuple[tuple[int, int, int], ...] = (
    (185, 248, 255),
    (255, 232, 160),
    (255, 232, 160),
    (185, 248, 255),
)
LANE_BODY_COLORS: tuple[tuple[int, int, int], ...] = (
    (24, 132, 164),
    (168, 114, 26),
    (168, 114, 26),
    (24, 132, 164),
)

# Per-channel colors matching MuJoCo LEG_SPECS / DN order (k=0..3)
# k=0: DNp42_L (L1 -> Lane 1 'D'), k=1: DNg13_L (L2 -> Lane 3 'F'),
# k=2: DNa03_R (R1 -> Lane 0 'J'), k=3: DNa02_R (R2 -> Lane 2 'K')
CH_COLORS: tuple[tuple[int, int, int], ...] = (
    (46, 230, 184),   # k=0 DNp42_L / D
    (68, 174, 255),   # k=1 DNg13_L / F
    (255, 198, 62),   # k=2 DNa03_R / J
    (248, 96, 142),   # k=3 DNa02_R / K
)

# Ordered per prompt: DNa02_R (k=3), DNa03_R (k=2), DNp42_L (k=0), DNg13_L (k=1)
DN_DISPLAY_ORDER: tuple[tuple[int, str, str], ...] = (
    (3, "DNa02_R", "K"),
    (2, "DNa03_R", "J"),
    (0, "DNp42_L", "D"),
    (1, "DNg13_L", "F"),
)

# OD9 Judgment display labels & colors
J_LABELS = ("300+", "300", "200", "100", "50", "MISS")
J_COLORS = (
    (96, 245, 255),   # 300+ (rainbow/cyan)
    (255, 212, 64),   # 300  (gold)
    (74, 234, 134),   # 200  (green)
    (82, 172, 255),   # 100  (blue)
    (194, 118, 255),  # 50   (purple)
    (255, 76, 98),    # MISS (red)
)

DEFAULT_WEIGHTS_NPZ: Path = PINNACLE_V8_WEIGHTS_NPZ
DEFAULT_BRAIN_BADGE: str = "Phase 8 Pinnacle (FlyWire 2kHz + BK AHP) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo"
LEGACY_V7_BRAIN_BADGE: str = "Phase 7 FAFB (Optic v7 + MB) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo"
LEGACY_6B_BRAIN_BADGE: str = "Level 5 v2 FAFB (L1/Mi1+L3) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo"

DEFAULT_SHOWCASE_MAPS: tuple[tuple[str, str, str], ...] = (
    ("05_fd_another", "fd_another_v8_pinnacle_manc3d_45s.mp4", "fd_another_v8_pinnacle_preview.png"),
)


@dataclass
class ReplayCapture:
    """Recorded deterministic closed-loop MANC v1.2.3 + 3D MuJoCo replay episode."""

    slug: str
    stars: float | None
    chart: OsuChart
    scroll_speed: float
    approach_ms: float
    lead_in_ms: int
    n_frames: int
    duration_ms: int
    qpos_5ms: np.ndarray            # float32[n_frames, nq]
    pressed_5ms: np.ndarray         # int8[n_frames, 4]
    key_norm_5ms: np.ndarray        # float32[n_frames, 4]
    contact_n_5ms: np.ndarray       # float32[n_frames, 4]
    dn_rate_hz_5ms: np.ndarray      # float32[n_frames, 4] (EMA-smoothed Hz for clean oscilloscope)
    dn_raw_hz_5ms: np.ndarray       # float32[n_frames, 4] (exact 5ms bin Hz)
    manc_in_spikes_5ms: np.ndarray  # int32[n_frames]
    manc_mn_spikes_5ms: np.ndarray  # int32[n_frames]
    downs_per_key: list[np.ndarray]
    ups_per_key: list[np.ndarray]
    score_full: dict
    j_times_ms: np.ndarray          # float64[n_judg]
    j_lanes: np.ndarray             # int8[n_judg]
    j_codes: np.ndarray             # int8[n_judg] (0..5)
    j_cum_counts: np.ndarray        # int32[n_judg, 6]
    j_cum_combo: np.ndarray         # int32[n_judg]
    j_cum_acc: np.ndarray           # float32[n_judg]
    brain_badge: str = DEFAULT_BRAIN_BADGE


# ---------------------------------------------------------------------------
# 1. Chart / Stream Resolution & Exact OD9 Judgment Timeline
# ---------------------------------------------------------------------------

def resolve_map_and_stream(
    map_arg: str,
    *,
    scroll_speed: float = SCROLL_SPEED,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path | None = None,
    verify_sha: bool = False,
) -> tuple[str, float | None, OsuChart, dict]:
    """Resolve a pool slug (e.g. `01_aiae_nm`) or `.osu` path + cached stream."""
    pool_lookup = {s: (fn, st) for s, fn, st in USER_POOL_MAPS}
    s_int = int(round(float(scroll_speed)))
    if streams_dir is None:
        streams_dir = STREAMS_S28_DIR if s_int == 28 else Path(f"runs/osu-user-maps/streams_s{s_int}")

    if map_arg in pool_lookup:
        slug = map_arg
        fname, stars = pool_lookup[slug]
        chart = parse_osu_4k(pool_dir / fname)
    else:
        p = Path(map_arg)
        if not p.exists():
            raise FileNotFoundError(f"Map slug or .osu file not found: {map_arg!r}")
        chart = parse_osu_4k(p)
        slug = p.stem
        stars = pool_lookup[slug][1] if slug in pool_lookup else None

    tag = f"{slug}_s{s_int}"
    if abs(float(scroll_speed) - 28.0) < 1e-6 and (streams_dir / f"{tag}.json").exists():
        enc = load_cached_s28_stream(chart, tag, streams_dir=streams_dir, verify_sha=verify_sha)
    else:
        enc = _load_cached_stream_any_speed(chart, tag, scroll_speed=scroll_speed, streams_dir=streams_dir, verify_sha=verify_sha)
    return slug, stars, chart, enc


def _load_cached_stream_any_speed(
    chart: OsuChart,
    tag: str,
    *,
    scroll_speed: float,
    streams_dir: Path,
    verify_sha: bool = False,
) -> dict:
    """Load cached `(kc_l, kc_r, dn4, tonic4)` stream at any matching scroll speed."""
    meta_path = streams_dir / f"{tag}.json"
    kl_path = streams_dir / f"{tag}_kc_l.npy"
    kr_path = streams_dir / f"{tag}_kc_r.npy"
    d4_path = streams_dir / f"{tag}_dn4.npy"
    t4_path = streams_dir / f"{tag}_tonic4.npy"
    for p in (meta_path, kl_path, kr_path, d4_path, t4_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing cached stream artifact: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf8"))
    if meta.get("chart_digest") != chart.digest():
        raise ValueError(f"Chart digest mismatch for {tag}")
    if abs(float(meta.get("scroll_speed", -1.0)) - float(scroll_speed)) > 1e-4:
        raise ValueError(f"Scroll speed mismatch for {tag}: {meta.get('scroll_speed')} != {scroll_speed}")
    if verify_sha:
        import hashlib

        files_meta = meta.get("files", {})
        for key, path in (("kc_l", kl_path), ("kc_r", kr_path), ("dn4", d4_path), ("tonic4", t4_path)):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if files_meta.get(key) != digest:
                raise ValueError(f"SHA256 mismatch for {path}")

    targets_per_key, ln_intervals_per_key, _total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    return dict(
        kc_l=np.load(kl_path, mmap_mode="r"),
        kc_r=np.load(kr_path, mmap_mode="r"),
        dn4=np.load(d4_path, mmap_mode="r"),
        tonic4=np.load(t4_path, mmap_mode="r"),
        targets_per_key=targets_per_key,
        ln_intervals_per_key=ln_intervals_per_key,
        lead_in_ms=int(meta.get("lead_in_ms", lead_in_ms)),
        frames=int(meta.get("frames", 0)),
        cached=True,
    )


def _compute_judgment_timeline(
    chart: OsuChart,
    downs_per_key: list[np.ndarray],
    ups_per_key: list[np.ndarray],
    *,
    lead_in_ms: int,
    duration_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact per-note/LN-tail OD9 judgment timeline matching `score_osu_4k` bit-for-bit."""
    raw_d = [np.asarray(d, dtype=np.float64) - float(lead_in_ms) for d in downs_per_key]
    raw_u = [np.asarray(u, dtype=np.float64) - float(lead_in_ms) for u in ups_per_key]

    notes_by_key: list[list[OsuNote]] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)

    events: list[tuple[float, int, int]] = []  # (t_judge_sim_ms, lane, code 0..5)

    def _judge(abs_dt: float, windows: tuple[float, ...]) -> int:
        for idx_w, bound in enumerate(windows[:5]):
            if abs_dt <= bound:
                return idx_w
        return 5

    for k in range(4):
        kn = notes_by_key[k]
        dk = raw_d[k]
        uk = raw_u[k]
        d_ptr = 0
        for ni, note in enumerate(kn):
            t_s = note.start_ms
            while d_ptr < len(dk) and dk[d_ptr] < t_s - OD9_WINDOWS[5]:
                d_ptr += 1

            matched_idx = -1
            if d_ptr < len(dk) and dk[d_ptr] <= t_s + OD9_WINDOWS[4]:
                if ni + 1 < len(kn):
                    t_next = kn[ni + 1].start_ms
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

            if matched_idx >= 0:
                dt_h = float(dk[matched_idx] - t_s)
                res_h = _judge(abs(dt_h), OD9_WINDOWS)
                t_j_h = min(float(duration_ms), float(dk[matched_idx]) + float(lead_in_ms))
            else:
                res_h = 5
                t_j_h = min(float(duration_ms), float(t_s + OD9_WINDOWS[4] + lead_in_ms))
            events.append((t_j_h, note.lane, res_h))

            if note.is_ln:
                if res_h < 5 and matched_idx >= 0:
                    d_t = float(dk[matched_idx])
                    u_t = float(uk[matched_idx]) if matched_idx < len(uk) else float(chart.duration_ms)
                    dt_tail = u_t - note.end_ms
                    if u_t > d_t and abs(dt_tail) <= LN_TAIL_WINDOWS[4]:
                        res_t = _judge(abs(dt_tail), LN_TAIL_WINDOWS)
                        t_j_t = min(float(duration_ms), u_t + float(lead_in_ms))
                    else:
                        res_t = 5
                        t_j_t = min(float(duration_ms), float(note.end_ms + LN_TAIL_WINDOWS[4] + lead_in_ms))
                else:
                    res_t = 5
                    t_j_t = min(float(duration_ms), float(note.end_ms + lead_in_ms))
                events.append((t_j_t, note.lane, res_t))

    events.sort(key=lambda item: (item[0], item[1]))
    n_ev = len(events)
    if n_ev == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
            np.empty((0, 6), dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )

    j_times = np.array([e[0] for e in events], dtype=np.float64)
    j_lanes = np.array([e[1] for e in events], dtype=np.int8)
    j_codes = np.array([e[2] for e in events], dtype=np.int8)
    cum_counts = np.zeros((n_ev, 6), dtype=np.int32)
    cum_combo = np.zeros(n_ev, dtype=np.int32)
    cum_acc = np.zeros(n_ev, dtype=np.float32)

    cur = np.zeros(6, dtype=np.int32)
    combo = 0
    for idx_e, code in enumerate(j_codes):
        cur[code] += 1
        if code < 5:
            combo += 1
        else:
            combo = 0
        cum_counts[idx_e] = cur
        cum_combo[idx_e] = combo
        tot = int(cur.sum())
        cum_acc[idx_e] = float(np.dot(cur, LAZER_WEIGHTS) / (305.0 * max(tot, 1)))

    return j_times, j_lanes, j_codes, cum_counts, cum_combo, cum_acc


# ---------------------------------------------------------------------------
# 2. Closed-Loop CPU Replay Capture (`Level 5 v2` + `MANC v1.2.3` + `3D MuJoCo`)
# ---------------------------------------------------------------------------

def _pick_weight_seed(weights_path: Path, preferred: int = 7201) -> int:
    with np.load(weights_path) as z:
        seeds = [int(s) for s in z["seeds"]]
    return preferred if preferred in seeds else seeds[0]


def is_optic_v7_cfg(cfg: dict) -> bool:
    """Return True when `cfg` specifies Phase 7/8 Optic-Lobe v7 parameters."""
    return "vs_comp_gain_px" in cfg or "tau_off_snap_ms" in cfg or "bar_thresh" in cfg


def is_pinnacle_v8_cfg(cfg: dict) -> bool:
    """Return True when `cfg` specifies Phase 8 Pinnacle (FlyWire 2kHz + BK AHP) parameters."""
    return is_optic_v7_cfg(cfg) and (
        cfg.get("tau_ahp_dn_ms") is not None or float(cfg.get("bg_inh_hz", 0.0)) >= 1000.0
    )


def _badge_for_cfg(cfg: dict) -> str:
    """Return the HUD brain badge string corresponding to a biophysical config."""
    if is_pinnacle_v8_cfg(cfg):
        return DEFAULT_BRAIN_BADGE
    if is_optic_v7_cfg(cfg):
        return LEGACY_V7_BRAIN_BADGE
    if "dn4_w" in cfg or "tau_rise_ms" in cfg:
        return LEGACY_6B_BRAIN_BADGE
    return "Level 5 v2 FAFB + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo"


def resolve_brain_cfg(weights_path: Path, cfg: dict | None = None) -> tuple[dict, str, str]:
    """Resolve the matching biophysical config and HUD badge for `weights_path`."""
    if cfg is not None:
        return cfg, "custom", _badge_for_cfg(cfg)

    p_norm = str(weights_path).replace("\\", "/").lower()
    if "pinnacle_v8" in p_norm or "osu-pinnacle" in p_norm:
        return (
            PINNACLE_V8_CFG,
            "pinnacle_v8",
            DEFAULT_BRAIN_BADGE,
        )
    if "challenger_v7" in p_norm or "osu-5k-challenger" in p_norm:
        return (
            CHALLENGER_V7_CFG,
            "challenger_v7",
            LEGACY_V7_BRAIN_BADGE,
        )
    if "accuracy_limit" in p_norm or "osu-accuracy-limit" in p_norm:
        return (
            ACCURACY_LIMIT_CFG,
            "accuracy_limit",
            LEGACY_6B_BRAIN_BADGE,
        )
    if "miss_limit" in p_norm or "osu-miss-limit" in p_norm:
        return (
            MISS_LIMIT_CFG,
            "miss_limit",
            "Level 5 v2 FAFB (Phase 6A L1/Mi1+L3) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )
    if "sub10_miss" in p_norm or "osu-sub10-miss" in p_norm:
        return (
            SUB10_MISS_GOAL_CFG,
            "sub10_miss",
            "Level 5 v2 FAFB (Phase 5 L1/Mi1+L3) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )
    if "mi1_bandpass" in p_norm or "osu-mi1-bandpass" in p_norm:
        return (
            MI1_BANDPASS_GOAL_CFG,
            "mi1_bandpass",
            "Level 5 v2 FAFB (Mi1+OFF) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )
    if "lamina_goal" in p_norm or "osu-lamina-miss" in p_norm:
        return (
            LAMINA_GOAL_CFG,
            "lamina_goal",
            "Level 5 v2 FAFB (2-Ch Lamina) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )
    if "multispeed" in p_norm or "osu-user-pool-multispeed" in p_norm:
        return (
            build_multispeed_cfg(),
            "multispeed",
            "Level 5 v2 FAFB (Multi-Speed) + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )
    if "miss_reduced" in p_norm or "osu-miss-reduction" in p_norm:
        return (
            MISS_REDUCED_CFG,
            "miss_reduced",
            "Level 5 v2 FAFB + MANC v1.2.3 [1,394 VNC] + 3D MuJoCo",
        )

    summary_path = Path(weights_path).parent / "summary.json"
    if summary_path.exists():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf8"))
            wc = summary_data.get("winning_cfg")
            if isinstance(wc, dict) and wc:
                return wc, "summary", _badge_for_cfg(wc)
        except (OSError, json.JSONDecodeError):
            pass

    return PINNACLE_V8_CFG, "pinnacle_v8", DEFAULT_BRAIN_BADGE


def apply_lamina_transforms(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the strictly causal optic-lobe lamina filters required by `cfg`."""
    dn4_arr = np.ascontiguousarray(dn4, dtype=np.float32)
    t4_arr = np.ascontiguousarray(tonic4, dtype=np.float32)

    if "dn4_w" in cfg and "l1_w" in cfg:
        dw = float(cfg["dn4_w"])
        lw = float(cfg["l1_w"])
        tau_mi1 = cfg.get("tau_mi1_ms")
        if tau_mi1 is not None:
            dn4_eff = fast_compute_dn4_eff(dn4_arr, t4_arr, dw, lw, tau_mi1_ms=float(tau_mi1))
        else:
            dn4_eff = (np.float32(dw) * dn4_arr - np.float32(lw) * t4_arr).astype(np.float32)
    else:
        dn4_eff = dn4_arr

    if all(k in cfg and cfg[k] is not None for k in ("tau_rise_ms", "tau_fall_ms", "off_gain", "tau_off_ms")):
        tonic4_eff = fast_asym_l3_sustain(
            t4_arr,
            tau_rise_ms=float(cfg["tau_rise_ms"]),
            tau_fall_ms=float(cfg["tau_fall_ms"]),
            off_gain=float(cfg["off_gain"]),
            tau_off_ms=float(cfg["tau_off_ms"]),
        )
    elif "off_gain" in cfg and "tau_off_ms" in cfg and float(cfg["off_gain"]) > 0.0:
        tonic4_eff = fast_compute_tonic4_eff(
            t4_arr,
            off_gain=float(cfg["off_gain"]),
            tau_off_ms=float(cfg["tau_off_ms"]),
            asym=False,
        )
    else:
        tonic4_eff = t4_arr

    return dn4_eff, tonic4_eff


def resolve_optic_drives(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
    dn4_raw: np.ndarray,
    tonic4_raw: np.ndarray,
    cfg: dict,
    *,
    sim_frames: int | None = None,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    verify_sha: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(dn4_eff, tonic4_eff)` via Optic-Lobe v7 (Phase 7) or legacy lamina filters."""
    if not is_optic_v7_cfg(cfg):
        return apply_lamina_transforms(dn4_raw, tonic4_raw, cfg)

    try:
        v7_enc = load_cached_optic_v7_stream(
            chart,
            slug,
            float(scroll_speed),
            cache_dir=optic_v7_dir,
            verify_sha=verify_sha,
        )
    except (FileNotFoundError, ValueError):
        v7_enc = extract_multistrip_from_chart(chart, scroll_speed=float(scroll_speed))

    n_f = len(dn4_raw) if sim_frames is None else min(len(dn4_raw), int(sim_frames))
    optic_cfg = extract_optic_v8_cfg(cfg) if is_pinnacle_v8_cfg(cfg) else extract_optic_v7_cfg(cfg)
    ov7 = compute_optic_v7_streams(
        np.ascontiguousarray(dn4_raw[:n_f], dtype=np.float32),
        np.ascontiguousarray(v7_enc["s_hit"][:n_f], dtype=np.float32),
        np.ascontiguousarray(v7_enc["s_pre"][:n_f], dtype=np.float32),
        np.ascontiguousarray(v7_enc["s_mid"][:n_f], dtype=np.float32),
        np.ascontiguousarray(v7_enc["s_hi"][:n_f], dtype=np.float32),
        optic_cfg,
    )
    return ov7["dn4_eff"], ov7["tonic4_signed"]


def capture_manc_3d_replay(
    map_arg: str,
    *,
    weights_path: Path = DEFAULT_WEIGHTS_NPZ,
    scroll_speed: float = SCROLL_SPEED,
    cfg: dict | None = None,
    max_sim_ms: int | None = None,
    verify_sha: bool = False,
) -> ReplayCapture:
    """Run deterministic CPU closed-loop `Level 5 v2 + MANC v1.2.3 + 3D MuJoCo` episode."""
    weights_path = Path(weights_path)
    cfg_use, _brain_kind, brain_badge = resolve_brain_cfg(weights_path, cfg=cfg)
    slug, stars, chart, enc = resolve_map_and_stream(
        map_arg, scroll_speed=scroll_speed, verify_sha=verify_sha
    )
    lead_in_ms = int(enc["lead_in_ms"])
    total_frames = int(enc["frames"]) if int(enc["frames"]) > 0 else len(enc["kc_l"])

    if max_sim_ms is not None:
        sim_frames = min(total_frames, max(1, int(math.ceil(max_sim_ms / 5.0))))
    else:
        sim_frames = total_frames
    sim_ms = sim_frames * 5

    kc_l = np.asarray(enc["kc_l"][:sim_frames])
    kc_r = np.asarray(enc["kc_r"][:sim_frames])
    dn4_raw = np.asarray(enc["dn4"][:sim_frames])
    tonic4_raw = np.asarray(enc["tonic4"][:sim_frames])
    dn4_eff, tonic4_eff = resolve_optic_drives(
        chart,
        slug,
        float(scroll_speed),
        dn4_raw,
        tonic4_raw,
        cfg_use,
        sim_frames=sim_frames,
        verify_sha=verify_sha,
    )
    targets = [t[t <= sim_ms] for t in enc["targets_per_key"]]
    lns = [
        ln[ln[:, 0] <= sim_ms] if len(ln) else ln
        for ln in enc["ln_intervals_per_key"]
    ]

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)
    w_seed = _pick_weight_seed(weights_path, preferred=7201)
    state = load_trained_weights_npz(weights_path, seed=w_seed)

    r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(float(scroll_speed)))) % 100
    aud_band = synthesize_chart_audio_1ms(
        chart, sim_ms, lead_in_ms=lead_in_ms, seed=r_seed
    ).astype(np.float32)

    res_1d = run_v2_fast_cpu(
        kc_l,
        kc_r,
        dn4_eff,
        targets,
        seed=r_seed,
        rng_seed=r_seed,
        training=False,
        init_state=state,
        cfg=cfg_use,
        connectomes=conns,
        fast_conn=fconn,
        aud_band=aud_band,
        tonic4=tonic4_eff,
        ln_intervals_per_key=lns,
        kc_substeps_per_ms=1,
        record_dn=True,
    )
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // 5

    g_hold = float(cfg_use.get("g_manc_lc10_hold_ns", 0.0))
    g_off = float(cfg_use.get("g_manc_l2_off_ext_ns", 0.0))
    tonic_hold_thresh = float(cfg_use.get("tonic_hold_thresh", 0.18))
    tonic_ref = float(cfg_use.get("tonic_ref", 0.3538))

    body = MancEmbodiedBody(
        conn=mconn,
        mode="tethered",
        readout_w=ro_sel,
        g_manc_lc10_hold_ns=g_hold,
        g_manc_l2_off_ext_ns=g_off,
        tonic_hold_thresh=tonic_hold_thresh,
        tonic_ref=tonic_ref,
    )
    nq = int(body.mj_model.nq)
    qpos_5ms = np.empty((n_frames, nq), dtype=np.float32)
    pressed_5ms = np.empty((n_frames, 4), dtype=np.int8)
    key_norm_5ms = np.empty((n_frames, 4), dtype=np.float32)
    contact_n_5ms = np.empty((n_frames, 4), dtype=np.float32)
    dn_raw_hz_5ms = np.empty((n_frames, 4), dtype=np.float32)
    dn_rate_hz_5ms = np.empty((n_frames, 4), dtype=np.float32)
    manc_in_5ms = np.empty(n_frames, dtype=np.int32)
    manc_mn_5ms = np.empty(n_frames, dtype=np.int32)

    in_s, mn_s, an_s = body.in_start, body.mn_start, body.an_start
    prev_in = int(body._sp_counts[in_s:mn_s].sum())
    prev_mn = int(body._sp_counts[mn_s:an_s].sum())

    ema = np.zeros(4, dtype=np.float64)
    decay = math.exp(-5.0 / 25.0)
    alpha = 1.0 - decay

    for f in range(n_frames):
        dn_chunk = dn_1ms[f * 5 : (f + 1) * 5]
        ton_row = tonic4_eff[f] if f < len(tonic4_eff) else None
        r5 = body.step_5ms(dn_chunk, tonic4_row=ton_row)
        qpos_5ms[f] = body.mj_data.qpos
        pressed_5ms[f] = np.asarray(body._pressed_5ms, dtype=np.int8)
        key_norm_5ms[f] = r5["key_norm_5x4"][-1]
        contact_n_5ms[f] = r5["contact_n_5x4"].max(axis=0)

        raw_hz = dn_chunk.sum(axis=0).astype(np.float64) / 0.005
        dn_raw_hz_5ms[f] = raw_hz
        ema = decay * ema + alpha * raw_hz
        dn_rate_hz_5ms[f] = ema

        cur_in = int(body._sp_counts[in_s:mn_s].sum())
        cur_mn = int(body._sp_counts[mn_s:an_s].sum())
        manc_in_5ms[f] = cur_in - prev_in
        manc_mn_5ms[f] = cur_mn - prev_mn
        prev_in = cur_in
        prev_mn = cur_mn

    downs, ups = body.finalize_events()
    duration_ms = n_frames * 5
    chart_eval = chart
    if max_sim_ms is not None:
        cutoff = float(duration_ms - lead_in_ms)
        clipped_notes = tuple(n for n in chart.notes if (n.start_ms + lead_in_ms) <= duration_ms)
        chart_eval = OsuChart(
            title=chart.title,
            artist=chart.artist,
            creator=chart.creator,
            version=chart.version,
            circle_size=chart.circle_size,
            overall_difficulty=chart.overall_difficulty,
            timing_points=chart.timing_points,
            notes=clipped_notes,
            duration_ms=max(1, int(round(cutoff))),
            source_path=chart.source_path,
        )
    score_full = score_osu_4k(chart_eval, downs, ups, lead_in_ms=lead_in_ms)
    combo_metrics = compute_combo_and_ln_metrics(
        chart_eval, downs, ups, lead_in_ms=lead_in_ms, rotate=False
    )
    score_full.update(
        {
            k: combo_metrics[k]
            for k in (
                "max_combo",
                "ln_tail_median_ms",
                "ln_tail_300p_rate",
                "concurrent_ln_retention",
                "tap_median_hold_ms",
                "per_key_unused",
            )
        }
    )
    j_times, j_lanes, j_codes, j_cum_counts, j_cum_combo, j_cum_acc = _compute_judgment_timeline(
        chart_eval, downs, ups, lead_in_ms=lead_in_ms, duration_ms=duration_ms
    )

    approach_ms, _ = scroll_speed_geometry(scroll_speed)
    return ReplayCapture(
        slug=slug,
        stars=stars,
        chart=chart,
        scroll_speed=float(scroll_speed),
        approach_ms=float(approach_ms),
        lead_in_ms=lead_in_ms,
        n_frames=n_frames,
        duration_ms=duration_ms,
        qpos_5ms=qpos_5ms,
        pressed_5ms=pressed_5ms,
        key_norm_5ms=key_norm_5ms,
        contact_n_5ms=contact_n_5ms,
        dn_rate_hz_5ms=dn_rate_hz_5ms,
        dn_raw_hz_5ms=dn_raw_hz_5ms,
        manc_in_spikes_5ms=manc_in_5ms,
        manc_mn_spikes_5ms=manc_mn_5ms,
        downs_per_key=downs,
        ups_per_key=ups,
        score_full=score_full,
        j_times_ms=j_times,
        j_lanes=j_lanes,
        j_codes=j_codes,
        j_cum_counts=j_cum_counts,
        j_cum_combo=j_cum_combo,
        j_cum_acc=j_cum_acc,
        brain_badge=brain_badge,
    )


def select_action_packed_window(
    cap: ReplayCapture,
    duration_s: float = 45.0,
) -> tuple[float, float]:
    """Automatically choose the most action-packed + well-played `duration_s` window."""
    dur_ms = int(round(float(duration_s) * 1000.0))
    if dur_ms >= cap.duration_ms:
        return 0.0, cap.duration_ms / 1000.0

    note_times = np.array([n.start_ms + cap.lead_in_ms for n in cap.chart.notes], dtype=np.float64)
    note_is_ln = np.array([1.0 if n.is_ln else 0.0 for n in cap.chart.notes], dtype=np.float64)
    note_is_conc_ln = np.zeros(len(cap.chart.notes), dtype=np.float64)
    for i, n in enumerate(cap.chart.notes):
        if n.is_ln and any(
            (not m.is_ln) and (m.key != n.key) and (n.start_ms < m.start_ms < n.end_ms)
            for m in cap.chart.notes
        ):
            note_is_conc_ln[i] = 1.0
    # Count simultaneous notes (chords)
    chord_bonus = np.zeros(len(note_times), dtype=np.float64)
    for i in range(len(note_times)):
        lo = max(0, i - 3)
        hi = min(len(note_times), i + 4)
        if np.sum(np.abs(note_times[lo:hi] - note_times[i]) <= 5.0) >= 2:
            chord_bonus[i] = 1.0

    max_start_cap = max(0, cap.duration_ms - dur_ms)
    min_start = min(max_start_cap, max(0, int(note_times[0]) - 500)) if len(note_times) else 0
    max_start = max(min_start, min(max_start_cap, cap.duration_ms - dur_ms - 500))
    best_score = -1.0
    best_start = min_start

    for s_ms in range(min_start, max_start + 1, 1000):
        e_ms = s_ms + dur_ms
        i0 = int(np.searchsorted(note_times, s_ms, side="left"))
        i1 = int(np.searchsorted(note_times, e_ms, side="right"))
        n_notes = i1 - i0
        if n_notes < 10:
            continue

        # Hits inside window from judgment timeline
        j0 = int(np.searchsorted(cap.j_times_ms, s_ms, side="left"))
        j1 = int(np.searchsorted(cap.j_times_ms, e_ms, side="right"))
        j_win = cap.j_codes[j0:j1]
        n_hits = int(np.sum(j_win < 5)) if len(j_win) else 0
        hit_frac = n_hits / max(len(j_win), 1)

        n_lns = float(np.sum(note_is_ln[i0:i1]))
        n_conc_lns = float(np.sum(note_is_conc_ln[i0:i1]))
        n_chords = float(np.sum(chord_bonus[i0:i1]))
        # Balance density, concurrent-LN/chord variety, and solid hit activity (avoid pure miss walls)
        density_term = n_notes + 1.5 * n_lns + 18.0 * n_conc_lns + 0.8 * n_chords
        score = density_term * (0.45 + 0.55 * hit_frac)
        if score > best_score:
            best_score = score
            best_start = s_ms

    return best_start / 1000.0, (best_start + dur_ms) / 1000.0


# ---------------------------------------------------------------------------
# 3. Audio Resolution & 44.1 kHz Synced Audio Track
# ---------------------------------------------------------------------------

def _find_extracted_chart_audio(chart: OsuChart) -> Path | None:
    """Look for an extracted `.mp3/.ogg/.wav` matching `AudioFilename:` inside `runs/osu-user-maps/`."""
    if not chart.source_path:
        return None
    src = Path(chart.source_path)
    if not src.exists():
        return None
    audio_name = None
    for line in src.read_text(encoding="utf8", errors="ignore").splitlines():
        s = line.strip()
        if s.lower().startswith("audiofilename:"):
            audio_name = s.split(":", 1)[1].strip()
            break
    if not audio_name or audio_name.lower() == "virtual.wav":
        return None

    cand = src.parent / audio_name
    if cand.exists() and cand.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"):
        return cand
    if USER_MAPS_ROOT.exists():
        for match in USER_MAPS_ROOT.rglob(audio_name):
            if match.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"):
                return match
    return None


def resolve_chart_audio_path(
    slug: str,
    chart: OsuChart,
    *,
    audio_path: Path | None = None,
) -> Path | None:
    """Resolve real song audio from `--audio`, `runs/osu-user-maps/audio/<slug>.{mp3,ogg,wav}`, or `AudioFilename:`."""
    if audio_path is not None:
        p = Path(audio_path)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")
        return p

    audio_dir = USER_MAPS_ROOT / "audio"
    for ext in (".mp3", ".ogg", ".wav", ".flac"):
        cand = audio_dir / f"{slug}{ext}"
        if cand.exists():
            return cand

    return _find_extracted_chart_audio(chart)


def prepare_synced_audio_wav(
    cap: ReplayCapture,
    out_wav: Path,
    *,
    start_ms: int,
    end_ms: int,
    audio_path: Path | None = None,
    seed: int = 8500,
) -> Path:
    """Prepare a `44.1 kHz` stereo WAV synced to `lead_in_ms` for `[start_ms, end_ms]`."""
    sr = 44100
    clip_dur_s = max(0.05, (end_ms - start_ms) / 1000.0)
    src_audio = resolve_chart_audio_path(cap.slug, cap.chart, audio_path=audio_path)
    if src_audio is not None:
        ffmpeg_exe = ffmpeg_io.get_ffmpeg_exe()
        # Decode full song to 44.1 kHz stereo PCM, prepend exact lead_in_ms silence,
        # and slice [start_ms, end_ms] sample-accurately (zero MP3 seek-frame jitter).
        cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-i", str(src_audio),
            "-vn",
            "-ar", str(sr),
            "-ac", "2",
            "-f", "s16le",
            "-acodec", "pcm_s16le",
            "-",
        ]
        proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).reshape(-1, 2)

        lead_samples = int(round(max(0, cap.lead_in_ms) * sr / 1000.0))
        if lead_samples > 0:
            pcm = np.vstack([np.zeros((lead_samples, 2), dtype=np.int16), pcm])

        n_out = max(1, int(round(clip_dur_s * sr)))
        s0 = max(0, int(round((start_ms / 1000.0) * sr)))
        s1 = s0 + n_out
        out_pcm = np.zeros((n_out, 2), dtype=np.int16)
        if s0 < len(pcm):
            avail_end = min(len(pcm), s1)
            take = avail_end - s0
            if take > 0:
                out_pcm[:take] = pcm[s0:avail_end]

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(out_pcm.tobytes())
        return out_wav

    # Synthesize crisp 44.1 kHz percussion from `[TimingPoints]` (matching synthesize_chart_audio_1ms)
    # plus subtle soft mechanical keycap clicks on physical keydowns.
    n_samples = max(1, int(round(clip_dur_s * sr)))
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    uninh = [tp for tp in cap.chart.timing_points if tp.uninherited and tp.beat_length_ms > 0.0]
    if not uninh:
        uninh = [TimingPoint(0.0, 500.0, 4, True)]

    kick_len = int(0.095 * sr)
    u_kick = np.arange(kick_len) / sr
    kick_env = np.minimum(u_kick / 0.002, 1.0) * np.exp(-u_kick / 0.036)
    kick_wave = 0.55 * np.sin(2.0 * np.pi * (145.0 * u_kick + 42.0 * (1.0 - np.exp(-u_kick / 0.018)))) * kick_env

    snare_len = int(0.065 * sr)
    u_snare = np.arange(snare_len) / sr
    snare_env = np.minimum(u_snare / 0.001, 1.0)

    hat_len = int(0.025 * sr)
    u_hat = np.arange(hat_len) / sr
    hat_env = np.minimum(u_hat / 0.0008, 1.0) * np.exp(-u_hat / 0.007)

    for idx, tp in enumerate(uninh):
        t_start = max(0.0, tp.time_ms + float(cap.lead_in_ms))
        t_end = (uninh[idx + 1].time_ms + float(cap.lead_in_ms)) if idx + 1 < len(uninh) else float(end_ms)
        sub_ms = max(40.0, tp.beat_length_ms / 4.0)
        beat_idx = 0
        t = t_start
        while t < min(t_end, float(end_ms)) - 5.0:
            if t >= float(start_ms) - 100.0:
                s0 = int(round((t - start_ms) * 0.001 * sr))
                if beat_idx % (4 * max(1, tp.meter)) == 0:
                    w = kick_wave
                elif beat_idx % 4 == 0:
                    noise = rng.standard_normal(snare_len)
                    w = (0.28 * noise * np.exp(-u_snare / 0.015) + 0.18 * np.sin(2.0 * np.pi * 310.0 * u_snare) * np.exp(-u_snare / 0.022)) * snare_env
                elif beat_idx % 2 == 0:
                    noise = rng.standard_normal(hat_len)
                    w = 0.10 * noise * hat_env
                else:
                    w = None
                if w is not None:
                    dst0 = max(0, s0)
                    src0 = dst0 - s0
                    dst1 = min(n_samples, s0 + len(w))
                    if dst1 > dst0:
                        seg = w[src0 : src0 + (dst1 - dst0)]
                        left[dst0:dst1] += seg
                        right[dst0:dst1] += seg
            beat_idx += 1
            t += sub_ms

    # Subtle tactile switch click on physical MuJoCo keydowns (stereo-panned across J/D/K/F)
    click_len = int(0.014 * sr)
    u_clk = np.arange(click_len) / sr
    click_base = 0.13 * np.sin(2.0 * np.pi * 1350.0 * u_clk) * np.exp(-u_clk / 0.0035) * np.minimum(u_clk / 0.0005, 1.0)
    pan_l = (0.85, 0.65, 0.35, 0.15)  # lane 0..3 left->right pan
    for k in range(4):
        ln = KEY_TO_LANE[k]
        g_l = pan_l[ln]
        g_r = 1.0 - g_l
        dk = cap.downs_per_key[k]
        for t_d in dk:
            if start_ms <= t_d < end_ms:
                s0 = int(round((t_d - start_ms) * 0.001 * sr))
                dst1 = min(n_samples, s0 + click_len)
                if dst1 > s0:
                    seg = click_base[: dst1 - s0]
                    left[s0:dst1] += g_l * seg
                    right[s0:dst1] += g_r * seg

    stereo = np.stack([np.tanh(left * 0.85), np.tanh(right * 0.85)], axis=1)
    pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return out_wav


# ---------------------------------------------------------------------------
# 4. Split-Screen Frame Compositor (`1280 x 720` @ `60 fps`)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf")
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _load_mono_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/segoeuib.ttf")
        if bold
        else ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/segoeui.ttf")
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return _load_font(size, bold=bold)


def _rainbow_color(phase_s: float) -> tuple[int, int, int]:
    r = int(165 + 90 * math.sin(phase_s * 6.0))
    g = int(185 + 70 * math.sin(phase_s * 6.0 + 2.094))
    b = int(205 + 50 * math.sin(phase_s * 6.0 + 4.188))
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def _make_mj_camera() -> mujoco.MjvCamera:
    """Create clean front-3/4 elevated camera framing all 4 playing legs + all 4 keycaps."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.020, 0.0, 0.076]
    cam.distance = 0.500
    cam.azimuth = 140.0
    cam.elevation = -34.0
    return cam


def _build_base_canvas(cap: ReplayCapture, fonts: dict) -> Image.Image:
    """Pre-draw static background, highway grid, and panel borders onto a 1280x720 RGB canvas."""
    im = Image.new("RGB", (VIDEO_W, VIDEO_H), BG_DARK)
    d = ImageDraw.Draw(im)

    # Left panel background & header
    d.rectangle((0, 0, LEFT_W - 1, VIDEO_H - 1), fill=PANEL_BG)
    title_str = f"{cap.chart.artist} - {cap.chart.title}" if cap.chart.artist != "Unknown" else cap.chart.title
    if len(title_str) > 34:
        title_str = title_str[:31] + "..."
    ver_str = f"[{cap.chart.version}]" + (f"  {cap.stars:.2f}*" if cap.stars is not None else "")
    d.text((16, 10), title_str, fill=TEXT_MAIN, font=fonts["title_sm"])
    d.text(
        (16, 36),
        f"{ver_str}  |  BPM {cap.chart.bpm:.0f}  |  OD9  |  S={cap.scroll_speed:g} ({cap.approach_ms:.0f}ms)",
        fill=TEXT_DIM,
        font=fonts["xs"],
    )

    # Highway playfield background & lane dividers
    d.rectangle((HW_X0, HW_TOP_Y, HW_X1, HW_KEYCAP_Y1), fill=(7, 10, 17), outline=BORDER_COL, width=2)
    for ln in range(1, 4):
        lx = HW_X0 + ln * LANE_PX
        d.line([(lx, HW_TOP_Y), (lx, HW_KEYCAP_Y1)], fill=(26, 36, 54), width=1)

    # Receptor baseline & lane labels
    d.rectangle((HW_X0, HW_JUDGE_Y - 3, HW_X1, HW_JUDGE_Y + 3), fill=(215, 232, 250))

    # Divider lines between Left / Top-Right / Bottom-Right
    d.line([(LEFT_W, 0), (LEFT_W, VIDEO_H)], fill=BORDER_COL, width=2)
    d.rectangle((LEFT_W, MJ_H, VIDEO_W - 1, VIDEO_H - 1), fill=PANEL_BG)
    d.line([(LEFT_W, MJ_H), (VIDEO_W, MJ_H)], fill=BORDER_COL, width=2)

    # Static oscilloscope frame boxes inside Bottom-Right HUD (x=420..1280, y=440..720)
    # Scoreboard bar: y=446..492
    d.rounded_rectangle((LEFT_W + 12, MJ_H + 8, VIDEO_W - 12, MJ_H + 54), radius=7, fill=(10, 15, 25), outline=BORDER_COL, width=1)
    # DN 4-row box: y=500..574
    d.rounded_rectangle((LEFT_W + 12, MJ_H + 60, VIDEO_W - 12, MJ_H + 134), radius=7, fill=(10, 15, 25), outline=(32, 46, 68), width=1)
    # MANC VNC IN/MN box: y=580..634
    d.rounded_rectangle((LEFT_W + 12, MJ_H + 140, VIDEO_W - 12, MJ_H + 194), radius=7, fill=(10, 15, 25), outline=(32, 46, 68), width=1)
    # Contact force 4-row box: y=640..714
    d.rounded_rectangle((LEFT_W + 12, MJ_H + 200, VIDEO_W - 12, MJ_H + 274), radius=7, fill=(10, 15, 25), outline=(32, 46, 68), width=1)

    return im


def _draw_osc_trace(
    d: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    vals: np.ndarray,
    max_val: float,
    color: tuple[int, int, int],
    *,
    fill_under: bool = False,
    width: int = 2,
) -> None:
    """Draw a scrolling oscilloscope polyline across `[x0, x1]` from right-aligned `vals`."""
    n = len(vals)
    if n < 2:
        return
    plot_w = x1 - x0
    h = max(2, y1 - y0 - 2)
    step = max(1, n // max(plot_w // 2, 1))
    sub = vals[::step]
    m = len(sub)
    if m < 2:
        return
    xs = x0 + (np.arange(m, dtype=np.float32) / max(1, m - 1)) * plot_w
    norm = np.clip(sub / max(max_val, 1e-6), 0.0, 1.0)
    ys = y1 - 1 - norm * h
    pts = [(int(xs[i]), int(ys[i])) for i in range(m)]
    if fill_under:
        poly = [(int(xs[0]), y1 - 1)] + pts + [(int(xs[-1]), y1 - 1)]
        fill_c = (color[0] // 4, color[1] // 4, color[2] // 4)
        d.polygon(poly, fill=fill_c)
    d.line(pts, fill=color, width=width)


def _render_frame(
    base_canvas: Image.Image,
    rgb_3d: np.ndarray,
    cap: ReplayCapture,
    fonts: dict,
    *,
    t_ms: float,
    start_ms: int,
    end_ms: int,
    note_starts_ms: np.ndarray,
    note_ends_ms: np.ndarray,
    note_lanes: np.ndarray,
    note_is_ln: np.ndarray,
    v_px_per_ms: float,
    pressed_now: np.ndarray,
    key_norm_now: np.ndarray,
    contact_now: np.ndarray,
    osc_win_ms: int = 3000,
    max_ln_dur_ms: float | None = None,
) -> Image.Image:
    im = base_canvas.copy()
    im.paste(Image.fromarray(rgb_3d), (LEFT_W, 0))
    d = ImageDraw.Draw(im)

    # ---- 1. Top-Right 3D MuJoCo Overlay Badges ----
    badge_txt = cap.brain_badge or DEFAULT_BRAIN_BADGE
    badge_bb = d.textbbox((0, 0), badge_txt, font=fonts["sm_b"])
    badge_x1 = min(VIDEO_W - 162, LEFT_W + 24 + (badge_bb[2] - badge_bb[0]) + 14)
    d.rounded_rectangle((LEFT_W + 14, 12, badge_x1, 42), radius=6, fill=(10, 15, 24), outline=(48, 72, 102), width=1)
    d.text(
        (LEFT_W + 24, 18),
        badge_txt,
        fill=(120, 240, 212),
        font=fonts["sm_b"],
    )
    # Time badge on top-right
    d.rounded_rectangle((VIDEO_W - 148, 12, VIDEO_W - 14, 42), radius=6, fill=(10, 15, 24), outline=(48, 72, 102), width=1)
    d.text((VIDEO_W - 138, 18), f"t = {t_ms / 1000.0:6.2f} s", fill=TEXT_MAIN, font=fonts["mono_b"])

    # Compact 3D leg->key legend pill at bottom-left of 3D view
    d.rounded_rectangle((LEFT_W + 14, MJ_H - 34, LEFT_W + 528, MJ_H - 10), radius=5, fill=(10, 15, 24), outline=(38, 54, 78), width=1)
    lx = LEFT_W + 22
    for k, leg_nm, key_ch in ((2, "R1", "J"), (0, "L1", "D"), (3, "R2", "K"), (1, "L2", "F")):
        col = CH_COLORS[k]
        d.ellipse((lx, MJ_H - 26, lx + 8, MJ_H - 18), fill=col)
        lbl = f"{leg_nm}->{key_ch} ({PLAYING_DN_NAMES[k]})"
        d.text((lx + 12, MJ_H - 29), lbl, fill=TEXT_DIM, font=fonts["xs"])
        bb = d.textbbox((0, 0), lbl, font=fonts["xs"])
        lx += (bb[2] - bb[0]) + 22

    # ---- 2. Left Panel: 4K Falling-Note Highway ----
    # Frame f records post-step state at t_ms = (f + 1) * 5 ms
    f_idx = min(cap.n_frames - 1, max(0, int(round(t_ms / 5.0 - 1.0))))

    # Active lane receptor flash & upward glow column
    for ln in range(4):
        k = LANE_TO_KEY[ln]
        lx0 = HW_X0 + ln * LANE_PX + 2
        lx1 = HW_X0 + (ln + 1) * LANE_PX - 2
        if pressed_now[k]:
            c = LANE_COLORS[ln]
            glow_c = (c[0] // 5, c[1] // 5, c[2] // 5)
            d.rectangle((lx0, HW_JUDGE_Y - 120, lx1, HW_JUDGE_Y - 3), fill=glow_c)
            d.rectangle((lx0, HW_JUDGE_Y - 4, lx1, HW_JUDGE_Y + 4), fill=LANE_COLORS_BRIGHT[ln])

    # Visible falling notes (t_start in [t_ms - 180, t_ms + approach_ms + 35], or LN tail still visible)
    vis_hi = t_ms + cap.approach_ms + 35.0
    vis_lo = t_ms - 180.0
    i_hi = int(np.searchsorted(note_starts_ms, vis_hi, side="right"))
    if max_ln_dur_ms is None:
        max_ln_dur_ms = (
            float(np.max(note_ends_ms - note_starts_ms))
            if len(note_starts_ms) > 0
            else 0.0
        )
    ln_lookback_ms = max(2500.0, float(max_ln_dur_ms) + 50.0)
    i_lo = max(0, int(np.searchsorted(note_starts_ms, vis_lo - ln_lookback_ms, side="left")))

    for ni in range(i_lo, i_hi):
        ts = float(note_starts_ms[ni])
        te = float(note_ends_ms[ni])
        if te < vis_lo:
            continue
        ln = int(note_lanes[ni])
        lx0 = HW_X0 + ln * LANE_PX + 10
        lx1 = HW_X0 + (ln + 1) * LANE_PX - 10
        y_head = HW_JUDGE_Y - (ts - t_ms) * v_px_per_ms

        if note_is_ln[ni]:
            y_tail = HW_JUDGE_Y - (te - t_ms) * v_px_per_ms
            body_top = max(float(HW_TOP_Y + 2), y_tail)
            body_bot = min(float(HW_JUDGE_Y + 6), y_head)
            if body_bot > body_top:
                k = LANE_TO_KEY[ln]
                held_here = pressed_now[k] and ts - 120.0 <= t_ms <= te + 80.0
                b_col = LANE_COLORS[ln] if held_here else LANE_BODY_COLORS[ln]
                d.rectangle((lx0 + 12, int(body_top), lx1 - 12, int(body_bot)), fill=b_col, outline=LANE_COLORS[ln], width=1)
            # LN tail end cap
            if HW_TOP_Y <= y_tail <= HW_JUDGE_Y + 6:
                yt_i = int(round(y_tail))
                d.rounded_rectangle((lx0 + 6, yt_i - 6, lx1 - 6, yt_i + 6), radius=4, fill=LANE_COLORS_BRIGHT[ln], outline=LANE_COLORS[ln], width=1)
            # LN head cap (clamp at receptor while active if not yet released)
            if HW_TOP_Y - 12 <= y_head <= HW_JUDGE_Y + 10:
                yh_i = int(round(y_head))
                d.rounded_rectangle((lx0, yh_i - 10, lx1, yh_i + 10), radius=5, fill=LANE_COLORS[ln], outline=(255, 255, 255), width=2)
        else:
            if HW_TOP_Y - 12 <= y_head <= HW_JUDGE_Y + 10:
                yh_i = int(round(y_head))
                d.rounded_rectangle((lx0, yh_i - 10, lx1, yh_i + 10), radius=5, fill=LANE_COLORS[ln], outline=(255, 255, 255), width=2)

    # Receptor keycaps below judgment line (depress downward proportionally to MuJoCo key_norm)
    for ln in range(4):
        k = LANE_TO_KEY[ln]
        lx0 = HW_X0 + ln * LANE_PX + 6
        lx1 = HW_X0 + (ln + 1) * LANE_PX - 6
        lcx = (lx0 + lx1) // 2
        kn = float(max(0.0, min(1.0, key_norm_now[k])))
        dep_px = int(round(kn * 10.0))
        is_p = bool(pressed_now[k])
        col = LANE_COLORS[ln]
        fill_c = col if is_p else (22, 32, 48)
        out_c = (255, 255, 255) if is_p else col
        txt_c = (10, 14, 22) if is_p else col
        ky0 = HW_JUDGE_Y + 8 + dep_px
        ky1 = HW_KEYCAP_Y1 - 6 + dep_px // 2
        d.rounded_rectangle((lx0, ky0, lx1, ky1), radius=8, fill=fill_c, outline=out_c, width=2)
        d.text((lcx, ky0 + 26), LANE_NAMES[ln], fill=txt_c, font=fonts["key_lg"], anchor="mm")
        d.text((lcx, ky0 + 50), f"{int(kn * 100):3d}%", fill=txt_c, font=fonts["xs"], anchor="mm")
        d.text((lcx, ky0 + 68), PLAYING_DN_NAMES[k], fill=txt_c if is_p else TEXT_DIM, font=fonts["xxs"], anchor="mm")

    # Current cumulative score / combo / judgment lookup
    j_pos = int(np.searchsorted(cap.j_times_ms, t_ms, side="right")) - 1
    if j_pos >= 0:
        cur_counts = cap.j_cum_counts[j_pos]
        cur_combo = int(cap.j_cum_combo[j_pos])
        cur_acc = float(cap.j_cum_acc[j_pos])
    else:
        cur_counts = np.zeros(6, dtype=np.int32)
        cur_combo = 0
        cur_acc = 1.0

    # Live Combo Counter in highway center
    hw_cx = (HW_X0 + HW_X1) // 2
    if cur_combo > 0:
        combo_txt = f"{cur_combo}"
        d.text((hw_cx + 2, 198), combo_txt, fill=(8, 12, 20), font=fonts["combo"], anchor="mm")
        d.text((hw_cx, 196), combo_txt, fill=(245, 250, 255), font=fonts["combo"], anchor="mm")
        d.text((hw_cx, 228), "COMBO", fill=TEXT_DIM, font=fonts["xs_b"], anchor="mm")

    # Floating OD9 Judgment Popup (last judged note within 340 ms)
    if j_pos >= 0:
        dt_pop = t_ms - float(cap.j_times_ms[j_pos])
        if 0.0 <= dt_pop <= 340.0:
            j_code = int(cap.j_codes[j_pos])
            j_txt = J_LABELS[j_code]
            j_col = _rainbow_color(t_ms * 0.004) if j_code == 0 else J_COLORS[j_code]
            y_lift = int(round(12.0 * (dt_pop / 340.0)))
            py = 376 - y_lift
            bb = d.textbbox((0, 0), j_txt, font=fonts["judge"])
            half_w = (bb[2] - bb[0]) // 2 + 16
            d.rounded_rectangle((hw_cx - half_w, py - 19, hw_cx + half_w, py + 19), radius=8, fill=(10, 14, 24), outline=j_col, width=2)
            d.text((hw_cx, py), j_txt, fill=j_col, font=fonts["judge"], anchor="mm")

    # Playback progress bar at bottom of Left Panel
    prog = (t_ms - start_ms) / max(1.0, float(end_ms - start_ms))
    prog = max(0.0, min(1.0, prog))
    d.rounded_rectangle((18, 674, LEFT_W - 18, 686), radius=5, fill=(20, 28, 42), outline=(42, 58, 82), width=1)
    if prog > 0.0:
        d.rounded_rectangle((20, 676, max(26, int(20 + prog * (LEFT_W - 40))), 684), radius=4, fill=(48, 224, 255))
    d.text(
        (18, 692),
        f"Clip {(t_ms - start_ms) / 1000.0:5.1f}s / {(end_ms - start_ms) / 1000.0:4.1f}s   |   Song {t_ms / 1000.0:5.1f}s / {cap.duration_ms / 1000.0:5.1f}s",
        fill=TEXT_DIM,
        font=fonts["xs"],
    )

    # ---- 3. Bottom-Right Panel: Live Scoreboard & 3 s Biological Oscilloscopes ----
    # Scoreboard bar (y = 448..494)
    sy_bar = MJ_H + 16
    d.text((LEFT_W + 24, sy_bar), f"ACC {cur_acc * 100.0:6.2f}%", fill=(96, 245, 255), font=fonts["hud_lg"])
    d.text((LEFT_W + 206, sy_bar + 3), f"COMBO {cur_combo:3d}x", fill=(255, 212, 64), font=fonts["hud_md"])

    # Judgment tally pills: 300+ / 300 / 200 / 100 / 50 / Miss
    tx = LEFT_W + 356
    for jc in range(6):
        col = J_COLORS[jc]
        cnt = int(cur_counts[jc])
        d.rounded_rectangle((tx, sy_bar - 2, tx + 78, sy_bar + 30), radius=5, fill=(16, 24, 38), outline=col, width=1)
        d.text((tx + 6, sy_bar + 1), J_LABELS[jc], fill=col, font=fonts["xxs_b"])
        d.text((tx + 6, sy_bar + 14), f"{cnt:,}", fill=TEXT_MAIN, font=fonts["xs_b"])
        tx += 83

    # Oscilloscope slice (~3 s window ending at f_idx)
    win_frames = max(2, osc_win_ms // 5)
    f0 = max(0, f_idx - win_frames + 1)
    pad_n = win_frames - (f_idx - f0 + 1)
    ox0 = LEFT_W + 178
    ox1 = VIDEO_W - 22

    # Band 1: 4 Leg DNs (DNa02_R, DNa03_R, DNp42_L, DNg13_L) — y = 502..574
    d.text((LEFT_W + 22, MJ_H + 63), "4 LEG DNs (Hz)", fill=TEXT_DIM, font=fonts["xxs_b"])
    dn_seg_raw = cap.dn_rate_hz_5ms[f0 : f_idx + 1]
    if pad_n > 0:
        dn_seg = np.vstack([np.zeros((pad_n, 4), dtype=np.float32), dn_seg_raw])
    else:
        dn_seg = dn_seg_raw
    dn_peak = max(120.0, float(np.max(dn_seg)) * 1.05)

    for row_i, (k, dn_name, key_ch) in enumerate(DN_DISPLAY_ORDER):
        ry0 = MJ_H + 76 + row_i * 14
        ry1 = ry0 + 13
        col = CH_COLORS[k]
        cur_hz = float(cap.dn_rate_hz_5ms[f_idx, k])
        d.text((LEFT_W + 22, ry0), f"{dn_name} ({key_ch})", fill=col, font=fonts["xxs_b"])
        d.text((LEFT_W + 124, ry0), f"{cur_hz:4.0f}Hz", fill=TEXT_DIM, font=fonts["xxs"])
        d.line([(ox0, ry1), (ox1, ry1)], fill=(22, 32, 48), width=1)
        _draw_osc_trace(d, ox0, ox1, ry0, ry1, dn_seg[:, k], dn_peak, col, fill_under=True, width=2)

    # Band 2: MANC v1.2.3 VNC IN (796) & MN (265) Bursts — y = 582..634
    in_raw = cap.manc_in_spikes_5ms[f0 : f_idx + 1].astype(np.float32)
    mn_raw = cap.manc_mn_spikes_5ms[f0 : f_idx + 1].astype(np.float32)
    if pad_n > 0:
        in_seg = np.concatenate([np.zeros(pad_n, dtype=np.float32), in_raw])
        mn_seg = np.concatenate([np.zeros(pad_n, dtype=np.float32), mn_raw])
    else:
        in_seg = in_raw
        mn_seg = mn_raw
    my0 = MJ_H + 144
    my1 = MJ_H + 190
    d.text((LEFT_W + 22, my0), "MANC VNC BURSTS", fill=TEXT_DIM, font=fonts["xxs_b"])
    d.text((LEFT_W + 22, my0 + 14), f"IN (796): {int(cap.manc_in_spikes_5ms[f_idx]):3d}/5ms", fill=(74, 214, 198), font=fonts["xxs"])
    d.text((LEFT_W + 22, my0 + 28), f"MN (265): {int(cap.manc_mn_spikes_5ms[f_idx]):3d}/5ms", fill=(255, 168, 72), font=fonts["xxs"])
    _draw_osc_trace(d, ox0, ox1, my0 + 2, my1, in_seg, max(20.0, float(np.max(in_seg)) * 1.1), (74, 214, 198), fill_under=True, width=2)
    _draw_osc_trace(d, ox0, ox1, my0 + 2, my1, mn_seg, max(12.0, float(np.max(mn_seg)) * 1.1), (255, 168, 72), fill_under=False, width=2)

    # Band 3: Physical MuJoCo Keycap Contact Forces (N) — y = 642..714
    d.text((LEFT_W + 22, MJ_H + 203), "KEYCAP FORCE (N)", fill=TEXT_DIM, font=fonts["xxs_b"])
    cf_raw = cap.contact_n_5ms[f0 : f_idx + 1]
    if pad_n > 0:
        cf_seg = np.vstack([np.zeros((pad_n, 4), dtype=np.float32), cf_raw])
    else:
        cf_seg = cf_raw
    cf_peak = max(10.0, float(np.max(cf_seg)) * 1.05)

    for row_i, (k, _dn_name, key_ch) in enumerate(DN_DISPLAY_ORDER):
        ry0 = MJ_H + 216 + row_i * 14
        ry1 = ry0 + 13
        col = CH_COLORS[k]
        cur_n = float(contact_now[k])
        d.text((LEFT_W + 22, ry0), f"Key {key_ch} ({LEG_NAMES[k]})", fill=col, font=fonts["xxs_b"])
        d.text((LEFT_W + 124, ry0), f"{cur_n:5.1f}N", fill=TEXT_DIM, font=fonts["xxs"])
        d.line([(ox0, ry1), (ox1, ry1)], fill=(22, 32, 48), width=1)
        _draw_osc_trace(d, ox0, ox1, ry0, ry1, cf_seg[:, k], cf_peak, col, fill_under=True, width=2)

    # Subtle 3.0s time axis tick labels along bottom-right edge
    d.text((ox0, MJ_H + 203), f"-{osc_win_ms / 1000.0:.1f}s", fill=TEXT_MUTED, font=fonts["xxs"])
    d.text((ox1 - 24, MJ_H + 203), "NOW", fill=TEXT_DIM, font=fonts["xxs"])

    return im


def render_replay_video(
    cap: ReplayCapture,
    out_mp4: Path,
    *,
    preview_png: Path | None = None,
    audio_path: Path | None = None,
    start_s: float | None = None,
    duration_s: float | None = 45.0,
    full: bool = False,
    fps: int = VIDEO_FPS,
    osc_win_ms: int = 3000,
) -> dict:
    """Render `1280x720` @ `60 fps` H.264 + AAC MP4 split-screen replay + optional preview PNG."""
    t_wall0 = time.perf_counter()
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    if full:
        start_ms = 0
        end_ms = cap.duration_ms
    elif start_s is None:
        win_dur_s = float(duration_s if duration_s is not None else 45.0)
        s_auto, e_auto = select_action_packed_window(cap, duration_s=win_dur_s)
        start_ms = int(round(s_auto * 1000.0))
        end_ms = min(cap.duration_ms, int(round(e_auto * 1000.0)))
    else:
        start_ms = max(0, int(round(float(start_s) * 1000.0)))
        win_dur_s = float(duration_s if duration_s is not None else 45.0)
        end_ms = min(cap.duration_ms, start_ms + int(round(win_dur_s * 1000.0)))

    if end_ms <= start_ms + 50:
        raise ValueError(f"Invalid render window [{start_ms}, {end_ms}] ms")

    fonts = {
        "title_sm": _load_font(17, bold=True),
        "sm_b": _load_font(13, bold=True),
        "xs": _load_font(12, bold=False),
        "xs_b": _load_font(12, bold=True),
        "xxs": _load_font(10, bold=False),
        "xxs_b": _load_font(10, bold=True),
        "mono_b": _load_mono_font(13, bold=True),
        "key_lg": _load_font(22, bold=True),
        "combo": _load_font(40, bold=True),
        "judge": _load_font(24, bold=True),
        "hud_lg": _load_mono_font(22, bold=True),
        "hud_md": _load_mono_font(17, bold=True),
    }

    base_canvas = _build_base_canvas(cap, fonts)

    # Pre-extract chart note arrays shifted by lead_in_ms for fast per-frame slicing
    note_starts_ms = np.array([n.start_ms + cap.lead_in_ms for n in cap.chart.notes], dtype=np.float64)
    note_ends_ms = np.array([n.end_ms + cap.lead_in_ms for n in cap.chart.notes], dtype=np.float64)
    note_lanes = np.array([n.lane for n in cap.chart.notes], dtype=np.int8)
    note_is_ln = np.array([n.is_ln for n in cap.chart.notes], dtype=bool)
    max_ln_dur_ms = (
        float(np.max(note_ends_ms - note_starts_ms))
        if len(note_starts_ms) > 0
        else 0.0
    )
    v_px_per_ms = HW_APPROACH_PX / max(cap.approach_ms, 1.0)

    # Dedicated MuJoCo model + offscreen 860x440 renderer
    xml = build_fly_mjcf_xml(mode="tethered")
    rmodel = mujoco.MjModel.from_xml_string(xml)
    rdata = mujoco.MjData(rmodel)
    key_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"keycap_geom_{k}") for k in KEY_NAMES]
    tip_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"tarsus_tip_{l}") for l in LEG_NAMES]
    rest_rgba = [np.array([float(v) for v in spec[5].split()], dtype=np.float32) for spec in LEG_SPECS]
    act_rgba = [np.array([float(v) for v in spec[6].split()], dtype=np.float32) for spec in LEG_SPECS]

    mj_renderer = mujoco.Renderer(rmodel, height=MJ_H, width=RIGHT_W)
    cam = _make_mj_camera()

    clip_ms = end_ms - start_ms
    n_video_frames = max(1, int(round((clip_ms / 1000.0) * fps)))
    dt_video_ms = 1000.0 / float(fps)

    # Pick preview frame near peak simultaneous activity inside clip
    clip_f0 = max(0, min(cap.n_frames - 1, int(round(start_ms / 5.0 - 1.0))))
    clip_f1 = min(cap.n_frames, max(clip_f0 + 1, int(round(end_ms / 5.0 - 1.0))))
    act_score = cap.pressed_5ms[clip_f0:clip_f1].sum(axis=1) * 4.0 + cap.contact_n_5ms[clip_f0:clip_f1].sum(axis=1) * 0.25
    best_rel_f = int(np.argmax(act_score)) if len(act_score) else 0
    preview_target_frame = max(0, min(n_video_frames - 1, int(round((best_rel_f * 5.0) / dt_video_ms))))

    resolved_audio = resolve_chart_audio_path(cap.slug, cap.chart, audio_path=audio_path)
    ffmpeg_exe = ffmpeg_io.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = prepare_synced_audio_wav(
            cap,
            Path(tmp_dir) / "audio.wav",
            start_ms=start_ms,
            end_ms=end_ms,
            audio_path=resolved_audio,
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{VIDEO_W}x{VIDEO_H}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for vi in range(n_video_frames):
                t_ms = start_ms + vi * dt_video_ms
                # Frame f records post-step state at t_ms = (f + 1) * 5 ms
                pos_f = max(0.0, min(float(cap.n_frames - 1), t_ms / 5.0 - 1.0))
                f0 = min(cap.n_frames - 1, max(0, int(math.floor(pos_f))))
                f1 = min(cap.n_frames - 1, f0 + 1)
                alpha = max(0.0, min(1.0, pos_f - f0))

                # Smooth linear interpolation of hinge/slide MuJoCo qpos at 60 fps
                rdata.qpos[:] = (1.0 - alpha) * cap.qpos_5ms[f0] + alpha * cap.qpos_5ms[f1]
                mujoco.mj_forward(rmodel, rdata)

                f_near = f0 if alpha < 0.5 else f1
                pressed_now = cap.pressed_5ms[f_near]
                key_norm_now = (1.0 - alpha) * cap.key_norm_5ms[f0] + alpha * cap.key_norm_5ms[f1]
                contact_now = np.maximum(cap.contact_n_5ms[f0], cap.contact_n_5ms[f1])

                for k in range(4):
                    is_dn = bool(pressed_now[k]) or float(key_norm_now[k]) >= 0.45
                    rmodel.geom_rgba[key_geom_ids[k]] = act_rgba[k] if is_dn else rest_rgba[k]
                    rmodel.geom_rgba[tip_geom_ids[k]] = act_rgba[k] if is_dn else rest_rgba[k]

                mj_renderer.update_scene(rdata, camera=cam)
                rgb_3d = mj_renderer.render()

                frame_im = _render_frame(
                    base_canvas,
                    rgb_3d,
                    cap,
                    fonts,
                    t_ms=t_ms,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    note_starts_ms=note_starts_ms,
                    note_ends_ms=note_ends_ms,
                    note_lanes=note_lanes,
                    note_is_ln=note_is_ln,
                    v_px_per_ms=v_px_per_ms,
                    pressed_now=pressed_now,
                    key_norm_now=key_norm_now,
                    contact_now=contact_now,
                    osc_win_ms=osc_win_ms,
                    max_ln_dur_ms=max_ln_dur_ms,
                )
                if preview_png is not None and vi == preview_target_frame:
                    preview_png.parent.mkdir(parents=True, exist_ok=True)
                    frame_im.save(preview_png)

                proc.stdin.write(np.asarray(frame_im, dtype=np.uint8).tobytes())

            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_bytes.decode('utf8', errors='ignore')}")
        finally:
            mj_renderer.close()
            if proc.poll() is None:
                proc.kill()

    size_bytes = out_mp4.stat().st_size
    return dict(
        slug=cap.slug,
        out_mp4=str(out_mp4),
        preview_png=str(preview_png) if preview_png is not None else None,
        start_s=round(start_ms / 1000.0, 3),
        end_s=round(end_ms / 1000.0, 3),
        duration_s=round((end_ms - start_ms) / 1000.0, 3),
        fps=int(fps),
        frames=int(n_video_frames),
        resolution=[VIDEO_W, VIDEO_H],
        size_bytes=int(size_bytes),
        size_mb=round(size_bytes / (1024.0 * 1024.0), 3),
        manc_3d_acc_pct=round(cap.score_full["combined_lazer_acc"] * 100.0, 2),
        manc_3d_exact_pct=round(cap.score_full["exact_keys"] * 100.0, 2),
        manc_3d_ln_cov_pct=round(float(cap.score_full.get("ln_hold_coverage") or 0.0) * 100.0, 2),
        manc_3d_conc_ln_pct=round(float(cap.score_full.get("concurrent_ln_retention") or 0.0) * 100.0, 2),
        manc_3d_ln_tail_ms=cap.score_full.get("ln_tail_median_ms"),
        manc_3d_max_combo=int(cap.score_full.get("max_combo", 0)),
        manc_3d_misses=int(cap.score_full["misses"]),
        audio_source=str(resolved_audio) if resolved_audio is not None else "synthesized",
        wall_s=round(time.perf_counter() - t_wall0, 2),
    )


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    # Standalone CLI defaults to CPU-only so rendering never claims GPU VRAM
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

    parser = argparse.ArgumentParser(
        description="3D MuJoCo NeuroMechFly v2 + 4K osu!mania Split-Screen Replay Renderer (CPU-only)"
    )
    parser.add_argument(
        "--map",
        type=str,
        default=None,
        help="Pool slug (e.g. 05_fd_another) or path to a 4K .osu file. Omit with --showcase to render the FREEDOM DiVE showcase MP4.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_NPZ,
        help="Trained Level 5 v2 weights NPZ (default: results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz).",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Optional override path to song audio (.mp3/.ogg/.wav). Defaults to runs/osu-user-maps/audio/<slug>.{mp3,ogg,wav}.",
    )
    parser.add_argument("--scroll-speed", type=float, default=SCROLL_SPEED, help="Scroll speed S (default: 28.0).")
    parser.add_argument("--start-s", type=float, default=None, help="Clip start time in seconds (default: auto action-packed window).")
    parser.add_argument("--duration-s", type=float, default=45.0, help="Clip duration in seconds (default: 45.0).")
    parser.add_argument("--full", action="store_true", help="Render the entire song from 0s to end.")
    parser.add_argument("--fps", type=int, default=VIDEO_FPS, help="Output video framerate (default: 60).")
    parser.add_argument("--out", type=Path, default=None, help="Output .mp4 path (default: runs/replays/<slug>_manc3d.mp4).")
    parser.add_argument("--preview", type=Path, default=None, help="Optional preview .png path.")
    parser.add_argument("--showcase", action="store_true", help="Render the FREEDOM DiVE 45s showcase MP4 + preview PNG in runs/replays/.")
    args = parser.parse_args(argv)

    if args.showcase or args.map is None:
        OUT_REPLAYS_DIR.mkdir(parents=True, exist_ok=True)
        results = []
        for slug, mp4_name, png_name in DEFAULT_SHOWCASE_MAPS:
            print(f"[Replay] Capturing closed-loop MANC v1.2.3 + 3D MuJoCo replay for {slug}...", flush=True)
            cap = capture_manc_3d_replay(slug, weights_path=args.weights, scroll_speed=args.scroll_speed)
            out_mp4 = args.out if args.out is not None else (OUT_REPLAYS_DIR / mp4_name)
            out_png = args.preview if args.preview is not None else (OUT_REPLAYS_DIR / png_name)
            print(
                f"  {slug}: full acc={cap.score_full['combined_lazer_acc']*100:.2f}% "
                f"exact={cap.score_full['exact_keys']*100:.2f}% "
                f"ln_cov={float(cap.score_full.get('ln_hold_coverage') or 0.0)*100:.1f}% "
                f"max_combo={cap.score_full.get('max_combo', 0)} "
                f"misses={cap.score_full['misses']} ({cap.duration_ms/1000:.1f}s) -> rendering MP4...",
                flush=True,
            )
            info = render_replay_video(
                cap,
                out_mp4,
                preview_png=out_png,
                audio_path=args.audio,
                start_s=args.start_s,
                duration_s=args.duration_s,
                full=args.full,
                fps=args.fps,
            )
            results.append(info)
            print(f"  Done: {info['out_mp4']} ({info['size_mb']} MB, {info['duration_s']}s @ {info['fps']}fps, wall={info['wall_s']}s)", flush=True)
        print(json.dumps(results, indent=2))
        return 0

    cap = capture_manc_3d_replay(args.map, weights_path=args.weights, scroll_speed=args.scroll_speed)
    out_mp4 = args.out if args.out is not None else (OUT_REPLAYS_DIR / f"{cap.slug}_manc3d.mp4")
    out_png = args.preview if args.preview is not None else (OUT_REPLAYS_DIR / f"{cap.slug}_preview.png")
    info = render_replay_video(
        cap,
        out_mp4,
        preview_png=out_png,
        audio_path=args.audio,
        start_s=args.start_s,
        duration_s=args.duration_s,
        full=args.full,
        fps=args.fps,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
