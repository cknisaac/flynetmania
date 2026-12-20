"""Production `.osu` 4K Fly-vs-Human Arena + Multi-Scroll-Speed (`20-30`) + All-Note-Types RTX 3080 `FlyVis` Pipeline (`osu-arena-001`).

Ingests any real osu!mania 4K (`CircleSize == 4`) `.osu` beatmap (tap notes, simultaneous
2/3/4-key chords, and Long Notes `type & 128`) as well as synthetic curriculum/benchmark
charts, renders causal `416 x 416` `200 Hz` (`5 ms`) movies at configurable osu!mania scroll
speed (`approach_ms = 13720.0 / scroll_speed`), encodes bilateral visual streams on RTX 3080
(`BiologicalLanesGPU` + `BilateralOpticsGPU` -> `kc_l [T, 147], kc_r [T, 148], dn4 [T, 4]`),
synthesizes strictly causal `JO-A/B` audio from `[TimingPoints]` only, and runs/trains the
100% conductance-based (`COBA`) Level 5 v2 biological brain on 1D VNC or 1,394-neuron
`MANC v1.2.3` + 3D MuJoCo (`MancEmbodiedBody`).

Exact 4K Column-to-Key Mapping (matching `behavior/lanes.py` & `synapses/bio_lanes_study.py`):
  - Screen Lane 0 (`x in [0, 128)` px)   -> `"J"` -> physical key index `2` (`DNp42_L` / L1)
  - Screen Lane 1 (`x in [128, 256)` px) -> `"D"` -> physical key index `0` (`DNg13_L` / L2)
  - Screen Lane 2 (`x in [256, 384)` px) -> `"K"` -> physical key index `3` (`DNa03_R` / R1)
  - Screen Lane 3 (`x in [384, 512]` px) -> `"F"` -> physical key index `1` (`DNa02_R` / R2)
  `LANE_TO_KEY = KEYS = (2, 0, 3, 1)`, `LANE_NAMES = ("J", "D", "K", "F")`,
  `KEY_LABELS = ("D", "F", "J", "K")`.

CLI Usage:
  Practice on a pool of `.osu` maps:
    python -m synapses.osu_mania_fly_arena --practice map1.osu map2.osu ... --scroll-speed 25 --out weights.npz
  Play an unseen `.osu` map:
    python -m synapses.osu_mania_fly_arena --play unseen.osu --scroll-speed 25 --weights weights.npz [--manc-3d]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterable

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS
from behavior.lanes import KEYS, Raster
from behavior.screens import packed, sha, write
from vision.bilateral_connectome import BilateralOpticsGPU, DN_ORDER, load_weights
from .bio_fly_bilateral import LEFT_MBON_TO_DN, RIGHT_MBON_TAU_CONS_S, RIGHT_MBON_W_SLOW_MIX
from .bio_lanes_streams import BiologicalLanesGPU
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    KC_Q_SFA,
    SPIKING_VPN_PARAMS,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
)
from .deep_mb_biochem import MOLECULAR_PARAMS
from .jon_audio import SAMPLE_RATE
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms
from .level5_cx_pfl3_steering import make_epg_heading_bump, make_fc2_goal_drive
from .level5_embodied_closed_loop import (
    SF_VD_LAL,
    SF_VD_M20,
    SF_V_MAX_ALL,
    SF_V_MIN_ALL,
    SF_VS_LAL,
    SF_VS_M20,
    SI_ANY_DN_CD,
    SI_AUD_SP_TOT,
    SI_KC_SP_A,
    SI_KC_SP_G,
    _coba_vnc_5ms_1d_step,
    _init_weights_and_homeo,
)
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
)
from .level5_v2_shaping_training import REGIME_A_SHAPING_SCHEDULE, _judge_shaping
from .level5_v2_spaced_training import (
    STATE_NAMES,
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
)
from .level5_v2_unified import (
    CX_CONNECTOME_NPZ,
    DEFAULT_V2_UNIFIED_CFG,
    N_V2_SCALARS_F,
    N_V2_SCALARS_I,
    SF_CGMP_ACC,
    SF_DA_PAM_ACC,
    SF_DA_PPL1_ACC,
    SF_DPM_5HT_ACC_L,
    SF_DPM_5HT_ACC_R,
    _v2_brain_frame_forward_5ms,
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
from .vnc_motor import verify_switch_events


# ---------------------------------------------------------------------------
# Constants & Canonical Mapping
# ---------------------------------------------------------------------------

LANE_TO_KEY: tuple[int, int, int, int] = tuple(KEYS)  # (2, 0, 3, 1)
KEY_TO_LANE: tuple[int, int, int, int] = (1, 3, 0, 2)
LANE_NAMES: tuple[str, str, str, str] = ("J", "D", "K", "F")  # screen left -> right
KEY_LABELS: tuple[str, str, str, str] = ("D", "F", "J", "K")  # internal key 0..3

OD9_WINDOWS: tuple[float, ...] = tuple(float(w) for w in WINDOWS)
OD9_WINDOWS_5: np.ndarray = np.asarray(WINDOWS[:5], dtype=np.float64)
OD9_UTILITY_6: np.ndarray = np.asarray(UTILITY, dtype=np.float64)
LAZER_WEIGHTS: np.ndarray = np.array([305.0, 300.0, 200.0, 100.0, 50.0, 0.0], dtype=np.float64)
JUDGMENT_NAMES: tuple[str, ...] = ("MAX", "300", "200", "100", "50", "Miss")

LN_TAIL_LENIENCY: float = 1.5
LN_TAIL_WINDOWS: tuple[float, ...] = tuple(LN_TAIL_LENIENCY * w for w in OD9_WINDOWS)

MIN_SCROLL_SPEED: float = 15.0
MAX_SCROLL_SPEED: float = 35.0
ANCHOR_SCROLL_SPEEDS: tuple[float, float, float] = (20.0, 25.0, 30.0)
INTERP_SCROLL_SPEEDS: tuple[float, ...] = (20.0, 22.0, 25.0, 27.0, 30.0)
NPS_BENCH_LEVELS: tuple[int, ...] = (3, 6, 9, 12, 16)

FRAME_SIZE: int = 416
LANE_WIDTH: int = 104
HIT_Y: float = 272.0
DT_MS: int = 5
BATCH_GPU: int = 32

RUNS_ROOT = Path("runs/osu-arena-001")
OUT_DIR = Path("results/osu-arena-001")
MULTISCALE_WEIGHTS_NPZ = OUT_DIR / "multiscale_fly_weights.npz"
PRACTICED_WEIGHTS_NPZ = RUNS_ROOT / "practiced_fly_weights.npz"

# Phasic-tonic visual VPN adaptation (g_vpn_ad < 1.0): preserves sharp tap onsets AND
# sustained LN body plateaus while staying strictly 0.0 on blank grey background.
OSU_ARENA_CFG: dict = dict(
    DEFAULT_V2_UNIFIED_CFG,
    g_vpn_ad=0.78,
)

# 9-Pass Interleaved Multi-Scale 3-Stage Shaping Schedule (3 passes per anchor speed 20, 25, 30)
MULTISCALE_SHAPING_SCHEDULE: dict = {
    "name": "osu_arena_9pass_multiscale",
    "anchor_speeds": list(ANCHOR_SCROLL_SPEEDS),
    "stages": [
        {
            "name": "stage1_hit_first",
            "label": "Stage 1: Hit Notes First",
            "windows_5": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][0]["windows_5"]),
            "utility_6": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][0]["utility_6"]),
            "passes": [
                {"chart_idx": 0, "scroll_speed": 20.0, "rate": 12.0, "omission_drive": 0.22, "miss_drive": 0.40,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 1, "scroll_speed": 25.0, "rate": 10.5, "omission_drive": 0.24, "miss_drive": 0.42,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 2, "scroll_speed": 30.0, "rate": 9.0, "omission_drive": 0.26, "miss_drive": 0.44,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage2_tighten_timing",
            "label": "Stage 2: Tighten Timing",
            "windows_5": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][1]["windows_5"]),
            "utility_6": tuple(float(x) for x in REGIME_A_SHAPING_SCHEDULE["stages"][1]["utility_6"]),
            "passes": [
                {"chart_idx": 1, "scroll_speed": 20.0, "rate": 7.5, "omission_drive": 0.32, "miss_drive": 0.46,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 2, "scroll_speed": 25.0, "rate": 6.2, "omission_drive": 0.36, "miss_drive": 0.48,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 0, "scroll_speed": 30.0, "rate": 5.0, "omission_drive": 0.42, "miss_drive": 0.52,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
        {
            "name": "stage3_od9_polish",
            "label": "Stage 3: OD9 Precision Polish",
            "windows_5": tuple(float(x) for x in WINDOWS[:5]),
            "utility_6": tuple(float(x) for x in UTILITY),
            "passes": [
                {"chart_idx": 2, "scroll_speed": 20.0, "rate": 4.0, "omission_drive": 0.46, "miss_drive": 0.54,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 0, "scroll_speed": 25.0, "rate": 3.2, "omission_drive": 0.50, "miss_drive": 0.55,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
                {"chart_idx": 1, "scroll_speed": 30.0, "rate": 2.5, "omission_drive": 0.52, "miss_drive": 0.55,
                 "rest": {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}},
            ],
        },
    ],
}


# ---------------------------------------------------------------------------
# 1. `.osu` 4K Parser, Writer & Synthetic Chart Generator
# ---------------------------------------------------------------------------

def osu_x_to_lane(x: float) -> int:
    """Map osu!mania x-coordinate [0, 512] to 4K lane index 0..3."""
    return min(3, max(0, int(math.floor(float(x) * 4.0 / 512.0))))


def lane_to_osu_x(lane: int) -> int:
    """Canonical osu!mania x-coordinate center for 4K lane 0..3."""
    if not (0 <= lane < 4):
        raise ValueError(f"Lane must be in 0..3, got {lane}")
    return 64 + 128 * int(lane)


@dataclass(frozen=True)
class TimingPoint:
    time_ms: float
    beat_length_ms: float
    meter: int = 4
    uninherited: bool = True


@dataclass(frozen=True)
class OsuNote:
    lane: int      # 0..3 (screen left->right: J, D, K, F)
    key: int       # KEYS[lane] -> physical switch index 0..3 (D, F, J, K)
    start_ms: float
    end_ms: float
    is_ln: bool


@dataclass(frozen=True)
class OsuChart:
    title: str
    artist: str
    creator: str
    version: str
    circle_size: float
    overall_difficulty: float
    timing_points: tuple[TimingPoint, ...]
    notes: tuple[OsuNote, ...]
    duration_ms: int
    source_path: str | None = None

    @property
    def bpm(self) -> float:
        for tp in self.timing_points:
            if tp.uninherited and tp.beat_length_ms > 0.0:
                return 60000.0 / tp.beat_length_ms
        return 120.0

    @property
    def lead_in_ms(self) -> int:
        if not self.notes:
            return 0
        min_ms = min(n.start_ms for n in self.notes)
        if min_ms >= 1000.0:
            return 0
        return int(math.ceil((1000.0 - min_ms) / 5.0)) * 5

    def aligned_targets_and_lns(self) -> tuple[list[np.ndarray], list[np.ndarray], int, int]:
        """Return 5ms-grid `(targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms)`."""
        lead = self.lead_in_ms
        t_lists: list[list[int]] = [[] for _ in range(4)]
        ln_lists: list[list[tuple[int, int]]] = [[] for _ in range(4)]
        for note in self.notes:
            t_start = max(5, int(round((note.start_ms + lead) / 5.0)) * 5)
            t_lists[note.key].append(t_start)
            if note.is_ln:
                t_end = max(t_start + 50, int(round((note.end_ms + lead) / 5.0)) * 5)
                ln_lists[note.key].append((t_start, t_end))
        targets = [np.asarray(t, dtype=np.int64) for t in t_lists]
        lns = [
            np.asarray(ln, dtype=np.int64).reshape(-1, 2) if ln else np.zeros((0, 2), dtype=np.int64)
            for ln in ln_lists
        ]
        max_end = max((n.end_ms for n in self.notes), default=0.0) + lead
        total_ms = max(self.duration_ms + lead, int(math.ceil((max_end + 800.0) / 5.0)) * 5)
        return targets, lns, int(total_ms), int(lead)

    def digest(self) -> str:
        payload = {
            "circle_size": round(float(self.circle_size), 4),
            "overall_difficulty": round(float(self.overall_difficulty), 4),
            "duration_ms": int(self.duration_ms),
            "timing_points": [
                [round(tp.time_ms, 3), round(tp.beat_length_ms, 6), int(tp.meter), bool(tp.uninherited)]
                for tp in self.timing_points
            ],
            "notes": [
                [int(n.lane), round(n.start_ms, 3), round(n.end_ms, 3), bool(n.is_ln)]
                for n in self.notes
            ],
        }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf8")).hexdigest()


def parse_osu_4k_text(text: str, *, source_path: str | None = None) -> OsuChart:
    """Parse osu!mania v14 `.osu` 4K beatmap text into an `OsuChart`."""
    section = ""
    general: dict[str, str] = {}
    metadata: dict[str, str] = {}
    difficulty: dict[str, str] = {}
    timing_points: list[TimingPoint] = []
    notes: list[OsuNote] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue

        if section in ("General", "Metadata", "Difficulty"):
            if ":" in line:
                k, v = line.split(":", 1)
                target_dict = {"General": general, "Metadata": metadata, "Difficulty": difficulty}[section]
                target_dict[k.strip()] = v.strip()
        elif section == "TimingPoints":
            parts = line.split(",")
            if len(parts) >= 2:
                tp_time = float(parts[0])
                beat_len = float(parts[1])
                meter = int(float(parts[2])) if len(parts) >= 3 and parts[2] else 4
                uninh = bool(int(parts[6])) if len(parts) >= 7 and parts[6] != "" else (beat_len > 0.0)
                timing_points.append(TimingPoint(tp_time, beat_len, max(1, meter), uninh))
        elif section == "HitObjects":
            parts = line.split(",")
            if len(parts) < 4:
                continue
            x = float(parts[0])
            t_start = float(parts[2])
            obj_type = int(parts[3])
            lane = osu_x_to_lane(x)
            key = LANE_TO_KEY[lane]
            is_ln = bool(obj_type & 128)
            t_end = t_start
            if is_ln and len(parts) >= 6 and parts[5]:
                end_token = parts[5].split(":", 1)[0].strip()
                if end_token:
                    t_end = max(t_start + 1.0, float(end_token))
                else:
                    is_ln = False
            notes.append(OsuNote(lane=lane, key=key, start_ms=t_start, end_ms=t_end, is_ln=is_ln))

    if "Mode" in general and int(float(general["Mode"])) != 3:
        raise ValueError(f"Expected osu!mania Mode=3, got Mode={general['Mode']}")

    cs = float(difficulty.get("CircleSize", "4"))
    if abs(cs - 4.0) > 1e-6:
        raise ValueError(f"Expected 4K beatmap (CircleSize==4), got CircleSize={cs}")
    od = float(difficulty.get("OverallDifficulty", "9"))

    if not notes:
        raise ValueError("Beatmap contains zero hit objects")

    notes.sort(key=lambda n: (n.start_ms, n.lane))
    timing_points.sort(key=lambda tp: tp.time_ms)
    if not any(tp.uninherited and tp.beat_length_ms > 0.0 for tp in timing_points):
        timing_points.insert(0, TimingPoint(0.0, 500.0, 4, True))

    max_end = max(n.end_ms for n in notes)
    duration_ms = int(math.ceil((max_end + 800.0) / 5.0)) * 5

    return OsuChart(
        title=metadata.get("Title", "Untitled"),
        artist=metadata.get("Artist", "Unknown"),
        creator=metadata.get("Creator", "osu-arena-001"),
        version=metadata.get("Version", "4K"),
        circle_size=cs,
        overall_difficulty=od,
        timing_points=tuple(timing_points),
        notes=tuple(notes),
        duration_ms=duration_ms,
        source_path=source_path,
    )


def parse_osu_4k(source: str | Path) -> OsuChart:
    """Load and parse a real `.osu` 4K file path (or raw `.osu` text if multiline)."""
    if isinstance(source, Path):
        return parse_osu_4k_text(source.read_text(encoding="utf8"), source_path=str(source))
    s = str(source)
    if "\n" not in s and "\r" not in s:
        p = Path(s)
        return parse_osu_4k_text(p.read_text(encoding="utf8"), source_path=str(p))
    return parse_osu_4k_text(s)


def write_osu_4k(chart: OsuChart, path: Path) -> Path:
    """Serialize an `OsuChart` to valid osu!mania v14 `.osu` format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: virtual.wav",
        "AudioLeadIn: 0",
        "Mode: 3",
        "",
        "[Metadata]",
        f"Title:{chart.title}",
        f"Artist:{chart.artist}",
        f"Creator:{chart.creator}",
        f"Version:{chart.version}",
        "",
        "[Difficulty]",
        "HPDrainRate:8",
        "CircleSize:4",
        f"OverallDifficulty:{chart.overall_difficulty:g}",
        "ApproachRate:9",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
    ]
    for tp in chart.timing_points:
        t_str = f"{tp.time_ms:.0f}" if abs(tp.time_ms - round(tp.time_ms)) < 1e-4 else f"{tp.time_ms:.3f}"
        bl_str = f"{tp.beat_length_ms:.6g}"
        lines.append(f"{t_str},{bl_str},{tp.meter},2,1,70,{1 if tp.uninherited else 0},0")

    lines.extend(["", "[HitObjects]"])
    for n in chart.notes:
        x = lane_to_osu_x(n.lane)
        ts = int(round(n.start_ms))
        if n.is_ln:
            te = int(round(n.end_ms))
            lines.append(f"{x},192,{ts},128,0,{te}:0:0:0:0:")
        else:
            lines.append(f"{x},192,{ts},1,0,0:0:0:0:")

    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def make_synthetic_4k_chart(
    *,
    seed: int,
    mode: str = "mixed",
    duration_s: float = 45.0,
    bpm: float = 140.0,
    nps: float | None = None,
    title: str | None = None,
    overall_difficulty: float = 9.0,
) -> OsuChart:
    """Generate a deterministic, playable 4K synthetic chart covering all note types.

    Modes:
      - `"mixed"`: singles + dense streams/jacks + 2/3/4-key chords + LNs (`200-600 ms`)
      - `"singles"`: single tap notes only
      - `"streams"`: high-speed 16th-note streams and jacks
      - `"chords_2"`: simultaneous 2-key chords
      - `"chords_34"`: simultaneous 3-key hands and 4-key quads
      - `"long_notes"`: Long Notes (`200-600 ms` holds)
      - `"nps"`: fixed-rate stream/jack chart hitting target `nps` (`3..16` NPS)
    """
    rng = np.random.default_rng(int(seed))
    beat_ms = 60000.0 / float(bpm)
    start_offset_ms = 1200.0
    end_limit_ms = float(duration_s) * 1000.0 - 1200.0
    tp = (TimingPoint(time_ms=start_offset_ms, beat_length_ms=beat_ms, meter=4, uninherited=True),)

    free_at = np.full(4, start_offset_ms, dtype=np.float64)
    notes: list[OsuNote] = []

    def _add_onset(t_ms: float, n_keys: int, ln_prob: float) -> None:
        t_q = float(int(round(t_ms / 5.0)) * 5)
        avail = np.flatnonzero(free_at <= t_q + 1e-6)
        if len(avail) == 0:
            return
        k_take = min(n_keys, len(avail))
        chosen = sorted(int(x) for x in rng.choice(avail, size=k_take, replace=False))
        for ln in chosen:
            is_ln = bool(rng.random() < ln_prob)
            if is_ln:
                dur = float(int(rng.integers(40, 121)) * 5)  # 200..600 ms on 5ms grid
                t_end = min(t_q + dur, end_limit_ms + 400.0)
                if t_end - t_q >= 180.0:
                    notes.append(OsuNote(lane=ln, key=LANE_TO_KEY[ln], start_ms=t_q, end_ms=t_end, is_ln=True))
                    free_at[ln] = t_end + 110.0
                else:
                    notes.append(OsuNote(lane=ln, key=LANE_TO_KEY[ln], start_ms=t_q, end_ms=t_q, is_ln=False))
                    free_at[ln] = t_q + 110.0
            else:
                notes.append(OsuNote(lane=ln, key=LANE_TO_KEY[ln], start_ms=t_q, end_ms=t_q, is_ln=False))
                gap = 120.0 if mode in ("nps", "streams") else 135.0
                free_at[ln] = t_q + gap

    if mode == "nps":
        target_nps = float(nps if nps is not None else 6.0)
        step_ms = 1000.0 / target_nps
        t_cur = start_offset_ms
        last_lane = -1
        while t_cur <= end_limit_ms:
            t_q = float(int(round(t_cur / 5.0)) * 5)
            avail = np.flatnonzero(free_at <= t_q + 1e-6)
            if len(avail) > 0:
                if len(avail) > 1 and last_lane in avail and rng.random() < 0.75:
                    cand = avail[avail != last_lane]
                    ln = int(rng.choice(cand))
                else:
                    ln = int(rng.choice(avail))
                notes.append(OsuNote(lane=ln, key=LANE_TO_KEY[ln], start_ms=t_q, end_ms=t_q, is_ln=False))
                free_at[ln] = t_q + max(110.0, min(140.0, 2.0 * step_ms))
                last_lane = ln
            t_cur += step_ms
    elif mode == "singles":
        t_cur = start_offset_ms
        while t_cur <= end_limit_ms:
            _add_onset(t_cur, 1, 0.0)
            t_cur += float(rng.choice([0.5, 0.75, 1.0, 1.0])) * beat_ms
    elif mode == "chords_2":
        t_cur = start_offset_ms
        while t_cur <= end_limit_ms:
            _add_onset(t_cur, 2, 0.0)
            t_cur += float(rng.choice([0.75, 1.0, 1.25])) * beat_ms
    elif mode == "chords_34":
        t_cur = start_offset_ms
        while t_cur <= end_limit_ms:
            nk = 4 if rng.random() < 0.4 else 3
            _add_onset(t_cur, nk, 0.0)
            t_cur += float(rng.choice([1.0, 1.25, 1.5])) * beat_ms
    elif mode == "long_notes":
        t_cur = start_offset_ms
        while t_cur <= end_limit_ms - 500.0:
            nk = 2 if rng.random() < 0.2 else 1
            _add_onset(t_cur, nk, 1.0)
            t_cur += float(rng.choice([1.0, 1.25, 1.5])) * beat_ms
    elif mode == "streams":
        t_cur = start_offset_ms
        step16 = max(65.0, beat_ms * 0.25)
        while t_cur <= end_limit_ms:
            burst = int(rng.integers(4, 9))
            for _ in range(burst):
                if t_cur > end_limit_ms:
                    break
                _add_onset(t_cur, 1, 0.0)
                t_cur += step16
            t_cur += beat_ms * 0.5
    elif mode == "mixed":
        t_cur = start_offset_ms
        step16 = max(75.0, beat_ms * 0.25)
        while t_cur <= end_limit_ms:
            r = float(rng.random())
            if r < 0.22:
                # 4-8 note stream burst
                burst = int(rng.integers(4, 7))
                for _ in range(burst):
                    if t_cur > end_limit_ms:
                        break
                    _add_onset(t_cur, 1, 0.0)
                    t_cur += step16
                t_cur += beat_ms * 0.5
            elif r < 0.46:
                # Long note (single or chord)
                _add_onset(t_cur, 2 if rng.random() < 0.25 else 1, 1.0)
                t_cur += float(rng.choice([1.0, 1.5])) * beat_ms
            elif r < 0.68:
                # 2-key chord
                _add_onset(t_cur, 2, 0.0)
                t_cur += float(rng.choice([0.5, 0.75, 1.0])) * beat_ms
            elif r < 0.80:
                # 3-key or 4-key hand/quad
                _add_onset(t_cur, 4 if rng.random() < 0.35 else 3, 0.0)
                t_cur += float(rng.choice([1.0, 1.25])) * beat_ms
            else:
                # Singles
                _add_onset(t_cur, 1, 0.0)
                t_cur += float(rng.choice([0.5, 0.75, 1.0])) * beat_ms
    else:
        raise ValueError(f"Unknown synthetic chart mode {mode!r}")

    notes.sort(key=lambda n: (n.start_ms, n.lane))
    dur_ms = int(math.ceil((max(n.end_ms for n in notes) + 800.0) / 5.0)) * 5
    return OsuChart(
        title=title or f"Synthetic 4K ({mode})",
        artist="RhythmSwarm",
        creator="osu-arena-001",
        version=f"4K_{mode}",
        circle_size=4.0,
        overall_difficulty=float(overall_difficulty),
        timing_points=tp,
        notes=tuple(notes),
        duration_ms=dur_ms,
    )


def synthesize_chart_audio_1ms(
    chart: OsuChart,
    duration_ms: int,
    *,
    lead_in_ms: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize strictly causal 6-band 1 ms JO-A/B audio from `[TimingPoints]` ONLY (zero HitObjects)."""
    rng = np.random.default_rng(int(seed))
    n_samples = int(duration_ms) * (SAMPLE_RATE // 1000)
    out = np.zeros(n_samples, dtype=np.float64)

    uninh = [tp for tp in chart.timing_points if tp.uninherited and tp.beat_length_ms > 0.0]
    if not uninh:
        uninh = [TimingPoint(0.0, 500.0, 4, True)]

    for idx, tp in enumerate(uninh):
        t_start = max(0.0, tp.time_ms + float(lead_in_ms))
        t_end = (uninh[idx + 1].time_ms + float(lead_in_ms)) if idx + 1 < len(uninh) else float(duration_ms)
        sub_ms = max(40.0, tp.beat_length_ms / 4.0)  # 16th-note / 4-subdivision grid
        beat_idx = 0
        t = t_start
        while t < t_end - 10.0:
            t_i = int(round(t))
            if 0 <= t_i < duration_ms:
                size = min(int(0.085 * SAMPLE_RATE), n_samples - t_i * 8)
                if size > 0:
                    u = np.arange(size) / SAMPLE_RATE
                    noise = rng.standard_normal(size)
                    if beat_idx % (4 * max(1, tp.meter)) == 0:
                        sound = np.sin(2.0 * np.pi * (160.0 * u + 38.0 * (1.0 - np.exp(-u / 0.018))))
                        sound *= np.exp(-u / 0.035)
                    elif beat_idx % 4 == 0:
                        sound = 0.65 * noise * np.exp(-u / 0.014) + 0.25 * np.sin(2.0 * np.pi * 310.0 * u) * np.exp(-u / 0.025)
                    elif beat_idx % 2 == 0:
                        sound = 0.28 * noise * np.exp(-u / 0.008)
                    else:
                        sound = np.zeros(size, dtype=np.float64)
                    if beat_idx % 2 == 0:
                        sound *= np.minimum(u / 0.001, 1.0)
                        out[t_i * 8 : t_i * 8 + size] += sound
            beat_idx += 1
            t += sub_ms

    pcm = np.clip(out, -1.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(compute_auditory_6band_1ms(pcm), dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Exact osu!mania OD9 Tap + Long Note Scorer
# ---------------------------------------------------------------------------

def _judge_window(abs_dt: float, windows: tuple[float, ...]) -> int:
    for i, bound in enumerate(windows[:5]):
        if abs_dt <= bound:
            return i
    return 5


def score_osu_4k(
    chart: OsuChart,
    downs_per_key: Iterable[np.ndarray],
    ups_per_key: Iterable[np.ndarray] | None = None,
    *,
    lead_in_ms: int = 0,
    rotate: bool = False,
    meta_rates: dict | None = None,
) -> dict:
    """Exact osu!mania OD9 Tap + Long Note scorer + 2/3/4-key chord & rotated controls."""
    raw_d = [np.asarray(d, dtype=np.float64) - float(lead_in_ms) for d in downs_per_key]
    if ups_per_key is None:
        raw_u = [d + 40.0 for d in raw_d]
    else:
        raw_u = [np.asarray(u, dtype=np.float64) - float(lead_in_ms) for u in ups_per_key]

    if rotate:
        downs = [raw_d[(k - 1) % 4] for k in range(4)]
        ups = [raw_u[(k - 1) % 4] for k in range(4)]
    else:
        downs = raw_d
        ups = raw_u

    notes_by_key: list[list[OsuNote]] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)

    tap_j = np.zeros(6, dtype=np.int64)
    ln_head_j = np.zeros(6, dtype=np.int64)
    ln_tail_j = np.zeros(6, dtype=np.int64)
    ln_coverages: list[float] = []
    hit_offsets: list[float] = []
    tail_offsets: list[float] = []
    all_utilities: list[float] = []
    first_great_hits = 0
    first_hits = 0
    total_excess = 0
    key_first_great: list[dict[int, bool]] = [{} for _ in range(4)]

    for k in range(4):
        kn = notes_by_key[k]
        dk = downs[k]
        uk = ups[k]
        if len(kn) == 0:
            continue

        # Excess press audit per cell
        starts = np.asarray([n.start_ms for n in kn], dtype=np.float64)
        if len(dk) > 0:
            if len(starts) > 1:
                mids = starts[:-1] + starts[1:]
                cell = np.searchsorted(mids, 2.0 * dk, side="left")
            else:
                cell = np.zeros(len(dk), dtype=np.int64)
            cnt = np.bincount(cell, minlength=len(kn))
            total_excess += int(np.maximum(cnt - 1, 0).sum())
            first_down_for_cell = np.full(len(kn), -1.0, dtype=np.float64)
            used = cnt > 0
            first_down_for_cell[used] = dk[(np.cumsum(cnt) - cnt)[used]]
        else:
            first_down_for_cell = np.full(len(kn), -1.0, dtype=np.float64)

        d_ptr = 0
        for ni, note in enumerate(kn):
            t_s = note.start_ms
            while d_ptr < len(dk) and dk[d_ptr] < t_s - OD9_WINDOWS[5]:
                d_ptr += 1

            matched_idx = -1
            if d_ptr < len(dk) and dk[d_ptr] <= t_s + OD9_WINDOWS[4]:
                # Avoid stealing a hit that clearly belongs to an immediately following fast jack note
                if ni + 1 < len(kn):
                    t_next = kn[ni + 1].start_ms
                    if (t_next - t_s) < 250.0 and dk[d_ptr] > 0.5 * (t_s + t_next) and abs(dk[d_ptr] - t_next) < abs(dk[d_ptr] - t_s):
                        matched_idx = -1
                    else:
                        matched_idx = d_ptr
                        d_ptr += 1
                else:
                    matched_idx = d_ptr
                    d_ptr += 1

            if matched_idx >= 0:
                dt_h = float(dk[matched_idx] - t_s)
                res_h = _judge_window(abs(dt_h), OD9_WINDOWS)
                hit_offsets.append(dt_h)
                is_first = abs(dk[matched_idx] - first_down_for_cell[ni]) < 1e-6
                if is_first:
                    first_hits += 1
                    if res_h <= 1:
                        first_great_hits += 1
                        key_first_great[k][int(round(t_s))] = True
            else:
                res_h = 5

            all_utilities.append(float(UTILITY[res_h]))

            if note.is_ln:
                ln_head_j[res_h] += 1
                if res_h < 5 and matched_idx >= 0:
                    d_t = float(dk[matched_idx])
                    u_t = float(uk[matched_idx]) if matched_idx < len(uk) else float(chart.duration_ms)
                    dt_tail = u_t - note.end_ms
                    if u_t > d_t and abs(dt_tail) <= LN_TAIL_WINDOWS[4]:
                        res_t = _judge_window(abs(dt_tail), LN_TAIL_WINDOWS)
                        tail_offsets.append(dt_tail)
                    else:
                        res_t = 5
                    ov = max(0.0, min(note.end_ms, u_t) - max(note.start_ms, d_t))
                    ln_coverages.append(ov / max(note.end_ms - note.start_ms, 1.0))
                else:
                    res_t = 5
                    ln_coverages.append(0.0)
                ln_tail_j[res_t] += 1
                all_utilities.append(float(UTILITY[res_t]))
            else:
                tap_j[res_h] += 1

    # Onset-level exact-key & multi-key chord breakdown
    onset_groups: dict[int, set[int]] = {}
    for note in chart.notes:
        t_key = int(round(note.start_ms))
        onset_groups.setdefault(t_key, set()).add(note.key)
    onset_times = sorted(onset_groups.keys())

    exact_onsets = 0
    all_fg_onsets = 0
    ch_tot = ch_ex = ch_fg = 0
    ch2_tot = ch2_ex = 0
    ch34_tot = ch34_ex = 0

    for idx_o, t_ms in enumerate(onset_times):
        req_keys = onset_groups[t_ms]
        prev_gap = (t_ms - onset_times[idx_o - 1]) if idx_o > 0 else 1000.0
        next_gap = (onset_times[idx_o + 1] - t_ms) if idx_o + 1 < len(onset_times) else 1000.0
        local_gap = min(prev_gap, next_gap)
        tol = 60.0 if local_gap >= 125.0 else max(25.0, min(60.0, 0.48 * local_gap))
        pressed_keys = set()
        for k in range(4):
            dk = downs[k]
            if len(dk) and np.any(np.abs(dk - float(t_ms)) <= tol):
                pressed_keys.add(k)
        is_exact = pressed_keys == req_keys
        is_fg = all(key_first_great[k].get(t_ms, False) for k in req_keys)
        exact_onsets += int(is_exact)
        all_fg_onsets += int(is_fg)
        if len(req_keys) == 2:
            ch2_tot += 1
            ch2_ex += int(is_exact)
        if len(req_keys) >= 3:
            ch34_tot += 1
            ch34_ex += int(is_exact)
        if len(req_keys) >= 2:
            ch_tot += 1
            ch_ex += int(is_exact)
            ch_fg += int(is_fg)

    n_notes = len(chart.notes)
    n_taps = int(tap_j.sum())
    n_lns = int(ln_head_j.sum())
    combined_j = tap_j + ln_head_j + ln_tail_j
    head_j = tap_j + ln_head_j
    comb_tot = max(int(combined_j.sum()), 1)

    tap_acc = float(np.dot(tap_j, LAZER_WEIGHTS) / (305.0 * n_taps)) if n_taps > 0 else None
    ln_head_acc = float(np.dot(ln_head_j, LAZER_WEIGHTS) / (305.0 * n_lns)) if n_lns > 0 else None
    ln_tail_acc = float(np.dot(ln_tail_j, LAZER_WEIGHTS) / (305.0 * n_lns)) if n_lns > 0 else None
    combined_acc = float(np.dot(combined_j, LAZER_WEIGHTS) / (305.0 * comb_tot))
    head_acc = float(np.dot(head_j, LAZER_WEIGHTS) / (305.0 * max(n_notes, 1)))

    hold_durations = [
        uk[: len(dk)] - dk[: len(uk)]
        for dk, uk in zip(downs, ups)
        if len(dk) > 0 and len(uk) > 0
    ]
    all_holds = np.concatenate(hold_durations) if hold_durations else np.empty(0, dtype=np.float64)

    out = dict(
        notes=int(n_notes),
        taps=int(n_taps),
        lns=int(n_lns),
        onsets=int(len(onset_times)),
        chords=int(ch_tot),
        chords_2=int(ch2_tot),
        chords_34=int(ch34_tot),
        tap_lazer_acc=tap_acc,
        ln_head_acc=ln_head_acc,
        ln_tail_acc=ln_tail_acc,
        ln_hold_coverage=float(np.mean(ln_coverages)) if ln_coverages else None,
        combined_lazer_acc=combined_acc,
        lazer_acc=combined_acc,
        head_lazer_acc=head_acc,
        exact_keys=float(exact_onsets / max(len(onset_times), 1)),
        all_first_great=float(all_fg_onsets / max(len(onset_times), 1)),
        chord_exact_keys=float(ch_ex / ch_tot) if ch_tot > 0 else None,
        chord_all_first_great=float(ch_fg / ch_tot) if ch_tot > 0 else None,
        chord_2_exact=float(ch2_ex / ch2_tot) if ch2_tot > 0 else None,
        chord_34_exact=float(ch34_ex / ch34_tot) if ch34_tot > 0 else None,
        first_hit_per_note=float(first_hits / max(n_notes, 1)),
        first_great_per_note=float(first_great_hits / max(n_notes, 1)),
        utility=float(np.mean(all_utilities)) if all_utilities else 0.0,
        excess_per_note=float(total_excess / max(n_notes, 1)),
        misses=int(combined_j[5]),
        tap_misses=int(tap_j[5]),
        ln_head_misses=int(ln_head_j[5]),
        ln_tail_misses=int(ln_tail_j[5]),
        total_downs=int(sum(len(d) for d in downs)),
        mean_dt_ms=round(float(np.mean(hit_offsets)), 2) if hit_offsets else None,
        median_abs_ms=round(float(np.median(np.abs(hit_offsets))), 2) if hit_offsets else None,
        mean_tail_dt_ms=round(float(np.mean(tail_offsets)), 2) if tail_offsets else None,
        mean_hold_ms=round(float(np.mean(all_holds)), 2) if len(all_holds) else 0.0,
        judgment_counts=combined_j.tolist(),
        head_judgment_counts=head_j.tolist(),
        tap_judgment_counts=tap_j.tolist(),
        ln_head_judgment_counts=ln_head_j.tolist(),
        ln_tail_judgment_counts=ln_tail_j.tolist(),
    )
    if meta_rates:
        out.update(meta_rates)
    return out


# ---------------------------------------------------------------------------
# 3. Causal Multi-Scroll-Speed 416x416 Renderer & RTX 3080 FlyVis Encoder
# ---------------------------------------------------------------------------

def scroll_speed_geometry(scroll_speed: float) -> tuple[float, float]:
    """Return `(approach_ms, v_px_per_ms)` for osu!mania scroll speed `15 <= S <= 35`."""
    s = float(scroll_speed)
    if not (MIN_SCROLL_SPEED <= s <= MAX_SCROLL_SPEED):
        raise ValueError(f"scroll_speed must be in [{MIN_SCROLL_SPEED}, {MAX_SCROLL_SPEED}], got {s}")
    approach_ms = 13720.0 / s
    v_px_per_ms = HIT_Y / approach_ms
    return float(approach_ms), float(v_px_per_ms)


def render_osu_4k_movie(
    chart: OsuChart,
    scroll_speed: float = 25.0,
) -> tuple[Raster, np.ndarray, list[np.ndarray], list[np.ndarray], int]:
    """Render causal `416 x 416` 200 Hz `Raster` movie matching `behavior/lanes.py` geometry."""
    approach_ms, v_px_per_ms = scroll_speed_geometry(scroll_speed)
    targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS

    lane_items: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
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
                    lane_items.setdefault((f, note.lane), []).append((1, yh, yt))
            else:
                if -17 <= yh < FRAME_SIZE + 17:
                    lane_items.setdefault((f, note.lane), []).append((0, yh, yh))

    table: dict[tuple[tuple[int, int, int], ...], int] = {(): 0}
    screen = np.zeros((n_frames, 4), dtype=np.int32)
    for (f, lane), items in lane_items.items():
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


class OsuFlyVisEncoder:
    """Unified RTX 3080 CUDAGraph encoder wrapping `BiologicalLanesGPU` + `BilateralOpticsGPU`.

    Computes left-eye `kc_l (T, 147)` + `dn4[:, :2]` in ONE unmirrored GPU pass and right-eye
    `kc_r (T, 148)` + `dn4[:, 2:]` in ONE horizontally-mirrored GPU pass (zero redundant left-eye
    FlyVis execution, float32-identical to separate `BiologicalLanesGPU` + `BilateralOpticsGPU`).
    """

    def __init__(self):
        import torch

        self._torch = torch
        # Instantiate BilateralOpticsGPU for the shared Vision + CUDAGraph + right/DN4 tensors,
        # and reuse BiologicalLanesGPU's verified visual-connectome-002 left-eye bundle.
        from vision.biological_stream import load_connectome_bundle

        self.bilateral = BilateralOpticsGPU(load_weights())
        self.left_bundle = load_connectome_bundle(
            prefer="visual-connectome-002",
            signed_flyvis=True,
            kc_sign_mode="nt",
            use_native_fields=True,
        )
        dev = self.bilateral.w.device
        self.pool_l = torch.as_tensor(self.left_bundle.pooling, dtype=torch.float32, device=dev)
        self.ch_l = torch.as_tensor(self.left_bundle.channel_weights, dtype=torch.float32, device=dev)
        self.proj_kc_l = torch.as_tensor(
            (self.left_bundle.direct + self.left_bundle.relay) @ self.left_bundle.kc_weights,
            dtype=torch.float32,
            device=dev,
        )

    def stream(self, bank: Raster, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode `Raster` movie -> `(kc_l [T, 147], kc_r [T, 148], dn4 [T, 4])` float32."""
        torch = self._torch
        b = self.bilateral
        with torch.no_grad():
            n = len(ids)
            padded = np.pad(ids, (0, (-n) % BATCH_GPU))
            padded_t = torch.as_tensor(padded, dtype=torch.long, device=b.w.device)

            # Pass A: Left eye (unmirrored) -> kc_l (147) + dn_left (2)
            b.state.copy_(b.v0)
            eye_l = b._encode_bank(bank, mirror=False)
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
            return kc_l_arr, kc_r_arr, dn4_arr


def encode_chart_flyvis_gpu(
    chart: OsuChart,
    scroll_speed: float = 25.0,
    *,
    cache_dir: Path | str | None = None,
    tag: str | None = None,
    encoder: OsuFlyVisEncoder | None = None,
) -> dict:
    """Encode an `OsuChart` at `scroll_speed` on RTX 3080 GPU, with optional disk caching."""
    bank, ids, targets_per_key, ln_intervals_per_key, lead_in_ms = render_osu_4k_movie(
        chart, scroll_speed=scroll_speed
    )
    digest = bank.digest(ids)

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        stem = tag or f"{chart.digest()[:12]}_s{int(round(scroll_speed * 10))}"
        meta_path = cdir / f"{stem}.json"
        kl_path = cdir / f"{stem}_kc_l.npy"
        kr_path = cdir / f"{stem}_kc_r.npy"
        d4_path = cdir / f"{stem}_dn4.npy"
        if meta_path.exists() and kl_path.exists() and kr_path.exists() and d4_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf8"))
            if (
                meta.get("pixels") == digest
                and meta["files"]["kc_l"] == sha(kl_path)
                and meta["files"]["kc_r"] == sha(kr_path)
                and meta["files"]["dn4"] == sha(d4_path)
            ):
                return dict(
                    kc_l=np.load(kl_path, mmap_mode="r"),
                    kc_r=np.load(kr_path, mmap_mode="r"),
                    dn4=np.load(d4_path, mmap_mode="r"),
                    targets_per_key=targets_per_key,
                    ln_intervals_per_key=ln_intervals_per_key,
                    lead_in_ms=lead_in_ms,
                    frames=int(len(ids)),
                    unique_tiles=int(len(bank)),
                    encode_wall_s=float(meta.get("encode_wall_s", 0.0)),
                    cached=True,
                )

    t0 = time.perf_counter()
    enc = encoder if encoder is not None else OsuFlyVisEncoder()
    kc_l, kc_r, dn4 = enc.stream(bank, ids)
    wall_s = float(time.perf_counter() - t0)

    if cache_dir is not None:
        np.save(kl_path, kc_l)
        np.save(kr_path, kc_r)
        np.save(d4_path, dn4)
        write(
            meta_path,
            dict(
                chart_digest=chart.digest(),
                scroll_speed=float(scroll_speed),
                frames=int(len(ids)),
                unique_tiles=int(len(bank)),
                lead_in_ms=int(lead_in_ms),
                encode_wall_s=round(wall_s, 3),
                pixels=digest,
                files=dict(kc_l=sha(kl_path), kc_r=sha(kr_path), dn4=sha(d4_path)),
            ),
        )

    return dict(
        kc_l=kc_l,
        kc_r=kc_r,
        dn4=dn4,
        targets_per_key=targets_per_key,
        ln_intervals_per_key=ln_intervals_per_key,
        lead_in_ms=lead_in_ms,
        frames=int(len(ids)),
        unique_tiles=int(len(bank)),
        encode_wall_s=round(wall_s, 3),
        cached=False,
    )


# ---------------------------------------------------------------------------
# 4. Causal Level 5 v2 Shaping + LN Hold/Release Engine
# ---------------------------------------------------------------------------

@njit(cache=True)
def _v2_osu_plasticity_5ms(
    f, n_frames,
    switch_val,
    x_on, x_off, min_rel,
    bin_l, bin_r, bin_ab,
    targets_flat, targets_starts,
    ln_starts_flat, ln_ends_flat, ln_starts_idx,
    shaping_windows_5, shaping_utility_6,
    ln_tail_windows_5,
    rate,
    n_aud, audio_scale, kcabp_scale,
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
    # Mutable state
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
):
    """Causal Level 5 v2 shaping plasticity supporting taps, 2/3/4 chords, and Long Notes."""
    u_l = 147
    u_r = 148
    u_ab = 128
    dt = 0.005
    t = (f + 1) * 5

    for k in range(4):
        xj = switch_val[k]
        new_down_k[k] = 0
        new_up_k[k] = 0
        if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n_frames * 5):
            pressed[k] = 1
            downs[k, n_down[k]] = t
            n_down[k] += 1
            new_down_k[k] = 1
        elif pressed[k] == 1 and xj <= x_off:
            pressed[k] = 0
            ups[k, n_up[k]] = t
            n_up[k] += 1
            last_up[k] = t
            new_up_k[k] = 1

    if rate <= 0.0:
        return

    # Causal DN motor efference copy gating CaM-primed AC1
    for m in range(7):
        kd = LEFT_MBON_TO_DN[m]
        if dn_fired_f[kd] == 1:
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    et_l[m, u] = rcam_g[u]
            for ua in range(n_aud):
                aet_l[m, ua] = aef_l[m, ua]
        else:
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    eff = rcam_g[u] - k_inh * et_l[m, u]
                    if eff > 0.0:
                        ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
            for ua in range(n_aud):
                effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                if effa > 0.0:
                    aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa

    for r in range(4):
        if dn_fired_f[r] == 1:
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    et_r[r, u] = rcam_g[u_l + u]
            for ua in range(n_aud):
                aet_r[r, ua] = aef_r[r, ua]
        else:
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    eff = rcam_g[u_l + u] - k_inh * et_r[r, u]
                    if eff > 0.0:
                        ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
            for ua in range(n_aud):
                effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                if effa > 0.0:
                    aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa

    if kcabp_scale > 0.0:
        for a in range(6):
            kd = AB_MBON_TO_DN[a]
            if dn_fired_f[kd] == 1:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        et_a[a, u] = rcam_a[u]
                for ua in range(n_aud):
                    aet_a[a, ua] = aef_a[a, ua]
            else:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        eff = rcam_a[u] - k_inh * et_a[a, u]
                        if eff > 0.0:
                            ew_a[a, u] += c_wait * (1.0 - q_wait) * eff
                for ua in range(n_aud):
                    effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                    if effa > 0.0:
                        aew_a[a, ua] += c_wait * (1.0 - q_wait) * effa

    # Causal Tap + LN Head/Hold/Release Shaping Judge -> PAM / PPL1 US Conductances
    for k in range(4):
        emitted_k[k] = 0.0
        st_idx = targets_starts[k]
        en_idx = targets_starts[k + 1]
        ev = new_down_k[k] == 1
        if st_idx + j_ptr[k] < en_idx:
            target = targets_flat[st_idx + j_ptr[k]]
            if t - target > shaping_windows_5[4]:
                outc = 5
            elif ev:
                outc = _judge_shaping(t - target, shaping_windows_5)
            else:
                outc = -1
            if outc >= 0:
                emitted_k[k] = shaping_utility_6[outc]
                # Check if this note head corresponds to a Long Note on key k
                ln_s = ln_starts_idx[k]
                ln_e = ln_starts_idx[k + 1]
                while ln_s + ln_ptr[k] < ln_e and ln_starts_flat[ln_s + ln_ptr[k]] < target:
                    ln_ptr[k] += 1
                if ln_s + ln_ptr[k] < ln_e and ln_starts_flat[ln_s + ln_ptr[k]] == target:
                    if outc < 5:
                        active_ln_end[k] = ln_ends_flat[ln_s + ln_ptr[k]]
                    ln_ptr[k] += 1
                j_ptr[k] += 1

        ps = emitted_k[k]
        if ps != 0.0:
            scp = ps if ps > 0.0 else ps * miss_drive
            ns = scp - (cost if ev else 0.0)
            if ns > 0.0:
                g_us_pam[k] += g_us_exc_ns * ns
            elif ns < 0.0:
                g_us_ppl1[k] += g_us_exc_ns * (-ns)
        elif ev and active_ln_end[k] < 0:
            g_us_ppl1[k] += g_us_exc_ns * omission_drive

        # Long Note Hold & Tail Release Reinforcement
        if active_ln_end[k] > 0:
            end_t = active_ln_end[k]
            tail_tol = ln_tail_windows_5[4]
            if t < end_t - 25:
                if new_up_k[k] == 1:
                    g_us_ppl1[k] += g_us_exc_ns * 0.35
                    active_ln_end[k] = -1
                elif pressed[k] == 1:
                    g_us_pam[k] += g_us_exc_ns * 0.025
            else:
                if new_up_k[k] == 1:
                    outc_t = _judge_shaping(t - end_t, ln_tail_windows_5)
                    if 0 <= outc_t < 5:
                        ut_t = shaping_utility_6[outc_t]
                        if ut_t > 0.0:
                            g_us_pam[k] += g_us_exc_ns * ut_t
                    else:
                        g_us_ppl1[k] += g_us_exc_ns * 0.35
                    active_ln_end[k] = -1
                elif t - end_t > tail_tol:
                    g_us_ppl1[k] += g_us_exc_ns * 0.03
                    if t - end_t > tail_tol + 80.0:
                        active_ln_end[k] = -1

    # Nitric Oxide (NOS -> NO -> sGC -> cGMP) per compartment
    r_rest_hz = 2.0
    for k in range(4):
        rp_k = float(sp_pam_f[k]) / (float(n_dan_pool) * dt)
        rn_k = float(sp_ppl1_f[k]) / (float(n_dan_pool) * dt)
        nos_pam[k] = q_nos * nos_pam[k] + (1.0 - q_nos) * rp_k
        nos_ppl1[k] = q_nos * nos_ppl1[k] + (1.0 - q_nos) * rn_k
        ep = max(0.0, nos_pam[k] - r_rest_hz)
        en_ = max(0.0, nos_ppl1[k] - r_rest_hz)
        cgmp_pam[k] = q_cgmp * cgmp_pam[k] + (1.0 - q_cgmp) * (ep / (k_no_half_hz + ep))
        cgmp_ppl1[k] = q_cgmp * cgmp_ppl1[k] + (1.0 - q_cgmp) * (en_ / (k_no_half_hz + en_))

    # Dop1R1 & Dop1R2
    for k in range(4):
        cp = c_pam[k]
        cn = c_ppl1[k]
        gp1 = (cp ** n1) / (cp ** n1 + ec50_d1 ** n1) if cp > 0.0 else 0.0
        gn1 = (cn ** n1) / (cn ** n1 + ec50_d1 ** n1) if cn > 0.0 else 0.0
        gd1p[k] = gp1
        gd1n[k] = gn1
        gsp[k] = max(0.0, gp1 - d1_des_frac * d1_des_pam[k])
        gsn[k] = max(0.0, gn1 - d1_des_frac * d1_des_ppl1[k])
        d1_des_pam[k] = q_des * d1_des_pam[k] + (1.0 - q_des) * gp1
        d1_des_ppl1[k] = q_des * d1_des_ppl1[k] + (1.0 - q_des) * gn1

        gp2 = cp / (cp + ec50_d2) if cp > 0.0 else 0.0
        gn2 = cn / (cn + ec50_d2) if cn > 0.0 else 0.0
        q2p = q_gq_up if gp2 > gq_pam[k] else q_gq_dn
        q2n = q_gq_up if gn2 > gq_ppl1[k] else q_gq_dn
        gq_pam[k] = q2p * gq_pam[k] + (1.0 - q2p) * gp2
        gq_ppl1[k] = q2n * gq_ppl1[k] + (1.0 - q2n) * gn2
        exc2 = max(0.0, 0.5 * ((gq_pam[k] - gq_basal) + (gq_ppl1[k] - gq_basal)))
        d2_boost[k] = 1.0 + dop1r2_homeo_gain * exc2

    ht_l = dpm_5ht[0]
    ht_r = dpm_5ht[1]
    ht_m = 0.5 * (ht_l + ht_r)
    g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
    g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)
    g_5ht_m = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > 0.0 else 0.0)
    anc_g = ltm_anchor_rate * dt
    anc_ab = ltm_anchor_rate_ab * dt
    inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)
    no_dt_g = nos_scale * k_no_opp * dt
    no_dt_ab = nos_scale * no_ab_scale * k_no_opp * dt

    for m in range(7):
        kd = LEFT_MBON_TO_DN[m]
        gp = gsp[kd]; gn = gsn[kd]
        b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
        h_step = homeo_rate * d2_boost[kd] * dt
        qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
        cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
        for u in range(u_l):
            if bin_l[m, u] <= 0.0:
                continue
            zt = et_l[m, u]; zw = ew_l[m, u]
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
            if no_dt_g > 0.0:
                nog = no_dt_g * (0.25 + 0.75 * rcam_g[u])
                dp += nog * (cgn * (w_max - wpf_l[m, u]) - cgp * wpf_l[m, u])
                dn += nog * (cgp * (w_max - wnf_l[m, u]) - cgn * wnf_l[m, u])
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
                zt = aet_l[m, ua]; zw = aew_l[m, ua]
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
                if no_dt_g > 0.0:
                    nog = no_dt_g * (0.25 + 0.75 * aef_l[m, ua])
                    dp += nog * (cgn * (w_max - awpf_l[m, ua]) - cgp * awpf_l[m, ua])
                    dn += nog * (cgp * (w_max - awnf_l[m, ua]) - cgn * awnf_l[m, ua])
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
        cgp = cgmp_pam[r]; cgn = cgmp_ppl1[r]
        for u in range(u_r):
            if bin_r[r, u] <= 0.0:
                continue
            zt = et_r[r, u]; zw = ew_r[r, u]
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
            if no_dt_g > 0.0:
                nog = no_dt_g * (0.25 + 0.75 * rcam_g[u_l + u])
                dp += nog * (cgn * (w_max - wpf_r[r, u]) - cgp * wpf_r[r, u])
                dn += nog * (cgp * (w_max - wnf_r[r, u]) - cgn * wnf_r[r, u])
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
                zt = aet_r[r, ua]; zw = aew_r[r, ua]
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
                if no_dt_g > 0.0:
                    nog = no_dt_g * (0.25 + 0.75 * aef_r[r, ua])
                    dp += nog * (cgn * (w_max - awpf_r[r, ua]) - cgp * awpf_r[r, ua])
                    dn += nog * (cgp * (w_max - awnf_r[r, ua]) - cgn * awnf_r[r, ua])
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
            cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
            for u in range(u_ab):
                if bin_ab[a, u] <= 0.0:
                    continue
                zt = et_a[a, u]; zw = ew_a[a, u]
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
                if no_dt_ab > 0.0:
                    nog = no_dt_ab * (0.25 + 0.75 * rcam_a[u])
                    dp += nog * (cgn * (w_max - wpf_a[a, u]) - cgp * wpf_a[a, u])
                    dn += nog * (cgp * (w_max - wnf_a[a, u]) - cgn * wnf_a[a, u])
                dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                wp = wpf_a[a, u] + dp
                wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                wn = wnf_a[a, u] + dn
                wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                wps_a[a, u] = qc * wps_a[a, u] + (1.0 - qc) * wpf_a[a, u]
                wns_a[a, u] = qc * wns_a[a, u] + (1.0 - qc) * wnf_a[a, u]

            if audio_scale > 0.0:
                for ua in range(n_aud):
                    zt = aet_a[a, ua]; zw = aew_a[a, ua]
                    acpt_a[a, ua] = q_camp * acpt_a[a, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    acpw_a[a, ua] = q_camp * acpw_a[a, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    acnt_a[a, ua] = q_camp * acnt_a[a, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    acnw_a[a, ua] = q_camp * acnw_a[a, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = acpt_a[a, ua] - theta_pka; p2 = acpw_a[a, ua] - theta_pka
                    p3 = acnt_a[a, ua] - theta_pka; p4 = acnw_a[a, ua] - theta_pka
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - awpf_a[a, ua]) / w_max
                        dn -= rate * p1 * awnf_a[a, ua] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * awpf_a[a, ua] / w_max
                        dn += rate * p2 * (w_max - awnf_a[a, ua]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * awpf_a[a, ua] / w_max
                        dn += rate * p3 * (w_max - awnf_a[a, ua]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - awpf_a[a, ua]) / w_max
                        dn -= rate * p4 * awnf_a[a, ua] / w_max
                    if no_dt_ab > 0.0:
                        nog = no_dt_ab * (0.25 + 0.75 * aef_a[a, ua])
                        dp += nog * (cgn * (w_max - awpf_a[a, ua]) - cgp * awpf_a[a, ua])
                        dn += nog * (cgp * (w_max - awnf_a[a, ua]) - cgn * awnf_a[a, ua])
                    dp += h_step * (w_mid - awpf_a[a, ua]) + anc_ab * (awps_a[a, ua] - awpf_a[a, ua])
                    dn += h_step * (w_mid - awnf_a[a, ua]) + anc_ab * (awns_a[a, ua] - awnf_a[a, ua])
                    wp = awpf_a[a, ua] + dp
                    awpf_a[a, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = awnf_a[a, ua] + dn
                    awnf_a[a, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    awps_a[a, ua] = qc * awps_a[a, ua] + (1.0 - qc) * awpf_a[a, ua]
                    awns_a[a, ua] = qc * awns_a[a, ua] + (1.0 - qc) * awnf_a[a, ua]


@njit(cache=True)
def _simulate_osu_arena_5ms(
    n_frames, record_dn,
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
    dn_spikes_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
):
    for f in range(n_frames):
        _v2_brain_frame_forward_5ms(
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
            aud_gains, False, rate,
            vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
            mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
            lal_coeffs, in_coba_coeffs, cx_coba_coeffs,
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
            et_l, ew_l, et_r, ew_r, et_a, ew_a,
            aef_l, aet_l, aew_l, aef_r, aet_r, aew_r, aef_a, aet_a, aew_a,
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
            dn_fired_f, sf_arr, si_arr, dn_spikes_5x4,
        )
        if record_dn:
            base = f * 5
            for s_i in range(5):
                for k in range(4):
                    dn_spikes_1ms_out[base + s_i, k] = int(dn_spikes_5x4[s_i, k] > 0.5)
        _coba_vnc_5ms_1d_step(
            vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
            dn_spikes_5x4, vnc_coeffs, vnc_spikes, sf_arr, si_arr,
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


def run_osu_episode(
    encoded: dict,
    chart: OsuChart,
    *,
    rng_seed: int = 7201,
    audio_seed: int = 7201,
    training: bool = False,
    init_state=None,
    cfg: dict = OSU_ARENA_CFG,
    connectomes=None,
    visual_off: bool = False,
    audio_off: bool = False,
    shaping_windows_5: np.ndarray | tuple[float, ...] = OD9_WINDOWS_5,
    shaping_utility_6: np.ndarray | tuple[float, ...] = OD9_UTILITY_6,
    record_dn: bool = False,
) -> dict:
    """Run one causal Level 5 v2 episode on an encoded `.osu` 4K chart (1D COBA VNC)."""
    t_wall0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, dconn, cconn = connectomes

    kc_l = encoded["kc_l"]
    kc_r = encoded["kc_r"]
    dn4 = encoded["dn4"]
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
    dn_fired_f = np.zeros(4, dtype=np.int8); dn_spikes_5x4 = np.zeros((5, 4)); switch_val = np.zeros(4)
    vnc_spikes = np.zeros((4, 5), dtype=np.int64)
    dn_spikes_1ms_out = np.zeros((dur_ms if record_dn else 1, 4), dtype=np.int8)

    sf_arr = np.zeros(N_V2_SCALARS_F, dtype=np.float64)
    sf_arr[SF_V_MIN_ALL] = 0.0; sf_arr[SF_V_MAX_ALL] = -100.0
    sf_arr[SF_VD_M20] = e_l; sf_arr[SF_VS_M20] = e_l; sf_arr[SF_VD_LAL] = e_l; sf_arr[SF_VS_LAL] = e_l
    si_arr = np.zeros(N_V2_SCALARS_I, dtype=np.int64)

    kcabp_scale = float(cfg["kcabp_scale"])
    eff_rate = float(cfg["rate"]) if training else 0.0
    min_rel = int(COBA_VNC_PARAMS["min_release_ms"])

    _simulate_osu_arena_5ms(
        n, bool(record_dn),
        kl_in, kr_in, d4_in, aud_band,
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
        dn_spikes_5x4, dn_spikes_1ms_out, switch_val, sf_arr, si_arr,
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


def evaluate_osu_chart(
    encoded: dict,
    chart: OsuChart,
    state: tuple[np.ndarray, ...] | None,
    *,
    connectomes=None,
    cfg: dict = OSU_ARENA_CFG,
    rng_seed: int = 8101,
    audio_seed: int = 8101,
    manc_3d: bool = False,
    manc_mode: str = "tethered",
    mconn=None,
    ro_sel=None,
    include_rotated: bool = True,
) -> dict:
    """Blindly evaluate a trained brain state on an encoded `.osu` chart (1D COBA or MANC 3D)."""
    res_1d = run_osu_episode(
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
        return out

    # MANC v1.2.3 (1,394-neuron VNC) + 3D MuJoCo NeuroMechFly v2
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
# 5. Multi-Scroll-Speed Training, Practice Pool & Full Benchmark Study
# ---------------------------------------------------------------------------

def train_multiscale_osu_brain(
    train_charts: list[OsuChart],
    train_encoded_by_key: dict[tuple[int, float], dict],
    *,
    schedule: dict = MULTISCALE_SHAPING_SCHEDULE,
    init_state=None,
    connectomes=None,
    cfg: dict = OSU_ARENA_CFG,
    seed: int = 7201,
) -> tuple[tuple[np.ndarray, ...], list[dict]]:
    """Train ONE unified Level 5 v2 brain across interleaved scroll speeds (20 -> 25 -> 30)."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, _, _ = connectomes
    st = init_state
    history: list[dict] = []
    pass_num = 0
    for stg in schedule["stages"]:
        win_5 = tuple(float(x) for x in stg["windows_5"])
        util_6 = tuple(float(x) for x in stg["utility_6"])
        for p_cfg in stg["passes"]:
            pass_num += 1
            c_idx = int(p_cfg["chart_idx"]) % len(train_charts)
            spd = float(p_cfg["scroll_speed"])
            chart = train_charts[c_idx]
            enc = train_encoded_by_key[(c_idx, spd)]
            cfg_p = dict(
                cfg,
                rate=float(p_cfg["rate"]),
                omission_drive=float(p_cfg["omission_drive"]),
                miss_drive=float(p_cfg["miss_drive"]),
            )
            tr = run_osu_episode(
                enc,
                chart,
                rng_seed=int(seed) * 100 + pass_num * 13,
                audio_seed=int(seed) + c_idx,
                training=True,
                init_state=st,
                cfg=cfg_p,
                connectomes=connectomes,
                shaping_windows_5=win_5,
                shaping_utility_6=util_6,
            )
            rest_kw = dict(p_cfg.get("rest", {"rest_s": 90.0, "dpm_5ht_rest": 0.55, "rest_anchor_scale": 0.80, "rest_homeo_scale": 1.0}))
            st = rest_consolidation_step(tr["state"], bconn, uconn, cfg_p, is_global=False, **rest_kw)
            sc = score_osu_4k(chart, tr["downs"], tr["ups"], lead_in_ms=int(enc.get("lead_in_ms", 0)))
            history.append(
                dict(
                    pass_num=pass_num,
                    stage=stg["name"],
                    chart_idx=c_idx,
                    scroll_speed=spd,
                    lazer_acc=round(sc["combined_lazer_acc"], 5),
                    exact_keys=round(sc["exact_keys"], 5),
                    misses=sc["misses"],
                    wall_s=tr["wall_s"],
                )
            )
    return st, history


def practice_osu_pool(
    charts: list[OsuChart],
    encoded_list: list[dict],
    *,
    scroll_speed: float = 25.0,
    init_state=None,
    n_sessions: int = 3,
    connectomes=None,
    cfg: dict = OSU_ARENA_CFG,
    seed: int = 7201,
) -> tuple[tuple[np.ndarray, ...], list[dict]]:
    """Run `n_sessions` spaced practice passes over a user's `.osu` map pool (never touching unseen maps)."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    bconn, uconn, _, _ = connectomes
    st = init_state
    # If starting from scratch (no pretrained state), run Stage 1 -> 2 -> 3 across sessions;
    # if starting from pretrained multiscale weights, run Stage 2 -> Stage 3 polish!
    if init_state is None:
        stage_indices = [0, 1, 2]
        rates = (10.0, 6.0, 3.0)
        om_drive, ms_drive = 0.36, 0.48
        rest_s, rest_homeo = 20.0, 0.8
    else:
        stage_indices = [2, 2, 2]
        rates = (2.0, 1.5, 1.0)
        om_drive, ms_drive = 0.16, 0.22
        rest_s, rest_homeo = 10.0, 0.3

    logs = []
    step = 0
    for sess in range(n_sessions):
        stg_idx = stage_indices[min(sess, len(stage_indices) - 1)]
        stg = MULTISCALE_SHAPING_SCHEDULE["stages"][stg_idx]
        win_5 = tuple(float(x) for x in stg["windows_5"])
        util_6 = tuple(float(x) for x in stg["utility_6"])
        rate_s = rates[min(sess, len(rates) - 1)]
        for mi, (chart, enc) in enumerate(zip(charts, encoded_list)):
            step += 1
            cfg_p = dict(
                cfg,
                rate=float(rate_s),
                omission_drive=float(om_drive),
                miss_drive=float(ms_drive),
            )
            tr = run_osu_episode(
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
            st = rest_consolidation_step(
                tr["state"], bconn, uconn, cfg_p,
                rest_s=float(rest_s), dpm_5ht_rest=0.55, rest_anchor_scale=0.80, rest_homeo_scale=float(rest_homeo),
            )
            sc = score_osu_4k(chart, tr["downs"], tr["ups"], lead_in_ms=int(enc.get("lead_in_ms", 0)))
            logs.append(
                dict(
                    session=sess + 1,
                    map_index=mi,
                    title=chart.title,
                    scroll_speed=float(scroll_speed),
                    lazer_acc=round(sc["combined_lazer_acc"], 5),
                    exact_keys=round(sc["exact_keys"], 5),
                    wall_s=tr["wall_s"],
                )
            )
    return st, logs


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def render_readme(summary: dict) -> str:
    gt = summary["gpu_throughput"]
    interp = summary["scroll_speed_interpolation"]
    nps = summary["nps_scaling_s25"]
    nt = summary["note_types_s25"]
    tourn = summary["tournament_demo"]

    lines = [
        "# Production `.osu` 4K Fly-vs-Human Arena & Multi-Scroll-Speed `FlyVis` Pipeline (`osu-arena-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Multiscale Weights](multiscale_fly_weights.npz) · [Implementation](../../synapses/osu_mania_fly_arena.py) · [Tests](../../tests/test_osu_mania_fly_arena.py)",
        "",
        "End-to-end strictly causal RTX 3080 `FlyVis` + Level 5 v2 `COBA` (`1 ms`) / `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo pipeline capable of ingesting ANY real `.osu` 4K (`CircleSize == 4`) beatmap across scroll speeds `15–35` (`20–30` target) and all note types (`Singles / Streams / 2-3-4 Chords / Long Notes`).",
        "",
        "## 1. RTX 3080 `FlyVis` Encoding Throughput (`200 Hz`, `416 x 416` Bilateral)",
        "",
        f"- **GPU Sight-Read Prep Throughput**: `{gt['s_per_60s_map']:.2f} s` per `60 s` map (`{gt['frames']} frames`, `{gt['unique_tiles']} unique tiles`, encoded in `{gt['encode_wall_s']:.2f} s`; cold RTX 3080 init `{gt['encoder_init_s']:.2f} s`).",
        "",
        "## 2. Blind Scroll-Speed Generalization (`20, 22, 25, 27, 30`)",
        "",
        "Single unified Level 5 v2 brain trained via 9-pass interleaved 3-stage shaping on anchor speeds `(20, 25, 30)` and evaluated blind on held-out `eval_interp_mix` across both anchors and **unseen in-between speeds (`22, 27`)**:",
        "",
        "| Scroll Speed (`S`) | Anchor / Unseen | `approach_ms` | Trained Acc / Exact | Rotated Control Acc / Exact | Tap Acc | LN Head / Tail Acc | Hold Coverage | Mean `dt` |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spd in INTERP_SCROLL_SPEEDS:
        row = interp[str(int(spd))]
        tr = row["trained"]
        ro = row["rotated"]
        kind = "Anchor" if spd in ANCHOR_SCROLL_SPEEDS else "**Unseen Interp**"
        app_ms = row["approach_ms"]
        tap_s = f"{tr['tap_lazer_acc']*100:.2f}%" if tr["tap_lazer_acc"] is not None else "—"
        ln_h = f"{tr['ln_head_acc']*100:.2f}%" if tr["ln_head_acc"] is not None else "—"
        ln_t = f"{tr['ln_tail_acc']*100:.2f}%" if tr["ln_tail_acc"] is not None else "—"
        cov = f"{tr['ln_hold_coverage']*100:.1f}%" if tr["ln_hold_coverage"] is not None else "—"
        dt_s = f"{tr['mean_dt_ms']:+.1f} ms" if tr.get("mean_dt_ms") is not None else "—"
        lines.append(
            f"| `S = {int(spd)}` | {kind} | `{app_ms:.1f} ms` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | {tap_s} | {ln_h} / {ln_t} | {cov} | `{dt_s}` |"
        )

    lines.extend([
        "",
        "## 3. Fixed-Scroll (`S = 25`) True Note-Density (NPS) Scaling (`1D COBA` vs `MANC v1.2.3 + 3D MuJoCo`)",
        "",
        "| Target NPS | 1D `COBA` Acc / Exact / FH% | 1D Rotated | `MANC v1.2.3 + 3D` Acc / Exact / FH% | Peak Contact (`N`) | Mean `dt` (`1D` / `MANC`) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for nps_val in NPS_BENCH_LEVELS:
        row = nps[str(nps_val)]
        r1 = row["coba_1d"]["trained"]
        r1_rot = row["coba_1d"]["rotated"]
        rm = row["manc_3d"]["trained"]
        dt1 = f"{r1['mean_dt_ms']:+.1f}" if r1.get("mean_dt_ms") is not None else "—"
        dtm = f"{rm['mean_dt_ms']:+.1f}" if rm.get("mean_dt_ms") is not None else "—"
        lines.append(
            f"| `{nps_val} NPS` | **{r1['combined_lazer_acc']*100:.2f}% / {r1['exact_keys']*100:.2f}% ({r1['first_hit_per_note']*100:.1f}%)** | "
            f"{r1_rot['combined_lazer_acc']*100:.2f}% / {r1_rot['exact_keys']*100:.2f}% | "
            f"**{rm['combined_lazer_acc']*100:.2f}% / {rm['exact_keys']*100:.2f}% ({rm['first_hit_per_note']*100:.1f}%)** | "
            f"{rm['peak_contact_n']:.2f} N | `{dt1} / {dtm} ms` |"
        )

    lines.extend([
        "",
        "## 4. All-Note-Types Breakdown (Unseen Charts at `S = 25`)",
        "",
        "| Note Type | Notes (Taps / LNs) | Trained Acc / Exact | Rotated Acc / Exact | Chord `2K` / `3-4K` Exact | LN Head / Tail / Cov | Mean Hold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for nt_key, nt_label in (
        ("singles", "Singles"),
        ("chords_2", "2-Key Chords"),
        ("chords_34", "3/4-Key Hands & Quads"),
        ("long_notes", "Long Notes (`200–600 ms`)"),
    ):
        r = nt[nt_key]
        tr = r["trained"]
        ro = r["rotated"]
        c2 = f"{tr['chord_2_exact']*100:.1f}%" if tr["chord_2_exact"] is not None else "—"
        c34 = f"{tr['chord_34_exact']*100:.1f}%" if tr["chord_34_exact"] is not None else "—"
        lnh = f"{tr['ln_head_acc']*100:.1f}%" if tr["ln_head_acc"] is not None else "—"
        lnt = f"{tr['ln_tail_acc']*100:.1f}%" if tr["ln_tail_acc"] is not None else "—"
        lnc = f"{tr['ln_hold_coverage']*100:.1f}%" if tr["ln_hold_coverage"] is not None else "—"
        lines.append(
            f"| {nt_label} | {tr['notes']} (`{tr['taps']}` / `{tr['lns']}`) | "
            f"**{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"{c2} / {c34} | {lnh} / {lnt} / {lnc} | `{tr['mean_hold_ms']:.1f} ms` |"
        )

    lines.extend([
        "",
        "## 5. 2-Run Tournament Demo: Practiced Pool (`pool_1..pool_3.osu`) vs Unseen Sight-Read (`unseen_human_pick.osu`)",
        "",
        "| Run / Map | BPM | Trained Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail Acc | Mean `dt` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, row in tourn["entries"]:
        tr = row["trained"]
        ro = row["rotated"]
        tap_s = f"{tr['tap_lazer_acc']*100:.2f}%" if tr["tap_lazer_acc"] is not None else "—"
        lnh = f"{tr['ln_head_acc']*100:.1f}%" if tr["ln_head_acc"] is not None else "—"
        lnt = f"{tr['ln_tail_acc']*100:.1f}%" if tr["ln_tail_acc"] is not None else "—"
        dt_s = f"{tr['mean_dt_ms']:+.1f} ms" if tr.get("mean_dt_ms") is not None else "—"
        lines.append(
            f"| {label} | `{row['bpm']:.0f}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | {tap_s} | {lnh} / {lnt} | `{dt_s}` |"
        )

    lines.extend([
        "",
        "## 6. CLI Usage for Real `.osu` 4K Beatmaps",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_mania_fly_arena --practice pool_1.osu pool_2.osu pool_3.osu --scroll-speed 25 --weights results/osu-arena-001/multiscale_fly_weights.npz --out runs/osu-arena-001/practiced_fly_weights.npz",
        r".\.venv\Scripts\python.exe -m synapses.osu_mania_fly_arena --play unseen.osu --scroll-speed 25 --weights results/osu-arena-001/multiscale_fly_weights.npz [--manc-3d]",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_full_study(
    *,
    runs_dir: Path = RUNS_ROOT,
    out_dir: Path = OUT_DIR,
) -> dict:
    """Build, verify, train, and benchmark the complete `osu-arena-001` suite on RTX 3080."""
    t0 = time.perf_counter()
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_cache = runs_dir / "streams"
    maps_dir = runs_dir / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    t_init0 = time.perf_counter()
    encoder = OsuFlyVisEncoder()
    encoder_init_s = round(time.perf_counter() - t_init0, 3)
    connectomes = load_v2_connectomes()
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    # 1. Training Curriculum (strictly separated from ALL eval maps)
    train_charts = [
        make_synthetic_4k_chart(seed=9111, mode="mixed", duration_s=90.0, bpm=140.0, title="Train Dense 1"),
        make_synthetic_4k_chart(seed=9112, mode="mixed", duration_s=90.0, bpm=155.0, title="Train Dense 2"),
        make_synthetic_4k_chart(seed=9113, mode="mixed", duration_s=90.0, bpm=170.0, title="Train Dense 3"),
    ]
    train_encoded: dict[tuple[int, float], dict] = {}
    for stg in MULTISCALE_SHAPING_SCHEDULE["stages"]:
        for p_cfg in stg["passes"]:
            c_idx = int(p_cfg["chart_idx"])
            spd = float(p_cfg["scroll_speed"])
            if (c_idx, spd) not in train_encoded:
                train_encoded[(c_idx, spd)] = encode_chart_flyvis_gpu(
                    train_charts[c_idx],
                    scroll_speed=spd,
                    cache_dir=stream_cache,
                    tag=f"train_dense_{c_idx}_s{int(spd)}",
                    encoder=encoder,
                )

    t_train0 = time.perf_counter()
    trained_state, train_history = train_multiscale_osu_brain(
        train_charts, train_encoded, connectomes=connectomes, seed=7201
    )
    train_wall_s = round(time.perf_counter() - t_train0, 2)

    weights_path = save_trained_weights_npz(out_dir / "multiscale_fly_weights.npz", {7201: trained_state})

    # 2. Held-out Scroll-Speed Interpolation (20, 22, 25, 27, 30)
    interp_chart = make_synthetic_4k_chart(seed=9201, mode="mixed", duration_s=45.0, bpm=145.0, title="Eval Interp Mix")
    scroll_interp: dict[str, dict] = {}
    gpu_bench_row = None
    for spd in INTERP_SCROLL_SPEEDS:
        enc_i = encode_chart_flyvis_gpu(
            interp_chart,
            scroll_speed=float(spd),
            cache_dir=stream_cache,
            tag=f"eval_interp_s{int(spd)}",
            encoder=encoder,
        )
        if int(spd) == 25:
            # Measure fresh uncached GPU throughput on a 60s reference if needed, or exact timing from interp_chart
            fresh_chart = make_synthetic_4k_chart(seed=9299, mode="mixed", duration_s=60.0, bpm=150.0, title="GPU Bench 60s")
            enc_60 = encode_chart_flyvis_gpu(fresh_chart, scroll_speed=25.0, cache_dir=None, encoder=encoder)
            gpu_bench_row = dict(
                frames=int(enc_60["frames"]),
                unique_tiles=int(enc_60["unique_tiles"]),
                duration_s=round(enc_60["frames"] * 0.005, 2),
                encode_wall_s=float(enc_60["encode_wall_s"]),
                s_per_60s_map=round(float(enc_60["encode_wall_s"]) * (12000.0 / max(enc_60["frames"], 1)), 3),
                encoder_init_s=encoder_init_s,
            )
        app_ms, v_px = scroll_speed_geometry(float(spd))
        ev = evaluate_osu_chart(
            enc_i, interp_chart, trained_state, connectomes=connectomes, rng_seed=9200 + int(spd), audio_seed=9201
        )
        scroll_interp[str(int(spd))] = dict(
            scroll_speed=float(spd),
            approach_ms=round(app_ms, 2),
            v_px_per_ms=round(v_px, 5),
            is_anchor=bool(spd in ANCHOR_SCROLL_SPEEDS),
            **ev,
        )

    # 3. Fixed-Scroll (S = 25) True Note-Density (NPS) Scaling (1D COBA + MANC 3D)
    nps_scaling: dict[str, dict] = {}
    for nps_val in NPS_BENCH_LEVELS:
        ch_nps = make_synthetic_4k_chart(
            seed=9300 + int(nps_val), mode="nps", duration_s=30.0, bpm=150.0, nps=float(nps_val), title=f"Eval {nps_val} NPS"
        )
        enc_nps = encode_chart_flyvis_gpu(
            ch_nps, scroll_speed=25.0, cache_dir=stream_cache, tag=f"eval_nps_{nps_val}_s25", encoder=encoder
        )
        ev_1d = evaluate_osu_chart(
            enc_nps, ch_nps, trained_state, connectomes=connectomes, rng_seed=9300 + int(nps_val), audio_seed=9300 + int(nps_val)
        )
        ev_manc = evaluate_osu_chart(
            enc_nps, ch_nps, trained_state, connectomes=connectomes,
            rng_seed=9300 + int(nps_val), audio_seed=9300 + int(nps_val),
            manc_3d=True, manc_mode="tethered", mconn=mconn, ro_sel=ro_sel,
        )
        nps_scaling[str(int(nps_val))] = dict(nps=int(nps_val), coba_1d=ev_1d, manc_3d=ev_manc)

    # 4. All-Note-Types Breakdown (S = 25)
    note_types: dict[str, dict] = {}
    for nt_idx, nt_mode in enumerate(("singles", "chords_2", "chords_34", "long_notes")):
        ch_nt = make_synthetic_4k_chart(
            seed=9400 + nt_idx, mode=nt_mode, duration_s=30.0, bpm=136.0, title=f"Eval {nt_mode}"
        )
        enc_nt = encode_chart_flyvis_gpu(
            ch_nt, scroll_speed=25.0, cache_dir=stream_cache, tag=f"eval_nt_{nt_mode}_s25", encoder=encoder
        )
        note_types[nt_mode] = evaluate_osu_chart(
            enc_nt, ch_nt, trained_state, connectomes=connectomes, rng_seed=9400 + nt_idx, audio_seed=9400 + nt_idx
        )

    # 5. 2-Run Tournament Demo: Real .osu v14 Files (Practiced Pool vs Unseen Sight-Read)
    pool_specs = [
        ("pool_1.osu", 9501, 128.0, 45.0, "Pool 1 (128 BPM Mixed)"),
        ("pool_2.osu", 9502, 152.0, 45.0, "Pool 2 (152 BPM Streams & Chords)"),
        ("pool_3.osu", 9503, 172.0, 45.0, "Pool 3 (172 BPM Dense + Quads + LNs)"),
    ]
    pool_charts: list[OsuChart] = []
    pool_encoded: list[dict] = []
    for fname, c_seed, bpm_v, dur_s, title_s in pool_specs:
        ch = make_synthetic_4k_chart(seed=c_seed, mode="mixed", duration_s=dur_s, bpm=bpm_v, title=title_s)
        osu_p = write_osu_4k(ch, maps_dir / fname)
        parsed = parse_osu_4k(osu_p)
        pool_charts.append(parsed)
        pool_encoded.append(
            encode_chart_flyvis_gpu(parsed, scroll_speed=25.0, cache_dir=stream_cache, tag=f"tourn_{osu_p.stem}_s25", encoder=encoder)
        )

    unseen_ch = make_synthetic_4k_chart(seed=9601, mode="mixed", duration_s=50.0, bpm=160.0, title="Unseen Human Pick (160 BPM)")
    unseen_osu_p = write_osu_4k(unseen_ch, maps_dir / "unseen_human_pick.osu")
    unseen_parsed = parse_osu_4k(unseen_osu_p)
    unseen_enc = encode_chart_flyvis_gpu(
        unseen_parsed, scroll_speed=25.0, cache_dir=stream_cache, tag="tourn_unseen_human_pick_s25", encoder=encoder
    )

    # Run 2: Unseen Sight-Read (zero practice on unseen_human_pick.osu)
    unseen_sight_read = evaluate_osu_chart(
        unseen_enc, unseen_parsed, trained_state, connectomes=connectomes, rng_seed=9601, audio_seed=9601
    )
    pool_pre = [
        evaluate_osu_chart(enc, ch, trained_state, connectomes=connectomes, rng_seed=9500 + i, audio_seed=9500 + i)
        for i, (ch, enc) in enumerate(zip(pool_charts, pool_encoded))
    ]

    # Run 1: Practiced Pool (3 spaced practice sessions strictly on pool_1..pool_3.osu)
    practiced_state, practice_logs = practice_osu_pool(
        pool_charts, pool_encoded, scroll_speed=25.0, init_state=trained_state, n_sessions=3, connectomes=connectomes
    )
    save_trained_weights_npz(runs_dir / "practiced_fly_weights.npz", {7201: practiced_state})
    pool_post = [
        evaluate_osu_chart(enc, ch, practiced_state, connectomes=connectomes, rng_seed=9500 + i, audio_seed=9500 + i)
        for i, (ch, enc) in enumerate(zip(pool_charts, pool_encoded))
    ]
    unseen_after_pool = evaluate_osu_chart(
        unseen_enc, unseen_parsed, practiced_state, connectomes=connectomes, rng_seed=9601, audio_seed=9601
    )

    pool_pre_mean_acc = float(np.mean([r["trained"]["combined_lazer_acc"] for r in pool_pre]))
    pool_post_mean_acc = float(np.mean([r["trained"]["combined_lazer_acc"] for r in pool_post]))
    pool_pre_mean_ex = float(np.mean([r["trained"]["exact_keys"] for r in pool_pre]))
    pool_post_mean_ex = float(np.mean([r["trained"]["exact_keys"] for r in pool_post]))

    entries = [
        ["Run 2: Unseen Sight-Read (`unseen_human_pick.osu`, 0 practice)", dict(bpm=unseen_parsed.bpm, **unseen_sight_read)],
        ["Run 1 Pre: Pool Mean (`pool_1..3.osu`, sight-read)", dict(
            bpm=float(np.mean([c.bpm for c in pool_charts])),
            trained=dict(
                combined_lazer_acc=pool_pre_mean_acc,
                exact_keys=pool_pre_mean_ex,
                tap_lazer_acc=float(np.mean([r["trained"]["tap_lazer_acc"] for r in pool_pre])),
                ln_head_acc=float(np.mean([r["trained"]["ln_head_acc"] for r in pool_pre])),
                ln_tail_acc=float(np.mean([r["trained"]["ln_tail_acc"] for r in pool_pre])),
                mean_dt_ms=round(float(np.mean([r["trained"]["mean_dt_ms"] for r in pool_pre if r["trained"]["mean_dt_ms"] is not None])), 2),
            ),
            rotated=dict(
                combined_lazer_acc=float(np.mean([r["rotated"]["combined_lazer_acc"] for r in pool_pre])),
                exact_keys=float(np.mean([r["rotated"]["exact_keys"] for r in pool_pre])),
            ),
        )],
    ]
    for i, (ch, ev) in enumerate(zip(pool_charts, pool_post), start=1):
        entries.append([f"Run 1 Post: `pool_{i}.osu` (after 3 sessions)", dict(bpm=ch.bpm, **ev)])
    entries.append([
        "Run 1 Post: Pool Mean (`pool_1..3.osu`, practiced)", dict(
            bpm=float(np.mean([c.bpm for c in pool_charts])),
            trained=dict(
                combined_lazer_acc=pool_post_mean_acc,
                exact_keys=pool_post_mean_ex,
                tap_lazer_acc=float(np.mean([r["trained"]["tap_lazer_acc"] for r in pool_post])),
                ln_head_acc=float(np.mean([r["trained"]["ln_head_acc"] for r in pool_post])),
                ln_tail_acc=float(np.mean([r["trained"]["ln_tail_acc"] for r in pool_post])),
                mean_dt_ms=round(float(np.mean([r["trained"]["mean_dt_ms"] for r in pool_post if r["trained"]["mean_dt_ms"] is not None])), 2),
            ),
            rotated=dict(
                combined_lazer_acc=float(np.mean([r["rotated"]["combined_lazer_acc"] for r in pool_post])),
                exact_keys=float(np.mean([r["rotated"]["exact_keys"] for r in pool_post])),
            ),
        ),
    ])
    entries.append(["Post-Pool Transfer (`unseen_human_pick.osu`)", dict(bpm=unseen_parsed.bpm, **unseen_after_pool)])

    summary = dict(
        study="osu-arena-001",
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        train_wall_s=train_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        gpu_throughput=gpu_bench_row,
        training_history=train_history,
        scroll_speed_interpolation=scroll_interp,
        nps_scaling_s25=nps_scaling,
        note_types_s25=note_types,
        tournament_demo=dict(
            pool_pre_mean_acc=pool_pre_mean_acc,
            pool_post_mean_acc=pool_post_mean_acc,
            practice_gain_acc=round(pool_post_mean_acc - pool_pre_mean_acc, 5),
            pool_pre_mean_exact=pool_pre_mean_ex,
            pool_post_mean_exact=pool_post_mean_ex,
            practice_gain_exact=round(pool_post_mean_ex - pool_pre_mean_ex, 5),
            unseen_sight_read=unseen_sight_read,
            unseen_after_pool=unseen_after_pool,
            pool_pre=pool_pre,
            pool_post=pool_post,
            practice_logs=practice_logs,
            entries=entries,
        ),
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-arena-001",
            git=_safe_git_rev(),
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            schedule=MULTISCALE_SHAPING_SCHEDULE,
            cfg=OSU_ARENA_CFG,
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
# 6. CLI Entrypoint for Real `.osu` 4K Beatmaps
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="osu!mania 4K Biological Fly Arena (`osu-arena-001`)")
    parser.add_argument("--practice", nargs="+", help="Practice on 1+ `.osu` 4K beatmap files")
    parser.add_argument("--play", type=str, help="Play an unseen `.osu` 4K beatmap file")
    parser.add_argument("--scroll-speed", type=float, default=25.0, help="osu!mania scroll speed (15..35, default 25)")
    parser.add_argument("--weights", type=str, default=str(MULTISCALE_WEIGHTS_NPZ), help="Initial weights `.npz`")
    parser.add_argument("--out", type=str, default=str(PRACTICED_WEIGHTS_NPZ), help="Output weights `.npz` for --practice")
    parser.add_argument("--sessions", type=int, default=3, help="Number of practice sessions for --practice")
    parser.add_argument("--manc-3d", action="store_true", help="Run 1,394-neuron MANC v1.2.3 + 3D MuJoCo body on --play")
    parser.add_argument("--manc-mode", type=str, default="tethered", choices=("tethered", "compliant"))
    parser.add_argument("--cache-dir", type=str, default=str(RUNS_ROOT / "cli_cache"), help="Cache dir for FlyVis `.npy` streams")
    parser.add_argument("--run-study", action="store_true", help="Run full `osu-arena-001` training + benchmark study")
    args = parser.parse_args(argv)

    if args.run_study:
        res = run_full_study()
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "s_per_60s_map": res["gpu_throughput"]["s_per_60s_map"],
            "weights_bytes": res["weights_bytes"],
        }, indent=2))
        return 0

    if not args.practice and not args.play:
        parser.error("Specify --practice, --play, or --run-study")

    weights_p = Path(args.weights)
    init_state = load_trained_weights_npz(weights_p, seed=7201) if weights_p.exists() else None
    connectomes = load_v2_connectomes()
    encoder = OsuFlyVisEncoder()
    cache_dir = Path(args.cache_dir)

    if args.practice:
        charts = [parse_osu_4k(p) for p in args.practice]
        enc_list = [
            encode_chart_flyvis_gpu(ch, scroll_speed=args.scroll_speed, cache_dir=cache_dir, encoder=encoder)
            for ch in charts
        ]
        st, logs = practice_osu_pool(
            charts,
            enc_list,
            scroll_speed=args.scroll_speed,
            init_state=init_state,
            n_sessions=args.sessions,
            connectomes=connectomes,
        )
        out_p = save_trained_weights_npz(Path(args.out), {7201: st})
        print(json.dumps({
            "mode": "practice",
            "maps": [str(p) for p in args.practice],
            "scroll_speed": float(args.scroll_speed),
            "sessions": int(args.sessions),
            "weights_out": str(out_p),
            "final_session_logs": logs[-len(charts):],
        }, indent=2))
        return 0

    chart = parse_osu_4k(args.play)
    t0 = time.perf_counter()
    enc = encode_chart_flyvis_gpu(chart, scroll_speed=args.scroll_speed, cache_dir=cache_dir, encoder=encoder)
    flyvis_wall_s = round(time.perf_counter() - t0, 3)

    ev = evaluate_osu_chart(
        enc,
        chart,
        init_state,
        connectomes=connectomes,
        manc_3d=bool(args.manc_3d),
        manc_mode=args.manc_mode,
    )
    tr = ev["trained"]
    ro = ev["rotated"]
    report = {
        "mode": "play",
        "map": str(args.play),
        "title": chart.title,
        "bpm": round(chart.bpm, 2),
        "scroll_speed": float(args.scroll_speed),
        "manc_3d": bool(args.manc_3d),
        "flyvis_wall_s": flyvis_wall_s,
        "brain_wall_s": tr.get("brain_wall_s"),
        "manc_wall_s": tr.get("manc_wall_s"),
        "combined_lazer_acc": round(tr["combined_lazer_acc"] * 100.0, 2),
        "tap_lazer_acc": round(tr["tap_lazer_acc"] * 100.0, 2) if tr["tap_lazer_acc"] is not None else None,
        "ln_head_acc": round(tr["ln_head_acc"] * 100.0, 2) if tr["ln_head_acc"] is not None else None,
        "ln_tail_acc": round(tr["ln_tail_acc"] * 100.0, 2) if tr["ln_tail_acc"] is not None else None,
        "ln_hold_coverage": round(tr["ln_hold_coverage"] * 100.0, 2) if tr["ln_hold_coverage"] is not None else None,
        "exact_keys": round(tr["exact_keys"] * 100.0, 2),
        "utility": round(tr["utility"], 4),
        "mean_dt_ms": tr["mean_dt_ms"],
        "judgment_counts": dict(zip(JUDGMENT_NAMES, tr["judgment_counts"])),
        "rotated_lazer_acc": round(ro["combined_lazer_acc"] * 100.0, 2),
        "rotated_exact_keys": round(ro["exact_keys"] * 100.0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
