"""Phase 1 Multi-Scroll-Speed (`S = 20–30`) Training & Audit on User's 7 Real `.osu` Maps (`osu-user-pool-multispeed-001`).

Extends Phase 2 (`synapses/osu_miss_reduction.py`, `MISS_REDUCED_CFG`, `19/19` biophysical gates PASS)
across the full scroll-speed ladder `S = 20, 25, 28, 30` (with blind interpolation at `S = 22, 27`
and blind unseen chart `unseen_human_pick.osu` across `S = 20..30`) using `Level5V2CudaSRAM`:
  1. **Step 1A — Memory-Safe Resumable Multi-Speed Encoding (`OsuUserPoolEncoder`, `fp32`)**:
     Reuses cached `S = 28.0` streams in `runs/osu-user-maps/streams_s28/` without re-encoding,
     and streams `S = 20.0, 25.0, 30.0` (all 7 user maps) plus `streams_eval_interp/`
     (`01_aiae_nm` & `04_cc_omega` at `S = 22, 27`, and `unseen_human_pick.osu` at `S = 20, 22, 25, 27, 30`).
     Releases `FlyVis` GPU memory before initializing `Level5V2CudaSRAM`.
  2. **Step 1B — Pre-Training Multi-Speed Baseline Audit**:
     Evaluates `miss_reduced_s28_weights.npz` across all 7 maps × 4 anchor speeds `(20, 25, 28, 30)`.
  3. **Step 1C — Parallel `B = 8` Interleaved Multi-Speed Biological Training Sweep**:
     Trains 8 biological schedules concurrently on `Level5V2CudaSRAM` (`chunk_frames=1000`,
     `max_chunk_replay_s < 0.5 s`) with `120 s` `rest_consolidation_step` between maps:
       - Mixes starting weights (`miss_reduced_s28_weights.npz` vs `multiscale_fly_weights.npz`),
       - Mixes interleaved speed orderings (`20 -> 25 -> 28 -> 30` per pass vs rotating speed per map per pass),
       - Covers `6–8` passes across 3-stage shaping (`stage1_hit_first` -> `stage2_tighten_timing` -> `stage3_od9_polish`),
       - Includes 2 arms with gentler `g_vis_dn_ns` (`0.90–0.95`) & stronger Stage-3 `omission_drive` (`0.32–0.38`)
         to tighten sparse-map `dn/n`.
     Selects the single best unified brain strictly on the 7-map × 4-anchor-speed pool, and verifies
     `19/19` biophysical gates + `tonic4` gate + CUDA-vs-CPU parity on the winning config.
  4. **Step 1D — Complete Final Audit & `MANC v1.2.3` 3D Verification**:
     Evaluates the winning unified brain (`multispeed_pool_20_30_weights.npz`) across:
       - All 7 maps × 4 anchor speeds (`20, 25, 28, 30`) with `rotated` & `visual_off` controls,
       - Blind speed interpolation (`22, 27`) on `01_aiae_nm` and `04_cc_omega`,
       - Blind unseen chart (`unseen_human_pick.osu`) across `20, 22, 25, 27, 28, 30` ONCE,
       - `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replays on `01_aiae_nm` (`S = 20, 25, 30`) and `04_cc_omega` (`S = 25`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_cuda_sram import Level5V2CudaSRAM
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import (
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
)
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes, verify_all_v2_gates
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_mania_fly_arena import (
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_miss_reduction import (
    MISS_REDUCED_CFG,
    WEIGHTS_OUT_NPZ as MISS_REDUCED_WEIGHTS_NPZ,
    _score_episode_full,
    _summarize_pool_evals,
    verify_miss_reduced_gates_and_parity,
)
from .osu_user_pool_champion import (
    REST_STD,
    STAGE1_U6,
    STAGE1_W5,
    STAGE2_U6,
    STAGE2_W5,
    STAGE3_U6,
    STAGE3_W5,
    load_cached_s28_stream,
)
from .osu_user_pool_trainer import (
    MULTISCALE_WEIGHTS_NPZ,
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
    OsuUserPoolEncoder,
    encode_chart_with_tonic_gpu,
)


# ---------------------------------------------------------------------------
# Constants, Paths, Speed Ladders & 8-Arm Biological Schedules
# ---------------------------------------------------------------------------

ANCHOR_SPEEDS: tuple[float, ...] = (20.0, 25.0, 28.0, 30.0)
INTERP_SPEEDS: tuple[float, ...] = (22.0, 27.0)
INTERP_SLUGS: tuple[str, ...] = ("01_aiae_nm", "04_cc_omega")
UNSEEN_SPEED_LADDER: tuple[float, ...] = (20.0, 22.0, 25.0, 27.0, 28.0, 30.0)

STREAMS_S20_DIR = Path("runs/osu-user-maps/streams_s20")
STREAMS_S25_DIR = Path("runs/osu-user-maps/streams_s25")
STREAMS_S30_DIR = Path("runs/osu-user-maps/streams_s30")
STREAMS_INTERP_DIR = Path("runs/osu-user-maps/streams_eval_interp")

OUT_DIR = Path("results/osu-user-pool-multispeed-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "multispeed_pool_20_30_weights.npz"

MANC_MULTISPEED_TARGETS: tuple[tuple[str, float], ...] = (
    ("01_aiae_nm", 20.0),
    ("01_aiae_nm", 25.0),
    ("01_aiae_nm", 30.0),
    ("04_cc_omega", 25.0),
)


def speed_tag(slug: str, speed: float) -> str:
    """Canonical stream filename stem `{slug}_s{int}` matching `streams_s28/`."""
    return f"{slug}_s{int(round(float(speed)))}"


def stream_dir_for(slug: str, speed: float) -> Path:
    """Return the canonical git-ignored stream directory for `(slug, speed)`."""
    spd = float(speed)
    if abs(spd - 28.0) < 1e-6:
        return STREAMS_S28_DIR
    if slug != "unseen_human_pick":
        if abs(spd - 20.0) < 1e-6:
            return STREAMS_S20_DIR
        if abs(spd - 25.0) < 1e-6:
            return STREAMS_S25_DIR
        if abs(spd - 30.0) < 1e-6:
            return STREAMS_S30_DIR
    return STREAMS_INTERP_DIR


def _make_ms_pass(
    p_num: int,
    stage: str,
    windows_5: tuple[float, ...],
    utility_6: tuple[float, ...],
    rate: float,
    omission_drive: float,
    miss_drive: float,
    speeds_per_map: tuple[float, ...],
) -> dict:
    if len(speeds_per_map) != len(USER_POOL_MAPS):
        raise ValueError(f"Expected {len(USER_POOL_MAPS)} speeds per pass, got {len(speeds_per_map)}")
    return {
        "pass": int(p_num),
        "stage": str(stage),
        "windows_5": windows_5,
        "utility_6": utility_6,
        "rate": float(rate),
        "omission_drive": float(omission_drive),
        "miss_drive": float(miss_drive),
        "speeds_per_map": [float(s) for s in speeds_per_map],
        "rest": dict(REST_STD),
    }


def _seq_speeds(pass_idx: int) -> tuple[float, ...]:
    """Sequential `20 -> 25 -> 28 -> 30` speed across passes."""
    s = float(ANCHOR_SPEEDS[pass_idx % len(ANCHOR_SPEEDS)])
    return tuple([s] * len(USER_POOL_MAPS))


def _rot_speeds(pass_idx: int, offset: int = 0) -> tuple[float, ...]:
    """Rotating `(20, 25, 28, 30)` speed per map within each pass."""
    n = len(ANCHOR_SPEEDS)
    return tuple(float(ANCHOR_SPEEDS[(pass_idx + mi + offset) % n]) for mi in range(len(USER_POOL_MAPS)))


ARM_SPECS: list[dict] = [
    {
        "name": "ms_8pass_rot_multi_std",
        "label": "8-Pass Rotating Speeds/Map (multiscale init, MISS_REDUCED_CFG)",
        "init_weights": "multiscale",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.18, 0.10, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.20, 0.12, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 6.0, 0.22, 0.14, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.24, 0.15, _rot_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.6, 0.25, 0.15, _rot_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.26, 0.16, _rot_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.8, 0.27, 0.16, _rot_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.28, 0.16, _rot_speeds(3)),
        ],
    },
    {
        "name": "ms_8pass_rot_missred_std",
        "label": "8-Pass Rotating Speeds/Map (miss_reduced_s28 init, MISS_REDUCED_CFG)",
        "init_weights": "miss_reduced_s28",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.18, 0.10, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.0, 0.20, 0.12, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.22, 0.14, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.8, 0.24, 0.15, _rot_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.8, 0.25, 0.15, _rot_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.16, _rot_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.4, 0.27, 0.16, _rot_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.0, 0.28, 0.16, _rot_speeds(3)),
        ],
    },
    {
        "name": "ms_8pass_seq_multi_std",
        "label": "8-Pass Sequential 20->25->28->30 (multiscale init, MISS_REDUCED_CFG)",
        "init_weights": "multiscale",
        "speed_ordering": "seq_20_25_28_30",
        "cfg_overrides": {},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.18, 0.10, _seq_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.20, 0.12, _seq_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 6.0, 0.22, 0.14, _seq_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.24, 0.15, _seq_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.6, 0.25, 0.15, _seq_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.26, 0.16, _seq_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.8, 0.27, 0.16, _seq_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.28, 0.16, _seq_speeds(3)),
        ],
    },
    {
        "name": "ms_8pass_seq_missred_std",
        "label": "8-Pass Sequential 20->25->28->30 (miss_reduced_s28 init, MISS_REDUCED_CFG)",
        "init_weights": "miss_reduced_s28",
        "speed_ordering": "seq_20_25_28_30",
        "cfg_overrides": {},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.18, 0.10, _seq_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.0, 0.20, 0.12, _seq_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.22, 0.14, _seq_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.8, 0.24, 0.15, _seq_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.8, 0.25, 0.15, _seq_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.16, _seq_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.4, 0.27, 0.16, _seq_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.0, 0.28, 0.16, _seq_speeds(3)),
        ],
    },
    {
        "name": "ms_6pass_rot_missred_fast",
        "label": "6-Pass Rotating Speeds/Map (miss_reduced_s28 init, fast consolidate)",
        "init_weights": "miss_reduced_s28",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {"homeo_rate": 0.0014, "ltm_anchor_rate": 0.030},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.0, 0.18, 0.10, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.2, 0.20, 0.12, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.5, 0.22, 0.14, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.2, 0.24, 0.15, _rot_speeds(3)),
            _make_ms_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.16, _rot_speeds(0, offset=2)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.28, 0.16, _rot_speeds(1, offset=2)),
        ],
    },
    {
        "name": "ms_6pass_rot_multi_lowom",
        "label": "6-Pass Rotating Speeds/Map Low-Omission (multiscale init)",
        "init_weights": "multiscale",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.028},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.5, 0.14, 0.09, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.16, 0.11, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.18, 0.12, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.20, 0.13, _rot_speeds(3)),
            _make_ms_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.22, 0.14, _rot_speeds(0, offset=2)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.4, 0.24, 0.14, _rot_speeds(1, offset=2)),
        ],
    },
    {
        "name": "ms_8pass_rot_multi_clean_dn95",
        "label": "8-Pass Rotating + g_vis_dn=0.95 & Stage-3 Omission 0.34 (multiscale init)",
        "init_weights": "multiscale",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {"g_vis_dn_ns": 0.95, "homeo_rate": 0.0015},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.12, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.22, 0.13, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 6.0, 0.25, 0.15, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.27, 0.16, _rot_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.6, 0.29, 0.16, _rot_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.32, 0.17, _rot_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.8, 0.34, 0.18, _rot_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.34, 0.18, _rot_speeds(3)),
        ],
    },
    {
        "name": "ms_8pass_rot_missred_clean_dn90",
        "label": "8-Pass Rotating + g_vis_dn=0.90 & Stage-3 Omission 0.38 (miss_reduced_s28 init)",
        "init_weights": "miss_reduced_s28",
        "speed_ordering": "rotating_per_map",
        "cfg_overrides": {"g_vis_dn_ns": 0.90, "homeo_rate": 0.0014},
        "schedule": [
            _make_ms_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.20, 0.12, _rot_speeds(0)),
            _make_ms_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.0, 0.22, 0.13, _rot_speeds(1)),
            _make_ms_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.8, 0.25, 0.15, _rot_speeds(2)),
            _make_ms_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.8, 0.28, 0.16, _rot_speeds(3)),
            _make_ms_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.8, 0.31, 0.17, _rot_speeds(0)),
            _make_ms_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.35, 0.18, _rot_speeds(1)),
            _make_ms_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.4, 0.38, 0.18, _rot_speeds(2)),
            _make_ms_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.0, 0.38, 0.18, _rot_speeds(3)),
        ],
    },
]


def build_multispeed_cfg(**overrides) -> dict:
    """Return `MISS_REDUCED_CFG` with optional biological parameter overrides."""
    cfg = dict(MISS_REDUCED_CFG)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------
# 1. Step 1A: Resumable Multi-Speed Stream Encoding & Cached Loader
# ---------------------------------------------------------------------------

def load_cached_speed_stream(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
    *,
    streams_dir: Path | None = None,
    verify_sha: bool = True,
) -> dict:
    """Load pre-encoded `(kc_l, kc_r, dn4, tonic4)` at `scroll_speed` without touching GPU."""
    cdir = streams_dir if streams_dir is not None else stream_dir_for(slug, scroll_speed)
    tag = speed_tag(slug, scroll_speed)
    meta_path = cdir / f"{tag}.json"
    kl_path = cdir / f"{tag}_kc_l.npy"
    kr_path = cdir / f"{tag}_kc_r.npy"
    d4_path = cdir / f"{tag}_dn4.npy"
    t4_path = cdir / f"{tag}_tonic4.npy"
    for p in (meta_path, kl_path, kr_path, d4_path, t4_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing cached multi-speed stream artifact: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf8"))
    if meta.get("chart_digest") != chart.digest():
        raise ValueError(f"Digest mismatch for {tag}: {meta.get('chart_digest')} != {chart.digest()}")
    if abs(float(meta.get("scroll_speed", -1.0)) - float(scroll_speed)) > 1e-6:
        raise ValueError(f"Scroll speed mismatch for {tag}: {meta.get('scroll_speed')} != {scroll_speed}")
    if verify_sha:
        files_meta = meta.get("files", {})
        for key, path in (("kc_l", kl_path), ("kc_r", kr_path), ("dn4", d4_path), ("tonic4", t4_path)):
            if files_meta.get(key) != sha(path):
                raise ValueError(f"SHA256 mismatch for {path}")

    targets_per_key, ln_intervals_per_key, _total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    kc_l = np.load(kl_path, mmap_mode="r")
    kc_r = np.load(kr_path, mmap_mode="r")
    dn4 = np.load(d4_path, mmap_mode="r")
    tonic4 = np.load(t4_path, mmap_mode="r")
    return dict(
        kc_l=kc_l,
        kc_r=kc_r,
        dn4=dn4,
        tonic4=tonic4,
        targets_per_key=targets_per_key,
        ln_intervals_per_key=ln_intervals_per_key,
        lead_in_ms=int(meta.get("lead_in_ms", lead_in_ms)),
        frames=int(meta.get("frames", len(kc_l))),
        unique_tiles=int(meta.get("unique_tiles", len(kc_l))),
        encode_wall_s=float(meta.get("encode_wall_s", 0.0)),
        cached=True,
    )


def _stream_is_valid_on_disk(chart: OsuChart, slug: str, scroll_speed: float, cdir: Path) -> bool:
    tag = speed_tag(slug, scroll_speed)
    meta_path = cdir / f"{tag}.json"
    kl_path = cdir / f"{tag}_kc_l.npy"
    kr_path = cdir / f"{tag}_kc_r.npy"
    d4_path = cdir / f"{tag}_dn4.npy"
    t4_path = cdir / f"{tag}_tonic4.npy"
    if not all(p.exists() for p in (meta_path, kl_path, kr_path, d4_path, t4_path)):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if meta.get("chart_digest") != chart.digest():
            return False
        if abs(float(meta.get("scroll_speed", -1.0)) - float(scroll_speed)) > 1e-6:
            return False
        files = meta.get("files", {})
        for k, p in (("kc_l", kl_path), ("kc_r", kr_path), ("dn4", d4_path), ("tonic4", t4_path)):
            if files.get(k) != sha(p):
                return False
        return True
    except Exception:
        return False


def encode_all_multispeed_streams(
    *,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
) -> dict:
    """Resumably encode all required multi-speed `fp32` `FlyVis + tonic4` streams on RTX 3080.

    - Reuses `runs/osu-user-maps/streams_s28/` directly without re-encoding `S = 28.0`.
    - Encodes all 7 pool maps at `S = 20.0, 25.0, 30.0` into `streams_s20/`, `streams_s25/`, `streams_s30/`.
    - Encodes `01_aiae_nm` & `04_cc_omega` at `S = 22.0, 27.0` and `unseen_human_pick.osu` at
      `S = 20.0, 22.0, 25.0, 27.0, 30.0` into `streams_eval_interp/`.
    - Explicitly frees the `OsuUserPoolEncoder` GPU model and calls `torch.cuda.empty_cache()` before returning.
    """
    t0 = time.perf_counter()
    pool_charts: dict[str, OsuChart] = {
        slug: parse_osu_4k(pool_dir / fname) for slug, fname, _star in USER_POOL_MAPS
    }
    unseen_chart = parse_osu_4k(unseen_path)

    targets: list[tuple[str, OsuChart, float, Path]] = []
    for spd in (20.0, 25.0, 30.0):
        cdir = stream_dir_for("01_aiae_nm", spd)
        for slug, _fn, _st in USER_POOL_MAPS:
            targets.append((slug, pool_charts[slug], spd, cdir))
    for spd in INTERP_SPEEDS:
        for slug in INTERP_SLUGS:
            targets.append((slug, pool_charts[slug], spd, STREAMS_INTERP_DIR))
    for spd in UNSEEN_SPEED_LADDER:
        if abs(spd - 28.0) < 1e-6:
            continue  # already permanently cached in streams_s28/
        targets.append(("unseen_human_pick", unseen_chart, spd, STREAMS_INTERP_DIR))

    # Verify existing S=28 streams first (zero re-encode)
    s28_frames = 0
    for slug, ch in list(pool_charts.items()) + [("unseen_human_pick", unseen_chart)]:
        enc28 = load_cached_s28_stream(ch, f"{slug}_s28", streams_dir=STREAMS_S28_DIR, verify_sha=True)
        s28_frames += int(enc28["frames"])

    need_gpu = any(not _stream_is_valid_on_disk(ch, slug, spd, cdir) for slug, ch, spd, cdir in targets)
    encoder: OsuUserPoolEncoder | None = None
    enc_init_s = 0.0
    if need_gpu:
        ti0 = time.perf_counter()
        encoder = OsuUserPoolEncoder()
        enc_init_s = round(time.perf_counter() - ti0, 3)

    rows: list[dict] = []
    newly_encoded = 0
    already_cached = 0
    total_new_frames = 0
    total_all_frames = 0

    try:
        for idx, (slug, ch, spd, cdir) in enumerate(targets, start=1):
            tag = speed_tag(slug, spd)
            enc = encode_chart_with_tonic_gpu(
                ch,
                scroll_speed=spd,
                cache_dir=cdir,
                tag=tag,
                encoder=encoder,
            )
            was_cached = bool(enc.get("cached", False))
            frames = int(enc["frames"])
            total_all_frames += frames
            if was_cached:
                already_cached += 1
            else:
                newly_encoded += 1
                total_new_frames += frames
            rows.append(
                dict(
                    slug=slug,
                    scroll_speed=spd,
                    tag=tag,
                    cache_dir=str(cdir),
                    frames=frames,
                    encode_wall_s=float(enc.get("encode_wall_s", 0.0)),
                    cached=was_cached,
                )
            )
            status_str = "CACHED" if was_cached else f"{enc['encode_wall_s']:.1f}s"
            print(
                f"  [encode {idx:02d}/{len(targets)}] {tag} -> {cdir.name}/ "
                f"({frames:,} frames, {status_str})",
                flush=True,
            )
    finally:
        if encoder is not None:
            del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall_s = round(time.perf_counter() - t0, 2)
    return dict(
        encoder_init_s=enc_init_s,
        wall_s=wall_s,
        targets_total=len(targets),
        newly_encoded=newly_encoded,
        already_cached=already_cached,
        new_encoded_frames=total_new_frames,
        total_target_frames=total_all_frames,
        s28_reused_frames=s28_frames,
        streams=rows,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Speed Evaluation, Rest Consolidation & MANC 3D Replay Helpers
# ---------------------------------------------------------------------------

def _rest_worker_fn(args: tuple) -> tuple[np.ndarray, ...]:
    state, bconn, uconn, cfg, rest_kwargs = args
    return rest_consolidation_step(state, bconn, uconn, cfg, is_global=False, **rest_kwargs)


def _summarize_multispeed_anchor(by_speed_evals: dict[float, list[dict]], by_speed_vo: dict[float, list[dict]] | None = None) -> dict:
    """Summarize 7-map metrics per speed AND unified 4-anchor-speed (`28` episodes) totals."""
    per_speed: dict[str, dict] = {}
    all_evals: list[dict] = []
    all_vo: list[dict] = []
    for spd in ANCHOR_SPEEDS:
        evs = by_speed_evals[spd]
        sm = _summarize_pool_evals(evs)
        if by_speed_vo is not None and spd in by_speed_vo:
            vo_accs = [v["trained"]["combined_lazer_acc"] for v in by_speed_vo[spd]]
            sm["visual_off_lazer_acc"] = float(np.mean(vo_accs))
        per_speed[f"{int(round(spd))}"] = sm
        all_evals.extend(evs)
        if by_speed_vo is not None and spd in by_speed_vo:
            all_vo.extend(by_speed_vo[spd])

    overall = _summarize_pool_evals(all_evals)
    if all_vo:
        overall["visual_off_lazer_acc"] = float(np.mean([v["trained"]["combined_lazer_acc"] for v in all_vo]))
    return dict(per_speed=per_speed, overall=overall)


def _eval_single_brain_multispeed(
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
) -> tuple[dict[float, list[dict]], dict[float, list[dict]] | None]:
    """Evaluate one brain across all 7 maps × 4 anchor speeds (+ optional visual_off) via `B=5` or `B=4`."""
    B = len(ANCHOR_SPEEDS) + (1 if include_visual_off else 0)
    if B not in gpu_cache:
        gpu_cache[B] = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[B]

    by_speed: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    by_speed_vo: dict[float, list[dict]] | None = {s: [] for s in ANCHOR_SPEEDS} if include_visual_off else None

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        eps = []
        for spd in ANCHOR_SPEEDS:
            enc = pool_streams[(slug, spd)]
            eps.append(
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=enc["dn4"],
                    tonic4=enc["tonic4"],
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
            eps.append(
                dict(
                    kc_l=enc28["kc_l"],
                    kc_r=enc28["kc_r"],
                    dn4=enc28["dn4"],
                    tonic4=enc28["tonic4"],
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
        lead = int(pool_streams[(slug, 28.0)]["lead_in_ms"])
        for si, spd in enumerate(ANCHOR_SPEEDS):
            by_speed[spd].append(_score_episode_full(chart, res_b[si], lead, include_rotated=True))
        if include_visual_off and by_speed_vo is not None:
            vo_scored = _score_episode_full(chart, res_b[-1], lead, include_rotated=False)
            for spd in ANCHOR_SPEEDS:
                by_speed_vo[spd].append(vo_scored)

    return by_speed, by_speed_vo


def _eval_arms_multispeed_gpu(
    pool_charts: list[tuple[str, float, OsuChart]],
    pool_streams: dict[tuple[str, float], dict],
    eval_aud: dict[str, np.ndarray],
    states: list,
    cfgs: list[dict],
    gpu_cache: dict[int, Level5V2CudaSRAM],
    conns,
    fconn: dict,
) -> list[dict[float, list[dict]]]:
    """Evaluate all `B` arms simultaneously across all 7 maps × 4 anchor speeds."""
    B = len(states)
    if B not in gpu_cache:
        gpu_cache[B] = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[B]

    per_arm: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(B)]
    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(pool_charts):
            enc = pool_streams[(slug, spd)]
            eps = [
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=enc["dn4"],
                    tonic4=enc["tonic4"],
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=eval_aud[slug],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=False,
                    init_state=states[b],
                    cfg=cfgs[b],
                )
                for b in range(B)
            ]
            res_b = gpu.run_batch(eps)
            lead = int(enc["lead_in_ms"])
            for b in range(B):
                per_arm[b][spd].append(_score_episode_full(chart, res_b[b], lead, include_rotated=True))
    return per_arm


def _eval_chart_speed_ladder_pair(
    slug: str,
    chart: OsuChart,
    speeds: tuple[float, ...],
    base_state,
    base_cfg: dict,
    win_state,
    win_cfg: dict,
    gpu_cache: dict[int, Level5V2CudaSRAM],
    conns,
    fconn: dict,
    *,
    audio_seed: int,
    pool_dir: Path = POOL_DIR,
) -> dict[str, dict]:
    """Evaluate baseline vs winner (plus rotated & visual_off) across a speed ladder on one chart."""
    # Batch 3: [baseline_trained, winner_trained, winner_visual_off]
    if 3 not in gpu_cache:
        gpu_cache[3] = Level5V2CudaSRAM(3, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[3]

    out: dict[str, dict] = {}
    aud_cached: np.ndarray | None = None
    for spd in speeds:
        enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
        if aud_cached is None:
            dur_ms = int(enc["frames"]) * 5
            aud_cached = synthesize_chart_audio_1ms(
                chart, dur_ms, lead_in_ms=int(enc["lead_in_ms"]), seed=audio_seed
            ).astype(np.float32)

        res3 = gpu.run_batch(
            [
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=enc["dn4"],
                    tonic4=enc["tonic4"],
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=aud_cached,
                    seed=audio_seed,
                    rng_seed=audio_seed,
                    training=False,
                    visual_off=False,
                    init_state=base_state,
                    cfg=base_cfg,
                ),
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=enc["dn4"],
                    tonic4=enc["tonic4"],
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
                    dn4=enc["dn4"],
                    tonic4=enc["tonic4"],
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
        base_ev = _score_episode_full(chart, res3[0], lead, include_rotated=True)
        win_ev = _score_episode_full(chart, res3[1], lead, include_rotated=True)
        win_ev["visual_off"] = _score_episode_full(chart, res3[2], lead, include_rotated=False)["trained"]
        out[f"{int(round(spd))}"] = dict(
            scroll_speed=float(spd),
            approach_ms=round(scroll_speed_geometry(spd)[0], 2),
            baseline=base_ev,
            post=win_ev,
        )
    return out


def _worker_manc_3d_multispeed(task: tuple[str, float, tuple[np.ndarray, ...], dict, str]) -> tuple[str, dict]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay on `(slug, scroll_speed)` on CPU."""
    slug, spd, state, cfg, pool_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
    r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100
    aud = synthesize_chart_audio_1ms(
        chart, int(enc["frames"]) * 5, lead_in_ms=int(enc["lead_in_ms"]), seed=r_seed
    ).astype(np.float32)

    res_1d = run_v2_fast_cpu(
        enc["kc_l"],
        enc["kc_r"],
        enc["dn4"],
        enc["targets_per_key"],
        seed=r_seed,
        rng_seed=r_seed,
        training=False,
        init_state=state,
        cfg=cfg,
        connectomes=conns,
        fast_conn=fconn,
        aud_band=aud,
        tonic4=enc["tonic4"],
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


# ---------------------------------------------------------------------------
# 3. Markdown Report Renderer & Full Study Runner
# ---------------------------------------------------------------------------

def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "—"


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def render_readme(summary: dict) -> str:
    gate = summary["biophysical_gates"]
    base_ms = summary["baseline_s28_only_multispeed"]
    post_ms = summary["winner_multispeed"]
    b_ov = base_ms["overall"]
    p_ov = post_ms["overall"]

    lines = [
        "# Phase 1 Multi-Scroll-Speed (`S = 20–30`) Unified Fly Brain (`osu-user-pool-multispeed-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Multi-Speed Weights](multispeed_pool_20_30_weights.npz) · [Implementation](../../synapses/osu_user_pool_multispeed.py) · [Tests](../../tests/test_osu_user_pool_multispeed.py)",
        "",
        f"Unified multi-scroll-speed (`S = 20, 25, 28, 30`) biological training on the user's 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` total judgments across 4 anchor speeds) using `MISS_REDUCED_CFG` + `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`). Zero backprop, zero lookahead, zero unseen leakage.",
        "",
        "## 1. Biophysical Integrity & `19/19` Gate Verification",
        "",
        f"- **`verify_all_v2_gates(winning_cfg)`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **Tonic4 Gate**: `passed = {gate['tonic_gate']['passed']}`, `04_cc_omega` hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`**.",
        f"- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['01_aiae_nm']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
        "",
        "## 2. Before vs. After 7-Map Multi-Speed Anchor Scoreboard (`S = 20, 25, 28, 30`)",
        "",
        "| Speed | Brain | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | Tap Acc | LN Cov | `dn/n` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        bm = base_ms["per_speed"][sk]
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| `S = {sk}` | `miss_reduced_s28` (baseline) | {bm['miss_rate']*100:.2f}% ({bm['total_misses']:,}) | "
            f"{bm['combined_lazer_acc']*100:.2f}% | {bm['exact_keys']*100:.2f}% | {_fmt_pct(bm['tap_lazer_acc'])} | "
            f"{_fmt_pct(bm['ln_hold_coverage'])} | {bm['downs_per_note']:.2f} | {bm['rotated_lazer_acc']*100:.2f}% | "
            f"{bm['visual_off_lazer_acc']*100:.2f}% | `{bm['judgment_counts']}` |"
        )
        lines.append(
            f"| `S = {sk}` | **`multispeed_20_30` (winner)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | **{_fmt_pct(pm['tap_lazer_acc'])}** | "
            f"**{_fmt_pct(pm['ln_hold_coverage'])}** | {pm['downs_per_note']:.2f} | {pm['rotated_lazer_acc']*100:.2f}% | "
            f"{pm['visual_off_lazer_acc']*100:.2f}% | `{pm['judgment_counts']}` |"
        )
    lines.append(
        f"| **4-Speed Mean** | `miss_reduced_s28` (baseline) | {b_ov['miss_rate']*100:.2f}% ({b_ov['total_misses']:,}) | "
        f"{b_ov['combined_lazer_acc']*100:.2f}% | {b_ov['exact_keys']*100:.2f}% | {_fmt_pct(b_ov['tap_lazer_acc'])} | "
        f"{_fmt_pct(b_ov['ln_hold_coverage'])} | {b_ov['downs_per_note']:.2f} | {b_ov['rotated_lazer_acc']*100:.2f}% | "
        f"{b_ov['visual_off_lazer_acc']*100:.2f}% | `{b_ov['judgment_counts']}` |"
    )
    lines.append(
        f"| **4-Speed Mean** | **`multispeed_20_30` (winner)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | **{_fmt_pct(p_ov['tap_lazer_acc'])}** | "
        f"**{_fmt_pct(p_ov['ln_hold_coverage'])}** | {p_ov['downs_per_note']:.2f} | {p_ov['rotated_lazer_acc']*100:.2f}% | "
        f"{p_ov['visual_off_lazer_acc']*100:.2f}% | `{p_ov['judgment_counts']}` |"
    )

    lines.extend([
        "",
        "## 3. Parallel 8-Arm Multi-Speed Sweep (`Level5V2CudaSRAM`)",
        "",
        "| Arm | Init | Ordering | Passes | **4-Speed Acc / Exact** | `S=20 / 25 / 28 / 30` Acc | Miss Rate (`Misses`) | `dn/n` | Rotated |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ])
    for arm in summary["arm_sweep"]:
        ov = arm["multispeed"]["overall"]
        ps = arm["multispeed"]["per_speed"]
        win_tag = " **[WINNER]**" if arm["name"] == summary["winning_arm"] else ""
        s_str = " / ".join(f"{ps[k]['combined_lazer_acc']*100:.2f}%" for k in ("20", "25", "28", "30"))
        lines.append(
            f"| `{arm['name']}`{win_tag} | `{arm['init_weights']}` | `{arm['speed_ordering']}` | "
            f"{arm['n_passes']} ({arm['n_episodes']}) | **{ov['combined_lazer_acc']*100:.2f}% / {ov['exact_keys']*100:.2f}%** | "
            f"{s_str} | {ov['miss_rate']*100:.2f}% ({ov['total_misses']:,}) | {ov['downs_per_note']:.2f} | "
            f"{ov['rotated_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Blind Speed Interpolation (`S = 22, 27`) on `01_aiae_nm` & `04_cc_omega`",
        "",
        "| Map | Speed | Baseline Acc (`miss_reduced_s28`) | **Winner Acc / Exact** | Tap Acc | LN Cov | Misses | `dn/n` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]
            b_tr = row["baseline"]["trained"]
            p_tr = row["post"]["trained"]
            p_rot = row["post"]["rotated"]
            p_vo = row["post"]["visual_off"]
            lines.append(
                f"| `{slug}` | `S = {sk}` | {b_tr['combined_lazer_acc']*100:.2f}% | "
                f"**{p_tr['combined_lazer_acc']*100:.2f}% / {p_tr['exact_keys']*100:.2f}%** | "
                f"{_fmt_pct(p_tr['tap_lazer_acc'])} | {_fmt_pct(p_tr['ln_hold_coverage'])} | "
                f"{p_tr['misses']:,} | {p_tr['downs_per_note']:.2f} | {p_rot['combined_lazer_acc']*100:.2f}% | "
                f"{p_vo['combined_lazer_acc']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 5. Blind Unseen Chart × Full Speed Ladder (`unseen_human_pick.osu`, Evaluated ONCE)",
        "",
        "| Speed | Baseline Acc (`miss_reduced_s28`) | **Winner Acc / Exact** | Tap Acc | LN Cov | Misses | `dn/n` | Rotated | `visual_off` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]
        b_tr = row["baseline"]["trained"]
        p_tr = row["post"]["trained"]
        p_rot = row["post"]["rotated"]
        p_vo = row["post"]["visual_off"]
        lines.append(
            f"| `S = {sk}` | {b_tr['combined_lazer_acc']*100:.2f}% | "
            f"**{p_tr['combined_lazer_acc']*100:.2f}% / {p_tr['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(p_tr['tap_lazer_acc'])} | {_fmt_pct(p_tr['ln_hold_coverage'])} | "
            f"{p_tr['misses']:,} | {p_tr['downs_per_note']:.2f} | {p_rot['combined_lazer_acc']*100:.2f}% | "
            f"{p_vo['combined_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Multi-Speed Replay",
        "",
        "| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Tap Acc | LN Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in MANC_MULTISPEED_TARGETS:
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
        r".\.venv\Scripts\python.exe -m synapses.osu_user_pool_multispeed --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_multispeed.py -v",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_multispeed_study(
    *,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
) -> dict:
    """Execute Steps 1A–1D end-to-end and archive `results/osu-user-pool-multispeed-001/`."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Step 1A: Ensuring all multi-speed FlyVis + tonic4 streams are cached (fp32)...", flush=True)
    encode_report = encode_all_multispeed_streams(pool_dir=pool_dir, unseen_path=unseen_path)
    print(
        f"  Encoding check done in {encode_report['wall_s']:.1f}s "
        f"(new={encode_report['newly_encoded']}, cached={encode_report['already_cached']}, "
        f"s28_reused_frames={encode_report['s28_reused_frames']:,})",
        flush=True,
    )

    conns = load_v2_connectomes()
    bconn, uconn, _, _ = conns
    fconn = prepare_fast_connectomes(conns)

    pool_charts: list[tuple[str, float, OsuChart]] = [
        (slug, star, parse_osu_4k(pool_dir / fname)) for slug, fname, star in USER_POOL_MAPS
    ]
    pool_streams: dict[tuple[str, float], dict] = {}
    for slug, _star, chart in pool_charts:
        for spd in ANCHOR_SPEEDS:
            pool_streams[(slug, spd)] = load_cached_speed_stream(chart, slug, spd, verify_sha=True)

    st_multi = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=seed)
    st_missred = load_trained_weights_npz(MISS_REDUCED_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"multiscale": st_multi, "miss_reduced_s28": st_missred}

    # Pre-synthesize deterministic train & eval audio (depends only on chart & seed, invariant across scroll speed)
    train_aud: dict[str, np.ndarray] = {}
    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        dur_ms = int(enc28["frames"]) * 5
        lead = int(enc28["lead_in_ms"])
        train_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed + mi).astype(np.float32)
        eval_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=8200 + mi).astype(np.float32)

    gpu_cache: dict[int, Level5V2CudaSRAM] = {}

    print("[2/6] Step 1B: Pre-training multi-speed baseline audit (`miss_reduced_s28_weights.npz`)...", flush=True)
    base_by_speed, base_vo_by_speed = _eval_single_brain_multispeed(
        pool_charts, pool_streams, eval_aud, st_missred, MISS_REDUCED_CFG, gpu_cache, conns, fconn, include_visual_off=True
    )
    baseline_ms = _summarize_multispeed_anchor(base_by_speed, base_vo_by_speed)
    for sk in ("20", "25", "28", "30"):
        sm = baseline_ms["per_speed"][sk]
        print(
            f"  Baseline S={sk}: acc={sm['combined_lazer_acc']*100:.2f}% ex={sm['exact_keys']*100:.2f}% "
            f"miss={sm['total_misses']:,} ({sm['miss_rate']*100:.2f}%) dn/n={sm['downs_per_note']:.2f}",
            flush=True,
        )
    print(
        f"  Baseline 4-Speed Mean: acc={baseline_ms['overall']['combined_lazer_acc']*100:.2f}% "
        f"miss={baseline_ms['overall']['total_misses']:,} ({baseline_ms['overall']['miss_rate']*100:.2f}%)",
        flush=True,
    )

    print(f"[3/6] Step 1C: Parallel {len(ARM_SPECS)}-arm GPU multi-speed training sweep...", flush=True)
    t_sweep0 = time.perf_counter()
    n_arms = len(ARM_SPECS)
    arm_states = [init_lookup[a["init_weights"]] for a in ARM_SPECS]
    arm_cfgs = [build_multispeed_cfg(**a["cfg_overrides"]) for a in ARM_SPECS]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in ARM_SPECS)
    max_chunk_replay_s = 0.0

    with ProcessPoolExecutor(max_workers=min(8, n_arms)) as rest_pool:
        for p_idx in range(max_passes):
            tp0 = time.perf_counter()
            for mi, (slug, star, chart) in enumerate(pool_charts):
                active_idx = [b for b, arm in enumerate(ARM_SPECS) if p_idx < len(arm["schedule"])]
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
                    ps = ARM_SPECS[b]["schedule"][p_idx]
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
                    eps.append(
                        dict(
                            kc_l=enc["kc_l"],
                            kc_r=enc["kc_r"],
                            dn4=enc["dn4"],
                            tonic4=enc["tonic4"],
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
                        ARM_SPECS[b]["schedule"][p_idx]["rest"],
                    )
                    for loc_i, b in enumerate(active_idx)
                ]
                new_states = list(rest_pool.map(_rest_worker_fn, rest_tasks))

                for loc_i, b in enumerate(active_idx):
                    ps = ARM_SPECS[b]["schedule"][p_idx]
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
                f"  Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s "
                f"(max_replay={max_chunk_replay_s:.4f}s)",
                flush=True,
            )

    sweep_wall_s = round(time.perf_counter() - t_sweep0, 2)

    print("[4/6] Evaluating all 8 arms across 7 maps × 4 anchor speeds (strictly pool-only selection)...", flush=True)
    arm_evals_by_speed = _eval_arms_multispeed_gpu(
        pool_charts, pool_streams, eval_aud, arm_states, arm_cfgs, gpu_cache, conns, fconn
    )
    arm_ms_summaries = [_summarize_multispeed_anchor(evs) for evs in arm_evals_by_speed]

    eligible = [
        b
        for b, ms in enumerate(arm_ms_summaries)
        if ms["overall"]["downs_per_note"] <= 2.5
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) > 0.08
    ]
    if not eligible:
        eligible = list(range(n_arms))
    win_idx = max(
        eligible,
        key=lambda b: (
            round(float(arm_ms_summaries[b]["overall"]["combined_lazer_acc"]), 6),
            -int(arm_ms_summaries[b]["overall"]["total_misses"]),
            round(float(arm_ms_summaries[b]["overall"]["exact_keys"]), 6),
        ),
    )
    winner_spec = ARM_SPECS[win_idx]
    win_state = arm_states[win_idx]
    win_cfg = arm_cfgs[win_idx]
    weights_path = save_trained_weights_npz(out_dir / "multispeed_pool_20_30_weights.npz", {seed: win_state})

    win_ov = arm_ms_summaries[win_idx]["overall"]
    print(
        f"  Sweep complete in {sweep_wall_s:.1f}s -> WINNER: {winner_spec['name']} | "
        f"4-speed acc={win_ov['combined_lazer_acc']*100:.2f}% ex={win_ov['exact_keys']*100:.2f}% "
        f"miss={win_ov['total_misses']:,} ({win_ov['miss_rate']*100:.2f}%) dn/n={win_ov['downs_per_note']:.2f}",
        flush=True,
    )

    print("[5/6] Step 1D: Verifying 19/19 gates on winning config + visual_off + interp + ONCE-only unseen...", flush=True)
    gates_report = verify_miss_reduced_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg, pool_dir=pool_dir, streams_dir=STREAMS_S28_DIR
    )
    if not gates_report["passed"]:
        raise RuntimeError(f"Winning config biophysical gate/parity failure: {gates_report}")
    print(
        f"  19/19 gates={gates_report['all_19_gates_passed']} | "
        f"tonic_gate={gates_report['tonic_gate']['passed']} | parity_ok={gates_report['parity_ok']}",
        flush=True,
    )

    win_by_speed, win_vo_by_speed = _eval_single_brain_multispeed(
        pool_charts, pool_streams, eval_aud, win_state, win_cfg, gpu_cache, conns, fconn, include_visual_off=True
    )
    winner_ms = _summarize_multispeed_anchor(win_by_speed, win_vo_by_speed)

    # Blind speed interpolation (S = 22, 27) on 01_aiae_nm and 04_cc_omega
    interp_controls: dict[str, dict] = {}
    chart_map = {slug: ch for slug, _st, ch in pool_charts}
    for idx_i, slug in enumerate(INTERP_SLUGS):
        interp_controls[slug] = _eval_chart_speed_ladder_pair(
            slug,
            chart_map[slug],
            INTERP_SPEEDS,
            st_missred,
            MISS_REDUCED_CFG,
            win_state,
            win_cfg,
            gpu_cache,
            conns,
            fconn,
            audio_seed=9401 + idx_i,
            pool_dir=pool_dir,
        )

    # Strictly ONCE-ONLY blind evaluation on unseen_human_pick.osu across S = 20, 22, 25, 27, 28, 30
    unseen_chart = parse_osu_4k(unseen_path)
    unseen_speed_ladder = _eval_chart_speed_ladder_pair(
        "unseen_human_pick",
        unseen_chart,
        UNSEEN_SPEED_LADDER,
        st_missred,
        MISS_REDUCED_CFG,
        win_state,
        win_cfg,
        gpu_cache,
        conns,
        fconn,
        audio_seed=9601,
        pool_dir=pool_dir,
    )

    print("[6/6] Running MANC v1.2.3 (1,394 neurons) + 3D MuJoCo multi-speed replays & archiving...", flush=True)
    manc_tasks = [(slug, spd, win_state, win_cfg, str(pool_dir)) for slug, spd in MANC_MULTISPEED_TARGETS]
    with ProcessPoolExecutor(max_workers=len(MANC_MULTISPEED_TARGETS)) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_multispeed, manc_tasks))

    # Per-map × per-speed details
    map_rows: list[dict] = []
    for mi, (slug, star, chart) in enumerate(pool_charts):
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        by_spd_detail: dict[str, dict] = {}
        for spd in ANCHOR_SPEEDS:
            sk = f"{int(round(spd))}"
            b_ev = base_by_speed[spd][mi]
            b_vo = base_vo_by_speed[spd][mi]["trained"] if base_vo_by_speed else None
            p_ev = win_by_speed[spd][mi]
            p_vo = win_vo_by_speed[spd][mi]["trained"] if win_vo_by_speed else None
            by_spd_detail[sk] = dict(
                scroll_speed=float(spd),
                baseline=dict(b_ev, visual_off=b_vo),
                post=dict(p_ev, visual_off=p_vo),
            )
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
            )
        )

    arm_sweep_public = [
        dict(
            name=ARM_SPECS[b]["name"],
            label=ARM_SPECS[b]["label"],
            init_weights=ARM_SPECS[b]["init_weights"],
            speed_ordering=ARM_SPECS[b]["speed_ordering"],
            cfg_overrides=ARM_SPECS[b]["cfg_overrides"],
            n_passes=len(ARM_SPECS[b]["schedule"]),
            n_episodes=len(arm_logs[b]),
            multispeed=arm_ms_summaries[b],
        )
        for b in range(n_arms)
    ]

    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    summary = dict(
        study="osu-user-pool-multispeed-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        engine="Level5V2CudaSRAM",
        chunk_frames=1000,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        kc_substeps_per_ms=1,
        encoding_report=encode_report,
        winning_arm=winner_spec["name"],
        winning_init_weights=winner_spec["init_weights"],
        winning_speed_ordering=winner_spec["speed_ordering"],
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        sweep_wall_s=sweep_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        total_notes_per_speed=int(total_notes_per_speed),
        total_judged_per_speed=int(total_judged_per_speed),
        total_judged_4speed=int(total_judged_per_speed * len(ANCHOR_SPEEDS)),
        biophysical_gates=gates_report,
        baseline_s28_only_multispeed=baseline_ms,
        winner_multispeed=winner_ms,
        arm_sweep=arm_sweep_public,
        maps=map_rows,
        winning_practice_logs=arm_logs[win_idx],
        interp_controls=interp_controls,
        unseen_speed_ladder=unseen_speed_ladder,
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-user-pool-multispeed-001",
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
            arm_specs=ARM_SPECS,
            winning_arm=winner_spec["name"],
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
# 4. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1 Multi-Scroll-Speed (S=20-30) Training & Audit on User `.osu` Pool"
    )
    parser.add_argument("--encode-only", action="store_true", help="Only encode & cache multi-speed FlyVis + tonic4 streams")
    parser.add_argument("--run-study", action="store_true", help="Run full multi-speed encode, baseline, 8-arm sweep, audit & MANC 3D")
    args = parser.parse_args(argv)

    if args.encode_only:
        rep = encode_all_multispeed_streams()
        print(json.dumps({k: v for k, v in rep.items() if k != "streams"}, indent=2))
        return 0

    if args.run_study:
        res = run_multispeed_study()
        print(
            json.dumps(
                {
                    "study": res["study"],
                    "winning_arm": res["winning_arm"],
                    "total_wall_s": res["total_wall_s"],
                    "sweep_wall_s": res["sweep_wall_s"],
                    "baseline_overall": res["baseline_s28_only_multispeed"]["overall"],
                    "winner_overall": res["winner_multispeed"]["overall"],
                    "weights_bytes": res["weights_bytes"],
                },
                indent=2,
            )
        )
        return 0

    parser.error("Specify --encode-only or --run-study")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
