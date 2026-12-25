"""Live Playable Fly-vs-Human 4K osu!mania Match Web App Backend (`fly_vs_human_match.py`).

Serves a zero-dependency local HTTP + HTML5 Canvas + Web Audio arena where a human
plays 4K osu!mania head-to-head in real time against the biological Level 5 v2 /
MANC v1.2.3 fly brain, graded with the exact same `score_osu_4k` OD9 scorer.

Parallel-safety:
  - Sets `CUDA_VISIBLE_DEVICES=-1` in the standalone server CLI (`main()`) so serving
    cached maps never initializes `torch.cuda` while GPU training is active, without
    mutating process-global CUDA visibility on plain module import.
  - Lazy-imports `OsuUserPoolEncoder` ONLY when encoding an uncached unseen `.osu` map
    (via a short-lived isolated subprocess when `CUDA_VISIBLE_DEVICES=-1`).

CLI:
  .\\.venv\\Scripts\\python.exe -m synapses.fly_vs_human_match [--host 127.0.0.1] [--port 8765] [--no-browser]
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse
import uuid
import wave
import webbrowser

import numpy as np

from .coba_optic_lobe import compute_coba_optic_streams
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_fast_trainer import fast_asym_l3_sustain, fast_compute_dn4_eff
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
from .osu_accuracy_limit import (
    ACCURACY_LIMIT_CFG,
    WEIGHTS_OUT_NPZ as ACCURACY_LIMIT_WEIGHTS_NPZ,
)
from .osu_lamina_miss_goal import (
    LAMINA_GOAL_CFG,
    WEIGHTS_OUT_NPZ as LAMINA_GOAL_WEIGHTS_NPZ,
    compute_dn4_eff as lamina_compute_dn4_eff,
)
from .osu_mania_fly_arena import (
    KEY_LABELS,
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
    parse_osu_4k_text,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_mi1_bandpass_goal import (
    MI1_BANDPASS_GOAL_CFG,
    WEIGHTS_OUT_NPZ as MI1_BANDPASS_WEIGHTS_NPZ,
    compute_tonic4_eff as mi1_compute_tonic4_eff,
)
from .osu_miss_limit import (
    MISS_LIMIT_CFG,
    WEIGHTS_OUT_NPZ as MISS_LIMIT_WEIGHTS_NPZ,
)
from .osu_miss_reduction import (
    MISS_REDUCED_CFG,
    WEIGHTS_OUT_NPZ as MISS_REDUCED_WEIGHTS_NPZ,
)
from .osu_5k_challenger import (
    CHALLENGER_V7_CFG,
    WEIGHTS_OUT_NPZ as CHALLENGER_V7_WEIGHTS_NPZ,
    extract_optic_v7_cfg,
)
from .osu_pinnacle import (
    PINNACLE_V8_CFG,
    WEIGHTS_OUT_NPZ as PINNACLE_V8_WEIGHTS_NPZ,
    extract_optic_v8_cfg,
)
from .osu_optic_lobe_v7 import (
    OPTIC_V7_DIR,
    compute_optic_v7_streams,
    extract_multistrip_from_chart,
    get_boxeye,
    load_cached_optic_v7_stream,
)
from .osu_precision_push import (
    PREC_CFG_SPECS,
    WEIGHTS_OUT_NPZ as PRECISION_PUSH_WEIGHTS_NPZ,
)
from .osu_sub10_miss_goal import (
    SUB10_MISS_GOAL_CFG,
    WEIGHTS_OUT_NPZ as SUB10_MISS_WEIGHTS_NPZ,
)
from .osu_user_pool_champion import load_cached_s28_stream
from .osu_user_pool_multispeed import WEIGHTS_OUT_NPZ as MULTISPEED_WEIGHTS_NPZ
from .osu_user_pool_trainer import POOL_DIR, UNSEEN_MAP_PATH, USER_POOL_MAPS


# ---------------------------------------------------------------------------
# Paths, Constants & Canonical Lane-to-Key Mapping
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "fly_vs_human_ui.html"

RESULTS_DIR = Path("results")
USER_MAPS_ROOT = Path("runs/osu-user-maps")
AUDIO_DIR = USER_MAPS_ROOT / "audio"
STREAMS_S20_DIR = USER_MAPS_ROOT / "streams_s20"
STREAMS_S25_DIR = USER_MAPS_ROOT / "streams_s25"
STREAMS_S28_DIR = USER_MAPS_ROOT / "streams_s28"
STREAMS_S30_DIR = USER_MAPS_ROOT / "streams_s30"
STREAMS_INTERP_DIR = USER_MAPS_ROOT / "streams_eval_interp"
STREAMS_CUSTOM_DIR = USER_MAPS_ROOT / "streams_custom"

BOSS_MAPS_ROOT = Path("runs/osu-boss-maps")
BOSS_CHARTS_DIR = BOSS_MAPS_ROOT / "charts"
BOSS_AUDIO_DIR = BOSS_MAPS_ROOT / "audio"
BOSS_STREAMS_S28_DIR = BOSS_MAPS_ROOT / "streams_s28"
BOSS_OPTIC_V7_S28_DIR = BOSS_MAPS_ROOT / "optic_v7_s28"
BOSS_SLUGS: tuple[str, ...] = (
    "galaxy_collapse",
    "flamewall",
    "hall",
    "deceit_violation",
    "sendan_130",
    "sendan_150",
    "sendan_170",
)

DAN_MAPS_ROOT = Path("runs/osu-dan-maps")
DAN_CHARTS_DIR = DAN_MAPS_ROOT / "charts"
DAN_AUDIO_DIR = DAN_MAPS_ROOT / "audio"
DAN_STREAMS_S34_DIR = DAN_MAPS_ROOT / "streams_s34"
DAN_OPTIC_V7_S34_DIR = DAN_MAPS_ROOT / "optic_v7_s34"
DAN_SLUGS: tuple[str, ...] = (
    "dan_alpha",
    "dan_beta",
    "dan_gamma",
    "dan_delta",
    "dan_epsilon",
    "dan_zeta_emik",
)

EXTRA_POOL_CHARTS_DIR = USER_MAPS_ROOT / "charts"
EXTRA_POOL_SLUGS: tuple[str, ...] = (
    "08_archive_zip_novice",
    "09_archive_zip_adv",
    "10_archive_zip_grav",
    "11_shiawase_3",
    "12_lagtrain_cs_insane",
    "13_lagtrain_delayed",
    "14_cyber_inductance_nb4",
    "15_cyber_inductance_nb4_11x",
)

V2_STUDY_ROOT = Path("runs/final-global-da-alpha-zeta-001")
V2_EVENTS_DIR = V2_STUDY_ROOT / "events"
V2_ARENA_CACHE_DIR = V2_STUDY_ROOT / "arena_cache"
V2_L1_MOTOR_NPZ = V2_STUDY_ROOT / "l1_v2_motor" / "trained_l1_v2_motor_global_da.npz"
V2_L1_MB_NEC_NPZ = V2_STUDY_ROOT / "l1_v2_mb_necessity" / "trained_l1_v2_mb_necessity_global_da.npz"
V2_L5_PURE_BIO_NPZ = V2_STUDY_ROOT / "l5_v2_option_b_motor" / "l5_v2_option_b_global_da.npz"

V2_PLAYING_DN_NAMES: tuple[str, ...] = ("DNg13_L", "DNa01_L", "DNg13_R", "DNa01_R")
V2_DN_HUD_CHANNELS: tuple[dict[str, Any], ...] = tuple(
    {
        "key_idx": int(k),
        "dn_name": V2_PLAYING_DN_NAMES[k],
        "lane": int(KEY_TO_LANE[k]),
        "arena_key": KEY_LABELS[k],
    }
    for k in (2, 0, 3, 1)  # Screen Lane 0..3: DNg13_R, DNg13_L, DNa01_R, DNa01_L
)

V2_ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "v2_level1_motor": {
        "label": "Level 1 v2 · Living Fly (163k, motor)",
        "profile": "FlyNet v2 Level 1 · 139k Brain + 23.6k MANC + 6 Legs + Arista + World (1-Ch global_da)",
        "event_prefix": "L1_v2_motor_global_da",
        "weights_path": V2_L1_MOTOR_NPZ,
        "optic_mode": "coba_v2_281",
        "thorax_mode": "sixlegs_hill_3d",
    },
    "v2_level1_mb_necessity": {
        "label": "Level 1 v2 · Living Fly (Beatable, mb_necessity)",
        "profile": "FlyNet v2 Level 1 · Learning-Required Mode (0.70x vision, 1-Ch global_da)",
        "event_prefix": "L1_v2_mb_necessity_global_da",
        "weights_path": V2_L1_MB_NEC_NPZ,
        "optic_mode": "coba_v2_281",
        "thorax_mode": "sixlegs_hill_3d",
    },
    "v2_level5_pure_bio": {
        "label": "Level 5 v2 · Pure-Bio 1D (global_da)",
        "profile": "FlyNet v2 Level 5 · ~1,030-Cell COBA-2C + 201-COBA Optic + Strict Dale (1-Ch global_da)",
        "event_prefix": "L5_v2_option_b_global_da",
        "weights_path": V2_L5_PURE_BIO_NPZ,
        "optic_mode": "coba_201",
        "thorax_mode": "1d_switch",
    },
}

KNOWN_SPEEDS: tuple[int, ...] = (20, 22, 25, 27, 28, 30, 34)
TELEMETRY_BIN_MS: int = 20  # 50 Hz downsampled 4-DN firing + contact force HUD
MAX_CACHED_MATCHES: int = 12
MAX_CACHED_AUDIO_PCM: int = 8
MAX_UPLOADED_CHARTS: int = 32

_AUDIO_PCM_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_AUDIO_PCM_LOCK = threading.Lock()

# Matches `manc_3d_replay_renderer.py` display order: (key_idx, dn_name, default_key_label, screen_lane)
DN_HUD_CHANNELS: tuple[dict[str, Any], ...] = tuple(
    {
        "key_idx": int(k),
        "dn_name": PLAYING_DN_NAMES[k],
        "lane": int(KEY_TO_LANE[k]),
        "arena_key": KEY_LABELS[k],
    }
    for k in (3, 2, 0, 1)  # DNa02_R, DNa03_R, DNp42_L, DNg13_L
)

J_LABELS: tuple[str, ...] = ("300+", "300", "200", "100", "50", "MISS")

POOL_AUDIO_SUBDIRS: dict[str, str] = {
    "01_aiae_nm": "aiae",
    "02_fd_normal": "freedom_dive",
    "03_aiae_hd": "aiae",
    "04_cc_omega": "curtain_call",
    "05_fd_another": "freedom_dive",
    "06_cc_insane": "curtain_call",
    "07_planet_shaper": "planet_shaper",
}


def _repo_path(p: Path) -> Path:
    return p if p.is_absolute() else (REPO_ROOT / p)


def _rel_str(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


# ---------------------------------------------------------------------------
# Weight Discovery, Brain Profile Resolution & Chart / Stream Resolution
# ---------------------------------------------------------------------------

def _transform_optic_v7_with(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    cfg: dict[str, Any],
    extractor: Callable[[dict[str, Any]], dict[str, float]],
    *,
    s_hit: np.ndarray | None = None,
    s_pre: np.ndarray | None = None,
    s_mid: np.ndarray | None = None,
    s_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal multi-strip Optic Lobe v7 transform parameterized by `extractor`."""
    if s_hit is None or s_pre is None or s_mid is None or s_hi is None:
        return _transform_phase6_asym(dn4, tonic4, cfg)
    ov7 = compute_optic_v7_streams(
        dn4, s_hit, s_pre, s_mid, s_hi, extractor(cfg)
    )
    return ov7["dn4_eff"], ov7["tonic4_signed"]


def _transform_phase8_pinnacle(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    cfg: dict[str, Any],
    *,
    s_hit: np.ndarray | None = None,
    s_pre: np.ndarray | None = None,
    s_mid: np.ndarray | None = None,
    s_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Phase 8 Connectome Pinnacle Optic Lobe v7 transform (`extract_optic_v8_cfg`)."""
    return _transform_optic_v7_with(
        dn4,
        tonic4,
        cfg,
        extract_optic_v8_cfg,
        s_hit=s_hit,
        s_pre=s_pre,
        s_mid=s_mid,
        s_hi=s_hi,
    )


def _transform_phase7_optic_v7(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    cfg: dict[str, Any],
    *,
    s_hit: np.ndarray | None = None,
    s_pre: np.ndarray | None = None,
    s_mid: np.ndarray | None = None,
    s_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Phase 7 multi-strip Optic Lobe v7 transform (`VS` + `Mi1` + `LC10` + `L2 OFF`)."""
    return _transform_optic_v7_with(
        dn4,
        tonic4,
        cfg,
        extract_optic_v7_cfg,
        s_hit=s_hit,
        s_pre=s_pre,
        s_mid=s_mid,
        s_hi=s_hi,
    )


def _transform_phase6_asym(
    dn4: np.ndarray, tonic4: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Phase 5/6A/6B optic-lobe lamina transform (`Mi1` band-pass + asymmetric `L3` sustain)."""
    dn4_eff = fast_compute_dn4_eff(
        dn4,
        tonic4,
        float(cfg["dn4_w"]),
        float(cfg["l1_w"]),
        tau_mi1_ms=float(cfg["tau_mi1_ms"]),
    )
    t4_eff = fast_asym_l3_sustain(
        tonic4,
        tau_rise_ms=float(cfg["tau_rise_ms"]),
        tau_fall_ms=float(cfg["tau_fall_ms"]),
        off_gain=float(cfg["off_gain"]),
        tau_off_ms=float(cfg["tau_off_ms"]),
    )
    return dn4_eff, t4_eff


def _transform_phase4_mi1_off(
    dn4: np.ndarray, tonic4: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Phase 4 optic-lobe transform (`Mi1` band-pass + `L2 -> Tm1/Tm2` OFF-release)."""
    dn4_eff = fast_compute_dn4_eff(
        dn4,
        tonic4,
        float(cfg["dn4_w"]),
        float(cfg["l1_w"]),
        tau_mi1_ms=float(cfg["tau_mi1_ms"]),
    )
    t4_eff = mi1_compute_tonic4_eff(
        tonic4,
        off_gain=float(cfg["off_gain"]),
        tau_off_ms=float(cfg["tau_off_ms"]),
    )
    return dn4_eff, t4_eff


def _transform_phase3_lamina(
    dn4: np.ndarray, tonic4: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Phase 3 two-channel lamina transform (`dn4_w * dn4 - l1_w * tonic4`)."""
    dn4_eff = lamina_compute_dn4_eff(
        dn4, tonic4, float(cfg["dn4_w"]), float(cfg["l1_w"])
    )
    return dn4_eff, np.asarray(tonic4, dtype=np.float32)


def _transform_identity(
    dn4: np.ndarray, tonic4: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Pass raw `(dn4, tonic4)` directly for Phase 1/2/legacy brains."""
    return np.asarray(dn4, dtype=np.float32), np.asarray(tonic4, dtype=np.float32)


def resolve_brain_profile(
    weights_path: Path | str,
) -> tuple[dict[str, Any], Callable[[np.ndarray, np.ndarray, dict[str, Any]], tuple[np.ndarray, np.ndarray]], str]:
    """Return `(cfg, transform_fn, label)` matching the biological phase of `weights_path`."""
    p_norm = Path(weights_path).as_posix().lower()
    if "pinnacle_v8_20_30_weights" in p_norm or "osu-pinnacle" in p_norm:
        return (
            PINNACLE_V8_CFG,
            _transform_phase8_pinnacle,
            "Phase 8 Connectome Pinnacle (FlyWire 2kHz + BK AHP + Optic v7 + MANC 3D Hold)",
        )
    if "challenger_v7_20_30_weights" in p_norm or "osu-5k-challenger" in p_norm:
        return (
            CHALLENGER_V7_CFG,
            _transform_phase7_optic_v7,
            "Phase 7 5K-Challenger (Multi-Strip Optic v7 + L2-OFF Extensor + MANC 3D Hold)",
        )
    if "accuracy_limit_20_30_weights" in p_norm or "osu-accuracy-limit" in p_norm:
        return ACCURACY_LIMIT_CFG, _transform_phase6_asym, "Phase 6B Limit (Mi1 + Asym L3 + 300+ Polish)"
    if "miss_limit_20_30_weights" in p_norm or "osu-miss-limit" in p_norm:
        return MISS_LIMIT_CFG, _transform_phase6_asym, "Phase 6A Miss-Limit (Mi1 + Asym L3)"
    if "sub10_miss_20_30_weights" in p_norm or "osu-sub10-miss-goal" in p_norm:
        return SUB10_MISS_GOAL_CFG, _transform_phase6_asym, "Phase 5 Sub-10 Miss (Mi1 + Asym L3)"
    if "mi1_bandpass_20_30_weights" in p_norm or "osu-mi1-bandpass-goal" in p_norm:
        return MI1_BANDPASS_GOAL_CFG, _transform_phase4_mi1_off, "Phase 4 Mi1 Band-Pass + L2 OFF"
    if "lamina_goal_20_30_weights" in p_norm or "osu-lamina-miss-goal" in p_norm:
        return LAMINA_GOAL_CFG, _transform_phase3_lamina, "Phase 3 Two-Channel Lamina"
    if "precision_pool_20_30_weights" in p_norm or "osu-precision-push" in p_norm:
        prec_cfg = dict(MISS_REDUCED_CFG, **PREC_CFG_SPECS["prec_A_dn4_mix_gentle"])
        return prec_cfg, _transform_identity, "Phase 3P Precision Push"
    if "multispeed_pool_20_30_weights" in p_norm or "osu-user-pool-multispeed" in p_norm:
        return MISS_REDUCED_CFG, _transform_identity, "Phase 1 Multispeed (S=20-30)"
    if "miss_reduced_s28_weights" in p_norm or "osu-miss-reduction" in p_norm:
        return MISS_REDUCED_CFG, _transform_identity, "Phase 2 Miss-Reduced (S=28)"
    return MISS_REDUCED_CFG, _transform_identity, "Legacy S=28 Profile"


def discover_weight_files() -> list[dict[str, Any]]:
    """Discover trained `.npz` weight files, prioritizing Phase 8 Connectome Pinnacle down to Phase 1/2."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    priority = [
        _repo_path(PINNACLE_V8_WEIGHTS_NPZ),
        _repo_path(CHALLENGER_V7_WEIGHTS_NPZ),
        _repo_path(ACCURACY_LIMIT_WEIGHTS_NPZ),
        _repo_path(MISS_LIMIT_WEIGHTS_NPZ),
        _repo_path(SUB10_MISS_WEIGHTS_NPZ),
        _repo_path(MI1_BANDPASS_WEIGHTS_NPZ),
        _repo_path(LAMINA_GOAL_WEIGHTS_NPZ),
        _repo_path(MULTISPEED_WEIGHTS_NPZ),
        _repo_path(MISS_REDUCED_WEIGHTS_NPZ),
        _repo_path(PRECISION_PUSH_WEIGHTS_NPZ),
        _repo_path(Path("results/osu-user-pool-champion-001/champion_pool_s28_weights.npz")),
        _repo_path(Path("results/osu-user-pool-001/user_pool_s28_weights.npz")),
        _repo_path(Path("results/osu-arena-001/multiscale_fly_weights.npz")),
    ]
    for p in priority:
        rp = p.resolve()
        if p.exists() and rp not in seen:
            seen.add(rp)
            candidates.append(p)

    res_root = _repo_path(RESULTS_DIR)
    if res_root.exists():
        for p in sorted(res_root.glob("osu-*/*.npz")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)

    arena_weights = _repo_path(Path("runs/osu-arena-001/practiced_fly_weights.npz"))
    if arena_weights.exists() and arena_weights.resolve() not in seen:
        seen.add(arena_weights.resolve())
        candidates.append(arena_weights)

    out: list[dict[str, Any]] = []
    for idx, p in enumerate(candidates):
        rel = _rel_str(p)
        _cfg, _tfn, profile_label = resolve_brain_profile(p)
        suffix = " (Default)" if idx == 0 else ""
        out.append(
            {
                "id": rel,
                "name": p.name,
                "label": f"{p.stem} — {profile_label}{suffix}",
                "brain_profile": profile_label,
                "path": rel,
                "is_default": idx == 0,
                "size_bytes": int(p.stat().st_size),
            }
        )
    return out


def _pick_weight_seed(weights_path: Path, preferred: int = 7201) -> int:
    with np.load(weights_path) as z:
        seeds = [int(s) for s in z["seeds"]]
    return preferred if preferred in seeds else seeds[0]


def _speed_tag(slug: str, scroll_speed: float) -> str:
    return f"{slug}_s{int(round(float(scroll_speed)))}"


def _candidate_stream_dirs(scroll_speed: float) -> list[Path]:
    s_int = int(round(float(scroll_speed)))
    dirs: list[Path] = []
    if abs(float(scroll_speed) - 28.0) < 1e-6:
        dirs.append(_repo_path(STREAMS_S28_DIR))
        dirs.append(_repo_path(BOSS_STREAMS_S28_DIR))
    elif s_int == 20:
        dirs.append(_repo_path(STREAMS_S20_DIR))
    elif s_int == 25:
        dirs.append(_repo_path(STREAMS_S25_DIR))
    elif s_int == 30:
        dirs.append(_repo_path(STREAMS_S30_DIR))
    elif s_int == 34:
        dirs.append(_repo_path(DAN_STREAMS_S34_DIR))
    dirs.append(_repo_path(STREAMS_INTERP_DIR))
    dirs.append(_repo_path(STREAMS_CUSTOM_DIR))
    return dirs


def _find_cached_stream_files(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
) -> tuple[Path, str] | None:
    """Return `(stream_dir, tag)` if a valid cached stream with `tonic4` exists on disk."""
    digest = chart.digest()
    s10 = int(round(float(scroll_speed) * 10))
    tags_to_try = list(
        dict.fromkeys(
            [
                _speed_tag(slug, scroll_speed),
                f"custom_{digest[:12]}_s{s10}",
                _speed_tag(f"custom_{digest[:12]}", scroll_speed),
            ]
        )
    )

    for cdir in _candidate_stream_dirs(scroll_speed):
        if not cdir.exists():
            continue
        for tag in tags_to_try:
            meta_path = cdir / f"{tag}.json"
            req = (
                meta_path,
                cdir / f"{tag}_kc_l.npy",
                cdir / f"{tag}_kc_r.npy",
                cdir / f"{tag}_dn4.npy",
                cdir / f"{tag}_tonic4.npy",
            )
            if not all(p.exists() for p in req):
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf8"))
                if meta.get("chart_digest") != digest:
                    continue
                if abs(float(meta.get("scroll_speed", -1.0)) - float(scroll_speed)) > 1e-4:
                    continue
                return cdir, tag
            except Exception:
                continue
    return None


def _load_cached_stream(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
    *,
    verify_sha: bool = False,
) -> dict[str, Any] | None:
    found = _find_cached_stream_files(chart, slug, scroll_speed)
    if found is None:
        return None
    cdir, tag = found
    if abs(float(scroll_speed) - 28.0) < 1e-6 and cdir.resolve() in (
        _repo_path(STREAMS_S28_DIR).resolve(),
        _repo_path(BOSS_STREAMS_S28_DIR).resolve(),
    ):
        return load_cached_s28_stream(chart, tag, streams_dir=cdir, verify_sha=verify_sha)

    meta = json.loads((cdir / f"{tag}.json").read_text(encoding="utf8"))
    kl_path = cdir / f"{tag}_kc_l.npy"
    kr_path = cdir / f"{tag}_kc_r.npy"
    d4_path = cdir / f"{tag}_dn4.npy"
    t4_path = cdir / f"{tag}_tonic4.npy"
    if verify_sha:
        files_meta = meta.get("files", {})
        for key, path in (("kc_l", kl_path), ("kc_r", kr_path), ("dn4", d4_path), ("tonic4", t4_path)):
            if files_meta.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"SHA256 mismatch for {path}")

    targets_per_key, ln_intervals_per_key, _total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    kc_l = np.load(kl_path, mmap_mode="r")
    return {
        "kc_l": kc_l,
        "kc_r": np.load(kr_path, mmap_mode="r"),
        "dn4": np.load(d4_path, mmap_mode="r"),
        "tonic4": np.load(t4_path, mmap_mode="r"),
        "targets_per_key": targets_per_key,
        "ln_intervals_per_key": ln_intervals_per_key,
        "lead_in_ms": int(meta.get("lead_in_ms", lead_in_ms)),
        "frames": int(meta.get("frames", len(kc_l))),
        "cached": True,
    }


def _encode_uncached_chart_gpu(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
    *,
    osu_text: str | None = None,
) -> dict[str, Any]:
    """Lazy-import `OsuUserPoolEncoder` ONLY for uncached charts/speeds."""
    cdir = _repo_path(STREAMS_CUSTOM_DIR)
    cdir.mkdir(parents=True, exist_ok=True)
    digest = chart.digest()
    s10 = int(round(float(scroll_speed) * 10))
    tag = f"custom_{digest[:12]}_s{s10}"

    # If the server is running with CUDA_VISIBLE_DEVICES=-1 for parallel safety,
    # spawn a short-lived subprocess with GPU visibility restored so main server VRAM stays 0.
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        tmp_osu: Path | None = None
        src_path = Path(chart.source_path) if chart.source_path and Path(chart.source_path).exists() else None
        if src_path is None:
            if osu_text is None:
                raise RuntimeError("Cannot encode in-memory chart without osu_text or source_path")
            fd, tmp_name = tempfile.mkstemp(suffix=".osu", prefix="fly_encode_")
            os.close(fd)
            tmp_osu = Path(tmp_name)
            tmp_osu.write_text(osu_text, encoding="utf8")
            src_path = tmp_osu

        try:
            env = dict(os.environ)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            cmd = [
                sys.executable,
                "-m",
                "synapses.fly_vs_human_match",
                "--encode-only",
                str(src_path),
                "--scroll-speed",
                f"{float(scroll_speed):.4f}",
                "--cache-dir",
                str(cdir),
                "--tag",
                tag,
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "Unknown GPU encoding error").strip()
                raise RuntimeError(f"GPU encoding failed for uncached chart: {err_msg[-600:]}")
        finally:
            if tmp_osu is not None and tmp_osu.exists():
                tmp_osu.unlink(missing_ok=True)

        loaded = _load_cached_stream(chart, slug, scroll_speed, verify_sha=False)
        if loaded is None:
            raise RuntimeError("GPU encoder subprocess finished but cached stream was not found")
        return loaded

    # Direct in-process lazy import when GPU is explicitly enabled
    from .osu_user_pool_trainer import OsuUserPoolEncoder, encode_chart_with_tonic_gpu

    encoder = OsuUserPoolEncoder()
    return encode_chart_with_tonic_gpu(
        chart,
        scroll_speed=float(scroll_speed),
        cache_dir=cdir,
        tag=tag,
        encoder=encoder,
    )


# ---------------------------------------------------------------------------
# Audio Resolution & 44.1 kHz Synced WAV Synthesis
# ---------------------------------------------------------------------------

def _is_safe_relative_audio_name(audio_name: str) -> bool:
    """Reject absolute paths, drive prefixes, NUL bytes, or `..` traversal segments."""
    if not audio_name or "\x00" in audio_name:
        return False
    p_win = PureWindowsPath(audio_name)
    p_pos = PurePosixPath(audio_name)
    if p_win.is_absolute() or p_pos.is_absolute() or p_win.drive or p_win.root or p_pos.root:
        return False
    if ".." in p_win.parts or ".." in p_pos.parts:
        return False
    return True


def _find_extracted_chart_audio(chart: OsuChart, slug: str | None = None, osu_text: str | None = None) -> Path | None:
    """Locate real song audio in `runs/osu-user-maps/audio` or `runs/osu-boss-maps/audio` or chart headers."""
    valid_exts = (".mp3", ".ogg", ".wav", ".flac")
    if slug and _is_safe_relative_audio_name(slug) and Path(slug).name == slug:
        for audio_dir in (_repo_path(AUDIO_DIR), _repo_path(BOSS_AUDIO_DIR), _repo_path(DAN_AUDIO_DIR)):
            if audio_dir.exists():
                audio_root = audio_dir.resolve()
                for ext in valid_exts:
                    cand = (audio_root / f"{slug}{ext}").resolve()
                    if cand.is_relative_to(audio_root) and cand.is_file():
                        return cand

    text = osu_text
    src = Path(chart.source_path) if chart.source_path and Path(chart.source_path).exists() else None
    if text is None and src is not None:
        text = src.read_text(encoding="utf8", errors="ignore")
    if not text:
        return None

    audio_name: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("audiofilename:"):
            audio_name = s.split(":", 1)[1].strip()
            break
    if not audio_name or audio_name.lower() == "virtual.wav":
        return None
    if not _is_safe_relative_audio_name(audio_name):
        return None

    if src is not None:
        src_dir = src.parent.resolve()
        cand = (src_dir / audio_name).resolve()
        if cand.is_relative_to(src_dir) and cand.is_file() and cand.suffix.lower() in valid_exts:
            return cand

    maps_root = _repo_path(USER_MAPS_ROOT).resolve()
    if not maps_root.exists():
        return None

    if slug and slug in POOL_AUDIO_SUBDIRS:
        sub_root = (maps_root / POOL_AUDIO_SUBDIRS[slug]).resolve()
        sub = (sub_root / audio_name).resolve()
        if sub.is_relative_to(sub_root) and sub.is_file() and sub.suffix.lower() in valid_exts:
            return sub

    # Avoid matching generic `audio.mp3` to the wrong song folder; only rglob plain filenames
    base_name = Path(audio_name).name
    has_glob = any(ch in base_name for ch in ("*", "?", "[", "]"))
    if (
        base_name == audio_name
        and not has_glob
        and (base_name.lower() != "audio.mp3" or (slug and slug in POOL_AUDIO_SUBDIRS))
    ):
        search_root = (
            (maps_root / POOL_AUDIO_SUBDIRS[slug]).resolve()
            if (slug and slug in POOL_AUDIO_SUBDIRS)
            else maps_root
        )
        if search_root.exists():
            for match in search_root.rglob(base_name):
                rmatch = match.resolve()
                if rmatch.is_relative_to(search_root) and rmatch.is_file() and rmatch.suffix.lower() in valid_exts:
                    return rmatch
    return None


def _decode_audio_pcm_44100_stereo(src_audio: Path) -> np.ndarray:
    """Decode `src_audio` via `imageio_ffmpeg` to cached `(N, 2)` `int16` 44.1 kHz stereo PCM."""
    key = str(src_audio.resolve())
    with _AUDIO_PCM_LOCK:
        cached = _AUDIO_PCM_CACHE.get(key)
        if cached is not None:
            _AUDIO_PCM_CACHE.move_to_end(key)
            return cached

    import imageio_ffmpeg as ffmpeg_io

    ffmpeg_exe = ffmpeg_io.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).reshape(-1, 2).copy()

    with _AUDIO_PCM_LOCK:
        _AUDIO_PCM_CACHE[key] = pcm
        _AUDIO_PCM_CACHE.move_to_end(key)
        while len(_AUDIO_PCM_CACHE) > MAX_CACHED_AUDIO_PCM:
            _AUDIO_PCM_CACHE.popitem(last=False)
    return pcm


def _pcm16_to_wav_bytes(pcm16: np.ndarray, sr: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.ascontiguousarray(pcm16, dtype=np.int16).tobytes())
    return buf.getvalue()


def build_synced_wav_bytes(
    chart: OsuChart,
    duration_ms: int,
    *,
    lead_in_ms: int,
    slug: str | None = None,
    osu_text: str | None = None,
    seed: int = 8500,
) -> tuple[bytes, str]:
    """Return `(wav_bytes, audio_source_label)` (`"real_song"` or `"synthesized"`) synced to `lead_in_ms`."""
    sr = 44100
    target_samples = max(1, int(round(float(duration_ms) * sr / 1000.0)))
    src_audio = _find_extracted_chart_audio(chart, slug=slug, osu_text=osu_text)

    if src_audio is not None:
        try:
            pcm = _decode_audio_pcm_44100_stereo(src_audio)
            pad_samples = max(0, int(round(float(lead_in_ms) * sr / 1000.0)))
            out_pcm = np.zeros((target_samples, 2), dtype=np.int16)
            if pad_samples < target_samples and len(pcm) > 0:
                copy_n = min(len(pcm), target_samples - pad_samples)
                out_pcm[pad_samples : pad_samples + copy_n] = pcm[:copy_n]
            return _pcm16_to_wav_bytes(out_pcm, sr=sr), "real_song"
        except Exception:
            pass

    # Clean 44.1 kHz stereo percussion track matching `synthesize_chart_audio_1ms` [TimingPoints] grid
    n_samples = target_samples
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    uninh = [tp for tp in chart.timing_points if tp.uninherited and tp.beat_length_ms > 0.0]
    if not uninh:
        uninh = [TimingPoint(0.0, 500.0, 4, True)]

    kick_len = int(0.095 * sr)
    u_kick = np.arange(kick_len) / sr
    kick_env = np.minimum(u_kick / 0.002, 1.0) * np.exp(-u_kick / 0.036)
    kick_wave = 0.52 * np.sin(2.0 * np.pi * (150.0 * u_kick + 40.0 * (1.0 - np.exp(-u_kick / 0.018)))) * kick_env

    snare_len = int(0.065 * sr)
    u_snare = np.arange(snare_len) / sr
    snare_env = np.minimum(u_snare / 0.001, 1.0)

    hat_len = int(0.025 * sr)
    u_hat = np.arange(hat_len) / sr
    hat_env = np.minimum(u_hat / 0.0008, 1.0) * np.exp(-u_hat / 0.007)

    for idx, tp in enumerate(uninh):
        t_start = max(0.0, tp.time_ms + float(lead_in_ms))
        t_end = (uninh[idx + 1].time_ms + float(lead_in_ms)) if idx + 1 < len(uninh) else float(duration_ms)
        sub_ms = max(40.0, tp.beat_length_ms / 4.0)
        beat_idx = 0
        t = t_start
        while t < min(t_end, float(duration_ms)) - 10.0:
            s0 = int(round(t * 0.001 * sr))
            if beat_idx % (4 * max(1, tp.meter)) == 0:
                w = kick_wave
            elif beat_idx % 4 == 0:
                noise = rng.standard_normal(snare_len)
                w = (
                    0.26 * noise * np.exp(-u_snare / 0.015)
                    + 0.18 * np.sin(2.0 * np.pi * 310.0 * u_snare) * np.exp(-u_snare / 0.022)
                ) * snare_env
            elif beat_idx % 2 == 0:
                noise = rng.standard_normal(hat_len)
                w = 0.09 * noise * hat_env
            else:
                w = None

            if w is not None and 0 <= s0 < n_samples:
                dst1 = min(n_samples, s0 + len(w))
                seg = w[: dst1 - s0]
                left[s0:dst1] += seg
                right[s0:dst1] += seg
            beat_idx += 1
            t += sub_ms

    stereo = np.stack([np.tanh(left * 0.85), np.tanh(right * 0.85)], axis=1)
    pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    return _pcm16_to_wav_bytes(pcm16, sr=sr), "synthesized"


# ---------------------------------------------------------------------------
# Exact OD9 Per-Note Judgment Timeline (Bit-for-Bit with `score_osu_4k`)
# ---------------------------------------------------------------------------

def _judge_window(abs_dt: float, windows: tuple[float, ...]) -> int:
    for i, bound in enumerate(windows[:5]):
        if abs_dt <= bound:
            return i
    return 5


def compute_detailed_judgment_timeline(
    chart: OsuChart,
    downs_per_key: list[np.ndarray],
    ups_per_key: list[np.ndarray],
    *,
    lead_in_ms: int,
    duration_ms: int,
) -> list[dict[str, Any]]:
    """Build per-note/LN-tail OD9 judgments matching `score_osu_4k` bit-for-bit."""
    raw_d = [np.asarray(d, dtype=np.float64) - float(lead_in_ms) for d in downs_per_key]
    raw_u = [np.asarray(u, dtype=np.float64) - float(lead_in_ms) for u in ups_per_key]

    notes_by_key: list[list[OsuNote]] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)

    raw_events: list[tuple[float, int, int, str, int, float | None]] = []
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
                res_h = _judge_window(abs(dt_h), OD9_WINDOWS)
                t_j_h = min(float(duration_ms), float(dk[matched_idx]) + float(lead_in_ms))
            else:
                dt_h = None
                res_h = 5
                t_j_h = min(float(duration_ms), float(t_s + OD9_WINDOWS[4] + lead_in_ms))

            raw_events.append(
                (t_j_h, int(note.lane), int(k), "ln_head" if note.is_ln else "tap", int(res_h), dt_h)
            )

            if note.is_ln:
                if res_h < 5 and matched_idx >= 0:
                    d_t = float(dk[matched_idx])
                    u_t = float(uk[matched_idx]) if matched_idx < len(uk) else float(chart.duration_ms)
                    dt_tail = u_t - note.end_ms
                    if u_t > d_t and abs(dt_tail) <= LN_TAIL_WINDOWS[4]:
                        res_t = _judge_window(abs(dt_tail), LN_TAIL_WINDOWS)
                        t_j_t = min(float(duration_ms), u_t + float(lead_in_ms))
                        dt_t_val: float | None = float(dt_tail)
                    else:
                        res_t = 5
                        t_j_t = min(float(duration_ms), float(note.end_ms + LN_TAIL_WINDOWS[4] + lead_in_ms))
                        dt_t_val = float(dt_tail)
                else:
                    res_t = 5
                    t_j_t = min(float(duration_ms), float(note.end_ms + lead_in_ms))
                    dt_t_val = None
                raw_events.append((t_j_t, int(note.lane), int(k), "ln_tail", int(res_t), dt_t_val))

    raw_events.sort(key=lambda item: (item[0], item[1]))
    counts = [0, 0, 0, 0, 0, 0]
    combo = 0
    timeline: list[dict[str, Any]] = []
    for t_j, lane, k, kind, code, dt_val in raw_events:
        counts[code] += 1
        combo = (combo + 1) if code < 5 else 0
        tot = sum(counts)
        weighted = sum(counts[i] * float(LAZER_WEIGHTS[i]) for i in range(6))
        acc = weighted / (305.0 * max(tot, 1))
        timeline.append(
            {
                "t_ms": round(float(t_j), 2),
                "lane": lane,
                "key": k,
                "kind": kind,
                "code": code,
                "label": J_LABELS[code],
                "dt_ms": round(float(dt_val), 2) if dt_val is not None else None,
                "combo": combo,
                "acc": round(float(acc), 6),
                "counts": list(counts),
            }
        )
    return timeline


# ---------------------------------------------------------------------------
# Telemetry Downsampling (50 Hz 4-DN Firing + Contact Force)
# ---------------------------------------------------------------------------

def _dn_ema_5ms_from_1ms(dn_spikes_1ms: np.ndarray) -> np.ndarray:
    """Compute causal `tau=25 ms` EMA firing rate (Hz) per 5 ms frame `[n_frames, 4]`."""
    n_frames = len(dn_spikes_1ms) // 5
    if n_frames == 0:
        return np.zeros((0, 4), dtype=np.float32)
    bins = dn_spikes_1ms[: n_frames * 5].reshape(n_frames, 5, 4).sum(axis=1).astype(np.float64) / 0.005
    ema_out = np.empty((n_frames, 4), dtype=np.float32)
    ema = np.zeros(4, dtype=np.float64)
    decay = math.exp(-5.0 / 25.0)
    alpha = 1.0 - decay
    for f in range(n_frames):
        ema = decay * ema + alpha * bins[f]
        ema_out[f] = ema
    return ema_out


def _surrogate_contact_force_5ms(
    downs_per_key: list[np.ndarray],
    ups_per_key: list[np.ndarray],
    n_frames: int,
) -> np.ndarray:
    """Clean 1D-VNC physical keycap contact force surrogate (N) when MuJoCo isn't active."""
    force = np.zeros((n_frames, 4), dtype=np.float32)
    for k in range(4):
        dk = downs_per_key[k]
        uk = ups_per_key[k]
        for i in range(len(dk)):
            d_ms = int(dk[i])
            u_ms = int(uk[i]) if i < len(uk) else n_frames * 5
            f0 = max(0, d_ms // 5)
            f1 = min(n_frames, max(f0 + 1, (u_ms + 4) // 5))
            if f1 > f0:
                t_rel = (np.arange(f1 - f0, dtype=np.float32) * 5.0)
                # Initial strike transient (~20 N) settling to sustained hold force (~14 N)
                force[f0:f1, k] = 14.0 + 7.5 * np.exp(-t_rel / 18.0)
    return force


def _surrogate_dn_hz_from_events(
    downs_per_key: list[np.ndarray],
    n_frames: int,
) -> np.ndarray:
    """Build causal 5 ms DN burst envelopes (Hz) aligned ~15 ms before recorded 1 ms key downs."""
    hz = np.zeros((n_frames, 4), dtype=np.float32)
    for k in range(4):
        dk = downs_per_key[k]
        for d_val in dk:
            f0 = max(0, int(round((float(d_val) - 15.0) / 5.0)))
            f1 = min(n_frames, f0 + 9)
            if f1 > f0:
                t_rel = np.arange(f1 - f0, dtype=np.float32) * 5.0
                pulse = 115.0 * np.exp(-t_rel / 18.0)
                hz[f0:f1, k] = np.maximum(hz[f0:f1, k], pulse)
    return hz


def _find_v2_recorded_events_npz(
    engine: str,
    slug: str,
    chart_digest: str,
    scroll_speed: float,
) -> Path | None:
    """Locate an exact 1 ms recorded `v2` event `.npz` (study archive or arena cache)."""
    spec = V2_ENGINE_SPECS.get(engine)
    if spec is None:
        return None
    s_int = int(round(float(scroll_speed)))
    ev_dir = _repo_path(V2_EVENTS_DIR)
    cand_study = ev_dir / f"{spec['event_prefix']}_{slug}_S{s_int}.npz"
    if cand_study.is_file():
        return cand_study
    cache_dir = _repo_path(V2_ARENA_CACHE_DIR)
    cand_cache = cache_dir / f"{engine}_{slug}_{chart_digest[:10]}_S{s_int}.npz"
    if cand_cache.is_file():
        return cand_cache
    return None


def _available_v2_recorded_speeds(slug: str, chart_digest: str) -> dict[str, list[int]]:
    """Return speeds per `v2` engine that have instant pre-recorded 1 ms event `.npz` logs."""
    out: dict[str, list[int]] = {}
    for eng in V2_ENGINE_SPECS:
        spds = [
            s for s in KNOWN_SPEEDS
            if _find_v2_recorded_events_npz(eng, slug, chart_digest, float(s)) is not None
        ]
        if spds:
            out[eng] = spds
    return out


def _downsample_telemetry(
    dn_rate_hz_5ms: np.ndarray,
    contact_n_5ms: np.ndarray,
    *,
    bin_ms: int = TELEMETRY_BIN_MS,
    channels: tuple[dict[str, Any], ...] | list[dict[str, Any]] = DN_HUD_CHANNELS,
) -> dict[str, Any]:
    """Downsample 5 ms `(200 Hz)` neural & contact force arrays to `50 Hz` (`20 ms`)."""
    frames_per_bin = max(1, bin_ms // 5)
    n_frames = len(dn_rate_hz_5ms)
    n_bins = max(1, (n_frames + frames_per_bin - 1) // frames_per_bin)

    dn_out = np.zeros((n_bins, 4), dtype=np.float32)
    cf_out = np.zeros((n_bins, 4), dtype=np.float32)
    for b in range(n_bins):
        s = b * frames_per_bin
        e = min(n_frames, s + frames_per_bin)
        if e > s:
            dn_out[b] = dn_rate_hz_5ms[s:e].max(axis=0)
            cf_out[b] = contact_n_5ms[s:e].max(axis=0)

    return {
        "dt_ms": int(frames_per_bin * 5),
        "hz": float(1000.0 / (frames_per_bin * 5)),
        "n_samples": int(n_bins),
        "channels": list(channels),
        "dn_hz_by_key": [
            [round(float(v), 1) for v in dn_out[:, k]]
            for k in range(4)
        ],
        "contact_n_by_key": [
            [round(float(v), 2) for v in cf_out[:, k]]
            for k in range(4)
        ],
    }


# ---------------------------------------------------------------------------
# Backend State & Match Orchestration
# ---------------------------------------------------------------------------

def _align_strip_frames(arr: np.ndarray, target_frames: int) -> np.ndarray:
    """Align `(T, 4)` multi-strip array to exact `target_frames` length."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if len(arr) == target_frames:
        return arr
    if len(arr) > target_frames:
        return np.ascontiguousarray(arr[:target_frames], dtype=np.float32)
    pad = np.zeros((target_frames - len(arr), arr.shape[1]), dtype=np.float32)
    return np.ascontiguousarray(np.vstack([arr, pad]), dtype=np.float32)


class MatchBackend:
    """Thread-safe CPU-first backend managing charts, engines, matches, and OD9 scoring."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool_charts: dict[str, tuple[OsuChart, float]] = {}
        self._extra_pool_charts: dict[str, OsuChart] = {}
        self._dan_charts: dict[str, OsuChart] = {}
        self._boss_charts: dict[str, OsuChart] = {}
        self._unseen_chart: OsuChart | None = None
        self._uploaded_charts: OrderedDict[str, dict[str, Any]] = OrderedDict()

        self._v2_conns = None
        self._v2_fconn = None
        self._manc_conn = None
        self._manc_ro = None
        self._cpu_boxeye = None

        self._matches: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _ensure_pool_loaded(self) -> None:
        with self._lock:
            if not self._pool_charts:
                pool_dir = _repo_path(POOL_DIR)
                for slug, fname, stars in USER_POOL_MAPS:
                    p = pool_dir / fname
                    if p.exists():
                        self._pool_charts[slug] = (parse_osu_4k(p), float(stars))
            if not self._extra_pool_charts:
                extra_dir = _repo_path(EXTRA_POOL_CHARTS_DIR)
                if extra_dir.exists():
                    for slug in EXTRA_POOL_SLUGS:
                        p = extra_dir / f"{slug}.osu"
                        if p.exists():
                            try:
                                self._extra_pool_charts[slug] = parse_osu_4k(p)
                            except Exception:
                                continue
            if not self._dan_charts:
                dan_dir = _repo_path(DAN_CHARTS_DIR)
                if dan_dir.exists():
                    for slug in DAN_SLUGS:
                        p = dan_dir / f"{slug}.osu"
                        if p.exists():
                            try:
                                self._dan_charts[slug] = parse_osu_4k(p)
                            except Exception:
                                continue
            if not self._boss_charts:
                boss_charts_dir = _repo_path(BOSS_CHARTS_DIR)
                if boss_charts_dir.exists():
                    for slug in BOSS_SLUGS:
                        p = boss_charts_dir / f"{slug}.osu"
                        if p.exists():
                            try:
                                self._boss_charts[slug] = parse_osu_4k(p)
                            except Exception:
                                continue
            if self._unseen_chart is None:
                up = _repo_path(UNSEEN_MAP_PATH)
                if up.exists():
                    self._unseen_chart = parse_osu_4k(up)

    def _ensure_v2_cpu(self) -> tuple[Any, dict]:
        with self._lock:
            if self._v2_conns is None:
                self._v2_conns = load_v2_connectomes()
            if self._v2_fconn is None:
                self._v2_fconn = prepare_fast_connectomes(self._v2_conns)
            return self._v2_conns, self._v2_fconn

    def _ensure_manc_cpu(self) -> tuple[dict, np.ndarray]:
        with self._lock:
            if self._manc_conn is None:
                self._manc_conn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
            if self._manc_ro is None:
                ro_sel, _ = compute_selective_ensemble_readout(self._manc_conn, MANC_VNC_PARAMS)
                self._manc_ro = ro_sel
            return self._manc_conn, self._manc_ro

    def _ensure_cpu_boxeye(self):
        with self._lock:
            if self._cpu_boxeye is None:
                eye, _yx, _dev = get_boxeye(device="cpu")
                self._cpu_boxeye = eye
            return self._cpu_boxeye

    def _load_or_extract_optic_v7(
        self,
        chart: OsuChart,
        chart_eval: OsuChart,
        slug: str,
        scroll_speed: float,
        target_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        optic_dirs = [_repo_path(OPTIC_V7_DIR)]
        if abs(float(scroll_speed) - 28.0) < 1e-6:
            optic_dirs.append(_repo_path(BOSS_OPTIC_V7_S28_DIR))
        elif abs(float(scroll_speed) - 34.0) < 1e-6:
            optic_dirs.append(_repo_path(DAN_OPTIC_V7_S34_DIR))
        raw_v7 = None
        for odir in optic_dirs:
            if not odir.exists():
                continue
            try:
                raw_v7 = load_cached_optic_v7_stream(
                    chart,
                    slug,
                    scroll_speed,
                    cache_dir=odir,
                    verify_sha=True,
                )
                break
            except (FileNotFoundError, ValueError, OSError, KeyError):
                continue
        if raw_v7 is None:
            eye = self._ensure_cpu_boxeye()
            raw_v7 = extract_multistrip_from_chart(
                chart_eval,
                scroll_speed=float(scroll_speed),
                boxeye=eye,
            )
        return (
            _align_strip_frames(raw_v7["s_hit"], target_frames),
            _align_strip_frames(raw_v7["s_pre"], target_frames),
            _align_strip_frames(raw_v7["s_mid"], target_frames),
            _align_strip_frames(raw_v7["s_hi"], target_frames),
        )

    def _chart_summary(
        self,
        map_id: str,
        chart: OsuChart,
        *,
        stars: float | None,
        category: str,
        slug_for_streams: str,
    ) -> dict[str, Any]:
        avail_speeds = [
            spd for spd in KNOWN_SPEEDS
            if _find_cached_stream_files(chart, slug_for_streams, float(spd)) is not None
        ]
        v2_ready = _available_v2_recorded_speeds(slug_for_streams, chart.digest())
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        if category == "dan":
            default_speed = 34
        else:
            default_speed = 28 if 28 in avail_speeds else (avail_speeds[0] if avail_speeds else 28)
        return {
            "id": map_id,
            "slug": slug_for_streams,
            "category": category,
            "title": chart.title,
            "artist": chart.artist,
            "version": chart.version,
            "creator": chart.creator,
            "stars": stars,
            "bpm": round(float(chart.bpm), 1),
            "od": round(float(chart.overall_difficulty), 1),
            "notes": len(chart.notes),
            "taps": int(n_taps),
            "lns": int(n_lns),
            "duration_ms": int(chart.duration_ms + chart.lead_in_ms),
            "lead_in_ms": int(chart.lead_in_ms),
            "available_speeds": avail_speeds,
            "v2_ready": v2_ready,
            "default_speed": default_speed,
        }

    def get_catalog(self) -> dict[str, Any]:
        self._ensure_pool_loaded()
        with self._lock:
            pool_snapshot = list(self._pool_charts.items())
            extra_pool_snapshot = list(self._extra_pool_charts.items())
            dan_snapshot = list(self._dan_charts.items())
            boss_snapshot = list(self._boss_charts.items())
            unseen_chart = self._unseen_chart
            uploaded_snapshot = list(self._uploaded_charts.items())

        pool_items = [
            self._chart_summary(
                slug,
                chart,
                stars=stars,
                category="pool",
                slug_for_streams=slug,
            )
            for slug, (chart, stars) in pool_snapshot
        ]
        extra_pool_items = [
            self._chart_summary(
                f"extra:{slug}",
                chart,
                stars=None,
                category="extra_pool",
                slug_for_streams=slug,
            )
            for slug, chart in extra_pool_snapshot
        ]
        dan_items = [
            self._chart_summary(
                f"dan:{slug}",
                chart,
                stars=None,
                category="dan",
                slug_for_streams=slug,
            )
            for slug, chart in dan_snapshot
        ]
        boss_items = [
            self._chart_summary(
                f"boss:{slug}",
                chart,
                stars=None,
                category="boss",
                slug_for_streams=slug,
            )
            for slug, chart in boss_snapshot
        ]
        unseen_items: list[dict[str, Any]] = []
        if unseen_chart is not None:
            unseen_items.append(
                self._chart_summary(
                    "unseen_human_pick",
                    unseen_chart,
                    stars=None,
                    category="unseen",
                    slug_for_streams="unseen_human_pick",
                )
            )
        for uid, entry in uploaded_snapshot:
            unseen_items.append(
                self._chart_summary(
                    uid,
                    entry["chart"],
                    stars=None,
                    category="uploaded",
                    slug_for_streams=uid,
                )
            )

        weights = discover_weight_files()
        v2_engines = [
            {
                "id": eng_id,
                "label": spec["label"],
                "profile": spec["profile"],
                "available": _repo_path(spec["weights_path"]).is_file(),
            }
            for eng_id, spec in V2_ENGINE_SPECS.items()
        ]
        return {
            "ok": True,
            "pool_maps": pool_items,
            "extra_pool_maps": extra_pool_items,
            "dan_maps": dan_items,
            "boss_maps": boss_items,
            "unseen_maps": unseen_items,
            "weights": weights,
            "default_weights": weights[0]["path"] if weights else None,
            "v2_engines": v2_engines,
            "known_speeds": list(KNOWN_SPEEDS),
            "lane_to_key": list(LANE_TO_KEY),
            "key_to_lane": list(KEY_TO_LANE),
            "lane_names": list(LANE_NAMES),
            "od9_windows": list(OD9_WINDOWS),
            "ln_tail_windows": list(LN_TAIL_WINDOWS),
            "lazer_weights": [float(x) for x in LAZER_WEIGHTS],
            "dn_hud_channels": list(DN_HUD_CHANNELS),
            "v2_dn_hud_channels": list(V2_DN_HUD_CHANNELS),
        }

    def upload_osu(self, osu_text: str, filename: str = "custom.osu", scroll_speed: float = 28.0) -> dict[str, Any]:
        chart = parse_osu_4k_text(osu_text, source_path=None)
        digest = chart.digest()
        map_id = f"custom_{digest[:12]}"
        with self._lock:
            self._uploaded_charts[map_id] = {
                "chart": chart,
                "filename": Path(filename).name,
                "osu_text": osu_text,
            }
            self._uploaded_charts.move_to_end(map_id)
            while len(self._uploaded_charts) > MAX_UPLOADED_CHARTS:
                self._uploaded_charts.popitem(last=False)
        summary = self._chart_summary(
            map_id,
            chart,
            stars=None,
            category="uploaded",
            slug_for_streams=map_id,
        )
        summary["ok"] = True
        summary["filename"] = Path(filename).name
        summary["cached_at_requested_speed"] = (
            _find_cached_stream_files(chart, map_id, float(scroll_speed)) is not None
        )
        return summary

    def _resolve_chart_entry(self, map_id: str) -> tuple[str, OsuChart, float | None, str | None]:
        self._ensure_pool_loaded()
        with self._lock:
            if map_id in self._pool_charts:
                ch, st = self._pool_charts[map_id]
                return map_id, ch, st, None
            if map_id.startswith("extra:"):
                eslug = map_id[len("extra:") :]
                if eslug in self._extra_pool_charts:
                    return eslug, self._extra_pool_charts[eslug], None, None
            if map_id in self._extra_pool_charts:
                return map_id, self._extra_pool_charts[map_id], None, None
            if map_id.startswith("dan:"):
                dslug = map_id[len("dan:") :]
                if dslug in self._dan_charts:
                    return dslug, self._dan_charts[dslug], None, None
            if map_id in self._dan_charts:
                return map_id, self._dan_charts[map_id], None, None
            if map_id.startswith("boss:"):
                bslug = map_id[len("boss:") :]
                if bslug in self._boss_charts:
                    return bslug, self._boss_charts[bslug], None, None
            if map_id in self._boss_charts:
                return map_id, self._boss_charts[map_id], None, None
            if map_id == "unseen_human_pick" and self._unseen_chart is not None:
                return "unseen_human_pick", self._unseen_chart, None, None
            if map_id in self._uploaded_charts:
                ent = self._uploaded_charts[map_id]
                return map_id, ent["chart"], None, ent["osu_text"]
        raise KeyError(f"Unknown map_id: {map_id!r}")

    def _resolve_weights_path(self, weights_arg: str | None) -> Path:
        if weights_arg:
            p = _repo_path(Path(weights_arg)).resolve()
            allowed_roots = (
                _repo_path(RESULTS_DIR).resolve(),
                (REPO_ROOT / "runs").resolve(),
            )
            if not any(p.is_relative_to(root) for root in allowed_roots):
                raise ValueError(f"weights_path must reside inside results/ or runs/: {weights_arg!r}")
            if p.suffix.lower() != ".npz":
                raise ValueError(f"weights_path must be a .npz file: {weights_arg!r}")
            if not p.is_file():
                raise FileNotFoundError(f"Weights file not found: {weights_arg}")
            return p
        weights = discover_weight_files()
        if not weights:
            raise FileNotFoundError("No trained .npz weight files found under results/")
        return _repo_path(Path(weights[0]["path"]))

    def _prepare_v2_match(
        self,
        *,
        map_id: str,
        slug: str,
        chart: OsuChart,
        stars: float | None,
        osu_text: str | None,
        scroll_speed: float,
        engine: str,
        max_sim_ms: int | None,
        t0: float,
    ) -> dict[str, Any]:
        """Prepare a FlyNet - Mania `v2` Level 1 or Level 5 match (instant replay or isolated GPU run)."""
        spec = V2_ENGINE_SPECS[engine]
        spd = float(scroll_speed)
        approach_ms, _v_px_per_ms = scroll_speed_geometry(spd)
        digest = chart.digest()

        ev_npz = _find_v2_recorded_events_npz(engine, slug, digest, spd)
        used_recorded = ev_npz is not None
        tmp_ev_npz: Path | None = None
        if ev_npz is None:
            w_req = _repo_path(spec["weights_path"])
            if not w_req.is_file():
                raise FileNotFoundError(
                    f"Missing FlyNet v2 checkpoint for {engine}: {spec['weights_path']}"
                )
            if max_sim_ms is not None and int(max_sim_ms) > 0:
                # Never pollute the full-song disk cache with a partial clipped run
                fd, tmp_name = tempfile.mkstemp(suffix=".npz", prefix=f"fly_v2_{engine}_")
                os.close(fd)
                tmp_ev_npz = Path(tmp_name)
                ev_npz = tmp_ev_npz
            else:
                cache_dir = _repo_path(V2_ARENA_CACHE_DIR)
                cache_dir.mkdir(parents=True, exist_ok=True)
                s_int = int(round(spd))
                ev_npz = cache_dir / f"{engine}_{slug}_{digest[:10]}_S{s_int}.npz"
            self._run_v2_engine_subprocess(
                engine=engine,
                chart=chart,
                slug=slug,
                scroll_speed=spd,
                out_npz=ev_npz,
                osu_text=osu_text,
                max_sim_ms=max_sim_ms,
            )

        try:
            with np.load(ev_npz) as z:
                lead_in_ms = int(z["lead_in_ms"])
                downs_raw = [np.asarray(z[f"downs_{k}"], dtype=np.float64) for k in range(4)]
                ups_raw = [np.asarray(z[f"ups_{k}"], dtype=np.float64) for k in range(4)]
        finally:
            if tmp_ev_npz is not None and tmp_ev_npz.exists():
                tmp_ev_npz.unlink(missing_ok=True)

        full_duration_ms = int(chart.duration_ms + lead_in_ms)
        if max_sim_ms is not None and int(max_sim_ms) > 0:
            duration_ms = min(full_duration_ms, max(5, int(max_sim_ms)))
        else:
            max_ev_ms = max(
                (int(math.ceil(float(u[-1]))) for u in ups_raw if len(u)),
                default=full_duration_ms,
            )
            duration_ms = max(full_duration_ms, max_ev_ms + 50)
        sim_frames = max(1, int(math.ceil(duration_ms / 5.0)))
        duration_ms = sim_frames * 5

        downs_per_key = [d[d <= duration_ms] for d in downs_raw]
        ups_per_key = [
            np.minimum(u[: len(d)], float(duration_ms)) if len(u) >= len(d) else np.minimum(d + 40.0, float(duration_ms))
            for d, u in zip(downs_per_key, ups_raw)
        ]

        chart_eval = chart
        if max_sim_ms is not None and int(max_sim_ms) > 0:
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

        fly_score = score_osu_4k(chart_eval, downs_per_key, ups_per_key, lead_in_ms=lead_in_ms)
        fly_judgments = compute_detailed_judgment_timeline(
            chart_eval,
            downs_per_key,
            ups_per_key,
            lead_in_ms=lead_in_ms,
            duration_ms=duration_ms,
        )
        dn_rate_hz_5ms = _surrogate_dn_hz_from_events(downs_per_key, sim_frames)
        contact_n_5ms = _surrogate_contact_force_5ms(downs_per_key, ups_per_key, sim_frames)
        telemetry = _downsample_telemetry(
            dn_rate_hz_5ms,
            contact_n_5ms,
            bin_ms=TELEMETRY_BIN_MS,
            channels=V2_DN_HUD_CHANNELS,
        )
        telemetry["contact_force_mode"] = (
            "recorded_1ms_v2_events" if used_recorded else "live_v2_gpu_events"
        )
        telemetry["optic_mode"] = spec["optic_mode"]
        telemetry["thorax_mode"] = spec["thorax_mode"]

        fly_events_by_lane: list[dict[str, list[int]]] = []
        for lane in range(4):
            k = LANE_TO_KEY[lane]
            fly_events_by_lane.append(
                {
                    "lane": lane,
                    "key": int(k),
                    "downs_ms": [int(round(float(x))) for x in downs_per_key[k]],
                    "ups_ms": [int(round(float(x))) for x in ups_per_key[k]],
                }
            )

        notes_payload = [
            {
                "id": idx,
                "lane": int(n.lane),
                "start_ms": round(float(n.start_ms), 2),
                "end_ms": round(float(n.end_ms), 2),
                "hit_ms": round(float(n.start_ms + lead_in_ms), 2),
                "end_hit_ms": round(float(n.end_ms + lead_in_ms), 2),
                "is_ln": bool(n.is_ln),
            }
            for idx, n in enumerate(chart_eval.notes)
        ]

        r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100
        wav_bytes, audio_source = build_synced_wav_bytes(
            chart_eval,
            duration_ms,
            lead_in_ms=lead_in_ms,
            slug=slug,
            osu_text=osu_text,
            seed=r_seed,
        )

        w_rel = _rel_str(_repo_path(spec["weights_path"]))
        match_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._matches[match_id] = {
                "chart": chart_eval,
                "lead_in_ms": lead_in_ms,
                "duration_ms": duration_ms,
                "scroll_speed": spd,
                "engine": engine,
                "optic_mode": spec["optic_mode"],
                "thorax_mode": spec["thorax_mode"],
                "weights_path": w_rel,
                "brain_profile": spec["profile"],
                "fly_score": fly_score,
                "wav_bytes": wav_bytes,
            }
            while len(self._matches) > MAX_CACHED_MATCHES:
                self._matches.popitem(last=False)

        prep_wall_s = round(time.perf_counter() - t0, 3)
        return {
            "ok": True,
            "match_id": match_id,
            "map_id": map_id,
            "slug": slug,
            "title": chart_eval.title,
            "artist": chart_eval.artist,
            "version": chart_eval.version,
            "stars": stars,
            "bpm": round(float(chart_eval.bpm), 1),
            "od": round(float(chart_eval.overall_difficulty), 1),
            "engine": engine,
            "optic_mode": spec["optic_mode"],
            "thorax_mode": spec["thorax_mode"],
            "weights_path": w_rel,
            "brain_profile": spec["profile"],
            "cached_stream": used_recorded,
            "recorded_replay": used_recorded,
            "audio_source": audio_source,
            "audio_url": f"/api/audio/{match_id}",
            "prep_wall_s": prep_wall_s,
            "lead_in_ms": lead_in_ms,
            "scroll_speed": spd,
            "approach_ms": round(float(approach_ms), 2),
            "duration_ms": int(duration_ms),
            "lane_to_key": list(LANE_TO_KEY),
            "od9_windows": list(OD9_WINDOWS),
            "ln_tail_windows": list(LN_TAIL_WINDOWS),
            "lazer_weights": [float(x) for x in LAZER_WEIGHTS],
            "notes": notes_payload,
            "fly_events_by_lane": fly_events_by_lane,
            "fly_judgments": fly_judgments,
            "fly_score": fly_score,
            "telemetry": telemetry,
        }

    def _run_v2_engine_subprocess(
        self,
        *,
        engine: str,
        chart: OsuChart,
        slug: str,
        scroll_speed: float,
        out_npz: Path,
        osu_text: str | None = None,
        max_sim_ms: int | None = None,
    ) -> None:
        """Run a FlyNet `v2` Level 1 or Level 5 engine in a clean isolated GPU subprocess."""
        tmp_osu: Path | None = None
        src_path = Path(chart.source_path) if chart.source_path and Path(chart.source_path).exists() else None
        if src_path is None:
            if osu_text is None:
                raise RuntimeError("Cannot sight-read in-memory chart without osu_text or source_path")
            fd, tmp_name = tempfile.mkstemp(suffix=".osu", prefix="fly_v2_")
            os.close(fd)
            tmp_osu = Path(tmp_name)
            tmp_osu.write_text(osu_text, encoding="utf8")
            src_path = tmp_osu
        try:
            env = dict(os.environ)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env.setdefault("VISUAL_KC_CACHE", ".cache/visual-002")
            env.setdefault("PYTHONPATH", str(REPO_ROOT))
            cmd = [
                sys.executable,
                "-m",
                "synapses.fly_vs_human_match",
                "--run-v2-engine",
                engine,
                "--osu-path",
                str(src_path),
                "--slug",
                slug,
                "--scroll-speed",
                f"{float(scroll_speed):.4f}",
                "--out-npz",
                str(out_npz),
            ]
            if max_sim_ms is not None and int(max_sim_ms) > 0:
                cmd.extend(["--max-sim-ms", str(int(max_sim_ms))])
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "Unknown v2 GPU error").strip()
                raise RuntimeError(f"FlyNet v2 ({engine}) live run failed: {err_msg[-700:]}")
        finally:
            if tmp_osu is not None and tmp_osu.exists():
                tmp_osu.unlink(missing_ok=True)
        if not out_npz.is_file():
            raise RuntimeError(f"FlyNet v2 ({engine}) subprocess did not produce {out_npz}")

    def prepare_match(
        self,
        *,
        map_id: str,
        scroll_speed: float = 28.0,
        engine: str = "level5_v2_fast",
        weights_path: str | None = None,
        max_sim_ms: int | None = None,
        optic_mode: str = "v7",
        thorax_mode: str = "tethered",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        valid_engines = ("level5_v2_fast", "manc_3d", *V2_ENGINE_SPECS.keys())
        if engine not in valid_engines:
            raise ValueError(f"Invalid engine {engine!r}; expected one of {valid_engines}")
        if engine in V2_ENGINE_SPECS:
            slug, chart, stars, osu_text = self._resolve_chart_entry(map_id)
            return self._prepare_v2_match(
                map_id=map_id,
                slug=slug,
                chart=chart,
                stars=stars,
                osu_text=osu_text,
                scroll_speed=scroll_speed,
                engine=engine,
                max_sim_ms=max_sim_ms,
                t0=t0,
            )
        if optic_mode not in ("v7", "coba"):
            raise ValueError(f"Invalid optic_mode {optic_mode!r}; expected 'v7' or 'coba'")
        if thorax_mode not in ("tethered", "compliant"):
            raise ValueError(f"Invalid thorax_mode {thorax_mode!r}; expected 'tethered' or 'compliant'")

        spd = float(scroll_speed)
        approach_ms, _v_px_per_ms = scroll_speed_geometry(spd)
        slug, chart, stars, osu_text = self._resolve_chart_entry(map_id)
        w_path = self._resolve_weights_path(weights_path)

        enc = _load_cached_stream(chart, slug, spd, verify_sha=False)
        used_cached_stream = enc is not None
        if enc is None:
            enc = _encode_uncached_chart_gpu(chart, slug, spd, osu_text=osu_text)

        lead_in_ms = int(enc["lead_in_ms"])
        total_frames = int(enc["frames"]) if int(enc["frames"]) > 0 else len(enc["kc_l"])
        if max_sim_ms is not None and int(max_sim_ms) > 0:
            sim_frames = min(total_frames, max(1, int(math.ceil(int(max_sim_ms) / 5.0))))
        else:
            sim_frames = total_frames
        duration_ms = sim_frames * 5

        kc_l = np.asarray(enc["kc_l"][:sim_frames])
        kc_r = np.asarray(enc["kc_r"][:sim_frames])
        dn4 = np.asarray(enc["dn4"][:sim_frames])
        tonic4 = np.asarray(enc["tonic4"][:sim_frames])
        targets = [t[t <= duration_ms] for t in enc["targets_per_key"]]
        lns = [
            ln[ln[:, 0] <= duration_ms] if len(ln) else ln
            for ln in enc["ln_intervals_per_key"]
        ]

        chart_eval = chart
        if max_sim_ms is not None and int(max_sim_ms) > 0:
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

        conns, fconn = self._ensure_v2_cpu()
        w_seed = _pick_weight_seed(w_path, preferred=7201)
        state = load_trained_weights_npz(w_path, seed=w_seed)
        brain_cfg, transform_fn, brain_profile = resolve_brain_profile(w_path)
        effective_optic_mode = optic_mode if transform_fn in (_transform_phase8_pinnacle, _transform_phase7_optic_v7) else "legacy"
        if transform_fn in (_transform_phase8_pinnacle, _transform_phase7_optic_v7):
            s_hit, s_pre, s_mid, s_hi = self._load_or_extract_optic_v7(
                chart, chart_eval, slug, spd, len(dn4)
            )
            if optic_mode == "coba":
                coba_cfg = {
                    "dn4_w": float(brain_cfg["dn4_w"]),
                    "l1_w": float(brain_cfg["l1_w"]),
                }
                ov_coba = compute_coba_optic_streams(dn4, s_hit, s_pre, s_mid, s_hi, cfg=coba_cfg)
                dn4_eff = ov_coba["dn4_eff"]
                tonic4_eff = ov_coba["tonic4_signed"]
                _vs_trace = ov_coba["v_vs"]
            else:
                optic_extractor = (
                    extract_optic_v8_cfg
                    if transform_fn is _transform_phase8_pinnacle
                    else extract_optic_v7_cfg
                )
                ov7 = compute_optic_v7_streams(
                    dn4, s_hit, s_pre, s_mid, s_hi, optic_extractor(brain_cfg)
                )
                dn4_eff = ov7["dn4_eff"]
                tonic4_eff = ov7["tonic4_signed"]
                _vs_trace = ov7["v_vs"]
        else:
            dn4_eff, tonic4_eff = transform_fn(dn4, tonic4, brain_cfg)
        r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100

        aud_band = synthesize_chart_audio_1ms(
            chart_eval, duration_ms, lead_in_ms=lead_in_ms, seed=r_seed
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
            cfg=brain_cfg,
            connectomes=conns,
            fast_conn=fconn,
            aud_band=aud_band,
            tonic4=tonic4_eff,
            ln_intervals_per_key=lns,
            kc_substeps_per_ms=1,
            record_dn=True,
        )
        dn_1ms = res_1d["dn_spikes_1ms"]

        effective_thorax_mode = thorax_mode if engine == "manc_3d" else "tethered"
        thorax_pitch_deg = 0.0
        thorax_roll_deg = 0.0
        if engine == "manc_3d":
            mconn, ro_sel = self._ensure_manc_cpu()
            g_manc_lc10_hold_ns = float(brain_cfg.get("g_manc_lc10_hold_ns", 0.0))
            g_manc_l2_off_ext_ns = float(brain_cfg.get("g_manc_l2_off_ext_ns", 0.0))
            if thorax_mode == "compliant" and brain_cfg is PINNACLE_V8_CFG:
                # Frontier 3B calibrated hold/off-extensor gain for free-standing 2-DoF thorax
                if abs(g_manc_lc10_hold_ns - 6.0) < 1e-6:
                    g_manc_lc10_hold_ns = 7.5
                if abs(g_manc_l2_off_ext_ns - 6.0) < 1e-6:
                    g_manc_l2_off_ext_ns = 7.5
            tonic_hold_thresh = float(brain_cfg.get("tonic_hold_thresh", 0.18))
            tonic_ref = float(brain_cfg.get("tonic_ref", 0.3538))
            body = MancEmbodiedBody(
                conn=mconn,
                mode=thorax_mode,
                readout_w=ro_sel,
                g_manc_lc10_hold_ns=g_manc_lc10_hold_ns,
                g_manc_l2_off_ext_ns=g_manc_l2_off_ext_ns,
                tonic_hold_thresh=tonic_hold_thresh,
                tonic_ref=tonic_ref,
            )
            n_manc_frames = len(dn_1ms) // 5
            contact_n_5ms = np.empty((n_manc_frames, 4), dtype=np.float32)
            pass_tonic = (g_manc_lc10_hold_ns > 0.0) or (g_manc_l2_off_ext_ns > 0.0)
            for f in range(n_manc_frames):
                if pass_tonic:
                    r5 = body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5], tonic4_row=tonic4_eff[f])
                else:
                    r5 = body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
                contact_n_5ms[f] = r5["contact_n_5x4"].max(axis=0)
            downs_per_key, ups_per_key = body.finalize_events()
            thorax_pitch_deg = round(float(body._max_abs_pitch_deg), 4)
            thorax_roll_deg = round(float(body._max_abs_roll_deg), 4)
            dn_rate_hz_5ms = _dn_ema_5ms_from_1ms(dn_1ms)
            contact_force_mode = "mujoco_3d"
        else:
            downs_per_key = res_1d["downs"]
            ups_per_key = res_1d["ups"]
            dn_rate_hz_5ms = _dn_ema_5ms_from_1ms(dn_1ms)
            contact_n_5ms = _surrogate_contact_force_5ms(downs_per_key, ups_per_key, sim_frames)
            contact_force_mode = "1d_vnc_surrogate"

        fly_score = score_osu_4k(chart_eval, downs_per_key, ups_per_key, lead_in_ms=lead_in_ms)
        fly_judgments = compute_detailed_judgment_timeline(
            chart_eval,
            downs_per_key,
            ups_per_key,
            lead_in_ms=lead_in_ms,
            duration_ms=duration_ms,
        )
        telemetry = _downsample_telemetry(dn_rate_hz_5ms, contact_n_5ms, bin_ms=TELEMETRY_BIN_MS)
        telemetry["contact_force_mode"] = contact_force_mode
        telemetry["optic_mode"] = effective_optic_mode
        telemetry["thorax_mode"] = effective_thorax_mode
        if engine == "manc_3d":
            telemetry["thorax_max_abs_pitch_deg"] = thorax_pitch_deg
            telemetry["thorax_max_abs_roll_deg"] = thorax_roll_deg

        # Align Fly key events from internal key index k -> screen lane 0..3
        fly_events_by_lane: list[dict[str, list[int]]] = []
        for lane in range(4):
            k = LANE_TO_KEY[lane]
            fly_events_by_lane.append(
                {
                    "lane": lane,
                    "key": int(k),
                    "downs_ms": [int(x) for x in downs_per_key[k]],
                    "ups_ms": [int(x) for x in ups_per_key[k]],
                }
            )

        notes_payload = [
            {
                "id": idx,
                "lane": int(n.lane),
                "start_ms": round(float(n.start_ms), 2),
                "end_ms": round(float(n.end_ms), 2),
                "hit_ms": round(float(n.start_ms + lead_in_ms), 2),
                "end_hit_ms": round(float(n.end_ms + lead_in_ms), 2),
                "is_ln": bool(n.is_ln),
            }
            for idx, n in enumerate(chart_eval.notes)
        ]

        wav_bytes, audio_source = build_synced_wav_bytes(
            chart_eval,
            duration_ms,
            lead_in_ms=lead_in_ms,
            slug=slug,
            osu_text=osu_text,
            seed=r_seed,
        )

        match_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._matches[match_id] = {
                "chart": chart_eval,
                "lead_in_ms": lead_in_ms,
                "duration_ms": duration_ms,
                "scroll_speed": spd,
                "engine": engine,
                "optic_mode": effective_optic_mode,
                "thorax_mode": effective_thorax_mode,
                "weights_path": _rel_str(w_path),
                "brain_profile": brain_profile,
                "fly_score": fly_score,
                "wav_bytes": wav_bytes,
            }
            while len(self._matches) > MAX_CACHED_MATCHES:
                self._matches.popitem(last=False)

        prep_wall_s = round(time.perf_counter() - t0, 3)
        return {
            "ok": True,
            "match_id": match_id,
            "map_id": map_id,
            "slug": slug,
            "title": chart_eval.title,
            "artist": chart_eval.artist,
            "version": chart_eval.version,
            "stars": stars,
            "bpm": round(float(chart_eval.bpm), 1),
            "od": round(float(chart_eval.overall_difficulty), 1),
            "engine": engine,
            "optic_mode": effective_optic_mode,
            "thorax_mode": effective_thorax_mode,
            "weights_path": _rel_str(w_path),
            "brain_profile": brain_profile,
            "cached_stream": used_cached_stream,
            "audio_source": audio_source,
            "audio_url": f"/api/audio/{match_id}",
            "prep_wall_s": prep_wall_s,
            "lead_in_ms": lead_in_ms,
            "scroll_speed": spd,
            "approach_ms": round(float(approach_ms), 2),
            "duration_ms": int(duration_ms),
            "lane_to_key": list(LANE_TO_KEY),
            "od9_windows": list(OD9_WINDOWS),
            "ln_tail_windows": list(LN_TAIL_WINDOWS),
            "lazer_weights": [float(x) for x in LAZER_WEIGHTS],
            "notes": notes_payload,
            "fly_events_by_lane": fly_events_by_lane,
            "fly_judgments": fly_judgments,
            "fly_score": fly_score,
            "telemetry": telemetry,
        }

    def get_audio_wav(self, match_id: str) -> bytes | None:
        with self._lock:
            m = self._matches.get(match_id)
            return None if m is None else m["wav_bytes"]

    def score_human(
        self,
        *,
        match_id: str,
        events: list[dict[str, Any]] | None = None,
        downs_by_lane: list[list[float]] | None = None,
        ups_by_lane: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            m = self._matches.get(match_id)
        if m is None:
            raise KeyError(f"Match not found or expired: {match_id!r}")

        chart: OsuChart = m["chart"]
        lead_in_ms: int = int(m["lead_in_ms"])
        duration_ms: int = int(m["duration_ms"])
        fly_score: dict[str, Any] = m["fly_score"]

        lane_pairs: list[list[tuple[float, float]]] = [[] for _ in range(4)]
        if events is not None:
            if not isinstance(events, list):
                raise ValueError("events must be a list of objects")
            for ev in events:
                if not isinstance(ev, dict):
                    raise ValueError("Each event must be a JSON object with 'lane' and 'down_ms'")
                if "lane" not in ev or "down_ms" not in ev:
                    raise ValueError("Each event must contain 'lane' and 'down_ms'")
                try:
                    ln = int(ev["lane"])
                    d_ms = float(ev["down_ms"])
                    u_raw = ev.get("up_ms")
                    u_ms = float(u_raw) if u_raw is not None else min(float(duration_ms), d_ms + 40.0)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Malformed event fields: {exc}") from exc
                if not (0 <= ln < 4):
                    raise ValueError(f"Invalid screen lane {ln}; must be 0..3")
                if not (math.isfinite(d_ms) and math.isfinite(u_ms)):
                    raise ValueError("Event timestamps must be finite numbers")
                if u_ms <= d_ms:
                    u_ms = d_ms + 1.0
                lane_pairs[ln].append((d_ms, u_ms))
        elif downs_by_lane is not None:
            if not isinstance(downs_by_lane, list) or len(downs_by_lane) != 4:
                raise ValueError("downs_by_lane must be a list of length 4")
            for ln in range(4):
                ds = downs_by_lane[ln]
                if not isinstance(ds, list):
                    raise ValueError("downs_by_lane entries must be lists")
                us = ups_by_lane[ln] if (isinstance(ups_by_lane, list) and ln < len(ups_by_lane)) else []
                for idx, d_val in enumerate(ds):
                    try:
                        d_ms = float(d_val)
                        u_ms = float(us[idx]) if idx < len(us) else min(float(duration_ms), d_ms + 40.0)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Malformed lane timestamps: {exc}") from exc
                    if not (math.isfinite(d_ms) and math.isfinite(u_ms)):
                        raise ValueError("Event timestamps must be finite numbers")
                    if u_ms <= d_ms:
                        u_ms = d_ms + 1.0
                    lane_pairs[ln].append((d_ms, u_ms))
        else:
            raise ValueError("Must provide either 'events' or 'downs_by_lane'")

        # CRITICAL ALIGNMENT: Map human screen lane 0..3 -> internal key index LANE_TO_KEY[lane]
        human_downs_per_key: list[np.ndarray] = [np.empty(0, dtype=np.float64) for _ in range(4)]
        human_ups_per_key: list[np.ndarray] = [np.empty(0, dtype=np.float64) for _ in range(4)]
        for ln in range(4):
            pairs = sorted(lane_pairs[ln], key=lambda item: item[0])
            k = LANE_TO_KEY[ln]
            if pairs:
                human_downs_per_key[k] = np.asarray([p[0] for p in pairs], dtype=np.float64)
                human_ups_per_key[k] = np.asarray([p[1] for p in pairs], dtype=np.float64)

        human_score = score_osu_4k(
            chart,
            human_downs_per_key,
            human_ups_per_key,
            lead_in_ms=lead_in_ms,
        )
        human_judgments = compute_detailed_judgment_timeline(
            chart,
            human_downs_per_key,
            human_ups_per_key,
            lead_in_ms=lead_in_ms,
            duration_ms=duration_ms,
        )

        h_acc = float(human_score["combined_lazer_acc"])
        f_acc = float(fly_score["combined_lazer_acc"])
        if abs(h_acc - f_acc) < 1e-6:
            winner = "tie"
        elif h_acc > f_acc:
            winner = "human"
        else:
            winner = "fly"

        return {
            "ok": True,
            "match_id": match_id,
            "winner": winner,
            "margin_acc": round(h_acc - f_acc, 6),
            "human_score": human_score,
            "fly_score": fly_score,
            "human_judgments": human_judgments,
        }


# ---------------------------------------------------------------------------
# HTTP Request Handler & Server
# ---------------------------------------------------------------------------

def make_handler_class(backend: MatchBackend) -> type[BaseHTTPRequestHandler]:
    class MatchHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet clean logs unless error
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                if not UI_HTML_PATH.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "UI HTML missing"})
                    return
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", UI_HTML_PATH.read_bytes())
                return

            if path == "/api/catalog":
                try:
                    self._send_json(HTTPStatus.OK, backend.get_catalog())
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
                return

            if path.startswith("/api/audio/"):
                match_id = path[len("/api/audio/") :].strip("/")
                wav_bytes = backend.get_audio_wav(match_id)
                if wav_bytes is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Match audio not found"})
                    return
                self._send_bytes(HTTPStatus.OK, "audio/wav", wav_bytes)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/upload_osu":
                try:
                    osu_text = str(body.get("osu_text", ""))
                    if not osu_text.strip():
                        raise ValueError("osu_text is empty")
                    filename = str(body.get("filename", "custom.osu"))
                    scroll_speed = float(body.get("scroll_speed", 28.0))
                    res = backend.upload_osu(osu_text, filename=filename, scroll_speed=scroll_speed)
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path in ("/api/prepare_match", "/api/match/prepare"):
                try:
                    map_id = str(body.get("map_id", "01_aiae_nm"))
                    scroll_speed = float(body.get("scroll_speed", 28.0))
                    engine = str(body.get("engine", "level5_v2_fast"))
                    weights_path = body.get("weights_path")
                    max_sim_ms = body.get("max_sim_ms")
                    optic_mode = str(body.get("optic_mode", "v7"))
                    thorax_mode = str(body.get("thorax_mode", "tethered"))
                    res = backend.prepare_match(
                        map_id=map_id,
                        scroll_speed=scroll_speed,
                        engine=engine,
                        weights_path=str(weights_path) if weights_path else None,
                        max_sim_ms=int(max_sim_ms) if max_sim_ms is not None else None,
                        optic_mode=optic_mode,
                        thorax_mode=thorax_mode,
                    )
                    self._send_json(HTTPStatus.OK, res)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
                return

            if path == "/api/score_human":
                try:
                    match_id = str(body.get("match_id", ""))
                    if not match_id:
                        raise ValueError("match_id is required")
                    res = backend.score_human(
                        match_id=match_id,
                        events=body.get("events"),
                        downs_by_lane=body.get("downs_by_lane"),
                        ups_by_lane=body.get("ups_by_lane"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint: {path}"})

    return MatchHTTPHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    backend: MatchBackend | None = None,
) -> tuple[ThreadingHTTPServer, MatchBackend]:
    be = backend if backend is not None else MatchBackend()
    server = ThreadingHTTPServer((host, int(port)), make_handler_class(be))
    return server, be


def _run_encode_only(osu_path: Path, scroll_speed: float, cache_dir: Path, tag: str) -> None:
    from .osu_user_pool_trainer import OsuUserPoolEncoder, encode_chart_with_tonic_gpu

    chart = parse_osu_4k(osu_path)
    encoder = OsuUserPoolEncoder()
    encode_chart_with_tonic_gpu(
        chart,
        scroll_speed=float(scroll_speed),
        cache_dir=cache_dir,
        tag=tag,
        encoder=encoder,
    )


def _run_v2_engine_cli(
    engine: str,
    osu_path: Path,
    slug: str,
    scroll_speed: float,
    out_npz: Path,
    *,
    max_sim_ms: int | None = None,
) -> None:
    """Isolated GPU worker executing frozen FlyNet `v2` Level 1 or Level 5 on any 4K `.osu` chart."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run uncached FlyNet v2 models live.")

    for extra_dir in (
        REPO_ROOT / "runs" / "v2-bilateral-option-b",
        REPO_ROOT / "runs" / "final-global-da-alpha-zeta-001",
        REPO_ROOT / "runs" / "osu-dan-maps",
    ):
        if extra_dir.exists() and str(extra_dir) not in sys.path:
            sys.path.insert(0, str(extra_dir))

    chart = parse_osu_4k(osu_path)
    spd = float(scroll_speed)
    enc = _load_cached_stream(chart, slug, spd, verify_sha=False)
    if enc is None:
        enc = _encode_uncached_chart_gpu(chart, slug, spd)

    lead_in_ms = int(enc["lead_in_ms"])
    total_frames = int(enc["frames"]) if int(enc["frames"]) > 0 else len(enc["kc_l"])
    sim_frames = (
        min(total_frames, max(1, int(math.ceil(int(max_sim_ms) / 5.0))))
        if (max_sim_ms is not None and int(max_sim_ms) > 0)
        else total_frames
    )
    duration_ms = sim_frames * 5
    kc_l = np.asarray(enc["kc_l"][:sim_frames], dtype=np.float32)
    kc_r = np.asarray(enc["kc_r"][:sim_frames], dtype=np.float32)
    dn4 = np.asarray(enc["dn4"][:sim_frames], dtype=np.float32)

    # Load or extract Optic v7 4-strip features
    optic_dirs = [_repo_path(OPTIC_V7_DIR)]
    if abs(spd - 28.0) < 1e-6:
        optic_dirs.append(_repo_path(BOSS_OPTIC_V7_S28_DIR))
    elif abs(spd - 34.0) < 1e-6:
        optic_dirs.append(_repo_path(DAN_OPTIC_V7_S34_DIR))
    v7 = None
    for odir in optic_dirs:
        if not odir.exists():
            continue
        try:
            v7 = load_cached_optic_v7_stream(chart, slug, spd, cache_dir=odir, verify_sha=False)
            break
        except (FileNotFoundError, ValueError, OSError, KeyError):
            continue
    if v7 is None:
        eye, _yx, _dev = get_boxeye(device="cuda")
        v7 = extract_multistrip_from_chart(chart, scroll_speed=spd, boxeye=eye)
    s_hit = _align_strip_frames(v7["s_hit"], sim_frames)
    s_pre = _align_strip_frames(v7["s_pre"], sim_frames)
    s_mid = _align_strip_frames(v7["s_mid"], sim_frames)
    s_hi = _align_strip_frames(v7["s_hi"], sim_frames)

    if engine == "v2_level5_pure_bio":
        from phase7a_v2_level5_level4_global_da import (
            V2OptionBLevel5GPU,
            make_v2_option_b_fast_conn,
        )
        from synapses.coba_optic_lobe import COBA_OPTIC_DEFAULT_CFG
        from synapses.level5_pure_bio_v2 import (
            build_pure_bio_cfg,
            load_pure_bio_weights_npz,
        )

        w_state, meta = load_pure_bio_weights_npz(_repo_path(V2_L5_PURE_BIO_NPZ))
        cfg = build_pure_bio_cfg(meta["cfg"])
        cb = compute_coba_optic_streams(dn4, s_hit, s_pre, s_mid, s_hi, COBA_OPTIC_DEFAULT_CFG)
        d4_eff = np.ascontiguousarray(cb["dn4_eff"], dtype=np.float32)
        t4_eff = np.ascontiguousarray(cb["tonic4_signed"], dtype=np.float32)
        aud = synthesize_chart_audio_1ms(chart, duration_ms, lead_in_ms=lead_in_ms, seed=7201).astype(np.float32)

        conns = load_v2_connectomes()
        v2_fc = make_v2_option_b_fast_conn(prepare_fast_connectomes(conns))
        eng = V2OptionBLevel5GPU(1, connectomes=conns, v2_fast_conn=v2_fc)
        ep = {
            "targets_per_key": [np.zeros(0, dtype=np.int64)] * 4,
            "ln_intervals_per_key": [np.zeros((0, 2), dtype=np.int64)] * 4,
            "seed": 7201,
            "rng_seed": 720134,
            "regime": "global_da",
            "training": False,
            "init_state": w_state,
            "cfg": cfg,
            "visual_off": False,
        }
        res = eng.run_shared_batch(
            [ep],
            kc_l=kc_l,
            kc_r=kc_r,
            aud_band=aud,
            dn4_shared=d4_eff,
            tonic4_shared=t4_eff,
        )[0]
        downs = [np.asarray(d, dtype=np.float64) for d in res["downs"]]
        ups = [np.asarray(u, dtype=np.float64) for u in res["ups"]]
    else:
        from v2_option_b_fly import create_v2_option_b_fly
        from synapses.arista_audition import SAMPLE_RATE as ARISTA_SR, transduce_audio_arista
        from synapses.stage3_train import finalize_key_events
        from synapses.wave2_gates import world as build_world_senses
        from synapses.wave2_streams import _prepare_visual, parse_osu_audio_lead_in_ms, probe_audio_start_time_s
        from synapses.wave2_study import load_weight_state
        import imageio_ffmpeg

        is_mb = engine == "v2_level1_mb_necessity"
        vg = (0.336, 0.252, 0.336, 0.252) if is_mb else (0.48, 0.36, 0.48, 0.36)
        w_npz = _repo_path(V2_L1_MB_NEC_NPZ if is_mb else V2_L1_MOTOR_NPZ)
        w_dict = load_weight_state(w_npz)

        cns, w_sh, fly = create_v2_option_b_fly(
            mode="global_da",
            gk=(7.0, 4.5, 7.0, 4.5),
            visual_gain=vg,
            equalize_vnc_right=True,
        )
        strips = {"s_hit": s_hit, "s_pre": s_pre, "s_mid": s_mid, "s_hi": s_hi}
        enc_clip = {
            "kc_l": kc_l,
            "kc_r": kc_r,
            "dn4": dn4,
            "tonic4": np.asarray(enc["tonic4"][:sim_frames], dtype=np.float32),
            "lead_in_ms": lead_in_ms,
        }
        vis = _prepare_visual(
            cns.brain_anatomy, w_sh, fly.brain, slug, chart, enc_clip, strips=strips, scroll_speed=spd
        )
        n_frames_vis = int(vis["n_frames"])
        n_ms_vis = n_frames_vis * 5

        # Real MP3/OGG mechanical arista audio if available, else None
        audio_sp = None
        src_audio = _find_extracted_chart_audio(chart, slug=slug)
        if src_audio is not None:
            try:
                ff = imageio_ffmpeg.get_ffmpeg_exe()
                st = probe_audio_start_time_s(src_audio, ffmpeg_exe=ff)
                lead_extra = parse_osu_audio_lead_in_ms(chart)
                skew = 5
                n_ms_raw = n_ms_vis + skew
                total_samples = int(round((n_ms_raw / 1000.0) * ARISTA_SR))
                proc = subprocess.run(
                    [ff, "-v", "error", "-i", str(src_audio), "-ac", "1", "-ar", str(ARISTA_SR), "-f", "f32le", "pipe:1"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                raw = np.frombuffer(proc.stdout, dtype=np.float32)
                trim = int(round(st * ARISTA_SR))
                if 0 < trim < len(raw):
                    raw = raw[trim:]
                pcm = np.zeros(total_samples, dtype=np.float32)
                off = int(round(((lead_in_ms + int(lead_extra)) / 1000.0) * ARISTA_SR))
                if off < total_samples:
                    avail = min(len(raw), total_samples - off)
                    if avail > 0:
                        pcm[off : off + avail] = raw[:avail]
                jo = transduce_audio_arista(pcm, seed=8100)
                audio_sp = np.asarray(jo["spikes"][skew : skew + n_ms_vis], dtype=bool)
            except Exception:
                audio_sp = None

        sen_cpu = build_world_senses(cns, n_ms_vis, 8100 + 5000)
        fly.reset(rng_seed=8100)
        fly.set_plastic_state(w_dict)
        vis_gpu = vis["vis_gpu"]
        ton_signed = vis["tonic4_signed"]
        aud_chunk = None
        wld_chunk = None
        for f in range(n_frames_vis):
            j = 5 * (f % 2000)
            if j == 0:
                if audio_sp is not None:
                    aud_chunk = torch.from_numpy(audio_sp[5 * f : 5 * (f + 2000)]).cuda()
                wld_chunk = torch.from_numpy(sen_cpu[5 * f : 5 * (f + 2000)]).cuda()
            fly.step_5ms(
                vis_gpu[f],
                optic_tonic4=ton_signed[f],
                audio_5ms=aud_chunk[j : j + 5] if audio_sp is not None else None,
                world_senses_5ms=wld_chunk[j : j + 5],
                reward_us_5ms=None,
                learn=False,
            )
        downs, ups = finalize_key_events(fly, n_frames_vis)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lead_in_ms": np.array(int(lead_in_ms), dtype=np.int64)}
    for k in range(4):
        payload[f"downs_{k}"] = np.asarray(downs[k], dtype=np.float64)
        payload[f"ups_{k}"] = np.asarray(ups[k], dtype=np.float64)
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **payload)
    os.replace(tmp_npz, out_npz)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live Playable Fly-vs-Human 4K osu!mania Match Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    # Internal helper flags for isolated GPU stream encoding & v2 engine sight-reads
    parser.add_argument("--encode-only", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-v2-engine", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--osu-path", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--slug", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-npz", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-sim-ms", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--scroll-speed", type=float, default=28.0, help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tag", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.run_v2_engine:
        if not args.osu_path or not args.out_npz:
            raise ValueError("--run-v2-engine requires --osu-path and --out-npz")
        _run_v2_engine_cli(
            args.run_v2_engine,
            Path(args.osu_path),
            args.slug or Path(args.osu_path).stem,
            args.scroll_speed,
            Path(args.out_npz),
            max_sim_ms=args.max_sim_ms,
        )
        return

    if args.encode_only:
        cdir = Path(args.cache_dir) if args.cache_dir else _repo_path(STREAMS_CUSTOM_DIR)
        _run_encode_only(Path(args.encode_only), args.scroll_speed, cdir, args.tag or "custom")
        return

    # Standalone server defaults to CPU-only so cached matches never claim GPU VRAM
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

    server, _backend = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"Fly-vs-Human 4K osu!mania Arena listening on {url}")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Fly-vs-Human Arena...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
