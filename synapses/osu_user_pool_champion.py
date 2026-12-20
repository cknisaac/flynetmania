"""Champion Level 5 v2 Biological Training & Evaluation on User's 7 Real `.osu` Maps (`osu-user-pool-champion-001`).

Upgrades `osu-user-pool-001` (`24.48% / 10.78%`) strictly using biological Level 5 v2 plasticity
and cached `S = 28.0` `FlyVis + tonic4` photoreceptor streams on CPU (`run_v2_fast_cpu`, `dt_kc = 1.0 ms`):
  1. Applies `CHAMPION_V2_CFG` (`synapses/level5_v2_accuracy_push.py`) + pixels-only sustained
     `L3/Tm9 -> LC10 -> DN` LN hold (`tonic4`) with verified `0`-blank-press gating (`rng_seed=9301`)
     and bounded COBA voltages `[E_K_MV, E_EXC_MV]`.
  2. Compares starting biological brains (`champion_v2_weights.npz`, `multiscale_fly_weights.npz`,
     `user_pool_s28_weights.npz`) on `01_aiae_nm` & `04_cc_omega` sight-reading.
  3. Runs a 4-worker parallel biological training sweep (`max_workers=4`, CPU-only, zero GPU/CUDA)
     across 4 progressive spaced schedules (`6–8` passes Easy -> Hard with `120 s`
     `rest_consolidation_step` between maps and zero peeking at `unseen_human_pick.osu`).
  4. Evaluates the winning Champion Pool brain across all 7 real `.osu` maps (`1.76★` to `6.03★`,
     `14,262` notes), unseen `unseen_human_pick.osu` transfer, `rotated` & `visual_off` controls,
     and `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replays on `01_aiae_nm`, `04_cc_omega`, and
     `05_fd_another`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from behavior.core import UTILITY, WINDOWS
from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_accuracy_push import (
    CHAMPION_V2_CFG,
    WEIGHTS_NPZ as CHAMPION_V2_WEIGHTS_NPZ,
)
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import (
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
)
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes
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
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_user_pool_trainer import (
    MULTISCALE_WEIGHTS_NPZ,
    OUT_DIR as PRIOR_POOL_OUT_DIR,
    POOL_DIR,
    SCROLL_SPEED,
    STREAMS_S28_DIR,
    TONIC_REF,
    UNSEEN_MAP_PATH,
    USER_POOL_CFG,
    USER_POOL_MAPS,
    run_osu_pool_episode,
)


# ---------------------------------------------------------------------------
# Constants, Manifest & 4-Arm Biological Training Schedules
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-user-pool-champion-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "champion_pool_s28_weights.npz"
PRIOR_POOL_WEIGHTS_NPZ = PRIOR_POOL_OUT_DIR / "user_pool_s28_weights.npz"
PRIOR_POOL_SUMMARY_JSON = PRIOR_POOL_OUT_DIR / "summary.json"

MANC_REPLAY_SLUGS: tuple[str, ...] = ("01_aiae_nm", "04_cc_omega", "05_fd_another")
LN_FOCUS_SLUGS: tuple[str, ...] = ("03_aiae_hd", "04_cc_omega", "06_cc_insane", "07_planet_shaper")

STAGE1_W5 = (22.5, 50.5, 88.5, 124.5, 160.5)
STAGE1_U6 = (1.0, 0.95, 0.82, 0.58, 0.38, -1.0)
STAGE2_W5 = (17.5, 42.5, 76.5, 108.5, 136.5)
STAGE2_U6 = (1.0, 0.88, 0.60, 0.28, 0.12, -1.0)
STAGE3_W5 = tuple(float(x) for x in WINDOWS[:5])
STAGE3_U6 = tuple(float(x) for x in UTILITY)

REST_STD = {
    "rest_s": 120.0,
    "dpm_5ht_rest": 0.55,
    "rest_anchor_scale": 0.80,
    "rest_homeo_scale": 1.0,
}


def build_champion_pool_cfg(**overrides) -> dict:
    """Build `CHAMPION_V2_CFG` + biological `tonic4` LN hold parameters."""
    cfg = dict(
        CHAMPION_V2_CFG,
        g_lc10_dn_ns=float(USER_POOL_CFG["g_lc10_dn_ns"]),
        g_lc10_vnc_sustain=float(USER_POOL_CFG["g_lc10_vnc_sustain"]),
        tonic_hold_thresh=float(USER_POOL_CFG["tonic_hold_thresh"]),
        tonic_ref=float(TONIC_REF),
    )
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def _make_pass(
    p_num: int,
    stage: str,
    windows_5: tuple[float, ...],
    utility_6: tuple[float, ...],
    rate: float,
    omission_drive: float,
    miss_drive: float,
    slugs: tuple[str, ...] | None = None,
) -> dict:
    return {
        "pass": p_num,
        "stage": stage,
        "windows_5": windows_5,
        "utility_6": utility_6,
        "rate": float(rate),
        "omission_drive": float(omission_drive),
        "miss_drive": float(miss_drive),
        "slugs": list(slugs) if slugs is not None else None,
        "rest": dict(REST_STD),
    }


ARM_SPECS: list[dict] = [
    {
        "name": "champ_6pass_gentle_ppl1",
        "label": "Champion v2 + Calibrated Tonic4 (6-Pass 3-Stage Gentle PPL1)",
        "cfg_overrides": {
            "g_lc10_dn_ns": 5.5,
            "g_lc10_vnc_sustain": 0.035,
            "tonic_hold_thresh": 0.29,
        },
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.12),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.22, 0.14),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.24, 0.15),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.26, 0.16),
            _make_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.28, 0.16),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.5, 0.28, 0.16),
        ],
    },
    {
        "name": "champ_6pass_hitfirst_high_audio",
        "label": "Champion v2 + High Audio Beat Drive (6-Pass Stage1->Stage2 Gentle PPL1)",
        "cfg_overrides": {
            "aud_syn_scale": 0.28,
            "g_aud_mbon_exc_ns": 0.95,
            "g_aud_mbon_inh_ns": 0.95 * (3.73 / 2.80),
            "g_lc10_dn_ns": 6.5,
            "g_lc10_vnc_sustain": 0.04,
            "tonic_hold_thresh": 0.28,
        },
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.18, 0.12),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.20, 0.14),
            _make_pass(3, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 5.5, 0.22, 0.15),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.24, 0.16),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.5, 0.26, 0.18),
            _make_pass(6, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 1.5, 0.26, 0.18),
        ],
    },
    {
        "name": "champ_7pass_ln_focus_gentle",
        "label": "Champion v2 + High Audio + Tonic4 LN Focus (7-Pass Gentle PPL1)",
        "cfg_overrides": {
            "aud_syn_scale": 0.25,
            "g_aud_mbon_exc_ns": 0.90,
            "g_aud_mbon_inh_ns": 0.90 * (3.73 / 2.80),
            "g_lc10_dn_ns": 8.0,
            "g_lc10_vnc_sustain": 0.04,
            "tonic_hold_thresh": 0.27,
        },
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.12),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.22, 0.14),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.24, 0.15),
            _make_pass(4, "stage2_ln_focus", STAGE2_W5, STAGE2_U6, 4.5, 0.25, 0.16, slugs=LN_FOCUS_SLUGS),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.5, 0.26, 0.16),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.28, 0.18),
            _make_pass(7, "stage3_od9_ln_focus", STAGE3_W5, STAGE3_U6, 1.2, 0.28, 0.18, slugs=LN_FOCUS_SLUGS),
        ],
    },
    {
        "name": "champ_6pass_stdtonic_high_audio",
        "label": "Champion v2 + High Audio + Std Tonic4 (6-Pass 3-Stage Gentle PPL1)",
        "cfg_overrides": {
            "aud_syn_scale": 0.28,
            "g_aud_mbon_exc_ns": 0.95,
            "g_aud_mbon_inh_ns": 0.95 * (3.73 / 2.80),
        },
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.14),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.22, 0.16),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.24, 0.18),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.26, 0.18),
            _make_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.28, 0.20),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.5, 0.28, 0.20),
        ],
    },
]


# ---------------------------------------------------------------------------
# 1. Cached S=28 Stream Loader (Zero GPU Re-Encoding)
# ---------------------------------------------------------------------------

def load_cached_s28_stream(
    chart: OsuChart,
    tag: str,
    *,
    streams_dir: Path = STREAMS_S28_DIR,
    verify_sha: bool = True,
) -> dict:
    """Load pre-encoded `S=28` `(kc_l, kc_r, dn4, tonic4)` from `streams_dir` without touching GPU."""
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
        raise ValueError(f"Digest mismatch for {tag}: {meta.get('chart_digest')} != {chart.digest()}")
    if abs(float(meta.get("scroll_speed", -1.0)) - SCROLL_SPEED) > 1e-6:
        raise ValueError(f"Scroll speed mismatch for {tag}: {meta.get('scroll_speed')}")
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


def load_user_pool_cached(
    *,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    verify_sha: bool = True,
) -> list[tuple[str, float, OsuChart, dict]]:
    """Load all 7 real user `.osu` charts and their cached `S=28` streams."""
    items: list[tuple[str, float, OsuChart, dict]] = []
    for slug, fname, star in USER_POOL_MAPS:
        ch = parse_osu_4k(pool_dir / fname)
        enc = load_cached_s28_stream(ch, f"{slug}_s28", streams_dir=streams_dir, verify_sha=verify_sha)
        items.append((slug, star, ch, enc))
    return items


# ---------------------------------------------------------------------------
# 2. Fast CPU Evaluation, Gate Verification & MANC 3D Replay Helpers
# ---------------------------------------------------------------------------

def run_fast_cpu_chart(
    encoded: dict,
    chart: OsuChart,
    *,
    rng_seed: int,
    audio_seed: int,
    training: bool,
    init_state=None,
    cfg: dict,
    connectomes,
    fast_conn: dict,
    aud_band: np.ndarray | None = None,
    visual_off: bool = False,
    audio_off: bool = False,
    shaping_windows_5=OD9_WINDOWS_5,
    shaping_utility_6=OD9_UTILITY_6,
    kc_substeps_per_ms: int = 1,
    record_dn: bool = False,
) -> dict:
    """Run one `.osu` episode on `run_v2_fast_cpu` with cached `tonic4` + synthesized chart audio."""
    n = int(encoded["frames"])
    dur_ms = n * 5
    if aud_band is None and not visual_off and not audio_off and float(cfg["audio_scale"]) > 0.0:
        aud_band = synthesize_chart_audio_1ms(
            chart, dur_ms, lead_in_ms=int(encoded.get("lead_in_ms", 0)), seed=audio_seed
        ).astype(np.float32)

    return run_v2_fast_cpu(
        encoded["kc_l"],
        encoded["kc_r"],
        encoded["dn4"],
        encoded["targets_per_key"],
        seed=audio_seed,
        rng_seed=rng_seed,
        regime="compartment_da",
        training=training,
        init_state=init_state,
        cfg=cfg,
        connectomes=connectomes,
        fast_conn=fast_conn,
        visual_off=visual_off,
        audio_off=audio_off,
        aud_band=aud_band,
        shaping_windows_5=shaping_windows_5,
        shaping_utility_6=shaping_utility_6,
        tonic4=encoded.get("tonic4"),
        ln_intervals_per_key=encoded.get("ln_intervals_per_key"),
        kc_substeps_per_ms=kc_substeps_per_ms,
        record_dn=record_dn,
    )


def evaluate_fast_cpu_chart(
    encoded: dict,
    chart: OsuChart,
    state,
    *,
    connectomes,
    fast_conn: dict,
    cfg: dict,
    rng_seed: int,
    audio_seed: int,
    aud_band: np.ndarray | None = None,
    include_rotated: bool = True,
    include_visual_off: bool = False,
    kc_substeps_per_ms: int = 1,
) -> dict:
    """Blindly evaluate a brain state on 1D COBA via `run_v2_fast_cpu`."""
    res_1d = run_fast_cpu_chart(
        encoded,
        chart,
        rng_seed=rng_seed,
        audio_seed=audio_seed,
        training=False,
        init_state=state,
        cfg=cfg,
        connectomes=connectomes,
        fast_conn=fast_conn,
        aud_band=aud_band,
        kc_substeps_per_ms=kc_substeps_per_ms,
    )
    lead = int(encoded.get("lead_in_ms", 0))
    meta = dict(
        brain_wall_s=res_1d["wall_s"],
        kcgd_hz=round(res_1d["kcgd_hz"], 3),
        kcabp_hz=round(res_1d["kcabp_hz"], 3),
        aud_hz=round(res_1d["aud_hz"], 3),
        dn_hz=[round(float(x), 3) for x in res_1d["dn_hz"]],
        v_min_mv=round(res_1d["v_min_mv"], 3),
        v_max_mv=round(res_1d["v_max_mv"], 3),
    )
    out = dict(
        trained=score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta)
    )
    if include_rotated:
        out["rotated"] = score_osu_4k(
            chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta
        )
    if include_visual_off:
        res_vo = run_fast_cpu_chart(
            encoded,
            chart,
            rng_seed=rng_seed,
            audio_seed=audio_seed,
            training=False,
            init_state=state,
            cfg=cfg,
            connectomes=connectomes,
            fast_conn=fast_conn,
            visual_off=True,
            kc_substeps_per_ms=kc_substeps_per_ms,
        )
        out["visual_off"] = score_osu_4k(chart, res_vo["downs"], res_vo["ups"], lead_in_ms=lead)
    return out


def verify_champion_tonic_gates(
    *,
    connectomes,
    fast_conn: dict,
    init_state,
    cfg: dict,
    omega_chart: OsuChart,
    omega_enc: dict,
) -> dict:
    """Verify `CHAMPION_V2_CFG + tonic4` zero-spontaneous gate, bounded V, LN jump & fast CPU parity."""
    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    t4_b = np.zeros((n5, 4), dtype=np.float32)

    r_blank = run_v2_fast_cpu(
        kl_b, kr_b, d4_b, t_empty,
        seed=9301, rng_seed=9301, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=True, audio_off=True, tonic4=t4_b, kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    r_stripe = run_v2_fast_cpu(
        kl_s, kr_s, d4_s, t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        audio_off=True, tonic4=t4_b, kc_substeps_per_ms=1,
    )
    stripe_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_stripe["downs"]))

    # LN hold coverage on real 04_cc_omega.osu: tonic4 OFF vs tonic4 ON
    cfg_no_tonic = dict(cfg, g_lc10_dn_ns=0.0, g_lc10_vnc_sustain=0.0)
    aud_om = synthesize_chart_audio_1ms(
        omega_chart, int(omega_enc["frames"]) * 5, lead_in_ms=omega_enc["lead_in_ms"], seed=8104
    ).astype(np.float32)
    r_no_ton = run_fast_cpu_chart(
        omega_enc, omega_chart, rng_seed=8104, audio_seed=8104, training=False,
        init_state=init_state, cfg=cfg_no_tonic, connectomes=connectomes, fast_conn=fast_conn,
        aud_band=aud_om, kc_substeps_per_ms=1,
    )
    sc_no_ton = score_osu_4k(omega_chart, r_no_ton["downs"], r_no_ton["ups"], lead_in_ms=omega_enc["lead_in_ms"])

    r_ton = run_fast_cpu_chart(
        omega_enc, omega_chart, rng_seed=8104, audio_seed=8104, training=False,
        init_state=init_state, cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        aud_band=aud_om, kc_substeps_per_ms=1,
    )
    sc_ton = score_osu_4k(omega_chart, r_ton["downs"], r_ton["ups"], lead_in_ms=omega_enc["lead_in_ms"])

    # Fast CPU (dt_kc=1.0) vs reference osu_user_pool_trainer episode parity
    r_ref = run_osu_pool_episode(
        omega_enc, omega_chart, rng_seed=8104, audio_seed=8104, training=False,
        init_state=init_state, cfg=cfg, connectomes=connectomes,
    )
    sc_ref = score_osu_4k(omega_chart, r_ref["downs"], r_ref["ups"], lead_in_ms=omega_enc["lead_in_ms"])

    vmin = min(r_blank["v_min_mv"], r_stripe["v_min_mv"], r_ton["v_min_mv"])
    vmax = max(r_blank["v_max_mv"], r_stripe["v_max_mv"], r_ton["v_max_mv"])
    parity_diff = abs(float(sc_ton["combined_lazer_acc"]) - float(sc_ref["combined_lazer_acc"]))

    passed = bool(
        blank_presses == 0
        and stripe_ge05s_presses == 0
        and r_blank["kcgd_hz"] == 0.0
        and r_blank["kcabp_hz"] == 0.0
        and (1.0 <= float(np.mean(r_blank["dan_pam_hz"])) <= 3.0)
        and (1.0 <= float(np.mean(r_blank["dan_ppl1_hz"])) <= 3.0)
        and (8.0 <= r_blank["pfl3_lr_hz"][0] <= 24.0)
        and (8.0 <= r_blank["pfl3_lr_hz"][1] <= 24.0)
        and (E_K_MV <= vmin <= vmax <= E_EXC_MV)
        and float(sc_ton["ln_hold_coverage"] or 0.0) > float(sc_no_ton["ln_hold_coverage"] or 0.0) + 0.05
        and parity_diff < 0.03
    )

    return dict(
        passed=passed,
        blank_presses=blank_presses,
        stripe_ge05s_presses=stripe_ge05s_presses,
        v_min_mv=round(vmin, 3),
        v_max_mv=round(vmax, 3),
        blank_dan_pam_hz=[round(float(x), 3) for x in r_blank["dan_pam_hz"]],
        blank_dan_ppl1_hz=[round(float(x), 3) for x in r_blank["dan_ppl1_hz"]],
        blank_pfl3_lr_hz=[round(float(x), 3) for x in r_blank["pfl3_lr_hz"]],
        omega_no_tonic=dict(
            combined_lazer_acc=sc_no_ton["combined_lazer_acc"],
            ln_head_acc=sc_no_ton["ln_head_acc"],
            ln_tail_acc=sc_no_ton["ln_tail_acc"],
            ln_hold_coverage=sc_no_ton["ln_hold_coverage"],
            mean_hold_ms=sc_no_ton["mean_hold_ms"],
        ),
        omega_with_tonic=dict(
            combined_lazer_acc=sc_ton["combined_lazer_acc"],
            ln_head_acc=sc_ton["ln_head_acc"],
            ln_tail_acc=sc_ton["ln_tail_acc"],
            ln_hold_coverage=sc_ton["ln_hold_coverage"],
            mean_hold_ms=sc_ton["mean_hold_ms"],
        ),
        omega_ref_acc=sc_ref["combined_lazer_acc"],
        fast_vs_ref_acc_diff=round(parity_diff, 5),
    )


def _mean_metric(rows: list[dict], arm: str, key: str) -> float | None:
    vals = [r[arm][key] for r in rows if r[arm].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _summarize_pool_evals(evals: list[dict]) -> dict:
    return dict(
        combined_lazer_acc=_mean_metric(evals, "trained", "combined_lazer_acc"),
        exact_keys=_mean_metric(evals, "trained", "exact_keys"),
        tap_lazer_acc=_mean_metric(evals, "trained", "tap_lazer_acc"),
        ln_head_acc=_mean_metric(evals, "trained", "ln_head_acc"),
        ln_tail_acc=_mean_metric(evals, "trained", "ln_tail_acc"),
        ln_hold_coverage=_mean_metric(evals, "trained", "ln_hold_coverage"),
        total_misses=int(sum(r["trained"]["misses"] for r in evals)),
        rotated_lazer_acc=_mean_metric(evals, "rotated", "combined_lazer_acc"),
        rotated_exact_keys=_mean_metric(evals, "rotated", "exact_keys"),
    )


# ---------------------------------------------------------------------------
# 3. Parallel 4-Worker Biological Training Sweep & MANC 3D Replay Workers
# ---------------------------------------------------------------------------

def _worker_run_arm(task: tuple[dict, tuple[np.ndarray, ...], int, str, str]) -> dict:
    """Run one progressive spaced biological training arm + 7-map pool eval on 1 CPU core."""
    arm_spec, init_state, seed, pool_dir_s, streams_dir_s = task
    t0 = time.perf_counter()
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    pool_items = load_user_pool_cached(
        pool_dir=Path(pool_dir_s), streams_dir=Path(streams_dir_s), verify_sha=False
    )

    cfg = build_champion_pool_cfg(**arm_spec["cfg_overrides"])

    # Pre-synthesize per-map audio once per worker (deterministic per map index)
    train_aud = {}
    eval_aud = {}
    for mi, (slug, _star, chart, enc) in enumerate(pool_items):
        dur_ms = int(enc["frames"]) * 5
        lead = int(enc["lead_in_ms"])
        train_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed + mi).astype(np.float32)
        eval_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=8200 + mi).astype(np.float32)

    st = init_state
    logs: list[dict] = []
    step = 0
    for p_cfg in arm_spec["schedule"]:
        p_num = int(p_cfg["pass"])
        win_5 = tuple(float(x) for x in p_cfg["windows_5"])
        util_6 = tuple(float(x) for x in p_cfg["utility_6"])
        rest_kw = dict(p_cfg["rest"])
        slug_filter = set(p_cfg["slugs"]) if p_cfg.get("slugs") else None
        cfg_p = dict(
            cfg,
            rate=float(p_cfg["rate"]),
            omission_drive=float(p_cfg["omission_drive"]),
            miss_drive=float(p_cfg["miss_drive"]),
        )
        for mi, (slug, star, chart, enc) in enumerate(pool_items):
            if slug_filter is not None and slug not in slug_filter:
                continue
            step += 1
            tr = run_fast_cpu_chart(
                enc,
                chart,
                rng_seed=int(seed) * 1000 + step * 17,
                audio_seed=int(seed) + mi,
                training=True,
                init_state=st,
                cfg=cfg_p,
                connectomes=conns,
                fast_conn=fconn,
                aud_band=train_aud[slug],
                shaping_windows_5=win_5,
                shaping_utility_6=util_6,
                kc_substeps_per_ms=1,
            )
            st = rest_consolidation_step(tr["state"], bconn, uconn, cfg_p, is_global=False, **rest_kw)
            sc = score_osu_4k(chart, tr["downs"], tr["ups"], lead_in_ms=int(enc["lead_in_ms"]))
            logs.append(
                dict(
                    pass_num=p_num,
                    stage=p_cfg["stage"],
                    slug=slug,
                    stars=star,
                    lazer_acc=round(sc["combined_lazer_acc"], 5),
                    exact_keys=round(sc["exact_keys"], 5),
                    tap_acc=round(sc["tap_lazer_acc"], 5) if sc["tap_lazer_acc"] is not None else None,
                    ln_head_acc=round(sc["ln_head_acc"], 5) if sc["ln_head_acc"] is not None else None,
                    ln_tail_acc=round(sc["ln_tail_acc"], 5) if sc["ln_tail_acc"] is not None else None,
                    ln_hold_coverage=round(sc["ln_hold_coverage"], 5) if sc["ln_hold_coverage"] is not None else None,
                    misses=int(sc["misses"]),
                    wall_s=float(tr["wall_s"]),
                )
            )
            print(
                f"  [{arm_spec['name']} | P{p_num} {slug:16s}] "
                f"acc={sc['combined_lazer_acc']*100:.2f}% ex={sc['exact_keys']*100:.2f}% "
                f"cov={(sc['ln_hold_coverage'] or 0)*100:.1f}% ({tr['wall_s']:.1f}s)",
                flush=True,
            )

    train_wall_s = round(time.perf_counter() - t0, 2)

    # Evaluate across all 7 pool maps (trained + rotated, strictly blind to unseen)
    post_evals: list[dict] = []
    for mi, (slug, _star, chart, enc) in enumerate(pool_items):
        ev = evaluate_fast_cpu_chart(
            enc,
            chart,
            st,
            connectomes=conns,
            fast_conn=fconn,
            cfg=cfg,
            rng_seed=8200 + mi,
            audio_seed=8200 + mi,
            aud_band=eval_aud[slug],
            include_rotated=True,
            include_visual_off=False,
            kc_substeps_per_ms=1,
        )
        post_evals.append(ev)

    pool_mean = _summarize_pool_evals(post_evals)
    return dict(
        name=arm_spec["name"],
        label=arm_spec["label"],
        cfg_overrides=arm_spec["cfg_overrides"],
        n_passes=len(arm_spec["schedule"]),
        n_episodes=len(logs),
        train_wall_s=train_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        pool_post_mean=pool_mean,
        post_evals=post_evals,
        practice_logs=logs,
        state=st,
    )


def _worker_visual_off_map(task: tuple[int, str, tuple[np.ndarray, ...], dict, str, str]) -> tuple[int, dict]:
    """Evaluate `visual_off` on one pool map in a CPU worker."""
    mi, slug, state, cfg, pool_dir_s, streams_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_s28_stream(chart, f"{slug}_s28", streams_dir=Path(streams_dir_s), verify_sha=False)
    res_vo = run_fast_cpu_chart(
        enc, chart, rng_seed=8200 + mi, audio_seed=8200 + mi,
        training=False, init_state=state, cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=True, kc_substeps_per_ms=1,
    )
    return mi, score_osu_4k(chart, res_vo["downs"], res_vo["ups"], lead_in_ms=int(enc["lead_in_ms"]))


def _worker_manc_3d_replay(task: tuple[str, tuple[np.ndarray, ...], dict, str, str]) -> tuple[str, dict]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay on one map on CPU."""
    slug, state, cfg, pool_dir_s, streams_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_s28_stream(chart, f"{slug}_s28", streams_dir=Path(streams_dir_s), verify_sha=False)
    r_seed = 8500 + sum(ord(c) for c in slug) % 100

    res_1d = run_fast_cpu_chart(
        enc, chart, rng_seed=r_seed, audio_seed=r_seed, training=False,
        init_state=state, cfg=cfg, connectomes=conns, fast_conn=fconn,
        kc_substeps_per_ms=1, record_dn=True,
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
        brain_wall_s=res_1d["wall_s"],
        manc_wall_s=m_wall,
        ms_per_sim_s=round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        peak_contact_n=round(float(np.max(m_res["peak_contact_n"])), 3),
        peak_contact_n_per_leg=[round(float(x), 3) for x in m_res["peak_contact_n"]],
        max_abs_pitch_deg=float(m_res["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(m_res["max_abs_roll_deg"]),
    )
    return slug, dict(
        trained=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta),
        ref_1d=score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta),
        rotated=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta),
    )


# ---------------------------------------------------------------------------
# 4. Reporting & Full Study Runner
# ---------------------------------------------------------------------------

def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "—"


def render_readme(summary: dict) -> str:
    gate = summary["champion_tonic_gate"]
    pre_mean = summary["pool_pre_mean"]
    prior_mean = summary["prior_pool_post_mean"]
    post_mean = summary["pool_post_mean"]
    unseen = summary["unseen_control"]
    manc = summary["manc_3d_replays"]

    lines = [
        "# Champion Level 5 v2 7-Map Real `.osu` Pool Trainer at `S = 28` (`osu-user-pool-champion-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Champion Weights](champion_pool_s28_weights.npz) · [Implementation](../../synapses/osu_user_pool_champion.py) · [Tests](../../tests/test_osu_user_pool_champion.py)",
        "",
        f"Strictly biological Level 5 v2 `CHAMPION_V2_CFG` + pixels-only sustained tonic `L3/Tm9 -> LC10 -> DN` LN hold (`tonic4`) trained with `run_v2_fast_cpu` (`dt_kc = 1.0 ms`, `4`-worker CPU sweep, zero GPU/CUDA, zero backprop, zero lookahead) on cached `S = {summary['scroll_speed']:.0f}` (`approach_ms = {summary['approach_ms']:.2f} ms`) streams across all 7 real user `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes']:,}` notes: `{summary['total_taps']:,}` taps / `{summary['total_lns']:,}` LNs).",
        "",
        "## 1. Biophysical Gates & Fast CPU Parity (`CHAMPION_V2_CFG + tonic4`)",
        "",
        f"- **Zero Spontaneous & Bounded Voltage (`9301` / `9302`)**: `blank_presses = {gate['blank_presses']}`, `stripe_ge05s_presses = {gate['stripe_ge05s_presses']}`, `V in [{gate['v_min_mv']:.2f}, {gate['v_max_mv']:.2f}] mV`, `DAN PAM = {gate['blank_dan_pam_hz']}`, `PPL1 = {gate['blank_dan_ppl1_hz']}`, `PFL3 L/R = {gate['blank_pfl3_lr_hz']}` Hz.",
        f"- **Real-Map `04_cc_omega` LN Hold Gate**: Hold coverage jumped from `{gate['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` (`mean_hold = {gate['omega_no_tonic']['mean_hold_ms']:.1f} ms`) to **`{gate['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`** (`mean_hold = {gate['omega_with_tonic']['mean_hold_ms']:.1f} ms`), LN Tail Acc `{gate['omega_no_tonic']['ln_tail_acc']*100:.1f}%` -> **`{gate['omega_with_tonic']['ln_tail_acc']*100:.1f}%`**.",
        f"- **Fast CPU (`dt_kc=1.0 ms`) Parity**: `fast_cpu` vs reference `run_osu_pool_episode` on `04_cc_omega`: `{gate['omega_with_tonic']['combined_lazer_acc']*100:.2f}%` vs `{gate['omega_ref_acc']*100:.2f}%` (`|diff| = {gate['fast_vs_ref_acc_diff']*100:.3f}%`).",
        f"- **Starting Biological Brain Selection**: `{summary['candidate_comparison']['selected']}` (`{summary['init_weights']}`).",
        "",
        "## 2. 4-Worker Parallel Biological Training Sweep (CPU-Only)",
        "",
        "| Arm | Passes (Episodes) | Train Wall (`s`) | **7-Map Mean Acc / Exact** | Tap Acc | LN Head / Tail / Cov | Misses | Rotated Acc / Exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in summary["arm_sweep"]:
        pm = arm["pool_post_mean"]
        star_tag = " **[WINNER]**" if arm["name"] == summary["winning_arm"] else ""
        lines.append(
            f"| `{arm['name']}`{star_tag} | {arm['n_passes']} ({arm['n_episodes']}) | {arm['train_wall_s']:.1f}s | "
            f"**{pm['combined_lazer_acc']*100:.2f}% / {pm['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(pm['tap_lazer_acc'])} | "
            f"{_fmt_pct(pm['ln_head_acc'])} / {_fmt_pct(pm['ln_tail_acc'])} / {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['total_misses']:,} | "
            f"{pm['rotated_lazer_acc']*100:.2f}% / {pm['rotated_exact_keys']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. 7-Map Real `.osu` Pool Scoreboard: Pre vs. Prior (`osu-user-pool-001`) vs. Champion Pool (`S = 28`)",
        "",
        "| Map (`Stars`) | Notes (`Taps / LNs`) | Pre Acc / Exact | Prior `pool-001` Acc / Exact | **Champion Acc / Exact** | Champ Tap Acc | Champ LN Head / Tail / Cov | Champ Misses | Rotated Acc / Exact | `visual_off` Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        pre = row["pre"]["trained"]
        prior = row["prior_pool"]["trained"]
        post = row["post"]["trained"]
        rot = row["post"]["rotated"]
        voff = row["post"]["visual_off"]
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | {row['notes']:,} (`{row['taps']:,}` / `{row['lns']:,}`) | "
            f"{pre['combined_lazer_acc']*100:.2f}% / {pre['exact_keys']*100:.2f}% | "
            f"{prior['combined_lazer_acc']*100:.2f}% / {prior['exact_keys']*100:.2f}% | "
            f"**{post['combined_lazer_acc']*100:.2f}% / {post['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(post['tap_lazer_acc'])} | "
            f"{_fmt_pct(post['ln_head_acc'])} / {_fmt_pct(post['ln_tail_acc'])} / {_fmt_pct(post['ln_hold_coverage'])} | "
            f"{post['misses']:,} | "
            f"{rot['combined_lazer_acc']*100:.2f}% / {rot['exact_keys']*100:.2f}% | "
            f"{voff['combined_lazer_acc']*100:.2f}% |"
        )

    voff_mean = float(np.mean([r["post"]["visual_off"]["combined_lazer_acc"] for r in summary["maps"]]))
    lines.append(
        f"| **7-Map Pool Mean** | **{summary['total_notes']:,}** (`{summary['total_taps']:,}` / `{summary['total_lns']:,}`) | "
        f"{pre_mean['combined_lazer_acc']*100:.2f}% / {pre_mean['exact_keys']*100:.2f}% | "
        f"{prior_mean['combined_lazer_acc']*100:.2f}% / {prior_mean['exact_keys']*100:.2f}% | "
        f"**{post_mean['combined_lazer_acc']*100:.2f}% / {post_mean['exact_keys']*100:.2f}%** | "
        f"{_fmt_pct(post_mean['tap_lazer_acc'])} | "
        f"{_fmt_pct(post_mean['ln_head_acc'])} / {_fmt_pct(post_mean['ln_tail_acc'])} / {_fmt_pct(post_mean['ln_hold_coverage'])} | "
        f"{post_mean['total_misses']:,} | "
        f"{post_mean['rotated_lazer_acc']*100:.2f}% / {post_mean['rotated_exact_keys']*100:.2f}% | "
        f"{voff_mean*100:.2f}% |"
    )

    u_pre = unseen["pre"]["trained"]
    u_post = unseen["post"]["trained"]
    u_rot = unseen["post"]["rotated"]
    u_vo = unseen["post"]["visual_off"]
    lines.extend([
        "",
        "## 4. Held-Out Unseen Transfer (`unseen_human_pick.osu` at `S = 28`)",
        "",
        f"- **Pre-Practice Sight-Read**: Acc `{u_pre['combined_lazer_acc']*100:.2f}%`, Exact `{u_pre['exact_keys']*100:.2f}%`, LN Cov `{_fmt_pct(u_pre['ln_hold_coverage'])}`.",
        f"- **Champion Post-Practice Unseen Transfer**: Acc **`{u_post['combined_lazer_acc']*100:.2f}%`**, Exact **`{u_post['exact_keys']*100:.2f}%`**, LN Cov **`{_fmt_pct(u_post['ln_hold_coverage'])}`** (Rotated `{u_rot['combined_lazer_acc']*100:.2f}% / {u_rot['exact_keys']*100:.2f}%`, `visual_off` `{u_vo['combined_lazer_acc']*100:.2f}%`).",
        "",
        "## 5. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay",
        "",
        "| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for slug in MANC_REPLAY_SLUGS:
        ev = manc[slug]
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
        "## 6. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_user_pool_champion --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_champion.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_champion_user_pool_study(
    *,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    out_dir: Path = OUT_DIR,
    max_workers: int = 4,
    seed: int = 7201,
) -> dict:
    """Run full CPU-only Champion Level 5 v2 7-map study and archive `results/osu-user-pool-champion-001/`."""
    t0 = time.perf_counter()
    if max_workers < 1 or max_workers > 4:
        raise ValueError(f"max_workers must be in 1..4 for CPU-only execution, got {max_workers}")
    out_dir.mkdir(parents=True, exist_ok=True)

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    print("[1/6] Loading cached S=28.0 FlyVis + tonic4 streams (zero GPU re-encode)...", flush=True)
    pool_items = load_user_pool_cached(pool_dir=pool_dir, streams_dir=streams_dir, verify_sha=True)
    unseen_chart = parse_osu_4k(UNSEEN_MAP_PATH)
    unseen_enc = load_cached_s28_stream(unseen_chart, "unseen_human_pick_s28", streams_dir=streams_dir, verify_sha=True)
    idx_lookup = {it[0]: it for it in pool_items}

    # 2. Pick strongest starting brain on 01_aiae_nm & 04_cc_omega under CHAMPION_V2_CFG + tonic4
    print("[2/6] Comparing starting biological brains on 01_aiae_nm & 04_cc_omega...", flush=True)
    base_cfg = build_champion_pool_cfg()
    candidates = [
        ("champion_v2_7201", CHAMPION_V2_WEIGHTS_NPZ),
        ("multiscale_7201", MULTISCALE_WEIGHTS_NPZ),
        ("user_pool_s28_7201", PRIOR_POOL_WEIGHTS_NPZ),
    ]
    cand_rows = []
    for cname, cpath in candidates:
        cst = load_trained_weights_npz(cpath, seed=seed)
        ev1 = evaluate_fast_cpu_chart(
            idx_lookup["01_aiae_nm"][3], idx_lookup["01_aiae_nm"][2], cst,
            connectomes=conns, fast_conn=fconn, cfg=base_cfg, rng_seed=8101, audio_seed=8101, include_rotated=False,
        )
        ev4 = evaluate_fast_cpu_chart(
            idx_lookup["04_cc_omega"][3], idx_lookup["04_cc_omega"][2], cst,
            connectomes=conns, fast_conn=fconn, cfg=base_cfg, rng_seed=8104, audio_seed=8104, include_rotated=False,
        )
        mean_acc = 0.5 * (ev1["trained"]["combined_lazer_acc"] + ev4["trained"]["combined_lazer_acc"])
        cand_rows.append((mean_acc, cname, str(cpath), cst, ev1["trained"], ev4["trained"]))
        print(
            f"  Candidate {cname:20s}: 01_aiae_nm={ev1['trained']['combined_lazer_acc']*100:.2f}%, "
            f"04_cc_omega={ev4['trained']['combined_lazer_acc']*100:.2f}% (mean={mean_acc*100:.2f}%)",
            flush=True,
        )
    cand_rows.sort(key=lambda x: x[0], reverse=True)
    init_name = cand_rows[0][2]
    init_state = cand_rows[0][3]
    cand_compare = {
        c[1]: {
            "mean_2map_acc": round(c[0], 5),
            "01_aiae_nm": round(c[4]["combined_lazer_acc"], 5),
            "04_cc_omega": round(c[5]["combined_lazer_acc"], 5),
        }
        for c in cand_rows
    }
    cand_compare["selected"] = cand_rows[0][1]

    # 3. Verify CHAMPION_V2_CFG + tonic4 gates & fast CPU parity
    print("[3/6] Verifying CHAMPION_V2_CFG + tonic4 gates & fast CPU parity...", flush=True)
    gate_report = verify_champion_tonic_gates(
        connectomes=conns,
        fast_conn=fconn,
        init_state=init_state,
        cfg=base_cfg,
        omega_chart=idx_lookup["04_cc_omega"][2],
        omega_enc=idx_lookup["04_cc_omega"][3],
    )
    print(
        f"  Gate passed={gate_report['passed']}: blank_presses={gate_report['blank_presses']}, "
        f"stripe={gate_report['stripe_ge05s_presses']}, V=[{gate_report['v_min_mv']}, {gate_report['v_max_mv']}] mV, "
        f"omega_cov {gate_report['omega_no_tonic']['ln_hold_coverage']*100:.1f}% -> "
        f"{gate_report['omega_with_tonic']['ln_hold_coverage']*100:.1f}%, "
        f"parity_diff={gate_report['fast_vs_ref_acc_diff']*100:.3f}%",
        flush=True,
    )
    if not gate_report["passed"]:
        raise RuntimeError(f"Champion tonic4 gate verification failed: {gate_report}")

    # 4. Pre-practice 7-map + unseen sight-read baseline under CHAMPION_V2_CFG + tonic4
    print("[4/6] Evaluating Pre-Practice 7-map Sight-Read + Unseen baseline...", flush=True)
    pre_evals: list[dict] = []
    for mi, (slug, _star, chart, enc) in enumerate(pool_items):
        ev = evaluate_fast_cpu_chart(
            enc, chart, init_state, connectomes=conns, fast_conn=fconn,
            cfg=base_cfg, rng_seed=8200 + mi, audio_seed=8200 + mi,
            include_rotated=True, include_visual_off=False, kc_substeps_per_ms=1,
        )
        pre_evals.append(ev)
        print(
            f"  Pre {slug:16s}: acc={ev['trained']['combined_lazer_acc']*100:.2f}% "
            f"ex={ev['trained']['exact_keys']*100:.2f}% cov={_fmt_pct(ev['trained']['ln_hold_coverage'])}",
            flush=True,
        )
    pre_mean = _summarize_pool_evals(pre_evals)
    unseen_pre = evaluate_fast_cpu_chart(
        unseen_enc, unseen_chart, init_state, connectomes=conns, fast_conn=fconn,
        cfg=base_cfg, rng_seed=9601, audio_seed=9601,
        include_rotated=True, include_visual_off=False, kc_substeps_per_ms=1,
    )

    # 5. Parallel 4-worker biological training sweep across 4 distinct schedules
    print(f"[5/6] Running 4-worker parallel biological training sweep (max_workers={max_workers})...", flush=True)
    t_sweep0 = time.perf_counter()
    tasks = [(arm, init_state, seed, str(pool_dir), str(streams_dir)) for arm in ARM_SPECS]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        arm_results = list(pool.map(_worker_run_arm, tasks))
    sweep_wall_s = round(time.perf_counter() - t_sweep0, 2)

    # Select winning arm strictly on 7-map pool post-practice combined_lazer_acc
    arm_results_sorted = sorted(
        arm_results, key=lambda r: float(r["pool_post_mean"]["combined_lazer_acc"]), reverse=True
    )
    winner = arm_results_sorted[0]
    win_cfg = build_champion_pool_cfg(**winner["cfg_overrides"])
    win_state = winner["state"]
    weights_path = save_trained_weights_npz(out_dir / "champion_pool_s28_weights.npz", {seed: win_state})
    print(
        f"  Sweep complete in {sweep_wall_s:.1f}s -> WINNER: {winner['name']} "
        f"(7-map mean acc={winner['pool_post_mean']['combined_lazer_acc']*100:.2f}%, "
        f"ex={winner['pool_post_mean']['exact_keys']*100:.2f}%, "
        f"ln_cov={(winner['pool_post_mean']['ln_hold_coverage'] or 0)*100:.2f}%)",
        flush=True,
    )

    # 6. Full evaluation: visual_off on all 7 maps, unseen sight-read, MANC v1.2.3 3D MuJoCo
    print("[6/6] Running visual_off controls, unseen transfer & MANC v1.2.3 3D replays...", flush=True)
    vo_tasks = [
        (mi, slug, win_state, win_cfg, str(pool_dir), str(streams_dir))
        for mi, (slug, _star, _ch, _enc) in enumerate(pool_items)
    ]
    manc_tasks = [
        (slug, win_state, win_cfg, str(pool_dir), str(streams_dir))
        for slug in MANC_REPLAY_SLUGS
    ]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        vo_futs = [pool.submit(_worker_visual_off_map, vt) for vt in vo_tasks]
        manc_futs = [pool.submit(_worker_manc_3d_replay, mt) for mt in manc_tasks]
        vo_map = {mi: sc for mi, sc in (f.result() for f in vo_futs)}
        manc_replays = {slug: ev for slug, ev in (f.result() for f in manc_futs)}

    unseen_post = evaluate_fast_cpu_chart(
        unseen_enc, unseen_chart, win_state, connectomes=conns, fast_conn=fconn,
        cfg=win_cfg, rng_seed=9601, audio_seed=9601,
        include_rotated=True, include_visual_off=True, kc_substeps_per_ms=1,
    )
    print(
        f"  Unseen unseen_human_pick: pre={unseen_pre['trained']['combined_lazer_acc']*100:.2f}% -> "
        f"post={unseen_post['trained']['combined_lazer_acc']*100:.2f}% "
        f"(ex={unseen_post['trained']['exact_keys']*100:.2f}%, "
        f"cov={_fmt_pct(unseen_post['trained']['ln_hold_coverage'])}, "
        f"rot={unseen_post['rotated']['combined_lazer_acc']*100:.2f}%)",
        flush=True,
    )
    for slug in MANC_REPLAY_SLUGS:
        ev = manc_replays[slug]
        print(
            f"  MANC 3D {slug:14s}: acc={ev['trained']['combined_lazer_acc']*100:.2f}% "
            f"ex={ev['trained']['exact_keys']*100:.2f}% cov={_fmt_pct(ev['trained']['ln_hold_coverage'])} "
            f"contact={ev['trained']['peak_contact_n']:.2f}N",
            flush=True,
        )

    prior_summary = json.loads(PRIOR_POOL_SUMMARY_JSON.read_text(encoding="utf8"))
    prior_by_slug = {r["slug"]: r["post"] for r in prior_summary["maps"]}

    map_rows: list[dict] = []
    for mi, ((slug, star, chart, enc), pre_ev, post_ev) in enumerate(
        zip(pool_items, pre_evals, winner["post_evals"])
    ):
        post_full = dict(post_ev, visual_off=vo_map[mi])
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
                notes=len(chart.notes),
                taps=n_taps,
                lns=n_lns,
                pre=pre_ev,
                prior_pool=prior_by_slug[slug],
                post=post_full,
            )
        )

    arm_sweep_public = [
        {k: v for k, v in arm.items() if k not in ("state", "post_evals", "practice_logs")}
        for arm in arm_results
    ]

    app_ms, v_px = scroll_speed_geometry(SCROLL_SPEED)
    summary = dict(
        study="osu-user-pool-champion-001",
        scroll_speed=SCROLL_SPEED,
        approach_ms=round(app_ms, 2),
        v_px_per_ms=round(v_px, 5),
        engine="run_v2_fast_cpu",
        kc_substeps_per_ms=1,
        max_workers=max_workers,
        init_weights=init_name,
        candidate_comparison=cand_compare,
        winning_arm=winner["name"],
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        sweep_wall_s=sweep_wall_s,
        train_wall_s=winner["train_wall_s"],
        total_wall_s=round(time.perf_counter() - t0, 2),
        total_frames=sum(r["frames"] for r in map_rows),
        total_chart_s=round(sum(r["duration_s"] for r in map_rows), 2),
        total_notes=sum(r["notes"] for r in map_rows),
        total_taps=sum(r["taps"] for r in map_rows),
        total_lns=sum(r["lns"] for r in map_rows),
        champion_tonic_gate=gate_report,
        pool_pre_mean=pre_mean,
        prior_pool_post_mean=prior_summary["pool_post_mean"],
        pool_post_mean=winner["pool_post_mean"],
        arm_sweep=arm_sweep_public,
        maps=map_rows,
        winning_practice_logs=winner["practice_logs"],
        unseen_control=dict(pre=unseen_pre, post=unseen_post),
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-user-pool-champion-001",
            git=_safe_git_rev(),
            scroll_speed=SCROLL_SPEED,
            engine="run_v2_fast_cpu",
            kc_substeps_per_ms=1,
            max_workers=max_workers,
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            pool_maps=[dict(slug=s, filename=f, stars=st) for s, f, st in USER_POOL_MAPS],
            arm_specs=ARM_SPECS,
            winning_arm=winner["name"],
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
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Champion Level 5 v2 7-Map Real `.osu` Pool Trainer (CPU-Only)")
    parser.add_argument("--run-study", action="store_true", help="Run full 4-worker sweep, 7-map eval, unseen & MANC 3D")
    parser.add_argument("--verify-gate", action="store_true", help="Verify CHAMPION_V2_CFG + tonic4 gates & fast CPU parity")
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel CPU workers (1..4)")
    args = parser.parse_args(argv)

    if args.verify_gate:
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        cfg = build_champion_pool_cfg()
        st = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)
        ch_om = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
        enc_om = load_cached_s28_stream(ch_om, "04_cc_omega_s28", verify_sha=True)
        gate = verify_champion_tonic_gates(
            connectomes=conns, fast_conn=fconn, init_state=st, cfg=cfg, omega_chart=ch_om, omega_enc=enc_om
        )
        print(json.dumps(gate, indent=2))
        return 0 if gate["passed"] else 1

    if args.run_study:
        res = run_champion_user_pool_study(max_workers=int(args.max_workers))
        print(
            json.dumps(
                {
                    "study": res["study"],
                    "winning_arm": res["winning_arm"],
                    "total_wall_s": res["total_wall_s"],
                    "sweep_wall_s": res["sweep_wall_s"],
                    "pool_pre_mean": res["pool_pre_mean"],
                    "prior_pool_post_mean": res["prior_pool_post_mean"],
                    "pool_post_mean": res["pool_post_mean"],
                    "unseen_post": res["unseen_control"]["post"]["trained"]["combined_lazer_acc"],
                    "weights_bytes": res["weights_bytes"],
                },
                indent=2,
            )
        )
        return 0

    parser.error("Specify --run-study or --verify-gate")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
