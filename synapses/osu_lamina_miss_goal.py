"""Biological Miss-Rate & Accuracy Breakthrough Campaign (`osu-lamina-miss-goal-001`).

100% pixels-only, strictly causal Drosophila optic-lobe two-channel lamina upgrade
on the user's 7 real 4K `.osu` maps (`1.76*` to `6.03*`) across scroll speeds
`S = 20, 25, 28, 30` using `Level5V2CudaSRAM` (`chunk_frames = 1000`,
`max_chunk_replay_s < 0.5 s`):
  - **Two-Channel Drosophila Lamina Input**:
      `dn4_eff = (dn4_w * dn4 - l1_w * tonic4).astype(np.float32)`
    combining sustained `L3 -> Tm9` (`tonic4`) with fast sign-inverting `L1 -> Mi1/Tm3`
    ON-transient drive through the strictly causal `dn_ad[k] - rk` lamina adaptation
    filter (`tau = 250 ms`), while keeping cached `tonic4` (`tau = 15 ms`) for `LC10 -> DN`
    Long Note holds.
    - `dn4_eff == 0.0` identically on blank screens and on `visual_off`.
    - `dn_ad[k] - rk -> 0.0` on steady uniform screens and during flat LN bodies.
  - **Multi-Stage Campaign**:
    - Stage A: `B = 16` two-channel lamina sweep on `S = 20, 28` (`01_aiae_nm`, `04_cc_omega`,
      `05_fd_another`, `06_cc_insane`, `07_planet_shaper`) testing BOTH Trained
      (`multispeed_pool_20_30`) and Naive (`w = None`) to enforce genuine Mushroom Body
      learning necessity (`Trained - Naive >= +10 pp`).
    - Stage B: Full `19/19` biophysical gate verification + `tonic4` gate + `dn4_eff`
      blank/steady-stripe `0`-press check on Top 3 Stage A configs.
    - Stage C: `B = 16` multi-speed (`S = 20, 25, 28, 30`) deep biological training sweep
      across all 7 maps x 4 anchor speeds with `120 s` `rest_consolidation_step` between maps.
    - Stage D: Round 2 miss-mode audit & `B = 8` focused polish sweep (adopted only if
      strictly better on the 4-speed anchor pool while keeping `19/19` gates + MB necessity).
    - Stage E: Complete final audit, MB necessity controls (`Naive` vs `MB-Ablated`
      `kc_syn_scale=0.0` vs `Trained Winner`), `19/19` gates + CUDA-vs-CPU parity,
      blind `S = 22, 27`, ONCE-only `unseen_human_pick.osu` (`S = 20..30`), and
      `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replays.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_cuda_sram import Level5V2CudaSRAM
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import (
    load_trained_weights_npz,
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
    OD9_WINDOWS,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_miss_reduction import (
    MISS_REDUCED_CFG,
    _summarize_pool_evals,
)
from .osu_precision_push import (
    STAGE2_PREC_U6,
    STAGE3_PREC_U6,
    _score_episode_precision,
    _summarize_multispeed_precision,
    compute_precision_diagnostics,
)
from .osu_user_pool_champion import (
    REST_STD,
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
    WEIGHTS_OUT_NPZ as MULTISPEED_WEIGHTS_NPZ,
    _fmt_pct,
    _rest_worker_fn,
    _rot_speeds,
    _safe_git_rev,
    load_cached_speed_stream,
    speed_tag,
)
from .osu_user_pool_trainer import (
    MULTISCALE_WEIGHTS_NPZ,
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


# ---------------------------------------------------------------------------
# Constants, Paths & Locked Two-Channel Lamina Defaults
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-lamina-miss-goal-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "lamina_goal_20_30_weights.npz"
PRIOR_MULTISPEED_SUMMARY_JSON = Path("results/osu-user-pool-multispeed-001/summary.json")
PRIOR_MISS_RED_SUMMARY_JSON = Path("results/osu-miss-reduction-001/summary.json")
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\spaceseal\.gemini\antigravity\brain\185c789e-1ee0-4975-86cb-cdcf5466b6c3\scratch"
)

STAGE_A_SLUGS: tuple[str, ...] = (
    "01_aiae_nm",
    "04_cc_omega",
    "05_fd_another",
    "06_cc_insane",
    "07_planet_shaper",
)
STAGE_A_SPEEDS: tuple[float, ...] = (20.0, 28.0)

HARD_AND_LN_SLUGS: tuple[str, ...] = (
    "04_cc_omega",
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
)

# Miss-First Stage-1/2/3 shaping (OD9 windows, strong Stage-1 hit drive, clean OD9 polish)
GOAL_STAGE1_W5: tuple[float, ...] = (23.5, 52.5, 92.5, 130.5, 168.5)
GOAL_STAGE1_U6: tuple[float, ...] = (1.0, 0.96, 0.85, 0.64, 0.44, -1.0)
GOAL_STAGE2_U6: tuple[float, ...] = (1.0, 0.90, 0.65, 0.34, 0.16, -1.0)

# Locked two-channel lamina config matching winning arm `c_lam11_tuned_l1_22_fast_naive_12p`
LAMINA_GOAL_PATCH: dict = {
    "dn4_w": 0.35,
    "l1_w": 0.022,
    "dn4_scales": [0.0075, 0.0080, 0.0085, 0.0078],
    "dn4_own_mix": 0.98,
    "g_vis_dn_ns": 0.90,
    "g_vpn_dn_drive_ns": 1.65,
    "tau_vpn_ad_s": 0.035,
    "g_vpn_ad": 0.90,
    "dg_vpn_sfa_ns": 0.30,
    "dg_ahp_dn_ns": 0.35,
    "ref_steps": 10,
    "g_lc10_dn_ns": 12.0,
    "g_lc10_vnc_sustain": 0.12,
    "tonic_hold_thresh": 0.24,
    "homeo_rate": 0.0013,
    "ltm_anchor_rate": 0.025,
}


def compute_dn4_eff(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    dn4_w: float,
    l1_w: float,
) -> np.ndarray:
    """Strictly causal, pixels-only two-channel lamina drive (`dn4_w * dn4 - l1_w * tonic4`).

    - Identically `0.0` when `(dn4, tonic4) == (0, 0)` (blank screen / `visual_off`).
    - Constant when `(dn4, tonic4)` are steady -> `dn_ad[k] - rk -> 0.0` (zero steady drift).
    """
    return (
        np.float32(dn4_w) * np.asarray(dn4, dtype=np.float32)
        - np.float32(l1_w) * np.asarray(tonic4, dtype=np.float32)
    ).astype(np.float32)


def build_lamina_cfg(patch: dict | None = None, **overrides) -> dict:
    """Build a biophysical config on top of `MISS_REDUCED_CFG` with lamina patch."""
    cfg = dict(MISS_REDUCED_CFG)
    cfg.update(LAMINA_GOAL_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


LAMINA_GOAL_CFG: dict = build_lamina_cfg()


# ---------------------------------------------------------------------------
# Stage A: 16-Arm Two-Channel Lamina Balance Sweep Specs
# ---------------------------------------------------------------------------

STAGE_A_SPECS: list[dict] = [
    {"name": "lam01_pilot_ref", "dn4_w": 0.35, "l1_w": 0.015, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.75, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam02_l1_18_v75", "dn4_w": 0.35, "l1_w": 0.018, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.75, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam03_l1_18_v90", "dn4_w": 0.35, "l1_w": 0.018, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam04_l1_22_v75", "dn4_w": 0.35, "l1_w": 0.022, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.75, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam05_l1_22_v90", "dn4_w": 0.35, "l1_w": 0.022, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam06_d20_l1_18_v90", "dn4_w": 0.20, "l1_w": 0.018, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam07_d20_l1_22_fast", "dn4_w": 0.20, "l1_w": 0.022, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.035, "dg_ahp_dn_ns": 0.35},
    {"name": "lam08_d50_l1_18_v75", "dn4_w": 0.50, "l1_w": 0.018, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.75, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam09_d50_l1_22_v90", "dn4_w": 0.50, "l1_w": 0.022, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam10_tuned_l1_18_v90", "dn4_w": 0.35, "l1_w": 0.018, "dn4_scales": [0.0075, 0.0080, 0.0085, 0.0078], "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.45},
    {"name": "lam11_tuned_l1_22_fast", "dn4_w": 0.35, "l1_w": 0.022, "dn4_scales": [0.0075, 0.0080, 0.0085, 0.0078], "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.65, "tau_vpn_ad_s": 0.035, "dg_ahp_dn_ns": 0.35},
    {"name": "lam12_l1_14_v105_vpn145", "dn4_w": 0.35, "l1_w": 0.014, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 1.05, "g_vpn_dn_drive_ns": 1.45, "tau_vpn_ad_s": 0.050, "dg_ahp_dn_ns": 0.50},
    {"name": "lam13_l1_18_v105_ahp50", "dn4_w": 0.35, "l1_w": 0.018, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 1.05, "g_vpn_dn_drive_ns": 1.55, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.50},
    {"name": "lam14_l1_26_v75_ahp50", "dn4_w": 0.35, "l1_w": 0.026, "dn4_scales": [0.0080]*4, "g_vis_dn_ns": 0.75, "g_vpn_dn_drive_ns": 1.50, "tau_vpn_ad_s": 0.045, "dg_ahp_dn_ns": 0.50},
    {"name": "lam15_tuned_l1_22_lc14", "dn4_w": 0.35, "l1_w": 0.022, "dn4_scales": [0.0075, 0.0080, 0.0085, 0.0078], "g_vis_dn_ns": 0.90, "g_vpn_dn_drive_ns": 1.60, "tau_vpn_ad_s": 0.035, "dg_ahp_dn_ns": 0.35, "g_lc10_dn_ns": 14.0, "g_lc10_vnc_sustain": 0.14, "tonic_hold_thresh": 0.22},
    {"name": "lam16_bal_l1_20_lc13", "dn4_w": 0.35, "l1_w": 0.020, "dn4_scales": [0.0075, 0.0080, 0.0085, 0.0078], "g_vis_dn_ns": 0.85, "g_vpn_dn_drive_ns": 1.65, "tau_vpn_ad_s": 0.038, "dg_ahp_dn_ns": 0.38, "g_lc10_dn_ns": 13.0, "g_lc10_vnc_sustain": 0.13, "tonic_hold_thresh": 0.23},
]


# ---------------------------------------------------------------------------
# Cached Stream Helpers with Precomputed Two-Channel Lamina Drive
# ---------------------------------------------------------------------------

def load_pool_streams_cached(
    pool_dir: Path = POOL_DIR,
    speeds: tuple[float, ...] = ANCHOR_SPEEDS,
    *,
    verify_sha: bool = True,
) -> tuple[list[tuple[str, float, OsuChart]], dict[tuple[str, float], dict]]:
    """Load all 7 pool charts and cached `FlyVis + tonic4` streams across `speeds`."""
    pool_charts: list[tuple[str, float, OsuChart]] = [
        (slug, star, parse_osu_4k(pool_dir / fname)) for slug, fname, star in USER_POOL_MAPS
    ]
    pool_streams: dict[tuple[str, float], dict] = {}
    for slug, _star, chart in pool_charts:
        for spd in speeds:
            pool_streams[(slug, float(spd))] = load_cached_speed_stream(
                chart, slug, float(spd), verify_sha=verify_sha
            )
    return pool_charts, pool_streams


def get_dn4_eff(
    cache: dict[tuple[str, float, float, float], np.ndarray],
    slug: str,
    spd: float,
    enc: dict,
    dn4_w: float,
    l1_w: float,
) -> np.ndarray:
    """Memoize `compute_dn4_eff` per `(slug, speed, dn4_w, l1_w)` in memory."""
    key = (slug, round(float(spd), 4), round(float(dn4_w), 6), round(float(l1_w), 6))
    if key not in cache:
        cache[key] = compute_dn4_eff(enc["dn4"], enc["tonic4"], dn4_w, l1_w)
    return cache[key]


# ---------------------------------------------------------------------------
# Stage A: Fast B=16 GPU Sweep (Trained vs Naive)
# ---------------------------------------------------------------------------

def run_stage_a(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict:
    """Evaluate 16 two-channel lamina configs for BOTH Trained and Naive (`w=None`) on GPU."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, STAGE_A_SPEEDS, verify_sha=True)
    chart_lookup = {s: (st, ch) for s, st, ch in pool_charts}

    st_ms = load_trained_weights_npz(MULTISPEED_WEIGHTS_NPZ, seed=seed)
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
    cfgs = [build_lamina_cfg(spec) for spec in STAGE_A_SPECS]
    dn4_cache: dict[tuple[str, float, float, float], np.ndarray] = {}

    arm_tr_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_nv_evals: list[list[dict]] = [[] for _ in range(B)]
    max_chunk_replay_s = 0.0

    for spd in STAGE_A_SPEEDS:
        for slug in STAGE_A_SLUGS:
            mi = [s for s, _, _ in pool_charts].index(slug)
            _star, chart = chart_lookup[slug]
            enc = pool_streams[(slug, spd)]
            lead = int(enc["lead_in_ms"])

            for label, init_st, dest in (("trained", st_ms, arm_tr_evals), ("naive", None, arm_nv_evals)):
                eps = []
                for b in range(B):
                    spec = STAGE_A_SPECS[b]
                    dn4_eff = get_dn4_eff(dn4_cache, slug, spd, enc, spec["dn4_w"], spec["l1_w"])
                    eps.append(
                        dict(
                            kc_l=enc["kc_l"],
                            kc_r=enc["kc_r"],
                            dn4=dn4_eff,
                            tonic4=enc["tonic4"],
                            targets_per_key=enc["targets_per_key"],
                            ln_intervals_per_key=enc["ln_intervals_per_key"],
                            aud_band=eval_aud[slug],
                            seed=8200 + mi,
                            rng_seed=8200 + mi,
                            training=False,
                            visual_off=False,
                            init_state=init_st,
                            cfg=cfgs[b],
                        )
                    )
                res_b = gpu.run_batch(eps)
                max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
                for b in range(B):
                    dest[b].append(_score_episode_precision(chart, res_b[b], lead, spd, include_rotated=True))
            print(f"  [Stage A] {slug} S={int(spd)} (trained + naive) done", flush=True)

    rows = []
    for b, spec in enumerate(STAGE_A_SPECS):
        tr_sm = _summarize_pool_evals(arm_tr_evals[b])
        nv_sm = _summarize_pool_evals(arm_nv_evals[b])
        tr_pr = [r["trained"]["precision"] for r in arm_tr_evals[b]]
        mean_dt = float(np.mean([p["mean_dt_ms"] for p in tr_pr if p.get("mean_dt_ms") is not None]))
        acc_gain = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        miss_drop = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        rot_margin = float(tr_sm["combined_lazer_acc"] - tr_sm["rotated_lazer_acc"])

        # Per-map S=28 quick summary for hard maps
        map_s28 = {}
        for idx_s, slug in enumerate(STAGE_A_SLUGS):
            # STAGE_A_SPEEDS = (20.0, 28.0) -> S=28 is second half
            ev28 = arm_tr_evals[b][len(STAGE_A_SLUGS) + idx_s]["trained"]
            ev20 = arm_tr_evals[b][idx_s]["trained"]
            map_s28[slug] = dict(
                s28_acc=round(ev28["combined_lazer_acc"], 4),
                s28_miss=int(ev28["misses"]),
                s20_acc=round(ev20["combined_lazer_acc"], 4),
                s20_miss=int(ev20["misses"]),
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
                    judgment_counts=tr_sm["judgment_counts"],
                ),
                naive=dict(
                    acc=round(nv_sm["combined_lazer_acc"], 6),
                    exact=round(nv_sm["exact_keys"], 6),
                    miss_rate=round(nv_sm["miss_rate"], 6),
                    total_misses=int(nv_sm["total_misses"]),
                    dn_n=round(nv_sm["downs_per_note"], 4),
                ),
                mb_acc_gain=round(acc_gain, 6),
                mb_miss_drop=round(miss_drop, 6),
                maps=map_s28,
            )
        )

    # Rank eligible arms (genuine MB learning >= +10 pp Acc & Miss drop, dn/n <= 1.65, rot_margin >= +12 pp)
    eligible = [
        r for r in rows
        if r["mb_acc_gain"] >= 0.10
        and r["mb_miss_drop"] >= 0.10
        and r["trained"]["dn_n"] <= 1.65
        and r["trained"]["rot_margin"] >= 0.12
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

def verify_lamina_goal_gates_and_parity(
    *,
    conns=None,
    fconn: dict | None = None,
    init_state=None,
    cfg: dict | None = None,
    dn4_w: float | None = None,
    l1_w: float | None = None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
) -> dict:
    """Verify 19/19 biophysical gates, `dn4_eff` blank/steady-stripe `0`-press gate, `tonic4` gate & parity."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(MULTISPEED_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = LAMINA_GOAL_CFG
    dw = float(cfg.get("dn4_w", LAMINA_GOAL_PATCH["dn4_w"]) if dn4_w is None else dn4_w)
    lw = float(cfg.get("l1_w", LAMINA_GOAL_PATCH["l1_w"]) if l1_w is None else l1_w)

    # 1. All 19 V2 biophysical gates
    g19 = verify_all_v2_gates(conns, cfg)

    # 2. Load 04_cc_omega & 01_aiae_nm with dn4_eff transform
    ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    enc_om = load_cached_speed_stream(ch_om, "04_cc_omega", 28.0, streams_dir=streams_dir, verify_sha=False)
    enc_om_eff = dict(enc_om, dn4=compute_dn4_eff(enc_om["dn4"], enc_om["tonic4"], dw, lw))

    ch_ai = parse_osu_4k(pool_dir / "01_aiae_nm.osu")
    enc_ai = load_cached_speed_stream(ch_ai, "01_aiae_nm", 28.0, streams_dir=streams_dir, verify_sha=False)
    enc_ai_eff = dict(enc_ai, dn4=compute_dn4_eff(enc_ai["dn4"], enc_ai["tonic4"], dw, lw))

    # 3. Tonic4 gate using dn4_eff
    tonic_gate = verify_champion_tonic_gates(
        connectomes=conns,
        fast_conn=fconn,
        init_state=init_state,
        cfg=cfg,
        omega_chart=ch_om,
        omega_enc=enc_om_eff,
    )

    # 4. Dedicated dn4_eff blank & steady/ramp-stripe zero-spontaneous gate
    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    t4_b = np.zeros((n5, 4), dtype=np.float32)
    dn4_eff_blank = compute_dn4_eff(d4_b, t4_b, dw, lw)
    blank_exact_zero = bool(np.array_equal(dn4_eff_blank, np.zeros((n5, 4), dtype=np.float32)))

    r_blank = run_v2_fast_cpu(
        kl_b, kr_b, dn4_eff_blank, t_empty,
        seed=9301, rng_seed=9301, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_b, kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    # Steady stripe with sustained tonic4=0.35 (tests dn4_eff = dw*0.01 - lw*0.35)
    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    t4_s = np.full((n5, 4), 0.35, dtype=np.float32)
    dn4_eff_steady = compute_dn4_eff(d4_s, t4_s, dw, lw)
    r_steady = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_steady, t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_s, kc_substeps_per_ms=1,
    )
    steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_steady["downs"]))

    # Ramp-then-steady stripe (tonic4 ramps 0->0.35 in 100ms, holds flat 4.9s)
    t4_ramp = np.full((n5, 4), 0.35, dtype=np.float32)
    t4_ramp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
    dn4_eff_ramp = compute_dn4_eff(d4_s, t4_ramp, dw, lw)
    r_ramp = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_ramp, t_empty,
        seed=9303, rng_seed=9303, training=False, init_state=init_state,
        cfg=cfg, connectomes=conns, fast_conn=fconn,
        visual_off=False, audio_off=True, tonic4=t4_ramp, kc_substeps_per_ms=1,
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

    # 5. CUDA SRAM vs fast CPU parity on 01_aiae_nm & 04_cc_omega with dn4_eff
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
    st_ms = load_trained_weights_npz(MULTISPEED_WEIGHTS_NPZ, seed=seed)

    results = []
    passing = []
    for name in top3_names:
        spec = spec_map[name]
        cfg = build_lamina_cfg(spec)
        rep = verify_lamina_goal_gates_and_parity(
            conns=conns, fconn=fconn, init_state=st_ms, cfg=cfg,
            dn4_w=spec["dn4_w"], l1_w=spec["l1_w"],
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
# Stage C & Stage D: Training Helpers + Sweeps
# ---------------------------------------------------------------------------

def _make_goal_pass(
    p_num: int,
    stage: str,
    windows_5: tuple[float, ...],
    utility_6: tuple[float, ...],
    rate: float,
    omission_drive: float,
    miss_drive: float,
    speeds_per_map: tuple[float, ...],
    *,
    slugs: tuple[str, ...] | None = None,
) -> dict:
    return {
        "pass": int(p_num),
        "stage": str(stage),
        "windows_5": tuple(float(x) for x in windows_5),
        "utility_6": tuple(float(x) for x in utility_6),
        "rate": float(rate),
        "omission_drive": float(omission_drive),
        "miss_drive": float(miss_drive),
        "speeds_per_map": [float(s) for s in speeds_per_map],
        "slugs": list(slugs) if slugs is not None else None,
        "rest": dict(REST_STD),
    }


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
    arm_cfgs = [build_lamina_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = 0.0

    gpu_cache: dict[int, Level5V2CudaSRAM] = {}
    dn4_cache: dict[tuple[str, float, float, float], np.ndarray] = {}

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
                    dn4_eff = get_dn4_eff(dn4_cache, slug, spd, enc, cfg_p["dn4_w"], cfg_p["l1_w"])
                    eps.append(
                        dict(
                            kc_l=enc["kc_l"],
                            kc_r=enc["kc_r"],
                            dn4=dn4_eff,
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

    # Evaluate all B arms across all 7 maps x 4 anchor speeds simultaneously
    if n_arms not in gpu_cache:
        gpu_cache[n_arms] = Level5V2CudaSRAM(
            n_arms, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
        )
    gpu_eval = gpu_cache[n_arms]
    per_arm_by_speed: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]
    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(pool_charts):
            enc = pool_streams[(slug, spd)]
            lead = int(enc["lead_in_ms"])
            eps = []
            for b in range(n_arms):
                dn4_eff = get_dn4_eff(dn4_cache, slug, spd, enc, arm_cfgs[b]["dn4_w"], arm_cfgs[b]["l1_w"])
                eps.append(
                    dict(
                        kc_l=enc["kc_l"],
                        kc_r=enc["kc_r"],
                        dn4=dn4_eff,
                        tonic4=enc["tonic4"],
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

    arm_summaries = [_summarize_multispeed_precision(evs) for evs in per_arm_by_speed]

    # Select winner strictly on 7-map x 4-anchor-speed pool:
    # #1 lowest miss rate -> #2 highest OD9 accuracy -> #3 Exact Keys & 300+/300, subject to dn/n <= 1.65 & margin > 0.12
    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if ms["overall"]["downs_per_note"] <= 1.65
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) > 0.12
    ]
    if not eligible:
        eligible = [b for b, ms in enumerate(arm_summaries) if ms["overall"]["downs_per_note"] <= 1.85]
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
        per_arm_by_speed=per_arm_by_speed,
    )


def _schedule_8pass_missfirst() -> list[dict]:
    """8-pass progressive Easy->Hard schedule prioritizing miss reduction then OD9 polish."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 9.5, 0.16, 0.58, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 8.0, 0.18, 0.55, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 6.5, 0.20, 0.45, _rot_speeds(2)),
        _make_goal_pass(4, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 5.0, 0.22, 0.35, _rot_speeds(3)),
        _make_goal_pass(5, "stage2_tighten", STAGE2_W5, STAGE2_U6, 3.8, 0.24, 0.28, _rot_speeds(0, offset=2)),
        _make_goal_pass(6, "stage2_hard_focus", STAGE2_W5, STAGE2_U6, 3.0, 0.22, 0.35, _rot_speeds(1, offset=2), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.22, _rot_speeds(2)),
        _make_goal_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.28, 0.20, _rot_speeds(3)),
    ]


def _schedule_10pass_deep() -> list[dict]:
    """10-pass progressive Easy->Hard schedule with extra S=20 & hard-map focus."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 10.0, 0.15, 0.65, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 8.5, 0.17, 0.60, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 7.0, 0.19, 0.50, _rot_speeds(2)),
        _make_goal_pass(4, "stage1_s20_miss_focus", STAGE1_W5, STAGE1_U6, 6.0, 0.18, 0.52, (20.0,)*7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(5, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 4.8, 0.22, 0.36, _rot_speeds(3)),
        _make_goal_pass(6, "stage2_tighten", STAGE2_W5, STAGE2_U6, 3.8, 0.24, 0.28, _rot_speeds(0, offset=2)),
        _make_goal_pass(7, "stage2_hard_focus", STAGE2_W5, STAGE2_U6, 3.2, 0.22, 0.34, _rot_speeds(1, offset=2), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.2, 0.26, 0.24, _rot_speeds(2)),
        _make_goal_pass(9, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.5, 0.28, 0.20, _rot_speeds(3)),
        _make_goal_pass(10, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.0, 0.28, 0.18, _rot_speeds(0)),
    ]


def _schedule_12pass_scratch() -> list[dict]:
    """12-pass schedule tailored for naive `w=None` from-scratch learning."""
    return [
        _make_goal_pass(1, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 12.0, 0.14, 0.70, _rot_speeds(0)),
        _make_goal_pass(2, "stage1_miss_first", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 10.5, 0.16, 0.65, _rot_speeds(1)),
        _make_goal_pass(3, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 9.0, 0.18, 0.58, _rot_speeds(2)),
        _make_goal_pass(4, "stage1_miss_first", STAGE1_W5, STAGE1_U6, 7.5, 0.20, 0.50, _rot_speeds(3)),
        _make_goal_pass(5, "stage1_s20_hard_focus", STAGE1_W5, STAGE1_U6, 6.5, 0.18, 0.55, (20.0,)*7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(6, "stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 5.2, 0.22, 0.40, _rot_speeds(0, offset=1)),
        _make_goal_pass(7, "stage2_tighten", STAGE2_W5, STAGE2_U6, 4.2, 0.24, 0.32, _rot_speeds(1, offset=1)),
        _make_goal_pass(8, "stage2_hard_focus", STAGE2_W5, STAGE2_U6, 3.4, 0.23, 0.35, _rot_speeds(2, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "stage2_tighten", STAGE2_W5, STAGE2_PREC_U6, 2.6, 0.25, 0.26, _rot_speeds(3, offset=1)),
        _make_goal_pass(10, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.9, 0.27, 0.22, _rot_speeds(0, offset=2)),
        _make_goal_pass(11, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 1.3, 0.28, 0.20, _rot_speeds(1, offset=2)),
        _make_goal_pass(12, "stage3_od9_polish", STAGE3_W5, STAGE3_PREC_U6, 0.9, 0.28, 0.18, _rot_speeds(2, offset=2)),
    ]


def build_stage_c_arm_specs(top3_specs: list[dict]) -> list[dict]:
    """Build 16 Stage C arms across top 19/19-gate Stage B configs, naive vs warm init, and 8/10/12 passes."""
    # Ensure we have 3 config slots (replicate best if fewer than 3 passed Stage B)
    cfgs_3 = [dict(top3_specs[i % len(top3_specs)]) for i in range(3)]
    specs: list[dict] = []

    # 3 configs x 2 (multispeed 8p, multispeed 10p) = 6 arms
    for ci, cfg_p in enumerate(cfgs_3):
        cname = cfg_p["name"]
        specs.append(
            {
                "name": f"c_{cname}_ms_8p",
                "label": f"{cname} | 8-pass Miss-First (multispeed init)",
                "cfg_name": cname,
                "init_weights": "multispeed",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0014, "ltm_anchor_rate": 0.030},
                "schedule": _schedule_8pass_missfirst(),
            }
        )
        specs.append(
            {
                "name": f"c_{cname}_ms_10p",
                "label": f"{cname} | 10-pass Deep Miss-First + S=20 Focus (multispeed init)",
                "cfg_name": cname,
                "init_weights": "multispeed",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_10pass_deep(),
            }
        )

    # 3 configs x 2 (naive 10p, naive 12p) = 6 arms -> proves learning from scratch!
    for ci, cfg_p in enumerate(cfgs_3):
        cname = cfg_p["name"]
        specs.append(
            {
                "name": f"c_{cname}_naive_10p",
                "label": f"{cname} | 10-pass From-Scratch (naive w=None)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0014, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_10pass_deep(),
            }
        )
        specs.append(
            {
                "name": f"c_{cname}_naive_12p",
                "label": f"{cname} | 12-pass Deep From-Scratch (naive w=None)",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_12pass_scratch(),
            }
        )

    # 4 extra exploration arms on #1 config: low-omission, precision-300+, high-k_inh anti-spam, 12p warm
    best_p = cfgs_3[0]
    bname = best_p["name"]
    specs.extend(
        [
            {
                "name": f"c_{bname}_ms_12p_deep",
                "label": f"{bname} | 12-pass Deep Miss-First (multispeed init)",
                "cfg_name": bname,
                "init_weights": "multispeed",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_12pass_scratch(),
            },
            {
                "name": f"c_{bname}_ms_10p_kinh15",
                "label": f"{bname} | 10-pass Anti-Spam k_inh=15 (multispeed init)",
                "cfg_name": bname,
                "init_weights": "multispeed",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0014, "ltm_anchor_rate": 0.030, "k_inh": 15.0, "cost": 0.015},
                "schedule": _schedule_10pass_deep(),
            },
            {
                "name": f"c_{bname}_naive_12p_kinh15",
                "label": f"{bname} | 12-pass From-Scratch Anti-Spam k_inh=15 (naive w=None)",
                "cfg_name": bname,
                "init_weights": "naive",
                "cfg_patch": best_p,
                "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.025, "k_inh": 15.0, "cost": 0.015},
                "schedule": _schedule_12pass_scratch(),
            },
            {
                "name": f"c_{bname}_ms_10p_kcmbon7",
                "label": f"{bname} | 10-pass MB-Boosted g_kc_mbon=7.0 (multispeed init)",
                "cfg_name": bname,
                "init_weights": "multispeed",
                "cfg_patch": best_p,
                "cfg_overrides": {
                    "homeo_rate": 0.0013,
                    "ltm_anchor_rate": 0.028,
                    "g_kc_mbon_exc_ns": 7.0,
                    "g_kc_mbon_inh_ns": 7.0 * (3.73 / 2.80),
                },
                "schedule": _schedule_10pass_deep(),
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

    st_ms = load_trained_weights_npz(MULTISPEED_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"multispeed": st_ms, "naive": None}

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
            multispeed=res["arm_summaries"][b],
        )
        for b in range(len(arm_specs))
    ]

    # Per-map x per-speed breakdown of Stage C winner for Stage D miss-mode audit
    win_map_breakdown = {}
    for mi, (slug, star, _ch) in enumerate(pool_charts):
        win_map_breakdown[slug] = {}
        for spd in ANCHOR_SPEEDS:
            sk = f"{int(round(spd))}"
            ev = res["per_arm_by_speed"][win_idx][spd][mi]["trained"]
            win_map_breakdown[slug][sk] = dict(
                acc=ev["combined_lazer_acc"],
                exact=ev["exact_keys"],
                misses=ev["misses"],
                notes=ev["notes"],
                lns=ev["lns"],
                dn_n=ev["downs_per_note"],
                ln_cov=ev["ln_hold_coverage"],
                ln_head=ev["ln_head_acc"],
                ln_tail=ev["ln_tail_acc"],
                mean_dt_ms=ev["precision"]["mean_dt_ms"],
                per_lane={L: ev["breakdown"]["per_lane"][L]["hit_rate"] for L in ("L0", "L1", "L2", "L3")},
                fast_lt220=ev["breakdown"]["fast_lt220_hit_rate"],
                slow_ge220=ev["breakdown"]["slow_ge220_hit_rate"],
                chord_hit=ev["breakdown"]["chord_hit_rate"],
                singles_hit=ev["breakdown"]["singles_hit_rate"],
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
        winning_multispeed=res["arm_summaries"][win_idx],
        winning_map_breakdown=win_map_breakdown,
        winning_logs=res["arm_logs"][win_idx],
        arms=arm_rows,
        arm_specs=arm_specs,
    )
    write(scratch_dir / "stage_c.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage D: Focused Miss-Mode Audit & Round 2 B=8 Refinement Sweep
# ---------------------------------------------------------------------------

def build_stage_d_arm_specs(win_cfg: dict, win_spec: dict) -> list[dict]:
    """Build 8 Round-2 MB-gated refinement arms that crush misses while keeping genuine MB necessity."""
    base_patch = {
        k: win_cfg[k]
        for k in (
            "dn4_w", "l1_w", "dn4_scales", "dn4_own_mix", "g_vis_dn_ns",
            "g_vpn_dn_drive_ns", "tau_vpn_ad_s", "g_vpn_ad", "dg_vpn_sfa_ns",
            "dg_ahp_dn_ns", "ref_steps", "g_lc10_dn_ns", "g_lc10_vnc_sustain",
            "tonic_hold_thresh", "k_inh", "cost", "g_kc_mbon_exc_ns", "g_kc_mbon_inh_ns",
        )
        if k in win_cfg
    }
    bal_scales = [0.0076, 0.0072, 0.0088, 0.0068]
    r_inh = 3.73 / 2.80

    def _p_polish(omit: float = 0.22, miss: float = 0.30, s20_focus: bool = True) -> list[dict]:
        sched = [
            _make_goal_pass(1, "r2_stage1_miss", GOAL_STAGE1_W5, GOAL_STAGE1_U6, 5.5, omit * 0.72, miss + 0.20, _rot_speeds(0)),
            _make_goal_pass(2, "r2_stage2_tighten", STAGE2_W5, GOAL_STAGE2_U6, 4.0, omit * 0.84, miss + 0.10, _rot_speeds(1)),
        ]
        if s20_focus:
            sched.append(_make_goal_pass(3, "r2_s20_focus", STAGE2_W5, STAGE2_U6, 3.2, omit * 0.78, miss + 0.16, (20.0,)*7, slugs=HARD_AND_LN_SLUGS))
        else:
            sched.append(_make_goal_pass(3, "r2_hard_focus", STAGE2_W5, STAGE2_U6, 3.2, omit * 0.80, miss + 0.14, _rot_speeds(2), slugs=HARD_AND_LN_SLUGS))
        sched.extend([
            _make_goal_pass(4, "r2_stage3_polish", STAGE3_W5, STAGE3_U6, 2.0, omit, miss, _rot_speeds(3)),
            _make_goal_pass(5, "r2_stage3_polish", STAGE3_W5, STAGE3_PREC_U6, 1.2, omit + 0.02, miss * 0.90, _rot_speeds(0, offset=2)),
        ])
        return sched

    return [
        {
            "name": "d1_mbgate_vis78_kc76",
            "label": "R2 MB-Gated (vis=0.78, kc_mbon=7.6, ab=5.0, l1=0.022, bal)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.022, "g_vis_dn_ns": 0.78, "g_vpn_dn_drive_ns": 1.52,
                "tau_vpn_ad_s": 0.032, "dg_ahp_dn_ns": 0.32,
                "g_kc_mbon_exc_ns": 7.6, "g_kc_mbon_inh_ns": 7.6 * r_inh,
                "g_kcabp_ab_exc_ns": 5.0, "g_kcabp_ab_inh_ns": 5.0 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.22, 0.30, s20_focus=True),
        },
        {
            "name": "d2_mbgate_vis74_kc80",
            "label": "R2 MB-Gated (vis=0.74, kc_mbon=8.0, ab=5.4, l1=0.023, bal)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.023, "g_vis_dn_ns": 0.74, "g_vpn_dn_drive_ns": 1.50,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 8.0, "g_kc_mbon_inh_ns": 8.0 * r_inh,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.21, 0.32, s20_focus=True),
        },
        {
            "name": "d3_mbgate_vis70_kc86",
            "label": "R2 Strong MB-Gated (vis=0.70, kc_mbon=8.6, ab=5.6, l1=0.024, bal)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.024, "g_vis_dn_ns": 0.70, "g_vpn_dn_drive_ns": 1.48,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 8.6, "g_kc_mbon_inh_ns": 8.6 * r_inh,
                "g_kcabp_ab_exc_ns": 5.6, "g_kcabp_ab_inh_ns": 5.6 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.20, 0.34, s20_focus=True),
        },
        {
            "name": "d4_mbgate_vis76_kc82_lc14",
            "label": "R2 MB-Gated + LC10 LN Boost (vis=0.76, kc=8.2, lc10=14.0, l1=0.024)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.024, "g_vis_dn_ns": 0.76, "g_vpn_dn_drive_ns": 1.50,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 8.2, "g_kc_mbon_inh_ns": 8.2 * r_inh,
                "g_kcabp_ab_exc_ns": 5.4, "g_kcabp_ab_inh_ns": 5.4 * r_inh,
                "g_lc10_dn_ns": 14.0, "g_lc10_vnc_sustain": 0.14, "tonic_hold_thresh": 0.22,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.21, 0.32, s20_focus=True),
        },
        {
            "name": "d5_mbgate_vis80_kc78_ahp28",
            "label": "R2 MB-Gated Fast Burst (vis=0.80, kc=7.8, tau_vpn=0.028, ahp=0.28)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.023, "g_vis_dn_ns": 0.80, "g_vpn_dn_drive_ns": 1.52,
                "tau_vpn_ad_s": 0.028, "g_vpn_ad": 0.85, "dg_ahp_dn_ns": 0.28,
                "g_kc_mbon_exc_ns": 7.8, "g_kc_mbon_inh_ns": 7.8 * r_inh,
                "g_kcabp_ab_exc_ns": 5.2, "g_kcabp_ab_inh_ns": 5.2 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.22, 0.30, s20_focus=True),
        },
        {
            "name": "d6_mbgate_vis82_kc76_l124",
            "label": "R2 Balanced (vis=0.82, kc=7.6, l1=0.024, vpn=1.52)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.024, "g_vis_dn_ns": 0.82, "g_vpn_dn_drive_ns": 1.52,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 7.6, "g_kc_mbon_inh_ns": 7.6 * r_inh,
                "g_kcabp_ab_exc_ns": 5.0, "g_kcabp_ab_inh_ns": 5.0 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.21, 0.30, s20_focus=True),
        },
        {
            "name": "d7_mbgate_vis68_kc90_lc14",
            "label": "R2 Deep MB-Dominant (vis=0.68, kc=9.0, ab=5.8, lc10=14.0, l1=0.024)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.024, "g_vis_dn_ns": 0.68, "g_vpn_dn_drive_ns": 1.45,
                "tau_vpn_ad_s": 0.030, "dg_ahp_dn_ns": 0.30,
                "g_kc_mbon_exc_ns": 9.0, "g_kc_mbon_inh_ns": 9.0 * r_inh,
                "g_kcabp_ab_exc_ns": 5.8, "g_kcabp_ab_inh_ns": 5.8 * r_inh,
                "g_lc10_dn_ns": 14.0, "g_lc10_vnc_sustain": 0.14, "tonic_hold_thresh": 0.22,
                "homeo_rate": 0.0012, "ltm_anchor_rate": 0.026,
            },
            "schedule": _p_polish(0.19, 0.35, s20_focus=True) + [
                _make_goal_pass(6, "r2_hard_od9", STAGE3_W5, STAGE3_U6, 0.9, 0.21, 0.28, _rot_speeds(1), slugs=HARD_AND_LN_SLUGS)
            ],
        },
        {
            "name": "d8_mbgate_c_polish_bal",
            "label": "R2 Conservative C-Winner Polish (vis=0.86, kc=7.0, l1=0.022, bal)",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {
                "dn4_scales": bal_scales, "l1_w": 0.022, "g_vis_dn_ns": 0.86, "g_vpn_dn_drive_ns": 1.56,
                "tau_vpn_ad_s": 0.032, "dg_ahp_dn_ns": 0.32,
                "g_kc_mbon_exc_ns": 7.0, "g_kc_mbon_inh_ns": 7.0 * r_inh,
                "g_kcabp_ab_exc_ns": 4.6, "g_kcabp_ab_inh_ns": 4.6 * r_inh,
                "homeo_rate": 0.0013, "ltm_anchor_rate": 0.028,
            },
            "schedule": _p_polish(0.22, 0.28, s20_focus=False),
        },
    ]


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
    dn4_cache: dict[tuple[str, float, float, float], np.ndarray] = {}
    per_arm = [dict(tr=[], nv=[], ab=[]) for _ in range(B)]

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        for mode_k, use_st, ablate in (("tr", True, False), ("nv", False, False), ("ab", True, True)):
            eps = []
            for b in range(B):
                cfg_b = dict(arm_cfgs[b], kc_syn_scale=0.0) if ablate else arm_cfgs[b]
                dn4_eff = get_dn4_eff(dn4_cache, slug, 28.0, enc28, cfg_b["dn4_w"], cfg_b["l1_w"])
                eps.append(
                    dict(
                        kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=enc28["tonic4"],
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
                mb_ok=bool(d_nv_acc >= 0.10 and d_nv_miss >= 0.10 and d_ab_acc >= 0.12),
            )
        )
    return out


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

    arm_specs = build_stage_d_arm_specs(sc["winning_cfg"], sc["winning_spec"])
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

    mb_checks = _eval_mb_necessity_s28_batch(
        res["arm_states"], res["arm_cfgs"], pool_charts, pool_streams, eval_aud, conns, fconn
    )

    eligible_mb = [
        b for b in range(len(arm_specs))
        if mb_checks[b]["mb_ok"]
        and res["arm_summaries"][b]["overall"]["downs_per_note"] <= 1.65
        and (res["arm_summaries"][b]["overall"]["combined_lazer_acc"] - res["arm_summaries"][b]["overall"]["rotated_lazer_acc"]) > 0.12
    ]
    if not eligible_mb:
        eligible_mb = [res["win_idx"]]

    d_win_idx = max(
        eligible_mb,
        key=lambda b: (
            -round(float(res["arm_summaries"][b]["overall"]["miss_rate"]), 6),
            round(float(res["arm_summaries"][b]["overall"]["combined_lazer_acc"]), 6),
            round(float(res["arm_summaries"][b]["overall"]["exact_keys"]), 6),
        ),
    )
    d_ov = res["arm_summaries"][d_win_idx]["overall"]
    d_cfg = res["arm_cfgs"][d_win_idx]
    d_state = res["arm_states"][d_win_idx]
    d_mb = mb_checks[d_win_idx]

    d_gates = verify_lamina_goal_gates_and_parity(
        conns=conns, fconn=fconn, init_state=d_state, cfg=d_cfg,
        dn4_w=d_cfg["dn4_w"], l1_w=d_cfg["l1_w"], pool_dir=pool_dir,
    )

    strictly_beats_c = bool(
        d_gates["passed"]
        and d_mb["mb_ok"]
        and (
            (d_ov["miss_rate"] < c_ov["miss_rate"] - 1e-4)
            or (abs(d_ov["miss_rate"] - c_ov["miss_rate"]) <= 1e-4 and d_ov["combined_lazer_acc"] > c_ov["combined_lazer_acc"])
        )
        and d_ov["downs_per_note"] <= 1.65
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
            mb_necessity_s28=mb_checks[b],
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
# Stage E: Complete Audit, MB Necessity Controls, Unseen & MANC 3D Replays
# ---------------------------------------------------------------------------

def _worker_manc_3d_lamina(task: tuple[str, float, tuple[np.ndarray, ...], dict, str]) -> tuple[str, dict]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay on `(slug, scroll_speed)` with `dn4_eff`."""
    slug, spd, state, cfg, pool_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
    dn4_eff = compute_dn4_eff(enc["dn4"], enc["tonic4"], float(cfg["dn4_w"]), float(cfg["l1_w"]))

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


def _eval_single_brain_multispeed_lamina(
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
) -> tuple[dict[float, list[dict]], dict[float, list[dict]] | None, float]:
    """Evaluate one brain across all 7 maps x 4 anchor speeds (+ optional visual_off)."""
    B = len(ANCHOR_SPEEDS) + (1 if include_visual_off else 0)
    if B not in gpu_cache:
        gpu_cache[B] = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[B]

    dw = float(cfg["dn4_w"])
    lw = float(cfg["l1_w"])
    dn4_cache: dict[tuple[str, float, float, float], np.ndarray] = {}
    by_speed: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    by_speed_vo: dict[float, list[dict]] | None = {s: [] for s in ANCHOR_SPEEDS} if include_visual_off else None
    max_replay = 0.0

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        eps = []
        for spd in ANCHOR_SPEEDS:
            enc = pool_streams[(slug, spd)]
            dn4_eff = get_dn4_eff(dn4_cache, slug, spd, enc, dw, lw)
            eps.append(
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=dn4_eff,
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
            dn4_eff28 = get_dn4_eff(dn4_cache, slug, 28.0, enc28, dw, lw)
            eps.append(
                dict(
                    kc_l=enc28["kc_l"],
                    kc_r=enc28["kc_r"],
                    dn4=dn4_eff28,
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
        max_replay = max(max_replay, max(float(r["max_chunk_replay_s"]) for r in res_b))
        lead = int(pool_streams[(slug, 28.0)]["lead_in_ms"])
        for si, spd in enumerate(ANCHOR_SPEEDS):
            by_speed[spd].append(_score_episode_precision(chart, res_b[si], lead, spd, include_rotated=True))
        if include_visual_off and by_speed_vo is not None:
            vo_scored = _score_episode_precision(chart, res_b[-1], lead, 28.0, include_rotated=False)
            for spd in ANCHOR_SPEEDS:
                by_speed_vo[spd].append(vo_scored)

    return by_speed, by_speed_vo, max_replay


def _eval_chart_speed_ladder_lamina(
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
    """Evaluate winner (trained, rotated, visual_off) across `speeds` on one chart with `dn4_eff`."""
    if 2 not in gpu_cache:
        gpu_cache[2] = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[2]
    dw = float(win_cfg["dn4_w"])
    lw = float(win_cfg["l1_w"])
    out: dict[str, dict] = {}
    aud_cached: np.ndarray | None = None

    for spd in speeds:
        enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
        if aud_cached is None:
            dur_ms = int(enc["frames"]) * 5
            aud_cached = synthesize_chart_audio_1ms(
                chart, dur_ms, lead_in_ms=int(enc["lead_in_ms"]), seed=audio_seed
            ).astype(np.float32)
        dn4_eff = compute_dn4_eff(enc["dn4"], enc["tonic4"], dw, lw)
        res2 = gpu.run_batch(
            [
                dict(
                    kc_l=enc["kc_l"],
                    kc_r=enc["kc_r"],
                    dn4=dn4_eff,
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
                    dn4=dn4_eff,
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
    prior_ms = summary["prior_multispeed_overall"]
    prior_mr = summary["prior_miss_reduction_s28"]

    lines = [
        "# Biological Lamina Miss-Rate & Accuracy Breakthrough (`osu-lamina-miss-goal-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](lamina_goal_20_30_weights.npz) · [Implementation](../../synapses/osu_lamina_miss_goal.py) · [Tests](../../tests/test_osu_lamina_miss_goal.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* two-channel lamina (`L1/Mi1-Tm3` ON-transient + `L3/Tm9` sustained `tonic4`) upgrade across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`) via `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`).",
        "",
        "## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Lamina Config (`{summary['winning_arm']}`)**: `dn4_w = {summary['winning_cfg']['dn4_w']}`, `l1_w = {summary['winning_cfg']['l1_w']}`, `dn4_scales = {summary['winning_cfg']['dn4_scales']}`, `g_vis_dn_ns = {summary['winning_cfg']['g_vis_dn_ns']}`, `g_vpn_dn_drive_ns = {summary['winning_cfg']['g_vpn_dn_drive_ns']}`, `tau_vpn_ad_s = {summary['winning_cfg']['tau_vpn_ad_s']}`, `dg_ahp_dn_ns = {summary['winning_cfg']['dg_ahp_dn_ns']}`.",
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
        "## 2. Before vs. After 7-Map Multi-Speed Scoreboard (`S = 20, 25, 28, 30`)",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_dt` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `miss-reduction-001` (`S=28` only) | {prior_mr['miss_rate']*100:.2f}% ({prior_mr['total_misses']:,}) | {prior_mr['combined_lazer_acc']*100:.2f}% | {prior_mr['exact_keys']*100:.2f}% | — | {_fmt_pct(prior_mr['tap_lazer_acc'])} | {_fmt_pct(prior_mr['ln_hold_coverage'])} | {prior_mr['downs_per_note']:.2f} | — | {prior_mr['rotated_lazer_acc']*100:.2f}% | — | `{prior_mr['judgment_counts']}` |",
        f"| `multispeed-001` (4-Speed Mean) | {prior_ms['miss_rate']*100:.2f}% ({prior_ms['total_misses']:,}) | {prior_ms['combined_lazer_acc']*100:.2f}% | {prior_ms['exact_keys']*100:.2f}% | — | {_fmt_pct(prior_ms['tap_lazer_acc'])} | {_fmt_pct(prior_ms['ln_hold_coverage'])} | {prior_ms['downs_per_note']:.2f} | — | {prior_ms['rotated_lazer_acc']*100:.2f}% | {prior_ms['visual_off_lazer_acc']*100:.2f}% | `{prior_ms['judgment_counts']}` |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **`lamina-goal` (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm['tap_lazer_acc'])} | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['downs_per_note']:.2f} | {pm['mean_dt_ms']:+.2f} ms | {pm['rotated_lazer_acc']*100:.2f}% | "
            f"{pm['visual_off_lazer_acc']*100:.2f}% | `{pm['judgment_counts']}` |"
        )
    lines.append(
        f"| **`lamina-goal` (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | "
        f"**{p_ov['share_300_plus']*100:.2f}%** | **{_fmt_pct(p_ov['tap_lazer_acc'])}** | **{_fmt_pct(p_ov['ln_hold_coverage'])}** | "
        f"**{p_ov['downs_per_note']:.2f}** | **{p_ov['mean_dt_ms']:+.2f} ms** | {p_ov['rotated_lazer_acc']*100:.2f}% | "
        f"{p_ov['visual_off_lazer_acc']*100:.2f}% | `{p_ov['judgment_counts']}` |"
    )

    lines.extend([
        "",
        "## 3. Per-Map Breakdown (`01_aiae_nm` .. `07_planet_shaper`, 4-Speed Mean & `S = 28`)",
        "",
        "| Map (`Stars`) | `S=28` Miss Rate (`Misses`) | `S=28` Acc / Exact | **4-Spd Miss Rate** | **4-Spd Acc / Exact** | `L0 / L1 / L2 / L3` (4-Spd) | LN Cov | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        m28 = row["speeds"]["28"]["post"]["trained"]
        m4 = row["four_speed_mean"]
        lstr = "/".join(f"{m4['per_lane'][f'L{L}']*100:.0f}" for L in range(4))
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
            f"{m28['miss_rate']*100:.2f}% ({m28['misses']:,}) | {m28['combined_lazer_acc']*100:.2f}% / {m28['exact_keys']*100:.2f}% | "
            f"**{m4['miss_rate']*100:.2f}% ({m4['total_misses']:,})** | **{m4['combined_lazer_acc']*100:.2f}% / {m4['exact_keys']*100:.2f}%** | "
            f"`{lstr}` | {_fmt_pct(m4['ln_hold_coverage'])} | {m4['downs_per_note']:.2f} | "
            f"{m4['mean_dt_ms']:+.2f} ms | {m4['rotated_lazer_acc']*100:.2f}% | {m4['visual_off_lazer_acc']*100:.2f}% |"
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
        r".\.venv\Scripts\python.exe -m synapses.osu_lamina_miss_goal --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_lamina_miss_goal.py -v",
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

    weights_path = save_trained_weights_npz(out_dir / "lamina_goal_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    pool_charts, pool_streams = load_pool_streams_cached(pool_dir, ANCHOR_SPEEDS, verify_sha=True)

    print("[E 1/5] Verifying 19/19 biophysical gates, dn4_eff gate, tonic4 gate & CUDA-vs-CPU parity...", flush=True)
    gates_report = verify_lamina_goal_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg,
        dn4_w=float(win_cfg["dn4_w"]), l1_w=float(win_cfg["l1_w"]),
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

    for mi, (slug, _star, chart) in enumerate(pool_charts):
        enc28 = pool_streams[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_eff = compute_dn4_eff(enc28["dn4"], enc28["tonic4"], float(win_cfg["dn4_w"]), float(win_cfg["l1_w"]))
        res3 = gpu3.run_batch(
            [
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=enc28["tonic4"],
                     targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                     init_state=win_state, cfg=win_cfg),
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=enc28["tonic4"],
                     targets_per_key=enc28["targets_per_key"], ln_intervals_per_key=enc28["ln_intervals_per_key"],
                     aud_band=eval_aud[slug], seed=8200 + mi, rng_seed=8200 + mi, training=False,
                     init_state=None, cfg=win_cfg),
                dict(kc_l=enc28["kc_l"], kc_r=enc28["kc_r"], dn4=dn4_eff, tonic4=enc28["tonic4"],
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
    win_by_speed, win_vo_by_speed, mr1 = _eval_single_brain_multispeed_lamina(
        pool_charts, pool_streams, eval_aud, win_state, win_cfg, gpu_cache, conns, fconn, include_visual_off=True
    )
    max_chunk_replay_s = max(max_chunk_replay_s, mr1)
    winner_ms = _summarize_multispeed_precision(win_by_speed, win_vo_by_speed)

    chart_map = {slug: ch for slug, _st, ch in pool_charts}
    interp_controls: dict[str, dict] = {}
    for idx_i, slug in enumerate(INTERP_SLUGS):
        interp_controls[slug] = _eval_chart_speed_ladder_lamina(
            slug, chart_map[slug], INTERP_SPEEDS, win_state, win_cfg, gpu_cache, conns, fconn,
            audio_seed=9401 + idx_i,
        )

    print("[E 4/5] Evaluating untouched unseen_human_pick.osu ONCE across S=20..30...", flush=True)
    unseen_chart = parse_osu_4k(unseen_path)
    unseen_speed_ladder = _eval_chart_speed_ladder_lamina(
        "unseen_human_pick", unseen_chart, UNSEEN_SPEED_LADDER, win_state, win_cfg, gpu_cache, conns, fconn,
        audio_seed=9601,
    )

    print("[E 5/5] Running MANC v1.2.3 (1,394 neurons) + 3D MuJoCo replays & archiving...", flush=True)
    manc_tasks = [(slug, spd, win_state, win_cfg, str(pool_dir)) for slug, spd in MANC_GOAL_TARGETS]
    with ProcessPoolExecutor(max_workers=len(MANC_GOAL_TARGETS)) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_lamina, manc_tasks))

    # Per-map x per-speed details
    map_rows: list[dict] = []
    for mi, (slug, star, chart) in enumerate(pool_charts):
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        by_spd_detail: dict[str, dict] = {}
        evs_4 = []
        vos_4 = []
        for spd in ANCHOR_SPEEDS:
            sk = f"{int(round(spd))}"
            p_ev = win_by_speed[spd][mi]
            p_vo = win_vo_by_speed[spd][mi]["trained"] if win_vo_by_speed else None
            p_ev["trained"]["miss_rate"] = round(
                p_ev["trained"]["misses"] / max(sum(p_ev["trained"]["judgment_counts"]), 1), 6
            )
            by_spd_detail[sk] = dict(scroll_speed=float(spd), post=dict(p_ev, visual_off=p_vo))
            evs_4.append(p_ev)
            if p_vo is not None:
                vos_4.append(p_vo)

        sm4 = _summarize_pool_evals(evs_4)
        dts4 = [e["trained"]["precision"]["mean_dt_ms"] for e in evs_4 if e["trained"]["precision"]["mean_dt_ms"] is not None]
        sm4["mean_dt_ms"] = round(float(np.mean(dts4)), 2) if dts4 else None
        sm4["visual_off_lazer_acc"] = float(np.mean([v["combined_lazer_acc"] for v in vos_4])) if vos_4 else None
        sm4["per_lane"] = sm4["per_lane_hit_rate"]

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
            )
        )

    prior_ms_json = json.loads(PRIOR_MULTISPEED_SUMMARY_JSON.read_text(encoding="utf8"))
    prior_mr_json = json.loads(PRIOR_MISS_RED_SUMMARY_JSON.read_text(encoding="utf8"))

    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    summary = dict(
        study="osu-lamina-miss-goal-001",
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
        prior_multispeed_overall=prior_ms_json["winner_multispeed"]["overall"],
        prior_miss_reduction_s28=prior_mr_json["pool_post_mean"],
        winner_multispeed=winner_ms,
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
            name="osu-lamina-miss-goal-001",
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
    parser = argparse.ArgumentParser(description="Osu!mania Biological Lamina Miss-Goal Campaign (CUDA SRAM)")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (B=16 lamina balance sweep)")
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
