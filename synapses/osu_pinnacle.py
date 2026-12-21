"""Phase 8: Connectome Pinnacle Campaign (`osu-pinnacle-001`).

Builds directly on two verified biophysical breakthroughs on top of Phase 7
(`BoxEye` 4-strip Optic Lobe v7 + `423-KC -> 17-MBON` Mushroom Body +
premotor-rebalanced VNC + `MANC v1.2.3` `1,394`-neuron 3D MuJoCo):

  1. **Real FlyWire FAFB v783 DN Multi-Synapse Convergence**
     (queried directly from `.cache/visual-002/connections_princeton.csv.gz`):
     `DNp42_L` (58 INH / 163 EXC), `DNg13_L` (72 / 127), `DNa03_R` (123 / 201),
     `DNa02_R` (138 / 248) -> mean `98` INH neurons (`~1,500-2,000 Hz` aggregate
     at `~15-20 Hz`, `~0.058 nS` unitary IPSC -- Gouwens & Wilson 2009) and `185`
     EXC neurons (`~2,000 Hz x 0.0065 nS`), preserving the exact Phase 7 mean
     conductances (`1.16 nS` INH, `0.013 nS` EXC) while eliminating unbiological
     low-rate `CV = 50%` shot noise.
  2. **Real *Drosophila* `dSK` / Compound `slowpoke+dSK` Medium-Fast `K_Ca` mAHP on DNs**:
     `tau_ahp_dn_ms ~ 20-35 ms` (`dSK` mAHP kinetics; vs `1-10 ms` pure `slowpoke` BK
     fAHP) paired with full physiological `dg_ahp_dn_ns` (`0.25-0.45 nS`) and fast
     `tau_dn_ad_s` (`0.15-0.25 s`) for crisp post-spike recovery without multi-hundred-ms
     refractory blackout.

Campaign stages:
  - **Stage A (`B = 32` GPU Sweep)**: 32 biological candidate configs across
    `04_cc_omega`, `05_fd_another`, `06_cc_insane`, `07_planet_shaper` x
    `S = 20, 28, 30`, selecting Top 6 subject to strong MB necessity
    (`dNv >= +35 pp`, `dAb >= +38 pp`).
  - **Stage B (Parallel `19/19` Biophysical Gates)**: Screens Top 6 via
    `verify_candidates_parallel` + Optic-Lobe v7 `0/0/0` blank/steady/ramp &
    tonic gates; keeps Top 4 passing.
  - **Stage C (`B = 32` Multi-Speed `S = 20, 25, 28, 30` Training)**:
    16 from-scratch (`w = None`, 10-pass progressive OD9-bounded shaping) +
    16 warm-start (from Phase 7 `challenger_v7_20_30_weights.npz`, 8-pass polish)
    with `120 s` `batch_rest_consolidation`; enforces `19/19` gates &
    `Trained - Naive >= +35 pp`, `Trained - MB-Ablated >= +38 pp`.
  - **Stage D (Comprehensive Evaluation)**: All 7 maps x 4 speeds (`64,204`
    judgments), blind `S = 22, 27`, ONCE-only `unseen_human_pick.osu`,
    7-map `S = 28` MB necessity, and CPU/GPU parity.
  - **Stage E (Focused 2-Map `MANC v1.2.3` + 3D MuJoCo Benchmark)**:
    `05_fd_another (S = 28)` and `04_cc_omega (S = 28)` with
    `g_manc_lc10_hold_ns = 6.0`, `g_manc_l2_off_ext_ns = 6.0`, Rotated controls,
    and 0-blank-press gate, exporting `results/osu-pinnacle-001/*`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from behavior.screens import sha, write
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_fast_engine import prepare_fast_connectomes
from .level5_v2_fast_trainer import (
    OsuGpuStreamBank,
    batch_rest_consolidation,
    verify_all_v2_gates_fast,
    verify_candidates_parallel,
)
from .level5_v2_spaced_training import load_trained_weights_npz, save_trained_weights_npz
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_5k_challenger import (
    CHALLENGER_V7_CFG,
    OPTIC_V7_KEYS,
    OUT_DIR as PRIOR_V7_OUT_DIR,
    WEIGHTS_OUT_NPZ as PRIOR_V7_WEIGHTS_NPZ,
    _aggregate_combo_ln_from_evals,
    _composite_arm_score,
    _eval_chart_speed_ladder_v7,
    _eval_single_brain_multispeed_v7,
    _score_episode_challenger,
    _strip_private_eval_arrays,
    _summarize_multispeed_challenger,
    _worker_manc_3d_challenger,
    build_challenger_v7_cfg,
    extract_optic_v7_cfg,
    get_optic_v7_eff_fast,
    load_optic_v7_pool_caches,
    verify_challenger_v7_gates_and_parity,
    verify_optic_v7_brain_gates,
    compute_combo_and_ln_metrics,
)
from .osu_accuracy_limit import (
    LN_FOCUS_SLUGS,
    PREC_U6_A,
    PREC_U6_B,
    PREC_U6_BRIDGE,
    PREC_W5_BRIDGE,
    PREC_W5_OD9,
    PREC_W5_TIGHT,
)
from .osu_lamina_miss_goal import HARD_AND_LN_SLUGS, _make_goal_pass
from .osu_mania_fly_arena import (
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    parse_osu_4k,
    score_osu_4k,
)
from .osu_mi1_bandpass_goal import DENSE_PRIORITY_SLUGS
from .osu_miss_limit import (
    LIMIT_STAGE1_U6,
    LIMIT_STAGE1_W5,
    LIMIT_STAGE2_U6,
    LIMIT_STAGE2_W5,
    _ensure_shared_bank,
)
from .osu_miss_reduction import _summarize_pool_evals
from .osu_optic_lobe_v7 import OPTIC_V7_DIR
from .osu_sub10_miss_goal import _aggregate_autopsies_v5, _attach_mean_hold_ms, compute_miss_autopsy_v5
from .osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    _fmt_pct,
    _rot_speeds,
    _safe_git_rev,
    speed_tag,
)
from .osu_user_pool_trainer import (
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


# ---------------------------------------------------------------------------
# Constants, FlyWire FAFB v783 Reference & Phase 8 Pinnacle Defaults
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-pinnacle-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "pinnacle_v8_20_30_weights.npz"
PRIOR_V7_SUMMARY_JSON = PRIOR_V7_OUT_DIR / "summary.json"
DEFAULT_SCRATCH_DIR = Path(".cache/osu-pinnacle-scratch")

PINNACLE_STAGE_A_SLUGS: tuple[str, ...] = (
    "04_cc_omega",
    "05_fd_another",
    "06_cc_insane",
    "07_planet_shaper",
)
PINNACLE_STAGE_A_SPEEDS: tuple[float, ...] = (20.0, 28.0, 30.0)
PINNACLE_MANC_TARGETS: tuple[tuple[str, float], ...] = (
    ("05_fd_another", 28.0),
    ("04_cc_omega", 28.0),
)

# Hard Phase 8 MB Necessity Thresholds (7-map S=28)
MB_MIN_ACC_VS_NAIVE: float = 0.35
MB_MIN_ACC_VS_ABLATED: float = 0.38

FLYWIRE_FAFB_V783_DN_SYNAPSES: dict[str, Any] = {
    "source": ".cache/visual-002/connections_princeton.csv.gz",
    "per_dn": [
        {"dn": "DNp42_L", "inh_neurons": 58, "inh_synapses": 1349, "exc_neurons": 163, "exc_synapses": 3370},
        {"dn": "DNg13_L", "inh_neurons": 72, "inh_synapses": 1938, "exc_neurons": 127, "exc_synapses": 3567},
        {"dn": "DNa03_R", "inh_neurons": 123, "inh_synapses": 6482, "exc_neurons": 201, "exc_synapses": 7763},
        {"dn": "DNa02_R", "inh_neurons": 138, "inh_synapses": 5197, "exc_neurons": 248, "exc_synapses": 9270},
    ],
    "mean_inh_neurons": 98,
    "mean_exc_neurons": 185,
    "convergent_inh_hz_range": [1500.0, 2000.0],
    "unitary_ipsc_ns": 0.058,
    "unitary_epsc_ns": 0.0065,
    "preserved_mean_inh_ns": 1.16,
    "preserved_mean_exc_ns": 0.013,
    "references": ["FlyWire FAFB v783", "Gouwens & Wilson 2009", "Drosophila dSK / slowpoke+dSK K_Ca mAHP"],
}

PINNACLE_V8_PATCH: dict[str, Any] = {
    "bg_inh_hz": 2000.0,
    "g_bg_inh_ns": 0.054,
    "bg_exc_hz": 2000.0,
    "g_bg_exc_ns": 0.0065,
    "tau_ahp_dn_ms": 25.0,
    "dg_ahp_dn_ns": 0.30,
    "tau_dn_ad_s": 0.25,
    "g_lal_to_dn3_ns": 1.30,
    "g_manc_lc10_hold_ns": 6.0,
    "g_manc_l2_off_ext_ns": 6.0,
    "homeo_rate": 0.001,
    "ltm_anchor_rate": 0.025,
}


def build_pinnacle_v8_cfg(patch: dict | None = None, **overrides: Any) -> dict[str, Any]:
    """Build a Phase 8 Pinnacle biophysical config on top of `CHALLENGER_V7_CFG`."""
    cfg = build_challenger_v7_cfg(PINNACLE_V8_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg["g_lal_to_dn3_ns"] = 1.30  # strictly locked
    return cfg


def extract_optic_v8_cfg(cfg: dict[str, Any]) -> dict[str, float]:
    """Extract Optic-Lobe parameters for Phase 8 from a full brain+body config."""
    return extract_optic_v7_cfg(cfg)


PINNACLE_V8_CFG: dict[str, Any] = build_pinnacle_v8_cfg()
OPTIC_V8_PINNACLE_CFG: dict[str, float] = extract_optic_v8_cfg(PINNACLE_V8_CFG)


# ---------------------------------------------------------------------------
# 1. Stage A: B = 32 FlyWire-Convergent Background & BK-AHP GPU Sweep
# ---------------------------------------------------------------------------

def _build_stage_a_specs() -> list[dict[str, Any]]:
    """Build 32 biological FlyWire-convergent background + `slowpoke` BK-AHP candidate configs."""
    # (name, bg_inh_hz, g_bg_inh_ns, bg_exc_hz, g_bg_exc_ns, tau_ahp, dg_ahp, tau_dn_ad, ext, lcs, extra)
    rows: list[tuple[str, float, float, float, float, float, float, float, float, float, dict[str, Any]]] = [
        # --- Group 1 (01..16): 2000 Hz FlyWire-convergent INH/EXC + slowpoke BK AHP ---
        ("p8_01_2k_bgi58_ahp25_30", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_02_2k_bgi58_ahp20_30", 2000.0, 0.058, 2000.0, 0.0065, 20.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_03_2k_bgi58_ahp30_30", 2000.0, 0.058, 2000.0, 0.0065, 30.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_04_2k_bgi58_ahp35_30", 2000.0, 0.058, 2000.0, 0.0065, 35.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_05_2k_bgi58_ahp25_25", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.25, 0.25, 3.5, 0.25, {}),
        ("p8_06_2k_bgi58_ahp25_38", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_07_2k_bgi58_ahp25_45", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.45, 0.25, 3.5, 0.25, {}),
        ("p8_08_2k_bgi58_ahp20_38", 2000.0, 0.058, 2000.0, 0.0065, 20.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_09_2k_bgi54_ahp25_30", 2000.0, 0.054, 2000.0, 0.0065, 25.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_10_2k_bgi54_ahp25_38", 2000.0, 0.054, 2000.0, 0.0065, 25.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_11_2k_bgi52_ahp25_38", 2000.0, 0.052, 2000.0, 0.0065, 25.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_12_2k_bgi50_ahp25_45", 2000.0, 0.050, 2000.0, 0.0065, 25.0, 0.45, 0.25, 3.5, 0.25, {}),
        ("p8_13_2k_bgi54_ahp30_38", 2000.0, 0.054, 2000.0, 0.0065, 30.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_14_2k_bgi52_ahp20_45", 2000.0, 0.052, 2000.0, 0.0065, 20.0, 0.45, 0.25, 3.5, 0.25, {}),
        ("p8_15_2k_bgi58_ad15_a25", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.30, 0.15, 3.5, 0.25, {}),
        ("p8_16_2k_bgi54_ad15_a38", 2000.0, 0.054, 2000.0, 0.0065, 25.0, 0.38, 0.15, 3.5, 0.25, {}),

        # --- Group 2 (17..24): 1500 Hz FlyWire-convergent INH/EXC + slowpoke BK AHP ---
        ("p8_17_15h_bgi77_ahp25_30", 1500.0, 0.0773, 1500.0, 0.00867, 25.0, 0.30, 0.25, 3.5, 0.25, {}),
        ("p8_18_15h_bgi77_ahp20_38", 1500.0, 0.0773, 1500.0, 0.00867, 20.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_19_15h_bgi77_ahp30_38", 1500.0, 0.0773, 1500.0, 0.00867, 30.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_20_15h_bgi77_ahp25_45", 1500.0, 0.0773, 1500.0, 0.00867, 25.0, 0.45, 0.25, 3.5, 0.25, {}),
        ("p8_21_15h_bgi70_ahp25_38", 1500.0, 0.0700, 1500.0, 0.00867, 25.0, 0.38, 0.25, 3.5, 0.25, {}),
        ("p8_22_15h_bgi70_ahp30_45", 1500.0, 0.0700, 1500.0, 0.00867, 30.0, 0.45, 0.25, 3.5, 0.25, {}),
        ("p8_23_15h_bgi77_ad15_a30", 1500.0, 0.0773, 1500.0, 0.00867, 25.0, 0.30, 0.15, 3.5, 0.25, {}),
        ("p8_24_15h_bgi70_ad15_a38", 1500.0, 0.0700, 1500.0, 0.00867, 25.0, 0.38, 0.15, 3.5, 0.25, {}),

        # --- Group 3 (25..32): Premotor / L2 OFF Snap / LC10 Sustain / Optic fine checks ---
        ("p8_25_2k_ext40_lcs26", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.30, 0.25, 4.0, 0.26, {}),
        ("p8_26_2k_ext30_lcs23", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.30, 0.25, 3.0, 0.23, {}),
        ("p8_27_2k_bgi54_ext40", 2000.0, 0.054, 2000.0, 0.0065, 25.0, 0.38, 0.25, 4.0, 0.25, {}),
        ("p8_28_2k_bgi58_prem_bal", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.38, 0.25, 3.5, 0.25, {
            "g_m20_to_dn0_ns": 3.70, "g_mbon32L_to_dn3_ns": 1.65,
            "g_mbon35L_to_dn1_ns": 1.32, "g_mbon27L_to_dn2_ns": 1.16, "g_mbon27R_to_dn2_ns": 0.58,
        }),
        ("p8_29_2k_bgi54_prem_bal", 2000.0, 0.054, 2000.0, 0.0065, 25.0, 0.38, 0.15, 3.8, 0.25, {
            "g_m20_to_dn0_ns": 3.75, "g_mbon32L_to_dn3_ns": 1.68,
            "g_mbon35L_to_dn1_ns": 1.30, "g_mbon27L_to_dn2_ns": 1.14, "g_mbon27R_to_dn2_ns": 0.57,
        }),
        ("p8_30_2k_bgi52_prem_ad15", 2000.0, 0.052, 2000.0, 0.0065, 20.0, 0.38, 0.15, 3.5, 0.25, {
            "g_m20_to_dn0_ns": 3.75, "g_mbon32L_to_dn3_ns": 1.68,
        }),
        ("p8_31_2k_bgi58_th16_ext40", 2000.0, 0.058, 2000.0, 0.0065, 25.0, 0.30, 0.25, 4.0, 0.26, {
            "tonic_hold_thresh": 0.16,
        }),
        ("p8_32_15h_bgi77_prem", 1500.0, 0.0773, 1500.0, 0.00867, 25.0, 0.38, 0.25, 3.8, 0.25, {
            "g_m20_to_dn0_ns": 3.75, "g_mbon32L_to_dn3_ns": 1.68,
        }),
    ]

    specs: list[dict[str, Any]] = []
    for nm, bihz, bgins, behz, bgens, tahp, dahp, tad, ext, lcs, extra in rows:
        sp = {
            "name": nm,
            "bg_inh_hz": bihz,
            "g_bg_inh_ns": bgins,
            "bg_exc_hz": behz,
            "g_bg_exc_ns": bgens,
            "tau_ahp_dn_ms": tahp,
            "dg_ahp_dn_ns": dahp,
            "tau_dn_ad_s": tad,
            "g_l2_off_ext_ns": ext,
            "g_lc10_vnc_sustain": lcs,
            "g_lal_to_dn3_ns": 1.30,
            **extra,
        }
        specs.append(sp)
    assert len(specs) == 32
    return specs


STAGE_A_SPECS: list[dict[str, Any]] = _build_stage_a_specs()


def run_stage_a(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Run B=32 Stage A sweep (2 quick passes + Naive/MB-Ablated check) across `PINNACLE_STAGE_A_SLUGS` x `S=20, 28, 30`."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    st_prior = load_trained_weights_npz(PRIOR_V7_WEIGHTS_NPZ, seed=seed)
    B = len(STAGE_A_SPECS)
    cfgs = [build_pinnacle_v8_cfg(spec) for spec in STAGE_A_SPECS]
    arm_states = [st_prior for _ in range(B)]
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    max_chunk_replay_s = 0.0

    # 2 quick multi-speed passes over PINNACLE_STAGE_A_SLUGS (S=20, S=30)
    for p_num, spd_p, rate_p, omit_p, miss_p in (
        (1, 20.0, 2.0, 0.30, 0.36),
        (2, 30.0, 1.0, 0.33, 0.28),
    ):
        tp0 = time.perf_counter()
        for slug in PINNACLE_STAGE_A_SLUGS:
            mi, _star, _chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd_p))]
            v7_enc = v7_cache[(slug, float(spd_p))]
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd_p, enc, v7_enc, cfgs[b]) for b in range(B)]
            cfgs_p = [dict(cfgs[b], rate=rate_p, omission_drive=omit_p, miss_drive=miss_p) for b in range(B)]
            eps = [
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=seed + mi,
                    rng_seed=seed * 100 + p_num * 17 + b,
                    training=True,
                    init_state=arm_states[b],
                    cfg=cfgs_p[b],
                    shaping_windows_5=PREC_W5_OD9,
                    shaping_utility_6=PREC_U6_A,
                )
                for b in range(B)
            ]
            res_b = bank.run_shared_batch(
                (slug, float(spd_p)),
                eps,
                dn4_per_arm=[p[0] for p in pairs],
                tonic4_per_arm=[p[1] for p in pairs],
                aud_seed=seed + mi,
                skip_scoring=True,
            )
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            arm_states = batch_rest_consolidation(
                [r["state"] for r in res_b],
                bconn,
                uconn,
                cfgs_p,
                rest_s=120.0,
                dpm_5ht_rest=0.55,
                rest_anchor_scale=0.80,
                rest_homeo_scale=1.0,
            )
        print(f"  [Stage A Shaping] Pass {p_num}/2 (S={int(spd_p)}) done in {time.perf_counter()-tp0:.1f}s", flush=True)

    # Evaluate Trained across S=20, 28, 30 and Naive + MB-Ablated at S=28 (plus S=20, 30 for exact same-set comparison)
    arm_tr_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_tr_s28: list[list[dict]] = [[] for _ in range(B)]
    arm_nv_s28: list[list[dict]] = [[] for _ in range(B)]
    arm_ab_s28: list[list[dict]] = [[] for _ in range(B)]

    for spd in PINNACLE_STAGE_A_SPEEDS:
        for slug in PINNACLE_STAGE_A_SLUGS:
            mi, _star, chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, cfgs[b]) for b in range(B)]
            dn4_list = [p[0] for p in pairs]
            t4_list = [p[1] for p in pairs]

            modes = [("trained", True, False, arm_tr_evals)]
            if abs(spd - 28.0) < 1e-6:
                modes.extend([
                    ("naive", False, False, arm_nv_s28),
                    ("ablated", True, True, arm_ab_s28),
                ])

            for label, use_st, ablate, dest in modes:
                eps = [
                    dict(
                        targets_per_key=enc["targets_per_key"],
                        ln_intervals_per_key=enc["ln_intervals_per_key"],
                        seed=8200 + mi,
                        rng_seed=8200 + mi,
                        training=False,
                        visual_off=False,
                        init_state=arm_states[b] if use_st else None,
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
                    ev = _score_episode_challenger(chart, res_b[b], lead, spd, include_rotated=True)
                    dest[b].append(ev)
                    if label == "trained" and abs(spd - 28.0) < 1e-6:
                        arm_tr_s28[b].append(ev)
        print(f"  [Stage A Eval] S={int(spd)} (4 maps, B={B}) done", flush=True)

    rows = []
    for b, spec in enumerate(STAGE_A_SPECS):
        tr_sm = _summarize_pool_evals(arm_tr_evals[b])
        tr28_sm = _summarize_pool_evals(arm_tr_s28[b])
        nv28_sm = _summarize_pool_evals(arm_nv_s28[b])
        ab28_sm = _summarize_pool_evals(arm_ab_s28[b])
        cmb = _aggregate_combo_ln_from_evals(arm_tr_evals[b])
        j_sum = np.asarray(tr_sm["judgment_counts"], dtype=np.int64)
        share_300_plus = float((j_sum[0] + j_sum[1]) / max(int(j_sum.sum()), 1))
        d_nv_acc = float(tr28_sm["combined_lazer_acc"] - nv28_sm["combined_lazer_acc"])
        d_ab_acc = float(tr28_sm["combined_lazer_acc"] - ab28_sm["combined_lazer_acc"])
        rot_margin = float(tr_sm["combined_lazer_acc"] - tr_sm["rotated_lazer_acc"])

        rows.append(
            dict(
                name=spec["name"],
                spec=spec,
                trained=dict(
                    acc=round(tr_sm["combined_lazer_acc"], 6),
                    share_300_plus=round(share_300_plus, 6),
                    exact=round(tr_sm["exact_keys"], 6),
                    miss_rate=round(tr_sm["miss_rate"], 6),
                    total_misses=int(tr_sm["total_misses"]),
                    dn_n=round(tr_sm["downs_per_note"], 4),
                    ln_cov=round(tr_sm["ln_hold_coverage"] or 0.0, 4),
                    rotated_acc=round(tr_sm["rotated_lazer_acc"], 6),
                    rot_margin=round(rot_margin, 6),
                    judgment_counts=tr_sm["judgment_counts"],
                    **cmb,
                ),
                s28_trained_acc=round(tr28_sm["combined_lazer_acc"], 6),
                naive_s28=dict(
                    acc=round(nv28_sm["combined_lazer_acc"], 6),
                    miss_rate=round(nv28_sm["miss_rate"], 6),
                    total_misses=int(nv28_sm["total_misses"]),
                ),
                mb_ablated_s28=dict(
                    acc=round(ab28_sm["combined_lazer_acc"], 6),
                    miss_rate=round(ab28_sm["miss_rate"], 6),
                    total_misses=int(ab28_sm["total_misses"]),
                ),
                mb_acc_gain_vs_naive=round(d_nv_acc, 6),
                mb_acc_gain_vs_ablated=round(d_ab_acc, 6),
            )
        )

    eligible = [
        r for r in rows
        if r["mb_acc_gain_vs_naive"] >= MB_MIN_ACC_VS_NAIVE
        and r["mb_acc_gain_vs_ablated"] >= MB_MIN_ACC_VS_ABLATED
        and r["trained"]["dn_n"] <= 1.25
        and r["trained"]["rot_margin"] >= 0.50
    ]
    if not eligible:
        eligible = [
            r for r in rows
            if r["mb_acc_gain_vs_naive"] >= MB_MIN_ACC_VS_NAIVE
            and r["mb_acc_gain_vs_ablated"] >= MB_MIN_ACC_VS_ABLATED
        ] or rows

    def _stage_a_score(r: dict) -> float:
        tr = r["trained"]
        conc = tr["concurrent_ln_retention"] if tr["concurrent_ln_retention"] is not None else tr["ln_cov"]
        return (
            float(tr["acc"])
            - 0.50 * float(tr["miss_rate"])
            + 0.12 * float(tr["exact"])
            + 0.08 * float(tr["share_300_plus"])
            + 0.08 * float(conc or 0.0)
            + 0.10 * float(tr["max_combo_norm_mean"])
        )

    ranked = sorted(eligible, key=_stage_a_score, reverse=True)
    top6 = [r["name"] for r in ranked[:6]]

    for i, r in enumerate(ranked[:10]):
        tr = r["trained"]
        print(
            f"  [A #{i+1:02d}] {r['name']:26s}: acc={tr['acc']*100:5.2f}% miss={tr['miss_rate']*100:5.2f}% "
            f"ex={tr['exact']*100:5.2f}% cmb_pk={tr['max_combo_peak']:4d} (mean={tr['max_combo_mean']:6.1f}) "
            f"ln_cov={tr['ln_cov']*100:4.1f}% conc={(tr['concurrent_ln_retention'] or 0)*100:4.1f}% "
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
# 2. Stage B: Parallel 19/19 Biophysical Gates + Optic-v7 Zero/Blank/Steady/Ramp
# ---------------------------------------------------------------------------

def run_stage_b(
    *,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict[str, Any]:
    """Screen Top 6 Stage A configs via `verify_candidates_parallel` + `verify_optic_v7_brain_gates`."""
    t0 = time.perf_counter()
    sa = json.loads((scratch_dir / "stage_a.json").read_text(encoding="utf8"))
    top6_names = sa["top6"]
    spec_map = {s["name"]: s for s in STAGE_A_SPECS}
    top6_specs = [spec_map[nm] for nm in top6_names]
    top6_cfgs = [build_pinnacle_v8_cfg(sp) for sp in top6_specs]

    st_prior = load_trained_weights_npz(PRIOR_V7_WEIGHTS_NPZ, seed=seed)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    reports = verify_candidates_parallel(
        top6_cfgs,
        max_workers=6,
        fast_fail=True,
        check_dn4_eff_blank=False,
        check_tonic=False,
        init_state=st_prior,
        pool_dir=POOL_DIR,
        streams_dir=STREAMS_S28_DIR,
    )

    results = []
    passing = []
    for name, spec, cfg_i, rep in zip(top6_names, top6_specs, top6_cfgs, reports):
        ok19 = bool(rep.get("all_19_gates_passed", False))
        v7_rep = (
            verify_optic_v7_brain_gates(cfg_i, connectomes=conns, fast_conn=fconn, init_state=st_prior)
            if ok19
            else dict(passed=False, dn4_eff_gate=dict(passed=False), tonic_gate=dict(passed=False))
        )
        ok_all = bool(ok19 and v7_rep["passed"])
        print(
            f"  [Stage B] {name}: 19/19={ok19} | 0/0/0={v7_rep['dn4_eff_gate']['passed']} "
            f"| tonic={v7_rep['tonic_gate']['passed']} | all={ok_all} ({rep.get('wall_s', 0.0):.1f}s)",
            flush=True,
        )
        results.append(dict(name=name, spec=spec, report=rep, v7_gates=v7_rep, all_passed=ok_all))
        if ok_all:
            passing.append(name)

    out = dict(
        stage="B",
        wall_s=round(time.perf_counter() - t0, 2),
        passing=passing,
        top4_passing=passing[:4],
        results=results,
    )
    write(scratch_dir / "stage_b.json", out)
    return out


# ---------------------------------------------------------------------------
# 3. Stage C: B = 32 Full Multi-Speed (S = 20, 25, 28, 30) Pinnacle Training
# ---------------------------------------------------------------------------

def _schedule_warm_pinnacle(
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    rate_hi: float = 2.4,
    rate_lo: float = 0.40,
    omit_lo: float = 0.28,
    omit_hi: float = 0.35,
    miss_hi: float = 0.42,
    miss_lo: float = 0.22,
) -> list[dict]:
    """8-pass gentle precision & combo polish covering all 28 `(map, speed)` pairs."""
    n_passes = 8
    # Passes 0,2,4,6 cover all 7 maps x all 4 speeds; passes 1,3,5 focus on hard/LN/dense; pass 7 final all-map polish
    plan = [
        (0, _rot_speeds(0), None, "wm_s3_od9_all"),
        (1, _rot_speeds(1), HARD_AND_LN_SLUGS, "wm_s3_hard_ln"),
        (2, _rot_speeds(1), None, "wm_s3_od9_all"),
        (3, (20.0,) * 7, LN_FOCUS_SLUGS, "wm_s3_s20_ln"),
        (4, _rot_speeds(2), None, "wm_s3_od9_all"),
        (5, (28.0,) * 7, DENSE_PRIORITY_SLUGS, "wm_s3_s28_dense"),
        (6, _rot_speeds(3), None, "wm_s3_od9_all"),
        (7, _rot_speeds(0, offset=1), None, "wm_s3_final"),
    ]
    passes: list[dict] = []
    for i, spds, slugs, stg in plan:
        frac = i / (n_passes - 1)
        rate = rate_hi * ((rate_lo / rate_hi) ** frac)
        omit = omit_lo + (omit_hi - omit_lo) * frac
        miss = miss_hi + (miss_lo - miss_hi) * frac
        win_i = PREC_W5_BRIDGE if i == 0 and w5 == PREC_W5_OD9 else w5
        util_i = PREC_U6_BRIDGE if i == 0 and w5 == PREC_W5_OD9 else u6
        passes.append(
            _make_goal_pass(i + 1, stg, win_i, util_i, round(rate, 3), round(omit, 3), round(miss, 3), spds, slugs=slugs)
        )
    return passes


def _schedule_naive_pinnacle(
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    omit_hi: float = 0.34,
    miss_hi: float = 0.74,
) -> list[dict]:
    """10-pass from-scratch (`w = None`) progressive OD9-bounded shaping + `300+` precision polish."""
    o0 = max(0.20, omit_hi - 0.11)
    o1 = max(0.24, omit_hi - 0.06)
    return [
        _make_goal_pass(1, "nv_stage1_hit", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 10.5, o0, miss_hi, _rot_speeds(0)),
        _make_goal_pass(2, "nv_stage1_hard", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 8.5, o0, miss_hi * 0.94, _rot_speeds(1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(3, "nv_stage2_tight", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 6.2, o1, miss_hi * 0.80, _rot_speeds(1)),
        _make_goal_pass(4, "nv_stage2_s20_ln", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.8, o1, miss_hi * 0.70, (20.0,) * 7, slugs=LN_FOCUS_SLUGS),
        _make_goal_pass(5, "nv_stage2_tight", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 3.6, o1, miss_hi * 0.58, _rot_speeds(2)),
        _make_goal_pass(6, "nv_stage3_dense", w5, u6, 2.7, omit_hi * 0.92, miss_hi * 0.46, (28.0,) * 7, slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(7, "nv_stage3_prec", w5, u6, 2.0, omit_hi * 0.96, miss_hi * 0.38, _rot_speeds(3)),
        _make_goal_pass(8, "nv_stage3_prec", w5, u6, 1.35, omit_hi, miss_hi * 0.32, _rot_speeds(0, offset=1)),
        _make_goal_pass(9, "nv_stage3_hard", w5, u6, 0.85, omit_hi, miss_hi * 0.28, _rot_speeds(1, offset=1), slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(10, "nv_stage3_final", w5, u6, 0.50, omit_hi, miss_hi * 0.24, _rot_speeds(2, offset=2)),
    ]


def build_stage_c_arm_specs(top4_specs: list[dict]) -> list[dict[str, Any]]:
    """Build 32 Stage C arms across Top 4 Stage-B configs x (4 from-scratch `naive` + 4 warm-start)."""
    cfgs_4 = [dict(top4_specs[i % len(top4_specs)]) for i in range(4)]
    specs: list[dict[str, Any]] = []

    for idx_c, cfg_p in enumerate(cfgs_4):
        cname = cfg_p["name"]
        cst = float(cfg_p.get("cost", CHALLENGER_V7_CFG["cost"]))
        # 4 from-scratch (w=None) 10-pass arms
        specs.extend([
            {
                "name": f"c{idx_c}_nv10_uA",
                "label": f"{cname} | 10p From-Scratch PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_pinnacle(PREC_W5_OD9, PREC_U6_A, omit_hi=0.33, miss_hi=0.74),
            },
            {
                "name": f"c{idx_c}_nv10_uB",
                "label": f"{cname} | 10p From-Scratch PREC_U6_B",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_pinnacle(PREC_W5_TIGHT, PREC_U6_B, omit_hi=0.35, miss_hi=0.72),
            },
            {
                "name": f"c{idx_c}_nv10_uA_tight",
                "label": f"{cname} | 10p From-Scratch Tight PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_naive_pinnacle(PREC_W5_TIGHT, PREC_U6_A, omit_hi=0.34, miss_hi=0.72),
            },
            {
                "name": f"c{idx_c}_nv10_uB_deep",
                "label": f"{cname} | 10p From-Scratch Deep PREC_U6_B",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.025},
                "schedule": _schedule_naive_pinnacle(PREC_W5_OD9, PREC_U6_B, omit_hi=0.35, miss_hi=0.76),
            },
        ])
        # 4 warm-start (from Phase 7 challenger_v7_20_30_weights.npz) 8-pass arms
        specs.extend([
            {
                "name": f"c{idx_c}_wm8_uA_od9",
                "label": f"{cname} | 8p Warm PREC_U6_A OD9",
                "cfg_name": cname,
                "init_weights": "phase7",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_warm_pinnacle(PREC_W5_OD9, PREC_U6_A, 2.4, 0.40, 0.28, 0.35, 0.42, 0.22),
            },
            {
                "name": f"c{idx_c}_wm8_uB_od9",
                "label": f"{cname} | 8p Warm PREC_U6_B OD9",
                "cfg_name": cname,
                "init_weights": "phase7",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_warm_pinnacle(PREC_W5_OD9, PREC_U6_B, 2.2, 0.38, 0.30, 0.37, 0.40, 0.20),
            },
            {
                "name": f"c{idx_c}_wm8_uA_tight",
                "label": f"{cname} | 8p Warm Tight PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "phase7",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.027},
                "schedule": _schedule_warm_pinnacle(PREC_W5_TIGHT, PREC_U6_A, 2.0, 0.35, 0.29, 0.35, 0.40, 0.22),
            },
            {
                "name": f"c{idx_c}_wm8_miss_cmb",
                "label": f"{cname} | 8p Warm Miss+Combo Polish",
                "cfg_name": cname,
                "init_weights": "phase7",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.025, "cost": round(max(0.013, cst - 0.002), 4)},
                "schedule": _schedule_warm_pinnacle(PREC_W5_OD9, PREC_U6_A, 2.8, 0.45, 0.26, 0.33, 0.46, 0.25),
            },
        ])
    assert len(specs) == 32
    return specs


def _eval_mb_necessity_s28_fast(
    per_arm_s28_evals: list[list[dict]],
    arm_cfgs: list[dict],
    arm_specs: list[dict[str, Any]],
    bank: OsuGpuStreamBank,
    v7_cache: dict[tuple[str, float], dict[str, Any]],
    arm_states: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate S=28 MB necessity (`Trained` vs `Naive` vs `MB-Ablated`).

    `Naive` (`init_state=None`) depends solely on `cfg_name` and is deduplicated across arms.
    `MB-Ablated` (`kc_syn_scale=0.0`) runs with `init_state=None` when `arm_states is None`
    (clean initialized state matching Naive) or per-arm `arm_states[b]` when provided so
    trained non-KC weights (e.g. audio->MBON) match Stage A & Stage D.
    """
    unique_names: list[str] = []
    rep_cfg_by_name: dict[str, dict] = {}
    for spec, cfg in zip(arm_specs, arm_cfgs):
        cn = spec["cfg_name"]
        if cn not in rep_cfg_by_name:
            unique_names.append(cn)
            rep_cfg_by_name[cn] = cfg

    n_arms = len(arm_specs)
    nv_evals: dict[str, list[dict]] = {cn: [] for cn in unique_names}
    ab_evals_by_arm: list[list[dict]] = [[] for _ in range(n_arms)]
    ab_evals_by_name: dict[str, list[dict]] = {cn: [] for cn in unique_names}
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        enc28 = bank.pool_streams[(slug, 28.0)]
        v7_28 = v7_cache[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_list, t4_list, eps, meta_keys = [], [], [], []
        for cn in unique_names:
            c_base = rep_cfg_by_name[cn]
            dn4_eff, t4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc28, v7_28, c_base)
            dn4_list.append(dn4_eff)
            t4_list.append(t4_eff)
            eps.append(dict(
                targets_per_key=enc28["targets_per_key"],
                ln_intervals_per_key=enc28["ln_intervals_per_key"],
                seed=8200 + mi,
                rng_seed=8200 + mi,
                training=False,
                init_state=None,
                cfg=c_base,
            ))
            meta_keys.append(("nv", cn))
            if arm_states is None:
                dn4_list.append(dn4_eff)
                t4_list.append(t4_eff)
                eps.append(dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    init_state=None,
                    cfg=dict(c_base, kc_syn_scale=0.0),
                ))
                meta_keys.append(("ab_name", cn))

        if arm_states is not None:
            for b in range(n_arms):
                c_b = arm_cfgs[b]
                dn4_eff, t4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc28, v7_28, c_b)
                dn4_list.append(dn4_eff)
                t4_list.append(t4_eff)
                eps.append(dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    init_state=arm_states[b],
                    cfg=dict(c_b, kc_syn_scale=0.0),
                ))
                meta_keys.append(("ab_arm", b))

        res_b = bank.run_shared_batch(
            (slug, 28.0), eps, dn4_per_arm=dn4_list, tonic4_per_arm=t4_list, aud_seed=8200 + mi, skip_scoring=False
        )
        for (mode_k, key_id), r_i in zip(meta_keys, res_b):
            scored = _score_episode_challenger(chart, r_i, lead, 28.0, include_rotated=True)
            if mode_k == "nv":
                nv_evals[key_id].append(scored)
            elif mode_k == "ab_name":
                ab_evals_by_name[key_id].append(scored)
            else:
                ab_evals_by_arm[key_id].append(scored)

    nv_sm_map = {cn: _summarize_pool_evals(nv_evals[cn]) for cn in unique_names}
    ab_sm_name_map = {cn: _summarize_pool_evals(ab_evals_by_name[cn]) for cn in unique_names} if arm_states is None else {}

    out = []
    for b, spec in enumerate(arm_specs):
        cn = spec["cfg_name"]
        tr_sm = _summarize_pool_evals(per_arm_s28_evals[b])
        nv_sm = nv_sm_map[cn]
        ab_sm = _summarize_pool_evals(ab_evals_by_arm[b]) if arm_states is not None else ab_sm_name_map[cn]
        d_nv_acc = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        d_nv_miss = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        d_ab_acc = float(tr_sm["combined_lazer_acc"] - ab_sm["combined_lazer_acc"])
        d_ab_miss = float(ab_sm["miss_rate"] - tr_sm["miss_rate"])
        mb_ok = bool(d_nv_acc >= MB_MIN_ACC_VS_NAIVE and d_ab_acc >= MB_MIN_ACC_VS_ABLATED)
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
                mb_ok=mb_ok,
            )
        )
    return out


def run_stage_c(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Run Stage C B=32 multi-speed (`S=20, 25, 28, 30`) Pinnacle training (16 from-scratch + 16 warm-start)."""
    t0 = time.perf_counter()
    sb = json.loads((scratch_dir / "stage_b.json").read_text(encoding="utf8"))
    passing_specs = [r["spec"] for r in sb["results"] if r.get("all_passed")]
    if not passing_specs:
        raise RuntimeError("No Stage B configs passed 19/19 + Optic-v7 gates!")

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    arm_specs = build_stage_c_arm_specs(passing_specs[:4])
    st_p7 = load_trained_weights_npz(PRIOR_V7_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"phase7": st_p7, "naive": None}

    n_arms = len(arm_specs)
    arm_states = [init_lookup[a["init_weights"]] for a in arm_specs]
    arm_cfgs = [build_pinnacle_v8_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = 0.0
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    for p_idx in range(max_passes):
        tp0 = time.perf_counter()
        for mi, (slug, star, chart) in enumerate(bank.pool_charts):
            active_idx = [
                b for b, arm in enumerate(arm_specs)
                if p_idx < len(arm["schedule"])
                and (arm["schedule"][p_idx].get("slugs") is None or slug in arm["schedule"][p_idx]["slugs"])
            ]
            if not active_idx:
                continue

            eps, cfgs_p, spds_p, dn4_list, t4_list = [], [], [], [], []
            any_final_pass = any(p_idx == len(arm_specs[b]["schedule"]) - 1 for b in active_idx)
            skip_sc = not any_final_pass

            for b in active_idx:
                arm_steps[b] += 1
                ps = arm_specs[b]["schedule"][p_idx]
                spd = float(ps["speeds_per_map"][mi])
                spds_p.append(spd)
                enc = bank.pool_streams[(slug, spd)]
                v7_enc = v7_cache[(slug, spd)]
                cfg_p = dict(
                    arm_cfgs[b],
                    rate=float(ps["rate"]),
                    omission_drive=float(ps["omission_drive"]),
                    miss_drive=float(ps["miss_drive"]),
                )
                cfgs_p.append(cfg_p)
                dn4_eff, t4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, cfg_p)
                dn4_list.append(dn4_eff)
                t4_list.append(t4_eff)
                eps.append(
                    dict(
                        targets_per_key=enc["targets_per_key"],
                        ln_intervals_per_key=enc["ln_intervals_per_key"],
                        seed=seed + mi,
                        rng_seed=int(seed) * 1000 + arm_steps[b] * 17 + b,
                        training=True,
                        init_state=arm_states[b],
                        cfg=cfg_p,
                        shaping_windows_5=ps["windows_5"],
                        shaping_utility_6=ps["utility_6"],
                    )
                )

            assert len({round(s, 3) for s in spds_p}) == 1, "All active arms on a pass share map speed"
            res_b = bank.run_shared_batch(
                (slug, spds_p[0]),
                eps,
                dn4_per_arm=dn4_list,
                tonic4_per_arm=t4_list,
                aud_seed=seed + mi,
                skip_scoring=skip_sc,
            )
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
                if not skip_sc and p_idx == len(arm_specs[b]["schedule"]) - 1 and res_b[loc_i]["downs"] is not None:
                    sc = score_osu_4k(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                    cm = compute_combo_and_ln_metrics(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                    arm_logs[b].append(
                        dict(
                            pass_num=int(ps["pass"]),
                            stage=ps["stage"],
                            slug=slug,
                            stars=star,
                            scroll_speed=spds_p[loc_i],
                            lazer_acc=round(sc["combined_lazer_acc"], 5),
                            exact_keys=round(sc["exact_keys"], 5),
                            max_combo=int(cm["max_combo"]),
                            misses=int(sc["misses"]),
                            downs_per_note=round(sc["total_downs"] / len(chart.notes), 4),
                            wall_s=float(res_b[loc_i]["wall_s"]),
                        )
                    )
        print(
            f"  [Stage C] Pass {p_idx + 1}/{max_passes} (B={len(active_idx)}) finished in {time.perf_counter() - tp0:.1f}s "
            f"(max_replay={max_chunk_replay_s:.4f}s)",
            flush=True,
        )

    sweep_wall_s = round(time.perf_counter() - t0, 2)
    save_trained_weights_npz(scratch_dir / "stage_c_all_arms_ckpt.npz", {b: arm_states[b] for b in range(n_arms)})

    # Full 7-map x 4-speed evaluation across all 32 arms
    per_arm_by_speed: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]
    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, arm_cfgs[b]) for b in range(n_arms)]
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
                dn4_per_arm=[p[0] for p in pairs],
                tonic4_per_arm=[p[1] for p in pairs],
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            for b in range(n_arms):
                per_arm_by_speed[b][spd].append(
                    _score_episode_challenger(chart, res_b[b], lead, spd, include_rotated=True)
                )

    arm_summaries = [_summarize_multispeed_challenger(evs) for evs in per_arm_by_speed]
    mb_checks = _eval_mb_necessity_s28_fast(
        [per_arm_by_speed[b][28.0] for b in range(n_arms)],
        arm_cfgs,
        arm_specs,
        bank,
        v7_cache,
        arm_states=arm_states,
    )

    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["downs_per_note"] <= 1.25
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.55
    ] or [b for b, ms in enumerate(arm_summaries) if mb_checks[b]["mb_ok"]] or list(range(n_arms))

    ranked_eligible = sorted(eligible, key=lambda b: _composite_arm_score(arm_summaries[b]), reverse=True)

    # Verify 19/19 + Optic-v7 gates on winning candidate (and best from-scratch arm)
    # Never silently fall back without surfacing `gates_passed = False`!
    win_idx = ranked_eligible[0]
    winner_gates_passed = False
    for cand_b in ranked_eligible:
        g19 = verify_all_v2_gates_fast(
            arm_cfgs[cand_b], connectomes=conns, max_workers=6, fast_fail=True,
            check_dn4_eff_blank=False, check_tonic=False, init_state=arm_states[cand_b],
            pool_dir=pool_dir, streams_dir=STREAMS_S28_DIR,
        )
        gv7 = verify_optic_v7_brain_gates(
            arm_cfgs[cand_b], connectomes=conns, fast_conn=fconn, init_state=arm_states[cand_b], pool_dir=pool_dir
        )
        if g19.get("all_19_gates_passed") and gv7.get("passed"):
            win_idx = cand_b
            winner_gates_passed = True
            break

    scratch_ranked = [b for b in ranked_eligible if arm_specs[b]["init_weights"] == "naive"]
    if not scratch_ranked:
        scratch_ranked = sorted(
            [b for b in range(n_arms) if arm_specs[b]["init_weights"] == "naive"],
            key=lambda b: _composite_arm_score(arm_summaries[b]),
            reverse=True,
        )
    best_scratch_idx = scratch_ranked[0]
    scratch_gates_passed = False
    for cand_b in scratch_ranked:
        if cand_b == win_idx and winner_gates_passed:
            best_scratch_idx = cand_b
            scratch_gates_passed = True
            break
        g19 = verify_all_v2_gates_fast(
            arm_cfgs[cand_b], connectomes=conns, max_workers=6, fast_fail=True,
            check_dn4_eff_blank=False, check_tonic=False, init_state=arm_states[cand_b],
            pool_dir=pool_dir, streams_dir=STREAMS_S28_DIR,
        )
        gv7 = verify_optic_v7_brain_gates(
            arm_cfgs[cand_b], connectomes=conns, fast_conn=fconn, init_state=arm_states[cand_b], pool_dir=pool_dir
        )
        if g19.get("all_19_gates_passed") and gv7.get("passed"):
            best_scratch_idx = cand_b
            scratch_gates_passed = True
            break
    gates_passed = bool(winner_gates_passed and scratch_gates_passed)

    win_spec = arm_specs[win_idx]
    win_state = arm_states[win_idx]
    win_cfg = arm_cfgs[win_idx]
    save_trained_weights_npz(scratch_dir / "stage_c_winner.npz", {seed: win_state})
    save_trained_weights_npz(scratch_dir / "stage_c_best_scratch.npz", {seed: arm_states[best_scratch_idx]})

    for b in ranked_eligible[:8]:
        ov_b = arm_summaries[b]["overall"]
        mb_b = mb_checks[b]
        print(
            f"  [Stage C] {arm_specs[b]['name']:22s} ({arm_specs[b]['init_weights']:6s}): "
            f"acc={ov_b['combined_lazer_acc']*100:5.2f}% miss={ov_b['miss_rate']*100:5.2f}% "
            f"ex={ov_b['exact_keys']*100:5.2f}% 300+={ov_b['share_300_plus']*100:5.2f}% "
            f"cmb_pk={ov_b['max_combo_peak']:4d} conc={(ov_b['concurrent_ln_retention'] or 0)*100:4.1f}% "
            f"dNv=+{mb_b['d_nv_acc']*100:.1f}pp dAb=+{mb_b['d_ab_acc']*100:.1f}pp",
            flush=True,
        )
    sc_ov = arm_summaries[best_scratch_idx]["overall"]
    sc_mb = mb_checks[best_scratch_idx]
    print(
        f"  [Stage C Best From-Scratch] {arm_specs[best_scratch_idx]['name']}: "
        f"acc={sc_ov['combined_lazer_acc']*100:5.2f}% miss={sc_ov['miss_rate']*100:5.2f}% "
        f"ex={sc_ov['exact_keys']*100:5.2f}% cmb_pk={sc_ov['max_combo_peak']:4d} "
        f"dNv=+{sc_mb['d_nv_acc']*100:.1f}pp dAb=+{sc_mb['d_ab_acc']*100:.1f}pp",
        flush=True,
    )

    arm_rows = [
        dict(
            name=arm_specs[b]["name"],
            label=arm_specs[b]["label"],
            cfg_name=arm_specs[b]["cfg_name"],
            init_weights=arm_specs[b]["init_weights"],
            n_passes=len(arm_specs[b]["schedule"]),
            cfg_overrides=arm_specs[b]["cfg_overrides"],
            mb_necessity_s28=mb_checks[b],
            multispeed=arm_summaries[b],
            composite_score=round(_composite_arm_score(arm_summaries[b]), 6),
        )
        for b in range(n_arms)
    ]

    out = dict(
        stage="C",
        wall_s=round(time.perf_counter() - t0, 2),
        sweep_wall_s=sweep_wall_s,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        winning_idx=win_idx,
        winning_arm=win_spec["name"],
        winning_spec=win_spec,
        winning_cfg=win_cfg,
        winning_mb_s28=mb_checks[win_idx],
        winning_multispeed=arm_summaries[win_idx],
        winning_logs=arm_logs[win_idx],
        winner_gates_passed=winner_gates_passed,
        scratch_gates_passed=scratch_gates_passed,
        gates_passed=gates_passed,
        best_scratch_idx=best_scratch_idx,
        best_scratch_arm=arm_specs[best_scratch_idx]["name"],
        best_scratch_cfg=arm_cfgs[best_scratch_idx],
        best_scratch_mb_s28=mb_checks[best_scratch_idx],
        best_scratch_multispeed=arm_summaries[best_scratch_idx],
        best_scratch_composite_score=round(_composite_arm_score(arm_summaries[best_scratch_idx]), 6),
        arms=arm_rows,
        arm_specs=arm_specs,
    )
    write(scratch_dir / "stage_c.json", out)
    if not winner_gates_passed:
        raise RuntimeError(
            "Stage C gate failure: no candidate arm passed 19/19 + Optic-v7 gates "
            f"(gates_passed=False; saved diagnostics to {scratch_dir / 'stage_c.json'})."
        )
    return out


# ---------------------------------------------------------------------------
# 4. Stage D: Comprehensive Evaluation (7x4 Anchor, Blind S=22/27, Unseen, MB, Parity)
# ---------------------------------------------------------------------------

def run_stage_d(
    *,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Run Stage D comprehensive evaluation: 7x4 anchors, blind S=22/27, ONCE-only unseen, MB necessity & parity."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = json.loads((scratch_dir / "stage_c.json").read_text(encoding="utf8"))

    win_arm = sc["winning_arm"]
    win_cfg = dict(sc["winning_cfg"])
    win_spec = sc["winning_spec"]
    win_logs = sc["winning_logs"]
    win_state = load_trained_weights_npz(scratch_dir / "stage_c_winner.npz", seed=seed)
    max_chunk_replay_s = float(sc["max_chunk_replay_s"])

    weights_path = save_trained_weights_npz(out_dir / "pinnacle_v8_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=True)

    print("[Stage D 1/4] Verifying 19/19 biophysical gates, Optic-v7 0/0/0 & tonic7 gates, & CPU/GPU parity...", flush=True)
    gates_report = verify_challenger_v7_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg, pool_dir=pool_dir, bank=bank
    )
    if not gates_report["passed"]:
        raise RuntimeError(f"Winner biophysical gate/parity failure: {gates_report}")

    print("[Stage D 2/4] Running 7-Map S=28 MB Necessity Controls (Naive vs MB-Ablated vs Trained Winner)...", flush=True)
    cfg_ablated = dict(win_cfg, kc_syn_scale=0.0)
    mb_evals = dict(trained=[], naive=[], mb_ablated=[])
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        enc28 = bank.pool_streams[(slug, 28.0)]
        v7_28 = v7_cache[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        dn4_eff, t4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc28, v7_28, win_cfg)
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
            mb_evals[k_nm].append(_score_episode_challenger(chart, r_i, lead, 28.0, include_rotated=True))

    mb_necessity_s28 = {}
    for k_nm, evs in mb_evals.items():
        sm = _summarize_pool_evals(evs)
        dts = [e["trained"]["precision"]["mean_dt_ms"] for e in evs if e["trained"]["precision"]["mean_dt_ms"] is not None]
        sm["mean_dt_ms"] = round(float(np.mean(dts)), 2) if dts else None
        sm["mean_hold_ms"] = round(float(np.mean([e["trained"]["mean_hold_ms"] for e in evs])), 2)
        sm.update(_aggregate_combo_ln_from_evals(evs))
        mb_necessity_s28[k_nm] = sm

    print("[Stage D 3/4] Evaluating 7-Map x 4-Anchor-Speed (20, 25, 28, 30) + visual_off + blind S=22, 27...", flush=True)
    win_by_speed, win_vo_by_speed, win_autopsy_by_speed, mr1 = _eval_single_brain_multispeed_v7(
        bank, v7_cache, win_state, win_cfg, include_visual_off=True
    )
    max_chunk_replay_s = max(max_chunk_replay_s, mr1)
    winner_ms = _summarize_multispeed_challenger(win_by_speed, win_vo_by_speed)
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
        interp_controls[slug] = _eval_chart_speed_ladder_v7(
            slug, chart_map[slug], INTERP_SPEEDS, win_state, win_cfg, gpu2, audio_seed=9401 + idx_i
        )

    print("[Stage D 4/4] Evaluating untouched unseen_human_pick.osu ONCE across S=20..30...", flush=True)
    unseen_chart = parse_osu_4k(unseen_path)
    unseen_speed_ladder = _eval_chart_speed_ladder_v7(
        "unseen_human_pick", unseen_chart, UNSEEN_SPEED_LADDER, win_state, win_cfg, gpu2, audio_seed=9601
    )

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
            p_ev_clean = _strip_private_eval_arrays(p_ev)
            p_vo_clean = None
            if p_vo is not None:
                p_vo_clean = dict(p_vo)
                p_vo_clean.pop("_tail_errors_ms", None)
                p_vo_clean.pop("_tap_holds_ms", None)
            by_spd_detail[sk] = dict(scroll_speed=float(spd), post=dict(p_ev_clean, visual_off=p_vo_clean, autopsy=p_au))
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
        sm4.update(_aggregate_combo_ln_from_evals(evs_4))
        j_sum4 = np.asarray(sm4["judgment_counts"], dtype=np.int64)
        sm4["share_300_plus"] = round(float((j_sum4[0] + j_sum4[1]) / max(int(j_sum4.sum()), 1)), 6)
        au4 = _aggregate_autopsies_v5(aus_4)
        if sm4["miss_rate"] <= 0.05:
            sub5_maps.append(slug)

        n_frames_28 = int(bank.pool_streams[(slug, 28.0)]["frames"])
        map_rows.append(
            dict(
                slug=slug,
                stars=star,
                title=chart.title,
                version=chart.version,
                bpm=round(chart.bpm, 2),
                frames=n_frames_28,
                duration_s=round(n_frames_28 * 0.005, 2),
                notes=len(chart.notes),
                taps=n_taps,
                lns=n_lns,
                speeds=by_spd_detail,
                four_speed_mean=sm4,
                autopsy_4spd=au4,
            )
        )

    out = dict(
        stage="D",
        wall_s=round(time.perf_counter() - t0, 2),
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        winning_arm=win_arm,
        winning_init_weights=win_spec.get("init_weights", "phase7"),
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        sub5_miss_maps=sub5_maps,
        biophysical_gates=gates_report,
        mb_necessity_s28=mb_necessity_s28,
        winner_multispeed=winner_ms,
        winner_autopsy_4spd=winner_autopsy_4spd,
        winner_autopsy_by_speed=autopsy_by_speed,
        maps=map_rows,
        winning_practice_logs=win_logs,
        interp_controls=interp_controls,
        unseen_speed_ladder=unseen_speed_ladder,
    )
    write(scratch_dir / "stage_d.json", out)
    return out


# ---------------------------------------------------------------------------
# 5. Stage E: Focused 2-Map MANC v1.2.3 (1,394 Neurons) + 3D MuJoCo Benchmark
# ---------------------------------------------------------------------------

def render_readme(summary: dict[str, Any]) -> str:
    gate = summary["biophysical_gates"]
    mb_ctrl = summary["mb_necessity_s28"]
    post_ms = summary["winner_multispeed"]
    p_ov = post_ms["overall"]
    prior_v7 = summary["prior_v7_overall"]
    prior_v7_s28 = summary["prior_v7_s28"]
    wc = summary["winning_cfg"]
    sc_arm = summary["best_scratch_arm"]
    sc_ov = summary["best_scratch_multispeed"]["overall"]
    sc_mb = summary["best_scratch_mb_s28"]
    fw = summary["flywire_fafb_v783_dn_synapses"]

    lines = [
        "# Phase 8: Connectome Pinnacle Campaign (`osu-pinnacle-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](pinnacle_v8_20_30_weights.npz) · [Implementation](../../synapses/osu_pinnacle.py) · [Tests](../../tests/test_osu_pinnacle.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* Optic Lobe v7 (`BoxEye` 4-strip `T4/T5 -> VS` + `L1/Mi1` + `LC10` + `L2 OFF`) + `423-KC -> 17-MBON` Mushroom Body + **FlyWire FAFB v783 multi-synapse convergent DN background** (`bg_inh_hz={wc['bg_inh_hz']}`, `g_bg_inh_ns={wc['g_bg_inh_ns']}`, `bg_exc_hz={wc['bg_exc_hz']}`, `g_bg_exc_ns={wc['g_bg_exc_ns']}`) + ***Drosophila* `slowpoke` BK fast `K_Ca` DN AHP** (`tau_ahp_dn_ms={wc['tau_ahp_dn_ms']}ms`, `dg_ahp_dn_ns={wc['dg_ahp_dn_ns']}nS`, `tau_dn_ad_s={wc['tau_dn_ad_s']}s`) + `MANC v1.2.3` (`1,394` neurons) 3D MuJoCo across all 7 real 4K `.osu` maps (`{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`).",
        "",
        "## 1. FlyWire FAFB v783 DN Incoming Synapse Table",
        "",
        f"Queried directly from `{fw['source']}`:",
        "",
        "| Descending Neuron | INH Neurons (GABA+GLUT) | INH Synapses | EXC Neurons (ACH) | EXC Synapses |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in fw["per_dn"]:
        lines.append(
            f"| `{row['dn']}` | {row['inh_neurons']} | {row['inh_synapses']:,} | {row['exc_neurons']} | {row['exc_synapses']:,} |"
        )
    lines.extend([
        f"| **Mean per DN** | **{fw['mean_inh_neurons']}** (`1,500–2,000 Hz` @ `15–20 Hz`, `0.058 nS` IPSC — Gouwens & Wilson 2009) | — | **{fw['mean_exc_neurons']}** (`2,000 Hz × 0.0065 nS`) | — |",
        "",
        f"Preserves exact Phase 7 mean inhibition (`{fw['preserved_mean_inh_ns']} nS`) & mean excitation (`{fw['preserved_mean_exc_ns']} nS`) while eliminating unbiological low-rate `CV = 50%` shot noise.",
        "",
        "## 2. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Arm (`{summary['winning_arm']}`, init=`{summary['winning_init_weights']}`)**: `bg_inh_hz={wc['bg_inh_hz']}`, `g_bg_inh_ns={wc['g_bg_inh_ns']}`, `bg_exc_hz={wc['bg_exc_hz']}`, `g_bg_exc_ns={wc['g_bg_exc_ns']}`, `tau_ahp_dn_ms={wc['tau_ahp_dn_ms']}`, `dg_ahp_dn_ns={wc['dg_ahp_dn_ns']}`, `tau_dn_ad_s={wc['tau_dn_ad_s']}`, `g_l2_off_ext_ns={wc['g_l2_off_ext_ns']}`, `g_lc10_vnc_sustain={wc['g_lc10_vnc_sustain']}`, `g_lal_to_dn3_ns={wc['g_lal_to_dn3_ns']}`.",
        f"- **Best From-Scratch (`w = None`) Arm (`{sc_arm}`)**: 4-speed Acc **`{sc_ov['combined_lazer_acc']*100:.2f}%`**, Miss **`{sc_ov['miss_rate']*100:.2f}%`** (`{sc_ov['total_misses']:,}`), Exact **`{sc_ov['exact_keys']*100:.2f}%`**, Peak Combo **`{sc_ov['max_combo_peak']:,}`**, `S=28` MB Necessity `dNv=+{sc_mb['d_nv_acc']*100:.1f} pp`, `dAb=+{sc_mb['d_ab_acc']*100:.1f} pp`.",
        f"- **`verify_all_v2_gates_fast`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **Optic-Lobe v7 Blank/Steady/Ramp Gate**: `passed={gate['dn4_eff_gate']['passed']}` (blank=`{gate['dn4_eff_gate']['blank_presses']}`, steady=`{gate['dn4_eff_gate']['steady_ge05s_presses']}`, ramp=`{gate['dn4_eff_gate']['ramp_ge05s_presses']}`).",
        f"- **Optic-Lobe v7 `tonic4_signed` Gate (`04_cc_omega`)**: `passed={gate['tonic_gate']['passed']}`, hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`** (`ln_tail_median={gate['tonic_gate']['omega_with_tonic']['ln_tail_median_ms']} ms`).",
        f"- **Shared-VRAM GPU vs Fast CPU Parity**: `05_fd_another` `{gate['cuda_vs_cpu_parity']['05_fd_another']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['05_fd_another']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['05_fd_another']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
        "",
        "### Mushroom Body (`423-KC -> 17-MBON`) Necessity Controls (`7-Map S = 28`)",
        "",
        "| Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | `mean_dt` | Delta Acc vs Winner |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    def _fmt_signed_ms(v: float | None, decimals: int = 2) -> str:
        return "—" if v is None else f"{float(v):+.{decimals}f} ms"

    def _fmt_plain_ms(v: float | None, decimals: int = 1) -> str:
        return "—" if v is None else f"{float(v):.{decimals}f} ms"

    tr28 = mb_ctrl["trained"]
    nv28 = mb_ctrl["naive"]
    ab28 = mb_ctrl["mb_ablated"]
    for lbl, row in (("Naive (`w = None`)", nv28), ("MB-Ablated (`kc_syn_scale = 0.0`)", ab28), ("**Trained Winner**", tr28)):
        d_acc = (row["combined_lazer_acc"] - tr28["combined_lazer_acc"]) * 100.0
        lines.append(
            f"| {lbl} | {row['miss_rate']*100:.2f}% ({row['total_misses']:,}) | "
            f"**{row['combined_lazer_acc']*100:.2f}%** | {row['exact_keys']*100:.2f}% | "
            f"{row['downs_per_note']:.2f} | {_fmt_signed_ms(row.get('mean_dt_ms'), 2)} | {d_acc:+.2f} pp |"
        )

    lines.extend([
        "",
        "## 3. Phase 7 vs. Phase 8 (`osu-pinnacle-001`) Scoreboard",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | LN Cov | `LN Tail Med` | `Conc LN` | `Tap Hold` | `Peak Combo` | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Phase 7 (`S=28`) | {prior_v7_s28['miss_rate']*100:.2f}% ({prior_v7_s28['total_misses']:,}) | {prior_v7_s28['combined_lazer_acc']*100:.2f}% | {prior_v7_s28['exact_keys']*100:.2f}% | {prior_v7_s28['share_300_plus']*100:.2f}% | {_fmt_pct(prior_v7_s28.get('ln_hold_coverage'))} | {_fmt_signed_ms(prior_v7_s28.get('ln_tail_median_ms'), 1)} | {_fmt_pct(prior_v7_s28.get('concurrent_ln_retention'))} | {_fmt_plain_ms(prior_v7_s28.get('tap_median_hold_ms'), 1)} | {prior_v7_s28['max_combo_peak']:,} | {prior_v7_s28['downs_per_note']:.2f} | {_fmt_signed_ms(prior_v7_s28.get('mean_dt_ms'), 2)} | {prior_v7_s28['rotated_lazer_acc']*100:.2f}% | {prior_v7_s28['visual_off_lazer_acc']*100:.2f}% |",
        f"| Phase 7 (4-Speed Mean) | {prior_v7['miss_rate']*100:.2f}% ({prior_v7['total_misses']:,}) | {prior_v7['combined_lazer_acc']*100:.2f}% | {prior_v7['exact_keys']*100:.2f}% | {prior_v7['share_300_plus']*100:.2f}% | {_fmt_pct(prior_v7.get('ln_hold_coverage'))} | {_fmt_signed_ms(prior_v7.get('ln_tail_median_ms'), 1)} | {_fmt_pct(prior_v7.get('concurrent_ln_retention'))} | {_fmt_plain_ms(prior_v7.get('tap_median_hold_ms'), 1)} | {prior_v7['max_combo_peak']:,} | {prior_v7['downs_per_note']:.2f} | {_fmt_signed_ms(prior_v7.get('mean_dt_ms'), 2)} | {prior_v7['rotated_lazer_acc']*100:.2f}% | {prior_v7['visual_off_lazer_acc']*100:.2f}% |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **Phase 8 (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm.get('ln_hold_coverage'))} | "
            f"{_fmt_signed_ms(pm.get('ln_tail_median_ms'), 1)} | {_fmt_pct(pm.get('concurrent_ln_retention'))} | "
            f"{_fmt_plain_ms(pm.get('tap_median_hold_ms'), 1)} | {pm['max_combo_peak']:,} | "
            f"{pm['downs_per_note']:.2f} | {_fmt_signed_ms(pm.get('mean_dt_ms'), 2)} | "
            f"{pm['rotated_lazer_acc']*100:.2f}% | {pm['visual_off_lazer_acc']*100:.2f}% |"
        )
    lines.append(
        f"| **Phase 8 (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | "
        f"**{p_ov['share_300_plus']*100:.2f}%** | **{_fmt_pct(p_ov.get('ln_hold_coverage'))}** | "
        f"**{_fmt_signed_ms(p_ov.get('ln_tail_median_ms'), 1)}** | **{_fmt_pct(p_ov.get('concurrent_ln_retention'))}** | "
        f"**{_fmt_plain_ms(p_ov.get('tap_median_hold_ms'), 1)}** | **{p_ov['max_combo_peak']:,}** (mean {p_ov['max_combo_mean']:.0f}) | "
        f"**{p_ov['downs_per_note']:.2f}** | **{_fmt_signed_ms(p_ov.get('mean_dt_ms'), 2)}** | "
        f"{p_ov['rotated_lazer_acc']*100:.2f}% | {p_ov['visual_off_lazer_acc']*100:.2f}% |"
    )

    lines.extend([
        "",
        "## 4. Per-Map Breakdown (4-Speed Mean & `S = 28` Combo / Judgment Counts)",
        "",
        "| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | `S=28` Combo | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `4-Spd [300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `dn/n` |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        m28 = row["speeds"]["28"]["post"]["trained"]
        m4 = row["four_speed_mean"]
        jc = m4["judgment_counts"]
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
            f"{m28['miss_rate']*100:.2f}% ({m28['misses']:,}) | {m28['combined_lazer_acc']*100:.2f}% / {m28['exact_keys']*100:.2f}% | {m28['max_combo']:,} | "
            f"**{m4['miss_rate']*100:.2f}% ({m4['total_misses']:,})** | **{m4['combined_lazer_acc']*100:.2f}% / {m4['exact_keys']*100:.2f}%** | "
            f"`{jc}` | {_fmt_pct(m4['ln_hold_coverage'])} | {_fmt_pct(m4['concurrent_ln_retention'])} | {m4['downs_per_note']:.2f} |"
        )

    lines.extend([
        "",
        "## 5. Blind Speed Interpolation (`S = 22, 27`) & Unseen Chart (`unseen_human_pick.osu`, ONCE)",
        "",
        "| Map | Speed | **Winner Acc / Exact** | Miss Rate (`Misses`) | Max Combo | LN Cov | `LN Tail Med` | `Conc LN` | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            p = summary["interp_controls"][slug][sk]["post"]
            tr = p["trained"]
            mr_i = tr["misses"] / max(sum(tr["judgment_counts"]), 1)
            tmed = f"{tr['ln_tail_median_ms']:+.1f} ms" if tr["ln_tail_median_ms"] is not None else "—"
            lines.append(
                f"| `{slug}` | `S = {sk}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
                f"{mr_i*100:.2f}% ({tr['misses']:,}) | {tr['max_combo']:,} | {_fmt_pct(tr['ln_hold_coverage'])} | "
                f"{tmed} | {_fmt_pct(tr['concurrent_ln_retention'])} | {tr['downs_per_note']:.2f} | "
                f"{_fmt_signed_ms(tr['precision'].get('mean_dt_ms'), 2)} | {p['rotated']['combined_lazer_acc']*100:.2f}% | {p['visual_off']['combined_lazer_acc']*100:.2f}% |"
            )
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        p = summary["unseen_speed_ladder"][sk]["post"]
        tr = p["trained"]
        mr_u = tr["misses"] / max(sum(tr["judgment_counts"]), 1)
        tmed = f"{tr['ln_tail_median_ms']:+.1f} ms" if tr["ln_tail_median_ms"] is not None else "—"
        lines.append(
            f"| `unseen_human_pick` | `S = {sk}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{mr_u*100:.2f}% ({tr['misses']:,}) | {tr['max_combo']:,} | {_fmt_pct(tr['ln_hold_coverage'])} | "
            f"{tmed} | {_fmt_pct(tr['concurrent_ln_retention'])} | {tr['downs_per_note']:.2f} | "
            f"{tr['precision']['mean_dt_ms']:+.2f} ms | {p['rotated']['combined_lazer_acc']*100:.2f}% | {p['visual_off']['combined_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Focused 2-Map `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Benchmark",
        "",
        "| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Max Combo | `[300+, 300, 200, 100, 50, Miss]` | LN Cov | `Conc LN` | `LN Tail Med` | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in PINNACLE_MANC_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        tr = ev["trained"]
        rf = ev["ref_1d"]
        ro = ev["rotated"]
        tmed = f"{tr['ln_tail_median_ms']:+.1f} ms" if tr["ln_tail_median_ms"] is not None else "—"
        lines.append(
            f"| `{slug}` (`S = {int(round(spd))}`) | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{rf['combined_lazer_acc']*100:.2f}% | {ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"**{tr['max_combo']:,}** | `{tr['judgment_counts']}` | **{_fmt_pct(tr['ln_hold_coverage'])}** | **{_fmt_pct(tr['concurrent_ln_retention'])}** | "
            f"{tmed} | `{tr['peak_contact_n']:.2f} N` | `{tr['ms_per_sim_s']:.1f}` |"
        )

    lines.extend([
        "",
        "## 7. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_pinnacle --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_pinnacle.py -v",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_stage_e(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
    study_wall_s: float | None = None,
) -> dict[str, Any]:
    """Run Stage E focused 2-map `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo benchmark & write final artifacts."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    sa = json.loads((scratch_dir / "stage_a.json").read_text(encoding="utf8"))
    sb = json.loads((scratch_dir / "stage_b.json").read_text(encoding="utf8"))
    sc = json.loads((scratch_dir / "stage_c.json").read_text(encoding="utf8"))
    sd = json.loads((scratch_dir / "stage_d.json").read_text(encoding="utf8"))

    win_cfg = dict(sd["winning_cfg"])
    win_cfg["g_manc_lc10_hold_ns"] = 6.0
    win_cfg["g_manc_l2_off_ext_ns"] = 6.0
    win_state = load_trained_weights_npz(out_dir / "pinnacle_v8_20_30_weights.npz", seed=seed)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Stage E 1/3] Checking MANC 3D 0-blank-press gate (g=6.0 nS)...", flush=True)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    body_b = MancEmbodiedBody(
        conn=mconn, mode="tethered", readout_w=ro_sel,
        g_manc_lc10_hold_ns=6.0, g_manc_l2_off_ext_ns=6.0,
        tonic_hold_thresh=float(win_cfg["tonic_hold_thresh"]),
        tonic_ref=float(win_cfg.get("tonic_ref", 0.3538)),
    )
    z_dn = np.zeros((5, 4), dtype=np.int8)
    z_ton = np.zeros(4, dtype=np.float64)
    for _ in range(400):
        body_b.step_5ms(z_dn, tonic4_row=z_ton)
    manc_blank_presses = int(sum(len(d) for d in body_b.get_metrics()["downs"]))
    if manc_blank_presses != 0:
        raise RuntimeError(f"MANC blank gate failed: {manc_blank_presses} spontaneous presses")

    print("[Stage E 2/3] Running focused 2-map MANC 3D benchmark (g=6.0 nS) on 05_fd_another & 04_cc_omega...", flush=True)
    manc_tasks = [
        (slug, spd, win_state, win_cfg, str(pool_dir), str(OPTIC_V7_DIR))
        for slug, spd in PINNACLE_MANC_TARGETS
    ]
    with ProcessPoolExecutor(max_workers=2) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_challenger, manc_tasks))

    for slug, spd in PINNACLE_MANC_TARGETS:
        key = speed_tag(slug, spd)
        tr = manc_replays[key]["trained"]
        print(
            f"  [MANC 3D] {key}: acc={tr['combined_lazer_acc']*100:.2f}% exact={tr['exact_keys']*100:.2f}% "
            f"jc={tr['judgment_counts']} ln_cov={(tr['ln_hold_coverage'] or 0)*100:.1f}% "
            f"conc_ln={(tr['concurrent_ln_retention'] or 0)*100:.1f}% tail={tr['ln_tail_median_ms']}ms "
            f"combo={tr['max_combo']} misses={tr['misses']}",
            flush=True,
        )

    print("[Stage E 3/3] Writing final summary.json, study.json, README.md...", flush=True)
    prior_v7 = json.loads(PRIOR_V7_SUMMARY_JSON.read_text(encoding="utf8"))
    map_rows = sd["maps"]
    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    stage_e_wall_s = round(time.perf_counter() - t0, 2)
    total_wall = round(study_wall_s, 2) if study_wall_s is not None else round(
        float(sa["wall_s"]) + float(sb["wall_s"]) + float(sc["wall_s"]) + float(sd["wall_s"]) + stage_e_wall_s, 2
    )

    summary = dict(
        study="osu-pinnacle-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        manc_targets=[[s, float(spd)] for s, spd in PINNACLE_MANC_TARGETS],
        engine="Level5V2SharedStreamGPU",
        optic_lobe="BoxEye4StripOpticV7",
        chunk_frames=1000,
        max_chunk_replay_s=sd["max_chunk_replay_s"],
        kc_substeps_per_ms=1,
        flywire_fafb_v783_dn_synapses=FLYWIRE_FAFB_V783_DN_SYNAPSES,
        winning_arm=sd["winning_arm"],
        winning_init_weights=sd["winning_init_weights"],
        winning_cfg=win_cfg,
        winning_optic_v8_cfg=extract_optic_v8_cfg(win_cfg),
        best_scratch_arm=sc["best_scratch_arm"],
        best_scratch_cfg=sc["best_scratch_cfg"],
        best_scratch_mb_s28=sc["best_scratch_mb_s28"],
        best_scratch_multispeed=sc["best_scratch_multispeed"],
        best_scratch_composite_score=sc["best_scratch_composite_score"],
        weights_npz=sd["weights_npz"],
        weights_sha256=sd["weights_sha256"],
        weights_bytes=sd["weights_bytes"],
        stage_e_wall_s=stage_e_wall_s,
        total_wall_s=total_wall,
        total_notes_per_speed=int(total_notes_per_speed),
        total_judged_per_speed=int(total_judged_per_speed),
        total_judged_4speed=int(total_judged_per_speed * len(ANCHOR_SPEEDS)),
        sub5_miss_maps=sd["sub5_miss_maps"],
        biophysical_gates=sd["biophysical_gates"],
        mb_necessity_s28=sd["mb_necessity_s28"],
        prior_v7_overall=prior_v7["winner_multispeed"]["overall"],
        prior_v7_s28=prior_v7["winner_multispeed"]["per_speed"]["28"],
        prior_v7_manc_3d={
            k: prior_v7["manc_3d_replays"][k]
            for k in ("05_fd_another_s28", "04_cc_omega_s28")
            if k in prior_v7.get("manc_3d_replays", {})
        },
        winner_multispeed=sd["winner_multispeed"],
        winner_autopsy_4spd=sd["winner_autopsy_4spd"],
        winner_autopsy_by_speed=sd["winner_autopsy_by_speed"],
        stage_a_top6=sa["top6"],
        stage_a_rows=sa["ranked"],
        stage_b_passing=sb["passing"],
        stage_c_arms=sc["arms"],
        maps=map_rows,
        winning_practice_logs=sd["winning_practice_logs"],
        interp_controls=sd["interp_controls"],
        unseen_speed_ladder=sd["unseen_speed_ladder"],
        manc_blank_presses=manc_blank_presses,
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-pinnacle-001",
            git=_safe_git_rev(),
            anchor_speeds=list(ANCHOR_SPEEDS),
            interp_speeds=list(INTERP_SPEEDS),
            unseen_speed_ladder=list(UNSEEN_SPEED_LADDER),
            manc_targets=[[s, float(spd)] for s, spd in PINNACLE_MANC_TARGETS],
            engine="Level5V2SharedStreamGPU",
            optic_lobe="BoxEye4StripOpticV7",
            chunk_frames=1000,
            max_chunk_replay_s=sd["max_chunk_replay_s"],
            kc_substeps_per_ms=1,
            flywire_fafb_v783_dn_synapses=FLYWIRE_FAFB_V783_DN_SYNAPSES,
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            pool_maps=[dict(slug=s, filename=f, stars=st) for s, f, st in USER_POOL_MAPS],
            stage_a_specs=STAGE_A_SPECS,
            stage_c_arm_specs=sc["arm_specs"],
            winning_arm=sd["winning_arm"],
            winning_cfg=win_cfg,
            winning_optic_v8_cfg=extract_optic_v8_cfg(win_cfg),
            best_scratch_arm=sc["best_scratch_arm"],
            connectomes=dict(
                unified_npz=str(CONNECTOME_NPZ),
                dan_npz=str(DAN_NPZ),
                cx_npz=str(CX_CONNECTOME_NPZ),
                manc_npz=str(MANC_CONNECTOME_NPZ),
            ),
            weights_npz=sd["weights_npz"],
            weights_sha256=sd["weights_sha256"],
            wall_s=summary["total_wall_s"],
        ),
    )
    (out_dir / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Osu!mania Phase 8 Connectome Pinnacle Campaign")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (B=32 FlyWire background + BK-AHP sweep)")
    parser.add_argument("--stage-b", action="store_true", help="Run Stage B (parallel 19/19 + Optic-v7 gates on Top 6)")
    parser.add_argument("--stage-c", action="store_true", help="Run Stage C (B=32 multi-speed S=20,25,28,30 training)")
    parser.add_argument("--stage-d", action="store_true", help="Run Stage D (Comprehensive 7x4, blind, unseen, MB, parity)")
    parser.add_argument("--stage-e", action="store_true", help="Run Stage E (Focused 2-map MANC 3D & final export)")
    parser.add_argument("--resume-c", action="store_true", help="Resume Stages C -> D -> E from saved Stage A/B")
    parser.add_argument("--run-study", action="store_true", help="Run Stages A -> B -> C -> D -> E end-to-end")
    args = parser.parse_args(argv)

    if args.run_study:
        t_all = time.perf_counter()
        print("[Phase 8] Loading 7x4 OsuGpuStreamBank into VRAM ONCE...", flush=True)
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        bank = _ensure_shared_bank(None, pool_dir=POOL_DIR, conns=conns, fconn=fconn, seed=7201)
        print(f"[Phase 8] OsuGpuStreamBank loaded in {bank.init_wall_s:.2f}s ({bank.vram_bytes/1e9:.2f} GB VRAM)", flush=True)

        run_stage_a(bank=bank)
        run_stage_b()
        run_stage_c(bank=bank)
        run_stage_d(bank=bank)
        del bank
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res = run_stage_e(study_wall_s=time.perf_counter() - t_all)
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "winning_arm": res["winning_arm"],
            "best_scratch_arm": res["best_scratch_arm"],
            "overall": res["winner_multispeed"]["overall"],
            "manc_3d": {k: {
                "acc": v["trained"]["combined_lazer_acc"],
                "exact": v["trained"]["exact_keys"],
                "ln_cov": v["trained"]["ln_hold_coverage"],
                "conc_ln": v["trained"]["concurrent_ln_retention"],
                "max_combo": v["trained"]["max_combo"],
                "judgment_counts": v["trained"]["judgment_counts"],
            } for k, v in res["manc_3d_replays"].items()},
        }, indent=2))
        return 0
    if args.resume_c:
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        bank = _ensure_shared_bank(None, pool_dir=POOL_DIR, conns=conns, fconn=fconn, seed=7201)
        run_stage_c(bank=bank)
        run_stage_d(bank=bank)
        del bank
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res = run_stage_e()
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "winning_arm": res["winning_arm"],
            "best_scratch_arm": res["best_scratch_arm"],
            "overall": res["winner_multispeed"]["overall"],
            "manc_3d": {k: {
                "acc": v["trained"]["combined_lazer_acc"],
                "exact": v["trained"]["exact_keys"],
                "ln_cov": v["trained"]["ln_hold_coverage"],
                "conc_ln": v["trained"]["concurrent_ln_retention"],
                "max_combo": v["trained"]["max_combo"],
                "judgment_counts": v["trained"]["judgment_counts"],
            } for k, v in res["manc_3d_replays"].items()},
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
        print(json.dumps({"winning_arm": res["winning_arm"], "best_scratch_arm": res["best_scratch_arm"], "overall": res["winning_multispeed"]["overall"]}, indent=2))
        return 0
    if args.stage_d:
        res = run_stage_d()
        print(json.dumps({"winning_arm": res["winning_arm"], "overall": res["winner_multispeed"]["overall"]}, indent=2))
        return 0
    if args.stage_e:
        res = run_stage_e()
        print(json.dumps({"study": res["study"], "winning_arm": res["winning_arm"], "manc_3d_keys": list(res["manc_3d_replays"].keys())}, indent=2))
        return 0

    parser.error("Specify --stage-a/b/c/d/e or --run-study")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
