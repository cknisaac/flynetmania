"""Phase 6B Accuracy & `300+` Ceiling Polish Campaign (`osu-accuracy-limit-001`).

100% pixels-only, strictly causal *Drosophila* optic-lobe + Mushroom Body + VNC
precision polish building strictly on Phase 6A's winning miss-limit brain
(`results/osu-miss-limit-001/miss_limit_20_30_weights.npz` & `MISS_LIMIT_CFG` in
`synapses/osu_miss_limit.py`), powered by Fast Trainer v3 (`Level5V2SharedStreamGPU`,
`OsuGpuStreamBank`, Numba `@njit` lamina filters, `batch_rest_consolidation`, and
parallel `verify_candidates_parallel`):

  1. **Target #1 — Turn `200` LN Tails into `300+ / 300` & Recover LN Coverage (`55.2%` -> `68-78%+`)**:
     Calibrates `(off_gain, tau_off_ms, tau_fall_ms, tau_rise_ms, tonic_hold_thresh,
     g_lc10_dn_ns, g_lc10_vnc_sustain)` around the measured `+76..+84 ms` VNC release
     lag so LN tails release right inside `+-23.25 ms (300+) / +-56.25 ms (300)`
     without re-introducing `S = 20` `same_still_held` tap stretching.
  2. **Target #2 — Center Tap Timing (`mean_dt: -16.2 ms -> 0 +- 5 ms`) & Cut `early_stolen`**:
     Sweeps `dn4_w` in `[0.00, 0.005, 0.01]` + `tau_mi1_ms` (`10.0-14.5 ms`) +
     `g_vis_dn_ns` / `g_mbon_base_ns` / `g_bg_inh_ns` / `k_inh` / `cost` refinement
     so `dn/n` tightens (`1.29 -> ~1.05-1.22`), `mean_dt_ms` centers near `0 ms`, and
     `early_stolen` drops further.
  3. **Target #3 — Strict `300+ / 300`-Focused Multi-Speed Shaping Polish (`B = 32`)**:
     Trains 32 arms concurrently (24 warm-start from `miss_limit_20_30_weights.npz` +
     8 from-scratch controls) using strict OD9 `300+ / 300`-weighted utilities
     (`PREC_U6_A`, `PREC_U6_B`), gentle rates (`1.5-4.5`), gentle `omission_drive`
     (`0.28-0.45`), and `120 s` `batch_rest_consolidation`, maximizing 4-speed OD9
     Accuracy + `300+/300` + Exact Keys subject to the hard miss-lock guardrail
     (`4-speed miss_rate <= 14.56%`, ideally `< 14.06%`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_fast_engine import (
    OD9_UTILITY_6,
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
from .osu_mi1_bandpass_goal import DENSE_PRIORITY_SLUGS
from .osu_miss_limit import (
    LIMIT_STAGE1_U6,
    LIMIT_STAGE1_W5,
    LIMIT_STAGE2_U6,
    LIMIT_STAGE2_W5,
    MISS_LIMIT_CFG,
    OUT_DIR as PRIOR_MISS_LIMIT_OUT_DIR,
    WEIGHTS_OUT_NPZ as PRIOR_MISS_LIMIT_WEIGHTS_NPZ,
    _ensure_shared_bank,
    _eval_chart_speed_ladder_fast,
    _eval_mb_necessity_s28_fast,
    _eval_single_brain_multispeed_fast,
    build_miss_limit_cfg,
    get_dn4_eff_fast,
    get_tonic4_eff_fast,
)
from .osu_miss_reduction import _summarize_pool_evals
from .osu_precision_push import (
    _score_episode_precision,
    _summarize_multispeed_precision,
)
from .osu_sub10_miss_goal import (
    _aggregate_autopsies_v5,
    _attach_mean_hold_ms,
    _worker_manc_3d_sub10,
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
# Constants, Paths, Precision Utilities & Locked Config Defaults
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-accuracy-limit-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "accuracy_limit_20_30_weights.npz"
PRIOR_MISS_LIMIT_SUMMARY_JSON = PRIOR_MISS_LIMIT_OUT_DIR / "summary.json"
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\spaceseal\.gemini\antigravity\brain\e7e65cf1-8055-4153-9c7b-3a96f7488ca1\scratch"
)

# Hard Miss-Lock Guardrail: <= +0.50 pp vs Phase 6A's 14.06% (0.14063)
MISS_LOCK_MAX_RATE: float = 0.1456
PHASE6A_MISS_RATE: float = 0.14063

# Strictly OD9-bounded windows & strict 300+ / 300-weighted precision utilities
PREC_W5_OD9: tuple[float, ...] = tuple(float(x) for x in OD9_WINDOWS[:5])  # (15.5, 37.5, 70.5, 100.5, 124.5)
PREC_W5_TIGHT: tuple[float, ...] = (15.5, 35.0, 65.0, 95.0, 120.0)
PREC_W5_BRIDGE: tuple[float, ...] = (16.5, 38.5, 70.0, 96.0, 118.0)

PREC_U6_BRIDGE: tuple[float, ...] = (1.0, 0.90, 0.55, 0.20, -0.05, -1.0)
PREC_U6_A: tuple[float, ...] = (1.0, 0.90, 0.35, 0.05, -0.25, -1.0)
PREC_U6_B: tuple[float, ...] = (1.0, 0.85, 0.25, 0.00, -0.35, -1.0)

# Complete ALL-7-MAP MANC v1.2.3 (1,394 neurons) + 3D MuJoCo replay targets
ACCURACY_MANC_TARGETS: tuple[tuple[str, float], ...] = (
    ("01_aiae_nm", 20.0),
    ("01_aiae_nm", 25.0),
    ("01_aiae_nm", 30.0),
    ("01_aiae_nm", 28.0),
    ("02_fd_normal", 28.0),
    ("03_aiae_hd", 28.0),
    ("04_cc_omega", 25.0),
    ("04_cc_omega", 28.0),
    ("05_fd_another", 28.0),
    ("06_cc_insane", 28.0),
    ("07_planet_shaper", 28.0),
)

LN_FOCUS_SLUGS: tuple[str, ...] = (
    "03_aiae_hd",
    "04_cc_omega",
    "06_cc_insane",
    "07_planet_shaper",
)

# Locked Phase 6B winning config matching Stage C winner `c2_nv14_uB` (`b10_tr28_tf25_og22_to9_vs16`)
ACCURACY_LIMIT_PATCH: dict = {
    "dn4_w": 0.01,
    "l1_w": 0.132,
    "tau_mi1_ms": 13.0,
    "tau_rise_ms": 28.0,
    "tau_fall_ms": 2.5,
    "off_gain": 2.2,
    "tau_off_ms": 9.0,
    "tonic_hold_thresh": 0.33,
    "g_lc10_dn_ns": 0.3,
    "g_lc10_vnc_sustain": 0.16,
    "homeo_rate": 0.0011,
    "ltm_anchor_rate": 0.024,
}


def build_accuracy_limit_cfg(patch: dict | None = None, **overrides) -> dict:
    """Build a biophysical config on top of Phase 6A's `MISS_LIMIT_CFG` with Phase 6B patch."""
    cfg = build_miss_limit_cfg(ACCURACY_LIMIT_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


ACCURACY_LIMIT_CFG: dict = build_accuracy_limit_cfg()


# ---------------------------------------------------------------------------
# Stage A: Phase 6A LN-Tail Diagnostic + B = 32 Shared-VRAM Precision Sweep
# ---------------------------------------------------------------------------

_R_INH = 3.73 / 2.80
_SC_6A = [0.0045, 0.0049, 0.0078, 0.0033]
_SC_TIGHT = [0.0046, 0.0050, 0.0080, 0.0034]
_SC_BAL = [0.0048, 0.0051, 0.0081, 0.0035]


def _mb_patch(
    exc: float = 7.5,
    ab_exc: float = 5.1,
    base: float = 0.53,
    bgi: float = 0.58,
    k_inh: float = 15.0,
    cost: float = 0.016,
) -> dict:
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
    """Build 32 precision & LN-tail calibration configs around Phase 6A `MISS_LIMIT_CFG`."""
    specs: list[dict] = []

    # Group 1 (01..16): Target #1 LN-tail release & LN-coverage sweep
    # (name, tr, tf, og, to, th, lc_dn, lc_s, dw, lw, mi, gvis, gvpn, ahp, vad, sc, mb)
    g1 = [
        ("b01_tr26_tf25_og22_to8_vs18", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b02_tr26_tf25_og20_to8_vs20", 26.0, 2.5, 2.0, 8.0, 0.33, 0.4, 0.20, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b03_tr26_tf20_og24_to9_vs18", 26.0, 2.0, 2.4, 9.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b04_tr26_tf25_og24_to10_vs18", 26.0, 2.5, 2.4, 10.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b05_tr25_tf25_og22_to9_vs17", 25.0, 2.5, 2.2, 9.0, 0.33, 0.3, 0.17, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b06_tr24_tf25_og20_to8_vs18", 24.0, 2.5, 2.0, 8.0, 0.34, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b07_tr24_tf30_og18_to8_vs16", 24.0, 3.0, 1.8, 8.0, 0.34, 0.2, 0.16, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b08_tr28_tf25_og20_to8_vs18", 28.0, 2.5, 2.0, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b09_tr28_tf30_og18_to8_vs20", 28.0, 3.0, 1.8, 8.0, 0.33, 0.5, 0.20, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b10_tr28_tf25_og22_to9_vs16", 28.0, 2.5, 2.2, 9.0, 0.33, 0.3, 0.16, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b11_tr30_tf25_og20_to8_vs20", 30.0, 2.5, 2.0, 8.0, 0.33, 0.5, 0.20, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b12_tr30_tf30_og18_to8_vs22", 30.0, 3.0, 1.8, 8.0, 0.33, 0.6, 0.22, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b13_tr26_tf25_og22_to8_th32_vs16", 26.0, 2.5, 2.2, 8.0, 0.32, 0.3, 0.16, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b14_tr26_tf20_og26_to9_th32_vs16", 26.0, 2.0, 2.6, 9.0, 0.32, 0.3, 0.16, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b15_tr25_tf20_og24_to8_vs15", 25.0, 2.0, 2.4, 8.0, 0.33, 0.2, 0.15, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b16_tr26_tf30_og20_to10_vs22", 26.0, 3.0, 2.0, 10.0, 0.33, 0.6, 0.22, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
    ]

    # Group 2 (17..32): Target #2 Tap-Timing Centering + Anti-Steal + Combined LN+Tap Precision
    g2 = [
        ("b17_p14_d00_mi13", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.00, 0.134, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b18_p14_d005_mi13", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.005, 0.133, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b19_p14_d00_mi115", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.00, 0.142, 11.5, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b20_p14_d005_mi115", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.005, 0.140, 11.5, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b21_p14_d00_mi10_v72", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.00, 0.152, 10.0, 0.72, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b22_p14_d01_mi145", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.122, 14.5, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch()),
        ("b23_p14_v68_kc78", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.68, 1.54, 0.26, 0.030, _SC_6A, _mb_patch(7.8, 5.3, 0.53, 0.59, 15.5, 0.017)),
        ("b24_p14_v68_d00_kc78", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.00, 0.134, 13.0, 0.68, 1.54, 0.27, 0.031, _SC_6A, _mb_patch(7.8, 5.3, 0.52, 0.60, 16.0, 0.018)),
        ("b25_p14_mb52_bg60_k16", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_6A, _mb_patch(7.6, 5.2, 0.52, 0.60, 16.0, 0.018)),
        ("b26_p14_mb51_bg60_kc80", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.005, 0.133, 13.0, 0.68, 1.55, 0.28, 0.032, _SC_6A, _mb_patch(8.0, 5.4, 0.51, 0.60, 16.0, 0.018)),
        ("b27_p14_ahp28_vad32", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.70, 1.54, 0.28, 0.032, _SC_6A, _mb_patch(7.6, 5.2, 0.53, 0.58, 15.5, 0.017)),
        ("b28_p14_ahp24_vad28_kc78", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.01, 0.132, 13.0, 0.69, 1.55, 0.24, 0.028, _SC_6A, _mb_patch(7.8, 5.3, 0.52, 0.59, 16.0, 0.018)),
        ("b29_p14_scT_d005_kc78", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.005, 0.132, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_TIGHT, _mb_patch(7.8, 5.3, 0.52, 0.59, 16.0, 0.018)),
        ("b30_p14_scB_d00_kc80", 26.0, 2.5, 2.2, 8.0, 0.33, 0.4, 0.18, 0.00, 0.134, 13.0, 0.70, 1.54, 0.26, 0.030, _SC_BAL, _mb_patch(8.0, 5.4, 0.52, 0.60, 16.0, 0.018)),
        ("b31_tr26_vs20_d005_mi12_kc78", 26.0, 2.5, 2.0, 8.0, 0.33, 0.4, 0.20, 0.005, 0.138, 12.0, 0.70, 1.54, 0.27, 0.031, _SC_6A, _mb_patch(7.8, 5.3, 0.52, 0.59, 16.0, 0.018)),
        ("b32_tr25_vs18_d00_mi12_v72", 25.0, 2.5, 2.2, 9.0, 0.33, 0.4, 0.18, 0.00, 0.138, 12.0, 0.72, 1.53, 0.27, 0.031, _SC_6A, _mb_patch(7.7, 5.2, 0.52, 0.60, 16.0, 0.018)),
    ]

    for nm, tr, tf, og, to, th, lc_dn, lc_s, dw, lw, mi, gvis, gvpn, ahp, vad, sc, mb in g1 + g2:
        specs.append({
            "name": nm,
            "tau_rise_ms": tr,
            "tau_fall_ms": tf,
            "off_gain": og,
            "tau_off_ms": to,
            "tonic_hold_thresh": th,
            "g_lc10_dn_ns": lc_dn,
            "g_lc10_vnc_sustain": lc_s,
            "dn4_w": dw,
            "l1_w": lw,
            "tau_mi1_ms": mi,
            "g_vis_dn_ns": gvis,
            "g_vpn_dn_drive_ns": gvpn,
            "dg_ahp_dn_ns": ahp,
            "tau_vpn_ad_s": vad,
            "dn4_scales": sc,
            **mb,
        })
    assert len(specs) == 32
    return specs


STAGE_A_SPECS: list[dict] = _build_stage_a_specs()


def _print_phase6a_ln_tail_diagnostic(
    bank: OsuGpuStreamBank,
    st_prior,
) -> dict:
    """Print exact `mean_tail_dt_ms`, `ln_tail_judgment_counts`, and `tap_judgment_counts` on `04_cc_omega` & `06_cc_insane`."""
    diag: dict = {}
    print("[Stage A Diagnostic] Phase 6A winner (`miss_limit_20_30_weights.npz`) on `04_cc_omega` & `06_cc_insane`:", flush=True)
    for slug in ("04_cc_omega", "06_cc_insane"):
        mi, _star, chart = bank.chart_by_slug[slug]
        diag[slug] = {}
        for spd in STAGE_A_SPEEDS:
            enc = bank.pool_streams[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            dn4_eff = fast_compute_dn4_eff(
                enc["dn4"], enc["tonic4"],
                float(MISS_LIMIT_CFG["dn4_w"]), float(MISS_LIMIT_CFG["l1_w"]),
                tau_mi1_ms=float(MISS_LIMIT_CFG["tau_mi1_ms"]),
            )
            t4_eff = fast_asym_l3_sustain(
                enc["tonic4"],
                tau_rise_ms=float(MISS_LIMIT_CFG["tau_rise_ms"]),
                tau_fall_ms=float(MISS_LIMIT_CFG["tau_fall_ms"]),
                off_gain=float(MISS_LIMIT_CFG["off_gain"]),
                tau_off_ms=float(MISS_LIMIT_CFG["tau_off_ms"]),
            )
            res = bank.run_shared_batch(
                (slug, float(spd)),
                [dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    init_state=st_prior,
                    cfg=MISS_LIMIT_CFG,
                )],
                dn4_shared=dn4_eff,
                tonic4_shared=t4_eff,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )[0]
            ev = _score_episode_precision(chart, res, lead, spd, include_rotated=False)["trained"]
            row = dict(
                acc=round(float(ev["combined_lazer_acc"]), 6),
                exact=round(float(ev["exact_keys"]), 6),
                ln_cov=round(float(ev["ln_hold_coverage"]), 4),
                mean_dt_ms=ev["mean_dt_ms"],
                mean_tail_dt_ms=ev["mean_tail_dt_ms"],
                tap_judgment_counts=ev["tap_judgment_counts"],
                ln_head_judgment_counts=ev["ln_head_judgment_counts"],
                ln_tail_judgment_counts=ev["ln_tail_judgment_counts"],
            )
            diag[slug][f"{int(round(spd))}"] = row
            print(
                f"  {slug} S={int(spd)}: acc={row['acc']*100:.2f}% exact={row['exact']*100:.2f}% "
                f"ln_cov={row['ln_cov']*100:.1f}% mean_dt={row['mean_dt_ms']}ms mean_tail_dt={row['mean_tail_dt_ms']}ms "
                f"tap_j={row['tap_judgment_counts']} lnt_j={row['ln_tail_judgment_counts']}",
                flush=True,
            )
    return diag


def run_stage_a(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Run Phase 6A LN-tail diagnostic + B=32 Stage A sweep (`S=20, 28`) for Trained, Naive & MB-Ablated."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, seed=seed)

    st_prior = load_trained_weights_npz(PRIOR_MISS_LIMIT_WEIGHTS_NPZ, seed=seed)
    baseline_diag = _print_phase6a_ln_tail_diagnostic(bank, st_prior)

    B = len(STAGE_A_SPECS)
    cfgs = [build_accuracy_limit_cfg(spec) for spec in STAGE_A_SPECS]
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
        j_sum = np.asarray(tr_sm["judgment_counts"], dtype=np.int64)
        share_300_plus = float((j_sum[0] + j_sum[1]) / max(int(j_sum.sum()), 1))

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
                s28_ln_cov=round(ev28["ln_hold_coverage"] or 0.0, 4),
                s28_tail_dt=ev28["mean_tail_dt_ms"],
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
                    share_300_plus=round(share_300_plus, 6),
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
        and r["trained"]["dn_n"] <= 1.30
        and r["trained"]["rot_margin"] >= 0.45
        and r["trained"]["ln_cov"] >= 0.55
    ]
    if not eligible:
        eligible = [
            r for r in rows
            if r["mb_acc_gain_vs_naive"] >= 0.10
            and r["mb_miss_drop_vs_naive"] >= 0.12
            and r["mb_acc_gain_vs_ablated"] >= 0.12
            and r["mb_miss_drop_vs_ablated"] >= 0.14
            and r["trained"]["dn_n"] <= 1.32
        ]
    if not eligible:
        eligible = rows

    # Rank maximizing OD9 Accuracy + 300+/300 + Exact Keys while respecting low miss rate
    ranked = sorted(
        eligible,
        key=lambda r: (
            round(r["trained"]["acc"] - 0.35 * max(0.0, r["trained"]["miss_rate"] - 0.155), 6),
            round(r["trained"]["share_300_plus"], 6),
            round(r["trained"]["exact"], 6),
            -round(r["trained"]["miss_rate"], 6),
        ),
        reverse=True,
    )
    # Keep Top 4 + ensure diversity from Group 2 (tap-timing centering) in Top 6
    top_names = [r["name"] for r in ranked[:4]]
    g2_ranked = [r for r in ranked if r["name"].startswith(("b17", "b18", "b19", "b20", "b21", "b23", "b24", "b25", "b26", "b29", "b30", "b31", "b32")) and r["name"] not in top_names]
    for r in ranked[4:]:
        if len(top_names) >= 6:
            break
        if len(top_names) == 4 and g2_ranked and g2_ranked[0]["name"] not in top_names:
            top_names.append(g2_ranked[0]["name"])
        elif r["name"] not in top_names:
            top_names.append(r["name"])
    top6 = top_names[:6]

    for i, r in enumerate(ranked[:10]):
        mc = r["trained"]["miss_causes"]
        print(
            f"  [A #{i+1}] {r['name']}: acc={r['trained']['acc']*100:.2f}% 300+={r['trained']['share_300_plus']*100:.2f}% "
            f"ex={r['trained']['exact']*100:.2f}% miss={r['trained']['miss_rate']*100:.2f}% ({r['trained']['total_misses']:,}) "
            f"ln_cov={r['trained']['ln_cov']*100:.1f}% dn/n={r['trained']['dn_n']:.2f} dt={r['trained']['mean_dt_ms']:+.1f} "
            f"held={mc['same_still_held']} stol={mc['early_stolen']} "
            f"dNv=+{r['mb_acc_gain_vs_naive']*100:.1f}pp dAb=+{r['mb_acc_gain_vs_ablated']*100:.1f}pp",
            flush=True,
        )

    out = dict(
        stage="A",
        wall_s=round(time.perf_counter() - t0, 2),
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        phase6a_ln_tail_diagnostic=baseline_diag,
        top6=top6,
        ranked=ranked,
        all_rows=rows,
    )
    write(scratch_dir / "stage_a.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage B & Final: Parallel 19/19 Gates + dn4_eff + tonic4 + Shared-GPU Parity
# ---------------------------------------------------------------------------

def verify_accuracy_limit_gates_and_parity(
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
        init_state = load_trained_weights_npz(PRIOR_MISS_LIMIT_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = ACCURACY_LIMIT_CFG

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
    top6_cfgs = [build_accuracy_limit_cfg(sp) for sp in top6_specs]

    st_prior = load_trained_weights_npz(PRIOR_MISS_LIMIT_WEIGHTS_NPZ, seed=seed)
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
# Stage C & Stage D: B = 32 Multi-Speed 300+ / 300 Precision Shaping Sweep
# ---------------------------------------------------------------------------

def _train_and_eval_arms_accuracy_fast(
    arm_specs: list[dict],
    bank: OsuGpuStreamBank,
    init_lookup: dict[str, tuple[np.ndarray, ...] | None],
    conns,
    *,
    seed: int = 7201,
    tag_prefix: str = "Stage C",
    miss_lock_max: float = MISS_LOCK_MAX_RATE,
) -> dict:
    """Train `B` arms concurrently on `OsuGpuStreamBank` + `Level5V2SharedStreamGPU` across 7 maps x 4 speeds."""
    t_sweep0 = time.perf_counter()
    bconn, uconn, _, _ = conns
    n_arms = len(arm_specs)
    arm_states = [init_lookup[a["init_weights"]] for a in arm_specs]
    arm_cfgs = [build_accuracy_limit_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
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

    # Strict Phase 6B selection: MB necessity + Miss-Lock <= 14.56% + dn/n <= 1.30 + Rotated >= +52 pp
    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["miss_rate"] <= miss_lock_max
        and ms["overall"]["downs_per_note"] <= 1.30
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.52
    ]
    if not eligible:
        eligible = [
            b for b, ms in enumerate(arm_summaries)
            if mb_checks[b]["mb_ok"]
            and ms["overall"]["miss_rate"] <= miss_lock_max
            and ms["overall"]["downs_per_note"] <= 1.30
            and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.50
        ]
    if not eligible:
        eligible = [
            b for b, ms in enumerate(arm_summaries)
            if mb_checks[b]["mb_ok"] and ms["overall"]["miss_rate"] <= miss_lock_max
        ]
    if not eligible:
        eligible = [b for b, ms in enumerate(arm_summaries) if mb_checks[b]["mb_ok"]]
    if not eligible:
        eligible = list(range(n_arms))

    # Maximize 4-speed OD9 Accuracy + 300+/300 + Exact Keys (break ties by lower miss rate)
    win_idx = max(
        eligible,
        key=lambda b: (
            round(float(arm_summaries[b]["overall"]["combined_lazer_acc"]), 6),
            round(float(arm_summaries[b]["overall"]["share_300_plus"]), 6),
            round(float(arm_summaries[b]["overall"]["exact_keys"]), 6),
            -round(float(arm_summaries[b]["overall"]["miss_rate"]), 6),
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


def _schedule_warm_precision(
    n_passes: int = 10,
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    rate_hi: float = 4.0,
    rate_lo: float = 0.75,
    omit_lo: float = 0.28,
    omit_hi: float = 0.36,
    miss_hi: float = 0.44,
    miss_lo: float = 0.24,
) -> list[dict]:
    """8-to-12-pass precision polish schedule strictly bounded inside OD9 (`<= 124.5 ms`)."""
    passes: list[dict] = []
    for i in range(n_passes):
        frac = i / max(n_passes - 1, 1)
        rate = rate_hi * ((rate_lo / rate_hi) ** frac)
        omit = omit_lo + (omit_hi - omit_lo) * frac
        miss = miss_hi + (miss_lo - miss_hi) * frac
        if i == 0:
            win_i, util_i = PREC_W5_BRIDGE, PREC_U6_BRIDGE
            spds, slugs, stg = _rot_speeds(0), None, "warm_bridge_od9"
        elif i == 2:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(2), LN_FOCUS_SLUGS, "warm_ln_focus"
        elif i == 4 and n_passes >= 8:
            win_i, util_i = w5, u6
            spds, slugs, stg = (20.0,) * 7, HARD_AND_LN_SLUGS, "warm_s20_hard"
        elif i == 6 and n_passes >= 10:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(1, offset=1), DENSE_PRIORITY_SLUGS, "warm_dense_prec"
        elif i == 8 and n_passes >= 12:
            win_i, util_i = w5, u6
            spds, slugs, stg = (25.0,) * 7, LN_FOCUS_SLUGS, "warm_s25_ln"
        else:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(i, offset=i // 4), None, "warm_prec_300p"
        passes.append(
            _make_goal_pass(i + 1, stg, win_i, util_i, round(rate, 3), round(omit, 3), round(miss, 3), spds, slugs=slugs)
        )
    return passes


def _schedule_naive_precision(
    n_passes: int = 12,
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    omit_hi: float = 0.34,
    miss_hi: float = 0.72,
) -> list[dict]:
    """12-to-14-pass from-scratch (`w=None`) strictly OD9-bounded schedule finishing on `300+/300` precision."""
    o0 = max(0.18, omit_hi - 0.10)
    o1 = max(0.22, omit_hi - 0.05)
    base = [
        _make_goal_pass(1, "nv_stage1_hit", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 11.0, o0, miss_hi, _rot_speeds(0)),
        _make_goal_pass(2, "nv_stage1_hit", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 9.2, o0, miss_hi * 0.94, _rot_speeds(1)),
        _make_goal_pass(3, "nv_stage1_s20", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 7.6, o0, miss_hi * 0.94, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "nv_stage2_tight", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 6.2, o1, miss_hi * 0.78, _rot_speeds(2)),
        _make_goal_pass(5, "nv_stage2_dense", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 5.0, o1, miss_hi * 0.72, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "nv_stage2_ln", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.0, o1, miss_hi * 0.62, _rot_speeds(0, offset=1), slugs=LN_FOCUS_SLUGS),
        _make_goal_pass(7, "nv_stage3_prec", w5, u6, 3.2, omit_hi * 0.92, miss_hi * 0.50, _rot_speeds(1, offset=1)),
        _make_goal_pass(8, "nv_stage3_s20", w5, u6, 2.5, omit_hi * 0.95, miss_hi * 0.44, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "nv_stage3_prec", w5, u6, 1.9, omit_hi, miss_hi * 0.38, _rot_speeds(2, offset=1)),
        _make_goal_pass(10, "nv_stage3_dense", w5, u6, 1.4, omit_hi, miss_hi * 0.32, _rot_speeds(3, offset=1), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(11, "nv_stage3_prec", w5, u6, 1.0, omit_hi, miss_hi * 0.28, _rot_speeds(0, offset=2)),
        _make_goal_pass(12, "nv_stage3_prec", w5, u6, 0.7, omit_hi, miss_hi * 0.24, _rot_speeds(1, offset=2)),
    ]
    if n_passes >= 14:
        base.extend([
            _make_goal_pass(13, "nv_stage3_ln", w5, u6, 0.6, omit_hi, miss_hi * 0.22, _rot_speeds(2, offset=2), slugs=LN_FOCUS_SLUGS),
            _make_goal_pass(14, "nv_stage3_prec", w5, u6, 0.5, omit_hi, miss_hi * 0.20, _rot_speeds(3, offset=2)),
        ])
    return base


def build_stage_c_arm_specs(top4_specs: list[dict]) -> list[dict]:
    """Build 32 Stage C arms: 24 warm-start (`miss_limit`) precision polish + 8 from-scratch (`naive`) arms."""
    cfgs_4 = [dict(top4_specs[i % len(top4_specs)]) for i in range(4)]
    specs: list[dict] = []

    # First 24 arms: 4 configs x 6 warm-start precision regimes from Phase 6A `miss_limit_20_30_weights.npz`
    for idx_c, cfg_p in enumerate(cfgs_4):
        cname = cfg_p["name"]
        mb_b = float(cfg_p.get("g_mbon_base_ns", 0.53))
        bgi = float(cfg_p.get("g_bg_inh_ns", 0.58))
        ki = float(cfg_p.get("k_inh", 15.0))
        cst = float(cfg_p.get("cost", 0.016))
        specs.extend([
            {
                "name": f"c{idx_c}_wm10_uA_od9",
                "label": f"{cname} | 10p Warm PREC_U6_A OD9 (rate=4.0->0.75, omit=0.28->0.36)",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_warm_precision(10, PREC_W5_OD9, PREC_U6_A, 4.0, 0.75, 0.28, 0.36, 0.44, 0.24),
            },
            {
                "name": f"c{idx_c}_wm10_uB_od9",
                "label": f"{cname} | 10p Warm PREC_U6_B OD9 (rate=3.8->0.70, omit=0.30->0.38)",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_warm_precision(10, PREC_W5_OD9, PREC_U6_B, 3.8, 0.70, 0.30, 0.38, 0.40, 0.22),
            },
            {
                "name": f"c{idx_c}_wm10_uA_tight",
                "label": f"{cname} | 10p Warm PREC_U6_A Tight (rate=3.5->0.70, omit=0.28->0.35)",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.030},
                "schedule": _schedule_warm_precision(10, PREC_W5_TIGHT, PREC_U6_A, 3.5, 0.70, 0.28, 0.35, 0.42, 0.24),
            },
            {
                "name": f"c{idx_c}_wm12_uA_deep",
                "label": f"{cname} | 12p Warm Deep PREC_U6_A (rate=4.5->0.60, omit=0.28->0.38)",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_warm_precision(12, PREC_W5_OD9, PREC_U6_A, 4.5, 0.60, 0.28, 0.38, 0.46, 0.22),
            },
            {
                "name": f"c{idx_c}_wm8_gentle_uA",
                "label": f"{cname} | 8p Gentle Warm PREC_U6_A (rate=2.4->0.55, omit=0.28->0.33)",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.032},
                "schedule": _schedule_warm_precision(8, PREC_W5_OD9, PREC_U6_A, 2.4, 0.55, 0.28, 0.33, 0.38, 0.24),
            },
            {
                "name": f"c{idx_c}_wm10_uB_center",
                "label": f"{cname} | 10p Warm Timing-Centering PREC_U6_B Tight",
                "cfg_name": cname,
                "init_weights": "miss_limit",
                "cfg_patch": cfg_p,
                "cfg_overrides": {
                    "g_mbon_base_ns": round(max(0.50, mb_b - 0.01), 3),
                    "g_bg_inh_ns": round(min(0.62, bgi + 0.02), 3),
                    "k_inh": min(18.0, ki + 1.0),
                    "cost": round(min(0.022, cst + 0.002), 4),
                    "homeo_rate": 0.0010,
                    "ltm_anchor_rate": 0.028,
                },
                "schedule": _schedule_warm_precision(10, PREC_W5_TIGHT, PREC_U6_B, 3.6, 0.65, 0.32, 0.42, 0.40, 0.22),
            },
        ])

    # Remaining 8 arms: 4 configs x 2 from-scratch (`naive`, w=None) comparison arms
    for idx_c, cfg_p in enumerate(cfgs_4):
        cname = cfg_p["name"]
        specs.extend([
            {
                "name": f"c{idx_c}_nv12_uA",
                "label": f"{cname} | 12p Naive From-Scratch -> PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_precision(12, PREC_W5_OD9, PREC_U6_A, omit_hi=0.33, miss_hi=0.74),
            },
            {
                "name": f"c{idx_c}_nv14_uB",
                "label": f"{cname} | 14p Naive From-Scratch -> PREC_U6_B",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_precision(14, PREC_W5_TIGHT, PREC_U6_B, omit_hi=0.36, miss_hi=0.72),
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
    """Run Stage C B=32 multi-speed (`S=20,25,28,30`) 300+/300 precision shaping sweep."""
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
    st_miss = load_trained_weights_npz(PRIOR_MISS_LIMIT_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"miss_limit": st_miss, "naive": None}

    res = _train_and_eval_arms_accuracy_fast(
        arm_specs, bank, init_lookup, conns, seed=seed, tag_prefix="Stage C", miss_lock_max=MISS_LOCK_MAX_RATE
    )

    # Verify 19/19 gates on Stage C winner; if an override arm failed gates, pick best gate-passing arm
    ranked_eligible = sorted(
        [
            b for b, ms in enumerate(res["arm_summaries"])
            if res["mb_checks"][b]["mb_ok"]
            and ms["overall"]["miss_rate"] <= MISS_LOCK_MAX_RATE
            and ms["overall"]["downs_per_note"] <= 1.30
            and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.52
        ] or [res["win_idx"]],
        key=lambda b: (
            round(float(res["arm_summaries"][b]["overall"]["combined_lazer_acc"]), 6),
            round(float(res["arm_summaries"][b]["overall"]["share_300_plus"]), 6),
            round(float(res["arm_summaries"][b]["overall"]["exact_keys"]), 6),
            -round(float(res["arm_summaries"][b]["overall"]["miss_rate"]), 6),
        ),
        reverse=True,
    )

    win_idx = ranked_eligible[0]
    for cand_b in ranked_eligible:
        cand_cfg = res["arm_cfgs"][cand_b]
        cand_st = res["arm_states"][cand_b]
        grep = verify_all_v2_gates_fast(
            cand_cfg,
            connectomes=conns,
            max_workers=6,
            fast_fail=True,
            check_dn4_eff_blank=True,
            check_tonic=True,
            init_state=cand_st,
            pool_dir=pool_dir,
            streams_dir=STREAMS_S28_DIR,
        )
        if grep.get("all_gates_passed"):
            win_idx = cand_b
            break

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
                mean_tail_dt_ms=ev["mean_tail_dt_ms"],
                per_lane={L: ev["breakdown"]["per_lane"][L]["hit_rate"] for L in ("L0", "L1", "L2", "L3")},
                gap_hit_rate=au["gap_hit_rate"],
                miss_causes=au["miss_causes"],
            )

    ov = res["arm_summaries"][win_idx]["overall"]
    print(
        f"  [Stage C Winner] {win_spec['name']}: acc={ov['combined_lazer_acc']*100:.2f}% "
        f"300+={ov['share_300_plus']*100:.2f}% exact={ov['exact_keys']*100:.2f}% "
        f"miss={ov['miss_rate']*100:.2f}% ({ov['total_misses']:,}) ln_cov={ov['ln_hold_coverage']*100:.1f}% "
        f"dn/n={ov['downs_per_note']:.2f} dt={ov['mean_dt_ms']:+.2f}ms",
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
    """Build 32 Round-2 final precision polish arms around Stage C winner."""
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
    tr = float(win_cfg["tau_rise_ms"])
    tf = float(win_cfg["tau_fall_ms"])
    og = float(win_cfg["off_gain"])
    to = float(win_cfg["tau_off_ms"])
    th = float(win_cfg["tonic_hold_thresh"])
    lc_dn = float(win_cfg["g_lc10_dn_ns"])
    lc_s = float(win_cfg["g_lc10_vnc_sustain"])
    lw = float(win_cfg["l1_w"])
    mi = float(win_cfg["tau_mi1_ms"])
    gvis = float(win_cfg["g_vis_dn_ns"])
    gvpn = float(win_cfg["g_vpn_dn_drive_ns"])
    mb_b = float(win_cfg["g_mbon_base_ns"])
    bgi = float(win_cfg["g_bg_inh_ns"])
    ki = float(win_cfg["k_inh"])
    cst = float(win_cfg["cost"])
    kc_e = float(win_cfg["g_kc_mbon_exc_ns"])
    ab_e = float(win_cfg["g_kcabp_ab_exc_ns"])

    def _r2_sched(
        w5: tuple[float, ...] = PREC_W5_OD9,
        u6: tuple[float, ...] = PREC_U6_A,
        omit: float = 0.34,
        miss: float = 0.28,
        lr_s: float = 1.0,
    ) -> list[dict]:
        return [
            _make_goal_pass(1, "r2_prec_all", w5, u6, 2.4 * lr_s, omit * 0.85, miss + 0.08, _rot_speeds(0)),
            _make_goal_pass(2, "r2_ln_focus", w5, u6, 2.0 * lr_s, omit * 0.90, miss + 0.06, _rot_speeds(1), slugs=LN_FOCUS_SLUGS),
            _make_goal_pass(3, "r2_s20_hard", w5, u6, 1.6 * lr_s, omit * 0.95, miss + 0.04, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
            _make_goal_pass(4, "r2_dense_prec", w5, u6, 1.3 * lr_s, omit, miss + 0.02, _rot_speeds(2), slugs=DENSE_PRIORITY_SLUGS),
            _make_goal_pass(5, "r2_prec_polish", w5, u6, 0.9 * lr_s, omit + 0.02, miss, _rot_speeds(3, offset=1)),
            _make_goal_pass(6, "r2_prec_polish", w5, u6, 0.6 * lr_s, omit + 0.03, miss * 0.85, _rot_speeds(0, offset=2)),
        ]

    variants = [
        ("d01_gentle_core_uA", {}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 0.85)),
        ("d02_gentle_core_uB", {}, (PREC_W5_TIGHT, PREC_U6_B, 0.34, 0.26, 0.85)),
        ("d03_lr_hi_uA", {}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.30, 1.25)),
        ("d04_lr_lo_uA", {}, (PREC_W5_OD9, PREC_U6_A, 0.30, 0.26, 0.60)),
        ("d05_miss_guard_uA", {"cost": max(0.013, cst - 0.002)}, (PREC_W5_OD9, PREC_U6_A, 0.28, 0.36, 1.0)),
        ("d06_antisteal_uB", {"cost": min(0.022, cst + 0.002), "k_inh": min(18.0, ki + 1.0)}, (PREC_W5_TIGHT, PREC_U6_B, 0.38, 0.24, 1.0)),
        ("d07_ln_sharper_off", {"off_gain": min(2.6, round(og + 0.2, 2)), "tau_off_ms": min(11.0, round(to + 1.5, 2)), "tau_fall_ms": max(2.0, round(tf - 0.5, 2))}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d08_ln_softer_off", {"off_gain": max(1.7, round(og - 0.2, 2)), "tau_off_ms": max(7.0, round(to - 1.0, 2)), "tau_fall_ms": min(3.5, round(tf + 0.5, 2))}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d09_ln_vs_up02", {"g_lc10_vnc_sustain": min(0.24, round(lc_s + 0.02, 3)), "g_lc10_dn_ns": min(0.8, round(lc_dn + 0.1, 2))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d10_ln_vs_dn02", {"g_lc10_vnc_sustain": max(0.14, round(lc_s - 0.02, 3)), "g_lc10_dn_ns": max(0.1, round(lc_dn - 0.1, 2))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d11_ln_tr_dn2", {"tau_rise_ms": max(22.0, round(tr - 2.0, 1))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d12_ln_tr_up2", {"tau_rise_ms": min(32.0, round(tr + 2.0, 1))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d13_ln_th_dn01", {"tonic_hold_thresh": max(0.31, round(th - 0.01, 3))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d14_ln_th_up01", {"tonic_hold_thresh": min(0.35, round(th + 0.01, 3))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d15_dn4w00", {"dn4_w": 0.00, "l1_w": round(lw * 1.02, 4)}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d16_dn4w005", {"dn4_w": 0.005, "l1_w": round(lw * 1.01, 4)}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d17_mi1_crisp", {"tau_mi1_ms": max(10.0, round(mi - 1.5, 1)), "l1_w": round(lw * mi / max(10.0, mi - 1.5) * 0.96, 4)}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d18_vis_dn02", {"g_vis_dn_ns": max(0.64, round(gvis - 0.02, 3)), "g_vpn_dn_drive_ns": min(1.58, round(gvpn + 0.01, 3))}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d19_vis_up02", {"g_vis_dn_ns": min(0.74, round(gvis + 0.02, 3))}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d20_mb_tight", {"g_mbon_base_ns": max(0.50, round(mb_b - 0.01, 3)), "g_bg_inh_ns": min(0.62, round(bgi + 0.02, 3))}, (PREC_W5_TIGHT, PREC_U6_B, 0.34, 0.26, 1.0)),
        ("d21_mb_open", {"g_mbon_base_ns": min(0.56, round(mb_b + 0.01, 3)), "g_bg_inh_ns": max(0.55, round(bgi - 0.02, 3))}, (PREC_W5_OD9, PREC_U6_A, 0.30, 0.32, 1.0)),
        ("d22_kc_up", {"g_kc_mbon_exc_ns": min(8.2, round(kc_e + 0.3, 2)), "g_kc_mbon_inh_ns": min(8.2, round(kc_e + 0.3, 2)) * _R_INH, "g_kcabp_ab_exc_ns": min(5.6, round(ab_e + 0.2, 2)), "g_kcabp_ab_inh_ns": min(5.6, round(ab_e + 0.2, 2)) * _R_INH}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d23_ahp_up", {"dg_ahp_dn_ns": min(0.32, round(float(win_cfg["dg_ahp_dn_ns"]) + 0.02, 3)), "tau_vpn_ad_s": min(0.036, round(float(win_cfg["tau_vpn_ad_s"]) + 0.002, 4))}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.28, 1.0)),
        ("d24_ahp_dn", {"dg_ahp_dn_ns": max(0.22, round(float(win_cfg["dg_ahp_dn_ns"]) - 0.02, 3)), "tau_vpn_ad_s": max(0.026, round(float(win_cfg["tau_vpn_ad_s"]) - 0.002, 4))}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.30, 1.0)),
        ("d25_tight_uA_omit36", {}, (PREC_W5_TIGHT, PREC_U6_A, 0.36, 0.26, 1.0)),
        ("d26_tight_uB_omit38", {}, (PREC_W5_TIGHT, PREC_U6_B, 0.38, 0.24, 1.0)),
        ("d27_od9_uB_omit36", {}, (PREC_W5_OD9, PREC_U6_B, 0.36, 0.26, 1.0)),
        ("d28_aud20", {"aud_syn_scale": 0.20, "g_aud_mbon_exc_ns": 0.85, "g_aud_mbon_inh_ns": 0.85 * _R_INH}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d29_premotor_up", {"g_mbon32L_to_dn3_ns": 1.38, "g_mbon35L_to_dn1_ns": 1.92, "g_m20_to_dn0_ns": 3.35}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.28, 1.0)),
        ("d30_combo_center_ln", {"dn4_w": 0.00, "g_vis_dn_ns": max(0.66, round(gvis - 0.02, 3)), "g_lc10_vnc_sustain": max(0.15, round(lc_s - 0.02, 3)), "off_gain": min(2.5, round(og + 0.2, 2))}, (PREC_W5_TIGHT, PREC_U6_A, 0.34, 0.28, 1.0)),
        ("d31_combo_cov_prec", {"tau_rise_ms": max(24.0, round(tr - 2.0, 1)), "g_lc10_vnc_sustain": min(0.22, round(lc_s + 0.02, 3)), "g_kc_mbon_exc_ns": min(8.2, round(kc_e + 0.3, 2)), "g_kc_mbon_inh_ns": min(8.2, round(kc_e + 0.3, 2)) * _R_INH}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.30, 1.0)),
        ("d32_combo_antisteal_300p", {"g_mbon_base_ns": max(0.50, round(mb_b - 0.01, 3)), "g_bg_inh_ns": min(0.62, round(bgi + 0.02, 3)), "cost": min(0.022, round(cst + 0.002, 4))}, (PREC_W5_TIGHT, PREC_U6_B, 0.38, 0.24, 0.9)),
    ]

    arms = []
    for nm, ov, (w5, u6, om, ms, lrs) in variants:
        arms.append({
            "name": nm,
            "label": f"R2 {nm}",
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.028, **ov},
            "schedule": _r2_sched(w5=w5, u6=u6, omit=om, miss=ms, lr_s=lrs),
        })
    assert len(arms) == 32
    return arms


def run_stage_d(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict:
    """Run Stage D Round-2 B=32 final precision polish and adopt strictly if higher Acc + miss guardrails."""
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
    miss_cap = min(MISS_LOCK_MAX_RATE, float(c_ov["miss_rate"]) + 0.0025)
    res = _train_and_eval_arms_accuracy_fast(
        arm_specs, bank, init_lookup, conns, seed=seed, tag_prefix="Stage D", miss_lock_max=miss_cap
    )

    d_win_idx = res["win_idx"]
    d_ov = res["arm_summaries"][d_win_idx]["overall"]
    d_cfg = res["arm_cfgs"][d_win_idx]
    d_state = res["arm_states"][d_win_idx]
    d_mb = res["mb_checks"][d_win_idx]

    d_gates = verify_accuracy_limit_gates_and_parity(
        conns=conns, fconn=fconn, init_state=d_state, cfg=d_cfg, pool_dir=pool_dir, bank=bank
    )

    c_mb_ok = bool(sc.get("winning_mb_s28", {}).get("mb_ok", False))
    strictly_beats_c = bool(
        d_gates["passed"]
        and d_mb["mb_ok"]
        and d_ov["miss_rate"] <= miss_cap
        and d_ov["downs_per_note"] <= 1.30
        and (d_ov["combined_lazer_acc"] - d_ov["rotated_lazer_acc"]) >= 0.52
        and (
            (not c_mb_ok)
            or (d_ov["combined_lazer_acc"] > c_ov["combined_lazer_acc"] + 1e-4)
            or (
                abs(d_ov["combined_lazer_acc"] - c_ov["combined_lazer_acc"]) <= 1e-4
                and d_ov["miss_rate"] < c_ov["miss_rate"] - 1e-4
            )
        )
    )

    if strictly_beats_c:
        save_trained_weights_npz(scratch_dir / "stage_d_winner.npz", {seed: d_state})

    print(
        f"  [Stage D] Best={arm_specs[d_win_idx]['name']} acc={d_ov['combined_lazer_acc']*100:.2f}% "
        f"(vs C={c_ov['combined_lazer_acc']*100:.2f}%) miss={d_ov['miss_rate']*100:.2f}% "
        f"(cap={miss_cap*100:.2f}%) gates={d_gates['passed']} mb={d_mb['mb_ok']} -> adopted={strictly_beats_c}",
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
# Stage E: Complete Final Audit, MB Necessity, Unseen & ALL-7-MAP MANC 3D
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    gate = summary["biophysical_gates"]
    mb_ctrl = summary["mb_necessity_s28"]
    post_ms = summary["winner_multispeed"]
    p_ov = post_ms["overall"]
    prior_6a = summary["prior_miss_limit_overall"]
    prior_6a_s28 = summary["prior_miss_limit_s28"]
    wc = summary["winning_cfg"]

    lines = [
        "# Phase 6B Accuracy & `300+` Ceiling Polish (`osu-accuracy-limit-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](accuracy_limit_20_30_weights.npz) · [Implementation](../../synapses/osu_accuracy_limit.py) · [Tests](../../tests/test_osu_accuracy_limit.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* optic-lobe (`dn4_w={wc['dn4_w']}`, `tau_mi1={wc['tau_mi1_ms']}ms`, `asym_l3({wc['tau_rise_ms']}/{wc['tau_fall_ms']}ms, off={wc['off_gain']}, tau_off={wc['tau_off_ms']}ms)`) + `LC10` (`{wc['g_lc10_dn_ns']}nS / sustain={wc['g_lc10_vnc_sustain']}, th={wc['tonic_hold_thresh']}`) + OD9 `300+/300`-weighted Mushroom Body precision shaping across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`) via Fast Trainer v3 (`Level5V2SharedStreamGPU`, `chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`).",
        "",
        "## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Config (`{summary['winning_arm']}`, Stage `{summary['selected_stage']}`)**: `dn4_w = {wc['dn4_w']}`, `l1_w = {wc['l1_w']}`, `tau_mi1_ms = {wc['tau_mi1_ms']}`, `asym_l3 = ({wc['tau_rise_ms']}, {wc['tau_fall_ms']}, off_gain={wc['off_gain']}, tau_off={wc['tau_off_ms']})`, `tonic_hold_thresh = {wc['tonic_hold_thresh']}`, `g_lc10_dn_ns = {wc['g_lc10_dn_ns']}`, `g_lc10_vnc_sustain = {wc['g_lc10_vnc_sustain']}`, `g_mbon_base_ns = {wc['g_mbon_base_ns']}`, `g_bg_inh_ns = {wc['g_bg_inh_ns']}`, `g_kc_mbon_exc_ns = {wc['g_kc_mbon_exc_ns']}`, `k_inh = {wc['k_inh']}`, `cost = {wc['cost']}`, `dn4_scales = {wc['dn4_scales']}`.",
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
        "## 2. Before (`osu-miss-limit-001`) vs. After (`osu-accuracy-limit-001`) Scoreboard",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Tap Acc | LN Cov | `dn/n` | `mean_hold` | `mean_dt` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `miss-limit` (`S=28`) | {prior_6a_s28['miss_rate']*100:.2f}% ({prior_6a_s28['total_misses']:,}) | {prior_6a_s28['combined_lazer_acc']*100:.2f}% | {prior_6a_s28['exact_keys']*100:.2f}% | {prior_6a_s28['share_300_plus']*100:.2f}% | {_fmt_pct(prior_6a_s28['tap_lazer_acc'])} | {_fmt_pct(prior_6a_s28['ln_hold_coverage'])} | {prior_6a_s28['downs_per_note']:.2f} | {prior_6a_s28.get('mean_hold_ms', 0.0):.1f} ms | {prior_6a_s28['mean_dt_ms']:+.2f} ms | {prior_6a_s28['rotated_lazer_acc']*100:.2f}% | {prior_6a_s28['visual_off_lazer_acc']*100:.2f}% | `{prior_6a_s28['judgment_counts']}` |",
        f"| `miss-limit` (4-Speed Mean) | {prior_6a['miss_rate']*100:.2f}% ({prior_6a['total_misses']:,}) | {prior_6a['combined_lazer_acc']*100:.2f}% | {prior_6a['exact_keys']*100:.2f}% | {prior_6a['share_300_plus']*100:.2f}% | {_fmt_pct(prior_6a['tap_lazer_acc'])} | {_fmt_pct(prior_6a['ln_hold_coverage'])} | {prior_6a['downs_per_note']:.2f} | {prior_6a.get('mean_hold_ms', 0.0):.1f} ms | {prior_6a['mean_dt_ms']:+.2f} ms | {prior_6a['rotated_lazer_acc']*100:.2f}% | {prior_6a['visual_off_lazer_acc']*100:.2f}% | `{prior_6a['judgment_counts']}` |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **`accuracy-limit` (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm['tap_lazer_acc'])} | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['downs_per_note']:.2f} | {pm['mean_hold_ms']:.1f} ms | {pm['mean_dt_ms']:+.2f} ms | {pm['rotated_lazer_acc']*100:.2f}% | "
            f"{pm['visual_off_lazer_acc']*100:.2f}% | `{pm['judgment_counts']}` |"
        )
    lines.append(
        f"| **`accuracy-limit` (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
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
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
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
        "## 6. Complete ALL-7-MAP `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Replay",
        "",
        "| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Tap Acc | LN Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in ACCURACY_MANC_TARGETS:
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
        r".\.venv\Scripts\python.exe -m synapses.osu_accuracy_limit --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_accuracy_limit.py -v",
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
    """Run complete Stage E final audit, MB necessity controls, blind unseen & ALL-7-MAP MANC 3D replays."""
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

    weights_path = save_trained_weights_npz(out_dir / "accuracy_limit_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)

    print("[E 1/5] Verifying 19/19 biophysical gates, dn4_eff/asym_l3 gate, tonic4 gate & Shared-GPU parity...", flush=True)
    gates_report = verify_accuracy_limit_gates_and_parity(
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
    pool_streams_meta = {
        slug: int(bank.pool_streams[(slug, 28.0)]["frames"]) for slug, _st, _ch in bank.pool_charts
    }
    pool_charts_meta = list(bank.pool_charts)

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

    # Free GPU VRAM before launching 4 CPU workers for ALL-7-MAP MANC 3D MuJoCo replays
    print("[E 5/5] Freeing GPU VRAM & running ALL-7-MAP MANC v1.2.3 (1,394 neurons) + 3D MuJoCo replays (4 workers)...", flush=True)
    del gpu2
    del bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manc_tasks = [(slug, spd, win_state, win_cfg, str(pool_dir)) for slug, spd in ACCURACY_MANC_TARGETS]
    with ProcessPoolExecutor(max_workers=4) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_sub10, manc_tasks))

    map_rows: list[dict] = []
    sub5_maps: list[str] = []
    for mi, (slug, star, chart) in enumerate(pool_charts_meta):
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

        n_frames_28 = pool_streams_meta[slug]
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

    prior_6a_json = json.loads(PRIOR_MISS_LIMIT_SUMMARY_JSON.read_text(encoding="utf8"))

    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    stage_e_wall_s = round(time.perf_counter() - t0, 2)
    total_wall = round(study_wall_s, 2) if study_wall_s is not None else round(
        float(sa["wall_s"]) + float(sb["wall_s"]) + float(sc["wall_s"]) + float(sd["wall_s"]) + stage_e_wall_s, 2
    )

    summary = dict(
        study="osu-accuracy-limit-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        manc_targets=[[s, float(spd)] for s, spd in ACCURACY_MANC_TARGETS],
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
        prior_miss_limit_overall=prior_6a_json["winner_multispeed"]["overall"],
        prior_miss_limit_s28=prior_6a_json["winner_multispeed"]["per_speed"]["28"],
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
            name="osu-accuracy-limit-001",
            git=_safe_git_rev(),
            anchor_speeds=list(ANCHOR_SPEEDS),
            interp_speeds=list(INTERP_SPEEDS),
            unseen_speed_ladder=list(UNSEEN_SPEED_LADDER),
            manc_targets=[[s, float(spd)] for s, spd in ACCURACY_MANC_TARGETS],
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
    parser = argparse.ArgumentParser(description="Osu!mania Phase 6B Accuracy & 300+ Ceiling Polish")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (LN diag + B=32 Shared-VRAM sweep)")
    parser.add_argument("--stage-b", action="store_true", help="Run Stage B (parallel 19/19 gates on Top 6)")
    parser.add_argument("--stage-c", action="store_true", help="Run Stage C (B=32 multi-speed 300+/300 precision sweep)")
    parser.add_argument("--stage-d", action="store_true", help="Run Stage D (B=32 Round-2 final polish)")
    parser.add_argument("--stage-e", action="store_true", help="Run Stage E (Final audit, unseen & ALL-7-MAP MANC 3D)")
    parser.add_argument("--run-study", action="store_true", help="Run Stages A -> B -> C -> D -> E end-to-end")
    args = parser.parse_args(argv)

    if args.run_study:
        t_all = time.perf_counter()
        print("[Phase 6B] Loading 7x4 OsuGpuStreamBank into VRAM ONCE...", flush=True)
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        bank = _ensure_shared_bank(None, pool_dir=POOL_DIR, conns=conns, fconn=fconn, seed=7201)
        print(f"[Phase 6B] OsuGpuStreamBank loaded in {bank.init_wall_s:.2f}s ({bank.vram_bytes/1e9:.2f} GB VRAM)", flush=True)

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
            "selected_stage": res["selected_stage"],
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
