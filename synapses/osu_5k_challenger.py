"""Phase 7 Step 3: 5K-Challenger & Multi-Hundred Combo Campaign (`osu-5k-challenger-001`).

100% pixels-only, strictly causal *Drosophila* Optic Lobe v7 (`BoxEye` 4-strip
`T4/T5 -> VS` speed compensation + `L1/Mi1` crisp ON + `LC10` bar-length LN hold +
`L2 OFF` extensor-snap) + `423-KC -> 17-MBON` Mushroom Body + premotor rebalanced
`VNC` + `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo closed-loop body:

  1. **Metric Helper (`compute_combo_and_ln_metrics`)**:
     Exact osu!mania 4K `max_combo` (sorted OD9 head + LN-tail timeline),
     `ln_tail_median_ms`, `ln_tail_300p_rate`, `concurrent_ln_retention`,
     `tap_median_hold_ms`, and `per_key_unused` `[k0, k1, k2, k3]`.
  2. **Stage A (`B = 32` Shared-VRAM GPU Sweep)**:
     Sweeps Optic-Lobe v7 (`l1_w`, `dn4_w`, `tau_mi1_ms`, `vs_comp_gain_px`,
     `g_lc10_vnc_sustain`, `g_l2_off_ext_ns`, `tonic_hold_thresh`, `off_strip_mix`,
     `off_delay_px`) + Premotor Re-Balancing (`k0/k3` stream rescue & `k1/k2`
     rebound damping, keeping `g_lal_to_dn3_ns = 1.30`) across `STAGE_A_SLUGS`
     (`01_aiae_nm`, `04_cc_omega`, `05_fd_another`, `06_cc_insane`, `07_planet_shaper`)
     at `S = 20, 28, 30` with mandatory `Naive` & `MB-Ablated` controls.
  3. **Stage B (`19/19` Biophysical Gates + Optic-Lobe v7 Zero/Tonic Gates)**:
     Screens Top 6 Stage A configs via `verify_candidates_parallel` +
     `verify_multistrip_zero_gates` + Optic-Lobe v7 `0/0/0` blank/steady/ramp
     & `04_cc_omega` LN-hold gates.
  4. **Stage C (`B = 32` Multi-Speed `S = 20, 25, 28, 30` Combo & Accuracy Campaign)**:
     Trains 32 arms concurrently (Top 4 Stage-B configs x warm-start & from-scratch
     12-14 pass OD9-bounded schedules with `120 s` `batch_rest_consolidation`)
     maximizing composite Combo + Accuracy + Low Miss + Exact Keys + Concurrent-LN
     Retention subject to `19/19` gates and `Trained - Naive >= +12 pp` &
     `Trained - MB-Ablated >= +15 pp` on 7-map `S = 28`.
  5. **Stage D (Comprehensive Evaluation)**:
     All 7 maps x 4 anchor speeds (`64,204` judgments), blind `S = 22, 27`, ONCE-only
     `unseen_human_pick.osu` (`S = 20..30`), 7-map `S = 28` MB necessity, and CPU/GPU parity.
  6. **Stage E (Focused 2-Map `MANC v1.2.3` + 3D MuJoCo Benchmark)**:
     Evaluates `05_fd_another (S = 28)` and `04_cc_omega (S = 28)` with
     `MancEmbodiedBody(..., g_manc_lc10_hold_ns, g_manc_l2_off_ext_ns)` + Rotated
     controls, calibrating `MANC` hold/snap conductance (`5.0-7.0 nS`) if helpful.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import torch

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_fast_engine import (
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    prepare_fast_connectomes,
    run_v2_fast_cpu,
)
from .level5_v2_fast_trainer import (
    Level5V2SharedStreamGPU,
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
from .osu_accuracy_limit import (
    ACCURACY_LIMIT_CFG,
    LN_FOCUS_SLUGS,
    OUT_DIR as PRIOR_6B_OUT_DIR,
    PREC_U6_A,
    PREC_U6_B,
    PREC_U6_BRIDGE,
    PREC_W5_BRIDGE,
    PREC_W5_OD9,
    PREC_W5_TIGHT,
    WEIGHTS_OUT_NPZ as PRIOR_6B_WEIGHTS_NPZ,
    build_accuracy_limit_cfg,
)
from .osu_lamina_miss_goal import (
    HARD_AND_LN_SLUGS,
    STAGE_A_SLUGS,
    _make_goal_pass,
)
from .osu_mania_fly_arena import (
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    LN_TAIL_WINDOWS,
    OD9_WINDOWS,
    OsuChart,
    _judge_window,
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
    _ensure_shared_bank,
)
from .osu_miss_reduction import _summarize_pool_evals
from .osu_optic_lobe_v7 import (
    OPTIC_V7_DEFAULT_CFG,
    OPTIC_V7_DIR,
    build_optic_v7_cfg,
    compute_optic_v7_streams,
    load_cached_optic_v7_stream,
    verify_multistrip_zero_gates,
)
from .osu_precision_push import (
    _score_episode_precision,
    _summarize_multispeed_precision,
)
from .osu_sub10_miss_goal import (
    _aggregate_autopsies_v5,
    _attach_mean_hold_ms,
    compute_miss_autopsy_v5,
)
from .osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    STREAMS_INTERP_DIR,
    STREAMS_S20_DIR,
    STREAMS_S25_DIR,
    STREAMS_S30_DIR,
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
# Constants, Paths, Optic-Lobe v7 Keys & Locked Challenger Defaults
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-5k-challenger-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "challenger_v7_20_30_weights.npz"
PRIOR_6B_SUMMARY_JSON = PRIOR_6B_OUT_DIR / "summary.json"
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\spaceseal\.gemini\antigravity\brain\92cc53f7-88cc-4bc8-939a-f4d5b5d8642a\scratch"
)

STAGE_A_V7_SPEEDS: tuple[float, ...] = (20.0, 28.0, 30.0)
CHALLENGER_MANC_TARGETS: tuple[tuple[str, float], ...] = (
    ("05_fd_another", 28.0),
    ("04_cc_omega", 28.0),
)

# Mandatory Phase 7 MB Necessity Thresholds (7-map S=28)
MB_MIN_ACC_VS_NAIVE: float = 0.12
MB_MIN_ACC_VS_ABLATED: float = 0.15
MB_MIN_MISS_DROP_VS_NAIVE: float = 0.12
MB_MIN_MISS_DROP_VS_ABLATED: float = 0.14

OPTIC_V7_KEYS: tuple[str, ...] = tuple(OPTIC_V7_DEFAULT_CFG.keys())

# Locked Optic-Lobe v7 + VNC challenger defaults matching winning arm `r14_m2_k03hi_lcdn0`
OPTIC_V7_CHALLENGER_PATCH: dict[str, float] = {
    "dn4_w": 0.01,
    "l1_w": 0.105,
    "tau_mi1_ms": 13.0,
    "vs_comp_gain_px": 16.0,
    "off_strip_mix": 0.0,
    "off_delay_px": 12.0,
    "off_pulse_amp": 0.45,
    "tau_off_snap_ms": 22.0,
}
OPTIC_V7_CHALLENGER_CFG: dict[str, float] = build_optic_v7_cfg(OPTIC_V7_CHALLENGER_PATCH)

CHALLENGER_V7_PATCH: dict[str, Any] = {
    **OPTIC_V7_CHALLENGER_CFG,
    "dn4_scales": [0.0041, 0.0061, 0.0096, 0.0029],
    "tau_vpn_ad_s": 0.028,
    "dg_vpn_sfa_ns": 0.17,
    "g_kc_mbon_exc_ns": 7.8,
    "g_kc_mbon_inh_ns": 7.8 * (3.73 / 2.80),
    "g_kcabp_ab_exc_ns": 5.3,
    "g_kcabp_ab_inh_ns": 5.3 * (3.73 / 2.80),
    "g_lc10_dn_ns": 0.0,
    "g_lc10_vnc_sustain": 0.25,
    "g_l2_off_ext_ns": 3.5,
    "tonic_hold_thresh": 0.18,
    "tonic_ref": 0.3538,
    "g_mbon35L_to_dn1_ns": 1.28,
    "g_mbon27L_to_dn2_ns": 1.12,
    "g_mbon27R_to_dn2_ns": 0.56,
    "g_m20_to_dn0_ns": 3.8,
    "g_mbon32L_to_dn3_ns": 1.72,
    "g_lal_to_dn3_ns": 1.30,
    "dg_ahp_dn_ns": 0.30,
    "g_manc_lc10_hold_ns": 6.0,
    "g_manc_l2_off_ext_ns": 6.0,
    "homeo_rate": 0.0009,
    "ltm_anchor_rate": 0.026,
}


def build_challenger_v7_cfg(patch: dict | None = None, **overrides: Any) -> dict[str, Any]:
    """Build a biophysical config on top of `ACCURACY_LIMIT_CFG` with Phase 7 Optic-v7 + VNC defaults."""
    cfg = build_accuracy_limit_cfg(CHALLENGER_V7_PATCH)
    if patch:
        cfg.update(patch)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def extract_optic_v7_cfg(cfg: dict[str, Any]) -> dict[str, float]:
    """Extract Optic-Lobe v7 parameters from a full brain+body config dictionary."""
    return build_optic_v7_cfg({k: cfg[k] for k in OPTIC_V7_KEYS if k in cfg})


CHALLENGER_V7_CFG: dict[str, Any] = build_challenger_v7_cfg()


# ---------------------------------------------------------------------------
# 1. Exact osu!mania 4K Combo, LN Tail, Concurrent-LN & Unused-Key Metrics
# ---------------------------------------------------------------------------

def compute_combo_and_ln_metrics(
    chart: OsuChart,
    downs_per_key: Iterable[np.ndarray],
    ups_per_key: Iterable[np.ndarray] | None = None,
    *,
    lead_in_ms: int = 0,
    rotate: bool = False,
) -> dict[str, Any]:
    """Compute exact osu!mania 4K `max_combo`, LN tail median/300+, concurrent-LN retention, tap hold, & unused keys.

    Matches `score_osu_4k` hit/tail matching identically, builds a sorted OD9 judgment
    timeline `(heads + LN tails)` with `combo = combo + 1 if code < 5 else 0`, and
    computes:
      - `max_combo` (int) & `total_judgments_chart` (int, `notes + lns`)
      - `ln_tail_median_ms` (float | None): median `(u_t - end_ms)` across matched LNs
      - `ln_tail_300p_rate` (float | None): fraction of all LNs with tail judgment `code <= 1` (`MAX` + `300`)
      - `ln_tail_max_rate` (float | None): fraction of all LNs with tail judgment `code == 0` (`MAX`)
      - `concurrent_ln_retention` (float | None): fraction of LNs overlapping >=1 other-lane
        note that hold cleanly to `tail_err >= -40.0 ms` (with head hit and `u_t > d_t`)
      - `tap_median_hold_ms` (float): median hold duration `(u_t - d_t)` across matched tap hits
      - `per_key_unused` (list[int]): unmatched key-down count `[k0, k1, k2, k3]`
    """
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

    notes_by_key: list[list] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)

    # Precompute which LNs overlap >=1 other-lane note in [start_ms, end_ms]
    other_starts_by_key: list[np.ndarray] = []
    other_ends_by_key: list[np.ndarray] = []
    for k in range(4):
        kn_other = [n for n in chart.notes if n.key != k]
        other_starts_by_key.append(np.asarray([n.start_ms for n in kn_other], dtype=np.float64))
        other_ends_by_key.append(
            np.asarray([n.end_ms if n.is_ln else n.start_ms for n in kn_other], dtype=np.float64)
        )

    timeline: list[tuple[float, int, int, int]] = []  # (time_ms, 0=head/1=tail, key, code)
    tail_errors_all: list[float] = []
    tap_holds: list[float] = []
    ln_tail_300p = 0
    ln_tail_max = 0
    n_lns = 0
    conc_ln_total = 0
    conc_ln_retained = 0
    per_key_unused = [0, 0, 0, 0]

    for k in range(4):
        kn = notes_by_key[k]
        dk = downs[k]
        uk = ups[k]
        if len(kn) == 0:
            per_key_unused[k] = int(len(dk))
            continue

        o_s = other_starts_by_key[k]
        o_e = other_ends_by_key[k]
        matched_count = 0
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

            if matched_idx >= 0:
                matched_count += 1
                dt_h = float(dk[matched_idx] - t_s)
                res_h = _judge_window(abs(dt_h), OD9_WINDOWS)
            else:
                res_h = 5

            timeline.append((t_s, 0, k, int(res_h)))

            if note.is_ln:
                n_lns += 1
                t_e = float(note.end_ms)
                is_conc = bool(len(o_s) > 0 and np.any((o_s <= t_e + 1e-6) & (o_e >= t_s - 1e-6)))
                if is_conc:
                    conc_ln_total += 1

                if res_h < 5 and matched_idx >= 0:
                    d_t = float(dk[matched_idx])
                    has_up = matched_idx < len(uk)
                    u_t = float(uk[matched_idx]) if has_up else float(chart.duration_ms)
                    dt_tail = u_t - t_e
                    if has_up and u_t > d_t:
                        tail_errors_all.append(dt_tail)
                    if u_t > d_t and abs(dt_tail) <= LN_TAIL_WINDOWS[4]:
                        res_t = _judge_window(abs(dt_tail), LN_TAIL_WINDOWS)
                    else:
                        res_t = 5
                    if is_conc and u_t > d_t and dt_tail >= -40.0:
                        conc_ln_retained += 1
                else:
                    res_t = 5

                if res_t <= 1:
                    ln_tail_300p += 1
                if res_t == 0:
                    ln_tail_max += 1
                timeline.append((t_e, 1, k, int(res_t)))
            else:
                if res_h < 5 and matched_idx >= 0 and matched_idx < len(uk):
                    hold = float(uk[matched_idx] - dk[matched_idx])
                    if hold > 0.0:
                        tap_holds.append(hold)

        per_key_unused[k] = max(0, int(len(dk)) - int(matched_count))

    timeline.sort(key=lambda item: (item[0], item[1], item[2]))
    combo = 0
    max_combo = 0
    for _t, _kind, _k, code in timeline:
        if code < 5:
            combo += 1
            if combo > max_combo:
                max_combo = combo
        else:
            combo = 0

    if not tap_holds:
        all_holds = [
            uk[: len(dk)] - dk[: len(uk)]
            for dk, uk in zip(downs, ups)
            if len(dk) > 0 and len(uk) > 0
        ]
        if all_holds:
            cat = np.concatenate(all_holds)
            tap_holds = [float(x) for x in cat if x > 0.0]

    return dict(
        max_combo=int(max_combo),
        total_judgments_chart=int(len(timeline)),
        ln_tail_median_ms=round(float(np.median(tail_errors_all)), 2) if tail_errors_all else None,
        ln_tail_300p_rate=round(float(ln_tail_300p / n_lns), 6) if n_lns > 0 else None,
        ln_tail_max_rate=round(float(ln_tail_max / n_lns), 6) if n_lns > 0 else None,
        ln_tail_300p_count=int(ln_tail_300p),
        ln_tail_max_count=int(ln_tail_max),
        lns_count=int(n_lns),
        concurrent_ln_retention=round(float(conc_ln_retained / conc_ln_total), 6) if conc_ln_total > 0 else None,
        concurrent_ln_retained=int(conc_ln_retained),
        concurrent_ln_total=int(conc_ln_total),
        tap_median_hold_ms=round(float(np.median(tap_holds)), 2) if tap_holds else 0.0,
        per_key_unused=per_key_unused,
        tail_errors_ms=[round(float(x), 2) for x in tail_errors_all],
        tap_holds_ms=[round(float(x), 2) for x in tap_holds],
    )


def _score_episode_challenger(
    chart: OsuChart,
    res: dict,
    lead_in_ms: int,
    scroll_speed: float,
    *,
    include_rotated: bool = True,
) -> dict:
    """Score episode with precision diagnostics + exact combo, LN tail & concurrent-LN metrics."""
    out = _score_episode_precision(chart, res, lead_in_ms, scroll_speed, include_rotated=include_rotated)
    cm = compute_combo_and_ln_metrics(chart, res["downs"], res["ups"], lead_in_ms=lead_in_ms, rotate=False)
    tr = out["trained"]
    tr["max_combo"] = cm["max_combo"]
    tr["total_judgments_chart"] = cm["total_judgments_chart"]
    tr["ln_tail_median_ms"] = cm["ln_tail_median_ms"]
    tr["ln_tail_300p_rate"] = cm["ln_tail_300p_rate"]
    tr["ln_tail_max_rate"] = cm["ln_tail_max_rate"]
    tr["ln_tail_300p_count"] = cm["ln_tail_300p_count"]
    tr["ln_tail_max_count"] = cm["ln_tail_max_count"]
    tr["concurrent_ln_retention"] = cm["concurrent_ln_retention"]
    tr["concurrent_ln_retained"] = cm["concurrent_ln_retained"]
    tr["concurrent_ln_total"] = cm["concurrent_ln_total"]
    tr["tap_median_hold_ms"] = cm["tap_median_hold_ms"]
    tr["per_key_unused"] = cm["per_key_unused"]
    # Keep concise summary without huge per-note arrays in JSON logs
    tr["_tail_errors_ms"] = cm["tail_errors_ms"]
    tr["_tap_holds_ms"] = cm["tap_holds_ms"]
    if include_rotated and "rotated" in out:
        cm_rot = compute_combo_and_ln_metrics(chart, res["downs"], res["ups"], lead_in_ms=lead_in_ms, rotate=True)
        out["rotated"]["max_combo"] = cm_rot["max_combo"]
    return out


def _aggregate_combo_ln_from_evals(evals: list[dict]) -> dict[str, Any]:
    """Aggregate exact `max_combo`, `ln_tail_median_ms`, `ln_tail_300p_rate`, `concurrent_ln_retention`, `tap_median_hold_ms`, `per_key_unused`."""
    max_combos = [int(e["trained"]["max_combo"]) for e in evals]
    ratios = [
        float(e["trained"]["max_combo"]) / max(int(e["trained"]["total_judgments_chart"]), 1)
        for e in evals
    ]
    all_tail_errs: list[float] = []
    all_tap_holds: list[float] = []
    t300p_cnt = 0
    tmax_cnt = 0
    lns_cnt = 0
    conc_ret = 0
    conc_tot = 0
    unused = [0, 0, 0, 0]

    for e in evals:
        tr = e["trained"]
        all_tail_errs.extend(tr.get("_tail_errors_ms", []))
        all_tap_holds.extend(tr.get("_tap_holds_ms", []))
        t300p_cnt += int(tr.get("ln_tail_300p_count", 0))
        tmax_cnt += int(tr.get("ln_tail_max_count", 0))
        lns_cnt += int(tr.get("lns", 0))
        conc_ret += int(tr.get("concurrent_ln_retained", 0))
        conc_tot += int(tr.get("concurrent_ln_total", 0))
        pk = tr.get("per_key_unused", [0, 0, 0, 0])
        for k in range(4):
            unused[k] += int(pk[k])

    return dict(
        max_combo_peak=int(max(max_combos)) if max_combos else 0,
        max_combo_mean=round(float(np.mean(max_combos)), 1) if max_combos else 0.0,
        max_combo_norm_mean=round(float(np.mean(ratios)), 6) if ratios else 0.0,
        ln_tail_median_ms=round(float(np.median(all_tail_errs)), 2) if all_tail_errs else None,
        ln_tail_300p_rate=round(float(t300p_cnt / lns_cnt), 6) if lns_cnt > 0 else None,
        ln_tail_max_rate=round(float(tmax_cnt / lns_cnt), 6) if lns_cnt > 0 else None,
        concurrent_ln_retention=round(float(conc_ret / conc_tot), 6) if conc_tot > 0 else None,
        concurrent_ln_retained=int(conc_ret),
        concurrent_ln_total=int(conc_tot),
        tap_median_hold_ms=round(float(np.median(all_tap_holds)), 2) if all_tap_holds else 0.0,
        per_key_unused=unused,
    )


def _strip_private_eval_arrays(ev: dict) -> dict:
    """Remove bulky `_tail_errors_ms` / `_tap_holds_ms` lists before serializing to JSON."""
    cleaned = dict(ev)
    if "trained" in cleaned and isinstance(cleaned["trained"], dict):
        tr = dict(cleaned["trained"])
        tr.pop("_tail_errors_ms", None)
        tr.pop("_tap_holds_ms", None)
        cleaned["trained"] = tr
    return cleaned


def _summarize_multispeed_challenger(
    by_speed_evals: dict[float, list[dict]],
    by_speed_vo: dict[float, list[dict]] | None = None,
) -> dict[str, Any]:
    """Summarize 4-speed metrics including precision, combo, LN tail median, concurrent LN, & tap median hold."""
    ms = _summarize_multispeed_precision(by_speed_evals, by_speed_vo)
    all_evals: list[dict] = []
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        evs = by_speed_evals[spd]
        ms["per_speed"][sk].update(_aggregate_combo_ln_from_evals(evs))
        all_evals.extend(evs)
    ms["overall"].update(_aggregate_combo_ln_from_evals(all_evals))
    return ms


# ---------------------------------------------------------------------------
# 2. Optic-Lobe v7 Cache Loader & Memoized Stream Computation
# ---------------------------------------------------------------------------

def load_optic_v7_pool_caches(
    pool_dir: Path = POOL_DIR,
    speeds: tuple[float, ...] = ANCHOR_SPEEDS,
    *,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    verify_sha: bool = False,
) -> dict[tuple[str, float], dict[str, Any]]:
    """Load all cached 4-strip BoxEye `(s_hit, s_pre, s_mid, s_hi)` `.npz` streams for the 7-map pool."""
    out: dict[tuple[str, float], dict[str, Any]] = {}
    for slug, fname, _star in USER_POOL_MAPS:
        ch = parse_osu_4k(pool_dir / fname)
        for spd in speeds:
            out[(slug, float(spd))] = load_cached_optic_v7_stream(
                ch, slug, float(spd), cache_dir=optic_v7_dir, verify_sha=verify_sha
            )
    return out


def get_optic_v7_eff_fast(
    cache: dict[tuple, tuple[np.ndarray, np.ndarray]],
    slug: str,
    spd: float,
    enc: dict,
    v7_enc: dict,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Memoize `compute_optic_v7_streams` `(dn4_eff, tonic4_signed)` per `(slug, speed, optic_v7_cfg)`."""
    vcfg = extract_optic_v7_cfg(cfg)
    key = (
        slug,
        round(float(spd), 4),
        tuple((k, round(float(vcfg[k]), 6)) for k in OPTIC_V7_KEYS),
    )
    pair = cache.get(key)
    if pair is None:
        res = compute_optic_v7_streams(
            enc["dn4"],
            v7_enc["s_hit"],
            v7_enc["s_pre"],
            v7_enc["s_mid"],
            v7_enc["s_hi"],
            vcfg,
        )
        pair = (res["dn4_eff"], res["tonic4_signed"])
        cache[key] = pair
    return pair


# ---------------------------------------------------------------------------
# 3. Stage A: Quick Scale-Calibration Diagnostic + B = 32 GPU Sweep
# ---------------------------------------------------------------------------

_R_INH = 3.73 / 2.80

# Key order: (k0=L1/D, k1=L3/F, k2=L0/J, k3=L2/K). Smaller scale = stronger visual drive.
_SC_6B = [0.0045, 0.0049, 0.0078, 0.0033]
_SC_RESC_A = [0.0042, 0.0052, 0.0082, 0.0031]
_SC_RESC_B = [0.0040, 0.0054, 0.0084, 0.0030]
_SC_RESC_C = [0.0043, 0.0051, 0.0080, 0.0031]
_SC_BAL_D = [0.0041, 0.0050, 0.0080, 0.0030]


def _mb_patch(
    exc: float = 7.6,
    ab_exc: float = 5.2,
    base: float = 0.53,
    bgi: float = 0.58,
    k_inh: float = 15.0,
    cost: float = 0.016,
) -> dict[str, float]:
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


def _build_stage_a_specs() -> list[dict[str, Any]]:
    """Build 32 biological Optic-Lobe v7 + Premotor Re-Balancing candidate configs."""
    specs: list[dict[str, Any]] = []

    # (name, lw, dw, mi, vcg, omix, odel, lcs, ext, th, lcdn, sc, m20_0, m32_3, m35_1, m27_2, ahp, gvis, gvpn, vad, sfa, mb)
    rows = [
        # --- Group 1 (01..16): Optic-Lobe v7 l1_w + L2 OFF extensor-snap + LC10 hold sweep ---
        ("p7_01_lw075_ext35_th18", 0.075, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_02_lw085_ext35_th18", 0.085, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_03_lw095_ext35_th18", 0.095, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_04_lw105_ext35_th18", 0.105, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_05_lw115_ext35_th18", 0.115, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_06_lw095_ext25_lcs18", 0.095, 0.010, 13.0, 16.0, 0.00, 10.0, 0.18, 2.5, 0.16, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_07_lw095_ext30_lcs22", 0.095, 0.010, 13.0, 16.0, 0.00, 11.0, 0.22, 3.0, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_08_lw095_ext40_lcs26", 0.095, 0.010, 13.0, 16.0, 0.00, 14.0, 0.26, 4.0, 0.22, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_09_lw100_mix20_od10", 0.100, 0.010, 13.0, 16.0, 0.20, 10.0, 0.22, 3.5, 0.18, 0.4, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_10_lw100_mix30_od14", 0.100, 0.010, 13.0, 16.0, 0.30, 14.0, 0.26, 4.0, 0.16, 0.4, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_11_lw090_dw005_vs18", 0.090, 0.005, 13.0, 18.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_12_lw105_dw005_vs16", 0.105, 0.005, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_13_lw100_mi115_vs16", 0.100, 0.010, 11.5, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_14_lw090_mi145_vs14", 0.090, 0.010, 14.5, 14.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_15_lw100_vs20_lcs26", 0.100, 0.010, 13.0, 20.0, 0.00, 12.0, 0.26, 3.5, 0.16, 0.4, _SC_RESC_A, 3.50, 1.48, 1.60, 1.45, 0.30, 0.70, 1.54, 0.030, 0.18, _mb_patch()),
        ("p7_16_lw095_6b_sc_ref",  0.095, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_6B,     3.30, 1.35, 1.90, 1.70, 0.26, 0.70, 1.54, 0.030, 0.18, _mb_patch(7.5, 5.1)),

        # --- Group 2 (17..32): Premotor Re-Balancing (k0/k3 rescue + k1/k2 damping) & MB/AHP ---
        ("p7_17_rescB_lw095_ahp30", 0.095, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_B, 3.60, 1.55, 1.50, 1.35, 0.30, 0.68, 1.55, 0.028, 0.17, _mb_patch(7.8, 5.3)),
        ("p7_18_rescB_lw105_ahp32", 0.105, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_B, 3.65, 1.55, 1.45, 1.30, 0.32, 0.68, 1.56, 0.028, 0.17, _mb_patch(8.0, 5.4)),
        ("p7_19_rescC_lw095_ahp28", 0.095, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_C, 3.45, 1.45, 1.65, 1.45, 0.28, 0.70, 1.54, 0.028, 0.17, _mb_patch(7.8, 5.3)),
        ("p7_20_rescC_lw105_ahp30", 0.105, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_C, 3.50, 1.50, 1.60, 1.40, 0.30, 0.70, 1.54, 0.028, 0.17, _mb_patch(7.8, 5.3)),
        ("p7_21_balD_lw095_mb80",   0.095, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_BAL_D,  3.55, 1.52, 1.55, 1.40, 0.30, 0.68, 1.56, 0.028, 0.16, _mb_patch(8.0, 5.4, 0.53, 0.58, 15.5, 0.016)),
        ("p7_22_balD_lw105_mb82",   0.105, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_BAL_D,  3.65, 1.58, 1.50, 1.35, 0.30, 0.67, 1.56, 0.027, 0.16, _mb_patch(8.2, 5.5, 0.52, 0.59, 16.0, 0.017)),
        ("p7_23_rescA_lw085_mb82",  0.085, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.60, 1.55, 1.55, 1.40, 0.28, 0.66, 1.56, 0.027, 0.16, _mb_patch(8.2, 5.5, 0.53, 0.58, 15.5, 0.016)),
        ("p7_24_rescA_lw090_ahp34", 0.090, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.55, 1.50, 1.50, 1.35, 0.34, 0.68, 1.55, 0.028, 0.17, _mb_patch(7.8, 5.3, 0.52, 0.59, 16.0, 0.017)),
        ("p7_25_rescB_lw090_ahp36", 0.090, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_B, 3.65, 1.55, 1.45, 1.30, 0.36, 0.68, 1.56, 0.028, 0.17, _mb_patch(8.0, 5.4, 0.52, 0.59, 16.0, 0.017)),
        ("p7_26_rescA_lw095_fastrec", 0.095, 0.010, 12.0, 16.0, 0.00, 12.0, 0.24, 3.5, 0.18, 0.3, _SC_RESC_A, 3.55, 1.52, 1.55, 1.40, 0.28, 0.68, 1.56, 0.026, 0.16, _mb_patch(8.0, 5.4, 0.53, 0.58, 15.0, 0.016)),
        ("p7_27_rescB_lw100_lcs26", 0.100, 0.010, 12.5, 17.0, 0.00, 12.0, 0.26, 4.0, 0.16, 0.4, _SC_RESC_B, 3.70, 1.60, 1.50, 1.35, 0.30, 0.68, 1.56, 0.026, 0.16, _mb_patch(8.0, 5.4, 0.52, 0.58, 15.5, 0.016)),
        ("p7_28_rescC_lw085_dw005", 0.085, 0.005, 13.0, 16.0, 0.00, 12.0, 0.22, 3.0, 0.18, 0.3, _SC_RESC_C, 3.55, 1.50, 1.55, 1.40, 0.30, 0.67, 1.55, 0.028, 0.17, _mb_patch(8.0, 5.4, 0.53, 0.58, 15.5, 0.016)),
        ("p7_29_balD_lw095_mix15",  0.095, 0.010, 13.0, 16.0, 0.15, 12.0, 0.24, 3.5, 0.18, 0.3, _SC_BAL_D,  3.60, 1.52, 1.55, 1.40, 0.30, 0.68, 1.56, 0.027, 0.16, _mb_patch(8.0, 5.4, 0.52, 0.58, 15.5, 0.016)),
        ("p7_30_rescA_lw110_ahp32", 0.110, 0.010, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_A, 3.55, 1.50, 1.50, 1.35, 0.32, 0.68, 1.55, 0.028, 0.17, _mb_patch(8.0, 5.4, 0.52, 0.59, 16.0, 0.017)),
        ("p7_31_rescB_lw080_mb84",  0.080, 0.005, 13.0, 16.0, 0.00, 12.0, 0.22, 3.5, 0.18, 0.3, _SC_RESC_B, 3.70, 1.60, 1.50, 1.35, 0.30, 0.65, 1.57, 0.026, 0.16, _mb_patch(8.4, 5.6, 0.52, 0.59, 16.0, 0.017)),
        ("p7_32_6b_opt_ext30",      0.110, 0.010, 13.0, 16.0, 0.00, 11.0, 0.20, 3.0, 0.20, 0.3, _SC_6B,     3.45, 1.45, 1.70, 1.50, 0.28, 0.70, 1.54, 0.028, 0.18, _mb_patch(7.6, 5.2, 0.53, 0.58, 15.0, 0.016)),
    ]

    for (
        nm, lw, dw, mi, vcg, omix, odel, lcs, ext, th, lcdn, sc,
        m20_0, m32_3, m35_1, m27_2, ahp, gvis, gvpn, vad, sfa, mb
    ) in rows:
        specs.append({
            "name": nm,
            "l1_w": lw,
            "dn4_w": dw,
            "tau_mi1_ms": mi,
            "vs_comp_gain_px": vcg,
            "off_strip_mix": omix,
            "off_delay_px": odel,
            "g_lc10_vnc_sustain": lcs,
            "g_l2_off_ext_ns": ext,
            "tonic_hold_thresh": th,
            "g_lc10_dn_ns": lcdn,
            "tonic_ref": 0.3538,
            "dn4_scales": sc,
            "g_m20_to_dn0_ns": m20_0,
            "g_mbon32L_to_dn3_ns": m32_3,
            "g_mbon35L_to_dn1_ns": m35_1,
            "g_mbon27L_to_dn2_ns": m27_2,
            "g_mbon27R_to_dn2_ns": round(0.5 * m27_2, 4),
            "g_lal_to_dn3_ns": 1.30,
            "dg_ahp_dn_ns": ahp,
            "g_vis_dn_ns": gvis,
            "g_vpn_dn_drive_ns": gvpn,
            "tau_vpn_ad_s": vad,
            "dg_vpn_sfa_ns": sfa,
            **mb,
        })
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
    """Run B=32 Stage A sweep (2 shaping passes + Naive & MB-Ablated checks) on `STAGE_A_SLUGS` x `S=20, 28, 30`."""
    t0 = time.perf_counter()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    st_prior = load_trained_weights_npz(PRIOR_6B_WEIGHTS_NPZ, seed=seed)
    B = len(STAGE_A_SPECS)
    cfgs = [build_challenger_v7_cfg(spec) for spec in STAGE_A_SPECS]
    arm_states = [st_prior for _ in range(B)]
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    max_chunk_replay_s = 0.0

    # 2 quick multi-speed shaping passes over STAGE_A_SLUGS (S=20, 30) so premotor & MB adapt to Optic-v7
    stage_a_passes = [
        (1, 20.0, 3.2, 0.30, 0.42, PREC_W5_OD9, PREC_U6_A),
        (2, 30.0, 1.8, 0.34, 0.32, PREC_W5_OD9, PREC_U6_A),
    ]
    for p_num, spd_p, rate_p, omit_p, miss_p, w5_p, u6_p in stage_a_passes:
        tp0 = time.perf_counter()
        for slug in STAGE_A_SLUGS:
            mi, _star, _chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd_p))]
            v7_enc = v7_cache[(slug, float(spd_p))]
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd_p, enc, v7_enc, cfgs[b]) for b in range(B)]
            dn4_list = [p[0] for p in pairs]
            t4_list = [p[1] for p in pairs]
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
                    shaping_windows_5=w5_p,
                    shaping_utility_6=u6_p,
                )
                for b in range(B)
            ]
            res_b = bank.run_shared_batch(
                (slug, float(spd_p)),
                eps,
                dn4_per_arm=dn4_list,
                tonic4_per_arm=t4_list,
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

    # Evaluate Trained, Naive (w=None), & MB-Ablated (kc_syn_scale=0.0) across STAGE_A_SLUGS x S=20, 28, 30
    arm_tr_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_nv_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_ab_evals: list[list[dict]] = [[] for _ in range(B)]
    arm_tr_autopsy: list[list[dict]] = [[] for _ in range(B)]
    arm_s20_dt: list[list[float]] = [[] for _ in range(B)]
    arm_s30_dt: list[list[float]] = [[] for _ in range(B)]

    for spd in STAGE_A_V7_SPEEDS:
        for slug in STAGE_A_SLUGS:
            mi, _star, chart = bank.chart_by_slug[slug]
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, cfgs[b]) for b in range(B)]
            dn4_list = [p[0] for p in pairs]
            t4_list = [p[1] for p in pairs]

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
                    if label == "trained":
                        arm_tr_autopsy[b].append(
                            compute_miss_autopsy_v5(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                        )
                        dt_m = ev["trained"]["precision"].get("mean_dt_ms")
                        if dt_m is not None:
                            if abs(spd - 20.0) < 1e-6:
                                arm_s20_dt[b].append(float(dt_m))
                            elif abs(spd - 30.0) < 1e-6:
                                arm_s30_dt[b].append(float(dt_m))
            print(f"  [Stage A Eval] {slug} S={int(spd)} (Trained+Naive+Ablated B={B}) done", flush=True)

    rows = []
    for b, spec in enumerate(STAGE_A_SPECS):
        tr_sm = _summarize_pool_evals(arm_tr_evals[b])
        nv_sm = _summarize_pool_evals(arm_nv_evals[b])
        ab_sm = _summarize_pool_evals(arm_ab_evals[b])
        au_sm = _aggregate_autopsies_v5(arm_tr_autopsy[b])
        cmb = _aggregate_combo_ln_from_evals(arm_tr_evals[b])
        tr_pr = [r["trained"]["precision"] for r in arm_tr_evals[b]]
        mean_dt = float(np.mean([p["mean_dt_ms"] for p in tr_pr if p.get("mean_dt_ms") is not None]))
        dt_20 = float(np.mean(arm_s20_dt[b])) if arm_s20_dt[b] else 0.0
        dt_30 = float(np.mean(arm_s30_dt[b])) if arm_s30_dt[b] else 0.0
        dt_drift_20_30 = abs(dt_20 - dt_30)
        j_sum = np.asarray(tr_sm["judgment_counts"], dtype=np.int64)
        share_300_plus = float((j_sum[0] + j_sum[1]) / max(int(j_sum.sum()), 1))

        d_nv_acc = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        d_nv_miss = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        d_ab_acc = float(tr_sm["combined_lazer_acc"] - ab_sm["combined_lazer_acc"])
        d_ab_miss = float(ab_sm["miss_rate"] - tr_sm["miss_rate"])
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
                    mean_dt_ms=round(mean_dt, 2),
                    dt_s20_ms=round(dt_20, 2),
                    dt_s30_ms=round(dt_30, 2),
                    dt_drift_20_30_ms=round(dt_drift_20_30, 2),
                    rotated_acc=round(tr_sm["rotated_lazer_acc"], 6),
                    rot_margin=round(rot_margin, 6),
                    per_lane=tr_sm["per_lane_hit_rate"],
                    gap_hit_rate=au_sm["gap_hit_rate"],
                    miss_causes=au_sm["miss_causes"],
                    judgment_counts=tr_sm["judgment_counts"],
                    **cmb,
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
            )
        )

    eligible = [
        r for r in rows
        if r["mb_acc_gain_vs_naive"] >= MB_MIN_ACC_VS_NAIVE
        and r["mb_acc_gain_vs_ablated"] >= MB_MIN_ACC_VS_ABLATED
        and r["mb_miss_drop_vs_naive"] >= MB_MIN_MISS_DROP_VS_NAIVE
        and r["mb_miss_drop_vs_ablated"] >= MB_MIN_MISS_DROP_VS_ABLATED
        and r["trained"]["dn_n"] <= 1.30
        and r["trained"]["rot_margin"] >= 0.45
    ]
    if not eligible:
        eligible = [
            r for r in rows
            if r["mb_acc_gain_vs_naive"] >= 0.10
            and r["mb_acc_gain_vs_ablated"] >= 0.12
            and r["trained"]["dn_n"] <= 1.32
        ]
    if not eligible:
        eligible = rows

    def _stage_a_score(r: dict) -> float:
        tr = r["trained"]
        conc = tr["concurrent_ln_retention"] if tr["concurrent_ln_retention"] is not None else tr["ln_cov"]
        tail_pen = 0.001 * max(0.0, abs(tr["ln_tail_median_ms"] or 0.0) - 15.0)
        return (
            float(tr["acc"])
            - 0.50 * float(tr["miss_rate"])
            + 0.10 * float(tr["exact"])
            + 0.08 * float(tr["share_300_plus"])
            + 0.08 * float(conc)
            + 0.06 * float(tr["max_combo_norm_mean"])
            - tail_pen
        )

    ranked = sorted(eligible, key=_stage_a_score, reverse=True)
    top6 = [r["name"] for r in ranked[:6]]

    for i, r in enumerate(ranked[:12]):
        tr = r["trained"]
        print(
            f"  [A #{i+1:02d}] {r['name']:26s}: acc={tr['acc']*100:5.2f}% miss={tr['miss_rate']*100:5.2f}% "
            f"ex={tr['exact']*100:5.2f}% cmb_pk={tr['max_combo_peak']:4d} (mean={tr['max_combo_mean']:6.1f}) "
            f"ln_cov={tr['ln_cov']*100:4.1f}% conc={(tr['concurrent_ln_retention'] or 0)*100:4.1f}% "
            f"tail_med={tr['ln_tail_median_ms']}ms tap_hold={tr['tap_median_hold_ms']}ms "
            f"dt20/30={tr['dt_s20_ms']:+.1f}/{tr['dt_s30_ms']:+.1f} "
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
# 4. Stage B & Final Gates: 19/19 Biophysical + Optic-v7 Zero/Blank/Steady/Ramp/Tonic + Parity
# ---------------------------------------------------------------------------

def verify_optic_v7_brain_gates(
    cfg: dict[str, Any],
    *,
    connectomes=None,
    fast_conn: dict | None = None,
    init_state=None,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
) -> dict[str, Any]:
    """Verify `verify_multistrip_zero_gates`, Optic-Lobe v7 `0/0/0` blank/steady/ramp gate, & `04_cc_omega` tonic7 gate."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)

    vcfg = extract_optic_v7_cfg(cfg)
    ms_zero = verify_multistrip_zero_gates(tol=1e-6)

    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    z4 = np.zeros((n5, 4), dtype=np.float32)
    ov7_blank = compute_optic_v7_streams(z4, z4, z4, z4, z4, vcfg)
    blank_exact_zero = bool(
        np.array_equal(ov7_blank["dn4_eff"], z4)
        and np.array_equal(ov7_blank["tonic4_signed"], z4)
    )
    r_blank = run_v2_fast_cpu(
        kl_b, kr_b, ov7_blank["dn4_eff"], t_empty,
        seed=9301, rng_seed=9301, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=ov7_blank["tonic4_signed"], kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    s_st = np.full((n5, 4), 0.35, dtype=np.float32)
    ov7_steady = compute_optic_v7_streams(d4_s, s_st, s_st, s_st, s_st, vcfg)
    r_steady = run_v2_fast_cpu(
        kl_s, kr_s, ov7_steady["dn4_eff"], t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=ov7_steady["tonic4_signed"], kc_substeps_per_ms=1,
    )
    steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_steady["downs"]))

    s_ramp = np.full((n5, 4), 0.35, dtype=np.float32)
    s_ramp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
    ov7_ramp = compute_optic_v7_streams(d4_s, s_ramp, s_ramp, s_ramp, s_ramp, vcfg)
    r_ramp = run_v2_fast_cpu(
        kl_s, kr_s, ov7_ramp["dn4_eff"], t_empty,
        seed=9303, rng_seed=9303, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=ov7_ramp["tonic4_signed"], kc_substeps_per_ms=1,
    )
    ramp_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_ramp["downs"]))

    # Tonic7 LN-hold gate on 04_cc_omega (S=28): LC10/L2-OFF ON vs OFF
    ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    enc_om = load_cached_speed_stream(ch_om, "04_cc_omega", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
    v7_om = load_cached_optic_v7_stream(ch_om, "04_cc_omega", 28.0, cache_dir=optic_v7_dir, verify_sha=False)
    ov7_om = compute_optic_v7_streams(
        enc_om["dn4"], v7_om["s_hit"], v7_om["s_pre"], v7_om["s_mid"], v7_om["s_hi"], vcfg
    )
    aud_om = synthesize_chart_audio_1ms(
        ch_om, int(enc_om["frames"]) * 5, lead_in_ms=int(enc_om["lead_in_ms"]), seed=8104
    ).astype(np.float32)

    cfg_no_tonic = dict(cfg, g_lc10_dn_ns=0.0, g_lc10_vnc_sustain=0.0, g_l2_off_ext_ns=0.0)
    r_no_ton = run_v2_fast_cpu(
        enc_om["kc_l"], enc_om["kc_r"], ov7_om["dn4_eff"], enc_om["targets_per_key"],
        seed=8104, rng_seed=8104, training=False, init_state=init_state,
        cfg=cfg_no_tonic, connectomes=connectomes, fast_conn=fast_conn,
        aud_band=aud_om, tonic4=ov7_om["tonic4_signed"],
        ln_intervals_per_key=enc_om["ln_intervals_per_key"], kc_substeps_per_ms=1,
    )
    sc_no_ton = score_osu_4k(ch_om, r_no_ton["downs"], r_no_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))

    r_ton = run_v2_fast_cpu(
        enc_om["kc_l"], enc_om["kc_r"], ov7_om["dn4_eff"], enc_om["targets_per_key"],
        seed=8104, rng_seed=8104, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        aud_band=aud_om, tonic4=ov7_om["tonic4_signed"],
        ln_intervals_per_key=enc_om["ln_intervals_per_key"], kc_substeps_per_ms=1,
    )
    sc_ton = score_osu_4k(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))
    cm_ton = compute_combo_and_ln_metrics(ch_om, r_ton["downs"], r_ton["ups"], lead_in_ms=int(enc_om["lead_in_ms"]))

    vmin = min(float(r_blank["v_min_mv"]), float(r_steady["v_min_mv"]), float(r_ramp["v_min_mv"]), float(r_ton["v_min_mv"]))
    vmax = max(float(r_blank["v_max_mv"]), float(r_steady["v_max_mv"]), float(r_ramp["v_max_mv"]), float(r_ton["v_max_mv"]))
    cov_off = float(sc_no_ton["ln_hold_coverage"] or 0.0)
    cov_on = float(sc_ton["ln_hold_coverage"] or 0.0)

    dn4_eff_gate = dict(
        passed=bool(
            ms_zero.get("passed", False)
            and blank_exact_zero
            and blank_presses == 0
            and steady_ge05s_presses == 0
            and ramp_ge05s_presses == 0
        ),
        multistrip_zero=ms_zero,
        blank_exact_zero=blank_exact_zero,
        blank_presses=blank_presses,
        steady_ge05s_presses=steady_ge05s_presses,
        ramp_ge05s_presses=ramp_ge05s_presses,
        v_min_mv=round(vmin, 3),
        v_max_mv=round(vmax, 3),
    )
    tonic_gate = dict(
        passed=bool(
            cov_on > cov_off + 0.05
            and E_K_MV <= vmin <= vmax <= E_EXC_MV
        ),
        omega_no_tonic=dict(
            ln_hold_coverage=round(cov_off, 4),
            combined_lazer_acc=round(float(sc_no_ton["combined_lazer_acc"]), 6),
        ),
        omega_with_tonic=dict(
            ln_hold_coverage=round(cov_on, 4),
            combined_lazer_acc=round(float(sc_ton["combined_lazer_acc"]), 6),
            ln_tail_median_ms=cm_ton["ln_tail_median_ms"],
        ),
    )
    return dict(
        passed=bool(dn4_eff_gate["passed"] and tonic_gate["passed"]),
        dn4_eff_gate=dn4_eff_gate,
        tonic_gate=tonic_gate,
    )


def verify_challenger_v7_gates_and_parity(
    *,
    conns=None,
    fconn: dict | None = None,
    init_state=None,
    cfg: dict[str, Any] | None = None,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Verify `19/19` biophysical gates + Optic-Lobe v7 zero/blank/steady/ramp/tonic gates + CPU/GPU parity."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(PRIOR_6B_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = CHALLENGER_V7_CFG

    gate_rep = verify_all_v2_gates_fast(
        cfg,
        connectomes=conns,
        max_workers=6,
        fast_fail=False,
        check_dn4_eff_blank=False,
        check_tonic=False,
        init_state=init_state,
        pool_dir=pool_dir,
        streams_dir=STREAMS_S28_DIR,
    )
    v7_gates = verify_optic_v7_brain_gates(
        cfg,
        connectomes=conns,
        fast_conn=fconn,
        init_state=init_state,
        pool_dir=pool_dir,
        optic_v7_dir=optic_v7_dir,
    )

    vcfg = extract_optic_v7_cfg(cfg)
    gpu1 = bank.get_engine(1) if bank is not None else Level5V2SharedStreamGPU(
        1, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
    )
    slug_to_fn = {s: fn for s, fn, _ in USER_POOL_MAPS}
    parity: dict[str, dict[str, float]] = {}

    for slug in ("05_fd_another", "04_cc_omega"):
        ch = parse_osu_4k(pool_dir / slug_to_fn[slug])
        enc = load_cached_speed_stream(ch, slug, 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
        v7_enc = load_cached_optic_v7_stream(ch, slug, 28.0, cache_dir=optic_v7_dir, verify_sha=False)
        lead = int(enc["lead_in_ms"])
        aud = synthesize_chart_audio_1ms(ch, int(enc["frames"]) * 5, lead_in_ms=lead, seed=8200).astype(np.float32)
        ov7 = compute_optic_v7_streams(
            enc["dn4"], v7_enc["s_hit"], v7_enc["s_pre"], v7_enc["s_mid"], v7_enc["s_hi"], vcfg
        )
        rc = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], ov7["dn4_eff"], enc["targets_per_key"],
            seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud,
            tonic4=ov7["tonic4_signed"], ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        rg = gpu1.run_shared_batch(
            [dict(
                targets_per_key=enc["targets_per_key"],
                ln_intervals_per_key=enc["ln_intervals_per_key"],
                seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            )],
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], aud_band=aud,
            dn4_shared=ov7["dn4_eff"], tonic4_shared=ov7["tonic4_signed"], skip_scoring=False,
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
    all_19 = bool(gate_rep["all_19_gates_passed"])
    return dict(
        all_19_gates_passed=all_19,
        gates_19=gate_rep["gates"],
        v2_coupled_zero_spontaneous=gate_rep["details"]["v2_coupled_zero_spontaneous"],
        dn4_eff_gate=v7_gates["dn4_eff_gate"],
        tonic_gate=v7_gates["tonic_gate"],
        cuda_vs_cpu_parity=parity,
        parity_ok=parity_ok,
        gate_wall_s=gate_rep["wall_s"],
        passed=bool(all_19 and v7_gates["passed"] and parity_ok),
    )


def run_stage_b(
    *,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
) -> dict[str, Any]:
    """Screen Top 6 Stage A configs concurrently via `verify_candidates_parallel` + Optic-Lobe v7 zero/tonic gates."""
    t0 = time.perf_counter()
    sa_path = scratch_dir / "stage_a.json"
    if not sa_path.exists():
        raise FileNotFoundError(f"Run Stage A first: missing {sa_path}")
    sa = json.loads(sa_path.read_text(encoding="utf8"))
    top6_names = sa["top6"]
    spec_map = {s["name"]: s for s in STAGE_A_SPECS}
    top6_specs = [spec_map[nm] for nm in top6_names]
    top6_cfgs = [build_challenger_v7_cfg(sp) for sp in top6_specs]

    st_prior = load_trained_weights_npz(PRIOR_6B_WEIGHTS_NPZ, seed=seed)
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
            f"  [Stage B] {name}: 19/19={ok19} | v7_0/0/0={v7_rep['dn4_eff_gate']['passed']} "
            f"| v7_tonic={v7_rep['tonic_gate']['passed']} | all={ok_all} ({rep.get('wall_s', 0.0):.1f}s)",
            flush=True,
        )
        results.append(dict(name=name, spec=spec, report=rep, v7_gates=v7_rep, all_passed=ok_all))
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
# 5. Stage C: B = 32 Multi-Speed (S = 20, 25, 28, 30) Combo & Accuracy Campaign
# ---------------------------------------------------------------------------

def _schedule_warm_challenger(
    n_passes: int = 12,
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    rate_hi: float = 4.2,
    rate_lo: float = 0.65,
    omit_lo: float = 0.28,
    omit_hi: float = 0.36,
    miss_hi: float = 0.46,
    miss_lo: float = 0.24,
) -> list[dict]:
    """12-to-14-pass warm-start OD9-bounded schedule mixing miss-first bridge + `300+` precision."""
    passes: list[dict] = []
    for i in range(n_passes):
        frac = i / max(n_passes - 1, 1)
        rate = rate_hi * ((rate_lo / rate_hi) ** frac)
        omit = omit_lo + (omit_hi - omit_lo) * frac
        miss = miss_hi + (miss_lo - miss_hi) * frac
        if i == 0:
            win_i, util_i = PREC_W5_BRIDGE, PREC_U6_BRIDGE
            spds, slugs, stg = _rot_speeds(0), None, "warm_s1_bridge"
        elif i == 1:
            win_i, util_i = LIMIT_STAGE2_W5, LIMIT_STAGE2_U6
            spds, slugs, stg = _rot_speeds(1), HARD_AND_LN_SLUGS, "warm_s2_hard"
        elif i == 3:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(2), LN_FOCUS_SLUGS, "warm_s3_ln"
        elif i == 5:
            win_i, util_i = w5, u6
            spds, slugs, stg = (20.0,) * 7, HARD_AND_LN_SLUGS, "warm_s3_s20_hard"
        elif i == 7:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(3, offset=1), DENSE_PRIORITY_SLUGS, "warm_s3_dense"
        elif i == 9 and n_passes >= 12:
            win_i, util_i = w5, u6
            spds, slugs, stg = (25.0,) * 7, LN_FOCUS_SLUGS, "warm_s3_s25_ln"
        else:
            win_i, util_i = w5, u6
            spds, slugs, stg = _rot_speeds(i, offset=i // 4), None, "warm_s3_prec"
        passes.append(
            _make_goal_pass(i + 1, stg, win_i, util_i, round(rate, 3), round(omit, 3), round(miss, 3), spds, slugs=slugs)
        )
    return passes


def _schedule_naive_challenger(
    n_passes: int = 14,
    w5: tuple[float, ...] = PREC_W5_OD9,
    u6: tuple[float, ...] = PREC_U6_A,
    omit_hi: float = 0.35,
    miss_hi: float = 0.72,
) -> list[dict]:
    """12-to-14-pass from-scratch (`w=None`) miss-first -> `300+` precision OD9-bounded schedule."""
    o0 = max(0.20, omit_hi - 0.11)
    o1 = max(0.24, omit_hi - 0.06)
    base = [
        _make_goal_pass(1, "nv_stage1_hit", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 11.0, o0, miss_hi, _rot_speeds(0)),
        _make_goal_pass(2, "nv_stage1_hit", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 9.0, o0, miss_hi * 0.94, _rot_speeds(1)),
        _make_goal_pass(3, "nv_stage1_s20", LIMIT_STAGE1_W5, LIMIT_STAGE1_U6, 7.5, o0, miss_hi * 0.92, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(4, "nv_stage2_tight", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 6.0, o1, miss_hi * 0.78, _rot_speeds(2)),
        _make_goal_pass(5, "nv_stage2_dense", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 4.8, o1, miss_hi * 0.70, _rot_speeds(3), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(6, "nv_stage2_ln", LIMIT_STAGE2_W5, LIMIT_STAGE2_U6, 3.8, o1, miss_hi * 0.60, _rot_speeds(0, offset=1), slugs=LN_FOCUS_SLUGS),
        _make_goal_pass(7, "nv_stage3_prec", w5, u6, 3.0, omit_hi * 0.92, miss_hi * 0.50, _rot_speeds(1, offset=1)),
        _make_goal_pass(8, "nv_stage3_s20", w5, u6, 2.3, omit_hi * 0.95, miss_hi * 0.44, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
        _make_goal_pass(9, "nv_stage3_prec", w5, u6, 1.8, omit_hi, miss_hi * 0.38, _rot_speeds(2, offset=1)),
        _make_goal_pass(10, "nv_stage3_dense", w5, u6, 1.3, omit_hi, miss_hi * 0.32, _rot_speeds(3, offset=1), slugs=DENSE_PRIORITY_SLUGS),
        _make_goal_pass(11, "nv_stage3_prec", w5, u6, 0.9, omit_hi, miss_hi * 0.28, _rot_speeds(0, offset=2)),
        _make_goal_pass(12, "nv_stage3_prec", w5, u6, 0.65, omit_hi, miss_hi * 0.24, _rot_speeds(1, offset=2)),
    ]
    if n_passes >= 14:
        base.extend([
            _make_goal_pass(13, "nv_stage3_ln", w5, u6, 0.55, omit_hi, miss_hi * 0.22, _rot_speeds(2, offset=2), slugs=LN_FOCUS_SLUGS),
            _make_goal_pass(14, "nv_stage3_prec", w5, u6, 0.45, omit_hi, miss_hi * 0.20, _rot_speeds(3, offset=2)),
        ])
    return base


def build_stage_c_arm_specs(top4_specs: list[dict]) -> list[dict[str, Any]]:
    """Build 32 Stage C arms across Top 4 Stage-B configs x (6 warm-start + 2 from-scratch `naive`)."""
    cfgs_4 = [dict(top4_specs[i % len(top4_specs)]) for i in range(4)]
    specs: list[dict[str, Any]] = []

    for idx_c, cfg_p in enumerate(cfgs_4):
        cname = cfg_p["name"]
        mb_b = float(cfg_p.get("g_mbon_base_ns", 0.53))
        bgi = float(cfg_p.get("g_bg_inh_ns", 0.58))
        ki = float(cfg_p.get("k_inh", 15.0))
        cst = float(cfg_p.get("cost", 0.016))
        specs.extend([
            {
                "name": f"c{idx_c}_wm12_uA_od9",
                "label": f"{cname} | 12p Warm PREC_U6_A OD9",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_warm_challenger(12, PREC_W5_OD9, PREC_U6_A, 4.0, 0.65, 0.28, 0.36, 0.46, 0.24),
            },
            {
                "name": f"c{idx_c}_wm12_uB_od9",
                "label": f"{cname} | 12p Warm PREC_U6_B OD9",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.026},
                "schedule": _schedule_warm_challenger(12, PREC_W5_OD9, PREC_U6_B, 3.8, 0.60, 0.30, 0.38, 0.42, 0.22),
            },
            {
                "name": f"c{idx_c}_wm12_uA_tight",
                "label": f"{cname} | 12p Warm PREC_U6_A Tight",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.028},
                "schedule": _schedule_warm_challenger(12, PREC_W5_TIGHT, PREC_U6_A, 3.6, 0.60, 0.28, 0.35, 0.44, 0.24),
            },
            {
                "name": f"c{idx_c}_wm14_uA_deep",
                "label": f"{cname} | 14p Warm Deep PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_warm_challenger(14, PREC_W5_OD9, PREC_U6_A, 4.5, 0.50, 0.28, 0.37, 0.48, 0.22),
            },
            {
                "name": f"c{idx_c}_wm12_miss_push",
                "label": f"{cname} | 12p Warm Miss-Push + 300+ Combo",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0010, "ltm_anchor_rate": 0.025, "cost": round(max(0.013, cst - 0.002), 4)},
                "schedule": _schedule_warm_challenger(12, PREC_W5_OD9, PREC_U6_A, 4.2, 0.65, 0.24, 0.32, 0.54, 0.28),
            },
            {
                "name": f"c{idx_c}_wm12_uB_tight",
                "label": f"{cname} | 12p Warm Anti-Steal PREC_U6_B Tight",
                "cfg_name": cname,
                "init_weights": "phase6b",
                "cfg_patch": cfg_p,
                "cfg_overrides": {
                    "g_mbon_base_ns": round(max(0.50, mb_b - 0.01), 3),
                    "g_bg_inh_ns": round(min(0.62, bgi + 0.02), 3),
                    "k_inh": min(18.0, ki + 1.0),
                    "cost": round(min(0.021, cst + 0.002), 4),
                    "homeo_rate": 0.0010,
                    "ltm_anchor_rate": 0.026,
                },
                "schedule": _schedule_warm_challenger(12, PREC_W5_TIGHT, PREC_U6_B, 3.6, 0.55, 0.31, 0.40, 0.42, 0.22),
            },
            {
                "name": f"c{idx_c}_nv14_uA",
                "label": f"{cname} | 14p Naive From-Scratch -> PREC_U6_A",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_challenger(14, PREC_W5_OD9, PREC_U6_A, omit_hi=0.33, miss_hi=0.74),
            },
            {
                "name": f"c{idx_c}_nv14_uB",
                "label": f"{cname} | 14p Naive From-Scratch -> PREC_U6_B",
                "cfg_name": cname,
                "init_weights": "naive",
                "cfg_patch": cfg_p,
                "cfg_overrides": {"homeo_rate": 0.0011, "ltm_anchor_rate": 0.024},
                "schedule": _schedule_naive_challenger(14, PREC_W5_TIGHT, PREC_U6_B, omit_hi=0.36, miss_hi=0.72),
            },
        ])
    assert len(specs) == 32
    return specs


def _eval_mb_necessity_s28_v7(
    arm_states: list,
    arm_cfgs: list[dict],
    bank: OsuGpuStreamBank,
    v7_cache: dict[tuple[str, float], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate S=28 Trained vs Naive (`w=None`) vs MB-Ablated (`kc_syn_scale=0.0`) for all `B` arms."""
    B = len(arm_states)
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    per_arm = [dict(tr=[], nv=[], ab=[]) for _ in range(B)]

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        enc28 = bank.pool_streams[(slug, 28.0)]
        v7_28 = v7_cache[(slug, 28.0)]
        lead = int(enc28["lead_in_ms"])
        pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc28, v7_28, arm_cfgs[b]) for b in range(B)]
        dn4_list = [p[0] for p in pairs]
        t4_list = [p[1] for p in pairs]

        for mode_k, use_st, ablate in (("tr", True, False), ("nv", False, False), ("ab", True, True)):
            eps = [
                dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    init_state=arm_states[b] if use_st else None,
                    cfg=dict(arm_cfgs[b], kc_syn_scale=0.0) if ablate else arm_cfgs[b],
                )
                for b in range(B)
            ]
            res_b = bank.run_shared_batch(
                (slug, 28.0),
                eps,
                dn4_per_arm=dn4_list,
                tonic4_per_arm=t4_list,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            for b in range(B):
                per_arm[b][mode_k].append(_score_episode_challenger(chart, res_b[b], lead, 28.0, include_rotated=True))

    out = []
    for b in range(B):
        tr_sm = _summarize_pool_evals(per_arm[b]["tr"])
        nv_sm = _summarize_pool_evals(per_arm[b]["nv"])
        ab_sm = _summarize_pool_evals(per_arm[b]["ab"])
        d_nv_acc = float(tr_sm["combined_lazer_acc"] - nv_sm["combined_lazer_acc"])
        d_nv_miss = float(nv_sm["miss_rate"] - tr_sm["miss_rate"])
        d_ab_acc = float(tr_sm["combined_lazer_acc"] - ab_sm["combined_lazer_acc"])
        d_ab_miss = float(ab_sm["miss_rate"] - tr_sm["miss_rate"])
        mb_ok = bool(
            d_nv_acc >= MB_MIN_ACC_VS_NAIVE
            and d_ab_acc >= MB_MIN_ACC_VS_ABLATED
            and d_nv_miss >= MB_MIN_MISS_DROP_VS_NAIVE
            and d_ab_miss >= MB_MIN_MISS_DROP_VS_ABLATED
        )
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


def _composite_arm_score(ms: dict[str, Any]) -> float:
    ov = ms["overall"]
    conc = ov["concurrent_ln_retention"] if ov["concurrent_ln_retention"] is not None else ov["ln_hold_coverage"]
    tail_pen = 0.001 * max(0.0, abs(ov["ln_tail_median_ms"] or 0.0) - 15.0)
    return (
        float(ov["combined_lazer_acc"])
        - 0.50 * float(ov["miss_rate"])
        + 0.10 * float(ov["exact_keys"])
        + 0.08 * float(ov["share_300_plus"])
        + 0.08 * float(conc or 0.0)
        + 0.06 * float(ov["max_combo_norm_mean"])
        - tail_pen
    )


def run_stage_c(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Run Stage C B=32 multi-speed (`S=20, 25, 28, 30`) Combo & Accuracy campaign."""
    t0 = time.perf_counter()
    sb_path = scratch_dir / "stage_b.json"
    if not sb_path.exists():
        raise FileNotFoundError(f"Run Stage B first: missing {sb_path}")
    sb = json.loads(sb_path.read_text(encoding="utf8"))
    passing_specs = [r["spec"] for r in sb["results"] if r.get("all_passed")]
    if not passing_specs:
        raise RuntimeError("No Stage B configs passed 19/19 + Optic-v7 gates!")

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    arm_specs = build_stage_c_arm_specs(passing_specs[:4])
    st_6b = load_trained_weights_npz(PRIOR_6B_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"phase6b": st_6b, "naive": None}

    n_arms = len(arm_specs)
    arm_states = [init_lookup[a["init_weights"]] for a in arm_specs]
    arm_cfgs = [build_challenger_v7_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = 0.0
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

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

            eps, cfgs_p, spds_p, dn4_list, t4_list = [], [], [], [], []
            all_final_pass = all(p_idx == len(arm_specs[b]["schedule"]) - 1 for b in active_idx)
            skip_sc = not all_final_pass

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

            if len({round(s, 3) for s in spds_p}) == 1:
                res_b = bank.run_shared_batch(
                    (slug, spds_p[0]),
                    eps,
                    dn4_per_arm=dn4_list,
                    tonic4_per_arm=t4_list,
                    aud_seed=seed + mi,
                    skip_scoring=skip_sc,
                )
            else:
                eng_het = bank.get_engine(len(active_idx))
                aud_np, _ = bank.get_audio(slug, aud_seed=seed + mi)
                het_eps = [
                    dict(
                        eps[loc_i],
                        kc_l=bank.pool_streams[(slug, spds_p[loc_i])]["kc_l"],
                        kc_r=bank.pool_streams[(slug, spds_p[loc_i])]["kc_r"],
                        dn4=dn4_list[loc_i],
                        tonic4=t4_list[loc_i],
                        aud_band=aud_np,
                    )
                    for loc_i in range(len(active_idx))
                ]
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
            f"  [Stage C] Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s "
            f"(max_replay={max_chunk_replay_s:.4f}s)",
            flush=True,
        )

    sweep_wall_s = round(time.perf_counter() - t0, 2)

    # Full 7-map x 4-speed evaluation across all 32 arms
    per_arm_by_speed: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]
    per_arm_autopsy: list[dict[float, list[dict]]] = [{s: [] for s in ANCHOR_SPEEDS} for _ in range(n_arms)]

    for spd in ANCHOR_SPEEDS:
        for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            lead = int(enc["lead_in_ms"])
            pairs = [get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, arm_cfgs[b]) for b in range(n_arms)]
            dn4_list = [p[0] for p in pairs]
            t4_list = [p[1] for p in pairs]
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
                    _score_episode_challenger(chart, res_b[b], lead, spd, include_rotated=True)
                )
                per_arm_autopsy[b][spd].append(
                    compute_miss_autopsy_v5(chart, res_b[b]["downs"], res_b[b]["ups"], lead_in_ms=lead)
                )

    arm_summaries = [_summarize_multispeed_challenger(evs) for evs in per_arm_by_speed]
    mb_checks = _eval_mb_necessity_s28_v7(arm_states, arm_cfgs, bank, v7_cache)

    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["downs_per_note"] <= 1.28
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.52
    ]
    if not eligible:
        eligible = [
            b for b, ms in enumerate(arm_summaries)
            if mb_checks[b]["mb_ok"] and ms["overall"]["downs_per_note"] <= 1.32
        ]
    if not eligible:
        eligible = [b for b, ms in enumerate(arm_summaries) if mb_checks[b]["mb_ok"]]
    if not eligible:
        eligible = list(range(n_arms))

    ranked_eligible = sorted(eligible, key=lambda b: _composite_arm_score(arm_summaries[b]), reverse=True)
    win_idx = ranked_eligible[0]

    # Verify 19/19 + Optic-v7 gates on winning candidate (fall back to next ranked if needed)
    for cand_b in ranked_eligible:
        cand_cfg = arm_cfgs[cand_b]
        cand_st = arm_states[cand_b]
        g19 = verify_all_v2_gates_fast(
            cand_cfg,
            connectomes=conns,
            max_workers=6,
            fast_fail=True,
            check_dn4_eff_blank=False,
            check_tonic=False,
            init_state=cand_st,
            pool_dir=pool_dir,
            streams_dir=STREAMS_S28_DIR,
        )
        gv7 = verify_optic_v7_brain_gates(
            cand_cfg, connectomes=conns, fast_conn=fconn, init_state=cand_st, pool_dir=pool_dir
        )
        if g19.get("all_19_gates_passed") and gv7.get("passed"):
            win_idx = cand_b
            break

    win_spec = arm_specs[win_idx]
    win_state = arm_states[win_idx]
    win_cfg = arm_cfgs[win_idx]
    save_trained_weights_npz(scratch_dir / "stage_c_winner.npz", {seed: win_state})

    for b in ranked_eligible[:8]:
        ov_b = arm_summaries[b]["overall"]
        mb_b = mb_checks[b]
        print(
            f"  [Stage C] {arm_specs[b]['name']:22s}: acc={ov_b['combined_lazer_acc']*100:5.2f}% "
            f"miss={ov_b['miss_rate']*100:5.2f}% ex={ov_b['exact_keys']*100:5.2f}% "
            f"300+={ov_b['share_300_plus']*100:5.2f}% cmb_pk={ov_b['max_combo_peak']:4d} "
            f"conc={(ov_b['concurrent_ln_retention'] or 0)*100:4.1f}% tail={ov_b['ln_tail_median_ms']}ms "
            f"dNv=+{mb_b['d_nv_acc']*100:.1f}pp dAb=+{mb_b['d_ab_acc']*100:.1f}pp",
            flush=True,
        )

    arm_rows = [
        dict(
            name=arm_specs[b]["name"],
            label=arm_specs[b]["label"],
            cfg_name=arm_specs[b]["cfg_name"],
            init_weights=arm_specs[b]["init_weights"],
            n_passes=len(arm_specs[b]["schedule"]),
            n_episodes=len(arm_logs[b]),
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
        arms=arm_rows,
        arm_specs=arm_specs,
    )
    write(scratch_dir / "stage_c.json", out)
    return out


def build_round2_arm_specs(win_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 32 Round-2 Combo & Anti-Rebound Polish arms around Stage C winner."""
    keep_keys = tuple(OPTIC_V7_KEYS) + (
        "dn4_scales", "dn4_own_mix", "g_vis_dn_ns", "g_vpn_dn_drive_ns",
        "tau_vpn_ad_s", "g_vpn_ad", "dg_vpn_sfa_ns", "dg_kc_sfa_ns", "g_apl_max_ns",
        "dg_ahp_dn_ns", "ref_steps", "g_lc10_dn_ns", "g_lc10_vnc_sustain", "g_l2_off_ext_ns",
        "tonic_hold_thresh", "tonic_ref", "g_lal_to_dn3_ns", "g_mbon32L_to_dn3_ns",
        "g_mbon35L_to_dn1_ns", "g_mbon27L_to_dn2_ns", "g_mbon27R_to_dn2_ns", "g_m20_to_dn0_ns",
        "g_mbon_base_ns", "g_bg_inh_ns", "k_inh", "cost",
        "g_kc_mbon_exc_ns", "g_kc_mbon_inh_ns", "g_kcabp_ab_exc_ns", "g_kcabp_ab_inh_ns",
        "aud_syn_scale", "g_aud_mbon_exc_ns", "g_aud_mbon_inh_ns",
        "g_manc_lc10_hold_ns", "g_manc_l2_off_ext_ns",
    )
    base_patch = {k: win_cfg[k] for k in keep_keys if k in win_cfg}
    lw = float(win_cfg["l1_w"])
    ahp = float(win_cfg["dg_ahp_dn_ns"])
    ext = float(win_cfg.get("g_l2_off_ext_ns", 3.5))
    lcs = float(win_cfg["g_lc10_vnc_sustain"])
    kc_e = float(win_cfg["g_kc_mbon_exc_ns"])
    ab_e = float(win_cfg["g_kcabp_ab_exc_ns"])

    def _r2_sched(
        w5: tuple[float, ...] = PREC_W5_OD9,
        u6: tuple[float, ...] = PREC_U6_A,
        omit: float = 0.34,
        miss: float = 0.36,
        lr_s: float = 1.0,
    ) -> list[dict]:
        return [
            _make_goal_pass(1, "r2_bridge", PREC_W5_BRIDGE, PREC_U6_BRIDGE, 2.6 * lr_s, omit * 0.85, miss + 0.08, _rot_speeds(0)),
            _make_goal_pass(2, "r2_hard_ln", w5, u6, 2.1 * lr_s, omit * 0.90, miss + 0.06, _rot_speeds(1), slugs=HARD_AND_LN_SLUGS),
            _make_goal_pass(3, "r2_s20_hard", w5, u6, 1.7 * lr_s, omit * 0.95, miss + 0.04, (20.0,) * 7, slugs=HARD_AND_LN_SLUGS),
            _make_goal_pass(4, "r2_dense_prec", w5, u6, 1.3 * lr_s, omit, miss + 0.02, _rot_speeds(2), slugs=DENSE_PRIORITY_SLUGS),
            _make_goal_pass(5, "r2_prec_all", w5, u6, 0.9 * lr_s, omit + 0.02, miss, _rot_speeds(3, offset=1)),
            _make_goal_pass(6, "r2_prec_all", w5, u6, 0.55 * lr_s, omit + 0.03, miss * 0.88, _rot_speeds(0, offset=2)),
        ]

    # Targeted premotor anti-rebound + k0/k3 rescue variants validated in probe_r2.py
    d_mild = {"dn4_scales": [0.0042, 0.0058, 0.0092, 0.0030], "g_mbon35L_to_dn1_ns": 1.35, "g_mbon27L_to_dn2_ns": 1.20, "g_mbon27R_to_dn2_ns": 0.60}
    d_m2 = {"dn4_scales": [0.0041, 0.0061, 0.0096, 0.0029], "g_mbon35L_to_dn1_ns": 1.28, "g_mbon27L_to_dn2_ns": 1.12, "g_mbon27R_to_dn2_ns": 0.56}
    d_med = {"dn4_scales": [0.0040, 0.0064, 0.0102, 0.0029], "g_mbon35L_to_dn1_ns": 1.20, "g_mbon27L_to_dn2_ns": 1.05, "g_mbon27R_to_dn2_ns": 0.525}
    k03_r = {"g_m20_to_dn0_ns": 3.70, "g_mbon32L_to_dn3_ns": 1.65}
    k03_hi = {"g_m20_to_dn0_ns": 3.80, "g_mbon32L_to_dn3_ns": 1.72}

    variants = [
        ("r01_mild_uA",         {**d_mild}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r02_mild_uB",         {**d_mild}, (PREC_W5_OD9, PREC_U6_B, 0.36, 0.36, 1.0)),
        ("r03_mild_tight_uB",   {**d_mild}, (PREC_W5_TIGHT, PREC_U6_B, 0.38, 0.34, 1.0)),
        ("r04_mild_lcdn0",      {**d_mild, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r05_mild_lcdn0_uB",   {**d_mild, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_B, 0.36, 0.36, 1.0)),
        ("r06_mild_ahp36",      {**d_mild, "dg_ahp_dn_ns": 0.36}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.40, 1.0)),
        ("r07_mild_ahp38_lcdn0",{**d_mild, "dg_ahp_dn_ns": 0.38, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.40, 1.0)),
        ("r08_mild_k03r",       {**d_mild, **k03_r}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.40, 1.0)),
        ("r09_mild_k03r_lcdn0", {**d_mild, **k03_r, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_B, 0.35, 0.38, 1.0)),
        ("r10_m2_uA",           {**d_m2}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.42, 1.0)),
        ("r11_m2_uB",           {**d_m2}, (PREC_W5_OD9, PREC_U6_B, 0.34, 0.40, 1.0)),
        ("r12_m2_lcdn0",        {**d_m2, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.42, 1.0)),
        ("r13_m2_k03r_ahp36",   {**d_m2, **k03_r, "dg_ahp_dn_ns": 0.36}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.44, 1.0)),
        ("r14_m2_k03hi_lcdn0",  {**d_m2, **k03_hi, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.25}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.44, 1.0)),
        ("r15_med_uA",          {**d_med, **k03_r}, (PREC_W5_OD9, PREC_U6_A, 0.30, 0.46, 1.1)),
        ("r16_med_k03hi_lcdn0", {**d_med, **k03_hi, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_A, 0.30, 0.48, 1.1)),
        ("r17_med_ahp38_miss",  {**d_med, **k03_hi, "dg_ahp_dn_ns": 0.38}, (PREC_W5_OD9, PREC_U6_A, 0.28, 0.50, 1.1)),
        ("r18_mild_lw112",      {**d_mild, **k03_r, "l1_w": round(lw + 0.007, 4)}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r19_mild_lw098",      {**d_mild, **k03_r, "l1_w": round(max(0.085, lw - 0.007), 4)}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.40, 1.0)),
        ("r20_mild_dw00",       {**d_mild, **k03_r, "dn4_w": 0.00}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r21_mild_ext40",      {**d_mild, "g_l2_off_ext_ns": min(4.5, ext + 0.5)}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r22_mild_ext45_lcs25",{**d_mild, "g_l2_off_ext_ns": 4.5, "g_lc10_vnc_sustain": min(0.26, lcs + 0.03), "g_lc10_dn_ns": 0.0}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.38, 1.0)),
        ("r23_mild_bg60_c20",   {**d_mild, "g_bg_inh_ns": 0.60, "cost": 0.020, "k_inh": 16.5}, (PREC_W5_TIGHT, PREC_U6_B, 0.38, 0.34, 1.0)),
        ("r24_m2_bg60_c19",     {**d_m2, **k03_r, "g_bg_inh_ns": 0.60, "cost": 0.019, "k_inh": 16.0}, (PREC_W5_OD9, PREC_U6_B, 0.36, 0.38, 1.0)),
        ("r25_mild_kc80",       {**d_mild, **k03_r, "g_kc_mbon_exc_ns": round(kc_e + 0.4, 2), "g_kc_mbon_inh_ns": round((kc_e + 0.4) * _R_INH, 4), "g_kcabp_ab_exc_ns": round(ab_e + 0.2, 2), "g_kcabp_ab_inh_ns": round((ab_e + 0.2) * _R_INH, 4)}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.40, 1.0)),
        ("r26_m2_kc82_lcdn0",   {**d_m2, **k03_r, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24, "g_kc_mbon_exc_ns": 8.2, "g_kc_mbon_inh_ns": 8.2 * _R_INH, "g_kcabp_ab_exc_ns": 5.5, "g_kcabp_ab_inh_ns": 5.5 * _R_INH}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.42, 1.0)),
        ("r27_mild_lr_hi",      {**d_mild, **k03_r, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_A, 0.34, 0.40, 1.35)),
        ("r28_mild_lr_lo",      {**d_mild, **k03_r, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24}, (PREC_W5_OD9, PREC_U6_B, 0.36, 0.36, 0.65)),
        ("r29_mild_fastrec",    {**d_mild, **k03_r, "tau_vpn_ad_s": 0.025, "dg_vpn_sfa_ns": 0.16, "dg_ahp_dn_ns": min(0.36, ahp + 0.04)}, (PREC_W5_OD9, PREC_U6_A, 0.33, 0.42, 1.0)),
        ("r30_m2_fastrec_lcdn0",{**d_m2, **k03_hi, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24, "tau_vpn_ad_s": 0.025, "dg_vpn_sfa_ns": 0.16, "dg_ahp_dn_ns": 0.34}, (PREC_W5_OD9, PREC_U6_A, 0.32, 0.44, 1.0)),
        ("r31_combo_all_a",     {**d_mild, **k03_r, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.24, "dg_ahp_dn_ns": 0.36, "g_l2_off_ext_ns": 4.0}, (PREC_W5_TIGHT, PREC_U6_A, 0.35, 0.40, 1.0)),
        ("r32_combo_all_b",     {**d_m2, **k03_hi, "g_lc10_dn_ns": 0.0, "g_lc10_vnc_sustain": 0.25, "dg_ahp_dn_ns": 0.36, "g_l2_off_ext_ns": 4.0, "g_bg_inh_ns": 0.60, "cost": 0.018}, (PREC_W5_TIGHT, PREC_U6_B, 0.36, 0.40, 1.0)),
    ]

    arms: list[dict[str, Any]] = []
    for nm, ov, (w5, u6, om, ms, lrs) in variants:
        arms.append({
            "name": nm,
            "label": f"R2 {nm}",
            "cfg_name": nm,
            "init_weights": "stage_c_winner",
            "cfg_patch": base_patch,
            "cfg_overrides": {"homeo_rate": 0.0009, "ltm_anchor_rate": 0.026, **ov},
            "schedule": _r2_sched(w5=w5, u6=u6, omit=om, miss=ms, lr_s=lrs),
        })
    assert len(arms) == 32
    return arms


def run_round2_polish(
    *,
    pool_dir: Path = POOL_DIR,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    seed: int = 7201,
    bank: OsuGpuStreamBank | None = None,
) -> dict[str, Any]:
    """Run B=32 Round-2 Combo & Anti-Rebound Polish around Stage C winner; adopt strictly if higher composite score."""
    t0 = time.perf_counter()
    sc_path = scratch_dir / "stage_c.json"
    st_c_path = scratch_dir / "stage_c_winner.npz"
    if not sc_path.exists() or not st_c_path.exists():
        raise FileNotFoundError("Run Stage C first")
    sc = json.loads(sc_path.read_text(encoding="utf8"))
    st_c = load_trained_weights_npz(st_c_path, seed=seed)
    c_score = _composite_arm_score(sc["winning_multispeed"])

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bconn, uconn, _, _ = conns
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=False)

    arm_specs = build_round2_arm_specs(sc["winning_cfg"])
    n_arms = len(arm_specs)
    arm_states = [st_c for _ in range(n_arms)]
    arm_cfgs = [build_challenger_v7_cfg(a["cfg_patch"], **a.get("cfg_overrides", {})) for a in arm_specs]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in arm_specs)
    max_chunk_replay_s = float(sc["max_chunk_replay_s"])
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
            all_final_pass = all(p_idx == len(arm_specs[b]["schedule"]) - 1 for b in active_idx)
            skip_sc = not all_final_pass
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
                        rng_seed=int(seed) * 1000 + arm_steps[b] * 29 + b,
                        training=True,
                        init_state=arm_states[b],
                        cfg=cfg_p,
                        shaping_windows_5=ps["windows_5"],
                        shaping_utility_6=ps["utility_6"],
                    )
                )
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
                bconn, uconn, cfgs_p,
                rest_s=120.0, dpm_5ht_rest=0.55, rest_anchor_scale=0.80, rest_homeo_scale=1.0,
            )
            for loc_i, b in enumerate(active_idx):
                ps = arm_specs[b]["schedule"][p_idx]
                arm_states[b] = rest_states[loc_i]
                if not skip_sc and res_b[loc_i]["downs"] is not None:
                    sc_i = score_osu_4k(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                    cm_i = compute_combo_and_ln_metrics(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                    arm_logs[b].append(
                        dict(
                            pass_num=int(ps["pass"]), stage=ps["stage"], slug=slug, stars=star,
                            scroll_speed=spds_p[loc_i],
                            lazer_acc=round(sc_i["combined_lazer_acc"], 5),
                            exact_keys=round(sc_i["exact_keys"], 5),
                            max_combo=int(cm_i["max_combo"]),
                            misses=int(sc_i["misses"]),
                            downs_per_note=round(sc_i["total_downs"] / len(chart.notes), 4),
                            wall_s=float(res_b[loc_i]["wall_s"]),
                        )
                    )
        print(f"  [Round 2] Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s", flush=True)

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
                    seed=8200 + mi, rng_seed=8200 + mi, training=False, visual_off=False,
                    init_state=arm_states[b], cfg=arm_cfgs[b],
                )
                for b in range(n_arms)
            ]
            res_b = bank.run_shared_batch(
                (slug, float(spd)), eps,
                dn4_per_arm=[p[0] for p in pairs], tonic4_per_arm=[p[1] for p in pairs],
                aud_seed=8200 + mi, skip_scoring=False,
            )
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            for b in range(n_arms):
                per_arm_by_speed[b][spd].append(
                    _score_episode_challenger(chart, res_b[b], lead, spd, include_rotated=True)
                )

    arm_summaries = [_summarize_multispeed_challenger(evs) for evs in per_arm_by_speed]
    mb_checks = _eval_mb_necessity_s28_v7(arm_states, arm_cfgs, bank, v7_cache)

    eligible = [
        b for b, ms in enumerate(arm_summaries)
        if mb_checks[b]["mb_ok"]
        and ms["overall"]["downs_per_note"] <= 1.25
        and (ms["overall"]["combined_lazer_acc"] - ms["overall"]["rotated_lazer_acc"]) >= 0.52
    ] or [b for b, ms in enumerate(arm_summaries) if mb_checks[b]["mb_ok"]] or list(range(n_arms))
    ranked = sorted(eligible, key=lambda b: _composite_arm_score(arm_summaries[b]), reverse=True)

    win_idx = ranked[0]
    gates_ok = False
    for cand_b in ranked[:4]:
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
            gates_ok = True
            break

    r_score = _composite_arm_score(arm_summaries[win_idx])
    adopted = bool(gates_ok and mb_checks[win_idx]["mb_ok"] and r_score > c_score)

    for b in ranked[:8]:
        ov_b = arm_summaries[b]["overall"]
        mb_b = mb_checks[b]
        print(
            f"  [Round 2] {arm_specs[b]['name']:22s}: acc={ov_b['combined_lazer_acc']*100:5.2f}% "
            f"miss={ov_b['miss_rate']*100:5.2f}% ex={ov_b['exact_keys']*100:5.2f}% "
            f"300+={ov_b['share_300_plus']*100:5.2f}% cmb_pk={ov_b['max_combo_peak']:4d} "
            f"conc={(ov_b['concurrent_ln_retention'] or 0)*100:4.1f}% dNv=+{mb_b['d_nv_acc']*100:.1f}pp dAb=+{mb_b['d_ab_acc']*100:.1f}pp",
            flush=True,
        )

    if adopted:
        save_trained_weights_npz(scratch_dir / "round2_winner.npz", {seed: arm_states[win_idx]})
    print(f"  [Round 2] winner={arm_specs[win_idx]['name']} score={r_score:.4f} (vs C={c_score:.4f}) adopted={adopted}", flush=True)

    out = dict(
        stage="R2",
        wall_s=round(time.perf_counter() - t0, 2),
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        adopted_round2=adopted,
        stage_c_score=round(c_score, 6),
        r2_score=round(r_score, 6),
        winning_idx=win_idx,
        winning_arm=arm_specs[win_idx]["name"],
        winning_spec=arm_specs[win_idx],
        winning_cfg=arm_cfgs[win_idx],
        winning_mb_s28=mb_checks[win_idx],
        winning_multispeed=arm_summaries[win_idx],
        winning_logs=arm_logs[win_idx],
        arms=[
            dict(
                name=arm_specs[b]["name"],
                cfg_overrides=arm_specs[b]["cfg_overrides"],
                mb_necessity_s28=mb_checks[b],
                multispeed=arm_summaries[b],
                composite_score=round(_composite_arm_score(arm_summaries[b]), 6),
            )
            for b in range(n_arms)
        ],
    )
    write(scratch_dir / "round2.json", out)
    return out


# ---------------------------------------------------------------------------
# 6. Stage D: Comprehensive Evaluation (7x4 Anchor, Blind S=22/27, Unseen, MB, Parity)
# ---------------------------------------------------------------------------

def _eval_single_brain_multispeed_v7(
    bank: OsuGpuStreamBank,
    v7_cache: dict[tuple[str, float], dict[str, Any]],
    state,
    cfg: dict[str, Any],
    *,
    include_visual_off: bool = True,
) -> tuple[dict[float, list[dict]], dict[float, list[dict]] | None, dict[float, list[dict]], float]:
    """Evaluate one brain across all 7 maps x 4 anchor speeds (+ optional visual_off) & miss autopsy."""
    v7_eff_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    by_speed: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    by_speed_vo: dict[float, list[dict]] | None = {s: [] for s in ANCHOR_SPEEDS} if include_visual_off else None
    by_speed_autopsy: dict[float, list[dict]] = {s: [] for s in ANCHOR_SPEEDS}
    max_replay = 0.0

    for mi, (slug, _star, chart) in enumerate(bank.pool_charts):
        lead = int(bank.pool_streams[(slug, 28.0)]["lead_in_ms"])
        for spd in ANCHOR_SPEEDS:
            enc = bank.pool_streams[(slug, float(spd))]
            v7_enc = v7_cache[(slug, float(spd))]
            dn4_eff, t4_eff = get_optic_v7_eff_fast(v7_eff_cache, slug, spd, enc, v7_enc, cfg)
            res_b = bank.run_shared_batch(
                (slug, float(spd)),
                [dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=False,
                    init_state=state,
                    cfg=cfg,
                )],
                dn4_shared=dn4_eff,
                tonic4_shared=t4_eff,
                aud_seed=8200 + mi,
                skip_scoring=False,
            )
            max_replay = max(max_replay, float(res_b[0]["max_chunk_replay_s"]))
            by_speed[spd].append(_score_episode_challenger(chart, res_b[0], lead, spd, include_rotated=True))
            by_speed_autopsy[spd].append(
                compute_miss_autopsy_v5(chart, res_b[0]["downs"], res_b[0]["ups"], lead_in_ms=lead)
            )
        if include_visual_off and by_speed_vo is not None:
            enc28 = bank.pool_streams[(slug, 28.0)]
            v7_28 = v7_cache[(slug, 28.0)]
            dn4_28, t4_28 = get_optic_v7_eff_fast(v7_eff_cache, slug, 28.0, enc28, v7_28, cfg)
            res_vo = bank.run_shared_batch(
                (slug, 28.0),
                [dict(
                    targets_per_key=enc28["targets_per_key"],
                    ln_intervals_per_key=enc28["ln_intervals_per_key"],
                    seed=8200 + mi,
                    rng_seed=8200 + mi,
                    training=False,
                    visual_off=True,
                    init_state=state,
                    cfg=cfg,
                )],
                dn4_shared=dn4_28,
                tonic4_shared=t4_28,
                audio_off=True,
                skip_scoring=False,
            )
            vo_scored = _score_episode_challenger(chart, res_vo[0], lead, 28.0, include_rotated=False)
            for spd in ANCHOR_SPEEDS:
                by_speed_vo[spd].append(vo_scored)

    return by_speed, by_speed_vo, by_speed_autopsy, max_replay


def _eval_chart_speed_ladder_v7(
    slug: str,
    chart: OsuChart,
    speeds: tuple[float, ...],
    win_state,
    win_cfg: dict[str, Any],
    gpu2: Level5V2SharedStreamGPU,
    *,
    audio_seed: int,
    optic_v7_dir: Path = OPTIC_V7_DIR,
) -> dict[str, dict]:
    """Evaluate winner (trained, rotated, visual_off) across `speeds` on one chart with Optic-Lobe v7."""
    vcfg = extract_optic_v7_cfg(win_cfg)
    out: dict[str, dict] = {}
    aud_cached: np.ndarray | None = None

    for spd in speeds:
        enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
        v7_enc = load_cached_optic_v7_stream(chart, slug, spd, cache_dir=optic_v7_dir, verify_sha=True)
        if aud_cached is None:
            dur_ms = int(enc["frames"]) * 5
            aud_cached = synthesize_chart_audio_1ms(
                chart, dur_ms, lead_in_ms=int(enc["lead_in_ms"]), seed=audio_seed
            ).astype(np.float32)
        ov7 = compute_optic_v7_streams(
            enc["dn4"], v7_enc["s_hit"], v7_enc["s_pre"], v7_enc["s_mid"], v7_enc["s_hi"], vcfg
        )
        res2 = gpu2.run_shared_batch(
            [
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=audio_seed, rng_seed=audio_seed, training=False, visual_off=False,
                    init_state=win_state, cfg=win_cfg,
                ),
                dict(
                    targets_per_key=enc["targets_per_key"],
                    ln_intervals_per_key=enc["ln_intervals_per_key"],
                    seed=audio_seed, rng_seed=audio_seed, training=False, visual_off=True,
                    init_state=win_state, cfg=win_cfg,
                ),
            ],
            kc_l=enc["kc_l"],
            kc_r=enc["kc_r"],
            aud_band=aud_cached,
            dn4_shared=ov7["dn4_eff"],
            tonic4_shared=ov7["tonic4_signed"],
            skip_scoring=False,
        )
        lead = int(enc["lead_in_ms"])
        post_ev = _score_episode_challenger(chart, res2[0], lead, spd, include_rotated=True)
        post_ev["visual_off"] = _score_episode_challenger(chart, res2[1], lead, spd, include_rotated=False)["trained"]
        out[f"{int(round(spd))}"] = dict(
            scroll_speed=float(spd),
            approach_ms=round(scroll_speed_geometry(spd)[0], 2),
            post=_strip_private_eval_arrays(post_ev),
        )
    return out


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
    r2_path = scratch_dir / "round2.json"
    r2_w_path = scratch_dir / "round2_winner.npz"
    if r2_path.exists() and r2_w_path.exists():
        r2 = json.loads(r2_path.read_text(encoding="utf8"))
        if r2.get("adopted_round2"):
            win_arm = r2["winning_arm"]
            win_cfg = dict(r2["winning_cfg"])
            win_spec = r2["winning_spec"]
            win_logs = r2["winning_logs"]
            win_state = load_trained_weights_npz(r2_w_path, seed=seed)
            max_chunk_replay_s = max(float(sc["max_chunk_replay_s"]), float(r2["max_chunk_replay_s"]))
        else:
            win_arm = sc["winning_arm"]
            win_cfg = dict(sc["winning_cfg"])
            win_spec = sc["winning_spec"]
            win_logs = sc["winning_logs"]
            win_state = load_trained_weights_npz(scratch_dir / "stage_c_winner.npz", seed=seed)
            max_chunk_replay_s = float(sc["max_chunk_replay_s"])
    else:
        win_arm = sc["winning_arm"]
        win_cfg = dict(sc["winning_cfg"])
        win_spec = sc["winning_spec"]
        win_logs = sc["winning_logs"]
        win_state = load_trained_weights_npz(scratch_dir / "stage_c_winner.npz", seed=seed)
        max_chunk_replay_s = float(sc["max_chunk_replay_s"])

    weights_path = save_trained_weights_npz(out_dir / "challenger_v7_20_30_weights.npz", {seed: win_state})

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    bank = _ensure_shared_bank(bank, pool_dir=pool_dir, conns=conns, fconn=fconn, seed=seed)
    v7_cache = load_optic_v7_pool_caches(pool_dir=pool_dir, speeds=ANCHOR_SPEEDS, verify_sha=True)

    print("[Stage D 1/4] Verifying 19/19 biophysical gates, Optic-v7 zero/tonic gates & CPU/GPU parity...", flush=True)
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
        winning_init_weights=win_spec.get("init_weights", "phase6b"),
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
# 7. Stage E: Focused 2-Map MANC v1.2.3 (1,394 Neurons) + 3D MuJoCo Benchmark
# ---------------------------------------------------------------------------

def _run_manc_3d_v7_episode(
    slug: str,
    spd: float,
    state,
    cfg: dict[str, Any],
    *,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    g_manc_lc10_hold_ns: float | None = None,
    g_manc_l2_off_ext_ns: float | None = None,
    conns=None,
    fconn=None,
    mconn=None,
    ro_sel=None,
) -> dict[str, Any]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay with Optic-Lobe v7 `tonic4_signed`."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if mconn is None:
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    if ro_sel is None:
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(pool_dir / fname)
    enc = load_cached_speed_stream(chart, slug, spd, verify_sha=True)
    v7_enc = load_cached_optic_v7_stream(chart, slug, spd, cache_dir=optic_v7_dir, verify_sha=True)
    vcfg = extract_optic_v7_cfg(cfg)
    ov7 = compute_optic_v7_streams(
        enc["dn4"], v7_enc["s_hit"], v7_enc["s_pre"], v7_enc["s_mid"], v7_enc["s_hi"], vcfg
    )
    dn4_eff = ov7["dn4_eff"]
    ton_eff = ov7["tonic4_signed"]

    r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100
    aud = synthesize_chart_audio_1ms(
        chart, int(enc["frames"]) * 5, lead_in_ms=int(enc["lead_in_ms"]), seed=r_seed
    ).astype(np.float32)

    res_1d = run_v2_fast_cpu(
        enc["kc_l"], enc["kc_r"], dn4_eff, enc["targets_per_key"],
        seed=r_seed, rng_seed=r_seed, training=False, init_state=state, cfg=cfg,
        connectomes=conns, fast_conn=fconn, aud_band=aud,
        tonic4=ton_eff, ln_intervals_per_key=enc["ln_intervals_per_key"],
        kc_substeps_per_ms=1, record_dn=True,
    )
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // 5

    g_hold = float(cfg.get("g_manc_lc10_hold_ns", 6.0)) if g_manc_lc10_hold_ns is None else float(g_manc_lc10_hold_ns)
    g_off = float(cfg.get("g_manc_l2_off_ext_ns", 6.0)) if g_manc_l2_off_ext_ns is None else float(g_manc_l2_off_ext_ns)
    th = float(cfg.get("tonic_hold_thresh", 0.18))
    tref = float(cfg.get("tonic_ref", 0.3538))

    body = MancEmbodiedBody(
        conn=mconn,
        mode="tethered",
        readout_w=ro_sel,
        g_manc_lc10_hold_ns=g_hold,
        g_manc_l2_off_ext_ns=g_off,
        tonic_hold_thresh=th,
        tonic_ref=tref,
    )
    t0 = time.perf_counter()
    for f in range(n_frames):
        body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5], tonic4_row=ton_eff[f])
    m_wall = round(time.perf_counter() - t0, 3)
    m_res = body.get_metrics()

    lead = int(enc["lead_in_ms"])
    meta = dict(
        scroll_speed=float(spd),
        g_manc_lc10_hold_ns=g_hold,
        g_manc_l2_off_ext_ns=g_off,
        tonic_hold_thresh=th,
        brain_wall_s=res_1d["wall_s"],
        manc_wall_s=m_wall,
        ms_per_sim_s=round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        peak_contact_n=round(float(np.max(m_res["peak_contact_n"])), 3),
        peak_contact_n_per_leg=[round(float(x), 3) for x in m_res["peak_contact_n"]],
        max_abs_pitch_deg=float(m_res["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(m_res["max_abs_roll_deg"]),
    )

    tr_sc = score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta)
    tr_cm = compute_combo_and_ln_metrics(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=False)
    tr_sc.update({k: tr_cm[k] for k in ("max_combo", "ln_tail_median_ms", "ln_tail_300p_rate", "concurrent_ln_retention", "tap_median_hold_ms", "per_key_unused")})

    rf_sc = score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta)
    rf_cm = compute_combo_and_ln_metrics(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, rotate=False)
    rf_sc.update({k: rf_cm[k] for k in ("max_combo", "ln_tail_median_ms", "ln_tail_300p_rate", "concurrent_ln_retention", "tap_median_hold_ms", "per_key_unused")})

    ro_sc = score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta)
    ro_cm = compute_combo_and_ln_metrics(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True)
    ro_sc["max_combo"] = ro_cm["max_combo"]

    return dict(
        slug=slug,
        scroll_speed=float(spd),
        trained=tr_sc,
        ref_1d=rf_sc,
        rotated=ro_sc,
    )


def _worker_manc_3d_challenger(task: tuple[str, float, tuple[np.ndarray, ...], dict, str, str]) -> tuple[str, dict]:
    slug, spd, state, cfg, pool_dir_s, v7_dir_s = task
    rep = _run_manc_3d_v7_episode(
        slug, spd, state, cfg, pool_dir=Path(pool_dir_s), optic_v7_dir=Path(v7_dir_s)
    )
    return speed_tag(slug, spd), rep


def render_readme(summary: dict[str, Any]) -> str:
    gate = summary["biophysical_gates"]
    mb_ctrl = summary["mb_necessity_s28"]
    post_ms = summary["winner_multispeed"]
    p_ov = post_ms["overall"]
    prior_6b = summary["prior_6b_overall"]
    prior_6b_s28 = summary["prior_6b_s28"]
    wc = summary["winning_cfg"]

    lines = [
        "# Phase 7: 5K-Challenger & Multi-Hundred Combo Campaign (`osu-5k-challenger-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](challenger_v7_20_30_weights.npz) · [Implementation](../../synapses/osu_5k_challenger.py) · [Tests](../../tests/test_osu_5k_challenger.py)",
        "",
        f"100% pixels-only, strictly causal *Drosophila* Optic Lobe v7 (`BoxEye` 4-strip `T4/T5 -> VS` speed compensation `vs_comp_gain_px={wc['vs_comp_gain_px']}`, `l1_w={wc['l1_w']}`, `dn4_w={wc['dn4_w']}`, `tau_mi1={wc['tau_mi1_ms']}ms`, `LC10` hold + `L2 OFF` extensor-snap `g_l2_off_ext_ns={wc['g_l2_off_ext_ns']}nS`, `g_lc10_vnc_sustain={wc['g_lc10_vnc_sustain']}`, `th={wc['tonic_hold_thresh']}`) + `423-KC -> 17-MBON` Mushroom Body + premotor rebalanced VNC across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes_per_speed']:,}` notes/speed, `{summary['total_judged_4speed']:,}` judgments across `S = 20, 25, 28, 30`).",
        "",
        "## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls",
        "",
        f"- **Winning Arm (`{summary['winning_arm']}`)**: `l1_w={wc['l1_w']}`, `dn4_w={wc['dn4_w']}`, `tau_mi1_ms={wc['tau_mi1_ms']}`, `vs_comp_gain_px={wc['vs_comp_gain_px']}`, `g_lc10_vnc_sustain={wc['g_lc10_vnc_sustain']}`, `g_l2_off_ext_ns={wc['g_l2_off_ext_ns']}`, `tonic_hold_thresh={wc['tonic_hold_thresh']}`, `dn4_scales={wc['dn4_scales']}`, `g_mbon35L_to_dn1_ns={wc['g_mbon35L_to_dn1_ns']}`, `g_mbon27L_to_dn2_ns={wc['g_mbon27L_to_dn2_ns']}`, `g_m20_to_dn0_ns={wc['g_m20_to_dn0_ns']}`, `g_mbon32L_to_dn3_ns={wc['g_mbon32L_to_dn3_ns']}`, `g_lal_to_dn3_ns={wc['g_lal_to_dn3_ns']}`, `g_manc_lc10_hold_ns={wc['g_manc_lc10_hold_ns']}`, `g_manc_l2_off_ext_ns={wc['g_manc_l2_off_ext_ns']}`.",
        f"- **`verify_all_v2_gates_fast`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **Optic-Lobe v7 Blank/Steady/Ramp Gate**: `passed={gate['dn4_eff_gate']['passed']}` (multistrip `<1e-6`={gate['dn4_eff_gate']['multistrip_zero']['passed']}, blank exact zero=`{gate['dn4_eff_gate']['blank_exact_zero']}`, blank=`{gate['dn4_eff_gate']['blank_presses']}`, steady=`{gate['dn4_eff_gate']['steady_ge05s_presses']}`, ramp=`{gate['dn4_eff_gate']['ramp_ge05s_presses']}`).",
        f"- **Optic-Lobe v7 `tonic4_signed` Gate (`04_cc_omega`)**: `passed={gate['tonic_gate']['passed']}`, hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`** (`ln_tail_median={gate['tonic_gate']['omega_with_tonic']['ln_tail_median_ms']} ms`).",
        f"- **Shared-VRAM GPU vs Fast CPU Parity**: `05_fd_another` `{gate['cuda_vs_cpu_parity']['05_fd_another']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['05_fd_another']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['05_fd_another']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_shared_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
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
        "## 2. Phase 6B vs. Phase 7 (`osu-5k-challenger-001`) Scoreboard",
        "",
        "| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | LN Cov | `LN Tail Med` | `Conc LN` | `Tap Hold` | `Peak Combo` | `dn/n` | `mean_dt` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Phase 6B (`S=28`) | {prior_6b_s28['miss_rate']*100:.2f}% ({prior_6b_s28['total_misses']:,}) | {prior_6b_s28['combined_lazer_acc']*100:.2f}% | {prior_6b_s28['exact_keys']*100:.2f}% | {prior_6b_s28['share_300_plus']*100:.2f}% | {_fmt_pct(prior_6b_s28['ln_hold_coverage'])} | — | — | — | — | {prior_6b_s28['downs_per_note']:.2f} | {prior_6b_s28['mean_dt_ms']:+.2f} ms | {prior_6b_s28['rotated_lazer_acc']*100:.2f}% | {prior_6b_s28['visual_off_lazer_acc']*100:.2f}% |",
        f"| Phase 6B (4-Speed Mean) | {prior_6b['miss_rate']*100:.2f}% ({prior_6b['total_misses']:,}) | {prior_6b['combined_lazer_acc']*100:.2f}% | {prior_6b['exact_keys']*100:.2f}% | {prior_6b['share_300_plus']*100:.2f}% | {_fmt_pct(prior_6b['ln_hold_coverage'])} | — | — | — | — | {prior_6b['downs_per_note']:.2f} | {prior_6b['mean_dt_ms']:+.2f} ms | {prior_6b['rotated_lazer_acc']*100:.2f}% | {prior_6b['visual_off_lazer_acc']*100:.2f}% |",
    ])
    for spd in ANCHOR_SPEEDS:
        sk = f"{int(round(spd))}"
        pm = post_ms["per_speed"][sk]
        lines.append(
            f"| **Phase 7 (`S = {sk}`)** | **{pm['miss_rate']*100:.2f}% ({pm['total_misses']:,})** | "
            f"**{pm['combined_lazer_acc']*100:.2f}%** | **{pm['exact_keys']*100:.2f}%** | "
            f"{pm['share_300_plus']*100:.2f}% | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['ln_tail_median_ms']:+.1f} ms | {_fmt_pct(pm['concurrent_ln_retention'])} | "
            f"{pm['tap_median_hold_ms']:.1f} ms | {pm['max_combo_peak']:,} | "
            f"{pm['downs_per_note']:.2f} | {pm['mean_dt_ms']:+.2f} ms | "
            f"{pm['rotated_lazer_acc']*100:.2f}% | {pm['visual_off_lazer_acc']*100:.2f}% |"
        )
    lines.append(
        f"| **Phase 7 (4-Speed Mean)** | **{p_ov['miss_rate']*100:.2f}% ({p_ov['total_misses']:,})** | "
        f"**{p_ov['combined_lazer_acc']*100:.2f}%** | **{p_ov['exact_keys']*100:.2f}%** | "
        f"**{p_ov['share_300_plus']*100:.2f}%** | **{_fmt_pct(p_ov['ln_hold_coverage'])}** | "
        f"**{p_ov['ln_tail_median_ms']:+.1f} ms** | **{_fmt_pct(p_ov['concurrent_ln_retention'])}** | "
        f"**{p_ov['tap_median_hold_ms']:.1f} ms** | **{p_ov['max_combo_peak']:,}** (mean {p_ov['max_combo_mean']:.0f}) | "
        f"**{p_ov['downs_per_note']:.2f}** | **{p_ov['mean_dt_ms']:+.2f} ms** | "
        f"{p_ov['rotated_lazer_acc']*100:.2f}% | {p_ov['visual_off_lazer_acc']*100:.2f}% |"
    )

    lines.extend([
        "",
        "## 3. Per-Map Breakdown (4-Speed Mean & `S = 28` Combo / LN Diagnostics)",
        "",
        "| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | `S=28` Max Combo | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `LN Cov` | `LN Tail Med` | `Conc LN` | `Tap Hold` | `dn/n` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        m28 = row["speeds"]["28"]["post"]["trained"]
        m4 = row["four_speed_mean"]
        tmed = f"{m4['ln_tail_median_ms']:+.1f} ms" if m4["ln_tail_median_ms"] is not None else "—"
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
            f"{m28['miss_rate']*100:.2f}% ({m28['misses']:,}) | {m28['combined_lazer_acc']*100:.2f}% / {m28['exact_keys']*100:.2f}% | {m28['max_combo']:,} | "
            f"**{m4['miss_rate']*100:.2f}% ({m4['total_misses']:,})** | **{m4['combined_lazer_acc']*100:.2f}% / {m4['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(m4['ln_hold_coverage'])} | {tmed} | {_fmt_pct(m4['concurrent_ln_retention'])} | "
            f"{m4['tap_median_hold_ms']:.1f} ms | {m4['downs_per_note']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Blind Speed Interpolation (`S = 22, 27`) & Unseen Chart (`unseen_human_pick.osu`, ONCE)",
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
                f"{tr['precision']['mean_dt_ms']:+.2f} ms | {p['rotated']['combined_lazer_acc']*100:.2f}% | {p['visual_off']['combined_lazer_acc']*100:.2f}% |"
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
        "## 5. Focused 2-Map `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Benchmark",
        "",
        "| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Max Combo | LN Cov | `Conc LN` | `LN Tail Med` | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in CHALLENGER_MANC_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        tr = ev["trained"]
        rf = ev["ref_1d"]
        ro = ev["rotated"]
        tmed = f"{tr['ln_tail_median_ms']:+.1f} ms" if tr["ln_tail_median_ms"] is not None else "—"
        lines.append(
            f"| `{slug}` (`S = {int(round(spd))}`) | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{rf['combined_lazer_acc']*100:.2f}% | {ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"**{tr['max_combo']:,}** | **{_fmt_pct(tr['ln_hold_coverage'])}** | **{_fmt_pct(tr['concurrent_ln_retention'])}** | "
            f"{tmed} | {tr['misses']:,} | `{tr['peak_contact_n']:.2f} N` | `{tr['ms_per_sim_s']:.1f}` |"
        )

    lines.extend([
        "",
        "## 6. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_5k_challenger --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_5k_challenger.py -v",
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
    win_state = load_trained_weights_npz(out_dir / "challenger_v7_20_30_weights.npz", seed=seed)

    # Free GPU memory before launching CPU MANC 3D MuJoCo workers
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Stage E 1/3] Checking MANC 3D 0-blank-press gate & calibrating g_manc_lc10_hold_ns / g_manc_l2_off_ext_ns...", flush=True)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    # Calibrate MANC hold/snap conductance across [5.0, 6.0, 7.0] on 04_cc_omega (S=28) if needed
    calib_rows = []
    best_ghold = float(win_cfg.get("g_manc_lc10_hold_ns", 6.0))
    best_goff = float(win_cfg.get("g_manc_l2_off_ext_ns", 6.0))
    best_score = -1e9
    for g_val in (5.0, 6.0, 7.0):
        ep_c = _run_manc_3d_v7_episode(
            "04_cc_omega", 28.0, win_state, win_cfg,
            pool_dir=pool_dir, optic_v7_dir=OPTIC_V7_DIR,
            g_manc_lc10_hold_ns=g_val, g_manc_l2_off_ext_ns=g_val,
            conns=conns, fconn=fconn, mconn=mconn, ro_sel=ro_sel,
        )
        tr_c = ep_c["trained"]
        conc = tr_c["concurrent_ln_retention"] or 0.0
        cov = tr_c["ln_hold_coverage"] or 0.0
        sc_val = float(tr_c["combined_lazer_acc"]) + 0.15 * float(conc) + 0.10 * float(cov)
        calib_rows.append(dict(
            g_manc_ns=g_val,
            acc=round(tr_c["combined_lazer_acc"], 5),
            exact=round(tr_c["exact_keys"], 5),
            ln_cov=round(cov, 4),
            conc_ln=round(conc, 4),
            tail_med_ms=tr_c["ln_tail_median_ms"],
            max_combo=tr_c["max_combo"],
            misses=tr_c["misses"],
        ))
        print(
            f"  [MANC Calib g={g_val:.1f}nS] 04_cc_omega S=28: acc={tr_c['combined_lazer_acc']*100:.2f}% "
            f"ln_cov={cov*100:.1f}% conc_ln={conc*100:.1f}% tail_med={tr_c['ln_tail_median_ms']}ms "
            f"combo={tr_c['max_combo']} misses={tr_c['misses']}",
            flush=True,
        )
        if sc_val > best_score:
            best_score = sc_val
            best_ghold = g_val
            best_goff = g_val

    win_cfg["g_manc_lc10_hold_ns"] = best_ghold
    win_cfg["g_manc_l2_off_ext_ns"] = best_goff

    # Verify 0 blank presses in MancEmbodiedBody with chosen g_hold / g_off
    body_b = MancEmbodiedBody(
        conn=mconn, mode="tethered", readout_w=ro_sel,
        g_manc_lc10_hold_ns=best_ghold, g_manc_l2_off_ext_ns=best_goff,
        tonic_hold_thresh=float(win_cfg["tonic_hold_thresh"]),
        tonic_ref=float(win_cfg.get("tonic_ref", 0.3538)),
    )
    z_dn = np.zeros((5, 4), dtype=np.int8)
    z_ton = np.zeros(4, dtype=np.float64)
    for _ in range(400):  # 2.0s blank
        body_b.step_5ms(z_dn, tonic4_row=z_ton)
    m_blank = body_b.get_metrics()
    manc_blank_presses = int(sum(len(d) for d in m_blank["downs"]))
    if manc_blank_presses != 0:
        raise RuntimeError(f"MANC blank gate failed: {manc_blank_presses} spontaneous presses")

    print(f"[Stage E 2/3] Running focused 2-map MANC 3D benchmark (g={best_ghold:.1f}nS) on 05_fd_another & 04_cc_omega...", flush=True)
    manc_tasks = [
        (slug, spd, win_state, win_cfg, str(pool_dir), str(OPTIC_V7_DIR))
        for slug, spd in CHALLENGER_MANC_TARGETS
    ]
    with ProcessPoolExecutor(max_workers=2) as mpool:
        manc_replays = dict(mpool.map(_worker_manc_3d_challenger, manc_tasks))

    for slug, spd in CHALLENGER_MANC_TARGETS:
        key = speed_tag(slug, spd)
        tr = manc_replays[key]["trained"]
        print(
            f"  [MANC 3D] {key}: acc={tr['combined_lazer_acc']*100:.2f}% exact={tr['exact_keys']*100:.2f}% "
            f"ln_cov={(tr['ln_hold_coverage'] or 0)*100:.1f}% conc_ln={(tr['concurrent_ln_retention'] or 0)*100:.1f}% "
            f"tail={tr['ln_tail_median_ms']}ms combo={tr['max_combo']} misses={tr['misses']}",
            flush=True,
        )

    print("[Stage E 3/3] Writing final summary.json, study.json, README.md...", flush=True)
    prior_6b = json.loads(PRIOR_6B_SUMMARY_JSON.read_text(encoding="utf8"))
    map_rows = sd["maps"]
    total_notes_per_speed = sum(r["notes"] for r in map_rows)
    total_judged_per_speed = sum(r["notes"] + r["lns"] for r in map_rows)
    r2_path = scratch_dir / "round2.json"
    r2_wall = float(json.loads(r2_path.read_text(encoding="utf8"))["wall_s"]) if r2_path.exists() else 0.0
    stage_e_wall_s = round(time.perf_counter() - t0, 2)
    total_wall = round(study_wall_s, 2) if study_wall_s is not None else round(
        float(sa["wall_s"]) + float(sb["wall_s"]) + float(sc["wall_s"]) + r2_wall + float(sd["wall_s"]) + stage_e_wall_s, 2
    )

    summary = dict(
        study="osu-5k-challenger-001",
        anchor_speeds=list(ANCHOR_SPEEDS),
        interp_speeds=list(INTERP_SPEEDS),
        unseen_speed_ladder_list=list(UNSEEN_SPEED_LADDER),
        manc_targets=[[s, float(spd)] for s, spd in CHALLENGER_MANC_TARGETS],
        engine="Level5V2SharedStreamGPU",
        optic_lobe="BoxEye4StripOpticV7",
        chunk_frames=1000,
        max_chunk_replay_s=sd["max_chunk_replay_s"],
        kc_substeps_per_ms=1,
        winning_arm=sd["winning_arm"],
        winning_init_weights=sd["winning_init_weights"],
        winning_cfg=win_cfg,
        winning_optic_v7_cfg=extract_optic_v7_cfg(win_cfg),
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
        prior_6b_overall=prior_6b["winner_multispeed"]["overall"],
        prior_6b_s28=prior_6b["winner_multispeed"]["per_speed"]["28"],
        prior_6b_manc_3d={
            k: prior_6b["manc_3d_replays"][k]
            for k in ("05_fd_another_s28", "04_cc_omega_s28")
            if k in prior_6b.get("manc_3d_replays", {})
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
        manc_calibration=calib_rows,
        manc_blank_presses=manc_blank_presses,
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-5k-challenger-001",
            git=_safe_git_rev(),
            anchor_speeds=list(ANCHOR_SPEEDS),
            interp_speeds=list(INTERP_SPEEDS),
            unseen_speed_ladder=list(UNSEEN_SPEED_LADDER),
            manc_targets=[[s, float(spd)] for s, spd in CHALLENGER_MANC_TARGETS],
            engine="Level5V2SharedStreamGPU",
            optic_lobe="BoxEye4StripOpticV7",
            chunk_frames=1000,
            max_chunk_replay_s=sd["max_chunk_replay_s"],
            kc_substeps_per_ms=1,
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
            winning_optic_v7_cfg=extract_optic_v7_cfg(win_cfg),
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
    parser = argparse.ArgumentParser(description="Osu!mania Phase 7 5K-Challenger & Multi-Hundred Combo Campaign")
    parser.add_argument("--stage-a", action="store_true", help="Run Stage A (B=32 Optic-v7 + Premotor sweep)")
    parser.add_argument("--stage-b", action="store_true", help="Run Stage B (parallel 19/19 + Optic-v7 gates on Top 6)")
    parser.add_argument("--stage-c", action="store_true", help="Run Stage C (B=32 multi-speed S=20,25,28,30 training)")
    parser.add_argument("--round2", action="store_true", help="Run Round-2 Combo & Anti-Rebound Polish around Stage C winner")
    parser.add_argument("--stage-d", action="store_true", help="Run Stage D (Comprehensive 7x4, blind, unseen, MB, parity)")
    parser.add_argument("--stage-e", action="store_true", help="Run Stage E (Focused 2-map MANC 3D & final export)")
    parser.add_argument("--run-study", action="store_true", help="Run Stages A -> B -> C -> D -> E end-to-end")
    args = parser.parse_args(argv)

    if args.run_study:
        t_all = time.perf_counter()
        print("[Phase 7] Loading 7x4 OsuGpuStreamBank into VRAM ONCE...", flush=True)
        conns = load_v2_connectomes()
        fconn = prepare_fast_connectomes(conns)
        bank = _ensure_shared_bank(None, pool_dir=POOL_DIR, conns=conns, fconn=fconn, seed=7201)
        print(f"[Phase 7] OsuGpuStreamBank loaded in {bank.init_wall_s:.2f}s ({bank.vram_bytes/1e9:.2f} GB VRAM)", flush=True)

        run_stage_a(bank=bank)
        run_stage_b()
        run_stage_c(bank=bank)
        run_round2_polish(bank=bank)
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
            "overall": res["winner_multispeed"]["overall"],
            "manc_3d": {k: {
                "acc": v["trained"]["combined_lazer_acc"],
                "exact": v["trained"]["exact_keys"],
                "ln_cov": v["trained"]["ln_hold_coverage"],
                "conc_ln": v["trained"]["concurrent_ln_retention"],
                "max_combo": v["trained"]["max_combo"],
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
        print(json.dumps({"winning_arm": res["winning_arm"], "overall": res["winning_multispeed"]["overall"]}, indent=2))
        return 0
    if args.round2:
        res = run_round2_polish()
        print(json.dumps({"adopted_round2": res["adopted_round2"], "winning_arm": res["winning_arm"], "overall": res["winning_multispeed"]["overall"]}, indent=2))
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
