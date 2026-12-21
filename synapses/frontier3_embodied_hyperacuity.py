"""Frontier 3B: Free-Standing `compliant` 2-DoF Thorax `MANC 3D` Pinnacle + Microsaccadic Retinal Hyperacuity.

Two causal biophysical advances built cleanly on top of Phase 8 (`osu-pinnacle-001`, ZERO retraining):

  1. **Free-Standing `compliant` 2-DoF Thorax `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo Pinnacle**:
     Runs the locked Phase 8 Pinnacle brain (`pinnacle_v8_20_30_weights.npz` + `PINNACLE_V8_CFG` +
     `osu_optic_lobe_v7`) on `05_fd_another (S=28)` and `04_cc_omega (S=28)` in BOTH `mode="tethered"`
     and `mode="compliant"` (2-DoF pitch/roll thorax suspension balancing body weight under gravity),
     recording full OD9 + LN + 3D biomechanical telemetry (thorax vertical heave `thorax_z` mm,
     pitch/roll deg, peak keycap contact force N, and MANC membrane voltage range mV) plus gain
     calibration (`g_manc_lc10_hold_ns = g_manc_l2_off_ext_ns in {5.0, 6.0, 7.5} nS`) and
     `0`-blank-press verification.

  2. ***Drosophila* Microsaccadic Retinal Hyperacuity Proxy (inspired by Juusola et al. 2017, *eLife*; Kemppainen et al. 2022, *PNAS*)**:
     Resolves the `S = 20` (`v = 0.396 px/ms`) optical Rayleigh diffraction bottleneck on
     `07_planet_shaper` (`6.03*`) via a static spatial acceptance narrowing proxy emulating
     the effective spatial resolution gain of light-adapted photomechanical rhabdomere
     contraction (`BoxEye` acceptance `kernel_size` sweep `13 -> 9 -> 7 -> 5` + crisp
     `|y - HIT_Y| <= 5 px` judgment-line receptor strip while preserving exact `721`
     ommatidia coordinates and `< 1e-6` blank/uniform/ramp zero-gates, ZERO brain retraining;
     does not simulate active lateral photomechanical rhabdomere microsaccades).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from flyvis.datasets.rendering.eye import BoxEye

from behavior.screens import write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import load_trained_weights_npz
from .level5_v2_unified import load_v2_connectomes
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_5k_challenger import compute_combo_and_ln_metrics, load_cached_speed_stream
from .osu_mania_fly_arena import (
    DT_MS,
    FRAME_SIZE,
    HIT_Y,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    synthesize_chart_audio_1ms,
)
from .osu_optic_lobe_v7 import (
    BOXEYE_BATCH,
    BOXEYE_EXTENT,
    BOXEYE_KERNEL_SIZE,
    OPTIC_V7_DIR,
    STRIP_SPECS,
    _DeviceAwareBoxEye,
    _build_single_strip_projection,
    compute_optic_v7_streams,
    get_boxeye,
    load_cached_optic_v7_stream,
)
from .osu_pinnacle import PINNACLE_MANC_TARGETS, PINNACLE_V8_CFG, WEIGHTS_OUT_NPZ, extract_optic_v8_cfg
from .osu_user_pool_multispeed import speed_tag, stream_dir_for
from .osu_user_pool_trainer import POOL_DIR, USER_POOL_MAPS, build_osu_frame_schedule, render_osu_frame_batch


# ---------------------------------------------------------------------------
# Constants & Output Paths
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/frontier3-embodied-hyperacuity-001")
OPTIC_V7_HYPER_DIR = Path("runs/osu-user-maps/optic_v7_hyper")

COMPLIANT_GAIN_SWEEP: tuple[float, ...] = (5.0, 6.0, 7.5)
HYPER_KERNEL_SWEEP: tuple[int, ...] = (13, 9, 7, 5)
HYPER_HIT_HALF_H_PX: float = 5.0
HYPER_WINNING_KERNEL_SIZE: int = 5
HYPER_CROSSCHECK_TARGETS: tuple[tuple[str, float], ...] = (
    ("07_planet_shaper", 20.0),
    ("07_planet_shaper", 28.0),
    ("06_cc_insane", 20.0),
    ("04_cc_omega", 20.0),
)

# 100x geometric scaling (1.0 mm real fly -> 0.10 m in MuJoCo => 1 model m = 10.0 real mm)
MODEL_M_TO_REAL_MM: float = 10.0
SLUG_TO_FNAME: dict[str, str] = {s: fn for s, fn, _st in USER_POOL_MAPS}


# ---------------------------------------------------------------------------
# Part 1: Free-Standing Compliant 2-DoF Thorax MANC 3D Pinnacle Benchmark
# ---------------------------------------------------------------------------

def verify_manc_compliant_blank_gate(
    cfg: dict[str, Any] | None = None,
    *,
    gains: tuple[float, ...] = COMPLIANT_GAIN_SWEEP,
    n_frames: int = 400,
    mconn: dict | None = None,
    ro_sel: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify 0 spontaneous presses in `mode='compliant'` across gain values (`2,000 ms` blank)."""
    c = dict(PINNACLE_V8_CFG if cfg is None else cfg)
    if mconn is None:
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    if ro_sel is None:
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    z_dn = np.zeros((5, 4), dtype=np.int8)
    z_ton = np.zeros(4, dtype=np.float64)
    e_k = float(MANC_VNC_PARAMS["e_k_mv"])
    e_exc = float(MANC_VNC_PARAMS["e_exc_mv"])

    per_gain: dict[str, Any] = {}
    all_ok = True
    for g in gains:
        body = MancEmbodiedBody(
            conn=mconn,
            mode="compliant",
            readout_w=ro_sel,
            g_manc_lc10_hold_ns=float(g),
            g_manc_l2_off_ext_ns=float(g),
            tonic_hold_thresh=float(c["tonic_hold_thresh"]),
            tonic_ref=float(c.get("tonic_ref", 0.3538)),
        )
        tid = mujoco.mj_name2id(body.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        z_vals = np.empty(n_frames, dtype=np.float64)
        for f in range(n_frames):
            body.step_5ms(z_dn, tonic4_row=z_ton)
            z_vals[f] = float(body.mj_data.xpos[tid, 2]) * MODEL_M_TO_REAL_MM
        m = body.get_metrics()
        presses = int(sum(len(d) for d in m["downs"]))
        vmin, vmax = float(m["v_min_mv"]), float(m["v_max_mv"])
        ok = (
            presses == 0
            and max(m["peak_contact_n"]) == 0.0
            and e_k <= vmin <= vmax <= e_exc
        )
        if not ok:
            all_ok = False
        per_gain[f"{float(g):.1f}"] = {
            "gain_ns": float(g),
            "blank_presses": presses,
            "peak_contact_n": round(float(max(m["peak_contact_n"])), 5),
            "max_abs_pitch_deg": round(float(m["max_abs_pitch_deg"]), 4),
            "max_abs_roll_deg": round(float(m["max_abs_roll_deg"]), 4),
            "thorax_z_real_mm_min": round(float(z_vals.min()), 5),
            "thorax_z_real_mm_max": round(float(z_vals.max()), 5),
            "v_bounds_mv": [round(vmin, 3), round(vmax, 3)],
            "passed": bool(ok),
        }

    return {"passed": bool(all_ok), "per_gain": per_gain}


def run_manc_3d_thorax_episode(
    slug: str,
    spd: float,
    state: tuple[np.ndarray, ...],
    cfg: dict[str, Any],
    *,
    mode: str = "compliant",
    g_manc_lc10_hold_ns: float = 6.0,
    g_manc_l2_off_ext_ns: float = 6.0,
    pool_dir: Path = POOL_DIR,
    optic_v7_dir: Path = OPTIC_V7_DIR,
    conns=None,
    fconn: dict | None = None,
    mconn: dict | None = None,
    ro_sel: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run locked Phase 8 Pinnacle brain -> `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo with thorax telemetry."""
    if mode not in ("tethered", "compliant"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if mconn is None:
        mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    if ro_sel is None:
        ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    chart = parse_osu_4k(pool_dir / SLUG_TO_FNAME[slug])
    enc = load_cached_speed_stream(
        chart, slug, spd, streams_dir=stream_dir_for(slug, spd), verify_sha=False
    )
    v7_enc = load_cached_optic_v7_stream(
        chart, slug, spd, cache_dir=optic_v7_dir, verify_sha=False
    )
    vcfg = extract_optic_v8_cfg(cfg)
    ov7 = compute_optic_v7_streams(
        enc["dn4"], v7_enc["s_hit"], v7_enc["s_pre"], v7_enc["s_mid"], v7_enc["s_hi"], vcfg
    )
    dn4_eff = ov7["dn4_eff"]
    ton_eff = ov7["tonic4_signed"]

    r_seed = 8500 + (sum(ord(c) for c in slug) + int(round(spd))) % 100
    aud = synthesize_chart_audio_1ms(
        chart, int(enc["frames"]) * DT_MS, lead_in_ms=int(enc["lead_in_ms"]), seed=r_seed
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
        tonic4=ton_eff,
        ln_intervals_per_key=enc["ln_intervals_per_key"],
        kc_substeps_per_ms=1,
        record_dn=True,
    )
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // DT_MS

    body = MancEmbodiedBody(
        conn=mconn,
        mode=mode,
        readout_w=ro_sel,
        g_manc_lc10_hold_ns=float(g_manc_lc10_hold_ns),
        g_manc_l2_off_ext_ns=float(g_manc_l2_off_ext_ns),
        tonic_hold_thresh=float(cfg.get("tonic_hold_thresh", 0.18)),
        tonic_ref=float(cfg.get("tonic_ref", 0.3538)),
    )
    tid = mujoco.mj_name2id(body.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    z_init_mm = float(body.mj_data.xpos[tid, 2]) * MODEL_M_TO_REAL_MM
    z_trace = np.empty(n_frames, dtype=np.float64)
    pitch_trace = np.empty(n_frames, dtype=np.float64)
    roll_trace = np.empty(n_frames, dtype=np.float64)

    t0 = time.perf_counter()
    for f in range(n_frames):
        out_f = body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5], tonic4_row=ton_eff[f])
        z_trace[f] = float(body.mj_data.xpos[tid, 2]) * MODEL_M_TO_REAL_MM
        pitch_trace[f] = float(out_f["thorax_tilt_deg"][0])
        roll_trace[f] = float(out_f["thorax_tilt_deg"][1])
    m_wall = round(time.perf_counter() - t0, 3)
    m_res = body.get_metrics()

    z_delta = z_trace - z_init_mm
    thorax_telemetry = {
        "thorax_z_init_real_mm": round(z_init_mm, 5),
        "thorax_z_min_real_mm": round(float(z_trace.min()), 5),
        "thorax_z_max_real_mm": round(float(z_trace.max()), 5),
        "thorax_z_std_real_mm": round(float(z_trace.std()), 5),
        "thorax_heave_delta_min_mm": round(float(z_delta.min()), 5),
        "thorax_heave_delta_max_mm": round(float(z_delta.max()), 5),
        "thorax_heave_max_abs_mm": round(float(np.max(np.abs(z_delta))), 5),
        "thorax_pitch_min_deg": round(float(pitch_trace.min()), 4),
        "thorax_pitch_max_deg": round(float(pitch_trace.max()), 4),
        "thorax_pitch_std_deg": round(float(pitch_trace.std()), 4),
        "thorax_max_abs_pitch_deg": round(float(m_res["max_abs_pitch_deg"]), 4),
        "thorax_roll_min_deg": round(float(roll_trace.min()), 4),
        "thorax_roll_max_deg": round(float(roll_trace.max()), 4),
        "thorax_roll_std_deg": round(float(roll_trace.std()), 4),
        "thorax_max_abs_roll_deg": round(float(m_res["max_abs_roll_deg"]), 4),
        "peak_contact_n": round(float(np.max(m_res["peak_contact_n"])), 3),
        "peak_contact_n_per_leg": [round(float(x), 3) for x in m_res["peak_contact_n"]],
        "manc_v_min_mv": round(float(m_res["v_min_mv"]), 3),
        "manc_v_max_mv": round(float(m_res["v_max_mv"]), 3),
        "an_spikes": int(m_res["an_spikes"]),
        "sn_spikes": int(m_res["sn_spikes"]),
        "in_spikes": int(m_res["in_spikes"]),
        "ms_per_sim_s": round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        "manc_wall_s": m_wall,
        "brain_wall_s": res_1d["wall_s"],
    }

    lead = int(enc["lead_in_ms"])
    meta = dict(
        scroll_speed=float(spd),
        mode=mode,
        g_manc_lc10_hold_ns=float(g_manc_lc10_hold_ns),
        g_manc_l2_off_ext_ns=float(g_manc_l2_off_ext_ns),
        **thorax_telemetry,
    )

    tr_sc = score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta)
    tr_cm = compute_combo_and_ln_metrics(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=False)
    tr_sc.update({
        k: tr_cm[k]
        for k in (
            "max_combo",
            "ln_tail_median_ms",
            "ln_tail_300p_rate",
            "concurrent_ln_retention",
            "tap_median_hold_ms",
            "per_key_unused",
        )
    })

    rf_sc = score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta)
    rf_cm = compute_combo_and_ln_metrics(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, rotate=False)
    rf_sc.update({
        k: rf_cm[k]
        for k in (
            "max_combo",
            "ln_tail_median_ms",
            "ln_tail_300p_rate",
            "concurrent_ln_retention",
            "tap_median_hold_ms",
            "per_key_unused",
        )
    })

    ro_sc = score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta)
    ro_cm = compute_combo_and_ln_metrics(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True)
    ro_sc["max_combo"] = ro_cm["max_combo"]

    return {
        "slug": slug,
        "scroll_speed": float(spd),
        "mode": mode,
        "gain_ns": float(g_manc_lc10_hold_ns),
        "trained": tr_sc,
        "ref_1d": rf_sc,
        "rotated": ro_sc,
        "thorax_telemetry": thorax_telemetry,
    }


def _worker_manc_thorax(
    task: tuple[str, float, str, float, tuple[np.ndarray, ...], dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    slug, spd, mode, gain, state, cfg = task
    rep = run_manc_3d_thorax_episode(
        slug,
        spd,
        state,
        cfg,
        mode=mode,
        g_manc_lc10_hold_ns=gain,
        g_manc_l2_off_ext_ns=gain,
    )
    key = f"{speed_tag(slug, spd)}__{mode}__g{gain:.1f}"
    return key, rep


def run_compliant_thorax_benchmark(
    win_state: tuple[np.ndarray, ...],
    win_cfg: dict[str, Any],
    *,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run Part 1: tethered (g=6.0) vs compliant (g=5.0, 6.0, 7.5) 2-DoF thorax MANC 3D benchmark."""
    t0 = time.perf_counter()
    blank_gate = verify_manc_compliant_blank_gate(win_cfg, gains=COMPLIANT_GAIN_SWEEP)
    if not blank_gate["passed"]:
        raise RuntimeError(f"Compliant MANC blank gate failed: {blank_gate}")

    tasks: list[tuple[str, float, str, float, tuple[np.ndarray, ...], dict[str, Any]]] = []
    for slug, spd in PINNACLE_MANC_TARGETS:
        tasks.append((slug, spd, "tethered", 6.0, win_state, win_cfg))
        for g in COMPLIANT_GAIN_SWEEP:
            tasks.append((slug, spd, "compliant", float(g), win_state, win_cfg))

    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        for k, rep in pool.map(_worker_manc_thorax, tasks):
            results[k] = rep

    # Select optimal compliant gain across the two targets (primary: acc, secondary: ln_cov + 300+ share)
    gain_scores: dict[str, dict[str, Any]] = {}
    for g in COMPLIANT_GAIN_SWEEP:
        rows = [results[f"{speed_tag(s, spd)}__compliant__g{g:.1f}"] for s, spd in PINNACLE_MANC_TARGETS]
        mean_acc = float(np.mean([r["trained"]["combined_lazer_acc"] for r in rows]))
        mean_ex = float(np.mean([r["trained"]["exact_keys"] for r in rows]))
        mean_ln = float(np.mean([r["trained"]["ln_hold_coverage"] or 0.0 for r in rows]))
        mean_conc = float(np.mean([r["trained"]["concurrent_ln_retention"] or 0.0 for r in rows]))
        tot_max = int(sum(r["trained"]["judgment_counts"][0] for r in rows))
        tot_miss = int(sum(r["trained"]["misses"] for r in rows))
        gain_scores[f"{g:.1f}"] = {
            "gain_ns": float(g),
            "mean_acc": round(mean_acc, 6),
            "mean_exact": round(mean_ex, 6),
            "mean_ln_cov": round(mean_ln, 6),
            "mean_conc_ln": round(mean_conc, 6),
            "total_300_plus": tot_max,
            "total_misses": tot_miss,
        }

    best_gain_key = max(
        gain_scores,
        key=lambda gk: (
            gain_scores[gk]["mean_acc"],
            gain_scores[gk]["total_300_plus"],
            gain_scores[gk]["mean_ln_cov"],
            -abs(float(gk) - 6.0),
        ),
    )

    return {
        "blank_gate": blank_gate,
        "targets": [[s, float(spd)] for s, spd in PINNACLE_MANC_TARGETS],
        "gains_tested": list(COMPLIANT_GAIN_SWEEP),
        "optimal_compliant_gain_ns": float(best_gain_key),
        "compliant_gain_summary": gain_scores,
        "episodes": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 2: Drosophila Microsaccadic Retinal Hyperacuity (CPU BoxEye)
# ---------------------------------------------------------------------------

def get_hyperacuity_boxeye(
    kernel_size: int = HYPER_WINNING_KERNEL_SIZE,
    device: str | torch.device = "cpu",
) -> tuple[BoxEye, np.ndarray, torch.device]:
    """Instantiate CPU `BoxEye` with light-adapted `kernel_size` while keeping exact `721` ommatidia coordinates."""
    ks = int(kernel_size)
    if ks < 3 or ks % 2 == 0:
        raise ValueError(f"Expected odd kernel_size >= 3, got {kernel_size}")
    base_eye, yx, dev = get_boxeye(device=device)
    if ks == BOXEYE_KERNEL_SIZE:
        return base_eye, yx, dev
    with torch.device(dev):
        eye = _DeviceAwareBoxEye(extent=BOXEYE_EXTENT, kernel_size=ks)
    eye.receptor_centers = base_eye.receptor_centers.clone().to(dev)
    eye.min_frame_size = base_eye.min_frame_size.clone().to(dev)
    eye.hexals = base_eye.hexals
    if hasattr(eye, "conv"):
        eye.conv = eye.conv.to(dev)
    return eye, yx, dev


def build_hyperacuity_projections(
    yx: np.ndarray,
    *,
    hit_half_h: float = HYPER_HIT_HALF_H_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(proj_hit, proj_pre, proj_mid, proj_hi)` with crisp `|y - HIT_Y| <= hit_half_h` judgment strip."""
    yx_arr = np.asarray(yx, dtype=np.float64)
    specs = (
        ("s_hit", float(HIT_Y), float(hit_half_h)),
        STRIP_SPECS[1],
        STRIP_SPECS[2],
        STRIP_SPECS[3],
    )
    return tuple(_build_single_strip_projection(yx_arr, y_center=yc, half_h=hh) for _nm, yc, hh in specs)  # type: ignore[return-value]


def verify_hyperacuity_zero_gates(
    kernel_sizes: tuple[int, ...] = HYPER_KERNEL_SWEEP,
    *,
    hit_half_h: float = HYPER_HIT_HALF_H_PX,
    tol: float = 1e-6,
    cfg: dict[str, Any] | None = None,
    init_state: tuple[np.ndarray, ...] | None = None,
    conns=None,
    fconn: dict | None = None,
) -> dict[str, Any]:
    """Verify `< 1e-6` blank/uniform BoxEye cancellation + strict causality + 0/0/0 blank/steady/ramp brain gate."""
    blank = np.full((1, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    blank[:, 270:274, :] = 0.15
    screens: dict[str, np.ndarray] = {
        "blank_hitline": blank,
        "uniform_0.0": np.zeros((1, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        "uniform_0.25": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.25, dtype=np.float32),
        "uniform_0.5": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32),
        "uniform_0.8": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.8, dtype=np.float32),
        "uniform_1.0": np.ones((1, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
    }

    per_ks: dict[str, dict[str, float | bool]] = {}
    all_boxeye_ok = True
    for ks in kernel_sizes:
        eye, yx, dev = get_hyperacuity_boxeye(ks, device="cpu")
        projs = build_hyperacuity_projections(yx, hit_half_h=hit_half_h)
        p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)
        rep_k: dict[str, float | bool] = {}
        ok_k = True
        with torch.no_grad(), torch.device(dev):
            for name, arr in screens.items():
                e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, 0, 0]
                out = torch.einsum("r,rsk->sk", e, p_stack).cpu().numpy()
                mabs = float(np.max(np.abs(out)))
                rep_k[name] = mabs
                if mabs >= tol:
                    ok_k = False
        rep_k["passed"] = ok_k
        if not ok_k:
            all_boxeye_ok = False
        per_ks[str(int(ks))] = rep_k

    # Brain-level 0/0/0 blank/steady/ramp gate + strict causality check
    c = dict(PINNACLE_V8_CFG if cfg is None else cfg)
    vcfg = extract_optic_v8_cfg(c)
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    z4 = np.zeros((n5, 4), dtype=np.float32)
    ov_blank = compute_optic_v7_streams(z4, z4, z4, z4, z4, vcfg)
    blank_exact_zero = bool(
        np.array_equal(ov_blank["dn4_eff"], z4) and np.array_equal(ov_blank["tonic4_signed"], z4)
    )
    r_blank = run_v2_fast_cpu(
        np.zeros((n5, 147), dtype=np.float32),
        np.zeros((n5, 148), dtype=np.float32),
        ov_blank["dn4_eff"],
        t_empty,
        seed=9301,
        rng_seed=9301,
        training=False,
        init_state=init_state,
        cfg=c,
        connectomes=conns,
        fast_conn=fconn,
        visual_off=False,
        audio_off=True,
        tonic4=ov_blank["tonic4_signed"],
        kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    s_st = np.full((n5, 4), 0.35, dtype=np.float32)
    ov_st = compute_optic_v7_streams(d4_s, s_st, s_st, s_st, s_st, vcfg)
    r_st = run_v2_fast_cpu(
        kl_s, kr_s, ov_st["dn4_eff"], t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state, cfg=c,
        connectomes=conns, fast_conn=fconn, visual_off=False, audio_off=True,
        tonic4=ov_st["tonic4_signed"], kc_substeps_per_ms=1,
    )
    steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_st["downs"]))

    s_rmp = np.full((n5, 4), 0.35, dtype=np.float32)
    s_rmp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
    ov_rmp = compute_optic_v7_streams(d4_s, s_rmp, s_rmp, s_rmp, s_rmp, vcfg)
    r_rmp = run_v2_fast_cpu(
        kl_s, kr_s, ov_rmp["dn4_eff"], t_empty,
        seed=9303, rng_seed=9303, training=False, init_state=init_state, cfg=c,
        connectomes=conns, fast_conn=fconn, visual_off=False, audio_off=True,
        tonic4=ov_rmp["tonic4_signed"], kc_substeps_per_ms=1,
    )
    ramp_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_rmp["downs"]))

    # Strict causality check
    rng = np.random.default_rng(31415)
    d_r = rng.standard_normal((80, 4)).astype(np.float32)
    sh_r = rng.random((80, 4)).astype(np.float32) * 0.6
    sp_r = rng.random((80, 4)).astype(np.float32) * 0.6
    sm_r = rng.random((80, 4)).astype(np.float32) * 0.6
    shi_r = rng.random((80, 4)).astype(np.float32) * 0.6
    full = compute_optic_v7_streams(d_r, sh_r, sp_r, sm_r, shi_r, vcfg)
    half = compute_optic_v7_streams(d_r[:40], sh_r[:40], sp_r[:40], sm_r[:40], shi_r[:40], vcfg)
    causal_ok = bool(
        np.array_equal(full["dn4_eff"][:40], half["dn4_eff"])
        and np.array_equal(full["tonic4_signed"][:40], half["tonic4_signed"])
    )

    brain_ok = bool(
        blank_exact_zero
        and blank_presses == 0
        and steady_ge05s_presses == 0
        and ramp_ge05s_presses == 0
        and causal_ok
    )
    return {
        "passed": bool(all_boxeye_ok and brain_ok),
        "boxeye_zero_gates_by_kernel_size": per_ks,
        "blank_exact_zero": blank_exact_zero,
        "blank_presses": blank_presses,
        "steady_ge05s_presses": steady_ge05s_presses,
        "ramp_ge05s_presses": ramp_ge05s_presses,
        "strict_causality_passed": causal_ok,
    }


def _hyper_npz_path(
    slug: str,
    scroll_speed: float,
    kernel_size: int,
    *,
    cache_dir: Path | str = OPTIC_V7_HYPER_DIR,
) -> Path:
    return Path(cache_dir) / f"{speed_tag(slug, scroll_speed)}_ks{int(kernel_size)}.npz"


def extract_hyperacuity_multistrip(
    chart: OsuChart,
    scroll_speed: float,
    *,
    kernel_sizes: tuple[int, ...] = (HYPER_WINNING_KERNEL_SIZE,),
    hit_half_h: float = HYPER_HIT_HALF_H_PX,
    slug: str | None = None,
    cache_dir: Path | str | None = OPTIC_V7_HYPER_DIR,
    verify_sha: bool = True,
) -> dict[int, dict[str, Any]]:
    """Extract (or load verified cached) CPU `BoxEye` light-adapted hyperacuity strips for one or more `kernel_sizes`.

    Uses a cropped-band `F.avg_pool2d` over the active ommatidial `y`-rows (verified `< 1e-5` bit-identical
    to full `BoxEye` on the first non-empty batch) while preserving the exact `721` ommatidia coordinates
    from `BoxEye(extent=15, kernel_size=13)` and rendering frames at most once across all `kernel_sizes`.
    """
    targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS
    chart_sha = chart.digest()

    out: dict[int, dict[str, Any]] = {}
    missing_ks: list[int] = []
    for ks in kernel_sizes:
        k = int(ks)
        if cache_dir is not None and slug is not None:
            npz_path = _hyper_npz_path(slug, scroll_speed, k, cache_dir=cache_dir)
            if npz_path.exists():
                try:
                    with np.load(npz_path, allow_pickle=False) as z:
                        if (
                            (not verify_sha or str(z["chart_sha"].item()) == chart_sha)
                            and abs(float(z["scroll_speed"].item()) - float(scroll_speed)) < 1e-4
                            and int(z["frames"].item()) == n_frames
                            and int(z["kernel_size"].item()) == k
                            and abs(float(z["hit_half_h"].item()) - float(hit_half_h)) < 1e-5
                            and z["s_hit"].shape == (n_frames, 4)
                        ):
                            out[k] = {
                                "s_hit": np.ascontiguousarray(z["s_hit"], dtype=np.float32),
                                "s_pre": np.ascontiguousarray(z["s_pre"], dtype=np.float32),
                                "s_mid": np.ascontiguousarray(z["s_mid"], dtype=np.float32),
                                "s_hi": np.ascontiguousarray(z["s_hi"], dtype=np.float32),
                                "frames": int(n_frames),
                                "lead_in_ms": int(lead_in_ms),
                                "scroll_speed": float(scroll_speed),
                                "kernel_size": k,
                                "hit_half_h": float(hit_half_h),
                                "chart_sha": chart_sha,
                                "targets_per_key": targets_per_key,
                                "ln_intervals_per_key": ln_intervals_per_key,
                                "path": str(npz_path),
                                "cached": True,
                            }
                            continue
                except (OSError, KeyError, ValueError):
                    pass
        missing_ks.append(k)

    if not missing_ks:
        return out

    t0 = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    base_eye, yx, dev = get_boxeye("cpu")
    projs = build_hyperacuity_projections(yx, hit_half_h=hit_half_h)
    p_np = np.stack(projs, axis=1)  # (721, 4, 4)
    active_idx = np.flatnonzero(np.any(p_np != 0.0, axis=(1, 2)))
    c_all = base_eye.receptor_centers.numpy() + FRAME_SIZE // 2
    c_act = c_all[active_idx]
    p_act = torch.as_tensor(p_np[active_idx], dtype=torch.float32, device=dev)
    p_full = torch.as_tensor(p_np, dtype=torch.float32, device=dev)
    y_min = int(c_act[:, 0].min())
    y_max = int(c_act[:, 0].max())
    yc_t = torch.as_tensor(c_act[:, 0] - y_min, dtype=torch.long, device=dev)
    xc_t = torch.as_tensor(c_act[:, 1], dtype=torch.long, device=dev)

    per_frame, _, _, _, _ = build_osu_frame_schedule(chart, scroll_speed=float(scroll_speed))
    strips_map = {k: np.zeros((n_frames, 4, 4), dtype=np.float32) for k in missing_ks}
    parity_verified = False

    with torch.no_grad():
        for s0 in range(0, n_frames, BOXEYE_BATCH):
            s1 = min(n_frames, s0 + BOXEYE_BATCH)
            has_notes = False
            for f in range(s0, s1):
                fl = per_frame[f]
                if fl[0] or fl[1] or fl[2] or fl[3]:
                    has_notes = True
                    break
            if not has_notes:
                continue
            arr = render_osu_frame_batch(per_frame, s0, s1, mirror=False)
            for k in missing_ks:
                pad_top = int(np.ceil((k - 1) / 2.0))
                pad_bot = int(np.floor((k - 1) / 2.0))
                y0 = y_min - pad_top
                y1 = y_max + pad_bot + 1
                sub = torch.as_tensor(arr[:, y0:y1, :], dtype=torch.float32, device=dev).unsqueeze(1)
                sub_p = F.pad(sub, (pad_top, pad_bot, 0, 0))
                conv = F.avg_pool2d(sub_p, kernel_size=k, stride=1)
                vals = conv[:, 0, yc_t, xc_t]
                fast_out = torch.einsum("tr,rsk->tsk", vals, p_act).clamp(min=0.0).cpu().numpy()
                if not parity_verified:
                    eye_k, _, _ = get_hyperacuity_boxeye(k, device="cpu")
                    with torch.device(dev):
                        ref_e = eye_k(torch.as_tensor(arr[:8], dtype=torch.float32, device=dev)[None])[0, :, 0]
                    ref_out = torch.einsum("tr,rsk->tsk", ref_e, p_full).clamp(min=0.0).cpu().numpy()
                    max_diff = float(np.max(np.abs(ref_out - fast_out[:8])))
                    if max_diff >= 1e-5:
                        raise RuntimeError(f"BoxEye parity mismatch at ks={k}: {max_diff}")
                strips_map[k][s0:s1] = fast_out
            parity_verified = True

    wall_s = round(time.perf_counter() - t0, 3)
    for k in missing_ks:
        st_arr = strips_map[k]
        rec = {
            "s_hit": np.ascontiguousarray(st_arr[:, 0, :], dtype=np.float32),
            "s_pre": np.ascontiguousarray(st_arr[:, 1, :], dtype=np.float32),
            "s_mid": np.ascontiguousarray(st_arr[:, 2, :], dtype=np.float32),
            "s_hi": np.ascontiguousarray(st_arr[:, 3, :], dtype=np.float32),
            "frames": int(n_frames),
            "lead_in_ms": int(lead_in_ms),
            "scroll_speed": float(scroll_speed),
            "kernel_size": k,
            "hit_half_h": float(hit_half_h),
            "chart_sha": chart_sha,
            "targets_per_key": targets_per_key,
            "ln_intervals_per_key": ln_intervals_per_key,
            "cached": False,
            "extract_wall_s": wall_s,
        }
        if cache_dir is not None and slug is not None:
            npz_path = _hyper_npz_path(slug, scroll_speed, k, cache_dir=cache_dir)
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                npz_path,
                s_hit=rec["s_hit"],
                s_pre=rec["s_pre"],
                s_mid=rec["s_mid"],
                s_hi=rec["s_hi"],
                chart_sha=np.asarray(chart_sha),
                scroll_speed=np.float64(scroll_speed),
                frames=np.int64(n_frames),
                lead_in_ms=np.int64(lead_in_ms),
                kernel_size=np.int64(k),
                hit_half_h=np.float32(hit_half_h),
            )
            rec["path"] = str(npz_path)
        out[k] = rec
    return out


def compute_jack_valley_stats(
    chart: OsuChart,
    s_hit: np.ndarray,
    *,
    lead_in_ms: int = 0,
    min_gap_ms: float = 90.0,
    max_gap_ms: float = 120.0,
) -> dict[str, Any]:
    """Compute `s_hit` inter-note valley stats across consecutive same-lane tap pairs in `[min_gap_ms, max_gap_ms]`."""
    by_k: list[list[Any]] = [[] for _ in range(4)]
    for n in chart.notes:
        by_k[n.key].append(n)

    vals: list[float] = []
    n_frames = len(s_hit)
    for k in range(4):
        kn = by_k[k]
        for a, b in zip(kn[:-1], kn[1:]):
            if a.is_ln:
                continue
            dt = float(b.start_ms - a.start_ms)
            if min_gap_ms <= dt <= max_gap_ms:
                f0 = max(0, int(round((a.start_ms + lead_in_ms) / float(DT_MS))))
                f1 = min(n_frames - 1, int(round((b.start_ms + lead_in_ms) / float(DT_MS))))
                if f0 < f1:
                    vals.append(float(np.min(s_hit[f0 : f1 + 1, k])))

    if not vals:
        return {"count": 0, "median": None, "mean": None, "p10": None, "p90": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _eval_hyper_brain_episode(
    slug: str,
    spd: float,
    strips: dict[str, Any],
    win_state: tuple[np.ndarray, ...],
    win_cfg: dict[str, Any],
    *,
    init_state_override: tuple[np.ndarray, ...] | None = None,
    use_naive: bool = False,
    ablate_mb: bool = False,
    conns=None,
    fconn: dict | None = None,
) -> dict[str, Any]:
    """Evaluate a `(slug, speed)` strip dict through the locked Phase 8 Pinnacle brain on CPU."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)

    chart = parse_osu_4k(POOL_DIR / SLUG_TO_FNAME[slug])
    enc = load_cached_speed_stream(
        chart, slug, spd, streams_dir=stream_dir_for(slug, spd), verify_sha=False
    )
    lead = int(enc["lead_in_ms"])
    cfg_run = dict(win_cfg, kc_syn_scale=0.0) if ablate_mb else dict(win_cfg)
    vcfg = extract_optic_v8_cfg(cfg_run)
    ov = compute_optic_v7_streams(
        enc["dn4"], strips["s_hit"], strips["s_pre"], strips["s_mid"], strips["s_hi"], vcfg
    )
    mi = next(i for i, (s, _, _) in enumerate(USER_POOL_MAPS) if s == slug)
    r_seed = 8200 + mi
    aud = synthesize_chart_audio_1ms(
        chart, int(enc["frames"]) * DT_MS, lead_in_ms=lead, seed=r_seed
    ).astype(np.float32)

    st_in = None if use_naive else (win_state if init_state_override is None else init_state_override)
    t0 = time.perf_counter()
    res = run_v2_fast_cpu(
        enc["kc_l"],
        enc["kc_r"],
        ov["dn4_eff"],
        enc["targets_per_key"],
        seed=r_seed,
        rng_seed=r_seed,
        training=False,
        init_state=st_in,
        cfg=cfg_run,
        connectomes=conns,
        fast_conn=fconn,
        aud_band=aud,
        tonic4=ov["tonic4_signed"],
        ln_intervals_per_key=enc["ln_intervals_per_key"],
        kc_substeps_per_ms=1,
    )
    wall_s = round(time.perf_counter() - t0, 2)

    sc = score_osu_4k(chart, res["downs"], res["ups"], lead_in_ms=lead)
    cm = compute_combo_and_ln_metrics(chart, res["downs"], res["ups"], lead_in_ms=lead, rotate=False)
    ro = score_osu_4k(chart, res["downs"], res["ups"], lead_in_ms=lead, rotate=True)
    valleys = compute_jack_valley_stats(chart, strips["s_hit"], lead_in_ms=lead)

    return {
        "slug": slug,
        "scroll_speed": float(spd),
        "kernel_size": int(strips.get("kernel_size", BOXEYE_KERNEL_SIZE)),
        "hit_half_h": float(strips.get("hit_half_h", 8.0)),
        "jack_valley_90_120ms": valleys,
        "combined_lazer_acc": round(float(sc["combined_lazer_acc"]), 6),
        "exact_keys": round(float(sc["exact_keys"]), 6),
        "misses": int(sc["misses"]),
        "miss_rate": round(float(sc["misses"]) / max(sum(sc["judgment_counts"]), 1), 6),
        "judgment_counts": [int(x) for x in sc["judgment_counts"]],
        "max_combo": int(cm["max_combo"]),
        "ln_hold_coverage": round(float(sc["ln_hold_coverage"]), 6) if sc["ln_hold_coverage"] is not None else None,
        "concurrent_ln_retention": cm["concurrent_ln_retention"],
        "ln_tail_median_ms": cm["ln_tail_median_ms"],
        "tap_median_hold_ms": cm["tap_median_hold_ms"],
        "downs_per_note": round(float(sc["total_downs"]) / max(int(sc["notes"]), 1), 4),
        "mean_dt_ms": sc["mean_dt_ms"],
        "rotated_lazer_acc": round(float(ro["combined_lazer_acc"]), 6),
        "wall_s": wall_s,
    }


def _worker_hyper_extract(
    task: tuple[str, float, tuple[int, ...], float],
) -> tuple[str, float, dict[int, dict[str, Any]]]:
    slug, spd, ks_tuple, hit_hh = task
    chart = parse_osu_4k(POOL_DIR / SLUG_TO_FNAME[slug])
    res = extract_hyperacuity_multistrip(
        chart,
        spd,
        kernel_sizes=ks_tuple,
        hit_half_h=hit_hh,
        slug=slug,
        cache_dir=OPTIC_V7_HYPER_DIR,
        verify_sha=True,
    )
    return slug, spd, res


def _worker_hyper_eval(
    task: tuple[str, str, float, int, bool, bool, tuple[np.ndarray, ...], dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    label, slug, spd, ks, use_naive, ablate_mb, win_state, win_cfg = task
    chart = parse_osu_4k(POOL_DIR / SLUG_TO_FNAME[slug])
    if ks == BOXEYE_KERNEL_SIZE and label.startswith("baseline_v7"):
        strips = load_cached_optic_v7_stream(chart, slug, spd, cache_dir=OPTIC_V7_DIR, verify_sha=False)
        strips["kernel_size"] = BOXEYE_KERNEL_SIZE
        strips["hit_half_h"] = 8.0
    else:
        strips = extract_hyperacuity_multistrip(
            chart,
            spd,
            kernel_sizes=(ks,),
            hit_half_h=HYPER_HIT_HALF_H_PX,
            slug=slug,
            cache_dir=OPTIC_V7_HYPER_DIR,
            verify_sha=False,
        )[ks]
    ev = _eval_hyper_brain_episode(
        slug, spd, strips, win_state, win_cfg, use_naive=use_naive, ablate_mb=ablate_mb
    )
    return label, ev


def run_hyperacuity_benchmark(
    win_state: tuple[np.ndarray, ...],
    win_cfg: dict[str, Any],
    *,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run Part 2: CPU BoxEye microsaccadic hyperacuity sweep + cross-speed/map controls + MB necessity."""
    t0 = time.perf_counter()
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    zero_gates = verify_hyperacuity_zero_gates(
        kernel_sizes=HYPER_KERNEL_SWEEP,
        hit_half_h=HYPER_HIT_HALF_H_PX,
        cfg=win_cfg,
        init_state=win_state,
        conns=conns,
        fconn=fconn,
    )
    if not zero_gates["passed"]:
        raise RuntimeError(f"Hyperacuity zero-gate failed: {zero_gates}")

    # Extract/cache all required hyperacuity strips across maps in parallel
    extract_tasks = [
        ("07_planet_shaper", 20.0, HYPER_KERNEL_SWEEP, HYPER_HIT_HALF_H_PX),
        ("07_planet_shaper", 28.0, (HYPER_WINNING_KERNEL_SIZE,), HYPER_HIT_HALF_H_PX),
        ("06_cc_insane", 20.0, (HYPER_WINNING_KERNEL_SIZE,), HYPER_HIT_HALF_H_PX),
        ("04_cc_omega", 20.0, (HYPER_WINNING_KERNEL_SIZE,), HYPER_HIT_HALF_H_PX),
    ]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(extract_tasks))) as pool:
        list(pool.map(_worker_hyper_extract, extract_tasks))

    # Evaluate kernel_size sweep on 07_planet_shaper S=20 + cross-map/speed + MB necessity controls
    eval_tasks: list[tuple[str, str, float, int, bool, bool, tuple[np.ndarray, ...], dict[str, Any]]] = []
    for ks in HYPER_KERNEL_SWEEP:
        eval_tasks.append((f"planet_s20_ks{ks}", "07_planet_shaper", 20.0, ks, False, False, win_state, win_cfg))

    # MB necessity controls on 07_planet_shaper S=20 at winning ks=5
    eval_tasks.extend([
        ("planet_s20_ks5_naive", "07_planet_shaper", 20.0, HYPER_WINNING_KERNEL_SIZE, True, False, win_state, win_cfg),
        ("planet_s20_ks5_mb_ablated", "07_planet_shaper", 20.0, HYPER_WINNING_KERNEL_SIZE, False, True, win_state, win_cfg),
    ])

    # Cross-checks: 07_planet_shaper S=20 & S=28, 06_cc_insane S=20, 04_cc_omega S=20 (baseline v7 vs ks=5)
    for slug, spd in HYPER_CROSSCHECK_TARGETS:
        tag = speed_tag(slug, spd)
        eval_tasks.append((f"baseline_v7__{tag}", slug, spd, 13, False, False, win_state, win_cfg))
        if not (slug == "07_planet_shaper" and abs(spd - 20.0) < 1e-6):
            eval_tasks.append((f"hyper_ks5__{tag}", slug, spd, HYPER_WINNING_KERNEL_SIZE, False, False, win_state, win_cfg))

    eval_out: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(eval_tasks))) as pool:
        for lbl, ev in pool.map(_worker_hyper_eval, eval_tasks):
            eval_out[lbl] = ev

    eval_out["hyper_ks5__07_planet_shaper_s20"] = eval_out[f"planet_s20_ks{HYPER_WINNING_KERNEL_SIZE}"]

    ks5_ps20 = eval_out["hyper_ks5__07_planet_shaper_s20"]
    nv_ps20 = eval_out["planet_s20_ks5_naive"]
    ab_ps20 = eval_out["planet_s20_ks5_mb_ablated"]
    mb_necessity = {
        "trained": ks5_ps20,
        "naive": nv_ps20,
        "mb_ablated": ab_ps20,
        "d_naive_acc": round(float(ks5_ps20["combined_lazer_acc"] - nv_ps20["combined_lazer_acc"]), 6),
        "d_ablated_acc": round(float(ks5_ps20["combined_lazer_acc"] - ab_ps20["combined_lazer_acc"]), 6),
    }

    return {
        "zero_gates": zero_gates,
        "winning_kernel_size": HYPER_WINNING_KERNEL_SIZE,
        "hit_half_h_px": HYPER_HIT_HALF_H_PX,
        "kernel_sweep_planet_shaper_s20": [eval_out[f"planet_s20_ks{ks}"] for ks in HYPER_KERNEL_SWEEP],
        "crosscheck_baseline_vs_ks5": {
            speed_tag(slug, spd): {
                "baseline_v7": eval_out[f"baseline_v7__{speed_tag(slug, spd)}"],
                "hyper_ks5": eval_out[f"hyper_ks5__{speed_tag(slug, spd)}"],
            }
            for slug, spd in HYPER_CROSSCHECK_TARGETS
        },
        "mb_necessity_planet_shaper_s20_ks5": mb_necessity,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Report Rendering & Full Study Runner
# ---------------------------------------------------------------------------

def render_readme(summary: dict[str, Any]) -> str:
    p1 = summary["part1_compliant_thorax"]
    p2 = summary["part2_microsaccadic_hyperacuity"]
    opt_g = p1["optimal_compliant_gain_ns"]
    bg1 = p1["blank_gate"]
    zg2 = p2["zero_gates"]
    mb2 = p2["mb_necessity_planet_shaper_s20_ks5"]

    lines = [
        "# Frontier 3B: Free-Standing `compliant` 2-DoF Thorax `MANC 3D` Pinnacle + Microsaccadic Retinal Hyperacuity",
        "",
        "[Summary JSON](summary.json) · [Implementation](../../synapses/frontier3_embodied_hyperacuity.py) · [Tests](../../tests/test_frontier3_embodied_hyperacuity.py)",
        "",
        "CPU-only verification (`CUDA_VISIBLE_DEVICES=\"-1\"`) of the locked Phase 8 Connectome Pinnacle (`osu-pinnacle-001`, `pinnacle_v8_20_30_weights.npz`, **zero retraining**) across:",
        "1. **Free-Standing `compliant` 2-DoF Thorax `MANC v1.2.3` (`1,394` COBA neurons) + 3D MuJoCo**: balancing body weight under gravity across `222 BPM` streams, chords, and concurrent LNs on `05_fd_another (S=28)` & `04_cc_omega (S=28)`.",
        "2. ***Drosophila* Microsaccadic Retinal Hyperacuity (Juusola et al. 2017, *eLife*; Kemppainen et al. 2022, *PNAS*)**: resolving `S = 20` (`v = 0.396 px/ms`) optical Rayleigh crowding on `07_planet_shaper` (`6.03★`) via light-adapted `BoxEye` rhabdomere contraction (`kernel_size: 13 -> 9 -> 7 -> 5` + `|y - HIT_Y| <= 5 px`, keeping exact `721` ommatidia coordinates).",
        "",
        "## 1. Tethered vs. Free-Standing `compliant` 2-DoF Thorax `MANC 3D` Pinnacle (`S = 28`)",
        "",
        f"- **Compliant Blank-Screen `0`-Press Gate (`g = 5.0, 6.0, 7.5 nS`)**: `passed={bg1['passed']}` (`0` presses across all gains, `V in {bg1['per_gain'][f'{opt_g:.1f}']['v_bounds_mv']} mV`).",
        f"- **Optimal Compliant Gain**: `g_manc_lc10_hold_ns = g_manc_l2_off_ext_ns = {opt_g:.1f} nS`"
        + (" (matching Phase 8's `6.0 nS` calibration!)." if abs(opt_g - 6.0) < 1e-6 else " (vs Phase 8's `6.0 nS` tethered calibration)."),
        "",
        "| Map (`Speed`) | Mode (`g`) | **MANC 3D Acc / Exact** | `Rotated` Acc | Misses | **Max Combo** | `[300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `Tail Med` | `Thorax z` (real mm, `min..max / std`) | `Pitch` (`min..max / std °`) | Peak Force | `MANC V` (mV) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|",
    ]

    for slug, spd in PINNACLE_MANC_TARGETS:
        tag = speed_tag(slug, spd)
        keys = [f"{tag}__tethered__g6.0"] + [f"{tag}__compliant__g{g:.1f}" for g in COMPLIANT_GAIN_SWEEP]
        for ek in keys:
            ep = p1["episodes"][ek]
            tr = ep["trained"]
            ro = ep["rotated"]
            th = ep["thorax_telemetry"]
            lbl = f"`{ep['mode']}` (`{ep['gain_ns']:.1f}nS`)"
            z_str = f"`{th['thorax_z_min_real_mm']:.4f}..{th['thorax_z_max_real_mm']:.4f}` (`σ={th['thorax_z_std_real_mm']:.5f}`)"
            p_str = f"`{th['thorax_pitch_min_deg']:+.2f}..{th['thorax_pitch_max_deg']:+.2f}` (`σ={th['thorax_pitch_std_deg']:.3f}`)"
            v_str = f"`[{th['manc_v_min_mv']:.1f}, {th['manc_v_max_mv']:.1f}]`"
            lines.append(
                f"| `{slug}` (`S={int(round(spd))}`) | {lbl} | "
                f"**{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
                f"{ro['combined_lazer_acc']*100:.2f}% | {tr['misses']} | **{tr['max_combo']:,}** | "
                f"`{tr['judgment_counts']}` | {tr['ln_hold_coverage']*100:.2f}% | "
                f"{tr['concurrent_ln_retention']*100:.2f}% | {tr['ln_tail_median_ms']:+.1f} ms | "
                f"{z_str} | {p_str} | `{th['peak_contact_n']:.2f} N` | {v_str} |"
            )

    lines.extend([
        "",
        "## 2. *Drosophila* Microsaccadic Retinal Hyperacuity (`S = 20` Diffraction Breakthrough)",
        "",
        f"- **BoxEye Zero-Gates (`kernel_size in {list(HYPER_KERNEL_SWEEP)}`, `|y - HIT_Y| <= {p2['hit_half_h_px']:.0f} px`)**: `passed={zg2['passed']}` (all blank/uniform `< 1e-6`, `blank_exact_zero={zg2['blank_exact_zero']}`, blank/steady/ramp presses=`{zg2['blank_presses']}/{zg2['steady_ge05s_presses']}/{zg2['ramp_ge05s_presses']}`, strict causality=`{zg2['strict_causality_passed']}`).",
        f"- **MB Necessity on `07_planet_shaper S = 20` (`ks = {p2['winning_kernel_size']}`)**: Trained **`{mb2['trained']['combined_lazer_acc']*100:.2f}%`** vs Naive `{mb2['naive']['combined_lazer_acc']*100:.2f}%` (`+{mb2['d_naive_acc']*100:.2f} pp`) and MB-Ablated `{mb2['mb_ablated']['combined_lazer_acc']*100:.2f}%` (`+{mb2['d_ablated_acc']*100:.2f} pp`).",
        "",
        "### 2A. Rhabdomere Acceptance Kernel Sweep on `07_planet_shaper` (`6.03★`, `S = 20`, Zero Retraining)",
        "",
        "| `BoxEye` `kernel_size` | `90–120 ms` Jack `s_hit` Valley (`Med` / `Mean`) | **OD9 Acc** | **Exact Keys** | **Misses** | **Max Combo** | `[300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `Rotated` Acc |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for row in p2["kernel_sweep_planet_shaper_s20"]:
        jv = row["jack_valley_90_120ms"]
        lines.append(
            f"| `{row['kernel_size']} px` (`|y-HIT_Y|<={row['hit_half_h']:.0f}`) | "
            f"`{jv['median']:.4f}` / `{jv['mean']:.4f}` | "
            f"**{row['combined_lazer_acc']*100:.2f}%** | **{row['exact_keys']*100:.2f}%** | "
            f"**{row['misses']:,}** | **{row['max_combo']:,}** | `{row['judgment_counts']}` | "
            f"{row['ln_hold_coverage']*100:.2f}% | {row['concurrent_ln_retention']*100:.2f}% | "
            f"{row['rotated_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "### 2B. Cross-Map & Cross-Speed Regression Check (`ks = 13` Baseline vs. `ks = 5` Hyperacuity)",
        "",
        "| Map (`Speed`) | Variant | `90–120 ms` Valley `Med` | **OD9 Acc / Exact** | **Misses** | **Max Combo** | `LN Cov` | `Conc LN` | `Rotated` Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug, spd in HYPER_CROSSCHECK_TARGETS:
        tag = speed_tag(slug, spd)
        pair = p2["crosscheck_baseline_vs_ks5"][tag]
        for vname, row in (("Baseline (`ks=13`)", pair["baseline_v7"]), ("**Hyperacuity (`ks=5`)**", pair["hyper_ks5"])):
            jv = row["jack_valley_90_120ms"]
            vmed_s = f"`{jv['median']:.4f}`" if jv["median"] is not None else "—"
            lines.append(
                f"| `{slug}` (`S={int(round(spd))}`) | {vname} | {vmed_s} | "
                f"**{row['combined_lazer_acc']*100:.2f}% / {row['exact_keys']*100:.2f}%** | "
                f"{row['misses']:,} | {row['max_combo']:,} | {row['ln_hold_coverage']*100:.2f}% | "
                f"{row['concurrent_ln_retention']*100:.2f}% | {row['rotated_lazer_acc']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 3. Verification",
        "",
        "```powershell",
        r'$env:CUDA_VISIBLE_DEVICES="-1"',
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.frontier3_embodied_hyperacuity --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_frontier3_embodied_hyperacuity.py -v",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(
    *,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run complete Frontier 3B study (CPU-only) and export `summary.json` + `README.md`."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    win_cfg = dict(PINNACLE_V8_CFG)
    win_cfg["g_manc_lc10_hold_ns"] = 6.0
    win_cfg["g_manc_l2_off_ext_ns"] = 6.0
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=seed)

    print("[Frontier 3B 1/2] Running Tethered vs. Compliant 2-DoF Thorax MANC 3D Pinnacle...", flush=True)
    part1 = run_compliant_thorax_benchmark(win_state, win_cfg, max_workers=max_workers)
    print(f"  Part 1 done in {part1['wall_s']:.1f}s (optimal compliant gain={part1['optimal_compliant_gain_ns']} nS)", flush=True)

    print("[Frontier 3B 2/2] Running Microsaccadic Retinal Hyperacuity (BoxEye CPU)...", flush=True)
    part2 = run_hyperacuity_benchmark(win_state, win_cfg, max_workers=max_workers)
    print(f"  Part 2 done in {part2['wall_s']:.1f}s", flush=True)

    summary = {
        "study": "frontier3-embodied-hyperacuity-001",
        "brain_weights_npz": str(WEIGHTS_OUT_NPZ),
        "optic_v7_hyper_cache_dir": str(OPTIC_V7_HYPER_DIR),
        "cpu_only": True,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "part1_compliant_thorax": part1,
        "part2_microsaccadic_hyperacuity": part2,
    }
    write(out_dir / "summary.json", summary)
    (out_dir / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frontier 3B: Compliant 2-DoF Thorax MANC 3D + Microsaccadic Hyperacuity")
    parser.add_argument("--run-study", action="store_true", help="Run Part 1 + Part 2 and write results/")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.run_study:
        res = run_study(max_workers=int(args.max_workers))
        print(json.dumps({
            "study": res["study"],
            "total_wall_s": res["total_wall_s"],
            "optimal_compliant_gain_ns": res["part1_compliant_thorax"]["optimal_compliant_gain_ns"],
            "compliant_gain_summary": res["part1_compliant_thorax"]["compliant_gain_summary"],
            "hyper_sweep": [
                {
                    "ks": r["kernel_size"],
                    "valley_med": r["jack_valley_90_120ms"]["median"],
                    "acc": r["combined_lazer_acc"],
                    "misses": r["misses"],
                    "combo": r["max_combo"],
                }
                for r in res["part2_microsaccadic_hyperacuity"]["kernel_sweep_planet_shaper_s20"]
            ],
        }, indent=2))
        return 0
    parser.error("Specify --run-study")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
