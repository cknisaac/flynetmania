"""Tests for Frontier 3A: 100% Biophysical Cellular COBA Drosophila Optic Lobe (`synapses/coba_optic_lobe.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from synapses.coba_optic_lobe import (
    COBA_OPTIC_DEFAULT_CFG,
    E_L_MEDULLA_MV,
    G_L_VS_NS,
    N_COBA_OFF_SNAP_CELLS,
    N_COBA_OPTIC_CELLS,
    N_COBA_OPTIC_TOTAL_COMPARTMENTS,
    V_MAX_PHYS_MV,
    V_MIN_PHYS_MV,
    build_coba_optic_cfg,
    compute_coba_optic_streams,
    run_coba_optic_lobe_5ms,
    verify_coba_optic_lobe_gates,
)
from synapses.frontier3_embodied_hyperacuity import get_hyperacuity_boxeye
from synapses.level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_5k_challenger import _score_episode_challenger
from synapses.osu_mania_fly_arena import FRAME_SIZE, parse_osu_4k
from synapses.osu_optic_lobe_v7 import get_boxeye, load_cached_optic_v7_stream
from synapses.osu_pinnacle import OUT_DIR as PINNACLE_OUT_DIR, WEIGHTS_OUT_NPZ
from synapses.osu_user_pool_multispeed import load_cached_speed_stream
from synapses.osu_user_pool_trainer import POOL_DIR, synthesize_chart_audio_1ms

FRONTIER3_OUT_DIR = Path("results/frontier3-coba-optic-001")


def test_coba_biophysical_gates_causality_and_histamine_physics():
    """Verify blank/uniform/ramp 0.0 gates, [-80, +10] mV bounds, histamine inversion, causality, and brain 0/0/0."""
    assert N_COBA_OPTIC_CELLS == 185
    cfg = build_coba_optic_cfg()
    assert cfg["dn4_w"] == COBA_OPTIC_DEFAULT_CFG["dn4_w"]

    pinnacle_sum = json.loads((PINNACLE_OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(pinnacle_sum["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    rep = verify_coba_optic_lobe_gates(
        win_cfg,
        connectomes=conns,
        fast_conn=fconn,
        init_state=win_state,
        pool_dir=POOL_DIR,
        check_brain_gates=True,
    )
    assert rep["passed"] is True
    assert rep["zero_screens_passed"] is True
    for scr in rep["zero_screens"].values():
        assert scr["max_abs_dn4_eff"] == 0.0
        assert scr["max_abs_tonic4_signed"] == 0.0
        assert scr["at_rest_el"] is True
        assert scr["passed"] is True

    assert rep["voltage_bounds_passed"] is True
    assert V_MIN_PHYS_MV <= rep["v_min_mv"] <= rep["v_max_mv"] <= V_MAX_PHYS_MV

    assert rep["histamine_sign_inversion_passed"] is True
    fl = rep["flash_physics"]
    assert fl["r_max_mv"] > -40.0
    assert fl["l1_min_mv"] < -65.0
    assert fl["mi1_max_mv"] > -40.0
    assert fl["r_hist_peak"] > 0.5

    assert rep["steady_adaptation_passed"] is True
    assert rep["steady_tail_max_abs_dn4_eff"] == 0.0
    assert rep["causality_passed"] is True

    bg = rep["brain_gates"]
    assert bg["passed"] is True
    assert bg["blank_presses"] == 0
    assert bg["steady_ge05s_presses"] == 0
    assert bg["ramp_ge05s_presses"] == 0
    assert bg["omega_with_tonic_ln_cov"] > bg["omega_no_tonic_ln_cov"] + 0.50
    assert bg["omega_acc"] >= 0.995


def test_coba_t4_vs_speed_tracking_and_lc10_tap_rejection():
    """Verify biophysical T4->VS velocity ordering across S=20/28/30 and <1% tap FP / 100% LN detection."""
    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    pinnacle_sum = json.loads((PINNACLE_OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(pinnacle_sum["winning_cfg"])

    vs_medians: dict[float, float] = {}
    for spd in (20.0, 28.0, 30.0):
        enc = load_cached_speed_stream(ch, "04_cc_omega", spd, verify_sha=False)
        v7 = load_cached_optic_v7_stream(ch, "04_cc_omega", spd, verify_sha=False)
        res = compute_coba_optic_streams(
            enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"], win_cfg
        )
        st = res["stats"]
        assert V_MIN_PHYS_MV <= st["v_min_mv"] <= st["v_max_mv"] <= V_MAX_PHYS_MV
        vs_medians[spd] = float(np.median(res["v_vs"][300:]))

        if spd == 28.0:
            t_coba = res["tonic4_signed"]
            lead = int(enc["lead_in_ms"])
            ln_mask = np.zeros_like(t_coba, dtype=bool)
            for k, ivs in enumerate(enc["ln_intervals_per_key"]):
                for s_ms, e_ms in ivs:
                    ln_mask[max(0, (s_ms - 60) // 5) : min(len(t_coba), (e_ms + 60) // 5), k] = True
            tap_fp, n_taps, ln_det, n_lns = 0, 0, 0, 0
            for n in ch.notes:
                if n.is_ln:
                    n_lns += 1
                    if np.any(t_coba[max(0, (lead + int(n.start_ms) - 20) // 5) : min(len(t_coba), (lead + int(n.end_ms) - 10) // 5), n.key] > 0.18):
                        ln_det += 1
                else:
                    n_taps += 1
                    f0 = max(0, (lead + int(n.start_ms) - 40) // 5)
                    f1 = min(len(t_coba), (lead + int(n.start_ms) + 40) // 5)
                    if np.any((t_coba[f0:f1, n.key] > 0.18) & (~ln_mask[f0:f1, n.key])):
                        tap_fp += 1
            assert tap_fp / max(n_taps, 1) < 0.01
            assert ln_det == n_lns

    assert vs_medians[20.0] < vs_medians[28.0] < vs_medians[30.0]
    assert 0.37 <= vs_medians[20.0] <= 0.43
    assert 0.51 <= vs_medians[28.0] <= 0.59
    assert 0.54 <= vs_medians[30.0] <= 0.63


def test_coba_drop_in_pinnacle_cpu_and_archived_summary():
    """Verify live CPU drop-in parity on 04_cc_omega (S=28) vs Naive control and archived Frontier 3A results."""
    pinnacle_sum = json.loads((PINNACLE_OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(pinnacle_sum["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    enc = load_cached_speed_stream(ch, "04_cc_omega", 28.0, verify_sha=False)
    v7 = load_cached_optic_v7_stream(ch, "04_cc_omega", 28.0, verify_sha=False)
    lead = int(enc["lead_in_ms"])
    aud = synthesize_chart_audio_1ms(ch, int(enc["frames"]) * 5, lead_in_ms=lead, seed=8203).astype(np.float32)

    d_coba, t_coba, _ = run_coba_optic_lobe_5ms(
        enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"], win_cfg
    )
    r_tr = run_v2_fast_cpu(
        enc["kc_l"], enc["kc_r"], d_coba, enc["targets_per_key"],
        seed=8203, rng_seed=8203, training=False, init_state=win_state, cfg=win_cfg,
        connectomes=conns, fast_conn=fconn, aud_band=aud, tonic4=t_coba,
        ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
    )
    r_nv = run_v2_fast_cpu(
        enc["kc_l"], enc["kc_r"], d_coba, enc["targets_per_key"],
        seed=8203, rng_seed=8203, training=False, init_state=None, cfg=win_cfg,
        connectomes=conns, fast_conn=fconn, aud_band=aud, tonic4=t_coba,
        ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
    )
    ev_tr = _score_episode_challenger(ch, r_tr, lead, 28.0, include_rotated=False)["trained"]
    ev_nv = _score_episode_challenger(ch, r_nv, lead, 28.0, include_rotated=False)["trained"]

    assert ev_tr["combined_lazer_acc"] >= 0.995
    assert ev_tr["max_combo"] == 1145
    assert ev_tr["concurrent_ln_retention"] >= 0.99
    assert ev_tr["combined_lazer_acc"] - ev_nv["combined_lazer_acc"] >= 0.35

    # Verify archived Frontier 3A summary & README
    assert (FRONTIER3_OUT_DIR / "README.md").is_file()
    summary = json.loads((FRONTIER3_OUT_DIR / "summary.json").read_text(encoding="utf8"))
    assert summary["study"] == "frontier3-coba-optic-001"
    assert summary["cpu_only"] is True
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["manc_blank_presses"] == 0
    ag = summary["aggregate"]
    assert ag["coba_mean_acc"] >= 0.995
    assert ag["coba_peak_combo"] >= 2500
    assert ag["coba_concurrent_ln_mean"] >= 0.98
    assert ag["max_lc10_tap_fp_rate"] < 0.01
    assert ag["min_lc10_ln_det_rate"] == 1.0
    for key in ("05_fd_another_s28", "04_cc_omega_s28"):
        m3 = summary["manc_3d_coba"][key]["coba_3d"]
        assert m3["combined_lazer_acc"] >= 0.995
        assert m3["concurrent_ln_retention"] >= 0.99


def test_coba_audit_fixes_buf_tm9_init_nan_gate_gl_vs_and_cpu_boxeye():
    """Verify P0-4/P0-6/P1-1/P1-3/P1-4 fixes: buf_tm9_mid init, NaN rejection, div0 guard, gl_vs, CPU BoxEye."""
    # 1. Exact cell accounting & G_L_VS_NS alignment (tau_VS = 1500 pF / 0.20 nS = 7.5 s)
    assert N_COBA_OPTIC_CELLS == 185
    assert N_COBA_OFF_SNAP_CELLS == 4
    assert N_COBA_OPTIC_TOTAL_COMPARTMENTS == 189
    assert G_L_VS_NS == 0.20
    assert E_L_MEDULLA_MV == -60.0

    # 2. P1-1: buf_tm9_mid initialized to E_L_MEDULLA_MV (-60 mV), NOT 0.0 mV (E_exc).
    # Compare zero-lead-in active bar stream vs identical stream preceded by 40 blank frames (200 ms > 128 ms ring).
    cfg_slow = build_coba_optic_cfg(vs_v_init_px_ms=0.35)
    t_act = 30
    lead_pad = 40
    z_act = np.zeros((t_act, 4), dtype=np.float32)
    s_bar = np.zeros((t_act, 4), dtype=np.float32)
    s_bar[:15, 0] = 0.50
    d_zero_lead, t_zero_lead, _ = run_coba_optic_lobe_5ms(z_act, s_bar, s_bar, s_bar, z_act, cfg_slow)

    z_pad = np.zeros((lead_pad + t_act, 4), dtype=np.float32)
    s_bar_pad = np.zeros((lead_pad + t_act, 4), dtype=np.float32)
    s_bar_pad[lead_pad : lead_pad + 15, 0] = 0.50
    d_padded, t_padded, _ = run_coba_optic_lobe_5ms(z_pad, s_bar_pad, s_bar_pad, s_bar_pad, z_pad, cfg_slow)
    assert np.allclose(d_zero_lead, d_padded[lead_pad:], atol=1e-6)
    assert np.allclose(t_zero_lead, t_padded[lead_pad:], atol=1e-6)

    # 3. P1-3: bar_thresh >= 0.50 and mid_off_thresh >= 0.50 never divide by zero or flip sign
    for th in (0.50, 0.65):
        cfg_hi = build_coba_optic_cfg(bar_thresh=th, mid_off_thresh=th)
        s_hi_bar = np.full((40, 4), 0.90, dtype=np.float32)
        z_40 = np.zeros((40, 4), dtype=np.float32)
        d_hi, t_hi, st_hi = run_coba_optic_lobe_5ms(z_40, s_hi_bar, s_hi_bar, s_hi_bar, z_40, cfg_hi)
        assert np.isfinite(d_hi).all()
        assert np.isfinite(t_hi).all()
        assert np.isfinite(st_hi["v_min_mv"]) and np.isfinite(st_hi["v_max_mv"])
        assert V_MIN_PHYS_MV <= st_hi["v_min_mv"] <= st_hi["v_max_mv"] <= V_MAX_PHYS_MV

    # 4. P1-4: NaN cell voltage propagates non-finite bounds instead of silently passing [-80, +10] mV
    z_10 = np.zeros((10, 4), dtype=np.float32)
    s_nan = np.zeros((10, 4), dtype=np.float32)
    s_nan[2, 1] = np.nan
    _d_nan, _t_nan, st_nan = run_coba_optic_lobe_5ms(z_10, s_nan, z_10, z_10, z_10)
    assert not np.isfinite(st_nan["v_min_mv"])
    assert not np.isfinite(st_nan["v_max_mv"])

    # 5. P0-6: CPU BoxEye & Hyperacuity BoxEye work cleanly even on CUDA-enabled hosts
    eye_cpu, yx_cpu, dev_cpu = get_boxeye(device="cpu")
    assert dev_cpu.type == "cpu"
    assert eye_cpu.receptor_centers.device.type == "cpu"
    assert eye_cpu.min_frame_size.device.type == "cpu"
    assert eye_cpu.conv.weight.device.type == "cpu"
    x_cpu = torch.full((1, 1, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        out_cpu = eye_cpu(x_cpu)
    assert out_cpu.device.type == "cpu"
    assert out_cpu.shape == (1, 1, 1, len(yx_cpu))

    eye_h, _yx_h, dev_h = get_hyperacuity_boxeye(5, device="cpu")
    assert dev_h.type == "cpu"
    assert eye_h.min_frame_size.device.type == "cpu"
    assert eye_h.conv.weight.device.type == "cpu"
    with torch.no_grad():
        out_h = eye_h(x_cpu)
    assert out_h.device.type == "cpu"
    assert out_h.shape == (1, 1, 1, len(yx_cpu))
