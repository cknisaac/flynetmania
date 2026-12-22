"""Tests for Frontier 3A: 100% Biophysical Cellular COBA Drosophila Optic Lobe (`synapses/coba_optic_lobe.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from synapses.coba_optic_lobe import (
    C_M_VS_PF,
    COBA_OPTIC_DEFAULT_CFG,
    E_L_MEDULLA_MV,
    E_L_TM9_LEAK_MV,
    E_L_VS_MV,
    E_REST_TM9_MV,
    G_L_VS_NS,
    N_COBA_OFF_SNAP_CELLS,
    N_COBA_OPTIC_CELLS,
    N_COBA_OPTIC_TOTAL_COMPARTMENTS,
    TAU_SPEED_ADAPT_MS,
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
from synapses.osu_user_pool_trainer import POOL_DIR, UNSEEN_MAP_PATH, synthesize_chart_audio_1ms

FRONTIER3_OUT_DIR = Path("results/frontier3-coba-optic-001")


def test_coba_biophysical_gates_causality_and_histamine_physics():
    """Verify blank/uniform/ramp 0.0 gates, [-80, +10] mV bounds, histamine inversion, Tm9 OFF / Mi4 ON, VS 20ms tau_m, causality, and brain 0/0/0."""
    assert N_COBA_OPTIC_CELLS == 201
    assert N_COBA_OFF_SNAP_CELLS == 4
    assert N_COBA_OPTIC_TOTAL_COMPARTMENTS == 205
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
    assert fl["mi4_max_mv"] > -35.0
    assert fl["tm9_min_mv"] < E_REST_TM9_MV - 8.0
    assert fl["tm9_max_mv"] > E_REST_TM9_MV + 5.0
    assert fl["r_hist_peak"] > 0.5

    # P0-1: True Tm9 sustained OFF + True Mi4 sustained ON polarity gate
    assert rep["tm9_off_mi4_on_polarity_passed"] is True
    pol = rep["tm9_mi4_polarity"]
    assert pol["tm9_dark_pre_mv"] == E_REST_TM9_MV
    assert pol["tm9_bright_min_mv"] < E_REST_TM9_MV - 8.0
    assert pol["tm9_bright_max_mv"] < E_REST_TM9_MV - 8.0
    assert pol["tm9_off_rebound_max_mv"] > E_REST_TM9_MV + 5.0
    assert pol["mi4_dark_pre_mv"] == E_L_MEDULLA_MV
    assert pol["mi4_bright_max_mv"] > -35.0
    assert abs(pol["mi4_dark_post_mv"] - E_L_MEDULLA_MV) < 1e-3

    # P0-4: True physiological VS passive tau_m = 20.0 ms + slow 7.5 s central speed adaptation
    assert rep["vs_fast_tau_passed"] is True
    vs_step = rep["vs_step_response"]
    assert vs_step["vs_passive_tau_ms"] == 20.0
    assert 15.0 <= vs_step["vs_empirical_tau_ms"] <= 26.0
    assert vs_step["vs_peak_dev_mv"] > 4.0
    assert vs_step["vs_dev_at_100ms_mv"] < 0.02 * vs_step["vs_peak_dev_mv"]
    assert vs_step["env_shift_100ms_px_ms"] > 0.90 * vs_step["env_shift_0_px_ms"]
    assert vs_step["tau_speed_adapt_ms"] == TAU_SPEED_ADAPT_MS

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
        assert "v_vs_trace" in res and "v_speed_env_trace" in res
        assert np.array_equal(res["v_vs"], res["v_speed_env_trace"])
        assert np.array_equal(res["v_vs_trace"], st["v_vs_trace"])
        assert np.array_equal(res["v_speed_env_trace"], st["v_speed_env_trace"])
        # Fast 20 ms VS membrane voltage fluctuates dynamically in mV around E_L_VS_MV (-50 mV)
        assert float(np.min(res["v_vs_trace"])) >= V_MIN_PHYS_MV
        assert float(np.max(res["v_vs_trace"])) <= V_MAX_PHYS_MV
        assert float(np.std(res["v_vs_trace"][300:])) > 0.5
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

    # Verify zero degradation on 05_fd_another and unseen_human_pick (S=28) CPU drop-in eval
    for slug, map_path, rseed in (
        ("05_fd_another", POOL_DIR / "05_fd_another.osu", 8204),
        ("unseen_human_pick", UNSEEN_MAP_PATH, 8205),
    ):
        ch_m = parse_osu_4k(map_path)
        enc_m = load_cached_speed_stream(ch_m, slug, 28.0, verify_sha=False)
        v7_m = load_cached_optic_v7_stream(ch_m, slug, 28.0, verify_sha=False)
        lead_m = int(enc_m["lead_in_ms"])
        aud_m = synthesize_chart_audio_1ms(ch_m, int(enc_m["frames"]) * 5, lead_in_ms=lead_m, seed=rseed).astype(np.float32)
        d_m, t_m, st_m = run_coba_optic_lobe_5ms(
            enc_m["dn4"], v7_m["s_hit"], v7_m["s_pre"], v7_m["s_mid"], v7_m["s_hi"], win_cfg
        )
        assert V_MIN_PHYS_MV <= st_m["v_min_mv"] <= st_m["v_max_mv"] <= V_MAX_PHYS_MV
        r_m = run_v2_fast_cpu(
            enc_m["kc_l"], enc_m["kc_r"], d_m, enc_m["targets_per_key"],
            seed=rseed, rng_seed=rseed, training=False, init_state=win_state, cfg=win_cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud_m, tonic4=t_m,
            ln_intervals_per_key=enc_m["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        ev_m = _score_episode_challenger(ch_m, r_m, lead_m, 28.0, include_rotated=False)["trained"]
        assert ev_m["combined_lazer_acc"] >= 0.995, f"{slug} S=28 acc={ev_m['combined_lazer_acc']:.4f}"
        assert ev_m["concurrent_ln_retention"] >= 0.99, f"{slug} S=28 ln_ret={ev_m['concurrent_ln_retention']:.4f}"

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


def test_coba_audit_fixes_buf_mi4_init_nan_gate_vs_20ms_tm9_off_and_cpu_boxeye():
    """Verify P0-1/P0-4/P0-6/P1-1/P1-3/P1-4 fixes: Tm9 OFF, Mi4 ON, VS tau_m=20 ms, buf_mi4_mid init, NaN gate, div0 guard, CPU BoxEye."""
    # 1. Exact cell accounting & physiological VS membrane constants (tau_VS = 20.0 pF / 1.0 nS = 20.0 ms)
    assert N_COBA_OPTIC_CELLS == 201
    assert N_COBA_OFF_SNAP_CELLS == 4
    assert N_COBA_OPTIC_TOTAL_COMPARTMENTS == 205
    assert C_M_VS_PF == 20.0
    assert G_L_VS_NS == 1.0
    assert C_M_VS_PF / G_L_VS_NS == 20.0
    assert TAU_SPEED_ADAPT_MS == 7500.0
    assert E_L_MEDULLA_MV == -60.0
    assert E_L_TM9_LEAK_MV == -65.0
    assert E_REST_TM9_MV == -50.0
    assert E_L_VS_MV == -50.0

    # 1b. Explicit direct check: Tm9 strictly sustained OFF & Mi4 strictly sustained ON
    n_step = 80
    z_step = np.zeros((n_step, 4), dtype=np.float32)
    s_step = np.zeros((n_step, 4), dtype=np.float32)
    s_step[10:40, :] = 0.60  # bright step t = 50..200 ms, then dark OFF t = 200..400 ms
    res_step = compute_coba_optic_streams(z_step, s_step, s_step, s_step, s_step)
    dp = res_step["stats"]["diag_peaks"]  # [r_max, l1_min, mi1_max, lc10_max, tm1_max, mi4_max, tm9_min, tm9_max]
    # Dark pre-step: Mi4 at -60 mV, Tm9 at -50 mV
    assert np.allclose(dp[:10, 5], E_L_MEDULLA_MV, atol=1e-6)
    assert np.allclose(dp[:10, 6], E_REST_TM9_MV, atol=1e-6)
    assert np.allclose(dp[:10, 7], E_REST_TM9_MV, atol=1e-6)
    # Bright step: Mi4 depolarizes strongly (> -30 mV), Tm9 hyperpolarizes strictly below -50 mV (< -58 mV)
    assert float(np.max(dp[12:40, 5])) > -30.0
    assert float(np.max(dp[12:40, 7])) < E_REST_TM9_MV - 8.0
    assert float(np.min(dp[12:40, 6])) < E_REST_TM9_MV - 8.0
    # Dark OFF rebound: Tm9 rebounds/depolarizes strictly above -50 mV (> -45 mV) while Mi4 returns to -60 mV
    assert float(np.max(dp[40:55, 7])) > E_REST_TM9_MV + 5.0
    assert abs(float(dp[-1, 5]) - E_L_MEDULLA_MV) < 1e-4

    # 1c. Explicit direct check: fast 20 ms VS relaxation (< 100 ms) vs smooth 7.5 s v_speed_env
    n_mv = 100
    z_mv = np.zeros((n_mv, 4), dtype=np.float32)
    s_hi_mv = np.zeros((n_mv, 4), dtype=np.float32)
    s_mid_mv = np.zeros((n_mv, 4), dtype=np.float32)
    s_hi_mv[4:12, :] = 0.65
    s_mid_mv[17:25, :] = 0.65  # 65 ms lag -> 0.40 px/ms
    res_mv = compute_coba_optic_streams(z_mv, z_mv, z_mv, s_mid_mv, s_hi_mv)
    v_vs_mv = res_mv["v_vs_trace"]
    v_env = res_mv["v_speed_env_trace"]
    peak_dev = float(np.max(np.abs(v_vs_mv[:35] - E_L_VS_MV)))
    assert peak_dev > 4.0
    # Relaxed by > 98% within 100 ms after motion stops (f=26 -> f=46)
    assert float(abs(v_vs_mv[46] - E_L_VS_MV)) < 0.02 * peak_dev
    # Slow speed envelope retains > 90% of its speed shift over the same 100 ms
    env_0 = float(abs(v_env[26] - COBA_OPTIC_DEFAULT_CFG["vs_v_init_px_ms"]))
    env_100 = float(abs(v_env[46] - COBA_OPTIC_DEFAULT_CFG["vs_v_init_px_ms"]))
    assert env_0 > 1e-3 and env_100 > 0.90 * env_0

    # 2. P1-1: buf_mi4_mid initialized to E_L_MEDULLA_MV (-60 mV), NOT 0.0 mV (E_exc).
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
