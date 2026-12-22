"""Tests for Stage 2 Full Biophysical COBA Drosophila Optic Lobe v2 (`synapses/coba_optic_v2.py`).

CPU-only test suite verifying all 4 Stage 2 biophysical upgrades, strict t+1 causality,
exact blank/steady/slow-ramp zero outputs, and drop-in parity on `04_cc_omega` (a TRAIN_SLUG).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.coba_optic_lobe import compute_coba_optic_streams
from synapses.coba_optic_v2 import (
    C_M_VS_PF,
    COBA_OPTIC_V2_DEFAULT_CFG,
    E_CL_GLUCL_MV,
    E_CL_HIS_MV,
    E_L_LAMINA_MV,
    E_L_MEDULLA_MV,
    E_L_PHOTORECEPTOR_MV,
    E_L_VS_MV,
    E_REST_MI9_MV,
    E_REST_TM9_MV,
    G_L_VS_NS,
    N_COBA_OFF_SNAP_CELLS,
    N_COBA_OPTIC_V2_CELLS,
    N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS,
    TAU_SPEED_ADAPT_MS,
    TAU_VS_PASSIVE_MS,
    V_MAX_PHYS_MV,
    V_MIN_PHYS_MV,
    build_coba_optic_v2_cfg,
    compute_coba_optic_v2_streams,
    compute_dark_equilibria,
    measure_t4_t5_direction_selectivity,
    run_coba_optic_v2_5ms,
    sample_microsaccadic_boxeye,
    verify_coba_optic_v2_gates,
)
from synapses.level5_pure_bio_v2 import load_pure_bio_weights_npz
from synapses.level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_5k_challenger import _score_episode_challenger
from synapses.osu_mania_fly_arena import (
    DT_MS,
    FRAME_SIZE,
    OsuChart,
    OsuNote,
    TimingPoint,
    parse_osu_4k,
    render_osu_4k_movie as arena_render_osu_4k_movie,
    scroll_speed_geometry,
)
from synapses.osu_optic_lobe_v7 import (
    build_multistrip_boxeye_projections,
    get_boxeye,
    load_cached_optic_v7_stream,
)
from synapses.osu_pinnacle import OUT_DIR as PINNACLE_OUT_DIR, WEIGHTS_OUT_NPZ
from synapses.osu_user_pool_multispeed import load_cached_speed_stream
from synapses.osu_user_pool_trainer import (
    POOL_DIR,
    build_osu_frame_schedule,
    render_osu_4k_movie,
    render_osu_frame_batch,
    synthesize_chart_audio_1ms,
)

PURE_BIO_L5_DIR = Path("results/pure-bio-level5-001")
PURE_BIO_L5_WEIGHTS_NPZ = PURE_BIO_L5_DIR / "pure_bio_l5_weights.npz"


def test_coba_v2_cell_accounting_and_drop_in_api_telemetry():
    """Verify exact 281 core cells / 285 compartments and all required drop-in API keys."""
    assert N_COBA_OPTIC_V2_CELLS == 281
    assert N_COBA_OFF_SNAP_CELLS == 4
    assert N_COBA_OPTIC_V2_TOTAL_COMPARTMENTS == 285
    assert C_M_VS_PF == 20.0
    assert G_L_VS_NS == 1.0
    assert TAU_VS_PASSIVE_MS == 20.0
    assert TAU_SPEED_ADAPT_MS == 7500.0

    z4 = np.zeros((30, 4), dtype=np.float32)
    res = compute_coba_optic_v2_streams(z4, z4, z4, z4, z4)

    # All v1 / level5_pure_bio_v2 / pure_bio_complete_fly keys present
    for key in ("dn4_eff", "tonic4_signed", "v_vs", "v_vs_trace", "v_speed_env_trace", "stats"):
        assert key in res

    # All Stage 2 biophysical telemetry keys present both top-level and in stats
    v2_keys = (
        "n_coba_cells",
        "n_coba_total_compartments",
        "r_hist_dark",
        "g_glucl_dark_ns",
        "g_glucl_light_ns",
        "mi9_v_range",
        "t4_pref_null_ratio",
        "t5_pref_null_ratio",
        "microsaccade_peak_um",
        "coba_blank_exact_zero",
    )
    st = res["stats"]
    for key in v2_keys:
        assert key in res
        assert key in st

    assert res["n_coba_cells"] == 281
    assert res["n_coba_total_compartments"] == 285
    assert res["r_hist_dark"] > 0.0
    assert res["g_glucl_dark_ns"] > 5.0
    assert res["g_glucl_light_ns"] == pytest.approx(res["g_glucl_dark_ns"], abs=1e-9)
    assert res["mi9_v_range"] == (pytest.approx(E_REST_MI9_MV, abs=1e-6), pytest.approx(E_REST_MI9_MV, abs=1e-6))
    assert res["t4_pref_null_ratio"] > 100.0
    assert res["t5_pref_null_ratio"] > 100.0
    assert res["microsaccade_peak_um"] == 0.0
    assert res["coba_blank_exact_zero"] is True
    assert np.array_equal(res["v_vs"], res["v_speed_env_trace"])
    assert V_MIN_PHYS_MV <= st["v_min_mv"] <= st["v_max_mv"] <= V_MAX_PHYS_MV


def test_coba_v2_strict_tp1_causality_invariance():
    """Verify perturbing frame t+1 produces bit-identical outputs at all frames <= t."""
    rng = np.random.default_rng(202604)
    n_f = 80
    d_r = rng.standard_normal((n_f, 4)).astype(np.float32)
    sh_r = rng.random((n_f, 4)).astype(np.float32) * 0.65
    sp_r = rng.random((n_f, 4)).astype(np.float32) * 0.65
    sm_r = rng.random((n_f, 4)).astype(np.float32) * 0.65
    shi_r = rng.random((n_f, 4)).astype(np.float32) * 0.65

    base = compute_coba_optic_v2_streams(d_r, sh_r, sp_r, sm_r, shi_r, include_cfg_probes=False)

    # 1. Exact perturbation at t+1 (frame 40) must NOT alter any output at frames 0..39
    t_cut = 40
    d_p = d_r.copy()
    sh_p = sh_r.copy()
    sp_p = sp_r.copy()
    sm_p = sm_r.copy()
    shi_p = shi_r.copy()
    d_p[t_cut:] = 2.5
    sh_p[t_cut:] = 0.95
    sp_p[t_cut:] = 0.95
    sm_p[t_cut:] = 0.95
    shi_p[t_cut:] = 0.95
    pert = compute_coba_optic_v2_streams(d_p, sh_p, sp_p, sm_p, shi_p, include_cfg_probes=False)

    assert np.array_equal(base["dn4_eff"][:t_cut], pert["dn4_eff"][:t_cut])
    assert np.array_equal(base["tonic4_signed"][:t_cut], pert["tonic4_signed"][:t_cut])
    assert np.array_equal(base["v_vs_trace"][:t_cut], pert["v_vs_trace"][:t_cut])
    assert np.array_equal(base["v_speed_env_trace"][:t_cut], pert["v_speed_env_trace"][:t_cut])
    assert np.array_equal(base["stats"]["diag_peaks"][:t_cut], pert["stats"]["diag_peaks"][:t_cut])
    # Sanity: perturbation DID change future frames >= t_cut
    assert not np.array_equal(base["dn4_eff"][t_cut:], pert["dn4_eff"][t_cut:])

    # 2. Prefix truncation at t_cut matches identically
    trunc = compute_coba_optic_v2_streams(
        d_r[:t_cut], sh_r[:t_cut], sp_r[:t_cut], sm_r[:t_cut], shi_r[:t_cut],
        include_cfg_probes=False,
    )
    assert np.array_equal(base["dn4_eff"][:t_cut], trunc["dn4_eff"])
    assert np.array_equal(base["tonic4_signed"][:t_cut], trunc["tonic4_signed"])
    assert np.array_equal(base["v_vs_trace"][:t_cut], trunc["v_vs_trace"])
    assert np.array_equal(base["v_speed_env_trace"][:t_cut], trunc["v_speed_env_trace"])


def test_coba_v2_dark_histamine_and_true_glucl_disinhibition():
    """Verify nonzero dark histamine (r_hist_dark > 0) and true L1 -> Mi1/Mi4 GluCl-alpha disinhibition."""
    eq = compute_dark_equilibria()
    assert eq["r_hist_dark"] > 0.02
    assert eq["g_his_dark_ns"] > 0.1
    assert eq["v_l_dark_mv"] < E_L_LAMINA_MV - 3.0  # actively hyperpolarized by tonic Ort Cl-
    assert eq["v_l3_dark_mv"] < E_L_LAMINA_MV - 3.0
    assert eq["g_glucl_mi1_dark_ns"] > 5.0
    assert eq["g_glucl_mi4_dark_ns"] > 5.0

    # Present a bright step flash (t = 50..200 ms) then dark OFF (t = 200..400 ms)
    n_f = 80
    z4 = np.zeros((n_f, 4), dtype=np.float32)
    s_fl = np.zeros((n_f, 4), dtype=np.float32)
    s_fl[10:40, :] = 0.60
    res = compute_coba_optic_v2_streams(z4, s_fl, s_fl, s_fl, s_fl, include_cfg_probes=False)
    st = res["stats"]
    dp = st["diag_peaks"]  # [0:r_max, 1:l1_min, 2:mi1_max, ..., 5:mi4_max, ..., 10:g_glucl_mi1_min]

    # Dark pre-flash: R1-R6 at -60 mV, L1 at hyperpolarized v_l_dark, Mi1 at -60 mV under high g_glucl
    assert np.allclose(dp[:10, 0], E_L_PHOTORECEPTOR_MV, atol=1e-5)
    assert np.allclose(dp[:10, 1], eq["v_l_dark_mv"], atol=1e-4)
    assert np.allclose(dp[:10, 2], E_L_MEDULLA_MV, atol=1e-5)
    assert np.allclose(dp[:10, 10], eq["g_glucl_mi1_dark_ns"], atol=1e-4)

    # Light ON: R1-R6 depolarizes -> r_hist rises -> L1 hyperpolarizes further ->
    # g_glucl STRICTLY DECREASES while V_Mi1 and V_Mi4 STRICTLY DEPOLARIZE!
    assert st["r_max_mv"] > -35.0
    assert st["r_hist_peak"] > st["r_hist_dark"] + 0.50
    assert st["l1_min_mv"] < eq["v_l_dark_mv"] - 8.0
    assert st["g_glucl_light_ns"] < 0.25 * st["g_glucl_dark_ns"]
    assert float(np.min(dp[10:20, 10])) < 0.25 * eq["g_glucl_mi1_dark_ns"]
    assert float(np.max(dp[10:20, 2])) > -30.0  # strong disinhibitory Mi1 ON depolarization
    assert st["g_glucl_mi4_light_ns"] < 0.35 * st["g_glucl_mi4_dark_ns"]
    assert st["mi4_max_mv"] > -35.0

    # Light OFF: L2/Tm1 rebound depolarization occurs cleanly
    assert st["tm1_max_mv"] > -40.0
    assert V_MIN_PHYS_MV <= st["v_min_mv"] <= st["v_max_mv"] <= V_MAX_PHYS_MV


def test_coba_v2_true_off_mi9_and_tm9_polarity():
    """Verify both Mi9 and Tm9 are genuine sustained OFF neurons (tonic dark -50 mV, hyperpolarize on light)."""
    n_f = 80
    z4 = np.zeros((n_f, 4), dtype=np.float32)
    s_step = np.zeros((n_f, 4), dtype=np.float32)
    s_step[10:40, :] = 0.60  # bright step t = 50..200 ms, dark OFF t = 200..400 ms

    res = compute_coba_optic_v2_streams(z4, s_step, s_step, s_step, s_step, include_cfg_probes=False)
    st = res["stats"]
    dp = st["diag_peaks"]  # 6:tm9_min, 7:tm9_max, 8:mi9_min, 9:mi9_max

    # Dark pre-step: both Mi9 and Tm9 sit at tonic dark -50.0 mV
    assert np.allclose(dp[:10, 6], E_REST_TM9_MV, atol=1e-5)
    assert np.allclose(dp[:10, 7], E_REST_TM9_MV, atol=1e-5)
    assert np.allclose(dp[:10, 8], E_REST_MI9_MV, atol=1e-5)
    assert np.allclose(dp[:10, 9], E_REST_MI9_MV, atol=1e-5)

    # Bright light: BOTH Mi9 and Tm9 hyperpolarize strictly below -50 mV
    assert float(np.min(dp[12:40, 8])) < E_REST_MI9_MV - 8.0
    assert float(np.max(dp[12:40, 9])) < E_REST_MI9_MV - 8.0
    assert float(np.min(dp[12:40, 6])) < E_REST_TM9_MV - 8.0
    assert float(np.max(dp[12:40, 7])) < E_REST_TM9_MV - 8.0

    # Dark OFF: Mi9 returns cleanly to tonic dark -50 mV; Tm9 rebounds strictly above -50 mV
    assert abs(float(dp[-1, 9]) - E_REST_MI9_MV) < 1e-3
    assert float(np.max(dp[40:55, 7])) > E_REST_TM9_MV + 5.0
    mi9_lo, mi9_hi = st["mi9_v_range"]
    assert mi9_lo < E_REST_MI9_MV - 8.0
    assert abs(mi9_hi - E_REST_MI9_MV) < 1e-4


def test_coba_v2_three_arm_t4_on_with_mi9_ablation_and_t5_off_direction_selectivity():
    """Verify 3-arm T4 ON DS (pref >> null & Mi9 ablation drops PD) and T5 OFF DS (pref >> null)."""
    ds = measure_t4_t5_direction_selectivity()

    # 3-arm hybrid T4 ON motion detector
    assert ds["t4_pref_out"] > 1.0
    assert ds["t4_null_out"] == 0.0
    assert ds["t4_pref_null_ratio"] > 1000.0
    assert ds["t4_pref_v_mv"] > -20.0
    assert ds["t4_null_v_mv"] < -45.0

    # Mi9 ablation MUST substantially reduce T4 preferred-direction response!
    assert ds["t4_mi9_ablated_out"] < 0.55 * ds["t4_pref_out"]
    assert ds["t4_mi9_ablated_v_mv"] < ds["t4_pref_v_mv"] - 8.0
    assert ds["t4_mi9_ablation_drop_frac"] > 0.45

    # True T5 OFF motion detector
    assert ds["t5_pref_out"] > 1.0
    assert ds["t5_null_out"] == 0.0
    assert ds["t5_pref_null_ratio"] > 1000.0
    assert ds["t5_pref_v_mv"] > -20.0
    assert ds["t5_null_v_mv"] <= -55.0

    # Polarity separation: pure ON moving step activates T4 strongly with ZERO T5 crosstalk
    n_f = 50
    z4 = np.zeros((n_f, 4), dtype=np.float32)
    s_hi_on = np.zeros((n_f, 4), dtype=np.float32)
    s_mid_on = np.zeros((n_f, 4), dtype=np.float32)
    s_hi_on[4:, :] = 0.65
    s_mid_on[14:, :] = 0.65
    r_on = compute_coba_optic_v2_streams(z4, z4, z4, s_mid_on, s_hi_on, include_cfg_probes=False)
    assert r_on["stats"]["t4_out_peak"] > 1.0
    assert r_on["stats"]["t5_out_peak"] == 0.0


def test_coba_v2_physiological_vs_20ms_tau_and_speed_ordering():
    """Verify exact VS tau_m = 20.0 ms passive decay + slow 7.5 s speed-adaptation + S=20<28<30 ordering."""
    assert C_M_VS_PF / G_L_VS_NS == pytest.approx(20.0, abs=1e-12)

    n_vs = 100
    z4 = np.zeros((n_vs, 4), dtype=np.float32)
    s_hi = np.zeros((n_vs, 4), dtype=np.float32)
    s_mid = np.zeros((n_vs, 4), dtype=np.float32)
    s_hi[4:, :] = 0.65    # t = 20 ms
    s_mid[17:, :] = 0.65  # t = 85 ms (65 ms lag -> 0.40 px/ms)

    res = compute_coba_optic_v2_streams(z4, z4, z4, s_mid, s_hi, include_cfg_probes=False)
    v_vs = res["v_vs_trace"]
    v_env = res["v_speed_env_trace"]

    peak_dev = float(np.max(np.abs(v_vs[:35] - E_L_VS_MV)))
    assert peak_dev > 4.0
    dev0 = float(abs(v_vs[24] - E_L_VS_MV))
    dev20 = float(abs(v_vs[28] - E_L_VS_MV))  # +20 ms
    dev100 = float(abs(v_vs[44] - E_L_VS_MV))  # +100 ms
    emp_tau = -20.0 / math.log(dev20 / dev0)
    assert 19.0 <= emp_tau <= 21.0
    assert dev100 < 0.02 * peak_dev

    # Slow central speed-adaptation envelope retains >95% of speed shift over 100 ms
    env_0 = float(abs(v_env[24] - COBA_OPTIC_V2_DEFAULT_CFG["vs_v_init_px_ms"]))
    env_100 = float(abs(v_env[44] - COBA_OPTIC_V2_DEFAULT_CFG["vs_v_init_px_ms"]))
    assert env_0 > 0.05 and env_100 > 0.95 * env_0

    # Verify strict velocity ordering on 04_cc_omega (TRAIN_SLUG) across S = 20, 28, 30
    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    vs_meds: dict[float, float] = {}
    for spd in (20.0, 28.0, 30.0):
        enc = load_cached_speed_stream(ch, "04_cc_omega", spd, verify_sha=False)
        v7 = load_cached_optic_v7_stream(ch, "04_cc_omega", spd, verify_sha=False)
        r = compute_coba_optic_v2_streams(
            enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"],
            include_cfg_probes=False,
        )
        vs_meds[spd] = float(np.median(r["v_vs"][300:]))
        assert V_MIN_PHYS_MV <= r["stats"]["v_min_mv"] <= r["stats"]["v_max_mv"] <= V_MAX_PHYS_MV
    assert vs_meds[20.0] < vs_meds[28.0] < vs_meds[30.0]


def test_coba_v2_exact_zero_blank_steady_slow_ramp_and_boxeye_screens():
    """Verify exact 0.0 blank, steady, slow-ramp, BoxEye zero screens, zero-lead-in invariance, and NaN gate."""
    # 1. Direct blank, steady, and 5 s slow-ramp zero outputs
    n_g = 200
    z4 = np.zeros((n_g, 4), dtype=np.float32)
    r_bl = compute_coba_optic_v2_streams(z4, z4, z4, z4, z4)
    assert float(np.max(np.abs(r_bl["dn4_eff"]))) == 0.0
    assert float(np.max(np.abs(r_bl["tonic4_signed"]))) == 0.0
    assert r_bl["coba_blank_exact_zero"] is True

    s_st = np.full((n_g, 4), 0.50, dtype=np.float32)
    r_st = compute_coba_optic_v2_streams(z4, s_st, s_st, s_st, s_st, include_cfg_probes=False)
    assert float(np.max(np.abs(r_st["dn4_eff"][100:]))) == 0.0  # t >= 500 ms exact zero

    n_rmp = 1000  # 5.0 s slow ramp 0.0 -> 0.50
    z_rmp = np.zeros((n_rmp, 4), dtype=np.float32)
    s_rmp = np.repeat(np.linspace(0.0, 0.50, n_rmp, dtype=np.float32)[:, None], 4, axis=1)
    r_rmp = compute_coba_optic_v2_streams(z_rmp, s_rmp, s_rmp, s_rmp, s_rmp, include_cfg_probes=False)
    assert float(np.max(np.abs(r_rmp["dn4_eff"]))) == 0.0

    # 2. CPU BoxEye blank hitline, uniform (0.0, 0.5, 1.0), and ramp-steady screens -> exact 0.0
    eye, yx, dev = get_boxeye(device="cpu")
    projs = build_multistrip_boxeye_projections(yx)
    p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)

    n_scr = 60
    blank_arr = np.full((n_scr, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    blank_arr[:, 270:274, :] = 0.15
    ramp_arr = np.empty((n_scr, FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    rv = np.linspace(0.2, 0.9, 30, dtype=np.float32)
    for t in range(n_scr):
        ramp_arr[t].fill(float(rv[t]) if t < 30 else 0.9)

    z_scr = np.zeros((n_scr, 4), dtype=np.float32)
    for arr in (
        blank_arr,
        np.zeros((n_scr, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        np.full((n_scr, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32),
        np.ones((n_scr, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        ramp_arr,
    ):
        with torch.no_grad(), torch.device(dev):
            e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, :, 0]
            strips = torch.einsum("tr,rsk->tsk", e, p_stack).clamp(min=0.0).cpu().numpy()
        d_s, t_s, st_s = run_coba_optic_v2_5ms(
            z_scr, strips[:, 0, :], strips[:, 1, :], strips[:, 2, :], strips[:, 3, :],
            include_cfg_probes=False,
        )
        assert float(np.max(np.abs(d_s))) == 0.0
        assert float(np.max(np.abs(t_s))) == 0.0
        assert st_s["coba_blank_exact_zero"] is True
        assert st_s["microsaccade_peak_um"] == 0.0

    # 3. Zero-lead-in ring buffer invariance & NaN propagation check
    cfg_slow = build_coba_optic_v2_cfg(vs_v_init_px_ms=0.35)
    t_act, lead_pad = 30, 40
    z_act = np.zeros((t_act, 4), dtype=np.float32)
    s_bar = np.zeros((t_act, 4), dtype=np.float32)
    s_bar[:15, 0] = 0.50
    d_0, t_0, _ = run_coba_optic_v2_5ms(z_act, s_bar, s_bar, s_bar, z_act, cfg_slow, include_cfg_probes=False)
    z_pad = np.zeros((lead_pad + t_act, 4), dtype=np.float32)
    s_pad = np.zeros((lead_pad + t_act, 4), dtype=np.float32)
    s_pad[lead_pad : lead_pad + 15, 0] = 0.50
    d_p, t_p, _ = run_coba_optic_v2_5ms(z_pad, s_pad, s_pad, s_pad, z_pad, cfg_slow, include_cfg_probes=False)
    assert np.allclose(d_0, d_p[lead_pad:], atol=1e-6)
    assert np.allclose(t_0, t_p[lead_pad:], atol=1e-6)

    z_10 = np.zeros((10, 4), dtype=np.float32)
    s_nan = np.zeros((10, 4), dtype=np.float32)
    s_nan[2, 1] = np.nan
    _, _, st_nan = run_coba_optic_v2_5ms(z_10, s_nan, z_10, z_10, z_10, include_cfg_probes=False)
    assert not np.isfinite(st_nan["v_min_mv"])
    assert not np.isfinite(st_nan["v_max_mv"])


def test_coba_v2_active_microsaccades_kinetics_and_contrast_boost():
    """Verify PIP2 microsaccade fast rise (~6 ms), slower elastic relaxation (~25 ms), and contrast boost."""
    n_f = 50  # 250 ms
    z4 = np.zeros((n_f, 4), dtype=np.float32)
    s_edge = np.zeros((n_f, 4), dtype=np.float32)
    s_edge[6:12, 0] = 0.25  # brief 30 ms bar crossing s_hit while s_pre is dark

    r_on = compute_coba_optic_v2_streams(
        z4, s_edge, z4, z4, z4, enable_microsaccades=True, include_cfg_probes=False
    )
    r_off = compute_coba_optic_v2_streams(
        z4, s_edge, z4, z4, z4, enable_microsaccades=False, include_cfg_probes=False
    )

    tr_on = r_on["stats"]["diag_peaks"][:, 13]   # micro_max_um per 5 ms frame
    tr_off = r_off["stats"]["diag_peaks"][:, 13]

    # Exact zero before stimulus and when disabled
    assert np.all(tr_on[:6] == 0.0)
    assert np.all(tr_off == 0.0)
    assert r_off["microsaccade_peak_um"] == 0.0

    # Bounded physiological peak in (0, 1.8] um
    pk = float(r_on["microsaccade_peak_um"])
    assert 0.35 <= pk <= 1.80
    # Fast onset (~6 ms): reaches >50% of peak within first 2 frames (<=10 ms) after onset at f=6
    assert float(tr_on[7]) > 0.50 * pk
    # Elastic relaxation (~25 ms): still nonzero 25 ms after bar leaves (f=12 -> f=17), decays <5% by end
    assert float(tr_on[17]) > 0.10 * pk
    assert float(tr_on[-1]) < 0.02 * pk

    # Transient edge-contrast sharpening boost: True > False on R1-R6, Mi1, and dn4_eff
    assert r_on["stats"]["r_max_mv"] > r_off["stats"]["r_max_mv"] + 1.0
    assert r_on["stats"]["mi1_max_mv"] > r_off["stats"]["mi1_max_mv"] + 1.0
    assert float(np.max(np.abs(r_on["dn4_eff"]))) > float(np.max(np.abs(r_off["dn4_eff"])))


def test_coba_v2_full_gates_and_04_cc_omega_cpu_drop_in_parity():
    """Verify full Stage 2 gate suite AND CPU drop-in parity on `04_cc_omega` (TRAIN_SLUG only!)."""
    rep = verify_coba_optic_v2_gates()
    assert rep["passed"] is True
    assert rep["n_coba_cells"] == 281
    assert rep["n_coba_total_compartments"] == 285
    assert rep["coba_blank_exact_zero"] is True
    assert rep["dark_histamine_passed"] is True
    assert rep["glucl_disinhibition_passed"] is True
    assert rep["mi9_tm9_polarity_passed"] is True
    assert rep["t4_t5_direction_selectivity_passed"] is True
    assert rep["vs_fast_tau_passed"] is True
    assert rep["microsaccades_passed"] is True
    assert rep["causality_passed"] is True
    assert rep["voltage_bounds_passed"] is True

    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    enc = load_cached_speed_stream(ch, "04_cc_omega", 28.0, verify_sha=False)
    v7 = load_cached_optic_v7_stream(ch, "04_cc_omega", 28.0, verify_sha=False)
    lead = int(enc["lead_in_ms"])
    aud = synthesize_chart_audio_1ms(ch, int(enc["frames"]) * 5, lead_in_ms=lead, seed=8203).astype(np.float32)

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    # 1. Drop-in CPU parity with locked Phase 8 Pinnacle weights (ZERO retraining)
    pinn_sum = json.loads((PINNACLE_OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(pinn_sum["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    r2 = compute_coba_optic_v2_streams(
        enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"], win_cfg
    )
    assert V_MIN_PHYS_MV <= r2["stats"]["v_min_mv"] <= r2["stats"]["v_max_mv"] <= V_MAX_PHYS_MV
    res_pinn = run_v2_fast_cpu(
        enc["kc_l"], enc["kc_r"], r2["dn4_eff"], enc["targets_per_key"],
        seed=8203, rng_seed=8203, training=False, init_state=win_state, cfg=win_cfg,
        connectomes=conns, fast_conn=fconn, aud_band=aud, tonic4=r2["tonic4_signed"],
        ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
    )
    ev_pinn = _score_episode_challenger(ch, res_pinn, lead, 28.0, include_rotated=False)["trained"]
    assert ev_pinn["combined_lazer_acc"] >= 0.995
    assert ev_pinn["max_combo"] == 1145
    assert ev_pinn["misses"] == 0
    assert ev_pinn["concurrent_ln_retention"] >= 0.99

    # 2. Drop-in CPU parity check with results/pure-bio-level5-001/pure_bio_l5_weights.npz (v2 vs v1)
    if PURE_BIO_L5_WEIGHTS_NPZ.exists():
        pb_w, _pb_meta = load_pure_bio_weights_npz(PURE_BIO_L5_WEIGHTS_NPZ)
        pb_sum = json.loads((PURE_BIO_L5_DIR / "summary.json").read_text(encoding="utf8"))
        pb_cfg = dict(pb_sum["winning_cfg"])
        pb_tuple = (
            pb_w["wf_l"], pb_w["ws_l"], np.zeros_like(pb_w["wf_l"]), np.zeros_like(pb_w["ws_l"]),
            pb_w["wf_r"], pb_w["ws_r"], np.zeros_like(pb_w["wf_r"]), np.zeros_like(pb_w["ws_r"]),
            pb_w["wf_a"], pb_w["ws_a"], np.zeros_like(pb_w["wf_a"]), np.zeros_like(pb_w["ws_a"]),
            pb_w["awf_l"], pb_w["aws_l"], np.zeros_like(pb_w["awf_l"]), np.zeros_like(pb_w["aws_l"]),
            pb_w["awf_r"], pb_w["aws_r"], np.zeros_like(pb_w["awf_r"]), np.zeros_like(pb_w["aws_r"]),
            pb_w["awf_a"], pb_w["aws_a"], np.zeros_like(pb_w["awf_a"]), np.zeros_like(pb_w["aws_a"]),
            np.zeros(7), np.zeros(4), np.zeros(6),
        )
        r1_pb = compute_coba_optic_streams(
            enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"], pb_cfg
        )
        r2_pb = compute_coba_optic_v2_streams(
            enc["dn4"], v7["s_hit"], v7["s_pre"], v7["s_mid"], v7["s_hi"], pb_cfg
        )
        res_pb1 = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], r1_pb["dn4_eff"], enc["targets_per_key"],
            seed=8203, rng_seed=8203, training=False, init_state=pb_tuple, cfg=pb_cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud, tonic4=r1_pb["tonic4_signed"],
            ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        res_pb2 = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], r2_pb["dn4_eff"], enc["targets_per_key"],
            seed=8203, rng_seed=8203, training=False, init_state=pb_tuple, cfg=pb_cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud, tonic4=r2_pb["tonic4_signed"],
            ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        ev_pb1 = _score_episode_challenger(ch, res_pb1, lead, 28.0, include_rotated=False)["trained"]
        ev_pb2 = _score_episode_challenger(ch, res_pb2, lead, 28.0, include_rotated=False)["trained"]
        assert ev_pb2["combined_lazer_acc"] >= 0.97
        assert abs(ev_pb2["combined_lazer_acc"] - ev_pb1["combined_lazer_acc"]) <= 0.02
        assert (ev_pb2["concurrent_ln_retention"] or 0.0) >= 0.96
        assert abs(
            (ev_pb2["concurrent_ln_retention"] or 0.0) - (ev_pb1["concurrent_ln_retention"] or 0.0)
        ) <= 0.03
        assert abs(
            (ev_pb2["ln_hold_coverage"] or 0.0) - (ev_pb1["ln_hold_coverage"] or 0.0)
        ) <= 0.015


def _render_synthetic_strips_cpu(
    notes: list[OsuNote],
    duration_ms: int,
    scroll_speed: float,
    *,
    timing_points: tuple[TimingPoint, ...] = (TimingPoint(0.0, 500.0, 4, True),),
    render_sv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Render synthetic notes through CPU BoxEye 4-strip projection for optic tests."""
    ch = OsuChart(
        title="synth",
        artist="synth",
        creator="test",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=timing_points,
        notes=tuple(notes),
        duration_ms=duration_ms,
    )
    pf, _, _, lead, n_frames = build_osu_frame_schedule(
        ch, scroll_speed=scroll_speed, render_sv=render_sv
    )
    eye, yx, dev = get_boxeye(device="cpu")
    p_stack = torch.as_tensor(
        np.stack(build_multistrip_boxeye_projections(yx), axis=1),
        dtype=torch.float32,
        device=dev,
    )
    chunks = []
    with torch.no_grad(), torch.device(dev):
        for s0 in range(0, n_frames, 128):
            s1 = min(n_frames, s0 + 128)
            arr = render_osu_frame_batch(pf, s0, s1)
            e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, :, 0]
            chunks.append(torch.einsum("tr,rsk->tsk", e, p_stack).clamp(min=0.0).cpu().numpy())
    st = np.concatenate(chunks, axis=0)
    k = int(np.argmax(np.max(st[:, 0, :], axis=0))) if notes else 0
    return st[:, 0, :], st[:, 1, :], st[:, 2, :], st[:, 3, :], lead, k


def test_coba_v2_c5_speed_accuracy_lc4_stability_and_low_contrast_t4():
    """Verify <=6% speed error & <=6 ms LC4 drift across S=15..35 plus low-contrast amp=0.10 T4."""
    lc4_dts: list[float] = []
    for spd in (15.0, 20.0, 25.0, 28.0, 30.0, 35.0):
        _, v_true = scroll_speed_geometry(spd)
        notes = [
            OsuNote(lane=0, key=1, start_ms=1200.0 + i * 500.0, end_ms=1200.0 + i * 500.0, is_ln=False)
            for i in range(8)
        ]
        sh, sp, sm, shi, lead, k = _render_synthetic_strips_cpu(notes, 6000, spd)
        res = compute_coba_optic_v2_streams(
            np.zeros_like(sh), sh, sp, sm, shi, include_cfg_probes=False
        )
        v_est = float(res["v_speed_env_trace"][-1])
        rel_err = abs(v_est - v_true) / v_true
        assert rel_err <= 0.06, f"S={spd}: v_est={v_est:.4f} vs v_true={v_true:.4f} ({rel_err:.2%})"
        if spd == 28.0:
            assert rel_err <= 0.04

        t_last = 1200.0 + lead + 7 * 500.0
        f_last = int(round(t_last / DT_MS))
        win = -res["dn4_eff"][f_last - 20 : f_last + 20, k]
        assert float(np.max(win)) > 0.015
        dt_pk = (f_last - 20 + int(np.argmax(win))) * float(DT_MS) - t_last
        lc4_dts.append(dt_pk)

    assert max(lc4_dts) - min(lc4_dts) <= 6.0

    # Verify T4 does not drop out at S=15 or low-contrast amp=0.10
    for spd in (15.0, 20.0, 28.0):
        notes_amp = [OsuNote(lane=0, key=1, start_ms=1200.0, end_ms=1200.0, is_ln=False)]
        sh, sp, sm, shi, _, _ = _render_synthetic_strips_cpu(notes_amp, 3000, spd)
        scale = 0.10 / max(1e-6, float(np.max(sh)))
        r_amp = compute_coba_optic_v2_streams(
            np.zeros_like(sh), sh * scale, sp * scale, sm * scale, shi * scale, include_cfg_probes=False
        )
        assert r_amp["stats"]["t4_out_peak"] > 0.01


def test_coba_v2_c5_sv_step_settling_and_dark_pause_hold():
    """Verify fast (<1.0 s) SV-step tracking AND zero-leak speed hold over a 10 s dark pause."""
    # 1. Synthetic 2.0x up / 0.5x down SV-step fixture via opt-in render_sv=True (S=25: 0.65x <-> 1.30x)
    tps = (
        TimingPoint(0.0, 500.0, 4, True),
        TimingPoint(1000.0, -153.84615, 4, False),  # 0.65x (0.3221 px/ms)
        TimingPoint(4000.0, -76.92308, 4, False),   # 1.30x (0.6443 px/ms, 2x step)
        TimingPoint(7000.0, -153.84615, 4, False),  # 0.65x (0.3221 px/ms, 0.5x step)
    )
    notes_sv = (
        [OsuNote(lane=0, key=1, start_ms=1300.0 + i * 250.0, end_ms=1300.0 + i * 250.0, is_ln=False) for i in range(11)]
        + [OsuNote(lane=0, key=1, start_ms=4200.0 + i * 200.0, end_ms=4200.0 + i * 200.0, is_ln=False) for i in range(14)]
        + [OsuNote(lane=0, key=1, start_ms=7300.0 + i * 250.0, end_ms=7300.0 + i * 250.0, is_ln=False) for i in range(11)]
    )
    sh, sp, sm, shi, lead, _ = _render_synthetic_strips_cpu(
        notes_sv, 10500, 25.0, timing_points=tps, render_sv=True
    )
    r_sv = compute_coba_optic_v2_streams(
        np.zeros_like(sh), sh, sp, sm, shi, include_cfg_probes=False
    )
    ve = r_sv["v_speed_env_trace"]
    _, v25 = scroll_speed_geometry(25.0)
    v_lo, v_hi = 0.65 * v25, 1.30 * v25
    v_p1 = float(ve[int((3900 + lead) / DT_MS)])
    v_up_1s = float(ve[int((5000 + lead) / DT_MS)])
    v_p2 = float(ve[int((6900 + lead) / DT_MS)])
    v_dn_1s = float(ve[int((8000 + lead) / DT_MS)])
    v_p3 = float(ve[int((9900 + lead) / DT_MS)])
    assert abs(v_p1 - v_lo) / v_lo <= 0.05
    assert abs(v_up_1s - v_hi) / v_hi <= 0.05
    assert abs(v_p2 - v_hi) / v_hi <= 0.05
    assert abs(v_dn_1s - v_lo) / v_lo <= 0.06
    assert abs(v_p3 - v_lo) / v_lo <= 0.05

    # 2. 10 s dark pause after S=20 must hold v_speed_env within <2% (no leak back to 0.58)
    notes_p = [
        OsuNote(lane=0, key=1, start_ms=1200.0 + i * 350.0, end_ms=1200.0 + i * 350.0, is_ln=False)
        for i in range(6)
    ]
    sh_p, sp_p, sm_p, shi_p, lead_p, _ = _render_synthetic_strips_cpu(notes_p, 14000, 20.0)
    r_p = compute_coba_optic_v2_streams(
        np.zeros_like(sh_p), sh_p, sp_p, sm_p, shi_p, include_cfg_probes=False
    )
    v_before = float(r_p["v_speed_env_trace"][int((1200 + lead_p + 5 * 350 + 200) / DT_MS)])
    v_after_10s = float(r_p["v_speed_env_trace"][-1])
    assert abs(v_after_10s - v_before) / v_before <= 0.02


def test_coba_v2_c5_post_ln_short_gap_lc4_recovery_and_lc10_release():
    """Verify post-LN 55-80 ms gaps recover LC4 ON detection cleanly without LC10 hold hangover."""
    iso_sh, iso_sp, iso_sm, iso_shi, _, k_iso = _render_synthetic_strips_cpu(
        [OsuNote(lane=0, key=1, start_ms=1200.0, end_ms=1200.0, is_ln=False)], 3000, 28.0
    )
    r_iso = compute_coba_optic_v2_streams(
        np.zeros_like(iso_sh), iso_sh, iso_sp, iso_sm, iso_shi, include_cfg_probes=False
    )
    iso_lc4 = float(np.max(-r_iso["dn4_eff"][:, k_iso]))
    assert iso_lc4 > 0.015

    for gap_ms, min_ratio in ((55.0, 0.20), (60.0, 0.55), (80.0, 0.85)):
        notes = [
            OsuNote(lane=0, key=1, start_ms=1200.0, end_ms=1500.0, is_ln=True),
            OsuNote(lane=0, key=1, start_ms=1500.0 + gap_ms, end_ms=1500.0 + gap_ms, is_ln=False),
        ]
        sh, sp, sm, shi, lead, k = _render_synthetic_strips_cpu(notes, 3500, 28.0)
        r = compute_coba_optic_v2_streams(
            np.zeros_like(sh), sh, sp, sm, shi, include_cfg_probes=False
        )
        f_tap = int(round((1500.0 + gap_ms + lead) / DT_MS))
        pk_next = float(np.max(-r["dn4_eff"][f_tap - 10 : f_tap + 10, k]))
        assert pk_next >= min_ratio * iso_lc4
        # Subsequent tap is NOT held as a fake LN after tap settles
        assert float(np.max(r["tonic4_signed"][f_tap + 8 :, k])) <= 0.05


def test_coba_v2_c5_rapid_taps_zero_false_lc10_and_genuine_lns_hold():
    """Verify 0 false LC10 holds on rapid 50/100 ms taps while genuine LNs hold cleanly."""
    for spd, isi in ((28.0, 50.0), (20.0, 50.0), (15.0, 100.0)):
        for n_taps in (2, 6):
            notes = [
                OsuNote(lane=0, key=1, start_ms=1200.0 + i * isi, end_ms=1200.0 + i * isi, is_ln=False)
                for i in range(n_taps)
            ]
            sh, sp, sm, shi, _, k = _render_synthetic_strips_cpu(notes, 3500, spd)
            r = compute_coba_optic_v2_streams(
                np.zeros_like(sh), sh, sp, sm, shi, include_cfg_probes=False
            )
            assert int(np.sum(r["tonic4_signed"][:, k] > 0.2)) == 0

    for spd in (15.0, 20.0, 28.0):
        for dur in (100.0, 200.0, 300.0):
            notes = [OsuNote(lane=0, key=1, start_ms=1200.0, end_ms=1200.0 + dur, is_ln=True)]
            sh, sp, sm, shi, lead, k = _render_synthetic_strips_cpu(notes, 3000, spd)
            r = compute_coba_optic_v2_streams(
                np.zeros_like(sh), sh, sp, sm, shi, include_cfg_probes=False
            )
            f0 = int(round((1200.0 + lead) / DT_MS))
            f1 = int(round((1200.0 + dur + lead) / DT_MS))
            pos_mask = r["tonic4_signed"][f0:f1, k] > 0.2
            assert bool(pos_mask[0])  # latches promptly at LN hit (0 ms delay)
            assert float(np.mean(pos_mask)) >= 0.70


def test_coba_v2_m3_opt_in_render_sv_and_microsaccadic_boxeye_2d():
    """Verify opt-in render_sv SV integration, render_sv=False parity, and 2D microsaccade shift."""
    ch_sv = OsuChart(
        title="sv_fixture",
        artist="test",
        creator="test",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(
            TimingPoint(0.0, 500.0, 4, True),
            TimingPoint(1000.0, -200.0, 4, False),  # 0.5x SV
            TimingPoint(3000.0, -50.0, 4, False),   # 2.0x SV
        ),
        notes=(
            OsuNote(lane=0, key=1, start_ms=1500.0, end_ms=1500.0, is_ln=False),
            OsuNote(lane=0, key=1, start_ms=3400.0, end_ms=3400.0, is_ln=False),
        ),
        duration_ms=5000,
    )

    # 1. render_sv=False (default) is bit-exact with osu_mania_fly_arena.render_osu_4k_movie
    bank_arena, ids_arena, *_ = arena_render_osu_4k_movie(ch_sv, scroll_speed=22.0)
    bank_def, ids_def, *_ = render_osu_4k_movie(ch_sv, scroll_speed=22.0, render_sv=False)
    assert np.array_equal(bank_arena.tiles, bank_def.tiles)
    assert np.array_equal(ids_arena, ids_def)

    # 2. render_sv=True produces distinct 0.5x and 2.0x scroll velocities along Y
    pf_sv, _, _, lead_sv, _ = build_osu_frame_schedule(ch_sv, scroll_speed=22.0, render_sv=True)
    _, v_base = scroll_speed_geometry(22.0)
    # Note 1 within strictly 0.5x window [1050, 1500]
    y_slow = [
        pf_sv[f][0][0][1]
        for f in range(int((1080 + lead_sv) / DT_MS), int((1490 + lead_sv) / DT_MS))
        if pf_sv[f][0]
    ]
    v_slow = (y_slow[-1] - y_slow[0]) / (float(DT_MS) * (len(y_slow) - 1))
    # Note 2 within strictly 2.0x window [3050, 3400]
    y_fast = [
        pf_sv[f][0][0][1]
        for f in range(int((3080 + lead_sv) / DT_MS), int((3390 + lead_sv) / DT_MS))
        if pf_sv[f][0]
    ]
    v_fast = (y_fast[-1] - y_fast[0]) / (float(DT_MS) * (len(y_fast) - 1))
    assert abs(v_slow - 0.5 * v_base) / (0.5 * v_base) <= 0.03
    assert abs(v_fast - 2.0 * v_base) / (2.0 * v_base) <= 0.03
    assert v_fast > 3.5 * v_slow

    # 3. 2D sample_microsaccadic_boxeye: exact 0 on blank, causal at t+1, active spatial shift
    eye, yx, _ = get_boxeye(device="cpu")
    proj_np = np.stack(build_multistrip_boxeye_projections(yx), axis=1)
    blank_2d = np.full((25, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    blank_2d[:, 270:274, :] = 0.15
    st_bl, xm_bl = sample_microsaccadic_boxeye(blank_2d, eye, proj_np, enable_microsaccades=True)
    assert float(np.max(np.abs(st_bl))) == 0.0
    assert float(np.max(np.abs(xm_bl))) == 0.0

    arr_bar = render_osu_frame_batch(pf_sv, int((1350 + lead_sv) / DT_MS), int((1550 + lead_sv) / DT_MS))
    st_on, xm_on = sample_microsaccadic_boxeye(arr_bar, eye, proj_np, enable_microsaccades=True)
    st_off, xm_off = sample_microsaccadic_boxeye(arr_bar, eye, proj_np, enable_microsaccades=False)
    assert float(np.max(xm_on)) > 0.3
    assert float(np.max(xm_off)) == 0.0
    assert float(np.max(np.abs(st_on - st_off))) > 1e-4

    # Strict causality: perturbing t >= 20 leaves frames < 20 bit-identical
    arr_pert = arr_bar.copy()
    arr_pert[20:] = 1.0
    st_pert, xm_pert = sample_microsaccadic_boxeye(arr_pert, eye, proj_np, enable_microsaccades=True)
    assert np.array_equal(st_on[:20], st_pert[:20])
    assert np.array_equal(xm_on[:20], xm_pert[:20])
