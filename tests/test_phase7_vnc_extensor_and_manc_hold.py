"""Phase 7 Step 2 Tests: 1D COBA VNC L2 OFF Extensor-Snap & MANC 3D Concurrent-LN Stance Hold."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from synapses.level5_v2_cuda_sram import Level5V2CudaSRAM
from synapses.level5_v2_fast_engine import (
    Level5V2BatchedGPU,
    prepare_fast_connectomes,
    run_v2_fast_cpu,
)
from synapses.level5_v2_fast_trainer import (
    Level5V2SharedStreamGPU,
    fast_asym_l3_sustain,
    fast_compute_dn4_eff,
    verify_all_v2_gates_fast,
)
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.manc_embodied_fly import MancEmbodiedBody
from synapses.manc_v12_vnc import CONNECTOME_NPZ, MANC_VNC_PARAMS, load_manc_v12_connectome
from synapses.osu_accuracy_limit import ACCURACY_LIMIT_CFG
from synapses.osu_mania_fly_arena import parse_osu_4k, synthesize_chart_audio_1ms
from synapses.osu_sub10_miss_goal import PRIOR_MI1_WEIGHTS_NPZ, SUB10_MISS_GOAL_CFG
from synapses.osu_user_pool_multispeed import load_cached_speed_stream
from synapses.osu_user_pool_trainer import POOL_DIR, STREAMS_S28_DIR


@pytest.fixture(scope="module")
def v2_conns():
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    return conns, fconn


@pytest.fixture(scope="module")
def manc_conn():
    return load_manc_v12_connectome(CONNECTOME_NPZ)


def _make_concurrent_ln_1d_inputs(n_frames: int = 200):
    kc_l = np.zeros((n_frames, 147), dtype=np.float32)
    kc_r = np.zeros((n_frames, 148), dtype=np.float32)
    # Visual input drops from 0.15 -> 0.0 to trigger phasic DN bursts
    dn4 = np.full((n_frames, 4), 0.15, dtype=np.float32)
    dn4[4:10, 0] = 0.0  # t=20..50 ms onset burst on lane 0
    for f0 in (28, 52, 76, 100):  # t=140, 260, 380, 500 ms concurrent notes on lanes 1, 2, 3
        dn4[f0 : f0 + 4, 1] = 0.0
        dn4[f0 + 6 : f0 + 10, 2] = 0.0
        dn4[f0 + 12 : f0 + 16, 3] = 0.0
    ton4 = np.zeros((n_frames, 4), dtype=np.float32)
    ton4[4:124, 0] = 0.3538   # t=20..620 ms LC10 LN body
    ton4[124:134, 0] = -0.5307  # t=620..670 ms L2 OFF tail transient
    tpk = [
        np.array([25], dtype=np.int64),
        np.array([145, 265, 385, 505], dtype=np.int64),
        np.array([175, 295, 415, 535], dtype=np.int64),
        np.array([205, 325, 445, 565], dtype=np.int64),
    ]
    ln_iv = [
        np.array([[25, 620]], dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
    ]
    return kc_l, kc_r, dn4, ton4, tpk, ln_iv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Level5V2 GPU parity checks")
def test_backwards_compatibility_phase6b_and_manc(v2_conns, manc_conn):
    """Verify g_l2_off_ext_ns=0.0 and MancEmbodiedBody tonic4_row=None match Phase 6B bit-for-bit."""
    conns, fconn = v2_conns
    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    enc = load_cached_speed_stream(ch, "04_cc_omega", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
    aud = synthesize_chart_audio_1ms(
        ch, int(enc["frames"]) * 5, lead_in_ms=int(enc["lead_in_ms"]), seed=8203
    ).astype(np.float32)
    st_prior = load_trained_weights_npz(PRIOR_MI1_WEIGHTS_NPZ, seed=7201)

    dn4 = fast_compute_dn4_eff(enc["dn4"], enc["tonic4"], 0.04, 0.104, tau_mi1_ms=16.0)
    t4 = fast_asym_l3_sustain(enc["tonic4"], tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    # Inject synthetic negative values to confirm g_l2_off_ext_ns=0.0 strictly ignores them
    t4_signed = t4.copy()
    t4_signed[t4_signed == 0.0] = -0.25

    # 1. CPU bit-exact parity: omitted vs explicit g_l2_off_ext_ns=0.0 (even on short signed clip)
    n_clip = 600
    tpk_clip = [x[x < n_clip * 5] for x in enc["targets_per_key"]]
    cfg_omitted = dict(ACCURACY_LIMIT_CFG)
    cfg_zero = dict(ACCURACY_LIMIT_CFG, g_l2_off_ext_ns=0.0)
    r_cpu_omit = run_v2_fast_cpu(
        enc["kc_l"][:n_clip], enc["kc_r"][:n_clip], dn4[:n_clip], tpk_clip,
        seed=8203, rng_seed=9100, training=True, init_state=st_prior,
        cfg=cfg_omitted, connectomes=conns, fast_conn=fconn, aud_band=aud[:n_clip * 5], tonic4=t4[:n_clip],
    )
    r_cpu_zero = run_v2_fast_cpu(
        enc["kc_l"][:n_clip], enc["kc_r"][:n_clip], dn4[:n_clip], tpk_clip,
        seed=8203, rng_seed=9100, training=True, init_state=st_prior,
        cfg=cfg_zero, connectomes=conns, fast_conn=fconn, aud_band=aud[:n_clip * 5], tonic4=t4_signed[:n_clip],
    )
    for k in range(4):
        assert np.array_equal(r_cpu_omit["downs"][k], r_cpu_zero["downs"][k])
        assert np.array_equal(r_cpu_omit["ups"][k], r_cpu_zero["ups"][k])
    for w_a, w_b in zip(r_cpu_omit["state"], r_cpu_zero["state"]):
        assert np.array_equal(w_a, w_b)

    # 2. GPU bit-exact parity: Level5V2SharedStreamGPU (g_l2_off_ext_ns=0.0) vs Level5V2CudaSRAM
    ep_sram = dict(
        kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=dn4, tonic4=t4,
        targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
        aud_band=aud, seed=8203, rng_seed=9100, training=False, init_state=st_prior, cfg=cfg_omitted,
    )
    ep_zero_signed = dict(ep_sram, tonic4=t4_signed, cfg=cfg_zero)
    sram = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    shr = Level5V2SharedStreamGPU(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    r_sram = sram.run_batch([ep_sram])[0]
    r_shr = shr.run_batch([ep_zero_signed])[0]
    for k in range(4):
        assert np.array_equal(r_shr["downs"][k], r_sram["downs"][k])
        assert np.array_equal(r_shr["ups"][k], r_sram["ups"][k])
    for w_a, w_b in zip(r_shr["state"], r_sram["state"]):
        assert float(np.max(np.abs(w_a - w_b))) == 0.0

    # 3. MancEmbodiedBody backwards compatibility: tonic4_row=None vs zero gains
    b_ref = MancEmbodiedBody(conn=manc_conn, mode="tethered")
    b_new = MancEmbodiedBody(
        conn=manc_conn, mode="tethered",
        g_manc_lc10_hold_ns=0.0, g_manc_l2_off_ext_ns=0.0,
    )
    dn_5 = np.zeros((40, 5, 4), dtype=np.int8)
    dn_5[4, 0, 0] = 1
    dn_5[12, 0, 3] = 1
    t4_dummy = np.full((40, 4), 0.5, dtype=np.float64)
    for f in range(40):
        o_ref = b_ref.step_5ms(dn_5[f])
        o_new = b_new.step_5ms(dn_5[f], tonic4_row=t4_dummy[f])
        assert np.array_equal(o_ref["key_down_5x4"], o_new["key_down_5x4"])
        assert np.array_equal(o_ref["key_norm_5x4"], o_new["key_norm_5x4"])
        assert np.array_equal(o_ref["contact_n_5x4"], o_new["contact_n_5x4"])
        assert np.array_equal(o_ref["an_spikes_5x121"], o_new["an_spikes_5x121"])
        assert np.array_equal(o_ref["feco_spikes_5x204"], o_new["feco_spikes_5x204"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Level5V2 GPU parity checks")
def test_1d_cpu_vs_gpu_parity_and_l2_off_release_lag(v2_conns):
    """Verify exact CPU vs GPU parity and that g_l2_off_ext_ns=3.0 cuts LN release lag from ~75 ms to <= 25 ms."""
    conns, fconn = v2_conns
    kc_l, kc_r, dn4, ton4, tpk, ln_iv = _make_concurrent_ln_1d_inputs()

    cfg_base = dict(
        SUB10_MISS_GOAL_CFG,
        bg_exc_hz=0.0, bg_inh_hz=0.0, dan_bg_exc_hz=0.0, dan_bg_inh_hz=0.0,
        g_lc10_dn_ns=0.0, g_lc10_vnc_sustain=0.20, g_l2_off_ext_ns=0.0,
    )
    cfg_snap = dict(cfg_base, g_l2_off_ext_ns=3.0)

    r_cpu_base = run_v2_fast_cpu(
        kc_l, kc_r, dn4, tpk, seed=1, rng_seed=1, training=True,
        cfg=cfg_base, connectomes=conns, fast_conn=fconn, audio_off=True, tonic4=ton4, ln_intervals_per_key=ln_iv,
    )
    r_cpu_snap = run_v2_fast_cpu(
        kc_l, kc_r, dn4, tpk, seed=1, rng_seed=1, training=True,
        cfg=cfg_snap, connectomes=conns, fast_conn=fconn, audio_off=True, tonic4=ton4, ln_intervals_per_key=ln_iv,
    )

    gpu_b = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    gpu_s = Level5V2SharedStreamGPU(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    ep_snap = dict(
        kc_l=kc_l, kc_r=kc_r, dn4=dn4, tonic4=ton4,
        targets_per_key=tpk, ln_intervals_per_key=ln_iv,
        seed=1, rng_seed=1, training=True, cfg=cfg_snap, audio_off=True,
    )
    r_gb = gpu_b.run_batch([ep_snap])[0]
    r_gs = gpu_s.run_batch([ep_snap])[0]

    for k in range(4):
        assert np.array_equal(r_cpu_snap["downs"][k], r_gs["downs"][k])
        assert np.array_equal(r_cpu_snap["ups"][k], r_gs["ups"][k])
        assert np.array_equal(r_gb["downs"][k], r_gs["downs"][k])
        assert np.array_equal(r_gb["ups"][k], r_gs["ups"][k])
    max_gpu_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(r_gb["state"], r_gs["state"]))
    assert max_gpu_diff < 1e-6, f"Weight diff BatchedGPU vs SharedStreamGPU: {max_gpu_diff}"
    max_w_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(r_cpu_snap["state"], r_gs["state"]))
    assert max_w_diff < 2e-4, f"Weight diff CPU vs SharedStreamGPU: {max_w_diff}"

    lag_base = int(r_cpu_base["ups"][0][0]) - 620
    lag_snap = int(r_cpu_snap["ups"][0][0]) - 620
    assert lag_base >= 60, f"Expected ~75 ms natural release lag, got {lag_base}"
    assert 15 <= lag_snap <= 25, f"Expected 15-25 ms L2 OFF release lag, got {lag_snap}"
    assert -80.0 <= r_gs["v_min_mv"] <= r_gs["v_max_mv"] <= 10.0

    # Negative tonic4 on non-pressed blank screen must cause 0 spontaneous presses and match tonic4=None
    cfg_real = dict(SUB10_MISS_GOAL_CFG, g_l2_off_ext_ns=3.0)
    ton4_neg_only = np.full((100, 4), -0.5307, dtype=np.float32)
    r_neg_blank = run_v2_fast_cpu(
        np.zeros((100, 147), dtype=np.float32),
        np.zeros((100, 148), dtype=np.float32),
        np.zeros((100, 4), dtype=np.float32),
        [np.empty(0, dtype=np.int64) for _ in range(4)],
        seed=7, rng_seed=7, training=False, cfg=cfg_real, connectomes=conns, fast_conn=fconn,
        audio_off=True, tonic4=ton4_neg_only,
    )
    assert sum(len(d) for d in r_neg_blank["downs"]) == 0


def test_19_biophysical_gates_pass_with_l2_off_ext(v2_conns):
    """Verify all 19/19 biophysical gates + dn4_eff blank/steady/ramp + tonic gate PASS with g_l2_off_ext_ns=3.0."""
    conns, _fconn = v2_conns
    cfg = dict(SUB10_MISS_GOAL_CFG, g_l2_off_ext_ns=3.0)
    rep = verify_all_v2_gates_fast(
        cfg,
        connectomes=conns,
        max_workers=6,
        fast_fail=True,
        check_dn4_eff_blank=True,
        check_tonic=True,
    )
    assert rep["all_gates_passed"] is True, f"Failed gates: {rep['failed_gates']}"
    assert rep["all_19_gates_passed"] is True
    assert rep["dn4_eff_gate"]["passed"] is True
    assert rep["dn4_eff_gate"]["blank_presses"] == 0
    assert rep["dn4_eff_gate"]["steady_ge05s_presses"] == 0
    assert rep["dn4_eff_gate"]["ramp_ge05s_presses"] == 0
    assert rep["tonic_gate"]["passed"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Level5V2SharedStreamGPU")
def test_concurrent_ln_stress_1d_and_manc_3d(v2_conns, manc_conn):
    """Verify unbroken 600 ms LN hold during concurrent 3-lane tapping and <=30 ms L2 OFF snap in BOTH 1D VNC and MANC 3D."""
    # 1. 1D VNC (CPU + SharedStreamGPU) with all 4 lanes active concurrently
    conns, fconn = v2_conns
    n_frames = 200
    kc_l = np.zeros((n_frames, 147), dtype=np.float32)
    kc_r = np.zeros((n_frames, 148), dtype=np.float32)
    dn4 = np.full((n_frames, 4), 0.25, dtype=np.float32)
    dn4[4:10, 0] = 0.0  # t=20..50 ms onset burst on lane 0
    # 4 rapid bursts on lanes 1, 2, 3 staggered during lane 0 hold
    for f0 in (28, 54, 80, 106):
        dn4[f0 : f0 + 4, 1] = 0.0
        dn4[f0 + 6 : f0 + 10, 2] = 0.0
        dn4[f0 + 12 : f0 + 16, 3] = 0.0
    ton4 = np.zeros((n_frames, 4), dtype=np.float32)
    ton4[4:124, 0] = 0.3538
    ton4[124:134, 0] = -0.5307
    tpk = [np.empty(0, dtype=np.int64) for _ in range(4)]

    cfg_1d = dict(SUB10_MISS_GOAL_CFG, g_vis_dn_ns=1.8, g_lc10_dn_ns=0.0, g_lc10_vnc_sustain=0.20, g_l2_off_ext_ns=3.0)
    gpu_s = Level5V2SharedStreamGPU(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    r_1d = gpu_s.run_batch([dict(
        kc_l=kc_l, kc_r=kc_r, dn4=dn4, tonic4=ton4, targets_per_key=tpk,
        seed=5, rng_seed=5, training=False, cfg=cfg_1d, audio_off=True,
    )])[0]
    assert len(r_1d["downs"][0]) == 1 and len(r_1d["ups"][0]) == 1, f"1D lane 0 broken hold: {r_1d['downs'][0]}, {r_1d['ups'][0]}"
    assert r_1d["ups"][0][0] - r_1d["downs"][0][0] >= 590
    assert r_1d["ups"][0][0] - 620 <= 30, f"1D L2 OFF release lag too slow: {r_1d['ups'][0][0] - 620} ms"
    for k in (1, 2, 3):
        assert len(r_1d["downs"][k]) == 4, f"1D lane {k} missed concurrent notes: {r_1d['downs'][k]}"

    # 2. MANC v1.2.3 + 3D MuJoCo (both tethered & compliant)
    e_k = float(MANC_VNC_PARAMS["e_k_mv"])
    e_exc = float(MANC_VNC_PARAMS["e_exc_mv"])
    n_ms = 800
    dn = np.zeros((n_ms, 4), dtype=np.int8)
    dn[20:55:10, 0] = 1  # initial onset burst on leg 0
    for t0 in (140, 270, 400, 530):
        dn[t0 : t0 + 15 : 5, 1] = 1
        dn[t0 + 30 : t0 + 45 : 5, 2] = 1
        dn[t0 + 60 : t0 + 75 : 5, 3] = 1
    t4_m = np.zeros((n_ms, 4), dtype=np.float64)
    t4_m[20:620, 0] = 0.3538
    t4_m[620:660, 0] = -0.3538

    for mode in ("tethered", "compliant"):
        body_1ms = MancEmbodiedBody(
            conn=manc_conn,
            mode=mode,
            g_manc_lc10_hold_ns=6.0,
            g_manc_l2_off_ext_ns=6.0,
            tonic_hold_thresh=0.18,
            tonic_ref=0.3538,
        )
        kn_hist = np.zeros((n_ms, 4), dtype=np.float64)
        for ms in range(n_ms):
            r = body_1ms.step_1ms(dn[ms], tonic4_row=t4_m[ms])
            kn_hist[ms] = r["key_norm_4"]
        m = body_1ms.get_metrics()

        assert len(m["downs"][0]) == 1 and len(m["ups"][0]) == 1, f"{mode} leg 0 broken hold: {m['downs'][0]}, {m['ups'][0]}"
        assert m["downs"][0][0] <= 55
        assert m["ups"][0][0] >= 620
        assert m["ups"][0][0] - 620 <= 30, f"{mode} leg 0 release lag={m['ups'][0][0] - 620} ms"
        assert float(kn_hist[60:620, 0].min()) > body_1ms._key_off
        for k in (1, 2, 3):
            assert len(m["downs"][k]) == 4, f"{mode} leg {k} missed concurrent hits: {m['downs'][k]}"
        assert e_k <= m["v_min_mv"] <= m["v_max_mv"] <= e_exc

        # Verify step_5ms vs step_1ms bit-exact equivalence WITH tonic4_row active
        body_5ms = MancEmbodiedBody(
            conn=manc_conn,
            mode=mode,
            g_manc_lc10_hold_ns=6.0,
            g_manc_l2_off_ext_ns=6.0,
            tonic_hold_thresh=0.18,
            tonic_ref=0.3538,
        )
        kn_5ms = np.zeros((n_ms, 4), dtype=np.float64)
        for f in range(n_ms // 5):
            r5 = body_5ms.step_5ms(dn[f * 5 : (f + 1) * 5], tonic4_row=t4_m[f * 5 : (f + 1) * 5])
            kn_5ms[f * 5 : (f + 1) * 5] = r5["key_norm_5x4"]
        assert np.array_equal(kn_hist, kn_5ms), f"{mode} step_5ms vs step_1ms mismatch with tonic4_row"

        # Blank screen (dn=0, tonic4=0) & steady tonic4 without DN must produce 0 spontaneous presses
        body_1ms.reset()
        for f in range(100):
            r_blank = body_1ms.step_5ms(np.zeros((5, 4), dtype=np.int8), tonic4_row=np.zeros(4, dtype=np.float64))
            assert np.all(r_blank["key_down_5x4"] == 0)
        body_1ms.reset()
        for f in range(100):
            r_pos = body_1ms.step_5ms(np.zeros((5, 4), dtype=np.int8), tonic4_row=np.full(4, 0.3538, dtype=np.float64))
            assert np.all(r_pos["key_down_5x4"] == 0)


def test_manc_finalize_events_final_30ms_short_tap(manc_conn):
    """Regression test for P0-8: short tap pressed AND released inside the final 30 ms must not crash."""
    from synapses.manc_embodied_fly import strip_timing_fields

    body = MancEmbodiedBody(conn=manc_conn, mode="tethered")
    body._step_ms = 500
    # Lane 0: normal tap + short tap pressed and released within final 20 ms (480 -> 495)
    body._downs_5ms[0] = [100, 480]
    body._ups_5ms[0] = [140, 495]
    # Lane 1: two rapid short taps inside final 30 ms
    body._downs_5ms[1] = [100, 475, 490]
    body._ups_5ms[1] = [140, 480, 495]
    # Lane 2: press inside final 30 ms still held at end (unpaired)
    body._downs_5ms[2] = [100, 485]
    body._ups_5ms[2] = [140]
    # Lane 3: long hold started before final 30 ms and still held at end
    body._downs_5ms[3] = [100, 400]
    body._ups_5ms[3] = [140]

    downs, ups = body.finalize_events()
    for k in range(4):
        assert len(downs[k]) == len(ups[k]), f"Lane {k} mismatched down/up counts"
    assert downs[0].tolist() == [100] and ups[0].tolist() == [140]
    assert downs[1].tolist() == [100] and ups[1].tolist() == [140]
    assert downs[2].tolist() == [100] and ups[2].tolist() == [140]
    assert downs[3].tolist() == [100, 400] and ups[3].tolist() == [140, 500]

    # Regression test for P0-9: strip_timing_fields removes wall-clock keys recursively
    a = {"acc": 0.99, "wall_s": 1.2, "nested": [{"ms_per_sim_s": 5.0, "speed_x_rt": 2.0, "x": 1}]}
    b = {"acc": 0.99, "wall_s": 9.8, "nested": [{"ms_per_sim_s": 99.0, "elapsed_s": 3.0, "x": 1}]}
    assert strip_timing_fields(a) == strip_timing_fields(b)

    # Regression test for P1-15: step_5ms tilt trace matches 1ms bit-for-bit & tonic_delay_ms=5 works
    from synapses.manc_embodied_fly import simulate_manc_embodied

    dn = np.zeros((100, 4), dtype=np.int8)
    dn[20:40:5, 0] = 1
    r5 = simulate_manc_embodied(dn, conn=manc_conn, mode="compliant", step_mode="5ms", record_traces=True)
    r1 = simulate_manc_embodied(dn, conn=manc_conn, mode="compliant", step_mode="1ms", record_traces=True)
    assert np.array_equal(r5["tilt_1ms"], r1["tilt_1ms"])

    b_del = MancEmbodiedBody(
        conn=manc_conn, mode="tethered", g_manc_lc10_hold_ns=6.0, g_manc_l2_off_ext_ns=6.0, tonic_delay_ms=5
    )
    out5 = b_del.step_5ms(np.zeros((5, 4), dtype=np.int8), tonic4_row=np.full(4, 0.3538))
    assert b_del.prev_thorax_tilt_deg.shape == (2,)
    assert b_del.last_thorax_tilt_deg_5x2.shape == (5, 2)
    assert out5["thorax_tilt_deg"].shape == (2,)
