"""Tests for Level 5 v2 Fast CPU & Batched CUDA Engine (`level5-v2-fast-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_embodied_closed_loop import _init_weights_and_homeo
from synapses.level5_v2_fast_engine import (
    Level5V2BatchedGPU,
    _pack_sparse_kc_weights,
    _unpack_sparse_kc_weights,
    prepare_fast_connectomes,
    run_v2_fast_cpu,
    verify_lut_accuracy,
)
from synapses.level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    load_any_bilateral_stream,
    load_v2_connectomes,
    run_v2_unified_episode,
    score_four_keys,
)

RESULTS_DIR = Path("results/level5-v2-fast-001")


@pytest.fixture(scope="module")
def v2_conns():
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    return conns, fconn


def test_lut_accuracy_and_sparse_pack_roundtrip(v2_conns):
    """Verify 0.1 mV Shaker/Cacophony LUT (< 1e-4 error) and sparse connectome/weight round-trip."""
    conns, fconn = v2_conns
    lut = verify_lut_accuracy(DEFAULT_V2_UNIFIED_CFG)
    assert lut["passed"] is True
    assert lut["lut_size"] == 1151
    assert lut["max_abs_err"] < 1e-4

    assert len(fconn["edge_dend_l"]) == 556
    assert len(fconn["edge_dend_r"]) == 332
    assert len(fconn["edge_dend_a"]) == 273

    bconn, uconn, _dconn, _cconn = conns
    w0 = _init_weights_and_homeo(None, bconn, uconn, float(DEFAULT_V2_UNIFIED_CFG["w_max"]), int(DEFAULT_V2_UNIFIED_CFG["n_aud_relays"]))
    pw = _pack_sparse_kc_weights(w0, fconn)
    w_rt = _unpack_sparse_kc_weights(pw, fconn)
    # Zeroed non-contacts remain 0, active contacts match float32 precision
    for a, b in zip(w0, w_rt):
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6)


def test_zero_spontaneous_and_voltage_bounds_cpu_and_gpu(v2_conns):
    """Verify 0 presses on 5 s blank & steady stripe (t >= 0.5 s) and strict COBA bounds."""
    conns, fconn = v2_conns
    n5 = 1000
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]

    for sub_kc in (1, 2):
        rb = run_v2_fast_cpu(
            kl_b, kr_b, d4_b, t_empty, seed=9301, rng_seed=9301,
            training=False, visual_off=True, audio_off=True, kc_substeps_per_ms=sub_kc,
            connectomes=conns, fast_conn=fconn,
        )
        rs = run_v2_fast_cpu(
            kl_s, kr_s, d4_s, t_empty, seed=9302, rng_seed=9302,
            training=False, audio_off=True, kc_substeps_per_ms=sub_kc,
            connectomes=conns, fast_conn=fconn,
        )
        assert sum(len(x) for x in rb["downs"]) == 0
        assert sum(int(np.sum(x >= 500)) for x in rs["downs"]) == 0
        assert rb["kcgd_hz"] == 0.0 and rb["kcabp_hz"] == 0.0
        assert 1.0 <= float(np.mean(rb["dan_pam_hz"])) <= 3.0
        assert 1.0 <= float(np.mean(rb["dan_ppl1_hz"])) <= 3.0
        assert 8.0 <= rb["pfl3_lr_hz"][0] <= 24.0
        assert 8.0 <= rb["pfl3_lr_hz"][1] <= 24.0
        assert E_K_MV <= rb["v_min_mv"] <= rb["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= rs["v_min_mv"] <= rs["v_max_mv"] <= E_EXC_MV

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    ep_b = dict(kc_l=kl_b, kc_r=kr_b, dn4=d4_b, targets_per_key=t_empty, seed=9301, rng_seed=9301, training=False, visual_off=True, audio_off=True, kc_substeps_per_ms=1)
    ep_s = dict(kc_l=kl_s, kc_r=kr_s, dn4=d4_s, targets_per_key=t_empty, seed=9302, rng_seed=9302, training=False, audio_off=True, kc_substeps_per_ms=1)

    gpu1 = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn)
    gpu6 = Level5V2BatchedGPU(6, connectomes=conns, fast_conn=fconn)
    rb1 = gpu1.run_batch([ep_b])[0]
    rs1 = gpu1.run_batch([ep_s])[0]
    assert sum(len(x) for x in rb1["downs"]) == 0
    assert sum(int(np.sum(x >= 500)) for x in rs1["downs"]) == 0
    assert rb1["kcgd_hz"] == 0.0 and rb1["kcabp_hz"] == 0.0
    assert 1.0 <= float(np.mean(rb1["dan_pam_hz"])) <= 3.0
    assert 8.0 <= rb1["pfl3_lr_hz"][0] <= 24.0
    assert E_K_MV <= rb1["v_min_mv"] <= rb1["v_max_mv"] <= E_EXC_MV

    rb6 = gpu6.run_batch([dict(ep_b) for _ in range(6)])
    rs6 = gpu6.run_batch([dict(ep_s) for _ in range(6)])
    for r in rb6:
        assert sum(len(x) for x in r["downs"]) == 0
        assert E_K_MV <= r["v_min_mv"] <= r["v_max_mv"] <= E_EXC_MV
    for r in rs6:
        assert sum(int(np.sum(x >= 500)) for x in r["downs"]) == 0


def test_gpu_batch_determinism_and_non_cross_contamination(v2_conns):
    """Verify bit-identical lanes on B=6 clones and zero cross-contamination on heterogeneous configs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    conns, fconn = v2_conns
    kl1, kr1, d41, t1, _, _ = load_any_bilateral_stream(7201, "song")
    kl2, kr2, d42, t2, _, _ = load_any_bilateral_stream(7202, "song")
    n_sub = 800

    gpu1 = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn)
    gpu6 = Level5V2BatchedGPU(6, connectomes=conns, fast_conn=fconn)

    ep_clone = dict(
        kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub],
        targets_per_key=[x[x < n_sub * 5] for x in t1],
        seed=7201, rng_seed=7201, training=True, kc_substeps_per_ms=1,
    )
    res_hom = gpu6.run_batch([dict(ep_clone) for _ in range(6)])
    for i in range(1, 6):
        for k in range(4):
            assert np.array_equal(res_hom[i]["downs"][k], res_hom[0]["downs"][k])
            assert np.array_equal(res_hom[i]["ups"][k], res_hom[0]["ups"][k])
        for w0, wi in zip(res_hom[0]["state"], res_hom[i]["state"]):
            assert np.array_equal(w0, wi)
        assert res_hom[i]["vnc_spikes"] == res_hom[0]["vnc_spikes"]
        assert res_hom[i]["v_min_mv"] == res_hom[0]["v_min_mv"]
        assert res_hom[i]["v_max_mv"] == res_hom[0]["v_max_mv"]

    # Mixed heterogeneous batch: blank, global_da, short length, shaker KO + shaping + tonic4, visual_off, clone
    ton4 = np.full((n_sub, 4), 0.4, dtype=np.float32)
    ln_iv = [np.array([[100, 400], [800, 1200]], dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)]
    mixed = [
        dict(kc_l=np.zeros((400, 147), dtype=np.float32), kc_r=np.zeros((400, 148), dtype=np.float32), dn4=np.zeros((400, 4), dtype=np.float32), targets_per_key=[np.empty(0, dtype=np.int64) for _ in range(4)], seed=9301, rng_seed=9301, training=False, visual_off=True, audio_off=True),
        dict(kc_l=kl2[:n_sub], kc_r=kr2[:n_sub], dn4=d42[:n_sub], targets_per_key=[x[x < n_sub * 5] for x in t2], seed=7202, rng_seed=7202, regime="global_da", training=True),
        dict(kc_l=kl1[:500], kc_r=kr1[:500], dn4=d41[:500], targets_per_key=[x[x < 2500] for x in t1], seed=7201, rng_seed=7201, training=True),
        dict(
            kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub], targets_per_key=[x[x < n_sub * 5] for x in t1],
            seed=7201, rng_seed=7205, training=True,
            cfg={**DEFAULT_V2_UNIFIED_CFG, "shaker_scale": 0.0, "g_lc10_dn_ns": 1.2, "g_lc10_vnc_sustain": 0.35},
            shaping_windows_5=np.array([40.0, 80.0, 130.0, 180.0, 230.0]),
            shaping_utility_6=np.array([1.0, 0.8, 0.5, 0.2, -0.2, -0.6]),
            tonic4=ton4, ln_intervals_per_key=ln_iv,
        ),
        dict(kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub], targets_per_key=[x[x < n_sub * 5] for x in t1], seed=7201, rng_seed=7201, training=False, visual_off=True, audio_off=True),
        dict(ep_clone),
    ]
    res_mix = gpu6.run_batch(mixed)
    solo_2 = gpu1.run_batch([mixed[2]])[0]
    solo_3 = gpu1.run_batch([mixed[3]])[0]

    assert sum(len(x) for x in res_mix[0]["downs"]) == 0
    assert sum(len(x) for x in res_mix[4]["downs"]) == 0
    for k in range(4):
        assert np.array_equal(res_mix[2]["downs"][k], solo_2["downs"][k])
        assert np.array_equal(res_mix[2]["ups"][k], solo_2["ups"][k])
        assert np.array_equal(res_mix[3]["downs"][k], solo_3["downs"][k])
        assert np.array_equal(res_mix[5]["downs"][k], res_hom[0]["downs"][k])
    assert res_mix[2]["v_max_mv"] == solo_2["v_max_mv"]
    assert res_mix[3]["v_max_mv"] == solo_3["v_max_mv"]


def test_causality_and_shaping_tonic4_cpu_gpu(v2_conns):
    """Verify strict future-cutoff causality and custom 3-stage shaping + tonic4 support."""
    conns, fconn = v2_conns
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5
    kl_a = kl[:n_sub]; kr_a = kr[:n_sub]; d4_a = d4[:n_sub]
    kl_b = kl_a.copy(); kr_b = kr_a.copy(); d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0; kr_b[f_cut:] = 0.0; d4_b[f_cut:] = 0.0
    t_sub = [x[x <= n_sub * 5] for x in t_sg]
    ton4 = np.full((n_sub, 4), 0.42, dtype=np.float32)
    ln_iv = [np.array([[200, 600], [900, 1400]], dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)]
    cfg_t4 = {**DEFAULT_V2_UNIFIED_CFG, "g_lc10_dn_ns": 1.1, "g_lc10_vnc_sustain": 0.30}
    w5 = np.array([40.0, 80.0, 130.0, 180.0, 230.0])
    u6 = np.array([1.0, 0.8, 0.5, 0.2, -0.2, -0.6])

    for regime in ("compartment_da", "global_da"):
        ea = run_v2_fast_cpu(kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv, connectomes=conns, fast_conn=fconn)
        eb = run_v2_fast_cpu(kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv, connectomes=conns, fast_conn=fconn)
        for k in range(4):
            assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV

    if torch.cuda.is_available():
        gpu1 = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn)
        for regime in ("compartment_da", "global_da"):
            ga = gpu1.run_batch([dict(kc_l=kl_a, kc_r=kr_a, dn4=d4_a, targets_per_key=t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv)])[0]
            gb = gpu1.run_batch([dict(kc_l=kl_b, kc_r=kr_b, dn4=d4_b, targets_per_key=t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv)])[0]
            for k in range(4):
                assert np.array_equal(ga["downs"][k][ga["downs"][k] <= t_cut_ms], gb["downs"][k][gb["downs"][k] <= t_cut_ms])
                assert np.array_equal(ga["ups"][k][ga["ups"][k] <= t_cut_ms], gb["ups"][k][gb["ups"][k] <= t_cut_ms])
            assert E_K_MV <= ga["v_min_mv"] <= ga["v_max_mv"] <= E_EXC_MV


def test_practice_to_song_parity_cpu_and_gpu(v2_conns):
    """Verify live practice -> song closed-loop parity against baseline level5_v2_unified.py."""
    conns, fconn = v2_conns
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(7201, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(7201, "song")

    rb_pr = run_v2_unified_episode(kl_pr, kr_pr, d4_pr, t_pr, seed=7201, rng_seed=720130, training=True, connectomes=conns, embodied=False, step_mode="5ms")
    rb_sg = run_v2_unified_episode(kl_sg, kr_sg, d4_sg, t_sg, seed=7201, rng_seed=720140, training=False, init_state=rb_pr["state"], connectomes=conns, embodied=False, step_mode="5ms")
    sc_base = score_four_keys(7201, "song", rb_sg["downs"], t_sg)

    rf_pr = run_v2_fast_cpu(kl_pr, kr_pr, d4_pr, t_pr, seed=7201, rng_seed=720130, training=True, kc_substeps_per_ms=1, connectomes=conns, fast_conn=fconn)
    rf_sg = run_v2_fast_cpu(kl_sg, kr_sg, d4_sg, t_sg, seed=7201, rng_seed=720140, training=False, init_state=rf_pr["state"], kc_substeps_per_ms=1, connectomes=conns, fast_conn=fconn)
    sc_fast = score_four_keys(7201, "song", rf_sg["downs"], t_sg)
    sr_fast = score_four_keys(7201, "song", rf_sg["downs"], t_sg, rotate=True)

    assert abs(sc_fast["lazer_acc"] - sc_base["lazer_acc"]) < 0.05
    assert sc_fast["lazer_acc"] > sr_fast["lazer_acc"] + 0.05

    if torch.cuda.is_available():
        gpu1 = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn)
        rg_pr = gpu1.run_batch([dict(kc_l=kl_pr, kc_r=kr_pr, dn4=d4_pr, targets_per_key=t_pr, seed=7201, rng_seed=720130, training=True)])[0]
        rg_sg = gpu1.run_batch([dict(kc_l=kl_sg, kc_r=kr_sg, dn4=d4_sg, targets_per_key=t_sg, seed=7201, rng_seed=720140, training=False, init_state=rg_pr["state"])])[0]
        sc_gpu = score_four_keys(7201, "song", rg_sg["downs"], t_sg)
        sr_gpu = score_four_keys(7201, "song", rg_sg["downs"], t_sg, rotate=True)
        assert abs(sc_gpu["lazer_acc"] - sc_base["lazer_acc"]) < 0.05
        assert sc_gpu["lazer_acc"] > sr_gpu["lazer_acc"] + 0.05


def test_archived_results_integrity():
    """Verify archived benchmark and 6-seed closed-loop parity results under results/level5-v2-fast-001."""
    summary_path = RESULTS_DIR / "summary.json"
    study_path = RESULTS_DIR / "study.json"
    readme_path = RESULTS_DIR / "README.md"
    if not summary_path.exists():
        pytest.skip("Archived benchmark results not yet generated")
    assert study_path.exists() and readme_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["lut_accuracy"]["max_abs_err"] < 1e-4

    rows = {r["engine"]: r for r in summary["speedup_benchmark_song_65_6s"]}
    assert rows["fast_cpu (run_v2_fast_cpu, dt_kc=1.0ms, fp32+LUT+sparse)"]["speedup_vs_base_1ms"] > 1.2
    assert rows["batched_gpu (Level5V2BatchedGPU, B=32, dt_kc=1.0ms)"]["speedup_vs_base_1ms"] >= 15.0

    g6 = summary["closed_loop_6seed_batched_gpu_b6"]["all_6seed"]
    assert g6["singles"]["trained"]["lazer_acc"] > g6["singles"]["rotated"]["lazer_acc"] + 0.10
    assert g6["song"]["av_sync"]["lazer_acc"] > g6["song"]["rotated"]["lazer_acc"] + 0.07
    assert g6["song"]["visual_off"]["lazer_acc"] < 0.005
    assert summary["closed_loop_parity_seed7201"]["gpu_b1_1ms"]["song"]["visual_off"]["lazer_acc"] == 0.0
