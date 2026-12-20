"""Tests for Level 5 v2 `__shared__` SRAM + `block=512` + VRAM-Preload CUDA Engine (`level5-v2-cuda-sram-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_cuda_sram import Level5V2CudaSRAM, benchmark_flyvis_amp_gpu
from synapses.level5_v2_fast_engine import Level5V2BatchedGPU, prepare_fast_connectomes
from synapses.level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    load_any_bilateral_stream,
    load_v2_connectomes,
    score_four_keys,
)

RESULTS_DIR = Path("results/level5-v2-cuda-sram-001")


@pytest.fixture(scope="module")
def v2_conns():
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    return conns, fconn


def test_zero_spontaneous_and_voltage_bounds_sram(v2_conns):
    """Verify 0 spontaneous presses on 5 s blank & steady stripe (B=1 & B=6) and bounded COBA voltages."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    conns, fconn = v2_conns
    n5 = 1000
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]

    gpu1 = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn)
    gpu6 = Level5V2CudaSRAM(6, connectomes=conns, fast_conn=fconn)

    for sub_kc in (1, 2):
        ep_b = dict(
            kc_l=kl_b, kc_r=kr_b, dn4=d4_b, targets_per_key=t_empty,
            seed=9301, rng_seed=9301, training=False, visual_off=True, audio_off=True,
            kc_substeps_per_ms=sub_kc,
        )
        ep_s = dict(
            kc_l=kl_s, kc_r=kr_s, dn4=d4_s, targets_per_key=t_empty,
            seed=9302, rng_seed=9302, training=False, audio_off=True,
            kc_substeps_per_ms=sub_kc,
        )
        rb1 = gpu1.run_batch([ep_b])[0]
        rs1 = gpu1.run_batch([ep_s])[0]
        assert sum(len(x) for x in rb1["downs"]) == 0
        assert sum(int(np.sum(x >= 500)) for x in rs1["downs"]) == 0
        assert rb1["kcgd_hz"] == 0.0 and rb1["kcabp_hz"] == 0.0
        assert 1.0 <= float(np.mean(rb1["dan_pam_hz"])) <= 3.0
        assert 1.0 <= float(np.mean(rb1["dan_ppl1_hz"])) <= 3.0
        assert 8.0 <= rb1["pfl3_lr_hz"][0] <= 24.0
        assert 8.0 <= rb1["pfl3_lr_hz"][1] <= 24.0
        assert E_K_MV <= rb1["v_min_mv"] <= rb1["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= rs1["v_min_mv"] <= rs1["v_max_mv"] <= E_EXC_MV

        rb6 = gpu6.run_batch([dict(ep_b) for _ in range(6)])
        rs6 = gpu6.run_batch([dict(ep_s) for _ in range(6)])
        for r in rb6:
            assert sum(len(x) for x in r["downs"]) == 0
            assert E_K_MV <= r["v_min_mv"] <= r["v_max_mv"] <= E_EXC_MV
        for r in rs6:
            assert sum(int(np.sum(x >= 500)) for x in r["downs"]) == 0
            assert E_K_MV <= r["v_min_mv"] <= r["v_max_mv"] <= E_EXC_MV


def test_sram_vs_batched_gpu_parity_song_and_practice(v2_conns):
    """Verify exact/near-exact closed-loop parity vs Level5V2BatchedGPU across song & practice->song (sub_kc=1,2)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    conns, fconn = v2_conns
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(7201, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(7201, "song")

    ref_gpu = Level5V2BatchedGPU(1, connectomes=conns, fast_conn=fconn)
    sram_gpu = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn)

    # 1. `song` training=True for sub_kc=1 and sub_kc=2
    for sub_kc in (1, 2):
        ep = dict(
            kc_l=kl_sg, kc_r=kr_sg, dn4=d4_sg, targets_per_key=t_sg,
            seed=7201, rng_seed=7201, training=True, kc_substeps_per_ms=sub_kc,
        )
        rr = ref_gpu.run_batch([dict(ep)])[0]
        rs = sram_gpu.run_batch([dict(ep)])[0]
        for k in range(4):
            assert np.array_equal(rs["downs"][k], rr["downs"][k])
            assert np.array_equal(rs["ups"][k], rr["ups"][k])
        for w_s, w_r in zip(rs["state"], rr["state"]):
            assert np.allclose(w_s, w_r, rtol=1e-6, atol=1e-6)
        assert abs(rs["kcgd_hz"] - rr["kcgd_hz"]) < 1e-4
        assert abs(rs["kcabp_hz"] - rr["kcabp_hz"]) < 1e-4
        assert rs["vnc_spikes"] == rr["vnc_spikes"]

    # 2. `practice` -> `song` + `visual_off` 0.00%
    rr_pr = ref_gpu.run_batch([dict(kc_l=kl_pr, kc_r=kr_pr, dn4=d4_pr, targets_per_key=t_pr, seed=7201, rng_seed=720130, training=True)])[0]
    rs_pr = sram_gpu.run_batch([dict(kc_l=kl_pr, kc_r=kr_pr, dn4=d4_pr, targets_per_key=t_pr, seed=7201, rng_seed=720130, training=True)])[0]

    rr_sg = ref_gpu.run_batch([dict(kc_l=kl_sg, kc_r=kr_sg, dn4=d4_sg, targets_per_key=t_sg, seed=7201, rng_seed=720140, training=False, init_state=rr_pr["state"])])[0]
    rs_sg = sram_gpu.run_batch([dict(kc_l=kl_sg, kc_r=kr_sg, dn4=d4_sg, targets_per_key=t_sg, seed=7201, rng_seed=720140, training=False, init_state=rs_pr["state"])])[0]
    rs_vo = sram_gpu.run_batch([dict(kc_l=kl_sg, kc_r=kr_sg, dn4=d4_sg, targets_per_key=t_sg, seed=7201, rng_seed=720140, training=False, init_state=rs_pr["state"], visual_off=True, audio_mode="muted")])[0]

    sc_ref = score_four_keys(7201, "song", rr_sg["downs"], t_sg)
    sc_sram = score_four_keys(7201, "song", rs_sg["downs"], t_sg)
    sc_rot = score_four_keys(7201, "song", rs_sg["downs"], t_sg, rotate=True)
    sc_vo = score_four_keys(7201, "song", rs_vo["downs"], t_sg)
    assert abs(sc_sram["lazer_acc"] - sc_ref["lazer_acc"]) < 1e-4
    assert sc_sram["lazer_acc"] > sc_rot["lazer_acc"] + 0.05
    assert sc_vo["lazer_acc"] == 0.0


def test_sram_b6_clones_and_heterogeneous_non_contamination(v2_conns):
    """Verify bit-identical B=6 clones and zero cross-contamination on heterogeneous B=6 configs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    conns, fconn = v2_conns
    kl1, kr1, d41, t1, _, _ = load_any_bilateral_stream(7201, "song")
    kl2, kr2, d42, t2, _, _ = load_any_bilateral_stream(7202, "song")
    n_sub = 800

    gpu1 = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn)
    gpu6 = Level5V2CudaSRAM(6, connectomes=conns, fast_conn=fconn)

    ep_clone = dict(
        kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub],
        targets_per_key=[x[x < n_sub * 5] for x in t1],
        seed=7201, rng_seed=7201, training=True, kc_substeps_per_ms=1,
    )
    res_hom = gpu6.run_batch([dict(ep_clone) for _ in range(6)])
    solo_clone = gpu1.run_batch([dict(ep_clone)])[0]
    for i in range(6):
        for k in range(4):
            assert np.array_equal(res_hom[i]["downs"][k], solo_clone["downs"][k])
            assert np.array_equal(res_hom[i]["ups"][k], solo_clone["ups"][k])
        for w0, wi in zip(solo_clone["state"], res_hom[i]["state"]):
            assert np.array_equal(w0, wi)
        assert res_hom[i]["vnc_spikes"] == solo_clone["vnc_spikes"]
        assert res_hom[i]["v_min_mv"] == solo_clone["v_min_mv"]
        assert res_hom[i]["v_max_mv"] == solo_clone["v_max_mv"]

    ton4 = np.full((n_sub, 4), 0.4, dtype=np.float32)
    ln_iv = [
        np.array([[100, 400], [800, 1200]], dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
    ]
    mixed = [
        dict(
            kc_l=np.zeros((400, 147), dtype=np.float32),
            kc_r=np.zeros((400, 148), dtype=np.float32),
            dn4=np.zeros((400, 4), dtype=np.float32),
            targets_per_key=[np.empty(0, dtype=np.int64) for _ in range(4)],
            seed=9301, rng_seed=9301, training=False, visual_off=True, audio_off=True,
        ),
        dict(
            kc_l=kl2[:n_sub], kc_r=kr2[:n_sub], dn4=d42[:n_sub],
            targets_per_key=[x[x < n_sub * 5] for x in t2],
            seed=7202, rng_seed=7202, regime="global_da", training=True,
        ),
        dict(
            kc_l=kl1[:500], kc_r=kr1[:500], dn4=d41[:500],
            targets_per_key=[x[x < 2500] for x in t1],
            seed=7201, rng_seed=7201, training=True,
        ),
        dict(
            kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub],
            targets_per_key=[x[x < n_sub * 5] for x in t1],
            seed=7201, rng_seed=7205, training=True,
            cfg={**DEFAULT_V2_UNIFIED_CFG, "shaker_scale": 0.0, "g_lc10_dn_ns": 1.2, "g_lc10_vnc_sustain": 0.35},
            shaping_windows_5=np.array([40.0, 80.0, 130.0, 180.0, 230.0]),
            shaping_utility_6=np.array([1.0, 0.8, 0.5, 0.2, -0.2, -0.6]),
            tonic4=ton4, ln_intervals_per_key=ln_iv,
        ),
        dict(
            kc_l=kl1[:n_sub], kc_r=kr1[:n_sub], dn4=d41[:n_sub],
            targets_per_key=[x[x < n_sub * 5] for x in t1],
            seed=7201, rng_seed=7201, training=False, visual_off=True, audio_off=True,
        ),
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
        assert np.array_equal(res_mix[5]["downs"][k], solo_clone["downs"][k])
    assert res_mix[2]["v_max_mv"] == solo_2["v_max_mv"]
    assert res_mix[3]["v_max_mv"] == solo_3["v_max_mv"]


def test_sram_causality_streaming_fallback_and_tdr_safety(v2_conns):
    """Verify strict causality, vram_preload vs streaming_fallback equivalence, and <0.5s TDR safety at B=64."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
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
    ln_iv = [
        np.array([[200, 600], [900, 1400]], dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
    ]
    cfg_t4 = {**DEFAULT_V2_UNIFIED_CFG, "g_lc10_dn_ns": 1.1, "g_lc10_vnc_sustain": 0.30}
    w5 = np.array([40.0, 80.0, 130.0, 180.0, 230.0])
    u6 = np.array([1.0, 0.8, 0.5, 0.2, -0.2, -0.6])

    gpu1 = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn)
    for regime in ("compartment_da", "global_da"):
        ep_a = dict(kc_l=kl_a, kc_r=kr_a, dn4=d4_a, targets_per_key=t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv)
        ep_b = dict(kc_l=kl_b, kc_r=kr_b, dn4=d4_b, targets_per_key=t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, cfg=cfg_t4, shaping_windows_5=w5, shaping_utility_6=u6, tonic4=ton4, ln_intervals_per_key=ln_iv)
        ga = gpu1.run_batch([ep_a])[0]
        gb = gpu1.run_batch([ep_b])[0]
        for k in range(4):
            assert np.array_equal(ga["downs"][k][ga["downs"][k] <= t_cut_ms], gb["downs"][k][gb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ga["ups"][k][ga["ups"][k] <= t_cut_ms], gb["ups"][k][gb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ga["v_min_mv"] <= ga["v_max_mv"] <= E_EXC_MV

    # Streaming fallback equivalence (chunk_frames=500, vram_budget_mb=0 forces streaming_fallback)
    ep_full = dict(kc_l=kl[:1200], kc_r=kr[:1200], dn4=d4[:1200], targets_per_key=[x[x <= 6000] for x in t_sg], seed=7201, rng_seed=7201, training=True)
    gpu_pre = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn, chunk_frames=500, vram_budget_mb=4096)
    gpu_str = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn, chunk_frames=500, vram_budget_mb=0)
    r_pre = gpu_pre.run_batch([dict(ep_full)])[0]
    r_str = gpu_str.run_batch([dict(ep_full)])[0]
    assert r_pre["vram_mode"] == "vram_preload"
    assert r_str["vram_mode"] == "streaming_fallback"
    for k in range(4):
        assert np.array_equal(r_pre["downs"][k], r_str["downs"][k])
        assert np.array_equal(r_pre["ups"][k], r_str["ups"][k])
    for wp, ws in zip(r_pre["state"], r_str["state"]):
        assert np.array_equal(wp, ws)

    # TDR safety at B=64 on full 2000-frame chunk
    gpu64 = Level5V2CudaSRAM(64, connectomes=conns, fast_conn=fconn, chunk_frames=2000)
    ep_2k = dict(kc_l=kl[:2000], kc_r=kr[:2000], dn4=d4[:2000], targets_per_key=[x[x <= 10000] for x in t_sg], seed=7201, rng_seed=7201, training=True)
    gpu64.compile_and_warmup(max_frames=2000, max_targets=1024)
    _ = gpu64.run_batch([dict(ep_2k) for _ in range(64)])
    r64 = gpu64.run_batch([dict(ep_2k) for _ in range(64)])[0]
    assert r64["max_chunk_replay_s"] < 0.5


def test_flyvis_amp_benchmark_smoke(v2_conns):
    """Verify FlyVis fp32/bfloat16/float16 benchmark function executes cleanly and preserves valid signals."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    conns, fconn = v2_conns
    res = benchmark_flyvis_amp_gpu("runs/osu-user-maps/pool/04_cc_omega.osu", max_frames=512, connectomes=conns, fast_conn=fconn)
    assert res["frames"] == 512
    for mode in ("fp32", "bfloat16", "float16"):
        m = res["modes"][mode]
        assert m["wall_s"] > 0.0
        assert m["s_per_60s_chart"] > 0.0
        assert np.isfinite(m["closed_loop_lazer_acc"])
        assert m["kc_l_pearson_r"] > 0.95
        assert m["kc_r_pearson_r"] > 0.95
        assert m["dn4_pearson_r"] > 0.95


def test_archived_results_integrity():
    """Verify archived benchmark, 6-seed parity, and FlyVis AMP results under results/level5-v2-cuda-sram-001."""
    summary_path = RESULTS_DIR / "summary.json"
    study_path = RESULTS_DIR / "study.json"
    readme_path = RESULTS_DIR / "README.md"
    if not summary_path.exists():
        pytest.skip("Archived benchmark results not yet generated")
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads(study_path.read_text(encoding="utf8"))
    assert summary["study"] == "level5-v2-cuda-sram-001"
    assert study["study"] == "level5-v2-cuda-sram-001"
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["tdr_safety"]["max_replay_b64_s"] < 0.5
    assert "Benchmark" in readme_path.read_text(encoding="utf8") or "level5-v2-cuda-sram-001" in readme_path.read_text(encoding="utf8")
