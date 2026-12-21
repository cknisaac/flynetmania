"""Parity, Fast-Fail Gate, and Throughput/VRAM Benchmarks for Fast Trainer v3."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from synapses.level5_v2_cuda_sram import Level5V2CudaSRAM
from synapses.level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from synapses.level5_v2_fast_trainer import (
    Level5V2SharedStreamGPU,
    OsuGpuStreamBank,
    batch_rest_consolidation,
    fast_asym_l3_sustain,
    fast_causal_ema,
    fast_compute_dn4_eff,
    fast_compute_tonic4_eff,
    fast_mi1_on,
    verify_all_v2_gates_fast,
    verify_candidates_parallel,
)
from synapses.level5_v2_spaced_training import load_trained_weights_npz, rest_consolidation_step
from synapses.level5_v2_unified import load_v2_connectomes, verify_all_v2_gates
from synapses.osu_mania_fly_arena import parse_osu_4k, score_osu_4k, synthesize_chart_audio_1ms
from synapses.osu_mi1_bandpass_goal import (
    causal_ema,
    compute_dn4_eff,
    compute_mi1_on,
    compute_tonic4_eff,
)
from synapses.osu_sub10_miss_goal import (
    PRIOR_MI1_WEIGHTS_NPZ,
    SUB10_MISS_GOAL_CFG,
    compute_asym_l3_sustain,
)
from synapses.osu_user_pool_multispeed import ANCHOR_SPEEDS, load_cached_speed_stream
from synapses.osu_user_pool_trainer import POOL_DIR, STREAMS_S28_DIR


@pytest.fixture(scope="module")
def v2_conns():
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    return conns, fconn


@pytest.fixture(scope="module")
def omega_s28():
    ch = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    enc = load_cached_speed_stream(ch, "04_cc_omega", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
    aud = synthesize_chart_audio_1ms(
        ch, int(enc["frames"]) * 5, lead_in_ms=int(enc["lead_in_ms"]), seed=8203
    ).astype(np.float32)
    st_prior = load_trained_weights_npz(PRIOR_MI1_WEIGHTS_NPZ, seed=7201)
    return ch, enc, aud, st_prior


def test_numba_lamina_filters_parity_and_speed():
    ch7 = parse_osu_4k(POOL_DIR / "07_planet_shaper.osu")
    enc7 = load_cached_speed_stream(ch7, "07_planet_shaper", 28.0, streams_dir=STREAMS_S28_DIR, verify_sha=False)
    dn4 = enc7["dn4"]
    ton4 = enc7["tonic4"]
    assert dn4.shape[0] == 82847

    # Warm up JIT
    _ = fast_causal_ema(ton4[:128], 16.0)
    _ = fast_mi1_on(ton4[:128], 16.0)
    _ = fast_asym_l3_sustain(ton4[:128], 28.0, 6.5, 1.7, 10.0)
    _ = fast_compute_dn4_eff(dn4[:128], ton4[:128], 0.04, 0.104, 16.0)
    _ = fast_compute_tonic4_eff(ton4[:128], off_gain=1.2, tau_off_ms=20.0, asym=False)

    ref_ema = causal_ema(ton4, 16.0)
    got_ema = fast_causal_ema(ton4, 16.0)
    assert np.max(np.abs(got_ema - ref_ema)) < 1e-6

    ref_mi1 = compute_mi1_on(ton4, 16.0)
    t0 = time.perf_counter()
    got_mi1 = fast_mi1_on(ton4, 16.0)
    dt_mi1_ms = (time.perf_counter() - t0) * 1000.0
    assert np.max(np.abs(got_mi1 - ref_mi1)) < 1e-6

    ref_asym = compute_asym_l3_sustain(ton4, tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    t0 = time.perf_counter()
    got_asym = fast_asym_l3_sustain(ton4, tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    dt_asym_ms = (time.perf_counter() - t0) * 1000.0
    assert np.max(np.abs(got_asym - ref_asym)) < 1e-6

    ref_dn4_eff = compute_dn4_eff(dn4, ton4, 0.04, 0.104, tau_mi1_ms=16.0)
    t0 = time.perf_counter()
    got_dn4_eff = fast_compute_dn4_eff(dn4, ton4, 0.04, 0.104, tau_mi1_ms=16.0)
    dt_dn4_ms = (time.perf_counter() - t0) * 1000.0
    assert np.max(np.abs(got_dn4_eff - ref_dn4_eff)) < 1e-6

    ref_off = compute_tonic4_eff(ton4, off_gain=1.2, tau_off_ms=20.0)
    got_off = fast_compute_tonic4_eff(ton4, off_gain=1.2, tau_off_ms=20.0, asym=False)
    assert np.max(np.abs(got_off - ref_off)) < 1e-6

    print(
        f"\n  [Numba 82,847 frames] mi1_on={dt_mi1_ms:.2f}ms, asym_l3={dt_asym_ms:.2f}ms, dn4_eff={dt_dn4_ms:.2f}ms"
    )
    assert dt_mi1_ms < 5.0
    assert dt_asym_ms < 5.0
    assert dt_dn4_ms < 5.0


def test_batch_rest_consolidation_parity(v2_conns, omega_s28):
    conns, _fconn = v2_conns
    bconn, uconn, _dconn, _cconn = conns
    _ch, _enc, _aud, st_prior = omega_s28

    cfgs = [
        dict(SUB10_MISS_GOAL_CFG, homeo_rate=0.0010, ltm_anchor_rate=0.022),
        dict(SUB10_MISS_GOAL_CFG, homeo_rate=0.0012, ltm_anchor_rate=0.025),
        dict(SUB10_MISS_GOAL_CFG, homeo_rate=0.0014, ltm_anchor_rate=0.020),
        dict(SUB10_MISS_GOAL_CFG, homeo_rate=0.0011, ltm_anchor_rate=0.023),
    ]
    states = [st_prior for _ in range(4)]
    got_states = batch_rest_consolidation(states, bconn, uconn, cfgs, rest_s=120.0)
    for b in range(4):
        ref = rest_consolidation_step(states[b], bconn, uconn, cfgs[b], rest_s=120.0, is_global=False)
        for a_got, a_ref in zip(got_states[b], ref):
            assert np.max(np.abs(a_got - a_ref)) < 1e-12


def _assert_episode_parity(res_got: dict, res_ref: dict, chart, lead_ms: int, label: str) -> None:
    for k in range(4):
        assert np.array_equal(res_got["downs"][k], res_ref["downs"][k]), f"{label} downs[{k}] mismatch"
        assert np.array_equal(res_got["ups"][k], res_ref["ups"][k]), f"{label} ups[{k}] mismatch"
    sc_got = score_osu_4k(chart, res_got["downs"], res_got["ups"], lead_in_ms=lead_ms)
    sc_ref = score_osu_4k(chart, res_ref["downs"], res_ref["ups"], lead_in_ms=lead_ms)
    assert sc_got["combined_lazer_acc"] == sc_ref["combined_lazer_acc"], f"{label} acc mismatch"
    assert sc_got["exact_keys"] == sc_ref["exact_keys"], f"{label} exact_keys mismatch"
    assert sc_got["misses"] == sc_ref["misses"], f"{label} misses mismatch"
    for idx, (wg, wr) in enumerate(zip(res_got["state"], res_ref["state"])):
        max_diff = float(np.max(np.abs(wg - wr)))
        assert max_diff < 1e-6, f"{label} state[{idx}] max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_stream_gpu_parity_vs_cuda_sram(v2_conns, omega_s28):
    conns, fconn = v2_conns
    ch, enc, aud, st_prior = omega_s28
    lead = int(enc["lead_in_ms"])

    dn4_a = fast_compute_dn4_eff(enc["dn4"], enc["tonic4"], 0.04, 0.104, tau_mi1_ms=16.0)
    t4_a = fast_asym_l3_sustain(enc["tonic4"], tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    dn4_b = fast_compute_dn4_eff(enc["dn4"], enc["tonic4"], 0.06, 0.095, tau_mi1_ms=20.0)
    t4_b = fast_asym_l3_sustain(enc["tonic4"], tau_rise_ms=25.0, tau_fall_ms=6.0, off_gain=1.8, tau_off_ms=10.0)

    # 1. B=1 parity (training=True and training=False)
    ref1 = Level5V2CudaSRAM(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    shr1 = Level5V2SharedStreamGPU(1, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    for tr in (False, True):
        ep = dict(
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=dn4_a, tonic4=t4_a,
            targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
            aud_band=aud, seed=8203, rng_seed=9100 + int(tr),
            training=tr, init_state=st_prior, cfg=SUB10_MISS_GOAL_CFG,
        )
        r_ref = ref1.run_batch([ep])[0]
        r_shr = shr1.run_batch([ep])[0]
        _assert_episode_parity(r_shr, r_ref, ch, lead, f"B=1 training={tr}")

    # 2. B=8 parity: shared kc_aud + per-arm distinct (dn4, tonic4) AND fully shared
    ref8 = Level5V2CudaSRAM(8, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    shr8 = Level5V2SharedStreamGPU(8, connectomes=conns, fast_conn=fconn, chunk_frames=1000)
    for tr in (False, True):
        eps_per_arm = []
        eps_fully_shared = []
        for b in range(8):
            use_b = (b % 2) == 1
            cfg_b = dict(SUB10_MISS_GOAL_CFG, g_vis_dn_ns=0.68 if not use_b else 0.72)
            eps_per_arm.append(dict(
                kc_l=enc["kc_l"], kc_r=enc["kc_r"],
                dn4=dn4_b if use_b else dn4_a,
                tonic4=t4_b if use_b else t4_a,
                targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
                aud_band=aud, seed=8203, rng_seed=9200 + b + 100 * int(tr),
                training=tr, init_state=st_prior if b < 4 else None, cfg=cfg_b,
            ))
            eps_fully_shared.append(dict(
                kc_l=enc["kc_l"], kc_r=enc["kc_r"],
                dn4=dn4_a, tonic4=t4_a,
                targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
                aud_band=aud, seed=8203, rng_seed=9300 + b + 100 * int(tr),
                training=tr, init_state=st_prior if b < 4 else None, cfg=cfg_b,
            ))

        r_ref_pa = ref8.run_batch(eps_per_arm)
        r_shr_pa = shr8.run_batch(eps_per_arm)
        assert shr8.last_mode == "shared_kc_aud_vram"
        for b in range(8):
            _assert_episode_parity(r_shr_pa[b], r_ref_pa[b], ch, lead, f"B=8 shared_kc_aud arm={b} tr={tr}")

        r_ref_fs = ref8.run_batch(eps_fully_shared)
        r_shr_fs = shr8.run_batch(eps_fully_shared)
        assert shr8.last_mode == "shared_all_vram"
        for b in range(8):
            _assert_episode_parity(r_shr_fs[b], r_ref_fs[b], ch, lead, f"B=8 fully_shared arm={b} tr={tr}")


def test_verify_all_v2_gates_fast_parity_and_fast_fail(v2_conns):
    conns, _fconn = v2_conns

    # 1. Deliberately broken high-drive config must fast-fail in < 10 s
    broken_cfg = dict(SUB10_MISS_GOAL_CFG, g_dn0_base_ns=15.0, g_vis_dn_ns=15.0)
    rep_bad = verify_all_v2_gates_fast(broken_cfg, connectomes=conns, max_workers=6, fast_fail=True)
    assert rep_bad["all_gates_passed"] is False
    assert rep_bad["all_19_gates_passed"] is False
    assert rep_bad["fast_failed"] is True
    assert "v2_coupled_zero_spontaneous" in rep_bad["failed_gates"]
    assert rep_bad["wall_s"] < 10.0

    # 2. SUB10_MISS_GOAL_CFG must pass all 19/19 gates identically to verify_all_v2_gates
    rep_ok = verify_all_v2_gates_fast(SUB10_MISS_GOAL_CFG, connectomes=conns, max_workers=6, fast_fail=True)
    assert rep_ok["all_gates_passed"] is True
    assert len(rep_ok["gates"]) == 19
    assert all(rep_ok["gates"].values())

    t0 = time.perf_counter()
    rep_serial = verify_all_v2_gates(conns, SUB10_MISS_GOAL_CFG)
    serial_s = time.perf_counter() - t0
    assert rep_ok["gates"] == rep_serial["gates"]

    # 3. Batch screening via verify_candidates_parallel
    reps_batch = verify_candidates_parallel([broken_cfg, SUB10_MISS_GOAL_CFG], max_workers=6, fast_fail=True)
    assert len(reps_batch) == 2
    assert reps_batch[0]["all_gates_passed"] is False
    assert reps_batch[1]["all_gates_passed"] is True

    print(
        f"\n  [Gates Fast] broken_reject={rep_bad['wall_s']:.2f}s | "
        f"fast_19_pass={rep_ok['wall_s']:.2f}s vs serial={serial_s:.2f}s"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_throughput_and_vram_benchmark_07_planet_shaper(v2_conns):
    conns, fconn = v2_conns

    # Verify full 7x4 OsuGpuStreamBank VRAM footprint fits comfortably (< 2.2 GB of 10 GB)
    bank = OsuGpuStreamBank(
        pool_dir=POOL_DIR,
        speeds=ANCHOR_SPEEDS,
        verify_sha=False,
        preload_gpu=True,
        connectomes=conns,
        fast_conn=fconn,
        chunk_frames=1000,
    )
    bank_vram_mb = bank.vram_bytes / (1024.0 * 1024.0)
    assert bank_vram_mb < 2200.0

    enc7 = bank.pool_streams[("07_planet_shaper", 28.0)]
    nf = int(enc7["frames"])
    assert nf == 82847
    sim_s = nf * 0.005
    st_prior = load_trained_weights_npz(PRIOR_MI1_WEIGHTS_NPZ, seed=7201)

    dn4_eff = fast_compute_dn4_eff(enc7["dn4"], enc7["tonic4"], 0.04, 0.104, tau_mi1_ms=16.0)
    t4_eff = fast_asym_l3_sustain(enc7["tonic4"], tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    aud_np, _aud_gpu = bank.get_audio("07_planet_shaper")

    # Baseline non-shared Level5V2CudaSRAM at B=16, 32, 64
    baseline_timings = {}
    for B_base in (16, 32, 64):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_gpu = Level5V2CudaSRAM(B_base, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
        eps_base = [
            dict(
                kc_l=enc7["kc_l"], kc_r=enc7["kc_r"], dn4=dn4_eff, tonic4=t4_eff,
                targets_per_key=enc7["targets_per_key"], ln_intervals_per_key=enc7["ln_intervals_per_key"],
                aud_band=aud_np, seed=7207, rng_seed=7201 + b,
                training=True, init_state=st_prior, cfg=SUB10_MISS_GOAL_CFG,
            )
            for b in range(B_base)
        ]
        # Warmup CUDAGraph & buffers
        _ = base_gpu.run_batch(eps_base)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res_base = base_gpu.run_batch(eps_base)
        dt_base = time.perf_counter() - t0
        peak_mb_base = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        baseline_timings[B_base] = dict(
            wall_s=dt_base,
            x_rt=(B_base * sim_s) / dt_base,
            peak_mb=peak_mb_base,
            max_replay=max(r["max_chunk_replay_s"] for r in res_base),
            mode=base_gpu.last_mode,
        )
        del base_gpu
        torch.cuda.empty_cache()

    # Shared-stream benchmarks via OsuGpuStreamBank + Level5V2SharedStreamGPU for B = 16, 32, 64
    shared_rows = {}
    for B in (16, 32, 64):
        eng = bank.get_engine(B)
        eps_shr = [
            dict(
                rng_seed=7201 + b,
                training=True,
                init_state=st_prior,
                cfg=SUB10_MISS_GOAL_CFG,
            )
            for b in range(B)
        ]
        dn4_list = [dn4_eff] * B
        t4_list = [t4_eff] * B

        # Warmup CUDAGraph
        _ = bank.run_shared_batch(
            ("07_planet_shaper", 28.0),
            eps_shr,
            dn4_per_arm=dn4_list,
            tonic4_per_arm=t4_list,
            gpu=eng,
        )
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res_shr = bank.run_shared_batch(
            ("07_planet_shaper", 28.0),
            eps_shr,
            dn4_per_arm=dn4_list,
            tonic4_per_arm=t4_list,
            gpu=eng,
        )
        dt_shr = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        max_rep = max(r["max_chunk_replay_s"] for r in res_shr)
        x_rt = (B * sim_s) / dt_shr
        shared_rows[B] = dict(
            wall_s=dt_shr,
            x_rt=x_rt,
            peak_mb=peak_mb,
            max_replay=max_rep,
            mode=eng.last_mode,
        )
        assert max_rep < 0.5, f"B={B} max_chunk_replay_s={max_rep} exceeded 0.5s TDR limit!"
        assert eng.last_mode == "shared_kc_aud_vram"

    print(f"\n  [Bank 7x4 VRAM] {bank_vram_mb:.1f} MB resident")
    for B in (16, 32, 64):
        b_row = baseline_timings[B]
        print(
            f"  [Baseline B={B}] wall={b_row['wall_s']:.3f}s | {b_row['x_rt']:.1f}x RT | "
            f"peak_vram={b_row['peak_mb']:.1f}MB | max_replay={b_row['max_replay']:.4f}s | mode={b_row['mode']}"
        )
    for B in (16, 32, 64):
        s_row = shared_rows[B]
        spd_vs = (
            baseline_timings[B]["wall_s"] / s_row["wall_s"]
            if B in baseline_timings
            else float("nan")
        )
        print(
            f"  [Shared   B={B}] wall={s_row['wall_s']:.3f}s | {s_row['x_rt']:.1f}x RT | "
            f"peak_vram={s_row['peak_mb']:.1f}MB | max_replay={s_row['max_replay']:.4f}s | speedup={spd_vs:.2f}x"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_trainer_audit_regressions_gpu(v2_conns, omega_s28):
    """Verify P0-1, P0-2, P0-3, P0-5, and P1-7/P1-8 fixes in Level5V2SharedStreamGPU & Level5V2CudaSRAM."""
    conns, fconn = v2_conns
    ch, enc, aud, st_prior = omega_s28
    lead = int(enc["lead_in_ms"])

    nf = 800
    kl = enc["kc_l"][:nf]
    kr = enc["kc_r"][:nf]
    aud_sub = aud[: nf * 5]
    dn4_a = fast_compute_dn4_eff(enc["dn4"][:nf], enc["tonic4"][:nf], 0.04, 0.104, tau_mi1_ms=16.0)
    t4_a = fast_asym_l3_sustain(enc["tonic4"][:nf], tau_rise_ms=28.0, tau_fall_ms=6.5, off_gain=1.7, tau_off_ms=10.0)
    t4_b = (-0.5 * np.abs(t4_a)).astype(np.float32)  # strong L2 OFF snap negative tonic4
    cfg_ext = dict(SUB10_MISS_GOAL_CFG, g_l2_off_ext_ns=4.5)

    t_sub = [t[t <= nf * 5] for t in enc["targets_per_key"]]
    ln_sub = [iv[iv[:, 0] <= nf * 5] if len(iv) else iv for iv in enc["ln_intervals_per_key"]]

    # 1. P0-5: Level5V2CudaSRAM matches Level5V2SharedStreamGPU and CPU when g_l2_off_ext_ns > 0
    sram2 = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=500)
    shr2 = Level5V2SharedStreamGPU(2, connectomes=conns, fast_conn=fconn, chunk_frames=500)
    eps_p05 = [
        dict(
            kc_l=kl, kc_r=kr, dn4=dn4_a, tonic4=t4_a if b == 0 else t4_b,
            targets_per_key=t_sub, ln_intervals_per_key=ln_sub,
            aud_band=aud_sub, seed=8203, rng_seed=9400 + b,
            training=False, init_state=st_prior, cfg=cfg_ext,
        )
        for b in range(2)
    ]
    r_sram = sram2.run_batch(eps_p05)
    r_shr = shr2.run_batch(eps_p05)
    for b in range(2):
        for k in range(4):
            assert np.array_equal(r_sram[b]["downs"][k], r_shr[b]["downs"][k])
            assert np.array_equal(r_sram[b]["ups"][k], r_shr[b]["ups"][k])
    r_cpu0 = run_v2_fast_cpu(
        kl, kr, dn4_a, t_sub, seed=8203, rng_seed=9400, training=False,
        init_state=st_prior, cfg=cfg_ext, connectomes=conns, fast_conn=fconn,
        aud_band=aud_sub, tonic4=t4_a, ln_intervals_per_key=ln_sub,
    )
    assert r_sram[0]["vnc_spikes"] == r_shr[0]["vnc_spikes"]
    assert abs(r_sram[0]["v_min_mv"] - r_cpu0["v_min_mv"]) < 0.5

    # 2. P0-1: dn4_shared paired with tonic4_per_arm uploads tonic4_per_arm (no OOB, matches CudaSRAM)
    d_kl = torch.from_numpy(np.ascontiguousarray(kl)).to("cuda")
    d_kr = torch.from_numpy(np.ascontiguousarray(kr)).to("cuda")
    d_aud = torch.from_numpy(np.ascontiguousarray(aud_sub)).to("cuda")
    r_p01 = shr2.run_shared_gpu_tensors(
        eps_p05,
        d_kc_l=d_kl,
        d_kc_r=d_kr,
        d_aud=d_aud,
        n_frames=nf,
        dn4_shared=dn4_a,
        tonic4_per_arm=[t4_a, t4_b],
    )
    assert shr2.last_mode == "shared_kc_aud_vram"
    for b in range(2):
        for k in range(4):
            assert np.array_equal(r_p01[b]["downs"][k], r_sram[b]["downs"][k])
            assert np.array_equal(r_p01[b]["ups"][k], r_sram[b]["ups"][k])

    # 3. P0-2: Switching from shared_dn_tonic=True warmup to per-arm dn4 with tonic4_per_arm=None
    shr_sw = Level5V2SharedStreamGPU(2, connectomes=conns, fast_conn=fconn, chunk_frames=500)
    shr_sw.compile_and_warmup(max_frames=nf, max_targets=1024, shared_kc_aud=True, shared_dn_tonic=True)
    r_sw = shr_sw.run_shared_gpu_tensors(
        eps_p05,
        d_kc_l=d_kl,
        d_kc_r=d_kr,
        d_aud=d_aud,
        n_frames=nf,
        dn4_per_arm=[dn4_a, dn4_a],
        tonic4_per_arm=None,
    )
    assert len(r_sw) == 2

    # 4. P0-3: auto_share must NOT collapse overlapping time-shifted slices of the same backing array
    nf_s = 400
    t_sub_s = [t[t <= nf_s * 5] for t in enc["targets_per_key"]]
    eps_shift = [
        dict(
            kc_l=enc["kc_l"][0:nf_s], kc_r=enc["kc_r"][0:nf_s],
            dn4=dn4_a[0:nf_s], tonic4=t4_a[0:nf_s],
            targets_per_key=t_sub_s, ln_intervals_per_key=ln_sub,
            aud_band=aud[0 : nf_s * 5], seed=8203, rng_seed=9500,
            training=False, init_state=st_prior, cfg=SUB10_MISS_GOAL_CFG,
        ),
        dict(
            kc_l=enc["kc_l"][50 : 50 + nf_s], kc_r=enc["kc_r"][50 : 50 + nf_s],
            dn4=dn4_a[50 : 50 + nf_s], tonic4=t4_a[50 : 50 + nf_s],
            targets_per_key=t_sub_s, ln_intervals_per_key=ln_sub,
            aud_band=aud[250 : (50 + nf_s) * 5], seed=8203, rng_seed=9500,
            training=False, init_state=st_prior, cfg=SUB10_MISS_GOAL_CFG,
        ),
    ]
    r_shift_ref = sram2.run_batch(eps_shift)
    r_shift_got = shr2.run_batch(eps_shift, auto_share=True)
    for b in range(2):
        for k in range(4):
            assert np.array_equal(r_shift_got[b]["downs"][k], r_shift_ref[b]["downs"][k])
            assert np.array_equal(r_shift_got[b]["ups"][k], r_shift_ref[b]["ups"][k])

    # 5. P1-7 / P1-8: Non-contiguous GPU tensors match contiguous tensors cleanly
    d_kl_nc = d_kl.transpose(0, 1).contiguous().transpose(0, 1)
    assert not d_kl_nc.is_contiguous()
    r_nc = shr2.run_shared_batch(
        eps_p05,
        kc_l=d_kl_nc,
        kc_r=d_kr,
        aud_band=d_aud,
        dn4_shared=dn4_a,
        tonic4_per_arm=[t4_a, t4_b],
    )
    for b in range(2):
        for k in range(4):
            assert np.array_equal(r_nc[b]["downs"][k], r_sram[b]["downs"][k])
            assert np.array_equal(r_nc[b]["ups"][k], r_sram[b]["ups"][k])
