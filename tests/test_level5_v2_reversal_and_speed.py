"""Tests for Level 5 v2 Mid-Life Reversal Learning & Speed-Scaling Bottleneck Suite."""
from __future__ import annotations

import json

import numpy as np
import pytest

from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.bio_lanes_study import score_four_keys
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_reversal_and_speed import (
    DEV_SEEDS,
    MAX_CPU_WORKERS,
    OUT,
    REVERSAL_CONDITIONS,
    REVERSAL_PASSES,
    REVERSAL_PERM,
    SPEEDS,
    compute_dn_fidelity_metrics,
    compute_fusion_and_hold_metrics,
    compute_perseveration_metrics,
    eval_speed_scaling_one_seed,
    make_speed_scaled_song_inputs,
    permute_targets,
    resample_stream_causal,
    run_v2_episode_with_dn,
    score_four_keys_general,
)
from synapses.level5_v2_unified import DEFAULT_V2_UNIFIED_CFG, load_v2_connectomes, run_v2_unified_episode
from synapses.manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)


def test_runner_bit_exact_vs_level5_v2_unified():
    """Verify `run_v2_episode_with_dn` is bit-identical to `run_v2_unified_episode` and captures 1 ms DN spikes."""
    conns = load_v2_connectomes()
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    kl_s = np.asarray(kl[:n_sub], dtype=np.float64)
    kr_s = np.asarray(kr[:n_sub], dtype=np.float64)
    d4_s = np.asarray(d4[:n_sub], dtype=np.float64)
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    ref = run_v2_unified_episode(
        kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=777, training=True,
        cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=conns, embodied=False, step_mode="5ms",
    )
    got = run_v2_episode_with_dn(
        kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=777, training=True,
        cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=conns, capture_dn=True,
    )
    for k in range(4):
        assert np.array_equal(ref["downs"][k], got["downs"][k])
        assert np.array_equal(ref["ups"][k], got["ups"][k])
    for a, b in zip(ref["state"], got["state"]):
        assert np.array_equal(a, b)
    assert ref["dn_hz"] == got["dn_hz"]
    assert got["dn_spikes_1ms"].shape == (n_sub * 5, 4)
    for k in range(4):
        assert np.isclose(got["dn_spikes_1ms"][:, k].sum() / (n_sub * 0.005), got["dn_hz"][k], atol=1e-6)
    assert E_K_MV <= got["v_min_mv"] <= got["v_max_mv"] <= E_EXC_MV


def test_permutation_scoring_and_perseveration_metrics():
    """Verify generalized scorer matches `score_four_keys` (`normal` & `rotate=True`) and perseveration logic."""
    _kl, _kr, _d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    # Synthetic perfect taps on the OLD mapping
    downs_old = [t.copy() for t in t_sg]
    t_new = permute_targets(t_sg, REVERSAL_PERM)

    ref_old = score_four_keys(7201, "song", downs_old, t_sg, rotate=False)
    ref_rot = score_four_keys(7201, "song", downs_old, t_sg, rotate=True)

    got_old = score_four_keys_general(7201, "song", downs_old, t_sg, key_perm=(0, 1, 2, 3), speed=1.0, window_mode="fixed_ms")
    got_new = score_four_keys_general(7201, "song", downs_old, t_new, key_perm=REVERSAL_PERM, speed=1.0, window_mode="fixed_ms")

    assert np.isclose(got_old["lazer_acc"], ref_old["lazer_acc"], atol=1e-9)
    assert np.isclose(got_old["exact_keys"], ref_old["exact_keys"], atol=1e-9)
    assert np.isclose(got_new["lazer_acc"], ref_rot["lazer_acc"], atol=1e-9)
    assert np.isclose(got_new["exact_keys"], ref_rot["exact_keys"], atol=1e-9)

    persev_old_brain = compute_perseveration_metrics(7201, "song", downs_old, t_sg, t_new, perm=REVERSAL_PERM)
    assert persev_old_brain["old_mapping_acc"] == 1.0
    assert persev_old_brain["old_key_hit_rate"] == 1.0
    assert persev_old_brain["strict_perseveration_rate"] > 0.75
    assert persev_old_brain["new_minus_old_acc"] < -0.5

    # Synthetic perfect taps on the NEW mapping
    downs_new = [t.copy() for t in t_new]
    persev_new_brain = compute_perseveration_metrics(7201, "song", downs_new, t_sg, t_new, perm=REVERSAL_PERM)
    assert persev_new_brain["new_mapping_acc"] == 1.0
    assert persev_new_brain["new_mapping_exact_keys"] == 1.0
    assert persev_new_brain["strict_perseveration_rate"] == 0.0
    assert persev_new_brain["new_minus_old_acc"] > 0.5


def test_speed_resampling_and_fusion_metrics():
    """Verify causal resampling at 1.0x/3.0x and tetanic fusion / DN fidelity metrics."""
    inp1 = make_speed_scaled_song_inputs(7201, 1.0)
    kl_orig, _, _, t_orig, _, _ = load_any_bilateral_stream(7201, "song")
    assert np.array_equal(inp1["kl"], np.asarray(kl_orig, dtype=np.float64))

    inp3 = make_speed_scaled_song_inputs(7201, 3.0)
    assert inp3["n_frames"] == int(np.ceil(len(kl_orig) / 3.0))
    for k in range(4):
        assert np.allclose(inp3["targets_scaled"][k], t_orig[k] / 3.0)
        assert float(inp3["targets_scaled"][k][-1]) < inp3["dur_s"] * 1000.0

    # Synthetic tetanic fusion: two targets 170 ms apart covered by one 220 ms hold
    downs = [np.array([100, 500], dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)]
    ups = [np.array([320, 540], dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)]
    targets = [np.array([100.0, 270.0, 500.0]), np.empty(0), np.empty(0), np.empty(0)]
    fus = compute_fusion_and_hold_metrics(downs, ups, targets)
    assert np.isclose(fus["fused_press_rate"], 0.5)
    assert np.isclose(fus["multi_target_fusion_rate"], 1.0 / 3.0)
    assert np.isclose(fus["mean_hold_ms"], 130.0)

    # Synthetic DN spikes covering 100% of targets
    dn_sp = np.zeros((1000, 4), dtype=np.int8)
    dn_sp[259, 0] = 1
    dn_fid = compute_dn_fidelity_metrics(dn_sp, [np.array([300.0]), np.empty(0), np.empty(0), np.empty(0)], 1.0)
    assert dn_fid["dn_target_coverage"] == 1.0
    assert dn_fid["dn_on_window_frac"] == 1.0


def test_live_3layer_speed_scaling_smoke():
    """Smoke-test all 3 motor layers (`COBA-20`, `MANC-1394 1D`, `MANC-1394 3D MuJoCo`) at 1.0x & 2.5x."""
    conns = load_v2_connectomes()
    manc_conn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(manc_conn, MANC_VNC_PARAMS)

    # Quick practice-trained brain on Seed 7201
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(7201, "practice")
    pr = run_v2_episode_with_dn(
        kl_pr, kr_pr, d4_pr, t_pr, seed=7201, rng_seed=720130,
        training=True, cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=conns,
    )
    res = eval_speed_scaling_one_seed(
        7201, pr["state"], speeds=(1.0, 2.5), connectomes=conns, manc_conn=manc_conn, ro_sel=ro_sel,
    )
    for lkey in ("coba_20_1d", "manc_1394_1d", "manc_1394_mujoco_3d_tethered", "manc_1394_mujoco_3d_compliant"):
        assert "1.00x" in res["layers"][lkey]
        assert "2.50x" in res["layers"][lkey]
        assert res["layers"][lkey]["1.00x"]["lazer_acc_fixed"] > 0.20
    assert res["layers"]["manc_1394_mujoco_3d_tethered"]["1.00x"]["peak_contact_n"] > 5.0
    assert res["layers"]["manc_1394_mujoco_3d_compliant"]["1.00x"]["thorax_tilt_deg"] > 0.5


def test_archived_stress_study_integrity():
    """Verify `results/level5-v2-stress-001/summary.json` schema, 3-seed coverage, and budget invariants."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("summary.json not yet generated")
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["study"] == "level5-v2-stress-001"
    assert s["seeds"] == list(DEV_SEEDS)
    assert s["max_workers"] <= MAX_CPU_WORKERS

    rev = s["experiment_1_reversal"]
    assert rev["permutation"] == list(REVERSAL_PERM)
    assert rev["passes"] == list(REVERSAL_PASSES)
    for cond_name, _ in REVERSAL_CONDITIONS:
        assert cond_name in rev["mean_3seed"]
        for seed in DEV_SEEDS:
            row = rev["per_seed"][cond_name][str(seed)]
            assert row["phase_a"]["singles"]["lazer_acc"] > 0.15
            assert "pass_0_post_remap" in row["reversal_passes"]
            for p in REVERSAL_PASSES:
                assert f"pass_{p}" in row["reversal_passes"]

    spd = s["experiment_2_speed_scaling"]
    assert spd["speeds"] == list(SPEEDS)
    for lkey in ("coba_20_1d", "manc_1394_1d", "manc_1394_mujoco_3d_tethered"):
        for sp in SPEEDS:
            r = spd["layers_mean"][lkey][f"{sp:.2f}x"]
            assert 0.0 <= r["lazer_acc_fixed"] <= 1.0
            assert 0.0 <= r["lazer_acc_scaled"] <= 1.0
            assert r["effective_nps_fixed"] >= 0.0
    assert "1.00x" in spd["compliant_7201"] and "3.00x" in spd["compliant_7201"]
