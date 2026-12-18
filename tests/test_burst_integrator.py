import json
from pathlib import Path

import numpy as np
import pytest

from synapses.burst_integrator import (
    CALIBRATION_MODES,
    NONLINEARITIES,
    OUT,
    TAU_CA_GRID,
    apply_nonlinearity,
    calcium_trace,
    calibrate_threshold,
    decompose_drift,
    evaluate_config,
    future_continuous,
    lofo_thresholds,
    probe_continuous,
)
from synapses.clearance import DT, LAMBDA, TAU, constants, run as clearance_run
from synapses.clearance_study import sources
from synapses.olfactory import probe as olfactory_probe, target
from synapses.tonic import recovery
from synapses.tonic_study import rest_trials


def test_causal_prefix_invariance():
    base_events = [12, 45, 48, 250, 900]
    future_modified = [12, 45, 48, 250, 900, 1200, 1205, 1210, 1500]
    cutoff = 1200
    for tau in TAU_CA_GRID:
        ca_base = calcium_trace(base_events, 2000, tau, initial_rate_hz=11.5)
        ca_fut = calcium_trace(future_modified, 2000, tau, initial_rate_hz=11.5)
        np.testing.assert_array_equal(ca_base[:cutoff], ca_fut[:cutoff])
        for nl in NONLINEARITIES:
            r_base = apply_nonlinearity(ca_base, 3.5, nl, tau)
            r_fut = apply_nonlinearity(ca_fut, 3.5, nl, tau)
            np.testing.assert_array_equal(r_base[:cutoff], r_fut[:cutoff])


def test_exact_exponential_decay_between_spikes():
    tau = 0.200
    ca = calcium_trace([100, 105], 500, tau, initial_rate_hz=10.0)
    q = np.exp(-DT / tau)
    # Before first spike at t=100: pure exponential decay from C_a(0) = r0 * tau
    expected_99 = (10.0 * tau) * (q ** 100)
    np.testing.assert_allclose(ca[99], expected_99, atol=1e-13, rtol=0)
    # At spike t=100
    expected_100 = expected_99 * q + 1.0
    np.testing.assert_allclose(ca[100], expected_100, atol=1e-13, rtol=0)
    # Pure decay after second spike at t=105
    for dt_ms in (1, 10, 50, 200):
        np.testing.assert_allclose(
            ca[105 + dt_ms],
            ca[105] * np.exp(-dt_ms * DT / tau),
            atol=1e-13,
            rtol=0,
        )


def test_continuous_probe_matches_discrete_spike_reference():
    first = np.array([5, 703, 1111, 4150, 4999, 6000, 8900], dtype=np.int64)
    later = np.arange(0, 5000, 75, dtype=np.int64)
    cue = np.zeros((3000, 1), dtype=np.float64)
    cue[:1000] = 1.0

    # Equivalent continuous release rate (in Hz) that integrates to 1.0 per spike bin
    r_first_hz = np.bincount(first, minlength=10000).astype(np.float64) / DT
    r_later_hz = np.bincount(later, minlength=5000).astype(np.float64) / DT
    fut_cont = future_continuous(r_later_hz, 5.0, 13.0)
    ref = olfactory_probe(first, 4000, 10000, 10.0, np.array([fut_cont]))
    got = probe_continuous(r_first_hz, 4000, 10000, 10.0, np.array([fut_cont]), cue, constants())
    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)

    # Also verify against full 15 s clearance_run + 295 s recovery
    cue_full = np.zeros((2200, 1), dtype=np.float64)
    cue_full[:1000] = 1.0
    _, c, w = clearance_run(cue_full, np.r_[first, 10000 + later], 4000, 10.0, 15000, True)
    final, _ = recovery(w[-1, :2], w[-1, 2], c[-1, 0], 13.0, 295.0)
    np.testing.assert_allclose(final[1, 0], got[-1], atol=1e-9)


def test_lofo_split_zero_leakage():
    rng = np.random.default_rng(42)
    rest_ca = rng.uniform(0.0, 5.0, size=(20, 8, 200))
    corrupted = rest_ca.copy()
    held_out_fly = 7
    corrupted[held_out_fly] = 999.0

    for mode in CALIBRATION_MODES:
        th_clean, _ = lofo_thresholds(rest_ca, mode)
        th_corrupt, _ = lofo_thresholds(corrupted, mode)
        # Held-out fold threshold must be bit-for-bit invariant to held-out fly data
        assert th_clean[held_out_fly] == th_corrupt[held_out_fly]
        # Other folds see the corrupted fly (especially train_max)
        if mode == "train_max":
            assert th_corrupt[0] == 999.0 and th_clean[0] < 5.0


def test_feeding_pause_collapse_edge_case():
    tau = 0.200
    # Synthetic 16 Hz pre-feeding vs 8 Hz feeding (spaced spikes, no high bursts)
    pre_spikes = np.arange(30, 5000, 62)   # ~16.1 Hz
    feed_spikes = np.arange(5050, 10000, 125)  # ~8.0 Hz
    events = np.r_[pre_spikes, feed_spikes]
    ca = calcium_trace(events, 15000, tau, initial_rate_hz=16.0)

    # Unfiltered (theta=0) preserves negative shift cleanly
    r_unfilt = apply_nonlinearity(ca, 0.0, "deadzone_relu", tau)
    delta_unfilt = float(r_unfilt[5000:10000].mean() - r_unfilt[:5000].mean())
    assert delta_unfilt < -5.0

    # High dead-zone threshold calibrated above resting bursts collapses both windows to 0
    theta_high = float(ca.max()) + 1.0
    for kind in ("deadzone_relu", "deadzone_indicator"):
        r_thresh = apply_nonlinearity(ca, theta_high, kind, tau)
        assert float(r_thresh[:5000].mean()) == 0.0
        assert float(r_thresh[5000:10000].mean()) == 0.0
        assert float(r_thresh[5000:10000].mean() - r_thresh[:5000].mean()) == 0.0


def test_drift_decomposition_exact_partition():
    rng = np.random.default_rng(7)
    rest = rng.normal(0.0, 0.01, size=(160, 3, 169))
    drift = decompose_drift(rest, ref_shocks=1.0, ref_shock4=2.0)
    g = drift["groups"]
    assert g["matched"]["count"] == 160
    assert g["constant"]["count"] == 320
    assert g["same_fly"]["count"] == 1280
    assert g["within_fly"]["count"] == 1440
    assert g["cross_fly"]["count"] == 24320
    assert g["endpoints"]["count"] == 640
    assert g["all"]["count"] == 26720
    assert g["matched"]["count"] + g["same_fly"]["count"] == g["within_fly"]["count"]
    assert (
        g["matched"]["count"]
        + g["constant"]["count"]
        + g["same_fly"]["count"]
        + g["cross_fly"]["count"]
        + g["endpoints"]["count"]
        == 26720
    )


def test_saved_artifacts_match_recomputation():
    for fname in ("study.json", "states.npz", "summary.json", "README.md"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_configurations"] == 96
    assert summary["promote"] is False
    assert summary["overall_passed"] is False
    assert summary["gate_pass_counts"]["all_gates_passed"] == 0

    # Recompute one featured configuration and verify exact agreement with saved states & summary
    key = "tau200_train_max_deadzone_relu_constant"
    g, raw_rates, _ = sources()
    blocks, raw_other = rest_trials(g)
    mbon_obs = target(g)[:, 2]
    cue = np.zeros((3000, 1), dtype=np.float64)
    cue[:1000] = 1.0
    res, arrs = evaluate_config(
        g,
        blocks,
        raw_other,
        raw_rates,
        mbon_obs,
        0.200,
        "train_max",
        "deadzone_relu",
        "constant",
        cue,
        constants(),
    )
    saved_cfg = summary["configurations"][key]
    assert res["lofo_separation"] == saved_cfg["lofo_separation"]
    assert res["correct_sign"] == saved_cfg["correct_sign"]
    assert res["feeding_pause"]["negative_flies"] == saved_cfg["feeding_pause"]["negative_flies"]
    with np.load(OUT / "states.npz") as z:
        for ak, av in arrs.items():
            np.testing.assert_allclose(z[f"{key}__{ak}"], av, atol=1e-10, rtol=1e-10)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        calcium_trace([10, 10], 100, 0.2)
    with pytest.raises(ValueError):
        calcium_trace([100], 100, 0.2)
    with pytest.raises(ValueError):
        calcium_trace([5], 100, -0.1)
    with pytest.raises(ValueError):
        apply_nonlinearity([1.0], -1.0, "deadzone_relu", 0.2)
    with pytest.raises(ValueError):
        apply_nonlinearity([1.0], 1.0, "unknown", 0.2)
    with pytest.raises(ValueError):
        calibrate_threshold(np.zeros((20, 8, 10)), "unknown")
