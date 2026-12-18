import json
import math
from pathlib import Path

import numpy as np
import pytest

from synapses.clearance import LAMBDA
from synapses.fast_tag_trace import (
    ALL_GATES_MS,
    DT,
    OUT,
    TAU_CAPS_S,
    TAU_TAGS_MS,
    action_gate,
    causal_onset_drive,
    clearance_filter,
    da_train_580ms,
    evaluate_peaks,
    fast_eligibility_tag,
    make_da_waveform,
    run as run_study,
    simulate_plasticity,
    slow_capture_trace,
    verify_slow_da,
)


def test_exponential_decay_tau_tag_tau_cap_and_clearance():
    # Exact impulse exponential decay for fast tag (50, 75, 100 ms)
    n = 100
    u = np.zeros((n, 2), dtype=np.float64)
    u[10, 0] = 1.0
    for tau_ms in TAU_TAGS_MS:
        tau_s = tau_ms / 1000.0
        e = fast_eligibility_tag(u, tau_s)
        q = math.exp(-DT / tau_s)
        expected = (1.0 - q) * np.power(q, np.arange(n - 10))
        np.testing.assert_allclose(e[:10, 0], 0.0, atol=1e-15)
        np.testing.assert_allclose(e[10:, 0], expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(e[:, 1], 0.0, atol=1e-15)

    # Exact exponential decay for slow capture trace (1, 2, 5 s) after gate closes
    gate = action_gate(100, 50, n_frames=400)
    e_const = np.ones((400, 1), dtype=np.float64)
    for tau_cap in TAU_CAPS_S:
        et = slow_capture_trace(e_const, gate, tau_cap)
        q_cap = math.exp(-DT / tau_cap)
        # Gate active on frames [20, 30); pure decay from frame 30 onward
        np.testing.assert_allclose(et[:20, 0], 0.0, atol=1e-15)
        ratios = et[30:, 0] / et[29:-1, 0]
        np.testing.assert_allclose(ratios, q_cap, rtol=1e-12, atol=1e-14)

    # Exact 200 Hz heel clearance decay exp(-0.005 * LAMBDA)
    pulse = np.zeros(400, dtype=np.float64)
    pulse[20] = 1.0
    cleared = clearance_filter(pulse)
    q_da = math.exp(-DT * LAMBDA)
    np.testing.assert_allclose(
        cleared[20:], (1.0 - q_da) * np.power(q_da, np.arange(400 - 20)), rtol=1e-12, atol=1e-14
    )


def test_slow_da_verification_no_5ms_shortcut():
    train = da_train_580ms(1000)
    active = np.flatnonzero(train > 0)
    assert len(active) == 100  # 5 * 100 ms = 500 ms active
    assert (active[-1] - active[0] + 1) * 5 == 580  # 580 ms span
    assert np.sum(train > 0) > 1  # never a single 5 ms pulse

    cleared = make_da_waveform("clearance_filtered", 1000)
    assert np.sum(cleared >= 0.5 * cleared.max()) * 5 >= 580
    meta = verify_slow_da()
    assert meta["slow_da_verified"] is True
    assert meta["uses_5ms_da_pulse"] is False
    assert meta["train_span_ms"] == 580


def test_strict_causality_future_x_and_da_cannot_affect_past():
    rng = np.random.default_rng(7)
    n, k = 500, 6
    x1 = rng.random((n, k))
    x2 = x1.copy()
    cutoff = 240
    x2[cutoff:] = rng.random((n - cutoff, k)) * 3.0

    da1 = make_da_waveform("clearance_filtered", 900, n_frames=n)
    da2 = da1.copy()
    da2[cutoff:] += 5.0

    gate = action_gate(900, 100, n_frames=n)

    for kc_mode in ("raw", "causal_onset"):
        # Causal onset drive invariance
        if kc_mode == "causal_onset":
            u1 = causal_onset_drive(x1)
            u2 = causal_onset_drive(x2)
            np.testing.assert_array_equal(u1[:cutoff], u2[:cutoff])

        # Fast tag invariance
        e1 = fast_eligibility_tag(x1, 0.05)
        e2 = fast_eligibility_tag(x2, 0.05)
        np.testing.assert_array_equal(e1[:cutoff], e2[:cutoff])

        # Slow capture invariance
        et1 = slow_capture_trace(e1, gate, 2.0)
        et2 = slow_capture_trace(e2, gate, 2.0)
        np.testing.assert_array_equal(et1[:cutoff], et2[:cutoff])

        # Contrast A weight history invariance
        _, hist_a1 = simulate_plasticity(
            x1, da1, 0.025, 0.05, kc_mode=kc_mode, return_history=True
        )
        _, hist_a2 = simulate_plasticity(
            x2, da2, 0.025, 0.05, kc_mode=kc_mode, return_history=True
        )
        np.testing.assert_array_equal(hist_a1[: cutoff + 1], hist_a2[: cutoff + 1])

        # Contrast B weight history invariance
        _, hist_b1 = simulate_plasticity(
            x1, da1, 0.025, 0.05, tau_cap_s=2.0, gate=gate, kc_mode=kc_mode, return_history=True
        )
        _, hist_b2 = simulate_plasticity(
            x2, da2, 0.025, 0.05, tau_cap_s=2.0, gate=gate, kc_mode=kc_mode, return_history=True
        )
        np.testing.assert_array_equal(hist_b1[: cutoff + 1], hist_b2[: cutoff + 1])


def test_unstimulated_synapses_and_zero_da_invariance():
    rng = np.random.default_rng(11)
    n, k = 600, 5
    x = rng.random((n, k))
    x[:, 1] = 0.0  # synapse 1 unstimulated
    x[:, 3] = 0.0  # synapse 3 unstimulated
    da = make_da_waveform("train_580ms", 1200, n_frames=n)
    gate = action_gate(1000, 100, n_frames=n)

    for kc_mode in ("raw", "causal_onset"):
        w_b = simulate_plasticity(x, da, 0.025, 0.05, tau_cap_s=2.0, gate=gate, kc_mode=kc_mode)
        assert w_b[1] == 0.025
        assert w_b[3] == 0.025
        assert np.all((w_b >= 0.0) & (w_b <= 0.05))
        assert w_b[0] < 0.025

        # Zero DA produces zero weight change
        w_no_da = simulate_plasticity(
            x, np.zeros(n), 0.025, 0.05, tau_cap_s=2.0, gate=gate, kc_mode=kc_mode
        )
        np.testing.assert_array_equal(w_no_da, 0.025)


def test_causal_onset_suppresses_constant_background():
    n, k = 600, 3
    x = np.full((n, k), 0.2, dtype=np.float64)
    u = causal_onset_drive(x, tau_hp_s=0.25)
    # Decays monotonically toward zero on constant input
    assert u[0, 0] > 0.0
    assert u[180, 0] < 0.01  # well suppressed by 900 ms
    assert u[399, 0] < 1e-3


def test_peak_tie_non_uniqueness_and_ordering_detection():
    # Clean strictly monotonic 900 < 1000 < 1100 ms
    curves = np.zeros((3, 400), dtype=np.float64)
    curves[0, 179] = 1.0  # 900 ms
    curves[1, 199] = 1.0  # 1000 ms
    curves[2, 219] = 1.0  # 1100 ms
    res = evaluate_peaks(curves)
    assert res["t_peaks_ms"] == [900, 1000, 1100]
    assert res["ordered"] is True
    assert res["peak_errors_ms"] == [0, 0, 0]

    # Exact tie in shift 1 rejects peak uniqueness
    tied = curves.copy()
    tied[1, 200] = 1.0
    res_tied = evaluate_peaks(tied)
    assert res_tied["t_peaks_ms"][1] == -1
    assert res_tied["tie_counts"][1] == 2
    assert res_tied["unique"][1] is False
    assert res_tied["ordered"] is False

    # Near-tie within EPS rejects peak uniqueness
    near_tied = curves.copy()
    near_tied[0, 180] = 1.0 - 5e-13
    res_near = evaluate_peaks(near_tied)
    assert res_near["unique"][0] is False
    assert res_near["ordered"] is False

    # Same peak frame (no >= 5 ms shift) fails ordering
    same_peak = curves.copy()
    same_peak[2] = same_peak[1]
    assert evaluate_peaks(same_peak)["ordered"] is False

    # Zero/negative curve fails positive peak check
    nonpos = curves.copy()
    nonpos[0] = -1.0
    res_nonpos = evaluate_peaks(nonpos)
    assert res_nonpos["t_peaks_ms"][0] == -1
    assert res_nonpos["ordered"] is False


def test_action_gate_and_verify_saved_outputs():
    assert set(ALL_GATES_MS) == {5, 50, 100}
    g = action_gate(900, 100, n_frames=400)
    assert g.sum() == 20
    assert np.all(g[180:200] == 1.0)
    assert np.all(g[:180] == 0.0) and np.all(g[200:] == 0.0)

    if not (OUT / "summary.json").exists():
        pytest.skip("results/fast-tag-001/ not yet generated")
    report = run_study(OUT, verify=True)
    assert report["slow_da_verification"]["slow_da_verified"] is True
    assert report["gates"]["raw_kc_all_18_raw_replay"] is True
    assert report["gates"]["causal_onset_all_18_both"] is True
    saved = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert saved["gates"] == report["gates"]
