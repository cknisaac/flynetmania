"""Tests for Step 4 opponent two-compartment (PAM + PPL1) credit assignment."""
import json
from pathlib import Path

import numpy as np
import pytest

from behavior.core import BIAS
from behavior.records import replay_score, verify_events
from behavior.screens import cues
from synapses.opponent_credit import (
    OUT,
    play_opponent,
    score_episode,
    verify_saved,
)


def _synthetic_stream(seed=7, n_trials=400):
    _, _, targets, labels = cues(seed)
    targets = targets[:n_trials]
    labels = labels[:n_trials]
    n_frames = int(targets[-1] // 5 + 130)
    x = np.zeros((n_frames, 8), dtype=np.float32)
    for t, lab in zip(targets, labels):
        f0 = int(t // 5)
        x[f0 : f0 + 60, int(lab)] = 1.0
    return x, targets, labels


def test_actuator_timing_and_replay_score_agreement():
    x = np.zeros((200, 4), dtype=np.float32)
    x[10:70, 0] = 1.0
    draws = np.ones(len(x))
    # Force commands at f=10 (t=55), f=12 (ignored: refractory), f=24 (t=125)
    draws[10] = 0.0
    draws[12] = 0.0
    draws[24] = 0.0
    targets = np.array([50], dtype=np.int64)
    labels = np.array([0], dtype=np.int64)
    res = play_opponent(x, targets, labels, task=1, draws=draws, delay=25, rate=0.175)
    assert res["commands"].tolist() == [55, 125]
    assert res["down"].tolist() == [75, 145]
    assert res["up"].tolist() == [85, 155]
    assert np.all(np.diff(res["down"]) >= 70)
    verify_events(res, targets, labels, 1, latency=20, delay=25)
    np.testing.assert_array_equal(res["judgments"], replay_score(res["down"], targets, labels, 1, delay=25))


def test_frozen_arm_invariance_and_symmetric_baseline():
    x, targets, labels = _synthetic_stream(seed=91, n_trials=40)
    draws = np.random.default_rng(123).random(len(x))
    base = play_opponent(x, targets[:10], labels[:10], task=1, draws=draws, rate=0.0, delay=0, tau=100.0)
    alt = play_opponent(
        x,
        targets[:10],
        1 - labels[:10],
        task=1,
        draws=draws,
        rate=0.0,
        delay=150,
        tau=30.0,
        donor=np.ones(len(x)),
    )
    np.testing.assert_array_equal(base["commands"], alt["commands"])
    np.testing.assert_array_equal(base["down"], alt["down"])
    np.testing.assert_allclose(base["w_pos"], 0.5)
    np.testing.assert_allclose(base["w_neg"], 0.5)
    np.testing.assert_allclose(base["final"], 0.0)
    valid_p = base["prob"][base["prob"] >= 0.0]
    expected_p = 1.0 / (1.0 + np.exp(-BIAS))
    np.testing.assert_allclose(valid_p, expected_p, rtol=1e-6, atol=1e-6)


def test_yoked_pulse_identity_invariance():
    x, targets, labels = _synthetic_stream(seed=101, n_trials=40)
    targets = targets[:20]
    labels = labels[:20]
    draws = np.random.default_rng(404).random(len(x))
    donor = np.zeros(len(x))
    for t in targets:
        donor[int((t + 300) // 5) - 1] = 1.0

    r1 = play_opponent(x, targets, labels, task=1, draws=draws, donor=donor, rate=0.175)
    flipped_labels = 1 - labels
    r2 = play_opponent(x, targets, flipped_labels, task=1, draws=draws, donor=donor, rate=0.175)

    np.testing.assert_array_equal(r1["commands"], r2["commands"])
    np.testing.assert_array_equal(r1["down"], r2["down"])
    np.testing.assert_array_equal(r1["pulses"], r2["pulses"])
    np.testing.assert_array_equal(r1["w_pos"], r2["w_pos"])
    np.testing.assert_array_equal(r1["w_neg"], r2["w_neg"])
    np.testing.assert_array_equal(r2["judgments"], replay_score(r2["down"], targets, flipped_labels, 1, 0))


def test_strict_causality_no_future_leak():
    x, targets, labels = _synthetic_stream(seed=55, n_trials=30)
    targets = targets[:20]
    labels = labels[:20]
    draws = np.random.default_rng(999).random(len(x))
    split_trial = 10
    split_ms = int(targets[split_trial])
    split_frame = split_ms // 5

    x_mod = x.copy()
    x_mod[split_frame:] = 0.75
    labels_mod = labels.copy()
    labels_mod[split_trial:] = 1 - labels_mod[split_trial:]
    draws_mod = draws.copy()
    draws_mod[split_frame:] = 0.0

    r1 = play_opponent(x, targets, labels, task=1, draws=draws, rate=0.175, checkpoint_trials=np.arange(21))
    r2 = play_opponent(x_mod, targets, labels_mod, task=1, draws=draws_mod, rate=0.175, checkpoint_trials=np.arange(21))

    c1 = r1["commands"][r1["commands"] <= split_ms]
    c2 = r2["commands"][r2["commands"] <= split_ms]
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(r1["prob"][:split_frame], r2["prob"][:split_frame])
    np.testing.assert_array_equal(r1["pulses"][:split_frame], r2["pulses"][:split_frame])
    np.testing.assert_array_equal(r1["checkpoints"][: split_trial + 1], r2["checkpoints"][: split_trial + 1])


def test_opponent_signs_bounded_weights_and_prediction_error_attenuation():
    # Single-trial verification of PAM vs PPL1 directions on tap vs wait
    x = np.zeros((75, 2), dtype=np.float32)
    x[10:70, 0] = 1.0
    targets = np.array([50], dtype=np.int64)

    # Tap rewarded (PAM): w_pos increases, w_neg decreases -> final[0] > 0
    draws_tap = np.ones(len(x))
    draws_tap[20] = 0.0
    r_tap_pos = play_opponent(x, targets, np.array([0]), task=1, draws=draws_tap, rate=0.175)
    assert r_tap_pos["w_pos"][0] > 0.5 and r_tap_pos["w_neg"][0] < 0.5
    assert r_tap_pos["final"][0] > 0.0 and r_tap_pos["final"][1] == pytest.approx(0.0)

    # Tap punished (PPL1): w_pos decreases, w_neg increases -> final[0] < 0
    r_tap_neg = play_opponent(x, targets, np.array([1]), task=1, draws=draws_tap, rate=0.175)
    assert r_tap_neg["w_pos"][0] < 0.5 and r_tap_neg["w_neg"][0] > 0.5
    assert r_tap_neg["final"][0] < 0.0

    # Wait rewarded (PAM): w_neg increases, w_pos decreases -> final[0] < 0
    draws_wait = np.ones(len(x))
    r_wait_pos = play_opponent(x, targets, np.array([1]), task=1, draws=draws_wait, rate=0.175)
    assert r_wait_pos["w_neg"][0] > 0.5 and r_wait_pos["w_pos"][0] < 0.5
    assert r_wait_pos["final"][0] < 0.0

    # Boundedness under extreme repeated pulses
    donor_extreme = np.zeros(len(x))
    donor_extreme[30] = 10.0
    donor_extreme[60] = -10.0
    r_ext = play_opponent(x, targets, np.array([0]), task=1, draws=draws_tap, rate=1.0, w_max=1.0, donor=donor_extreme)
    assert np.all((r_ext["w_pos"] >= 0.0) & (r_ext["w_pos"] <= 1.0))
    assert np.all((r_ext["w_neg"] >= 0.0) & (r_ext["w_neg"] <= 1.0))

    # Attenuation under repeated expected reward (w_pos near w_max, w_neg near 0)
    r_sat = play_opponent(
        x,
        targets,
        np.array([0]),
        task=1,
        draws=draws_tap,
        rate=0.175,
        initial_pos=np.array([0.99, 0.5]),
        initial_neg=np.array([0.01, 0.5]),
    )
    assert abs(r_sat["final"][0] - 0.98) < abs(r_tap_pos["final"][0])


def test_synthetic_isolated_reversal():
    x, targets, labels = _synthetic_stream(seed=202, n_trials=400)
    res = play_opponent(x, targets, labels, task=1, seed=202 + 1400, tau=100.0, delay=0)
    scored = score_episode(res, labels)
    assert scored["phase_end"][0] >= 0.90
    assert scored["phase_end"][1] >= 0.90
    assert scored["w_min"] >= 0.0 and scored["w_max_observed"] <= 1.0


def test_saved_opponent_credit_artifacts_verified():
    assert (OUT / "study.json").exists()
    assert (OUT / "results.json").exists()
    assert (OUT / "episodes.npz").exists()
    assert (OUT / "README.md").exists()

    results = json.loads((OUT / "results.json").read_text(encoding="utf8"))
    assert results["primary_gate"] is True
    assert results["replication_gate"] is True
    assert results["summary"]["primary"]["100_0"]["passed_count"] == 3
    assert results["summary"]["replication"]["100_0"]["passed_count"] == 3
    assert verify_saved(OUT) is True
