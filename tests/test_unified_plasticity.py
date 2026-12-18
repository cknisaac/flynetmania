"""Tests for the unified fly plasticity engine (Steps 2 + 3a + 3b + 4)."""
import json
from pathlib import Path
import numpy as np

from synapses.unified_plasticity import (
    OUT,
    main as unified_main,
    play_unified,
)


def test_unified_online_causality_and_bounds():
    rng = np.random.default_rng(42)
    n_frames, units = 2000, 16
    x1 = np.abs(rng.normal(0.0, 0.4, size=(n_frames, units)))
    x2 = x1.copy()
    x2[1000:] = np.abs(rng.normal(2.0, 0.5, size=(n_frames - 1000, units)))
    targets = np.array([500, 1500, 2500, 3500, 5500, 6500, 7500, 8500], dtype=np.int64)
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    draws = rng.random(n_frames)

    # Modify labels/targets compatibility: play_unified expects 400 trials for score_episode,
    # so test the numba kernel directly for causality and bounds.
    from synapses.unified_plasticity import UNIFIED_ADAPT, _simulate_unified_online
    from synapses.receptor_plasticity import RELIEF_PARAMS
    from synapses.clearance import LAMBDA

    init = np.full(units, 0.5, dtype=np.float64)
    empty = np.empty(0, dtype=np.float64)
    args = (
        draws, init, init, targets, labels, 1, 20, 0, 10.0, 50.0, 100.0, 7.0, 1.0, 0.5, 10.0, empty,
        float(UNIFIED_ADAPT["tau_apl"]), float(UNIFIED_ADAPT["sigma"]), float(UNIFIED_ADAPT["g_div"]),
        float(UNIFIED_ADAPT["g_sub"]), float(UNIFIED_ADAPT["tau_adapt"]), float(UNIFIED_ADAPT["g_a"]),
        float(LAMBDA), 0.06, float(RELIEF_PARAMS.c_basal_uM), float(RELIEF_PARAMS.ec50_d1_uM),
        float(RELIEF_PARAMS.n1), 0.15, float(RELIEF_PARAMS.k_dnc), 1e-6,
    )
    c1, p1, o1, _, wp1, wn1 = _simulate_unified_online(x1, *args)
    c2, p2, o2, _, wp2, wn2 = _simulate_unified_online(x2, *args)

    # Strict causality: probabilities before frame 1000 must match bit-for-bit.
    np.testing.assert_array_equal(p1[:1000], p2[:1000])
    np.testing.assert_array_equal(c1[c1 <= 5000], c2[c2 <= 5000])

    # Strict bounds: w+, w- stay in [0, 1].
    assert wp1.min() >= 0.0 and wp1.max() <= 1.0
    assert wn1.min() >= 0.0 and wn1.max() <= 1.0


def test_unified_archived_gates_and_verify():
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["benchmark_1_biochemical_gate"]["promote"] is True
    assert summary["benchmark_2_visual_timing"]["all_passed"] is True
    for cname in ("primary", "replication"):
        for dkey in ("delay_0ms", "delay_25ms"):
            assert summary["benchmark_3_online_reversal"][cname][dkey]["gate_passed"] is True, f"Failed {cname} {dkey}"
    assert summary["primary_gates_passed"] is True
    replayed = unified_main(verify=True)
    assert replayed == summary
