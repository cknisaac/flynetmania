"""Tests for the closed-loop biological OD9 timing pilot (Stages 1 + 2 + 3)."""
import json
from pathlib import Path
import numpy as np
import pytest

from synapses.bio_od9_pilot import DEFAULT_CFG, OUT, run_episode, run_pilot
from synapses.bio_od9_streams import ROOT as STREAM_ROOT

HAS_STREAMS = (STREAM_ROOT / "6101_train_kc.npy").exists()


def test_bio_od9_causality_and_bounds():
    rng = np.random.default_rng(7)
    n_frames, units = 1200, 16
    kc1 = np.abs(rng.normal(0.0, 0.01, size=(n_frames, units))).astype(np.float64)
    dn1 = np.full(n_frames, 0.003, dtype=np.float64)
    dn1[400:460] = 0.0
    dn1[850:910] = 0.0
    kc2 = kc1.copy()
    dn2 = dn1.copy()
    kc2[600:] = np.abs(rng.normal(0.05, 0.02, size=(n_frames - 600, units)))
    dn2[600:] = 0.0
    targets = np.array([2200, 4400], dtype=np.int64)

    r1 = run_episode(kc1, dn1, targets, rng_seed=101, rate=DEFAULT_CFG["rate"])
    r2 = run_episode(kc2, dn2, targets, rng_seed=101, rate=DEFAULT_CFG["rate"])

    # Strict causality: DNp42 trace and commands before frame 600 (t=3000 ms) match bit-for-bit.
    np.testing.assert_array_equal(r1["dn_trace"][:600], r2["dn_trace"][:600])
    np.testing.assert_array_equal(r1["commands"][r1["commands"] <= 3000], r2["commands"][r2["commands"] <= 3000])

    # Bounded weights in [0, w_max].
    assert r1["w_pos"].min() >= 0.0 and r1["w_pos"].max() <= DEFAULT_CFG["w_max"]
    assert r1["w_neg"].min() >= 0.0 and r1["w_neg"].max() <= DEFAULT_CFG["w_max"]

    # Frozen baseline invariance.
    rf = run_episode(kc1, dn1, targets, rng_seed=101, rate=0.0)
    assert np.linalg.norm(rf["final"]) == 0.0

    # Visual-off control produces zero hits / zero downs.
    rv = run_episode(kc1, dn1, targets, rng_seed=101, rate=0.0,
                     init_pos=r1["w_pos"], init_neg=r1["w_neg"], visual_off=True)
    assert len(rv["down"]) == 0


def test_bio_od9_archived_summary_and_video():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert (OUT / "comparison.mp4").exists()
    assert study["video"]["frames"] == 2400

    for stage in ("familiar", "transfer"):
        m = summary["means"][stage]
        # Trained biological plastic arm beats initial, yoked, rate-matched, and visual-off controls.
        assert m["plastic"]["first_great"] > m["initial"]["first_great"]
        assert m["plastic"]["first_great"] > m["yoked"]["first_great"]
        assert m["plastic"]["first_great"] > m["rate_post"]["first_great"]
        assert m["plastic"]["utility"] > m["initial"]["utility"]
        assert m["plastic"]["utility"] > m["yoked"]["utility"]
        assert m["plastic"]["utility"] > m["rate_post"]["utility"]
        assert m["plastic"]["excess"] < m["yoked"]["excess"]
        assert m["visual_off"]["downs"] == 0.0


@pytest.mark.skipif(not HAS_STREAMS, reason="Requires rendered runs/bio-od9-001 streams")
def test_bio_od9_pilot_verify():
    out = run_pilot(verify=True)
    assert out["means"]["familiar"]["plastic"]["first_great"] > 0.15
    assert out["means"]["transfer"]["plastic"]["first_great"] > 0.10
