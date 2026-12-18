"""Tests for the spiking biological closed-loop OD9 circuit (bio-od9-002)."""
import json
from pathlib import Path
import numpy as np
import pytest

from synapses.bio_od9_spiking import DEFAULT_SPIKING_CFG, OUT, run_spiking_episode, run_study
from synapses.bio_od9_streams import ROOT as STREAM_ROOT

HAS_STREAMS = (STREAM_ROOT / "6101_train_kc.npy").exists()


def test_spiking_bio_od9_causality_and_bounds():
    rng = np.random.default_rng(13)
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

    r1 = run_spiking_episode(kc1, dn1, targets, rng_seed=202, rate=DEFAULT_SPIKING_CFG["rate"])
    r2 = run_spiking_episode(kc2, dn2, targets, rng_seed=202, rate=DEFAULT_SPIKING_CFG["rate"])

    # Strict causality: membrane voltage & commands before frame 600 match bit-for-bit.
    np.testing.assert_array_equal(r1["v_dn"][:600], r2["v_dn"][:600])
    np.testing.assert_array_equal(r1["commands"][r1["commands"] <= 3000], r2["commands"][r2["commands"] <= 3000])

    # Bounded synaptic weights in [0, w_max].
    assert r1["w_pos"].min() >= 0.0 and r1["w_pos"].max() <= DEFAULT_SPIKING_CFG["w_max"]
    assert r1["w_neg"].min() >= 0.0 and r1["w_neg"].max() <= DEFAULT_SPIKING_CFG["w_max"]

    # Frozen baseline invariance even under live 12 Hz tonic DA spiking.
    rf = run_spiking_episode(kc1, dn1, targets, rng_seed=202, rate=0.0)
    assert np.linalg.norm(rf["final"]) == 0.0


def test_spiking_bio_od9_archived_summary_and_video():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert (OUT / "spiking_6101.mp4").exists()
    assert study["video"]["frames"] == 2400

    for stage in ("familiar", "transfer"):
        m = summary["means"][stage]
        # Zero silence collapse across all 3 seeds: every seed > 20% osu!lazer accuracy.
        assert min(m["plastic"]["per_seed_lazer_acc"]) > 20.0
        # Trained biological plastic arm beats initial, yoked, rate-matched, and visual-off on precision & excess.
        assert m["plastic"]["first_great"] > m["initial"]["first_great"]
        assert m["plastic"]["first_great"] > m["yoked"]["first_great"]
        assert m["plastic"]["first_great"] > m["rate_post"]["first_great"]
        assert m["plastic"]["lazer_acc"] > m["yoked"]["lazer_acc"]
        assert m["plastic"]["lazer_acc"] > m["rate_post"]["lazer_acc"]
        assert m["plastic"]["excess"] < m["yoked"]["excess"]
        assert m["visual_off"]["lazer_acc"] < 0.01


@pytest.mark.skipif(not HAS_STREAMS, reason="Requires rendered runs/bio-od9-001 streams")
def test_spiking_bio_od9_verify():
    out = run_study(verify=True)
    assert out["means"]["transfer"]["plastic"]["lazer_acc"] > 0.30
    assert out["means"]["transfer"]["plastic"]["first_great"] > 0.15
