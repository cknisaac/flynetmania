"""Tests for the full-spiking biological OD9 circuit + live real-fly tonic DA (bio-od9-003)."""
import json
from pathlib import Path
import numpy as np
import pytest

from synapses.bio_od9_full_spiking import (
    DEFAULT_FULL_SPIKING_CFG,
    OUT,
    get_real_rest_bins,
    run_full_spiking_episode,
    run_study,
)
from synapses.bio_od9_streams import ROOT as STREAM_ROOT

HAS_STREAMS = (STREAM_ROOT / "6101_train_kc.npy").exists()


def test_real_fly_resting_tonic_bins():
    binned, _, rmin, rmax = get_real_rest_bins()
    assert binned.shape == (160, 1000)
    assert rmin < 8.0 and rmax > 18.0


def test_full_spiking_causality_and_bounds():
    rng = np.random.default_rng(19)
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

    r1 = run_full_spiking_episode(kc1, dn1, targets, rng_seed=303, rate=DEFAULT_FULL_SPIKING_CFG["rate"])
    r2 = run_full_spiking_episode(kc2, dn2, targets, rng_seed=303, rate=DEFAULT_FULL_SPIKING_CFG["rate"])

    # Strict causality across spiking KCs, APL, MBON20, and DNp42.
    np.testing.assert_array_equal(r1["v_dn"][:600], r2["v_dn"][:600])
    np.testing.assert_array_equal(r1["commands"][r1["commands"] <= 3000], r2["commands"][r2["commands"] <= 3000])
    assert r1["w_pos"].min() >= 0.0 and r1["w_pos"].max() <= DEFAULT_FULL_SPIKING_CFG["w_max"]
    assert r1["w_neg"].min() >= 0.0 and r1["w_neg"].max() <= DEFAULT_FULL_SPIKING_CFG["w_max"]

    # Frozen invariance even under live non-stationary real-fly resting tonic DA.
    rf = run_full_spiking_episode(kc1, dn1, targets, rng_seed=303, rate=0.0)
    assert np.linalg.norm(rf["final"]) == 0.0


def test_full_spiking_archived_summary():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    for stage in ("familiar", "transfer"):
        m = summary["means"][stage]
        assert min(m["plastic"]["per_seed_lazer_acc"]) > 10.0
        assert m["plastic"]["kc_hz"] > 1.0
        assert 0.02 < m["plastic"]["kc_active_frac"] < 0.30
        assert m["plastic"]["first_great"] > m["initial"]["first_great"]
        assert m["plastic"]["first_great"] > m["yoked"]["first_great"]
        assert m["plastic"]["first_great"] > m["rate_post"]["first_great"]
        assert m["plastic"]["lazer_acc"] > m["yoked"]["lazer_acc"]
        assert m["plastic"]["lazer_acc"] > m["rate_post"]["lazer_acc"]
        assert m["plastic"]["utility"] > m["yoked"]["utility"]
        assert m["plastic"]["utility"] > m["rate_post"]["utility"]
        assert m["visual_off"]["lazer_acc"] < 0.01


@pytest.mark.skipif(not HAS_STREAMS, reason="Requires rendered runs/bio-od9-001 streams")
def test_full_spiking_verify():
    out = run_study(verify=True)
    assert out["means"]["transfer"]["plastic"]["lazer_acc"] > 0.18
