"""Tests for the unified single-fly 4-DN + spiking VNC biological study (bio-fly-4dn-001)."""
import json
import numpy as np
import pytest

from synapses.bio_fly_4dn import (
    CONNECTOME_NPZ,
    DEFAULT_FLY4DN_CFG,
    OUT,
    load_connectome_masks,
    run_study,
    run_unified_4dn_episode,
)
from synapses.bio_lanes_streams import ROOT as STREAM_ROOT

HAS_LANE_STREAMS = (STREAM_ROOT / "7201_singles_train_kc.npy").exists()


def test_unified_4dn_mask_enforcement_and_causality():
    """Zero-contact FlyWire v783 KC->MBON pairs must remain strictly zero; simulation must be causal."""
    assert CONNECTOME_NPZ.exists()
    _, bin_mask = load_connectome_masks()
    assert bin_mask.shape == (4, 147)
    # Exact v783 partner counts: MBON05=111, MBON35=36, MBON27=109, MBON32=80
    assert [int(bin_mask[k].sum()) for k in range(4)] == [111, 36, 109, 80]

    rng = np.random.default_rng(42)
    kc_a = rng.uniform(0.0, 0.01, size=(200, 147)).astype(np.float32)
    dn_a = np.full(200, 0.002, dtype=np.float32)
    kc_b = kc_a.copy()
    kc_b[120:] = 0.05  # Modify future frames only
    dn_b = dn_a.copy()
    dn_b[120:] = 0.0

    t_dummy = [np.array([500], dtype=np.int64) for _ in range(4)]
    ra = run_unified_4dn_episode(kc_a, dn_a, t_dummy, rng_seed=99, rate=DEFAULT_FLY4DN_CFG["rate"], real_tonic_da=False)
    rb = run_unified_4dn_episode(kc_b, dn_b, t_dummy, rng_seed=99, rate=DEFAULT_FLY4DN_CFG["rate"], real_tonic_da=False)

    # Strict causality before frame 120
    np.testing.assert_array_equal(ra["v_dn"][:, :120], rb["v_dn"][:, :120])
    np.testing.assert_array_equal(ra["force"][:, :120], rb["force"][:, :120])
    # Zero-contact FlyWire v783 synapses remain strictly 0.0 after plastic updates
    for w_arr in ra["state"]:
        assert float(np.max(np.abs(w_arr[bin_mask == 0.0]))) == 0.0


def test_bio_fly_4dn_archived_summary_and_video():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert (OUT / "fly4dn_7201.mp4").exists()
    assert study["video"]["frames"] == 2400

    mc = summary["means"]["compartment_da"]
    # Stage 9 singles: unified 4-DN + VNC brain beats initial, rotated, and visual_off (>3x exact keys)
    assert mc["singles"]["trained"]["lazer_acc"] > 0.28
    assert mc["singles"]["trained"]["exact_keys"] > 3.0 * mc["singles"]["rotated"]["exact_keys"]
    assert mc["singles"]["visual_off"]["lazer_acc"] < 0.01

    # Stage 9 chords: trained beats initial, rotated, and visual_off
    assert mc["chords"]["trained"]["lazer_acc"] > mc["chords"]["rotated"]["lazer_acc"]
    assert mc["chords"]["trained"]["chord_exact_keys"] >= 2.0 * mc["chords"]["rotated"]["chord_exact_keys"]
    assert mc["chords"]["visual_off"]["lazer_acc"] < 0.01

    # Stage 10 song: dense-sequence lane blurring resolved — BOTH inherited and trained beat rotated!
    assert mc["song"]["inherited"]["exact_keys"] > 2.5 * mc["song"]["inherited_rotated"]["exact_keys"]
    assert mc["song"]["trained"]["lazer_acc"] > mc["song"]["rotated"]["lazer_acc"]
    assert mc["song"]["trained"]["exact_keys"] > 1.8 * mc["song"]["rotated"]["exact_keys"]
    assert mc["song"]["visual_off"]["lazer_acc"] == 0.0

    # Global DA regime honestly archived alongside compartment_da
    mg = summary["means"]["global_da"]
    assert mg["singles"]["trained"]["lazer_acc"] > mg["singles"]["rotated"]["lazer_acc"]
    assert mg["singles"]["visual_off"]["lazer_acc"] < 0.01


@pytest.mark.skipif(not HAS_LANE_STREAMS, reason="Requires rendered runs/bio-lanes-001 streams")
def test_bio_fly_4dn_verify():
    out = run_study(verify=True)
    assert out["means"]["compartment_da"]["singles"]["trained"]["lazer_acc"] > 0.30
    assert out["means"]["compartment_da"]["song"]["trained"]["exact_keys"] > out["means"]["compartment_da"]["song"]["rotated"]["exact_keys"]
