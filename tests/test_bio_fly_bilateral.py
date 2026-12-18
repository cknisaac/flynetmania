"""Tests for the unified bilateral Drosophila brain (bio-fly-bilateral-001)."""
import json
import numpy as np
import pytest

from synapses.bio_fly_bilateral import (
    BILAT_NPZ,
    GAMMA_NPZ,
    OUT,
    load_bilateral_connectome,
    run_bilateral_episode,
    run_study,
)
from synapses.bio_lanes_streams import ROOT as LEFT_STREAM_ROOT
from vision.bilateral_connectome import RUN_OUT as RIGHT_STREAM_ROOT

HAS_STREAMS = (
    (LEFT_STREAM_ROOT / "7201_singles_train_kc.npy").exists()
    and (RIGHT_STREAM_ROOT / "7201_singles_train_kc_right.npy").exists()
)


def test_bilateral_connectome_masks_and_causality():
    """Zero-contact FlyWire v783 synapses (7x147 left + 4x148 right) stay strictly 0.0; simulation is causal."""
    assert GAMMA_NPZ.exists() and BILAT_NPZ.exists()
    conn = load_bilateral_connectome()
    assert conn["kc_l_counts"] == [38, 80, 36, 123, 111, 109, 59]
    assert conn["kc_r_counts"] == [105, 77, 112, 38]

    rng = np.random.default_rng(7)
    kl_a = rng.uniform(0.0, 0.01, size=(180, 147)).astype(np.float32)
    kr_a = rng.uniform(0.0, 0.01, size=(180, 148)).astype(np.float32)
    d4_a = np.full((180, 4), 0.004, dtype=np.float32)

    kl_b, kr_b, d4_b = kl_a.copy(), kr_a.copy(), d4_a.copy()
    kl_b[110:] = 0.05
    kr_b[110:] = 0.05
    d4_b[110:] = 0.0

    t_dummy = [np.array([400], dtype=np.int64) for _ in range(4)]
    for gda in (False, True):
        ra = run_bilateral_episode(kl_a, kr_a, d4_a, t_dummy, rng_seed=123, global_da=gda, training=True, real_tonic_da=False)
        rb = run_bilateral_episode(kl_b, kr_b, d4_b, t_dummy, rng_seed=123, global_da=gda, training=True, real_tonic_da=False)
        np.testing.assert_array_equal(ra["v_dn"][:, :110], rb["v_dn"][:, :110])
        np.testing.assert_array_equal(ra["x_joint"][:, :110], rb["x_joint"][:, :110])
        # Check left (0..3) and right (4..7) weight matrices strictly obey FlyWire v783 zero-contact masks
        for w_arr in ra["state"][:4]:
            assert float(np.max(np.abs(w_arr[conn["bin_l"] == 0.0]))) == 0.0
        for w_arr in ra["state"][4:8]:
            assert float(np.max(np.abs(w_arr[conn["bin_r"] == 0.0]))) == 0.0


def test_bio_fly_bilateral_archived_summary_and_video():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert (OUT / "bilateral_7201.mp4").exists()
    assert study["video"]["frames"] == 2400

    # Regime 1: compartment_da beats initial/rotated/visual_off on singles, zero-shot chords, post-practice chords, & song
    mc = summary["means"]["compartment_da"]
    assert mc["singles"]["trained"]["lazer_acc"] > 0.35
    assert mc["singles"]["trained"]["exact_keys"] > 10.0 * mc["singles"]["rotated"]["exact_keys"]
    assert mc["singles"]["visual_off"]["lazer_acc"] < 0.01

    assert mc["chords"]["trained"]["lazer_acc"] > mc["chords"]["rotated"]["lazer_acc"]
    assert mc["chords"]["trained"]["chord_exact_keys"] > 4.0 * mc["chords"]["rotated"]["chord_exact_keys"]
    assert mc["chords"]["trained"]["chord_all_fg_total"] >= 15
    assert mc["chords"]["visual_off"]["lazer_acc"] < 0.01

    assert mc["song"]["inherited"]["exact_keys"] > 3.0 * mc["song"]["inherited_rotated"]["exact_keys"]
    assert mc["song"]["trained"]["lazer_acc"] > mc["song"]["rotated"]["lazer_acc"]
    assert mc["song"]["trained"]["exact_keys"] > 3.0 * mc["song"]["rotated"]["exact_keys"]
    assert mc["song"]["visual_off"]["lazer_acc"] == 0.0

    # Regime 2: true single-fly global animal-level dopamine (Mechanism C) beats rotated across singles, chords, & song!
    mg = summary["means"]["global_da"]
    assert mg["singles"]["trained"]["lazer_acc"] > 3.0 * mg["singles"]["rotated"]["lazer_acc"]
    assert mg["singles"]["trained"]["exact_keys"] > 5.0 * mg["singles"]["rotated"]["exact_keys"]
    assert mg["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert mg["chords"]["trained"]["chord_exact_keys"] > 2.5 * mg["chords"]["rotated"]["chord_exact_keys"]
    assert mg["song"]["trained"]["lazer_acc"] > mg["song"]["rotated"]["lazer_acc"]
    assert mg["song"]["trained"]["exact_keys"] > 1.5 * mg["song"]["rotated"]["exact_keys"]
    assert mg["song"]["visual_off"]["lazer_acc"] == 0.0


@pytest.mark.skipif(not HAS_STREAMS, reason="Requires bilateral rendered GPU streams")
def test_bio_fly_bilateral_verify():
    out = run_study(verify=True)
    assert out["means"]["compartment_da"]["singles"]["trained"]["lazer_acc"] > 0.35
    assert out["means"]["global_da"]["singles"]["trained"]["exact_keys"] > 0.25
