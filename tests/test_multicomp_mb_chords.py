"""Tests for the 7-MBON γ1–γ5 multi-compartment MB & simultaneous 2-key chord study (multicomp-mb-001)."""
import json
import numpy as np
import pytest

from synapses.bio_lanes_streams import ROOT as STREAM_ROOT
from synapses.multicomp_mb_chords import (
    CONNECTOME_NPZ,
    DEFAULT_MULTICOMP_CFG,
    MBON7_ORDER,
    OUT,
    check_steady_state_stripe_silence,
    extract_v783_gamma_mb_connectome,
    load_gamma_connectome,
    run_multicomp_7mbon_episode,
    run_study,
)

HAS_LANE_STREAMS = (STREAM_ROOT / "7201_singles_train_kc.npy").exists()


def test_v783_gamma_mb_connectome_integrity():
    """Verify exact FlyWire FAFB v783 7-MBON γ1–γ5 masks, 7x7 cross-talk, and relay/DN projections."""
    assert CONNECTOME_NPZ.exists()
    conn = extract_v783_gamma_mb_connectome()
    archived = load_gamma_connectome()

    for key in ("kc_ids", "kc_to_mbon", "mbon_to_mbon", "mbon_to_dn", "mbon_to_relay", "relay_to_dn"):
        np.testing.assert_array_equal(archived[key], conn[key])

    assert conn["kc_to_mbon"].shape == (7, 147)
    assert conn["mbon_to_mbon"].shape == (7, 7)
    assert [int((conn["kc_to_mbon"][m] > 0).sum()) for m in range(7)] == [38, 80, 36, 123, 111, 109, 59]
    assert int(((conn["kc_to_mbon"] > 0).sum(axis=0) > 0).sum()) == 142

    m2m = conn["mbon_to_mbon"]
    idx = {name: i for i, name in enumerate(MBON7_ORDER)}
    assert int((m2m > 0).sum()) == 17
    assert int(m2m.sum()) == 826
    assert int(m2m[idx["MBON11_L"], idx["MBON01_R"]]) == 12
    assert int(m2m[idx["MBON32_L"], idx["MBON27_L"]]) == 84
    assert int(m2m[idx["MBON09_L1L2"], idx["MBON01_R"]]) == 75
    assert int(m2m[idx["MBON05_R"], idx["MBON09_L1L2"]]) == 167
    assert int(m2m[idx["MBON05_R"], idx["MBON11_L"]]) == 151
    assert int(m2m[idx["MBON01_R"], idx["MBON32_L"]]) == 66
    assert int(m2m[idx["MBON01_R"], idx["MBON05_R"]]) == 59

    # Downstream relay & direct DN connectivity
    assert int(conn["mbon_to_relay"][idx["MBON05_R"], 0]) == 178
    assert int(conn["mbon_to_relay"][idx["MBON09_L1L2"], 0]) == 130
    assert int(conn["mbon_to_relay"][idx["MBON32_L"], 1]) == 133
    assert int(conn["mbon_to_relay"][idx["MBON27_L"], 1]) == 49
    assert int(conn["mbon_to_dn"][idx["MBON35_L"], 1]) == 109
    assert int(conn["mbon_to_dn"][idx["MBON27_L"], 2]) == 90
    assert int(conn["mbon_to_dn"][idx["MBON32_L"], 2]) == 65
    assert int(conn["mbon_to_dn"][idx["MBON32_L"], 3]) == 48


def test_7mbon_mask_enforcement_causality_and_stripe_silence():
    """Zero-contact v783 KC->MBON pairs stay strictly 0.0; simulation is strictly causal; steady stripe is silent."""
    stripe = check_steady_state_stripe_silence(DEFAULT_MULTICOMP_CFG)
    assert stripe["passed"]
    assert stripe["steady_state_spikes_after_500ms"] == 0
    assert stripe["early_onset_spikes"] > 0

    conn = load_gamma_connectome()
    bin_mask = conn["kc_mask"]
    rng = np.random.default_rng(77)
    kc_a = rng.uniform(0.0, 0.01, size=(200, 147)).astype(np.float32)
    dn_a = np.full(200, 0.002, dtype=np.float32)
    kc_b = kc_a.copy()
    kc_b[120:] = 0.05  # Modify future frames only
    dn_b = dn_a.copy()
    dn_b[120:] = 0.0

    t_dummy = [np.array([500], dtype=np.int64) for _ in range(4)]
    ra = run_multicomp_7mbon_episode(
        kc_a, dn_a, t_dummy, rng_seed=101, rate=DEFAULT_MULTICOMP_CFG["rate"], conn=conn, real_tonic_da=False
    )
    rb = run_multicomp_7mbon_episode(
        kc_b, dn_b, t_dummy, rng_seed=101, rate=DEFAULT_MULTICOMP_CFG["rate"], conn=conn, real_tonic_da=False
    )

    # Strict causality before frame 120
    np.testing.assert_array_equal(ra["v_dn"][:, :120], rb["v_dn"][:, :120])
    np.testing.assert_array_equal(ra["force"][:, :120], rb["force"][:, :120])
    # Zero-contact FlyWire v783 synapses remain strictly 0.0 after plastic updates
    for w_arr in ra["state"]:
        assert w_arr.shape == (7, 147)
        assert float(np.max(np.abs(w_arr[bin_mask == 0.0]))) == 0.0


def test_multicomp_mb_archived_summary_and_bottleneck():
    """Verify archived multicomp-mb-001 bottleneck mitigation and 3-seed metrics vs bio-fly-4dn-001."""
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    assert (OUT / "README.md").exists()
    assert summary["steady_state_stripe_check"]["passed"] is True

    bn = summary["bottleneck_means"]
    # Fix 1 + Fix 2 substantially reduce chord APL surge, PSC gain drop, and MBON target/gap drop
    assert bn["baseline"]["apl_surge_pct"] > 50.0
    assert bn["multicomp_7mbon"]["apl_surge_pct"] < 35.0
    assert bn["baseline"]["psc_gain_drop_pct"] < -25.0
    assert bn["multicomp_7mbon"]["psc_gain_drop_pct"] > -15.0
    assert bn["multicomp_7mbon"]["mbon_target_drop_pct"] > bn["baseline"]["mbon_target_drop_pct"]
    assert bn["multicomp_7mbon"]["mbon_gap_drop_pct"] > bn["baseline"]["mbon_gap_drop_pct"]
    # Physiological single-note KC active fraction (15-22%)
    kc_act = bn["multicomp_7mbon"]["singles"]["kc_active_frac_mean"]
    assert 0.15 <= kc_act <= 0.22

    mb = summary["means"]["baseline_4mbon"]
    mf = summary["means"]["full_7mbon_gamma"]

    # Singles: strong accuracy, >5x exact-key selectivity vs rotated, visual_off near 0
    assert mf["singles"]["trained"]["lazer_acc"] > 0.29
    assert mf["singles"]["trained"]["exact_keys"] > 5.0 * mf["singles"]["rotated"]["exact_keys"]
    assert mf["singles"]["visual_off"]["lazer_acc"] < 0.01

    # Arm A (zero-shot chords): >2x baseline exact chord keys and >3.5x rotated
    assert mf["chords_zero_shot"]["trained"]["lazer_acc"] > mb["chords_zero_shot"]["trained"]["lazer_acc"]
    assert mf["chords_zero_shot"]["trained"]["chord_exact_total"] >= 2 * mb["chords_zero_shot"]["trained"]["chord_exact_total"]
    assert mf["chords_zero_shot"]["trained"]["chord_exact_keys"] > 3.5 * mf["chords_zero_shot"]["rotated"]["chord_exact_keys"]
    assert mf["chords_zero_shot"]["visual_off"]["lazer_acc"] < 0.01

    # Arm B (chords after practice): beats rotated on both accuracy and exact keys, and beats baseline
    assert mf["chords_after_practice"]["trained"]["lazer_acc"] > mf["chords_after_practice"]["rotated"]["lazer_acc"] + 0.02
    assert mf["chords_after_practice"]["trained"]["chord_exact_total"] > mf["chords_after_practice"]["rotated"]["chord_exact_total"]
    assert mf["chords_after_practice"]["trained"]["lazer_acc"] > mb["chords_after_practice"]["trained"]["lazer_acc"]

    # Song: both inherited and trained beat rotated and baseline trained accuracy
    assert mf["song"]["inherited"]["exact_keys"] > 4.0 * mf["song"]["inherited_rotated"]["exact_keys"]
    assert mf["song"]["trained"]["lazer_acc"] > mf["song"]["rotated"]["lazer_acc"]
    assert mf["song"]["trained"]["lazer_acc"] > mb["song"]["trained"]["lazer_acc"]
    assert mf["song"]["visual_off"]["lazer_acc"] == 0.0


@pytest.mark.skipif(not HAS_LANE_STREAMS, reason="Requires rendered runs/bio-lanes-001 streams")
def test_multicomp_mb_verify_replay():
    out = run_study(verify=True)
    mf = out["means"]["full_7mbon_gamma"]
    assert mf["chords_zero_shot"]["trained"]["chord_exact_total"] == 37
    assert mf["song"]["trained"]["lazer_acc"] > 0.09
