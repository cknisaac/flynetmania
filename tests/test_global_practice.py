"""Tests for solving the global-DA dense-practice dip (global-practice-001)."""
import inspect
import json
import numpy as np
import pytest

from synapses.bio_fly_bilateral import (
    OUT as BASELINE_OUT,
    load_bilateral_connectome,
)
from synapses.bio_lanes_streams import ROOT as LEFT_STREAM_ROOT
from synapses.global_practice_fix import (
    DEFAULT_GLOBAL_PRACTICE_CFG,
    OUT,
    WINNING_REGIME,
    _simulate_global_practice_fly,
    run_global_practice_episode,
    run_study,
)
from vision.bilateral_connectome import RUN_OUT as RIGHT_STREAM_ROOT

HAS_STREAMS = (
    (LEFT_STREAM_ROOT / "7201_singles_train_kc.npy").exists()
    and (RIGHT_STREAM_ROOT / "7201_singles_train_kc_right.npy").exists()
)


def test_causality_connectome_masks_and_scalar_global_da():
    """All regimes are strictly causal, preserve FlyWire v783 zero-contact masks, and use scalar global DA."""
    conn = load_bilateral_connectome()
    assert conn["kc_l_counts"] == [38, 80, 36, 123, 111, 109, 59]
    assert conn["kc_r_counts"] == [105, 77, 112, 38]

    # Structural check: kernel uses scalar global DA (zero per-key DA arrays)
    src = inspect.getsource(_simulate_global_practice_fly)
    assert "c_pam = 11.7 * gamma_uM / da_lam" in src
    assert "c_ppl1 = 11.7 * gamma_uM / da_lam" in src
    assert "g1_p[" not in src and "g1_n[" not in src

    rng = np.random.default_rng(11)
    kl_a = rng.uniform(0.0, 0.01, size=(180, 147)).astype(np.float32)
    kr_a = rng.uniform(0.0, 0.01, size=(180, 148)).astype(np.float32)
    d4_a = np.full((180, 4), 0.004, dtype=np.float32)

    kl_b, kr_b, d4_b = kl_a.copy(), kr_a.copy(), d4_a.copy()
    kl_b[110:] = 0.05
    kr_b[110:] = 0.05
    d4_b[110:] = 0.0

    t_dummy = [np.array([400], dtype=np.int64) for _ in range(4)]
    for h_mode in (0, 1, 2):
        ra = run_global_practice_episode(
            kl_a, kr_a, d4_a, t_dummy, rng_seed=321, homeo_mode=h_mode,
            training=True, real_tonic_da=False, cfg=DEFAULT_GLOBAL_PRACTICE_CFG,
        )
        rb = run_global_practice_episode(
            kl_b, kr_b, d4_b, t_dummy, rng_seed=321, homeo_mode=h_mode,
            training=True, real_tonic_da=False, cfg=DEFAULT_GLOBAL_PRACTICE_CFG,
        )
        np.testing.assert_array_equal(ra["v_dn"][:, :110], rb["v_dn"][:, :110])
        np.testing.assert_array_equal(ra["x_joint"][:, :110], rb["x_joint"][:, :110])
        for w_arr in ra["state"][:4]:
            assert float(np.max(np.abs(w_arr[conn["bin_l"] == 0.0]))) == 0.0
        for w_arr in ra["state"][4:8]:
            assert float(np.max(np.abs(w_arr[conn["bin_r"] == 0.0]))) == 0.0

    # Visual-off sanity: sensory-normalized homeostasis drives zero upward h_syn drift in darkness
    rv = run_global_practice_episode(
        kl_a, kr_a, d4_a, t_dummy, rng_seed=321, homeo_mode=2,
        training=True, visual_off=True, real_tonic_da=False, cfg=DEFAULT_GLOBAL_PRACTICE_CFG,
    )
    assert float(np.max(rv["state"][8])) <= 0.0
    assert float(np.max(rv["state"][9])) <= 0.0


def test_global_practice_archived_summary_and_baseline_match():
    """Archived summary matches baseline bio-fly-bilateral-001 global_da and solves dense-practice dip."""
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    assert (OUT / "README.md").exists()
    assert summary["winning_regime"] == WINNING_REGIME

    # Exact reproduction of bio-fly-bilateral-001 global_da baseline
    base_archived = json.loads((BASELINE_OUT / "summary.json").read_text(encoding="utf8"))
    for phase in ("singles", "chords", "chords_post", "song"):
        for arm, ref_row in base_archived["means"]["global_da"][phase].items():
            got_row = summary["means"]["baseline_wallclock"][phase][arm]
            assert got_row["lazer_acc"] == pytest.approx(ref_row["lazer_acc"], abs=1e-12)
            assert got_row["exact_keys"] == pytest.approx(ref_row["exact_keys"], abs=1e-12)
            assert got_row["total_downs"] == pytest.approx(ref_row["total_downs"], abs=1e-12)

    mb = summary["means"]["baseline_wallclock"]
    mk = summary["means"]["kc_flux_homeo"]
    mv = summary["means"]["sensory_vis_homeo"]

    # Baseline reproduces the severe dense-practice collapse
    assert mb["song"]["trained"]["lazer_acc"] < 0.13
    assert mb["chords_post"]["trained"]["lazer_acc"] < 0.14
    assert mb["homeostasis"]["delta_h_all_mean"] < -0.15

    # Winning fix (critically damped sensory_vis_homeo) solves the dip across every task
    assert mv["singles"]["trained"]["lazer_acc"] >= 0.24
    assert mv["singles"]["trained"]["exact_keys"] >= 0.28
    assert mv["singles"]["trained"]["exact_keys"] > 2.5 * mv["singles"]["rotated"]["exact_keys"]
    assert mv["singles"]["visual_off"]["lazer_acc"] < 0.01

    assert mv["chords_post"]["trained"]["lazer_acc"] >= 0.20
    assert mv["chords_post"]["trained"]["lazer_acc"] > mv["chords_post"]["rotated"]["lazer_acc"]
    assert mv["chords_post"]["trained"]["chord_exact_keys"] > mv["chords_post"]["rotated"]["chord_exact_keys"]
    assert mv["chords_post"]["visual_off"]["lazer_acc"] < 0.01

    assert mv["song"]["trained"]["lazer_acc"] >= 0.20
    assert mv["song"]["trained"]["exact_keys"] >= 0.14
    assert mv["song"]["trained"]["lazer_acc"] > mv["song"]["rotated"]["lazer_acc"]
    assert mv["song"]["trained"]["exact_keys"] > mv["song"]["rotated"]["exact_keys"]
    assert mv["song"]["visual_off"]["lazer_acc"] == 0.0

    # Beats rotated on ALL 3 seeds (7201, 7202, 7203) in both accuracy and exact keys
    for seed in ("7201", "7202", "7203"):
        sg = summary["per_seed"][seed]["sensory_vis_homeo"]["song"]
        assert sg["trained"]["lazer_acc"] > sg["rotated"]["lazer_acc"]
        assert sg["trained"]["exact_keys"] > sg["rotated"]["exact_keys"]

    # Pure MB-local kc_flux_homeo ablation also solves the dense-practice dip across all 3 seeds
    assert mk["chords_post"]["trained"]["lazer_acc"] >= 0.20
    assert mk["song"]["trained"]["lazer_acc"] >= 0.20
    assert mk["song"]["trained"]["exact_keys"] >= 0.14
    for seed in ("7201", "7202", "7203"):
        sg_k = summary["per_seed"][seed]["kc_flux_homeo"]["song"]
        assert sg_k["trained"]["lazer_acc"] > sg_k["rotated"]["lazer_acc"]
        assert sg_k["trained"]["exact_keys"] > sg_k["rotated"]["exact_keys"]


@pytest.mark.skipif(not HAS_STREAMS, reason="Requires bilateral rendered streams")
def test_global_practice_verify_replay():
    out = run_study(verify=True)
    mv = out["means"]["sensory_vis_homeo"]
    assert mv["singles"]["trained"]["lazer_acc"] >= 0.24
    assert mv["singles"]["trained"]["exact_keys"] >= 0.28
    assert mv["chords_post"]["trained"]["lazer_acc"] >= 0.20
    assert mv["song"]["trained"]["lazer_acc"] >= 0.20
    assert mv["song"]["trained"]["exact_keys"] >= 0.14
