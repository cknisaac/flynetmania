"""Tests for the global animal-level dopamine credit assignment study (global-credit-001)."""
import inspect
import json
import numpy as np
import pytest

from synapses.bio_fly_4dn import CONNECTOME_NPZ, load_connectome_masks
from synapses.bio_lanes_streams import ROOT as STREAM_ROOT
from synapses.global_credit_study import (
    DEFAULT_GLOBAL_CREDIT_CFG,
    OUT,
    WINNING_MECHANISM,
    _simulate_global_credit_4dn,
    run_global_credit_episode,
    run_study,
)

HAS_LANE_STREAMS = (STREAM_ROOT / "7201_singles_train_kc.npy").exists()


def test_global_credit_mask_causality_and_structural_global_da():
    """Verify FlyWire v783 zero-contact masks, strict causality, and scalar global DA (zero per-key routing)."""
    assert CONNECTOME_NPZ.exists()
    _, bin_mask = load_connectome_masks()
    assert bin_mask.shape == (4, 147)
    assert [int(bin_mask[k].sum()) for k in range(4)] == [111, 36, 109, 80]

    # Structural check: kernel has NO per-key dopamine arrays (c_pam/c_ppl1/g1_pam/g1_ppl1 are single scalars)
    src = inspect.getsource(_simulate_global_credit_4dn.py_func)
    assert "c_pam[" not in src and "c_ppl1[" not in src
    assert "g1_pam[" not in src and "g1_ppl1[" not in src

    rng = np.random.default_rng(77)
    kc_a = rng.uniform(0.0, 0.01, size=(200, 147)).astype(np.float32)
    dn_a = np.full(200, 0.002, dtype=np.float32)
    kc_b = kc_a.copy()
    kc_b[120:] = 0.05  # Modify future frames only
    dn_b = dn_a.copy()
    dn_b[120:] = 0.0

    t_dummy = [np.array([500], dtype=np.int64) for _ in range(4)]
    ra = run_global_credit_episode(
        kc_a, dn_a, t_dummy, rng_seed=99, rate=DEFAULT_GLOBAL_CREDIT_CFG["rate"], real_tonic_da=False,
    )
    rb = run_global_credit_episode(
        kc_b, dn_b, t_dummy, rng_seed=99, rate=DEFAULT_GLOBAL_CREDIT_CFG["rate"], real_tonic_da=False,
    )

    # Strict causality before frame 120
    np.testing.assert_array_equal(ra["v_dn"][:, :120], rb["v_dn"][:, :120])
    np.testing.assert_array_equal(ra["force"][:, :120], rb["force"][:, :120])

    # Zero-contact FlyWire v783 KC->MBON synapses remain strictly 0.0 after plastic updates
    for w_arr in ra["state"][:4]:
        assert float(np.max(np.abs(w_arr[bin_mask == 0.0]))) == 0.0

    # Visual-off dark-state safety: dendritic h_syn has zero effect when x_psc == 0
    st_shifted = list(ra["state"])
    st_shifted[4] = np.array([0.85, 0.85, 0.85, 0.85], dtype=np.float64)
    vo_zero = run_global_credit_episode(
        kc_a, dn_a, t_dummy, rng_seed=101, rate=0.0, init_state=ra["state"], visual_off=True, real_tonic_da=False,
    )
    vo_hi = run_global_credit_episode(
        kc_a, dn_a, t_dummy, rng_seed=101, rate=0.0, init_state=tuple(st_shifted), visual_off=True, real_tonic_da=False,
    )
    np.testing.assert_array_equal(vo_zero["v_dn"], vo_hi["v_dn"])


def test_global_credit_archived_summary_and_ablation():
    """Verify archived global-credit-001 summary, baseline improvements, and honest ablation ordering."""
    assert (OUT / "summary.json").exists()
    assert (OUT / "README.md").exists()
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))

    assert summary["seeds"] == [7201, 7202, 7203]
    assert summary["winning_mechanism"] == WINNING_MECHANISM == "mech_c_combined"

    mc = summary["means"]["mech_c_combined"]
    ma = summary["means"]["mech_a_wta_homeo"]
    mb_raw = summary["means"]["mech_b_centered_raw"]
    mb_h = summary["means"]["mech_b_centered_homeo"]
    bg = summary["baselines"]["global_da"]

    # Winning Mechanism C dramatically beats prior global_da baseline (10.72% acc / 10.25% exact)
    assert mc["singles"]["trained"]["lazer_acc"] > 0.19
    assert mc["singles"]["trained"]["lazer_acc"] > 1.8 * bg["singles"]["trained"]["lazer_acc"]
    assert mc["singles"]["trained"]["exact_keys"] > 0.33
    assert mc["singles"]["trained"]["exact_keys"] > 3.0 * bg["singles"]["trained"]["exact_keys"]
    assert mc["singles"]["trained"]["lazer_acc"] > 5.0 * mc["singles"]["rotated"]["lazer_acc"]
    assert mc["singles"]["trained"]["exact_keys"] > 4.5 * mc["singles"]["rotated"]["exact_keys"]
    assert mc["singles"]["visual_off"]["lazer_acc"] < 0.01

    # Chords: beats initial, rotated, and visual_off
    assert mc["chords"]["trained"]["lazer_acc"] > 1.8 * mc["chords"]["rotated"]["lazer_acc"]
    assert mc["chords"]["trained"]["chord_exact_keys"] > mc["chords"]["rotated"]["chord_exact_keys"]
    assert mc["chords"]["visual_off"]["lazer_acc"] < 0.01

    # Dense 32-bar song: BOTH inherited and trained beat rotated on acc & exact keys!
    assert mc["song"]["inherited"]["lazer_acc"] > 2.0 * mc["song"]["inherited_rotated"]["lazer_acc"]
    assert mc["song"]["inherited"]["exact_keys"] > 3.0 * mc["song"]["inherited_rotated"]["exact_keys"]
    assert mc["song"]["trained"]["lazer_acc"] > mc["song"]["rotated"]["lazer_acc"]
    assert mc["song"]["trained"]["exact_keys"] > 1.4 * mc["song"]["rotated"]["exact_keys"]
    assert mc["song"]["visual_off"]["lazer_acc"] < 0.01

    # Per-seed consistency: ALL 3 fresh unseen seeds beat rotated on singles, chords, and song!
    for s in ("7201", "7202", "7203"):
        row = summary["per_seed"][s]["mech_c_combined"]
        assert row["singles"]["trained"]["lazer_acc"] > 4.0 * row["singles"]["rotated"]["lazer_acc"]
        assert row["singles"]["trained"]["exact_keys"] > 4.0 * row["singles"]["rotated"]["exact_keys"]
        assert row["chords"]["trained"]["lazer_acc"] > row["chords"]["rotated"]["lazer_acc"]
        assert row["chords"]["trained"]["chord_exact_keys"] > row["chords"]["rotated"]["chord_exact_keys"]
        assert row["song"]["trained"]["lazer_acc"] > row["song"]["rotated"]["lazer_acc"]
        assert row["song"]["trained"]["exact_keys"] > row["song"]["rotated"]["exact_keys"]
        assert all(hz > 0.05 for hz in row["singles"]["trained"]["dn_hz"])

    # Honest ablation ordering: Mechanism C outperforms both A and B on singles & song; raw B collapses
    assert mb_raw["singles"]["trained"]["lazer_acc"] < 0.01
    assert ma["singles"]["trained"]["exact_keys"] > 4.0 * ma["singles"]["rotated"]["exact_keys"]
    assert mb_h["singles"]["trained"]["exact_keys"] > 5.0 * mb_h["singles"]["rotated"]["exact_keys"]
    assert mc["singles"]["trained"]["exact_keys"] > ma["singles"]["trained"]["exact_keys"] > mb_h["singles"]["trained"]["exact_keys"]
    assert mc["song"]["trained"]["exact_keys"] > ma["song"]["trained"]["exact_keys"]
    assert mc["song"]["trained"]["exact_keys"] > mb_h["song"]["trained"]["exact_keys"]


@pytest.mark.skipif(not HAS_LANE_STREAMS, reason="Requires rendered runs/bio-lanes-001 streams")
def test_global_credit_verify():
    out = run_study(verify=True)
    mc = out["means"]["mech_c_combined"]
    assert mc["singles"]["trained"]["exact_keys"] > 0.34
    assert mc["song"]["trained"]["exact_keys"] > mc["song"]["rotated"]["exact_keys"]
