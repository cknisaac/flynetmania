"""Tests for Level 5 v2 Spaced-Repetition Training Campaign (`level5-v2-trained-001`)."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from synapses.bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from synapses.level5_embodied_closed_loop import _init_weights_and_homeo
from synapses.level5_v2_spaced_training import (
    EVAL_SPLITS,
    OUT,
    REGIME_A_SCHEDULE,
    REGIME_B_SCHEDULE,
    STATE_NAMES,
    TRAIN_SPLITS,
    WEIGHTS_NPZ,
    extract_v2_eval_dn_spikes,
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
    train_spaced_seed,
)
from synapses.level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    load_v2_connectomes,
    run_v2_unified_episode,
)


def test_strict_train_test_separation_and_schedule():
    """Verify strict train/test split separation: only `singles_train` and `practice` used in training."""
    assert TRAIN_SPLITS == ("singles_train", "practice")
    assert EVAL_SPLITS == ("singles", "chords", "song")
    assert set(TRAIN_SPLITS).isdisjoint(EVAL_SPLITS)

    src = inspect.getsource(train_spaced_seed)
    assert 'load_any_bilateral_stream(seed, "singles_train")' in src
    assert 'load_any_bilateral_stream(seed, "practice")' in src
    for held_out in EVAL_SPLITS:
        assert f'load_any_bilateral_stream(seed, "{held_out}")' not in src, (
            f"Held-out split {held_out!r} must never be loaded inside train_spaced_seed!"
        )

    assert REGIME_A_SCHEDULE["n_passes"] == 8
    assert REGIME_B_SCHEDULE["n_passes"] == 6


def test_rest_consolidation_step_biophysics():
    """Verify exact DPM 5-HT consolidation, mask preservation, bounds, and immutability."""
    connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    w_max = float(DEFAULT_V2_UNIFIED_CFG["w_max"])
    n_aud = int(DEFAULT_V2_UNIFIED_CFG["n_aud_relays"])
    st0 = _init_weights_and_homeo(None, bconn, uconn, w_max, n_aud)

    # Perturb labile fast weights upward along anatomical contact masks
    st_in = list(x.copy() for x in st0)
    st_in[0] = np.clip(st_in[0] + 0.35 * bconn["bin_l"], 0.0, w_max)  # wpf_l
    st_in[8] = np.clip(st_in[8] + 0.35 * uconn["bin_ab"], 0.0, w_max)  # wpf_a
    st_in[24] = np.array([0.1, -0.2, 0.0, 0.05, -0.1, 0.0, 0.0])  # h_l
    st_in_tup = tuple(st_in)
    wpf_l_before = st_in_tup[0].copy()

    st_dpm = rest_consolidation_step(st_in_tup, bconn, uconn, DEFAULT_V2_UNIFIED_CFG, rest_s=120.0, dpm_5ht_rest=0.55)
    st_nodpm = rest_consolidation_step(st_in_tup, bconn, uconn, DEFAULT_V2_UNIFIED_CFG, rest_s=120.0, dpm_5ht_rest=0.0)

    # Input not mutated
    assert np.array_equal(st_in_tup[0], wpf_l_before)
    # Homeostatic scaling untouched
    assert np.array_equal(st_dpm[24], st_in_tup[24])
    # Zeroed mask entries stay strictly 0
    assert float(st_dpm[0][bconn["bin_l"] == 0.0].max()) == 0.0
    assert float(st_dpm[2][bconn["bin_l"] == 0.0].max()) == 0.0
    assert float(st_dpm[8][uconn["bin_ab"] == 0.0].max()) == 0.0
    # DPM 5-HT drives strictly stronger LTM w_slow consolidation than leak-only rest
    wps_gain_dpm = float((st_dpm[2] - st_in_tup[2])[bconn["bin_l"] > 0.0].mean())
    wps_gain_nodpm = float((st_nodpm[2] - st_in_tup[2])[bconn["bin_l"] > 0.0].mean())
    assert wps_gain_dpm > 3.0 * wps_gain_nodpm > 0.0
    # Bounds preserved
    for arr in st_dpm[:24]:
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= w_max


def test_extract_v2_eval_dn_spikes_bit_exact_and_weights_roundtrip(tmp_path):
    """Verify bit-exact 1 ms DN spike extraction vs `run_v2_unified_episode` and weight NPZ roundtrip."""
    connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 120
    kl_s = np.array(kl[:n_sub], dtype=np.float64)
    kr_s = np.array(kr[:n_sub], dtype=np.float64)
    d4_s = np.array(d4[:n_sub], dtype=np.float64)
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    ref = run_v2_unified_episode(
        kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=720140, regime="compartment_da",
        training=False, cfg=DEFAULT_V2_UNIFIED_CFG, connectomes=connectomes, embodied=False,
    )
    dn_1ms, downs_ext = extract_v2_eval_dn_spikes(
        kl_s, kr_s, d4_s, t_sub, seed=7201, rng_seed=720140, init_state=None,
        connectomes=connectomes, cfg=DEFAULT_V2_UNIFIED_CFG, regime="compartment_da",
    )
    assert dn_1ms.shape == (n_sub * 5, 4)
    assert dn_1ms.dtype == np.int8
    assert all(np.array_equal(a, b) for a, b in zip(ref["downs"], downs_ext))

    # Weights save/load roundtrip
    st = _init_weights_and_homeo(None, bconn, uconn, float(DEFAULT_V2_UNIFIED_CFG["w_max"]), int(DEFAULT_V2_UNIFIED_CFG["n_aud_relays"]))
    npz_path = tmp_path / "test_weights.npz"
    save_trained_weights_npz(npz_path, {7201: st}, {7201: st})
    assert npz_path.stat().st_size < 1_000_000
    loaded_a = load_trained_weights_npz(npz_path, 7201, "compartment_da")
    loaded_b = load_trained_weights_npz(npz_path, 7201, "global_da")
    assert len(loaded_a) == len(STATE_NAMES) == 27
    for a, b in zip(st, loaded_a):
        assert np.allclose(a, b, atol=1e-6)
    for a, b in zip(st, loaded_b):
        assert np.allclose(a, b, atol=1e-6)


def test_archived_level5_v2_spaced_training_results():
    """Verify archived `results/level5-v2-trained-001/` artifacts, OOS invariance, and embodied transfer."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.level5_v2_spaced_training` first to populate results/level5-v2-trained-001/")

    for fname in ("README.md", "summary.json", "study.json", "trained_v2_weights.npz"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    assert WEIGHTS_NPZ.stat().st_size < 10 * 1024 * 1024
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    readme = (OUT / "README.md").read_text(encoding="utf8")

    assert study["name"] == "level5-v2-trained-001"
    assert summary["train_splits"] == ["singles_train", "practice"]
    assert summary["eval_splits"] == ["singles", "chords", "song"]
    assert summary["all_seeds"] == list(ALL_SEEDS)

    # Verify trained_v2_weights.npz contains all 6 seeds for both regimes
    for s in ALL_SEEDS:
        st_a = load_trained_weights_npz(WEIGHTS_NPZ, int(s), "compartment_da")
        st_b = load_trained_weights_npz(WEIGHTS_NPZ, int(s), "global_da")
        assert len(st_a) == 27 and len(st_b) == 27

    # Regime A: 6-seed & untouched OOS invariants + single-pass improvements
    a6 = summary["regime_a_compartment_da"]["all_6seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    sp6 = summary["single_pass_v2_ref"]["all_6seed"]

    assert a6["singles"]["trained"]["lazer_acc"] > a6["singles"]["rotated"]["lazer_acc"]
    assert a6["singles"]["trained"]["exact_keys"] > 5.0 * a6["singles"]["rotated"]["exact_keys"]
    assert a6["singles"]["trained"]["exact_keys"] > sp6["singles"]["trained"]["exact_keys"] + 0.10
    assert a6["singles"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["chords_post"]["trained"]["lazer_acc"] > a6["chords_post"]["rotated"]["lazer_acc"]
    assert a6["chords_post"]["trained"]["chord_exact_keys"] > 2.0 * a6["chords_post"]["rotated"]["chord_exact_keys"]
    assert a6["chords_post"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["song"]["av_sync"]["lazer_acc"] > a6["song"]["rotated"]["lazer_acc"]
    assert a6["song"]["av_sync"]["exact_keys"] > 2.0 * a6["song"]["rotated"]["exact_keys"]
    assert a6["song"]["av_sync"]["exact_keys"] > sp6["song"]["av_sync"]["exact_keys"]
    assert a6["song"]["visual_off"]["lazer_acc"] < 0.01

    assert oos["singles"]["trained"]["lazer_acc"] > 0.40
    assert oos["singles"]["trained"]["exact_keys"] > 0.35
    assert oos["song"]["av_sync"]["lazer_acc"] > 0.39

    # Regime B (global_da): substantial multi-pass spaced climb over single-pass
    gb6 = summary["regime_b_global_da"]["all_6seed"]
    gb_sp = summary["single_pass_v2_global_da_ref"]
    assert gb6["singles"]["trained"]["lazer_acc"] > gb6["singles"]["rotated"]["lazer_acc"]
    assert gb6["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert gb6["chords_post"]["visual_off"]["lazer_acc"] < 0.01
    assert gb6["song"]["trained"]["lazer_acc"] > gb6["song"]["rotated"]["lazer_acc"]
    assert gb6["song"]["trained"]["lazer_acc"] > gb_sp["song"]["trained"]["lazer_acc"] + 0.04
    assert gb6["song"]["visual_off"]["lazer_acc"] < 0.01

    # Seed 7201 3D MuJoCo & MANC v1.2.3 transfer invariants
    mj = summary["seed7201_embodied_transfer"]
    for cond in ("zeroshot_1d_to_3d", "hybrid_1d_to_3d_practice", "manc_v123_3d_zeroshot"):
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > 0.38
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > mj[cond]["singles"]["rotated"]["lazer_acc"]
        assert mj[cond]["song"]["trained"]["lazer_acc"] > 0.35
        assert mj[cond]["song"]["trained"]["lazer_acc"] > mj[cond]["song"]["rotated"]["lazer_acc"]
        assert mj[cond]["song"]["visual_off"]["lazer_acc"] < 0.01
        assert mj[cond]["song"]["trained"]["peak_contact_n"] > 15.0
    for cond in ("zeroshot_1d_to_3d", "manc_v123_3d_zeroshot"):
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > 0.43
        assert mj[cond]["song"]["trained"]["lazer_acc"] > 0.40

    # README consistency check
    assert f"{a6['singles']['trained']['lazer_acc']*100:.2f}%" in readme
    assert f"{gb6['song']['trained']['lazer_acc']*100:.2f}%" in readme
