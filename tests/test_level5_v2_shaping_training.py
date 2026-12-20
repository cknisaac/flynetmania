"""Tests for Level 5 v2 3-Stage Behavioral Shaping (`level5-v2-shaping-001`)."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from behavior.core import UTILITY, WINDOWS
from synapses.bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from synapses.level5_embodied_closed_loop import _init_weights_and_homeo
from synapses.level5_v2_shaping_training import (
    EVAL_SPLITS,
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    OUT,
    REGIME_A_SHAPING_SCHEDULE,
    REGIME_B_SHAPING_SCHEDULE,
    STATE_NAMES,
    TRAIN_SPLITS,
    WEIGHTS_NPZ,
    _judge_shaping,
    load_trained_weights_npz,
    run_v2_shaping_episode,
    save_trained_weights_npz,
    train_shaping_seed,
)
from synapses.level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    load_v2_connectomes,
    run_v2_unified_episode,
)


def test_bit_exact_od9_equivalence_both_regimes():
    """Verify bit-exactness to `level5_v2_unified` when passed standard OD9 `(WINDOWS[:5], UTILITY)`."""
    connectomes = load_v2_connectomes()
    kl, kr, d4, tk, _, _ = load_any_bilateral_stream(7201, "practice")
    n_sub = 600
    kls = np.array(kl[:n_sub], dtype=np.float64)
    krs = np.array(kr[:n_sub], dtype=np.float64)
    d4s = np.array(d4[:n_sub], dtype=np.float64)
    ts = [t[t <= n_sub * 5] for t in tk]

    for regime in ("compartment_da", "global_da"):
        ref = run_v2_unified_episode(
            kls, krs, d4s, ts, seed=7201, rng_seed=720199,
            regime=regime, training=True, cfg=DEFAULT_V2_UNIFIED_CFG,
            connectomes=connectomes, embodied=False,
        )
        shp = run_v2_shaping_episode(
            kls, krs, d4s, ts, seed=7201, rng_seed=720199,
            regime=regime, training=True, cfg=DEFAULT_V2_UNIFIED_CFG,
            connectomes=connectomes,
            shaping_windows_5=OD9_WINDOWS_5,
            shaping_utility_6=OD9_UTILITY_6,
        )
        assert all(np.array_equal(a, b) for a, b in zip(ref["downs"], shp["downs"]))
        assert all(np.array_equal(a, b) for a, b in zip(ref["ups"], shp["ups"]))
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref["state"], shp["state"]))
        assert max_diff == 0.0, f"Expected 0.0 state diff for {regime}, got {max_diff}"


def test_strict_train_test_separation_and_3stage_monotonicity():
    """Verify strict train/test separation and narrowing Stage 1 -> Stage 2 -> Stage 3 schedules."""
    assert TRAIN_SPLITS == ("singles_train", "practice")
    assert EVAL_SPLITS == ("singles", "chords", "song")
    assert set(TRAIN_SPLITS).isdisjoint(EVAL_SPLITS)

    src = inspect.getsource(train_shaping_seed)
    assert 'load_any_bilateral_stream(seed, "singles_train")' in src
    assert 'load_any_bilateral_stream(seed, "practice")' in src
    for held_out in EVAL_SPLITS:
        assert f'load_any_bilateral_stream(seed, "{held_out}")' not in src

    for sched in (REGIME_A_SHAPING_SCHEDULE, REGIME_B_SHAPING_SCHEDULE):
        stages = sched["stages"]
        assert len(stages) == 3
        # Stage 1 -> Stage 2 -> Stage 3 windows strictly narrow
        for i in range(5):
            assert stages[0]["windows_5"][i] > stages[1]["windows_5"][i] > stages[2]["windows_5"][i]
        # Stage 3 is exact OD9
        assert np.allclose(stages[2]["windows_5"], WINDOWS[:5])
        assert np.allclose(stages[2]["utility_6"], UTILITY)
        # Stage 1 off-center rewards are strictly more generous than OD9
        assert stages[0]["utility_6"][3] > UTILITY[3]
        assert stages[0]["utility_6"][4] > UTILITY[4]


def test_stage1_judge_and_strict_causality():
    """Verify Stage 1 rewards late-but-close hits positively and preserves strict causality."""
    s1 = REGIME_A_SHAPING_SCHEDULE["stages"][0]
    w5 = np.asarray(s1["windows_5"], dtype=np.float64)
    u6 = np.asarray(s1["utility_6"], dtype=np.float64)

    # +145 ms is an OD9 miss (WINDOWS[4]=124.5), but Stage 1 rewards it positively (tier 4 -> +0.38)
    assert _judge_shaping(145.0, OD9_WINDOWS_5) == 5
    outc_s1 = _judge_shaping(145.0, w5)
    assert outc_s1 == 4
    assert u6[outc_s1] > 0.0

    # Strict causality: changing targets or visual inputs after t_cut cannot affect downs <= t_cut
    connectomes = load_v2_connectomes()
    kl, kr, d4, tk, _, _ = load_any_bilateral_stream(7201, "singles_train")
    n_sub = 400
    t_cut = 1000  # 200 frames
    kls_a = np.array(kl[:n_sub], dtype=np.float64)
    krs_a = np.array(kr[:n_sub], dtype=np.float64)
    d4s_a = np.array(d4[:n_sub], dtype=np.float64)
    ts_a = [t[t <= n_sub * 5] for t in tk]

    kls_b = kls_a.copy()
    krs_b = krs_a.copy()
    d4s_b = d4s_a.copy()
    kls_b[t_cut // 5 :] = 0.0
    krs_b[t_cut // 5 :] = 0.0
    d4s_b[t_cut // 5 :] = 0.0
    ts_b = [t[t <= t_cut] for t in ts_a]

    ra = run_v2_shaping_episode(
        kls_a, krs_a, d4s_a, ts_a, seed=7201, rng_seed=720111,
        regime="compartment_da", training=True, cfg=DEFAULT_V2_UNIFIED_CFG,
        connectomes=connectomes, shaping_windows_5=w5, shaping_utility_6=u6,
    )
    rb = run_v2_shaping_episode(
        kls_b, krs_b, d4s_b, ts_b, seed=7201, rng_seed=720111,
        regime="compartment_da", training=True, cfg=DEFAULT_V2_UNIFIED_CFG,
        connectomes=connectomes, shaping_windows_5=w5, shaping_utility_6=u6,
    )
    for da, db in zip(ra["downs"], rb["downs"]):
        assert np.array_equal(da[da <= t_cut], db[db <= t_cut])


def test_weights_npz_roundtrip(tmp_path):
    """Verify shaping weight archive save/load roundtrip and compact size."""
    connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    st = _init_weights_and_homeo(
        None, bconn, uconn, float(DEFAULT_V2_UNIFIED_CFG["w_max"]), int(DEFAULT_V2_UNIFIED_CFG["n_aud_relays"])
    )
    npz_path = tmp_path / "shaping_weights_test.npz"
    save_trained_weights_npz(npz_path, {7201: st}, {7201: st})
    assert npz_path.stat().st_size < 1_000_000
    la = load_trained_weights_npz(npz_path, 7201, "compartment_da")
    lb = load_trained_weights_npz(npz_path, 7201, "global_da")
    assert len(la) == len(STATE_NAMES) == 27
    for a, b in zip(st, la):
        assert np.allclose(a, b, atol=1e-6)
    for a, b in zip(st, lb):
        assert np.allclose(a, b, atol=1e-6)


def test_archived_level5_v2_shaping_results():
    """Verify archived `results/level5-v2-shaping-001/` artifacts, 6-seed OOS controls, and MANC 3D transfer."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.level5_v2_shaping_training` first to populate results/level5-v2-shaping-001/")

    for fname in ("README.md", "summary.json", "study.json", "shaping_v2_weights.npz"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    assert WEIGHTS_NPZ.stat().st_size < 10 * 1024 * 1024
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    readme = (OUT / "README.md").read_text(encoding="utf8")

    assert study["name"] == "level5-v2-shaping-001"
    assert summary["train_splits"] == ["singles_train", "practice"]
    assert summary["eval_splits"] == ["singles", "chords", "song"]
    assert summary["all_seeds"] == list(ALL_SEEDS)

    for s in ALL_SEEDS:
        assert len(load_trained_weights_npz(WEIGHTS_NPZ, int(s), "compartment_da")) == 27
        assert len(load_trained_weights_npz(WEIGHTS_NPZ, int(s), "global_da")) == 27

    # Regime A: 6-seed & untouched OOS invariants + recall/accuracy checks
    a6 = summary["regime_a_compartment_da"]["all_6seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    prog_a = summary["regime_a_compartment_da"]["stage_progression_6seed"]
    assert len(prog_a) == 4  # Initial + Stage 1 + Stage 2 + Stage 3

    assert a6["singles"]["trained"]["lazer_acc"] > a6["singles"]["rotated"]["lazer_acc"]
    assert a6["singles"]["trained"]["exact_keys"] > 5.0 * a6["singles"]["rotated"]["exact_keys"]
    assert a6["singles"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["chords_post"]["trained"]["lazer_acc"] > a6["chords_post"]["rotated"]["lazer_acc"]
    assert a6["chords_post"]["trained"]["chord_exact_keys"] > 2.0 * a6["chords_post"]["rotated"]["chord_exact_keys"]
    assert a6["chords_post"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["song"]["av_sync"]["lazer_acc"] > a6["song"]["rotated"]["lazer_acc"]
    assert a6["song"]["av_sync"]["exact_keys"] > 2.0 * a6["song"]["rotated"]["exact_keys"]
    assert a6["song"]["visual_off"]["lazer_acc"] < 0.01

    assert oos["singles"]["trained"]["lazer_acc"] > 0.40
    assert oos["singles"]["trained"]["exact_keys"] > 0.35
    assert oos["song"]["av_sync"]["lazer_acc"] > 0.39

    # Judgment breakdown totals sum to notes_total
    for ph, arm in (("singles", "trained"), ("chords_post", "trained"), ("song", "av_sync")):
        assert sum(a6[ph][arm]["judgment_counts_total"]) == a6[ph][arm]["notes_total"]

    # Regime B (global_da): 6-seed invariants
    gb6 = summary["regime_b_global_da"]["all_6seed"]
    prog_b = summary["regime_b_global_da"]["stage_progression_6seed"]
    assert len(prog_b) == 4
    assert gb6["singles"]["trained"]["lazer_acc"] > gb6["singles"]["rotated"]["lazer_acc"]
    assert gb6["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert gb6["chords_post"]["visual_off"]["lazer_acc"] < 0.01
    assert gb6["song"]["trained"]["lazer_acc"] > gb6["song"]["rotated"]["lazer_acc"]
    assert gb6["song"]["visual_off"]["lazer_acc"] < 0.01

    # Seed 7201 3D MuJoCo & MANC v1.2.3 (tethered + compliant) zero-shot transfer
    mj = summary["seed7201_embodied_transfer"]
    for cond in ("stylized_20_mujoco_3d_tethered", "manc_v123_3d_tethered", "manc_v123_3d_compliant"):
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > 0.38
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > mj[cond]["singles"]["rotated"]["lazer_acc"]
        assert mj[cond]["song"]["trained"]["lazer_acc"] > 0.35
        assert mj[cond]["song"]["trained"]["lazer_acc"] > mj[cond]["song"]["rotated"]["lazer_acc"]
        assert mj[cond]["song"]["visual_off"]["lazer_acc"] < 0.01
        assert mj[cond]["singles"]["trained"]["peak_contact_n"] > 10.0

    # README consistency
    assert f"{a6['singles']['trained']['lazer_acc']*100:.2f}%" in readme
    assert f"{gb6['song']['trained']['lazer_acc']*100:.2f}%" in readme
