"""Tests for Level 5 v2 Champion Accuracy Push (`level5-v2-accuracy-001`)."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from behavior.core import UTILITY, WINDOWS
from synapses.bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from synapses.level5_embodied_closed_loop import _init_weights_and_homeo
from synapses.level5_v2_accuracy_push import (
    CHAMPION_SHAPING_SCHEDULE_A,
    CHAMPION_SHAPING_SCHEDULE_B,
    CHAMPION_V2_CFG,
    CHAMPION_V2_PATCH,
    EVAL_SPLITS,
    OUT,
    STATE_NAMES,
    TRAIN_SPLITS,
    WEIGHTS_NPZ,
    load_trained_weights_npz,
    save_trained_weights_npz,
    train_champion_seed,
    verify_champion_gates,
)
from synapses.level5_v2_shaping_training import OD9_UTILITY_6, OD9_WINDOWS_5, run_v2_shaping_episode
from synapses.level5_v2_unified import load_v2_connectomes, run_v2_unified_episode


def test_champion_all_19_biophysical_gates_pass():
    """Verify CHAMPION_V2_CFG passes ALL 19/19 open-loop & coupled biophysical gates (0 blank presses)."""
    conn = load_v2_connectomes()
    res = verify_champion_gates(conn, CHAMPION_V2_CFG)
    assert res["all_gates_passed"] is True, f"Failed gates: {[k for k, v in res['gates'].items() if not v]}"
    assert len(res["gates"]) == 19
    assert sum(res["gates"].values()) == 19
    z = res["details"]["v2_coupled_zero_spontaneous"]
    assert z["blank_1d_5s_downs"] == 0
    assert z["blank_3d_5s_downs"] == 0
    assert z["stripe_1d_steady_ge05s_downs"] == 0
    assert z["blank_3d_max_contact_n"] == 0.0


def test_strict_train_test_separation_and_schedule_invariants():
    """Verify strict train/test separation (`singles_train`, `practice` only) & 3-stage schedules."""
    assert TRAIN_SPLITS == ("singles_train", "practice")
    assert EVAL_SPLITS == ("singles", "chords", "song")
    assert set(TRAIN_SPLITS).isdisjoint(EVAL_SPLITS)

    src = inspect.getsource(train_champion_seed)
    assert 'load_any_bilateral_stream(seed, "singles_train")' in src
    assert 'load_any_bilateral_stream(seed, "practice")' in src
    assert 'load_any_bilateral_stream(seed, "chords")' not in src
    assert 'load_any_bilateral_stream(seed, "song")' not in src

    for sched in (CHAMPION_SHAPING_SCHEDULE_A, CHAMPION_SHAPING_SCHEDULE_B):
        stages = sched["stages"]
        assert len(stages) == 3
        for i in range(5):
            assert stages[0]["windows_5"][i] > stages[1]["windows_5"][i] > stages[2]["windows_5"][i]
        assert np.allclose(stages[2]["windows_5"], WINDOWS[:5])
        assert np.allclose(stages[2]["utility_6"], UTILITY)

    assert CHAMPION_V2_CFG["dn4_own_mix"] > 0.85
    assert CHAMPION_V2_CFG["aud_syn_scale"] > 0.10
    assert CHAMPION_V2_CFG["kc_syn_scale"] > 0.20


def test_champion_cfg_strict_causality():
    """Verify strict causality under CHAMPION_V2_CFG (future stimuli/targets cannot alter past downs)."""
    connectomes = load_v2_connectomes()
    kl, kr, d4, tk, _, _ = load_any_bilateral_stream(7201, "singles_train")
    n_sub = 400
    t_cut = 1000
    kls_a = np.array(kl[:n_sub], dtype=np.float64)
    krs_a = np.array(kr[:n_sub], dtype=np.float64)
    d4s_a = np.array(d4[:n_sub], dtype=np.float64)
    ts_a = [t[t <= n_sub * 5] for t in tk]

    kls_b = kls_a.copy(); krs_b = krs_a.copy(); d4s_b = d4s_a.copy()
    kls_b[t_cut // 5 :] = 0.0; krs_b[t_cut // 5 :] = 0.0; d4s_b[t_cut // 5 :] = 0.0
    ts_b = [t[t <= t_cut] for t in ts_a]

    ra = run_v2_shaping_episode(
        kls_a, krs_a, d4s_a, ts_a, seed=7201, rng_seed=720111,
        regime="compartment_da", training=True, cfg=CHAMPION_V2_CFG,
        connectomes=connectomes, shaping_windows_5=OD9_WINDOWS_5, shaping_utility_6=OD9_UTILITY_6,
    )
    rb = run_v2_shaping_episode(
        kls_b, krs_b, d4s_b, ts_b, seed=7201, rng_seed=720111,
        regime="compartment_da", training=True, cfg=CHAMPION_V2_CFG,
        connectomes=connectomes, shaping_windows_5=OD9_WINDOWS_5, shaping_utility_6=OD9_UTILITY_6,
    )
    for da, db in zip(ra["downs"], rb["downs"]):
        assert np.array_equal(da[da <= t_cut], db[db <= t_cut])


def test_champion_weights_npz_roundtrip(tmp_path):
    """Verify champion weight archive save/load roundtrip and compact size."""
    connectomes = load_v2_connectomes()
    bconn, uconn, _dconn, _cconn = connectomes
    st = _init_weights_and_homeo(
        None, bconn, uconn, float(CHAMPION_V2_CFG["w_max"]), int(CHAMPION_V2_CFG["n_aud_relays"])
    )
    npz_path = tmp_path / "champion_weights_test.npz"
    save_trained_weights_npz(npz_path, {7201: st}, {7201: st})
    assert npz_path.stat().st_size < 1_000_000
    la = load_trained_weights_npz(npz_path, 7201, "compartment_da")
    lb = load_trained_weights_npz(npz_path, 7201, "global_da")
    assert len(la) == len(STATE_NAMES) == 27
    for a, b in zip(st, la):
        assert np.allclose(a, b, atol=1e-6)
    for a, b in zip(st, lb):
        assert np.allclose(a, b, atol=1e-6)


def test_archived_level5_v2_accuracy_push_results():
    """Verify archived `results/level5-v2-accuracy-001/` artifacts, 6-seed OOS, mutants & MANC 3D transfer."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.level5_v2_accuracy_push` first to populate results/level5-v2-accuracy-001/")

    for fname in ("README.md", "summary.json", "study.json", "champion_v2_weights.npz"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    assert WEIGHTS_NPZ.stat().st_size < 10 * 1024 * 1024
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-v2-accuracy-001"
    assert summary["all_gates_passed"] is True
    assert sum(summary["gates"].values()) == 19
    assert summary["train_splits"] == ["singles_train", "practice"]
    assert summary["eval_splits"] == ["singles", "chords", "song"]
    assert summary["all_seeds"] == list(ALL_SEEDS)

    for s in ALL_SEEDS:
        assert len(load_trained_weights_npz(WEIGHTS_NPZ, int(s), "compartment_da")) == 27
        assert len(load_trained_weights_npz(WEIGHTS_NPZ, int(s), "global_da")) == 27

    a6 = summary["regime_a_compartment_da"]["all_6seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    sh6 = summary["references"]["v2_shaping_default_all_6seed"]

    # Selectivity & visual-off controls
    assert a6["singles"]["trained"]["lazer_acc"] > a6["singles"]["rotated"]["lazer_acc"]
    assert a6["singles"]["trained"]["exact_keys"] > 5.0 * a6["singles"]["rotated"]["exact_keys"]
    assert a6["singles"]["visual_off"]["lazer_acc"] < 0.02

    assert a6["chords_post"]["trained"]["lazer_acc"] > a6["chords_post"]["rotated"]["lazer_acc"]
    assert a6["chords_post"]["trained"]["chord_exact_keys"] > 2.0 * a6["chords_post"]["rotated"]["chord_exact_keys"]
    assert a6["chords_post"]["visual_off"]["lazer_acc"] < 0.02

    assert a6["song"]["av_sync"]["lazer_acc"] > a6["song"]["rotated"]["lazer_acc"]
    assert a6["song"]["av_sync"]["exact_keys"] > 2.0 * a6["song"]["rotated"]["exact_keys"]
    assert a6["song"]["visual_off"]["lazer_acc"] < 0.02

    # Broke the ~40% miss ceiling on singles & beat baseline shaping on accuracy/exact/utility
    si_miss_rate = a6["singles"]["trained"]["misses_total"] / a6["singles"]["trained"]["notes_total"]
    sh_miss_rate = sh6["singles"]["trained"]["misses_total"] / sh6["singles"]["trained"]["notes_total"]
    assert si_miss_rate < 0.30, f"Expected singles miss rate < 30%, got {si_miss_rate*100:.1f}%"
    assert si_miss_rate < sh_miss_rate - 0.08
    assert a6["singles"]["trained"]["utility"] > 0.05
    assert oos["singles"]["trained"]["lazer_acc"] > 0.44
    assert oos["singles"]["trained"]["exact_keys"] > 0.45

    # Mutant verification on Seed 7201 confirms intact biology matters
    ko = summary["seed7201_knockouts"]
    s7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]["singles"]["trained"]["lazer_acc"]
    assert ko["fumin_ddat_ko"]["singles"]["trained"]["lazer_acc"] < s7201 - 0.10
    assert ko["no_cacophony_ca"]["singles"]["trained"]["lazer_acc"] < s7201 - 0.05
    for kname in ("fumin_ddat_ko", "no_nitric_oxide", "no_cacophony_ca", "no_shaker_ia"):
        assert kname in ko

    # Seed 7201 MANC v1.2.3 + 3D MuJoCo transfer invariants
    mj = summary["seed7201_embodied_transfer"]
    for cond in ("stylized_20_mujoco_3d_tethered", "manc_v123_3d_tethered", "manc_v123_3d_compliant"):
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > 0.40
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > mj[cond]["singles"]["rotated"]["lazer_acc"]
        assert mj[cond]["singles"]["visual_off"]["lazer_acc"] < 0.02
        assert mj[cond]["song"]["trained"]["lazer_acc"] > 0.35
        assert mj[cond]["song"]["visual_off"]["lazer_acc"] < 0.02
    assert mj["manc_v123_3d_compliant"]["song"]["trained"]["max_abs_pitch_deg"] > 0.5
