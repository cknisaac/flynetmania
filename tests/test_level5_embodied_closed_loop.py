"""Tests for Level 5 Upgrade D: Live Closed-Loop Unified Brain + 3D MuJoCo Fly Legs."""
from __future__ import annotations

import json

import numpy as np
import pytest

from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_embodied_closed_loop import (
    OUT,
    run_level5_embodied_episode,
    verify_gate1_1d_bit_exactness,
    verify_gate2_chunk5ms_vs_1ms_equivalence,
    verify_gate3_real_3d_keycap_actuation,
    verify_gate4_zero_spontaneous,
)
from synapses.level5_unified_bio import CONNECTOME_NPZ, load_unified_connectome


def test_1d_bit_exactness_vs_level5_unified_bio():
    """Verify modularized engine in 1D mode matches `level5_unified_bio` bit-for-bit."""
    uconn = load_unified_connectome(CONNECTOME_NPZ)
    res = verify_gate1_1d_bit_exactness(uconn)
    assert res["passed"] is True
    assert res["checks"]["compartment_da"] is True
    assert res["checks"]["global_da"] is True


def test_5ms_causal_chunking_vs_1ms_bit_exact():
    """Verify 5 ms causal block synchronization matches 1 ms interleaved stepping bit-for-bit."""
    uconn = load_unified_connectome(CONNECTOME_NPZ)
    res = verify_gate2_chunk5ms_vs_1ms_equivalence(uconn)
    assert res["passed"] is True
    assert res["modes"]["tethered"]["bit_exact"] is True
    assert res["modes"]["compliant"]["bit_exact"] is True


def test_real_3d_keycap_actuation_and_feco():
    """Verify real MuJoCo 3D keycap actuation, FeCO release sharpening, and compliant thorax tilt."""
    res = verify_gate3_real_3d_keycap_actuation()
    assert res["passed"] is True
    assert 20 <= res["actuation_latency_1ms"] <= 35
    assert 20 <= res["actuation_latency_poll_ms"] <= 35
    assert 15 <= res["contact_onset_ms"] < res["actuation_latency_1ms"]
    assert res["natural_hold_ms"] < res["feco_ablated_hold_ms"]
    assert res["peak_contact_n"] > 10.0
    assert res["burst_500ms_hold_ms"] >= 480
    assert res["quad_compliant_pitch_deg"] > 1.5


def test_closed_loop_causality_and_zero_spontaneous():
    """Verify live closed-loop causality, bounded COBA voltages, and zero spontaneous presses."""
    uconn = load_unified_connectome(CONNECTOME_NPZ)
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5
    kl_a = np.array(kl[:n_sub], dtype=np.float64)
    kr_a = np.array(kr[:n_sub], dtype=np.float64)
    d4_a = np.array(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy()
    kr_b = kr_a.copy()
    d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0
    kr_b[f_cut:] = 0.0
    d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    for mname in ("tethered", "compliant"):
        ea = run_level5_embodied_episode(
            kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
            unified_conn=uconn, embodied=True, mode=mname, step_mode="5ms", record_traces=True,
        )
        eb = run_level5_embodied_episode(
            kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, training=True,
            unified_conn=uconn, embodied=True, mode=mname, step_mode="5ms", record_traces=True,
        )
        assert np.array_equal(ea["key_5ms"][:f_cut], eb["key_5ms"][:f_cut])
        assert np.array_equal(ea["cf_5ms"][:f_cut], eb["cf_5ms"][:f_cut])
        assert np.array_equal(ea["feco_5ms"][:f_cut], eb["feco_5ms"][:f_cut])
        assert np.array_equal(ea["tilt_5ms"][:f_cut], eb["tilt_5ms"][:f_cut])
        for k in range(4):
            assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= eb["v_min_mv"] <= eb["v_max_mv"] <= E_EXC_MV

    g4 = verify_gate4_zero_spontaneous(uconn)
    assert g4["passed"] is True
    assert g4["blank"]["tethered"]["downs"] == 0
    assert g4["blank"]["compliant"]["downs"] == 0
    assert g4["steady_stripe_ge05s_downs"] == 0


def test_archived_level5_embodied_results():
    """Verify archived `results/level5-embodied-001/` artifacts and embodied learning performance."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.level5_embodied_closed_loop` first to populate results/level5-embodied-001/")

    for fname in ("README.md", "summary.json", "study.json"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-embodied-001"
    assert summary["all_passed"] is True
    assert all(summary["gates"].values())
    assert summary["tethered_seeds"] == [7201, 7202, 7203]

    tm = summary["tethered_3seed_mean"]["embodied_trained"]
    assert tm["singles"]["trained"]["lazer_acc"] > 0.30
    assert tm["singles"]["trained"]["exact_keys"] > 2.5 * tm["singles"]["rotated"]["exact_keys"]
    assert tm["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert tm["chords_post"]["trained"]["chord_exact_keys"] > 1.5 * tm["chords_post"]["rotated"]["chord_exact_keys"]
    assert tm["song"]["trained"]["lazer_acc"] > tm["song"]["rotated"]["lazer_acc"]
    assert tm["song"]["trained"]["exact_keys"] > tm["song"]["rotated"]["exact_keys"]
    assert tm["song"]["visual_off"]["lazer_acc"] < 0.01

    c7 = summary["compliant_7201"]["embodied_trained"]
    assert c7["song"]["trained"]["max_abs_pitch_deg"] > 1.5
    assert c7["song"]["visual_off"]["lazer_acc"] < 0.01
