"""Tests for Level 5 v2 Unified Biological Brain (`level5-v2-unified-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_cx_pfl3_steering import summarize_cx_pfl3_connectome
from synapses.level5_spiking_dan_no import summarize_dan_micro_connectome
from synapses.level5_unified_bio import summarize_unified_connectome
from synapses.level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    OUT,
    load_v2_connectomes,
    run_v2_unified_episode,
    verify_all_v2_gates,
    verify_v2_chunk5ms_vs_1ms_equivalence,
    verify_v2_coupled_zero_spontaneous,
)


def test_v2_connectomes_and_config_integrity():
    """Verify combined FlyWire FAFB v783 connectomes (MB+LAL+DAN323+CX229) and un-tweaked config."""
    _bconn, uconn, dconn, cconn = load_v2_connectomes()
    an_u = summarize_unified_connectome(uconn)
    an_d = summarize_dan_micro_connectome(dconn)
    an_c = summarize_cx_pfl3_connectome(cconn)

    assert an_u["n_total_kcs"] == 423
    assert an_u["n_kcgd"] == 295
    assert an_u["n_kcabp"] == 128
    assert an_u["n_lal_in"] == 18

    assert an_d["n_dan_total"] == 323
    assert an_d["n_ppl1"] == 16
    assert an_d["n_pam"] == 307

    assert an_c["n_fb_cells"] == 49
    assert an_c["n_col_cells"] == 156
    assert an_c["n_pfl3_cells"] == 24
    # Strictly zero direct CX PFL3 projection onto DNp42_L / DNg13_L (cols 0, 1)
    assert list(str(x) for x in cconn["dn6_names"][:2]) == ["DNp42_L", "DNg13_L"]
    assert float(np.abs(cconn["pfl3_to_dn6_w"][:, :2]).max()) == 0.0

    # Published Upgrade A / B / C parameters preserved intact
    assert DEFAULT_V2_UNIFIED_CFG["ddat_km_uM"] == 0.25
    assert DEFAULT_V2_UNIFIED_CFG["ddat_vmax_uM_s"] == 0.19
    assert DEFAULT_V2_UNIFIED_CFG["g_bar_a_kc_ns"] == 7.0
    assert DEFAULT_V2_UNIFIED_CFG["g_bar_a_dn_ns"] == 6.0
    assert DEFAULT_V2_UNIFIED_CFG["enable_cx_pfl3"] is True


def test_all_19_v2_biophysical_gates_live():
    """Verify all 19 open-loop & coupled verification gates pass simultaneously."""
    connectomes = load_v2_connectomes()
    res = verify_all_v2_gates(connectomes, DEFAULT_V2_UNIFIED_CFG)
    assert res["all_gates_passed"] is True
    assert len(res["gates"]) == 19
    assert all(res["gates"].values())

    d = res["details"]
    assert d["ddat_michaelis_menten"]["fumin_t_half_s"] > 10.0 * d["ddat_michaelis_menten"]["wt_t_half_s"]
    assert d["cacophony_ca"]["cac_ko_pairing_ltd_elimination_frac"] > 0.90
    assert d["kc423_ion_gap_stability"]["decode_423_combined"] >= 0.98
    assert d["cx_epg_resting_tone"]["dnp42_direct_g_ns"] == 0.0
    assert d["cx_epg_resting_tone"]["dng13_direct_g_ns"] == 0.0
    assert d["cx_pfl3_opponent_steering"]["curve"]["-90"]["lr_diff_hz"] < 0.0
    assert d["cx_pfl3_opponent_steering"]["curve"]["90"]["lr_diff_hz"] > 0.0
    assert d["coba_vnc_motor"]["taps_10hz_count"] == 10
    assert d["real_3d_keycap_actuation"]["natural_hold_ms"] < d["real_3d_keycap_actuation"]["feco_ablated_hold_ms"]
    assert d["real_3d_keycap_actuation"]["peak_contact_n"] > 10.0


def test_v2_5ms_equivalence_causality_and_zero_spontaneous():
    """Verify bit-exact 5 ms vs 1 ms stepping, strict future-cutoff causality, voltage bounds, and blank silence."""
    connectomes = load_v2_connectomes()

    g5 = verify_v2_chunk5ms_vs_1ms_equivalence(connectomes, DEFAULT_V2_UNIFIED_CFG)
    assert g5["passed"] is True
    assert g5["modes"]["1d_vnc"]["bit_exact"] is True
    assert g5["modes"]["3d_tethered"]["bit_exact"] is True
    assert g5["modes"]["3d_compliant"]["bit_exact"] is True

    gz = verify_v2_coupled_zero_spontaneous(connectomes, DEFAULT_V2_UNIFIED_CFG)
    assert gz["passed"] is True
    assert gz["blank_1d_5s_downs"] == 0
    assert gz["stripe_1d_steady_ge05s_downs"] == 0
    assert gz["blank_3d_5s_downs"] == 0
    assert gz["blank_3d_max_contact_n"] == 0.0

    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 300
    f_cut = 150
    t_cut_ms = f_cut * 5
    kl_a = np.array(kl[:n_sub], dtype=np.float64)
    kr_a = np.array(kr[:n_sub], dtype=np.float64)
    d4_a = np.array(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy(); kr_b = kr_a.copy(); d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0; kr_b[f_cut:] = 0.0; d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    for regime, emb in (("compartment_da", False), ("global_da", False), ("compartment_da", True)):
        ea = run_v2_unified_episode(
            kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, regime=regime,
            training=True, connectomes=connectomes, embodied=emb, mode="tethered", step_mode="5ms",
        )
        eb = run_v2_unified_episode(
            kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, regime=regime,
            training=True, connectomes=connectomes, embodied=emb, mode="tethered", step_mode="5ms",
        )
        for k in range(4):
            assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= eb["v_min_mv"] <= eb["v_max_mv"] <= E_EXC_MV


def test_archived_level5_v2_unified_results():
    """Verify archived `results/level5-v2-unified-001/` artifacts, 6-seed OOS, knockouts, and 3D hybrid results."""
    summary_path = OUT / "summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.level5_v2_unified` first to populate results/level5-v2-unified-001/")

    for fname in ("README.md", "summary.json", "study.json"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-v2-unified-001"
    assert summary["all_gates_passed"] is True
    assert len(summary["gates"]) == 19
    assert all(summary["gates"].values())
    assert summary["dev_seeds"] == [7201, 7202, 7203]
    assert summary["oos_seeds"] == [7301, 7302, 7303]
    assert summary["all_seeds"] == [7201, 7202, 7203, 7301, 7302, 7303]

    # Regime A 6-seed & untouched OOS invariants
    a6 = summary["regime_a_compartment_da"]["all_6seed"]
    oos = summary["regime_a_compartment_da"]["oos_3seed"]
    v1 = summary["baseline_v1_ref"]["all_6seed"]

    assert a6["singles"]["trained"]["lazer_acc"] >= v1["singles"]["trained"]["lazer_acc"]
    assert a6["singles"]["trained"]["lazer_acc"] > a6["singles"]["rotated"]["lazer_acc"]
    assert a6["singles"]["trained"]["exact_keys"] > 4.0 * a6["singles"]["rotated"]["exact_keys"]
    assert a6["singles"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["chords_post"]["trained"]["lazer_acc"] >= v1["chords_post"]["trained"]["lazer_acc"]
    assert a6["chords_post"]["trained"]["lazer_acc"] > a6["chords_post"]["rotated"]["lazer_acc"]
    assert a6["chords_post"]["trained"]["chord_exact_keys"] > 2.0 * a6["chords_post"]["rotated"]["chord_exact_keys"]
    assert a6["chords_post"]["visual_off"]["lazer_acc"] < 0.01

    assert a6["song"]["av_sync"]["lazer_acc"] > a6["song"]["rotated"]["lazer_acc"]
    assert a6["song"]["av_sync"]["exact_keys"] > 2.0 * a6["song"]["rotated"]["exact_keys"]
    assert a6["song"]["visual_off"]["lazer_acc"] < 0.01

    assert oos["singles"]["trained"]["lazer_acc"] > 0.35
    assert oos["chords_post"]["trained"]["lazer_acc"] > 0.35
    assert oos["song"]["av_sync"]["lazer_acc"] > 0.35

    # Regime B global_da credit-assignment gap
    gda = summary["regime_b_global_da"]
    assert gda["seeds"] == [7201, 7202, 7203]
    assert gda["mean"]["singles"]["trained"]["lazer_acc"] < 0.30
    assert gda["mean"]["chords_post"]["trained"]["lazer_acc"] < 0.30

    # Seed 7201 biophysical knockouts
    ko = summary["seed7201_knockouts"]
    i7 = summary["regime_a_compartment_da"]["per_seed"]["7201"]
    for name in ("fumin_ddat_ko", "no_nitric_oxide", "no_cacophony_ca", "no_gap_junctions", "no_shaker_ia", "no_cx_pfl3"):
        assert name in ko
    assert i7["singles"]["trained"]["lazer_acc"] - ko["fumin_ddat_ko"]["singles"]["trained"]["lazer_acc"] > 0.15
    assert i7["singles"]["trained"]["lazer_acc"] - ko["no_cacophony_ca"]["singles"]["trained"]["lazer_acc"] > 0.10
    assert i7["chords_post"]["trained"]["lazer_acc"] - ko["no_cacophony_ca"]["chords_post"]["trained"]["lazer_acc"] > 0.10

    # Seed 7201 3D MuJoCo hybrid check
    mj = summary["seed7201_mujoco_hybrid"]
    for cond in ("zeroshot_1d_to_3d", "hybrid_1d_to_3d_practice"):
        assert mj[cond]["singles"]["trained"]["lazer_acc"] > 0.35
        assert mj[cond]["chords_post"]["trained"]["lazer_acc"] > 0.33
        assert mj[cond]["song"]["trained"]["lazer_acc"] > 0.35
        assert mj[cond]["song"]["trained"]["lazer_acc"] > mj[cond]["song"]["rotated"]["lazer_acc"]
        assert mj[cond]["song"]["visual_off"]["lazer_acc"] < 0.01
        assert max(mj[cond]["song"]["trained"]["peak_contact_n"] if isinstance(mj[cond]["song"]["trained"]["peak_contact_n"], list) else [mj[cond]["song"]["trained"]["peak_contact_n"]]) > 15.0
