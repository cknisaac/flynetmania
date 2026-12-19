"""Tests for Level 5 Upgrade C: Real FlyWire FAFB v783 Central Complex Steering Loop (`level5-cx-pfl3-001`)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_cx_pfl3_steering import (
    CX_CONNECTOME_NPZ,
    DEFAULT_CX_PFL3_CFG,
    OUT,
    load_cx_pfl3_connectome,
    run_cx_pfl3_level5_episode,
    summarize_cx_pfl3_connectome,
    verify_cx_pfl3_gates,
)
from synapses.level5_unified_bio import DEFAULT_UNIFIED_CFG, load_unified_connectome, run_unified_level5_episode


def test_cx_pfl3_connectome_integrity():
    """Verify exact FlyWire FAFB v783 CX matrices (17 MBON -> 49 FB -> 156 FC2/hDelta -> 24 PFL3 -> DN6 + LAL18)."""
    assert CX_CONNECTOME_NPZ.exists(), f"Missing {CX_CONNECTOME_NPZ}"
    conn = load_cx_pfl3_connectome(CX_CONNECTOME_NPZ)
    an = summarize_cx_pfl3_connectome(conn)

    assert an["n_mbon17"] == 17
    assert an["mbon17_to_pfl3_direct_syn"] == 0
    assert an["n_mbon_with_cx_output"] == 10
    assert an["mbon17_to_fb_total_syn"] == 696
    assert an["n_fb_cells"] == 49
    assert an["n_fc2_cells"] == 85
    assert an["n_hdelta_cells"] == 71
    assert an["n_col_cells"] == 156
    assert an["n_epg_cells"] == 47
    assert an["n_pfl3_cells"] == 24
    assert an["n_pfl3_lr"] == [12, 12]

    # Zero CX outputs for the 7 uncoupled MBONs
    for mn in ("MBON32_L", "MBON32_R", "MBON01_R", "MBON07_L", "MBON07_R", "MBON14_L", "MBON14_R"):
        assert an["per_mbon"][mn]["direct_to_fb_syn"] == 0
        assert an["per_mbon"][mn]["direct_to_pfl3_syn"] == 0

    # Strict contralateral PFL3 -> DNa02/DNa03 steering specificity; zero direct to DNg13_L / DNp42_L
    dn = an["pfl3_to_dn_table"]
    assert dn["DNa02_R"]["from_pfl3_L"] == 279 and dn["DNa02_R"]["from_pfl3_R"] == 0
    assert dn["DNa03_R"]["from_pfl3_L"] == 249 and dn["DNa03_R"]["from_pfl3_R"] == 0
    assert dn["DNa03_R"]["from_pfl2_total"] == 726
    assert dn["DNa02_L"]["from_pfl3_L"] == 0 and dn["DNa02_L"]["from_pfl3_R"] == 266
    assert dn["DNa03_L"]["from_pfl3_L"] == 0 and dn["DNa03_L"]["from_pfl3_R"] == 277
    assert dn["DNa03_L"]["from_pfl2_total"] == 809
    assert dn["DNg13_L"]["from_pfl3_total"] == 0 and dn["DNg13_L"]["from_pfl2_total"] == 0
    assert dn["DNp42_L"]["from_pfl3_total"] == 0 and dn["DNp42_L"]["from_pfl2_total"] == 0

    # PFL3 -> LAL_IN18 premotor contacts
    lal = an["pfl3_to_lal18_table"]
    assert lal["LAL040_L"]["from_pfl3_R"] == 603
    assert lal["CB0757_R"]["from_pfl3_L"] == 267
    assert lal["CB0757_L"]["from_pfl3_R"] == 174
    assert lal["LAL046_R"]["from_pfl3_L"] == 113
    assert lal["CB0021_L"]["from_pfl3_R"] == 104
    assert lal["LAL074_084_R1"]["from_pfl3_L"] == 6


def test_cx_pfl3_open_loop_biophysical_gates():
    """All 4 open-loop CX PFL3 biophysical gates pass on the real FlyWire connectome."""
    cconn = load_cx_pfl3_connectome(CX_CONNECTOME_NPZ)
    res = verify_cx_pfl3_gates(cconn, DEFAULT_CX_PFL3_CFG)
    assert res["all_gates_passed"] is True
    assert all(res["gates"].values())

    d = res["details"]
    c1 = d["gate_c1_epg_resting_tone"]
    assert 8.0 <= c1["pfl3_l_rest_hz"] <= 24.0
    assert 8.0 <= c1["pfl3_r_rest_hz"] <= 24.0
    assert c1["dnp42_direct_g_ns"] == 0.0 and c1["dng13_direct_g_ns"] == 0.0

    c2 = d["gate_c2_pfl3_opponent_steering"]
    assert c2["curve"]["90"]["lr_diff_hz"] > 0.5
    assert c2["curve"]["-90"]["lr_diff_hz"] < -1.0
    assert c2["curve"]["90"]["mean_dv_dn6_mv"][3] > c2["curve"]["90"]["mean_dv_dn6_mv"][4]
    assert c2["curve"]["-90"]["mean_dv_dn6_mv"][4] > c2["curve"]["-90"]["mean_dv_dn6_mv"][3]

    c3 = d["gate_c3_mbon_fb_hdelta_recruitment"]
    assert c3["fb_stim_hz"] > c3["fb_base_hz"] + 1.0
    assert c3["fb_post_hz"] <= c3["fb_base_hz"] + 0.5

    c4 = d["gate_c4_zero_spontaneous_coupled"]
    assert c4["blank_5s_downs"] == 0
    assert c4["stripe_steady_ge05s_downs"] == 0


def test_cx_pfl3_closed_loop_causality_and_baseline_equivalence():
    """Verify strict 1 ms causal execution, voltage bounds, and bit-exact baseline when CX PFL3 is ablated."""
    uconn = load_unified_connectome()
    cconn = load_cx_pfl3_connectome(CX_CONNECTOME_NPZ)
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5

    kl_a = np.array(kl[:n_sub], dtype=np.float64)
    kr_a = np.array(kr[:n_sub], dtype=np.float64)
    d4_a = np.array(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy(); kl_b[f_cut:] = 0.0
    kr_b = kr_a.copy(); kr_b[f_cut:] = 0.0
    d4_b = d4_a.copy(); d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    ea = run_cx_pfl3_level5_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
        unified_conn=uconn, cx_conn=cconn,
    )
    eb = run_cx_pfl3_level5_episode(
        kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, training=True,
        unified_conn=uconn, cx_conn=cconn,
    )
    for k in range(4):
        assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
        assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
    assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV

    # Ablating CX PFL3 reproduces baseline Unified Level 5 bit-for-bit
    cfg_no_cx = dict(DEFAULT_CX_PFL3_CFG, enable_cx_pfl3=False)
    e_no_cx = run_cx_pfl3_level5_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
        cfg=cfg_no_cx, unified_conn=uconn, cx_conn=cconn,
    )
    e_base = run_unified_level5_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
        cfg=DEFAULT_UNIFIED_CFG, unified_conn=uconn,
    )
    for k in range(4):
        assert np.array_equal(e_no_cx["downs"][k], e_base["downs"][k])
        assert np.array_equal(e_no_cx["ups"][k], e_base["ups"][k])


def test_archived_cx_pfl3_results_and_artifacts():
    """Verify archived results/level5-cx-pfl3-001/ artifacts, dev generalization, and ablation."""
    for fname in ("README.md", "summary.json", "study.json", "cx_pfl3_connectome.npz"):
        assert (OUT / fname).exists(), f"Missing archived artifact {OUT / fname}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-cx-pfl3-001"
    assert study["connectome_sha256"] == sha(CX_CONNECTOME_NPZ)
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["dev_seeds"] == [7201, 7202, 7203]

    dev = summary["closed_loop_dev_3seed"]
    assert dev["singles"]["trained"]["lazer_acc"] > 0.35
    assert dev["singles"]["trained"]["exact_keys"] > 3.0 * dev["singles"]["rotated"]["exact_keys"]
    assert dev["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert dev["chords_post"]["trained"]["chord_exact_keys"] > 1.8 * dev["chords_post"]["rotated"]["chord_exact_keys"]
    assert dev["song"]["av_sync"]["lazer_acc"] > dev["song"]["rotated"]["lazer_acc"]
    assert dev["song"]["av_sync"]["exact_keys"] > dev["song"]["rotated"]["exact_keys"]

    abl = summary["seed7201_pfl3_ablation"]
    assert "cx_pfl3_intact" in abl and "no_cx_pfl3_baseline" in abl
