"""Tests for Level 5 Upgrade B: Electrical Gap Junctions + Shaker I_A + Cacophony Cav2 (`level5-ion-gap-001`)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_ion_gap_channels import (
    CONNECTOME_NPZ,
    DEFAULT_ION_GAP_CFG,
    ION_GAP_PARAMS,
    OUT,
    prepare_ion_gap_connectome,
    run_ion_gap_level5_episode,
    verify_gate_423kc_ion_gap_stability,
    verify_gate_cacophony_ca,
    verify_gate_gap_junctions,
    verify_gate_shaker_ia,
    verify_gate_zero_spontaneous,
)
from synapses.level5_unified_bio import load_unified_connectome


def test_ion_gap_connectome_proxy_and_literature_params():
    """Verify symmetrized FlyWire KC<->KC contact proxy and published Drosophila parameter ranges."""
    conn = prepare_ion_gap_connectome(load_unified_connectome(CONNECTOME_NPZ))
    assert len(conn["gap_kcgd_indptr"]) == 296
    assert len(conn["gap_kcgd_indices"]) == 1474  # 737 undirected KCg-d pairs
    assert len(conn["gap_kcabp_indptr"]) == 129
    assert len(conn["gap_kcabp_indices"]) == 3304  # 1652 undirected KCab-p pairs
    assert int(conn["dpm_to_apl"][0, 1]) == 0 and int(conn["dpm_to_apl"][1, 0]) == 0

    # Published parameter ranges
    assert 1.0 <= ION_GAP_PARAMS["shaker_tau_m_ms"] <= 2.0
    assert 15.0 <= ION_GAP_PARAMS["shaker_tau_h_ms"] <= 30.0
    assert ION_GAP_PARAMS["shaker_v_half_h_mv"] == -65.0
    assert -20.0 <= ION_GAP_PARAMS["cac_v_half_mv"] <= -15.0
    assert ION_GAP_PARAMS["cac_k_mv"] == 6.0
    assert 60.0 <= ION_GAP_PARAMS["e_ca_mv"] <= 120.0
    assert 0.25 <= 1.0 / ION_GAP_PARAMS["kc_substeps_per_ms"] <= 1.0


def test_open_loop_gap_shaker_cacophony_gates():
    """Verify electrical coupling (1-5%), Shaker I_A de-inactivation/KO, and Cacophony Cav2 -> Rutabaga LTD."""
    conn = prepare_ion_gap_connectome(load_unified_connectome(CONNECTOME_NPZ))

    g1 = verify_gate_gap_junctions(conn, DEFAULT_ION_GAP_CFG)
    assert g1["passed"] is True
    for k in ("cc_apl_to_dpm", "cc_dpm_to_apl", "cc_kcgd_mean", "cc_kcabp_mean"):
        assert 0.01 <= g1[k] <= 0.05
    assert g1["cc_apl_dpm_ko"] == 0.0
    assert g1["cc_kcgd_ko"] == 0.0

    g2 = verify_gate_shaker_ia(DEFAULT_ION_GAP_CFG)
    assert g2["passed"] is True
    assert g2["h_after_hyperpol"] > 2.5 * g2["h_at_rest"]
    assert g2["first_spike_wt_after_hyp_ms"] > g2["first_spike_wt_from_rest_ms"] + 3.0
    assert g2["first_spike_wt_after_hyp_ms"] > g2["first_spike_ko_after_hyp_ms"] + 1.5
    assert g2["burst_spikes_shaker_ko"] > g2["burst_spikes_wt"]

    g3 = verify_gate_cacophony_ca(DEFAULT_ION_GAP_CFG)
    assert g3["passed"] is True
    assert g3["bouton_ca_by_voltage_mv"]["-55"] < 0.01
    assert g3["forward_ap_dw"] < -0.10
    assert g3["graded_depol_minus15mV_dw"] < -0.10
    assert g3["fwd_to_bwd50_pka_ratio"] > 3.0
    assert g3["cac_ko_pairing_ltd_elimination_frac"] >= 0.95


def test_423kc_ion_gap_stability_and_decode():
    """Verify 423 KCs with Innexin gap junctions + Shaker I_A + Cacophony remain sparse, bounded, >=98% decode."""
    conn = prepare_ion_gap_connectome(load_unified_connectome(CONNECTOME_NPZ))
    g4 = verify_gate_423kc_ion_gap_stability(conn, DEFAULT_ION_GAP_CFG)
    assert g4["passed"] is True
    assert 0.5 <= g4["kcgd_hz"] <= 10.0
    assert 0.5 <= g4["kcabp_raw306_hz"] <= 10.0
    assert g4["post_stimulus_silence_spikes"] == 0
    assert g4["decode_295_kcgd"] >= 0.98
    assert g4["decode_128_kcabp"] >= 0.98
    assert g4["decode_423_combined"] >= 0.98
    assert E_K_MV <= g4["v_bounds_mv"][0] <= g4["v_bounds_mv"][1] <= E_EXC_MV


def test_ion_gap_closed_loop_causality_and_blank_silence():
    """Verify bit-identical causal execution, bounded COBA voltages, and zero spontaneous presses."""
    conn = prepare_ion_gap_connectome(load_unified_connectome(CONNECTOME_NPZ))
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5
    kl_a = np.array(kl[:n_sub], dtype=np.float64)
    kr_a = np.array(kr[:n_sub], dtype=np.float64)
    d4_a = np.array(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy(); kr_b = kr_a.copy(); d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0; kr_b[f_cut:] = 0.0; d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    ea = run_ion_gap_level5_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, regime="compartment_da", training=True, unified_conn=conn
    )
    eb = run_ion_gap_level5_episode(
        kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, regime="compartment_da", training=True, unified_conn=conn
    )
    for k in range(4):
        assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
        assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
    assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV

    g5 = verify_gate_zero_spontaneous(conn, DEFAULT_ION_GAP_CFG)
    assert g5["passed"] is True
    assert g5["blank_5s_downs"] == 0
    assert g5["stripe_steady_ge05s_downs"] == 0
    assert g5["blank_kc_hz"] == [0.0, 0.0]


def test_archived_level5_ion_gap_results_and_knockouts():
    """Verify archived Upgrade B results, baseline comparison, and Seed 7201 knockouts."""
    for fname in ("README.md", "summary.json", "study.json"):
        assert (OUT / fname).exists(), f"Missing {OUT / fname}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-ion-gap-001"
    assert study["connectome_sha256"] == sha(CONNECTOME_NPZ)
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["dev_seeds"] == [7201, 7202, 7203]

    dev = summary["dev_3seed"]
    assert dev["singles"]["trained"]["lazer_acc"] > 0.35
    assert dev["singles"]["trained"]["exact_keys"] > 2.5 * dev["singles"]["rotated"]["exact_keys"]
    assert dev["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert dev["chords_post"]["trained"]["chord_exact_keys"] > 1.8 * dev["chords_post"]["rotated"]["chord_exact_keys"]
    assert dev["song"]["av_sync"]["lazer_acc"] > 0.35
    assert dev["song"]["av_sync"]["exact_keys"] > 1.8 * dev["song"]["rotated"]["exact_keys"]
    assert dev["song"]["visual_off"]["lazer_acc"] < 0.01

    # Seed 7201 cacophony KO abolishes learning vs intact
    intact_7201 = summary["per_seed"]["7201"]
    cac_ko = summary["seed7201_knockouts"]["no_cacophony_ca"]
    assert intact_7201["singles"]["trained"]["exact_keys"] > cac_ko["singles"]["trained"]["exact_keys"]
    assert intact_7201["song"]["av_sync"]["lazer_acc"] > cac_ko["song"]["av_sync"]["lazer_acc"]
