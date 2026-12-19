"""Tests for the Literal MANC v1.2.3 Ventral Nerve Cord (`manc-vnc-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses import level5_unified_bio as l5
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.bio_fly_bilateral import load_bilateral_connectome
from synapses.manc_v12_vnc import (
    CONNECTOME_NPZ,
    MANC_DN_SPECS,
    MANC_VNC_PARAMS,
    OUT,
    PLAYING_DN_NAMES,
    compute_selective_ensemble_readout,
    extract_level5_eval_dn_spikes,
    load_manc_v12_connectome,
    simulate_manc_vnc,
    verify_open_loop_gates,
)


def test_manc_v12_connectome_npz_integrity():
    """Verify compact MANC v1.2.3 NPZ (< 5 MB), exact MANC IDs, CSR, commissural, and FeCO->AN counts."""
    assert CONNECTOME_NPZ.exists(), f"Missing {CONNECTOME_NPZ}"
    assert CONNECTOME_NPZ.stat().st_size < 5_000_000
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    an = conn["census"]

    assert an["dataset"] == "Takemura2023a"
    assert an["total_manc_neurons"] == 23665
    assert an["extracted_nodes"] == {
        "total": 1394,
        "dn": 8,
        "sn_feco_cs": 204,
        "in": 796,
        "mn_t1_t2": 265,
        "an": 121,
    }
    assert len(conn["exc_indptr"]) == 1395
    assert len(conn["inh_indptr"]) == 1395
    assert len(conn["exc_indices"]) == an["csr_exc_edges"]
    assert len(conn["inh_indices"]) == an["csr_inh_edges"]

    # Exact MANC v1.2.3 body IDs for all 8 DNs
    for i, (_nm, sf, mid, _typ, _side, _nt) in enumerate(MANC_DN_SPECS):
        assert str(conn["node_sfs"][i]) == sf
        assert int(conn["node_manc_ids"][i]) == mid

    # Real commissural (L<->R and T1<->T2) and FeCO->IN->AN pathways present
    assert an["commissural_lr_edge_counts"]["IN->IN"] > 10000
    assert an["commissural_lr_edge_counts"]["IN->MN"] > 1500
    assert an["inter_leg_t1_t2_edge_counts"]["IN->IN"] > 5000
    assert an["in_projecting_both_lr_mns"] >= 50
    assert an["sn_subtype_counts"]["FeCO_club"] == 101
    assert an["sn_subtype_counts"]["FeCO_claw"] == 59
    assert an["sn_subtype_counts"]["FeCO_hook"] == 38
    assert an["sn_subtype_counts"]["CS_trochanter"] == 6


def test_manc_v12_coba_bounds_and_causality():
    """Verify 100% COBA voltage bounds [-80, 0] mV, silent rest, and strict 5 ms neck causality."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    e_k = float(MANC_VNC_PARAMS["e_k_mv"])
    e_exc = float(MANC_VNC_PARAMS["e_exc_mv"])

    dn_zero = np.zeros((200, 4), dtype=np.int8)
    dn_step = np.zeros((200, 4), dtype=np.int8)
    dn_step[40, 3] = 1  # DNa02_R spike at t=40 ms

    r0 = simulate_manc_vnc(conn, dn_zero)
    r1 = simulate_manc_vnc(conn, dn_step)
    assert e_k <= r0["v_min_mv"] <= r0["v_max_mv"] <= e_exc
    assert e_k <= r1["v_min_mv"] <= r1["v_max_mv"] <= e_exc
    assert all(len(d) == 0 for d in r0["downs"])
    assert r0["in_spikes"] == 0

    # Strict causality: first spike caused by t=40 DN spike cannot occur before 40 + neck_delay_ms
    in_s = int(conn["in_start"])
    diff_idx = np.where(r1["sp_counts"][in_s:] != r0["sp_counts"][in_s:])[0] + in_s
    assert len(diff_idx) > 0
    min_first = int(np.min(r1["first_sp"][diff_idx]))
    assert min_first > 40 + int(MANC_VNC_PARAMS["neck_delay_ms"])


def test_manc_v12_open_loop_7_gates():
    """Verify all 7 open-loop biophysical VNC gates pass on literal MANC v1.2.3."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    gate_res = verify_open_loop_gates(conn, MANC_VNC_PARAMS)
    assert gate_res["all_gates_passed"], f"Gates failed: {gate_res['gates']}"
    d = gate_res["details"]
    for nm in PLAYING_DN_NAMES:
        assert d["selective_ensemble_meta"][nm]["n_cells"] >= 10
        assert d["gate7_zero_runaway"]["tail_non_ext_spikes_500ms_100hz"][nm] == 0
    assert d["gate5_commissural_dng13_l"]["contra_mn_ablated_sp"] == 0
    assert d["gate5_commissural_dng13_l"]["contra_in_mn_ablated_sp"] < d["gate5_commissural_dng13_l"]["contra_in_mn_intact_sp"] * 0.15
    assert d["gate6_feco_an"]["delta_an_spikes"] >= 20


def test_level5_dn_spike_extraction_exact_match():
    """Verify exact bit-for-bit match of extracted Level 5 DN spikes against level5_unified_bio."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(conn, MANC_VNC_PARAMS)
    bconn = load_bilateral_connectome()
    uconn = l5.load_unified_connectome()
    cfg = l5.DEFAULT_UNIFIED_CFG

    seed = 7201
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    tr = l5.run_unified_level5_episode(
        kl_st, kr_st, d4_st, t_st, seed=seed, rng_seed=seed * 100 + 1,
        regime="compartment_da", training=True, init_state=None, cfg=cfg, unified_conn=uconn,
    )
    ref = l5.run_unified_level5_episode(
        kl_si, kr_si, d4_si, t_si, seed=seed, rng_seed=seed * 100 + 10,
        regime="compartment_da", training=False, init_state=tr["state"], cfg=cfg, unified_conn=uconn,
    )
    dn_sp, check_downs = extract_level5_eval_dn_spikes(
        kl_si, kr_si, d4_si, seed=seed, rng_seed=seed * 100 + 10, init_state=tr["state"],
        cfg=cfg, bconn=bconn, uconn=uconn,
    )
    assert dn_sp.shape == (kl_si.shape[0] * 5, 4)
    for k in range(4):
        assert np.array_equal(check_downs[k], ref["downs"][k])

    r_sel = simulate_manc_vnc(conn, dn_sp, readout_w=ro_sel)
    assert sum(len(d) for d in r_sel["downs"]) > 100


def test_manc_vnc_results_artifacts():
    """Verify archived summary.json, study.json, and README.md in results/manc-vnc-001/."""
    summary_path = OUT / "summary.json"
    study_path = OUT / "study.json"
    readme_path = OUT / "README.md"
    assert summary_path.exists() and study_path.exists() and readme_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads(study_path.read_text(encoding="utf8"))
    assert summary["study"] == "manc-vnc-001"
    assert summary["all_gates_passed"] is True
    assert study["connectome_bytes"] < 5_000_000
    assert set(summary["dev_3seed_comparison"].keys()) == {
        "stylized_coba_20",
        "manc_literal_mn",
        "manc_selective_ensemble",
    }
