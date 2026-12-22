"""Verification test suite for Pure-Bio Level 5 Closed-Loop Brain (`pure-bio-level5-001`).

Verifies all biophysical invariants resolved in Step B (`P0-2`, `P0-3a`, `P0-3b`, `P0-3c`,
`P1-4`, `P1-5`) plus exported study artifacts (`summary.json`, `README.md`, `pure_bio_l5_weights.npz`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from behavior.screens import sha
from synapses import level5_ion_gap_channels as lig
from synapses.deep_mb_biochem import MOLECULAR_PARAMS
from synapses.level5_pure_bio_v2 import (
    OUT_DIR,
    PURE_BIO_L5_CFG,
    WEIGHTS_OUT_NPZ,
    build_pure_bio_cfg,
    load_pure_bio_weights_npz,
    verify_gate_dales_law_kc_mbon,
    verify_gate_handler2019_pairing_order,
    verify_gate_machrb_kc_kc,
    verify_gate_pure_bio_global_da_invariance,
    verify_gate_pure_bio_zero_spontaneous,
    verify_gate_split_bk_dsk_ahp,
)
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_unified import load_v2_connectomes


@pytest.fixture(scope="module")
def v2_conns():
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    return conns, fconn


def test_p02_and_p14_parameter_and_nomenclature_invariants():
    """Verify mAChR-B KC<->KC parameters & Shal (Kv4) somatic I_A nomenclature with backward-compat keys."""
    assert MOLECULAR_PARAMS["tau_machrb_ms"] == pytest.approx(150.0)
    assert MOLECULAR_PARAMS["k_machrb_ca"] > 0.0
    assert lig.ION_GAP_PARAMS["tau_machrb_ms"] == pytest.approx(150.0)
    assert lig.ION_GAP_PARAMS["k_machrb_ca"] > 0.0
    # Backward-compatible exported keys preserved
    for key in ("shaker_v_half_m_mv", "shaker_v_half_h_mv", "shaker_tau_h_ms", "g_bar_a_kc_ns"):
        assert key in lig.ION_GAP_PARAMS
    assert "Shal" in (lig.__doc__ or "")
    assert "Kv4" in (lig.__doc__ or "")
    assert "mAChR-B" in (lig.__doc__ or "")


def test_p1_strict_dales_law_kc_mbon(v2_conns):
    """Gate P1: Strict Dale's Law at KC->MBON (gi_from_kc == 0.0, single w >= 0, h17 == 0.0, 4/4 DN valence opposition)."""
    conns, fconn = v2_conns
    res = verify_gate_dales_law_kc_mbon(conns, fconn, PURE_BIO_L5_CFG)
    assert res["passed"], f"Gate P1 failed: {res}"
    assert res["gi_from_kc_max"] == 0.0
    assert res["w_min"] >= 0.0
    assert res["max_abs_h17"] == 0.0
    assert res["all_4_dn_valence_opposition"] is True


def test_p2_handler2019_pairing_order_open_and_closed_loop(v2_conns):
    """Gate P2: True Handler et al. (2019) Dop1R1 LTD + Dop1R2 LTP + occ_gs AC1 occlusion."""
    conns, fconn = v2_conns
    res = verify_gate_handler2019_pairing_order(conns, fconn, PURE_BIO_L5_CFG)
    assert res["passed"], f"Gate P2 failed: {res}"
    ol = res["open_loop"]
    assert ol["forward_plus50ms_dw"] < -0.10
    assert ol["backward_minus150ms_dw"] > 0.02
    assert ol["dop1r1_rut_ko_fwd_dw"] > -0.01
    assert ol["dop1r2_ko_bwd_dw"] <= 0.0
    assert abs(ol["kc_alone_dw"]) < 1e-9
    assert ol["max_dw_ltd"] <= 0.0
    assert ol["min_dw_ltp"] >= 0.0
    assert ol["occ_gs_bwd_peak"] > 0.50
    assert ol["fwd_to_bwd_pka_ratio"] > 4.0
    cl = res["closed_loop"]
    if not cl.get("skipped_no_cuda", False):
        assert cl["gi_from_kc_max"] == 0.0
        assert cl["dop1r1_ltd_max_dw"] <= 0.0
        assert cl["dop1r2_ltp_min_dw"] >= 0.0
        assert cl["occ_gs_max"] > 0.0
        assert cl["w_min"] >= 0.0
        assert cl["max_abs_h17"] == 0.0


def test_p3_machrb_inhibitory_kc_kc(v2_conns):
    """Gate P3: Inhibitory mAChR-B KC<->KC (150 ms, E_K=-80 mV, Ca2+ suppression) + Inx5/6 electrical depol."""
    conns, _fconn = v2_conns
    res = verify_gate_machrb_kc_kc(conns[1], PURE_BIO_L5_CFG)
    assert res["passed"], f"Gate P3 failed: {res}"
    assert res["dv_machrb_chem_mv"] < -0.5
    assert res["dv_inx56_gap_mv"] > 0.05
    assert res["ca_post_machrb_intact"] < res["ca_post_machrb_ko"]
    assert abs(res["machrb_150ms_decay_ratio"] - math.exp(-1.0)) < 0.05
    assert res["decode_423_machrb_on"] >= 0.98
    assert res["post_stimulus_silence_spikes"] == 0


def test_p4_split_slowpoke_bk_3ms_and_dsk_25ms_ahp():
    """Gate P4: Split slowpoke BK fAHP (tau_bk = 3.0 ms) + dSK mAHP (tau_dsk = 25.0 ms) on DNs."""
    res = verify_gate_split_bk_dsk_ahp(PURE_BIO_L5_CFG)
    assert res["passed"], f"Gate P4 failed: {res}"
    assert res["tau_bk_ms"] == pytest.approx(3.0)
    assert res["tau_dsk_ms"] == pytest.approx(25.0)
    assert abs(res["bk_3ms_ratio"] - math.exp(-1.0)) < 0.02
    assert abs(res["dsk_25ms_ratio"] - math.exp(-1.0)) < 0.02
    assert res["first_isi_wt_ms"] > res["first_isi_bk_ko_ms"]
    assert res["spikes_200ms_dsk_ko"] > res["spikes_200ms_wt"]


def test_p5_and_p6_zero_spontaneous_and_global_da_invariance(v2_conns):
    """Gates P5 & P6: Blank/steady/ramp 0/0/0 gate (with saved weights if present) + 1-Ch global_da invariance."""
    conns, fconn = v2_conns
    weights = None
    cfg = PURE_BIO_L5_CFG
    if WEIGHTS_OUT_NPZ.exists():
        weights, meta = load_pure_bio_weights_npz(WEIGHTS_OUT_NPZ)
        cfg = build_pure_bio_cfg(meta.get("cfg", {}))

    g5 = verify_gate_pure_bio_zero_spontaneous(conns, fconn, cfg, weights=weights)
    assert g5["passed"], f"Gate P5 failed: {g5}"
    assert g5["blank_5s_downs"] == 0
    assert g5["steady_5s_downs"] == 0
    assert g5["ramp_5s_downs"] == 0
    assert g5["gi_from_kc_max"] == 0.0

    g6 = verify_gate_pure_bio_global_da_invariance(conns, fconn, cfg)
    assert g6["passed"], f"Gate P6 failed: {g6}"
    assert g6["pam_spikes"][1:] == [0, 0, 0]
    assert g6["ppl1_spikes"][1:] == [0, 0, 0]
    assert g6["pure_bio_diag"]["gi_from_kc_max"] == 0.0
    assert g6["pure_bio_diag"]["max_abs_h17"] == 0.0


def test_saved_pure_bio_study_artifacts_and_weights_integrity():
    """Verify results/pure-bio-level5-001/{summary.json, README.md, pure_bio_l5_weights.npz}."""
    summary_path = OUT_DIR / "summary.json"
    readme_path = OUT_DIR / "README.md"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert readme_path.exists(), f"Missing {readme_path}"
    assert WEIGHTS_OUT_NPZ.exists(), f"Missing {WEIGHTS_OUT_NPZ}"

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    assert summary["study"] == "pure-bio-level5-001"
    assert summary["biophysical_gates"]["all_gates_passed"] is True
    assert summary["biophysical_gates"]["n_passed"] == summary["biophysical_gates"]["n_total"]

    # Weights archive integrity (< 2 MB, SHA-256 match, strictly non-negative single weights, NO wn* keys)
    n_bytes = WEIGHTS_OUT_NPZ.stat().st_size
    assert 1000 < n_bytes < 2_000_000, f"Unexpected weight file size: {n_bytes} bytes"
    assert sha(WEIGHTS_OUT_NPZ) == summary["weights_npz_sha256"]
    with np.load(WEIGHTS_OUT_NPZ, allow_pickle=False) as z:
        assert not any("wn" in k for k in z.files), f"Dale's Law violation: wn keys in {z.files}"
    weights, meta = load_pure_bio_weights_npz(WEIGHTS_OUT_NPZ)
    assert meta["dales_law_strict"] is True
    assert meta["handler2019_strict"] is True
    assert meta["machrb_inhibitory_kc_kc"] is True
    assert meta["split_bk_dsk_ahp"] is True
    for k, arr in weights.items():
        assert float(np.min(arr)) >= 0.0, f"Negative weight in {k}"

    # Honest benchmark & control invariants for BOTH compartment_da and global_da
    for reg in ("compartment_da", "global_da"):
        s28 = summary[reg]["s28_7map"]
        tr = s28["trained"]["combined_lazer_acc"]
        nv = s28["naive"]["combined_lazer_acc"]
        ab = s28["mb_ablated"]["combined_lazer_acc"]
        rot = s28["trained"]["rotated_lazer_acc"]
        vo = s28["visual_off"]["combined_lazer_acc"]
        assert tr >= 0.95, f"{reg} 7-map S=28 acc too low: {tr}"
        assert tr - nv >= 0.15, f"{reg} delta vs naive too low: {tr - nv}"
        assert tr - ab >= 0.40, f"{reg} delta vs MB-ablated too low: {tr - ab}"
        assert tr - rot >= 0.50, f"{reg} delta vs rotated too low: {tr - rot}"
        assert vo < 0.01, f"{reg} visual_off must be ~0%: {vo}"
        for pm in s28["per_map"]:
            assert pm["pure_bio_diag"]["gi_from_kc_max"] == 0.0
            assert pm["pure_bio_diag"]["max_abs_h17"] == 0.0

    # 4-speed winner & ONCE-only blind unseen_human_pick checks
    w4 = summary["winner_4speed"]
    assert set(w4["per_speed"].keys()) == {"20", "25", "28", "30"}
    assert w4["overall"]["combined_lazer_acc"] >= 0.93

    unseen = summary["unseen_human_pick_once"]
    for sk in ("20", "28", "30"):
        u = unseen[sk]
        tr_u = u["trained"]["trained"]["combined_lazer_acc"]
        nv_u = u["naive"]["trained"]["combined_lazer_acc"]
        vo_u = u["visual_off"]["trained"]["combined_lazer_acc"]
        assert tr_u > nv_u, f"Unseen S={sk}: trained {tr_u} did not beat naive {nv_u}"
        assert vo_u < 0.01, f"Unseen S={sk}: visual_off {vo_u} >= 1%"
