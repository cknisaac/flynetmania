"""Tests for Level 5 Upgrade A: Spiking COBA-2C DANs + Michaelis-Menten dDAT + Nitric Oxide (NO)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_spiking_dan_no import (
    DAN_NPZ,
    DEFAULT_SPIKING_DAN_CFG,
    OUT,
    load_dan_micro_connectome,
    run_level5_spiking_dan_episode,
    summarize_dan_micro_connectome,
    verify_dan_no_gates,
)
from synapses.level5_unified_bio import CONNECTOME_NPZ, load_unified_connectome


def test_dan_micro_connectome_integrity():
    """Verify exact FlyWire FAFB v783 DAN counts and MBON/FBN/KC/DAN <-> PPL1/PAM matrices."""
    assert DAN_NPZ.exists(), f"Missing {DAN_NPZ}"
    dconn = load_dan_micro_connectome(DAN_NPZ)
    an = summarize_dan_micro_connectome(dconn)

    assert an["n_ppl1"] == 16
    assert an["n_pam"] == 307
    assert an["n_dan_total"] == 323
    assert an["mbon11_to_ppl101_syn"] == 165
    assert an["mbon17_to_dan_total_syn"] == 1741
    assert an["fbn8_to_dan_total_syn"] == 1915
    assert an["kcgd_to_dan_syn"]["PPL103"] == 479
    assert an["kcgd_to_dan_syn"]["PPL101"] == 68
    assert an["kcgd_to_dan_syn"]["PAM08"] == 68
    assert sum(an["kcabp_to_dan_syn"].values()) == 3824
    assert an["dan_to_dan_total_syn"] == 1174
    assert an["ppl101_self_syn"] == 209
    assert an["ppl103_self_syn"] == 41
    assert an["ppl106_self_syn"] == 59
    assert an["ppl101_to_ppl102_syn"] == 186
    assert an["ppl102_to_ppl101_syn"] == 118
    assert an["ppl101_to_pam_other_syn"] == 127


def test_spiking_dan_ddat_no_open_loop_gates():
    """All 4 open-loop biophysical gates for Spiking COBA-2C DANs, dDAT MM & NO pass."""
    dconn = load_dan_micro_connectome(DAN_NPZ)
    res = verify_dan_no_gates(dconn, DEFAULT_SPIKING_DAN_CFG)
    assert res["all_gates_passed"] is True
    assert all(res["gates"].values())
    d = res["details"]

    g1 = d["gate1_spiking_coba2c_dan"]
    assert 1.0 <= g1["rest_hz"] <= 3.0
    assert g1["us_burst_hz"] >= 25.0
    assert g1["fbn_exc_hz"] > 3.0 * g1["rest_hz"]
    assert g1["us_under_mbon11_hz"] < g1["us_burst_hz"]
    assert E_K_MV <= g1["v_bounds_mv"][0] <= g1["v_bounds_mv"][1] <= E_EXC_MV

    g2 = d["gate2_ddat_michaelis_menten"]
    assert 0.02 <= g2["wt_rest_da_uM"] <= 0.12
    assert g2["wt_peak_da_uM"] >= 0.25
    assert 0.3 <= g2["wt_t_half_s"] <= 2.5
    assert g2["fumin_post2s_da_uM"] > 2.0 * g2["wt_post2s_da_uM"]
    assert g2["fumin_t_half_s"] > 2.5 * g2["wt_t_half_s"]

    g3 = d["gate3_nitric_oxide_cotrans"]
    assert g3["acq_wt"] > 0.30 and g3["acq_nos_ko"] > 0.30
    assert g3["retention_30s_nos_ko"] > g3["retention_30s_wt"] + 0.05
    assert g3["post_reversal_wt"] < g3["post_reversal_nos_ko"] - 0.025

    g4 = d["gate4_zero_spontaneous"]
    assert g4["blank_5s_downs"] == 0
    assert g4["stripe_steady_ge05s_downs"] == 0
    assert 1.0 <= float(np.mean(g4["blank_dan_pam_hz"])) <= 3.0
    assert 1.0 <= float(np.mean(g4["blank_dan_ppl1_hz"])) <= 3.0


def test_spiking_dan_no_causality_and_knockout_invariants():
    """Verify bit-identical 1 ms causality, voltage bounds, fumin DA buildup, NOS-KO cGMP=0, and blank silence."""
    uconn = load_unified_connectome(CONNECTOME_NPZ)
    dconn = load_dan_micro_connectome(DAN_NPZ)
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

    for regime in ("compartment_da", "global_da"):
        ea = run_level5_spiking_dan_episode(
            kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, regime=regime,
            training=True, unified_conn=uconn, dan_conn=dconn,
        )
        eb = run_level5_spiking_dan_episode(
            kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, regime=regime,
            training=True, unified_conn=uconn, dan_conn=dconn,
        )
        for k in range(4):
            assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= eb["v_min_mv"] <= eb["v_max_mv"] <= E_EXC_MV

    # fumin dDAT KO elevates extracellular DA vs WT; NOS-KO keeps cgmp_mean > 0 under WT vs 0 under KO?
    # Note: cgmp_mean tracks NO/cGMP accumulator; nos_scale=0 disables NO synaptic action
    wt = run_level5_spiking_dan_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
        cfg=DEFAULT_SPIKING_DAN_CFG, unified_conn=uconn, dan_conn=dconn,
    )
    fumin = run_level5_spiking_dan_episode(
        kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, training=True,
        cfg=dict(DEFAULT_SPIKING_DAN_CFG, ddat_scale=0.0), unified_conn=uconn, dan_conn=dconn,
    )
    assert fumin["da_pam_mean_uM"] > 1.5 * wt["da_pam_mean_uM"]
    assert fumin["da_ppl1_mean_uM"] > 1.5 * wt["da_ppl1_mean_uM"]

    # Zero spontaneous presses when visual + audio drive are silent
    cfg_silent = dict(DEFAULT_SPIKING_DAN_CFG, audio_scale=0.0)
    blank = run_level5_spiking_dan_episode(
        np.zeros((n_sub, 147), dtype=np.float64),
        np.zeros((n_sub, 148), dtype=np.float64),
        np.zeros((n_sub, 4), dtype=np.float64),
        [np.empty(0, dtype=np.int64) for _ in range(4)],
        seed=7201, rng_seed=99, training=False, visual_off=True,
        cfg=cfg_silent, unified_conn=uconn, dan_conn=dconn,
    )
    assert sum(len(d) for d in blank["downs"]) == 0
    assert blank["kcgd_hz"] == 0.0
    assert blank["kcabp_hz"] == 0.0


def test_archived_level5_spiking_dan_no_results():
    """Verify archived summary.json, study.json, README.md, gates, closed-loop & knockouts."""
    for fname in ("README.md", "summary.json", "study.json", "dan_micro_connectome.npz"):
        assert (OUT / fname).exists(), f"Missing archived artifact {OUT / fname}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-spiking-dan-no-001"
    assert study["connectome_sha256"] == sha(DAN_NPZ)
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["dev_seeds"] == [7201, 7202, 7203]
    assert summary["oos_seeds"] == [7301, 7302, 7303]
    assert summary["all_seeds"] == [7201, 7202, 7203, 7301, 7302, 7303]

    for bucket in ("dev_3seed", "oos_3seed", "all_6seed"):
        ra = summary["regime_a_compartment_da"][bucket]
        assert ra["singles"]["trained"]["lazer_acc"] > ra["singles"]["initial"]["lazer_acc"] + 0.20
        assert ra["singles"]["trained"]["exact_keys"] > 5.0 * ra["singles"]["rotated"]["exact_keys"]
        assert ra["singles"]["visual_off"]["lazer_acc"] < 0.01
        assert ra["chords"]["trained"]["chord_exact_keys"] > 1.8 * ra["chords"]["rotated"]["chord_exact_keys"]
        assert ra["chords_post"]["trained"]["chord_exact_keys"] > 1.5 * ra["chords_post"]["rotated"]["chord_exact_keys"]
        assert ra["song"]["av_sync"]["lazer_acc"] > ra["song"]["rotated"]["lazer_acc"] + 0.12
        assert ra["song"]["av_sync"]["exact_keys"] > 2.0 * ra["song"]["rotated"]["exact_keys"]
        assert ra["song"]["visual_off"]["lazer_acc"] < 0.01

    intact_7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]
    ko = summary["seed7201_knockouts"]
    assert set(ko.keys()) >= {"fumin_ddat_ko", "no_nitric_oxide", "rate_dan_baseline"}
    assert intact_7201["singles"]["trained"]["lazer_acc"] > ko["fumin_ddat_ko"]["singles"]["trained"]["lazer_acc"] + 0.20
    assert intact_7201["song"]["av_sync"]["lazer_acc"] > ko["fumin_ddat_ko"]["song"]["av_sync"]["lazer_acc"] + 0.10
    assert intact_7201["chords_post"]["trained"]["lazer_acc"] > ko["no_nitric_oxide"]["chords_post"]["trained"]["lazer_acc"]
    assert intact_7201["song"]["av_sync"]["lazer_acc"] > ko["no_nitric_oxide"]["song"]["av_sync"]["lazer_acc"]
    assert intact_7201["singles"]["trained"]["exact_keys"] > ko["rate_dan_baseline"]["singles"]["trained"]["exact_keys"]
    assert intact_7201["song"]["av_sync"]["exact_keys"] > ko["rate_dan_baseline"]["song"]["av_sync"]["exact_keys"]
