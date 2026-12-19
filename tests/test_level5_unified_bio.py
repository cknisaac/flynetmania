"""Tests for the Unified Flagship Level 5 Biological Brain (`level5-unified-bio-001`)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_unified_bio import (
    COBA_VNC_PARAMS,
    CONNECTOME_NPZ,
    CV_U_F,
    CV_U_S,
    CV_X_F,
    CV_X_S,
    DEFAULT_UNIFIED_CFG,
    FBN8_NAMES,
    MBON17_NAMES,
    OUT,
    coba_vnc_premotor_step_1ms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    run_unified_level5_episode,
    simulate_coba_vnc_switch,
    summarize_unified_connectome,
    verify_all_8_gates,
)


def test_unified_connectome_npz_integrity():
    """Verify exact FlyWire FAFB v783 unified matrices (KCg-d + KCab-p + DPM + APL + 17 MBONs + 8 FBNs + 18 LAL INs)."""
    assert CONNECTOME_NPZ.exists(), f"Missing {CONNECTOME_NPZ}"
    conn = load_unified_connectome(CONNECTOME_NPZ)
    an = summarize_unified_connectome(conn)

    # 423 bilateral KCs: 295 KCg-d (147 L + 148 R) + 128 KCab-p (67 L + 61 R)
    assert an["n_kcgd"] == 295
    assert an["n_kcgd_lr"] == [147, 148]
    assert an["n_kcabp"] == 128
    assert an["n_kcabp_lr"] == [67, 61]
    assert an["n_total_kcs"] == 423
    assert an["kcgd_to_kcgd_syn"] == 6039
    assert an["kcgd_to_kcgd_edges"] == 966
    assert an["kcabp_to_kcabp_syn"] == 15949
    assert an["kcabp_to_kcabp_edges"] == 2354
    assert an["vpn306_to_kcabp_direct_syn"] == 128
    assert an["vpn306_to_kcabp_2hop_paths"] == 1446
    assert an["kcabp_covered_by_vpn306"] == 126

    # CSR consistency for both KC populations
    assert len(conn["kcgd_indptr"]) == 296
    assert len(conn["kcgd_indices"]) == an["kcgd_to_kcgd_edges"]
    assert len(conn["kcabp_indptr"]) == 129
    assert len(conn["kcabp_indices"]) == an["kcabp_to_kcabp_edges"]

    # Bilateral DPM <-> APL + KCab-p <-> DPM / APL
    dpm = an["dpm_circuit"]
    assert dpm["dpm_to_apl_syn"] == 3170
    assert dpm["apl_to_dpm_syn"] == 2993
    assert dpm["kcgd_to_dpm_syn"] == 3635
    assert dpm["dpm_to_kcgd_syn"] == 454
    assert dpm["kcabp_to_dpm_syn"] == 3322
    assert dpm["dpm_to_kcabp_syn"] == 859
    assert dpm["kcabp_to_apl_syn"] == 5047
    assert dpm["apl_to_kcabp_syn"] == 4713
    assert dpm["dpm_to_mbon11_syn"] == 81

    # 17 MBONs (11 gamma + 6 alpha/beta) and 8 FBN/SMP feedback interneurons + direct DAN contacts
    assert tuple(str(x) for x in conn["mbon17_names"]) == MBON17_NAMES
    assert tuple(str(x) for x in conn["fbn8_names"]) == FBN8_NAMES
    assert an["kcabp_to_m17_syn"]["MBON06_L"] == 330
    assert an["kcabp_to_m17_syn"]["MBON06_R"] == 1626
    assert an["kcabp_to_m17_syn"]["MBON07_L"] == 1013
    assert an["kcabp_to_m17_syn"]["MBON07_R"] == 1054
    assert an["kcabp_to_m17_syn"]["MBON14_L"] == 49
    assert an["kcabp_to_m17_syn"]["MBON14_R"] == 198
    assert an["mbon11_to_ppl101_syn"] == 165
    assert an["kcgd_to_dan_syn"]["PPL103"] == 479
    assert an["kcgd_to_dan_syn"]["PAM08"] == 68
    assert an["kcgd_to_dan_syn"]["PPL101"] == 68
    assert sum(an["kcabp_to_dan_syn"].values()) == 3824
    assert an["n_lal_in"] == 18
    assert an["direct_dna03_to_dna02_syn"] == 301
    assert an["direct_dna02_to_dna03_syn"] == 19


def test_coba_vnc_premotor_motor_nmj_stp():
    """Verify 100% COBA VNC premotor/motor pool, Tsodyks-Markram NMJ STP, causality, and voltage bounds."""
    e_k = float(COBA_VNC_PARAMS["e_k_mv"])
    e_exc = float(COBA_VNC_PARAMS["e_exc_mv"])

    # Rest: 0 false presses, ~10 Hz tonic antagonist MN_ext, bounded COBA voltages
    rest = simulate_coba_vnc_switch(np.zeros(2000, dtype=np.float64))
    assert len(rest["downs"]) == 0
    assert 8.0 <= rest["spikes"]["mn_ext"] / 2.0 <= 12.0
    assert e_k <= rest["v_min_mv"] <= rest["v_max_mv"] <= e_exc

    # Single DN spike: ~20 ms latency, natural ~25-55 ms release, lengthened by FeCO/extensor ablation
    one = np.zeros(300, dtype=np.float64)
    one[20] = 1.0
    r1 = simulate_coba_vnc_switch(one)
    r_nf = simulate_coba_vnc_switch(one, ablate_feco=True)
    r_ne = simulate_coba_vnc_switch(one, ablate_ext=True)
    assert len(r1["downs"]) == 1
    lat = int(r1["downs"][0]) - 20
    hold = int(r1["ups"][0] - r1["downs"][0])
    hold_nf = int(r_nf["ups"][0] - r_nf["downs"][0])
    hold_ne = int(r_ne["ups"][0] - r_ne["downs"][0])
    assert 15 <= lat <= 30
    assert 25 <= hold <= 55
    assert hold < hold_nf <= hold_ne

    # NMJ STP dynamics & strict 1 ms step causality
    coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS)
    st_a, nk_a, ns_a, nf_a, ne_a = init_coba_vnc_state(1)
    st_b, nk_b, ns_b, nf_b, ne_b = init_coba_vnc_state(1)
    traj_a, traj_b = [], []
    for t in range(180):
        drv_a = 1.0 if t in (10, 40, 70) else 0.0
        drv_b = 1.0 if t in (10, 40, 70, 110, 120) else 0.0
        xa, *_, vmn_a, vmx_a = coba_vnc_premotor_step_1ms(st_a[0], nk_a[0], ns_a[0], nf_a[0], ne_a[0], t, drv_a, coeffs)
        xb, *_, vmn_b, vmx_b = coba_vnc_premotor_step_1ms(st_b[0], nk_b[0], ns_b[0], nf_b[0], ne_b[0], t, drv_b, coeffs)
        assert e_k <= vmn_a <= vmx_a <= e_exc
        assert e_k <= vmn_b <= vmx_b <= e_exc
        traj_a.append(xa)
        traj_b.append(xb)
    # Causality before t=110 ms (plus 5 ms neck delay)
    assert np.array_equal(np.asarray(traj_a[:110]), np.asarray(traj_b[:110]))
    assert not np.array_equal(np.asarray(traj_a[110:]), np.asarray(traj_b[110:]))
    # NMJ STP variables remain bounded in [0, 1]
    for col in (CV_U_S, CV_X_S, CV_U_F, CV_X_F):
        assert 0.0 <= float(st_b[0, col]) <= 1.0


def test_all_8_open_loop_biophysical_gates_live():
    """All 8 open-loop biophysical verification gates pass simultaneously."""
    conn = load_unified_connectome(CONNECTOME_NPZ)
    res = verify_all_8_gates(conn, DEFAULT_UNIFIED_CFG)
    assert res["all_gates_passed"] is True
    assert all(res["gates"].values())
    d = res["details"]
    assert d["gate1_coba_vnc_motor"]["taps_10hz_count"] == 10
    assert d["gate2_423kc_stability"]["decode_423_combined"] >= 0.98
    assert d["gate3_rutabaga_pairing_order"]["fwd_to_bwd50_pka_ratio"] > 3.0
    assert d["gate4_dunce_pde_specificity"]["camp_buildup_ratio"] > 5.0
    assert d["gate5_dpm_5ht_ab_ltm"]["ab_120s_retained_ltm"] > d["gate5_dpm_5ht_ab_ltm"]["gamma_120s_retained_ltm"]
    assert d["gate6_fbn_smp_dan_feedback"]["mbon11_to_ppl101_syn"] == 165
    assert d["gate7_lal_ps_competition"]["chords_preserved"] == "6/6"
    assert d["gate8_zero_spontaneous"]["blank_5s_downs"] == 0
    assert d["gate8_zero_spontaneous"]["stripe_steady_ge05s_downs"] == 0


def test_unified_closed_loop_causality_and_invariants():
    """Verify bit-identical causal execution (Regime A & Regime B), voltage bounds, and blank silence."""
    conn = load_unified_connectome(CONNECTOME_NPZ)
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
        ea = run_unified_level5_episode(
            kl_a, kr_a, d4_a, t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, unified_conn=conn
        )
        eb = run_unified_level5_episode(
            kl_b, kr_b, d4_b, t_sub, seed=7201, rng_seed=4242, regime=regime, training=True, unified_conn=conn
        )
        for k in range(4):
            assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
            assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])
        assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV
        assert E_K_MV <= eb["v_min_mv"] <= eb["v_max_mv"] <= E_EXC_MV

    # Zero spontaneous presses when visual + audio drive are silent
    cfg_silent = dict(DEFAULT_UNIFIED_CFG, audio_scale=0.0)
    blank = run_unified_level5_episode(
        np.zeros((n_sub, 147), dtype=np.float64),
        np.zeros((n_sub, 148), dtype=np.float64),
        np.zeros((n_sub, 4), dtype=np.float64),
        [np.empty(0, dtype=np.int64) for _ in range(4)],
        seed=7201,
        rng_seed=99,
        training=False,
        visual_off=True,
        cfg=cfg_silent,
        unified_conn=conn,
    )
    assert sum(len(d) for d in blank["downs"]) == 0
    assert blank["kcgd_hz"] == 0.0
    assert blank["kcabp_hz"] == 0.0


def test_archived_level5_unified_results_and_artifacts():
    """Verify archived summary.json, study.json, README.md, OOS generalization, and ablations."""
    for fname in ("README.md", "summary.json", "study.json", "unified_level5_connectome.npz"):
        assert (OUT / fname).exists(), f"Missing archived artifact {OUT / fname}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))

    assert study["name"] == "level5-unified-bio-001"
    assert study["connectome_sha256"] == sha(CONNECTOME_NPZ)
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["dev_seeds"] == [7201, 7202, 7203]
    assert summary["oos_seeds"] == [7301, 7302, 7303]
    assert summary["all_seeds"] == [7201, 7202, 7203, 7301, 7302, 7303]

    # Regime A: Dev + untouched OOS + all 6 seeds generalize cleanly above rotated & visual_off
    for bucket in ("dev_3seed", "oos_3seed", "all_6seed"):
        ra = summary["regime_a_compartment_da"][bucket]
        assert ra["singles"]["trained"]["lazer_acc"] > 0.38
        assert ra["singles"]["trained"]["exact_keys"] > 3.5 * ra["singles"]["rotated"]["exact_keys"]
        assert ra["singles"]["visual_off"]["lazer_acc"] < 0.01
        assert ra["chords"]["trained"]["chord_exact_keys"] > 1.8 * ra["chords"]["rotated"]["chord_exact_keys"]
        assert ra["chords_post"]["trained"]["chord_exact_keys"] > 2.0 * ra["chords_post"]["rotated"]["chord_exact_keys"]
        assert ra["song"]["av_sync"]["lazer_acc"] > 0.38
        assert ra["song"]["av_sync"]["exact_keys"] > 2.0 * ra["song"]["rotated"]["exact_keys"]
        assert ra["song"]["visual_off"]["lazer_acc"] < 0.01

    for s in summary["all_seeds"]:
        rs = summary["regime_a_compartment_da"]["per_seed"][str(s)]
        assert rs["singles"]["trained"]["exact_keys"] > 2.5 * rs["singles"]["rotated"]["exact_keys"]
        assert rs["song"]["av_sync"]["lazer_acc"] > rs["song"]["rotated"]["lazer_acc"]
        assert rs["song"]["av_sync"]["exact_keys"] > rs["song"]["rotated"]["exact_keys"]

    # Regime B (1-channel global DA, zero hand-WTA): generalizes across singles, chords_post, song
    gb = summary["regime_b_global_da"]["dev_3seed"]
    assert gb["singles"]["trained"]["lazer_acc"] > 0.30
    assert gb["singles"]["trained"]["exact_keys"] > 4.0 * gb["singles"]["rotated"]["exact_keys"]
    assert gb["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert gb["chords_post"]["trained"]["chord_exact_keys"] > 3.0 * gb["chords_post"]["rotated"]["chord_exact_keys"]
    assert gb["song"]["trained"]["lazer_acc"] > gb["song"]["rotated"]["lazer_acc"]
    assert gb["song"]["trained"]["exact_keys"] > gb["song"]["rotated"]["exact_keys"]

    # Seed 7201 intact outperforms every biological ablation on singles exact & song accuracy
    intact_7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]
    for abl_name in ("no_kcabp_ab_lobe", "no_dpm", "no_kc_kc", "no_lal_ps", "no_fbn_dan", "no_audio"):
        abl = summary["seed7201_ablations"][abl_name]
        assert intact_7201["singles"]["trained"]["exact_keys"] > abl["singles"]["trained"]["exact_keys"]
        assert intact_7201["song"]["av_sync"]["lazer_acc"] > abl["song"]["av_sync"]["lazer_acc"]
