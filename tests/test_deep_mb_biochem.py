"""Unit and biophysical verification tests for Deep Mushroom Body Biochemistry & Micro-Connectome (`deep-mb-biochem-001`)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_6seed_coba import load_any_bilateral_stream
from synapses.bio_fly_bilateral import BILAT_NPZ
from synapses.coba_spiking_vpn import (
    E_EXC_MV,
    E_K_MV,
    KC_E_L,
    SPIKING_VPN_PARAMS,
    pack_coba_kc_coeffs,
)
from synapses.deep_mb_biochem import (
    APL_ROOTS,
    CONNECTOME_NPZ,
    DAN_GROUPS,
    DEFAULT_DEEP_MB_CFG,
    DPM_ROOTS,
    MBON11_ORDER,
    MOLECULAR_PARAMS,
    NAMED_FBN_TYPES,
    OUT,
    _run_molecular_protocol,
    bilateral_deep_kc_dpm_step_1ms,
    load_deep_mb_connectome,
    run_deep_mb_bilateral_episode,
    summarize_deep_mb_connectome,
    verify_gate1_kc_kc_stability,
    verify_gate2_rutabaga_coincidence,
    verify_gate3_pairing_order,
    verify_gate4_dunce_pde,
    verify_gate5_dpm_5ht_consolidation,
    verify_gate6_mbon11_to_ppl101,
)


def test_deep_mb_connectome_npz_integrity():
    """Verify exact FlyWire FAFB v783 deep-MB micro-connectome matrices & alignment."""
    assert CONNECTOME_NPZ.exists(), f"Missing {CONNECTOME_NPZ}"
    conn = load_deep_mb_connectome(CONNECTOME_NPZ)
    bilat = np.load(BILAT_NPZ, allow_pickle=True)

    # Exact alignment to the 295 bilateral KCg-d neurons (147 L + 148 R)
    assert len(conn["kc_ids"]) == 295
    assert len(conn["kc_left_ids"]) == 147
    assert len(conn["kc_right_ids"]) == 148
    assert np.array_equal(conn["kc_ids"], np.asarray([int(x) for x in bilat["kc_bilateral_ids"]], dtype=np.int64))
    assert tuple(int(x) for x in conn["dpm_roots"]) == DPM_ROOTS
    assert tuple(int(x) for x in conn["apl_roots"]) == APL_ROOTS
    assert tuple(str(x) for x in conn["mbon11_order"]) == MBON11_ORDER
    assert tuple(str(x) for x in conn["dan_groups"]) == DAN_GROUPS
    assert tuple(str(x) for x in conn["named_fbn_types"]) == NAMED_FBN_TYPES

    # KCg-d <-> KCg-d recurrent matrix & CSR consistency
    kc_kc = conn["kc_to_kc"]
    assert kc_kc.shape == (295, 295)
    assert np.all(np.diag(kc_kc) == 0)
    assert int((kc_kc > 0).sum()) == 966
    assert int(conn["kc_kc_neuropil_rows"]) == 2441
    assert int(kc_kc.sum()) == 6039
    assert int(kc_kc[:147, :147].sum()) == 3474
    assert int(kc_kc[147:, 147:].sum()) == 2565
    assert int(kc_kc[:147, 147:].sum() + kc_kc[147:, :147].sum()) == 0
    assert len(conn["kc_kc_indptr"]) == 296
    assert len(conn["kc_kc_indices"]) == 966
    assert len(conn["kc_kc_w"]) == 966
    assert np.all(conn["kc_kc_w"] > 0.0)

    # Bilateral DPM / APL / MBON11 / DAN / 2-hop FBN landmarks
    an = summarize_deep_mb_connectome(conn)
    assert an["dpm_circuit"]["kc_to_dpm_syn"] == 3635
    assert an["dpm_circuit"]["dpm_to_kc_syn"] == 454
    assert an["dpm_circuit"]["dpm_to_apl_syn"] == 3170
    assert an["dpm_circuit"]["apl_to_dpm_syn"] == 2993
    assert an["dpm_circuit"]["dpm_to_mbon11_syn"] == 81
    assert an["dpm_circuit"]["dpm_to_mbon11_left_right_syn"] == [75, 6]
    assert an["kc_to_dan_syn"]["PPL103"] == 479
    assert an["kc_to_dan_syn"]["PPL101"] == 68
    assert an["kc_to_dan_syn"]["PAM08"] == 68
    assert an["mbon11_to_ppl101"]["total_syn"] == 165
    assert an["mbon11_to_ppl101"]["left_right_syn"] == [82, 83]
    for fbn_ct in NAMED_FBN_TYPES:
        assert an["named_fbn_2hop"][fbn_ct]["mbon_in_syn"] > 0
        assert an["named_fbn_2hop"][fbn_ct]["dan_out_syn"] > 0


def test_all_6_open_loop_biophysical_gates_live():
    """All 6 open-loop biophysical gates must pass live with published physiological parameters."""
    conn = load_deep_mb_connectome(CONNECTOME_NPZ)

    g1 = verify_gate1_kc_kc_stability(conn, DEFAULT_DEEP_MB_CFG)
    assert g1["passed"] is True
    assert 0.5 <= g1["kc_mean_hz"] <= 10.0
    assert g1["post_stimulus_silence_spikes"] == 0
    assert g1["decode_4lane_bilateral"] >= 0.98
    assert E_K_MV <= g1["v_bounds_mv"][0] <= g1["v_bounds_mv"][1] <= E_EXC_MV

    g2 = verify_gate2_rutabaga_coincidence(MOLECULAR_PARAMS)
    assert g2["passed"] is True
    assert g2["wt_dw"] < -0.10
    assert g2["ltd_elimination_fraction"] >= 0.90

    g3 = verify_gate3_pairing_order(MOLECULAR_PARAMS)
    assert g3["passed"] is True
    assert g3["forward_plus50ms"]["dw"] < -0.10
    assert g3["fwd_to_bwd50_pka_ratio"] > 1.8
    assert g3["fwd_to_bwd300_pka_ratio"] > 5.0
    assert g3["kc_alone"]["pka_int"] == 0.0

    g4 = verify_gate4_dunce_pde(MOLECULAR_PARAMS)
    assert g4["passed"] is True
    assert g4["camp_buildup_ratio"] > 5.0
    assert g4["dunce_tonic_weight_drift"] > 5.0 * max(g4["wt_tonic_weight_drift"], 1e-6)
    assert g4["wt_temporal_specificity"] > 0.70
    assert g4["dunce_temporal_specificity"] < g4["wt_temporal_specificity"] - 0.25

    g5 = verify_gate5_dpm_5ht_consolidation(MOLECULAR_PARAMS)
    assert g5["passed"] is True
    assert 0.80 <= g5["immediate_stm_ratio"] <= 1.25
    assert g5["retention_30s_drop_fraction"] >= 0.55

    g6 = verify_gate6_mbon11_to_ppl101(conn, MOLECULAR_PARAMS)
    assert g6["passed"] is True
    assert g6["mbon11_to_ppl101_synapses"] == 165
    assert g6["strictly_monotonic_suppression"] is True
    assert g6["suppression_at_60hz"] >= 0.35


def test_molecular_synapse_causality_and_invariants():
    """Verify strict causality, non-negativity, and weight bounds of the molecular ODE."""
    # Zero input -> zero Ca/PKA, unchanged weights
    ca0, camp0, pka0, wf0, ws0, we0 = _run_molecular_protocol([], [], duration_s=1.0, dt_s=0.001)
    assert np.all(ca0 == 0.0) and np.all(pka0 == 0.0)
    assert np.allclose(wf0, 0.5) and np.allclose(ws0, 0.5) and np.allclose(we0, 0.5)

    # Causality: future stimulus at t >= 500 ms cannot affect trace before 500 ms
    res_a = _run_molecular_protocol([100.0], [150.0], duration_s=1.0, dt_s=0.001)
    res_b = _run_molecular_protocol([100.0, 600.0], [150.0, 650.0], duration_s=1.0, dt_s=0.001)
    for arr_a, arr_b in zip(res_a, res_b):
        assert np.array_equal(arr_a[:500], arr_b[:500])
        assert not np.array_equal(arr_a[600:], arr_b[600:])

    # Bounds check
    ca_b, camp_b, pka_b, wf_b, ws_b, we_b = res_b
    assert np.all(ca_b >= 0.0) and np.all(camp_b >= 0.0) and np.all(pka_b >= 0.0)
    assert np.all((wf_b >= 0.0) & (wf_b <= 1.0))
    assert np.all((ws_b >= 0.0) & (ws_b <= 1.0))
    assert np.all((we_b >= 0.0) & (we_b <= 1.0))


def test_bilateral_deep_kc_dpm_step_invariants():
    """Direct 1 ms bilateral_deep_kc_dpm_step_1ms respects voltage bounds and DPM ablation."""
    conn = load_deep_mb_connectome(CONNECTOME_NPZ)
    kc_coeffs = pack_coba_kc_coeffs(SPIKING_VPN_PARAMS)
    e_l = kc_coeffs[KC_E_L]
    q_ca = float(np.exp(-1.0 / 50.0))
    q_dm = float(np.exp(-1.0 / 25.0))
    q_dg = float(np.exp(-1.0 / 150.0))
    q_ht = float(np.exp(-0.001 / 2.0))

    def run_steps(dpm_scale: float):
        v_kc = np.full(295, e_l, dtype=np.float64)
        ref_kc = np.zeros(295, dtype=np.int32)
        g_sfa = np.zeros(295, dtype=np.float64)
        s_kc = np.zeros(295, dtype=np.float64)
        ca_kc = np.zeros(295, dtype=np.float64)
        g_vpn = np.zeros(295, dtype=np.float64)
        g_vpn[:20] = 3.0
        g_vpn[147:167] = 3.0
        s_apl = np.zeros(2, dtype=np.float64)
        v_dpm = np.zeros(2, dtype=np.float64)
        s_dpm_gaba = np.zeros(2, dtype=np.float64)
        dpm_5ht = np.zeros(2, dtype=np.float64)
        buf = np.zeros(295, dtype=np.float64)
        vmin, vmax = 0.0, -100.0
        tot_sp = 0
        for _ in range(150):
            sl, sr, mn, mx = bilateral_deep_kc_dpm_step_1ms(
                v_kc, ref_kc, g_sfa, s_kc, ca_kc, g_vpn,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                conn["kc_kc_indptr"], conn["kc_kc_indices"], conn["kc_kc_w"],
                conn["kc_to_dpm_w"], conn["dpm_to_kc_w"],
                0.08, 0.14 * dpm_scale, 0.08 * dpm_scale, dpm_scale,
                q_ca, q_dm, q_dg, q_ht, kc_coeffs, buf,
            )
            tot_sp += sl + sr
            vmin = min(vmin, mn)
            vmax = max(vmax, mx)
        return tot_sp, dpm_5ht, s_dpm_gaba, vmin, vmax

    sp_on, ht_on, gaba_on, mn_on, mx_on = run_steps(1.0)
    sp_off, ht_off, gaba_off, mn_off, mx_off = run_steps(0.0)
    assert sp_on > 0 and sp_off > 0
    assert np.all(ht_on > 0.0) and np.all(gaba_on > 0.0)
    assert np.all(ht_off == 0.0) and np.all(gaba_off == 0.0)
    assert E_K_MV <= mn_on <= mx_on <= E_EXC_MV
    assert E_K_MV <= mn_off <= mx_off <= E_EXC_MV


def test_closed_loop_causality_voltage_bounds_and_ablations():
    """Verify strict causality, voltage bounds, visual_off silence, and DPM/KC-KC flags in closed loop."""
    conn = load_deep_mb_connectome(CONNECTOME_NPZ)
    kl, kr, d4, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5

    kl_a = np.asarray(kl[:n_sub], dtype=np.float64)
    kr_a = np.asarray(kr[:n_sub], dtype=np.float64)
    d4_a = np.asarray(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy()
    kr_b = kr_a.copy()
    d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0
    kr_b[f_cut:] = 0.0
    d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    ea = run_deep_mb_bilateral_episode(
        kl_a, kr_a, d4_a, t_sub, rng_seed=4242, training=True, deep_conn=conn
    )
    eb = run_deep_mb_bilateral_episode(
        kl_b, kr_b, d4_b, t_sub, rng_seed=4242, training=True, deep_conn=conn
    )
    for k in range(4):
        assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])
        assert np.array_equal(ea["ups"][k][ea["ups"][k] <= t_cut_ms], eb["ups"][k][eb["ups"][k] <= t_cut_ms])

    assert E_K_MV <= ea["v_min_mv"] <= ea["v_max_mv"] <= E_EXC_MV
    assert ea["dpm_5ht_mean_lr"][0] > 0.0 and ea["dpm_5ht_mean_lr"][1] > 0.0

    # DPM ablation strictly zeros DPM 5-HT release
    e_nodpm = run_deep_mb_bilateral_episode(
        kl_a, kr_a, d4_a, t_sub, rng_seed=4242, training=True,
        cfg=dict(DEFAULT_DEEP_MB_CFG, dpm_scale=0.0), deep_conn=conn,
    )
    assert e_nodpm["dpm_5ht_mean_lr"] == [0.0, 0.0]

    # Visual-off control produces zero KC firing
    e_voff = run_deep_mb_bilateral_episode(
        kl_a, kr_a, d4_a, t_sub, rng_seed=4242, training=False, visual_off=True, deep_conn=conn
    )
    assert e_voff["kc_l_hz"] == 0.0 and e_voff["kc_r_hz"] == 0.0


def test_archived_study_artifacts_and_3seed_metrics():
    """Verify archived results/deep-mb-biochem-001/ artifacts, SHA manifest, 6 gates, 3-seed metrics & ablations."""
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and CONNECTOME_NPZ.exists()

    study = json.loads(study_p.read_text(encoding="utf8"))
    assert study["name"] == "deep-mb-biochem-001"
    assert study["seeds"] == [7201, 7202, 7203]
    assert study["connectome_npz_sha256"] == sha(CONNECTOME_NPZ)

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert len(summary["gates"]) == 6

    # 3-seed unseen OD9 closed-loop verification across all 4 phases
    agg = summary["closed_loop_3seed_mean"]
    for phase in ("singles", "chords", "chords_post", "song"):
        assert agg[phase]["trained"]["lazer_acc"] > agg[phase]["rotated"]["lazer_acc"]
        assert agg[phase]["trained"]["exact_keys"] > agg[phase]["rotated"]["exact_keys"]
        assert agg[phase]["trained"]["utility"] > agg[phase]["rotated"]["utility"]
        assert agg[phase]["visual_off"]["lazer_acc"] < 0.01

    assert agg["singles"]["trained"]["lazer_acc"] > agg["singles"]["initial"]["lazer_acc"] + 0.15
    assert agg["singles"]["trained"]["exact_keys"] > 5.0 * agg["singles"]["rotated"]["exact_keys"]
    assert agg["song"]["trained"]["lazer_acc"] > agg["song"]["initial"]["lazer_acc"] + 0.08
    assert agg["song"]["trained"]["exact_keys"] > 2.0 * agg["song"]["rotated"]["exact_keys"]

    # Seed 7201 ablations: intact outperforms no_rutabaga and no_dpm on singles, chords_post & song
    intact = summary["closed_loop_per_seed"]["7201"]
    abl = summary["seed7201_ablations"]
    assert set(abl.keys()) == {"no_kc_kc", "no_dpm", "no_rutabaga"}
    for abl_key in ("no_dpm", "no_rutabaga"):
        assert intact["singles"]["trained"]["lazer_acc"] > abl[abl_key]["singles"]["trained"]["lazer_acc"]
        assert intact["singles"]["trained"]["exact_keys"] > abl[abl_key]["singles"]["trained"]["exact_keys"]
        assert intact["chords_post"]["trained"]["lazer_acc"] > abl[abl_key]["chords_post"]["trained"]["lazer_acc"]
        assert intact["song"]["trained"]["lazer_acc"] > abl[abl_key]["song"]["trained"]["lazer_acc"]
        assert intact["song"]["trained"]["exact_keys"] > abl[abl_key]["song"]["trained"]["exact_keys"]
