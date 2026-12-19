"""Tests for the Real FlyWire FAFB v783 Inhibitory LAL/PS Premotor Circuit (`lal-premotor-001`)."""
from __future__ import annotations

import json

import numpy as np

from behavior.screens import sha
from synapses.bio_fly_bilateral import load_bilateral_lane_stream
from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.global_practice_fix import DEFAULT_GLOBAL_PRACTICE_CFG
from synapses.lal_premotor_connectome import (
    CONNECTOME_NPZ,
    DN_ROOTS,
    LAL_PREMOTOR_PARAMS,
    N_LAL_IN,
    OUT,
    init_lal_premotor_state,
    lal_premotor_step_1ms,
    load_lal_connectome,
    pack_lal_premotor_coeffs,
    run_coba_lal_episode,
    run_global_da_lal_episode,
    verify_open_loop_premotor_gates,
)


def test_lal_connectome_npz_integrity():
    """Verify exact FlyWire FAFB v783 DN<->DN and 18-IN LAL/PS matrices in lal_connectome.npz."""
    assert CONNECTOME_NPZ.exists(), f"Missing {CONNECTOME_NPZ}"
    conn = load_lal_connectome(CONNECTOME_NPZ)

    assert tuple(int(x) for x in conn["dn_roots"]) == DN_ROOTS
    assert len(conn["in_names"]) == N_LAL_IN == 18
    assert all(nt in ("gaba", "glutamate") for nt in conn["in_nts"])
    assert np.all(conn["in_nt_signs"] == -1.0)

    # Exact direct FlyWire v783 DN <-> DN counts: DNa03_R(2)->DNa02_R(3)=301, DNa02_R(3)->DNa03_R(2)=19
    w_dd = conn["w_dn_dn"]
    assert w_dd.shape == (4, 4)
    assert int(w_dd[2, 3]) == 301
    assert int(w_dd[3, 2]) == 19
    assert int(w_dd.sum()) == 320

    # Strict zero-contact sparsity preservation between raw synapse counts and normalized weights
    for raw_k, norm_k in (
        ("w_dn_dn", "w_dn_dn_norm"),
        ("w_dn_in", "w_dn_in_norm"),
        ("w_in_dn", "w_in_dn_norm"),
        ("w_in_in", "w_in_in_norm"),
        ("w_mb_in", "w_mb_in_norm"),
        ("w_rl_in", "w_rl_in_norm"),
    ):
        assert np.array_equal(conn[raw_k] == 0, conn[norm_k] == 0.0), f"Sparsity mismatch in {raw_k}"

    # Verify key FlyWire v783 anatomical landmarks
    in_names = conn["in_names"]
    ps100 = in_names.index("PS100_R")
    lal73 = in_names.index("LAL073_R")
    lal40 = in_names.index("LAL040_L")
    cb083 = in_names.index("CB0083_L")
    assert int(conn["w_dn_in"][3, ps100]) == 74 and int(conn["w_in_dn"][ps100, 2]) == 172
    assert int(conn["w_dn_in"][2, lal73]) == 34 and int(conn["w_in_dn"][lal73, 1]) == 262
    assert int(conn["w_mb_in"][2, lal40]) == 67 and int(conn["w_in_dn"][lal40, 3]) == 135
    assert int(conn["w_dn_in"][0, cb083]) == 13 and int(conn["w_in_dn"][cb083, 3]) == 98
    assert int((conn["w_in_in"] > 0).sum()) == 51


def test_lal_premotor_5_open_loop_gates():
    """All 5 biophysical open-loop premotor verification gates must pass."""
    gates = verify_open_loop_premotor_gates()
    assert gates["all_passed"] is True
    assert gates["gate1_zero_spontaneous"]["passed"] is True
    assert gates["gate1_zero_spontaneous"]["closed_loop_blank_5s_downs"] == 0
    assert gates["gate1_zero_spontaneous"]["closed_loop_steady_stripe_ge05s_downs"] == 0

    g2 = gates["gate2_real_2hop_suppression"]
    assert g2["passed"] is True
    assert g2["dna03_to_dng13_min_dv_mv"] <= -2.0
    assert g2["dna03_to_dna02_min_dv_mv"] <= -1.0
    assert g2["dna02_drive_ps100_spikes"] > 0
    assert g2["dna02_to_dna03_min_dv_mv"] <= -2.0

    g3 = gates["gate3_chord_preservation"]
    assert g3["passed"] is True
    assert len(g3["pairs"]) == 6
    assert all(p["both_fired"] for p in g3["pairs"].values())

    g4 = gates["gate4_stability"]
    assert g4["passed"] is True
    assert E_K_MV <= g4["voltage_bounds_mv"][0] <= g4["voltage_bounds_mv"][1] <= E_EXC_MV
    assert g4["post_stimulus_reverberatory_spikes"] == 0
    assert g4["dna02_spurious_spikes_under_5ns_dna03_burst"] == 0

    g5 = gates["gate5_ablation_difference"]
    assert g5["passed"] is True
    assert g5["competitor_spikes_lal_on"] < g5["competitor_spikes_lal_off"]
    assert g5["dng13_mean_suppression_mv"] >= 3.0


def test_lal_premotor_step_causality_and_voltage_bounds():
    """Direct 1 ms lal_premotor_step_1ms is strictly causal and respects [E_K, E_exc]."""
    conn = load_lal_connectome()
    lc, in_coba = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)

    def run_seq(dn_sp_seq):
        n_ms = len(dn_sp_seq)
        vd, vs, ahp, ref, s_in, s_dn_in, s_dn_dir = init_lal_premotor_state(N_LAL_IN)
        s_mbl = np.zeros(7, dtype=np.float64)
        s_mbr = np.zeros(4, dtype=np.float64)
        g_exc = np.zeros(4, dtype=np.float64)
        g_inh = np.zeros(4, dtype=np.float64)
        in_sp = np.zeros(N_LAL_IN, dtype=np.int64)
        out_inh = np.zeros((n_ms, 4), dtype=np.float64)
        vmin, vmax = 0.0, -100.0
        for t in range(n_ms):
            _, mn, mx = lal_premotor_step_1ms(
                vd, vs, ahp, ref, s_in, s_dn_in, s_dn_dir,
                s_mbl, s_mbr, 0.0, 0.0, dn_sp_seq[t],
                conn["w_dn_in_norm"], conn["w_in_dn_norm"], conn["w_in_in_norm"],
                conn["w_mb_in_norm"], conn["w_rl_in_norm"], conn["w_dn_dn_norm"],
                lc, in_coba, g_exc, g_inh, in_sp,
            )
            out_inh[t] = g_inh
            vmin = min(vmin, mn)
            vmax = max(vmax, mx)
        return out_inh, vmin, vmax

    seq_a = np.zeros((120, 4), dtype=np.int8)
    seq_a[10, 2] = 1
    seq_a[25, 2] = 1
    seq_b = seq_a.copy()
    seq_b[60:100, :] = 1  # Massive future burst after t=60 ms

    inh_a, mn_a, mx_a = run_seq(seq_a)
    inh_b, mn_b, mx_b = run_seq(seq_b)
    assert np.array_equal(inh_a[:60], inh_b[:60])
    assert not np.array_equal(inh_a[60:], inh_b[60:])
    assert E_K_MV <= mn_a <= mx_a <= E_EXC_MV
    assert E_K_MV <= mn_b <= mx_b <= E_EXC_MV


def test_closed_loop_causality_and_zero_hand_wta_bypass():
    """Verify strict closed-loop causality (Regime A & B) and 100% bypass of hand-WTA in real_lal_ps."""
    kl, kr, d4, t_sg, _, _ = load_bilateral_lane_stream(7201, "song")
    n_sub = 400
    f_cut = 200
    t_cut_ms = f_cut * 5
    kl_a = np.array(kl[:n_sub], dtype=np.float64)
    kr_a = np.array(kr[:n_sub], dtype=np.float64)
    d4_a = np.array(d4[:n_sub], dtype=np.float64)
    kl_b = kl_a.copy(); kr_b = kr_a.copy(); d4_b = d4_a.copy()
    kl_b[f_cut:] = 0.0; kr_b[f_cut:] = 0.0; d4_b[f_cut:] = 0.0
    t_sub = [t[t <= n_sub * 5] for t in t_sg]

    # Regime A causality
    ea = run_coba_lal_episode(kl_a, kr_a, d4_a, t_sub, rng_seed=4242, training=True)
    eb = run_coba_lal_episode(kl_b, kr_b, d4_b, t_sub, rng_seed=4242, training=True)
    for k in range(4):
        assert np.array_equal(ea["downs"][k][ea["downs"][k] <= t_cut_ms], eb["downs"][k][eb["downs"][k] <= t_cut_ms])

    # Regime B causality + structural proof that gda_g_lat_dn_mv is 100% unused in real_lal_ps (lateral_mode=2)
    ga = run_global_da_lal_episode(kl_a, kr_a, d4_a, t_sub, rng_seed=4243, lateral_mode=2, training=True)
    gb = run_global_da_lal_episode(kl_b, kr_b, d4_b, t_sub, rng_seed=4243, lateral_mode=2, training=True)
    for k in range(4):
        assert np.array_equal(ga["downs"][k][ga["downs"][k] <= t_cut_ms], gb["downs"][k][gb["downs"][k] <= t_cut_ms])

    cfg_poison_wta = dict(DEFAULT_GLOBAL_PRACTICE_CFG, gda_g_lat_dn_mv=999.0)
    ga_poison = run_global_da_lal_episode(
        kl_a, kr_a, d4_a, t_sub, rng_seed=4243, lateral_mode=2, training=True, cfg=cfg_poison_wta
    )
    for k in range(4):
        assert np.array_equal(ga["downs"][k], ga_poison["downs"][k])
        assert np.array_equal(ga["ups"][k], ga_poison["ups"][k])


def test_archived_study_artifacts_and_3seed_metrics():
    """Verify archived results/lal-premotor-001/ artifacts, manifest SHA, and 3-seed claims."""
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and CONNECTOME_NPZ.exists()

    study = json.loads(study_p.read_text(encoding="utf8"))
    assert study["lal_connectome_sha256"] == sha(CONNECTOME_NPZ)
    assert study["seeds"] == [7201, 7202, 7203]

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["open_loop_gates"]["all_passed"] is True
    assert summary["connectome_audit"]["n_2hop_inhibitory_directed_paths"] == 50
    assert summary["connectome_audit"]["n_shared_inhibitory_all_ge2_dns"] == 65

    # Regime A: beats rotated & visual_off (< 1%) across all 4 evaluation phases
    mc = summary["means"]["compartment_da_real_lal"]
    for phase in ("singles", "chords", "chords_post", "song"):
        assert mc[phase]["trained"]["lazer_acc"] > mc[phase]["rotated"]["lazer_acc"]
        assert mc[phase]["visual_off"]["lazer_acc"] < 0.01

    # Regime B (1-channel global DA, zero hand-written WTA): beats rotated & visual_off (< 1%),
    # beats no_lateral_inh on singles exact_keys (27.75% vs 20.58%) and on song acc & exact_keys
    mg_real = summary["means"]["global_da_real_lal_ps"]
    mg_none = summary["means"]["global_da_no_lateral_inh"]
    assert mg_real["singles"]["trained"]["lazer_acc"] > mg_real["singles"]["rotated"]["lazer_acc"]
    assert mg_real["singles"]["trained"]["exact_keys"] > mg_real["singles"]["rotated"]["exact_keys"]
    assert mg_real["singles"]["trained"]["exact_keys"] > mg_none["singles"]["trained"]["exact_keys"]
    assert mg_real["song"]["trained"]["lazer_acc"] > mg_none["song"]["trained"]["lazer_acc"]
    assert mg_real["song"]["trained"]["exact_keys"] > mg_none["song"]["trained"]["exact_keys"]
    assert mg_real["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert mg_real["song"]["visual_off"]["lazer_acc"] < 0.01
