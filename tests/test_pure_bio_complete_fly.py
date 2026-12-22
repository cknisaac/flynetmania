"""Tests for Step C (`pure-bio-complete-fly-001`): Pure-Biology `140,843`-Neuron Complete Digital Fly."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest
import torch

import synapses.pure_bio_complete_fly as pbf
from synapses.complete_cns_shaping_training import load_shaping_assets
from synapses.manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, load_manc_v12_connectome
from synapses.unified_complete_fly import WINNER_WEIGHTS_NPZ, load_frozen_winner_weights


@pytest.fixture(scope="module")
def pure_bio_assets():
    an, w_sh, gk = load_shaping_assets()
    mc = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ws = load_frozen_winner_weights(WINNER_WEIGHTS_NPZ)
    return an, w_sh, gk, mc, ws


def test_architecture_counts_and_zero_shortcuts():
    assert pbf.N_OPTIC_NEURONS == 201
    assert pbf.N_OPTIC_COMPARTMENTS == 205
    assert pbf.N_BRAIN_NEURONS == 139248
    assert pbf.N_CERVICAL_POSTURE_DNS == 8
    assert pbf.N_VNC_NEURONS == 1394
    assert pbf.N_PURE_BIO_TOTAL_NEURONS == 140843
    assert pbf.PURE_BIO_T_REF_DN_MS == pytest.approx(3.0)
    assert pbf.PURE_BIO_TAU_BK_DN_MS == pytest.approx(3.0)
    assert pbf.PURE_BIO_TAU_DSK_DN_MS == pytest.approx(25.0)
    assert pbf.PureBioMancBody.direct_optic_to_vnc_bypass is False
    assert pbf.PureBioCompleteFlyCNS.direct_optic_to_vnc_bypass is False

    src = inspect.getsource(pbf)
    assert "compute_optic_v7_streams" not in src
    assert "tonic4_row=" not in src, "PureBioMancBody must NEVER accept direct optic tonic4_row bypass!"


def test_all_5_pure_bio_biophysical_gates(pure_bio_assets):
    an, w_sh, gk, mc, ws = pure_bio_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = pbf.verify_pure_bio_complete_fly_gates(an, w_sh, mc, gk, ws, device=dev, dur_s=5.0)

    assert g["n_total_neurons"] == 140843
    assert g["n_total"] == 5
    assert g["n_passed"] == 5
    assert g["passed"] is True

    # Gate 1 (P1-1): Graded non-spiking APL_L/R & DPM_L/R + bit-exact CUDA Graph
    g1 = g["graded_nonspiking_apl_dpm"]
    assert g1["passed"] is True
    assert g1["dark_apl_spikes"] == 0
    assert g1["dark_dpm_spikes"] == 0
    assert g1["active_apl_spikes"] == 0
    assert g1["active_dpm_spikes"] == 0
    assert g1["apl_v_active_scalar_mv"] > g1["apl_v_dark_scalar_mv"]
    assert g1["kc_olf_hz_apl_intact"] < g1["kc_olf_hz_apl_ko"]
    assert max(g1["dpm_5ht_active"]) > 0.0
    if dev.type == "cuda":
        gp = g1["cuda_graph_parity"]
        assert gp["passed"] is True
        assert gp["cuda_graph_active"] is True
        assert gp["dn_bit_exact"] is True
        assert gp["all_139k_neurons_bit_exact"] is True
        assert gp["max_spike_count_diff"] == 0

    # Gate 2 (P1-7): Live fast 5 ms + slow MBON->DN, 3.0 ms DN ref, split BK 3 ms + dSK 25 ms, Dale's Law
    g2 = g["native_fast_plus_slow_mbon_dn_and_3ms_ref"]
    assert g2["passed"] is True
    assert g2["native_fast_mbon_dn"]["native_fast_mbon_edges_intact"] is True
    assert g2["native_fast_mbon_dn"]["n_edges"] > 0
    assert g2["native_fast_mbon_dn"]["min_weight"] > 0.0
    assert g2["t_ref_dn_ms"] == [3.0, 3.0, 3.0, 3.0]
    assert g2["tau_bk_dn_ms"] == pytest.approx(3.0)
    assert g2["tau_dsk_dn_ms"] == pytest.approx(25.0)
    assert g2["dales_law_cns_winner"]["dales_law_valid"] is True
    assert g2["dales_law_cns_winner"]["gi_from_kc_max"] == 0.0
    assert g2["dales_law_pure_bio_l5_transplant"]["dales_law_valid"] is True
    assert g2["dales_law_pure_bio_l5_transplant"]["n_dns_gt_50hz"] == 0

    # Gate 3 (P0-5): Zero direct optic->VNC bypass + exact +5 ms cervical neck delay proof
    g3 = g["zero_optic_vnc_bypass_5ms_neck_delay"]
    assert g3["passed"] is True
    assert g3["direct_optic_to_vnc_bypass"] is False
    assert g3["neck_delay_ms"] == 5
    assert g3["cervical_hold_dn_spikes_frame_t"] > 0
    assert g3["frame_t_vnc_v_max_diff_mv"] == 0.0
    assert g3["frame_t_vnc_gdn_max_diff_ns"] == 0.0
    assert g3["frame_t_ctrl_max_diff"] == 0.0
    assert g3["frame_t_key_norm_max_diff"] == 0.0
    assert g3["frame_tp1_vnc_v_max_diff_mv"] > 0.0
    assert g3["frame_tp1_vnc_gdn_max_diff_ns"] > 0.0
    assert g3["unprimed_tonic_2s_downs"] == 0

    # Gate 4 (P1-2): 100% MN-only NMJ (0 INs at NMJ!) + 11,681 L<->R & 5,443 T1<->T2 intact
    g4 = g["pure_mn_only_nmj"]
    assert g4["passed"] is True
    assert g4["n_in_at_nmj"] == 0
    assert g4["n_an_at_nmj"] == 0
    assert len(g4["mn_flex_per_leg"]) == 4 and all(c > 0 for c in g4["mn_flex_per_leg"])
    assert len(g4["mn_ext_per_leg"]) == 4 and all(c > 0 for c in g4["mn_ext_per_leg"])
    assert g4["commissural_lr_in_in_edges"] == 11681
    assert g4["inter_leg_t1_t2_in_in_edges"] == 5443
    assert g4["rest_5s_downs"] == 0
    assert all(t >= 9 for t in g4["taps_10hz_per_leg"])
    assert g4["cross_leg_false_taps"] == [0, 0, 0, 0]

    # Gate 5: Full 5-level pure-bio rest gate (dark tethered/compliant + live 4,546-afferent compliant)
    g5 = g["full_5level_pure_bio_rest_gate"]
    assert g5["passed"] is True
    assert g5["all_modalities_active"] is True
    for k in ("dark_tethered", "dark_compliant", "multisensory_5level_compliant"):
        assert g5[k]["n_total_neurons"] == 140843
        assert g5[k]["total_downs"] == 0
        assert g5[k]["n_dns_gt_50hz"] == 0
        assert g5[k]["apl_spikes"] == 0
        assert g5[k]["dpm_spikes"] == 0
        assert -85.0 <= g5[k]["v_bounds_mv"][0] <= g5[k]["v_bounds_mv"][1] <= 10.0


def test_pure_bio_l5_weight_mapper_strict_dales_law(pure_bio_assets):
    an, _, _, _, _ = pure_bio_assets
    m = pbf.map_pure_bio_l5_weights_to_139k(an, pbf.PURE_BIO_L5_WEIGHTS_NPZ)
    assert float(m["min_raw_weight"]) >= 0.0
    assert int(m["n_edges_total"]) == 1399
    assert int(m["n_edges_mapped"]) > 1300
    assert float(m["kc_direct_mult"].min()) >= 0.0


def test_pure_bio_summary_and_readme_integrity():
    summary_path = pbf.OUT / "summary.json"
    readme_path = pbf.OUT / "README.md"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert readme_path.exists(), f"Missing {readme_path}"

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["study"] == "pure-bio-complete-fly-001"
    arch = s["architecture"]
    assert arch["n_total_neurons"] == 140843
    assert arch["n_optic_coba_neurons"] == 201
    assert arch["n_brain_flywire_neurons"] == 139248
    assert arch["n_vnc_manc_neurons"] == 1394
    assert arch["p1_1_graded_apl_dpm"] is True
    assert arch["p1_7_live_fast_plus_slow_mbon_dn"] is True
    assert arch["p1_7_t_ref_dn_ms"] == pytest.approx(3.0)
    assert arch["p0_5_direct_optic_to_vnc_bypass"] is False
    assert arch["p0_5_neck_delay_ms"] == 5
    assert arch["p1_2_n_in_at_nmj"] == 0

    g = s["gates"]
    assert g["passed"] is True
    assert g["n_passed"] == 5
    assert g["n_total"] == 5
    for gk in (
        "graded_nonspiking_apl_dpm",
        "native_fast_plus_slow_mbon_dn_and_3ms_ref",
        "zero_optic_vnc_bypass_5ms_neck_delay",
        "pure_mn_only_nmj",
        "full_5level_pure_bio_rest_gate",
    ):
        assert g[gk]["passed"] is True, f"Saved gate {gk} failed"

    md = readme_path.read_text(encoding="utf-8")
    assert md.startswith("# Pure-Biology Complete Digital Fly")
    assert "140,843" in md
    assert "n_in_at_nmj" in md or "MN-Only" in md


def test_cervical_dn_reciprocal_inhibition():
    cdn = pbf.CentralBrainCervicalPostureDNs()
    z_dn = np.zeros((5, 4), dtype=np.int8)
    dn_prime = np.zeros((5, 4), dtype=np.int8)
    dn_prime[0, :] = 1
    cdn.step_5ms(dn_prime, optic_tonic4=np.zeros(4))

    # Sustained LC10 hold drives DN_hold and sustains s_eff_hold >= 0.65
    hold_sp = 0
    for _ in range(20):
        dh, de = cdn.step_5ms(z_dn, optic_tonic4=np.full(4, 0.46))
        hold_sp += int(dh.sum())
        assert int(de.sum()) == 0
    assert hold_sp > 0
    assert np.all(cdn.s_eff_hold >= 0.64)

    # Tm1 OFF edge immediately shuts off DN_hold, fires DN_ext, and suppresses s_eff_hold below threshold
    off_hold_sp = 0
    off_ext_sp = 0
    for f in range(4):  # 20 ms of OFF pulse
        t4_off = np.full(4, -0.45 * np.exp(-(f * 5.0) / 22.0))
        dh, de = cdn.step_5ms(z_dn, optic_tonic4=t4_off)
        off_hold_sp += int(dh.sum())
        off_ext_sp += int(de.sum())
    assert off_hold_sp == 0, "DN_hold must shut off immediately on Tm1 OFF edge"
    assert off_ext_sp > 0, "DN_ext must burst cleanly on Tm1 OFF edge"
    assert np.all(cdn.s_eff_hold < cdn.eff_thresh), "s_eff_hold must be rapidly suppressed on OFF edge"

    # Subsequent positive optic flicker without a fresh DN_play onset must NOT re-fire DN_hold
    re_dh, _ = cdn.step_5ms(z_dn, optic_tonic4=np.full(4, 0.46))
    assert int(re_dh.sum()) == 0


def test_ln_hold_and_release_gate(pure_bio_assets):
    _, _, _, mc, _ = pure_bio_assets
    res = pbf.verify_ln_hold_and_release_gate(mc)

    assert res["passed"] is True
    assert res["direct_optic_to_vnc_bypass"] is False
    assert res["neck_delay_ms"] == 5

    for mode in ("tethered", "compliant"):
        m = res["modes"][mode]
        assert m["passed"] is True, f"LN hold & release gate failed in {mode}: {m}"
        assert m["invariants_ok"] is True
        assert m["rest_5s_downs"] == 0
        assert 9.0 <= m["rest_5s_mn_ext_hz"] <= 12.0
        assert all(t >= 9 for t in m["taps_10hz_per_leg"])
        assert m["cross_leg_false_taps_10hz"] == [0, 0, 0, 0]
        assert all(45.0 <= h <= 85.0 for h in m["mean_hold_10hz_ms"])
        assert m["short_tap_cross_downs"] == 0
        assert all(40 <= h <= 95 for h in m["short_tap_hold_ms"])
        assert m["min_hold_coverage"] >= 0.95
        assert m["max_release_latency_ms"] <= 40
        assert m["total_cross_leg_false_presses"] == 0
        assert m["total_post_off_hold_dn_spikes"] == 0


def test_localized_apl_compartment_dissociation(pure_bio_assets):
    """M2 (Amin et al. 2020): Olfactory stimulation depolarizes V_APL_olf strongly more than V_APL_vis with 0 APL spikes."""
    an, _, gk, _, _ = pure_bio_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = pbf.PureBio139kBrain(an, ppl1_gk_ton=gk, bg_hz=2.0, rng_seed=8100, use_cuda_graph=False, device=dev)
    br.reset(rng_seed=8100)
    assert br.n_apl_graded_edges == 5574
    n_world = br.n_world
    n_orn = len(an["pops"]["groups"]["orn"])
    rng = np.random.default_rng(42)
    for _ in range(40):  # 200 ms strong olfactory stimulation, vision off
        ws = np.zeros((5, n_world), dtype=bool)
        ws[:, :n_orn] = rng.random((5, n_orn)) < 0.08
        br.step_5ms(None, world_senses_5ms=ws, learn=False)
    sr = br.get_summary_rates()
    assert sr["apl_spikes"] == 0
    for side in (0, 1):
        assert sr["apl_v_olf_mean_mv"][side] > sr["apl_v_vis_mean_mv"][side] + 8.0
        assert sr["apl_v_olf_max_mv"][side] > sr["apl_v_vis_max_mv"][side] + 15.0
        # Electrotonic axial coupling still modestly depolarizes visual APL above V_rest (-52 mV)
        assert sr["apl_v_vis_max_mv"][side] > br.v_rest + 1.0


def test_native_posture_dns_physiological_rate_and_zero_masking(pure_bio_assets):
    """C7: Native posture DNs use t_ref=3 ms, real tau_m=20 ms, fire <45 Hz, ZERO post-spike masking, and 30-40 ms LN release."""
    an, _, gk, mc, _ = pure_bio_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cns = pbf.PureBioCompleteFlyCNS(
        brain_anatomy=an, manc_conn=mc, ppl1_gk_ton=gk,
        native_posture=True, use_cuda_graph=False, device=dev,
    )
    b = cns.brain
    assert torch.allclose(b.t_ref_vec[b.native_posture_i, 0], torch.full((8,), 3.0, device=dev))
    # Verify no post-spike `& armed` masking exists in source
    src = inspect.getsource(pbf.PureBio139kBrain._one_frame_5ms_gpu_ops)
    assert "& armed" not in src

    for k in range(4):
        cns.reset(rng_seed=8100)
        pulse = np.zeros((5, b.n_vis), dtype=np.float32)
        pulse[0, b.vis_idx_to_pos[int(an["cmap"]["dn_idxs"][k])]] = 40.0
        post_hold = 0
        for t in range(0, 700, 5):
            tonic = np.zeros(4, dtype=np.float32)
            if 75 <= t < 450:
                tonic[k] = 0.46
            elif 450 <= t < 510:
                tonic[k] = -0.45 * np.exp(-(t - 450) / 22.0)
            out = cns.step_5ms(pulse if t == 50 else None, optic_tonic4=tonic)
            if t >= 450:
                post_hold += int(out["dn_hold_5x4"][:, k].sum())
        d, u = cns.body.finalize_events()
        cnt = b.sp_cnt.cpu().numpy()[:, 0]
        # Exact zero post-spike masking: emitted spikes == true FlyWire neuron spike counts
        assert int(cns._native_hold_total[k]) == int(cnt[b._native_posture_idxs[k]])
        assert int(cns._native_ext_total[k]) == int(cnt[b._native_posture_idxs[4 + k]])
        assert post_hold == 0
        assert sum(len(v) for i, v in enumerate(d) if i != k) == 0
        assert len(d[k]) == 1 and d[k][0] < 100
        rel = int(u[k][0]) - 450
        assert 30 <= rel <= 40, f"Key {k} release latency {rel} ms outside [30, 40]"

    # Sustained 500 ms continuous hold and continuous OFF must stay strictly < 45 Hz
    cns.reset(rng_seed=8100)
    pulse = np.zeros((5, b.n_vis), dtype=np.float32)
    for k in range(4):
        pulse[0, b.vis_idx_to_pos[int(an["cmap"]["dn_idxs"][k])]] = 40.0
    cns.step_5ms(pulse, optic_tonic4=np.zeros(4, dtype=np.float32))
    h_500 = np.zeros(4, dtype=np.int64)
    for _ in range(100):
        out = cns.step_5ms(None, optic_tonic4=np.full(4, 0.46, dtype=np.float32))
        h_500 += out["dn_hold_5x4"].sum(axis=0)
    assert np.all(h_500 / 0.5 < 45.0) and np.all(h_500 / 0.5 >= 20.0)

    cns.reset(rng_seed=8100)
    e_500 = np.zeros(4, dtype=np.int64)
    for _ in range(100):
        b.posture_rel_arm.fill_(1.0)
        out = cns.step_5ms(None, optic_tonic4=np.full(4, -0.45, dtype=np.float32))
        e_500 += out["dn_ext_5x4"].sum(axis=0)
    assert np.all(e_500 / 0.5 < 45.0) and np.all(e_500 / 0.5 >= 20.0)
