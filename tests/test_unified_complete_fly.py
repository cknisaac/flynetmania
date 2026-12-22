"""Tests for Step 3 (`unified-complete-fly-001`): Unified 5-Level `140,827`-Neuron Digital Fly."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import synapses.unified_complete_fly as ucf
from synapses.complete_cns_pinnacle import (
    BENCHMARK_SLUGS,
    PINNACLE_BG_HZ,
    PINNACLE_MANC_LC10_HOLD_COMP_NS,
    PinnacleCompleteFlyCNS,
)
from synapses.complete_cns_shaping_training import load_shaping_assets
from synapses.manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, load_manc_v12_connectome


@pytest.fixture(scope="module")
def unified_fly_assets():
    an, w_sh, gk = load_shaping_assets()
    mc = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ws = ucf.load_frozen_winner_weights(ucf.WINNER_WEIGHTS_NPZ)
    return an, w_sh, gk, mc, ws


def test_architecture_counts_and_zero_v7_filter():
    assert ucf.N_OPTIC_NEURONS == 201
    assert ucf.N_BRAIN_NEURONS == 139248
    assert ucf.N_VNC_NEURONS == 1394
    assert ucf.N_UNIFIED_TOTAL_NEURONS == 140843

    src = inspect.getsource(ucf)
    assert "compute_optic_v7_streams" not in src, "Abstract v7 filter must NOT be used in unified_complete_fly.py"
    assert "compute_coba_optic_streams" in src


def test_level1_world_spike_generator_shape_and_causality(unified_fly_assets):
    an, _, _, _, _ = unified_fly_assets
    w_short = ucf.generate_level1_world_spikes(an["csr_data"], an["pops"], 1000, stim_seed=7701)
    w_long = ucf.generate_level1_world_spikes(an["csr_data"], an["pops"], 2000, stim_seed=7701)

    sp_s = w_short["world_spikes"]
    sp_l = w_long["world_spikes"]
    assert sp_s.shape == (1000, 4056)
    assert sp_s.dtype == np.bool_
    assert sp_l.shape == (2000, 4056)

    # All 5 Level 1 sub-modalities must be active over 2 s
    for mod in ("orn", "sweet", "bitter", "wind", "bristle"):
        assert w_long["input_spike_counts"][mod] > 0, f"Inactive Level 1 modality: {mod}"

    # Verify strict causality of plume envelopes & full Level 1 spikes: extending duration cannot alter prefix
    env_s = ucf._causal_plume_envelope(np.random.default_rng(1234), 1000, 1200.0, 40.0, 500.0)
    env_l = ucf._causal_plume_envelope(np.random.default_rng(1234), 2000, 1200.0, 40.0, 500.0)
    assert np.array_equal(env_s, env_l[:1000])
    assert np.array_equal(sp_s, sp_l[:1000])


def test_unified_140827_biophysical_gates(unified_fly_assets):
    an, w_sh, gk, mc, ws = unified_fly_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = ucf.verify_unified_complete_fly_gates(an, w_sh, mc, gk, ws, device=dev, dur_s=5.0)
    assert g["passed"] is True
    assert g["n_total_neurons"] == 140843

    # Gate 1: COBA optic dark zero-press (tethered & compliant)
    g1 = g["coba_optic_dark_zero_press"]
    assert g1["passed"] is True
    for mode in ("tethered", "compliant"):
        assert g1[mode]["coba_blank_exact_zero"] is True
        assert g1[mode]["total_downs"] == 0
        assert g1[mode]["n_dns_gt_50hz"] == 0
        assert -85.0 <= g1[mode]["v_bounds_mv"][0] <= g1[mode]["v_bounds_mv"][1] <= 10.0

    # Gate 2: Full 5-level multisensory rest gate
    g2 = g["full_5level_multisensory_rest_gate"]
    assert g2["passed"] is True
    assert g2["downs"] == [0, 0, 0, 0]
    assert g2["total_downs"] == 0
    assert g2["n_dns_gt_50hz"] == 0
    assert 10.0 <= g2["apl_hz"] <= 50.0
    assert g2["all_modalities_active"] is True
    per = g2["sensory_telemetry"]["peripherals"]
    assert per["ORN"]["n_neurons"] == 2271 and per["ORN"]["total_spikes"] > 10000
    assert per["GRN_total"]["n_neurons"] == 66 and per["GRN_total"]["total_spikes"] > 100
    assert per["wind_JO_CE"]["n_neurons"] == 424 and per["wind_JO_CE"]["total_spikes"] > 1000
    assert per["bristle_BM"]["n_neurons"] == 1295 and per["bristle_BM"]["total_spikes"] > 1000
    assert per["JO_AB"]["n_neurons"] == 359 and per["JO_AB"]["total_spikes"] > 1000

    # Gate 3: Bit-exact CUDA Graph vs eager parity with ALL peripheral streams active (never vacuous on CPU)
    g3 = g["cuda_graph_parity"]
    if dev.type == "cuda":
        assert g3["passed"] is True
        assert g3["skipped_no_cuda"] is False
        assert g3["cuda_graph_active"] is True
        assert g3["dn_bit_exact"] is True
        assert g3["all_139k_neurons_bit_exact"] is True
        assert g3["max_spike_count_diff"] == 0
        assert g3["active_periph_spikes"]["audio"] > 0
        assert g3["active_periph_spikes"]["world"] > 0
        assert g3["active_periph_spikes"]["an"] > 0
    else:
        assert g3["skipped_no_cuda"] is True
        assert g3["passed"] is None


def test_empty_coba_inputs_and_non_vacuous_cpu_cuda_graph_gate(unified_fly_assets):
    """Regression test for P0-11 (no vacuous CUDA Graph pass on CPU) and P1-19 (max_frames=0)."""
    from synapses.complete_cns_osu_benchmark import load_osu_chart_and_cached_s28
    from synapses.complete_cns_pinnacle import Pinnacle139kBrain

    an, w_sh, gk, mc, ws = unified_fly_assets
    br_cpu = Pinnacle139kBrain(an, ppl1_gk_ton=gk, bg_hz=PINNACLE_BG_HZ, rng_seed=9702, use_cuda_graph=False, device=torch.device("cpu"))
    _, ch, enc = load_osu_chart_and_cached_s28("04_cc_omega", verify_sha=False)
    inp0 = ucf.prepare_unified_coba_inputs(an, w_sh, br_cpu, "04_cc_omega", ch, enc, max_frames=0)
    assert inp0["n_frames"] == 0
    assert inp0["vis_gpu"].shape == (0, br_cpu.n_vis)
    assert np.isfinite(inp0["coba_optic_summary"]["v_vs_median_px_ms"])
    del br_cpu

    # On explicit CPU device, Gate 3 MUST report skipped_no_cuda=True and passed=None (never True!)
    g_cpu = ucf.verify_unified_complete_fly_gates(an, w_sh, mc, gk, ws, device=torch.device("cpu"), dur_s=0.1)
    assert g_cpu["cuda_graph_parity"]["skipped_no_cuda"] is True
    assert g_cpu["cuda_graph_parity"]["passed"] is None
    assert g_cpu["cuda_graph_parity"]["cuda_graph_active"] is False


def test_coba_optic_to_139k_5level_smoke(unified_fly_assets):
    an, w_sh, gk, mc, ws = unified_fly_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cns = PinnacleCompleteFlyCNS(
        brain_anatomy=an,
        manc_conn=mc,
        ppl1_gk_ton=gk,
        mujoco_mode="compliant",
        bg_hz=PINNACLE_BG_HZ,
        rng_seed=9701,
        use_cuda_graph=True,
        device=dev,
    )
    assert cns.g_manc_lc10_hold_ns == pytest.approx(PINNACLE_MANC_LC10_HOLD_COMP_NS)
    rec = ucf.run_unified_fly_episode(
        cns,
        w_sh,
        "04_cc_omega",
        9701,
        audio_mode="sync",
        world_senses=True,
        visual_off=False,
        weights_state=ws,
        max_frames=400,
    )
    del cns
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    assert rec["n_total_neurons"] == 140843
    assert rec["n_optic_neurons"] == 201
    assert rec["n_brain_neurons"] == 139248
    assert rec["n_vnc_neurons"] == 1394
    assert rec["n_dns_gt_50hz"] == 0
    assert -85.0 <= rec["v_bounds_mv"][0] <= rec["v_bounds_mv"][1] <= 10.0
    assert rec["coba_optic"]["n_coba_cells"] == 201
    per = rec["sensory_telemetry"]["peripherals"]
    for k in ("ORN", "GRN_total", "wind_JO_CE", "bristle_BM", "JO_AB"):
        assert per[k]["total_spikes"] > 0, f"Expected live spikes on {k}"


def test_archived_summary_and_readme_integrity():
    summary_path = ucf.OUT / "summary.json"
    readme_path = ucf.OUT / "README.md"
    assert summary_path.exists(), f"Missing {summary_path}; run --run-study first"
    assert readme_path.exists(), f"Missing {readme_path}; run --run-study first"

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["study"] == "unified-complete-fly-001"
    assert s["architecture"]["n_total_neurons"] == 140827
    assert s["architecture"]["n_optic_coba_neurons"] == 185
    assert s["architecture"]["n_brain_flywire_neurons"] == 139248
    assert s["architecture"]["n_vnc_manc_neurons"] == 1394
    assert s["architecture"]["n_jo_ab_auditory"] == 359
    assert s["architecture"]["n_world_senses"] == 4056
    assert s["gates"]["passed"] is True

    required_arms = (
        "L3_coba_tethered",
        "L3_coba_compliant",
        "L2_coba_audiovisual_sync",
        "L2_coba_audiovisual_shifted187ms",
        "L1_coba_full_world_compliant",
        "L1_coba_full_world_naive",
        "L1_coba_full_world_visual_off",
    )
    for arm_id in required_arms:
        assert arm_id in s["arms"], f"Missing arm {arm_id}"
        expected_slugs = ("05_fd_another", "04_cc_omega") if arm_id == "L2_coba_audiovisual_shifted187ms" else BENCHMARK_SLUGS
        for slug in expected_slugs:
            assert slug in s["arms"][arm_id], f"Missing {slug} in {arm_id}"
            r = s["arms"][arm_id][slug]
            assert r["n_total_neurons"] == 140827
            assert r["n_dns_gt_50hz"] == 0, f"Runaway DN in {arm_id}/{slug}"
            assert -85.0 <= r["v_bounds_mv"][0] <= r["v_bounds_mv"][1] <= 10.0

    # Full 5-level unified fly (Arm 4) must achieve high accuracy, strong MB necessity, spatial specificity, and ~0% visual_off
    agg = s["aggregates"]
    assert agg["L1_coba_full_world_compliant"]["mean_acc"] >= 0.90
    assert agg["mb_necessity_L1_mean_pp"] >= 15.0
    assert agg["delta_vs_rotated_L1_mean_pp"] >= 50.0
    assert agg["visual_off_L1_mean_acc"] <= 0.02

    # Unseen blind map must be strong on Arm 4 with strong MB necessity & ~0% visual_off
    u_tr = s["arms"]["L1_coba_full_world_compliant"]["unseen_human_pick"]
    u_nv = s["arms"]["L1_coba_full_world_naive"]["unseen_human_pick"]
    u_vo = s["arms"]["L1_coba_full_world_visual_off"]["unseen_human_pick"]
    assert u_tr["lazer_acc"] >= 0.90
    assert (u_tr["lazer_acc"] - u_nv["lazer_acc"]) >= 0.20
    assert u_vo["lazer_acc"] <= 0.02

    # README must be proper plain Markdown (not JSON-quoted!)
    md = readme_path.read_text(encoding="utf-8")
    assert md.startswith("# Unified Complete Digital Fly")
    assert "140,827" in md
    assert "L1_coba_full_world_compliant" in md
