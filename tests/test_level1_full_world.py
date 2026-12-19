"""Unit, causality, APL-gate, closed-loop, and artifact tests for `level1-world-001`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses import embodied_fly_leg as leg
from synapses import whole_brain_139k as brain
from synapses.level1_full_world import (
    ARMS,
    DOOR_ODOR_METADATA,
    LEVEL1_PARAMS,
    OUT,
    _causal_plume_envelope,
    build_door_odor_profiles,
    build_level1_sensory_inputs,
    run_apl_calibration_gate,
    run_closed_loop_an_brain,
    run_level1_gpu_brain,
    scale_kc_to_apl_csr,
    select_level1_populations,
)


@pytest.fixture(scope="module")
def l1_ctx():
    csr = brain.load_flywire_v783_csr()
    cmap = brain.build_circuit_index_map(csr)
    w_exc, w_inh = brain.split_exc_inh_csr(csr)
    pops = select_level1_populations(csr, cmap)
    states = brain.load_or_train_coba_states((7201,))
    w_tr, _ = brain.transplant_kc_mbon_weights(w_exc, cmap, states[7201]["pr"])
    return csr, cmap, w_exc, w_inh, w_tr, pops


def test_full_connected_peripheral_and_an_selection(l1_ctx):
    csr, cmap, _, _, _, pops = l1_ctx
    cc = pops["audit"]["connected_counts"]
    # Full connected peripheral coverage (zero disconnected roots, zero JO-A/B, zero JO-FD1)
    assert cc["orn"] >= 2200
    assert cc["orn_glomeruli"] == 53
    assert cc["sweet_lb3c"] == 29
    assert cc["sweet_lb3b"] == 21
    assert cc["sweet_total"] == 50
    assert cc["bitter"] == 16
    assert cc["wind_jo_ce"] == 424
    assert cc["bristle_bm"] == 1295
    assert cc["an_total"] == 131
    assert pops["audit"]["connected_fraction"] == 1.0

    ct = csr["cell_type"].astype(str)
    for idx in pops["groups"]["bristle"]:
        assert str(ct[idx]).startswith("BM_")
        assert "JO-FD1" not in str(ct[idx])
    for idx in pops["groups"]["wind"]:
        assert str(ct[idx]).startswith(("JO-C", "JO-E"))
    for idx in pops["groups"]["an_all"]:
        sc = str(csr["super_class_names"][csr["super_class_id"][idx]])
        assert sc == "ascending"


def test_door_odor_profiles_and_causality(l1_ctx):
    csr, _, _, _, _, pops = l1_ctx
    door = build_door_odor_profiles(csr, pops["groups"]["orn"])
    assert door["n_glomeruli"] == 53
    assert door["n_connected_orns"] == pops["audit"]["connected_counts"]["orn"]
    assert set(door["odorants"].keys()) == set(DOOR_ODOR_METADATA.keys())
    for ok, info in door["odorants"].items():
        prof = info["full_53_glomerulus_profile"]
        assert len(prof) == 53
        vals = list(prof.values())
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert max(vals) >= 0.85

    # Strict prefix causality: changing future duration cannot alter past envelopes or spikes
    e_short = _causal_plume_envelope(np.random.default_rng(42), 500, 200.0, 20.0, 150.0)
    e_long = _causal_plume_envelope(np.random.default_rng(42), 1500, 200.0, 20.0, 150.0)
    assert np.array_equal(e_short, e_long[:500])

    s_short = build_level1_sensory_inputs(csr, pops, 400, stim_seed=111, audio_seed=222)
    s_long = build_level1_sensory_inputs(csr, pops, 1200, stim_seed=111, audio_seed=222)
    assert np.array_equal(s_short["odor_envs"], s_long["odor_envs"][:400])
    assert np.array_equal(s_short["audio_spikes"], s_long["audio_spikes"][:400])


def test_kc_to_apl_scaling_only_touches_kc_apl_edges(l1_ctx):
    _, cmap, _, _, w_tr, _ = l1_ctx
    w_scaled, stats = scale_kc_to_apl_csr(w_tr, cmap, LEVEL1_PARAMS["kc_to_apl_scale"])
    assert stats["n_kc_to_apl_edges"] > 4000
    assert np.isclose(stats["scaled_kc_to_apl_synapses"], stats["orig_kc_to_apl_synapses"] * LEVEL1_PARAMS["kc_to_apl_scale"], rtol=1e-4)

    # Confirm non-APL rows are bit-identical
    apl_set = {int(cmap["landmarks"]["APL_L"]), int(cmap["landmarks"]["APL_R"])}
    for row in range(0, w_tr.shape[0], 13):
        if row in apl_set:
            continue
        s, e = int(w_tr.indptr[row]), int(w_tr.indptr[row + 1])
        assert np.array_equal(w_scaled.data[s:e], w_tr.data[s:e])


def test_open_loop_apl_gate_and_closed_loop_causality_equivalence(l1_ctx):
    csr, cmap, _, w_inh, w_tr, pops = l1_ctx
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_inh_gpu = brain._to_gpu_csr(w_inh, device)

    # 1. Open-loop APL calibration gate (5s)
    gate = run_apl_calibration_gate(csr, cmap, pops, w_tr, w_inh_gpu, device, n_frames=1000, seed=7201)
    assert 15.0 <= gate["apl_hz"]["dark_rest"] <= 45.0
    assert 15.0 <= gate["apl_hz"]["vision_only"] <= 45.0
    assert gate["apl_hz"]["surge_over_vision_rel"] >= 0.15

    # 2. Equivalence: closed-loop with enable_an=False matches open-loop bit-identically (500 ms)
    w_apl_sp, _ = scale_kc_to_apl_csr(w_tr, cmap, LEVEL1_PARAMS["kc_to_apl_scale"])
    w_apl_gpu = brain._to_gpu_csr(w_apl_sp, device)
    vis = brain.prepare_causal_visual_inputs(7201, "song", cmap)
    n_frames = 100  # 500 ms
    stim = build_level1_sensory_inputs(csr, pops, n_frames * 5, stim_seed=17201, audio_seed=7201)

    res_open = run_level1_gpu_brain(
        w_apl_gpu,
        w_inh_gpu,
        cmap,
        n_frames=n_frames,
        bg_hz_list=[2.0],
        vis_inputs_per_arm=[(vis["vis_mat"][:n_frames], vis["vis_idx"])],
        rng_seed=720199,
        sensory_spikes=(stim["periph_indices"], stim["full_world_spikes"][:, :, None]),
        shared_noise=True,
        device=device,
    )
    res_no_an = run_closed_loop_an_brain(
        w_apl_gpu,
        w_inh_gpu,
        cmap,
        pops,
        n_frames=n_frames,
        bg_hz=2.0,
        vis_input=(vis["vis_mat"][:n_frames], vis["vis_idx"]),
        rng_seed=720199,
        an_seed=7201500,
        periph_indices=stim["periph_indices"],
        periph_spikes=stim["full_world_spikes"],
        enable_an=False,
        device=device,
    )
    assert np.array_equal(res_open["dn_spikes"][:, :, 0], res_no_an["dn_spikes"])
    assert np.array_equal(res_open["spike_counts"][:, 0], res_no_an["spike_counts"])
    leg_open = leg.simulate_embodied_legs(res_open["dn_spikes"][:, :, 0].astype(np.float64), mode="compliant")
    for k in range(4):
        assert np.array_equal(leg_open["downs"][k], res_no_an["downs"][k])
        assert np.array_equal(leg_open["ups"][k], res_no_an["ups"][k])

    # 3. Active closed-loop AN actually injects causal leg->brain spikes when legs move/contact
    res_with_an = run_closed_loop_an_brain(
        w_apl_gpu,
        w_inh_gpu,
        cmap,
        pops,
        n_frames=400,  # 2.0 s so legs press keys
        bg_hz=2.0,
        vis_input=(vis["vis_mat"][:400], vis["vis_idx"]),
        rng_seed=720199,
        an_seed=7201500,
        periph_indices=stim["periph_indices"],
        periph_spikes=build_level1_sensory_inputs(csr, pops, 2000, stim_seed=17201, audio_seed=7201)["full_world_spikes"],
        enable_an=True,
        device=device,
    )
    assert int(res_with_an["an_injected_counts"].sum()) > 0
    del w_apl_gpu, w_inh_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()


def test_archived_results_and_artifacts():
    for fname in ("README.md", "summary.json", "study.json", "door_odor_profiles.json"):
        fp = OUT / fname
        assert fp.exists(), f"Missing artifact {fp}"
        assert fp.stat().st_size < 1_000_000, f"Unexpectedly large file in results/: {fp}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    door = json.loads((OUT / "door_odor_profiles.json").read_text(encoding="utf8"))

    assert summary["name"] == "level1-world-001"
    assert study["name"] == "level1-world-001"
    assert summary["arms"] == list(ARMS)
    assert summary["n_replicates"] == 6
    assert len(summary["replicates"]) == 6
    assert door["n_glomeruli"] == 53

    gate = summary["apl_calibration_gate"]
    assert gate["passed"] is True
    assert 15.0 <= gate["apl_hz"]["vision_only"] <= 45.0
    assert gate["apl_hz"]["surge_over_vision_rel"] >= 0.15

    # Every arm has full downstream rates & scores
    for arm in ARMS:
        assert arm in summary["pooled_scores"]
        assert arm in summary["mean_rates_hz"]
        mr = summary["mean_rates_hz"][arm]
        for key in ("PN", "KC_olf", "APL", "MBON", "GF", "aDN", "MDN", "MN9_candidate", "DNa03_L", "AN_targets"):
            assert key in mr
        assert 15.0 <= mr["APL"] <= 60.0
