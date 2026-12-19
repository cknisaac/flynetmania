"""Verification tests for Wave 2 Track 2 (`whole-brain-139k-v2-001`): Native Online Level 5 v2 Plasticity in 139,248 Neurons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.whole_brain_139k_v2_plastic import (
    OUT,
    V2_PLASTIC_139K_PARAMS,
    WholeBrain139kV2Plastic,
    _align_vis_mat,
    build_v2_plastic_anatomy,
    verify_open_loop_gates,
)
import synapses.whole_brain_139k as wb


@pytest.fixture(scope="module")
def anatomy():
    return build_v2_plastic_anatomy()


def test_anatomy_counts_and_disjoint_receptors(anatomy):
    au = anatomy["audit"]
    assert au["n_neurons"] == 139248
    assert au["n_kc_total"] == 423
    assert au["n_kcgd"] == 295
    assert au["n_kcabp"] == 128
    assert au["n_mbon_groups"] == 17
    assert au["n_mbon_roots"] == 23
    assert au["n_kc_mbon_edges"] == 1399
    assert au["n_kcgd_m11_edges"] == 1016
    assert au["n_kcabp_m17_edges"] == 383
    assert au["n_aud_mbon_edges"] == 11
    assert au["n_aud_mbon_exc"] == 3
    assert au["n_aud_mbon_inh"] == 8
    assert au["n_aud_pre_neurons"] == 10
    assert au["n_gap_kcgd_directed"] == 1474
    assert au["n_gap_kcabp_directed"] == 3304
    assert au["n_gap_apl_dpm_directed"] == 4
    assert au["n_ppl1"] == 16
    assert au["n_pam"] == 307
    assert au["ppl1_pool_sizes"] == [5, 5, 2, 4]
    assert au["pam_pool_sizes"] == [130, 62, 59, 56]
    assert au["n_jo_ab"] == 359
    assert au["n_world_senses"] == 4056
    assert au["n_an"] == 131
    assert au["apl_scaling"]["kc_to_apl_scale"] == pytest.approx(0.10)

    # Disjoint peripheral receptors + DAN pools cover all 323 DANs
    p = anatomy["periph"]
    total_periph = len(p["jo_ab_idxs"]) + len(p["world_idxs"]) + len(p["an_idxs"])
    assert len(p["all_idxs"]) == total_periph
    assert len(np.unique(p["all_idxs"])) == total_periph
    assert len(np.unique(anatomy["dan"]["all_idxs"])) == 323


def test_step_5ms_reusable_interface_dales_law_and_determinism(anatomy):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = WholeBrain139kV2Plastic(anatomy, rng_seed=555, device=dev)

    vis = wb.prepare_causal_visual_inputs(7201, "song", anatomy["cmap"])
    v_al = _align_vis_mat(vis["vis_mat"][:10], vis["vis_idx"], br)

    rng = np.random.default_rng(42)
    aud = rng.random((5, br.n_jo)) < 0.03
    world = rng.random((5, br.n_world)) < 0.01
    an_sp = rng.random((5, br.n_an)) < 0.02

    # Supports None, 1D, 2D visual, peripheral spikes, and scalar / ndarray / tensor US
    dn0 = br.step_5ms(None, learn=False)
    assert dn0.shape == (5, 4) and dn0.dtype == np.float32
    assert set(np.unique(dn0).tolist()).issubset({0.0, 1.0})

    dn1 = br.step_5ms(
        v_al[0],
        audio_5ms=aud,
        world_senses_5ms=world,
        an_spikes_5ms=an_sp,
        reward_us_5ms=np.array([0.8, 0.0, -0.5, 0.0], dtype=np.float32),
        learn=True,
    )
    assert dn1.shape == (5, 4)
    dn2 = br.step_5ms(
        np.broadcast_to(v_al[1], (5, br.n_vis)).copy(),
        reward_us_5ms=torch.tensor([0.2, 0.0, 0.0, -0.2], device=dev),
        learn=True,
    )
    assert dn2.shape == (5, 4)

    # Dale's law (>=0) & per-MBON native KC synapse-count conservation
    vals = br.w_both_gpu.values()
    kc_pos = br.kc_meta["csr_pos"]
    kc_w = vals[kc_pos]
    assert torch.all(kc_w >= 0.0)
    mbon_sums = torch.zeros(17, dtype=torch.float32, device=dev)
    mbon_sums.index_add_(0, br.kc_meta["mbon_grp"], kc_w)
    assert torch.allclose(mbon_sums, br.kc_mbon_orig_sum, rtol=1e-3, atol=1e-2)

    # Determinism after reset
    br.reset(rng_seed=999, reset_weights=True, reset_membrane=True)
    seq_a = np.concatenate([br.step_5ms(v_al[i % 10], reward_us_5ms=0.5, learn=True) for i in range(10)], axis=0)
    st_a = br.get_plastic_state()
    br.reset(rng_seed=999, reset_weights=True, reset_membrane=True)
    seq_b = np.concatenate([br.step_5ms(v_al[i % 10], reward_us_5ms=0.5, learn=True) for i in range(10)], axis=0)
    st_b = br.get_plastic_state()
    assert np.array_equal(seq_a, seq_b)
    for k in st_a:
        assert np.allclose(st_a[k], st_b[k], atol=1e-7)


def test_open_loop_and_molecular_gates(anatomy):
    g = verify_open_loop_gates(anatomy)
    assert g["all_gates_passed"] is True
    assert g["gates"]["whole_brain_stability"] is True
    assert g["gates"]["step_5ms_equivalence"] is True
    assert g["gates"]["native_139k_molecular"] is True
    assert g["stability"]["blank_0hz_5s_downs"] == 0
    assert g["stability"]["n_dns_gt_50hz"] == 0
    assert g["equivalence"]["dn_bit_exact"] is True
    assert g["equivalence"]["max_w_diff"] < 1e-6


def test_archived_results_and_manifest_consistency():
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["name"] == "whole-brain-139k-v2-001"
    assert summary["open_loop_gates"]["all_gates_passed"] is True
    assert study["all_gates_passed"] is True
    assert study["seed_completed"] == 7201
    assert summary["diagnostics"]["dn_offtarget_census_l3_online_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert summary["diagnostics"]["dn_offtarget_census_l1_online_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert summary["diagnostics"]["dn_offtarget_census_l1_online_song"]["n_descending_total"] == 1303
    assert summary["params"]["transplant_beta"] == V2_PLASTIC_139K_PARAMS["transplant_beta"]
