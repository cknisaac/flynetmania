"""Verification tests for Phase 1 calibrated 139k/140k CNS online plasticity (`complete-cns-trained-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from synapses.complete_cns_online_training import (
    CALIBRATED_139K_PARAMS,
    OUT,
    WEIGHTS_OUT,
    Calibrated139kBrain,
    CalibratedCompleteFlyCNS,
    build_shared_kcabp_projection,
    calibrate_ppl1_dark_rest,
    get_extended_vis_idx,
    map_level5_v2_spaced_to_139k,
    verify_calibrated_open_loop_gates,
)
from synapses.manc_v12_vnc import CONNECTOME_NPZ, load_manc_v12_connectome
from synapses.whole_brain_139k_v2_plastic import build_v2_plastic_anatomy


@pytest.fixture(scope="module")
def assets():
    an = build_v2_plastic_anatomy()
    w_sh = build_shared_kcabp_projection()
    gk = calibrate_ppl1_dark_rest(an)
    manc = load_manc_v12_connectome(CONNECTOME_NPZ)
    return an, w_sh, gk, manc


def test_calibrated_projection_and_ppl1_dark_rest_shape(assets):
    an, w_sh, gk, _ = assets
    assert w_sh.shape == (295, 128)
    assert np.all(w_sh >= 0.0)
    assert float(w_sh.sum()) > 0.0
    assert gk.shape == (16,)
    assert np.all(gk >= 0.0)
    vis_ext = get_extended_vis_idx(an)
    kcabp_set = set(int(x) for x in an["kc_423_idxs"][295:])
    assert kcabp_set.issubset(set(int(x) for x in vis_ext))


def test_calibrated_139k_brain_mechanics_and_determinism(assets):
    an, _, gk, _ = assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = Calibrated139kBrain(an, ppl1_gk_ton=gk, rng_seed=8101, device=dev)
    assert br.n_neurons == 139248
    assert br.da_base.shape == (8,)
    assert br.nos_base.shape == (8,)
    assert float(br.dg_ahp_vec[br.dan_i[0], 0]) == pytest.approx(CALIBRATED_139K_PARAMS["dg_ahp_dan"])

    ppl1_idxs = an["dan"]["all_idxs"][an["audit"]["n_pam"] :]
    for gi, expected_gk in zip(ppl1_idxs, gk):
        assert float(br.gk_ton[int(gi), 0]) == pytest.approx(float(expected_gk), abs=1e-6)

    rng = np.random.default_rng(77)
    vis_pulse = rng.uniform(0.0, 1.5, size=br.n_vis).astype(np.float32)

    br.reset(rng_seed=8102, reset_weights=True, reset_membrane=True)
    dn_a = np.concatenate([br.step_5ms(vis_pulse if i % 4 == 0 else None, reward_us_5ms=0.5, learn=True) for i in range(12)], axis=0)
    st_a = br.get_plastic_state()

    br.reset(rng_seed=8102, reset_weights=True, reset_membrane=True)
    dn_b = np.concatenate([br.step_5ms(vis_pulse if i % 4 == 0 else None, reward_us_5ms=0.5, learn=True) for i in range(12)], axis=0)
    st_b = br.get_plastic_state()

    assert np.array_equal(dn_a, dn_b)
    for k in st_a:
        assert np.allclose(st_a[k], st_b[k], atol=1e-7)

    # Dale's law & per-MBON native conservation
    kc_w = br.w_both_gpu.values()[br.kc_meta["csr_pos"]]
    assert torch.all(kc_w >= 0.0)
    mbon_sums = torch.zeros(17, dtype=torch.float32, device=dev)
    mbon_sums.index_add_(0, br.kc_meta["mbon_grp"], kc_w)
    assert torch.allclose(mbon_sums, br.kc_mbon_orig_sum, rtol=1e-3, atol=1e-2)
    del br


def test_calibrated_complete_cns_140k_causality(assets):
    an, _, gk, manc = assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cns = CalibratedCompleteFlyCNS(
        brain_anatomy=an, manc_conn=manc, ppl1_gk_ton=gk,
        mujoco_mode="tethered", bg_hz=0.0, rng_seed=8201, device=dev,
    )
    assert cns.n_brain_neurons == 139248
    assert cns.n_vnc_neurons == 1394
    assert cns.n_total_neurons == 140642

    out0 = cns.step_5ms(None, learn=False)
    assert out0["dn_spikes_5x4"].shape == (5, 4)
    assert out0["an_spikes_5x121"].shape == (5, 121)
    assert int(out0["next_an_5x131"].sum()) == 0
    assert cns.an_brain_injected_total == 0
    del cns


def test_calibrated_open_loop_and_molecular_gates(assets):
    an, w_sh, gk, _ = assets
    g = verify_calibrated_open_loop_gates(an, w_sh, gk)
    assert g["all_gates_passed"] is True
    assert g["gates"]["whole_brain_stability"] is True
    assert g["gates"]["step_5ms_equivalence"] is True
    assert g["gates"]["native_139k_molecular"] is True
    assert g["stability"]["blank_0hz_5s_downs"] == 0
    assert g["stability"]["n_dns_gt_50hz"] == 0
    assert max(g["stability"]["dan_pools_2hz_hz"][4:]) < 3.5
    assert g["equivalence"]["dn_bit_exact"] is True
    assert g["molecular"]["no_cac"]["w_acq"] < 0.25 * g["molecular"]["wt"]["w_acq"]
    assert g["molecular"]["no_rut"]["w_acq"] < 0.25 * g["molecular"]["wt"]["w_acq"]
    assert g["molecular"]["fumin"]["da_ret"] > 2.0 * g["molecular"]["wt"]["da_ret"]


def test_spaced_v2_weight_mapping_and_archived_results(assets):
    an, _, _, _ = assets
    sp_map = map_level5_v2_spaced_to_139k(an, 7201)
    assert sp_map["kc_wpf"].shape == (1399,)
    assert np.all((sp_map["kc_wpf"] >= 0.0) & (sp_map["kc_wpf"] <= 1.0))

    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and WEIGHTS_OUT.exists()
    assert WEIGHTS_OUT.stat().st_size < 10 * 1024 * 1024

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["name"] == "complete-cns-trained-001"
    assert summary["open_loop_gates"]["all_gates_passed"] is True
    assert study["all_gates_passed"] is True
    assert summary["weight_audit_7201"]["overall_pearson_r"] > 0.30
    assert summary["dn_census_l3_online_7201_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert summary["dn_census_cns_compliant_online_7201_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert summary["dn_census_cns_compliant_online_7201_song"]["n_descending_total"] == 1303
