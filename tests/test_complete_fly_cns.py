"""Verification tests for the Complete End-to-End 140,642-Neuron Drosophila CNS (`complete-fly-cns-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from synapses.complete_fly_cns import (
    OUT,
    SPARSE_KC_G_VIS,
    CompleteFlyCNS,
    build_neck_tract_an_map,
    verify_open_loop_gates,
)
from synapses.manc_v12_vnc import CONNECTOME_NPZ, load_manc_v12_connectome
from synapses.whole_brain_139k_v2_plastic import build_v2_plastic_anatomy


@pytest.fixture(scope="module")
def cns_assets():
    return build_v2_plastic_anatomy(), load_manc_v12_connectome(CONNECTOME_NPZ)


def test_neck_tract_mapping_bijective_and_side_neuromere_exact(cns_assets):
    """Verify deterministic 121 MANC AN -> 131 FAFB AN mapping preserves side, leg neuromere, and 100% coverage."""
    brain_an, manc_conn = cns_assets
    neck = build_neck_tract_an_map(manc_conn, brain_an)
    idx_map = neck["fafb_to_manc"]
    audit = neck["audit"]

    assert idx_map.shape == (131,)
    assert idx_map.dtype == np.int64
    assert int(idx_map.min()) == 0 and int(idx_map.max()) == 120
    assert audit["n_manc_ans"] == 121
    assert audit["n_fafb_ans"] == 131
    assert audit["unique_manc_ans_mapped"] == 121
    assert audit["side_match_fraction"] == 1.0
    assert audit["leg_neuromere_match_fraction"] == 1.0
    assert set(audit["per_leg"].keys()) == {"L1", "L2", "R1", "R2"}

    # Determinism check
    neck2 = build_neck_tract_an_map(manc_conn, brain_an)
    assert np.array_equal(idx_map, neck2["fafb_to_manc"])


def test_complete_cns_5ms_closed_loop_causality_and_determinism(cns_assets):
    """Verify CompleteFlyCNS 140,642-neuron step_5ms causality, reset determinism, and compliant/tethered modes."""
    brain_an, manc_conn = cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mode in ("tethered", "compliant"):
        cns = CompleteFlyCNS(
            brain_anatomy=brain_an,
            manc_conn=manc_conn,
            mujoco_mode=mode,
            bg_hz=0.0,
            rng_seed=9101,
            enable_gap_junctions=False,
            an_closed_loop=True,
            device=dev,
        )
        assert cns.n_brain_neurons == 139248
        assert cns.n_vnc_neurons == 1394
        assert cns.n_total_neurons == 140642

        # At t=0..10 ms with silent input, zero AN spikes can be injected
        out0 = cns.step_5ms(None, learn=False)
        assert out0["dn_spikes_5x4"].shape == (5, 4)
        assert out0["next_an_5x131"].shape == (5, 131)
        assert out0["an_spikes_5x121"].shape == (5, 121)
        assert int(out0["next_an_5x131"].sum()) == 0
        assert cns.an_brain_injected_total == 0

        # Determinism after reset with visual/DN drive + online learning
        vis_pulse = np.zeros(cns.brain.n_vis, dtype=np.float32)
        for i in brain_an["cmap"]["dn_idxs"]:
            vis_pulse[cns.brain.vis_idx_to_pos[int(i)]] = 2.2

        cns.reset(rng_seed=9102, reset_weights=True, reset_membrane=True)
        outs_a = [cns.step_5ms(vis_pulse if f % 10 == 0 else None, reward_us_5ms=0.3 if f % 10 == 1 else None, learn=True) for f in range(30)]
        st_a = cns.get_plastic_state()

        cns.reset(rng_seed=9102, reset_weights=True, reset_membrane=True)
        outs_b = [cns.step_5ms(vis_pulse if f % 10 == 0 else None, reward_us_5ms=0.3 if f % 10 == 1 else None, learn=True) for f in range(30)]
        st_b = cns.get_plastic_state()

        for a, b in zip(outs_a, outs_b):
            assert np.array_equal(a["dn_spikes_5x4"], b["dn_spikes_5x4"])
            assert np.array_equal(a["an_spikes_5x121"], b["an_spikes_5x121"])
            assert np.array_equal(a["next_an_5x131"], b["next_an_5x131"])
            assert np.array_equal(a["key_down_5x4"], b["key_down_5x4"])
        for k in st_a:
            assert np.allclose(st_a[k], st_b[k], atol=1e-7)

        del cns


def test_open_loop_end_to_end_gates(cns_assets):
    """Verify all 3 open-loop 140,642-neuron CNS + 3D MuJoCo gates pass."""
    brain_an, manc_conn = cns_assets
    res = verify_open_loop_gates(brain_an, manc_conn)
    assert res["all_gates_passed"] is True
    assert res["gates"]["gate1_complete_cns_stability"] is True
    assert res["gates"]["gate2_brain_manc_3d_roundtrip"] is True
    assert res["gates"]["gate3_realtime_throughput"] is True
    assert res["gate1_stability"]["n_total_neurons"] == 140642
    assert res["gate1_stability"]["rest_0hz_n_dns_gt_50hz"] == 0
    assert res["gate1_stability"]["rest_2hz_n_dns_gt_50hz"] == 0
    assert res["gate2_roundtrip"]["an_on"]["brain_an_targets_spikes"] > res["gate2_roundtrip"]["an_off"]["brain_an_targets_spikes"]
    assert res["gate3_throughput"]["tethered_eval"]["realtime_speedup_x"] > 1.0
    assert res["gate3_throughput"]["tethered_learn"]["realtime_speedup_x"] > 1.0


def test_archived_complete_cns_results():
    """Verify results/complete-fly-cns-001/ artifacts exist and are internally consistent."""
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["study"] == "complete-fly-cns-001"
    assert summary["architecture"]["n_total_neurons"] == 140642
    assert summary["architecture"]["n_brain_neurons"] == 139248
    assert summary["architecture"]["n_vnc_neurons"] == 1394
    assert summary["all_gates_passed"] is True
    assert study["all_gates_passed"] is True
    assert study["sparse_kc_g_vis"] == pytest.approx(SPARSE_KC_G_VIS)
    assert summary["mode_a_dn_census_7201_compliant"]["n_descending_total"] == 1303
    assert summary["mode_a_dn_census_7201_compliant"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert set(summary["mode_a_per_seed"].keys()) == {"7201", "7202", "7203"}
    assert "shiu_g300" in summary["mode_b_sparse_kc_7201"]
    assert "sparse_kc_g15" in summary["mode_b_sparse_kc_7201"]
