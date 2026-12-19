"""Fast verification tests for Layer 1 139,248-neuron FlyWire v783 GPU brain (`whole-brain-139k-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.whole_brain_139k import (
    CIRCUIT_LANDMARKS,
    CSR_CACHE_NPZ,
    OUT,
    TARGET_DNS,
    WHOLE_BRAIN_PARAMS,
    _to_gpu_csr,
    build_circuit_index_map,
    load_flywire_v783_csr,
    load_or_train_coba_states,
    run_whole_brain_batched,
    split_exc_inh_csr,
    transplant_kc_mbon_weights,
)


@pytest.fixture(scope="module")
def csr_and_map():
    csr = load_flywire_v783_csr(CSR_CACHE_NPZ)
    cmap = build_circuit_index_map(csr)
    w_exc, w_inh = split_exc_inh_csr(csr)
    return csr, cmap, w_exc, w_inh


def test_flywire_v783_csr_schema_and_nt_signs(csr_and_map):
    csr, cmap, w_exc, w_inh = csr_and_map
    assert len(csr["root_ids"]) == 139248
    assert int(csr["raw_csv_rows"]) == 5342446
    assert int(w_exc.nnz + w_inh.nnz) == len(csr["data"]) == 3673673
    assert set(np.unique(csr["nt_sign"]).tolist()) == {-1.0, 0.0, 1.0}

    # Verify CSR orientation (row = post, col = pre): every edge sign matches presynaptic nt_sign
    indptr, indices, data, nt = csr["indptr"], csr["indices"], csr["data"], csr["nt_sign"]
    for row in range(0, 1000, 17):
        s, e = int(indptr[row]), int(indptr[row + 1])
        if e > s:
            assert np.all(np.sign(data[s:e]) == nt[indices[s:e]])

    # Verify Shiu et al. (2024) GluCl-alpha sign: MBON05_R (glutamate) -> MBON20_L is -178
    r2i = cmap["rid_to_idx"]
    m05_idx = r2i[720575940630496374]
    m20_idx = r2i[CIRCUIT_LANDMARKS["MBON20_L"]]
    assert float(nt[m05_idx]) == -1.0
    assert float(w_inh[m20_idx, m05_idx]) == 178.0

    # Verify native DNa03_R -> DNa02_R steering coupling (+301 ACh synapses)
    dna03_idx = r2i[720575940630085583]
    dna02_idx = r2i[720575940604737708]
    assert float(w_exc[dna02_idx, dna03_idx]) == 301.0


def test_circuit_root_id_maps_and_landmarks(csr_and_map):
    _, cmap, _, _ = csr_and_map
    assert cmap["n_vpn_active_total"] == 306
    assert cmap["n_vpn_matched_v783"] == 289
    assert cmap["n_kcgd_total_v783"] == 295
    assert cmap["n_kcgd_matched_stream"] == 292
    assert cmap["n_descending_total"] == 1303
    assert len(cmap["dn_idxs"]) == 4
    assert len(cmap["left_mbon_idxs"]) == 7
    assert len(cmap["right_mbon_idxs"]) == 4
    for key in ("MBON20_L", "LAL018_R", "APL_L", "APL_R", "DPM_L", "DPM_R"):
        assert key in cmap["landmarks"]
    landmark_labels = {row["label"] for row in cmap["classic_dns"]}
    assert any("GF_L" in lbl for lbl in landmark_labels)
    assert any("MDN_L1" in lbl for lbl in landmark_labels)
    assert any("aDN_L1" in lbl for lbl in landmark_labels)
    assert "DNa01_L" in landmark_labels
    assert "DNb01_L" in landmark_labels


def test_weight_transplant_preserves_dales_law_and_native_edges(csr_and_map):
    _, cmap, w_exc, w_inh = csr_and_map
    states = load_or_train_coba_states((7201,))
    w_tr, stats = transplant_kc_mbon_weights(w_exc, cmap, states[7201]["pr"])

    assert stats["n_edges_transplanted"] == 1000
    assert np.all(w_tr.data >= 0.0), "Cholinergic KCg-d synapses must remain non-negative (Dale's law)"

    # Confirm ONLY the 1,000 KCg-d -> 11 MBON edges changed across all 2.22M excitatory edges
    diff_mask = w_tr.data != w_exc.data
    assert int(diff_mask.sum()) <= 1000
    assert int(diff_mask.sum()) >= 950  # Learned weights differ on >95% of transplanted edges
    assert np.isclose(float(w_tr.data.sum()), float(w_exc.data.sum()), rtol=1e-2)
    assert float(w_tr.nnz) == float(w_exc.nnz)
    assert float(w_inh.nnz) == 1449897


def test_fast_gpu_139k_smoke_stability_and_determinism(csr_and_map):
    _, cmap, w_exc, w_inh = csr_and_map
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_exc_g = _to_gpu_csr(w_exc, device)
    w_inh_g = _to_gpu_csr(w_inh, device)

    # 500 ms (100 frames) smoke across 0 Hz and 2 Hz dark rest
    res1 = run_whole_brain_batched(
        w_exc_g,
        w_inh_g,
        cmap,
        n_frames=100,
        bg_hz_list=[0.0, 2.0],
        vis_inputs_per_arm=[None, None],
        rng_seed=999,
        device=device,
    )
    res2 = run_whole_brain_batched(
        w_exc_g,
        w_inh_g,
        cmap,
        n_frames=100,
        bg_hz_list=[0.0, 2.0],
        vis_inputs_per_arm=[None, None],
        rng_seed=999,
        device=device,
    )

    # Strict voltage bounds [E_K, E_exc] = [-80, 0] mV
    assert WHOLE_BRAIN_PARAMS["e_k_mv"] <= res1["v_min_mv"] <= res1["v_max_mv"] <= WHOLE_BRAIN_PARAMS["e_exc_mv"]
    # At 0 Hz dark rest, all 4 target DNs and all 139,247 non-pacemaker neurons fire strictly 0 spikes;
    # only the tonic MBON20_L inhibitory pacemaker fires (~6 Hz).
    assert int(res1["dn_spikes"][:, :, 0].sum()) == 0
    m20_idx = cmap["landmarks"]["MBON20_L"]
    sp_0hz = res1["spike_counts"][:, 0].copy()
    assert int(sp_0hz[m20_idx]) >= 1
    sp_0hz[m20_idx] = 0
    assert int(sp_0hz.sum()) == 0
    # Realistic 2 Hz whole-brain mean firing rate (zero epileptic runaway)
    rates_2hz = res1["spike_counts"][:, 1].astype(np.float64) / 0.5
    assert 1.5 <= float(rates_2hz.mean()) <= 5.0
    assert float(np.mean(rates_2hz > 100.0)) < 0.005
    # Exact GPU determinism for identical seed
    assert np.array_equal(res1["spike_counts"], res2["spike_counts"])
    assert np.array_equal(res1["dn_spikes"], res2["dn_spikes"])


def test_archived_results_manifest_and_metrics():
    summary_path = OUT / "summary.json"
    study_path = OUT / "study.json"
    readme_path = OUT / "README.md"
    assert summary_path.exists()
    assert study_path.exists()
    assert readme_path.exists()

    # Ensure no large binary files were accidentally placed inside results/whole-brain-139k-001/
    for fp in OUT.iterdir():
        assert fp.stat().st_size < 1_000_000, f"Unexpected large file in results/: {fp.name} ({fp.stat().st_size} bytes)"

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads(study_path.read_text(encoding="utf8"))

    # Exact published Shiu et al. (2024) parameters
    bp = summary["biophysics_params"]
    assert bp["v_rest_mv"] == -52.0
    assert bp["v_th_mv"] == -45.0
    assert bp["v_reset_mv"] == -52.0
    assert bp["tau_m_ms"] == 20.0
    assert bp["t_ref_ms"] == 2.2
    assert bp["tau_syn_ms"] == 5.0
    assert bp["w_syn_mv"] == 0.275

    # Connectome & stability checks
    assert summary["connectome_audit"]["n_neurons"] == 139248
    assert summary["connectome_audit"]["transplanted_kc_mbon_edges"] == 1000
    assert len(summary["stability_census"]["2"]["rates"]["by_super_class"]) == 10
    assert summary["stability_census"]["2"]["rates"]["all"]["frac_gt_100hz"] < 0.005

    # 3-seed unseen song confirmation at nominal 2 Hz noise: trained beats rotated & visual_off
    l1 = summary["dev_3seed_song_2hz"]
    assert l1["trained"]["lazer_acc"] > l1["rotated"]["lazer_acc"]
    assert l1["trained"]["exact_keys"] > l1["rotated"]["exact_keys"]
    assert l1["trained"]["lazer_acc"] > l1["visual_off"]["lazer_acc"] + 0.15

    # Noise curve completeness
    for bg_key in ("0", "2", "5", "10"):
        assert bg_key in summary["noise_curve_7201_song"]

    # Full 1,303-DN off-target census completeness
    cen = summary["dn_offtarget_census_7201_song_2hz"]
    assert cen["n_descending_total"] == 1303
    assert len(cen["target_4_dns"]) == 4
    assert len(cen["top15_active_off_target_dns"]) == 15
    assert len(cen["classic_landmark_dns"]) >= 10
    assert study["name"] == "whole-brain-139k-001"
