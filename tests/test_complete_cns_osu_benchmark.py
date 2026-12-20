"""Unit and integration tests for Track #3 (`complete-cns-osu-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from synapses.complete_cns_online_training import Calibrated139kBrain, CalibratedCompleteFlyCNS
from synapses.complete_cns_osu_benchmark import (
    OUT,
    TRAIN_SLUGS,
    apply_tonic4_hold_conductance,
    build_osu_shaping_schedule,
    run_osu_139k_shaping_episode,
    run_osu_complete_cns_episode,
    verify_osu_cns_gates,
)
from synapses.complete_cns_shaping_training import load_shaping_assets
from synapses.manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, load_manc_v12_connectome
from synapses.osu_user_pool_champion import TONIC_REF


@pytest.fixture(scope="module")
def cns_assets():
    an, w_sh, gk = load_shaping_assets()
    mc = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    return an, w_sh, gk, mc


def test_shaping_schedule_and_unseen_isolation(cns_assets):
    an, w_sh, gk, _ = cns_assets
    sched = build_osu_shaping_schedule()
    assert len(sched) == 3
    assert [s.stage_id for s in sched] == ["stage1_hit_first", "stage2_tighten", "stage3_od9_polish"]
    for st in sched:
        for sp in st.steps:
            assert sp.slug in TRAIN_SLUGS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = Calibrated139kBrain(an, ppl1_gk_ton=gk, bg_hz=2.0, rng_seed=9401, device=dev)
    for forbidden in ("unseen_human_pick", "02_fd_normal", "07_planet_shaper"):
        with pytest.raises(ValueError, match="Zero-leakage violation"):
            run_osu_139k_shaping_episode(an, w_sh, br, forbidden, 9401, learn=True, max_frames=20)
    del br
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def test_blank_screen_zero_press_and_tonic4_gate(cns_assets):
    an, _, gk, mc = cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = verify_osu_cns_gates(an, mc, gk, device=dev)
    assert g["passed"] is True
    assert g["blank_0hz_5s"]["n_total_neurons"] == 140642
    assert g["blank_0hz_5s"]["n_brain_neurons"] == 139248
    assert g["blank_0hz_5s"]["n_vnc_neurons"] == 1394
    assert g["blank_0hz_5s"]["total_downs"] == 0
    assert g["blank_0hz_5s"]["n_dns_gt_50hz"] == 0
    assert g["blank_2hz_5s"]["n_dns_gt_50hz"] == 0
    assert g["tonic4_gate_verified"] is True

    # Extra direct check: zero added conductance when unpressed or tonic4 == 0
    v0 = torch.zeros(8, dtype=torch.float32, device=dev)
    pos_dn = np.array([0, 1, 2, 3], dtype=np.int64)
    v_a = apply_tonic4_hold_conductance(v0, pos_dn, np.array([TONIC_REF] * 4), [False] * 4)
    v_b = apply_tonic4_hold_conductance(v0, pos_dn, np.zeros(4, dtype=np.float32), [True] * 4)
    assert float(v_a.abs().max().item()) == 0.0
    assert float(v_b.abs().max().item()) == 0.0


def test_140k_cns_2s_slice_bounded_rates(cns_assets):
    an, w_sh, gk, mc = cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cns = CalibratedCompleteFlyCNS(
        brain_anatomy=an,
        manc_conn=mc,
        ppl1_gk_ton=gk,
        mujoco_mode="tethered",
        bg_hz=2.0,
        rng_seed=9402,
        enable_gap_junctions=True,
        an_closed_loop=True,
        device=dev,
    )
    assert cns.n_brain_neurons == 139248
    assert cns.n_vnc_neurons == 1394
    assert cns.n_total_neurons == 140642

    cns.reset(rng_seed=9402, reset_weights=True, reset_membrane=True)
    rec = run_osu_complete_cns_episode(cns, w_sh, "04_cc_omega", 9402, max_frames=400)
    assert rec["n_dns_gt_50hz"] == 0
    assert -85.0 <= rec["v_bounds_mv"][0] <= rec["v_bounds_mv"][1] <= 5.0
    assert 0.0 <= rec["kcgd_hz"] <= 15.0
    assert 0.0 <= rec["kcabp_hz"] <= 15.0
    assert rec["manc_an_spikes"] >= 0
    assert len(rec["judgment_counts"]) == 6
    assert sum(rec["judgment_counts"]) == rec["total_judged"]
    del cns
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def test_archived_complete_cns_osu_results():
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["study"] == "complete-cns-osu-001"
    assert summary["n_total_neurons"] == 140642
    assert summary["gates"]["passed"] is True
    assert summary["gates"]["blank_0hz_5s"]["total_downs"] == 0
    assert study["unseen_isolated"] is True
    assert len(summary["shaping_stages"]) == 3

    for slug in ("01_aiae_nm", "04_cc_omega"):
        assert slug in summary["pre_training_140k"]
        assert "visual_off" in summary["pre_training_140k"][slug]
    assert "unseen_human_pick" in summary["pre_training_140k"]

    for slug in ("01_aiae_nm", "04_cc_omega", "02_fd_normal", "unseen_human_pick"):
        row = summary["post_training_140k"][slug]
        assert "trained" in row and "visual_off" in row
        tr = row["trained"]
        assert len(tr["judgment_counts"]) == 6
        assert sum(tr["judgment_counts"]) == tr["total_judged"]
        assert tr["n_dns_gt_50hz"] == 0
