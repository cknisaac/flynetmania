"""Unit and integration tests for 3-Stage Behavioral Shaping (`complete-cns-shaping-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from behavior.core import UTILITY, judge
from synapses.complete_cns_online_training import Calibrated139kBrain
from synapses.complete_cns_shaping_training import (
    OUT,
    WEIGHTS_OUT,
    build_shaping_configs,
    compute_shaping_note_outcome,
    load_shaping_assets,
    run_shaping_stream_episode,
)


@pytest.fixture(scope="module")
def assets():
    return load_shaping_assets()


def test_shaping_configs_monotonic_and_ironclad_splits():
    cfgs = build_shaping_configs()
    assert len(cfgs) >= 2
    for name, stages in cfgs.items():
        assert len(stages) == 3, f"{name} must have 3 stages"
        s1, s2, s3 = stages
        assert s1.steps[0].binary_reward is True
        assert s1.steps[0].hit_window_ms >= 165.0
        assert s2.steps[0].hit_window_ms <= 105.0
        assert s3.steps[-1].hit_window_ms == pytest.approx(124.5)
        assert s3.steps[-1].binary_reward is False
        assert s1.steps[0].omission_drive < s2.steps[0].omission_drive < s3.steps[0].omission_drive
        assert s1.steps[0].miss_drive <= s2.steps[0].miss_drive <= s3.steps[0].miss_drive
        for st in stages:
            for sp in st.steps:
                assert sp.phase in ("singles_train", "practice")


def test_compute_shaping_note_outcome_stages():
    # Stage 1: ±170ms binary +1.0 PAM
    outc, em = compute_shaping_note_outcome(165, hit_window_ms=170.0, miss_window_ms=170.0, binary_reward=True)
    assert outc >= 0 and em == pytest.approx(1.0)
    outc, em = compute_shaping_note_outcome(-170, hit_window_ms=170.0, miss_window_ms=170.0, binary_reward=True)
    assert outc >= 0 and em == pytest.approx(1.0)
    outc, em = compute_shaping_note_outcome(-175, hit_window_ms=170.0, miss_window_ms=170.0, binary_reward=True)
    assert outc == -1 and em == pytest.approx(0.0)

    # Stage 2: ±100.5ms tightened window
    outc, em = compute_shaping_note_outcome(95, hit_window_ms=100.5, miss_window_ms=124.5, binary_reward=False)
    assert outc == 3 and em == pytest.approx(float(UTILITY[3]))
    outc, em = compute_shaping_note_outcome(115, hit_window_ms=100.5, miss_window_ms=124.5, binary_reward=False)
    assert outc == -1 and em == pytest.approx(0.0)

    # Stage 3: exact OD9 judge equivalence
    for delta in (-200, -150, -120, -80, -40, -10, 0, 15, 50, 90, 124, 140, 180):
        expected_outc = int(judge(delta))
        expected_em = float(UTILITY[expected_outc]) if expected_outc >= 0 else 0.0
        outc, em = compute_shaping_note_outcome(delta, hit_window_ms=124.5, miss_window_ms=124.5, binary_reward=False)
        assert outc == expected_outc
        assert em == pytest.approx(expected_em)


def test_ironclad_train_split_enforcement(assets):
    an, w_sh, gk = assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = Calibrated139kBrain(an, ppl1_gk_ton=gk, bg_hz=2.0, rng_seed=9101, device=dev)
    for bad_phase in ("singles", "chords", "song"):
        with pytest.raises(ValueError, match="Ironclad split violation"):
            run_shaping_stream_episode(an, w_sh, br, 7201, bad_phase, 9101, learn=True, max_frames=20)
    del br


def test_shaping_episode_determinism_and_dales_law(assets):
    an, w_sh, gk = assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = Calibrated139kBrain(an, ppl1_gk_ton=gk, bg_hz=2.0, rng_seed=9102, device=dev)
    r1 = run_shaping_stream_episode(
        an, w_sh, br, 7201, "singles_train", 9102,
        learn=True, reset_weights=True, max_frames=1000,
        hit_window_ms=170.0, miss_window_ms=170.0, binary_reward=True,
        omission_drive=0.06, miss_drive=0.12,
    )
    st1 = br.get_plastic_state()
    r2 = run_shaping_stream_episode(
        an, w_sh, br, 7201, "singles_train", 9102,
        learn=True, reset_weights=True, max_frames=1000,
        hit_window_ms=170.0, miss_window_ms=170.0, binary_reward=True,
        omission_drive=0.06, miss_drive=0.12,
    )
    st2 = br.get_plastic_state()
    assert r1["score"]["total_downs"] == r2["score"]["total_downs"]
    assert r1["pos_us"] == r2["pos_us"] and r1["neg_us"] == r2["neg_us"]
    for k in st1:
        assert np.allclose(st1[k], st2[k], atol=1e-7)
    kc_w = br.w_both_gpu.values()[br.kc_meta["csr_pos"]]
    assert torch.all(kc_w >= 0.0)
    del br


def test_archived_shaping_results_and_weights():
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and WEIGHTS_OUT.exists()
    assert WEIGHTS_OUT.stat().st_size < 10 * 1024 * 1024

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["name"] == "complete-cns-shaping-001"
    assert summary["open_loop_gates"]["all_gates_passed"] is True
    assert study["all_gates_passed"] is True
    assert len(summary["phase1_configs"]) >= 2
    for cname, cres in summary["phase1_configs"].items():
        assert len(cres["stages"]) == 3, f"{cname} missing stages"
        assert cres["stages"][0]["stage_neg_pos_drive_ratio"] < 0.5
        assert cres["stages"][-1]["song_3draw"]["n_dns_gt_50hz"] == 0
    d7 = summary["diagnostics_7201"]
    assert d7["dn_census_l3_7201_song"]["n_descending_total"] == 1303
    assert d7["dn_census_l3_7201_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0
    assert d7["dn_census_cns_compliant_7201_song"]["n_descending_total"] == 1303
    assert d7["dn_census_cns_compliant_7201_song"]["all_dn_song_summary"]["n_gt_50hz"] == 0

    wz = np.load(WEIGHTS_OUT)
    assert "kc_wpf" in wz.files and wz["kc_wpf"].shape == (1399,)
    assert np.all((wz["kc_wpf"] >= 0.0) & (wz["kc_wpf"] <= 1.0))
