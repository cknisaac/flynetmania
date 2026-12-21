"""Unit, live smoke, and archived result tests for Frontier 2 (`complete-cns-pinnacle-001`)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from synapses.complete_cns_pinnacle import (
    BENCHMARK_SLUGS,
    OUT,
    PINNACLE_BG_HZ,
    PINNACLE_MANC_LC10_HOLD_COMP_NS,
    PINNACLE_MANC_LC10_HOLD_TETH_NS,
    TRAIN_SLUGS,
    Pinnacle139kBrain,
    PinnacleCompleteFlyCNS,
    _causal_onset_filter,
    build_pinnacle_shaping_schedule,
    clip_chart_to_ms,
    prepare_pinnacle_cns_inputs,
    run_pinnacle_139k_shaping_episode,
    run_pinnacle_complete_cns_episode,
    verify_pinnacle_cns_gates,
)
from synapses.complete_cns_osu_benchmark import load_osu_chart_and_cached_s28
from synapses.complete_cns_shaping_training import load_shaping_assets
from synapses.manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, load_manc_v12_connectome


@pytest.fixture(scope="module")
def pinnacle_cns_assets():
    an, w_sh, gk = load_shaping_assets()
    mc = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    return an, w_sh, gk, mc


def test_shaping_schedule_and_unseen_isolation(pinnacle_cns_assets):
    an, w_sh, gk, _ = pinnacle_cns_assets
    sched = build_pinnacle_shaping_schedule()
    assert len(sched) == 3
    assert [s.stage_id for s in sched] == ["stage1_hit_first", "stage2_tighten", "stage3_od9_polish"]
    for st in sched:
        for sp in st.steps:
            assert sp.slug in TRAIN_SLUGS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = Pinnacle139kBrain(an, ppl1_gk_ton=gk, bg_hz=PINNACLE_BG_HZ, rng_seed=9401, device=dev)
    for forbidden in ("unseen_human_pick", "02_fd_normal", "07_planet_shaper"):
        with pytest.raises(ValueError, match="Zero-leakage violation"):
            run_pinnacle_139k_shaping_episode(an, w_sh, br, forbidden, 9401, learn=True, max_frames=20)
    del br
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def test_blank_screen_zero_press_and_gates(pinnacle_cns_assets):
    an, _, gk, mc = pinnacle_cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = verify_pinnacle_cns_gates(an, mc, gk, device=dev)
    assert g["passed"] is True
    for k in ("blank_0hz_5s", "blank_05hz_5s"):
        assert g[k]["n_total_neurons"] == 140642
        assert g[k]["n_brain_neurons"] == 139248
        assert g[k]["n_vnc_neurons"] == 1394
        assert g[k]["total_downs"] == 0
        assert g[k]["n_dns_gt_50hz"] == 0
    assert g["tonic_unpressed_downs"] == 0
    assert g["cuda_graph_bit_exact"] is True


def test_140k_cns_smoke_tethered_and_compliant(pinnacle_cns_assets):
    an, w_sh, gk, mc = pinnacle_cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mode, expected_hold in (
        ("tethered", PINNACLE_MANC_LC10_HOLD_TETH_NS),
        ("compliant", PINNACLE_MANC_LC10_HOLD_COMP_NS),
    ):
        cns = PinnacleCompleteFlyCNS(
            brain_anatomy=an,
            manc_conn=mc,
            ppl1_gk_ton=gk,
            mujoco_mode=mode,
            bg_hz=PINNACLE_BG_HZ,
            rng_seed=9402,
            device=dev,
        )
        assert cns.n_brain_neurons == 139248
        assert cns.n_vnc_neurons == 1394
        assert cns.n_total_neurons == 140642
        assert cns.g_manc_lc10_hold_ns == pytest.approx(expected_hold)

        cns.reset(rng_seed=9402, reset_weights=True, reset_membrane=True)
        rec = run_pinnacle_complete_cns_episode(cns, w_sh, "04_cc_omega", 9402, max_frames=400)
        assert rec["n_dns_gt_50hz"] == 0
        assert -85.0 <= rec["v_bounds_mv"][0] <= rec["v_bounds_mv"][1] <= 5.0
        assert 0.0 <= rec["kcgd_hz"] <= 15.0
        assert 0.0 <= rec["kcabp_hz"] <= 15.0
        assert rec["manc_an_spikes"] >= 0
        assert len(rec["judgment_counts"]) == 6
        assert sum(rec["judgment_counts"]) == rec["total_judged"]
        if mode == "tethered":
            assert rec["max_abs_pitch_deg"] == 0.0
        del cns
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def test_archived_complete_cns_pinnacle_results():
    summary_p = OUT / "summary.json"
    study_p = OUT / "study.json"
    readme_p = OUT / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    study = json.loads(study_p.read_text(encoding="utf-8"))
    assert summary["study"] == "complete-cns-pinnacle-001"
    assert summary["n_total_neurons"] == 140642
    assert summary["n_brain_neurons"] == 139248
    assert summary["n_vnc_neurons"] == 1394
    assert study["unseen_isolated"] is True

    g = summary["gates"]
    assert g["passed"] is True
    assert g["blank_0hz_5s"]["total_downs"] == 0
    assert g["blank_05hz_5s"]["total_downs"] == 0
    assert g["blank_0hz_5s"]["n_dns_gt_50hz"] == 0
    assert g["blank_05hz_5s"]["n_dns_gt_50hz"] == 0
    assert g["cuda_graph_bit_exact"] is True

    bm = summary["benchmarks_140k"]
    for slug in BENCHMARK_SLUGS:
        assert slug in bm
        row = bm[slug]
        nv = row["naive_tethered"]
        tr = row["trained_tethered"]
        voff = row["visual_off_tethered"]
        for rec in (nv, tr, voff):
            assert rec["n_dns_gt_50hz"] == 0
            assert len(rec["judgment_counts"]) == 6
            assert sum(rec["judgment_counts"]) == rec["total_judged"]
        # Strict MB learning necessity, pattern specificity, and <1.5% visual_off
        assert tr["lazer_acc"] - nv["lazer_acc"] >= 0.20
        assert tr["lazer_acc"] - tr["rotated_acc"] >= 0.30
        assert voff["lazer_acc"] < 0.015
        assert tr["max_combo"] > nv["max_combo"]

    for slug in ("05_fd_another", "04_cc_omega"):
        comp = bm[slug]["trained_compliant"]
        assert comp["n_dns_gt_50hz"] == 0
        assert comp["lazer_acc"] - bm[slug]["naive_tethered"]["lazer_acc"] >= 0.20
        assert comp["lazer_acc"] - comp["rotated_acc"] >= 0.30
        assert comp["peak_contact_n"] > 5.0
        assert comp["max_abs_pitch_deg"] > 0.0


def test_pinnacle139k_reset_membrane_false_an_aliasing_and_empty_inputs(pinnacle_cns_assets):
    """Regression tests for P1-12, P1-10, and P1-19."""
    an, w_sh, gk, mc = pinnacle_cns_assets
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cns = PinnacleCompleteFlyCNS(
        brain_anatomy=an,
        manc_conn=mc,
        ppl1_gk_ton=gk,
        mujoco_mode="tethered",
        bg_hz=PINNACLE_BG_HZ,
        rng_seed=9405,
        device=dev,
    )
    # 1. reset(reset_membrane=False) must NOT wipe s_mbon_slow (P1-12)
    cns.brain.s_mbon_slow.fill_(0.42)
    cns.brain.reset(rng_seed=9405, reset_weights=False, reset_membrane=False)
    assert float(cns.brain.s_mbon_slow.mean().item()) == pytest.approx(0.42, rel=1e-5)
    cns.brain.reset(rng_seed=9405, reset_weights=False, reset_membrane=True)
    assert float(cns.brain.s_mbon_slow.abs().max().item()) == 0.0

    # 2. step_5ms returned next_an_5x131 must not alias _prev_an_5x131 across reset() (P1-12)
    out_step = cns.step_5ms(None, learn=False)
    returned_an = out_step["next_an_5x131"]
    returned_an[:] = True
    cns.reset(rng_seed=9405, reset_weights=False, reset_membrane=True)
    assert bool(returned_an.all()) is True
    assert bool(cns._prev_an_5x131.any()) is False

    # 3. Empty-stream guards (P1-19) & chart clipping (P1-10)
    empty_out = _causal_onset_filter(np.zeros((0, 4), dtype=np.float32), 0.028, 0.90)
    assert empty_out.shape == (0, 4)
    _, chart, enc = load_osu_chart_and_cached_s28("04_cc_omega", verify_sha=False)
    inp0 = prepare_pinnacle_cns_inputs(an, w_sh, cns.brain, "04_cc_omega", chart, enc, audio_seed=9405, max_frames=0)
    assert inp0["n_frames"] == 0
    assert inp0["vis_gpu"].shape == (0, cns.brain.n_vis)
    clipped = clip_chart_to_ms(chart, 2000.0, lead_in_ms=int(enc.get("lead_in_ms", 0)))
    assert len(clipped.notes) < len(chart.notes)

    del cns
    if dev.type == "cuda":
        torch.cuda.empty_cache()
