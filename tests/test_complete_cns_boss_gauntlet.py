"""Unit, smoke, and archived-result tests for `complete-cns-boss-gauntlet-001`."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import synapses.complete_cns_boss_gauntlet as bg
from synapses.complete_cns_pinnacle import (
    PINNACLE_139K_PARAMS,
    PINNACLE_BG_HZ,
    PinnacleCompleteFlyCNS,
    clip_chart_to_ms,
)
from synapses.complete_cns_shaping_training import load_shaping_assets
from synapses.manc_v12_vnc import CONNECTOME_NPZ as MANC_CONNECTOME_NPZ, load_manc_v12_connectome
from synapses.osu_mania_fly_arena import parse_osu_4k


def test_cli_help_exits_cleanly() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "synapses.complete_cns_boss_gauntlet", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--max-frames" in proc.stdout
    assert "--allow-partial-save" in proc.stdout


def test_clip_chart_to_ms_and_empty_frame_guard() -> None:
    slug = bg.EXECUTION_ORDER[0]
    chart = parse_osu_4k(bg.CHARTS_DIR / f"{slug}.osu")
    assert len(chart.notes) > 10

    clipped_0 = clip_chart_to_ms(chart, 0.0, lead_in_ms=0)
    assert len(clipped_0.notes) == 0

    cutoff_ms = 5000.0
    clipped_5s = clip_chart_to_ms(chart, cutoff_ms, lead_in_ms=0)
    assert len(clipped_5s.notes) < len(chart.notes)
    for n in clipped_5s.notes:
        assert float(n.start_ms) <= cutoff_ms
        if n.is_ln:
            assert float(n.end_ms) <= cutoff_ms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 140k boss gauntlet smoke")
def test_boss_gauntlet_max_frames_clips_chart_and_protects_production_summary() -> None:
    summary_path = bg.SUMMARY_JSON
    had_prod = summary_path.exists()
    prod_before = summary_path.read_bytes() if had_prod else None
    prod_mtime_before = summary_path.stat().st_mtime_ns if had_prod else None

    slug = bg.EXECUTION_ORDER[0]
    an, w_sh_norm, ppl1_gk_ton = load_shaping_assets()
    manc_conn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    win_state = bg.load_winner_plastic_state(bg.WINNER_NPZ)
    dev = torch.device("cuda")

    cns = PinnacleCompleteFlyCNS(
        brain_anatomy=an,
        manc_conn=manc_conn,
        ppl1_gk_ton=ppl1_gk_ton,
        mujoco_mode="tethered",
        bg_hz=PINNACLE_BG_HZ,
        rng_seed=9101,
        params=PINNACLE_139K_PARAMS,
        use_cuda_graph=True,
        device=dev,
    )
    cns.set_plastic_state(win_state)

    # Empty-frame guard (P1-19)
    _, inp0 = bg.prepare_boss_pinnacle_inputs(
        an, w_sh_norm, cns.brain, slug, audio_seed=9101, include_audio=True, max_frames=0
    )
    assert inp0["n_frames"] == 0
    assert inp0["vis_gpu"].shape == (0, cns.brain.n_vis)
    assert inp0["tonic4_signed"].shape == (0, 4)

    # Truncated max_frames evaluation clips chart notes strictly to max_frames * 5 ms
    refs = bg.load_boss_references()
    max_f = 300
    full_chart = parse_osu_4k(bg.CHARTS_DIR / f"{slug}.osu")
    rec = bg.evaluate_boss_map_140k(cns, w_sh_norm, slug, refs, include_audio=True, max_frames=max_f)
    assert rec["max_frames"] == max_f
    assert rec["frames"] == max_f
    expected_clipped = clip_chart_to_ms(full_chart, max_f * 5.0, lead_in_ms=rec["lead_in_ms"])
    assert rec["notes"] == len(expected_clipped.notes)
    assert rec["notes"] < len(full_chart.notes)

    del cns
    torch.cuda.empty_cache()

    # Non-overwrite protection: run_boss_gauntlet with max_frames must NOT modify production summary.json
    smoke_path = Path("runs/complete-cns-boss-gauntlet-001") / "smoke_max_frames_50_summary.json"
    try:
        out = bg.run_boss_gauntlet(selected_maps=[slug], resume=True, blank_only=False, max_frames=50)
        assert out["max_frames"] == 50
        assert out["maps"][slug]["max_frames"] == 50
        assert smoke_path.exists()
        if had_prod:
            assert summary_path.read_bytes() == prod_before
            assert summary_path.stat().st_mtime_ns == prod_mtime_before
    finally:
        if smoke_path.exists():
            smoke_path.unlink()


def test_archived_boss_gauntlet_summary_integrity() -> None:
    assert bg.SUMMARY_JSON.exists(), f"Missing {bg.SUMMARY_JSON}"
    assert bg.README_MD.exists(), f"Missing {bg.README_MD}"
    s = json.loads(bg.SUMMARY_JSON.read_text(encoding="utf-8"))

    assert s["study"] == "complete-cns-boss-gauntlet-001"
    assert s["n_total_neurons"] == 140642
    assert s["n_brain_neurons"] == 139248
    assert s["n_vnc_neurons"] == 1394
    assert s["blank_screen_5s"]["passed"] is True
    assert s["blank_screen_5s"]["total_downs"] == 0
    assert s["blank_screen_5s"]["n_dns_gt_50hz"] == 0

    maps = s["maps"]
    assert len(maps) == 7
    for slug in bg.DISPLAY_ORDER:
        assert slug in maps, f"Missing boss map {slug}"
        r = maps[slug]
        assert r.get("max_frames") is None
        assert r["n_dns_gt_50hz"] == 0, f"Runaway DN in {slug}"
        assert -85.0 <= r["v_min_mv"] <= r["v_max_mv"] <= 5.0
        assert r["acc_pct"] > r["rotated_acc_pct"] + 25.0
        assert sum(r["judgment_counts"]) == r["n_targets"]

    agg = s["aggregate"]
    assert agg["n_completed_maps"] == 7
    assert agg["all_1303_dns_runaway_free"] is True
    assert agg["max_n_dns_gt_50hz"] == 0
