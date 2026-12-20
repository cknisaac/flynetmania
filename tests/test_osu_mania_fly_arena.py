"""Tests for the Production `.osu` 4K Multi-Scroll-Speed FlyVis Arena (`osu-arena-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from behavior.core import WINDOWS
from synapses.bio_lanes_streams import BiologicalLanesGPU
from synapses.osu_mania_fly_arena import (
    INTERP_SCROLL_SPEEDS,
    KEYS,
    LANE_NAMES,
    LAZER_WEIGHTS,
    LN_TAIL_WINDOWS,
    NPS_BENCH_LEVELS,
    OUT_DIR,
    OsuFlyVisEncoder,
    encode_chart_flyvis_gpu,
    main as arena_main,
    make_synthetic_4k_chart,
    osu_x_to_lane,
    parse_osu_4k,
    parse_osu_4k_text,
    render_osu_4k_movie,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
    write_osu_4k,
)
from vision.bilateral_connectome import BilateralOpticsGPU, load_weights


SAMPLE_OSU_V14 = """osu file format v14

[General]
AudioFilename: audio.mp3
AudioLeadIn: 0
Mode: 3

[Metadata]
Title:Test 4K Map
Artist:Antigravity
Creator:Tester
Version:4K OD9

[Difficulty]
HPDrainRate:8
CircleSize:4
OverallDifficulty:9
ApproachRate:9

[TimingPoints]
1000,400,4,2,1,70,1,0

[HitObjects]
64,192,1000,1,0,0:0:0:0:
192,192,1400,1,0,0:0:0:0:
320,192,1400,1,0,0:0:0:0:
64,192,1800,1,0,0:0:0:0:
192,192,1800,1,0,0:0:0:0:
320,192,1800,1,0,0:0:0:0:
448,192,1800,1,0,0:0:0:0:
448,192,2200,128,0,2650:0:0:0:0:
"""


def test_osu_4k_parser_writer_roundtrip_and_mapping(tmp_path: Path):
    """Verify v14 `.osu` parsing (taps, 2/4-chords, LNs), lane->key mapping, and CS==4 check."""
    chart = parse_osu_4k_text(SAMPLE_OSU_V14)
    assert chart.circle_size == 4.0
    assert chart.overall_difficulty == 9.0
    assert abs(chart.bpm - 150.0) < 1e-6
    assert len(chart.notes) == 8
    assert LANE_NAMES == ("J", "D", "K", "F")
    assert KEYS == (2, 0, 3, 1)

    # Exact osu_x -> lane -> KEYS[lane] mapping
    assert [osu_x_to_lane(x) for x in (64, 192, 320, 448)] == [0, 1, 2, 3]
    assert chart.notes[0].lane == 0 and chart.notes[0].key == 2
    assert chart.notes[-1].is_ln is True
    assert chart.notes[-1].start_ms == 2200.0
    assert chart.notes[-1].end_ms == 2650.0
    assert chart.notes[-1].lane == 3 and chart.notes[-1].key == 1

    # Round-trip file write -> parse
    osu_path = write_osu_4k(chart, tmp_path / "roundtrip.osu")
    reparsed = parse_osu_4k(osu_path)
    assert reparsed.digest() == chart.digest()
    assert len(reparsed.notes) == len(chart.notes)

    # Reject non-4K maps
    bad_7k = SAMPLE_OSU_V14.replace("CircleSize:4", "CircleSize:7")
    with pytest.raises(ValueError, match="CircleSize==4"):
        parse_osu_4k_text(bad_7k)


def test_scroll_speed_geometry_and_frame_rendering():
    """Verify `approach_ms = 13720 / S`, `416x416` geometry, tap bars, and LN bodies/caps."""
    for s in INTERP_SCROLL_SPEEDS:
        app_ms, v_px = scroll_speed_geometry(s)
        assert np.isclose(app_ms, 13720.0 / s, atol=1e-9)
        assert np.isclose(v_px, 272.0 / app_ms, atol=1e-9)
    assert np.isclose(scroll_speed_geometry(20.0)[0], 686.0, atol=1e-6)
    assert np.isclose(scroll_speed_geometry(25.0)[0], 548.8, atol=1e-6)
    assert np.isclose(scroll_speed_geometry(30.0)[0], 457.333333, atol=1e-4)

    chart = parse_osu_4k_text(SAMPLE_OSU_V14)
    bank, ids, targets, lns, lead = render_osu_4k_movie(chart, scroll_speed=25.0)
    assert lead == 0
    assert len(targets[2]) == 2 and len(lns[1]) == 1

    # Frame 0 (t=5ms) has no notes on screen yet: pure 0.5 grey + 0.15 judgment line
    f0 = bank[int(ids[0])]
    assert f0.shape == (416, 416) and f0.dtype == np.float32
    assert np.allclose(f0[0, :], 0.5)
    assert np.allclose(f0[271, :], 0.15)

    # At t = 1000ms (frame 199), tap note in lane 0 (x=0..104) is centered at y=272 with 1.0
    f_tap = bank[int(ids[199])]
    assert np.allclose(f_tap[272, 12:92], 1.0)
    assert np.allclose(f_tap[272, 104 + 12 : 104 + 92], 0.15)

    # At t = 2400ms (frame 479), LN [2200, 2650] in lane 3 (x=312..416) has 0.80 body at y=272
    f_ln = bank[int(ids[479])]
    assert np.isclose(float(f_ln[272, 3 * 104 + 52]), 0.80, atol=1e-5)


def test_od9_tap_and_ln_scorer_exactness_and_rotation():
    """Verify OD9 tap + 1.5x LN head/tail scoring, chord exactness, and rotated control."""
    chart = parse_osu_4k_text(SAMPLE_OSU_V14)
    # Perfect hits on all taps and LN head + tail
    downs = [np.empty(0, dtype=np.int64) for _ in range(4)]
    ups = [np.empty(0, dtype=np.int64) for _ in range(4)]
    for k in range(4):
        kn = [n for n in chart.notes if n.key == k]
        downs[k] = np.array([int(n.start_ms) for n in kn], dtype=np.int64)
        ups[k] = np.array([int(n.end_ms if n.is_ln else n.start_ms + 40) for n in kn], dtype=np.int64)

    sc_perf = score_osu_4k(chart, downs, ups)
    assert np.isclose(sc_perf["combined_lazer_acc"], 1.0)
    assert np.isclose(sc_perf["tap_lazer_acc"], 1.0)
    assert np.isclose(sc_perf["ln_head_acc"], 1.0)
    assert np.isclose(sc_perf["ln_tail_acc"], 1.0)
    assert np.isclose(sc_perf["ln_hold_coverage"], 1.0)
    assert np.isclose(sc_perf["exact_keys"], 1.0)
    assert np.isclose(sc_perf["chord_2_exact"], 1.0)
    assert np.isclose(sc_perf["chord_34_exact"], 1.0)
    assert sc_perf["misses"] == 0

    # Rotated control must break key-specific chord/note accuracy
    sc_rot = score_osu_4k(chart, downs, ups, rotate=True)
    assert sc_rot["exact_keys"] < 0.5
    assert sc_rot["combined_lazer_acc"] < sc_perf["combined_lazer_acc"]

    # Early release on LN drops LN tail judgment & coverage
    ups_early = [u.copy() for u in ups]
    ups_early[1][-1] = 2280  # 370 ms early release on [2200, 2650]
    sc_early = score_osu_4k(chart, downs, ups_early)
    assert sc_early["ln_head_acc"] == 1.0
    assert sc_early["ln_tail_acc"] == 0.0
    assert sc_early["ln_tail_misses"] == 1
    assert sc_early["ln_hold_coverage"] < 0.25

    # Verify LN tail leniency = 1.5x OD9 windows
    assert np.allclose(LN_TAIL_WINDOWS, [1.5 * w for w in WINDOWS])
    assert np.allclose(LAZER_WEIGHTS, [305, 300, 200, 100, 50, 0])


def test_causal_audio_uses_only_timing_points():
    """Verify causal JO-A/B audio depends strictly on [TimingPoints], never [HitObjects]."""
    ch_a = make_synthetic_4k_chart(seed=401, mode="singles", duration_s=10.0, bpm=140.0)
    ch_b = make_synthetic_4k_chart(seed=402, mode="chords_34", duration_s=10.0, bpm=140.0)
    aud_a = synthesize_chart_audio_1ms(ch_a, 10000, seed=7)
    aud_b = synthesize_chart_audio_1ms(ch_b, 10000, seed=7)
    assert aud_a.shape == (10000, 6)
    np.testing.assert_array_equal(aud_a, aud_b)


def test_flyvis_gpu_determinism_causality_and_equivalence(tmp_path: Path):
    """Verify RTX 3080 FlyVis encoding determinism, ref equivalence, and strict causality."""
    ch_a = make_synthetic_4k_chart(seed=501, mode="mixed", duration_s=6.0, bpm=140.0)
    notes_mod = list(ch_a.notes[:-1])
    last = ch_a.notes[-1]
    # Perturb only the very last note in the chart (> 4000 ms)
    from dataclasses import replace
    notes_mod.append(replace(last, lane=(last.lane + 1) % 4))
    ch_b = replace(ch_a, notes=tuple(notes_mod))

    enc = OsuFlyVisEncoder()
    res_a1 = encode_chart_flyvis_gpu(ch_a, scroll_speed=25.0, cache_dir=tmp_path / "c", tag="a", encoder=enc)
    res_a2 = encode_chart_flyvis_gpu(ch_a, scroll_speed=25.0, cache_dir=tmp_path / "c", tag="a", encoder=enc)
    assert res_a2["cached"] is True
    np.testing.assert_array_equal(res_a1["kc_l"], res_a2["kc_l"])
    np.testing.assert_array_equal(res_a1["kc_r"], res_a2["kc_r"])
    np.testing.assert_array_equal(res_a1["dn4"], res_a2["dn4"])

    # Reference equivalence with separate BiologicalLanesGPU + BilateralOpticsGPU
    bank, ids, _, _, _ = render_osu_4k_movie(ch_a, scroll_speed=25.0)
    kl_ref, _, _ = BiologicalLanesGPU().stream_raster(bank, ids)
    kr_ref, d4_ref = BilateralOpticsGPU(load_weights()).stream_bilateral(bank, ids)
    assert float(np.max(np.abs(res_a1["kc_l"] - kl_ref))) < 1e-5
    assert float(np.max(np.abs(res_a1["kc_r"] - kr_ref))) < 1e-5
    assert float(np.max(np.abs(res_a1["dn4"] - d4_ref))) < 1e-5

    # Strict temporal causality before the modified final note enters screen
    t_enter_ms = last.start_ms - scroll_speed_geometry(25.0)[0] - 40.0
    f_cut = max(1, int(t_enter_ms // 5))
    res_b = encode_chart_flyvis_gpu(ch_b, scroll_speed=25.0, cache_dir=None, encoder=enc)
    np.testing.assert_allclose(res_a1["kc_l"][:f_cut], res_b["kc_l"][:f_cut], atol=1e-6)
    np.testing.assert_allclose(res_a1["kc_r"][:f_cut], res_b["kc_r"][:f_cut], atol=1e-6)
    np.testing.assert_allclose(res_a1["dn4"][:f_cut], res_b["dn4"][:f_cut], atol=1e-6)


def test_cli_practice_and_play_and_archived_study_invariants(tmp_path: Path, capsys):
    """Verify CLI --practice/--play on `.osu` files and `results/osu-arena-001/` invariants."""
    osu_tr = write_osu_4k(make_synthetic_4k_chart(seed=601, mode="mixed", duration_s=8.0), tmp_path / "tr.osu")
    osu_te = write_osu_4k(make_synthetic_4k_chart(seed=602, mode="mixed", duration_s=8.0), tmp_path / "te.osu")
    w_out = tmp_path / "cli_weights.npz"

    weights_arg = str(OUT_DIR / "multiscale_fly_weights.npz")
    assert arena_main([
        "--practice", str(osu_tr),
        "--scroll-speed", "25",
        "--sessions", "1",
        "--weights", weights_arg,
        "--out", str(w_out),
        "--cache-dir", str(tmp_path / "cache"),
    ]) == 0
    assert w_out.exists()
    _ = capsys.readouterr()

    assert arena_main([
        "--play", str(osu_te),
        "--scroll-speed", "25",
        "--weights", str(w_out),
        "--cache-dir", str(tmp_path / "cache"),
    ]) == 0
    play_out = json.loads(capsys.readouterr().out)
    assert play_out["mode"] == "play"
    assert "combined_lazer_acc" in play_out
    assert "judgment_counts" in play_out

    # Archived results/osu-arena-001/ invariants
    summary_p = OUT_DIR / "summary.json"
    study_p = OUT_DIR / "study.json"
    readme_p = OUT_DIR / "README.md"
    weights_p = OUT_DIR / "multiscale_fly_weights.npz"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and weights_p.exists()
    assert weights_p.stat().st_size < 10 * 1024 * 1024
    assert len(list(OUT_DIR.glob("*.npy"))) == 0

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["gpu_throughput"]["s_per_60s_map"] > 0.0
    for spd in INTERP_SCROLL_SPEEDS:
        row = summary["scroll_speed_interpolation"][str(int(spd))]
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"]
    for nps_val in NPS_BENCH_LEVELS:
        row = summary["nps_scaling_s25"][str(nps_val)]
        assert "coba_1d" in row and "manc_3d" in row
        assert row["coba_1d"]["trained"]["combined_lazer_acc"] > row["coba_1d"]["rotated"]["combined_lazer_acc"]
    for nt in ("singles", "chords_2", "chords_34", "long_notes"):
        assert nt in summary["note_types_s25"]
    tourn = summary["tournament_demo"]
    assert tourn["unseen_sight_read"]["trained"]["combined_lazer_acc"] > tourn["unseen_sight_read"]["rotated"]["combined_lazer_acc"]
