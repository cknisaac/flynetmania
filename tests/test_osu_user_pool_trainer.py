"""Tests for User's 7-Map Real `.osu` Pool Trainer at S=28 with Sustained-Tonic LN Hold (`osu-user-pool-001`)."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from behavior.lanes import Raster
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_mania_fly_arena import (
    make_synthetic_4k_chart,
    parse_osu_4k,
    scroll_speed_geometry,
)
from synapses.osu_user_pool_trainer import (
    MANC_REPLAY_SLUGS,
    MULTISCALE_WEIGHTS_NPZ,
    OUT_DIR,
    POOL_DIR,
    SCROLL_SPEED,
    STREAMS_S28_DIR,
    USER_POOL_CFG,
    USER_POOL_MAPS,
    OsuUserPoolEncoder,
    _causal_tonic_filter_5ms,
    build_tonic_boxeye_projection,
    build_user_pool_cfg,
    encode_chart_with_tonic_gpu,
    verify_open_loop_ln_gate,
)


def test_user_pool_manifest_and_tonic_projection_invariants():
    """Verify all 7 real `.osu` pool files parse cleanly and `tonic4` projection is blank/uniform-zero."""
    expected_counts = {
        "01_aiae_nm": (880, 3),
        "02_fd_normal": (1310, 90),
        "03_aiae_hd": (1642, 161),
        "04_cc_omega": (807, 338),
        "05_fd_another": (3024, 34),
        "06_cc_insane": (1065, 737),
        "07_planet_shaper": (5534, 426),
    }
    assert len(USER_POOL_MAPS) == 7
    for slug, fname, _star in USER_POOL_MAPS:
        ch = parse_osu_4k(POOL_DIR / fname)
        n_lns = sum(1 for n in ch.notes if n.is_ln)
        assert (len(ch.notes), n_lns) == expected_counts[slug]
        assert ch.circle_size == 4.0

    # Causal tonic filter: strictly 0 on zero input, rises monotonically on step input, decays cleanly
    zeros = np.zeros((20, 4), dtype=np.float32)
    np.testing.assert_array_equal(_causal_tonic_filter_5ms(zeros), zeros)

    step = np.zeros((40, 4), dtype=np.float32)
    step[10:25, 2] = 0.3538
    filt = _causal_tonic_filter_5ms(step, tau_ms=15.0)
    assert np.all(filt[:10, :] == 0.0)
    assert filt[24, 2] > 0.34
    assert filt[39, 2] < 0.03
    assert np.all(filt[:, [0, 1, 3]] == 0.0)

    # Config builder supports explicit override
    cfg = build_user_pool_cfg(g_lc10_dn_ns=9.5, tonic_hold_thresh=0.22)
    assert cfg["g_lc10_dn_ns"] == 9.5
    assert cfg["tonic_hold_thresh"] == 0.22


def test_pixels_only_tonic4_blank_uniform_and_causality(tmp_path: Path):
    """Verify RTX 3080 `tonic4`: 0.0 on blank & uniform screens, sustained on LNs, strictly causal."""
    enc = OsuUserPoolEncoder()
    b = enc.bilateral

    # Blank 0.5 grey + 0.15 hitline AND steady uniform 0.90 screen -> strictly 0.0 tonic4
    blank_tiles = np.full((1, 416, 104), 0.5, dtype=np.float32)
    blank_tiles[:, 270:274, :] = 0.15
    _, _, _, t4_blank = enc.stream_with_tonic(
        Raster(blank_tiles, np.zeros((1, 4), dtype=np.int32)), np.zeros(100, dtype=np.int32)
    )
    assert float(np.max(np.abs(t4_blank))) == 0.0

    uni_tiles = np.full((1, 416, 104), 0.90, dtype=np.float32)
    _, _, _, t4_uni = enc.stream_with_tonic(
        Raster(uni_tiles, np.zeros((1, 4), dtype=np.int32)), np.zeros(100, dtype=np.int32)
    )
    assert float(np.max(np.abs(t4_uni))) == 0.0

    # Strict temporal causality & caching
    ch_a = make_synthetic_4k_chart(seed=511, mode="mixed", duration_s=6.0, bpm=140.0)
    last = ch_a.notes[-1]
    ch_b = replace(ch_a, notes=tuple(list(ch_a.notes[:-1]) + [replace(last, lane=(last.lane + 1) % 4)]))

    res_a1 = encode_chart_with_tonic_gpu(ch_a, scroll_speed=SCROLL_SPEED, cache_dir=tmp_path / "c", tag="a", encoder=enc)
    res_a2 = encode_chart_with_tonic_gpu(ch_a, scroll_speed=SCROLL_SPEED, cache_dir=tmp_path / "c", tag="a", encoder=enc)
    assert res_a2["cached"] is True
    np.testing.assert_array_equal(res_a1["tonic4"], res_a2["tonic4"])

    t_enter_ms = last.start_ms - scroll_speed_geometry(SCROLL_SPEED)[0] - 40.0
    f_cut = max(1, int(t_enter_ms // 5))
    res_b = encode_chart_with_tonic_gpu(ch_b, scroll_speed=SCROLL_SPEED, cache_dir=None, encoder=enc)
    np.testing.assert_allclose(res_a1["kc_l"][:f_cut], res_b["kc_l"][:f_cut], atol=1e-6)
    np.testing.assert_allclose(res_a1["tonic4"][:f_cut], res_b["tonic4"][:f_cut], atol=1e-6)


def test_open_loop_ln_hold_gate_and_zero_spontaneous():
    """Verify open-loop LC10->DN LN hold jumps hold coverage without spontaneous or sluggish taps."""
    enc = OsuUserPoolEncoder()
    conns = load_v2_connectomes()
    st = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)
    gate = verify_open_loop_ln_gate(encoder=enc, connectomes=conns, init_state=st, cfg=USER_POOL_CFG)

    assert gate["blank_tonic4_max"] == 0.0
    assert gate["uniform_bright_tonic4_max"] == 0.0
    assert gate["blank_presses"] == 0
    assert gate["ln_with_tonic"]["ln_hold_coverage"] > 3.0 * gate["ln_no_tonic"]["ln_hold_coverage"]
    assert gate["ln_with_tonic"]["ln_tail_acc"] > gate["ln_no_tonic"]["ln_tail_acc"]
    assert gate["singles_with_tonic"]["mean_hold_ms"] < 85.0


def test_archived_user_pool_study_and_weights_roundtrip():
    """Verify `results/osu-user-pool-001/` artifacts, weights round-trip, 7-map gains & MANC 3D."""
    summary_p = OUT_DIR / "summary.json"
    study_p = OUT_DIR / "study.json"
    readme_p = OUT_DIR / "README.md"
    weights_p = OUT_DIR / "user_pool_s28_weights.npz"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and weights_p.exists()
    assert weights_p.stat().st_size < 10 * 1024 * 1024
    assert len(list(OUT_DIR.glob("*.npy"))) == 0

    # Weight round-trip
    st = load_trained_weights_npz(weights_p, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    # Cached streams in git-ignored runs/osu-user-maps/streams_s28/
    for slug, _fn, _star in USER_POOL_MAPS:
        assert (STREAMS_S28_DIR / f"{slug}_s28_tonic4.npy").exists()

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["scroll_speed"] == SCROLL_SPEED
    assert len(summary["maps"]) == 7
    assert summary["pool_post_mean"]["combined_lazer_acc"] > summary["pool_pre_mean"]["combined_lazer_acc"]
    assert summary["pool_post_mean"]["ln_hold_coverage"] > summary["pool_pre_mean"]["ln_hold_coverage"]

    for row in summary["maps"]:
        post = row["post"]
        assert post["trained"]["combined_lazer_acc"] > post["rotated"]["combined_lazer_acc"]
        assert post["visual_off"]["combined_lazer_acc"] < 0.005

    unseen = summary["unseen_control"]["post"]
    assert unseen["trained"]["combined_lazer_acc"] > unseen["rotated"]["combined_lazer_acc"]
    assert unseen["visual_off"]["combined_lazer_acc"] == 0.0

    for slug in MANC_REPLAY_SLUGS:
        ev = summary["manc_3d_replays"][slug]
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"]
        assert ev["trained"]["peak_contact_n"] > 0.0
