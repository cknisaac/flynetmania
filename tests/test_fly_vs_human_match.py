"""Tests for Live Playable Fly-vs-Human 4K osu!mania Match Web App (CPU-only)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import numpy as np
import pytest
import torch

import synapses.fly_vs_human_match as fvh_mod
from synapses.fly_vs_human_match import MatchBackend, create_server, resolve_brain_profile
from synapses.osu_5k_challenger import CHALLENGER_V7_CFG
from synapses.osu_accuracy_limit import ACCURACY_LIMIT_CFG
from synapses.osu_lamina_miss_goal import LAMINA_GOAL_CFG
from synapses.osu_mania_fly_arena import LANE_TO_KEY, parse_osu_4k_text
from synapses.osu_mi1_bandpass_goal import MI1_BANDPASS_GOAL_CFG
from synapses.osu_miss_limit import MISS_LIMIT_CFG
from synapses.osu_miss_reduction import MISS_REDUCED_CFG
from synapses.osu_pinnacle import PINNACLE_V8_CFG
from synapses.osu_sub10_miss_goal import SUB10_MISS_GOAL_CFG


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    with urlopen(url, timeout=30) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _http_post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=240) as resp:
            return resp.status, json.loads(resp.read().decode("utf8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf8"))


def _http_post_raw(url: str, raw_body: bytes) -> tuple[int, dict]:
    req = Request(
        url,
        data=raw_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=240) as resp:
            return resp.status, json.loads(resp.read().decode("utf8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf8"))


@pytest.fixture(scope="module")
def match_server():
    cuda_was_init = torch.cuda.is_initialized()
    server, backend = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", backend
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        if not cuda_was_init:
            assert not torch.cuda.is_initialized(), "torch.cuda must NEVER be initialized during CPU tests"


def _assert_no_new_cuda(cuda_was_init: bool) -> None:
    if not cuda_was_init:
        assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized during CPU tests"


def test_ui_html_and_catalog(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    # 1. GET /
    status, headers, body = _http_get(f"{base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf8")
    assert "Fly-vs-Human" in html
    assert "Phase 8" in html
    assert "/api/prepare_match" in html
    assert "/api/score_human" in html
    assert "Practiced Pool (7 Maps)" in html
    assert "Boss Gauntlet (Blind 8★–10★!)" in html
    assert "Unseen Sight-Read" in html
    assert "Uploaded Charts" in html
    assert "Optic v7 (Fast)" in html
    assert "185-Cell COBA (Histamine)" in html
    assert "Tethered Rig" in html
    assert "Free-Standing (Compliant 2-DoF)" in html

    # 2. GET /api/catalog
    status, _hdrs, c_body = _http_get(f"{base_url}/api/catalog")
    assert status == 200
    cat = json.loads(c_body.decode("utf8"))
    assert cat["ok"] is True
    assert cat["lane_to_key"] == list(LANE_TO_KEY) == [2, 0, 3, 1]

    pool_ids = [m["id"] for m in cat["pool_maps"]]
    assert pool_ids == [
        "01_aiae_nm",
        "02_fd_normal",
        "03_aiae_hd",
        "04_cc_omega",
        "05_fd_another",
        "06_cc_insane",
        "07_planet_shaper",
    ]
    for m in cat["pool_maps"]:
        assert m["stars"] is not None and m["stars"] > 1.0
        assert 28 in m["available_speeds"]

    unseen_ids = [m["id"] for m in cat["unseen_maps"]]
    assert "unseen_human_pick" in unseen_ids
    assert len(cat["weights"]) >= 1
    assert cat["default_weights"] is not None
    _assert_no_new_cuda(cuda_was_init)


def test_upload_osu_validation_and_registration(match_server):
    base_url, _ = match_server

    valid_osu = "\n".join([
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: virtual.wav",
        "Mode: 3",
        "",
        "[Metadata]",
        "Title:Test Synthetic 4K",
        "Artist:Pytest",
        "Version:4K_test",
        "",
        "[Difficulty]",
        "CircleSize:4",
        "OverallDifficulty:9",
        "",
        "[TimingPoints]",
        "1000,500,4,2,1,70,1,0",
        "",
        "[HitObjects]",
        "64,192,1000,1,0,0:0:0:0:",
        "192,192,1250,1,0,0:0:0:0:",
        "320,192,1500,128,0,1900:0:0:0:0:",
        "448,192,2000,1,0,0:0:0:0:",
    ])
    status, res = _http_post_json(
        f"{base_url}/api/upload_osu",
        {"filename": "test_4k.osu", "osu_text": valid_osu, "scroll_speed": 28},
    )
    assert status == 200
    assert res["ok"] is True
    assert res["notes"] == 4
    assert res["taps"] == 3
    assert res["lns"] == 1
    assert res["id"].startswith("custom_")

    # Reject non-4K chart cleanly
    bad_osu = valid_osu.replace("CircleSize:4", "CircleSize:7")
    status_bad, res_bad = _http_post_json(
        f"{base_url}/api/upload_osu",
        {"filename": "bad_7k.osu", "osu_text": bad_osu, "scroll_speed": 28},
    )
    assert status_bad == 400
    assert res_bad["ok"] is False


def test_prepare_match_audio_and_perfect_human_scoring(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    # Run fast CPU match on cached unseen_human_pick @ S=28
    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["cached_stream"] is True
    assert match["scroll_speed"] == 28.0
    assert abs(match["approach_ms"] - 490.0) < 0.05
    assert len(match["notes"]) > 20
    assert len(match["fly_events_by_lane"]) == 4

    # Verify Fly has non-empty events and judgment timeline matches fly_score bit-for-bit
    total_fly_downs = sum(len(le["downs_ms"]) for le in match["fly_events_by_lane"])
    assert total_fly_downs > 10
    assert len(match["fly_judgments"]) > 0
    last_fj = match["fly_judgments"][-1]
    assert last_fj["counts"] == match["fly_score"]["judgment_counts"]
    assert abs(last_fj["acc"] - match["fly_score"]["combined_lazer_acc"]) < 1e-5

    # Verify 50 Hz telemetry bundle
    tel = match["telemetry"]
    assert tel["dt_ms"] == 20
    assert tel["hz"] == 50.0
    assert len(tel["channels"]) == 4
    assert len(tel["dn_hz_by_key"]) == 4
    assert len(tel["contact_n_by_key"]) == 4
    assert len(tel["dn_hz_by_key"][0]) == tel["n_samples"] > 100

    # Verify 44.1 kHz stereo WAV audio endpoint
    a_status, a_hdrs, wav_bytes = _http_get(f"{base_url}{match['audio_url']}")
    assert a_status == 200
    assert "audio/wav" in a_hdrs.get("Content-Type", "")
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getnframes() > 44100

    # Test POST /api/score_human with PERFECT synthetic human presses aligned to screen lanes 0..3
    perfect_events = [
        {
            "lane": n["lane"],
            "down_ms": n["hit_ms"],
            "up_ms": n["end_hit_ms"] if n["is_ln"] else (n["hit_ms"] + 40.0),
        }
        for n in match["notes"]
    ]
    s_status, scored = _http_post_json(
        f"{base_url}/api/score_human",
        {"match_id": match["match_id"], "events": perfect_events},
    )
    assert s_status == 200
    assert scored["ok"] is True
    hs = scored["human_score"]
    assert hs["combined_lazer_acc"] == pytest.approx(1.0, abs=1e-9)
    assert hs["exact_keys"] == pytest.approx(1.0, abs=1e-9)
    assert hs["misses"] == 0
    assert hs["mean_dt_ms"] == pytest.approx(0.0, abs=1e-6)
    assert scored["winner"] == "human"

    # Cross-check: shifting screen lanes by +1 breaks alignment and produces misses
    shifted_events = [
        {
            "lane": (ev["lane"] + 1) % 4,
            "down_ms": ev["down_ms"],
            "up_ms": ev["up_ms"],
        }
        for ev in perfect_events
    ]
    s_bad_status, scored_bad = _http_post_json(
        f"{base_url}/api/score_human",
        {"match_id": match["match_id"], "events": shifted_events},
    )
    assert s_bad_status == 200
    assert scored_bad["human_score"]["misses"] > 0
    assert scored_bad["human_score"]["combined_lazer_acc"] < 0.8

    _assert_no_new_cuda(cuda_was_init)


def test_prepare_match_manc_3d_cpu_only(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "04_cc_omega",
            "scroll_speed": 28,
            "engine": "manc_3d",
            "max_sim_ms": 4000,
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["engine"] == "manc_3d"
    assert match["weights_path"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"
    assert "Phase 8" in match["brain_profile"]
    assert match["audio_source"] == "real_song"
    assert match["telemetry"]["contact_force_mode"] == "mujoco_3d"
    assert len(match["fly_events_by_lane"]) == 4
    assert len(match["notes"]) > 0
    _assert_no_new_cuda(cuda_was_init)


@pytest.mark.parametrize(
    ("map_id", "min_acc", "min_ln_cov"),
    [
        ("05_fd_another", 0.99, 0.95),
        ("04_cc_omega", 0.99, 0.90),
    ],
)
def test_prepare_match_manc_3d_phase8_full_maps(match_server, map_id, min_acc, min_ln_cov):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": map_id,
            "scroll_speed": 28,
            "engine": "manc_3d",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["engine"] == "manc_3d"
    assert match["weights_path"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"
    assert "Phase 8" in match["brain_profile"]
    assert match["telemetry"]["contact_force_mode"] == "mujoco_3d"

    fs = match["fly_score"]
    assert fs["combined_lazer_acc"] >= min_acc
    assert fs["ln_hold_coverage"] >= min_ln_cov
    assert fs["ln_tail_acc"] >= 0.85
    _assert_no_new_cuda(cuda_was_init)


def test_default_weights_priority_and_brain_profiles(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, _hdrs, c_body = _http_get(f"{base_url}/api/catalog")
    assert status == 200
    cat = json.loads(c_body.decode("utf8"))
    assert cat["default_weights"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"

    w_paths = [w["path"] for w in cat["weights"]]
    expected_prefix = [
        "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz",
        "results/osu-5k-challenger-001/challenger_v7_20_30_weights.npz",
        "results/osu-accuracy-limit-001/accuracy_limit_20_30_weights.npz",
        "results/osu-miss-limit-001/miss_limit_20_30_weights.npz",
        "results/osu-sub10-miss-goal-001/sub10_miss_20_30_weights.npz",
        "results/osu-mi1-bandpass-goal-001/mi1_bandpass_20_30_weights.npz",
        "results/osu-lamina-miss-goal-001/lamina_goal_20_30_weights.npz",
        "results/osu-user-pool-multispeed-001/multispeed_pool_20_30_weights.npz",
        "results/osu-miss-reduction-001/miss_reduced_s28_weights.npz",
    ]
    assert w_paths[: len(expected_prefix)] == expected_prefix
    assert cat["weights"][0]["is_default"] is True
    assert (
        cat["weights"][0]["brain_profile"]
        == "Phase 8 Connectome Pinnacle (FlyWire 2kHz + BK AHP + Optic v7 + MANC 3D Hold)"
    )

    cfg_8, _tf_8, lbl_8 = resolve_brain_profile(cat["default_weights"])
    assert cfg_8 is PINNACLE_V8_CFG
    assert "Phase 8" in lbl_8

    assert resolve_brain_profile(expected_prefix[1])[0] is CHALLENGER_V7_CFG
    assert resolve_brain_profile(expected_prefix[2])[0] is ACCURACY_LIMIT_CFG
    assert resolve_brain_profile(expected_prefix[3])[0] is MISS_LIMIT_CFG
    assert resolve_brain_profile(expected_prefix[4])[0] is SUB10_MISS_GOAL_CFG
    assert resolve_brain_profile(expected_prefix[5])[0] is MI1_BANDPASS_GOAL_CFG
    assert resolve_brain_profile(expected_prefix[6])[0] is LAMINA_GOAL_CFG
    assert resolve_brain_profile(expected_prefix[7])[0] is MISS_REDUCED_CFG
    assert resolve_brain_profile(expected_prefix[8])[0] is MISS_REDUCED_CFG
    _assert_no_new_cuda(cuda_was_init)


def test_prepare_match_unseen_phase8_high_accuracy(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status_s20, match_s20 = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 20,
            "engine": "level5_v2_fast",
        },
    )
    assert status_s20 == 200
    assert match_s20["ok"] is True
    assert match_s20["weights_path"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"
    assert "Phase 8" in match_s20["brain_profile"]
    assert match_s20["audio_source"] == "synthesized"
    assert match_s20["fly_score"]["combined_lazer_acc"] > 0.99

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["weights_path"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"
    assert "Phase 8" in match["brain_profile"]
    assert match["audio_source"] == "synthesized"
    assert match["fly_score"]["combined_lazer_acc"] > 0.99
    _assert_no_new_cuda(cuda_was_init)

    # Backwards-compatibility check: Phase 7 and Phase 6B weights still run cleanly
    status_7, match_7 = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
            "weights_path": "results/osu-5k-challenger-001/challenger_v7_20_30_weights.npz",
        },
    )
    assert status_7 == 200
    assert "Phase 7" in match_7["brain_profile"]
    assert match_7["fly_score"]["combined_lazer_acc"] >= 0.88

    status_6b, match_6b = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
            "weights_path": "results/osu-accuracy-limit-001/accuracy_limit_20_30_weights.npz",
        },
    )
    assert status_6b == 200
    assert "Phase 6B" in match_6b["brain_profile"]
    assert match_6b["fly_score"]["combined_lazer_acc"] >= 0.80
    _assert_no_new_cuda(cuda_was_init)


def test_optic_v7_live_cpu_extract_frame_alignment(match_server):
    _base_url, backend = match_server
    cuda_was_init = torch.cuda.is_initialized()

    synth_osu = "\n".join([
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: virtual.wav",
        "Mode: 3",
        "",
        "[Metadata]",
        "Title:Synthetic Optic v7 Check",
        "Artist:Pytest",
        "Version:4K_v7",
        "",
        "[Difficulty]",
        "CircleSize:4",
        "OverallDifficulty:9",
        "",
        "[TimingPoints]",
        "500,500,4,2,1,70,1,0",
        "",
        "[HitObjects]",
        "64,192,500,1,0,0:0:0:0:",
        "192,192,750,128,0,1250:0:0:0:0:",
        "320,192,1400,1,0,0:0:0:0:",
    ])
    chart = parse_osu_4k_text(synth_osu, source_path=None)
    target_frames = 350
    s_hit, s_pre, s_mid, s_hi = backend._load_or_extract_optic_v7(
        chart, chart, f"custom_{chart.digest()[:12]}", 28.0, target_frames
    )
    for arr in (s_hit, s_pre, s_mid, s_hi):
        assert arr.shape == (target_frames, 4)
        assert arr.dtype == np.float32
    assert float(np.max(s_hit)) > 0.0
    _assert_no_new_cuda(cuda_was_init)


def test_prepare_match_pool_map_real_song_audio(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "04_cc_omega",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["weights_path"] == "results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz"
    assert "Phase 8" in match["brain_profile"]
    assert match["audio_source"] == "real_song"
    assert match["lead_in_ms"] == 175

    a_status, a_hdrs, wav_bytes = _http_get(f"{base_url}{match['audio_url']}")
    assert a_status == 200
    assert "audio/wav" in a_hdrs.get("Content-Type", "")
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        n_frames = wf.getnframes()
        assert n_frames > 44100 * 30
        pcm = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).reshape(-1, 2)

    lead_samples = int(round(match["lead_in_ms"] * 44.1))
    assert np.max(np.abs(pcm[:lead_samples])) == 0
    assert np.max(np.abs(pcm[lead_samples:])) > 5000
    _assert_no_new_cuda(cuda_was_init)


def test_boss_gauntlet_absent_graceful(monkeypatch, tmp_path):
    cuda_was_init = torch.cuda.is_initialized()
    monkeypatch.setattr(fvh_mod, "BOSS_CHARTS_DIR", tmp_path / "missing_charts")
    monkeypatch.setattr(fvh_mod, "BOSS_AUDIO_DIR", tmp_path / "missing_audio")
    monkeypatch.setattr(fvh_mod, "BOSS_STREAMS_S28_DIR", tmp_path / "missing_streams")
    monkeypatch.setattr(fvh_mod, "BOSS_OPTIC_V7_S28_DIR", tmp_path / "missing_optic")

    be = MatchBackend()
    cat = be.get_catalog()
    assert cat["ok"] is True
    assert cat["boss_maps"] == []
    assert len(cat["pool_maps"]) == 7
    _assert_no_new_cuda(cuda_was_init)


def test_boss_gauntlet_discovery_and_galaxy_collapse(match_server):
    boss_chart = Path("runs/osu-boss-maps/charts/galaxy_collapse.osu")
    if not boss_chart.exists():
        pytest.skip("runs/osu-boss-maps/charts/galaxy_collapse.osu not present")

    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, _hdrs, c_body = _http_get(f"{base_url}/api/catalog")
    assert status == 200
    cat = json.loads(c_body.decode("utf8"))
    boss_maps = cat.get("boss_maps", [])
    boss_ids = [m["id"] for m in boss_maps]
    assert "boss:galaxy_collapse" in boss_ids
    for bm in boss_maps:
        assert bm["category"] == "boss"
        assert 28 in bm["available_speeds"]

    p_status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "boss:galaxy_collapse",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
        },
    )
    assert p_status == 200
    assert match["ok"] is True
    assert match["slug"] == "galaxy_collapse"
    assert match["cached_stream"] is True
    assert match["audio_source"] == "real_song"
    assert match["optic_mode"] == "v7"
    assert match["thorax_mode"] == "tethered"
    assert match["fly_score"]["combined_lazer_acc"] > 0.98
    _assert_no_new_cuda(cuda_was_init)


def test_frontier3_coba_optic_mode_unseen(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "unseen_human_pick",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
            "optic_mode": "coba",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["optic_mode"] == "coba"
    assert match["thorax_mode"] == "tethered"
    assert match["telemetry"]["optic_mode"] == "coba"
    assert match["fly_score"]["combined_lazer_acc"] > 0.99
    _assert_no_new_cuda(cuda_was_init)


def test_frontier3_compliant_thorax_mode_cc_omega(match_server):
    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    status, match = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "04_cc_omega",
            "scroll_speed": 28,
            "engine": "manc_3d",
            "thorax_mode": "compliant",
        },
    )
    assert status == 200
    assert match["ok"] is True
    assert match["engine"] == "manc_3d"
    assert match["optic_mode"] == "v7"
    assert match["thorax_mode"] == "compliant"
    assert match["telemetry"]["contact_force_mode"] == "mujoco_3d"
    assert match["telemetry"]["thorax_mode"] == "compliant"
    assert match["telemetry"]["thorax_max_abs_pitch_deg"] > 0.0

    fs = match["fly_score"]
    assert fs["combined_lazer_acc"] > 0.99
    assert fs["ln_hold_coverage"] >= 0.90
    _assert_no_new_cuda(cuda_was_init)


def test_p0_7_cached_stream_naming_s280_and_s28(monkeypatch, tmp_path):
    """P0-7 regression: `_find_cached_stream_files` resolves both `_s280` (s10) and `_s28` tags."""
    osu_txt = "\n".join([
        "osu file format v14",
        "[General]",
        "AudioFilename: virtual.wav",
        "Mode: 3",
        "[Metadata]",
        "Title:Cache Tag Test",
        "Artist:Pytest",
        "Version:4K",
        "[Difficulty]",
        "CircleSize:4",
        "OverallDifficulty:9",
        "[TimingPoints]",
        "1000,500,4,2,1,70,1,0",
        "[HitObjects]",
        "64,192,1000,1,0,0:0:0:0:",
    ])
    chart = parse_osu_4k_text(osu_txt, source_path=None)
    digest = chart.digest()
    slug = f"custom_{digest[:12]}"

    def _write_dummy_stream(cdir: Path, tag: str, speed: float) -> None:
        cdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "chart_digest": digest,
            "scroll_speed": float(speed),
            "lead_in_ms": 0,
            "frames": 10,
        }
        (cdir / f"{tag}.json").write_text(json.dumps(meta), encoding="utf8")
        np.save(cdir / f"{tag}_kc_l.npy", np.zeros((10, 4), dtype=np.float32))
        np.save(cdir / f"{tag}_kc_r.npy", np.zeros((10, 4), dtype=np.float32))
        np.save(cdir / f"{tag}_dn4.npy", np.zeros((10, 4), dtype=np.float32))
        np.save(cdir / f"{tag}_tonic4.npy", np.zeros((10, 4), dtype=np.float32))

    # Case 1: `_encode_uncached_chart_gpu` writes `custom_<digest>_s280` for integer speed 28.0
    dir_s280 = tmp_path / "custom_s280"
    _write_dummy_stream(dir_s280, f"{slug}_s280", 28.0)
    monkeypatch.setattr(fvh_mod, "STREAMS_CUSTOM_DIR", dir_s280)
    monkeypatch.setattr(fvh_mod, "STREAMS_S28_DIR", tmp_path / "empty_s28")
    monkeypatch.setattr(fvh_mod, "BOSS_STREAMS_S28_DIR", tmp_path / "empty_boss")
    monkeypatch.setattr(fvh_mod, "STREAMS_INTERP_DIR", tmp_path / "empty_interp")

    found_s280 = fvh_mod._find_cached_stream_files(chart, slug, 28.0)
    assert found_s280 is not None
    assert found_s280[0] == dir_s280
    assert found_s280[1] == f"{slug}_s280"
    loaded_s280 = fvh_mod._load_cached_stream(chart, slug, 28.0)
    assert loaded_s280 is not None and loaded_s280["frames"] == 10

    # Case 2: Legacy/pool naming `custom_<digest>_s28` also resolves cleanly
    dir_s28 = tmp_path / "custom_s28"
    _write_dummy_stream(dir_s28, f"{slug}_s28", 28.0)
    monkeypatch.setattr(fvh_mod, "STREAMS_CUSTOM_DIR", dir_s28)
    found_s28 = fvh_mod._find_cached_stream_files(chart, slug, 28.0)
    assert found_s28 is not None
    assert found_s28[0] == dir_s28
    assert found_s28[1] == f"{slug}_s28"

    # Case 3: Uncached integer speed 24.0 (`_s240`) also resolves cleanly
    dir_s240 = tmp_path / "custom_s240"
    _write_dummy_stream(dir_s240, f"{slug}_s240", 24.0)
    monkeypatch.setattr(fvh_mod, "STREAMS_CUSTOM_DIR", dir_s240)
    found_s240 = fvh_mod._find_cached_stream_files(chart, "unseen_human_pick", 24.0)
    assert found_s240 is not None
    assert found_s240[1] == f"{slug}_s240"


def test_p0_11_import_does_not_poison_cuda_visible_devices():
    """P0-11 regression: importing `fly_vs_human_match` must not set `CUDA_VISIBLE_DEVICES=-1`."""
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, synapses.fly_vs_human_match; print(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))",
        ],
        cwd=str(fvh_mod.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "None"


def test_p1_16_path_traversal_malformed_events_and_max_sim_ms(match_server, tmp_path):
    """P1-16 regression: path traversal rejection, HTTP 400 on malformed events, empty max_sim_ms clip, thread safety."""
    base_url, backend = match_server

    # 1. Path traversal / non-.npz rejection on weights_path -> HTTP 400
    for bad_w in (
        "../../etc/passwd",
        "../README.md",
        "results/../../README.md",
        "results/codebase-audit-001/README.md",
        str((tmp_path / "outside.npz").resolve()),
    ):
        st, body = _http_post_json(
            f"{base_url}/api/prepare_match",
            {
                "map_id": "unseen_human_pick",
                "scroll_speed": 28,
                "engine": "level5_v2_fast",
                "weights_path": bad_w,
            },
        )
        assert st == 400, f"Expected 400 for weights_path={bad_w!r}, got {st}: {body}"
        assert body["ok"] is False

    # 2. AudioFilename traversal rejection in `_find_extracted_chart_audio`
    secret_wav = tmp_path / "secret.wav"
    secret_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    chart_dir = tmp_path / "nested" / "chart_dir"
    chart_dir.mkdir(parents=True)
    local_wav = chart_dir / "local.wav"
    local_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    for bad_audio in ("../../secret.wav", "..\\..\\secret.wav", str(secret_wav), "/etc/passwd.wav"):
        osu_path = chart_dir / "chart.osu"
        osu_text = "\n".join([
            "osu file format v14",
            "[General]",
            f"AudioFilename: {bad_audio}",
            "Mode: 3",
            "[Metadata]",
            "Title:Audio Escape Test",
            "Artist:Pytest",
            "Version:4K",
            "[Difficulty]",
            "CircleSize:4",
            "OverallDifficulty:9",
            "[TimingPoints]",
            "1000,500,4,2,1,70,1,0",
            "[HitObjects]",
            "64,192,1000,1,0,0:0:0:0:",
        ])
        osu_path.write_text(osu_text, encoding="utf8")
        ch = parse_osu_4k_text(osu_text, source_path=str(osu_path))
        assert fvh_mod._find_extracted_chart_audio(ch, slug=None, osu_text=osu_text) is None

    # Valid relative audio inside the chart directory still resolves
    good_osu_path = chart_dir / "good.osu"
    good_text = "\n".join([
        "osu file format v14",
        "[General]",
        "AudioFilename: local.wav",
        "Mode: 3",
        "[Metadata]",
        "Title:Audio Local Test",
        "Artist:Pytest",
        "Version:4K",
        "[Difficulty]",
        "CircleSize:4",
        "OverallDifficulty:9",
        "[TimingPoints]",
        "1000,500,4,2,1,70,1,0",
        "[HitObjects]",
        "64,192,1000,1,0,0:0:0:0:",
    ])
    good_osu_path.write_text(good_text, encoding="utf8")
    good_ch = parse_osu_4k_text(good_text, source_path=str(good_osu_path))
    resolved_local = fvh_mod._find_extracted_chart_audio(good_ch, slug=None, osu_text=good_text)
    assert resolved_local is not None and resolved_local.resolve() == local_wav.resolve()

    # 3. Prepare a short match with max_sim_ms preceding the first note -> notes must be empty (clipped, not full chart!)
    st_clip, match_clip = _http_post_json(
        f"{base_url}/api/prepare_match",
        {
            "map_id": "04_cc_omega",
            "scroll_speed": 28,
            "engine": "level5_v2_fast",
            "max_sim_ms": 100,
        },
    )
    assert st_clip == 200
    assert match_clip["notes"] == []
    match_id = match_clip["match_id"]

    # 4. Malformed `events` on `/api/score_human` -> HTTP 400 (NOT 404!)
    for bad_events in (
        [{"lane": 0}],               # missing down_ms
        [{"down_ms": 100.0}],        # missing lane
        ["not-a-dict"],              # non-dict entry
        "not-a-list",                # non-list events
    ):
        st_bad, body_bad = _http_post_json(
            f"{base_url}/api/score_human",
            {"match_id": match_id, "events": bad_events},
        )
        assert st_bad == 400, f"Expected 400 for malformed events={bad_events!r}, got {st_bad}: {body_bad}"
        assert body_bad["ok"] is False

    # Unknown match_id still returns 404
    st_404, _ = _http_post_json(
        f"{base_url}/api/score_human",
        {"match_id": "does_not_exist_123", "events": []},
    )
    assert st_404 == 404

    # Non-dict JSON body returns 400 (not 500)
    st_arr, body_arr = _http_post_raw(f"{base_url}/api/score_human", b"[1, 2, 3]")
    assert st_arr == 400
    assert body_arr["ok"] is False

    # 5. Concurrent upload + catalog iteration must remain thread-safe under self._lock
    errors: list[Exception] = []

    def _worker_upload(idx: int) -> None:
        try:
            txt = "\n".join([
                "osu file format v14",
                "[General]",
                "AudioFilename: virtual.wav",
                "Mode: 3",
                "[Metadata]",
                f"Title:Concurrent {idx}",
                "Artist:Pytest",
                "Version:4K",
                "[Difficulty]",
                "CircleSize:4",
                "OverallDifficulty:9",
                "[TimingPoints]",
                "1000,500,4,2,1,70,1,0",
                "[HitObjects]",
                f"64,192,{1000 + idx * 50},1,0,0:0:0:0:",
            ])
            backend.upload_osu(txt, filename=f"c_{idx}.osu", scroll_speed=28.0)
        except Exception as exc:
            errors.append(exc)

    def _worker_catalog() -> None:
        try:
            for _ in range(5):
                backend.get_catalog()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker_upload, args=(i,)) for i in range(6)]
    threads += [threading.Thread(target=_worker_catalog) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []


def test_p1_17_p1_18_ui_html_fixes_present(match_server):
    """Verify UI HTML contains the P1-17 and P1-18 fixes (audio resume, RAF cancel, LN lookback, blur, legacy label)."""
    base_url, _ = match_server
    status, _hdrs, body = _http_get(f"{base_url}/")
    assert status == 200
    html = body.decode("utf8")
    assert "cancelPendingRaf" in html
    assert "state.maxLnDurMs" in html
    assert "visLo - lnLookback" in html
    assert 'window.addEventListener("blur"' in html
    assert 'm.optic_mode === "legacy" ? "Legacy Optic"' in html
    assert "state.audioOffsetMs || 0" in html


def test_v2_level1_and_level5_dan_replays_cpu_only(match_server):
    """Verify FlyNet - Mania v2 Level 1 (motor & mb_necessity) and Level 5 Dan catalog + instant replays (CPU-only)."""
    dan_alpha = Path("runs/osu-dan-maps/charts/dan_alpha.osu")
    ev_l1 = Path("runs/final-global-da-alpha-zeta-001/events/L1_v2_motor_global_da_dan_alpha_S34.npz")
    if not (dan_alpha.exists() and ev_l1.exists()):
        pytest.skip("v2 Dan charts/events not present locally")

    base_url, _ = match_server
    cuda_was_init = torch.cuda.is_initialized()

    st_cat, _hdrs, c_body = _http_get(f"{base_url}/api/catalog")
    assert st_cat == 200
    cat = json.loads(c_body.decode("utf8"))
    dan_ids = [m["id"] for m in cat["dan_maps"]]
    assert dan_ids == [
        "dan:dan_alpha",
        "dan:dan_beta",
        "dan:dan_gamma",
        "dan:dan_delta",
        "dan:dan_epsilon",
        "dan:dan_zeta_emik",
    ]
    v2_ids = [e["id"] for e in cat["v2_engines"]]
    assert v2_ids == ["v2_level1_motor", "v2_level1_mb_necessity", "v2_level5_pure_bio"]
    assert [c["dn_name"] for c in cat["v2_dn_hud_channels"]] == [
        "DNg13_R",
        "DNg13_L",
        "DNa01_R",
        "DNa01_L",
    ]

    for eng, exp_acc, exp_misses in (
        ("v2_level1_motor", 0.9977, 6),
        ("v2_level1_mb_necessity", 0.7985, 1867),
        ("v2_level5_pure_bio", 0.9900, 81),
    ):
        st, match = _http_post_json(
            f"{base_url}/api/prepare_match",
            {"map_id": "dan:dan_alpha", "scroll_speed": 34, "engine": eng},
        )
        assert st == 200
        assert match["ok"] is True
        assert match["recorded_replay"] is True
        assert match["audio_source"] == "real_song"
        assert abs(match["fly_score"]["combined_lazer_acc"] - exp_acc) <= 0.0002
        assert int(match["fly_score"]["misses"]) == exp_misses

    _assert_no_new_cuda(cuda_was_init)
