"""Tests for Live Playable Fly-vs-Human 4K osu!mania Match Web App (CPU-only)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import io
import json
from pathlib import Path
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


@pytest.fixture(scope="module")
def match_server():
    assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized before server startup"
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
        assert not torch.cuda.is_initialized(), "torch.cuda must NEVER be initialized during CPU tests"


def test_ui_html_and_catalog(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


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
    assert not torch.cuda.is_initialized()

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

    assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized throughout all tests"


def test_prepare_match_manc_3d_cpu_only(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    ("map_id", "min_acc", "min_ln_cov"),
    [
        ("05_fd_another", 0.99, 0.95),
        ("04_cc_omega", 0.99, 0.90),
    ],
)
def test_prepare_match_manc_3d_phase8_full_maps(match_server, map_id, min_acc, min_ln_cov):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_default_weights_priority_and_brain_profiles(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_prepare_match_unseen_phase8_high_accuracy(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_optic_v7_live_cpu_extract_frame_alignment(match_server):
    _base_url, backend = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_prepare_match_pool_map_real_song_audio(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_boss_gauntlet_absent_graceful(monkeypatch, tmp_path):
    assert not torch.cuda.is_initialized()
    monkeypatch.setattr(fvh_mod, "BOSS_CHARTS_DIR", tmp_path / "missing_charts")
    monkeypatch.setattr(fvh_mod, "BOSS_AUDIO_DIR", tmp_path / "missing_audio")
    monkeypatch.setattr(fvh_mod, "BOSS_STREAMS_S28_DIR", tmp_path / "missing_streams")
    monkeypatch.setattr(fvh_mod, "BOSS_OPTIC_V7_S28_DIR", tmp_path / "missing_optic")

    be = MatchBackend()
    cat = be.get_catalog()
    assert cat["ok"] is True
    assert cat["boss_maps"] == []
    assert len(cat["pool_maps"]) == 7
    assert not torch.cuda.is_initialized()


def test_boss_gauntlet_discovery_and_galaxy_collapse(match_server):
    boss_chart = Path("runs/osu-boss-maps/charts/galaxy_collapse.osu")
    if not boss_chart.exists():
        pytest.skip("runs/osu-boss-maps/charts/galaxy_collapse.osu not present")

    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_frontier3_coba_optic_mode_unseen(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()


def test_frontier3_compliant_thorax_mode_cc_omega(match_server):
    base_url, _ = match_server
    assert not torch.cuda.is_initialized()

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
    assert not torch.cuda.is_initialized()
