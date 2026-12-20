"""Tests for Live Playable Fly-vs-Human 4K osu!mania Match Web App (CPU-only)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import io
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import pytest
import torch

from synapses.fly_vs_human_match import create_server
from synapses.osu_mania_fly_arena import LANE_TO_KEY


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
        with urlopen(req, timeout=120) as resp:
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
    assert "/api/prepare_match" in html
    assert "/api/score_human" in html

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
    assert match["telemetry"]["contact_force_mode"] == "mujoco_3d"
    assert len(match["fly_events_by_lane"]) == 4
    assert len(match["notes"]) > 0
    assert not torch.cuda.is_initialized()
