"""Tests for 3D MuJoCo NeuroMechFly v2 + 4K osu!mania Split-Screen Replay Renderer."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import wave

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import imageio_ffmpeg as ffmpeg_io
import numpy as np
from PIL import Image
import torch

from synapses.manc_3d_replay_renderer import (
    DEFAULT_SHOWCASE_MAPS,
    DEFAULT_WEIGHTS_NPZ,
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    apply_lamina_transforms,
    capture_manc_3d_replay,
    prepare_synced_audio_wav,
    render_replay_video,
    resolve_brain_cfg,
    resolve_chart_audio_path,
)
from synapses.osu_accuracy_limit import ACCURACY_LIMIT_CFG
from synapses.osu_lamina_miss_goal import LAMINA_GOAL_CFG
from synapses.osu_mi1_bandpass_goal import MI1_BANDPASS_GOAL_CFG
from synapses.osu_miss_limit import MISS_LIMIT_CFG
from synapses.osu_miss_reduction import MISS_REDUCED_CFG
from synapses.osu_sub10_miss_goal import SUB10_MISS_GOAL_CFG


def test_phase6b_default_weights_and_legacy_cfg_resolution():
    """Verify Phase 6B default weights, legacy phase cfg resolution, and causal lamina transforms."""
    assert DEFAULT_WEIGHTS_NPZ == Path("results/osu-accuracy-limit-001/accuracy_limit_20_30_weights.npz")
    assert [m[0] for m in DEFAULT_SHOWCASE_MAPS] == ["05_fd_another"]

    cfg_6b, kind_6b, badge_6b = resolve_brain_cfg(DEFAULT_WEIGHTS_NPZ)
    assert kind_6b == "accuracy_limit"
    assert cfg_6b is ACCURACY_LIMIT_CFG
    assert "L1/Mi1+L3" in badge_6b

    assert resolve_brain_cfg(Path("results/osu-miss-limit-001/miss_limit_20_30_weights.npz"))[0] is MISS_LIMIT_CFG
    assert resolve_brain_cfg(Path("results/osu-sub10-miss-goal-001/sub10_miss_20_30_weights.npz"))[0] is SUB10_MISS_GOAL_CFG
    assert resolve_brain_cfg(Path("results/osu-mi1-bandpass-goal-001/mi1_bandpass_20_30_weights.npz"))[0] is MI1_BANDPASS_GOAL_CFG
    assert resolve_brain_cfg(Path("results/osu-lamina-miss-goal-001/lamina_goal_20_30_weights.npz"))[0] is LAMINA_GOAL_CFG
    assert resolve_brain_cfg(Path("results/osu-miss-reduction-001/miss_reduced_s28_weights.npz"))[0] is MISS_REDUCED_CFG
    cfg_ms, kind_ms, _ = resolve_brain_cfg(Path("results/osu-user-pool-multispeed-001/multispeed_pool_20_30_weights.npz"))
    assert kind_ms == "multispeed"
    assert "dn4_w" not in cfg_ms

    dn4 = np.zeros((20, 4), dtype=np.float32)
    t4 = np.zeros((20, 4), dtype=np.float32)
    dn4[5:, 0] = 1.0
    t4[5:, 0] = 0.6
    dn4_eff, t4_eff = apply_lamina_transforms(dn4, t4, ACCURACY_LIMIT_CFG)
    assert np.all(dn4_eff[:5] == 0.0) and np.all(t4_eff[:5] == 0.0)
    assert np.any(dn4_eff[5:] != dn4[5:])
    assert np.any(t4_eff[5:] != t4[5:])

    dn4_mr, t4_mr = apply_lamina_transforms(dn4, t4, MISS_REDUCED_CFG)
    assert np.allclose(dn4_mr, dn4)
    assert np.allclose(t4_mr, t4)


def test_manc_3d_replay_renderer_smoke_cpu_only(tmp_path):
    """Render a 2.0 s FREEDOM DiVE clip on CPU with Phase 6B weights + real MP3 audio and zero CUDA init."""
    assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized before rendering"

    cap = capture_manc_3d_replay("05_fd_another", max_sim_ms=4500)
    assert cap.n_frames > 0
    assert cap.qpos_5ms.shape[0] == cap.n_frames
    assert cap.pressed_5ms.shape == (cap.n_frames, 4)
    assert cap.contact_n_5ms.shape == (cap.n_frames, 4)
    assert cap.dn_rate_hz_5ms.shape == (cap.n_frames, 4)
    assert cap.manc_in_spikes_5ms.shape == (cap.n_frames,)
    assert cap.manc_mn_spikes_5ms.shape == (cap.n_frames,)
    assert "L1/Mi1+L3" in cap.brain_badge

    resolved_mp3 = resolve_chart_audio_path(cap.slug, cap.chart)
    assert resolved_mp3 is not None and resolved_mp3.name == "05_fd_another.mp3"

    # Verify lead_in_ms silence padding when syncing real MP3 audio
    orig_lead = cap.lead_in_ms
    try:
        cap.lead_in_ms = 500
        lead_wav = tmp_path / "lead_test.wav"
        prepare_synced_audio_wav(cap, lead_wav, start_ms=0, end_ms=1000, audio_path=resolved_mp3)
        with wave.open(str(lead_wav), "rb") as wf:
            assert wf.getframerate() == 44100
            assert wf.getnchannels() == 2
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)
        assert len(pcm) == 44100
        assert np.all(pcm[: int(0.5 * 44100)] == 0)
    finally:
        cap.lead_in_ms = orig_lead

    out_mp4 = tmp_path / "smoke_fd_2s.mp4"
    out_png = tmp_path / "smoke_fd_preview.png"
    info = render_replay_video(
        cap,
        out_mp4,
        preview_png=out_png,
        start_s=2.0,
        duration_s=2.0,
        fps=VIDEO_FPS,
    )

    assert not torch.cuda.is_initialized(), "torch.cuda must NOT be initialized during rendering"
    assert Path(info["audio_source"]).name == "05_fd_another.mp3"
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    assert out_png.exists() and out_png.stat().st_size > 10_000

    # Verify valid MP4 ISO Base Media header (`ftyp`)
    header = out_mp4.read_bytes()[:16]
    assert b"ftyp" in header, f"Expected valid MP4 header containing 'ftyp', got {header!r}"

    # Verify muxed AAC audio stream decodes cleanly from the MP4
    ffmpeg_exe = ffmpeg_io.get_ffmpeg_exe()
    audio_proc = subprocess.run(
        [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-i", str(out_mp4),
            "-vn", "-ar", "44100", "-ac", "2", "-f", "s16le", "-",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    decoded_audio = np.frombuffer(audio_proc.stdout, dtype=np.int16)
    assert len(decoded_audio) > 44100
    assert np.any(decoded_audio != 0)

    # Verify exact 1280x720 decoded video frame dimensions & frame count via ffmpeg
    reader = ffmpeg_io.read_frames(str(out_mp4))
    meta = next(reader)
    assert tuple(meta["size"]) == (VIDEO_W, VIDEO_H)
    assert info["resolution"] == [VIDEO_W, VIDEO_H]
    frames_bytes = list(reader)
    assert len(frames_bytes) == info["frames"] == VIDEO_FPS * 2
    first_frame = np.frombuffer(frames_bytes[0], dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3)
    assert first_frame.shape == (VIDEO_H, VIDEO_W, 3)
    assert np.any(first_frame > 0)

    # Verify preview PNG dimensions
    with Image.open(out_png) as im:
        assert im.size == (VIDEO_W, VIDEO_H)
        assert im.mode == "RGB"
