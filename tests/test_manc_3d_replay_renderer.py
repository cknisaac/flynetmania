"""Tests for 3D MuJoCo NeuroMechFly v2 + 4K osu!mania Split-Screen Replay Renderer."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import imageio_ffmpeg as ffmpeg_io
import numpy as np
from PIL import Image
import torch

from synapses.manc_3d_replay_renderer import (
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    capture_manc_3d_replay,
    render_replay_video,
)


def test_manc_3d_replay_renderer_smoke_cpu_only(tmp_path):
    """Render a 2.0 s clip on CPU, verifying valid MP4/PNG outputs and zero CUDA initialization."""
    assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized before rendering"

    cap = capture_manc_3d_replay("01_aiae_nm", max_sim_ms=4500)
    assert cap.n_frames > 0
    assert cap.qpos_5ms.shape[0] == cap.n_frames
    assert cap.pressed_5ms.shape == (cap.n_frames, 4)
    assert cap.contact_n_5ms.shape == (cap.n_frames, 4)
    assert cap.dn_rate_hz_5ms.shape == (cap.n_frames, 4)
    assert cap.manc_in_spikes_5ms.shape == (cap.n_frames,)
    assert cap.manc_mn_spikes_5ms.shape == (cap.n_frames,)

    out_mp4 = tmp_path / "smoke_replay_2s.mp4"
    out_png = tmp_path / "smoke_preview.png"
    info = render_replay_video(
        cap,
        out_mp4,
        preview_png=out_png,
        start_s=2.0,
        duration_s=2.0,
        fps=VIDEO_FPS,
    )

    assert not torch.cuda.is_initialized(), "torch.cuda must NOT be initialized during rendering"
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    assert out_png.exists() and out_png.stat().st_size > 10_000

    # Verify valid MP4 ISO Base Media header (`ftyp`)
    header = out_mp4.read_bytes()[:16]
    assert b"ftyp" in header, f"Expected valid MP4 header containing 'ftyp', got {header!r}"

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
