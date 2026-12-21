"""Tests for 3D MuJoCo NeuroMechFly v2 + 4K osu!mania Split-Screen Replay Renderer."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import wave

import imageio_ffmpeg as ffmpeg_io
import numpy as np
from PIL import Image
import torch

import synapses.manc_3d_replay_renderer as renderer_mod
from synapses.manc_3d_replay_renderer import (
    DEFAULT_SHOWCASE_MAPS,
    DEFAULT_WEIGHTS_NPZ,
    HW_JUDGE_Y,
    HW_TOP_Y,
    HW_X0,
    LANE_PX,
    MJ_H,
    RIGHT_W,
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    ReplayCapture,
    _build_base_canvas,
    _load_font,
    _load_mono_font,
    _render_frame,
    apply_lamina_transforms,
    capture_manc_3d_replay,
    is_optic_v7_cfg,
    is_pinnacle_v8_cfg,
    prepare_synced_audio_wav,
    render_replay_video,
    resolve_brain_cfg,
    resolve_chart_audio_path,
    resolve_map_and_stream,
    resolve_optic_drives,
    select_action_packed_window,
)
from synapses.osu_5k_challenger import (
    CHALLENGER_V7_CFG,
    WEIGHTS_OUT_NPZ as CHALLENGER_V7_WEIGHTS_NPZ,
)
from synapses.osu_pinnacle import (
    PINNACLE_V8_CFG,
    WEIGHTS_OUT_NPZ as PINNACLE_V8_WEIGHTS_NPZ,
)
from synapses.osu_accuracy_limit import (
    ACCURACY_LIMIT_CFG,
    WEIGHTS_OUT_NPZ as ACCURACY_LIMIT_WEIGHTS_NPZ,
)
from synapses.osu_lamina_miss_goal import LAMINA_GOAL_CFG
from synapses.osu_mania_fly_arena import OsuChart, OsuNote, TimingPoint
from synapses.osu_mi1_bandpass_goal import MI1_BANDPASS_GOAL_CFG
from synapses.osu_miss_limit import MISS_LIMIT_CFG
from synapses.osu_miss_reduction import MISS_REDUCED_CFG
from synapses.osu_sub10_miss_goal import SUB10_MISS_GOAL_CFG


def test_phase8_default_weights_and_legacy_cfg_resolution(tmp_path):
    """Verify Phase 8 Pinnacle default weights, legacy Phase 7/6B/earlier cfg resolution, and Optic-v8/v7/lamina drives."""
    cuda_was_init = torch.cuda.is_initialized()
    assert DEFAULT_WEIGHTS_NPZ == Path("results/osu-pinnacle-001/pinnacle_v8_20_30_weights.npz")
    assert DEFAULT_WEIGHTS_NPZ == PINNACLE_V8_WEIGHTS_NPZ
    assert DEFAULT_SHOWCASE_MAPS == (
        ("05_fd_another", "fd_another_v8_pinnacle_manc3d_45s.mp4", "fd_another_v8_pinnacle_preview.png"),
    )

    cfg_v8, kind_v8, badge_v8 = resolve_brain_cfg(DEFAULT_WEIGHTS_NPZ)
    assert kind_v8 == "pinnacle_v8"
    assert cfg_v8 is PINNACLE_V8_CFG
    assert is_optic_v7_cfg(cfg_v8)
    assert is_pinnacle_v8_cfg(cfg_v8)
    assert "Phase 8 Pinnacle" in badge_v8

    cfg_v7, kind_v7, badge_v7 = resolve_brain_cfg(CHALLENGER_V7_WEIGHTS_NPZ)
    assert kind_v7 == "challenger_v7"
    assert cfg_v7 is CHALLENGER_V7_CFG
    assert is_optic_v7_cfg(cfg_v7)
    assert not is_pinnacle_v8_cfg(cfg_v7)
    assert "Phase 7" in badge_v7 and "Optic v7" in badge_v7

    cfg_6b, kind_6b, badge_6b = resolve_brain_cfg(ACCURACY_LIMIT_WEIGHTS_NPZ)
    assert kind_6b == "accuracy_limit"
    assert cfg_6b is ACCURACY_LIMIT_CFG
    assert not is_optic_v7_cfg(cfg_6b)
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

    # Verify Optic-Lobe v7 cache lookup + BoxEye fallback path without CUDA init
    slug, _stars, chart, enc = resolve_map_and_stream("05_fd_another")
    n_f = 5600  # 28.0 s: spans lead-in, taps, and first FREEDOM DiVE LNs
    dn4_slice = np.asarray(enc["dn4"][:n_f], dtype=np.float32)
    t4_slice = np.asarray(enc["tonic4"][:n_f], dtype=np.float32)
    dn4_v8_cached, t4_v8_cached = resolve_optic_drives(
        chart, slug, 28.0, dn4_slice, t4_slice, PINNACLE_V8_CFG, sim_frames=n_f
    )
    assert dn4_v8_cached.shape == (n_f, 4)
    assert t4_v8_cached.shape == (n_f, 4)
    assert np.any(dn4_v8_cached != 0.0)
    assert np.any(t4_v8_cached > 0.0) and np.any(t4_v8_cached < 0.0)
    dn4_v7_cached, t4_v7_cached = resolve_optic_drives(
        chart, slug, 28.0, dn4_slice, t4_slice, CHALLENGER_V7_CFG, sim_frames=n_f
    )
    assert np.allclose(dn4_v8_cached, dn4_v7_cached)
    assert np.allclose(t4_v8_cached, t4_v7_cached)
    dn4_6b_res, t4_6b_res = resolve_optic_drives(
        chart, slug, 28.0, dn4_slice, t4_slice, ACCURACY_LIMIT_CFG, sim_frames=n_f
    )
    assert dn4_6b_res.shape == (n_f, 4)
    assert not np.allclose(t4_v7_cached, t4_6b_res)

    # Verify extract_multistrip_from_chart fallback on uncached synthetic chart
    synth_chart = OsuChart(
        title="Synth",
        artist="Test",
        creator="Test",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(TimingPoint(0.0, 500.0, 4, True),),
        notes=(
            OsuNote(lane=0, key=2, start_ms=600.0, end_ms=600.0, is_ln=False),
            OsuNote(lane=1, key=0, start_ms=800.0, end_ms=1300.0, is_ln=True),
        ),
        duration_ms=1800,
    )
    _, _, _, synth_lead = synth_chart.aligned_targets_and_lns()
    assert synth_lead >= 0
    synth_frames = 500
    synth_dn4 = np.zeros((synth_frames, 4), dtype=np.float32)
    synth_t4 = np.zeros((synth_frames, 4), dtype=np.float32)
    dn4_fb, t4_fb = resolve_optic_drives(
        synth_chart,
        "synth_uncached",
        28.0,
        synth_dn4,
        synth_t4,
        CHALLENGER_V7_CFG,
        sim_frames=synth_frames,
        optic_v7_dir=tmp_path / "missing_v7_cache",
    )
    assert dn4_fb.shape == (synth_frames, 4)
    assert t4_fb.shape == (synth_frames, 4)
    assert np.any(t4_fb > 0.0)
    if not cuda_was_init:
        assert not torch.cuda.is_initialized(), "torch.cuda must remain uninitialized"


def test_manc_3d_replay_renderer_smoke_cpu_only(tmp_path):
    """Render a 2.0 s FREEDOM DiVE clip on CPU with Phase 8 Pinnacle weights + real MP3 audio and zero CUDA init."""
    cuda_was_init = torch.cuda.is_initialized()

    cap = capture_manc_3d_replay("05_fd_another", max_sim_ms=4500)
    assert cap.n_frames > 0
    assert cap.qpos_5ms.shape[0] == cap.n_frames
    assert cap.pressed_5ms.shape == (cap.n_frames, 4)
    assert cap.contact_n_5ms.shape == (cap.n_frames, 4)
    assert cap.dn_rate_hz_5ms.shape == (cap.n_frames, 4)
    assert cap.manc_in_spikes_5ms.shape == (cap.n_frames,)
    assert cap.manc_mn_spikes_5ms.shape == (cap.n_frames,)
    assert "Phase 8 Pinnacle" in cap.brain_badge
    assert "max_combo" in cap.score_full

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

    if not cuda_was_init:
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


def test_p0_11_import_renderer_does_not_poison_cuda_visible_devices():
    """P0-11 regression: importing `manc_3d_replay_renderer` must not set `CUDA_VISIBLE_DEVICES=-1`."""
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, synapses.manc_3d_replay_renderer; print(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "None"


def test_p1_14_long_ln_over_5000ms_visible_and_window_clamped():
    """P1-14 regression: LNs > 5,000 ms (e.g. 6,200 ms) remain visible near their tail and +5 ms sync/windowing work."""
    ln_start = 1000.0
    ln_end = 7200.0  # 6,200 ms LN (> 5,000 ms, exceeding the old 2,680 ms culling limit)
    chart_with_ln = OsuChart(
        title="Long LN Test",
        artist="Pytest",
        creator="Pytest",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(TimingPoint(0.0, 500.0, 4, True),),
        notes=(OsuNote(lane=0, key=2, start_ms=ln_start, end_ms=ln_end, is_ln=True),),
        duration_ms=9000,
    )
    chart_empty = OsuChart(
        title="Long LN Test",
        artist="Pytest",
        creator="Pytest",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(TimingPoint(0.0, 500.0, 4, True),),
        notes=(),
        duration_ms=9000,
    )
    n_frames = 1800  # 9,000 ms
    dn_rate = np.zeros((n_frames, 4), dtype=np.float32)
    # Frame 0 -> t=5 ms (0 Hz), Frame 1 -> t=10 ms (200 Hz), Frame 2 -> t=15 ms (0 Hz)
    dn_rate[1] = [200.0, 0.0, 0.0, 0.0]

    def _make_cap(ch: OsuChart) -> ReplayCapture:
        return ReplayCapture(
            slug="long_ln_test",
            stars=5.0,
            chart=ch,
            scroll_speed=28.0,
            approach_ms=490.0,
            lead_in_ms=0,
            n_frames=n_frames,
            duration_ms=n_frames * 5,
            qpos_5ms=np.zeros((n_frames, 1), dtype=np.float32),
            pressed_5ms=np.zeros((n_frames, 4), dtype=np.int8),
            key_norm_5ms=np.zeros((n_frames, 4), dtype=np.float32),
            contact_n_5ms=np.zeros((n_frames, 4), dtype=np.float32),
            dn_rate_hz_5ms=dn_rate,
            dn_raw_hz_5ms=dn_rate,
            manc_in_spikes_5ms=np.zeros(n_frames, dtype=np.int32),
            manc_mn_spikes_5ms=np.zeros(n_frames, dtype=np.int32),
            downs_per_key=[np.empty(0, dtype=np.float64) for _ in range(4)],
            ups_per_key=[np.empty(0, dtype=np.float64) for _ in range(4)],
            score_full={"combined_lazer_acc": 1.0, "exact_keys": 1.0, "misses": 0},
            j_times_ms=np.empty(0, dtype=np.float64),
            j_lanes=np.empty(0, dtype=np.int8),
            j_codes=np.empty(0, dtype=np.int8),
            j_cum_counts=np.empty((0, 6), dtype=np.int32),
            j_cum_combo=np.empty(0, dtype=np.int32),
            j_cum_acc=np.empty(0, dtype=np.float32),
        )

    cap_ln = _make_cap(chart_with_ln)
    cap_empty = _make_cap(chart_empty)

    fonts = {
        "title_sm": _load_font(17, bold=True),
        "sm_b": _load_font(13, bold=True),
        "xs": _load_font(12, bold=False),
        "xs_b": _load_font(12, bold=True),
        "xxs": _load_font(10, bold=False),
        "xxs_b": _load_font(10, bold=True),
        "mono_b": _load_mono_font(13, bold=True),
        "key_lg": _load_font(22, bold=True),
        "combo": _load_font(40, bold=True),
        "judge": _load_font(24, bold=True),
        "hud_lg": _load_mono_font(22, bold=True),
        "hud_md": _load_mono_font(17, bold=True),
    }
    base_canvas = _build_base_canvas(cap_ln, fonts)
    rgb_3d = np.zeros((MJ_H, RIGHT_W, 3), dtype=np.uint8)
    zeros4 = np.zeros(4, dtype=np.float32)
    zeros4_i8 = np.zeros(4, dtype=np.int8)

    # Render at t_ms = 7,000 ms (6,000 ms after LN start, 200 ms before LN tail!)
    t_check = 7000.0
    im_ln = _render_frame(
        base_canvas,
        rgb_3d,
        cap_ln,
        fonts,
        t_ms=t_check,
        start_ms=0,
        end_ms=9000,
        note_starts_ms=np.array([ln_start], dtype=np.float64),
        note_ends_ms=np.array([ln_end], dtype=np.float64),
        note_lanes=np.array([0], dtype=np.int8),
        note_is_ln=np.array([True], dtype=bool),
        v_px_per_ms=1.0,
        pressed_now=zeros4_i8,
        key_norm_now=zeros4,
        contact_now=zeros4,
    )
    im_empty = _render_frame(
        base_canvas,
        rgb_3d,
        cap_empty,
        fonts,
        t_ms=t_check,
        start_ms=0,
        end_ms=9000,
        note_starts_ms=np.empty(0, dtype=np.float64),
        note_ends_ms=np.empty(0, dtype=np.float64),
        note_lanes=np.empty(0, dtype=np.int8),
        note_is_ln=np.empty(0, dtype=bool),
        v_px_per_ms=1.0,
        pressed_now=zeros4_i8,
        key_norm_now=zeros4,
        contact_now=zeros4,
    )

    arr_ln = np.asarray(im_ln)
    arr_empty = np.asarray(im_empty)
    # Lane 0 highway strip between HW_TOP_Y and HW_JUDGE_Y must visibly contain the LN body & tail
    lane0_ln = arr_ln[HW_TOP_Y:HW_JUDGE_Y, HW_X0 : HW_X0 + LANE_PX]
    lane0_empty = arr_empty[HW_TOP_Y:HW_JUDGE_Y, HW_X0 : HW_X0 + LANE_PX]
    diff_pixels = int(np.sum(np.any(lane0_ln != lane0_empty, axis=-1)))
    assert diff_pixels > 2000, f"Expected > 5,000 ms LN body/tail to be rendered, got {diff_pixels} diff pixels"

    # Verify select_action_packed_window clamps start/end within [0, duration_ms] even on long intros
    late_chart = OsuChart(
        title="Late Intro",
        artist="Pytest",
        creator="Pytest",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(TimingPoint(0.0, 500.0, 4, True),),
        notes=(OsuNote(lane=0, key=2, start_ms=8000.0, end_ms=8000.0, is_ln=False),),
        duration_ms=9000,
    )
    cap_late = _make_cap(late_chart)
    s_win, e_win = select_action_packed_window(cap_late, duration_s=5.0)
    assert 0.0 <= s_win < e_win <= cap_late.duration_ms / 1000.0 + 1e-6
    assert abs((e_win - s_win) - 5.0) < 1e-3

    # Verify +5 ms sync alignment: frame 0 corresponds to t_ms=5 ms (0 Hz), frame 1 to t_ms=10 ms (200 Hz).
    # Before the fix, t_ms=5.0 indexed f_idx=1 (200 Hz) and differed from t_ms=0.0 (f_idx=0, 0 Hz).
    def _render_at(t_val: float) -> np.ndarray:
        im_t = _render_frame(
            base_canvas,
            rgb_3d,
            cap_empty,
            fonts,
            t_ms=t_val,
            start_ms=0,
            end_ms=9000,
            note_starts_ms=np.empty(0, dtype=np.float64),
            note_ends_ms=np.empty(0, dtype=np.float64),
            note_lanes=np.empty(0, dtype=np.int8),
            note_is_ln=np.empty(0, dtype=bool),
            v_px_per_ms=1.0,
            pressed_now=zeros4_i8,
            key_norm_now=zeros4,
            contact_now=zeros4,
        )
        return np.asarray(im_t)[MJ_H + 60 : MJ_H + 134, 420:]

    dn_band_t0 = _render_at(0.0)
    dn_band_t5 = _render_at(5.0)
    dn_band_t10 = _render_at(10.0)
    assert np.array_equal(dn_band_t0, dn_band_t5), "t=5 ms must map to frame 0 (post-step 5 ms), not frame 1"
    assert np.any(dn_band_t5 != dn_band_t10), "t=10 ms must map to frame 1 (200 Hz spike)"
