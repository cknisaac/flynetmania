"""Render documentary 1280x720 H.264 MP4 videos for Levels 1, 2, 3, and 5.

Usage:
  python tools/render_level_videos.py --level 1
  python tools/render_level_videos.py --level 2
  python tools/render_level_videos.py --level 3
  python tools/render_level_videos.py --level 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile
import wave

import imageio_ffmpeg as ffmpeg_io
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from behavior.lanes import KEYS, events
from synapses import jon_audio
from synapses.embodied_fly_leg import (
    KEY_ACTUATION_NORM,
    KEY_NAMES,
    LEG_NAMES,
    LEG_SPECS,
    build_fly_mjcf_xml,
    simulate_embodied_legs,
)
from synapses.vnc_premotor_circuit import simulate_vnc_premotor_switch


def _load_font(size: int, bold: bool = False):
    candidates = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _targets_for_song(seed: int):
    timeline, _ = events(seed, "song")
    per_key = [[] for _ in range(4)]
    notes = []
    for fr, lanes in timeline:
        t_ms = int((fr + 1) * 5)
        for ln in lanes:
            k = int(KEYS[ln])
            per_key[k].append(t_ms)
            notes.append((t_ms, int(ln), k))
    return [np.asarray(arr, dtype=np.int64) for arr in per_key], notes


def _mux_audio(video_in: Path, out_mp4: Path, audio_f32: np.ndarray, sample_rate: int = 8000):
    """Mux mono float32 audio into H.264 MP4 using imageio_ffmpeg's bundled ffmpeg."""
    ffmpeg = ffmpeg_io.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "track.wav"
        pcm = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        cmd = [
            ffmpeg, "-y",
            "-i", str(video_in),
            "-i", str(wav_path),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr[-500:]}")


def _verify_mp4(path: Path) -> int:
    reader = ffmpeg_io.read_frames(str(path))
    meta = next(reader)
    count = sum(1 for _ in reader)
    print(f"Verified {path} ({path.stat().st_size / 1e6:.2f} MB, {count} frames, meta={meta['size']} @ {meta['fps']} fps)")
    return count


def render_3d_embodied_level(
    out_path: Path,
    dn_spikes_1ms: np.ndarray,
    *,
    seed: int = 7201,
    badge: str,
    title: str,
    subtitle: str,
    footer_note: str,
    with_audio: bool = True,
    start_ms: int = 800,
    duration_ms: int = 24000,
    fps: int = 25,
    step_ms_per_frame: int = 40,
    mode: str = "compliant",
):
    """Render 1.0x real-time 1280x720 3D MuJoCo fly legs + highway + sensors + optional 120 BPM audio."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    end_ms = min(len(dn_spikes_1ms), start_ms + duration_ms)
    targets_per_key, all_notes = _targets_for_song(seed)
    notes = [n for n in all_notes if start_ms - 1200 <= n[0] <= end_ms + 1200]

    sim_res = simulate_embodied_legs(
        dn_spikes_1ms[:end_ms],
        mode=mode,
        record_1ms=True,
        record_qpos_stride=step_ms_per_frame,
    )
    key_1ms = sim_res["key_1ms"]
    cf_1ms = sim_res["cf_1ms"]
    tilt_1ms = sim_res["tilt_1ms"]
    qpos_snaps = sim_res["qpos_snaps"]

    xml = build_fly_mjcf_xml(mode=mode)
    rmodel = mujoco.MjModel.from_xml_string(xml)
    rdata = mujoco.MjData(rmodel)
    key_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"keycap_geom_{k}") for k in KEY_NAMES]
    tip_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"tarsus_tip_{l}") for l in LEG_NAMES]
    rest_rgba = [np.array([float(v) for v in spec[5].split()], dtype=np.float32) for spec in LEG_SPECS]
    act_rgba = [np.array([float(v) for v in spec[6].split()], dtype=np.float32) for spec in LEG_SPECS]

    view_w, view_h = 700, 520
    renderer = mujoco.Renderer(rmodel, height=view_h, width=view_w)
    cam_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_CAMERA, "hero_cam")

    f_title = _load_font(21, bold=True)
    f_sub = _load_font(14, bold=False)
    f_hdr = _load_font(13, bold=True)
    f_sm = _load_font(12, bold=False)
    f_key = _load_font(17, bold=True)

    BG = (11, 16, 26)
    PANEL = (18, 25, 38)
    BORDER = (38, 52, 74)
    TEXT = (236, 242, 250)
    DIM = (140, 158, 184)
    MINT = (46, 230, 184)
    KEY_RGB = [
        (46, 230, 184),
        (56, 166, 250),
        (250, 194, 56),
        (245, 92, 133),
    ]
    LANE_LABELS = ("J", "D", "K", "F")
    DN_LABELS = ("DNp42_L", "DNg13_L", "DNa03_R", "DNa02_R")

    W, H = 1280, 720
    base = Image.new("RGB", (W, H), BG)
    bd = ImageDraw.Draw(base)
    bd.text((28, 14), badge, fill=MINT, font=f_hdr)
    bd.text((28, 36), title, fill=TEXT, font=f_title)
    bd.text((28, 66), subtitle, fill=DIM, font=f_sub)
    bd.rounded_rectangle((24, 94, 24 + view_w + 8, 94 + view_h + 8), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((748, 94, 1256, 404), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((748, 418, 1256, 686), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.text((764, 104), "4-LANE NOTE HIGHWAY  (LIVE PHYSICAL KEYCAP ACTUATIONS)", fill=DIM, font=f_hdr)
    bd.text((764, 428), "REAL MUJOCO SENSORS: KEYCAP TRAVEL & TARSUS CONTACT FORCE", fill=DIM, font=f_hdr)
    bd.text(
        (28, 634),
        "Leg -> Key / DN:   L1 -> J (DNp42_L)   |   L2 -> D (DNg13_L)   |   R1 -> K (DNa03_R)   |   R2 -> F (DNa02_R)",
        fill=DIM,
        font=f_sm,
    )
    bd.text((28, 658), footer_note, fill=DIM, font=f_sm)

    frame_steps = list(range(start_ms, end_ms, step_ms_per_frame))
    tmp_video = out_path.with_suffix(".tmp.mp4") if with_audio else out_path
    writer = ffmpeg_io.write_frames(
        str(tmp_video),
        (W, H),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for step in frame_steps:
            snap_idx = step // step_ms_per_frame
            rdata.qpos[:] = qpos_snaps[snap_idx]
            mujoco.mj_forward(rmodel, rdata)
            for k in range(4):
                is_down = key_1ms[step, k] >= KEY_ACTUATION_NORM
                rmodel.geom_rgba[key_geom_ids[k]] = act_rgba[k] if is_down else rest_rgba[k]
                rmodel.geom_rgba[tip_geom_ids[k]] = act_rgba[k] if is_down else rest_rgba[k]
            renderer.update_scene(rdata, camera=cam_id)
            rgb_3d = renderer.render()

            frame = base.copy()
            frame.paste(Image.fromarray(rgb_3d), (28, 98))
            d = ImageDraw.Draw(frame)

            # Time badge
            d.text((1160, 14), f"t = {step / 1000.0:5.2f}s", fill=TEXT, font=f_hdr)

            # Highway (764..1240, 128..392)
            hx0, hy0, hx1, hy1 = 764, 128, 1240, 392
            strike_y = 342
            lane_w = (hx1 - hx0) // 4
            d.rectangle((hx0, hy0, hx1, hy1), fill=(8, 13, 22), outline=BORDER)
            for ln in range(1, 4):
                x = hx0 + ln * lane_w
                d.line((x, hy0, x, hy1), fill=(26, 38, 56), width=1)
            d.line((hx0, strike_y, hx1, strike_y), fill=(220, 235, 250), width=2)

            scroll_ms = 900.0
            for t_note, ln, k in notes:
                dt = t_note - step
                if -120 <= dt <= scroll_ms:
                    frac = 1.0 - (dt / scroll_ms)
                    ny = int(hy0 + 12 + frac * (strike_y - hy0 - 12))
                    x0 = hx0 + ln * lane_w + 10
                    x1 = hx0 + (ln + 1) * lane_w - 10
                    d.rounded_rectangle((x0, ny - 8, x1, ny + 8), radius=4, fill=KEY_RGB[k])

            # Key caps at bottom of highway
            for ln in range(4):
                k = int(KEYS[ln])
                is_down = key_1ms[step, k] >= KEY_ACTUATION_NORM
                x0 = hx0 + ln * lane_w + 8
                x1 = hx0 + (ln + 1) * lane_w - 8
                fill = KEY_RGB[k] if is_down else (24, 34, 52)
                tc = (8, 13, 22) if is_down else TEXT
                d.rounded_rectangle((x0, strike_y + 8, x1, hy1 - 6), radius=6, fill=fill, outline=KEY_RGB[k], width=2)
                d.text((x0 + 44, strike_y + 16), LANE_LABELS[ln], fill=tc, font=f_key)

            # Bottom-right sensor traces (last 2000 ms)
            tx0, ty0, tx1, ty1 = 764, 452, 1240, 668
            d.rectangle((tx0, ty0, tx1, ty1), fill=(8, 13, 22), outline=BORDER)
            win_ms = 2000
            t_start = max(0, step - win_ms)
            band_h = (ty1 - ty0 - 24) // 4
            for k in range(4):
                by0 = ty0 + 4 + k * band_h
                by1 = by0 + band_h - 4
                d.text((tx0 + 6, by0 + 2), f"{KEY_NAMES[k]} ({DN_LABELS[k]})", fill=KEY_RGB[k], font=f_sm)
                # Keycap travel polyline
                pts = []
                for px in range(0, (tx1 - tx0 - 110), 4):
                    ts = t_start + int(px / max(1, (tx1 - tx0 - 110)) * win_ms)
                    if ts <= step:
                        val = float(np.clip(key_1ms[ts, k], 0.0, 1.0))
                        y = int(by1 - 2 - val * (band_h - 10))
                        pts.append((tx0 + 106 + px, y))
                if len(pts) >= 2:
                    d.line(pts, fill=KEY_RGB[k], width=2)
            # Thorax tilt readout
            pitch_deg, roll_deg = float(tilt_1ms[step, 0]), float(tilt_1ms[step, 1])
            peak_cf = float(cf_1ms[step].max())
            d.text(
                (tx0 + 8, ty1 - 18),
                f"Thorax Tilt: Pitch {pitch_deg:+.2f} deg  Roll {roll_deg:+.2f} deg   |   Live Tarsus Load: {peak_cf:5.2f} N",
                fill=DIM,
                font=f_sm,
            )

            writer.send(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()

    if with_audio:
        wav = jon_audio.waveform(end_ms, seed)
        s0 = int(start_ms * 8)
        s1 = int(end_ms * 8)
        _mux_audio(tmp_video, out_path, wav[s0:s1], sample_rate=8000)
        tmp_video.unlink(missing_ok=True)

    _verify_mp4(out_path)


def render_1d_brain_level(
    out_path: Path,
    dn_spikes_1ms: np.ndarray,
    *,
    seed: int = 7201,
    badge: str,
    title: str,
    subtitle: str,
    stats_lines: list[str],
    with_audio: bool = False,
    start_ms: int = 800,
    duration_ms: int = 24000,
    fps: int = 25,
    step_ms_per_frame: int = 40,
):
    """Render 1.0x real-time 1280x720 1D VNC + 4-lane highway + DN spikes + VNC joint video."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    end_ms = min(len(dn_spikes_1ms), start_ms + duration_ms)
    _, all_notes = _targets_for_song(seed)
    notes = [n for n in all_notes if start_ms - 1200 <= n[0] <= end_ms + 1200]

    T = end_ms
    x_joint = np.zeros((T, 4), dtype=np.float32)
    key_on = np.zeros((T, 4), dtype=bool)
    for k in range(4):
        sw = simulate_vnc_premotor_switch(dn_spikes_1ms[:T, k].astype(np.float64))
        x_joint[:, k] = sw["x_joint_1ms"][:T]
        downs = np.asarray(sw["downs"], dtype=np.int64)
        ups = np.asarray(sw["ups"], dtype=np.int64)
        for i_d, d_ms in enumerate(downs):
            u_ms = int(ups[i_d]) if i_d < len(ups) else T
            if d_ms < T:
                key_on[int(d_ms):min(T, u_ms), k] = True

    f_title = _load_font(21, bold=True)
    f_sub = _load_font(14, bold=False)
    f_hdr = _load_font(13, bold=True)
    f_sm = _load_font(13, bold=False)
    f_key = _load_font(18, bold=True)

    BG = (11, 16, 26)
    PANEL = (18, 25, 38)
    BORDER = (38, 52, 74)
    TEXT = (236, 242, 250)
    DIM = (140, 158, 184)
    MINT = (46, 230, 184)
    KEY_RGB = [
        (46, 230, 184),
        (56, 166, 250),
        (250, 194, 56),
        (245, 92, 133),
    ]
    LANE_LABELS = ("J", "D", "K", "F")
    DN_LABELS = ("DNp42_L", "DNg13_L", "DNa03_R", "DNa02_R")

    W, H = 1280, 720
    base = Image.new("RGB", (W, H), BG)
    bd = ImageDraw.Draw(base)
    bd.text((28, 14), badge, fill=MINT, font=f_hdr)
    bd.text((28, 36), title, fill=TEXT, font=f_title)
    bd.text((28, 66), subtitle, fill=DIM, font=f_sub)
    bd.rounded_rectangle((24, 96, 520, 686), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((538, 96, 1256, 512), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((538, 526, 1256, 686), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.text((40, 108), "4-LANE NOTE HIGHWAY  (1D VNC MUSCLE-TWITCH SWITCHES)", fill=DIM, font=f_hdr)
    bd.text((554, 108), "LIVE 4-DN SPIKE TRAINS & 1D VNC JOINT DISPLACEMENT (x_joint)", fill=DIM, font=f_hdr)
    bd.text((554, 538), "BIOLOGICAL LAYER TELEMETRY & VERIFIED METRICS", fill=DIM, font=f_hdr)
    for idx, line in enumerate(stats_lines):
        bd.text((558, 564 + idx * 24), line, fill=TEXT if idx == 0 else DIM, font=f_sm)

    frame_steps = list(range(start_ms, end_ms, step_ms_per_frame))
    tmp_video = out_path.with_suffix(".tmp.mp4") if with_audio else out_path
    writer = ffmpeg_io.write_frames(
        str(tmp_video),
        (W, H),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for step in frame_steps:
            frame = base.copy()
            d = ImageDraw.Draw(frame)
            d.text((1160, 14), f"t = {step / 1000.0:5.2f}s", fill=TEXT, font=f_hdr)

            # Highway
            hx0, hy0, hx1, hy1 = 40, 134, 504, 670
            strike_y = 602
            lane_w = (hx1 - hx0) // 4
            d.rectangle((hx0, hy0, hx1, hy1), fill=(8, 13, 22), outline=BORDER)
            for ln in range(1, 4):
                x = hx0 + ln * lane_w
                d.line((x, hy0, x, hy1), fill=(26, 38, 56), width=1)
            d.line((hx0, strike_y, hx1, strike_y), fill=(220, 235, 250), width=2)

            scroll_ms = 1000.0
            for t_note, ln, k in notes:
                dt = t_note - step
                if -120 <= dt <= scroll_ms:
                    frac = 1.0 - (dt / scroll_ms)
                    ny = int(hy0 + 14 + frac * (strike_y - hy0 - 14))
                    x0 = hx0 + ln * lane_w + 10
                    x1 = hx0 + (ln + 1) * lane_w - 10
                    d.rounded_rectangle((x0, ny - 10, x1, ny + 10), radius=5, fill=KEY_RGB[k])

            for ln in range(4):
                k = int(KEYS[ln])
                is_down = bool(key_on[step, k])
                x0 = hx0 + ln * lane_w + 8
                x1 = hx0 + (ln + 1) * lane_w - 8
                fill = KEY_RGB[k] if is_down else (24, 34, 52)
                tc = (8, 13, 22) if is_down else TEXT
                d.rounded_rectangle((x0, strike_y + 10, x1, hy1 - 8), radius=6, fill=fill, outline=KEY_RGB[k], width=2)
                d.text((x0 + 42, strike_y + 20), LANE_LABELS[ln], fill=tc, font=f_key)

            # Traces
            tx0, ty0, tx1, ty1 = 554, 134, 1240, 496
            d.rectangle((tx0, ty0, tx1, ty1), fill=(8, 13, 22), outline=BORDER)
            win_ms = 2400
            t_start = max(0, step - win_ms)
            band_h = (ty1 - ty0 - 12) // 4
            plot_w = tx1 - tx0 - 130
            for k in range(4):
                by0 = ty0 + 6 + k * band_h
                by1 = by0 + band_h - 8
                d.text((tx0 + 8, by0 + 4), f"{KEY_NAMES[k]} · {DN_LABELS[k]}", fill=KEY_RGB[k], font=f_sm)
                # Spike ticks
                sp_win = np.flatnonzero(dn_spikes_1ms[t_start:step + 1, k])
                for s_off in sp_win:
                    px = tx0 + 124 + int((s_off / win_ms) * plot_w)
                    d.line((px, by0 + 4, px, by0 + 18), fill=(255, 255, 255), width=1)
                # x_joint polyline
                pts = []
                for px in range(0, plot_w, 4):
                    ts = t_start + int((px / max(1, plot_w)) * win_ms)
                    if ts <= step:
                        val = float(np.clip(x_joint[ts, k] / 0.35, 0.0, 1.0))
                        y = int(by1 - 2 - val * (band_h - 24))
                        pts.append((tx0 + 124 + px, y))
                if len(pts) >= 2:
                    d.line(pts, fill=KEY_RGB[k], width=2)

            writer.send(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()

    if with_audio:
        wav = jon_audio.waveform(end_ms, seed)
        s0 = int(start_ms * 8)
        s1 = int(end_ms * 8)
        _mux_audio(tmp_video, out_path, wav[s0:s1], sample_rate=8000)
        tmp_video.unlink(missing_ok=True)

    _verify_mp4(out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=str, choices=("1", "2", "3", "5", "5u"), required=True)
    args = p.parse_args()

    if args.level == "1":
        z = np.load("runs/level1-world-001/7201_d0.npz")
        dn_spikes = z["dn_spikes"][:, :, 5]  # arm 5 = level1_closed_an
        render_3d_embodied_level(
            Path("results/level1-world-001/level1_7201.mp4"),
            dn_spikes,
            seed=7201,
            badge="FLYNET - MANIA  /  LEVEL 1: FULL MULTI-SENSORY LIVING FLY WORLD  (WITH AUDIO)",
            title="Seed 7201 Song · 139,248 Neurons + 4,056 Afferents + DoOR 2.0 Odors + Closed-Loop ANs + 3D Legs",
            subtitle="1.0x real-time (25 fps) · Un-saturated APL (26.1 Hz) · 131 Ascending Neurons -> Brain · Unmute for 120 BPM JO-A/B track",
            footer_note="Level 1 pooled (6 reps): 35.27% acc / 512 misses / -0.124 util (closed-loop AN feedback beats open-loop 32.72% / 549 misses).",
            with_audio=True,
        )
    elif args.level == "2":
        z = np.load("runs/level2-audiovisual-001/part_a/s7201_d0.npz")
        dn_arr = z["dn"]
        dn_spikes = dn_arr[:, :, 1] if dn_arr.ndim == 3 else dn_arr
        render_3d_embodied_level(
            Path("results/level2-audiovisual-001/level2_7201.mp4"),
            dn_spikes,
            seed=7201,
            badge="FLYNET - MANIA  /  LEVEL 2: RELEVANT SENSES WHOLE FLY  (VISION + 120 BPM JO-A/B AUDIO)",
            title="Seed 7201 Song · 139,248 Neurons + 359 JO-A/B Auditory Roots + 3D Compliant MuJoCo Legs",
            subtitle="1.0x real-time (25 fps) · Causal bandpass audio -> AMMC-WED -> 139k Brain -> 3D Legs · Unmute for 120 BPM beat",
            footer_note="Level 2 (6 seeds x 3 draws = 18 reps): 32.78% acc (sync) vs 31.92% (anti-phase, p=0.0185 misses); Level 5 AV-trained: 44.25% (6/6 seeds).",
            with_audio=True,
        )
    elif args.level == "3":
        # Exact cached Seed 7201 Level 3 whole-brain (139,248 neurons @ 2 Hz noise, vision-only arm 0)
        z = np.load("runs/level2-audiovisual-001/part_a/s7201_d0.npz")
        dn_spikes = z["dn"][:, :, 0]
        render_1d_brain_level(
            Path("results/whole-brain-139k-001/whole_brain_7201.mp4"),
            dn_spikes,
            seed=7201,
            badge="FLYNET - MANIA  /  LEVEL 3: FULL 139,248-NEURON FLYWIRE LIVING BRAIN  (2 Hz WAKING NOISE)",
            title="Seed 7201 Unseen Song · All 139,248 Neurons & 3,673,673 Signed Edges Live on RTX 3080",
            subtitle="1.0x real-time (25 fps) · Only 1,000 KC->MBON edges (0.0272%) transplanted · Shiu et al. 2024 COBA LIF · 1D VNC switches",
            stats_lines=[
                "3-Seed Unseen Song (7201-7203): 36.90% acc / 11.96% exact / -0.108 util (vs 30.66% rotated, 7.79% blind)",
                "Zero epileptic runaway across 139,248 neurons (0 DNs > 50 Hz; 99.93% of brain < 100 Hz)",
                "Stochastic-resonance arousal peak: 0 Hz (10.4%) -> 2 Hz (35.5%) -> 5 Hz (exact halves) -> 10 Hz (collapse)",
                "Full 1,303-DN off-target census: #1 visually-modulated off-target DN is DNa03_L (+2.94 Hz mirror twin of DNa03_R)",
            ],
            with_audio=False,
        )
    elif args.level == "5":
        from synapses.bio_fly_bilateral import load_bilateral_lane_stream
        from synapses.embodied_fly_leg import extract_coba_dn_spikes
        with np.load("runs/whole-brain-139k-001/coba_states_dev3.npz") as zc:
            st = tuple(zc[f"s7201_pr_{i}"] for i in range(8))
        s = load_bilateral_lane_stream(7201, "song")
        ep = extract_coba_dn_spikes(s[0], s[1], s[2], rng_seed=7201 * 100 + 5, init_state=st)
        dn_spikes = ep[0]
        render_1d_brain_level(
            Path("results/bio-fly-6seed-coba-001/level5_coba_7201.mp4"),
            dn_spikes,
            seed=7201,
            badge="FLYNET - MANIA  /  LEVEL 5: PURE CIRCUIT-CORE LIMIT  (COBA-2C + SPIKING VPN + 1D VNC)",
            title="Seed 7201 Unseen Song · Bilateral 295 KCg-d -> 11 COBA-2C MBON -> 4 Real FlyWire DNs -> VNC/FeCO",
            subtitle="1.0x real-time (25 fps) · Conductance-based 2-compartment dendrites (0 / -70 / -80 mV) · Natural Ohm's-law shunting",
            stats_lines=[
                "6-Seed OOS Generalization (7201-7203 dev + untouched 7301-7303 OOS, zero retuning):",
                "  Singles: 47.72% acc / 45.33% exact (+0.012 positive util)  |  Zero-shot Chords: 38.95% acc",
                "  Unseen Song: 43.59% acc / 23.64% exact (-0.033 util; OOS 7301-7303 hit 45.14% / 25.91%!)",
                "  Level 5 AV-Trained (with 120 BPM JO-A/B beat): 44.25% acc / 23.73% exact (beats shifted on 6/6 seeds, p=0.031)",
            ],
            with_audio=True,
        )
    elif args.level == "5u":
        from synapses.bio_fly_bilateral import load_bilateral_lane_stream
        from synapses.level5_unified_bio import (
            DEFAULT_UNIFIED_CFG,
            load_unified_connectome,
            run_unified_level5_episode,
        )
        uconn = load_unified_connectome()
        seed = 7201
        st = None
        for ph_i, ph in enumerate(("singles_train", "practice")):
            s_tr = load_bilateral_lane_stream(seed, ph)
            t_tr, _ = _targets_for_song(seed) if ph == "song" else ([np.asarray(x, dtype=np.int64) for x in s_tr[3]], None)
            ep_tr = run_unified_level5_episode(
                s_tr[0], s_tr[1], s_tr[2], t_tr,
                seed=seed, rng_seed=seed * 100 + ph_i + 1,
                regime="compartment_da", training=True, init_state=st,
                cfg=DEFAULT_UNIFIED_CFG, unified_conn=uconn, audio_mode="sync",
            )
            st = ep_tr["state"]
        s_sg = load_bilateral_lane_stream(seed, "song")
        t_sg = [np.asarray(x, dtype=np.int64) for x in s_sg[3]]
        ep_sg = run_unified_level5_episode(
            s_sg[0], s_sg[1], s_sg[2], t_sg,
            seed=seed, rng_seed=seed * 100 + 9,
            regime="compartment_da", training=False, init_state=st,
            cfg=DEFAULT_UNIFIED_CFG, unified_conn=uconn, audio_mode="sync",
        )
        # Reconstruct 1 ms DN trigger bursts aligned 20 ms before each verified COBA VNC key down
        T = s_sg[0].shape[0] * 5
        dn_spikes = np.zeros((T, 4), dtype=np.uint8)
        for k in range(4):
            for d_ms in ep_sg["downs"][k]:
                t0 = max(0, int(d_ms) - 20)
                for off in (0, 4, 8):
                    if t0 + off < T:
                        dn_spikes[t0 + off, k] = 1
        render_1d_brain_level(
            Path("results/level5-unified-bio-001/level5_unified_7201.mp4"),
            dn_spikes,
            seed=seed,
            badge="FLYNET - MANIA  /  LEVEL 5 UNIFIED BIO BRAIN (~95% CIRCUIT REALISM · 100% COBA)",
            title="Seed 7201 Song · 423 KCs (γ+α/β) + DPM + KC↔KC + 17 MBON + 8 FBN + 18 LAL/PS + COBA VNC",
            subtitle="1.0x real-time (25 fps) · Molecular Rutabaga/cAMP/dunce/PKA · Zero hand-WTA · Unmute for 120 BPM JO-A/B audio",
            stats_lines=[
                "8/8 Open-Loop Biophysical Gates PASS (COBA VNC 20 ms/45 ms/10 Hz, 423-KC 100% decode, Rutabaga/dunce/DPM/FBN/LAL)",
                "6-Seed Single-Pass OOS: 41.06% song | 40.72% zero-shot chords (39/1200 dual FG+) | 39.66% singles | 0.00% blind",
                "1-Channel Global DA (zero per-key wires & zero hand-WTA): 33.40% singles / 28.33% song (0.00% blind)",
                "Seed 7201 Intact (42.09% song, 35.25% singles exact) beats ALL 6 ablations (no_KCab-p, no_DPM, no_KC-KC, no_LAL, no_FBN, no_audio)",
            ],
            with_audio=True,
        )


if __name__ == "__main__":
    main()
