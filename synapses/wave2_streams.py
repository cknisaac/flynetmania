"""Wave 2 sensory adapters. Inputs are rendered pixel strips and acoustic PCM.

Judgment targets and world generation remain outside this module. Audio delay
uses zero padding so that the shifted control never wraps future sound.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import numpy as np
import torch

from .arista_audition import SAMPLE_RATE, transduce_audio_arista, synthesize_chart_pcm
from .coba_optic_v2 import compute_coba_optic_v2_streams, N_COBA_OPTIC_V2_CELLS as N_COBA_OPTIC_CELLS
from .complete_cns_pinnacle import Pinnacle139kBrain, PINNACLE_G_DN_VEC, _causal_onset_filter
from .osu_pinnacle import PINNACLE_V8_CFG
from .osu_mania_fly_arena import OsuChart
from .osu_optic_lobe_v7 import load_cached_optic_v7_stream

SCROLL_SPEED = 28.0


def delay_audio(pcm: np.ndarray, delay_ms: int = 187, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Delay mono PCM without wrapping the end of the recording."""
    x = np.asarray(pcm)
    if x.ndim != 1 or delay_ms < 0 or int(delay_ms) != delay_ms or sample_rate % 1000:
        raise ValueError("Expected mono PCM, nonnegative integer delay and whole samples per ms")
    n = min(len(x), int(delay_ms) * (sample_rate // 1000))
    y = np.zeros_like(x)
    y[n:] = x[:len(x) - n]
    return y


@lru_cache(maxsize=64)
def _probe_audio_start_time_s_cached(path_str: str, ffmpeg_exe: str) -> float:
    """Probe container `start_time` in seconds via ffprobe or ffmpeg, returning 0.0 on failure."""
    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe is None and ffmpeg_exe:
        cand = Path(ffmpeg_exe).with_name("ffprobe" + Path(ffmpeg_exe).suffix)
        if cand.is_file():
            ffprobe_exe = str(cand)

    if ffprobe_exe is not None:
        try:
            proc = subprocess.run(
                [
                    ffprobe_exe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    path_str,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                val = float(proc.stdout.strip())
                if math.isfinite(val) and val > 0.0:
                    return val
        except (OSError, ValueError):
            pass

    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [ffmpeg_exe, "-i", path_str],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            m = re.search(r"start:\s*([0-9.+-]+)", proc.stderr or "")
            if m:
                val = float(m.group(1))
                if math.isfinite(val) and val > 0.0:
                    return val
        except (OSError, ValueError):
            pass

    return 0.0


def probe_audio_start_time_s(path: str | Path, *, ffmpeg_exe: str | None = None) -> float:
    """Return container `start_time` (seconds, >= 0.0) for priming-lag compensation."""
    if ffmpeg_exe is None:
        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = ""
    return _probe_audio_start_time_s_cached(str(Path(path)), str(ffmpeg_exe or ""))


def parse_osu_audio_lead_in_ms(chart: Any) -> int:
    """Parse `[General] AudioLeadIn` (ms) from `chart` or its `.osu` source file."""
    direct = getattr(chart, "audio_lead_in_ms", None)
    if direct is not None:
        try:
            return max(0, int(round(float(direct))))
        except (TypeError, ValueError):
            return 0
    src = getattr(chart, "source_path", None)
    if not src:
        return 0
    src_path = Path(src)
    if not src_path.is_file():
        return 0
    section = ""
    for raw_line in src_path.read_text(encoding="utf8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "General" and line.lower().startswith("audioleadin:"):
            try:
                return max(0, int(round(float(line.split(":", 1)[1].strip()))))
            except ValueError:
                return 0
    return 0


def load_wave2_song_pcm(chart, slug: str, n_ms: int, lead_in_ms: int, *, return_meta: bool = False):
    """Decode the actual song and strip MP3 container priming offset so sample 0 aligns to chart t=0.

    Missing audio raises instead of silently synthesizing.
    """
    import imageio_ffmpeg
    from .fly_vs_human_match import _find_extracted_chart_audio

    path = _find_extracted_chart_audio(chart, slug=slug)
    if path is None:
        raise FileNotFoundError(f"No extracted song audio for {slug}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    start_time_s = probe_audio_start_time_s(path, ffmpeg_exe=ffmpeg_exe)
    audio_lead_in_ms = parse_osu_audio_lead_in_ms(chart)
    trim_samples = max(0, int(round(start_time_s * SAMPLE_RATE)))

    proc = subprocess.run(
        [ffmpeg_exe, "-v", "error", "-i", str(path),
         "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    if trim_samples > 0:
        raw = raw[trim_samples:]

    out = np.zeros(max(0, int(n_ms)) * (SAMPLE_RATE // 1000), dtype=np.float32)
    # In osu! charts, AudioLeadIn precedes chart t=0 while HitObjects/TimingPoints
    # remain anchored to audio t=0; visual lead_in_ms already shifts chart t=0 to t_sim=lead_in_ms.
    offset = max(0, int(lead_in_ms)) * (SAMPLE_RATE // 1000)
    count = min(len(raw), max(0, len(out) - offset))
    if count > 0:
        out[offset:offset + count] = raw[:count]

    if return_meta:
        meta = {
            "start_time_ms": round(start_time_s * 1000.0, 3),
            "priming_trimmed_samples": int(trim_samples),
            "audio_lead_in_ms": int(audio_lead_in_ms),
        }
        return out, str(path), meta
    return out, str(path)


def _claim_blind_evaluation(marker: Path):
    """Claim a final evaluation before opening any blind chart or stream.

    The marker remains after failures so a partial attempt is recorded.
    """
    with Path(marker).open("x", encoding="utf-8") as handle:
        handle.write("Final blind evaluation started.\n")


def prepare_wave2_inputs(cns, w_sh_norm, slug: str, seed: int, max_frames=None,
                         *, audio_mode="sync", final_blind_marker: Path | None = None,
                         scroll_speed: float = SCROLL_SPEED):
    """Prepare an easy or boss episode using cached screen pixels and actual song."""
    spd = float(scroll_speed)
    if not math.isfinite(spd) or spd <= 0.0:
        raise ValueError(f"scroll_speed must be positive, got {scroll_speed}")
    if audio_mode not in ("sync", "shifted187ms", "muted"):
        raise ValueError("Unknown audio mode")
    if slug == "unseen_human_pick":
        if final_blind_marker is None or max_frames is not None:
            raise ValueError("Blind map requires a separately controlled final evaluation")
        if abs(spd - SCROLL_SPEED) > 1e-6:
            raise ValueError(f"Blind map requires scroll_speed={SCROLL_SPEED}, got {scroll_speed}")
        _claim_blind_evaluation(final_blind_marker)
    elif final_blind_marker is not None:
        raise ValueError("Final blind marker is only valid for the blind map")
    from .complete_cns_osu_benchmark import MAP_INFO, POOL_DIR, load_osu_chart_and_cached_s28
    from .complete_cns_boss_gauntlet import CHARTS_DIR, STREAMS_DIR, OPTIC_DIR, EXECUTION_ORDER
    from .osu_mania_fly_arena import parse_osu_4k
    from .osu_user_pool_multispeed import load_cached_speed_stream

    strips = None
    if slug in EXECUTION_ORDER:
        chart = parse_osu_4k(CHARTS_DIR / f"{slug}.osu")
        enc = load_cached_speed_stream(chart, slug, spd, streams_dir=STREAMS_DIR, verify_sha=False)
        strips = load_cached_optic_v7_stream(chart, slug, spd, cache_dir=OPTIC_DIR, verify_sha=False)
    elif slug == "unseen_human_pick" or (abs(spd - 28.0) < 1e-6 and slug in MAP_INFO):
        _, chart, enc = load_osu_chart_and_cached_s28(slug)
    else:
        if slug in MAP_INFO:
            fname, _ = MAP_INFO[slug]
            chart_path = POOL_DIR / fname
        else:
            if Path(slug).name != slug:
                raise ValueError(f"Invalid osu slug: {slug!r}")
            chart_path = Path("runs/osu-user-maps/charts") / f"{slug}.osu"
        if not chart_path.is_file():
            raise FileNotFoundError(f"Missing osu chart for {slug!r}: {chart_path}")
        chart = parse_osu_4k(chart_path)
        s_tag = int(round(spd))
        streams_dir = Path("runs/osu-user-maps") / f"streams_s{s_tag}"
        if not (streams_dir / f"{slug}_s{s_tag}.json").is_file():
            interp_dir = Path("runs/osu-user-maps/streams_eval_interp")
            if (interp_dir / f"{slug}_s{s_tag}.json").is_file():
                streams_dir = interp_dir
        enc = load_cached_speed_stream(
            chart, slug, spd, streams_dir=streams_dir, verify_sha=False
        )
    visual = _prepare_visual(cns.brain_anatomy, w_sh_norm, cns.brain, slug, chart, enc,
                             max_frames=max_frames, strips=strips, scroll_speed=spd)
    n_ms = visual["n_frames"] * 5
    # Visual frame f renders at t_f = 5*(f+1) ms; advance audio by 5 ms so audio_spikes[5*f:5*f+5]
    # aligns to visual frame-end t_f = 5*(f+1) instead of [5*f, 5*f+5).
    frame_skew_shift_ms = 5
    if n_ms == 0:
        source = "synthetic_percussion" if slug == "unseen_human_pick" else "empty"
        spikes = np.zeros((0, 359), dtype=bool)
        stats: dict[str, Any] = {}
        return dict(visual, chart=chart, audio_spikes=spikes, audio_stats=stats, audio_source=source)

    n_ms_raw = n_ms + frame_skew_shift_ms
    audio_meta: dict[str, Any] = {
        "start_time_ms": 0.0,
        "priming_trimmed_samples": 0,
        "audio_lead_in_ms": parse_osu_audio_lead_in_ms(chart),
        "frame_skew_shift_ms": frame_skew_shift_ms,
    }
    if slug == "unseen_human_pick":
        # The arena generator writes virtual.wav. Render the backing track on
        # the game side. Only the resulting waveform enters the ear.
        pcm = synthesize_chart_pcm(chart, n_ms_raw, lead_in_ms=visual["lead_in_ms"], seed=seed)
        source = "synthetic_percussion"
    else:
        pcm, source, song_meta = load_wave2_song_pcm(
            chart, slug, n_ms_raw, visual["lead_in_ms"], return_meta=True
        )
        audio_meta.update(song_meta)
    if audio_mode == "muted":
        spikes = np.zeros((n_ms, 359), dtype=bool)
        stats = {}
    else:
        if audio_mode == "shifted187ms":
            pcm = delay_audio(pcm)
        elif audio_mode != "sync":
            raise ValueError("Unknown audio mode")
        jo = transduce_audio_arista(pcm, seed=seed)
        spikes = jo["spikes"][frame_skew_shift_ms : frame_skew_shift_ms + n_ms]
        stats = dict(jo["telemetry"])
        stats["n_ms"] = int(n_ms)
        stats.update(audio_meta)
    return dict(visual, chart=chart, audio_spikes=spikes, audio_stats=stats, audio_source=source)


def _prepare_visual(
    anatomy: dict,
    w_sh_norm: np.ndarray,
    brain_obj: Pinnacle139kBrain,
    slug: str,
    chart: OsuChart,
    enc: dict,
    *,
    coba_cfg: dict[str, Any] | None = None,
    max_frames: int | None = None,
    strips: dict | None = None,
    scroll_speed: float = SCROLL_SPEED,
) -> dict[str, Any]:
    """Run the 281-cell COBA optic lobe on four rendered pixel strips.

    ZERO abstract `v7` filter code is invoked: `load_cached_optic_v7_stream` only loads the
    cached raw `BoxEye` 4-strip pixel projections `(s_hit, s_pre, s_mid, s_hi)`, which drive
    the 1 ms photoreceptor, lamina, medulla, T4/T5 and projection circuits.
    """
    kl_raw = np.asarray(enc["kc_l"], dtype=np.float32)
    kr_raw = np.asarray(enc["kc_r"], dtype=np.float32)
    n_frames = len(kl_raw) if max_frames is None else max(0, min(len(kl_raw), int(max_frames)))
    lead_in_ms = int(enc.get("lead_in_ms", 0))

    if n_frames == 0:
        return dict(
            n_frames=0,
            n_ms=0,
            vis_gpu=torch.zeros((0, brain_obj.n_vis), dtype=torch.float32, device=brain_obj.device),
            tonic4_signed=np.zeros((0, 4), dtype=np.float32),
            lead_in_ms=lead_in_ms,
            coba_optic_summary=dict(
                n_coba_cells=int(N_COBA_OPTIC_CELLS),
                v_min_mv=-60.0,
                v_max_mv=-55.0,
                r_max_mv=-60.0,
                r_hist_peak=0.0,
                l1_min_mv=-55.0,
                mi1_max_mv=-60.0,
                lc10_max_mv=-60.0,
                tm1_max_mv=-60.0,
                v_vs_median_px_ms=0.0,
                v_vs_median_mv=0.0,
            ),
        )

    raw_strips = strips if strips is not None else load_cached_optic_v7_stream(chart, slug, float(scroll_speed), verify_sha=False)
    coba = compute_coba_optic_v2_streams(
        enc["dn4"][:n_frames],
        raw_strips["s_hit"][:n_frames],
        raw_strips["s_pre"][:n_frames],
        raw_strips["s_mid"][:n_frames],
        raw_strips["s_hi"][:n_frames],
        coba_cfg,
        include_cfg_probes=False,
    )
    d4_c = np.asarray(coba["dn4_eff"][:n_frames], dtype=np.float32)
    t4_c = np.asarray(coba["tonic4_signed"][:n_frames], dtype=np.float32)
    coba_stats = coba["stats"]

    tau_vad = float(PINNACLE_V8_CFG["tau_vpn_ad_s"])
    g_vad = float(PINNACLE_V8_CFG["g_vpn_ad"])
    on_kl = _causal_onset_filter(kl_raw[:n_frames], tau_vad, g_vad)
    on_kr = _causal_onset_filter(kr_raw[:n_frames], tau_vad, g_vad)
    on_295 = np.concatenate([on_kl, on_kr], axis=1)

    q_dn = math.exp(-0.005 / float(PINNACLE_V8_CFG["tau_dn_ad_s"]))
    own_mix = float(PINNACLE_V8_CFG["dn4_own_mix"])
    scales = np.asarray(PINNACLE_V8_CFG["dn4_scales"], dtype=np.float32)
    ad_d4 = d4_c[0].copy()
    on_d4 = np.empty_like(d4_c, dtype=np.float32)
    for i in range(n_frames):
        rk = d4_c[i]
        ok = np.maximum(0.0, ad_d4 - rk)
        ad_d4 = q_dn * ad_d4 + (1.0 - q_dn) * rk
        nk = np.minimum(2.5, ok / scales)
        on_d4[i] = own_mix * nk + (1.0 - own_mix) * float(nk.mean())

    cmap = anatomy["cmap"]
    kl_u = np.array([u for u, _ in cmap["kl_map"]], dtype=np.int64)
    kr_u = np.array([u for u, _ in cmap["kr_map"]], dtype=np.int64)
    pos_kl = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["kl_map"]], dtype=np.int64)
    pos_kr = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["kr_map"]], dtype=np.int64)
    pos_dn = np.array([brain_obj.vis_idx_to_pos[int(i)] for i in cmap["dn_idxs"]], dtype=np.int64)
    pos_ab = np.array([brain_obj.vis_idx_to_pos[int(i)] for i in anatomy["kc_423_idxs"][295:]], dtype=np.int64)

    g_kc = float(brain_obj.params["g_kc_vis"])
    g_ab = float(brain_obj.params["g_kcabp_vis"])
    vis_arr = np.zeros((n_frames, brain_obj.n_vis), dtype=np.float32)
    vis_arr[:, pos_kl] += on_kl[:, kl_u] * g_kc
    vis_arr[:, pos_kr] += on_kr[:, kr_u] * g_kc
    gain = getattr(brain_obj, "visual_gain", PINNACLE_G_DN_VEC)
    vis_arr[:, pos_dn] += on_d4 * np.asarray(gain, dtype=np.float32)[None, :]
    if g_ab > 0.0:
        vis_arr[:, pos_ab] += (on_295 @ w_sh_norm) * g_ab

    vis_gpu = torch.from_numpy(vis_arr).to(brain_obj.device)
    n_ms = n_frames * 5
    return dict(
        n_frames=n_frames,
        n_ms=n_ms,
        vis_gpu=vis_gpu,
        tonic4_signed=t4_c,
        lead_in_ms=int(enc.get("lead_in_ms", 0)),
        coba_optic_summary=dict(
            n_coba_cells=int(coba_stats["n_coba_cells"]),
            v_min_mv=round(float(coba_stats["v_min_mv"]), 3),
            v_max_mv=round(float(coba_stats["v_max_mv"]), 3),
            r_max_mv=round(float(coba_stats["r_max_mv"]), 3),
            r_hist_peak=round(float(coba_stats["r_hist_peak"]), 4),
            l1_min_mv=round(float(coba_stats["l1_min_mv"]), 3),
            mi1_max_mv=round(float(coba_stats["mi1_max_mv"]), 3),
            lc10_max_mv=round(float(coba_stats["lc10_max_mv"]), 3),
            tm1_max_mv=round(float(coba_stats["tm1_max_mv"]), 3),
            v_vs_median_px_ms=(
                round(float(np.median(coba_stats["v_speed_env_trace"])), 4)
                if len(coba_stats["v_speed_env_trace"]) > 0
                else 0.0
            ),
            v_vs_median_mv=(
                round(float(np.median(coba_stats["v_vs_trace"])), 4)
                if len(coba_stats["v_vs_trace"]) > 0
                else 0.0
            ),
        ),
    )
