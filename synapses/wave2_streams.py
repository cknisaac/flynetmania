"""Wave 2 sensory adapters. Inputs are rendered pixel strips and acoustic PCM.

Judgment targets and world generation remain outside this module. Audio delay
uses zero padding so that the shifted control never wraps future sound.
"""
from __future__ import annotations

import math
from pathlib import Path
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


def load_wave2_song_pcm(chart, slug: str, n_ms: int, lead_in_ms: int):
    """Decode the actual song. Missing audio raises instead of silently synthesizing."""
    import subprocess
    import imageio_ffmpeg
    from .fly_vs_human_match import _find_extracted_chart_audio

    path = _find_extracted_chart_audio(chart, slug=slug)
    if path is None:
        raise FileNotFoundError(f"No extracted song audio for {slug}")
    proc = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
         "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    out = np.zeros(n_ms * (SAMPLE_RATE // 1000), dtype=np.float32)
    offset = max(0, lead_in_ms) * (SAMPLE_RATE // 1000)
    count = min(len(raw), max(0, len(out) - offset))
    out[offset:offset + count] = raw[:count]
    return out, str(path)


def _claim_blind_evaluation(marker: Path):
    """Claim a final evaluation before opening any blind chart or stream.

    The marker remains after failures so a partial attempt is recorded.
    """
    with Path(marker).open("x", encoding="utf-8") as handle:
        handle.write("Final blind evaluation started.\n")


def prepare_wave2_inputs(cns, w_sh_norm, slug: str, seed: int, max_frames=None,
                         *, audio_mode="sync", final_blind_marker: Path | None = None):
    """Prepare an easy or boss episode using cached screen pixels and actual song."""
    if audio_mode not in ("sync", "shifted187ms", "muted"):
        raise ValueError("Unknown audio mode")
    if slug == "unseen_human_pick":
        if final_blind_marker is None or max_frames is not None:
            raise ValueError("Blind map requires a separately controlled final evaluation")
        _claim_blind_evaluation(final_blind_marker)
    elif final_blind_marker is not None:
        raise ValueError("Final blind marker is only valid for the blind map")
    from .complete_cns_osu_benchmark import load_osu_chart_and_cached_s28
    from .complete_cns_boss_gauntlet import CHARTS_DIR, STREAMS_DIR, OPTIC_DIR, EXECUTION_ORDER
    from .osu_mania_fly_arena import parse_osu_4k
    from .osu_user_pool_multispeed import load_cached_speed_stream

    strips = None
    if slug in EXECUTION_ORDER:
        chart = parse_osu_4k(CHARTS_DIR / f"{slug}.osu")
        enc = load_cached_speed_stream(chart, slug, SCROLL_SPEED, streams_dir=STREAMS_DIR, verify_sha=False)
        strips = load_cached_optic_v7_stream(chart, slug, SCROLL_SPEED, cache_dir=OPTIC_DIR, verify_sha=False)
    else:
        _, chart, enc = load_osu_chart_and_cached_s28(slug)
    visual = _prepare_visual(cns.brain_anatomy, w_sh_norm, cns.brain, slug, chart, enc,
                             max_frames=max_frames, strips=strips)
    n_ms = visual["n_frames"] * 5
    if slug == "unseen_human_pick":
        # The arena generator writes virtual.wav. Render the backing track on
        # the game side. Only the resulting waveform enters the ear.
        pcm = synthesize_chart_pcm(chart, n_ms, lead_in_ms=visual["lead_in_ms"], seed=seed)
        source = "synthetic_percussion"
    else:
        pcm, source = load_wave2_song_pcm(chart, slug, n_ms, visual["lead_in_ms"])
    if audio_mode == "muted":
        spikes = np.zeros((n_ms, 359), dtype=bool)
        stats = {}
    else:
        if audio_mode == "shifted187ms":
            pcm = delay_audio(pcm)
        elif audio_mode != "sync":
            raise ValueError("Unknown audio mode")
        jo = transduce_audio_arista(pcm, seed=seed)
        spikes, stats = jo["spikes"], jo["telemetry"]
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
            ),
        )

    raw_strips = strips if strips is not None else load_cached_optic_v7_stream(chart, slug, SCROLL_SPEED, verify_sha=False)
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
                round(float(np.median(coba_stats["v_vs_trace"])), 4)
                if len(coba_stats["v_vs_trace"]) > 0
                else 0.0
            ),
        ),
    )
