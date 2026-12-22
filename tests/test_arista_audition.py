"""Verification suite for Stage 2 Biomechanical Arista + NOMPC / Nanchung Audition."""
from __future__ import annotations

import json

import numpy as np
import pytest

from synapses import arista_audition as aa, jon_audio
from synapses.osu_mania_fly_arena import OsuChart, OsuNote, TimingPoint


def test_flywire_359_jo_ab_partition():
    """Verify exact FlyWire FAFB v783 359 JO-A/B partition and root ordering parity."""
    part = aa.load_jo_ab_partition()
    assert part["n_jo"] == 359
    assert part["n_jo_a"] == 99
    assert part["n_jo_b"] == 260
    assert part["n_jo_a"] + part["n_jo_b"] == part["n_jo"]
    assert len(part["root_ids"]) == 359
    assert np.all(np.diff(part["root_ids"]) > 0), "root_ids must be strictly ascending"
    assert np.all(part["is_jo_a"] ^ part["is_jo_b"]), "JO-A and JO-B must form a disjoint partition"

    # Exact parity with jon_audio._anatomy(CACHE) canonical order used by whole_brain_139k_v2_plastic
    ab_roots, _, _, _ = jon_audio._anatomy(jon_audio.CACHE)
    np.testing.assert_array_equal(part["root_ids"], np.asarray(ab_roots, dtype=np.int64))

    # Subtype counts match FlyWire v783 neurons.tsv
    sub = part["subtype_counts"]
    assert sum(v for k, v in sub.items() if k.startswith("JO-A")) == 99
    assert sum(v for k, v in sub.items() if k.startswith("JO-B")) == 260
    assert set(sub.keys()) >= {"JO-A1", "JO-A2", "JO-A5", "JO-B1_a", "JO-B2", "JO-B3"}


def test_strict_temporal_causality():
    """Perturbing audio at t+1 must leave all mechanical and spiking outputs at <= t bit-exact."""
    fs = aa.SAMPLE_RATE
    audio = jon_audio.waveform(1500, seed=19).astype(np.float64)
    t_cut_ms = 950  # t = 949 ms is last unperturbed ms; perturbation begins at t + 1 = 950 ms
    k_cut = t_cut_ms * (fs // 1000)

    # 1. Sample-level perturbation at t+1 (start of millisecond t_cut_ms)
    altered = audio.copy()
    altered[k_cut:] = -altered[k_cut:] + 0.65

    res_a = aa.transduce_audio_arista(audio, n_jo=359, seed=31, return_traces=True)
    res_b = aa.transduce_audio_arista(altered, n_jo=359, seed=31, return_traces=True)

    np.testing.assert_array_equal(res_a["spikes"][:t_cut_ms], res_b["spikes"][:t_cut_ms])
    np.testing.assert_array_equal(res_a["theta_1ms_deg"][:t_cut_ms], res_b["theta_1ms_deg"][:t_cut_ms])
    np.testing.assert_array_equal(res_a["nompc_p_open_1ms"][:t_cut_ms], res_b["nompc_p_open_1ms"][:t_cut_ms])
    np.testing.assert_array_equal(res_a["nan_p_open_1ms"][:t_cut_ms], res_b["nan_p_open_1ms"][:t_cut_ms])
    # Sanity: perturbation must actually change future outputs
    assert not np.array_equal(res_a["spikes"][t_cut_ms:], res_b["spikes"][t_cut_ms:])

    # 2. Sub-millisecond sample-level mechanical causality (perturbation at sample k_mid)
    k_mid = k_cut + 3
    altered_mid = audio.copy()
    altered_mid[k_mid] += 0.9
    m_a = aa.simulate_arista_mechanics(audio)
    m_b = aa.simulate_arista_mechanics(altered_mid)
    np.testing.assert_array_equal(m_a["theta_rad"][:k_mid], m_b["theta_rad"][:k_mid])
    np.testing.assert_array_equal(m_a["omega_rad_s"][:k_mid], m_b["omega_rad_s"][:k_mid])
    assert m_a["theta_rad"][k_mid] != m_b["theta_rad"][k_mid]

    # 3. Prefix invariance: truncating audio at t_cut_ms produces bit-exact prefix spikes
    res_prefix = aa.transduce_audio_arista(audio[:k_cut], n_jo=359, seed=31, return_traces=True)
    np.testing.assert_array_equal(res_a["spikes"][:t_cut_ms], res_prefix["spikes"])
    np.testing.assert_array_equal(res_a["theta_1ms_deg"][:t_cut_ms], res_prefix["theta_1ms_deg"])


def test_silence_stability_and_basal_spontaneous_rate():
    """Silence yields exact arista_theta == 0 and zero driven spikes above basal spontaneous rate."""
    n_ms = 2000
    silence = np.zeros(n_ms * (aa.SAMPLE_RATE // 1000), dtype=np.float64)

    # Zero basal spontaneous rate -> exact zero spikes & exact -55.0 mV rest
    res0 = aa.transduce_audio_arista(silence, n_jo=359, seed=42, cfg={"basal_spont_hz": 0.0}, return_traces=True)
    tel0 = res0["telemetry"]
    assert tel0["arista_rms_deg"] == 0.0
    assert tel0["arista_peak_deg"] == 0.0
    assert np.all(res0["theta_1ms_deg"] == 0.0)
    assert int(res0["spikes"].sum()) == 0
    assert tel0["jo_a_hz"] == 0.0
    assert tel0["jo_b_hz"] == 0.0
    assert tel0["v_min_mv"] == -55.0
    assert tel0["v_max_mv"] == -55.0

    # Default basal spontaneous rate (1.0 Hz) -> exact arista_theta == 0, only basal rate (~1 Hz)
    res1 = aa.transduce_audio_arista(silence, n_jo=359, seed=42, return_traces=True)
    tel1 = res1["telemetry"]
    assert tel1["arista_rms_deg"] == 0.0
    assert tel1["arista_peak_deg"] == 0.0
    assert np.all(res1["theta_1ms_deg"] == 0.0)
    assert 0.5 <= tel1["jo_a_hz"] <= 1.6
    assert 0.5 <= tel1["jo_b_hz"] <= 1.6
    assert -75.0 <= tel1["v_min_mv"] <= tel1["v_max_mv"] <= 0.0


def test_biomechanical_resonance_stability_and_compressive_nonlinearity():
    """Verify arista best frequency (220-320 Hz), 2 kHz stability, and active gating compression."""
    fs = aa.SAMPLE_RATE
    t = np.arange(fs, dtype=np.float64) / fs

    # 1. Frequency sweep at moderate amplitude
    freqs = [80, 140, 220, 260, 280, 300, 320, 380, 600, 1500, 2000]
    rms_by_f: dict[int, float] = {}
    for f in freqs:
        m = aa.simulate_arista_mechanics(0.35 * np.sin(2.0 * np.pi * f * t))
        assert m["dt_mech_ms"] <= 0.1 + 1e-12
        assert np.all(np.isfinite(m["theta_rad"]))
        assert np.all(np.isfinite(m["omega_rad_s"]))
        rms_by_f[f] = m["arista_rms_deg"]

    best_f = max(rms_by_f, key=rms_by_f.get)
    assert 220 <= best_f <= 320, f"Expected arista resonance in 220-320 Hz, got {best_f} Hz"
    assert rms_by_f[best_f] > rms_by_f[80] * 1.15
    assert rms_by_f[2000] < rms_by_f[best_f] * 0.05

    # 2. Active nonlinear gating compliance / compressive saturation (Nadrowski et al. 2008)
    amps = [0.02, 0.05, 0.15, 0.40, 1.00]
    gains = []
    for amp in amps:
        m = aa.simulate_arista_mechanics(amp * np.sin(2.0 * np.pi * 260.0 * t))
        gains.append(m["arista_rms_deg"] / (amp / np.sqrt(2.0)))
    # Gain strictly decreases with amplitude (higher small-signal sensitivity, compressive at loud sound)
    for g_lo, g_hi in zip(gains[:-1], gains[1:]):
        assert g_lo > g_hi, f"Expected compressive gain drop, got gains={gains}"
    assert gains[0] > gains[-1] * 2.5


def test_jo_a_vs_jo_b_frequency_and_adaptation_dissociation():
    """Verify JO-A (NOMPC) fast phasic high-freq vs JO-B (Nanchung) slow tonic low-freq dissociation."""
    fs = aa.SAMPLE_RATE
    t = np.arange(fs, dtype=np.float64) / fs

    # 1. Low-frequency (120-160 Hz) drives JO-B strongly relative to 450 Hz (open-loop raw tones)
    r_120 = aa.transduce_audio_arista(0.35 * np.sin(2.0 * np.pi * 120.0 * t), seed=11, enable_agc=False)
    r_140 = aa.transduce_audio_arista(0.35 * np.sin(2.0 * np.pi * 140.0 * t), seed=11, enable_agc=False)
    r_160 = aa.transduce_audio_arista(0.35 * np.sin(2.0 * np.pi * 160.0 * t), seed=11, enable_agc=False)
    r_350 = aa.transduce_audio_arista(0.35 * np.sin(2.0 * np.pi * 350.0 * t), seed=11, enable_agc=False)
    r_450 = aa.transduce_audio_arista(0.35 * np.sin(2.0 * np.pi * 450.0 * t), seed=11, enable_agc=False)

    for r_low in (r_120, r_140, r_160):
        assert r_low["telemetry"]["jo_b_hz"] > 90.0
        assert r_low["telemetry"]["jo_b_hz"] > r_450["telemetry"]["jo_b_hz"] * 25.0
        assert r_low["telemetry"]["jo_b_hz"] > r_low["telemetry"]["jo_a_hz"]

    # High-frequency 350 Hz & 450 Hz drive JO-A strongly relative to JO-B
    assert r_350["telemetry"]["jo_a_hz"] > 180.0
    assert r_350["telemetry"]["jo_a_hz"] > r_350["telemetry"]["jo_b_hz"] * 3.0
    assert r_450["telemetry"]["jo_a_hz"] > r_450["telemetry"]["jo_b_hz"] * 20.0

    # 2. Transient 360 Hz click drives JO-A strongly & symmetrically across +/- polarity
    u_c = np.arange(80, dtype=np.float64) / fs
    click_pos = np.zeros(fs, dtype=np.float64)
    click_pos[800:880] = 0.9 * np.sin(2.0 * np.pi * 360.0 * u_c) * np.exp(-u_c / 0.004)
    click_neg = -click_pos

    rc_p = aa.transduce_audio_arista(click_pos, seed=7, return_traces=True, enable_agc=False)
    rc_n = aa.transduce_audio_arista(click_neg, seed=7, return_traces=True, enable_agc=False)
    ja = rc_p["is_jo_a"]
    jb = ~ja
    jo_a_click_pos = float(rc_p["spikes"][100:120, ja].mean() * 1000.0)
    jo_a_click_neg = float(rc_n["spikes"][100:120, ja].mean() * 1000.0)
    jo_b_click_pos = float(rc_p["spikes"][100:120, jb].mean() * 1000.0)
    assert jo_a_click_pos > 90.0
    assert jo_a_click_pos > jo_b_click_pos * 2.0
    # Opposing stretch-receptor orientations produce near-symmetric +/- click responses
    assert abs(jo_a_click_pos - jo_a_click_neg) / max(jo_a_click_pos, 1.0) < 0.20

    # 3. Sustained step: JO-A fires phasic onset and adapts rapidly (>85%), JO-B sustains tonically
    step = np.zeros(fs, dtype=np.float64)
    step[800:] = 0.5
    r_step = aa.transduce_audio_arista(step, seed=7, return_traces=True, enable_agc=False)
    sp_st = r_step["spikes"]
    jo_a_onset = float(sp_st[100:125, ja].mean() * 1000.0)
    jo_a_late = float(sp_st[150:500, ja].mean() * 1000.0)
    jo_b_late = float(sp_st[150:500, jb].mean() * 1000.0)
    assert jo_a_onset > 12.0
    assert jo_a_late < 3.0
    assert jo_a_late < jo_a_onset * 0.15, f"JO-A must adapt rapidly on step: onset={jo_a_onset}, late={jo_a_late}"
    assert jo_b_late > 80.0, f"JO-B must maintain tonic sustained firing on step: late={jo_b_late}"

    # 4. Sustained 350 Hz burst: JO-A fires strongly at onset and desensitizes toward steady state
    burst = np.zeros(fs, dtype=np.float64)
    burst[800:4000] = 0.45 * np.sin(2.0 * np.pi * 350.0 * np.arange(3200, dtype=np.float64) / fs)
    r_b = aa.transduce_audio_arista(burst, seed=7, return_traces=True, enable_agc=False)
    ja_b_onset = float(r_b["spikes"][100:130, ja].mean() * 1000.0)
    ja_b_late = float(r_b["spikes"][250:500, ja].mean() * 1000.0)
    assert ja_b_onset > 220.0
    assert ja_b_onset > ja_b_late + 20.0


def test_beat_phase_locking_120_bpm_sync_vs_187ms():
    """Verify strong beat-phase locking on synthetic 120 BPM rhythm vs 187 ms shifted control."""
    fs = aa.SAMPLE_RATE
    dur_ms = 4000
    sig = np.zeros(dur_ms * (fs // 1000), dtype=np.float64)
    beat_env = np.zeros(dur_ms, dtype=np.float64)

    # 120 BPM = beat every 500 ms (kick 150 Hz + transient 320 Hz snap)
    for b in range(500, dur_ms, 500):
        sz = min(int(0.080 * fs), len(sig) - b * 8)
        u = np.arange(sz, dtype=np.float64) / fs
        kick = 0.85 * np.sin(2.0 * np.pi * 150.0 * u) * np.exp(-u / 0.032)
        snap = 0.55 * np.sin(2.0 * np.pi * 320.0 * u) * np.exp(-u / 0.012)
        sig[b * 8 : b * 8 + sz] += (kick + snap) * np.minimum(u / 0.001, 1.0)
        u_ms = np.arange(min(80, dur_ms - b), dtype=np.float64)
        beat_env[b : b + len(u_ms)] += np.exp(-u_ms / 25.0)
    sig = np.clip(sig, -1.0, 1.0)

    res = aa.transduce_audio_arista(sig, n_jo=359, seed=42, return_traces=True)
    sp = res["spikes"]
    ja = res["is_jo_a"]
    jb = ~ja

    pop_all = sp.mean(axis=1).astype(np.float64)
    pop_a = sp[:, ja].mean(axis=1).astype(np.float64)
    pop_b = sp[:, jb].mean(axis=1).astype(np.float64)

    shift_ms = 187
    def _shift(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[shift_ms:] = x[:-shift_ms]
        return out

    corr_all_sync = float(np.corrcoef(pop_all[500:], beat_env[500:])[0, 1])
    corr_all_sh = float(np.corrcoef(_shift(pop_all)[500:], beat_env[500:])[0, 1])
    corr_a_sync = float(np.corrcoef(pop_a[500:], beat_env[500:])[0, 1])
    corr_a_sh = float(np.corrcoef(_shift(pop_a)[500:], beat_env[500:])[0, 1])
    corr_b_sync = float(np.corrcoef(pop_b[500:], beat_env[500:])[0, 1])
    corr_b_sh = float(np.corrcoef(_shift(pop_b)[500:], beat_env[500:])[0, 1])

    assert corr_all_sync > 0.50
    assert corr_a_sync > 0.45
    assert corr_b_sync > 0.40
    assert corr_all_sh < 0.10
    assert corr_all_sync - corr_all_sh > 0.50
    assert corr_a_sync - corr_a_sh > 0.45
    assert corr_b_sync - corr_b_sh > 0.40


def test_dropin_chart_interface_refractory_and_zero_note_leakage():
    """Verify drop-in chart interface, 5 ms frames, telemetry schema, refractory period, and zero HitObject leakage."""
    tp = (TimingPoint(time_ms=0.0, beat_length_ms=500.0, meter=4, uninherited=True),)
    chart_a = OsuChart(
        title="SynthA", artist="Test", creator="Test", version="4K",
        circle_size=4.0, overall_difficulty=9.0, timing_points=tp,
        notes=(OsuNote(lane=0, key=0, start_ms=500.0, end_ms=500.0, is_ln=False),),
        duration_ms=2500,
    )
    chart_b = OsuChart(
        title="SynthB", artist="Test", creator="Test", version="4K",
        circle_size=4.0, overall_difficulty=9.0, timing_points=tp,
        notes=(
            OsuNote(lane=2, key=2, start_ms=735.0, end_ms=1120.0, is_ln=True),
            OsuNote(lane=3, key=3, start_ms=1310.0, end_ms=1310.0, is_ln=False),
        ),
        duration_ms=2500,
    )

    # Exact 1 ms drop-in return matching transduce_chart_audio_to_jo_spikes
    sp_a = aa.transduce_chart_audio_arista_to_jo_spikes(chart_a, n_ms=2000, lead_in_ms=0, n_jo=359, seed=17)
    sp_b = aa.transduce_chart_audio_arista_to_jo_spikes(chart_b, n_ms=2000, lead_in_ms=0, n_jo=359, seed=17)
    assert sp_a.shape == (2000, 359)
    assert sp_a.dtype == np.bool_
    # Zero HitObjects leakage: identical TimingPoints -> bit-exact spikes
    np.testing.assert_array_equal(sp_a, sp_b)

    # Enforce t_ref = 2.0 ms absolute refractory period (no neuron fires in consecutive 1 ms bins or ISI < 2 ms)
    # With ref_steps = 2: firing at ms t sets ref=2 -> skipped at t+1 (ref->1) and t+2 (ref->0) -> earliest next is t+3
    assert not np.any(sp_a[:-1] & sp_a[1:]), "Refractory violation at ISI=1 ms"
    assert not np.any(sp_a[:-2] & sp_a[2:]), "Refractory violation at ISI=2 ms"

    # 5 ms frame tensor + full telemetry
    sp_frames, tel = aa.transduce_chart_audio_arista_to_jo_spikes(
        chart_a, n_ms=2000, lead_in_ms=0, n_jo=359, seed=17,
        return_frames=True, return_telemetry=True,
    )
    assert sp_frames.shape == (400, 5, 359)
    assert sp_frames.dtype == np.bool_
    np.testing.assert_array_equal(sp_frames.reshape(2000, 359), sp_a)

    required_keys = {
        "arista_rms_deg", "jo_a_hz", "jo_b_hz",
        "nompc_p_open_mean", "nan_p_open_mean", "n_jo_a", "n_jo_b",
    }
    assert required_keys.issubset(tel.keys())
    assert tel["n_jo_a"] == 99
    assert tel["n_jo_b"] == 260
    assert tel["arista_rms_deg"] > 0.05
    assert tel["jo_a_hz"] > 5.0
    assert tel["jo_b_hz"] > 2.0
    assert 0.0 < tel["nompc_p_open_mean"] < 1.0
    assert 0.0 < tel["nan_p_open_mean"] < 1.0
    json.dumps(tel, allow_nan=False)

    # build_arista_audio root mapping & input validation
    part = aa.load_jo_ab_partition()
    perm_roots = np.concatenate([np.array([101, 202], dtype=np.int64), part["root_ids"][::-1]])
    idx, sp_built, tel_built = aa.build_arista_audio(perm_roots, jon_audio.waveform(1000, 5), seed=5)
    assert idx.shape == (359,)
    assert sp_built.shape == (1000, 359)
    np.testing.assert_array_equal(perm_roots[idx], part["root_ids"])
    assert tel_built["n_jo_a"] == 99 and tel_built["n_jo_b"] == 260

    with pytest.raises(ValueError):
        aa.build_arista_audio(np.array([1, 2, 3], dtype=np.int64), np.zeros(800))
    with pytest.raises(ValueError):
        aa.transduce_audio_arista(np.zeros(7))
    with pytest.raises(ValueError):
        aa.transduce_audio_arista(np.array([np.nan] * 8))


def test_causal_agc_causality_silence_and_soft_clip():
    """Verify causal AGC preserves exact t+1 causality, exact silence == 0, and [-1, 1] soft limiting."""
    fs = aa.SAMPLE_RATE
    rng = np.random.default_rng(77)
    audio = np.clip(0.5 * rng.standard_normal(1200 * (fs // 1000)), -1.5, 1.5)
    audio[400 * 8] = 3.2
    audio[600 * 8] = -2.8

    p = aa.ARISTA_DEFAULT_CFG
    norm_a = aa._causal_agc_soft_limit_njit(
        audio,
        fs,
        p["agc_f_hp_hz"],
        p["agc_f_det_lp_hz"],
        p["agc_target_rms"],
        p["agc_tau_ms"],
        p["agc_max_gain"],
        p["agc_min_gain"],
        p["agc_soft_limit"],
        p["agc_rms_floor"],
    )
    assert np.all(np.isfinite(norm_a))
    assert float(np.max(np.abs(norm_a))) <= p["agc_soft_limit"] + 1e-12
    assert float(np.max(np.abs(norm_a))) <= 1.0

    # Strict t+1 sample-level causality in AGC stage
    k_cut = 750 * 8 + 3
    altered = audio.copy()
    altered[k_cut:] = -altered[k_cut:] * 1.4 + 0.3
    norm_b = aa._causal_agc_soft_limit_njit(
        altered,
        fs,
        p["agc_f_hp_hz"],
        p["agc_f_det_lp_hz"],
        p["agc_target_rms"],
        p["agc_tau_ms"],
        p["agc_max_gain"],
        p["agc_min_gain"],
        p["agc_soft_limit"],
        p["agc_rms_floor"],
    )
    np.testing.assert_array_equal(norm_a[:k_cut], norm_b[:k_cut])
    assert norm_a[k_cut] != norm_b[k_cut]

    # Exact silence stability with AGC active
    silence = np.zeros(1000 * 8, dtype=np.float64)
    res_sil = aa.transduce_audio_arista(
        silence, n_jo=359, seed=19, cfg={"basal_spont_hz": 0.0}, enable_agc=True
    )
    assert res_sil["telemetry"]["enable_agc"] is True
    assert res_sil["telemetry"]["input_rms"] == 0.0
    assert res_sil["telemetry"]["agc_output_rms"] == 0.0
    assert res_sil["telemetry"]["arista_rms_deg"] == 0.0
    assert int(res_sil["spikes"].sum()) == 0


def test_agc_high_loudness_clipped_vs_synthetic_rates():
    """Verify high-loudness clipped waveform (RMS=0.45, peak=1.6) normalizes to physiological <= 40 Hz rates."""
    fs = aa.SAMPLE_RATE
    rng = np.random.default_rng(123)
    t = np.arange(4000 * (fs // 1000), dtype=np.float64) / fs

    # Synthetic TimingPoints percussion at RMS ~ 0.11
    tp = (TimingPoint(time_ms=0.0, beat_length_ms=333.333, meter=4, uninherited=True),)
    chart = OsuChart(
        title="SynthCal", artist="Test", creator="Test", version="4K",
        circle_size=4.0, overall_difficulty=9.0, timing_points=tp,
        notes=(OsuNote(lane=0, key=0, start_ms=1000.0, end_ms=1000.0, is_ln=False),),
        duration_ms=4000,
    )
    pcm_syn = aa.synthesize_chart_pcm(chart, 4000, lead_in_ms=0, seed=17)
    syn_rms = float(np.sqrt(np.mean(pcm_syn ** 2)))
    assert 0.08 <= syn_rms <= 0.16

    # High-loudness clipped music-like signal: RMS = 0.45, peak = 1.6
    raw_loud = (
        0.55 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 410.0 * t)
        + 0.25 * rng.standard_normal(len(t))
    )
    env = 0.65 + 0.55 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.0 * t))
    sig_loud = raw_loud * env
    sig_loud = sig_loud * (0.45 / np.sqrt(np.mean(sig_loud ** 2)))
    sig_loud[800] = 1.6
    sig_loud[4800] = -1.6
    sig_loud = np.clip(sig_loud, -1.6, 1.6)
    sig_loud = sig_loud * (0.45 / np.sqrt(np.mean(sig_loud ** 2)))
    assert np.isclose(np.sqrt(np.mean(sig_loud ** 2)), 0.45, atol=0.01)
    assert np.max(np.abs(sig_loud)) >= 1.55

    tel_syn = aa.transduce_audio_arista(pcm_syn, seed=17, enable_agc=True)["telemetry"]
    tel_loud_raw = aa.transduce_audio_arista(sig_loud, seed=17, enable_agc=False)["telemetry"]
    tel_loud_agc = aa.transduce_audio_arista(sig_loud, seed=17, enable_agc=True)["telemetry"]

    # Without AGC, clipped RMS=0.45 audio severely saturates JO-A/JO-B (> 100 Hz)
    assert tel_loud_raw["jo_a_hz"] > 100.0
    assert tel_loud_raw["jo_b_hz"] > 100.0

    # With causal AGC, JO-A & JO-B stay physiological (<= 40 Hz) and close to synthetic calibration
    assert 0.10 <= tel_loud_agc["arista_rms_deg"] <= 0.32
    assert 8.0 <= tel_loud_agc["jo_a_hz"] <= 40.0
    assert 8.0 <= tel_loud_agc["jo_b_hz"] <= 40.0
    assert 0.08 <= tel_syn["arista_rms_deg"] <= 0.25
    assert 8.0 <= tel_syn["jo_a_hz"] <= 35.0
