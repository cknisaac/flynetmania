from pathlib import Path

import numpy as np
import pytest
import torch

from synapses import arista_audition as aa, wave2_streams as w


def test_delay_is_causal_and_never_wraps():
    x = np.arange(40, dtype=np.float32)
    y = w.delay_audio(x, delay_ms=2)
    np.testing.assert_array_equal(y[:16], 0)
    np.testing.assert_array_equal(y[16:], x[:-16])
    np.testing.assert_array_equal(w.delay_audio(x, delay_ms=99), 0)
    np.testing.assert_array_equal(w.delay_audio(x, delay_ms=0), x)
    with pytest.raises(ValueError):
        w.delay_audio(x, delay_ms=-1)


def test_blind_slug_rejected_before_loading():
    with pytest.raises(ValueError, match="Blind map"):
        w.prepare_wave2_inputs(None, None, "unseen_human_pick", 0)


def test_final_claim_is_exclusive(tmp_path):
    marker = tmp_path / "final.started"
    w._claim_blind_evaluation(marker)
    assert marker.is_file()
    with pytest.raises(FileExistsError):
        w._claim_blind_evaluation(marker)


def test_probe_audio_start_time_and_audio_lead_in_fallbacks(tmp_path):
    missing = tmp_path / "missing.mp3"
    assert w.probe_audio_start_time_s(missing) == 0.0

    osu_file = tmp_path / "chart.osu"
    osu_file.write_text(
        "[General]\nAudioLeadIn: 1500\n[Metadata]\nTitle: T\n",
        encoding="utf8",
    )

    class _DummyChart:
        source_path = str(osu_file)

    assert w.parse_osu_audio_lead_in_ms(_DummyChart()) == 1500
    assert w.parse_osu_audio_lead_in_ms(object()) == 0


def test_train_slugs_priming_trim_and_physiological_rates():
    """Verify MP3 start_time priming removal & physiological JO-A/JO-B rates across TRAIN_SLUGS."""
    from synapses.complete_cns_osu_benchmark import load_osu_chart_and_cached_s28
    from synapses.fly_vs_human_match import _find_extracted_chart_audio

    for slug in ("01_aiae_nm", "04_cc_omega", "05_fd_another"):
        _, chart, enc = load_osu_chart_and_cached_s28(slug, verify_sha=False)
        if _find_extracted_chart_audio(chart, slug=slug) is None:
            pytest.skip(f"Extracted audio for {slug} not present")
        lead = int(enc.get("lead_in_ms", 0))
        pcm, path, meta = w.load_wave2_song_pcm(chart, slug, 60000, lead, return_meta=True)
        assert Path(path).is_file()
        if slug in ("01_aiae_nm", "04_cc_omega"):
            assert 20.0 <= meta["start_time_ms"] <= 30.0
            assert meta["priming_trimmed_samples"] >= 160
        else:
            assert meta["start_time_ms"] == 0.0
            assert meta["priming_trimmed_samples"] == 0

        tel = aa.transduce_audio_arista(pcm, seed=8100)["telemetry"]
        assert 0.14 <= tel["arista_rms_deg"] <= 0.28, f"{slug}: {tel['arista_rms_deg']}"
        assert 10.0 <= tel["jo_a_hz"] <= 35.0, f"{slug}: {tel['jo_a_hz']}"
        assert 10.0 <= tel["jo_b_hz"] <= 35.0, f"{slug}: {tel['jo_b_hz']}"


def test_m4_audio_frame_skew_and_m5_v_vs_median_px_ms():
    """Verify M4 5 ms frame-end alignment and M5 positive px/ms v_vs_median_px_ms telemetry."""
    from synapses.complete_cns_osu_benchmark import load_osu_chart_and_cached_s28
    from synapses.complete_cns_pinnacle import PINNACLE_BG_HZ, Pinnacle139kBrain
    from synapses.complete_cns_shaping_training import load_shaping_assets
    from synapses.fly_vs_human_match import _find_extracted_chart_audio

    an, w_sh, ton = load_shaping_assets()
    br = Pinnacle139kBrain(
        an,
        ppl1_gk_ton=ton,
        bg_hz=PINNACLE_BG_HZ,
        rng_seed=8100,
        use_cuda_graph=False,
        device=torch.device("cpu"),
    )

    class _DummyCNS:
        def __init__(self, brain_anatomy, brain):
            self.brain_anatomy = brain_anatomy
            self.brain = brain

    cns = _DummyCNS(an, br)
    _, chart, enc = load_osu_chart_and_cached_s28("04_cc_omega", verify_sha=False)
    if _find_extracted_chart_audio(chart, slug="04_cc_omega") is None:
        pytest.skip("Extracted audio for 04_cc_omega not present")

    n_frames = 400
    inp = w.prepare_wave2_inputs(cns, w_sh, "04_cc_omega", 8100, max_frames=n_frames)

    # M5: v_vs_median_px_ms must report actual speed (~0.55 px/ms), not negative mV
    summ = inp["coba_optic_summary"]
    assert 0.2 <= summ["v_vs_median_px_ms"] <= 2.0
    assert -80.0 <= summ["v_vs_median_mv"] <= -20.0

    # M4: audio_spikes[5*f:5*f+5] must align with visual frame-end t_f = 5*(f+1)
    n_ms = n_frames * 5
    assert inp["audio_spikes"].shape == (n_ms, 359)
    assert inp["audio_stats"]["frame_skew_shift_ms"] == 5
    assert inp["audio_stats"]["n_ms"] == n_ms

    pcm_raw, _ = w.load_wave2_song_pcm(chart, "04_cc_omega", n_ms + 5, inp["lead_in_ms"])
    expected_full = aa.transduce_audio_arista(pcm_raw, seed=8100)["spikes"]
    np.testing.assert_array_equal(inp["audio_spikes"], expected_full[5 : 5 + n_ms])


def test_prepare_wave2_inputs_and_prepare_visual_accept_scroll_speed(tmp_path):
    import inspect

    sig_inp = inspect.signature(w.prepare_wave2_inputs)
    assert "scroll_speed" in sig_inp.parameters
    assert sig_inp.parameters["scroll_speed"].default == w.SCROLL_SPEED

    sig_vis = inspect.signature(w._prepare_visual)
    assert "scroll_speed" in sig_vis.parameters
    assert sig_vis.parameters["scroll_speed"].default == w.SCROLL_SPEED

    with pytest.raises(ValueError, match="scroll_speed must be positive"):
        w.prepare_wave2_inputs(None, None, "04_cc_omega", 0, scroll_speed=0.0)
    with pytest.raises(ValueError, match="scroll_speed must be positive"):
        w.prepare_wave2_inputs(None, None, "04_cc_omega", 0, scroll_speed=-24.0)

    marker = tmp_path / "blind.started"
    with pytest.raises(ValueError, match="Blind map requires scroll_speed"):
        w.prepare_wave2_inputs(
            None, None, "unseen_human_pick", 0,
            final_blind_marker=marker, scroll_speed=24.0,
        )
    assert not marker.exists()
