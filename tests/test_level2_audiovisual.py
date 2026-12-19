"""Fast unit, causality, Dale's-law, and artifact verification tests for `level2-audiovisual-001`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from synapses import jon_audio, whole_brain_139k as wb
from synapses.level2_audiovisual import (
    ANTIPHASE_250_MS,
    OUT,
    PART_A_ARMS,
    PART_B_AV_ARMS,
    SEEDS_6,
    SHIFT_187_MS,
    audit_flywire_auditory_paths,
    build_4arm_sensory_requests,
    compute_auditory_6band_1ms,
    compute_paired_contrast,
    load_or_train_coba_states_6seed,
    pack_phase_control_audio,
    run_av_l5_episode,
    transplant_av_weights,
)


def test_phase_control_packing_and_causality():
    rng = np.random.default_rng(123)
    drive_a = rng.random((1000, 12)) > 0.85
    drive_b = drive_a.copy()
    drive_b[400:, :] = False  # perturb future only

    packed = build_4arm_sensory_requests(drive_a, PART_A_ARMS)
    assert packed.shape == (1000, 12, 4)
    assert packed.dtype == np.bool_
    assert not packed[:, :, 0].any(), "vision_only must have zero auditory spikes"
    np.testing.assert_array_equal(packed[:, :, 1], drive_a)
    assert not packed[:SHIFT_187_MS, :, 2].any()
    np.testing.assert_array_equal(packed[SHIFT_187_MS:, :, 2], drive_a[:-SHIFT_187_MS])
    assert not packed[:ANTIPHASE_250_MS, :, 3].any()
    np.testing.assert_array_equal(packed[ANTIPHASE_250_MS:, :, 3], drive_a[:-ANTIPHASE_250_MS])

    for mode in (*PART_A_ARMS, *PART_B_AV_ARMS):
        pa = pack_phase_control_audio(drive_a, mode)
        pb = pack_phase_control_audio(drive_b, mode)
        np.testing.assert_array_equal(pa[:400], pb[:400])


def test_auditory_filter_bank_strict_causality():
    pcm_a = jon_audio.waveform(1500, 7201)
    pcm_b = pcm_a.copy()
    t_cut = 900
    pcm_b[t_cut * 8 :] = 0.0

    env_a = compute_auditory_6band_1ms(pcm_a)
    env_b = compute_auditory_6band_1ms(pcm_b)
    assert env_a.shape == (1500, 6)
    assert np.all(np.isfinite(env_a)) and np.all(env_a >= 0.0)
    np.testing.assert_array_equal(env_a[:t_cut], env_b[:t_cut])
    assert not np.array_equal(env_a[t_cut:], env_b[t_cut:])


def test_paired_contrast_stats_accuracy():
    tie = compute_paired_contrast([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert tie["mean_diff"] == 0.0
    assert tie["wilcoxon_p"] == 1.0
    assert tie["boot_ci95_low"] == 0.0 and tie["boot_ci95_high"] == 0.0

    a = np.array([0.42, 0.44, 0.43, 0.45, 0.41, 0.46, 0.44, 0.43])
    b = np.array([0.38, 0.40, 0.39, 0.40, 0.37, 0.41, 0.40, 0.39])
    res = compute_paired_contrast(a, b)
    assert res["mean_diff"] > 0.03
    assert res["boot_ci95_low"] > 0.02
    assert res["wilcoxon_p"] < 0.05


def test_flywire_auditory_audit_and_dales_law_transplant():
    csr = wb.load_flywire_v783_csr()
    cmap = wb.build_circuit_index_map(csr)
    w_exc, w_inh = wb.split_exc_inh_csr(csr)
    audit = audit_flywire_auditory_paths(csr, cmap)

    assert audit["n_jo_ab"] == 359
    assert audit["unconstrained_hops"]["1_hop"]["total"] == 803
    assert audit["neuropil_constrained_ammc_wed"]["ammc_wed_relay_count"] == 527
    assert audit["neuropil_constrained_ammc_wed"]["wed_2hop_to_kcgd"]["n_kcgd_receiving"] == 14

    exc_relays = audit["structural_non_dn_relays"]["exc_relay_idxs"]
    inh_relays = audit["structural_non_dn_relays"]["inh_relay_idxs"]
    assert len(exc_relays) == 24 and len(inh_relays) == 24
    assert np.all(csr["nt_sign"][exc_relays] > 0)
    assert np.all(csr["nt_sign"][inh_relays] < 0)

    states = load_or_train_coba_states_6seed((7201,))
    rng = np.random.default_rng(7)
    aud_state = (
        rng.uniform(0.3, 0.7, size=(7, 24)),
        rng.uniform(0.3, 0.7, size=(7, 24)),
        rng.uniform(0.3, 0.7, size=(7, 24)),
        rng.uniform(0.3, 0.7, size=(7, 24)),
        rng.uniform(0.3, 0.7, size=(4, 24)),
        rng.uniform(0.3, 0.7, size=(4, 24)),
        rng.uniform(0.3, 0.7, size=(4, 24)),
        rng.uniform(0.3, 0.7, size=(4, 24)),
    )
    w_e_av, w_i_av, stats = transplant_av_weights(
        w_exc, w_inh, cmap, states[7201]["pr"], aud_state, exc_relays, inh_relays
    )
    assert np.all(w_e_av.data >= 0.0) and np.all(w_i_av.data >= 0.0)
    assert stats["n_aud_exc_edges"] + stats["n_aud_inh_edges"] > 0


def test_av_l5_episode_runs_and_is_causal():
    states = load_or_train_coba_states_6seed((7201,))
    r_sync = run_av_l5_episode(
        7201, "song", rng_seed=720140, training=True, kc_state=states[7201]["tr"], audio_mode="av_trained_sync"
    )
    r_muted = run_av_l5_episode(
        7201, "song", rng_seed=720140, training=False, kc_state=states[7201]["tr"], audio_mode="av_trained_muted"
    )
    assert r_sync["aud_hz"] > 1.0
    assert r_muted["aud_hz"] == 0.0
    assert len(r_sync["downs"]) == 4


def test_archived_results_manifest_and_metrics():
    for fname in ("README.md", "summary.json", "study.json"):
        p = OUT / fname
        assert p.exists(), f"Missing {p}"
    for fp in OUT.iterdir():
        assert fp.stat().st_size < 1_000_000, f"Unexpected large file in results/: {fp.name} ({fp.stat().st_size} bytes)"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert study["dev_seeds"] + study["oos_seeds"] == list(SEEDS_6)
    assert summary["all_seeds"] == list(SEEDS_6)
    assert summary["dev_seeds"] == [7201, 7202, 7203]
    assert summary["oos_seeds"] == [7301, 7302, 7303]

    pa = summary["part_a_frozen_18rep"]
    assert pa["n_paired_replicates"] == 18
    assert len(pa["replicates"]) == 18
    for rep in pa["replicates"]:
        vmin, vmax = rep["v_bounds_mv"]
        assert wb.WHOLE_BRAIN_PARAMS["e_k_mv"] <= vmin <= vmax <= wb.WHOLE_BRAIN_PARAMS["e_exc_mv"]

    pb = summary["part_b_av_plasticity"]
    assert set(pb["level5"]["per_seed"].keys()) == {str(s) for s in SEEDS_6}
    assert set(pb["level2"]["per_seed"].keys()) == {str(s) for s in SEEDS_6}
    for s in SEEDS_6:
        vmin, vmax = pb["level2"]["per_seed"][str(s)]["v_bounds_mv"]
        assert wb.WHOLE_BRAIN_PARAMS["e_k_mv"] <= vmin <= vmax <= wb.WHOLE_BRAIN_PARAMS["e_exc_mv"]
