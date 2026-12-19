"""Tests for Wave 2 Track 1: Literal 1,394-Neuron MANC v1.2.3 Coupled to 3D MuJoCo Fly."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from synapses.manc_embodied_fly import (
    MANC_EMBODIED_PARAMS,
    OUT,
    MancEmbodiedBody,
    simulate_manc_embodied,
    verify_open_loop_gates,
)
from synapses.manc_v12_vnc import CONNECTOME_NPZ, MANC_VNC_PARAMS, PLAYING_DN_NAMES, load_manc_v12_connectome


def test_manc_embodied_body_api_and_shapes():
    """Verify MancEmbodiedBody.reset() and step_5ms() return exact keys, shapes, and dtypes."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    for mode in ("tethered", "compliant"):
        body = MancEmbodiedBody(conn=conn, mode=mode, readout="selective_ensemble")
        dn = np.zeros((5, 4), dtype=np.int8)
        dn[0, 3] = 1  # DNa02_R spike
        out = body.step_5ms(dn)
        expected_keys = {
            "key_down_5x4",
            "key_norm_5x4",
            "contact_n_5x4",
            "an_spikes_5x121",
            "an_rate_hz_4legs",
            "feco_spikes_5x204",
            "thorax_tilt_deg",
        }
        assert set(out.keys()) == expected_keys
        assert out["key_down_5x4"].shape == (5, 4) and out["key_down_5x4"].dtype == np.int8
        assert out["key_norm_5x4"].shape == (5, 4) and out["key_norm_5x4"].dtype == np.float64
        assert out["contact_n_5x4"].shape == (5, 4) and out["contact_n_5x4"].dtype == np.float64
        assert out["an_spikes_5x121"].shape == (5, 121) and out["an_spikes_5x121"].dtype == np.int8
        assert out["an_rate_hz_4legs"].shape == (4,) and out["an_rate_hz_4legs"].dtype == np.float64
        assert out["feco_spikes_5x204"].shape == (5, 204) and out["feco_spikes_5x204"].dtype == np.int8
        assert out["thorax_tilt_deg"].shape == (2,) and out["thorax_tilt_deg"].dtype == np.float64
        if mode == "tethered":
            assert np.all(out["thorax_tilt_deg"] == 0.0)

        body.reset()
        out_rest = body.step_5ms(np.zeros((5, 4), dtype=np.int8))
        assert np.all(out_rest["key_down_5x4"] == 0)
        assert np.all(out_rest["contact_n_5x4"] == 0.0)

    with pytest.raises(ValueError):
        MancEmbodiedBody(conn=conn, mode="bad_mode")
    with pytest.raises(ValueError):
        MancEmbodiedBody(conn=conn, readout="bad_readout")


def test_manc_embodied_causality_and_coba_bounds():
    """Verify strict 5 ms neck/sensory causality, COBA [-80, 0] mV bounds, and zero future leakage."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    e_k = float(MANC_VNC_PARAMS["e_k_mv"])
    e_exc = float(MANC_VNC_PARAMS["e_exc_mv"])

    dn_a = np.zeros((300, 4), dtype=np.int8)
    dn_a[29, 0] = 1
    dn_b = dn_a.copy()
    dn_b[150, 0] = 1
    dn_b[155:210:15, 2] = 1

    ra = simulate_manc_embodied(dn_a, conn=conn, mode="compliant", record_traces=True)
    rb = simulate_manc_embodied(dn_b, conn=conn, mode="compliant", record_traces=True)

    assert e_k <= ra["v_min_mv"] <= ra["v_max_mv"] <= e_exc
    assert e_k <= rb["v_min_mv"] <= rb["v_max_mv"] <= e_exc
    # Future perturbation at t=150 ms leaves t < 150 ms bit-identical
    assert np.array_equal(ra["key_1ms"][:150], rb["key_1ms"][:150])
    assert np.array_equal(ra["cf_1ms"][:150], rb["cf_1ms"][:150])
    assert np.array_equal(ra["an_1ms"][:150], rb["an_1ms"][:150])
    assert np.array_equal(ra["feco_1ms"][:150], rb["feco_1ms"][:150])
    assert np.array_equal(ra["tilt_1ms"][:150], rb["tilt_1ms"][:150])

    # Verify 5 ms neck + 5 ms NMJ causality: spike at step 40 cannot produce AN/contact before step 45
    dn_step = np.zeros((100, 4), dtype=np.int8)
    dn_step[40, 3] = 1
    r_step = simulate_manc_embodied(dn_step, conn=conn, mode="tethered", record_traces=True)
    assert int(r_step["an_1ms"][:45].sum()) == 0
    assert float(r_step["cf_1ms"][:50].max()) == 0.0
    assert int(r_step["an_1ms"][45:].sum()) > 0
    assert float(r_step["cf_1ms"][50:].max()) > 5.0


def test_manc_embodied_open_loop_5_gates():
    """Verify all 5 open-loop 3D MuJoCo + MANC v1.2.3 gates pass."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    res = verify_open_loop_gates(conn)
    assert res["all_gates_passed"] is True, f"Gates failed: {res['gates']}"
    for gname, passed in res["gates"].items():
        assert passed is True, f"{gname} failed"

    d = res["details"]
    assert d["gate1_rest"]["sn_spikes"] == 0
    assert d["gate1_rest"]["in_spikes"] == 0
    assert d["gate1_rest"]["an_spikes"] == 0
    assert max(d["gate1_rest"]["peak_contact_n"]) == 0.0
    for nm in PLAYING_DN_NAMES:
        assert 20 <= d["gate2_3d_actuation_and_feco"]["single_spike_latency_ms"][nm] <= 35
        assert d["gate2_3d_actuation_and_feco"]["tap10hz_an_intact_spikes"][nm] > d["gate2_3d_actuation_and_feco"]["tap10hz_an_nofeco_spikes"][nm]
        assert d["gate3_sustained_and_ceiling"]["sustained_500ms_hold_ms"][nm] >= 480
        assert d["gate3_sustained_and_ceiling"]["taps_10hz_of_10"][nm] >= 9
        assert d["gate3_sustained_and_ceiling"]["taps_16hz_of_17"][nm] < 16
    assert d["gate4_commissural_crosstalk"]["contra_mn_ablated_sp"] == 0
    assert d["gate5_5ms_chunk_equivalence"]["modes"]["tethered"]["bit_exact"] is True
    assert d["gate5_5ms_chunk_equivalence"]["modes"]["compliant"]["bit_exact"] is True


def test_manc_embodied_throughput():
    """Verify MancEmbodiedBody.step_5ms runs cleanly faster than real-time on CPU."""
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    body = MancEmbodiedBody(conn=conn, mode="tethered", readout="selective_ensemble")
    dn = np.zeros((200, 5, 4), dtype=np.int8)  # 1.0 sim-s
    dn[::20, 0, :] = 1
    # Warmup call
    body.step_5ms(dn[0])
    body.reset()
    t0 = time.perf_counter()
    for f in range(200):
        body.step_5ms(dn[f])
    ms_per_sim_s = (time.perf_counter() - t0) * 1000.0
    assert ms_per_sim_s < 500.0, f"Throughput too slow: {ms_per_sim_s:.1f} ms/sim-s"


def test_archived_manc_embodied_results():
    """Verify archived results/manc-embodied-001 artifacts and 4-model benchmark integrity."""
    summary_path = OUT / "summary.json"
    study_path = OUT / "study.json"
    readme_path = OUT / "README.md"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.manc_embodied_fly` first to populate results/manc-embodied-001/")

    assert study_path.exists() and readme_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    study = json.loads(study_path.read_text(encoding="utf8"))

    assert study["name"] == "manc-embodied-001"
    assert summary["study"] == "manc-embodied-001"
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())

    dev = summary["dev_3seed_comparison"]
    assert set(dev.keys()) == {
        "stylized_20_1d",
        "stylized_20_mujoco_3d",
        "manc_1394_mujoco_3d_tethered",
    }
    manc_t = dev["manc_1394_mujoco_3d_tethered"]
    assert manc_t["singles"]["trained"]["lazer_acc"] > 0.30
    assert manc_t["singles"]["trained"]["exact_keys"] > 2.0 * manc_t["singles"]["rotated"]["exact_keys"]
    assert manc_t["singles"]["visual_off"]["lazer_acc"] < 0.01
    assert manc_t["chords_post"]["trained"]["lazer_acc"] > 0.30
    assert manc_t["song"]["av_sync"]["lazer_acc"] > manc_t["song"]["rotated"]["lazer_acc"]
    assert manc_t["song"]["visual_off"]["lazer_acc"] < 0.01
    assert manc_t["song"]["av_sync"]["an_spikes"] > 100

    comp = summary["compliant_7201"]
    assert comp["song"]["av_sync"]["max_abs_pitch_deg"] > 1.0
    assert comp["song"]["av_sync"]["an_spikes"] > 100
    assert comp["song"]["visual_off"]["lazer_acc"] < 0.01
