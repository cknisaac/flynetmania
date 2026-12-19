"""Fast unit tests for Layer 2 Embodied 3D Drosophila Leg Biomechanics (`synapses/embodied_fly_leg.py`)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from synapses.embodied_fly_leg import (
    FLY_ANATOMY,
    KEY_ACTUATION_NORM,
    KEY_NAMES,
    KEY_RELEASE_NORM,
    KEY_TRAVEL_M,
    LEG_NAMES,
    OUT,
    REAR_LEG_SPECS,
    build_fly_mjcf_xml,
    get_fly_model,
    run_open_loop_gates,
    simulate_embodied_legs,
)


def test_mjcf_model_structure_and_proportions():
    m_teth = get_fly_model("tethered")
    m_comp = get_fly_model("compliant")

    # 4 playing legs x 3 hinges + 2 rear stabilizing legs x 3 hinges + 4 keycap slides = 22 DoF tethered
    assert m_teth.nq == 22
    # Compliant mode adds 2-DoF thorax pitch & roll suspension -> 24 DoF
    assert m_comp.nq == 24
    assert m_teth.nu == 8  # 4 legs x (coxa_pitch + femur_tibia)
    assert m_comp.nu == 8

    # Verify all required joints & sensors exist by name
    for leg, key in zip(LEG_NAMES, KEY_NAMES):
        for jname in (f"coxa_pitch_{leg}", f"femur_tibia_{leg}", f"tibia_tarsus_{leg}", f"key_slide_{key}"):
            assert mujoco.mj_name2id(m_teth, mujoco.mjtObj.mjOBJ_JOINT, jname) >= 0
        for sname in (f"s_ft_pos_{leg}", f"s_ft_vel_{leg}", f"s_key_pos_{key}", f"s_load_{leg}"):
            assert mujoco.mj_name2id(m_teth, mujoco.mjtObj.mjOBJ_SENSOR, sname) >= 0

    for rname, _, _ in REAR_LEG_SPECS:
        assert mujoco.mj_name2id(m_teth, mujoco.mjtObj.mjOBJ_BODY, f"tarsus_{rname}") >= 0

    assert mujoco.mj_name2id(m_comp, mujoco.mjtObj.mjOBJ_JOINT, "thorax_pitch") >= 0
    assert mujoco.mj_name2id(m_comp, mujoco.mjtObj.mjOBJ_JOINT, "thorax_roll") >= 0

    # Verify NeuroMechFly v2 / Lobato-Rios et al. (2022) segment proportions (0.35, 0.70, 0.65, 0.55)
    segs = FLY_ANATOMY["segments_mm"]
    assert segs["coxa"] == pytest.approx(0.35)
    assert segs["trochanter_femur"] == pytest.approx(0.70)
    assert segs["tibia"] == pytest.approx(0.65)
    assert segs["tarsus"] == pytest.approx(0.55)
    assert KEY_TRAVEL_M == pytest.approx(0.010)
    assert KEY_ACTUATION_NORM == pytest.approx(0.45)
    assert KEY_RELEASE_NORM == pytest.approx(0.25)

    with pytest.raises(ValueError):
        build_fly_mjcf_xml(mode="invalid_mode")


def test_closed_loop_feco_and_strict_causality():
    # Perturbing DN input at t >= 600 ms must leave all prior 1 ms physical traces bit-identical
    dn_a = np.zeros((900, 4), dtype=np.float64)
    dn_a[299, 0] = 1.0  # t = 300 ms
    dn_b = dn_a.copy()
    dn_b[599, 0] = 1.0  # future spike at t = 600 ms
    dn_b[620:760:20, 2] = 1.0

    ra = simulate_embodied_legs(dn_a, mode="compliant", record_1ms=True)
    rb = simulate_embodied_legs(dn_b, mode="compliant", record_1ms=True)

    assert np.array_equal(ra["key_1ms"][:599], rb["key_1ms"][:599])
    assert np.array_equal(ra["cf_1ms"][:599], rb["cf_1ms"][:599])
    assert np.array_equal(ra["feco_1ms"][:599], rb["feco_1ms"][:599])
    assert np.array_equal(ra["tilt_1ms"][:599], rb["tilt_1ms"][:599])
    assert len(ra["downs"][0]) == 1
    assert len(rb["downs"][0]) == 2
    assert int(ra["downs"][0][0]) == int(rb["downs"][0][0])
    assert int(ra["ups"][0][0]) == int(rb["ups"][0][0])

    # Real MuJoCo FeCO feedback actively sharpens release vs ablated FeCO
    ra_nofeco = simulate_embodied_legs(dn_a, mode="tethered", ablate_feco=True)
    ra_intact = simulate_embodied_legs(dn_a, mode="tethered", ablate_feco=False)
    hold_intact = int(ra_intact["ups"][0][0] - ra_intact["downs"][0][0])
    hold_nofeco = int(ra_nofeco["ups"][0][0] - ra_nofeco["downs"][0][0])
    assert hold_intact < hold_nofeco


def test_all_six_open_loop_biomechanical_gates():
    res = run_open_loop_gates()
    assert res["all_passed"], f"Failed gates: {res['gates']}"
    for name, passed in res["gates"].items():
        assert passed is True, f"Gate {name} failed"

    m = res["measurements"]
    assert m["rest"]["presses"] == 0
    assert m["rest"]["max_contact_n"] == 0.0
    assert 18 <= m["single_twitch"]["actuation_latency_1ms"] <= 40
    assert 20 <= m["single_twitch"]["natural_hold_ms"] <= 65
    assert m["sustained_500ms_50hz"]["presses"] == 1
    assert m["sustained_500ms_50hz"]["natural_hold_ms"] >= 480
    assert m["tempo_stress_test"]["frequencies"]["5Hz"]["separated_taps"] == 10
    assert m["tempo_stress_test"]["frequencies"]["10Hz"]["separated_taps"] == 10
    assert m["tempo_stress_test"]["frequencies"]["20Hz"]["separated_taps"] < 10
    assert m["tethered_vs_compliant"]["chord_L1_L2_ipsi"]["tethered"]["max_abs_roll_deg"] == 0.0
    assert m["tethered_vs_compliant"]["chord_L1_L2_ipsi"]["compliant"]["max_abs_roll_deg"] > 1.5
    assert m["tethered_vs_compliant"]["quad_4key"]["compliant"]["max_abs_pitch_deg"] > 1.5


def test_archived_results_and_video_artifacts():
    summary_path = OUT / "summary.json"
    study_path = OUT / "study.json"
    readme_path = OUT / "README.md"
    video_path = OUT / "embodied_7201.mp4"
    if not summary_path.exists():
        pytest.skip("Run `python -m synapses.embodied_fly_leg` first to populate results/embodied-leg-001/")

    assert study_path.exists()
    assert readme_path.exists()
    assert video_path.exists()
    assert video_path.stat().st_size < 8 * 1024 * 1024  # compact H.264 < 8 MB

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    assert summary["open_loop_gates"]["all_passed"] is True
    assert all(summary["benchmark"]["bit_identical_dn_checks"].values())
    assert summary["video"]["decoded_frames_verified"] == summary["video"]["frames"] > 100
