"""Tests for the open-loop MBON -> relay -> DN -> edge-triggered key-down circuit."""
import subprocess
import sys

import numpy as np
import pytest

from behavior.records import verify_events
from synapses.motor_circuit import (
    DEFAULT_PARAMS,
    DRIVE_LEVELS,
    OUT,
    edge_triggered_actuator,
    load_visual_streams,
    simulate_pathway,
    verify_archive,
)


@pytest.mark.parametrize("pathway", ["dnp42", "dnp10"])
def test_strict_causality(pathway):
    """Perturbing future visual or MBON frames must not alter any earlier state or event."""
    streams, _ = load_visual_streams()
    vis_a = streams[pathway]["800_819"].copy()
    vis_b = vis_a.copy()
    cutoff = 190  # t = 950 ms (index 189 is inclusive; perturb strictly future indices >= 190)
    vis_b[cutoff:] = vis_b[cutoff:] * 3.5 + 0.25

    mbon_a = np.ones((len(vis_a), 3), dtype=np.float64)
    mbon_b = mbon_a.copy()
    mbon_b[cutoff:, :] = 0.05

    res_a = simulate_pathway(vis_a, pathway=pathway, condition="intact", mbon_drive=mbon_a)
    res_b = simulate_pathway(vis_b, pathway=pathway, condition="intact", mbon_drive=mbon_b)

    for key in ("mbon20", "lhcent11", "ves013", "dn"):
        np.testing.assert_array_equal(res_a[key][:cutoff], res_b[key][:cutoff])

    cutoff_ms = cutoff * DEFAULT_PARAMS.dt_ms
    cmds_a = res_a["commands"][res_a["commands"] <= cutoff_ms]
    cmds_b = res_b["commands"][res_b["commands"] <= cutoff_ms]
    np.testing.assert_array_equal(cmds_a, cmds_b)


def test_single_press_hysteresis_and_refractory():
    """Sustained 500 ms supra-threshold DN burst emits exactly 1 legal key press."""
    n = 400
    # 500 ms sustained burst at 1.8 (well above theta_on=1.0), then return to 0.0
    dn = np.zeros(n, dtype=np.float64)
    dn[99:199] = 1.8
    ev = edge_triggered_actuator(dn)
    verify_events(ev, np.empty(0, np.int64), np.empty(0, np.int64), 0, 20, 0)
    assert len(ev["down"]) == 1
    assert int(ev["commands"][0]) == 500
    assert int(ev["down"][0]) == 520
    assert int(ev["up"][0]) == 530
    assert ev["released_cleanly"] is True

    # Hovering above theta_off=0.5 (e.g. 0.65) after a burst must NOT re-arm
    dn_hover = np.zeros(n, dtype=np.float64)
    dn_hover[40:80] = 1.6
    dn_hover[80:160] = 0.65
    dn_hover[160:220] = 1.6
    ev_hover = edge_triggered_actuator(dn_hover)
    assert len(ev_hover["down"]) == 1

    # Full return below theta_off=0.5 re-arms for a second distinct burst
    dn_two = np.zeros(n, dtype=np.float64)
    dn_two[40:80] = 1.6
    dn_two[80:160] = 0.2
    dn_two[160:220] = 1.6
    ev_two = edge_triggered_actuator(dn_two)
    verify_events(ev_two, np.empty(0, np.int64), np.empty(0, np.int64), 0, 20, 0)
    assert len(ev_two["down"]) == 2
    assert ev_two["released_cleanly"] is True

    # Rapid dip below theta_off and immediate re-crossing inside 70 ms refractory is blocked
    dn_fast = np.zeros(n, dtype=np.float64)
    dn_fast[40:43] = 1.6   # cmd at t=205 ms, free at t=275 ms
    dn_fast[43:46] = 0.0   # re-arms at t=220 ms
    dn_fast[46:49] = 1.6   # t=235..245 ms (< 275 ms, still in refractory)
    ev_fast = edge_triggered_actuator(dn_fast)
    verify_events(ev_fast, np.empty(0, np.int64), np.empty(0, np.int64), 0, 20, 0)
    assert len(ev_fast["down"]) == 1


def test_bidirectional_mbon_sign_and_relay_causality():
    """Low MBON drive disinhibits DNp42, high suppresses it; silencing relay removes control."""
    streams, _ = load_visual_streams()
    moving_keys = [f"{s}_{m}" for s in (650, 800, 950) for m in (818, 819, 820)]

    # DNp42 intact: low (LTD) > neutral > high (LTP)
    peaks_42 = {}
    taps_42 = {}
    for lvl, d in DRIVE_LEVELS.items():
        res_list = [
            simulate_pathway(streams["dnp42"][k], pathway="dnp42", condition="intact", mbon_drive=d)
            for k in moving_keys
        ]
        peaks_42[lvl] = float(np.mean([r["dn"].max() for r in res_list]))
        taps_42[lvl] = sum(len(r["down"]) for r in res_list)
    assert peaks_42["low"] > peaks_42["neutral"] > peaks_42["high"]
    assert taps_42["low"] > taps_42["neutral"] > taps_42["high"]

    # DNp42 relay-disabled (MBON20 silenced): disinhibited and invariant to MBON drive
    rel_low = simulate_pathway(
        streams["dnp42"]["800_819"], pathway="dnp42", condition="relay_disabled", mbon_drive=0.3
    )
    rel_hi = simulate_pathway(
        streams["dnp42"]["800_819"], pathway="dnp42", condition="relay_disabled", mbon_drive=1.7
    )
    intact_neu = simulate_pathway(
        streams["dnp42"]["800_819"], pathway="dnp42", condition="intact", mbon_drive=1.0
    )
    np.testing.assert_array_equal(rel_low["dn"], rel_hi["dn"])
    assert rel_low["dn"].max() > intact_neu["dn"].max()

    # Cholinergic MBON12 alone disinhibits DNp42 regardless of MBON05 glutamatergic sign
    for s05 in (1.0, -1.0):
        r_low = simulate_pathway(
            streams["dnp42"]["800_819"],
            pathway="dnp42",
            condition="intact",
            mbon_vector=(1.0, 0.3, 0.3),
            mbon05_sign=s05,
        )
        r_hi = simulate_pathway(
            streams["dnp42"]["800_819"],
            pathway="dnp42",
            condition="intact",
            mbon_vector=(1.0, 1.7, 1.7),
            mbon05_sign=s05,
        )
        assert r_low["dn"].max() > r_hi["dn"].max()

    # DNp10 relay-disabled (VES013 silenced): lowered peak and invariant to MBON drive
    d10_rel_low = simulate_pathway(
        streams["dnp10"]["800_818"], pathway="dnp10", condition="relay_disabled", mbon_drive=0.3
    )
    d10_rel_hi = simulate_pathway(
        streams["dnp10"]["800_818"], pathway="dnp10", condition="relay_disabled", mbon_drive=1.7
    )
    d10_intact = simulate_pathway(
        streams["dnp10"]["800_818"], pathway="dnp10", condition="intact", mbon_drive=1.0
    )
    np.testing.assert_array_equal(d10_rel_low["dn"], d10_rel_hi["dn"])
    assert d10_rel_low["dn"].max() < d10_intact["dn"].max()


@pytest.mark.parametrize("pathway", ["dnp42", "dnp10"])
def test_spontaneous_baseline_and_visual_disconnect(pathway):
    """Stripe-only controls are quiet and visual-disconnect restores baseline behavior."""
    streams, _ = load_visual_streams()
    for mix in (818, 819, 820):
        stripe = simulate_pathway(
            streams[pathway][f"0_{mix}"], pathway=pathway, condition="intact", mbon_drive=1.0
        )
        assert len(stripe["down"]) == 0
    for speed in (650, 800, 950):
        for mix in (818, 819, 820):
            disc = simulate_pathway(
                streams[pathway][f"{speed}_{mix}"],
                pathway=pathway,
                condition="visual_disconnect",
                mbon_drive=1.0,
            )
            assert len(disc["down"]) == 0


def test_archive_cli_verify():
    """Verify results/motor-circuit-001 archive both in-process and via CLI --verify."""
    verify_archive(OUT)
    proc = subprocess.run(
        [sys.executable, "-m", "synapses.motor_circuit", "--verify"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "motor-circuit-001 verified" in proc.stdout
