"""Tests for the single-fly 4-DN FlyWire v783 connectome and spiking VNC/muscle switch."""
import os
from pathlib import Path
import pytest
import numpy as np

from synapses.vnc_motor import (
    OUT,
    VNC_PARAMS,
    run_vnc_motor_audit,
    simulate_vnc_muscle_switch,
    verify_switch_events,
)

HAS_CACHE = (Path(os.environ.get("VISUAL_KC_CACHE", ".cache/visual-002")) / "connections_princeton.csv.gz").exists()


def test_vnc_muscle_switch_causality_and_hysteresis():
    """Modifying future DN spikes must not change past force or switch events."""
    p = VNC_PARAMS
    sp_a = np.zeros(2000, dtype=np.int8)
    sp_a[499] = 1
    sp_b = sp_a.copy()
    sp_b[1200] = 1

    da, ua, fa, mna = simulate_vnc_muscle_switch(
        sp_a, p["v_rest"], p["v_th"], p["v_reset"],
        int(p["neck_delay_ms"]), int(p["nmj_delay_ms"]),
        p["tau_mn_m_s"], p["tau_dn_syn_s"], p["g_dn_to_mn_mv"], int(p["mn_ref_steps"]),
        p["tau_ca_s"], p["tau_force_s"], p["f_on"], p["f_off"], int(p["min_release_ms"]),
    )
    db, ub, fb, mnb = simulate_vnc_muscle_switch(
        sp_b, p["v_rest"], p["v_th"], p["v_reset"],
        int(p["neck_delay_ms"]), int(p["nmj_delay_ms"]),
        p["tau_mn_m_s"], p["tau_dn_syn_s"], p["g_dn_to_mn_mv"], int(p["mn_ref_steps"]),
        p["tau_ca_s"], p["tau_force_s"], p["f_on"], p["f_off"], int(p["min_release_ms"]),
    )
    np.testing.assert_array_equal(fa[:240], fb[:240])
    assert len(da) == 1 and len(db) == 2
    assert int(da[0]) == int(db[0]) == 520  # 20 ms latency matching Ache et al. 21 +/- 4 ms
    assert verify_switch_events(db, ub, int(p["min_release_ms"]))


@pytest.mark.skipif(not HAS_CACHE, reason="FlyWire v783 cache not present")
def test_vnc_motor_audit_verify():
    assert (OUT / "summary.json").exists()
    summary = run_vnc_motor_audit(verify=True)
    assert summary["all_gates_passed"] is True
    assert summary["vnc_measurements"]["single_spike_latency_ms"] == 20
    assert summary["vnc_measurements"]["burst_500ms_presses"] == 1
    assert summary["vnc_measurements"]["rapid_125ms_taps_detected"] == 8
