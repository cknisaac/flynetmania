"""Tests for the biophysical Drosophila VNC premotor, size-principle motor pool,
antagonist extensor, and FeCO proprioceptive feedback module (`vnc-premotor-001`).
"""
from __future__ import annotations

from numba import njit
import numpy as np

from behavior.records import replay_score
from synapses.vnc_motor import verify_switch_events
from synapses.vnc_premotor_circuit import (
    OUT,
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    run_vnc_premotor_audit,
    simulate_vnc_premotor_switch,
    vnc_premotor_step_1ms,
)


def test_silent_tonic_extensor_posture():
    """0 DN spikes -> 0 presses, 0 flexor spikes, ~10 Hz tonic MN_ext holds tibia lifted."""
    res = simulate_vnc_premotor_switch(np.zeros(5000, dtype=np.float64))
    assert len(res["downs"]) == 0
    assert len(res["ups"]) == 0
    assert res["spikes"]["in_exc"] == 0
    assert res["spikes"]["in_inh"] == 0
    assert res["spikes"]["mn_slow"] == 0
    assert res["spikes"]["mn_fast"] == 0
    ext_hz = res["spikes"]["mn_ext"] / 5.0
    assert 8.0 <= ext_hz <= 12.0
    assert res["x_joint_peak"] <= 0.0
    assert res["x_joint_min"] < -0.02


def test_size_principle_recruitment():
    """Weak/low-rate DN drive recruits MN_slow before MN_fast without false switch closure."""
    # 10 Hz weak DN drive
    sp_weak = np.zeros(2000, dtype=np.float64)
    sp_weak[500:1500:100] = 0.50
    rw = simulate_vnc_premotor_switch(sp_weak)
    assert rw["spikes"]["mn_slow"] > 0
    assert rw["spikes"]["mn_fast"] == 0
    assert len(rw["downs"]) == 0
    assert rw["x_joint_peak"] < VNC_PREMOTOR_PARAMS["x_on"]

    # Stray single weak noise pulse
    sp_noise = np.zeros(2000, dtype=np.float64)
    sp_noise[999] = 0.50
    rn = simulate_vnc_premotor_switch(sp_noise)
    assert rn["spikes"]["mn_slow"] == 1
    assert rn["spikes"]["mn_fast"] == 0
    assert len(rn["downs"]) == 0

    # Strong DN spike recruits MN_slow earlier than MN_fast
    sp_strong = np.zeros(2000, dtype=np.float64)
    sp_strong[999] = 1.0
    rs = simulate_vnc_premotor_switch(sp_strong)
    assert rs["spikes"]["mn_slow"] >= 1
    assert rs["spikes"]["mn_fast"] >= 1
    assert 1000 < rs["first_spike_ms"]["mn_slow"] < rs["first_spike_ms"]["mn_fast"]


def test_single_twitch_latency_release_and_marvelous_hit():
    """Single strong DN spike -> 15-25 ms latency, 25-65 ms natural hold, Marvelous hit."""
    min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])
    sp_one = np.zeros(2500, dtype=np.float64)
    sp_one[999] = 1.0
    r = simulate_vnc_premotor_switch(sp_one)
    assert len(r["downs"]) == 1
    assert verify_switch_events(r["downs"], r["ups"], min_rel)
    lat = int(r["downs"][0] - 1000)
    hold = int(r["ups"][0] - r["downs"][0])
    assert 15 <= lat <= 25
    assert 25 <= hold <= 65

    rs = replay_score(r["downs"], np.array([1020], dtype=np.int64), np.empty(0, dtype=np.int64), 2, 0)
    assert int(rs[0, 1]) == 0  # Marvelous hit

    # Phase invariance across tonic 10 Hz extensor cycle
    for off in range(0, 100, 10):
        sp_ph = np.zeros(2500, dtype=np.float64)
        t0 = 1000 + off
        sp_ph[t0 - 1] = 1.0
        rph = simulate_vnc_premotor_switch(sp_ph)
        assert len(rph["downs"]) == 1
        assert 15 <= int(rph["downs"][0] - t0) <= 25
        assert 25 <= int(rph["ups"][0] - rph["downs"][0]) <= 65

    # Physiological doublet -> 1 clean press, zero chatter
    sp_dbl = np.zeros(2500, dtype=np.float64)
    sp_dbl[999] = 1.0
    sp_dbl[1011] = 1.0
    rd = simulate_vnc_premotor_switch(sp_dbl)
    assert len(rd["downs"]) == 1
    assert verify_switch_events(rd["downs"], rd["ups"], min_rel)
    assert 15 <= int(rd["downs"][0] - 1000) <= 25
    assert 25 <= int(rd["ups"][0] - rd["downs"][0]) <= 65


def test_antagonist_and_feco_damping_ablations():
    """Ablating FeCO or MN_ext slows release and increases mechanical overshoot."""
    sp = np.zeros(2500, dtype=np.float64)
    sp[999] = 1.0
    r_intact = simulate_vnc_premotor_switch(sp, ablate_ext=False, ablate_feco=False)
    r_no_feco = simulate_vnc_premotor_switch(sp, ablate_ext=False, ablate_feco=True)
    r_no_ext = simulate_vnc_premotor_switch(sp, ablate_ext=True, ablate_feco=False)

    hold_intact = int(r_intact["ups"][0] - r_intact["downs"][0])
    hold_no_feco = int(r_no_feco["ups"][0] - r_no_feco["downs"][0])
    hold_no_ext = int(r_no_ext["ups"][0] - r_no_ext["downs"][0])

    assert hold_intact < hold_no_feco < hold_no_ext
    assert r_intact["x_joint_peak"] < r_no_feco["x_joint_peak"] < r_no_ext["x_joint_peak"]
    assert r_intact["spikes"]["mn_ext"] > r_no_feco["spikes"]["mn_ext"]
    assert r_no_ext["spikes"]["mn_ext"] == 0


def test_sustained_burst_no_chatter():
    """500 ms 50 Hz DN burst -> exactly 1 held press (> 450 ms), 0 chatter."""
    min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])
    sp_burst = np.zeros(3000, dtype=np.float64)
    sp_burst[999:1500:20] = 1.0
    rb = simulate_vnc_premotor_switch(sp_burst)
    assert len(rb["downs"]) == 1
    assert verify_switch_events(rb["downs"], rb["ups"], min_rel)
    hold = int(rb["ups"][0] - rb["downs"][0])
    assert hold > 450


def test_rapid_song_tempo_separation():
    """125 ms (8 Hz) -> 8/8 taps and 100 ms (10 Hz) -> 10/10 cleanly separated taps."""
    min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])
    for isi, count in ((125, 8), (100, 10)):
        sp = np.zeros(3000, dtype=np.float64)
        times = [500 + isi * i for i in range(count)]
        for tt in times:
            sp[tt - 1] = 1.0
        r = simulate_vnc_premotor_switch(sp)
        assert len(r["downs"]) == count
        assert verify_switch_events(r["downs"], r["ups"], min_rel)
        lats = [int(r["downs"][i] - times[i]) for i in range(count)]
        assert all(15 <= lat <= 25 for lat in lats)


def test_strict_causality():
    """Future DN spikes must not alter past 1 ms/5 ms muscle, FeCO, or switch outputs."""
    sp_a = np.zeros(2000, dtype=np.float64)
    sp_a[499] = 1.0
    sp_b = sp_a.copy()
    sp_b[1199] = 1.0
    sp_b[1400:1700:20] = 1.0

    ra = simulate_vnc_premotor_switch(sp_a)
    rb = simulate_vnc_premotor_switch(sp_b)

    np.testing.assert_array_equal(ra["x_joint_1ms"][:1199], rb["x_joint_1ms"][:1199])
    cut_5ms = 1195 // 5
    for key in ("x_joint_5ms", "f_slow_5ms", "f_fast_5ms", "f_ext_5ms", "feco_pos_5ms", "feco_vel_5ms"):
        np.testing.assert_array_equal(ra[key][:cut_5ms], rb[key][:cut_5ms])
    assert len(ra["downs"]) == 1
    assert len(rb["downs"]) >= 2
    assert int(ra["downs"][0]) == int(rb["downs"][0]) == 520
    assert int(ra["ups"][0]) == int(rb["ups"][0])


@njit
def _run_4channel_dropin(dn_4ch, state, neck_buf, nmj_s, nmj_f, nmj_e, coeffs):
    n_ms = dn_4ch.shape[1]
    out_x = np.empty((4, n_ms), dtype=np.float32)
    for step in range(n_ms):
        for k in range(4):
            xj, _, _, _, _, _ = vnc_premotor_step_1ms(
                state[k], neck_buf[k], nmj_s[k], nmj_f[k], nmj_e[k],
                step, dn_4ch[k, step], coeffs,
            )
            out_x[k, step] = xj
    return out_x


def test_dropin_4channel_njit_step_integration():
    """Core @njit step drops directly into a 4-channel loop with exact single-leg parity."""
    dn_4ch = np.zeros((4, 1500), dtype=np.float64)
    dn_4ch[0, 399] = 1.0          # single strong spike
    dn_4ch[1, 399:900:100] = 0.50 # weak slow-only drive
    dn_4ch[2, 399:900:20] = 1.0   # 500 ms 50 Hz burst
    # channel 3 remains completely silent

    state, neck_buf, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
    coeffs = pack_vnc_premotor_coeffs()
    x_4ch = _run_4channel_dropin(dn_4ch, state, neck_buf, nmj_s, nmj_f, nmj_e, coeffs)

    for k in range(4):
        ref = simulate_vnc_premotor_switch(dn_4ch[k])
        np.testing.assert_array_equal(x_4ch[k], ref["x_joint_1ms"])


def test_vnc_premotor_audit_verify():
    """Archived results/vnc-premotor-001/summary.json matches fresh audit and passes all gates."""
    assert (OUT / "summary.json").exists()
    assert (OUT / "README.md").exists()
    summary = run_vnc_premotor_audit(verify=True)
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert summary["measurements"]["single_twitch"]["latency_ms"] == 20
    assert summary["measurements"]["rapid_song_tempo"]["tap_125ms_8hz_count"] == 8
    assert summary["measurements"]["rapid_song_tempo"]["tap_100ms_10hz_count"] == 10
