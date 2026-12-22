import math

import numpy as np
import pytest
import torch

from synapses.pure_bio_complete_fly import PURE_BIO_139K_PARAMS
from synapses.wave2_eligibility import Wave2EligiblePlasticity
from synapses.wave2_feedback import EXCESS_PRESS_PULSE


def _sim_pure_bio_dan_trace(t_us_ms: int, pulse_val: float, dur_ms: int = 450, gk_ton_ppl1: float = 0.25):
    """Exact 1 ms LIF + Tsodyks-Markram + Michaelis-Menten dDAT ODE matching PureBio139kBrain."""
    p = PURE_BIO_139K_PARAMS
    n_pool = 4
    v = np.full(n_pool, float(p["v_rest_mv"]), dtype=np.float64)
    ahp = np.zeros(n_pool, dtype=np.float64)
    ref = np.zeros(n_pool, dtype=np.float64)
    gk_ton = np.full(n_pool, gk_ton_ppl1 if pulse_val < 0 else 0.0, dtype=np.float64)
    u_ves = np.full(n_pool, float(p["da_u0"]), dtype=np.float64)
    x_ves = np.ones(n_pool, dtype=np.float64)
    g_us = 0.0
    s_dan = 0.0
    r_rest = 2.0
    q_in_rest = 4.0 * r_rest * (float(p["gamma_da_max_uM"]) * float(p["da_u0"]))
    lam_lin = (float(p["ddat_scale"]) * float(p["ddat_vmax_uM_s"]) / float(p["ddat_km_uM"])) + float(p["ddat_k_diff_s"])
    c0_da = q_in_rest / max(lam_lin, 1e-6)
    c_da = c0_da
    inv_tau = 1.0 / float(p["tau_m_ms"])
    q_us = math.exp(-1.0 / float(p["tau_us_ms"]))
    q_dan = math.exp(-1.0 / float(p["tau_dan_syn_ms"]))
    q_ahp = math.exp(-1.0 / float(p["tau_ahp_ms"]))
    q_fac = math.exp(-1.0 / float(p["tau_da_fac_ms"]))
    q_rec = math.exp(-1.0 / float(p["tau_da_rec_ms"]))
    gamma = float(p["gamma_da_max_uM"])
    da_u0 = float(p["da_u0"])
    trace_5ms = []
    tot_sp = 0
    for ms in range(dur_ms):
        if ms == t_us_ms:
            g_us += abs(pulse_val) * float(p["g_us_exc"])
        g_us *= q_us
        s_dan *= q_dan
        ahp *= q_ahp
        active = ref <= 0.0
        ref = np.maximum(0.0, ref - 1.0)
        gi_d = s_dan * float(p["g_dan_to_dan"])
        gk = ahp + gk_ton
        num = v + inv_tau * (float(p["v_rest_mv"]) + gi_d * float(p["e_inh_mv"]) + gk * float(p["e_k_mv"]))
        den = 1.0 + inv_tau * (1.0 + g_us + gi_d + gk)
        v = np.where(active, num / den, v)
        sp = (v >= float(p["v_th_mv"])) & active
        v = np.where(sp, float(p["v_reset_mv"]), v)
        ref = np.where(sp, float(p["t_ref_ms"]), ref)
        ahp += sp * float(p["dg_ahp_dan"])
        u_ves = da_u0 + q_fac * (u_ves - da_u0)
        x_ves = 1.0 - q_rec * (1.0 - x_ves)
        u_ves = np.where(sp, u_ves + da_u0 * (1.0 - u_ves), u_ves)
        rel = np.where(sp, u_ves * x_ves * gamma, 0.0).sum()
        x_ves = np.where(sp, x_ves * (1.0 - u_ves), x_ves)
        n_sp = int(sp.sum())
        tot_sp += n_sp
        s_dan += n_sp / float(n_pool)
        c_next = c_da + rel + q_in_rest * 0.001
        denom = 1.0 + 0.001 * (
            float(p["ddat_scale"]) * float(p["ddat_vmax_uM_s"]) / (float(p["ddat_km_uM"]) + c_next)
            + float(p["ddat_k_diff_s"])
        )
        c_da = c_next / denom
        if (ms + 1) % 5 == 0:
            trace_5ms.append(c_da)
    return np.asarray(trace_5ms, dtype=np.float64), float(c0_da), tot_sp


@pytest.mark.parametrize("mode", ["global_da", "compartment_da"])
def test_omission_and_false_press_have_distinct_effects(mode):
    def run(press):
        p = Wave2EligiblePlasticity([0, 0], [0, 0], [], [], mode=mode,
                                    kc_pol=[1, -1], baseline_da=0.0)
        initial = p.kc_w.clone()
        for t in range(400):
            pulse = 0.1 if t % 40 < 8 else 0.0
            da = torch.tensor([0., 0., 0., 0., pulse, pulse, pulse, pulse])
            p.step([1], [], da, kc_calcium=[2.0],
                   dn_spikes=[press if t % 8 == 0 else 0, 0, 0, 0])
        return p.kc_w - initial

    omitted, false_press = run(0), run(1)
    # PPL1 on a wait and on a press has opposite effects.
    assert omitted[0] > 0 and false_press[0] < 0
    assert omitted[1] < 0 and false_press[1] > 0


@pytest.mark.parametrize("mode", ["compartment_da", "global_da"])
def test_four_event_exact_ode_signs_with_dan_ddat_latency(mode):
    """C2 mandatory ODE verification with realistic PureBio139kBrain DAN/dDAT latency."""
    def run_event(dn_t, us_t, pulse):
        c_tr, c0, n_dan_sp = _sim_pure_bio_dan_trace(us_t, pulse, dur_ms=450)
        pl = Wave2EligiblePlasticity([0, 0], [0, 0], [], [], mode=mode, kc_pol=[1.0, -1.0], baseline_da=c0)
        w0 = pl.kc_w.clone()
        for f, cval in enumerate(c_tr):
            t_ms = f * 5
            ca = 2.0 if t_ms < 40 else 2.0 * math.exp(-(t_ms - 40) / 50.0)
            da = [c0] * 8
            if pulse > 0:
                da[0] = float(cval)
                if mode == "global_da":
                    da[:4] = [float(cval)] * 4
            else:
                da[4] = float(cval)
                if mode == "global_da":
                    da[4:] = [float(cval)] * 4
            dn = [1, 0, 0, 0] if (dn_t is not None and t_ms == dn_t) else [0, 0, 0, 0]
            pl.step([1 if t_ms < 40 else 0], [], da, kc_calcium=[ca], dn_spikes=dn)
        dw = (pl.kc_w - w0).tolist()
        return dw[0], dw[1], n_dan_sp

    # 1. hit (PAM burst at +35 ms): reinforce tapping
    dw_app, dw_avd, hit_sp = run_event(0, 35, +0.984)
    assert hit_sp >= 1 and dw_app > 0.0 and dw_avd < 0.0

    # 2. miss (no DN spike, PPL1 burst at +125 ms): omission recovery
    dw_app, dw_avd, miss_sp = run_event(None, 125, -1.0)
    assert miss_sp >= 1 and dw_app > 0.0 and dw_avd < 0.0

    # 3. false_tap (DN spike at 0, early-miss PPL1 at +35 ms): strictly suppress tapping!
    dw_app, dw_avd, ft_sp = run_event(0, 35, -1.0)
    assert ft_sp >= 1 and dw_app < 0.0 and dw_avd > 0.0

    # 4. excess_press (DN spike at 0, unjudged excess PPL1 at +35 ms): real PPL1 spikes & suppress tapping!
    dw_app, dw_avd, ex_sp = run_event(0, 35, EXCESS_PRESS_PULSE)
    assert ex_sp >= 1 and dw_app < 0.0 and dw_avd > 0.0


def test_reafference_window_covers_false_tap_and_avoids_265ms_lockout():
    """R2: 2-stage reafference gate keeps 0..30 ms dead-time open, locks 35..170 ms, and unlocks by 190 ms."""
    p = Wave2EligiblePlasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0])
    # Fire DN on channel 0 at t=0.
    p.step([1], [], [0.0] * 8, kc_calcium=[2.0], dn_spikes=[1, 0, 0, 0])
    reaff_by_ms = {}
    for step_idx in range(1, 45):  # 5..220 ms
        t_ms = step_idx * 5
        p.step([1], [], [0.0] * 8, kc_calcium=[2.0], dn_spikes=[0, 0, 0, 0])
        reaff_by_ms[t_ms] = float(p.motor_trace[0])
    # Pre-reafference dead-time (<= 30 ms) stays below threshold so in-flight prior misses are not inverted.
    assert reaff_by_ms[25] < p.tap_suppress_thresh
    # False-tap / excess-press feedback window (35..170 ms) is strictly locked out.
    for t_ms in range(35, 175, 5):
        assert reaff_by_ms[t_ms] >= p.tap_suppress_thresh, f"reafference dropped early at {t_ms} ms"
    # Unlocks well before the old 265.6 ms lockout.
    assert reaff_by_ms[190] < p.tap_suppress_thresh


def test_aud_learn_false_prevents_audio_weight_drift():
    p = Wave2EligiblePlasticity([0], [0], [0], [0], mode="compartment_da", kc_pol=[1.0], aud_pol=[-1.0])
    w_aud0 = p.aud_w.clone()
    ws_aud0 = p.aud_w_slow.clone()
    for _ in range(80):
        p.step([2], [2], [0.4, 0, 0, 0, 0, 0, 0, 0], dn_spikes=[1, 0, 0, 0], aud_learn=False)
    assert torch.equal(p.aud_w, w_aud0)
    assert torch.equal(p.aud_w_slow, ws_aud0)


def test_trace_reset_global_da_and_local_efference_copy():
    """R2: global_da broadcasts 1-channel DA while keeping motor efference copy local per compartment."""
    # 1. Dopamine is strictly 1-channel global (permuting active DA pool gives identical weights).
    p_da0 = Wave2EligiblePlasticity([0], [0], [], [], mode="global_da", kc_pol=[1.0])
    p_da2 = Wave2EligiblePlasticity([0], [0], [], [], mode="global_da", kc_pol=[1.0])
    for tk in range(30):
        da0 = np.array([0., 0., 0., 0., 0.5, 0., 0., 0.]) if tk >= 7 else np.zeros(8)
        da2 = np.array([0., 0., 0., 0., 0., 0., 0.5, 0.]) if tk >= 7 else np.zeros(8)
        dn = [1, 0, 0, 0] if tk == 0 else [0, 0, 0, 0]
        p_da0.step([1], [], da0, kc_calcium=[2.0], dn_spikes=dn)
        p_da2.step([1], [], da2, kc_calcium=[2.0], dn_spikes=dn)
    torch.testing.assert_close(p_da0.kc_w, p_da2.kc_w)

    # 2. Motor efference copy is local: tapping lane 2 does NOT latch lane 0 eligibility or invert lane 0 miss.
    p_local = Wave2EligiblePlasticity([0, 0], [0, 0], [], [], mode="global_da", kc_pol=[1.0, -1.0])
    w0 = p_local.kc_w.clone()
    for tk in range(40):
        da = np.array([0., 0., 0., 0., 0.4, 0.4, 0.4, 0.4]) if 10 <= tk < 20 else np.zeros(8)
        p_local.step([1], [], da, kc_calcium=[2.0], dn_spikes=[0, 0, 1, 0])
    assert float(p_local.kc_eligibility.abs().max()) == 0.0
    assert float(p_local.kc_w[0]) > float(w0[0])
    assert float(p_local.kc_w[1]) < float(w0[1])

    p_da0.reset_eligibility_()
    assert not torch.any(p_da0.motor_trace)
    assert not torch.any(p_da0.recent_tap)
    assert not torch.any(p_da0.kc_eligibility)


@pytest.mark.parametrize("mode", ["compartment_da", "global_da"])
def test_r1_r2_dense_8nps_and_same_key_jacks_no_inversion(mode):
    """R1 + R2: 8 NPS pure-hit & always-miss lanes and 150/200/300 ms same-key jacks all have correct signs."""
    from synapses.osu_mania_fly_arena import OsuChart, OsuNote, TimingPoint as OsuTimingPoint
    from synapses.wave2_feedback import Feedback

    def sim_da(pulses_by_tick, n_ticks):
        da = np.full((n_ticks, 8), 0.015, dtype=np.float32)
        g_us = np.zeros(8, dtype=np.float32)
        c = np.full(8, 0.015, dtype=np.float32)
        q_us, q_da = math.exp(-5.0 / 65.0), math.exp(-5.0 / 55.0)
        for t in range(n_ticks):
            if t in pulses_by_tick:
                p = pulses_by_tick[t]
                for k in range(4):
                    if p[k] > 0:
                        g_us[k] += float(p[k])
                    elif p[k] < 0:
                        g_us[4 + k] += float(-p[k])
            rel = np.maximum(0.0, g_us - 0.15) * 0.45
            c = 0.015 + (c - 0.015) * q_da + rel
            g_us *= q_us
            da[t] = c
        return da

    # 1. Sustained 8 NPS (10 s): lanes 0..2 hit, lane 3 always misses.
    n_ticks = 2000
    notes = [OsuNote(i % 4, i % 4, i * 125, i * 125, False) for i in range(1, 75)]
    fb = Feedback(OsuChart("t", "t", "t", "t", 9.0, 8.0, 4, notes, [OsuTimingPoint(0, 500, True)]), 0, mode)
    kc_by_tick, dn_by_tick, downs_at, pulses = {}, {}, {}, {}
    for n in notes:
        for dt_k in (-25, -20, -15, -10, -5, 0):
            tk = (n.start_ms + dt_k) // 5
            if 0 <= tk < n_ticks:
                kc_by_tick.setdefault(tk, np.zeros(4, np.float32))[n.lane] = 1.0
        if n.lane != 3:
            dn_by_tick.setdefault((n.start_ms - 30) // 5, np.zeros(4, np.float32))[n.lane] = 1.0
            downs_at.setdefault(n.start_ms // 5, [False] * 4)[n.lane] = True
    for tk in range(n_ticks):
        p = fb.step(5 * (tk + 1), downs_at.get(tk, [False] * 4), [False] * 4)
        if np.any(p):
            pulses[tk + 1] = np.full(4, float(p), np.float32) if mode == "global_da" else np.asarray(p, np.float32)
    da_seq = sim_da(pulses, n_ticks)
    pl = Wave2EligiblePlasticity(
        [0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 3, 3], [], [],
        mode=mode, kc_pol=[1.0, -1.0] * 4, baseline_da=0.015,
    )
    w0 = pl.kc_w.clone()
    for tk in range(n_ticks):
        pl.step(kc_by_tick.get(tk, np.zeros(4, np.float32)), np.zeros(0, np.float32),
                da_seq[tk], dn_spikes=dn_by_tick.get(tk, np.zeros(4, np.float32)))
    dw = (pl.kc_w - w0).numpy()
    assert float(pl.da_base.max()) <= pl.da_base_max + 1e-6
    assert dw[0] > 0.05 and dw[1] < -0.05   # Lane 0 pure hits reinforce cleanly
    assert dw[6] > 0.05 and dw[7] < -0.05   # Lane 3 always misses recover cleanly
    assert float(pl.kc_eligibility[6]) == 0.0

    # 2. Same-key Hit -> Miss -> Hit jacks at 150, 200, 300 ms must not invert sign.
    for gap in (150, 200, 300):
        jnotes = [OsuNote(0, 0, 200, 200, False), OsuNote(0, 0, 200 + gap, 200 + gap, False),
                  OsuNote(0, 0, 200 + 2 * gap, 200 + 2 * gap, False)]
        jfb = Feedback(OsuChart("t", "t", "t", "t", 9.0, 8.0, 4, jnotes, [OsuTimingPoint(0, 500, True)]), 0, mode)
        jkc, jdn, jdowns, jpulses = {}, {}, {}, {}
        for idx, n in enumerate(jnotes):
            for dt_k in (-25, -20, -15, -10, -5, 0):
                jkc[(n.start_ms + dt_k) // 5] = np.array([1.0], np.float32)
            if idx != 1:
                jdn[(n.start_ms - 30) // 5] = np.array([1.0, 0, 0, 0], np.float32)
                jdowns[n.start_ms // 5] = [True, False, False, False]
        for tk in range(300):
            p = jfb.step(5 * (tk + 1), jdowns.get(tk, [False] * 4), [False] * 4)
            if np.any(p):
                jpulses[tk + 1] = np.full(4, float(p), np.float32) if mode == "global_da" else np.asarray(p, np.float32)
        da_with = sim_da(jpulses, 300)
        da_without = sim_da({k: np.maximum(v, 0.0) for k, v in jpulses.items()}, 300)

        def _run(da_arr):
            m = Wave2EligiblePlasticity([0, 0], [0, 0], [], [], mode=mode, kc_pol=[1.0, -1.0], baseline_da=0.015)
            for tk in range(300):
                m.step(jkc.get(tk, np.zeros(1, np.float32)), np.zeros(0, np.float32),
                       da_arr[tk], dn_spikes=jdn.get(tk, np.zeros(4, np.float32)))
            return m.kc_w.numpy().copy()

        dm = _run(da_with) - _run(da_without)
        assert dm[0] > 0.0 and dm[1] < 0.0, f"{mode} gap={gap}ms inverted: dm={dm}"

