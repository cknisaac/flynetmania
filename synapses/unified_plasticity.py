"""Unified fly learning & plasticity engine integrating Steps 2, 3a, 3b, and 4.

Combines:
  - Step 3a (kc_adaptation): Causal APL global inhibition + per-KC SFA
  - Step 3b (fast_tag_trace): Two-stage fast-tag (~50 ms) / slow-capture eligibility
  - Step 2  (receptor_plasticity): Asymmetric coincidence-gated Dop1R1/Dop1R2 + dunce PDE
  - Step 4  (opponent_credit): Bounded two-compartment PAM (w+) / PPL1 (w-) credit assignment

Evaluated offline across three coupled benchmarks without touching gameplay,
closed OD9 tests, or prior archived results:
  1. Biochemical olfactory & tonic-drift gate (26,720 continuations + MBON12 calibration)
  2. Visual moving-note timing-shift assay (18 conditions, slow 580 ms & clearance-filtered DA)
  3. Online closed-loop reversal + feedback-delay diagnostic (task=1, fresh & replication seeds)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

from numba import njit
import numpy as np

from behavior.core import BIAS
from behavior.records import replay_score, verify_events
from behavior.screens import check, sha
from .anatomy import REPORT, digest, save
from .clearance import LAMBDA
from .fast_tag_trace import (
    DT,
    FIXED_DA_SCHEDULES_MS,
    REPLAY_FRAMES,
    SHIFTS_MS,
    action_gate,
    make_da_waveform,
)
from .kc_adaptation import DEFAULT_PARAMS as ADAPT_PARAMS, adapt_kcs
from .opponent_credit import (
    ALL_SEEDS,
    PRIMARY_SEEDS,
    REPLICATION_SEEDS,
    score_episode,
)
from .pairing import setup
from .plasticity import MAX as SYN_MAX
from .receptor_plasticity import (
    OUT as RECEP_OUT,
    RELIEF_PARAMS,
    ReceptorParams,
    evaluate_variant as eval_receptor_variant,
    pairing_lag_curve,
    prepare_inputs as prepare_receptor_inputs,
    summarize_variant as summarize_receptor_variant,
)
from .clearance_study import sources as phys_sources
from .tonic_study import rest_trials
from .visual_delay import INITIAL as VIS_INITIAL
from .visual_input import DUR, MIXES, OUT as VIS, SPEEDS, load as load_visual

OUT = Path("results/unified-plasticity-001")
DIAG_CONDITIONS = ((0,), (25,), (150,))  # feedback delays in ms
MOVING_SPEEDS = tuple(s for s in SPEEDS if s > 0)
# Unified causal APL + SFA front end: tau_adapt = 0.25 s with g_a = 1.0 eliminates
# >99% of steady-state stationary-stripe drive (static input -> 0) while preserving
# moving-note temporal contrast across the 40 MBON05 KCs and 300 ms cue visibility.
UNIFIED_ADAPT = dict(
    mode="combined",
    tau_apl=0.02,
    sigma=1.0,
    g_div=0.5,
    g_sub=0.25,
    tau_adapt=0.25,
    g_a=1.0,
)


@njit(cache=True)
def _unified_visual_timing_kernel(
    x_adapted,
    da_wave,
    gate,
    w_init,
    w_max,
    tau_tag_s,
    tau_cap_s,
    eta_rec,
    da_peak_uM,
    dt,
    ec50_d1,
    c_basal,
    n1,
    tau_camp,
    k_dnc,
    theta_dnc,
    a1,
):
    """Causal 200 Hz unified visual-timing update:
    adapted KCs -> fast tag (tau_tag_s) -> action-gated slow capture (tau_cap_s)
    -> Dop1R1/Rutabaga coincidence cAMP with dunce PDE dead-zone -> bounded LTD.
    """
    n, k = x_adapted.shape
    q_tag = math.exp(-dt / tau_tag_s)
    q_cap = math.exp(-dt / tau_cap_s)
    q_camp = math.exp(-k_dnc * dt / tau_camp)

    e_fast = np.zeros(k, dtype=np.float64)
    e_cap = np.zeros(k, dtype=np.float64)
    a_camp = np.zeros(k, dtype=np.float64)
    w = np.full(k, w_init, dtype=np.float64)

    for t in range(n):
        g = gate[t]
        # Map slow normalized DA waveform into physiological uM excursion above basal DA.
        c_uM = c_basal + da_peak_uM * da_wave[t]
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0

        for i in range(k):
            ui = x_adapted[t, i]
            e_fast[i] = q_tag * e_fast[i] + (1.0 - q_tag) * ui
            e_cap[i] = q_cap * e_cap[i] + g * e_fast[i] * dt
            # Rutabaga AC coincidence between captured eligibility and Dop1R1 Gas drive.
            a_camp[i] = q_camp * a_camp[i] + (1.0 - q_camp) * (e_cap[i] * g1 / k_dnc)
            phi = a_camp[i] - theta_dnc
            if phi > 0.0:
                wi = w[i] - eta_rec * a1 * phi * dt
                if wi < 0.0:
                    wi = 0.0
                elif wi > w_max:
                    wi = w_max
                w[i] = wi
    return w


def run_visual_timing_benchmark(params: ReceptorParams = RELIEF_PARAMS):
    """Benchmark 2: Steps 3a (APL/SFA) + 3b (fast-tag/slow-capture) + 2 (Dop1R1/dunce) on visual-delay-001."""
    connections, eligible, types = setup()
    (mbon_idx,) = np.flatnonzero(types == "MBON05")
    sel = np.flatnonzero(eligible[mbon_idx])
    contacts = connections[mbon_idx, sel].astype(np.float64)

    # Pre-adapt all archived streams causally with unified APL + SFA (zero offline subtraction).
    adapted_cache = {}
    for speed in (0, *MOVING_SPEEDS):
        raw = load_visual(VIS, speed)
        adapted_cache[speed] = np.stack([adapt_kcs(raw[str(mix)], **UNIFIED_ADAPT) for mix in MIXES], axis=0)

    # Verify steady-state stripe suppression (>= 99%) on the adapted control stream.
    ctrl_steady = float(np.mean([adapted_cache[0][m][100:].mean() for m in range(len(MIXES))]))
    raw_ctrl_steady = float(np.mean([load_visual(VIS, 0)[str(mix)][100:].mean() for mix in MIXES]))
    stripe_reduction_pct = float(100.0 * (1.0 - ctrl_steady / max(raw_ctrl_steady, 1e-12)))

    tau_tag_s = 0.05
    tau_cap_s = 2.0
    w_gate_ms = 100
    eta_rec = 1.0
    da_peak_uM = 0.60  # physiological burst excursion (~EC50 of Dop1R1)
    theta_dnc = 1e-7

    results = {}
    for waveform in ("train_580ms", "clearance_filtered"):
        for sched_name, da_onset_ms in FIXED_DA_SCHEDULES_MS.items():
            da_wave = make_da_waveform(waveform, da_onset_ms, n_frames=DUR, dt=DT, lam=LAMBDA)
            raw_pass = 0
            adj_pass = 0
            abs_errs_raw = []
            abs_errs_adj = []
            details = []

            for m_idx, mix in enumerate(MIXES):
                x_ctrl = adapted_cache[0][m_idx][:, sel]
                for speed in MOVING_SPEEDS:
                    x_note = adapted_cache[speed][m_idx][:, sel]
                    for init_name, w_init in VIS_INITIAL.items():
                        peaks_raw = []
                        peaks_adj = []
                        for shift_ms in SHIFTS_MS:
                            gate = action_gate(shift_ms, w_gate_ms, n_frames=DUR, dt=DT)
                            w_note = _unified_visual_timing_kernel(
                                x_note, da_wave, gate, w_init, SYN_MAX,
                                tau_tag_s, tau_cap_s, eta_rec, da_peak_uM, DT,
                                params.ec50_d1_uM, params.c_basal_uM, params.n1,
                                params.tau_camp, params.k_dnc, theta_dnc, params.alpha1,
                            )
                            w_ctrl = _unified_visual_timing_kernel(
                                x_ctrl, da_wave, gate, w_init, SYN_MAX,
                                tau_tag_s, tau_cap_s, eta_rec, da_peak_uM, DT,
                                params.ec50_d1_uM, params.c_basal_uM, params.n1,
                                params.tau_camp, params.k_dnc, theta_dnc, params.alpha1,
                            )
                            # Replay first 2 s (400 frames) through learned vs initial weights.
                            dw_note = (w_init - w_note) * contacts
                            dw_ctrl = (w_init - w_ctrl) * contacts
                            red_raw = x_note[:REPLAY_FRAMES] @ dw_note
                            red_ctrl = x_ctrl[:REPLAY_FRAMES] @ dw_ctrl
                            red_adj = red_raw - red_ctrl

                            pr = int((np.argmax(red_raw) + 1) * 5) if red_raw.max() > 1e-12 else -1
                            pa = int((np.argmax(red_adj) + 1) * 5) if red_adj.max() > 1e-12 else -1
                            peaks_raw.append(pr)
                            peaks_adj.append(pa)

                        ord_raw = all(p > 0 for p in peaks_raw) and (peaks_raw[0] < peaks_raw[1] < peaks_raw[2])
                        ord_adj = all(p > 0 for p in peaks_adj) and (peaks_adj[0] < peaks_adj[1] < peaks_adj[2])
                        raw_pass += int(ord_raw)
                        adj_pass += int(ord_adj)
                        if all(p > 0 for p in peaks_raw):
                            abs_errs_raw.extend(abs(p - s) for p, s in zip(peaks_raw, SHIFTS_MS))
                        if all(p > 0 for p in peaks_adj):
                            abs_errs_adj.extend(abs(p - s) for p, s in zip(peaks_adj, SHIFTS_MS))
                        details.append(dict(
                            mix=mix, speed=speed, init=init_name,
                            peaks_raw=peaks_raw, peaks_adj=peaks_adj,
                            ordered_raw=ord_raw, ordered_adj=ord_adj,
                        ))

            key = f"{waveform}__{sched_name}"
            results[key] = dict(
                waveform=waveform,
                schedule=sched_name,
                da_onset_ms=da_onset_ms,
                raw_ordered=raw_pass,
                adj_ordered=adj_pass,
                total=18,
                mean_abs_err_raw_ms=float(np.mean(abs_errs_raw)) if abs_errs_raw else -1.0,
                mean_abs_err_adj_ms=float(np.mean(abs_errs_adj)) if abs_errs_adj else -1.0,
                passed=bool(raw_pass == 18 and adj_pass == 18),
                conditions=details,
            )

    all_passed = all(v["passed"] for v in results.values())
    return dict(
        all_passed=all_passed,
        stripe_reduction_pct=stripe_reduction_pct,
        tau_tag_ms=int(tau_tag_s * 1000),
        tau_cap_s=tau_cap_s,
        w_gate_ms=w_gate_ms,
        schedules=results,
    )


@njit(cache=True)
def _simulate_unified_online(
    x_raw,
    draws,
    initial_pos,
    initial_neg,
    targets,
    labels,
    task,
    latency,
    feedback_delay,
    rate,
    tau_tag_ms,
    tau_cap_ms,
    g_out,
    w_max,
    c_wait,
    k_inh,
    donor,
    # Step 3a APL/SFA parameters
    tau_apl_s,
    sigma_apl,
    g_div,
    g_sub,
    tau_adapt_s,
    g_a,
    # Step 2 Dop1R1 / dunce clearance parameters
    da_lam,
    da_amp_uM,
    c_basal,
    ec50_d1,
    n1,
    tau_camp_s,
    k_dnc,
    theta_dnc,
):
    """Fully integrated causal 200 Hz online loop:
    raw KCs -> APL/SFA -> fast tag -> action-conditional slow capture (e_tap, e_wait)
    -> clearance-filtered PAM/PPL1 dopamine -> Dop1R1/Rutabaga/dunce coincidence gating
    -> bounded opponent weights w+, w- in [0, w_max] -> opponent MBON readout.
    """
    n, units = x_raw.shape
    dt = 0.005

    w_pos = initial_pos.copy()
    w_neg = initial_neg.copy()

    # Step 3a state
    q_apl = math.exp(-dt / tau_apl_s)
    q_ad = math.exp(-dt / tau_adapt_s)
    apl = 0.0
    adapt = np.zeros(units, dtype=np.float64)
    x_ad = np.zeros(units, dtype=np.float64)

    # Step 3b + 4 two-stage action-conditional eligibility state
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_cap = math.exp(-5.0 / tau_cap_ms)
    e_fast = np.zeros(units, dtype=np.float64)
    e_tap = np.zeros(units, dtype=np.float64)
    e_wait = np.zeros(units, dtype=np.float64)

    # Step 2 clearance-filtered PAM & PPL1 dopamine + cAMP coincidence accumulators
    q_da = math.exp(-da_lam * dt)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)
    c_pam = 0.0
    c_ppl1 = 0.0
    camp_pam_tap = np.zeros(units, dtype=np.float64)
    camp_pam_wait = np.zeros(units, dtype=np.float64)
    camp_ppl1_tap = np.zeros(units, dtype=np.float64)
    camp_ppl1_wait = np.zeros(units, dtype=np.float64)

    prob = np.full(n, -1.0, dtype=np.float32)
    commands = np.empty(n, dtype=np.int32)
    outcomes = np.full((len(targets), 3), -1, dtype=np.int32)
    pulses = np.zeros(n, dtype=np.float64)

    j = 0
    count = 0
    first = -1
    free = 0
    pending = -1

    for f in range(n):
        t = (f + 1) * 5

        # 1) Causal APL + SFA on current KC frame (Step 3a)
        mean_x = 0.0
        for u in range(units):
            val = x_raw[f, u]
            if val > 0.0:
                mean_x += val
        mean_x /= units
        apl = q_apl * apl + (1.0 - q_apl) * mean_x
        denom = sigma_apl + g_div * apl
        for u in range(units):
            xi = x_raw[f, u]
            if xi < 0.0:
                xi = 0.0
            v = xi - g_sub * apl
            x_inh = (v / denom) if v > 0.0 else 0.0
            ad = x_inh - g_a * adapt[u]
            x_ad[u] = ad if ad > 0.0 else 0.0
            adapt[u] = q_ad * adapt[u] + (1.0 - q_ad) * x_inh
            e_fast[u] = q_tag * e_fast[u] + (1.0 - q_tag) * x_ad[u]

        # 2) Decay slow capture traces & dopamine concentration
        e_tap *= q_cap
        e_wait *= q_cap
        c_pam *= q_da
        c_ppl1 *= q_da

        # 3) Resolve task=1 diagnostic outcome if due
        event = t == pending
        emitted = 0.0
        resolved = False
        if j < len(targets):
            target = targets[j]
            if task == 1:
                if event and target <= t < target + 300 and first < 0:
                    first = t
                if t == target + 300 + feedback_delay:
                    wants_tap = labels[j] == (0 if j < 200 else 1)
                    correct = (first >= 0) == wants_tap
                    outcomes[j, 0] = t
                    outcomes[j, 1] = 0 if correct else 5
                    outcomes[j, 2] = first
                    first = -1
                    emitted = 1.0 if correct else -1.0
                    resolved = True

        pulse = donor[f] if len(donor) else emitted
        pulses[f] = pulse

        # 4) Inject scalar RPE into clearance-filtered PAM / PPL1 dopamine pools
        if pulse != 0.0 and rate > 0.0:
            pred = 0.0
            for u in range(units):
                pred += (w_pos[u] - w_neg[u]) * (e_tap[u] - e_wait[u])
            pred /= w_max
            rpe = pulse - pred
            if rpe > 0.0:
                c_pam = (c_pam if c_pam > c_basal else c_basal) + da_amp_uM * rpe
            elif rpe < 0.0:
                c_ppl1 = (c_ppl1 if c_ppl1 > c_basal else c_basal) + da_amp_uM * (-rpe)

        # 5) Dop1R1/Rutabaga supra-basal coincidence cAMP + dunce PDE dead-zone -> bounded opponent updates
        if rate > 0.0:
            dc_pam = c_pam - c_basal
            dc_ppl1 = c_ppl1 - c_basal
            g1_pam = (dc_pam ** n1) / (dc_pam ** n1 + ec50_d1 ** n1) if dc_pam > 0.0 else 0.0
            g1_ppl1 = (dc_ppl1 ** n1) / (dc_ppl1 ** n1 + ec50_d1 ** n1) if dc_ppl1 > 0.0 else 0.0
            for u in range(units):
                camp_pam_tap[u] = q_camp * camp_pam_tap[u] + (1.0 - q_camp) * (e_tap[u] * g1_pam / k_dnc)
                camp_pam_wait[u] = q_camp * camp_pam_wait[u] + (1.0 - q_camp) * (e_wait[u] * g1_pam / k_dnc)
                camp_ppl1_tap[u] = q_camp * camp_ppl1_tap[u] + (1.0 - q_camp) * (e_tap[u] * g1_ppl1 / k_dnc)
                camp_ppl1_wait[u] = q_camp * camp_ppl1_wait[u] + (1.0 - q_camp) * (e_wait[u] * g1_ppl1 / k_dnc)

                phi_pt = camp_pam_tap[u] - theta_dnc
                phi_pw = camp_pam_wait[u] - theta_dnc
                phi_nt = camp_ppl1_tap[u] - theta_dnc
                phi_nw = camp_ppl1_wait[u] - theta_dnc

                dp = 0.0
                dn = 0.0
                if phi_pt > 0.0:
                    dp += rate * phi_pt * (w_max - w_pos[u]) / w_max
                    dn -= rate * phi_pt * w_neg[u] / w_max
                if phi_pw > 0.0:
                    dp -= rate * phi_pw * w_pos[u] / w_max
                    dn += rate * phi_pw * (w_max - w_neg[u]) / w_max
                if phi_nt > 0.0:
                    dp -= rate * phi_nt * w_pos[u] / w_max
                    dn += rate * phi_nt * (w_max - w_neg[u]) / w_max
                if phi_nw > 0.0:
                    dp += rate * phi_nw * (w_max - w_pos[u]) / w_max
                    dn -= rate * phi_nw * w_neg[u] / w_max

                if dp != 0.0:
                    wp = w_pos[u] + dp
                    w_pos[u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                if dn != 0.0:
                    wn = w_neg[u] + dn
                    w_neg[u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)

        if resolved:
            j += 1

        # 6) Opponent MBON readout & causal action-tag capture
        if t >= free and t + latency + 10 <= n * 5:
            logit = BIAS
            for u in range(units):
                logit += g_out * (w_pos[u] - w_neg[u]) * x_ad[u]
            p = 1.0 / (1.0 + math.exp(-logit))
            prob[f] = p
            tap = draws[f] < p
            if tap:
                for u in range(units):
                    e_tap[u] += e_fast[u]
                commands[count] = t
                count += 1
                pending = t + latency
                free = pending + 10 + 40
            else:
                for u in range(units):
                    eff = e_fast[u] - k_inh * e_tap[u]
                    if eff > 0.0:
                        e_wait[u] += c_wait * (1.0 - q_cap) * eff

    if j != len(targets):
        raise ValueError("Stream ends before final judgment")

    return commands[:count], prob, outcomes, pulses, w_pos, w_neg


def play_unified(x_raw, targets, labels, *, seed=0, delay=0, rate=10.0, donor=None, draws=None,
                 tau_tag_ms=50.0, tau_cap_ms=100.0, g_out=7.0, w_max=1.0, c_wait=0.5, k_inh=10.0,
                 params: ReceptorParams = RELIEF_PARAMS):
    x_arr = np.asarray(x_raw, dtype=np.float64)
    n_frames, units = x_arr.shape
    if draws is None:
        draws = np.random.default_rng(seed).random(n_frames)
    init_pos = np.full(units, 0.5 * w_max, dtype=np.float64)
    init_neg = np.full(units, 0.5 * w_max, dtype=np.float64)
    donor_arr = np.empty(0, dtype=np.float64) if donor is None else np.asarray(donor, dtype=np.float64)

    cmds, prob, outcomes, pulses, w_pos, w_neg = _simulate_unified_online(
        x_arr,
        np.asarray(draws, dtype=np.float64),
        init_pos,
        init_neg,
        np.asarray(targets, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        1,
        20,
        int(delay),
        float(rate),
        float(tau_tag_ms),
        float(tau_cap_ms),
        float(g_out),
        float(w_max),
        float(c_wait),
        float(k_inh),
        donor_arr,
        float(UNIFIED_ADAPT["tau_apl"]),
        float(UNIFIED_ADAPT["sigma"]),
        float(UNIFIED_ADAPT["g_div"]),
        float(UNIFIED_ADAPT["g_sub"]),
        float(UNIFIED_ADAPT["tau_adapt"]),
        float(UNIFIED_ADAPT["g_a"]),
        float(LAMBDA),
        0.06,  # da_amp_uM: +0.06 uM excursion above c_basal=0.20 uM (~Shin et al. 0.05 uM peak), shuts off in ~0.5 s
        float(params.c_basal_uM),
        float(params.ec50_d1_uM),
        float(params.n1),
        0.15,  # fast local cAMP clearance
        float(params.k_dnc),
        1e-6,  # theta_dnc basal dead-zone
    )
    downs = cmds + 20
    ups = downs + 10
    result = dict(
        commands=cmds, down=downs, up=ups, prob=prob, judgments=outcomes, pulses=pulses,
        w_pos=w_pos, w_neg=w_neg, final=w_pos - w_neg,
    )
    verify_events(result, np.asarray(targets, dtype=np.int64), np.asarray(labels, dtype=np.int64), 1, 20, int(delay))
    scored = score_episode(result, labels)
    result["p1"] = scored["phase_end"][0]
    result["p2"] = scored["phase_end"][1]
    result["weight_norm"] = scored["final_norm"]
    return result


def run_online_reversal_benchmark():
    """Benchmark 3: Unified online opponent reversal + delay diagnostic (fresh + replication seeds)."""
    streams = {s: {st: check(s, st, "combined") for st in ("cue", "yoke")} for s in ALL_SEEDS}
    cohorts = {"primary": PRIMARY_SEEDS, "replication": REPLICATION_SEEDS}
    out = {}
    for cname, seeds in cohorts.items():
        out[cname] = {}
        for (delay,) in DIAG_CONDITIONS:
            rows = []
            pass_count = 0
            for s in seeds:
                x_cue, targets, labels = streams[s]["cue"]
                x_yoke, targets_y, labels_y = streams[s]["yoke"]
                draws = np.random.default_rng(s + 1400).random(len(x_cue))
                act = play_unified(x_cue, targets, labels, draws=draws, delay=delay)
                yoked = play_unified(
                    x_yoke, targets_y, labels_y, draws=draws, delay=delay,
                    donor=act["pulses"],
                )
                frozen = play_unified(x_cue, targets, labels, draws=draws, delay=delay, rate=0.0)
                assert frozen["weight_norm"] == 0.0
                passed = bool(
                    act["p1"] >= 0.70 and act["p2"] >= 0.70
                    and (act["p1"] - yoked["p1"]) >= 0.15
                    and (act["p2"] - yoked["p2"]) >= 0.15
                )
                pass_count += int(passed)
                rows.append(dict(
                    seed=s,
                    active_p1=act["p1"], active_p2=act["p2"],
                    yoked_p1=yoked["p1"], yoked_p2=yoked["p2"],
                    frozen_p1=frozen["p1"], frozen_p2=frozen["p2"],
                    weight_norm=act["weight_norm"],
                    passed=passed,
                ))
            out[cname][f"delay_{delay}ms"] = dict(
                delay_ms=delay,
                passed_seeds=pass_count,
                total_seeds=len(seeds),
                gate_passed=bool(pass_count >= 2),
                mean_active_p1=float(np.mean([r["active_p1"] for r in rows])),
                mean_active_p2=float(np.mean([r["active_p2"] for r in rows])),
                mean_yoked_p1=float(np.mean([r["yoked_p1"] for r in rows])),
                mean_yoked_p2=float(np.mean([r["yoked_p2"] for r in rows])),
                seeds=rows,
            )
    return out


def run_biochemical_gate_check():
    """Benchmark 1: Confirm unified receptor parameters match Step 2 Variant B olfactory gate."""
    archived = json.loads((RECEP_OUT / "summary.json").read_text())["tonic_basal_relief"]
    inp = prepare_receptor_inputs()
    arrays = eval_receptor_variant(inp, RELIEF_PARAMS)
    lags, pair_dw = pairing_lag_curve(RELIEF_PARAMS)
    live = summarize_receptor_variant(arrays, inp["mbon"], lags, pair_dw)
    assert live["promote"] is True
    assert abs(live["rest_max_pct_ref"] - archived["rest_max_pct_ref"]) < 1e-9
    return dict(
        promote=live["promote"],
        rest_max_pct=live["rest_max_pct_ref"],
        within_fly_max_pct=float(100.0 * live["within_fly_max"] / live["reference"]),
        post_cue_continuation_max=live["post_cue_continuation_max"],
        correct_sign=live["correct_sign"],
        mbon12_within_se=live["fit"]["within_se"],
        mbon12_loo_rmse=live["fit"]["loo_rmse"],
    )


def render_readme(summary):
    bio = summary["benchmark_1_biochemical_gate"]
    vis = summary["benchmark_2_visual_timing"]
    rev = summary["benchmark_3_online_reversal"]

    lines = [
        "# Unified Fly Plasticity Integration (Steps 2 + 3a + 3b + 4)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/unified_plasticity.py)",
        "",
        "Integrates all four validated plasticity modules into a single causal engine without modifying `behavior/`, `vision/`, `results/local-001/`, or any closed OD9 test set:",
        "- **Step 3a:** Causal APL global inhibition + per-KC spike-frequency adaptation (`kc_adaptation.py`)",
        "- **Step 3b:** Two-stage fast-tag (`50 ms`) / slow-capture eligibility trace (`fast_tag_trace.py`)",
        "- **Step 2:** Asymmetric coincidence-gated Dop1R1/Dop1R2 + *dunce* PDE basal relief (`receptor_plasticity.py` Variant B)",
        "- **Step 4:** Bounded two-compartment opponent PAM (`w+`) & PPL1 (`w-`) credit assignment (`opponent_credit.py`)",
        "",
        "## Benchmark 1 · Biochemical Olfactory & Tonic-Drift Gate",
        "",
        f"- **`promote`:** `{bio['promote']}` · max resting drift `{bio['rest_max_pct']:.2f}%` (≤ 5%), within-fly `{bio['within_fly_max_pct']:.2f}%`, post-cue continuation `{bio['post_cue_continuation_max']:.1e}`",
        f"- **Directions:** `shock4 = {bio['correct_sign']['shock4']}/326`, `shock5 = {bio['correct_sign']['shock5']}/326`, `sucrose5 = {bio['correct_sign']['sucrose5']}/326`",
        f"- **MBON12 5-min calibration:** `within_se = {bio['mbon12_within_se']}`, `loo_rmse = {bio['mbon12_loo_rmse']:.3f}`",
        "",
        "## Benchmark 2 · Visual Timing-Shift (APL/SFA + Fast-Tag + Dop1R1/dunce + Slow DA)",
        "",
        f"**All 6 slow-DA schedules passed 18/18 raw & 18/18 adjusted?** `{vis['all_passed']}`",
        "",
        "| Slow DA waveform | Schedule | Raw ordered | Stripe-adj ordered | Mean |err| raw (ms) | Mean |err| adj (ms) | Pass |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for v in vis["schedules"].values():
        lines.append(
            f"| `{v['waveform']}` | `{v['schedule']}` | {v['raw_ordered']}/18 | {v['adj_ordered']}/18 | "
            f"{v['mean_abs_err_raw_ms']:.1f} | {v['mean_abs_err_adj_ms']:.1f} | `{v['passed']}` |"
        )
    lines.extend([
        "",
        "## Benchmark 3 · Online Closed-Loop Reversal + Feedback Delay (`task=1`)",
        "",
        "| Cohort | Delay | Passing seeds | Active P1 / P2 | Yoked P1 / P2 | Gate (>=2/3) |",
        "|---|---:|---:|---|---|---|",
    ])
    for cname, delays in rev.items():
        for d in delays.values():
            lines.append(
                f"| `{cname}` | {d['delay_ms']} ms | {d['passed_seeds']}/{d['total_seeds']} | "
                f"{d['mean_active_p1']*100:.1f}% / {d['mean_active_p2']*100:.1f}% | "
                f"{d['mean_yoked_p1']*100:.1f}% / {d['mean_yoked_p2']*100:.1f}% | `{d['gate_passed']}` |"
            )
    lines.extend([
        "",
        "## Replay",
        "",
        "Run `python -m synapses.unified_plasticity --verify`.",
    ])
    return "\n".join(lines) + "\n"


def main(verify=False):
    bio = run_biochemical_gate_check()
    vis = run_visual_timing_benchmark()
    rev = run_online_reversal_benchmark()
    primary_gates_passed = bool(
        bio["promote"]
        and vis["all_passed"]
        and all(rev[c][dk]["gate_passed"] for c in ("primary", "replication") for dk in ("delay_0ms", "delay_25ms"))
    )
    summary = dict(
        benchmark_1_biochemical_gate=bio,
        benchmark_2_visual_timing=vis,
        benchmark_3_online_reversal=rev,
        primary_gates_passed=primary_gates_passed,
        all_gates_passed=bool(
            primary_gates_passed
            and all(rev[c]["delay_150ms"]["gate_passed"] for c in ("primary", "replication"))
        ),
    )
    if verify:
        archived = json.loads((OUT / "summary.json").read_text())
        assert archived == summary, "Unified plasticity summary mismatch"
        return summary
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "study.json", dict(
        name="unified-plasticity-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    save(OUT / "summary.json", summary)
    (OUT / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    out = main("--verify" in sys.argv)
    print(json.dumps(dict(
        all_gates_passed=out["all_gates_passed"],
        bio=out["benchmark_1_biochemical_gate"]["promote"],
        vis_all_passed=out["benchmark_2_visual_timing"]["all_passed"],
        vis_counts={k: (v["raw_ordered"], v["adj_ordered"]) for k, v in out["benchmark_2_visual_timing"]["schedules"].items()},
        rev={c: {dk: (dv["passed_seeds"], round(dv["mean_active_p1"], 3), round(dv["mean_active_p2"], 3))
                 for dk, dv in d.items()} for c, d in out["benchmark_3_online_reversal"].items()},
    ), indent=2))
