"""Asymmetric, coincidence-gated Dop1R1 vs. Dop1R2 + dunce PDE plasticity study."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np

from .anatomy import digest, save
from .clearance_study import CLOCKS, sources
from .olfactory import OUT as BASELINE_OUT, calibration, target
from .pulse import WAIT
from .tonic import DT, LAMBDA
from .tonic_study import rest_trials

OUT = Path("results/receptor-plasticity-001")

LITERATURE = {
    "dop1r1_forward_ltd": {
        "citation": "Handler et al. (2019), Cell 178:60-73, PMC9012144",
        "mechanism": "Dop1R1 (dDA1) -> Gas -> Rutabaga AC -> cAMP/PKA coincidence-gated LTD (~0.5-2 s forward window)",
    },
    "dop1r1_ec50": {
        "citation": "Himmelreich et al. (2017), Cell Reports / Front. Mol. Neurosci. 10:363, PMC6168074; Sugamori et al. (1995)",
        "values": {"Dop1R1_Gas_EC50_uM": 0.61, "Sugamori_dDA1_EC50_uM": 0.30},
    },
    "dop1r2_backward_ltp_forgetting": {
        "citation": "Handler et al. (2019), Cell 178:60-73; Himmelreich et al. (2017); Sabandal et al. (2021), Nature 591:426; Berry et al. (2012), Neuron 74:530",
        "values": {"DAMB_Gaq_EC50_uM": 0.0567, "DAMB_Gas_EC50_uM": 7.37},
        "mechanism": "Dop1R2 (DAMB) -> Gaq -> ER Ca2+ prolonged kinetics driving backward pairing LTP & tonic forgetting",
    },
    "dunce_pde_coincidence": {
        "citation": "Gervasi et al. (2010), Neuron 65:516; Tomchik & Davis (2009), Neuron 64:510, PMID 19945393",
        "mechanism": "Rutabaga AC supralinear Ca2+ x Gas coincidence detector with dunce PDE4 basal cAMP clearance (~1 s) imposing a PKA dead-zone",
    },
    "da_clearance": {
        "citation": "Shin et al. (2020), eLife, PMC7902153",
        "values": {"heel_Km_uM": 0.23, "heel_Vmax_uM_per_s": 0.12, "lambda_per_s": LAMBDA, "tau_DA_s": 1.0 / LAMBDA},
    },
    "mbon12_physiology": {
        "citation": "Huang, Luo et al. (2024), Nature (Zenodo 10998457); Vogt et al.",
        "values": {"mbon12_5min_contrast_mean_hz": -9.466666666666667, "mbon12_5min_contrast_se_hz": 2.384080196603794},
    },
}


@dataclass(frozen=True)
class ReceptorParams:
    gamma_uM_per_spike: float = 0.005
    ec50_d1_uM: float = 0.61
    ec50_d2_uM: float = 0.0567
    c_basal_uM: float = 0.20
    n1: float = 2.0
    n2: float = 1.0
    tau_pre: float = 0.7
    tau_camp: float = 0.8
    k_dnc: float = 1.0
    theta_dnc: float = 0.002
    tau_gq_up: float = 0.4
    tau_gq_dn: float = 4.5
    m2_basal: float = 0.805
    alpha1: float = 1.0
    alpha2: float = 0.10
    alpha_relief: float = 0.0
    theta_relief: float = 0.06


DEADZONE_PARAMS = ReceptorParams(alpha_relief=0.0)
RELIEF_PARAMS = ReceptorParams(alpha_relief=0.0004)


def _param_tuple(p: ReceptorParams):
    return (
        p.gamma_uM_per_spike, p.ec50_d1_uM, p.ec50_d2_uM, p.c_basal_uM,
        p.n1, p.n2, p.tau_pre, p.tau_camp, p.k_dnc, p.theta_dnc,
        p.tau_gq_up, p.tau_gq_dn, p.m2_basal, p.alpha1, p.alpha2,
        p.alpha_relief, p.theta_relief,
    )


def simulate_series(cue, spike_times_s, duration_s, r_init_hz, params: ReceptorParams,
                    dt=DT, r_const_after_hz=0.0, record_end_s=None):
    """Causal ODE integration at arbitrary step dt for convergence, causality, and pairing checks."""
    n_steps = int(round(duration_s / dt))
    cue_arr = np.asarray(cue, dtype=np.float64)
    if cue_arr.shape != (n_steps,):
        raise ValueError(f"Expected cue shape ({n_steps},), got {cue_arr.shape}")

    spikes = np.zeros(n_steps, dtype=np.float64)
    for ts in spike_times_s:
        if 0.0 <= ts < duration_s:
            idx = int(ts / dt + 1e-9)
            if idx < n_steps:
                spikes[idx] += 1.0

    rec_steps = n_steps if record_end_s is None else int(round(record_end_s / dt))
    (gamma, ec50_d1, ec50_d2, c_basal, n1, n2, tau_pre, tau_camp, k_dnc,
     theta_dnc, tau_up, tau_dn, m2_basal, a1, a2, a_rel, th_rel) = _param_tuple(params)

    q_p = np.exp(-dt / tau_pre)
    q_a = np.exp(-k_dnc * dt / tau_camp)
    q_up = np.exp(-dt / tau_up)
    q_dn = np.exp(-dt / tau_dn)
    a_da = np.exp(-LAMBDA * dt)
    c_step_after = r_const_after_hz * (-np.expm1(-LAMBDA * dt)) / LAMBDA

    c = r_init_hz / LAMBDA
    p_tr = 0.0
    a_camp = 0.0
    c_uM0 = gamma * c
    m2 = (c_uM0 ** n2) / (c_uM0 ** n2 + ec50_d2 ** n2) if c_uM0 > 0.0 else 0.0
    dw = 0.0

    dw_hist = np.empty(n_steps + 1, dtype=np.float64)
    c_hist = np.empty(n_steps, dtype=np.float64)
    p_hist = np.empty(n_steps, dtype=np.float64)
    a_hist = np.empty(n_steps, dtype=np.float64)
    m2_hist = np.empty(n_steps, dtype=np.float64)
    dw_hist[0] = 0.0

    for t in range(n_steps):
        if t < rec_steps:
            c += spikes[t]
        c_uM = gamma * c
        x = cue_arr[t]
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0
        g2 = (c_uM ** n2) / (c_uM ** n2 + ec50_d2 ** n2) if c_uM > 0.0 else 0.0

        phi = a_camp - theta_dnc
        if phi < 0.0:
            phi = 0.0
        b_ltp = m2 - m2_basal
        if b_ltp < 0.0:
            b_ltp = 0.0
        rel = m2 - g2 - th_rel
        if rel < 0.0:
            rel = 0.0

        c_hist[t] = c_uM
        p_hist[t] = p_tr
        a_hist[t] = a_camp
        m2_hist[t] = m2

        dw += (-a1 * phi + x * (a2 * b_ltp + a_rel * rel)) * dt
        dw_hist[t + 1] = dw

        p_tr = q_p * p_tr + (1.0 - q_p) * x
        a_camp = q_a * a_camp + (1.0 - q_a) * (p_tr * g1 / k_dnc)
        q2 = q_up if g2 > m2 else q_dn
        m2 = q2 * m2 + (1.0 - q2) * g2
        if t + 1 < rec_steps:
            c *= a_da
        else:
            c = c * a_da + c_step_after

    return dw_hist, c_hist, p_hist, a_hist, m2_hist


@njit(cache=True)
def _run_prefix(spikes, start, end, r_init,
                gamma, ec50_d1, ec50_d2, c_basal, n1, n2, tau_pre, tau_camp,
                k_dnc, theta_dnc, tau_up, tau_dn, m2_basal, a1, a2, a_rel, th_rel):
    q_p = np.exp(-DT / tau_pre)
    q_a = np.exp(-k_dnc * DT / tau_camp)
    q_up = np.exp(-DT / tau_up)
    q_dn = np.exp(-DT / tau_dn)
    a_da = np.exp(-LAMBDA * DT)

    c = r_init / LAMBDA
    p_tr = 0.0
    a_camp = 0.0
    c_uM0 = gamma * c
    m2 = (c_uM0 ** n2) / (c_uM0 ** n2 + ec50_d2 ** n2) if c_uM0 > 0.0 else 0.0
    dw = 0.0
    dw_offset = 0.0
    for t in range(end):
        c += spikes[t]
        c_uM = gamma * c
        x = 1.0 if (start <= t < start + 5000) else 0.0
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0
        g2 = (c_uM ** n2) / (c_uM ** n2 + ec50_d2 ** n2) if c_uM > 0.0 else 0.0

        phi = a_camp - theta_dnc
        if phi < 0.0:
            phi = 0.0
        b_ltp = m2 - m2_basal
        if b_ltp < 0.0:
            b_ltp = 0.0
        rel = m2 - g2 - th_rel
        if rel < 0.0:
            rel = 0.0

        dw += (-a1 * phi + x * (a2 * b_ltp + a_rel * rel)) * DT
        p_tr = q_p * p_tr + (1.0 - q_p) * x
        a_camp = q_a * a_camp + (1.0 - q_a) * (p_tr * g1 / k_dnc)
        q2 = q_up if g2 > m2 else q_dn
        m2 = q2 * m2 + (1.0 - q2) * g2
        c *= a_da
        if t + 1 == start + 5000:
            dw_offset = dw
    return dw_offset, dw, p_tr, a_camp, m2, c


@njit(cache=True)
def _run_continuation_const(dw0, p0, a0, c0, r_fut, seconds,
                            gamma, ec50_d1, c_basal, n1, tau_pre, tau_camp,
                            k_dnc, theta_dnc, a1):
    q_p = np.exp(-DT / tau_pre)
    q_a = np.exp(-k_dnc * DT / tau_camp)
    a_da = np.exp(-LAMBDA * DT)
    c_step = r_fut * (-np.expm1(-LAMBDA * DT)) / LAMBDA
    c_ss = r_fut / LAMBDA

    dw = dw0
    p_tr = p0
    a_camp = a0
    c = c0
    n_steps = int(round(seconds / DT))
    for _ in range(n_steps):
        c_uM = gamma * c
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0
        phi = a_camp - theta_dnc
        if phi > 0.0:
            dw -= a1 * phi * DT
        p_tr = q_p * p_tr
        a_camp = q_a * a_camp + (1.0 - q_a) * (p_tr * g1 / k_dnc)
        c = c * a_da + c_step
        if p_tr < 1e-12 and a_camp <= theta_dnc and abs(c - c_ss) < 1e-9:
            break
    return dw


@njit(cache=True)
def _run_continuation_spikes_then_const(dw0, p0, a0, c0, fut_spikes, r_fut,
                                        gamma, ec50_d1, c_basal, n1, tau_pre, tau_camp,
                                        k_dnc, theta_dnc, a1):
    q_p = np.exp(-DT / tau_pre)
    q_a = np.exp(-k_dnc * DT / tau_camp)
    a_da = np.exp(-LAMBDA * DT)
    c_step = r_fut * (-np.expm1(-LAMBDA * DT)) / LAMBDA

    dw = dw0
    p_tr = p0
    a_camp = a0
    c = c0
    for t in range(len(fut_spikes)):
        c += fut_spikes[t]
        c_uM = gamma * c
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0
        phi = a_camp - theta_dnc
        if phi > 0.0:
            dw -= a1 * phi * DT
        p_tr = q_p * p_tr
        a_camp = q_a * a_camp + (1.0 - q_a) * (p_tr * g1 / k_dnc)
        c *= a_da

    for _ in range(295000):
        c_uM = gamma * c
        dc = c_uM - c_basal
        g1 = (dc ** n1) / (dc ** n1 + ec50_d1 ** n1) if dc > 0.0 else 0.0
        phi = a_camp - theta_dnc
        if phi > 0.0:
            dw -= a1 * phi * DT
        p_tr = q_p * p_tr
        a_camp = q_a * a_camp + (1.0 - q_a) * (p_tr * g1 / k_dnc)
        c = c * a_da + c_step
        if p_tr < 1e-12 and a_camp <= theta_dnc:
            break
    return dw


@njit(cache=True)
def _eval_cohort(spikes_batch, start, init_rates, ends, rest_spikes_5s, rest_other,
                 gamma, ec50_d1, ec50_d2, c_basal, n1, n2, tau_pre, tau_camp,
                 k_dnc, theta_dnc, tau_up, tau_dn, m2_basal, a1, a2, a_rel, th_rel):
    n_trials = spikes_batch.shape[0]
    n_rates = init_rates.shape[1]
    end_ms = spikes_batch.shape[1]
    out = np.empty((n_trials, n_rates, 163), dtype=np.float64)
    end_w = np.empty((n_trials, n_rates), dtype=np.float64)
    offset_w = np.empty((n_trials, n_rates), dtype=np.float64)

    for i in range(n_trials):
        for r_idx in range(n_rates):
            r_init = init_rates[i, r_idx]
            dw_off, dw0, p0, a0, _, c0 = _run_prefix(
                spikes_batch[i], start, end_ms, r_init,
                gamma, ec50_d1, ec50_d2, c_basal, n1, n2, tau_pre, tau_camp,
                k_dnc, theta_dnc, tau_up, tau_dn, m2_basal, a1, a2, a_rel, th_rel,
            )
            offset_w[i, r_idx] = dw_off
            end_w[i, r_idx] = dw0
            for c_idx in range(3):
                rf = r_init if c_idx == 0 else ends[c_idx - 1]
                out[i, r_idx, c_idx] = _run_continuation_const(
                    dw0, p0, a0, c0, rf, WAIT,
                    gamma, ec50_d1, c_basal, n1, tau_pre, tau_camp,
                    k_dnc, theta_dnc, a1,
                )
            for k in range(160):
                out[i, r_idx, 3 + k] = _run_continuation_spikes_then_const(
                    dw0, p0, a0, c0, rest_spikes_5s[k], rest_other[k],
                    gamma, ec50_d1, c_basal, n1, tau_pre, tau_camp,
                    k_dnc, theta_dnc, a1,
                )
    return out, end_w, offset_w


def _bin_events(events_list, length_ms):
    arr = np.zeros((len(events_list), length_ms), dtype=np.float64)
    for i, ev in enumerate(events_list):
        arr[i] = np.bincount(ev, minlength=length_ms)[:length_ms]
    return arr


def prepare_inputs():
    g, rates, sha = sources()
    blocks, other = rest_trials(g)
    ends = np.array([rates.min(), rates.max()], dtype=np.float64)
    trials = [t for block in blocks for t in block]
    rest_other = other.ravel()
    rest_spikes = _bin_events(trials, 5000)
    shock_spikes = _bin_events([g["PPL103", "shock", i + 1][1] for i in range(12)], 10000)
    sucrose_spikes = _bin_events([g["PPL103", "sucrose", i + 1][1] for i in range(10)], 15000)
    mbon = target(g)[:, 2]
    return dict(
        sha=sha, rates=rates, ends=ends, rest_other=rest_other,
        rest_spikes=rest_spikes, shock_spikes=shock_spikes,
        sucrose_spikes=sucrose_spikes, mbon=mbon,
    )


def evaluate_variant(inputs, params: ReceptorParams):
    p_args = _param_tuple(params)
    ends = inputs["ends"]
    rest_other = inputs["rest_other"]
    rest_inits = np.column_stack([rest_other, np.full(160, ends[0]), np.full(160, ends[1])])
    shock_inits = np.tile(ends, (12, 1))
    sucrose_inits = np.tile(ends, (10, 1))

    rest, rest_end, rest_off = _eval_cohort(
        inputs["rest_spikes"], 0, rest_inits, ends, inputs["rest_spikes"], rest_other, *p_args
    )
    shock4, shock4_end, shock4_off = _eval_cohort(
        inputs["shock_spikes"], 4000, shock_inits, ends, inputs["rest_spikes"], rest_other, *p_args
    )
    shock5, shock5_end, shock5_off = _eval_cohort(
        inputs["shock_spikes"], 5000, shock_inits, ends, inputs["rest_spikes"], rest_other, *p_args
    )
    sucrose5, sucrose5_end, sucrose5_off = _eval_cohort(
        inputs["sucrose_spikes"], 5000, sucrose_inits, ends, inputs["rest_spikes"], rest_other, *p_args
    )
    return dict(
        rest=rest, rest_end=rest_end, rest_offset=rest_off,
        shock4=shock4, shock4_end=shock4_end, shock4_offset=shock4_off,
        shock5=shock5, shock5_end=shock5_end, shock5_offset=shock5_off,
        sucrose5=sucrose5, sucrose5_end=sucrose5_end, sucrose5_offset=sucrose5_off,
    )


def pairing_lag_curve(params: ReceptorParams, lags=(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
                      dt=DT, dan_hz=250.0, dan_dur_s=0.200, basal_hz=11.83):
    """Forward (lag > 0: KC precedes DAN) vs. backward (lag < 0: DAN precedes KC) pairing curve."""
    duration_s = 15.0
    n_steps = int(round(duration_s / dt))
    cue = np.zeros(n_steps, dtype=np.float64)
    kc_start = int(round(5.0 / dt))
    kc_end = int(round(6.0 / dt))
    cue[kc_start:kc_end] = 1.0

    # Background basal firing + phasic DAN burst (continuous rate + burst spikes)
    # Using deterministic basal rate + discrete burst spike train at 250 Hz for exact dt scaling.
    n_burst_spikes = int(round(dan_hz * dan_dur_s))
    results = []
    for lag in lags:
        dan_start = 5.0 + lag
        burst_times = dan_start + (np.arange(n_burst_spikes) + 0.5) * (dan_dur_s / n_burst_spikes)
        # Add uniform basal spikes across 15 s (every 1/basal_hz) so basal c stays near steady state
        n_basal = int(round(basal_hz * duration_s))
        basal_times = (np.arange(n_basal) + 0.5) * (duration_s / n_basal)
        all_spikes = np.sort(np.concatenate([basal_times, burst_times]))
        dw_hist, _, _, _, _ = simulate_series(cue, all_spikes, duration_s, basal_hz, params, dt=dt)
        results.append(float(dw_hist[-1]))
    return np.asarray(lags, dtype=np.float64), np.asarray(results, dtype=np.float64)


def summarize_variant(res, mbon, lags, pair_dw):
    rest_full = res["rest"]
    rest0 = rest_full[:, 0, :]
    same_mask = (np.arange(160)[:, None] // 8) == (np.arange(160)[None, :] // 8)

    matched = rest0[:, 0]
    constant = rest0[:, 1:3].ravel()
    same_fly = rest0[:, 3:][same_mask]
    cross_fly = rest0[:, 3:][~same_mask]
    endpoints = rest_full[:, 1:, 1:3].ravel()
    drift = np.concatenate([rest0.ravel(), endpoints])
    within_fly = np.concatenate([matched, same_fly])

    # Post-cue continuation drift: w(300s) - w(end_of_recording)
    post_cue_rest = np.concatenate([
        (rest0 - res["rest_end"][:, 0:1]).ravel(),
        (rest_full[:, 1:, 1:3] - res["rest_end"][:, 1:, None]).ravel(),
    ])

    means = {k: res[k].mean(0) for k in CLOCKS}
    shocks = np.array([means["shock4"][:, 0], means["shock5"][:, 0]])
    ref = float(abs(shocks.mean()))
    cal = calibration(shocks - matched.mean(), mbon)

    signs = {k: int(np.sum(v > 0 if k == "sucrose5" else v < 0)) for k, v in means.items()}
    suc_vals = means["sucrose5"]
    suc_zero = int(np.sum(suc_vals == 0.0))
    suc_neg = int(np.sum(suc_vals < 0.0))

    indiv = {
        "shock4_low_lt0": int((res["shock4"][:, 0, 0] < 0).sum()),
        "shock4_high_lt0": int((res["shock4"][:, 1, 0] < 0).sum()),
        "shock5_low_lt0": int((res["shock5"][:, 0, 0] < 0).sum()),
        "shock5_high_lt0": int((res["shock5"][:, 1, 0] < 0).sum()),
        "sucrose5_low_gt0": int((res["sucrose5"][:, 0, 0] > 0).sum()),
        "sucrose5_high_gt0": int((res["sucrose5"][:, 1, 0] > 0).sum()),
    }

    rest_max = float(np.abs(drift).max())
    within_fly_max = float(np.abs(within_fly).max())
    endpoints_max = float(np.abs(endpoints).max())
    post_cue_max = float(np.abs(post_cue_rest).max())
    drift_pass = bool(ref > 0 and rest_max <= 0.05 * ref)
    within_fly_pass = bool(ref > 0 and within_fly_max <= 0.05 * ref)
    endpoints_pass = bool(ref > 0 and endpoints_max <= 0.05 * ref)
    direction_pass = bool(all(signs[k] == means[k].size for k in CLOCKS))
    cal_pass = bool(cal["within_se"] and cal["loo_rmse"] < cal["null_rmse"])

    pair_map = {str(float(l)): float(v) for l, v in zip(lags, pair_dw)}
    fwd_ltd = bool(pair_map["0.5"] < 0.0 and pair_map["1.0"] < 0.0)
    bwd_ltp = bool(pair_map["-2.0"] > 0.0 and pair_map["-1.0"] > 0.0)
    asym_pass = bool(fwd_ltd and bwd_ltp)

    return dict(
        fit=cal,
        reference=ref,
        rest_total=int(drift.size),
        rest_max=rest_max,
        rest_max_pct_ref=float(100.0 * rest_max / ref) if ref > 0 else None,
        matched_rest_max=float(np.abs(matched).max()),
        constant_max=float(np.abs(constant).max()),
        same_fly_max=float(np.abs(same_fly).max()),
        cross_fly_max=float(np.abs(cross_fly).max()),
        within_fly_max=within_fly_max,
        endpoints_max=endpoints_max,
        post_cue_continuation_max=post_cue_max,
        post_cue_numerical_zero=int((np.abs(post_cue_rest) <= 1e-10).sum()),
        numerical_zero=int((np.abs(drift) <= 1e-10).sum()),
        within_1_5_10_percent=[int((np.abs(drift) <= x * ref).sum()) for x in (0.01, 0.05, 0.10)],
        matched_means={k: v[:, 0].tolist() for k, v in means.items()},
        correct_sign=signs,
        sucrose5_zero_count=suc_zero,
        sucrose5_negative_count=suc_neg,
        per_clock=int(means["shock4"].size),
        individual_fly_matched_counts=indiv,
        drift_pass=drift_pass,
        within_fly_drift_pass=within_fly_pass,
        endpoints_drift_pass=endpoints_pass,
        direction_pass=direction_pass,
        calibration_pass=cal_pass,
        pairing_lags_s=lags.tolist(),
        pairing_dw=pair_dw.tolist(),
        forward_ltd_pass=fwd_ltd,
        backward_ltp_pass=bwd_ltp,
        asymmetry_pass=asym_pass,
        promote=bool(drift_pass and direction_pass and cal_pass and asym_pass),
    )


def sensitivity_sweep(inputs):
    """Evaluate sensitivity across primary kinetic parameter ranges."""
    configs = [
        ("baseline_deadzone_ec50_0.61", DEADZONE_PARAMS),
        ("baseline_relief_ec50_0.61", RELIEF_PARAMS),
        ("sugamori_ec50_0.30_relief", ReceptorParams(ec50_d1_uM=0.30, theta_dnc=0.008, alpha_relief=0.0012)),
        ("fast_pre_0.5s_relief", ReceptorParams(tau_pre=0.5, alpha_relief=0.0004)),
        ("slow_pre_1.0s_relief", ReceptorParams(tau_pre=1.0, alpha_relief=0.0004)),
        ("camp_1.2s_relief", ReceptorParams(tau_camp=1.2, alpha_relief=0.0004)),
        ("gq_dn_6.0s_relief", ReceptorParams(tau_gq_dn=6.0, alpha_relief=0.0004)),
    ]
    rows = {}
    for label, p in configs:
        res = evaluate_variant(inputs, p)
        lags, pdw = pairing_lag_curve(p)
        s = summarize_variant(res, inputs["mbon"], lags, pdw)
        rows[label] = dict(
            reference=s["reference"],
            rest_max_pct_ref=s["rest_max_pct_ref"],
            correct_sign=s["correct_sign"],
            sucrose5_zero_count=s["sucrose5_zero_count"],
            within_se=s["fit"]["within_se"],
            loo_rmse=s["fit"]["loo_rmse"],
            asymmetry_pass=s["asymmetry_pass"],
            promote=s["promote"],
        )
    return rows


def convergence_check():
    """Verify dt = 1 ms vs dt = 0.2 ms ODE convergence on a representative shock and pairing protocol."""
    lags = (-1.0, 0.5)
    _, dw_1ms = pairing_lag_curve(RELIEF_PARAMS, lags=lags, dt=0.001)
    _, dw_02ms = pairing_lag_curve(RELIEF_PARAMS, lags=lags, dt=0.0002)
    abs_diff = np.abs(dw_1ms - dw_02ms)
    rel_diff = abs_diff / np.maximum(np.abs(dw_02ms), 1e-12)
    return dict(
        lags_s=list(lags),
        dw_1ms=dw_1ms.tolist(),
        dw_02ms=dw_02ms.tolist(),
        max_abs_diff=float(abs_diff.max()),
        max_rel_diff=float(rel_diff.max()),
    )


def study(out=OUT, verify=False):
    inputs = prepare_inputs()
    baseline_summary_path = BASELINE_OUT / "summary.json"
    baseline_summary = json.loads(baseline_summary_path.read_text())
    baseline_digest = digest(baseline_summary_path)

    cfg = dict(
        events=inputs["sha"],
        baseline_olfactory_summary=baseline_digest,
        dt_s=DT,
        wait_s=WAIT,
        cue_s=5.0,
        clocks={k: list(v) for k, v in CLOCKS.items()},
        literature=LITERATURE,
        variants={
            "deadzone_clamped": asdict(DEADZONE_PARAMS),
            "tonic_basal_relief": asdict(RELIEF_PARAMS),
        },
        pairing_protocol=dict(
            kc_window_s=[5.0, 6.0],
            dan_burst_hz=250.0,
            dan_burst_duration_s=0.200,
            basal_hz=11.83,
            lags_s=[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
        ),
    )

    if not verify and not (out / "study.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        save(out / "study.json", cfg)
    assert json.loads((out / "study.json").read_text()) == cfg

    res_dz = evaluate_variant(inputs, DEADZONE_PARAMS)
    lags_dz, pdw_dz = pairing_lag_curve(DEADZONE_PARAMS)
    sum_dz = summarize_variant(res_dz, inputs["mbon"], lags_dz, pdw_dz)

    res_rel = evaluate_variant(inputs, RELIEF_PARAMS)
    lags_rel, pdw_rel = pairing_lag_curve(RELIEF_PARAMS)
    sum_rel = summarize_variant(res_rel, inputs["mbon"], lags_rel, pdw_rel)

    arrays = dict(
        mbon=inputs["mbon"],
        pairing_lags=lags_dz,
        pairing_dw_deadzone=pdw_dz,
        pairing_dw_relief=pdw_rel,
    )
    for k, v in res_dz.items():
        arrays[f"dz_{k}"] = v
    for k, v in res_rel.items():
        arrays[f"rel_{k}"] = v

    summary = dict(
        baseline_olfactory_001=baseline_summary,
        deadzone_clamped=sum_dz,
        tonic_basal_relief=sum_rel,
        sensitivity=sensitivity_sweep(inputs),
        convergence=convergence_check(),
    )

    if not verify:
        with (out / "states.npz").open("wb") as f:
            np.savez_compressed(f, **arrays)
        save(out / "summary.json", summary)

    with np.load(out / "states.npz") as z:
        assert set(arrays.keys()) == set(z.files)
        for k, v in arrays.items():
            np.testing.assert_allclose(z[k], v, atol=1e-10, rtol=1e-10)
    disk_summary = json.loads((out / "summary.json").read_text())
    assert disk_summary.keys() == summary.keys()
    return summary


if __name__ == "__main__":
    out_summary = study(verify="--verify" in sys.argv)
    for key in ("deadzone_clamped", "tonic_basal_relief"):
        s = out_summary[key]
        print(
            key,
            f"ref={s['reference']:.6f}",
            f"rest_max={s['rest_max']:.6f} ({s['rest_max_pct_ref']:.2f}%)",
            f"post_cue_max={s['post_cue_continuation_max']:.2e}",
            f"signs={s['correct_sign']}",
            f"su_zero={s['sucrose5_zero_count']}",
            f"within_se={s['fit']['within_se']}",
            f"loo_rmse={s['fit']['loo_rmse']:.3f}",
            f"asym={s['asymmetry_pass']}",
            f"promote={s['promote']}",
        )
