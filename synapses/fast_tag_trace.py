"""Two-stage fast-tag / slow-capture three-factor timing-shift assay on visual KC streams."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from numba import njit

from .anatomy import REPORT, digest, save
from .clearance import LAMBDA
from .pairing import setup
from .plasticity import MAX
from .visual_delay import INITIAL
from .visual_input import DUR, MIXES, OUT as VIS, SPEEDS, load

OUT = Path("results/fast-tag-001")
DT = 0.005
REPLAY_FRAMES = 400
TAU_TAGS_MS = (50, 75, 100)
TAU_CAPS_S = (1.0, 2.0, 5.0)
W_GATES_MS = (50, 100)
DISCRETE_GATE_MS = 5
ALL_GATES_MS = (DISCRETE_GATE_MS, *W_GATES_MS)
SHIFTS_MS = (900, 1000, 1100)
FIXED_DA_SCHEDULES_MS = {
    "post_1150": 1150,
    "post_1200": 1200,
    "centered_1000": 1000,
}
DA_WAVEFORMS = ("train_580ms", "clearance_filtered")
KC_MODES = ("raw", "causal_onset")
TAU_ONSET_S = 0.25
ETA = 0.25
EPS = 1e-12
PRIMARY = dict(
    tau_tag_ms=50,
    tau_cap_s=2.0,
    w_gate_ms=100,
    da_schedule="post_1200",
)


def da_train_580ms(onset_ms, n_frames=DUR, dt=DT):
    """5 x 100 ms pulses with 20 ms gaps (580 ms envelope). Never a 5 ms delta pulse."""
    step_ms = round(dt * 1000)
    if abs(dt * 1000 - step_ms) > 1e-9 or step_ms != 5:
        raise ValueError("Expected 200 Hz (5 ms) grid")
    if onset_ms < 0 or onset_ms % step_ms != 0:
        raise ValueError(f"Onset {onset_ms} ms must align to {step_ms} ms grid")
    start = onset_ms // step_ms
    pulse_frames = 100 // step_ms
    stride_frames = 120 // step_ms
    if start + 4 * stride_frames + pulse_frames > n_frames:
        raise ValueError(f"580 ms train at {onset_ms} ms exceeds {n_frames} frames")
    wave = np.zeros(n_frames, dtype=np.float64)
    for k in range(5):
        s = start + stride_frames * k
        wave[s : s + pulse_frames] = 1.0
    return wave


def clearance_filter(da, lam=LAMBDA, dt=DT):
    """Causal 200 Hz dopamine clearance filter with exp(-dt * LAMBDA) decay."""
    arr = np.asarray(da, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("Expected non-negative finite 1D dopamine array")
    q = math.exp(-dt * lam)
    out = np.empty_like(arr)
    prev = 0.0
    for t in range(len(arr)):
        prev = q * prev + (1.0 - q) * arr[t]
        out[t] = prev
    return out


def make_da_waveform(waveform, onset_ms, n_frames=DUR, dt=DT, lam=LAMBDA):
    """Construct slow dopamine waveform (>= 580 ms span)."""
    train = da_train_580ms(onset_ms, n_frames=n_frames, dt=dt)
    if waveform == "train_580ms":
        return train
    if waveform == "clearance_filtered":
        return clearance_filter(train, lam=lam, dt=dt)
    raise ValueError(f"Unknown DA waveform: {waveform}")


def action_gate(t_action_ms, w_gate_ms, n_frames=DUR, dt=DT):
    """Causal action/tag capture gate active on [t_action, t_action + w_gate)."""
    step_ms = round(dt * 1000)
    if t_action_ms < 0 or t_action_ms % step_ms != 0:
        raise ValueError("t_action_ms must align to 5 ms grid")
    if w_gate_ms <= 0 or w_gate_ms % step_ms != 0:
        raise ValueError("w_gate_ms must be positive multiple of 5 ms")
    start = t_action_ms // step_ms
    width = w_gate_ms // step_ms
    if start + width > n_frames:
        raise ValueError("Gate extends past trial end")
    gate = np.zeros(n_frames, dtype=np.float64)
    gate[start : start + width] = 1.0
    return gate


@njit(cache=True)
def _causal_onset_drive(x, tau_hp_s, dt):
    n, k = x.shape
    q = math.exp(-dt / tau_hp_s)
    b = np.zeros(k, dtype=np.float64)
    out = np.empty((n, k), dtype=np.float64)
    for t in range(n):
        for i in range(k):
            b[i] = q * b[i] + (1.0 - q) * x[t, i]
            diff = x[t, i] - b[i]
            out[t, i] = diff if diff > 0.0 else 0.0
    return out


def causal_onset_drive(x, tau_hp_s=TAU_ONSET_S, dt=DT):
    """Causal high-pass onset KC filter: max(0, x[t] - leaky_baseline[t])."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("Expected non-negative finite 2D KC matrix")
    if tau_hp_s <= 0:
        raise ValueError("tau_hp_s must be positive")
    return _causal_onset_drive(arr, float(tau_hp_s), float(dt))


@njit(cache=True)
def _fast_eligibility_tag(u, tau_tag_s, dt):
    n, k = u.shape
    q = math.exp(-dt / tau_tag_s)
    prev = np.zeros(k, dtype=np.float64)
    out = np.empty((n, k), dtype=np.float64)
    for t in range(n):
        for i in range(k):
            prev[i] = q * prev[i] + (1.0 - q) * u[t, i]
            out[t, i] = prev[i]
    return out


def fast_eligibility_tag(u, tau_tag_s, dt=DT):
    """Stage 1 causal fast synaptic eligibility tag e_i(t)."""
    arr = np.ascontiguousarray(u, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("Expected non-negative finite 2D input")
    if tau_tag_s <= 0:
        raise ValueError("tau_tag_s must be positive")
    return _fast_eligibility_tag(arr, float(tau_tag_s), float(dt))


@njit(cache=True)
def _slow_capture_trace(e, gate, tau_cap_s, dt):
    n, k = e.shape
    q = math.exp(-dt / tau_cap_s)
    prev = np.zeros(k, dtype=np.float64)
    out = np.empty((n, k), dtype=np.float64)
    for t in range(n):
        g = gate[t]
        for i in range(k):
            prev[i] = q * prev[i] + g * e[t, i] * dt
            out[t, i] = prev[i]
    return out


def slow_capture_trace(e, gate, tau_cap_s, dt=DT):
    """Stage 2 causal slow-capture eligibility trace e_tilde_i(t)."""
    arr = np.ascontiguousarray(e, dtype=np.float64)
    g = np.ascontiguousarray(gate, dtype=np.float64)
    if arr.ndim != 2 or g.ndim != 1 or len(arr) != len(g):
        raise ValueError("Mismatched shapes for eligibility tag and gate")
    if tau_cap_s <= 0:
        raise ValueError("tau_cap_s must be positive")
    return _slow_capture_trace(arr, g, float(tau_cap_s), float(dt))


@njit(cache=True)
def _run_causal_plasticity(
    x, da, w_init, tau_tag_s, use_capture, gate, tau_cap_s, use_onset, tau_hp_s, eta, dt, w_max, record_history
):
    n, k = x.shape
    q_tag = math.exp(-dt / tau_tag_s)
    q_cap = math.exp(-dt / tau_cap_s) if use_capture else 0.0
    q_hp = math.exp(-dt / tau_hp_s) if use_onset else 0.0
    b = np.zeros(k, dtype=np.float64)
    e = np.zeros(k, dtype=np.float64)
    et = np.zeros(k, dtype=np.float64)
    w = np.full(k, w_init, dtype=np.float64)
    history = np.empty((n + 1 if record_history else 0, k), dtype=np.float64)
    if record_history:
        history[0] = w
    for t in range(n):
        g = gate[t] if use_capture else 0.0
        d = da[t]
        for i in range(k):
            xi = x[t, i]
            if use_onset:
                b[i] = q_hp * b[i] + (1.0 - q_hp) * xi
                ui = xi - b[i]
                if ui < 0.0:
                    ui = 0.0
            else:
                ui = xi
            e[i] = q_tag * e[i] + (1.0 - q_tag) * ui
            if use_capture:
                et[i] = q_cap * et[i] + g * e[i] * dt
                elig = et[i]
            else:
                elig = e[i]
            wi = w[i] - eta * d * elig * dt
            if wi < 0.0:
                wi = 0.0
            elif wi > w_max:
                wi = w_max
            w[i] = wi
        if record_history:
            history[t + 1] = w
    return w, history


def simulate_plasticity(
    x_eligible,
    da_wave,
    w_initial,
    tau_tag_s,
    tau_cap_s=None,
    gate=None,
    kc_mode="raw",
    tau_hp_s=TAU_ONSET_S,
    eta=ETA,
    dt=DT,
    w_max=MAX,
    return_history=False,
):
    """Strictly causal two-stage plasticity integration."""
    x = np.ascontiguousarray(x_eligible, dtype=np.float64)
    da = np.ascontiguousarray(da_wave, dtype=np.float64)
    if x.ndim != 2 or da.ndim != 1 or len(x) != len(da):
        raise ValueError("Expected x (T, K) and da (T,) of matching length")
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("KC activity must be finite and non-negative")
    if not np.isfinite(da).all() or np.any(da < 0):
        raise ValueError("Dopamine waveform must be finite and non-negative")
    if not (0.0 <= w_initial <= w_max):
        raise ValueError("w_initial out of bounds [0, w_max]")
    if kc_mode not in KC_MODES:
        raise ValueError(f"Unknown kc_mode: {kc_mode}")
    use_capture = gate is not None
    if use_capture:
        if tau_cap_s is None or tau_cap_s <= 0:
            raise ValueError("tau_cap_s must be positive when gate is provided")
        g = np.ascontiguousarray(gate, dtype=np.float64)
        if g.shape != (len(x),):
            raise ValueError("gate shape mismatch")
    else:
        g = np.empty(0, dtype=np.float64)
        tau_cap_s = 1.0
    w_final, history = _run_causal_plasticity(
        x,
        da,
        float(w_initial),
        float(tau_tag_s),
        use_capture,
        g,
        float(tau_cap_s),
        kc_mode == "causal_onset",
        float(tau_hp_s),
        float(eta),
        float(dt),
        float(w_max),
        bool(return_history),
    )
    if return_history:
        return w_final, history
    return w_final


def evaluate_peaks(curves, shifts_ms=SHIFTS_MS, dt=DT, eps=EPS):
    """Evaluate strict unique positive peak ordering across 3 timing shifts."""
    arr = np.asarray(curves, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(shifts_ms):
        raise ValueError(f"Expected curves shape ({len(shifts_ms)}, T)")
    step_ms = round(dt * 1000)
    t_peaks = []
    amplitudes = []
    tie_counts = []
    unique_flags = []
    for row in arr:
        high = float(row.max())
        amplitudes.append(high)
        if high <= eps:
            tie_counts.append(0)
            unique_flags.append(False)
            t_peaks.append(-1)
        else:
            ties = int(np.sum((high - row) <= eps))
            tie_counts.append(ties)
            is_unique = ties == 1
            unique_flags.append(is_unique)
            t_peaks.append(int((int(row.argmax()) + 1) * step_ms) if is_unique else -1)
    ordered = bool(
        all(t > 0 for t in t_peaks)
        and all(b - a >= step_ms for a, b in zip(t_peaks, t_peaks[1:]))
    )
    peak_errors = [int(t - s) if t > 0 else None for t, s in zip(t_peaks, shifts_ms)]
    return dict(
        t_peaks_ms=t_peaks,
        amplitudes=amplitudes,
        tie_counts=tie_counts,
        unique=unique_flags,
        ordered=ordered,
        peak_errors_ms=peak_errors,
    )


def verify_slow_da(dt=DT, lam=LAMBDA):
    """Assert all dopamine waveforms span >= 580 ms (no 5 ms delta shortcut)."""
    train = da_train_580ms(1000, n_frames=DUR, dt=dt)
    active_idx = np.flatnonzero(train > 0)
    span_ms = int((active_idx[-1] - active_idx[0] + 1) * round(dt * 1000))
    active_ms = int(len(active_idx) * round(dt * 1000))
    if span_ms < 580 or active_ms < 500:
        raise AssertionError("Dopamine pulse train violates >= 580 ms duration rule")
    cleared = clearance_filter(train, lam=lam, dt=dt)
    # Check exact exponential decay after train ends (frame 316 onward)
    tail = cleared[316:500]
    expected_ratio = math.exp(-dt * lam)
    ratios = tail[1:] / tail[:-1]
    np.testing.assert_allclose(ratios, expected_ratio, rtol=1e-12, atol=1e-12)
    half_peak_frames = int(np.sum(cleared >= 0.5 * cleared.max()))
    return dict(
        train_span_ms=span_ms,
        train_active_ms=active_ms,
        train_pulse_count=5,
        train_pulse_ms=100,
        train_gap_ms=20,
        clearance_lambda_s=float(lam),
        clearance_tau_s=float(1.0 / lam),
        clearance_q_200hz=float(expected_ratio),
        clearance_fwhm_ms=int(half_peak_frames * round(dt * 1000)),
        uses_5ms_da_pulse=False,
        slow_da_verified=True,
    )


def _mean_abs_error(rows):
    errs = [abs(e) for r in rows for e in r["peak_errors_ms"] if e is not None]
    return float(np.mean(errs)) if errs else None


def run(out=OUT, verify=False):
    counts, masks, types = setup()
    j, = np.flatnonzero(types == "MBON05")
    mask = masks[j]
    c = counts[j, mask].astype(np.float64)

    protocol = dict(
        dt=DT,
        n_frames=DUR,
        replay_frames=REPLAY_FRAMES,
        tau_tags_ms=list(TAU_TAGS_MS),
        tau_caps_s=list(TAU_CAPS_S),
        w_gates_ms=list(ALL_GATES_MS),
        shifts_ms=list(SHIFTS_MS),
        fixed_da_schedules_ms=FIXED_DA_SCHEDULES_MS,
        da_waveforms=list(DA_WAVEFORMS),
        kc_modes=list(KC_MODES),
        tau_onset_s=TAU_ONSET_S,
        eta=ETA,
        da_clearance_lambda=float(LAMBDA),
        da_train_span_ms=580,
        da_train_active_ms=500,
        no_5ms_da_pulse=True,
        primary=PRIMARY,
        initial=INITIAL,
        output=int(j),
        slots=np.flatnonzero(mask).tolist(),
        circuit=digest(REPORT / "circuit.npz"),
        inputs=digest(VIS / "inputs.json"),
        keys=None,
        judgments=None,
    )

    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        save(
            out / "study.json",
            dict(
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                **protocol,
            ),
        )
    cfg = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert {k: cfg[k] for k in protocol} == protocol

    slow_da_meta = verify_slow_da()

    # Load read-only visual-delay-001 KC streams
    streams = {}
    for speed in SPEEDS:
        data = load(VIS, speed)
        for mix in MIXES:
            streams[speed, mix] = np.ascontiguousarray(data[str(mix)][:, mask], dtype=np.float64)

    # Precompute DA waveforms and gates
    da_shifted = {
        wf: [make_da_waveform(wf, s) for s in SHIFTS_MS] for wf in DA_WAVEFORMS
    }
    da_fixed = {
        (wf, sched): make_da_waveform(wf, onset_ms)
        for wf in DA_WAVEFORMS
        for sched, onset_ms in FIXED_DA_SCHEDULES_MS.items()
    }
    gates = {
        w_gate: [action_gate(s, w_gate) for s in SHIFTS_MS] for w_gate in ALL_GATES_MS
    }

    # --- Contrast A: Shifting DA onset (900/1000/1100 ms) with fast tag only ---
    contrast_a = {}
    contrast_a_raw_curves = {}
    for kc_mode in KC_MODES:
        for wf in DA_WAVEFORMS:
            for tau_tag_ms in TAU_TAGS_MS:
                tau_tag_s = tau_tag_ms / 1000.0
                key = f"{kc_mode}_{wf}_tag{tau_tag_ms}"
                raw_deltas = {}
                for speed in SPEEDS:
                    for mix in MIXES:
                        x = streams[speed, mix]
                        x_rep = x[:REPLAY_FRAMES]
                        for level, w0 in INITIAL.items():
                            curves = np.empty((len(SHIFTS_MS), REPLAY_FRAMES), dtype=np.float64)
                            w_finals = np.empty((len(SHIFTS_MS), len(c)), dtype=np.float64)
                            for si, da in enumerate(da_shifted[wf]):
                                wf_out = simulate_plasticity(
                                    x, da, w0, tau_tag_s, kc_mode=kc_mode
                                )
                                w_finals[si] = wf_out
                                curves[si] = ((w0 - wf_out) * c) @ x_rep.T
                            raw_deltas[speed, mix, level] = (curves, w_finals)

                cond_rows = {}
                raw_pass = 0
                adj_pass = 0
                for speed in SPEEDS[1:]:
                    for mix in MIXES:
                        for level in INITIAL:
                            cname = f"{speed}_{mix}_{level}"
                            raw_c, _ = raw_deltas[speed, mix, level]
                            ctrl_c, _ = raw_deltas[0, mix, level]
                            adj_c = raw_c - ctrl_c
                            r_eval = evaluate_peaks(raw_c)
                            a_eval = evaluate_peaks(adj_c)
                            raw_pass += int(r_eval["ordered"])
                            adj_pass += int(a_eval["ordered"])
                            cond_rows[cname] = dict(raw=r_eval, adjusted=a_eval)
                contrast_a[key] = dict(
                    kc_mode=kc_mode,
                    da_waveform=wf,
                    tau_tag_ms=tau_tag_ms,
                    raw_passed=raw_pass,
                    adj_passed=adj_pass,
                    total_conditions=18,
                    mean_abs_error_raw_ms=_mean_abs_error([v["raw"] for v in cond_rows.values()]),
                    mean_abs_error_adj_ms=_mean_abs_error([v["adjusted"] for v in cond_rows.values()]),
                    conditions=cond_rows if tau_tag_ms == PRIMARY["tau_tag_ms"] else None,
                )
                if tau_tag_ms == PRIMARY["tau_tag_ms"]:
                    contrast_a_raw_curves[kc_mode, wf] = raw_deltas

    # --- Contrast B: Shifting action/tag capture (900/1000/1100 ms) under fixed slow DA ---
    contrast_b = {}
    contrast_b_primary_curves = {}
    for kc_mode in KC_MODES:
        for wf in DA_WAVEFORMS:
            for sched in FIXED_DA_SCHEDULES_MS:
                da = da_fixed[wf, sched]
                for tau_tag_ms in TAU_TAGS_MS:
                    tau_tag_s = tau_tag_ms / 1000.0
                    for tau_cap_s in TAU_CAPS_S:
                        for w_gate_ms in ALL_GATES_MS:
                            key = f"{kc_mode}_{wf}_{sched}_tag{tau_tag_ms}_cap{int(tau_cap_s)}s_gate{w_gate_ms}"
                            raw_deltas = {}
                            for speed in SPEEDS:
                                for mix in MIXES:
                                    x = streams[speed, mix]
                                    x_rep = x[:REPLAY_FRAMES]
                                    for level, w0 in INITIAL.items():
                                        curves = np.empty((len(SHIFTS_MS), REPLAY_FRAMES), dtype=np.float64)
                                        w_finals = np.empty((len(SHIFTS_MS), len(c)), dtype=np.float64)
                                        for si, gate in enumerate(gates[w_gate_ms]):
                                            wf_out = simulate_plasticity(
                                                x,
                                                da,
                                                w0,
                                                tau_tag_s,
                                                tau_cap_s=tau_cap_s,
                                                gate=gate,
                                                kc_mode=kc_mode,
                                            )
                                            w_finals[si] = wf_out
                                            curves[si] = ((w0 - wf_out) * c) @ x_rep.T
                                        raw_deltas[speed, mix, level] = (curves, w_finals)

                            cond_rows = {}
                            raw_pass = 0
                            adj_pass = 0
                            for speed in SPEEDS[1:]:
                                for mix in MIXES:
                                    for level in INITIAL:
                                        cname = f"{speed}_{mix}_{level}"
                                        raw_c, _ = raw_deltas[speed, mix, level]
                                        ctrl_c, _ = raw_deltas[0, mix, level]
                                        adj_c = raw_c - ctrl_c
                                        r_eval = evaluate_peaks(raw_c)
                                        a_eval = evaluate_peaks(adj_c)
                                        raw_pass += int(r_eval["ordered"])
                                        adj_pass += int(a_eval["ordered"])
                                        cond_rows[cname] = dict(raw=r_eval, adjusted=a_eval)

                            is_detail = (
                                tau_tag_ms == PRIMARY["tau_tag_ms"]
                                and tau_cap_s == PRIMARY["tau_cap_s"]
                                and w_gate_ms == PRIMARY["w_gate_ms"]
                            )
                            contrast_b[key] = dict(
                                kc_mode=kc_mode,
                                da_waveform=wf,
                                da_schedule=sched,
                                da_onset_ms=FIXED_DA_SCHEDULES_MS[sched],
                                tau_tag_ms=tau_tag_ms,
                                tau_cap_s=tau_cap_s,
                                w_gate_ms=w_gate_ms,
                                raw_passed=raw_pass,
                                adj_passed=adj_pass,
                                total_conditions=18,
                                mean_abs_error_raw_ms=_mean_abs_error([v["raw"] for v in cond_rows.values()]),
                                mean_abs_error_adj_ms=_mean_abs_error([v["adjusted"] for v in cond_rows.values()]),
                                conditions=cond_rows if is_detail else None,
                            )
                            if is_detail and sched == PRIMARY["da_schedule"]:
                                contrast_b_primary_curves[kc_mode, wf] = raw_deltas
                            print(
                                f"B {key}: raw={raw_pass}/18 adj={adj_pass}/18",
                                flush=True,
                            )

    # Save / verify streams_*.npz for reproducible primary artifacts
    for speed in SPEEDS:
        for mix in MIXES:
            arrays = {}
            for kc_mode in KC_MODES:
                for wf in DA_WAVEFORMS:
                    for level in INITIAL:
                        ca_raw, ca_w = contrast_a_raw_curves[kc_mode, wf][speed, mix, level]
                        cb_raw, cb_w = contrast_b_primary_curves[kc_mode, wf][speed, mix, level]
                        prefix_a = f"contrastA_{kc_mode}_{wf}_{level}"
                        prefix_b = f"contrastB_{kc_mode}_{wf}_{level}"
                        arrays[prefix_a + "_raw_delta"] = ca_raw
                        arrays[prefix_a + "_w_final"] = ca_w
                        arrays[prefix_b + "_raw_delta"] = cb_raw
                        arrays[prefix_b + "_w_final"] = cb_w
                        if speed != 0:
                            ca_ctrl, _ = contrast_a_raw_curves[kc_mode, wf][0, mix, level]
                            cb_ctrl, _ = contrast_b_primary_curves[kc_mode, wf][0, mix, level]
                            arrays[prefix_a + "_adj_delta"] = ca_raw - ca_ctrl
                            arrays[prefix_b + "_adj_delta"] = cb_raw - cb_ctrl
            fpath = out / f"streams_{speed}_{mix}.npz"
            if not verify:
                with fpath.open("wb") as f:
                    np.savez_compressed(f, **arrays)
            with np.load(fpath) as z:
                assert sorted(z.files) == sorted(arrays)
                for k, v in arrays.items():
                    np.testing.assert_allclose(z[k], v, atol=1e-12, rtol=1e-10)

    # Build ablation comparison & gates
    ablation = []
    for kc_mode in KC_MODES:
        for wf in DA_WAVEFORMS:
            ka = f"{kc_mode}_{wf}_tag50"
            ra = contrast_a[ka]
            ablation.append(
                dict(
                    arm="contrast_A_da_shift",
                    kc_mode=kc_mode,
                    da_waveform=wf,
                    da_schedule="shifted_900_1000_1100",
                    tau_tag_ms=50,
                    tau_cap_s=None,
                    w_gate_ms=None,
                    raw_passed=ra["raw_passed"],
                    adj_passed=ra["adj_passed"],
                    mean_abs_error_raw_ms=ra["mean_abs_error_raw_ms"],
                    mean_abs_error_adj_ms=ra["mean_abs_error_adj_ms"],
                )
            )
            for sched in FIXED_DA_SCHEDULES_MS:
                for w_gate_ms in ALL_GATES_MS:
                    kb = f"{kc_mode}_{wf}_{sched}_tag50_cap2s_gate{w_gate_ms}"
                    rb = contrast_b[kb]
                    ablation.append(
                        dict(
                            arm="contrast_B_action_capture",
                            kc_mode=kc_mode,
                            da_waveform=wf,
                            da_schedule=sched,
                            tau_tag_ms=50,
                            tau_cap_s=2.0,
                            w_gate_ms=w_gate_ms,
                            raw_passed=rb["raw_passed"],
                            adj_passed=rb["adj_passed"],
                            mean_abs_error_raw_ms=rb["mean_abs_error_raw_ms"],
                            mean_abs_error_adj_ms=rb["mean_abs_error_adj_ms"],
                        )
                    )

    p_raw_train = contrast_b["raw_train_580ms_post_1200_tag50_cap2s_gate100"]
    p_raw_clear = contrast_b["raw_clearance_filtered_post_1200_tag50_cap2s_gate100"]
    p_on_train = contrast_b["causal_onset_train_580ms_post_1200_tag50_cap2s_gate100"]
    p_on_clear = contrast_b["causal_onset_clearance_filtered_post_1200_tag50_cap2s_gate100"]

    gates_summary = dict(
        slow_da_verified=slow_da_meta["slow_da_verified"],
        contrast_a_best_raw=max(r["raw_passed"] for r in contrast_a.values()),
        contrast_a_best_adj=max(r["adj_passed"] for r in contrast_a.values()),
        contrast_b_primary_raw_kc_train=dict(
            raw_passed=p_raw_train["raw_passed"],
            adj_passed=p_raw_train["adj_passed"],
            raw_all_18=p_raw_train["raw_passed"] == 18,
            adj_all_18=p_raw_train["adj_passed"] == 18,
        ),
        contrast_b_primary_raw_kc_clearance=dict(
            raw_passed=p_raw_clear["raw_passed"],
            adj_passed=p_raw_clear["adj_passed"],
            raw_all_18=p_raw_clear["raw_passed"] == 18,
            adj_all_18=p_raw_clear["adj_passed"] == 18,
        ),
        contrast_b_primary_causal_onset_train=dict(
            raw_passed=p_on_train["raw_passed"],
            adj_passed=p_on_train["adj_passed"],
            raw_all_18=p_on_train["raw_passed"] == 18,
            adj_all_18=p_on_train["adj_passed"] == 18,
        ),
        contrast_b_primary_causal_onset_clearance=dict(
            raw_passed=p_on_clear["raw_passed"],
            adj_passed=p_on_clear["adj_passed"],
            raw_all_18=p_on_clear["raw_passed"] == 18,
            adj_all_18=p_on_clear["adj_passed"] == 18,
        ),
        raw_kc_all_18_raw_replay=bool(
            p_raw_train["raw_passed"] == 18 and p_raw_clear["raw_passed"] == 18
        ),
        raw_kc_all_18_adjusted_replay=bool(
            p_raw_train["adj_passed"] == 18 and p_raw_clear["adj_passed"] == 18
        ),
        causal_onset_all_18_both=bool(
            p_on_train["raw_passed"] == 18
            and p_on_train["adj_passed"] == 18
            and p_on_clear["raw_passed"] == 18
            and p_on_clear["adj_passed"] == 18
        ),
    )

    report = dict(
        slow_da_verification=slow_da_meta,
        gates=gates_summary,
        ablation_comparison=ablation,
        contrast_a=contrast_a,
        contrast_b=contrast_b,
    )

    summary_path = out / "summary.json"
    if not verify:
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        assert saved["gates"] == report["gates"]
        assert saved["slow_da_verification"] == report["slow_da_verification"]
        assert saved["ablation_comparison"] == report["ablation_comparison"]
        for k, row in report["contrast_b"].items():
            assert saved["contrast_b"][k]["raw_passed"] == row["raw_passed"]
            assert saved["contrast_b"][k]["adj_passed"] == row["adj_passed"]

    print("GATES:", json.dumps(gates_summary, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run(OUT, verify="--verify" in sys.argv)
