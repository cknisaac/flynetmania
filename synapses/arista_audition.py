"""Stage 2 Biomechanical Antennal Arista + NOMPC / Nanchung Hair-Cell Audition (`synapses/arista_audition.py`).

Replaces the phenomenological IIR filter bank + Poisson spike draw in `jon_audio.py` and
`complete_cns_osu_benchmark.transduce_chart_audio_to_jo_spikes` with a strictly causal,
`@njit`-accelerated biophysical *Drosophila* auditory periphery driving all `359` real
FlyWire FAFB v783 Johnston's Organ (`JO-A` & `JO-B`) mechanosensory neurons:

  1. **Biomechanical Antennal Arista / Funiculus Oscillator**
     (*Göpfert & Robert 2001, 2002; Nadrowski et al. 2008; Kamikouchi et al. 2009*):
     - Strictly causal 2nd-order mechanical ODE integrated with sub-stepped RK2
       (`dt <= 0.1 ms`; at `8000 Hz` audio, `2` substeps/sample -> `dt = 0.0625 ms`,
       unconditionally stable and accurate past `2 kHz` with zero-order hold on `u_air(t)`):
         `I * d2theta/dt2 + c(theta, omega) * dtheta/dt + k(theta) * theta = F_air(t)`
     - Physiologically grounded **active nonlinear gating compliance / stiffness saturation**
       (*Nadrowski et al. 2008*): higher small-signal compliance and active amplification at
       low acoustic amplitudes, transitioning smoothly to compressive stiffening and passive
       viscous damping at loud sound, with natural best frequency `f_0 ~ 250-300 Hz` and
       `Q ~ 1.4`.

  2. **Two Mechanosensory Hair-Cell Transducer Populations on Real FlyWire `JO-A` & `JO-B`:**
     - Partitions the exact `359` real FlyWire FAFB v783 `JO-A/B` neurons from
       `.cache/visual-002/neurons.tsv` (strictly ascending `root_id` order matching
       `jon_audio._anatomy` and `whole_brain_139k_v2_plastic.py`):
         * **`JO-A` (`99` neurons: `JO-A1..A5`) — `NOMPC` (TRPN1) fast phasic channel:**
           Fast-adapting gating spring displacement (`x_a = theta - a_fast`,
           `tau_adapt_a ~ 4-8 ms`) coupled with viscoelastic velocity stretch across
           opposing scolopidial orientations (`+1 / -1` bidirectional population
           rectification) and fast Ca²⁺ transducer desensitization; tuned to higher
           frequencies (`200-600 Hz`) and sharp drum/percussion transients.
         * **`JO-B` (`260` neurons: `JO-B1_a..B4_b`) — `Nanchung` / `Inactive` (TRPV) tonic /
           low-frequency channel:**
           Low-pass mechanical coupling (`tau_lp_b ~ 1.8 ms`) + slow adaptation
           (`tau_adapt_b ~ 30-60 ms`) across opposing orientations; tuned to lower
           frequencies (`80-250 Hz`) and sustained song-pulse / bass envelopes.
     - Each of the `359` neurons runs a strictly causal `1 ms` exponential-Euler `COBA`
       spiking receptor membrane (`V_rest = -55 mV`, `V_th = -45 mV` heterogeneous spread,
       `E_dep = 0 mV`, `E_K = -75 mV`, `t_ref = 2.0 ms`, basal spontaneous rate) producing
       exact `1 ms` binary spikes.

  3. **Drop-In Interface:**
     - `transduce_chart_audio_arista_to_jo_spikes(...)`: drop-in replacement for
       `transduce_chart_audio_to_jo_spikes` supporting `(n_ms, 359)` or `(T_frames, 5, 359)`
       spike tensors plus rich telemetry (`arista_rms_deg`, `jo_a_hz`, `jo_b_hz`,
       `nompc_p_open_mean`, `nan_p_open_mean`, `n_jo_a`, `n_jo_b`).
"""
from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Any

from numba import njit
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants & Biophysical Configuration
# ---------------------------------------------------------------------------

DEFAULT_CACHE = Path(".cache/visual-002")
SAMPLE_RATE: int = 8000
MAX_MECH_DT_S: float = 0.0001  # <= 0.1 ms mechanical substep guarantee

# Reference FlyWire FAFB v783 JO-A/B counts (verified against .cache/visual-002/neurons.tsv)
EXPECTED_N_JO_TOTAL: int = 359
EXPECTED_N_JO_A: int = 99
EXPECTED_N_JO_B: int = 260

ARISTA_DEFAULT_CFG: dict[str, float] = {
    # 1. Antennal Arista / Funiculus 2nd-Order Mechanics (Göpfert & Robert 2001/2002; Nadrowski et al. 2008)
    "f0_hz": 280.0,               # passive natural resonance frequency (Hz); active small-signal ~247 Hz
    "q_factor": 1.40,             # baseline quality factor Q
    "alpha_gate": 0.22,           # small-displacement gating compliance softening (< 1.0 strictly restoring)
    "alpha_act": 0.28,            # small-displacement active dynein amplification (lowers damping at low amp)
    "beta_comp": 1.35,            # compressive nonlinear stiffening at loud sound
    "beta_damp": 0.70,            # nonlinear passive damping saturation at loud sound
    "theta_gate_rad": 0.0075,     # gating compliance angular scale (~0.43 deg)
    "theta_sat_rad": 0.032,       # compressive hardening angular scale (~1.83 deg)
    "drive_scale_rad": 0.052,     # steady angular deflection per unit u_air at DC (scaled by omega0^2)

    # 2. NOMPC (TRPN1) Fast Phasic Hair-Cell Transduction (JO-A, 99 neurons)
    "tau_adapt_a_min_ms": 4.0,    # fast gating-spring adaptation motor min (ms)
    "tau_adapt_a_max_ms": 8.0,    # fast gating-spring adaptation motor max (ms)
    "c_pos_a": 0.28,              # fast-adapting displacement coupling weight
    "c_vel_a": 1.05,              # viscoelastic velocity-coupled stretch weight (normalized by omega0)
    "x_half_a_rad": 0.0096,       # Boltzmann half-activation for NOMPC (rad equivalent)
    "x_half_a_spread": 0.0028,    # per-neuron heterogeneous threshold spread (rad)
    "sigma_a_rad": 0.0031,        # Boltzmann slope factor (rad) -> resting P_open ~ 0.043
    "k_desens_a": 0.0075,         # fast Ca2+-dependent NOMPC desensitization shift (rad)
    "tau_desens_a_ms": 20.0,      # NOMPC desensitization time constant (ms)
    "g_max_a_ns": 3.4,            # peak NOMPC cationic transduction conductance (nS)
    "dg_sfa_a_ns": 0.45,          # JO-A spike-frequency adaptation K+ step (nS)
    "tau_sfa_a_ms": 18.0,         # JO-A SFA time constant (ms)

    # 3. Nanchung / Inactive (TRPV) Tonic / Low-Frequency Transduction (JO-B, 260 neurons)
    "tau_lp_b_ms": 2.00,          # low-pass mechanical coupling onto JO-B (f_c ~ 80 Hz)
    "tau_adapt_b_min_ms": 30.0,   # slow adaptation min (ms)
    "tau_adapt_b_max_ms": 60.0,   # slow adaptation max (ms)
    "alpha_adapt_b": 0.65,        # partial adaptation retaining 35% tonic sustained sensitivity
    "x_half_b_rad": 0.0046,       # Boltzmann half-activation for Nanchung (rad)
    "x_half_b_spread": 0.0015,    # per-neuron heterogeneous threshold spread (rad)
    "sigma_b_rad": 0.0016,        # Boltzmann slope factor (rad) -> resting P_open ~ 0.053
    "g_max_b_ns": 3.0,            # peak Nanchung/Inactive cationic conductance (nS)
    "dg_sfa_b_ns": 0.14,          # mild JO-B tonic SFA K+ step (nS)
    "tau_sfa_b_ms": 45.0,         # JO-B SFA time constant (ms)

    # 4. Strictly Causal 1 ms COBA Spiking Receptor Membrane (all 359 JO-A/B neurons)
    "v_rest_mv": -55.0,           # resting / leak reversal potential (mV)
    "v_reset_mv": -55.0,          # post-spike reset potential (mV)
    "v_th_mv": -45.0,             # mean spike threshold (mV)
    "v_th_spread_mv": 1.4,        # per-neuron heterogeneous threshold half-range (+/- mV)
    "e_dep_mv": 0.0,              # cationic mechanotransduction reversal potential (mV)
    "e_k_mv": -75.0,              # K+ SFA reversal potential (mV)
    "c_m_pf": 4.0,                # membrane capacitance (pF) -> tau_m = 4.0 ms
    "g_l_ns": 1.0,                # leak conductance (nS)
    "t_ref_ms": 2.0,              # absolute refractory period (ms)
    "basal_spont_hz": 1.0,        # basal spontaneous firing rate at silence (Hz)
    "g_spont_ns": 1.6,            # miniature spontaneous channel flicker conductance (nS)

    # 5. Strictly Causal Acoustic Sub-Bass Roll-Off + Sidechain RMS AGC + Soft Limiter
    "agc_f_hp_hz": 190.0,         # 1-pole causal sub-bass roll-off (Hz; arista particle-velocity band)
    "agc_f_det_lp_hz": 450.0,     # causal sidechain low-pass for arista-band RMS detection (Hz)
    "agc_target_rms": 0.058,      # target detector RMS matching synthetic calibration
    "agc_tau_ms": 500.0,          # causal AGC RMS averaging time constant (ms; 400-800 ms)
    "agc_max_gain": 1.50,         # maximum quiet-passage gain (prevents silence/noise amplification)
    "agc_min_gain": 0.05,         # minimum gain floor
    "agc_soft_limit": 0.95,       # tanh soft-limiter ceiling strictly inside [-1, 1]
    "agc_rms_floor": 1e-4,        # causal RMS floor (exact 0.0 output in silence)
}


# ---------------------------------------------------------------------------
# 1. Exact FlyWire FAFB v783 359 JO-A / JO-B Partition Loader
# ---------------------------------------------------------------------------

def _resolve_cache_dir(cache: str | Path | None = None) -> Path:
    if cache is not None:
        return Path(cache)
    return Path(os.environ.get("VISUAL_KC_CACHE", str(DEFAULT_CACHE)))


@lru_cache(maxsize=8)
def _load_jo_ab_partition_cached(cache_str: str) -> dict[str, Any]:
    cache_path = Path(cache_str)
    neurons_tsv = cache_path / "neurons.tsv"
    if not neurons_tsv.exists():
        raise FileNotFoundError(f"Missing FlyWire neurons.tsv at {neurons_tsv}")

    df = pd.read_csv(
        neurons_tsv,
        sep="\t",
        usecols=["root_id", "cell_type", "side"],
        dtype={"root_id": "int64"},
        low_memory=False,
    )
    ct_series = df["cell_type"].fillna("").astype(str)
    mask = ct_series.str.startswith(("JO-A", "JO-B"))
    jo = df.loc[mask].sort_values("root_id", kind="mergesort")

    root_ids = jo["root_id"].to_numpy(dtype=np.int64)
    cell_types = tuple(jo["cell_type"].astype(str).tolist())
    sides = tuple(jo["side"].fillna("").astype(str).tolist())
    is_jo_a = np.asarray([c.startswith("JO-A") for c in cell_types], dtype=np.bool_)
    is_jo_b = ~is_jo_a

    subtype_counts: dict[str, int] = {}
    for c in cell_types:
        subtype_counts[c] = subtype_counts.get(c, 0) + 1

    return {
        "cache": cache_str,
        "root_ids": root_ids,
        "cell_types": cell_types,
        "sides": sides,
        "is_jo_a": is_jo_a,
        "is_jo_b": is_jo_b,
        "n_jo": int(len(root_ids)),
        "n_jo_a": int(is_jo_a.sum()),
        "n_jo_b": int(is_jo_b.sum()),
        "subtype_counts": subtype_counts,
    }


def load_jo_ab_partition(cache: str | Path | None = None) -> dict[str, Any]:
    """Load the exact FlyWire FAFB v783 `359` `JO-A/B` partition (`99` `JO-A`, `260` `JO-B`).

    Neuron ordering is strictly ascending by `root_id`, matching `jon_audio._anatomy` and
    `whole_brain_139k_v2_plastic.build_v2_plastic_anatomy`.
    """
    resolved = _resolve_cache_dir(cache).resolve()
    raw = _load_jo_ab_partition_cached(str(resolved))
    return {
        "cache": raw["cache"],
        "root_ids": raw["root_ids"].copy(),
        "cell_types": raw["cell_types"],
        "sides": raw["sides"],
        "is_jo_a": raw["is_jo_a"].copy(),
        "is_jo_b": raw["is_jo_b"].copy(),
        "n_jo": raw["n_jo"],
        "n_jo_a": raw["n_jo_a"],
        "n_jo_b": raw["n_jo_b"],
        "subtype_counts": dict(raw["subtype_counts"]),
    }


def build_jo_neuron_parameters(
    n_jo: int = EXPECTED_N_JO_TOTAL,
    *,
    is_jo_a: np.ndarray | None = None,
    cache: str | Path | None = None,
    cfg: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Construct deterministic per-neuron biophysical parameters for all `JO-A/B` receptors.

    When `is_jo_a` is omitted and `n_jo == 359`, loads the exact real FlyWire FAFB v783
    `JO-A` (`99`) / `JO-B` (`260`) cell-type partition from `.cache/visual-002/neurons.tsv`.
    """
    if n_jo < 0:
        raise ValueError(f"n_jo must be nonnegative, got {n_jo}")
    p = ARISTA_DEFAULT_CFG if cfg is None else {**ARISTA_DEFAULT_CFG, **cfg}

    if is_jo_a is not None:
        jo_a_mask = np.asarray(is_jo_a, dtype=np.bool_)
        if jo_a_mask.ndim != 1 or len(jo_a_mask) != n_jo:
            raise ValueError(f"is_jo_a must have shape ({n_jo},), got {jo_a_mask.shape}")
    elif n_jo == EXPECTED_N_JO_TOTAL:
        part = load_jo_ab_partition(cache)
        if part["n_jo"] != n_jo:
            raise ValueError(f"Expected {n_jo} JO-A/B neurons in FlyWire cache, found {part['n_jo']}")
        jo_a_mask = part["is_jo_a"]
    else:
        # Synthetic small-N fallback preserving the exact 99/359 FlyWire JO-A fraction
        n_a = int(round(n_jo * (EXPECTED_N_JO_A / EXPECTED_N_JO_TOTAL)))
        if n_jo >= 2:
            n_a = max(1, min(n_jo - 1, n_a))
        jo_a_mask = np.zeros(n_jo, dtype=np.bool_)
        if n_a > 0:
            # Interleave deterministically across indices
            idx_a = np.linspace(0, n_jo - 1, n_a, dtype=np.int64)
            jo_a_mask[idx_a] = True

    orientation = np.empty(n_jo, dtype=np.float64)
    tau_adapt_ms = np.empty(n_jo, dtype=np.float64)
    x_half = np.empty(n_jo, dtype=np.float64)
    v_th_mv = np.empty(n_jo, dtype=np.float64)
    g_max_ns = np.empty(n_jo, dtype=np.float64)
    dg_sfa_ns = np.empty(n_jo, dtype=np.float64)
    tau_sfa_ms = np.empty(n_jo, dtype=np.float64)

    a_idxs = np.flatnonzero(jo_a_mask)
    b_idxs = np.flatnonzero(~jo_a_mask)

    # Golden-ratio quasi-random stratification for smooth, reproducible per-neuron heterogeneity
    phi = 0.6180339887498949

    n_a = len(a_idxs)
    for rank, i in enumerate(a_idxs):
        u_lin = (rank + 0.5) / max(n_a, 1)
        u_q1 = (rank * phi) % 1.0
        u_q2 = ((rank * 0.7548776662466927) + 0.13) % 1.0
        orientation[i] = 1.0 if (rank % 2 == 0) else -1.0
        tau_adapt_ms[i] = p["tau_adapt_a_min_ms"] + (p["tau_adapt_a_max_ms"] - p["tau_adapt_a_min_ms"]) * u_q1
        x_half[i] = p["x_half_a_rad"] + p["x_half_a_spread"] * (2.0 * u_lin - 1.0)
        v_th_mv[i] = p["v_th_mv"] + p["v_th_spread_mv"] * (2.0 * u_q2 - 1.0)
        g_max_ns[i] = p["g_max_a_ns"] * (0.90 + 0.20 * u_q1)
        dg_sfa_ns[i] = p["dg_sfa_a_ns"]
        tau_sfa_ms[i] = p["tau_sfa_a_ms"]

    n_b = len(b_idxs)
    for rank, i in enumerate(b_idxs):
        u_lin = (rank + 0.5) / max(n_b, 1)
        u_q1 = (rank * phi) % 1.0
        u_q2 = ((rank * 0.7548776662466927) + 0.37) % 1.0
        orientation[i] = 1.0 if (rank % 2 == 0) else -1.0
        tau_adapt_ms[i] = p["tau_adapt_b_min_ms"] + (p["tau_adapt_b_max_ms"] - p["tau_adapt_b_min_ms"]) * u_q1
        x_half[i] = p["x_half_b_rad"] + p["x_half_b_spread"] * (2.0 * u_lin - 1.0)
        v_th_mv[i] = p["v_th_mv"] + p["v_th_spread_mv"] * (2.0 * u_q2 - 1.0)
        g_max_ns[i] = p["g_max_b_ns"] * (0.90 + 0.20 * u_q1)
        dg_sfa_ns[i] = p["dg_sfa_b_ns"]
        tau_sfa_ms[i] = p["tau_sfa_b_ms"]

    return {
        "is_jo_a": jo_a_mask.copy(),
        "orientation": orientation,
        "tau_adapt_ms": tau_adapt_ms,
        "x_half": x_half,
        "v_th_mv": v_th_mv,
        "g_max_ns": g_max_ns,
        "dg_sfa_ns": dg_sfa_ns,
        "tau_sfa_ms": tau_sfa_ms,
    }


# ---------------------------------------------------------------------------
# 2. Numba `@njit` Strictly Causal Mechanics + NOMPC / Nanchung + 1 ms COBA
# ---------------------------------------------------------------------------

@njit(cache=True)
def _splitmix64_u01(seed: np.uint64, ms_idx: np.int64, neuron_idx: np.int64) -> float:
    """Counter-based deterministic uniform [0, 1) PRNG (prefix-invariant & strictly causal)."""
    x = (
        np.uint64(seed)
        ^ (np.uint64(ms_idx + 1) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(neuron_idx + 1) * np.uint64(0xBF58476D1CE4E5B9))
    )
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    # Top 53 bits -> double in [0, 1)
    return float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _arista_accel(
    theta: float,
    omega: float,
    u_air: float,
    omega0: float,
    omega0_sq: float,
    gamma0: float,
    alpha_gate: float,
    alpha_act: float,
    beta_comp: float,
    beta_damp: float,
    inv_theta_gate: float,
    inv_theta_sat: float,
    drive_gain: float,
) -> float:
    """Instantaneous angular acceleration d2theta/dt2 of the nonlinear active arista oscillator."""
    rg = theta * inv_theta_gate
    rg2 = rg * rg
    rv = omega * inv_theta_gate / omega0
    rv2 = rv * rv
    rs = theta * inv_theta_sat
    rs2 = rs * rs

    # Smooth bounded compressive hardening & passive viscous saturation (unconditional stability)
    sat_term = rs2 / (1.0 + 0.04 * rs2)
    k_eff = omega0_sq * (1.0 - alpha_gate / (1.0 + rg2) + beta_comp * sat_term)
    gamma_eff = gamma0 * (1.0 - alpha_act / (1.0 + rg2 + rv2) + beta_damp * sat_term)
    return drive_gain * u_air - gamma_eff * omega - k_eff * theta


@njit(cache=True)
def _simulate_arista_mechanics_njit(
    audio: np.ndarray,
    substeps: int,
    dt_sub: float,
    omega0: float,
    gamma0: float,
    alpha_gate: float,
    alpha_act: float,
    beta_comp: float,
    beta_damp: float,
    theta_gate: float,
    theta_sat: float,
    drive_scale: float,
    samples_per_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal sub-stepped RK2 integration of the 2nd-order arista oscillator."""
    n_samples = len(audio)
    n_ms = n_samples // samples_per_ms
    theta_out = np.empty(n_samples, dtype=np.float64)
    omega_out = np.empty(n_samples, dtype=np.float64)
    theta_1ms = np.zeros(n_ms, dtype=np.float64)
    omega_1ms = np.zeros(n_ms, dtype=np.float64)

    omega0_sq = omega0 * omega0
    drive_gain = drive_scale * omega0_sq
    inv_tg = 1.0 / theta_gate
    inv_ts = 1.0 / theta_sat
    half_dt = 0.5 * dt_sub

    theta = 0.0
    omega = 0.0
    inv_spm = 1.0 / float(samples_per_ms)

    for k in range(n_samples):
        # Zero-order hold on audio[k]: strictly causal, zero lookahead to audio[k+1]
        u = float(audio[k])
        for _ in range(substeps):
            a1 = _arista_accel(
                theta, omega, u, omega0, omega0_sq, gamma0,
                alpha_gate, alpha_act, beta_comp, beta_damp,
                inv_tg, inv_ts, drive_gain,
            )
            th_mid = theta + half_dt * omega
            om_mid = omega + half_dt * a1
            a2 = _arista_accel(
                th_mid, om_mid, u, omega0, omega0_sq, gamma0,
                alpha_gate, alpha_act, beta_comp, beta_damp,
                inv_tg, inv_ts, drive_gain,
            )
            theta += dt_sub * om_mid
            omega += dt_sub * a2

        theta_out[k] = theta
        omega_out[k] = omega
        ms_idx = k // samples_per_ms
        if ms_idx < n_ms:
            theta_1ms[ms_idx] += theta * inv_spm
            omega_1ms[ms_idx] += omega * inv_spm

    return theta_out, omega_out, theta_1ms, omega_1ms


@njit(cache=True)
def _causal_agc_soft_limit_njit(
    audio: np.ndarray,
    sample_rate: int,
    f_hp_hz: float,
    f_det_lp_hz: float,
    target_rms: float,
    tau_agc_ms: float,
    max_gain: float,
    min_gain: float,
    soft_limit: float,
    rms_floor: float,
) -> np.ndarray:
    """Strictly causal sub-bass roll-off, sidechain RMS AGC, and tanh soft limiter inside [-1, 1]."""
    n_samples = len(audio)
    out = np.empty(n_samples, dtype=np.float64)
    if n_samples == 0:
        return out

    dt_s = 1.0 / float(sample_rate)
    dt_ms = 1000.0 * dt_s
    q_agc = math.exp(-dt_ms / max(tau_agc_ms, 1e-3))
    rc_hp = 1.0 / (2.0 * math.pi * f_hp_hz) if f_hp_hz > 0.0 else 0.0
    alpha_hp = rc_hp / (rc_hp + dt_s) if f_hp_hz > 0.0 else 0.0
    q_lp = math.exp(-2.0 * math.pi * f_det_lp_hz * dt_s) if f_det_lp_hz > 0.0 else 0.0

    u_prev = 0.0
    u_hp = 0.0
    u_det = 0.0
    rms_sq = target_rms * target_rms
    floor_sq = rms_floor * rms_floor
    lim = min(1.0, max(soft_limit, 1e-3))
    inv_lim = 1.0 / lim

    for k in range(n_samples):
        u = float(audio[k])
        if f_hp_hz > 0.0:
            u_hp = alpha_hp * (u_hp + u - u_prev)
            u_prev = u
            u_sig = u_hp
        else:
            u_sig = u
        if f_det_lp_hz > 0.0:
            u_det = q_lp * u_det + (1.0 - q_lp) * u_sig
        else:
            u_det = u_sig

        rms_sq = q_agc * rms_sq + (1.0 - q_agc) * (u_det * u_det)
        rms_est = math.sqrt(rms_sq if rms_sq > floor_sq else floor_sq)
        g = target_rms / rms_est
        if g > max_gain:
            g = max_gain
        elif g < min_gain:
            g = min_gain

        u_scaled = g * u_sig
        out[k] = 0.0 if u_scaled == 0.0 else lim * math.tanh(u_scaled * inv_lim)
    return out


@njit(cache=True)
def _arista_transduce_coba_njit(
    audio: np.ndarray,
    samples_per_ms: int,
    substeps: int,
    dt_sub: float,
    # Arista mechanics
    omega0: float,
    gamma0: float,
    alpha_gate: float,
    alpha_act: float,
    beta_comp: float,
    beta_damp: float,
    theta_gate: float,
    theta_sat: float,
    drive_scale: float,
    # NOMPC (JO-A) & Nanchung (JO-B) channel params
    c_pos_a: float,
    c_vel_a: float,
    sigma_a: float,
    k_desens_a: float,
    tau_desens_a_s: float,
    tau_lp_b_s: float,
    alpha_adapt_b: float,
    sigma_b: float,
    # COBA receptor membrane params
    v_rest_mv: float,
    v_reset_mv: float,
    e_dep_mv: float,
    e_k_mv: float,
    c_m_pf: float,
    g_l_ns: float,
    ref_steps: int,
    basal_spont_prob: float,
    g_spont_ns: float,
    seed_u64: np.uint64,
    # Per-neuron arrays (len = n_jo)
    is_jo_a: np.ndarray,
    orientation: np.ndarray,
    tau_adapt_ms: np.ndarray,
    x_half: np.ndarray,
    v_th_mv: np.ndarray,
    g_max_ns: np.ndarray,
    dg_sfa_ns: np.ndarray,
    tau_sfa_ms: np.ndarray,
) -> tuple[
    np.ndarray,  # spikes (n_ms, n_jo) bool
    np.ndarray,  # theta_1ms_deg (n_ms,)
    np.ndarray,  # nompc_p_open_1ms (n_ms,)
    np.ndarray,  # nan_p_open_1ms (n_ms,)
    float,       # arista_rms_deg
    float,       # arista_peak_deg
    float,       # v_min_mv
    float,       # v_max_mv
    np.ndarray,  # v_final_mv (n_jo,)
]:
    """End-to-end strictly causal biomechanical arista -> NOMPC/Nanchung -> 1 ms COBA spikes."""
    n_samples = len(audio)
    n_ms = n_samples // samples_per_ms
    n_jo = len(is_jo_a)

    spikes = np.zeros((n_ms, n_jo), dtype=np.bool_)
    theta_1ms_deg = np.zeros(n_ms, dtype=np.float64)
    nompc_p_1ms = np.zeros(n_ms, dtype=np.float64)
    nan_p_1ms = np.zeros(n_ms, dtype=np.float64)

    v = np.full(n_jo, v_rest_mv, dtype=np.float64)
    if n_ms == 0 or n_jo == 0:
        return spikes, theta_1ms_deg, nompc_p_1ms, nan_p_1ms, 0.0, 0.0, v_rest_mv, v_rest_mv, v

    dt_sample = dt_sub * float(substeps)
    omega0_sq = omega0 * omega0
    inv_omega0 = 1.0 / omega0
    drive_gain = drive_scale * omega0_sq
    inv_tg = 1.0 / theta_gate
    inv_ts = 1.0 / theta_sat
    half_dt = 0.5 * dt_sub
    rad_to_deg = 180.0 / math.pi

    q_lp_b = math.exp(-dt_sub / tau_lp_b_s)
    one_m_q_lp_b = 1.0 - q_lp_b
    q_desens_a = math.exp(-dt_sample / tau_desens_a_s)
    one_m_q_desens_a = 1.0 - q_desens_a

    # Precompute per-neuron exponential decay factors and resting Boltzmann P_0
    q_adapt = np.empty(n_jo, dtype=np.float64)
    inv_tau_adapt_s = np.empty(n_jo, dtype=np.float64)
    q_sfa = np.empty(n_jo, dtype=np.float64)
    p0 = np.empty(n_jo, dtype=np.float64)
    inv_sigma = np.empty(n_jo, dtype=np.float64)
    n_a = 0
    n_b = 0
    for i in range(n_jo):
        tau_s = tau_adapt_ms[i] * 0.001
        q_adapt[i] = math.exp(-dt_sample / tau_s)
        inv_tau_adapt_s[i] = 1.0 / tau_s
        q_sfa[i] = math.exp(-1.0 / tau_sfa_ms[i])
        if is_jo_a[i]:
            n_a += 1
            sig = sigma_a
        else:
            n_b += 1
            sig = sigma_b
        inv_sigma[i] = 1.0 / sig
        z0 = -x_half[i] * inv_sigma[i]
        if z0 < -60.0:
            p0[i] = 0.0
        elif z0 > 60.0:
            p0[i] = 1.0
        else:
            p0[i] = 1.0 / (1.0 + math.exp(-z0))

    # Hair-cell transducer and COBA membrane states
    a_state = np.zeros(n_jo, dtype=np.float64)
    desens_a = np.zeros(n_jo, dtype=np.float64)
    g_sfa = np.zeros(n_jo, dtype=np.float64)
    ref = np.zeros(n_jo, dtype=np.int32)
    g_mech_acc = np.zeros(n_jo, dtype=np.float64)

    theta = 0.0
    omega = 0.0
    theta_lp_b = 0.0

    theta_sq_sum = 0.0
    theta_abs_max = 0.0
    v_min_mv = v_rest_mv
    v_max_mv = v_rest_mv
    inv_spm = 1.0 / float(samples_per_ms)
    inv_n_a = (1.0 / float(n_a)) if n_a > 0 else 0.0
    inv_n_b = (1.0 / float(n_b)) if n_b > 0 else 0.0
    dt_over_cm = 1.0 / c_m_pf  # dt_ms = 1.0 ms

    for ms in range(n_ms):
        base_k = ms * samples_per_ms
        for i in range(n_jo):
            g_mech_acc[i] = 0.0
        th_ms_sum = 0.0
        p_a_sum = 0.0
        p_b_sum = 0.0

        for s_off in range(samples_per_ms):
            u = float(audio[base_k + s_off])
            # Sub-stepped RK2 mechanical arista + low-pass JO-B coupling (dt_sub <= 0.1 ms)
            for _ in range(substeps):
                a1 = _arista_accel(
                    theta, omega, u, omega0, omega0_sq, gamma0,
                    alpha_gate, alpha_act, beta_comp, beta_damp,
                    inv_tg, inv_ts, drive_gain,
                )
                th_mid = theta + half_dt * omega
                om_mid = omega + half_dt * a1
                a2 = _arista_accel(
                    th_mid, om_mid, u, omega0, omega0_sq, gamma0,
                    alpha_gate, alpha_act, beta_comp, beta_damp,
                    inv_tg, inv_ts, drive_gain,
                )
                theta += dt_sub * om_mid
                omega += dt_sub * a2
                theta_lp_b = q_lp_b * theta_lp_b + one_m_q_lp_b * theta

            th_ms_sum += theta
            theta_sq_sum += theta * theta
            abs_th = abs(theta)
            if abs_th > theta_abs_max:
                theta_abs_max = abs_th

            # Hair-cell mechanotransduction at audio sample resolution (0.125 ms)
            for i in range(n_jo):
                qa = q_adapt[i]
                if is_jo_a[i]:
                    # JO-A (NOMPC / TRPN1): fast gating-spring adaptation + velocity stretch
                    a_i = qa * a_state[i] + (1.0 - qa) * theta
                    a_state[i] = a_i
                    x_a = theta - a_i
                    dx_a_dt = omega - x_a * inv_tau_adapt_s[i]
                    drive = orientation[i] * (c_pos_a * x_a + c_vel_a * dx_a_dt * inv_omega0)
                    z = (drive - x_half[i] - desens_a[i]) * inv_sigma[i]
                    if z < -60.0:
                        p_open = 0.0
                    elif z > 60.0:
                        p_open = 1.0
                    else:
                        p_open = 1.0 / (1.0 + math.exp(-z))
                    dp = p_open - p0[i]
                    if dp > 0.0:
                        g_mech_acc[i] += g_max_ns[i] * dp
                        desens_a[i] = q_desens_a * desens_a[i] + one_m_q_desens_a * (k_desens_a * dp)
                    else:
                        desens_a[i] *= q_desens_a
                    p_a_sum += p_open
                else:
                    # JO-B (Nanchung / Inactive TRPV): low-pass mechanical coupling + slow adaptation
                    a_i = qa * a_state[i] + (1.0 - qa) * theta_lp_b
                    a_state[i] = a_i
                    x_b = theta_lp_b - alpha_adapt_b * a_i
                    drive = orientation[i] * x_b
                    z = (drive - x_half[i]) * inv_sigma[i]
                    if z < -60.0:
                        p_open = 0.0
                    elif z > 60.0:
                        p_open = 1.0
                    else:
                        p_open = 1.0 / (1.0 + math.exp(-z))
                    dp = p_open - p0[i]
                    if dp > 0.0:
                        g_mech_acc[i] += g_max_ns[i] * dp
                    p_b_sum += p_open

        theta_1ms_deg[ms] = th_ms_sum * inv_spm * rad_to_deg
        nompc_p_1ms[ms] = p_a_sum * inv_spm * inv_n_a
        nan_p_1ms[ms] = p_b_sum * inv_spm * inv_n_b

        # Strictly causal 1 ms exponential-Euler COBA spiking receptor update
        for i in range(n_jo):
            g_dep = g_mech_acc[i] * inv_spm
            if basal_spont_prob > 0.0:
                if _splitmix64_u01(seed_u64, ms, i) < basal_spont_prob:
                    g_dep += g_spont_ns

            if ref[i] > 0:
                ref[i] -= 1
                v[i] = v_reset_mv
            else:
                g_k = g_sfa[i]
                g_tot = g_l_ns + g_dep + g_k
                v_inf = (g_l_ns * v_rest_mv + g_dep * e_dep_mv + g_k * e_k_mv) / g_tot
                v_new = v_inf + (v[i] - v_inf) * math.exp(-g_tot * dt_over_cm)
                if v_new < v_min_mv:
                    v_min_mv = v_new
                if v_new > v_max_mv:
                    v_max_mv = v_new
                if v_new >= v_th_mv[i]:
                    spikes[ms, i] = True
                    v[i] = v_reset_mv
                    ref[i] = ref_steps
                    g_sfa[i] = g_k + dg_sfa_ns[i]
                else:
                    v[i] = v_new

            g_sfa[i] *= q_sfa[i]

    arista_rms_deg = math.sqrt(theta_sq_sum / float(max(n_ms * samples_per_ms, 1))) * rad_to_deg
    arista_peak_deg = theta_abs_max * rad_to_deg
    return spikes, theta_1ms_deg, nompc_p_1ms, nan_p_1ms, arista_rms_deg, arista_peak_deg, v_min_mv, v_max_mv, v


# ---------------------------------------------------------------------------
# 3. Public Biomechanical Arista & Hair-Cell Transduction APIs
# ---------------------------------------------------------------------------

def _compute_substep_plan(sample_rate: int) -> tuple[int, int, float]:
    if sample_rate <= 0 or sample_rate % 1000 != 0:
        raise ValueError(f"sample_rate must be a positive multiple of 1000 Hz, got {sample_rate}")
    samples_per_ms = sample_rate // 1000
    dt_sample = 1.0 / float(sample_rate)
    substeps = max(1, int(math.ceil(dt_sample / MAX_MECH_DT_S)))
    dt_sub = dt_sample / float(substeps)
    return samples_per_ms, substeps, dt_sub


def simulate_arista_mechanics(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    cfg: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run only the strictly causal 2nd-order biomechanical arista/funiculus oscillator.

    Returns sample-resolution `theta_rad`, `theta_deg`, `omega_rad_s`, 1 ms averages
    `theta_1ms_deg`, `omega_1ms_rad_s`, plus `arista_rms_deg`, `arista_peak_deg`, `dt_mech_ms`.
    """
    arr = np.asarray(audio, dtype=np.float64)
    samples_per_ms, substeps, dt_sub = _compute_substep_plan(sample_rate)
    if arr.ndim != 1 or len(arr) % samples_per_ms != 0:
        raise ValueError(f"audio must be mono at {sample_rate} Hz with whole milliseconds")
    if not np.isfinite(arr).all():
        raise ValueError("audio contains non-finite values")

    p = ARISTA_DEFAULT_CFG if cfg is None else {**ARISTA_DEFAULT_CFG, **cfg}
    omega0 = 2.0 * math.pi * float(p["f0_hz"])
    gamma0 = omega0 / float(p["q_factor"])

    theta_rad, omega_rad_s, theta_1ms_rad, omega_1ms_rad_s = _simulate_arista_mechanics_njit(
        np.ascontiguousarray(arr, dtype=np.float64),
        int(substeps),
        float(dt_sub),
        float(omega0),
        float(gamma0),
        float(p["alpha_gate"]),
        float(p["alpha_act"]),
        float(p["beta_comp"]),
        float(p["beta_damp"]),
        float(p["theta_gate_rad"]),
        float(p["theta_sat_rad"]),
        float(p["drive_scale_rad"]),
        int(samples_per_ms),
    )
    rad_to_deg = 180.0 / math.pi
    theta_deg = theta_rad * rad_to_deg
    theta_1ms_deg = theta_1ms_rad * rad_to_deg
    rms_deg = float(np.sqrt(np.mean(theta_deg ** 2))) if len(theta_deg) else 0.0
    peak_deg = float(np.max(np.abs(theta_deg))) if len(theta_deg) else 0.0

    return {
        "theta_rad": theta_rad,
        "theta_deg": theta_deg,
        "omega_rad_s": omega_rad_s,
        "theta_1ms_deg": theta_1ms_deg,
        "omega_1ms_rad_s": omega_1ms_rad_s,
        "arista_rms_deg": rms_deg,
        "arista_peak_deg": peak_deg,
        "dt_mech_ms": float(dt_sub * 1000.0),
        "substeps": int(substeps),
    }


def transduce_audio_arista(
    audio: np.ndarray,
    *,
    n_jo: int = EXPECTED_N_JO_TOTAL,
    seed: int = 0,
    sample_rate: int = SAMPLE_RATE,
    is_jo_a: np.ndarray | None = None,
    cache: str | Path | None = None,
    cfg: dict[str, float] | None = None,
    return_traces: bool = False,
    enable_agc: bool = True,
) -> dict[str, Any]:
    """Transduce mono acoustic waveform into strictly causal `1 ms` `JO-A/B` COBA spikes + telemetry."""
    arr = np.asarray(audio, dtype=np.float64)
    samples_per_ms, substeps, dt_sub = _compute_substep_plan(sample_rate)
    if arr.ndim != 1 or len(arr) % samples_per_ms != 0:
        raise ValueError(f"audio must be mono at {sample_rate} Hz with whole milliseconds")
    if n_jo < 0 or not np.isfinite(arr).all():
        raise ValueError("invalid audio or n_jo")

    p = ARISTA_DEFAULT_CFG if cfg is None else {**ARISTA_DEFAULT_CFG, **cfg}
    params = build_jo_neuron_parameters(n_jo, is_jo_a=is_jo_a, cache=cache, cfg=p)

    arr_contig = np.ascontiguousarray(arr, dtype=np.float64)
    input_rms = float(np.sqrt(np.mean(arr_contig ** 2))) if len(arr_contig) else 0.0
    if enable_agc:
        arr_drive = _causal_agc_soft_limit_njit(
            arr_contig,
            int(sample_rate),
            float(p["agc_f_hp_hz"]),
            float(p["agc_f_det_lp_hz"]),
            float(p["agc_target_rms"]),
            float(p["agc_tau_ms"]),
            float(p["agc_max_gain"]),
            float(p["agc_min_gain"]),
            float(p["agc_soft_limit"]),
            float(p["agc_rms_floor"]),
        )
    else:
        arr_drive = arr_contig
    agc_output_rms = float(np.sqrt(np.mean(arr_drive ** 2))) if len(arr_drive) else 0.0

    omega0 = 2.0 * math.pi * float(p["f0_hz"])
    gamma0 = omega0 / float(p["q_factor"])
    ref_steps = max(1, int(round(float(p["t_ref_ms"]))))
    basal_spont_hz = max(0.0, float(p["basal_spont_hz"]))
    basal_spont_prob = min(0.5, basal_spont_hz * 0.001)
    seed_u64 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)

    spikes, theta_1ms_deg, nompc_p_1ms, nan_p_1ms, rms_deg, peak_deg, v_min, v_max, v_final = (
        _arista_transduce_coba_njit(
            arr_drive,
            int(samples_per_ms),
            int(substeps),
            float(dt_sub),
            float(omega0),
            float(gamma0),
            float(p["alpha_gate"]),
            float(p["alpha_act"]),
            float(p["beta_comp"]),
            float(p["beta_damp"]),
            float(p["theta_gate_rad"]),
            float(p["theta_sat_rad"]),
            float(p["drive_scale_rad"]),
            float(p["c_pos_a"]),
            float(p["c_vel_a"]),
            float(p["sigma_a_rad"]),
            float(p["k_desens_a"]),
            float(p["tau_desens_a_ms"]) * 0.001,
            float(p["tau_lp_b_ms"]) * 0.001,
            float(p["alpha_adapt_b"]),
            float(p["sigma_b_rad"]),
            float(p["v_rest_mv"]),
            float(p["v_reset_mv"]),
            float(p["e_dep_mv"]),
            float(p["e_k_mv"]),
            float(p["c_m_pf"]),
            float(p["g_l_ns"]),
            int(ref_steps),
            float(basal_spont_prob),
            float(p["g_spont_ns"]),
            seed_u64,
            params["is_jo_a"],
            params["orientation"],
            params["tau_adapt_ms"],
            params["x_half"],
            params["v_th_mv"],
            params["g_max_ns"],
            params["dg_sfa_ns"],
            params["tau_sfa_ms"],
        )
    )

    n_ms = int(spikes.shape[0])
    dur_s = n_ms * 0.001
    jo_a_mask = params["is_jo_a"]
    jo_b_mask = ~jo_a_mask
    n_jo_a = int(jo_a_mask.sum())
    n_jo_b = int(jo_b_mask.sum())

    jo_a_hz = float(spikes[:, jo_a_mask].sum() / (n_jo_a * dur_s)) if (n_jo_a > 0 and dur_s > 0.0) else 0.0
    jo_b_hz = float(spikes[:, jo_b_mask].sum() / (n_jo_b * dur_s)) if (n_jo_b > 0 and dur_s > 0.0) else 0.0
    jo_all_hz = float(spikes.sum() / (n_jo * dur_s)) if (n_jo > 0 and dur_s > 0.0) else 0.0

    nompc_mean = float(nompc_p_1ms.mean()) if n_ms > 0 else 0.0
    nan_mean = float(nan_p_1ms.mean()) if n_ms > 0 else 0.0

    n_frames = n_ms // 5
    spikes_5ms = spikes[: n_frames * 5].reshape(n_frames, 5, n_jo)

    telemetry = {
        "arista_rms_deg": float(rms_deg),
        "arista_peak_deg": float(peak_deg),
        "jo_a_hz": float(jo_a_hz),
        "jo_b_hz": float(jo_b_hz),
        "jo_all_hz": float(jo_all_hz),
        "nompc_p_open_mean": float(nompc_mean),
        "nan_p_open_mean": float(nan_mean),
        "n_jo_a": int(n_jo_a),
        "n_jo_b": int(n_jo_b),
        "n_jo": int(n_jo),
        "v_min_mv": float(v_min),
        "v_max_mv": float(v_max),
        "basal_spont_hz": float(basal_spont_hz),
        "dt_mech_ms": float(dt_sub * 1000.0),
        "n_ms": int(n_ms),
        "enable_agc": bool(enable_agc),
        "input_rms": float(input_rms),
        "agc_output_rms": float(agc_output_rms),
    }

    out: dict[str, Any] = {
        "spikes": spikes,
        "spikes_5ms": spikes_5ms,
        "telemetry": telemetry,
    }
    if return_traces:
        out["theta_1ms_deg"] = theta_1ms_deg
        out["nompc_p_open_1ms"] = nompc_p_1ms
        out["nan_p_open_1ms"] = nan_p_1ms
        out["is_jo_a"] = jo_a_mask
        out["v_final_mv"] = v_final
    return out


# ---------------------------------------------------------------------------
# 4. Drop-In Chart Audio Synthesizer & Whole-Fly `1 ms` / `5 ms` Interfaces
# ---------------------------------------------------------------------------

def synthesize_chart_pcm(
    chart: Any,
    duration_ms: int,
    *,
    lead_in_ms: int = 0,
    seed: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize strictly causal `[TimingPoints]`-only mono PCM audio (ZERO `HitObjects` access).

    Matches the exact acoustic percussion backing-grid geometry of
    `osu_mania_fly_arena.synthesize_chart_audio_1ms` so biomechanical arista audition can be
    compared apples-to-apples against the legacy filter-bank frontend.
    """
    if duration_ms < 0 or int(duration_ms) != duration_ms:
        raise ValueError("duration_ms must be a nonnegative integer")
    samples_per_ms = sample_rate // 1000
    if sample_rate % 1000 != 0 or samples_per_ms <= 0:
        raise ValueError(f"sample_rate must be a positive multiple of 1000 Hz, got {sample_rate}")

    rng = np.random.default_rng(int(seed))
    n_samples = int(duration_ms) * samples_per_ms
    out = np.zeros(n_samples, dtype=np.float64)
    if n_samples == 0:
        return out.astype(np.float32)

    raw_tps = getattr(chart, "timing_points", ())
    uninh = [tp for tp in raw_tps if getattr(tp, "uninherited", True) and float(tp.beat_length_ms) > 0.0]
    if not uninh:
        # Default 120 BPM 4/4 grid if chart has no uninherited timing points
        class _DefaultTP:
            time_ms = 0.0
            beat_length_ms = 500.0
            meter = 4
        uninh = [_DefaultTP()]

    for idx, tp in enumerate(uninh):
        t_start = max(0.0, float(tp.time_ms) + float(lead_in_ms))
        t_end = (float(uninh[idx + 1].time_ms) + float(lead_in_ms)) if idx + 1 < len(uninh) else float(duration_ms)
        sub_ms = max(40.0, float(tp.beat_length_ms) / 4.0)  # 16th-note subdivision grid
        meter = max(1, int(getattr(tp, "meter", 4)))
        beat_idx = 0
        t = t_start
        while t < t_end - 10.0:
            t_i = int(round(t))
            if 0 <= t_i < duration_ms:
                size = min(int(0.085 * sample_rate), n_samples - t_i * samples_per_ms)
                if size > 0:
                    u = np.arange(size, dtype=np.float64) / float(sample_rate)
                    noise = rng.standard_normal(size)
                    if beat_idx % (4 * meter) == 0:
                        sound = np.sin(2.0 * np.pi * (160.0 * u + 38.0 * (1.0 - np.exp(-u / 0.018))))
                        sound *= np.exp(-u / 0.035)
                    elif beat_idx % 4 == 0:
                        sound = (
                            0.65 * noise * np.exp(-u / 0.014)
                            + 0.25 * np.sin(2.0 * np.pi * 310.0 * u) * np.exp(-u / 0.025)
                        )
                    elif beat_idx % 2 == 0:
                        sound = 0.28 * noise * np.exp(-u / 0.008)
                    else:
                        sound = np.zeros(size, dtype=np.float64)
                    if beat_idx % 2 == 0:
                        sound *= np.minimum(u / 0.001, 1.0)
                        s0 = t_i * samples_per_ms
                        out[s0 : s0 + size] += sound
            beat_idx += 1
            t += sub_ms

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def transduce_chart_audio_arista_to_jo_spikes(
    chart: Any,
    n_ms: int,
    lead_in_ms: int = 0,
    n_jo: int = EXPECTED_N_JO_TOTAL,
    seed: int = 0,
    *,
    return_telemetry: bool = False,
    return_frames: bool = False,
    cache: str | Path | None = None,
    cfg: dict[str, float] | None = None,
    enable_agc: bool = True,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Drop-in replacement for `transduce_chart_audio_to_jo_spikes` using biomechanical arista audition.

    Parameters
    ----------
    chart:
        `OsuChart` (only `chart.timing_points` is read; strictly zero `HitObjects` access).
    n_ms:
        Total duration in milliseconds.
    lead_in_ms:
        Chart lead-in offset in milliseconds.
    n_jo:
        Number of `JO-A/B` neurons (`359` uses the exact FlyWire `99 JO-A / 260 JO-B` partition).
    seed:
        Deterministic RNG seed for percussion noise + basal spontaneous channel flicker.
    return_telemetry:
        If `True`, returns `(spikes, telemetry)` with `arista_rms_deg`, `jo_a_hz`, `jo_b_hz`,
        `nompc_p_open_mean`, `nan_p_open_mean`, `n_jo_a`, `n_jo_b`.
    return_frames:
        If `True`, returns `(T_frames, 5, n_jo)` `bool` frames instead of `(n_ms, n_jo)` `bool`.
    """
    pcm = synthesize_chart_pcm(chart, n_ms, lead_in_ms=lead_in_ms, seed=seed, sample_rate=SAMPLE_RATE)
    res = transduce_audio_arista(
        pcm,
        n_jo=n_jo,
        seed=seed,
        sample_rate=SAMPLE_RATE,
        cache=cache,
        cfg=cfg,
        return_traces=False,
        enable_agc=enable_agc,
    )
    sp = res["spikes_5ms"] if return_frames else res["spikes"]
    if return_telemetry:
        return sp, res["telemetry"]
    return sp


def transduce_audio_to_5ms_frames(
    audio: np.ndarray,
    *,
    n_jo: int = EXPECTED_N_JO_TOTAL,
    seed: int = 0,
    sample_rate: int = SAMPLE_RATE,
    is_jo_a: np.ndarray | None = None,
    cache: str | Path | None = None,
    cfg: dict[str, float] | None = None,
    enable_agc: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convenience helper returning `(spikes_5ms[(T_frames, 5, n_jo), bool], telemetry)`."""
    res = transduce_audio_arista(
        audio,
        n_jo=n_jo,
        seed=seed,
        sample_rate=sample_rate,
        is_jo_a=is_jo_a,
        cache=cache,
        cfg=cfg,
        return_traces=False,
        enable_agc=enable_agc,
    )
    return res["spikes_5ms"], res["telemetry"]


def build_arista_audio(
    root_ids: np.ndarray,
    audio: np.ndarray,
    seed: int = 0,
    *,
    sample_rate: int = SAMPLE_RATE,
    cache: str | Path | None = None,
    cfg: dict[str, float] | None = None,
    enable_agc: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Map real FlyWire `359` `JO-A/B` roots into `root_ids` and return `(indices, spikes, telemetry)`."""
    part = load_jo_ab_partition(cache)
    roots = np.asarray(root_ids, dtype=np.int64)
    lookup = {int(r): idx for idx, r in enumerate(roots)}
    ab = part["root_ids"]
    missing = [int(r) for r in ab if int(r) not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} JO-A/B auditory roots absent from brain")
    indices = np.asarray([lookup[int(r)] for r in ab], dtype=np.int64)
    res = transduce_audio_arista(
        audio,
        n_jo=part["n_jo"],
        seed=seed,
        sample_rate=sample_rate,
        is_jo_a=part["is_jo_a"],
        cache=cache,
        cfg=cfg,
        return_traces=False,
        enable_agc=enable_agc,
    )
    telem = dict(res["telemetry"])
    telem["subtype_counts"] = dict(part["subtype_counts"])
    return indices, res["spikes"], telem
