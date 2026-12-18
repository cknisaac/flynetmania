"""Open-loop MBON -> relay -> DN -> edge-triggered key-down motor circuit.

Models both FlyWire v783 descending pathways traced in results/descending-001
and results/fast-timing-001/direct as strictly causal 200 Hz (5 ms) leaky-
integrator firing-rate circuits with a minimal rising-edge hysteresis switch:

- Primary pathway:
    MBON05 (374), MBON12 (443, 703) -> GABAergic MBON20 (496) -> left DNp42 (022)
    plus 30 matched direct visual projection contacts (LTe51, MTe28, LT67).
- Alternative pathway:
    MBON05 (374), MBON12 (443, 703) -> MBON20 (496, GABA) & LHCENT11 (569, ACh)
    -> VES013 (859, ACh) -> left DNp10 (765)
    plus 18 matched direct visual projection contacts (MTe27, LTe51).

Strictly causal: no future frames, no blank subtraction inside the controller,
no game timestamps or retrospective peaks. Offline crossing-time audit against
the 1,000 ms stripe crossing is computed strictly outside the circuit.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np

from behavior.records import verify_events
from .anatomy import digest, save

OUT = Path("results/motor-circuit-001")
DIRECT = Path("results/fast-timing-001/direct")
DESCENDING = Path("results/descending-001")

# Exact FlyWire v783 root IDs, neurotransmitters, incoming totals, and contact counts.
ANATOMY = {
    "sources": {
        "MBON05_374": {
            "root": "720575940630496374",
            "type": "MBON05",
            "side": "right",
            "curated_nt": "glutamate",
            "incoming": 14953,
        },
        "MBON12_443": {
            "root": "720575940621828443",
            "type": "MBON12",
            "side": "left",
            "curated_nt": "acetylcholine",
            "incoming": 5088,
        },
        "MBON12_703": {
            "root": "720575940630075703",
            "type": "MBON12",
            "side": "left",
            "curated_nt": "acetylcholine",
            "incoming": 6069,
        },
    },
    "relays": {
        "MBON20": {
            "root": "720575940643863496",
            "side": "left",
            "curated_nt": "gaba",
            "incoming": 3784,
            "inputs": {"MBON05_374": 178, "MBON12_443": 22, "MBON12_703": 31},
        },
        "LHCENT11": {
            "root": "720575940622182569",
            "side": "left",
            "predicted_nt": "acetylcholine",
            "incoming": 2056,
            "inputs": {"MBON12_443": 47, "MBON12_703": 61},
        },
        "VES013": {
            "root": "720575940623983859",
            "side": "left",
            "predicted_nt": "acetylcholine",
            "incoming": 4191,
            "inputs": {"MBON20": 143, "LHCENT11": 89},
        },
    },
    "dns": {
        "dnp42": {
            "root": "720575940618594022",
            "name": "DNp42",
            "side": "left",
            "predicted_nt": "acetylcholine",
            "curated_nt": "gaba-negative",
            "incoming": 5982,
            "relay_edge": {"pre": "MBON20", "contacts": 166, "sign": -1},
            "visual_edges": {
                "720575940624677303": {"name": "LTe51", "contacts": 10},
                "720575940632707944": {"name": "MTe28", "contacts": 10},
                "720575940635169888": {"name": "LT67", "contacts": 10},
            },
        },
        "dnp10": {
            "root": "720575940620153765",
            "name": "DNp10",
            "side": "left",
            "curated_nt": "acetylcholine",
            "incoming": 10560,
            "relay_edge": {"pre": "VES013", "contacts": 219, "sign": +1},
            "visual_edges": {
                "720575940644682952": {"name": "MTe27", "contacts": 13},
                "720575940624677303": {"name": "LTe51", "contacts": 5},
            },
        },
    },
}

SPEEDS = (0, 650, 800, 950)
MIXES = (818, 819, 820)
DRIVE_LEVELS = {"low": 0.3, "neutral": 1.0, "high": 1.7}
CONDITIONS = ("intact", "relay_disabled", "direct_visual_only", "visual_disconnect")


@dataclass(frozen=True)
class MotorParams:
    """Fixed causal circuit and actuator parameters (not fitted to target times)."""

    dt_ms: int = 5
    tau_relay_ms: float = 15.0
    tau_dn_ms: float = 15.0
    # Edge-triggered DN -> key down switch (ASSUMPTIONS.md §4 mechanics)
    theta_on: float = 1.0
    theta_off: float = 0.5
    latency_ms: int = 20
    hold_ms: int = 10
    refractory_ms: int = 40
    # Relay layer (spontaneously active baselines so relays do not clip at 0)
    b_mbon20: float = 0.50
    g_mbon_to_mbon20: float = 0.60
    b_lhcent11: float = 0.50
    g_mbon_to_lhcent11: float = 0.60
    b_ves013: float = 0.70
    g_lhcent11_to_ves013: float = 1.50
    g_mbon20_to_ves013: float = 1.50
    # Primary DNp42 pathway (resting baseline < theta_off even when MBON20 silenced)
    b_dnp42: float = 0.40
    g_inh_mbon20_dnp42: float = 0.50
    g_vis_dnp42: float = 55.0
    # Alternative DNp10 pathway (resting baseline < theta_off across all drives)
    b_dnp10: float = 0.10
    g_exc_ves013_dnp10: float = 0.80
    g_vis_dnp10: float = 10.0
    # Stochastic CRN controllability assay
    crn_noise_std: float = 0.12
    crn_trials: int = 100
    crn_seed: int = 20261218


DEFAULT_PARAMS = MotorParams()


def verify_archive_metadata() -> dict:
    """Cross-check embedded FlyWire v783 counts & projected.npz SHA-256 against archives."""
    cfg = json.loads((DIRECT / "config.json").read_text(encoding="utf-8"))
    repro = json.loads((DIRECT / "reproduction.json").read_text(encoding="utf-8"))
    npz_sha = digest(DIRECT / "projected.npz")
    assert npz_sha == repro["data"], f"projected.npz hash mismatch: {npz_sha} != {repro['data']}"
    assert cfg["dt_ms"] == 5 and cfg["frames"] == 400

    for key in ("dnp42", "dnp10"):
        spec = ANATOMY["dns"][key]
        archived = cfg["targets"][spec["root"]]
        assert archived["name"] == spec["name"] and archived["side"] == spec["side"]
        expected_w = {rid: edge["contacts"] for rid, edge in spec["visual_edges"].items()}
        assert archived["weights"] == expected_w

    with (DESCENDING / "nodes.csv").open(encoding="utf-8") as f:
        nodes = {row["root"]: row for row in csv.DictReader(f)}
    for group in ("sources", "relays", "dns"):
        for item in ANATOMY[group].values():
            row = nodes[item["root"]]
            assert int(row["incoming"]) == item["incoming"]
            if "curated_nt" in item:
                assert row["curated"] == item["curated_nt"]
            if "predicted_nt" in item:
                assert row["predicted"] == item["predicted_nt"]

    with (DESCENDING / "shared.csv").open(encoding="utf-8") as f:
        shared = {(r["relay"], r["dn"]): r for r in csv.DictReader(f)}
    row = shared[(ANATOMY["relays"]["MBON20"]["root"], ANATOMY["dns"]["dnp42"]["root"])]
    assert int(row["MBON05_374"]) == 178
    assert int(row["MBON12_443"]) == 22
    assert int(row["MBON12_703"]) == 31
    assert int(row["to_dn"]) == 166

    return {
        "projected_npz_sha256": npz_sha,
        "direct_config_sha256": digest(DIRECT / "config.json"),
        "descending_nodes_sha256": digest(DESCENDING / "nodes.csv"),
        "descending_shared_sha256": digest(DESCENDING / "shared.csv"),
        "frames": cfg["frames"],
        "dt_ms": cfg["dt_ms"],
    }


def load_visual_streams() -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Load strictly causal contact-weighted visual projection streams per DN."""
    meta = verify_archive_metadata()
    cfg = json.loads((DIRECT / "config.json").read_text(encoding="utf-8"))
    roots = cfg["roots"]
    streams: dict[str, dict[str, np.ndarray]] = {"dnp42": {}, "dnp10": {}}
    with np.load(DIRECT / "projected.npz") as data:
        for pathway in ("dnp42", "dnp10"):
            spec = ANATOMY["dns"][pathway]
            weights = np.array(
                [spec["visual_edges"].get(rid, {}).get("contacts", 0) for rid in roots],
                dtype=np.float64,
            )
            weights /= weights.sum()
            for speed in SPEEDS:
                for mix in MIXES:
                    name = f"{speed}_{mix}"
                    streams[pathway][name] = np.asarray(data[name], dtype=np.float64) @ weights
    return streams, meta


def edge_triggered_actuator(
    dn_rate: np.ndarray,
    *,
    dt_ms: int = 5,
    theta_on: float = 1.0,
    theta_off: float = 0.5,
    latency_ms: int = 20,
    hold_ms: int = 10,
    refractory_ms: int = 40,
) -> dict:
    """Minimal rising-edge DN -> key down switch with hysteresis and refractory lock.

    A rising crossing (`dn_rate >= theta_on` while `armed` and actuator free)
    emits a single command at tick `t = (f + 1) * dt_ms`:
      - key down at `t + latency_ms`
      - key up at `t + latency_ms + hold_ms`
      - actuator free at `t + latency_ms + hold_ms + refractory_ms`
    `armed` stays False until `dn_rate <= theta_off` (clean return to rest), so
    a sustained supra-threshold DN burst NEVER generates multiple taps.
    """
    if not (theta_off < theta_on):
        raise ValueError("Hysteresis requires theta_off < theta_on")
    if latency_ms <= 0 or latency_ms % dt_ms or hold_ms <= 0 or refractory_ms < 0:
        raise ValueError("Invalid actuator timing parameters")

    rates = np.asarray(dn_rate, dtype=np.float64)
    n = len(rates)
    horizon_ms = n * dt_ms
    commands: list[int] = []
    armed_trace = np.empty(n, dtype=bool)
    armed = True
    free_ms = 0

    for f in range(n):
        t_ms = (f + 1) * dt_ms
        r = float(rates[f])
        if armed and r >= theta_on:
            if t_ms >= free_ms and t_ms + latency_ms + hold_ms <= horizon_ms:
                commands.append(t_ms)
                free_ms = t_ms + latency_ms + hold_ms + refractory_ms
                armed = False
        elif not armed and r <= theta_off:
            armed = True
        armed_trace[f] = armed

    cmd = np.asarray(commands, dtype=np.int32)
    down = cmd + latency_ms
    up = down + hold_ms
    judgments = np.empty((0, 3), dtype=np.int32)
    log = {"commands": cmd, "down": down, "up": up, "judgments": judgments}
    verify_events(log, np.empty(0, np.int64), np.empty(0, np.int64), 0, latency_ms, 0)
    return {
        **log,
        "armed_trace": armed_trace,
        "released_cleanly": bool(armed) if len(cmd) else True,
    }


def _normalize_mbon_series(
    n: int,
    mbon_drive: float | np.ndarray,
    mbon_vector: tuple[float, float, float] | None,
) -> np.ndarray:
    """Return causal (n, 3) array of [MBON05_374, MBON12_443, MBON12_703] rates."""
    if mbon_vector is not None:
        vec = np.asarray(mbon_vector, dtype=np.float64)
        if vec.shape == (3,):
            return np.broadcast_to(vec, (n, 3)).copy()
        if vec.shape == (n, 3):
            return vec.copy()
        raise ValueError(f"Expected mbon_vector shape (3,) or ({n}, 3), got {vec.shape}")
    arr = np.asarray(mbon_drive, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((n, 3), float(arr), dtype=np.float64)
    if arr.shape == (n,):
        return np.repeat(arr[:, None], 3, axis=1)
    if arr.shape == (n, 3):
        return arr.copy()
    raise ValueError(f"Unsupported mbon_drive shape {arr.shape}")


def simulate_pathway(
    visual_stream: np.ndarray,
    *,
    pathway: str,
    condition: str = "intact",
    mbon_drive: float | np.ndarray = 1.0,
    mbon_vector: tuple[float, float, float] | None = None,
    mbon05_sign: float = 1.0,
    params: MotorParams = DEFAULT_PARAMS,
    noise: np.ndarray | None = None,
) -> dict:
    """Run strictly causal 200 Hz (5 ms) open-loop motor circuit simulation.

    No blank subtraction, no target timestamps, and no future lookahead enter
    this function. State at tick f depends solely on state at f-1 and inputs
    at tick f.
    """
    if pathway not in ("dnp42", "dnp10"):
        raise ValueError(f"Unknown pathway: {pathway}")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")

    vis = np.asarray(visual_stream, dtype=np.float64)
    n = len(vis)
    mbons = _normalize_mbon_series(n, mbon_drive, mbon_vector)
    if noise is None:
        eta = np.zeros(n, dtype=np.float64)
    else:
        eta = np.asarray(noise, dtype=np.float64)
        if eta.shape != (n,):
            raise ValueError(f"Expected noise shape ({n},), got {eta.shape}")

    decay_r = math.exp(-params.dt_ms / params.tau_relay_ms)
    decay_dn = math.exp(-params.dt_ms / params.tau_dn_ms)

    # Exact FlyWire v783 contact fractions for relay inputs
    w_m20_05, w_m20_12a, w_m20_12b = 178.0, 22.0, 31.0
    w_m20_sum = w_m20_05 + w_m20_12a + w_m20_12b  # 231
    w_lh_12a, w_lh_12b = 47.0, 61.0
    w_lh_sum = w_lh_12a + w_lh_12b  # 108
    w_ves_m20, w_ves_lh = 143.0, 89.0
    w_ves_sum = w_ves_m20 + w_ves_lh  # 232

    use_visual = condition != "visual_disconnect"
    use_relay = condition in ("intact", "visual_disconnect")
    use_tonic_dn = condition != "direct_visual_only"

    u_mbon20 = 0.0
    u_lhcent11 = 0.0
    u_ves013 = 0.0
    u_dn = 0.0

    r_mbon20 = np.empty(n, dtype=np.float64)
    r_lhcent11 = np.empty(n, dtype=np.float64)
    r_ves013 = np.empty(n, dtype=np.float64)
    r_dn = np.empty(n, dtype=np.float64)

    for f in range(n):
        m05, m12a, m12b = float(mbons[f, 0]), float(mbons[f, 1]), float(mbons[f, 2])
        v = float(vis[f]) if use_visual else 0.0

        # 1. GABAergic MBON20 relay
        mbon20_in = (
            params.b_mbon20
            + params.g_mbon_to_mbon20
            * (mbon05_sign * w_m20_05 * m05 + w_m20_12a * m12a + w_m20_12b * m12b)
            / w_m20_sum
        )
        u_mbon20 = decay_r * u_mbon20 + (1.0 - decay_r) * mbon20_in
        m20_rate = max(0.0, u_mbon20)

        # 2. Cholinergic LHCENT11 relay (receives MBON12 pair)
        lh_in = (
            params.b_lhcent11
            + params.g_mbon_to_lhcent11 * (w_lh_12a * m12a + w_lh_12b * m12b) / w_lh_sum
        )
        u_lhcent11 = decay_r * u_lhcent11 + (1.0 - decay_r) * lh_in
        lh_rate = max(0.0, u_lhcent11)

        # 3. Cholinergic VES013 relay (receives LHCENT11 excitation & MBON20 GABA inhibition)
        ves_in = (
            params.b_ves013
            + params.g_lhcent11_to_ves013 * (w_ves_lh / w_ves_sum) * lh_rate
            - params.g_mbon20_to_ves013 * (w_ves_m20 / w_ves_sum) * m20_rate
        )
        u_ves013 = decay_r * u_ves013 + (1.0 - decay_r) * ves_in
        ves_rate = max(0.0, u_ves013)

        # 4. Descending neuron (DNp42 or DNp10)
        if pathway == "dnp42":
            relay_term = -params.g_inh_mbon20_dnp42 * m20_rate if use_relay else 0.0
            tonic_term = params.b_dnp42 if use_tonic_dn else 0.0
            dn_in = tonic_term + params.g_vis_dnp42 * v + relay_term + float(eta[f])
        else:
            relay_term = params.g_exc_ves013_dnp10 * ves_rate if use_relay else 0.0
            tonic_term = params.b_dnp10 if use_tonic_dn else 0.0
            dn_in = tonic_term + params.g_vis_dnp10 * v + relay_term + float(eta[f])

        u_dn = decay_dn * u_dn + (1.0 - decay_dn) * dn_in
        dn_rate = max(0.0, u_dn)

        r_mbon20[f] = m20_rate if (pathway == "dnp10" or use_relay) else 0.0
        r_lhcent11[f] = lh_rate
        r_ves013[f] = ves_rate if (pathway == "dnp42" or use_relay) else 0.0
        r_dn[f] = dn_rate

    events = edge_triggered_actuator(
        r_dn,
        dt_ms=params.dt_ms,
        theta_on=params.theta_on,
        theta_off=params.theta_off,
        latency_ms=params.latency_ms,
        hold_ms=params.hold_ms,
        refractory_ms=params.refractory_ms,
    )
    return {
        "mbon20": r_mbon20,
        "lhcent11": r_lhcent11,
        "ves013": r_ves013,
        "dn": r_dn,
        **events,
    }


def offline_crossing_audit(down_ms: np.ndarray, crossing_ms: int = 1000) -> dict:
    """Strictly offline timing measurement relative to the 1,000 ms stripe crossing.

    Never called inside simulate_pathway or edge_triggered_actuator.
    """
    downs = [int(x) for x in down_ms]
    first_down = downs[0] if downs else None
    offset = (first_down - crossing_ms) if first_down is not None else None
    return {
        "n_taps": len(downs),
        "down_ms": downs,
        "first_down_ms": first_down,
        "offset_ms": offset,
        "abs_offset_ms": abs(offset) if offset is not None else None,
        "within_15_5ms": (abs(offset) <= 15.5) if offset is not None else False,
        "within_37_5ms": (abs(offset) <= 37.5) if offset is not None else False,
        "within_50ms": (abs(offset) <= 50.0) if offset is not None else False,
        "within_124_5ms": (abs(offset) <= 124.5) if offset is not None else False,
    }


def _summarize_trace(res: dict, duration_s: float = 2.0) -> dict:
    dn = res["dn"]
    peak_idx = int(np.argmax(dn))
    return {
        "dn_peak": round(float(dn[peak_idx]), 6),
        "dn_peak_ms": int((peak_idx + 1) * 5),
        "dn_mean": round(float(dn.mean()), 6),
        "dn_end": round(float(dn[-1]), 6),
        "mbon20_end": round(float(res["mbon20"][-1]), 6),
        "ves013_end": round(float(res["ves013"][-1]), 6),
        "n_taps": int(len(res["down"])),
        "tap_rate_hz": round(float(len(res["down"]) / duration_s), 4),
        "commands_ms": [int(x) for x in res["commands"]],
        "down_ms": [int(x) for x in res["down"]],
        "up_ms": [int(x) for x in res["up"]],
        "released_cleanly": bool(res["released_cleanly"]),
    }


def burst_chatter_check(params: MotorParams = DEFAULT_PARAMS) -> dict:
    """Verify a sustained 500 ms supra-threshold DN burst emits exactly 1 key press."""
    n = 400  # 2,000 ms at 5 ms/tick
    dn_burst = np.zeros(n, dtype=np.float64)
    # 500 ms continuous supra-threshold plateau (t = 500..1000 ms, indices 99..199)
    dn_burst[99:199] = 1.8
    ev_single = edge_triggered_actuator(
        dn_burst,
        dt_ms=params.dt_ms,
        theta_on=params.theta_on,
        theta_off=params.theta_off,
        latency_ms=params.latency_ms,
        hold_ms=params.hold_ms,
        refractory_ms=params.refractory_ms,
    )
    # Two distinct bursts separated by a full return to rest (< theta_off)
    dn_two = np.zeros(n, dtype=np.float64)
    dn_two[59:119] = 1.8   # 300 ms burst
    dn_two[199:259] = 1.8  # 300 ms burst after 400 ms rest
    ev_two = edge_triggered_actuator(
        dn_two,
        dt_ms=params.dt_ms,
        theta_on=params.theta_on,
        theta_off=params.theta_off,
        latency_ms=params.latency_ms,
        hold_ms=params.hold_ms,
        refractory_ms=params.refractory_ms,
    )
    return {
        "sustained_500ms_burst": {
            "n_taps": int(len(ev_single["down"])),
            "commands_ms": [int(x) for x in ev_single["commands"]],
            "down_ms": [int(x) for x in ev_single["down"]],
            "up_ms": [int(x) for x in ev_single["up"]],
            "released_cleanly": bool(ev_single["released_cleanly"]),
            "passed": len(ev_single["down"]) == 1 and bool(ev_single["released_cleanly"]),
        },
        "two_separated_300ms_bursts": {
            "n_taps": int(len(ev_two["down"])),
            "commands_ms": [int(x) for x in ev_two["commands"]],
            "down_ms": [int(x) for x in ev_two["down"]],
            "up_ms": [int(x) for x in ev_two["up"]],
            "released_cleanly": bool(ev_two["released_cleanly"]),
            "passed": len(ev_two["down"]) == 2 and bool(ev_two["released_cleanly"]),
        },
    }


def crn_controllability_assay(
    streams: dict[str, dict[str, np.ndarray]],
    params: MotorParams = DEFAULT_PARAMS,
) -> dict:
    """Common-random-numbers (CRN) stochastic controllability check (ASSUMPTIONS.md §4).

    Uses identical membrane-noise draws across low/neutral/high MBON drive to
    measure key-press probability P(>=1 tap) and confirm that identical random
    streams yield different actual key-down events under weight/drive changes.
    """
    rng = np.random.default_rng(params.crn_seed)
    n_frames = 400
    noise_bank = rng.normal(0.0, params.crn_noise_std, size=(params.crn_trials, n_frames))
    moving_keys = [f"{s}_{m}" for s in SPEEDS[1:] for m in MIXES]
    stripe_keys = [f"0_{m}" for m in MIXES]

    out = {}
    for pathway in ("dnp42", "dnp10"):
        pw_res = {}
        for label, drive in DRIVE_LEVELS.items():
            mov_hits = 0
            mov_taps = 0
            mov_total = len(moving_keys) * params.crn_trials
            str_hits = 0
            str_taps = 0
            str_total = len(stripe_keys) * params.crn_trials
            signatures = []
            for key in moving_keys:
                vis = streams[pathway][key]
                for tr in range(params.crn_trials):
                    res = simulate_pathway(
                        vis,
                        pathway=pathway,
                        condition="intact",
                        mbon_drive=drive,
                        params=params,
                        noise=noise_bank[tr],
                    )
                    nt = len(res["down"])
                    mov_hits += int(nt >= 1)
                    mov_taps += nt
                    if key == "800_819":
                        signatures.append(tuple(int(x) for x in res["down"]))
            for key in stripe_keys:
                vis = streams[pathway][key]
                for tr in range(params.crn_trials):
                    res = simulate_pathway(
                        vis,
                        pathway=pathway,
                        condition="intact",
                        mbon_drive=drive,
                        params=params,
                        noise=noise_bank[tr],
                    )
                    nt = len(res["down"])
                    str_hits += int(nt >= 1)
                    str_taps += nt
            pw_res[label] = {
                "mbon_drive": drive,
                "moving_press_prob": round(mov_hits / mov_total, 4),
                "moving_mean_taps": round(mov_taps / mov_total, 4),
                "stripe_press_prob": round(str_hits / str_total, 4),
                "stripe_tap_rate_hz": round(str_taps / (str_total * 2.0), 4),
                "_sig_800_819": signatures,
            }

        # Verify identical CRN draws produce different actual presses across drives
        low_sig = pw_res["low"].pop("_sig_800_819")
        neu_sig = pw_res["neutral"].pop("_sig_800_819")
        hi_sig = pw_res["high"].pop("_sig_800_819")
        diff_low_vs_high = sum(a != b for a, b in zip(low_sig, hi_sig))
        diff_low_vs_neu = sum(a != b for a, b in zip(low_sig, neu_sig))
        diff_neu_vs_high = sum(a != b for a, b in zip(neu_sig, hi_sig))
        out[pathway] = {
            "levels": pw_res,
            "crn_800_819_trials_changed": {
                "low_vs_neutral": diff_low_vs_neu,
                "neutral_vs_high": diff_neu_vs_high,
                "low_vs_high": diff_low_vs_high,
                "out_of": params.crn_trials,
            },
            "bidirectional_sign_disinhibitory": (
                pw_res["low"]["moving_press_prob"]
                > pw_res["neutral"]["moving_press_prob"]
                > pw_res["high"]["moving_press_prob"]
            ),
        }
    return out


def mbon05_sign_sensitivity(
    streams: dict[str, dict[str, np.ndarray]],
    params: MotorParams = DEFAULT_PARAMS,
) -> dict:
    """Test sensitivity to MBON05 glutamatergic sign (+1 exc vs -1 GluCl inh).

    Documents that cholinergic MBON12 alone always disinhibits DNp42 on LTD
    (independent of MBON05 sign), whereas MBON05's net direction depends on
    whether its 178 glutamatergic contacts onto MBON20 are excitatory or
    inhibitory (GluCl-alpha).
    """
    moving_keys = [f"{s}_{m}" for s in SPEEDS[1:] for m in MIXES]
    out = {}
    for sign_label, s05 in (("mbon05_excitatory_plus1", 1.0), ("mbon05_inhibitory_minus1", -1.0)):
        mbon12_only = {}
        all_mbon = {}
        for lvl, d in DRIVE_LEVELS.items():
            peaks_12 = []
            taps_12 = 0
            peaks_all = []
            taps_all = 0
            for key in moving_keys:
                r12 = simulate_pathway(
                    streams["dnp42"][key],
                    pathway="dnp42",
                    condition="intact",
                    mbon_vector=(1.0, d, d),
                    mbon05_sign=s05,
                    params=params,
                )
                peaks_12.append(float(r12["dn"].max()))
                taps_12 += len(r12["down"])
                rall = simulate_pathway(
                    streams["dnp42"][key],
                    pathway="dnp42",
                    condition="intact",
                    mbon_drive=d,
                    mbon05_sign=s05,
                    params=params,
                )
                peaks_all.append(float(rall["dn"].max()))
                taps_all += len(rall["down"])
            mbon12_only[lvl] = {
                "mean_dn_peak": round(float(np.mean(peaks_12)), 6),
                "total_taps_9movies": int(taps_12),
            }
            all_mbon[lvl] = {
                "mean_dn_peak": round(float(np.mean(peaks_all)), 6),
                "total_taps_9movies": int(taps_all),
            }
        out[sign_label] = {
            "mbon05_sign": s05,
            "mbon12_only_intervention": mbon12_only,
            "mbon12_disinhibitory": (
                mbon12_only["low"]["mean_dn_peak"]
                > mbon12_only["neutral"]["mean_dn_peak"]
                > mbon12_only["high"]["mean_dn_peak"]
            ),
            "uniform_all_mbon_intervention": all_mbon,
            "uniform_disinhibitory": (
                all_mbon["low"]["mean_dn_peak"]
                > all_mbon["neutral"]["mean_dn_peak"]
                > all_mbon["high"]["mean_dn_peak"]
            ),
        }
    return out


def run_study(params: MotorParams = DEFAULT_PARAMS) -> tuple[dict, dict]:
    """Execute all required open-loop falsification & controllability checks."""
    streams, meta = load_visual_streams()
    all_keys = [f"{s}_{m}" for s in SPEEDS for m in MIXES]
    stripe_keys = [f"0_{m}" for m in MIXES]
    moving_keys = [f"{s}_{m}" for s in SPEEDS[1:] for m in MIXES]

    conditions_report = {}
    bidirectional_report = {}
    offline_timing_report = {}

    for pathway in ("dnp42", "dnp10"):
        # 1. Intact vs relay_disabled vs direct_visual_only vs visual_disconnect (neutral MBON drive)
        cond_data = {}
        for cond in CONDITIONS:
            movies = {}
            for key in all_keys:
                res = simulate_pathway(
                    streams[pathway][key],
                    pathway=pathway,
                    condition=cond,
                    mbon_drive=DRIVE_LEVELS["neutral"],
                    params=params,
                )
                entry = _summarize_trace(res)
                if not key.startswith("0_"):
                    entry["offline_audit"] = offline_crossing_audit(res["down"])
                movies[key] = entry
            stripe_taps = sum(movies[k]["n_taps"] for k in stripe_keys)
            moving_taps = sum(movies[k]["n_taps"] for k in moving_keys)
            moving_triggered = sum(movies[k]["n_taps"] >= 1 for k in moving_keys)
            moving_single = sum(movies[k]["n_taps"] == 1 for k in moving_keys)
            moving_multi = sum(movies[k]["n_taps"] > 1 for k in moving_keys)
            cond_data[cond] = {
                "movies": movies,
                "stripe_total_taps": int(stripe_taps),
                "stripe_tap_rate_hz": round(stripe_taps / (len(stripe_keys) * 2.0), 4),
                "stripe_mean_dn_peak": round(
                    float(np.mean([movies[k]["dn_peak"] for k in stripe_keys])), 6
                ),
                "moving_total_taps": int(moving_taps),
                "moving_movies_triggered": int(moving_triggered),
                "moving_movies_single_tap": int(moving_single),
                "moving_movies_multi_tap": int(moving_multi),
                "moving_mean_dn_peak": round(
                    float(np.mean([movies[k]["dn_peak"] for k in moving_keys])), 6
                ),
                "all_released_cleanly": all(movies[k]["released_cleanly"] for k in all_keys),
            }
        conditions_report[pathway] = cond_data

        # 2. Bidirectional MBON drive intervention (low / neutral / high) in intact & relay_disabled
        bidir = {}
        for cond in ("intact", "relay_disabled"):
            levels = {}
            for lvl, drive in DRIVE_LEVELS.items():
                movies = {}
                for key in all_keys:
                    res = simulate_pathway(
                        streams[pathway][key],
                        pathway=pathway,
                        condition=cond,
                        mbon_drive=drive,
                        params=params,
                    )
                    entry = _summarize_trace(res)
                    if not key.startswith("0_"):
                        entry["offline_audit"] = offline_crossing_audit(res["down"])
                    movies[key] = entry
                offsets = [
                    movies[k]["offline_audit"]["offset_ms"]
                    for k in moving_keys
                    if movies[k]["offline_audit"]["offset_ms"] is not None
                ]
                abs_offsets = [abs(x) for x in offsets]
                levels[lvl] = {
                    "mbon_drive": drive,
                    "stripe_total_taps": int(sum(movies[k]["n_taps"] for k in stripe_keys)),
                    "stripe_mean_dn_peak": round(
                        float(np.mean([movies[k]["dn_peak"] for k in stripe_keys])), 6
                    ),
                    "moving_movies_triggered": int(
                        sum(movies[k]["n_taps"] >= 1 for k in moving_keys)
                    ),
                    "moving_movies_single_tap": int(
                        sum(movies[k]["n_taps"] == 1 for k in moving_keys)
                    ),
                    "moving_movies_multi_tap": int(
                        sum(movies[k]["n_taps"] > 1 for k in moving_keys)
                    ),
                    "moving_mean_dn_peak": round(
                        float(np.mean([movies[k]["dn_peak"] for k in moving_keys])), 6
                    ),
                    "all_released_cleanly": all(movies[k]["released_cleanly"] for k in all_keys),
                    "offline_signed_offsets_ms": {
                        k: movies[k]["offline_audit"]["offset_ms"] for k in moving_keys
                    },
                    "offline_median_abs_offset_ms": (
                        round(float(np.median(abs_offsets)), 2) if abs_offsets else None
                    ),
                    "offline_within_37_5ms": sum(
                        movies[k]["offline_audit"]["within_37_5ms"] for k in moving_keys
                    ),
                    "offline_within_50ms": sum(
                        movies[k]["offline_audit"]["within_50ms"] for k in moving_keys
                    ),
                    "offline_within_124_5ms": sum(
                        movies[k]["offline_audit"]["within_124_5ms"] for k in moving_keys
                    ),
                }
            bidir[cond] = levels
        bidirectional_report[pathway] = bidir

        # 3. Dedicated offline crossing-time audit summary (low/disinhibited & neutral)
        offline_timing_report[pathway] = {
            "intact_neutral": {
                "triggered": bidir["intact"]["neutral"]["moving_movies_triggered"],
                "signed_offsets_ms": bidir["intact"]["neutral"]["offline_signed_offsets_ms"],
                "median_abs_offset_ms": bidir["intact"]["neutral"]["offline_median_abs_offset_ms"],
                "within_37_5ms": bidir["intact"]["neutral"]["offline_within_37_5ms"],
                "within_50ms": bidir["intact"]["neutral"]["offline_within_50ms"],
                "within_124_5ms": bidir["intact"]["neutral"]["offline_within_124_5ms"],
            },
            "intact_low_ltd": {
                "triggered": bidir["intact"]["low"]["moving_movies_triggered"],
                "signed_offsets_ms": bidir["intact"]["low"]["offline_signed_offsets_ms"],
                "median_abs_offset_ms": bidir["intact"]["low"]["offline_median_abs_offset_ms"],
                "within_37_5ms": bidir["intact"]["low"]["offline_within_37_5ms"],
                "within_50ms": bidir["intact"]["low"]["offline_within_50ms"],
                "within_124_5ms": bidir["intact"]["low"]["offline_within_124_5ms"],
            },
            "relay_disabled": {
                "triggered": bidir["relay_disabled"]["neutral"]["moving_movies_triggered"],
                "signed_offsets_ms": bidir["relay_disabled"]["neutral"][
                    "offline_signed_offsets_ms"
                ],
                "median_abs_offset_ms": bidir["relay_disabled"]["neutral"][
                    "offline_median_abs_offset_ms"
                ],
                "within_37_5ms": bidir["relay_disabled"]["neutral"]["offline_within_37_5ms"],
                "within_50ms": bidir["relay_disabled"]["neutral"]["offline_within_50ms"],
                "within_124_5ms": bidir["relay_disabled"]["neutral"]["offline_within_124_5ms"],
            },
        }

    chatter = burst_chatter_check(params)
    crn = crn_controllability_assay(streams, params)
    sign_sens = mbon05_sign_sensitivity(streams, params)

    study = {
        "name": "motor-circuit-001",
        "description": "Open-loop FlyWire v783 MBON -> relay -> DN -> edge-triggered key-down audit",
        "archive_verification": meta,
        "anatomy": ANATOMY,
        "params": asdict(params),
        "conditions_neutral": conditions_report,
        "bidirectional_intervention": bidirectional_report,
        "crn_stochastic_controllability": crn,
        "mbon05_sign_sensitivity": sign_sens,
        "burst_chatter_check": chatter,
        "offline_crossing_audit": offline_timing_report,
    }

    # Build concise summary and explicit pass/fail gates
    dnp42_intact = bidirectional_report["dnp42"]["intact"]
    dnp42_rel = bidirectional_report["dnp42"]["relay_disabled"]
    dnp10_intact = bidirectional_report["dnp10"]["intact"]
    dnp10_rel = bidirectional_report["dnp10"]["relay_disabled"]

    gates = {
        "dnp42_spontaneous_baseline_quiet": (
            conditions_report["dnp42"]["intact"]["stripe_total_taps"] == 0
        ),
        "dnp10_spontaneous_baseline_quiet": (
            conditions_report["dnp10"]["intact"]["stripe_total_taps"] == 0
        ),
        "dnp42_visual_disconnect_restores_baseline": (
            conditions_report["dnp42"]["visual_disconnect"]["moving_total_taps"]
            == conditions_report["dnp42"]["intact"]["stripe_total_taps"]
            and conditions_report["dnp42"]["visual_disconnect"]["moving_total_taps"] == 0
        ),
        "dnp10_visual_disconnect_restores_baseline": (
            conditions_report["dnp10"]["visual_disconnect"]["moving_total_taps"]
            == conditions_report["dnp10"]["intact"]["stripe_total_taps"]
            and conditions_report["dnp10"]["visual_disconnect"]["moving_total_taps"] == 0
        ),
        "dnp42_disinhibitory_bidirectional_sign": (
            dnp42_intact["low"]["moving_mean_dn_peak"]
            > dnp42_intact["neutral"]["moving_mean_dn_peak"]
            > dnp42_intact["high"]["moving_mean_dn_peak"]
            and dnp42_intact["low"]["moving_movies_triggered"]
            > dnp42_intact["neutral"]["moving_movies_triggered"]
            > dnp42_intact["high"]["moving_movies_triggered"]
            and crn["dnp42"]["bidirectional_sign_disinhibitory"]
        ),
        "dnp10_bidirectional_controllable": (
            dnp10_intact["low"]["moving_mean_dn_peak"]
            > dnp10_intact["neutral"]["moving_mean_dn_peak"]
            > dnp10_intact["high"]["moving_mean_dn_peak"]
            and crn["dnp10"]["bidirectional_sign_disinhibitory"]
        ),
        "dnp42_relay_silencing_removes_mbon_control": (
            dnp42_rel["low"]["moving_mean_dn_peak"]
            == dnp42_rel["neutral"]["moving_mean_dn_peak"]
            == dnp42_rel["high"]["moving_mean_dn_peak"]
            and dnp42_rel["neutral"]["moving_mean_dn_peak"]
            > dnp42_intact["neutral"]["moving_mean_dn_peak"]
        ),
        "dnp10_relay_silencing_removes_mbon_control": (
            dnp10_rel["low"]["moving_mean_dn_peak"]
            == dnp10_rel["neutral"]["moving_mean_dn_peak"]
            == dnp10_rel["high"]["moving_mean_dn_peak"]
            and dnp10_rel["neutral"]["moving_mean_dn_peak"]
            < dnp10_intact["neutral"]["moving_mean_dn_peak"]
        ),
        "zero_multi_tap_chatter_all_movies": (
            all(
                conditions_report[pw][c]["moving_movies_multi_tap"] == 0
                and conditions_report[pw][c]["all_released_cleanly"]
                for pw in ("dnp42", "dnp10")
                for c in CONDITIONS
            )
            and all(
                bidirectional_report[pw][c][lvl]["moving_movies_multi_tap"] == 0
                and bidirectional_report[pw][c][lvl]["all_released_cleanly"]
                for pw in ("dnp42", "dnp10")
                for c in ("intact", "relay_disabled")
                for lvl in DRIVE_LEVELS
            )
        ),
        "sustained_500ms_burst_single_press": (
            chatter["sustained_500ms_burst"]["passed"]
            and chatter["two_separated_300ms_bursts"]["passed"]
        ),
    }

    summary = {
        "name": "motor-circuit-001",
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "dnp42": {
            "spontaneous_stripe_taps": conditions_report["dnp42"]["intact"]["stripe_total_taps"],
            "spontaneous_stripe_rate_hz": conditions_report["dnp42"]["intact"][
                "stripe_tap_rate_hz"
            ],
            "visual_disconnect_taps": conditions_report["dnp42"]["visual_disconnect"][
                "moving_total_taps"
            ],
            "intact_neutral_triggered": dnp42_intact["neutral"]["moving_movies_triggered"],
            "intact_low_ltd_triggered": dnp42_intact["low"]["moving_movies_triggered"],
            "intact_high_ltp_triggered": dnp42_intact["high"]["moving_movies_triggered"],
            "relay_disabled_triggered": dnp42_rel["neutral"]["moving_movies_triggered"],
            "direct_visual_only_triggered": conditions_report["dnp42"]["direct_visual_only"][
                "moving_movies_triggered"
            ],
            "mean_dn_peak_low_neutral_high": [
                dnp42_intact["low"]["moving_mean_dn_peak"],
                dnp42_intact["neutral"]["moving_mean_dn_peak"],
                dnp42_intact["high"]["moving_mean_dn_peak"],
            ],
            "crn_press_prob_low_neutral_high": [
                crn["dnp42"]["levels"]["low"]["moving_press_prob"],
                crn["dnp42"]["levels"]["neutral"]["moving_press_prob"],
                crn["dnp42"]["levels"]["high"]["moving_press_prob"],
            ],
            "offline_median_abs_offset_ms_low_ltd": dnp42_intact["low"][
                "offline_median_abs_offset_ms"
            ],
            "offline_within_37_5ms_low_ltd": dnp42_intact["low"]["offline_within_37_5ms"],
            "offline_within_50ms_low_ltd": dnp42_intact["low"]["offline_within_50ms"],
        },
        "dnp10": {
            "spontaneous_stripe_taps": conditions_report["dnp10"]["intact"]["stripe_total_taps"],
            "spontaneous_stripe_rate_hz": conditions_report["dnp10"]["intact"][
                "stripe_tap_rate_hz"
            ],
            "visual_disconnect_taps": conditions_report["dnp10"]["visual_disconnect"][
                "moving_total_taps"
            ],
            "intact_neutral_triggered": dnp10_intact["neutral"]["moving_movies_triggered"],
            "intact_low_ltd_triggered": dnp10_intact["low"]["moving_movies_triggered"],
            "intact_high_ltp_triggered": dnp10_intact["high"]["moving_movies_triggered"],
            "relay_disabled_triggered": dnp10_rel["neutral"]["moving_movies_triggered"],
            "direct_visual_only_triggered": conditions_report["dnp10"]["direct_visual_only"][
                "moving_movies_triggered"
            ],
            "mean_dn_peak_low_neutral_high": [
                dnp10_intact["low"]["moving_mean_dn_peak"],
                dnp10_intact["neutral"]["moving_mean_dn_peak"],
                dnp10_intact["high"]["moving_mean_dn_peak"],
            ],
            "crn_press_prob_low_neutral_high": [
                crn["dnp10"]["levels"]["low"]["moving_press_prob"],
                crn["dnp10"]["levels"]["neutral"]["moving_press_prob"],
                crn["dnp10"]["levels"]["high"]["moving_press_prob"],
            ],
            "offline_median_abs_offset_ms_low_ltd": dnp10_intact["low"][
                "offline_median_abs_offset_ms"
            ],
            "offline_within_37_5ms_low_ltd": dnp10_intact["low"]["offline_within_37_5ms"],
            "offline_within_50ms_low_ltd": dnp10_intact["low"]["offline_within_50ms"],
        },
        "burst_chatter_passed": gates["sustained_500ms_burst_single_press"],
    }
    return study, summary


def render_readme(study: dict, summary: dict) -> str:
    """Render concise markdown archive report."""
    c42 = study["conditions_neutral"]["dnp42"]
    c10 = study["conditions_neutral"]["dnp10"]
    b42 = study["bidirectional_intervention"]["dnp42"]["intact"]
    b10 = study["bidirectional_intervention"]["dnp10"]["intact"]
    crn42 = study["crn_stochastic_controllability"]["dnp42"]
    crn10 = study["crn_stochastic_controllability"]["dnp10"]
    chatter = study["burst_chatter_check"]
    sens = study["mbon05_sign_sensitivity"]

    def _fmt_offsets(d: dict) -> str:
        return ", ".join(
            f"{k}: {('none' if v is None else f'{v:+d} ms')}" for k, v in d.items()
        )

    lines = [
        "# Open-loop MBON → relay → DN → key-down motor circuit",
        "",
        "[Full study JSON](study.json) · [Summary JSON](summary.json) · "
        "[Descending anatomy](../descending-001/README.md) · "
        "[Direct visual projection](../fast-timing-001/direct/README.md)",
        "",
        f"**All open-loop falsification & controllability gates passed:** `{summary['all_gates_passed']}`.",
        "",
        "Strictly causal 200 Hz (`dt = 5 ms`, `tau = 15 ms`) leaky-integrator firing-rate models of both FlyWire v783 pathways feeding a minimal rising-edge `DN -> key down` switch (`theta_on = 1.0`, `theta_off = 0.5`, 20 ms actuator latency, 10 ms key hold, 40 ms refractory release, hysteresis reset below `theta_off`). Zero game timestamps, zero blank subtraction inside the controller, and zero retrospective peaks. Every generated event trace is verified with `behavior.records.verify_events`.",
        "",
        "## 1. Intact vs. relay-disabled vs. direct visual-only vs. visual-disconnect (neutral MBON drive = 1.0)",
        "",
        "| Pathway | Condition | Stripe taps (0 px/s, 3 movies) | Moving triggered (9 movies) | Multi-tap movies | Mean moving DN peak | Clean release |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for label, cdict in (("DNp42 (via GABA MBON20)", c42), ("DNp10 (via ACh VES013)", c10)):
        for cond in CONDITIONS:
            r = cdict[cond]
            lines.append(
                f"| {label} | `{cond}` | {r['stripe_total_taps']} ({r['stripe_tap_rate_hz']:.2f} Hz) "
                f"| {r['moving_movies_triggered']}/9 | {r['moving_movies_multi_tap']}/9 "
                f"| {r['moving_mean_dn_peak']:.3f} | `{r['all_released_cleanly']}` |"
            )

    lines += [
        "",
        "## 2. Bidirectional MBON drive intervention (LTD low = 0.3 vs. neutral = 1.0 vs. LTP high = 1.7)",
        "",
        "| Pathway | MBON drive | Stripe taps | Moving triggered | Mean moving DN peak | CRN P(press) (100 trials) | Offline median |err| | Within 37.5 ms | Within 50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, bdict, crn in (
        ("DNp42 (intact)", b42, crn42),
        ("DNp10 (intact)", b10, crn10),
    ):
        for lvl in ("low", "neutral", "high"):
            r = bdict[lvl]
            cp = crn["levels"][lvl]["moving_press_prob"]
            med = (
                f"{r['offline_median_abs_offset_ms']:.1f} ms"
                if r["offline_median_abs_offset_ms"] is not None
                else "n/a"
            )
            lines.append(
                f"| {label} | `{lvl}` ({r['mbon_drive']}) | {r['stripe_total_taps']} "
                f"| {r['moving_movies_triggered']}/9 | {r['moving_mean_dn_peak']:.3f} "
                f"| {cp:.3f} | {med} | {r['offline_within_37_5ms']}/9 | {r['offline_within_50ms']}/9 |"
            )

    lines += [
        "",
        "### Sign & relay causality",
        "",
        "- **Primary (`DNp42` via GABAergic `MBON20`, 178/22/31 in, 166 GABA out):** Depressing excitatory MBON drive (`low = 0.3`) **disinhibits** `DNp42`, raising mean moving DN peak from "
        f"`{b42['neutral']['moving_mean_dn_peak']:.3f}` to `{b42['low']['moving_mean_dn_peak']:.3f}` (`{b42['low']['moving_movies_triggered']}/9` deterministic presses; CRN `P(press)` `{crn42['levels']['neutral']['moving_press_prob']:.3f}` → `{crn42['levels']['low']['moving_press_prob']:.3f}`), while elevating MBON drive (`high = 1.7`) suppresses `DNp42` to `{b42['high']['moving_mean_dn_peak']:.3f}` (`{b42['high']['moving_movies_triggered']}/9` presses; CRN `P(press)` `{crn42['levels']['high']['moving_press_prob']:.3f}`). Silencing `MBON20` (`relay_disabled`) disinhibits `DNp42` across all drives and eliminates MBON modulation completely.",
        "- **Alternative (`DNp10` via cholinergic `VES013`, 143 GABA from `MBON20` + 89 ACh from `LHCENT11`, 219 ACh out):** Because `MBON20 -> VES013` (143 GABA contacts) outweighs `LHCENT11 -> VES013` (89 ACh contacts) under equal per-contact efficacy, uniform MBON depression also net-disinhibits `VES013 -> DNp10` (mean peak "
        f"`{b10['neutral']['moving_mean_dn_peak']:.3f}` → `{b10['low']['moving_mean_dn_peak']:.3f}`, CRN `P(press)` `{crn10['levels']['neutral']['moving_press_prob']:.3f}` → `{crn10['levels']['low']['moving_press_prob']:.3f}`), whereas silencing `VES013` lowers `DNp10` peak from `{c10['intact']['moving_mean_dn_peak']:.3f}` to `{c10['relay_disabled']['moving_mean_dn_peak']:.3f}` and eliminates MBON modulation.",
        "- **`MBON05` glutamatergic sign sensitivity (`DNp42`):** Cholinergic `MBON12` alone is disinhibitory regardless of `MBON05` sign (`mbon12_disinhibitory = "
        f"{sens['mbon05_excitatory_plus1']['mbon12_disinhibitory']}` at `+1` and `{sens['mbon05_inhibitory_minus1']['mbon12_disinhibitory']}` at `-1`). Under inhibitory GluCl-alpha `MBON05` (`-1`), uniform all-MBON modulation flips sign (`uniform_disinhibitory = {sens['mbon05_inhibitory_minus1']['uniform_disinhibitory']}`) because `MBON05` supplies 178/231 contacts onto `MBON20`. Glutamate polarity therefore remains an open physiological constraint.",
        "",
        "## 3. Single-press hysteresis & sustained-burst chatter check",
        "",
        f"- **500 ms continuous supra-threshold DN burst (`r_DN = 1.8`):** emits `{chatter['sustained_500ms_burst']['n_taps']}` press "
        f"(cmd `{chatter['sustained_500ms_burst']['commands_ms']}`, down `{chatter['sustained_500ms_burst']['down_ms']}`, up `{chatter['sustained_500ms_burst']['up_ms']}`, clean release `{chatter['sustained_500ms_burst']['released_cleanly']}`).",
        f"- **Two separated 300 ms bursts with return to rest:** emits `{chatter['two_separated_300ms_bursts']['n_taps']}` presses "
        f"(down `{chatter['two_separated_300ms_bursts']['down_ms']}`, clean release `{chatter['two_separated_300ms_bursts']['released_cleanly']}`).",
        "- **Across all 12 archived movies × 2 pathways × all conditions & drives:** `0` multi-tap movies and `100%` clean release.",
        "",
        "## 4. Offline crossing-time audit (strictly outside the circuit, relative to 1,000 ms)",
        "",
        f"- **DNp42 (`intact`, low/LTD):** {_fmt_offsets(b42['low']['offline_signed_offsets_ms'])}",
        f"- **DNp42 (`intact`, neutral):** {_fmt_offsets(b42['neutral']['offline_signed_offsets_ms'])}",
        f"- **DNp10 (`intact`, low/LTD):** {_fmt_offsets(b10['low']['offline_signed_offsets_ms'])}",
        f"- **DNp10 (`intact`, neutral):** {_fmt_offsets(b10['neutral']['offline_signed_offsets_ms'])}",
        "",
        "## Caveats & reproduction",
        "",
        "- Matched direct visual inputs cover only 30/5,982 contacts on left `DNp42` and 18/10,560 contacts on left `DNp10`, using synthetic channel mixtures (`818, 819, 820`) from `fast-timing-001/direct/projected.npz`.",
        "- `DNp10` landing leg extension is flight-state gated in vivo; this open-loop study assumes an active state.",
        "- Recompute and verify byte-for-byte with `python -m synapses.motor_circuit --verify`.",
        "",
    ]
    return "\n".join(lines)


def write_archive(out: Path = OUT) -> tuple[dict, dict]:
    study, summary = run_study()
    out.mkdir(parents=True, exist_ok=True)
    save(out / "study.json", study)
    save(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(study, summary), encoding="utf-8")
    return study, summary


def verify_archive(out: Path = OUT) -> None:
    study, summary = run_study()
    assert summary["all_gates_passed"], f"Motor circuit gates failed: {summary['gates']}"
    assert study == json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert summary == json.loads((out / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_archive(OUT)
        print("motor-circuit-001 verified", flush=True)
    else:
        _, summ = write_archive(OUT)
        print(json.dumps(summ, indent=2), flush=True)
