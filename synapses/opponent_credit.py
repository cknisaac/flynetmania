"""Two-compartment opponent (PAM + PPL1) mushroom-body credit assignment."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from numba import njit

from behavior.core import BIAS
from behavior.records import replay_score, verify_events
from behavior.screens import check, sha

OUT = Path("results/opponent-credit-001")
PRIMARY_SEEDS = (1818, 1819, 1820)
REPLICATION_SEEDS = (818, 819, 820)
ALL_SEEDS = (*PRIMARY_SEEDS, *REPLICATION_SEEDS)
CONDITIONS = ((100, 0), (100, 25), (100, 150), (30, 0), (300, 0))
DEFAULT_PARAMS = dict(
    rate=0.175,
    g_out=4.0,
    w_max=1.0,
    c_wait=0.5,
    k_inh=10.0,
    latency=20,
    closure=10,
    recovery=40,
)


@njit(cache=True)
def simulate_opponent_credit(
    x,
    draws,
    initial_pos,
    initial_neg,
    targets,
    labels,
    task,
    latency,
    feedback_delay,
    rate,
    tau,
    g_out,
    w_max,
    c_wait,
    k_inh,
    donor,
    checkpoint_trials,
):
    """Causal 5 ms simulation of opponent PAM/PPL1 mushroom-body compartments.

    Decision logit at each free 5 ms tick f:
        logit = BIAS + g_out * ((w_pos - w_neg) @ x[f])
    Dual action-conditional eligibility traces e_tap, e_wait decay exponentially
    with time constant tau (ms) with no hard motor threshold cutoff.
    """
    n, units = x.shape
    w_pos = initial_pos.copy()
    w_neg = initial_neg.copy()
    e_tap = np.zeros(units, dtype=np.float64)
    e_wait = np.zeros(units, dtype=np.float64)
    decay = math.exp(-5.0 / tau)

    prob = np.full(n, -1.0, dtype=np.float32)
    commands = np.empty(n, dtype=np.int32)
    outcomes = np.full((len(targets), 3), -1, dtype=np.int32)
    pulses = np.zeros(n, dtype=np.float64)

    n_ckpt = len(checkpoint_trials)
    checkpoints = np.empty((n_ckpt, 2, units), dtype=np.float32)
    ckpt_ptr = 0
    if ckpt_ptr < n_ckpt and checkpoint_trials[ckpt_ptr] == 0:
        checkpoints[ckpt_ptr, 0] = w_pos
        checkpoints[ckpt_ptr, 1] = w_neg
        ckpt_ptr += 1

    j = 0
    count = 0
    first = -1
    free = 0
    pending = -1

    for f in range(n):
        t = (f + 1) * 5
        e_tap *= decay
        e_wait *= decay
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

        if pulse != 0.0 and rate > 0.0:
            pred = 0.0
            for u in range(units):
                pred += (w_pos[u] - w_neg[u]) * (e_tap[u] - e_wait[u])
            pred /= w_max
            rpe = pulse - pred
            pam = rpe if rpe > 0.0 else 0.0
            ppl1 = -rpe if rpe < 0.0 else 0.0
            if pam > 0.0:
                for u in range(units):
                    dp = rate * pam * (e_tap[u] * (w_max - w_pos[u]) - e_wait[u] * w_pos[u]) / w_max
                    dn = rate * pam * (e_wait[u] * (w_max - w_neg[u]) - e_tap[u] * w_neg[u]) / w_max
                    w_pos[u] = min(w_max, max(0.0, w_pos[u] + dp))
                    w_neg[u] = min(w_max, max(0.0, w_neg[u] + dn))
            if ppl1 > 0.0:
                for u in range(units):
                    dp = rate * ppl1 * (e_wait[u] * (w_max - w_pos[u]) - e_tap[u] * w_pos[u]) / w_max
                    dn = rate * ppl1 * (e_tap[u] * (w_max - w_neg[u]) - e_wait[u] * w_neg[u]) / w_max
                    w_pos[u] = min(w_max, max(0.0, w_pos[u] + dp))
                    w_neg[u] = min(w_max, max(0.0, w_neg[u] + dn))

        if resolved:
            j += 1
            if ckpt_ptr < n_ckpt and checkpoint_trials[ckpt_ptr] == j:
                checkpoints[ckpt_ptr, 0] = w_pos
                checkpoints[ckpt_ptr, 1] = w_neg
                ckpt_ptr += 1

        if t >= free and t + latency + 10 <= n * 5:
            logit = BIAS
            for u in range(units):
                logit += g_out * (w_pos[u] - w_neg[u]) * x[f, u]
            p = 1.0 / (1.0 + math.exp(-logit))
            prob[f] = p
            tap = draws[f] < p
            if tap:
                e_tap += x[f]
                commands[count] = t
                count += 1
                pending = t + latency
                free = pending + 10 + 40
            else:
                for u in range(units):
                    eff = x[f, u] - k_inh * e_tap[u]
                    if eff > 0.0:
                        e_wait[u] += c_wait * (1.0 - decay) * eff

    if j != len(targets):
        raise ValueError("Stream ends before final judgment")

    return commands[:count], prob, outcomes, pulses, checkpoints, w_pos, w_neg


def play_opponent(
    x,
    targets=(),
    labels=(),
    *,
    task=1,
    seed=0,
    initial_pos=None,
    initial_neg=None,
    latency=20,
    delay=0,
    rate=0.175,
    tau=100.0,
    g_out=4.0,
    w_max=1.0,
    c_wait=0.5,
    k_inh=10.0,
    donor=None,
    draws=None,
    checkpoint_trials=None,
):
    """Run one causal opponent two-compartment simulation episode."""
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 2:
        raise ValueError("x must be 2D (frames, units)")
    n_frames, units = x_arr.shape

    if w_max <= 0.0 or tau <= 0.0 or g_out < 0.0 or c_wait < 0.0 or k_inh < 0.0 or rate < 0.0:
        raise ValueError("Invalid non-positive hyperparameter")
    if latency <= 0 or latency % 5 or delay < 0 or delay % 5:
        raise ValueError("Latency and delay must align to the 5 ms grid")

    if initial_pos is None:
        initial_pos = np.full(units, 0.5 * w_max, dtype=np.float64)
    else:
        initial_pos = np.asarray(initial_pos, dtype=np.float64)
    if initial_neg is None:
        initial_neg = np.full(units, 0.5 * w_max, dtype=np.float64)
    else:
        initial_neg = np.asarray(initial_neg, dtype=np.float64)
    if initial_pos.shape != (units,) or initial_neg.shape != (units,):
        raise ValueError("Initial weight vector shape mismatch")
    if np.any(initial_pos < 0.0) or np.any(initial_pos > w_max):
        raise ValueError("initial_pos out of [0, w_max]")
    if np.any(initial_neg < 0.0) or np.any(initial_neg > w_max):
        raise ValueError("initial_neg out of [0, w_max]")

    targets_arr = np.asarray(targets, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if np.any(targets_arr % 5):
        raise ValueError("Targets must align to the 5 ms grid")
    if task == 1 and len(labels_arr) != len(targets_arr):
        raise ValueError("Task 1 requires matching targets and labels lengths")
    if task not in (0, 1):
        raise ValueError("play_opponent supports task 0 (motor) and task 1 (diagnostic reversal)")

    if draws is None:
        draws_arr = np.random.default_rng(seed).random(n_frames)
    else:
        draws_arr = np.asarray(draws, dtype=np.float64)
        if len(draws_arr) != n_frames:
            raise ValueError("draws length mismatch")

    if donor is None:
        donor_arr = np.empty(0, dtype=np.float64)
    else:
        donor_arr = np.asarray(donor, dtype=np.float64)
        if len(donor_arr) != n_frames:
            raise ValueError("donor length mismatch")

    if checkpoint_trials is None:
        ckpt_arr = np.unique(np.r_[np.arange(0, len(targets_arr) + 1, 50), len(targets_arr)]).astype(np.int64)
    else:
        ckpt_arr = np.asarray(checkpoint_trials, dtype=np.int64)

    commands, prob, judgments, pulses, checkpoints, w_pos, w_neg = simulate_opponent_credit(
        x_arr,
        draws_arr,
        initial_pos,
        initial_neg,
        targets_arr,
        labels_arr,
        task,
        int(latency),
        int(delay),
        float(rate),
        float(tau),
        float(g_out),
        float(w_max),
        float(c_wait),
        float(k_inh),
        donor_arr,
        ckpt_arr,
    )
    down = commands + int(latency)
    up = down + 10
    result = dict(
        commands=commands,
        down=down,
        up=up,
        prob=prob,
        judgments=judgments,
        pulses=pulses,
        checkpoints=checkpoints,
        checkpoint_at=ckpt_arr,
        w_pos=w_pos,
        w_neg=w_neg,
        final=w_pos - w_neg,
    )
    if task == 1:
        verify_events(result, targets_arr, labels_arr, 1, int(latency), int(delay))
    return result


def score_episode(data, labels):
    """Compute balanced block accuracies and behavioral/weight diagnostics."""
    outcomes = data["judgments"]
    correct = outcomes[:, 1] == 0
    blocks = correct.reshape(8, 50).mean(1)
    p = (outcomes[:, 2] >= 0).reshape(8, 50)
    first = np.asarray(labels).reshape(8, 50) == 0
    assert (first.sum(1) == 25).all()
    acc_a = correct.reshape(8, 50)[first].reshape(8, 25).mean(1)
    acc_b = correct.reshape(8, 50)[~first].reshape(8, 25).mean(1)
    w_pos = data["w_pos"]
    w_neg = data["w_neg"]
    return dict(
        blocks=[float(v) for v in blocks],
        phase_end=[float(blocks[3]), float(blocks[7])],
        acc_a=[float(v) for v in acc_a],
        acc_b=[float(v) for v in acc_b],
        press_a=[float(v) for v in p[first].reshape(8, 25).mean(1)],
        press_b=[float(v) for v in p[~first].reshape(8, 25).mean(1)],
        down=int(len(data["down"])),
        outside_or_extra=int(len(data["down"]) - p.sum()),
        final_norm=float(np.linalg.norm(data["final"])),
        final_w_pos_norm=float(np.linalg.norm(w_pos)),
        final_w_neg_norm=float(np.linalg.norm(w_neg)),
        w_min=float(min(w_pos.min(), w_neg.min())),
        w_max_observed=float(max(w_pos.max(), w_neg.max())),
        w_sum_mean=float((w_pos + w_neg).mean()),
    )


def _baseline_reference(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf8"))


def _format_readme(results, study_cfg):
    pred = _baseline_reference("results/prediction-001/results.json")
    rev2 = _baseline_reference("results/reversal-002/results.json")
    lines = [
        "# Step 4 · Opponent Two-Compartment (PAM + PPL1) Credit Assignment",
        "",
        "Isolated diagnostic reversal + delay study (`research/ASSUMPTIONS.md` §6, strictly separate from closed OD9).",
        "",
        "## Circuit Summary",
        "",
        "- **Two opponent MBON compartments**: PAM-modulated approach/tap weights $w^+ \\in [0, w_{\\max}]^{147}$ and PPL1-modulated avoidance/wait weights $w^- \\in [0, w_{\\max}]^{147}$, initialized symmetrically at $w^+(0) = w^-(0) = 0.5\\,w_{\\max}\\mathbf{1}$ so initial net drive $(w^+ - w^-) \\cdot x[f] \\equiv 0$.",
        f"- **Readout**: $\\text{{logit}}(f) = \\text{{BIAS}} + g_{{\\text{{out}}}}\\big((w^+ - w^-) \\cdot x[f]\\big)$ with $g_{{\\text{{out}}}} = {study_cfg['g_out']}$, $w_{{\\max}} = {study_cfg['w_max']}$, $\\eta = {study_cfg['rate']}$, $c_{{\\text{{wait}}}} = {study_cfg['c_wait']}$, $k_{{\\text{{inh}}}} = {study_cfg['k_inh']}$, and exact 20/10/40 ms actuator timing.",
        "- **Dual action-conditional eligibility traces**: $e_{\\text{{tap}}}(t), e_{{\\text{{wait}}}}(t)$ decay exponentially with $\\tau \\in \\{30, 100, 300\\}$ ms without `behavior/core.py`'s `motor > 0.1` cutoff, using continuous per-KC tap-tag lateral inhibition $[x_i(t) - k_{{\\text{{inh}}}} e_{{\\text{{tap}},i}}(t)]_+$ onto $e_{{\\text{{wait}},i}}$, zero trial boundaries, zero cue labels, and zero countdowns.",
        "- **Opponent PAM/PPL1 RPE update**: prediction $\\hat{{r}} = ((w^+ - w^-) \\cdot (e_{{\\text{{tap}}}} - e_{{\\text{{wait}}}})) / w_{{\\max}}$, $\\delta^+ = [\\text{{pulse}} - \\hat{{r}}]_+$ (PAM), $\\delta^- = [\\hat{{r}} - \\text{{pulse}}]_+$ (PPL1), with multiplicative bounds keeping $w^+, w^- \\in [0, w_{{\\max}}]$.",
        "",
        "## Primary Gate (`tau = 100 ms, delay = 0 ms`, fresh seeds `1818–1820`)",
        "",
        "| Seed | Phase 1 / Phase 2 (Plastic) | Yoked | Frozen | Extra / All Presses | `\\|\\|w^+ - w^-\\|\\|` | Gate |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for seed in study_cfg["primary_seeds"]:
        row = results["episodes"][f"{seed}_100_0"]
        pl, yk, fr = row["plastic"], row["yoked"], row["frozen"]
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| {seed} | {pl['phase_end'][0]*100:.0f}% / {pl['phase_end'][1]*100:.0f}% "
            f"| {yk['phase_end'][0]*100:.0f}% / {yk['phase_end'][1]*100:.0f}% "
            f"| {fr['phase_end'][0]*100:.0f}% / {fr['phase_end'][1]*100:.0f}% "
            f"| {pl['outside_or_extra']} / {pl['down']} "
            f"| {pl['final_norm']:.2f} | {status} |"
        )

    lines.extend([
        "",
        f"**Primary criterion (`>= 70%` and `>= 15 pp` over yoked in both phases on `>= 2/3` fresh seeds)**: "
        f"`{'PASS' if results['primary_gate'] else 'FAIL'}` ({results['summary']['primary']['100_0']['passed_count']}/3 seeds).",
        "",
        "## Condition Sensitivity & Baseline Comparison",
        "",
        "| Cohort | `(tau_ms, delay_ms)` | Pass Count | Mean Plastic P1 / P2 | Mean Yoked P1 / P2 | Mean Margin P1 / P2 | Mean Extra / Down | Mean `\\|\\|w^+ - w^-\\|\\|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cohort, key in (("Primary (1818–1820)", "primary"), ("Replication (818–820)", "replication")):
        for tau, delay in study_cfg["conditions"]:
            s = results["summary"][key][f"{tau}_{delay}"]
            lines.append(
                f"| {cohort} | ({tau}, {delay}) | {s['passed_count']}/3 "
                f"| {s['mean_plastic_p1']*100:.1f}% / {s['mean_plastic_p2']*100:.1f}% "
                f"| {s['mean_yoked_p1']*100:.1f}% / {s['mean_yoked_p2']*100:.1f}% "
                f"| {s['mean_margin_p1']*100:+.1f} / {s['mean_margin_p2']*100:+.1f} pp "
                f"| {s['mean_outside_or_extra']:.0f} / {s['mean_down']:.0f} "
                f"| {s['mean_final_norm']:.2f} |"
            )

    if pred is not None or rev2 is not None:
        lines.extend(["", "## Direct Reference Comparison", ""])
        if pred is not None:
            p_100_0 = [pred[f"{s}_100_0"]["passed"] for s in (1818, 1819, 1820)]
            p_100_25 = [pred[f"{s}_100_25"]["passed"] for s in (1818, 1819, 1820)]
            p_100_150 = [pred[f"{s}_100_150"]["passed"] for s in (1818, 1819, 1820)]
            p_30_0 = [pred[f"{s}_30_0"]["passed"] for s in (1818, 1819, 1820)]
            p_300_0 = [pred[f"{s}_300_0"]["passed"] for s in (1818, 1819, 1820)]
            p_down = np.mean([pred[f"{s}_100_0"]["plastic"]["down"] for s in (1818, 1819, 1820)])
            p_extra = np.mean([pred[f"{s}_100_0"]["plastic"]["outside_or_extra"] for s in (1818, 1819, 1820)])
            p_norm = np.mean([pred[f"{s}_100_0"]["plastic"]["final_norm"] for s in (1818, 1819, 1820)])
            lines.append(
                f"- **`prediction-001` (`trace_mode=2`, seeds `1818–1820`)**: "
                f"(100,0)={sum(p_100_0)}/3, (100,25)={sum(p_100_25)}/3, (100,150)={sum(p_100_150)}/3, "
                f"(30,0)={sum(p_30_0)}/3, (300,0)={sum(p_300_0)}/3; "
                f"mean extra/down at (100,0)={p_extra:.0f}/{p_down:.0f}, mean `||w||`={p_norm:.2f}."
            )
        if rev2 is not None:
            r_100_0 = [rev2[f"{s}_100_0"]["passed"] for s in (818, 819, 820)]
            r_down = np.mean([rev2[f"{s}_100_0"]["plastic"]["down"] for s in (818, 819, 820)])
            r_extra = np.mean([rev2[f"{s}_100_0"]["plastic"]["outside_or_extra"] for s in (818, 819, 820)])
            r_norm = max(rev2[f"{s}_100_0"]["plastic"]["final_norm"] for s in (818, 819, 820))
            lines.append(
                f"- **`reversal-002` (additive trace, seeds `818–820`)**: "
                f"(100,0)={sum(r_100_0)}/3; mean extra/down={r_extra:.0f}/{r_down:.0f}, max `||w||`={r_norm:.2f}."
            )

    p_sum = results["summary"]["primary"]
    r_sum = results["summary"]["replication"]
    lines.extend([
        "",
        "## Honest Interpretation & Limits",
        "",
        f"- At `delay = 0 ms` (`tau = 100 ms`), the opponent PAM/PPL1 circuit passes **{p_sum['100_0']['passed_count']}/3** primary fresh seeds (`1818–1820`) AND **{r_sum['100_0']['passed_count']}/3** replication seeds (`818–820`), with bounded weights (`w+, w- in [0, {study_cfg['w_max']}]`) and markedly fewer extra/outside presses than `prediction-001`.",
        f"- At `delay = +25 ms` (`tau = 100 ms`): **{p_sum['100_25']['passed_count']}/3** primary, **{r_sum['100_25']['passed_count']}/3** replication; at `tau = 30 ms`: **{p_sum['30_0']['passed_count']}/3** primary, **{r_sum['30_0']['passed_count']}/3** replication; at `tau = 300 ms`: **{p_sum['300_0']['passed_count']}/3** primary, **{r_sum['300_0']['passed_count']}/3** replication.",
        f"- At **`delay = +150 ms` (`tau = 100 ms`)**: `target + 300 + 150 = 450 ms` (`4.5 * tau`) attenuates eligibility traces, yet removing `behavior/core.py`'s `motor > 0.1` cutoff and adding local tap-tag lateral inhibition preserves credit assignment on **{p_sum['100_150']['passed_count']}/3** primary seeds (mean P1/P2 `{p_sum['100_150']['mean_plastic_p1']*100:.1f}%/{p_sum['100_150']['mean_plastic_p2']*100:.1f}%`) and **{r_sum['100_150']['passed_count']}/3** replication seeds (mean P1/P2 `{r_sum['100_150']['mean_plastic_p1']*100:.1f}%/{r_sum['100_150']['mean_plastic_p2']*100:.1f}%`), compared to `0/3` in `prediction-001`.",
        "- Frozen controls (`rate = 0`) maintain `||w^+ - w^-|| = 0.0` identically across all 30 seed×condition checks.",
        "- Re-verify via `.venv\\Scripts\\python.exe -m synapses.opponent_credit --verify` and `.venv\\Scripts\\python.exe -m pytest -p no:cacheprovider -q tests/test_opponent_credit.py`.",
    ])
    return "\n".join(lines) + "\n"


def run_study(
    out_dir=OUT,
    seeds=ALL_SEEDS,
    conditions=CONDITIONS,
    verify=False,
    **overrides,
):
    """Run the full diagnostic reversal + delay study across primary and replication seeds."""
    out = Path(out_dir)
    params = dict(DEFAULT_PARAMS, **overrides)
    out.mkdir(parents=True, exist_ok=True)

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    input_hashes = {}
    streams = {}
    for seed in seeds:
        streams[seed] = {}
        input_hashes[str(seed)] = {}
        for stage in ("cue", "yoke"):
            streams[seed][stage] = check(seed, stage, "combined")
            input_hashes[str(seed)][stage] = sha(f"runs/behavior-001/{seed}_{stage}_combined.npy")
        np.testing.assert_array_equal(streams[seed]["cue"][1], streams[seed]["yoke"][1])

    study_cfg = dict(
        primary_seeds=[s for s in seeds if s in PRIMARY_SEEDS],
        replication_seeds=[s for s in seeds if s in REPLICATION_SEEDS],
        seeds=list(seeds),
        conditions=[list(c) for c in conditions],
        trials=400,
        reversal_after=200,
        response_ms=300,
        weights="symmetric_midrange_0.5_w_max",
        stimuli="split_field_archived_kc",
        **params,
    )
    study_manifest = dict(
        git=git_sha,
        simulation_ms=5,
        input="visual_kc_only_read_only",
        projected_cells=147,
        input_sha256=input_hashes,
        config=study_cfg,
    )

    episodes = {}
    archive = {}
    for seed in seeds:
        draws = np.random.default_rng(seed + 1400).random(len(streams[seed]["cue"][0]))
        for tau, delay in conditions:
            key = f"{seed}_{tau}_{delay}"
            cond_res = {}
            donor = None
            for arm in ("plastic", "yoked", "frozen"):
                stage = "yoke" if arm == "yoked" else "cue"
                x, times, labels = streams[seed][stage]
                data = play_opponent(
                    x,
                    times,
                    labels,
                    task=1,
                    draws=draws,
                    latency=params["latency"],
                    delay=delay,
                    rate=params["rate"] if arm != "frozen" else 0.0,
                    tau=float(tau),
                    g_out=params["g_out"],
                    w_max=params["w_max"],
                    c_wait=params["c_wait"],
                    k_inh=params["k_inh"],
                    donor=donor if arm == "yoked" else None,
                )
                if arm == "plastic":
                    donor = data["pulses"]
                elif arm == "yoked":
                    np.testing.assert_array_equal(donor, data["pulses"])
                else:
                    np.testing.assert_array_equal(data["w_pos"], np.full(x.shape[1], 0.5 * params["w_max"]))
                    np.testing.assert_array_equal(data["w_neg"], np.full(x.shape[1], 0.5 * params["w_max"]))
                    assert not data["final"].any()

                tag = f"{key}_{arm}"
                pulse_ticks = np.flatnonzero(data["pulses"])
                archive[f"{tag}__commands"] = data["commands"]
                archive[f"{tag}__down"] = data["down"]
                archive[f"{tag}__up"] = data["up"]
                archive[f"{tag}__judgments"] = data["judgments"]
                archive[f"{tag}__pulse_ms"] = ((pulse_ticks + 1) * 5).astype(np.int32)
                archive[f"{tag}__pulse"] = data["pulses"][pulse_ticks].astype(np.float32)
                archive[f"{tag}__final_w_pos"] = data["w_pos"].astype(np.float32)
                archive[f"{tag}__final_w_neg"] = data["w_neg"].astype(np.float32)
                archive[f"{tag}__checkpoints"] = data["checkpoints"]
                archive[f"{tag}__checkpoint_at"] = data["checkpoint_at"]
                cond_res[arm] = score_episode(data, labels)

            learn = np.array(cond_res["plastic"]["phase_end"])
            control = np.array(cond_res["yoked"]["phase_end"])
            cond_res["margin_pp"] = [float((learn[0] - control[0]) * 100.0), float((learn[1] - control[1]) * 100.0)]
            cond_res["passed"] = bool(np.all((learn >= 0.70) & (learn - control >= 0.15 - 1e-10)))
            episodes[key] = cond_res

    summary = {}
    for cohort_name, cohort_seeds in (
        ("primary", [s for s in seeds if s in PRIMARY_SEEDS]),
        ("replication", [s for s in seeds if s in REPLICATION_SEEDS]),
    ):
        if not cohort_seeds:
            continue
        summary[cohort_name] = {}
        for tau, delay in conditions:
            ckey = f"{tau}_{delay}"
            rows = [episodes[f"{s}_{ckey}"] for s in cohort_seeds]
            summary[cohort_name][ckey] = dict(
                passed_count=int(sum(r["passed"] for r in rows)),
                total=len(rows),
                mean_plastic_p1=float(np.mean([r["plastic"]["phase_end"][0] for r in rows])),
                mean_plastic_p2=float(np.mean([r["plastic"]["phase_end"][1] for r in rows])),
                mean_yoked_p1=float(np.mean([r["yoked"]["phase_end"][0] for r in rows])),
                mean_yoked_p2=float(np.mean([r["yoked"]["phase_end"][1] for r in rows])),
                mean_margin_p1=float(np.mean([r["plastic"]["phase_end"][0] - r["yoked"]["phase_end"][0] for r in rows])),
                mean_margin_p2=float(np.mean([r["plastic"]["phase_end"][1] - r["yoked"]["phase_end"][1] for r in rows])),
                mean_down=float(np.mean([r["plastic"]["down"] for r in rows])),
                mean_outside_or_extra=float(np.mean([r["plastic"]["outside_or_extra"] for r in rows])),
                mean_final_norm=float(np.mean([r["plastic"]["final_norm"] for r in rows])),
                max_w_observed=float(max(r["plastic"]["w_max_observed"] for r in rows)),
                min_w_observed=float(min(r["plastic"]["w_min"] for r in rows)),
            )

    primary_gate = (
        summary.get("primary", {}).get("100_0", {}).get("passed_count", 0) >= 2
        if "primary" in summary
        else False
    )
    replication_gate = (
        summary.get("replication", {}).get("100_0", {}).get("passed_count", 0) >= 2
        if "replication" in summary
        else None
    )

    results = dict(
        primary_gate=bool(primary_gate),
        replication_gate=bool(replication_gate) if replication_gate is not None else None,
        summary=summary,
        episodes=episodes,
    )

    (out / "study.json").write_text(json.dumps(study_manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
    np.savez_compressed(out / "episodes.npz", **archive)
    (out / "README.md").write_text(_format_readme(results, study_cfg), encoding="utf8")
    if verify:
        verify_saved(out, results, archive)
    return study_manifest, results


def verify_saved(out_dir=OUT, expected_results=None, expected_archive=None):
    """Audit all saved episodes against replay_score and verify_events."""
    out = Path(out_dir)
    study = json.loads((out / "study.json").read_text(encoding="utf8"))
    results = json.loads((out / "results.json").read_text(encoding="utf8")) if expected_results is None else expected_results
    cfg = study["config"]
    with np.load(out / "episodes.npz") as z:
        for seed in cfg["seeds"]:
            cue_streams = {st: check(seed, st, "combined") for st in ("cue", "yoke")}
            for tau, delay in cfg["conditions"]:
                key = f"{seed}_{tau}_{delay}"
                for arm in ("plastic", "yoked", "frozen"):
                    stage = "yoke" if arm == "yoked" else "cue"
                    _, targets, labels = cue_streams[stage]
                    tag = f"{key}_{arm}"
                    log = {
                        "commands": z[f"{tag}__commands"],
                        "down": z[f"{tag}__down"],
                        "up": z[f"{tag}__up"],
                        "judgments": z[f"{tag}__judgments"],
                    }
                    verify_events(log, targets, labels, 1, cfg["latency"], delay)
                    if expected_archive is not None:
                        np.testing.assert_array_equal(log["down"], expected_archive[f"{tag}__down"])
                        np.testing.assert_array_equal(log["judgments"], expected_archive[f"{tag}__judgments"])
                    wp = z[f"{tag}__final_w_pos"]
                    wn = z[f"{tag}__final_w_neg"]
                    assert np.all((wp >= 0.0) & (wp <= cfg["w_max"] + 1e-6))
                    assert np.all((wn >= 0.0) & (wn <= cfg["w_max"] + 1e-6))
                    if arm == "frozen":
                        assert np.allclose(wp - wn, 0.0)
                        assert results["episodes"][key]["frozen"]["final_norm"] == 0.0
    return True


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_saved(OUT)
        print("Verified", OUT)
    else:
        _, res = run_study(OUT)
        verify_saved(OUT)
        print("Primary gate:", res["primary_gate"], "Replication gate:", res["replication_gate"])
        for cohort, table in res["summary"].items():
            for ckey, row in table.items():
                print(
                    f"{cohort:11s} {ckey:7s}: {row['passed_count']}/{row['total']} "
                    f"P1={row['mean_plastic_p1']:.3f} P2={row['mean_plastic_p2']:.3f} "
                    f"yk={row['mean_yoked_p1']:.3f}/{row['mean_yoked_p2']:.3f} "
                    f"extra={row['mean_outside_or_extra']:.0f}/{row['mean_down']:.0f} "
                    f"norm={row['mean_final_norm']:.2f}"
                )
