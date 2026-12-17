"""Test constant drive, no-outcome recordings and a post-record quiet interval."""
import json
from pathlib import Path
import sys
import numpy as np

from .anatomy import digest, save
from .clearance import run
from .clearance_study import (sources, config, anatomy, evaluate, CLOCKS, DELAYS,
                              OUT as SOURCE, VIS, load, MIXES, SPEEDS)
from .specificity import OUT as PREVIOUS
from .tonic import constant, filters, final_drive, recovery

OUT = Path("results/tonic-001")
PRIOR = PREVIOUS / "recorded"
WAIT = 300


def rest_trials(g):
    trials, rates = [], []
    for fly in range(1, 21):
        block = g["PPL103", "rest", fly]
        assert sorted(block) == list(range(1, 9))
        trials.append([block[i] for i in range(1, 9)])
        sizes = np.array([len(t) for t in trials[-1]])
        rates.append((sizes.sum() - sizes) / 35.)
    return trials, np.stack(rates)


def spontaneous(x, trials, rates):
    result = []
    for block, hz in zip(trials, rates, strict=True):
        values = []
        for events, prior in zip(block, hz, strict=True):
            pair = run(x, events, 0, prior, 5000)[0]
            c = final_drive(events, 5000, prior)
            late, limit = recovery(pair[1], filters(x, 1000)[0], c, prior, WAIT)
            np.testing.assert_allclose(late[1], limit, atol=1e-12, rtol=0)
            values.append(np.stack([*pair, late]))
        result.append(values)
    return np.stack(result)


def restart(delta, states, key, g, rates, all_rates):
    cohort, onset, n = CLOCKS[key]
    end = 10000 if cohort == "shock" else 15000
    c = np.stack([final_drive(g["PPL103", cohort, i + 1][1], end, rates) for i in range(n)])
    retained = []
    background = []
    for j, alignment in enumerate(DELAYS):
        elapsed = end - (onset - alignment)
        assert elapsed % 5 == 0
        frames = elapsed // 5
        p = filters(delta, frames)[0]
        terminal = states[:, :, j, 1]
        after, limit = recovery(terminal, p, c, rates, WAIT)
        np.testing.assert_allclose(after[:, :, 1], limit, atol=1e-12, rtol=0)
        retained.append(after)
        tonic = constant(delta, frames, all_rates)
        b = final_drive([], 0, all_rates)
        quiet, _ = recovery(tonic, p, b, all_rates, WAIT)
        np.testing.assert_allclose(quiet, 0, atol=1e-12, rtol=0)
        background.append(np.stack([constant(delta, 400, all_rates), tonic, quiet], axis=1))
    return np.stack(retained, axis=2), np.stack(background, axis=1)


def mean_change(w, delta, counts):
    return (w[..., 1, :] * delta[:400].mean(axis=0)) @ counts.T


def verify_inputs():
    meta = json.loads((PRIOR / "study.json").read_text())
    for k, v in meta["archives"].items():
        assert digest(SOURCE / k) == v
    assert digest(SOURCE / "study.json") == meta["config"]
    g, rates, expected = sources()
    slots, counts = anatomy()
    cfg = config(slots, counts, rates, expected)
    original = json.loads((SOURCE / "study.json").read_text())
    assert all(original[k] == v for k, v in cfg.items())
    return g, rates, slots, counts, cfg


def study(out=OUT, verify=False):
    g, rates, slots, counts, cfg = verify_inputs()
    trials, loo = rest_trials(g)
    hz = np.array(cfg["rate_hz"])
    endpoints = [int(rates.argmin()), int(rates.argmax())]
    np.testing.assert_array_equal(hz[1:], rates[endpoints])
    cfg.update(rest_rates=rates.tolist(), other_seven_hz=loo.tolist(), wait_s=WAIT,
               source_archive_index=digest(PRIOR / "study.json"),
               original_means=digest(PRIOR / "summary.json"),
               protocol=digest(Path("research/TONIC.md")),
               axes=dict(rest="fly trial checkpoint state slot", tonic="fly alignment checkpoint state slot",
                         recorded="recording rate alignment checkpoint state slot"),
               checkpoints=["two_seconds", "record_end", "five_minutes_after_end"])
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "study.json", cfg)
    assert json.loads((out / "study.json").read_text()) == cfg
    previous = json.loads((PRIOR / "summary.json").read_text())
    blank = load(VIS, 0)
    controls = {}
    report = {}
    for mix in MIXES:
        y = blank[str(mix)][:, slots].astype(float)
        controls[mix] = spontaneous(y, trials, loo)
    for speed in SPEEDS[1:]:
        inputs = load(VIS, speed)
        for mix in MIXES:
            x = inputs[str(mix)][:, slots].astype(float)
            delta = x - blank[str(mix)][:, slots]
            rest = spontaneous(x, trials, loo) - controls[mix]
            means = mean_change(rest, delta, counts)
            arrays = dict(rest=rest, rest_mean=means)
            name = f"{speed}_{mix}"
            report[name] = dict(rest_fly_means=means.mean(1).tolist())
            for key in CLOCKS:
                with np.load(SOURCE / f"{name}_{key}.npz") as a, np.load(SOURCE / f"0_{mix}_{key}.npz") as b:
                    changes = a["changes"] - b["changes"]
                after, tonic = restart(delta, changes, key, g, hz, rates)
                full = np.concatenate([changes, after[:, :, :, None]], axis=3)
                raw = mean_change(full, delta, counts)
                steady = mean_change(tonic, delta, counts)
                arrays.update({key + "_retained": after, key + "_tonic": tonic,
                               key + "_recorded_mean": raw, key + "_tonic_mean": steady})
                sign = 1 if key.startswith("sucrose") else -1
                for p, checkpoint in enumerate(cfg["checkpoints"][:2]):
                    for cell in range(2):
                        old = previous[f"{key}_{checkpoint}_{name}_{cell}"]
                        np.testing.assert_allclose(sign * raw.mean(0)[:, :, p, cell], old["means"],
                                                   rtol=1e-10, atol=1e-11)
                for cell in range(2):
                    drives = (after[..., 1, :] * counts[cell]) @ delta[:400].T
                    report[name][f"{key}_{cell}"] = evaluate(sign * drives)
            path = out / f"{name}.npz"
            if not verify:
                with path.open("xb") as f:
                    np.savez_compressed(f, **arrays)
            with np.load(path) as saved:
                assert set(saved.files) == set(arrays)
                for k, v in arrays.items():
                    np.testing.assert_allclose(saved[k], v, rtol=1e-10, atol=1e-11)
            print(name, flush=True)
    if not verify:
        save(out / "summary.json", report)
    saved = json.loads((out / "summary.json").read_text())
    assert saved.keys() == report.keys()
    for name, row in report.items():
        assert row.keys() == saved[name].keys()
        for k, v in row.items():
            if k == "rest_fly_means":
                np.testing.assert_allclose(v, saved[name][k], atol=1e-11, rtol=1e-10)
            else:
                assert v.keys() == saved[name][k].keys()
                for field in v:
                    np.testing.assert_allclose(v[field], saved[name][k][field], atol=1e-11, rtol=1e-10)


if __name__ == "__main__":
    study(verify="--verify" in sys.argv)
