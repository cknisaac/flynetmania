"""Test the sign and timing of cohort mean responses under different future activity."""
import json
from pathlib import Path
import sys
import numpy as np

from .tonic_study import (OUT as OLD, SOURCE, CLOCKS, DELAYS, MIXES, SPEEDS, VIS, load,
                          digest, save, verify_inputs, rest_trials, filters, final_drive)
from .continuation import criteria, limits, future

OUT = OLD / "continuation"


def compare_cases(curves):
    sign, order, passes, times = criteria(curves)
    def assess(part):
        return dict(sign=bool(sign[:, part].all()), order=bool(order[:, part].all()),
                    invariant=bool(passes[part].all() and (times[:, part] == times[0, part.start]).all()),
                    sign_count=int(sign[:, part].all(0).sum()),
                    timing_and_sign_count=int(passes[part].sum()))
    return dict(corners=assess(slice(0, 2)), trials=assess(slice(2, 162)),
                donors=assess(slice(162, 182)))


def study(out=OUT, verify=False):
    g, all_rates, slots, counts, cfg = verify_inputs()
    blocks, loo = rest_trials(g)
    rates = np.array(cfg["rate_hz"][1:])
    trial_load = np.array([[future(ev, 5., rate) for ev, rate in zip(block, priors, strict=True)]
                           for block, priors in zip(blocks, loo, strict=True)])
    scenarios = np.r_[future([], 0., rates), trial_load.ravel(), trial_load.mean(1)]
    description = dict(protocol=digest(Path("research/RECOVERY.md")), original=digest(OLD / "study.json"),
                       recordings=cfg["events"], initial=rates.tolist(), scenarios=scenarios.tolist(),
                       order=["two constant endpoints", "twenty sets of eight trials", "twenty donor means"],
                       axes=["initial", "future", "alignment", "slot"], keys=None, judgments=None)
    if not verify:
        out.mkdir(exist_ok=False)
        save(out / "study.json", description)
    assert json.loads((out / "study.json").read_text()) == description
    blank = load(VIS, 0)
    report = {}
    for speed in SPEEDS[1:]:
        visual = load(VIS, speed)
        for mix in MIXES:
            name = f"{speed}_{mix}"
            delta = visual[str(mix)][:, slots].astype(float) - blank[str(mix)][:, slots]
            archive = {}
            for clock, (group, onset, n) in CLOCKS.items():
                end = 10000 if group == "shock" else 15000
                c = np.mean([final_drive(g["PPL103", group, i+1][1], end, rates) for i in range(n)], 0)
                pre = np.stack([filters(delta, (end-onset+ms)//5)[0] for ms in DELAYS])
                with np.load(SOURCE / f"{name}_{clock}.npz") as a, np.load(SOURCE / f"0_{mix}_{clock}.npz") as b:
                    fast = (a["changes"] - b["changes"])[:, 1:, :, 1, 0].mean(0)
                w = limits(fast, pre, c, scenarios)
                with np.load(OLD / f"{name}.npz") as old:
                    np.testing.assert_allclose(w[[0,1], [0,1]], old[clock+"_retained"][:, 1:, :, 1].mean(0),
                                               atol=1e-11, rtol=0)
                np.testing.assert_allclose(w[:, 2:162].reshape(2,20,8,3,-1).mean(2), w[:, 162:], atol=1e-12)
                archive.update({clock+"_fast": fast, clock+"_pre": pre, clock+"_drive": c})
                for j, contacts in enumerate(counts):
                    raw = (w * contacts) @ delta[:400].T
                    signed = raw * (1 if group == "sucrose" else -1)
                    label = f"{clock}_{j}"
                    archive[label+"_means"] = raw.mean(-1)
                    archive[label+"_times"] = criteria(signed)[3]
                    report[f"{label}_{name}"] = compare_cases(signed)
            path = out / f"{name}.npz"
            if not verify:
                with path.open("xb") as f:
                    np.savez_compressed(f, **archive)
            with np.load(path) as saved:
                assert set(saved.files) == set(archive)
                for k, v in archive.items():
                    np.testing.assert_allclose(v, saved[k], atol=1e-11, rtol=1e-10)
    if not verify:
        save(out / "summary.json", report)
    assert json.loads((out / "summary.json").read_text()) == report
    for clock in CLOCKS:
        for condition in ("corners", "trials", "donors"):
            subset = [v[condition] for k,v in report.items() if k.startswith(clock)]
            assert len(subset) == 18
            print(clock, condition, {k: sum(r[k] for r in subset) for k in subset[0]})


if __name__ == "__main__":
    study(verify="--verify" in sys.argv)
