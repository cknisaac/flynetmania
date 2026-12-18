"""Finite olfactory pulse and analytic release-rate switch."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

from .anatomy import digest, save
from .clearance_study import sources
from .tonic import TAU, LAMBDA, constant, recovery

OUT = Path("results/pulse-001")
T = 5.
WAIT = 300.


def exact(start, end, duration=T):
    p = -np.expm1(-duration / TAU)
    b = start / LAMBDA
    offset = TAU * np.stack([b*p, b*(p - duration / TAU * (1 - p))])
    filtered = p * TAU * (start-end) / (LAMBDA + 1/TAU)
    instant = p * TAU * (start-end) / LAMBDA
    return offset, filtered, instant


def integrate(rates, instant=False):
    # All pairs as parallel independent ODEs. State order c, m, p, F, W.
    start, end = np.meshgrid(rates, rates, indexing="ij")
    y = np.zeros((5, *start.shape))
    y[:2] = start/LAMBDA
    def phase(state, seconds, x, rate):
        def rhs(t, flat):
            c, m, p, f, w = flat.reshape(state.shape)
            return np.stack([rate-LAMBDA*c, (c-m)/TAU, (x-p)/TAU,
                             x*m-c*p, (f-w)/TAU]).ravel()
        s = solve_ivp(rhs, [0, seconds], state.ravel(), method="DOP853", rtol=1e-11, atol=1e-13)
        assert s.success
        return s.y[:, -1].reshape(state.shape)
    middle = phase(y, T, 1., start)
    if instant:
        middle[0] = end/LAMBDA
    return middle[3:], phase(middle, WAIT, 0., end)[3:]


def checkpoint(out, cfg, verify):
    if not verify and not (out/"study.json").exists():
        out.mkdir(exist_ok=False)
        save(out / "study.json", cfg)
    assert cfg == json.loads((out/"study.json").read_text())


def record(out, arrays, summary, verify):
    if not verify:
        with (out/"states.npz").open("xb") as f:
            np.savez_compressed(f, **arrays)
        save(out/"summary.json", summary)
    with np.load(out/"states.npz") as z:
        assert arrays.keys() == set(z.files)
        for k, v in arrays.items():
            np.testing.assert_allclose(z[k], v, atol=1e-10, rtol=1e-10)
    def check(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for key in x:
                check(x[key],y[key])
        else:
            np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-10)
    check(summary,json.loads((out/"summary.json").read_text()))
    print(summary)


def config(sha):
    return dict(events=sha, protocol=digest(Path("research/OLFACTORY.md")), cue_s=T,
                tau_s=TAU, uptake_per_s=LAMBDA, wait_s=WAIT, initial_change=0, keys=None, judgments=None)


def run(verify=False):
    _, rates, sha = sources()
    checkpoint(OUT, dict(config(sha), rates=rates.tolist(), axes=["initial_fly","final_fly"]), verify)
    start,end = np.meshgrid(rates, rates, indexing="ij")
    offset, filtered, instant = exact(start,end)
    arrays = dict(offset=offset, filtered=filtered, instant=instant)
    fixed = constant(np.ones((1000,1)), 1000, rates)
    np.testing.assert_allclose(fixed[...,0].T, offset[:,:,0],atol=1e-11)
    final,_ = recovery(fixed[:,None],1-np.exp(-T/TAU),start/LAMBDA,end,WAIT)
    np.testing.assert_allclose(final[...,1,0],filtered,atol=1e-11)
    errors=[]
    for label,target in (("filtered", filtered), ("instant", instant)):
        at, late = integrate(rates, label=="instant")
        np.testing.assert_allclose(at,offset,atol=1e-9,rtol=0)
        np.testing.assert_allclose(late,np.stack([target,target]),atol=1e-9,rtol=0)
        errors.append(float(np.abs(late-target).max()))
        arrays[label+"_ode"] = late
    record(OUT, arrays, dict(offset_range=[offset[1].min(),offset[1].max()],
           filtered_limit=[filtered.min(),filtered.max()],instant_limit=[instant.min(),instant.max()],
           signs=[int((filtered<0).sum()),int((filtered==0).sum()),int((filtered>0).sum())],
           max_ode_errors=errors),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
