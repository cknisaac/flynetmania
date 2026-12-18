"""Opponent and feedback controls, with no simultaneous PAM assumption."""
from pathlib import Path
import sys
import numpy as np
from .pulse import record, checkpoint, config, sources
from .olfactory import OUT as FIRST, CLOCKS
from .anatomy import digest
from .tonic import TAU
from .continuation import future

OUT = Path("results/opponent-001")
GAINS = (1., .5, .125)


def feedback(inputs, eta, closed):
    v = np.zeros(inputs.shape[:-1])
    path = [v]
    for u in np.moveaxis(inputs,-1,0):
        v = v + eta*(u-v if closed else u)
        path.append(v)
    return np.stack(path,axis=-1)


def assess(values):
    return dict(positive=int((values>0).sum()),total=values.size,
                low=float(values.min()),high=float(values.max()))


def study(verify=False):
    _,rates,sha = sources()
    ends = np.array([rates.min(),rates.max()])
    checkpoint(OUT,dict(config(sha),design=digest(Path("research/OPPONENT.md")),
               gains=list(GAINS),inputs=digest(FIRST/"states.npz"),
               path_axes=["donor","comparator","initial_and_eight_updates"]),verify)
    with np.load(FIRST/"states.npz") as z:
        rest = z["rest"][:,0,6].reshape(20,8)
        stim = {key:z[key][...,6:].mean(0) for key in CLOCKS}
        loads = z["loads"]
    diff = rest[:,None,:]-rest[None,:,:]
    pairs = rest.ravel()[:,None]-rest.ravel()[None,:]
    arrays = dict(all_rest_pairs=pairs)
    result = dict(unmatched=assess(pairs),matched_max=float(abs(pairs.diagonal()).max()))
    for k,(cohort,onset,n) in CLOCKS.items():
        span = (10000 if cohort=="shock" else 15000)-onset-5000
        trace = -np.expm1(-5/TAU)*np.exp(-span*.001/TAU)
        # Identical cue under continuous steady release until the common switch.
        control = np.zeros_like(stim[k])
        control[:,1:] = trace*(future([],0,ends)[:,None]-loads[None,:])
        shared = stim[k]-control
        # Equal future acts on identical residual cue traces.
        np.testing.assert_allclose(shared, np.broadcast_to(shared[:,:1],shared.shape),atol=1e-9)
        arrays[k+"_shared"] = shared
        sign = 1 if cohort=="sucrose" else -1
        arrays[k+"_independent"] = stim[k][...,None]-rest.ravel()
        result[k] = dict(shared=assess(sign*shared),independent=assess(sign*arrays[k+"_independent"]))
    for seq, values, comparator in (("forward",diff,rest),("reverse",diff[...,::-1],rest[:,::-1])):
        for closed in (False,True):
            for eta in GAINS:
                name = f"{seq}_{int(closed)}_{eta}"
                path = feedback(values,eta,closed)
                arrays[name] = path
                np.testing.assert_array_equal(path[np.arange(20),np.arange(20)],0.)
                last = path[...,-1]
                # Cycle back to the first trial for a ninth no-event control.
                null = (1-eta*closed)*last + eta*values[...,0]
                arrays[name+"_null"] = null
                report = {}
                magnitude = []
                for k in CLOCKS:
                    u = stim[k][:,0,None,None]-comparator[None,None,:,0]
                    response = (1-eta*closed)*last + eta*u
                    arrays[name+"_"+k] = response
                    sign = 1 if k.startswith("sucrose") else -1
                    report[k] = assess(sign*response)
                    if sign<0:
                        magnitude.append(abs(response).mean())
                report["max_rest"] = float(abs(null).max())
                report["reference"] = float(np.mean(magnitude))
                report["drift"] = bool(report["max_rest"]<=.05*report["reference"])
                report["direction"] = all(report[k]["low"]>0 for k in CLOCKS)
                result[name] = report
    record(OUT,arrays,result,verify)


if __name__=="__main__":
    study("--verify" in sys.argv)
