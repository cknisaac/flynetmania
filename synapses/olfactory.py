"""Olfactory input screen on PPL103 recordings, before any game evaluation."""
from pathlib import Path
import json
import sys
import numpy as np

from .pulse import checkpoint, config, record, WAIT
from .clearance_study import sources, CLOCKS
from .physiology import STAGES, OUT as PHYS
from .tonic_study import rest_trials
from .tonic import TAU, LAMBDA, final_drive, recovery
from .clearance import run, DT
from .continuation import future

OUT = Path("results/olfactory-001")


def target(g):
    def effect(x):
        return (np.count_nonzero((x>=5000)&(x<10000))-np.count_nonzero(x<5000))/5
    result = []
    for i in range(1,13):
        contrast = np.array([effect(g["MBON12","CS+",i][stage]) -
                             effect(g["MBON12","CS-",i][stage]) for stage in STAGES])
        result.append(contrast-contrast[0])
    ref = json.loads((PHYS/"summary.json").read_text())["cue"]["MBON12"]
    np.testing.assert_allclose(result,[r["contrast"] for r in ref],atol=1e-12)
    return np.array(result)


def calibration(predictor, observed):
    x = np.asarray(predictor).ravel()
    def fit(y):
        return max(0., x.sum()*y.mean()/(x@x)) if x@x else 0.
    gain = fit(observed)
    predicted = gain*x
    loo = np.array([fit(np.delete(observed,i))*x for i in range(len(observed))])
    se = float(observed.std(ddof=1)/np.sqrt(len(observed)))
    return dict(mean=observed.mean(),se=se,gain=gain,predictions=predicted.tolist(),
                errors=(predicted-observed.mean()).tolist(),
                within_se=bool(np.all(abs(predicted-observed.mean())<=se)),
                loo_rmse=float(np.mean((loo-observed[:,None])**2)**.5),
                null_rmse=float(np.mean(observed**2)**.5))


def probe(events, start, end, rate, future_load):
    x = np.zeros((3000,1))
    x[:1000] = 1
    states,signal,path = run(x,events,start,rate,end,True)
    c = final_drive(events,end,rate)
    p = path[-1,2,0]
    np.testing.assert_allclose(c,signal[-1,0],atol=1e-9,rtol=0)
    offset = path[start+5000,:2,0]
    f,w = states[1,:,0]
    # With zero cue drive after the recording, later spikes act only through p.
    limit = f - p*(c/(LAMBDA+1/TAU)+future_load)
    matched, fixed = recovery(states[1],p,c,rate,WAIT)
    np.testing.assert_allclose(matched[:,0],fixed[0],atol=1e-10)
    # The 5 s additional trials have bounded positive drive. After 295 s the
    # residual of either exponential is below the error of the input data.
    return np.r_[offset, f,w,p,c,matched[1,0],limit]


def summarize(arrays):
    # Future columns are matched, low, high, then all 160 trial continuations.
    rest = arrays["rest"][:,0,6:]
    means = {k:arrays[k][...,6:].mean(0) for k in CLOCKS}
    signs = {k: int(np.sum(v>0 if k=="sucrose5" else v<0)) for k,v in means.items()}
    shocks = np.array([means[k][:,0] for k in ("shock4","shock5")])
    ref = float(abs(shocks.mean()))
    cal = calibration(shocks - rest[:,0].mean(),arrays["mbon"][:,2])
    drift = np.concatenate([rest.ravel(),arrays["rest"][:,1:,7:9].ravel()])
    same = rest[:,3:][np.arange(160)[:,None]//8 == np.arange(160)[None,:]//8]
    passes = bool(max(abs(drift))<=.05*ref and ref>0)
    direction = all(signs[k] == means[k].size for k in CLOCKS)
    return dict(fit=cal,reference=ref,rest_total=drift.size,rest_max=float(max(abs(drift))),
                same_fly_max=float(max(abs(same))),matched_rest_max=float(abs(rest[:,0]).max()),
                numerical_zero=int((abs(drift)<=1e-10).sum()),
                within_1_5_10_percent=[int((abs(drift)<=x*ref).sum()) for x in (.01,.05,.1)],
                matched_means={k:v[:,0].tolist() for k,v in means.items()},
                correct_sign=signs,per_clock=means["shock4"].size,
                drift_pass=passes,direction_pass=direction,
                promote=bool(passes and direction and cal["within_se"]))


def study(verify=False):
    g,rates,sha = sources()
    blocks,other = rest_trials(g)
    ends = [rates.min(),rates.max()]
    cfg = dict(config(sha),rest_hz=other.tolist(),limits=ends,clocks={k:list(v) for k,v in CLOCKS.items()},
               rows="fly then trial",columns=["offset_F","offset_W","end_F","end_W","end_p","end_c",
               "matched_300s","low_limit","high_limit","rest_001_to_160_limits"],
               start_rates=dict(rest=["other_seven","low","high"],stimulus=["low","high"]))
    checkpoint(OUT,cfg,verify)
    arrays = evaluate(g, blocks, other, ends)
    record(OUT,arrays,summarize(arrays),verify)


def evaluate(g, blocks, other, ends):
    trials = [t for block in blocks for t in block]
    load = np.r_[future([],0.,ends), [future(t,5.,r) for t,r in zip(trials,other.ravel(),strict=True)]]
    arrays = dict(mbon=target(g),loads=load)
    arrays["rest"] = np.array([[probe(t,0,5000,r,load) for r in [prior,*ends]]
                               for t,prior in zip(trials,other.ravel(),strict=True)])
    for k,(label,onset,n) in CLOCKS.items():
        end = 10000 if label=="shock" else 15000
        arrays[k] = np.array([[probe(g["PPL103",label,i+1][1],onset,end,r,load)
                               for r in ends] for i in range(n)])
    return arrays


if __name__=="__main__":
    study("--verify" in sys.argv)
