"""Open-loop stimulation-time sensitivity with simultaneous visual KC inputs."""
import math
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
from numba import njit
from .visual_input import SPEEDS, MIXES, OUT, load, DUR
from .anatomy import save,digest,REPORT
from .pairing import setup
from .transfer import crossing, envelope
from .plasticity import TAU, MAX, advance, series

ONSETS = np.arange(100,301)
DT = .005
INITIAL = {"middle":MAX/2,"ceiling":MAX}


def diagnostics():
    ratios=[]
    for scale in (1.,.1,.01,.001):
        final=[]
        for lag in (500,6000):
            x,d,_=envelope([lag])
            hist,resp,fast,*_=series(x*scale,d*scale,np.ones((1,1)),np.ones((1,1),bool),
                                    DT,False,MAX/2)
            final.append(MAX/2-fast.item())
        ratios.append(final[1]/final[0])
    exact=math.exp(-5.5/TAU)
    np.testing.assert_allclose(ratios[-1],exact,atol=1e-8)
    c,_,_=setup()
    minimum=[]
    for row in c:
        cumulative=np.sort(row)[::-1].cumsum()
        minimum.append(next((i for i,n in enumerate(cumulative,1) if crossing(n) is not None),None))
    return dict(scale=[1.,.1,.01,.001],ratios=ratios,small_signal=exact,
                minimum_KCs=minimum)


def inputs():
    waves=np.zeros((len(ONSETS),DUR))
    for row,start in zip(waves,ONSETS):
        for k in range(5):
            row[start+24*k:start+24*k+20]=1.
    return waves


@njit(cache=True)
def sweep(x,waves,initial):
    # Only connected, eligible inputs for this compartment. No movie labels.
    n=x.shape[1]
    mask=np.ones((1,n),np.bool_)
    endpoints=np.zeros((len(waves),2,n))
    for i in range(len(waves)):
        w=np.full((1,n),initial)
        fast=w.copy()
        pre=np.zeros(n)
        mod=np.zeros(1)
        for t in range(len(x)):
            advance(x[t],waves[i,t:t+1],pre,mod,fast,w,mask,DT,False)
        endpoints[i,0]=w[0]
        endpoints[i,1]=fast[0]
    return endpoints


def response(x,waves,initial,contacts,eligible):
    kc=np.ascontiguousarray(x[:,eligible],dtype=float)
    state=sweep(kc,waves,initial)
    counts=contacts[eligible]
    loss=initial-state[:,0]
    delta=(loss*counts)@kc[:400].T
    # Ineligible anatomical contacts retain their original transmission.
    total=x[:400].astype(float)@contacts*initial
    upper=(contacts.sum()*initial-loss@counts)/MAX
    control=series(kc,waves[100,:,None],counts[None,:],np.ones((1,len(counts)),bool),
                   DT,False,initial)
    np.testing.assert_allclose(control[0][-1,0],state[100,0],atol=1e-14)
    np.testing.assert_allclose(control[2][0],state[100,1],atol=1e-14)
    assert np.all(state>=0) and np.all(state<=MAX+1e-12)
    return dict(states=state,before=total,delta=delta,upper=upper,
                history=control[0][:,0],training_drive=control[1][:,0])


def summary(raw,control):
    effect=raw["delta"]-control["delta"]
    peak=effect.argmax(1)
    eligible=(effect.max(1)>0)&(np.sum(effect==effect.max(1)[:,None],axis=1)==1)
    times=np.where(eligible,5*(peak+1),-1)
    probes=times[[80,100,120]]
    ordered=bool(probes[0]>0 and np.all(np.diff(probes)>0))
    return dict(times_ms=times.tolist(),ordered=ordered,probes_ms=probes.tolist(),
        amplitudes=effect.max(1).tolist(),positive_unique=int(eligible.sum()),
        peak_unadjusted=float(raw["delta"].max()),peak_control=float(control["delta"].max()),
        voltage_bound_crossed=int(sum(crossing(v) is not None for v in raw["upper"])))


def run(out,verify=False):
    counts,masks,types=setup()
    j,=np.flatnonzero(types=="MBON05")
    mask=masks[j]
    waves=inputs()
    protocol=dict(dt=DT,onsets_ms=(5*ONSETS).tolist(),
            initial=INITIAL,output=int(j),slots=np.flatnonzero(mask).tolist(),
            circuit=digest(REPORT/"circuit.npz"),inputs=digest(out/"inputs.json"),
            practice="independent DAN stimulation",keys=None,judgments=None)
    if not verify:
        save(out/"study.json",dict(git=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(),**protocol))
    cfg=json.loads((out/"study.json").read_text())
    assert {k:cfg[k] for k in protocol}==protocol
    base={}
    report=dict(diagnosis=diagnostics(),streams={})
    for speed in SPEEDS:
        data=load(out,speed)
        for mix in MIXES:
            x=data[str(mix)]
            for level,initial in INITIAL.items():
                name=f"{speed}_{mix}_{level}"
                result=response(x,waves,initial,counts[j],mask)
                if speed==0:
                    base[mix,level]=result
                else:
                    rec=summary(result,base[mix,level])
                    report["streams"][name]=rec
                    print(name,rec["probes_ms"],rec["ordered"],rec["voltage_bound_crossed"],flush=True)
                file=out/f"{name}.npz"
                if not verify:
                    with file.open("xb") as f:
                        np.savez_compressed(f,**result)
                with np.load(file) as f:
                    for k,v in result.items():
                        np.testing.assert_allclose(f[k],v,atol=1e-12,rtol=1e-10)
    report["passed"]=all(r["ordered"] for r in report["streams"].values())
    if not verify:
        save(out/"summary.json",report)
    else:
        saved=json.loads((out/"summary.json").read_text())
        assert saved["passed"]==report["passed"]
        assert saved["diagnosis"]["minimum_KCs"]==report["diagnosis"]["minimum_KCs"]
        for key in ("scale","ratios","small_signal"):
            np.testing.assert_allclose(saved["diagnosis"][key],report["diagnosis"][key],atol=1e-11)
        for k,row in report["streams"].items():
            for m,v in row.items():
                np.testing.assert_allclose(saved["streams"][k][m],v,atol=1e-11)
    print(report["diagnosis"],"passed",report["passed"])


if __name__=="__main__":
    run(OUT if len(sys.argv)<2 or sys.argv[1]=="--verify" else Path(sys.argv[1]),"--verify" in sys.argv)
