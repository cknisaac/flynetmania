"""Record fits, a temporal holdout, and step-size tests of the lateral switch."""
import json
import sys
import subprocess
from pathlib import Path
import numpy as np
import scipy
from .anatomy import save
from .lateral import (SHA, SEED, PENALTY, ON, OFF, FIT_HZ, RATES, CUTOFF, inputs,
                      fit, readings, simulate, stimulus, start_decay, effective, upper_bound)
from .visual_input import movie, SPEEDS

OUT=Path("results/lateral-001")
SOURCE_REF="f3c03787f52de8c743b6b5b80c76964b5c31bd0d"


def rms(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))


def evaluate(table,kd,wt):
    x=inputs()
    dynamics=kd["values"]
    gate=wt["values"]
    traces={}
    score={}
    for key,g,col in (("WT",gate,0),("KD",None,2)):
        y=simulate(stimulus(len(table)),x,FIT_HZ,dynamics,g)
        traces[key]=y
        mean=y.mean(1)
        truth=table[:,col]
        score[key]=dict(early=rms(mean[:CUTOFF],truth[:CUTOFF]),
                        late=rms(mean[CUTOFF:],truth[CUTOFF:]))
    score["late_without_inhibition"]=rms(traces["KD"][CUTOFF:].mean(1),table[CUTOFF:,0])
    score["benefit"]=score["WT"]["late"]<score["late_without_inhibition"]
    score["fastest_escape_s"]=upper_bound(dynamics,gate)
    score["reported_difference"]=np.subtract(np.array(gate)[[0,2,3]],[1.005,1.282,.168]).tolist()
    # Compare transients at common 100 ms boundaries for a fixed 5 s physical step.
    # The source fit includes the offset bin. Use half-open duration for rate comparisons.
    series={}
    scale=x[x>0]
    for hz in RATES:
        t=np.arange(16*hz+1)/hz
        wave=((t>=ON)&(t<OFF)).astype(float)
        for label,shift in (("corrected",True),("naive",False)):
            response=simulate(wave,x,hz,dynamics,gate,correct=shift)
            sampled=response[::hz//10]
            traces[f"{label}_{hz}"]=sampled
            series[f"{label}_{hz}"]=dict(midpoint=effective(gate,hz,shift),
                weak_peak=float(response[:,scale<.5].mean(1).max()),
                strong_peak=float(response[:,scale>=.5].mean(1).max()))
    for k,stats in series.items():
        stats["rms_to_1000"]=rms(traces[k],traces["corrected_1000"])
    score["rates"]=series
    return score,traces


def run(out=OUT,verify=False,refit=False):
    config=dict(revision=SOURCE_REF,source_sha256=SHA,seed=SEED,penalty=PENALTY,
                onset_s=ON,offset_s=OFF,fit_hz=FIT_HZ,train_samples=CUTOFF,rates=list(RATES),
                initial_state=0,keys=None,judgments=None)
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"study.json",dict(config,numpy=np.__version__,scipy=scipy.__version__,
             git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    stored=json.loads((out/"study.json").read_text())
    assert all(v==stored[k] for k,v in config.items())
    table=readings()
    result={"display":{}}
    for speed in SPEEDS[1:]:
        _,ids=movie(speed)
        result["display"][str(speed)]=dict(visible_ms=int((ids!=0).sum()*5),
                                         to_center_ms=int((199-np.flatnonzero(ids)[0])*5))
    # Keep the prospective fit first, including initialization independent of the tail.
    for name in ("holdout","source"):
        path=out/f"{name}.json"
        archive=out/f"{name}.npz"
        if not verify or refit:
            initial=1.5 if name=="holdout" else start_decay(table)
            kd,wt=fit(table[:CUTOFF].copy(),initial)
        if verify:
            record=json.loads(path.read_text())
            if refit:
                for x,label in ((kd,"kd"),(wt,"wt")):
                    assert x["success"]==record[label]["success"]
                    np.testing.assert_allclose(x["values"],record[label]["values"],rtol=1e-4,atol=1e-6)
            kd,wt=record["kd"],record["wt"]
        stats,traces=evaluate(table,kd,wt)
        if not verify:
            save(path,dict(kd=kd,wt=wt))
            with archive.open("xb") as f:
                np.savez_compressed(f,**traces)
        with np.load(archive) as z:
            assert sorted(z.files)==sorted(traces)
            for k,v in traces.items():
                np.testing.assert_allclose(z[k],v,atol=1e-11,rtol=1e-9)
        result[name]=stats
        print(name,kd,wt,flush=True)
        print({k:v for k,v in stats.items() if k!="rates"},flush=True)
    path=out/"summary.json"
    if not verify:
        save(path,result)
    def check(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a:
                check(a[key],b[key])
        elif a is None:
            assert b is None
        else:
            np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-9)
    check(result,json.loads(path.read_text()))


if __name__=="__main__":
    run(verify="--verify" in sys.argv or "--refit" in sys.argv,refit="--refit" in sys.argv)
