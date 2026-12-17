"""Measure the local pre-pulse trace directly from the entire preceding movie."""
import json
import sys
import numpy as np
from .overlap import INDICES, compare
from .visual_delay import OUT, DT, ONSETS, load, save, inputs, digest, REPORT
from .plasticity import TAU, MAX, series


def at_onset(activity,n):
    step=DT/TAU
    kernel=-np.expm1(-step)*np.exp(-step*np.arange(n-1,-1,-1))
    direct=kernel@activity[:n]
    contacts=np.ones((1,activity.shape[1]))
    _,_,_,trace,mod=series(activity[:n],np.zeros((n,1)),contacts,contacts>0,DT,False,MAX/2)
    np.testing.assert_allclose(trace,direct,rtol=1e-12,atol=1e-14)
    assert mod[0]==0.
    return direct


def audit():
    cfg=json.loads((OUT/"study.json").read_text())
    assert cfg["dt"]==DT
    assert cfg["inputs"]==digest(OUT/"inputs.json") and cfg["circuit"]==digest(REPORT/"circuit.npz")
    rows=json.loads((OUT/"overlap.json").read_text())
    times=ONSETS[INDICES]
    np.testing.assert_array_equal(inputs()[INDICES].argmax(axis=1),times)
    cache={}
    def traces(speed,mix):
        if (speed,mix) not in cache:
            x=load(OUT,int(speed))[mix][:,cfg["slots"]].astype(float)
            cache[speed,mix]=np.stack([at_onset(x,n) for n in times])
        return cache[speed,mix]
    out={}
    for name,row in rows.items():
        speed,mix,level=name.split("_")
        trace=traces(speed,mix)
        blank=traces("0",mix)
        with np.load(OUT/f"{name}.npz") as f:
            loss=cfg["initial"][level]-f["states"][INDICES]
        np.testing.assert_allclose(compare(loss[:,0])["cosine"],row["loss"]["cosine"])
        out[name]=dict(derivative=(-trace).tolist(),trace=compare(trace),blank=compare(blank),
                       difference=compare(trace-blank),fast=compare(loss[:,1]))
    return out


if __name__=="__main__":
    result=audit()
    path=OUT/"onset.json"
    if "--verify" in sys.argv:
        ref=json.loads(path.read_text())
        assert ref.keys()==result.keys()
        for k,r in result.items():
            for key,item in r.items():
                for field in (item if isinstance(item,dict) else [None]):
                    a,b=(item,ref[k][key]) if field is None else (item[field],ref[k][key][field])
                    np.testing.assert_allclose(np.array(a,float),np.array(b,float),rtol=1e-11,atol=1e-13)
    else:
        save(path,result)
    for level in ("middle","ceiling"):
        for key in ("trace","blank","difference","fast"):
            a=[r[key]["cosine"][1] for name,r in result.items() if name.endswith(level)]
            print(level,key,min(a),np.median(a),max(a),result["800_818_"+level][key]["cosine"][1])
