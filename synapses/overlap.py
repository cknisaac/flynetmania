"""Retrospective decomposition of the archived visual intervention. No training."""
import json
import sys
from itertools import combinations
import numpy as np
from .visual_delay import OUT, ONSETS, setup, load, save


INDICES=np.array([80,100,120])


def compare(rows):
    size=np.linalg.norm(rows,axis=1)
    cosine=[float(rows[a]@rows[b]/(size[a]*size[b])) if size[a]*size[b] else None
            for a,b in combinations(range(3),2)]
    return dict(norm=size.tolist(),cosine=cosine)


def peaks(rows):
    maximum=rows.max(axis=-1,keepdims=True)
    good=(maximum[...,0]>0)&((rows==maximum).sum(axis=-1)==1)
    times=np.where(good,5*(rows.argmax(axis=-1)+1),-1)
    return times,((times[...,0]>0)&np.all(np.diff(times,axis=-1)>0,axis=-1))


def contribution(folder,name,activity,counts,initial):
    with np.load(folder/f"{name}.npz") as f:
        loss=initial-f["states"][INDICES,0]
        drive=f["delta"][INDICES]
    parts=(loss*counts)[:,:,None]*activity.T[None,:,:]
    np.testing.assert_allclose(parts.sum(axis=1),drive,atol=1e-13,rtol=1e-12)
    return loss,drive,parts


def audit(folder):
    cfg=json.loads((folder/"study.json").read_text())
    data=json.loads((folder/"summary.json").read_text())["streams"]
    c,m,types=setup()
    j=cfg["output"]
    slots=cfg["slots"]
    assert types[j]=="MBON05" and np.flatnonzero(m[j]).tolist()==slots
    counts=c[j,slots]
    assert np.array_equal(ONSETS[INDICES]*5,[900,1000,1100])
    blank=load(folder,0)
    movies={}
    result={}
    for name,row in data.items():
        speed,mix,level=name.split("_")
        if speed not in movies:
            movies[speed]=load(folder,int(speed))
        active=movies[speed][mix][:400,slots].astype(float)
        control=blank[mix][:400,slots].astype(float)
        initial=cfg["initial"][level]
        loss,raw,parts=contribution(folder,name,active,counts,initial)
        _,base,bg=contribution(folder,f"0_{mix}_{level}",control,counts,initial)
        adjusted=raw-base
        ts,ordered=peaks(adjusted)
        assert ts.tolist()==row["probes_ms"] and bool(ordered)==row["ordered"]
        unadjusted,ok=peaks(raw)
        removed,passes=peaks(adjusted[None,:,:]-(parts-bg).transpose(1,0,2))
        result[name]=dict(input=compare(active[ONSETS[INDICES]-1]),loss=compare(loss),
            raw=compare(raw),adjusted=compare(adjusted),raw_ms=unadjusted.tolist(),
            raw_ordered=bool(ok),adjusted_ms=ts.tolist(),omitted_ms=removed.tolist(),
            passing_omissions=np.array(slots)[passes].tolist())
    return result


if __name__=="__main__":
    path=OUT/"overlap.json"
    data=audit(OUT)
    if "--verify" in sys.argv:
        saved=json.loads(path.read_text())
        assert saved.keys()==data.keys()
        for name,row in data.items():
            for key,value in row.items():
                ref=saved[name][key]
                if isinstance(value,dict):
                    for field,values in value.items():
                        np.testing.assert_allclose(np.array(values,float),np.array(ref[field],float),
                                                   atol=1e-12,rtol=1e-11,equal_nan=True)
                else:
                    assert value==ref
    else:
        save(path,data)
    print(len(data),"conditions",sum(r["raw_ordered"] for r in data.values()),
          "ordered raw",sum(len(r["passing_omissions"]) for r in data.values()),
          "ordered omissions")
