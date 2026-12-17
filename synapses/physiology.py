"""Reconstruct γ2α′1 measurements from Huang, Luo et al. (Zenodo 10998457)."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat
from .anatomy import save

OUT = Path("results/physiology-001")
ARCHIVES = {1:"63b517a2516f65722029cbb6ba3e7fd7", 2:"e95d82e0ef1311983264e717058d750a",
            3:"0381896589e7114ddcf2986f9bff0fdf"}
STAGES = ("Pre","Mid","5min","1hr")
CELLS = ("PPL103","MBON12")


def members():
    """Enumerate the exact trials, keeping flies separate by cohort."""
    for cell,tag,line,trials,panel in (("PPL103","PPL1-v2","MB065B",8,"e"),
                                      ("MBON12","MBON-v2","MB077B",5,"f")):
        for fly in range(1,21):
            for trial in range(1,trials+1):
                name=f"Figure1/{tag}/{tag}_{line},pAce_Fly{fly:02}_Trial{trial}.mat"
                yield name,cell,"rest",fly,trial,5000
        for fly in range(1,13):
            for k,stage in enumerate(STAGES,1):
                for cue in ("+","-"):
                    path=f"Figure3/Panel {panel}/Imaging{k}-{stage}"
                    name=f"{path}/{tag}_Fly{fly:02}_{line},pAce_CS{cue}_{stage}.mat"
                    yield name,cell,"CS"+cue,fly,stage,15000
    for cohort,panel,count,label,duration in (("shock","ad",12,"pAce_3xshock",10000),
                                              ("sucrose","be",10,"Ace2_5sSucrose",15000)):
        for fly in range(1,count+1):
            name=f"Figure2/Panel {panel}/PPL1-v2/PPL1-v2_Fly{fly:02}_MB065B,{label}.mat"
            yield name,CELLS[0],cohort,fly,1,duration


def spikes(a,duration,polarity):
    assert a["imagingRate"]==1000
    np.testing.assert_allclose(a["t"],np.arange(duration)/1000,atol=1e-10,rtol=0)
    idx=np.atleast_1d(a["DetectedSpikes"])
    zero=idx.astype(int)-1
    np.testing.assert_array_equal(zero+1,idx)
    assert np.all(np.diff(zero)>0) and np.all((zero>0)&(zero<duration-1))
    x=polarity*a["HighpassedTrace"]
    assert x.shape==(duration,) and np.isfinite(x).all()
    assert np.all(x[zero]>=x[zero-1]) and np.all(x[zero]>=x[zero+1])
    return zero.tolist()


def extract(cache=Path(".cache")):
    trials={}
    expected=list(members())
    for k,md5 in ARCHIVES.items():
        path=cache/f"huang-Figure{k}.zip"
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"md5").hexdigest()==md5
        with ZipFile(path) as z:
            names=[n for n in z.namelist() if n.startswith(f"Figure{k}/") and
                   "-v2_" in n and "Panel c/" not in n and n.endswith(".mat")]
            assert sorted(names)==sorted(t[0] for t in expected if t[0].startswith(f"Figure{k}/"))
            for name,cell,cohort,fly,trial,duration in expected:
                if name not in names:
                    continue
                raw=z.read(name)
                polarity=-1 if ",Ace2_" in name else 1
                times=spikes(loadmat(io.BytesIO(raw),squeeze_me=True),duration,polarity)
                trials[name]=dict(sha256=hashlib.sha256(raw).hexdigest(),spikes_ms=times)
    return trials


def rate(events,start,end):
    return 1000*int(np.count_nonzero((events>=start)&(events<end)))/(end-start)


def by_fly(trials):
    assert set(trials)=={t[0] for t in members()}
    groups={}
    for n,cell,cohort,fly,trial,duration in members():
        x=np.array(trials[n]["spikes_ms"])
        assert np.all((x>=0)&(x<duration)) and np.all(np.diff(x)>0)
        groups.setdefault((cell,cohort,fly),{})[trial]=x
    return groups


def report(trials):
    g=by_fly(trials)
    result={"records":len(trials),"events":sum(len(t["spikes_ms"]) for t in trials.values()),
            "rest":{},"stimulus":{},"cue":{}}
    for cell in CELLS:
        resting=[]
        for fly in range(1,21):
            xs=g[cell,"rest",fly].values()
            n=sum(map(len,xs))
            bursts=sum(int((np.diff(x)<20).sum()) for x in xs)
            resting.append([n/(5*len(xs)),bursts/n if n else None])
        result["rest"][cell]=resting
        cue=[]
        for fly in range(1,13):
            def evoked(sign,stage):
                x=g[cell,"CS"+sign,fly][stage]
                return int(((x>=5000)&(x<10000)).sum()-(x<5000).sum())
            a,b=[[evoked(s,t) for t in STAGES] for s in "+-"]
            cue.append(dict(paired=np.divide(a,5).tolist(),unpaired=np.divide(b,5).tolist(),
                            contrast=[(p-u-a[0]+b[0])/5 for p,u in zip(a,b)]))
        result["cue"][cell]=cue
    for label,n in (("shock",12),("sucrose",10)):
        result["stimulus"][label]=[[rate(g[CELLS[0],label,f][1],a,b) for a,b in
            ((0,5000),(5000,5200),(5200,5400),(5000,10000))] for f in range(1,n+1)]
    return result


def run(out=OUT,verify=False,source=False):
    if not verify:
        out.mkdir(exist_ok=False,parents=True)
        save(out/"events.json",extract())
    data=json.loads((out/"events.json").read_text())
    if source:
        assert data==extract()
    stats=report(data)
    stats["canonical_sha256"]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    if verify:
        assert stats==json.loads((out/"summary.json").read_text())
    else:
        save(out/"summary.json",stats)
    print(stats["records"],"recordings,",stats["events"],"events")
    for c in CELLS:
        rest=np.array(stats["rest"][c])
        print(c,"rest",rest.mean(0),"range",rest[:,0].min(),rest[:,0].max())
        for field in ("paired","unpaired","contrast"):
            x=np.array([r[field] for r in stats["cue"][c]])
            print(field,x.mean(0),"negative",(x<0).sum(0))
    for label,rows in stats["stimulus"].items():
        x=np.array(rows)
        print(label,x.mean(0),"above pre",(x>x[:,0:1]).sum(0),"below pre",(x<x[:,0:1]).sum(0))


if __name__=="__main__":
    run(verify="--verify" in sys.argv,source="--source" in sys.argv)
