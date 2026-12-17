"""Cross-check the reported reinforcement clock without re-timing any event."""
import json
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile
from scipy.io import loadmat
import numpy as np
from .physiology import OUT, ARCHIVES, spikes, rate, save, by_fly


def controls():
    path=Path(".cache/huang-Figure2.zip")
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"md5").hexdigest()==ARCHIVES[2]
    with ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if n.startswith("Figure2/Panel ad/") and
                     "PPL1-v2" not in n and n.endswith("3xshock.mat"))
        assert len(names)==48
        return {n:spikes(loadmat(z.open(n),squeeze_me=True),10000,1) for n in names}


def compare(rows):
    assert rows.shape==(12,100)
    levels={}
    for spacing in (20,18):
        for first in (40,50):
            starts=first+np.arange(3)*spacing
            values=(rows[:,starts]+rows[:,starts+1])*.5
            levels[f"{first*100}_{spacing*100}"]=values.mean(0).tolist()
    peaks=[]
    for k in (30,50,70):
        chunk=rows[:,k:k+20].mean(0)
        peaks.append(((k+np.flatnonzero(chunk==chunk.max()))*100).tolist())
    return dict(means=levels,peak_bins_ms=peaks,rates=rows.tolist())


def analyze(records):
    g=by_fly(json.loads((OUT/"events.json").read_text()))
    groups={"PPL1-v2":[g["PPL103","shock",i][1] for i in range(1,13)]}
    for name,x in sorted(records.items()):
        groups.setdefault(name.split("/")[2],[]).append(np.asarray(x))
    assert len(groups)==5
    out={}
    for label,pop in groups.items():
        rows=np.array([[rate(x,k,k+100) for k in range(0,10000,100)] for x in pop])
        out[label]=compare(rows)
    return out


if __name__=="__main__":
    path=OUT/"control_events.json"
    stats=OUT/"clock.json"
    if "--verify" not in sys.argv:
        save(path,controls())
    events=json.loads(path.read_text())
    if "--source" in sys.argv:
        assert events==controls()
    results=analyze(events)
    if "--verify" in sys.argv:
        assert results==json.loads(stats.read_text())
    else:
        save(stats,results)
    for name,r in results.items():
        print(name,r["peak_bins_ms"],{k:np.round(v,2).tolist() for k,v in r["means"].items()})
