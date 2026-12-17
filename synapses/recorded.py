"""First variation of γ2 transmission on unchanged visual and event histories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.signal import lfilter
from .anatomy import digest, save, REPORT
from .physiology import OUT as PHYS, by_fly, rate
from .visual_input import OUT as VIS, MIXES, SPEEDS, load
from .pairing import setup
from .plasticity import TAU
from .overlap import peaks

OUT=Path("results/recorded-001")
DT=.001
DELAYS=(900,1000,1100)
CLOCKS={"shock4":("shock",4000,12),"shock5":("shock",5000,12),
        "sucrose5":("sucrose",5000,10)}
BASES=("prior","rest","raw")
READOUTS=("coincidence","transmitted","fast")


def segment(x,start,rest):
    if start<=0:
        raise ValueError("A causal resting history is required")
    part=x[(x>=start)&(x<start+2000)]-start
    counts=np.bincount(part,minlength=2000)
    bases=np.array([rate(x,0,start),rest,0.])
    return counts[None,:]/DT-bases[:,None]


def recordings():
    g=by_fly(json.loads((PHYS/"events.json").read_text()))
    rest=np.mean([sum(map(len,g["PPL103","rest",i].values()))/40 for i in range(1,21)])
    data={}
    for label,(cohort,onset,count) in CLOCKS.items():
        data[label]=np.stack([[segment(g["PPL103",cohort,i][1],onset-d,rest)
                                for d in DELAYS] for i in range(1,count+1)]).transpose(2,0,1,3)
    return data


def trace(x):
    """Filtered values at the beginning of each bin, before either new input."""
    a=np.exp(-DT/TAU)
    return lfilter([0.,-np.expm1(-DT/TAU)],[1.,-a],x,axis=-1)


def endpoints(kc,dan):
    """kc is (cells,time), dan ends with time. Return d(weight)/d(gain)."""
    n=kc.shape[1]
    d=dan.reshape(-1,n)
    z=DT/TAU
    h=-TAU*np.expm1(-z)
    k=h-DT*np.exp(-z)
    carry=np.exp(-z*np.arange(n-1,-1,-1))
    # A unit derivative at t first adds k to slow and h to fast.
    # Each subsequent bin closes (1 - exp(-z)) of the remaining gap.
    coefficient=h*(1-carry)+k*carry
    pre=trace(kc)
    mod=trace(d)
    fast=h*(mod@kc.T-d@pre.T)
    slow=(mod*coefficient)@kc.T-(d*coefficient)@pre.T
    direct=-DT*(d@kc.T)
    return np.stack([direct,slow,fast]).reshape((3,)+dan.shape[:-1]+(len(kc),))


def history(kc,dan):
    """Independent stepwise sensitivity replay for one recording, including t=0."""
    z=DT/TAU
    a=np.exp(-z)
    b=-np.expm1(-z)
    out=np.zeros((3,kc.shape[1]+1,len(kc)))
    pre=np.zeros(len(kc))
    mod=0.
    for i,(x,d) in enumerate(zip(kc.T,dan,strict=True)):
        direct,slow,fast=out[:,i]
        u=x*mod-d*pre
        out[0,i+1]=direct-DT*x*d
        out[1,i+1]=slow+b*(fast-slow)+(TAU*b-DT*a)*u
        out[2,i+1]=fast+TAU*b*u
        pre+=b*(x-pre)
        mod+=b*(d-mod)
    return out


def anatomy():
    c,m,t=setup()
    cells=np.flatnonzero(t=="MBON12")
    assert len(cells)==2
    slots=np.flatnonzero(m[cells].any(axis=0))
    counts=(m*c)[cells][:,slots]
    assert (counts>0).sum(axis=1).tolist()==[18,35]
    return slots,counts


def replay(weights,kc,counts):
    # Reuse the KC input held in each visual frame for the matched readout.
    return np.stack([(weights*row)@kc[:,::5] for row in counts],axis=-2)


def observations(effect):
    # (fly,delay,frame). The direction is applied offline only.
    times,passes=peaks(effect)
    pop,ok=peaks(effect.mean(0))
    net=effect.mean(axis=-1)
    return dict(population_ms=pop.tolist(),ordered=bool(ok),mean=net.mean(0).tolist(),
                expected_sign=bool((net.mean(0)>0).all()),individual_ms=times.tolist(),
                individual_ordered=passes.tolist(),individual_mean=net.tolist())


def measure(out,verify):
    slots,counts=anatomy()
    data=recordings()
    def text_hash(path):
        return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
    protocol=dict(delays_ms=list(DELAYS),baselines=list(BASES),readouts=list(READOUTS),
        clocks={k:list(v) for k,v in CLOCKS.items()},tau=TAU,dt=DT,slots=slots.tolist(),
        contacts=counts.tolist(),events=text_hash(PHYS/"events.json"),visual=text_hash(VIS/"inputs.json"),
        circuit=digest(REPORT/"circuit.npz"),initial_change=0,keys=None,judgments=None,
        axes=["readout","baseline","fly","delay","slot"])
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"study.json",dict(protocol,git=subprocess.check_output(
             ["git","rev-parse","HEAD"],text=True).strip()))
    saved=json.loads((out/"study.json").read_text())
    assert all(saved[k]==v for k,v in protocol.items())
    blank={}
    results={}
    for speed in SPEEDS:
        source=load(VIS,speed)
        for mix in MIXES:
            kc=np.repeat(source[str(mix)][:400,slots].astype(float).T,5,axis=1)
            for label,dan in data.items():
                w=endpoints(kc,dan)
                path=out/f"{speed}_{mix}_{label}.npz"
                # Verify a full stepwise history against the vectorized integral.
                sample=history(kc,dan[0,0,1])
                np.testing.assert_allclose(sample[:,-1],w[:,0,0,1],atol=2e-12)
                raw=replay(w,kc,counts)
                records={"changes":w,"mean_drive_change":raw.mean(2)}
                if speed==800 and mix==818:
                    records["sample"]=sample
                if not verify:
                    with path.open("xb") as f:
                        np.savez_compressed(f,**records)
                with np.load(path) as disk:
                    assert set(disk.files)==set(records)
                    for k,x in records.items():
                        np.testing.assert_allclose(disk[k],x,rtol=1e-10,atol=1e-12)
                if speed==0:
                    blank[mix,label]=raw
                    continue
                change=raw-blank[mix,label]
                sign=1 if label.startswith("sucrose") else -1
                for r,rule in enumerate(READOUTS):
                    for b,base in enumerate(BASES):
                        for j in range(2):
                            key=f"{label}_{rule}_{base}_{speed}_{mix}_{j}"
                            results[key]=observations(sign*change[r,b,:,:,j,:])
    if not verify:
        save(out/"summary.json",results)
    else:
        prior=json.loads((out/"summary.json").read_text())
        assert prior.keys()==results.keys()
        for k,row in results.items():
            for field,values in row.items():
                np.testing.assert_allclose(prior[k][field],values,rtol=1e-10,atol=1e-12)
    for key in CLOCKS:
        for rule in READOUTS:
            report=[]
            for base in BASES:
                sample=[v for k,v in results.items() if k.startswith(f"{key}_{rule}_{base}_")]
                assert len(sample)==18
                report.append((sum(s["expected_sign"] for s in sample),sum(s["ordered"] for s in sample),
                               sum(s["ordered"] and s["expected_sign"] for s in sample)))
            print(key,rule,report)


if __name__=="__main__":
    measure(OUT,"--verify" in sys.argv)
