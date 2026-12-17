"""Replay whole PPL103 histories while a moving note is presented to the model."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from .anatomy import digest, save, REPORT
from .physiology import OUT as PHYS, by_fly
from .recorded import anatomy, CLOCKS, DELAYS, MIXES, VIS, SPEEDS, load
from .clearance import TAU, DT, HEEL, TIP, invariant, kinetics, run

OUT=Path("results/clearance-001")


def sources():
    data=json.loads((PHYS/"events.json").read_text())
    expected=json.loads((PHYS/"summary.json").read_text())["canonical_sha256"]
    assert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()==expected
    g=by_fly(data)
    rates=np.array([sum(map(len,g["PPL103","rest",i].values()))/40 for i in range(1,21)])
    return g,rates,expected


def config(slots,counts,rates,expected):
    heel=kinetics(*HEEL)
    ratios=rates*heel["peak"]/heel["v"]
    assert np.all(ratios>1)
    return dict(heel=heel,tip=kinetics(*TIP),rate_hz=[0.,float(rates.min()),float(rates.max())],
        optical_load_over_capacity=ratios.tolist(),dt=DT,tau=TAU,delays=list(DELAYS),
        clocks={key:list(value) for key,value in CLOCKS.items()},events=expected,
        visual=hashlib.sha256((VIS/"inputs.json").read_text().encode()).hexdigest(),
        anatomy=digest(REPORT/"circuit.npz"),slots=slots.tolist(),contacts=counts.tolist(),
        axes=["recording","rate","alignment","checkpoint","state","slot"],
        checkpoints=["two_seconds","record_end"],states=["fast","transmitted"],
        initial_change=0,keys=None,judgments=None)


def simulate(x,label,groups,rates,record):
    cohort,onset,n=CLOCKS[label]
    duration=10000 if cohort=="shock" else 15000
    states=np.empty((n,3,3,2,2,x.shape[1]))
    data={}
    for i in range(n):
        events=groups["PPL103",cohort,i+1][1]
        for r,rate in enumerate(rates):
            for j,alignment in enumerate(DELAYS):
                keep=record and i==0 and j==1 and r>0
                end,signal,path=run(x,events,onset-alignment,rate,duration,keep)
                states[i,r,j]=end
                if keep:
                    data[f"release_{r}"]=signal
                    data[f"path_{r}"]=path
    np.testing.assert_allclose(states[:,1],states[:,0]+rates[1]/rates[2]*(states[:,2]-states[:,0]),
                               rtol=1e-9,atol=1e-10)
    data["changes"]=states
    return data


def drives(states,x,counts):
    w=states[:,:,:,:,1,:]
    return np.stack([(w*c)@x[:400].T for c in counts],axis=4)


def evaluate(x):
    # Recording x rate x alignment x display time. Keep the same fly across delays.
    pop=x.mean(0)
    loo=np.stack([np.delete(x,i,axis=0).mean(0) for i in range(len(x))])
    times,sign,order,passes=invariant(pop[1:])
    individual=invariant(x[:,1:])[-1]
    deletions=invariant(loo[:,1:])[-1]
    empty=invariant(np.stack([pop[0],pop[0]]))
    return dict(times_ms=times.tolist(),signs=sign.tolist(),ordered=order.tolist(),
                robust=bool(passes),means=pop.mean(-1).tolist(),
                individual=individual.tolist(),omissions=deletions.tolist(),
                empty_times_ms=empty[0][0].tolist(),empty_passes=bool(empty[-1]))


def study(out=OUT,verify=False):
    g,rates,expected=sources()
    slots,counts=anatomy()
    cfg=config(slots,counts,rates,expected)
    if not verify:
        out.mkdir(exist_ok=False,parents=True)
        save(out/"study.json",dict(cfg,git=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()))
    disk=json.loads((out/"study.json").read_text())
    assert all(disk[k]==v for k,v in cfg.items())
    print(cfg["heel"],cfg["rate_hz"])
    controls={}
    measurements={}
    for speed in SPEEDS:
        sensory=load(VIS,speed)
        for mix in MIXES:
            x=np.ascontiguousarray(sensory[str(mix)][:,slots],dtype=float)
            for key in CLOCKS:
                data=simulate(x,key,g,cfg["rate_hz"],speed==800 and mix==818)
                raw=drives(data["changes"],x,counts)
                data["raw_mean"]=raw.mean(0)
                path=out/f"{speed}_{mix}_{key}.npz"
                if not verify:
                    with path.open("xb") as f:
                        np.savez_compressed(f,**data)
                with np.load(path) as archive:
                    assert set(archive.files)==set(data)
                    for k,v in data.items():
                        np.testing.assert_allclose(archive[k],v,rtol=1e-9,atol=1e-10)
                if speed==0:
                    controls[mix,key]=raw
                    continue
                signed=(raw-controls[mix,key])*(1 if key.startswith("sucrose") else -1)
                for p,checkpoint in enumerate(cfg["checkpoints"]):
                    for cell in range(2):
                        name=f"{key}_{checkpoint}_{speed}_{mix}_{cell}"
                        measurements[name]=evaluate(signed[:,:,:,p,cell])
        print("replayed",speed,flush=True)
    path=out/"summary.json"
    if not verify:
        save(path,measurements)
    prior=json.loads(path.read_text())
    assert prior.keys()==measurements.keys()
    for name,row in measurements.items():
        for k,v in row.items():
            np.testing.assert_allclose(prior[name][k],v,rtol=1e-9,atol=1e-10)
    for key in CLOCKS:
        for p in cfg["checkpoints"]:
            rows=[v for n,v in measurements.items() if n.startswith(key+"_"+p)]
            assert len(rows)==18
            print(key,p,"empty",sum(v["empty_passes"] for v in rows),
                  "sign",sum(all(v["signs"]) for v in rows),
                  "ordered endpoints",sum(all(v["ordered"]) for v in rows),
                  "robust",sum(v["robust"] for v in rows),
                  "stable",sum(v["robust"] and all(v["omissions"]) for v in rows),
                  "individual",sum(sum(v["individual"]) for v in rows))


if __name__=="__main__":
    study(verify="--verify" in sys.argv)
