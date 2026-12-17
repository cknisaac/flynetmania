"""Stimulus-order checks and anatomical single-volley bounds, outside gameplay."""
from pathlib import Path
import subprocess
import json
import sys
import math

import numpy as np
from scipy.optimize import brentq
from .anatomy import REPORT, digest, save
from .pairing import setup
from .plasticity import series,MAX

STEP_MS = 5
DELAYS = (-1200,0,500,6000)
REST, THRESHOLD, UNIT, MEM, SYN, DELAY = -52., -45., .275, 20., 5., 1.8
PEAK = math.log(MEM/SYN)/(1/SYN-1/MEM)
OUT = Path("results/transmission-001")


def kernel(t):
    """Unit presynaptic event at t=0, after conduction. Milliseconds."""
    t = np.maximum(t,0.)
    return SYN/(MEM-SYN)*(np.exp(-t/MEM)-np.exp(-t/SYN))


def crossing(count):
    peak = REST+UNIT*count*kernel(PEAK)
    if peak<=THRESHOLD:
        return None
    return DELAY+brentq(lambda t:REST+UNIT*count*kernel(t)-THRESHOLD,0.,PEAK)


def envelope(schedule):
    start = 0
    pairs = []
    for lag in schedule:
        kc = start+max(0,-lag)
        dan = start+max(0,lag)
        start = max(kc+500,dan+580)+20000
        pairs.append((kc,dan,start))
    x,d = np.zeros((2,start//STEP_MS,1))
    for kc,dan,_ in pairs:
        x[kc//STEP_MS:(kc+500)//STEP_MS] = 1.
        for i in range(5):
            a = dan+120*i
            d[a//STEP_MS:(a+100)//STEP_MS] = 1.
    return x,d,[end//STEP_MS for _,_,end in pairs]


def probe(schedule,initial):
    x,d,ends=envelope(schedule)
    w,_,fast,pre,mod = series(x,d,np.ones((1,1)),np.ones((1,1),bool),
                             STEP_MS/1000.,False,initial)
    return w[:,0,0],np.column_stack((x,d)),ends


def check_timing(initial,arrays,label):
    delta={}
    for lag in DELAYS:
        w,pulses,_ = probe([lag],initial)
        prefix=f"{label}_{lag}"
        arrays[prefix+"_weight"]=w
        arrays[prefix+"_protocol"]=pulses
        delta[str(lag)] = float(w[-1]/initial-1)
    reverse,signals,ends=probe([500,-1200],initial)
    arrays[label+"_reversal"]=reverse
    arrays[label+"_reversal_protocol"]=signals
    ratio=abs(delta["6000"]/delta["500"]) if delta["500"] else None
    check = delta["-1200"]>0 and delta["0"]<0 and delta["500"]<0
    short=min(abs(delta["0"]),abs(delta["500"]))
    return dict(relative=delta,signs=check,smaller_at_6s=abs(delta["6000"])<short,
        ratio_6s_to_500ms=ratio,serial=[float(reverse[i]) for i in [0,*ends]],
        reversal_increases=bool(reverse[ends[1]]>reverse[ends[0]]))


def volley(c,mask,targets,effective):
    w = np.where(mask,effective,MAX)
    count = np.sum(c*w/MAX,axis=1)
    peaks = REST+UNIT*count*kernel(PEAK)
    times = [crossing(n) for n in count]
    # Before any second spike from these inputs: reset clears both voltage and g.
    out = []
    for j,t in enumerate(times):
        out.append(dict(effective_contacts=float(count[j]),peak_without_reset_mV=float(peaks[j]),
                        first_spike_ms=t,cre_contacts=int(targets[j]) if t is not None else 0))
    return out


def assay():
    c,mask,types=setup()
    with np.load(REPORT/"circuit.npz") as f:
        cre=f["mbon_to_cre"]
    assert types.tolist()==["MBON12","MBON12","MBON05"]
    arrays={}
    timing={k:check_timing(initial,arrays,k) for k,initial in
            (("middle",MAX/2),("ceiling",MAX))}
    # Only gamma4 was stimulated in this probe. Both gamma2 populations remain at cap.
    active=mask & (types=="MBON05")[:,None]
    report={}
    t=np.arange(1001)*.1
    arrays["ms"]=t
    for name,level in zip(("initial","paired","reversed"),timing["ceiling"]["serial"]):
        outputs=volley(c,active,cre,level)
        arrays[name+"_unreset"]=np.array([REST+UNIT*r["effective_contacts"]*kernel(t-DELAY)
                                            for r in outputs])
        recipient={}
        for sign in (-1,1):
            v=np.zeros_like(t)+REST
            for kind,r in zip(types,outputs):
                when=r["first_spike_ms"]
                if when is not None:
                    polarity=sign if kind=="MBON05" else 1
                    v+=polarity*UNIT*r["cre_contacts"]*kernel(t-when-DELAY)
            arrays[f"{name}_cre_unreset_{sign}"]=v
            # With this circuit only MBON05 reaches threshold for the single volley.
            if any(r["first_spike_ms"] is not None for r in outputs[:2]):
                raise ValueError("Recompute CRE011 coincidence for multiple inputs")
            upstream=outputs[2]
            delay=crossing(sign*upstream["cre_contacts"])
            recipient[str(sign)] = dict(
                first_spike_ms=upstream["first_spike_ms"]+delay if delay is not None else None,
                min_unreset_mV=float(v.min()),max_unreset_mV=float(v.max()))
        report[name]=dict(outputs=outputs,recipient=recipient)
    floor=int((THRESHOLD-REST)/(UNIT*kernel(PEAK)))+1
    return dict(timing=timing,required_contacts=floor,volley=report),arrays


def verify(out):
    cfg=json.loads((out/"study.json").read_text())
    assert cfg["circuit"]==digest(REPORT/"circuit.npz")
    result,arrays=assay()
    assert result==json.loads((out/"summary.json").read_text())
    with np.load(out/"waveforms.npz") as f:
        assert set(f)==set(arrays)
        for k in f.files:
            np.testing.assert_allclose(f[k],arrays[k],atol=1e-11)
    print("Verified",len(arrays),"waveforms")


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    save(out/"study.json",dict(git=subprocess.check_output(["git","rev-parse","HEAD"],
        text=True).strip(),circuit=digest(REPORT/"circuit.npz"),step_ms=STEP_MS,
        delays_ms=DELAYS,weights=[MAX/2,MAX],kc_ms=500,dan_ms=[100]*5,gap_ms=20,
        followup_ms=20000,rest=REST,threshold=THRESHOLD,unit=UNIT,membrane_ms=MEM,
        synaptic_ms=SYN,conduction_ms=DELAY,keys=None,judgments=None))
    result,arrays=assay()
    np.savez_compressed(out/"waveforms.npz",**arrays)
    save(out/"summary.json",result)
    verify(out)
    print(result["timing"],result["required_contacts"])
    for k,v in result["volley"].items():
        print(k,v["outputs"][2],v["recipient"])


if __name__=="__main__":
    if "--verify" in sys.argv:
        verify(OUT)
    else:
        run(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
