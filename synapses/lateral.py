"""Independent implementation of the corrected muscarinic lateral inhibition model."""
from pathlib import Path
import hashlib
import math
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from numba import njit
from scipy.optimize import curve_fit, minimize
from scipy.special import expit


SOURCE=Path(".cache/lateral/gamma_mch_responses_manoim_supplement.xlsx")
SHA="f92ab807009e2e8160fbc8c6c100731012052843484de6c796c7faf673712a1d"
FIT_HZ=30
N=700
SEED=666
PENALTY=3.885
ON=3.6
OFF=8.6
CUTOFF=259
RATES=(30,100,200,400,1000)


def readings(path=SOURCE):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="d86b517498f8a63d7aef652815e20144c21cdbea"
    with ZipFile(path) as z:
        labels=ET.fromstring(z.read("xl/sharedStrings.xml")).findall(".//{*}t")
        assert [t.text for t in labels]==["WT","KD","Mean","SE"]
        rows=ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    values=np.array([[float(c.findtext("{*}v")) for c in row.findall("{*}c")] for row in rows[2:]])
    assert values.shape==(499,4) and np.isfinite(values).all() and np.all(values[:,1::2]>0)
    return values


def inputs():
    rng=np.random.default_rng(SEED)
    reliable=rng.choice(N,35,replace=False)
    weak=rng.choice(np.setdiff1d(np.arange(N),reliable),105,replace=False)
    x=np.zeros(N)
    x[reliable]=rng.uniform(.5,1,len(reliable))
    x[weak]=rng.uniform(0,.5,len(weak))
    return x


def effective(gate,hz,correct=True):
    tau,_,mid,width=gate
    shift=math.log(hz/FIT_HZ) if correct else 0.
    return mid+width*(shift-math.log(tau*hz))


def fraction(activity,gate,hz,correct=True):
    return expit((effective(gate,hz,correct)-activity)/gate[3])


@njit(cache=True)
def _step(input_values,scale,n,dt,dynamics,gate,mid):
    # Zero-input cells stay at zero by rectification, but count in the denominator.
    decay,rise,adapt_tau,strength=dynamics
    tau,gain,_,width=gate
    m=len(scale)
    lobe=np.zeros((len(input_values),m))
    calyx=np.zeros(m)
    adapt=np.zeros(m)
    suppression=np.zeros(m)
    for i in range(len(input_values)-1):
        total=lobe[i].sum()
        for j in range(m):
            stim=input_values[i]*scale[j]/rise
            before=calyx[j]
            axon=lobe[i,j]
            loss=(1+adapt[j])/decay
            calyx[j]=max(0.,before+dt*(stim-before*loss))
            lobe[i+1,j]=max(0.,axon+dt*(stim-axon*loss-suppression[j]/decay))
            adapt[j]+=dt*(strength*before-adapt[j])/adapt_tau
            if gain:
                others=gain*(total-axon)/(n-1)
                level=suppression[j]+dt*(others-suppression[j])/tau
                suppression[j]=level/(1+math.exp((axon-mid)/width))
    return lobe


def simulate(stimulus,scale,hz,dynamics,gate=None,correct=True):
    dynamics=np.asarray(dynamics,float)
    gate=np.array([1.,0.,1.,1.]) if gate is None else np.asarray(gate,float)
    x=np.asarray(scale,float)
    wave=np.asarray(stimulus,float)
    if (x.ndim!=1 or len(x)<2 or not np.any(x>0) or wave.ndim!=1 or len(wave)==0
        or np.any(wave<0) or np.any(x<0) or hz<=0 or gate[3]<=0
        or not all(np.isfinite(a).all() for a in (x,wave,gate,dynamics))
        or min(dynamics[:3])<=0 or min(gate)<0 or gate[0]<=0 or dynamics[3]<0):
        raise ValueError("Invalid input or dynamics")
    mid=gate[2]+(gate[3]*math.log(hz/FIT_HZ) if correct else 0.)
    return _step(wave,x[x>0],len(x),1/hz,dynamics,gate,mid)


def stimulus(n,hz=FIT_HZ):
    # Follow the published 30 Hz fit, which includes the offset sample.
    t=np.arange(n)/hz
    return ((t>=ON)&(t<=OFF)).astype(float)


def start_decay(table):
    estimates=[]
    for v in table[CUTOFF-1:,[2,0]].T:
        tail=v[v.argmax():]
        model=lambda t,tau,amplitude,c: amplitude*np.exp(-t/tau)+c
        fit=curve_fit(model,np.arange(len(tail))/FIT_HZ,tail,p0=[1.5,tail[0],0.],
                      bounds=(0,np.inf))[0]
        estimates.append(fit[0])
    return float(np.mean(estimates))


def fit_segment(training,initial,scale,dynamics=None):
    # Fit at the original step, with the lower-bound coordinate transform of lmfit.
    control=dynamics is None
    obs,se=training[:,2:4].T if control else training[:,:2].T
    lower=np.zeros(4) if control else np.array([0.,0.,1e-5,1e-5])
    def unpack(p):
        return lower+np.hypot(1.,p)-1.
    wave=stimulus(len(obs))
    def objective(p):
        v=unpack(p)
        if np.any(v[:3]<=0):
            return 1e30
        dyn,gate=(v,None) if control else (dynamics,v)
        prediction=simulate(wave,scale,FIT_HZ,dyn,gate).mean(1)
        residual=(prediction-obs)/se
        return float(residual@residual+PENALTY*v.sum())
    x0=np.sqrt((np.asarray(initial)-lower+1.)**2-1)
    sol=minimize(objective,x0,method="L-BFGS-B")
    return dict(values=unpack(sol.x).tolist(),start=list(initial),objective=float(sol.fun),
                success=bool(sol.success),message=str(sol.message),iterations=int(sol.nit))


def fit(training,decay):
    if training.shape!=(CUTOFF,4):
        raise ValueError("Only samples through stimulus offset can enter the optimizer")
    scale=inputs()
    kd=fit_segment(training,[decay,.2,2.,1.],scale)
    wt=fit_segment(training,[1.5,15.,.5,.03],scale,kd["values"])
    return kd,wt


def upper_bound(dynamics,gate):
    """Earliest possible 50% escape in the continuous model at input ≤ 1."""
    decay,rise=dynamics[:2]
    threshold=effective(gate,FIT_HZ)
    if threshold<=0:
        return 0.
    if threshold>=decay/rise:
        return None
    return -decay*math.log1p(-threshold*rise/decay)
