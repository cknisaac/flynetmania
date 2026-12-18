"""Necessary conditions and non-identifiability checks. No inferred dose per spike."""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lfilter

from .pulse import config, checkpoint, record
from .olfactory import OUT as FIRST, sources, CLOCKS, rest_trials
from .anatomy import digest
from .tonic import LAMBDA, TAU, DT

OUT = Path("results/receptor-001")
K = np.array([.3,.61,.4,.5,.0567,7.37])
PEAKS = np.array([.05,.09])


def signal(events, start, rate):
    # c after spike at left edge. m is continuous across the spike.
    n = start + 5000
    a = np.exp(-LAMBDA*DT)
    h = 1/TAU
    q = np.exp(-h*DT)
    b = h*(a-q)/(h-LAMBDA)
    u = np.bincount(events,minlength=n)[:n].astype(float)
    u[0] += rate/LAMBDA
    c = lfilter([1.],[1.,-a],u)
    m = lfilter([0.,b],[1.,-q],c,zi=[rate/LAMBDA])[0]
    # Integral of filtered drive m. m' = (c-m)/tau.
    end = q*m[-1]+b*c[-1]
    integral = c[start:].sum()*(1-a)/LAMBDA - TAU*(end-m[start])
    return c[start:],integral


def feasible(a,b):
    """Intersection of a - gain*b <= 0, gain >= 0."""
    a,b = np.broadcast_arrays(a,b)
    lo = max(0., float(np.max(a[b>0]/b[b>0],initial=0)))
    hi = float(np.min(a[b<0]/b[b<0],initial=np.inf))
    return dict(lower=lo,upper=hi if np.isfinite(hi) else None,
                possible=bool(lo<=hi and not np.any(a[b==0]>0)))


def retention(obs):
    # Piecewise opposing change between observations. No NO delay is inferred.
    early,late = np.mean(obs,0)
    if not early < late < 0:
        raise ValueError("The two point equivalence requires partial recovery")
    decay = -55 / np.log(late/early)
    opposing = late-early
    return np.array([decay,opposing]), np.array([[early,early*np.exp(-55/decay)],
                                                 [early,early+opposing]])


def summarize(data):
    x,y = data["shock4_c"], data["shock5_c"]
    rest = data["rest_c"][:,0]
    feed = data["sucrose5_c"]
    def pairs(a,b):
        # Count pairs in which every concentration sample of a exceeds b.
        return sum(int((b < row).all(-1).sum()) for row in a.reshape(-1,5000))
    summary = dict(over_rest=[pairs(feed,rest)],rest_over_shock=[pairs(rest,x),pairs(rest,y)])
    for k in ("rest","shock4","shock5","sucrose5"):
        c = data[k+"_c"]
        summary[k] = {name:[float(v.min()),float(v.max())]
                      for name,v in (("peak",c.max(-1)),("mean",c.mean(-1)))}
    return summary


def study(verify=False):
    g,rates,sha = sources()
    ends = [rates.min(),rates.max()]
    blocks,other = rest_trials(g)
    cfg = dict(config(sha), design=digest(Path("research/RECEPTOR_GATE.md")),
               baseline=digest(FIRST/"states.npz"), EC50_uM=K.tolist(), peaks_uM=PEAKS.tolist(),
               pathways=["Dop1R1","Dop1R1-Gs","Dop2R-506/461","Dop2R-606","Dop1R2-Gq","Dop1R2-Gs"])
    checkpoint(OUT,cfg,verify)
    data = dict(optical=PEAKS[:,None]/(PEAKS[:,None]+K))
    thresholds = K[:2,None]/K[None,2:4]
    with np.load(FIRST/"states.npz") as z:
        obs = z["mbon"][:,2:]
        for k in ("rest",*CLOCKS):
            if k == "rest":
                events = [v for block in blocks for v in block]
                init = [[r,*ends] for r in other.ravel()]
                start = 0
            else:
                name,start,n = CLOCKS[k]
                events = [g["PPL103",name,i+1][1] for i in range(n)]
                init = [ends]*n
            values = [[signal(t,start,r) for r in initial] for t,initial in zip(events,init,strict=True)]
            c = np.array([[v[0] for v in row] for row in values])
            a = np.array([[v[1] for v in row] for row in values])
            if k in ("rest","shock5"):
                np.testing.assert_allclose(c[:,:,-1]*np.exp(-LAMBDA*DT),z[k][...,5],atol=1e-8)
            d = a[...,None]-z[k][...,6:]
            assert (d > 0).all()
            data.update({k+"_c":c,k+"_a":a,k+"_d":d})
    refa = np.mean([data[k+"_a"].mean() for k in ("shock4","shock5")])
    refd = np.mean([data[k+"_d"][...,0].mean() for k in ("shock4","shock5")])
    def flatten(v):
        return np.r_[v[:,0].ravel(),v[:,1:,1:3].ravel()]
    d = flatten(data["rest_d"])
    a = flatten(np.broadcast_to(data["rest_a"][...,None],data["rest_d"].shape))
    bounds = feasible(np.r_[a+.05*refa,-a+.05*refa,refa],
                      np.r_[d+.05*refd,-d+.05*refd,refd])
    A,B = [],[]
    for k in CLOCKS:
        sign = -1 if k=="sucrose5" else 1
        b = data[k+"_d"].mean(0)
        A.extend((sign*np.broadcast_to(data[k+"_a"].mean(0)[:,None],b.shape)).ravel())
        B.extend((sign*b).ravel())
    params,pred = retention(obs)
    data["held_out"] = np.array([retention(np.delete(obs,i,axis=0))[1] for i in range(len(obs))])
    np.testing.assert_allclose(data["held_out"][:,0], data["held_out"][:,1], atol=1e-12)
    result = dict(rate_ratio=ends[1]/ends[0],EC50_ratios=thresholds.tolist(),
                  separated=int((thresholds>ends[1]/ends[0]).sum()),trajectory=summarize(data),
                  drift=bounds,direction=feasible(np.array(A),np.array(B)),
                  descriptive_tau_minutes=params[0],opposing_increment=params[1],
                  fitted=pred.tolist(),loo_rmse=np.sqrt(np.mean((data["held_out"]-obs[:,None])**2,axis=(0,2))).tolist())
    record(OUT,data,result,verify)


if __name__=="__main__":
    study("--verify" in sys.argv)
