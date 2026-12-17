"""Impulse release and order-sensitive synaptic induction at vanishing release gain."""
import math
import numpy as np
from numba import njit
from .plasticity import TAU

# Shin et al. (2020), Fig. 7. µM, µM/s, µM after single optical stimulation.
HEEL=(.23,.12,.05)
TIP=(.25,.19,.03)
DT=.001
LAMBDA=HEEL[1]/HEEL[0]


def kinetics(k,v,peak):
    return dict(k=k,v=v,peak=peak,half_s=(peak/2+k*math.log(2))/v,
                fastest=v/k,remaining_200ms=math.exp(-.2*v/k))


def constants():
    """Analytic coefficients of the three exponential terms, per 1 ms bin."""
    h=1/TAU
    r=LAMBDA
    q=math.exp(-h*DT)
    a=math.exp(-r*DT)
    def factors(b):
        integral=-math.expm1(-b*DT)/b
        memory=DT*q if b==h else q*math.expm1((h-b)*DT)/(h-b)
        return np.array([integral,integral-memory])
    pair=factors(h)
    cross=(r*factors(r)-h*pair)/(h-r)
    history=factors(h+r)
    return np.array([q,a,h*(a-q)/(h-r),*pair,*cross,*history])


@njit(cache=True)
def _run(x,spikes,start,rate,record,coeff):
    # x is the 200 Hz projected movie. Before start it is zero (gray reference).
    # Local derivative = x*m - c*p, with p and m the filtered visual and DA traces.
    q,a,b,f0,w0,f1,w1,f2,w2=coeff
    n=len(spikes)
    m=c=rate/LAMBDA
    slots=x.shape[1]
    fast=np.zeros(slots)
    transmitted=np.zeros(slots)
    pre=np.zeros(slots)
    frames=n+1 if record else 0
    signal=np.zeros((frames,2))
    states=np.zeros((frames,3,slots))
    if record:
        signal[0,0]=c
        signal[0,1]=m
    snapshots=np.empty((2,2,slots))
    for i in range(n):
        c+=spikes[i]
        if i>=start:
            sample=x[(i-start)//5]
            for j in range(slots):
                value=sample[j]
                term=value*m
                product=value*c
                residual=(value-pre[j])*c
                transmitted[j]+=(1-q)*(fast[j]-transmitted[j])+w0*term+w1*product+w2*residual
                fast[j]+=f0*term+f1*product+f2*residual
                pre[j]+=(1-q)*(value-pre[j])
        m=q*m+b*c
        c*=a
        if record:
            signal[i+1,0]=c
            signal[i+1,1]=m
            states[i+1,0]=fast
            states[i+1,1]=transmitted
            states[i+1,2]=pre
        if i+1==start+2000:
            snapshots[0,0]=fast
            snapshots[0,1]=transmitted
    snapshots[1,0]=fast
    snapshots[1,1]=transmitted
    return snapshots,signal,states


def run(movie,events,start,rate,duration,record=False):
    x=np.ascontiguousarray(movie,dtype=np.float64)
    idx=np.asarray(events)
    if (x.ndim!=2 or not x.shape[1] or np.any(x<0) or not np.isfinite(x).all()
        or not (0<=start<=duration-2000) or 5*len(x)<duration-start
        or not math.isfinite(rate) or rate<0 or idx.ndim!=1
        or not np.array_equal(idx,idx.astype(int)) or np.any(np.diff(idx)<=0)
        or np.any(idx<0) or np.any(idx>=duration)):
        raise ValueError("Expected a complete movie and sorted millisecond detections within the trial")
    counts=np.bincount(idx.astype(int),minlength=duration)
    return _run(x,counts,start,rate,record,constants())


def invariant(pop):
    """Two endpoint curves, three alignments each. Last axis is visual sample."""
    if pop.shape[-3:-1]!=(2,3) or not np.isfinite(pop).all():
        raise ValueError("Both rate limits and three shifts are required")
    peak=pop.max(-1,keepdims=True)
    valid=(peak[...,0]>0)&((pop==peak).sum(-1)==1)
    times=np.where(valid,5*(pop.argmax(-1)+1),-1)
    signs=np.all(pop.mean(-1)>0,axis=-1)
    order=np.all(valid,axis=-1)&np.all(np.diff(times,axis=-1)>0,axis=-1)
    same=np.all(times[...,0,:]==times[...,1,:],axis=-1)
    return times,signs,order,same&np.all(signs&order,axis=-1)
