"""Local, compartment-specific efficacy changes. All times are in seconds."""
import math
import numpy as np
from numba import njit

TAU = 5.
MAX = .05


@njit(cache=True)
def evolve(w, transmitted, derivative, dt):
    """Exact bounded Eq. 4 and induction for constant inputs and equal taus."""
    if derivative==0.:
        return w, w+(transmitted-w)*math.exp(-dt/TAU)
    limit = MAX if derivative>0 else 0.
    fraction = (limit-w)/(TAU*derivative)
    hit = fraction <= -math.expm1(-dt/TAU)
    t = -math.log1p(-fraction)*TAU if hit else dt
    z = t/TAU
    a = math.exp(-z)
    b = -math.expm1(-z)
    # Integral of u(s) = derivative exp(-s/tau) against the induction kernel.
    y = transmitted+(w-transmitted)*b + TAU*derivative*(b-z*a)
    if hit:
        return limit, limit+(y-limit)*math.exp(-(dt-t)/TAU)
    return min(MAX,max(0.,w+TAU*derivative*b)),y


@njit(cache=True)
def advance(source,drive,pre,mod,fast,weight,mask,dt,discrete):
    """No key, chart, prediction, pattern ID or motor information enters."""
    for j in range(len(drive)):
        for i in range(len(source)):
            if not mask[j,i]:
                continue
            u = source[i]*mod[j]-drive[j]*pre[i]
            if discrete:
                y = weight[j,i]
                # The reference caps the positive rate before applying dt.
                fast[j,i] = max(0.,y+dt*min(u,MAX-y))
                weight[j,i] += (fast[j,i]-y)*dt/TAU
            else:
                fast[j,i],weight[j,i] = evolve(fast[j,i],weight[j,i],u,dt)
    amount = dt/TAU if discrete else -math.expm1(-dt/TAU)
    for i in range(len(pre)):
        pre[i] += (source[i]-pre[i])*amount
    for j in range(len(mod)):
        mod[j] += (drive[j]-mod[j])*amount


@njit(cache=True)
def series(kc,dopamine,connections,mask,dt,discrete,initial):
    """Return evoked input before each update and every efficacy state."""
    steps = len(kc)
    m,n = connections.shape
    if (dt<=0 or dt>TAU or (discrete and dt>1.) or initial<0 or initial>MAX or
        kc.shape!=(steps,n) or dopamine.shape!=(steps,m) or mask.shape!=(m,n)):
        raise ValueError("Invalid pairing protocol")
    if np.any(mask & (connections==0)):
        raise ValueError("Plasticity requires an anatomical connection")
    fast = np.where(connections>0,initial,0.)
    weight = fast.copy()
    pre,mod = np.zeros(n),np.zeros(m)
    history = np.empty((steps+1,m,n))
    history[0] = weight
    response = np.zeros((steps,m))
    for t in range(steps):
        for j in range(m):
            for i in range(n):
                response[t,j] += connections[j,i]*weight[j,i]*kc[t,i]
        advance(kc[t],dopamine[t],pre,mod,fast,weight,mask,dt,discrete)
        history[t+1] = weight
    return history,response,fast,pre,mod
