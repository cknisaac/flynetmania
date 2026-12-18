"""One virtual switch. The policy has access only to current visual rates and scalar credit."""
import math

import numpy as np
from numba import njit
from .memory import LIMIT

WINDOWS = (15.5,37.5,70.5,100.5,124.5,161.5)
NAMES = ("Perfect","Great","Good","Ok","Meh","Miss")
UTILITY = np.array([1.,.8,.5,.2,.05,-1.])
BIAS = math.log(math.expm1(.005))


@njit(cache=True)
def judge(delta):
    """Pure mania tap window lookup. -1 is an unjudged DOWN."""
    for i, bound in enumerate(WINDOWS):
        if abs(delta) <= bound:
            return i
    return -1


@njit(cache=True)
def decide(x, weights, draw):
    logit = BIAS
    for i in range(len(weights)):
        logit += x[i]*weights[i]
    p = 1/(1+math.exp(-logit))
    return p, draw < p


@njit(cache=True)
def change(weights, eligibility, pulse, rate):
    for i in range(len(weights)):
        weights[i] = min(8.,max(-8.,weights[i]+rate*pulse*eligibility[i]))


@njit(cache=True)
def simulate(x, draws, initial, targets, labels, task, latency, feedback_delay,
             rate, tau, cost, binary, donor, trace_mode, codes, attenuate=False,
             ordered=False):
    """Event order at each 5 ms tick: decay, actuator, judge, scalar feedback, decision.

    task 0 is motor only, 1 is conditioning, 2 is OD9. The 5 ms loop is exact
    for these 5 ms aligned charts because a missed tap expires at +125 ms.
    """
    n, units = x.shape
    state = initial.copy()
    w = state[:units]
    value = state[units:units+LIMIT]
    familiarity = state[units+LIMIT:]
    latch = 0
    e = np.zeros(units)
    decay = math.exp(-5/tau)
    prob = np.full(n, -1., dtype=np.float32)
    taps = np.empty(n, dtype=np.int32)
    outcomes = np.full((len(targets),3),-1,np.int32)  # time, result, attributed DOWN
    snapshots = np.empty((len(targets)+1,len(state)),np.float32)
    snapshots[0] = state
    pulses = np.zeros(n)
    eligibility = np.empty((len(targets),units),np.float32)
    j = 0
    count = 0
    first = -1
    free = 0
    pending = -1
    last_rewarded_down = -1000
    prior_pulse = 0.
    prior_at = 0
    backward = 0.
    motor = 0.
    for f in range(n):
        t = (f+1)*5
        e *= decay
        motor *= decay
        event = t == pending
        emitted = 0.
        resolved = False
        if j < len(targets):
            target = targets[j]
            if task == 1:
                if event and target <= t < target+300 and first < 0:
                    first = t
                if t == target+300+feedback_delay:
                    wants_tap = labels[j] == (0 if j < 200 else 1)
                    correct = (first >= 0) == wants_tap
                    outcomes[j,0] = t
                    outcomes[j,1] = 0 if correct else 5
                    outcomes[j,2] = first
                    first = -1
                    emitted = 1. if correct else -1.
                    resolved = True
            elif task == 2:
                if t-target > WINDOWS[4]:
                    outcome = 5
                elif event:
                    outcome = judge(t-target)
                else:
                    outcome = -1
                if outcome >= 0:
                    outcomes[j,0] = t
                    outcomes[j,1] = outcome
                    if event and t-target <= WINDOWS[4]:
                        outcomes[j,2] = t
                    emitted = 1. if binary and outcome < 5 else UTILITY[outcome]
                    resolved = True
        pulse = donor[f] if len(donor) else emitted
        pulses[f] = pulse
        if ordered and pulse:
            prior_pulse, prior_at = pulse,t
        if len(codes) and event and rate:
            # Only self-generated DOWNs and scalar outcomes define recency.
            eta = rate
            if attenuate and pulse==0. and t-last_rewarded_down<=150:
                eta *= .1
            if pulse>0:
                last_rewarded_down = t
            target_value = pulse*math.exp(-latency/1000.)-backward if ordered else pulse
            value[latch] += eta*(target_value-cost-value[latch])
            familiarity[latch] += eta*(1-familiarity[latch])
        if trace_mode == 2:
            if rate and pulse:
                signed = e if motor > .1 else -e
                prediction = 0.
                for u in range(units):
                    prediction += w[u]*signed[u]/4
                change(w,signed,pulse-prediction,rate)
            if rate and event and cost:
                change(w,e,-cost,rate)
        else:
            if event:
                pulse -= cost
            if rate and pulse:
                change(w,e,pulse,rate)
        if resolved:
            snapshots[j+1] = state
            eligibility[j] = -e if trace_mode==2 and motor <= .1 else e
            j += 1
        if trace_mode == 2:
            e += (1-decay)*x[f]
        if t >= free and t+latency+10 <= n*5:
            if len(codes):
                code = codes[f]
                known = familiarity[code]
                broad = 0.
                for u in range(units):
                    broad += w[u]*x[f,u]
                logit = BIAS+(1-known)*broad+14*value[code]-5*known
                p = 1/(1+math.exp(-logit))
                tap = draws[f]<p
                if tap:
                    latch = code
                    if ordered:
                        backward = prior_pulse*math.exp(-(t-prior_at)/1000.)
            else:
                p, tap = decide(x[f],w,draws[f])
            prob[f] = p
            if trace_mode == 0:
                e += ((1. if tap else 0.)-p)*x[f]
            elif trace_mode == 1:
                e += (1. if tap else -.015)*x[f]
            if tap:
                motor = 1.
                taps[count] = t
                count += 1
                pending = t+latency
                free = pending+10+40
    if j != len(targets):
        raise ValueError("Stream ends before final judgment")
    return taps[:count],prob,outcomes,pulses,snapshots,eligibility,state


def play(x, targets=(), labels=(), *, task=0, seed=0, initial=None, latency=20,
         delay=0, rate=0., tau=100., cost=0., binary=False, donor=None,
         trace_mode=0, draws=None, codes=None, attenuate=False, ordered=False):
    width = x.shape[1]
    if ordered and (codes is None or attenuate):
        raise ValueError("Order assay requires local memory and unchanged repeat credit")
    if codes is not None:
        if (trace_mode!=2 or len(codes)!=len(x) or codes.dtype.kind not in "iu"
                or codes.min()<0 or codes.max()>=LIMIT):
            raise ValueError("Invalid visual memory")
        width += 2*LIMIT
    else:
        codes = np.empty(0,np.int32)
    if initial is None:
        initial = np.zeros(width)
    if draws is None:
        draws = np.random.default_rng(seed).random(len(x))
    if task == 2:
        raw = np.asarray(targets)
        if (raw.ndim != 1 or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
                or np.any(raw <= 0) or np.any(raw > len(x)*5) or np.any(raw % 5)):
            raise ValueError("Tap targets must be on the 5 ms grid inside the stream")
    targets = np.asarray(targets,dtype=np.int64)
    labels = np.asarray(labels,dtype=np.int64)
    if latency <= 0 or latency%5 or delay%5 or np.any(targets%5) or tau <= 0:
        raise ValueError("Use the 5 ms grid and positive decay")
    if task == 2 and np.any(np.diff(targets) <= 290):
        raise ValueError("Overlapping judgment windows are outside this tap study")
    if (task == 1 and len(labels)!=len(targets)) or len(draws)!=len(x):
        raise ValueError("Invalid input lengths")
    if donor is not None and len(donor)!=len(x):
        raise ValueError("Yoked stream length mismatch")
    if len(initial) != width:
        raise ValueError("Invalid policy size")
    out = simulate(x,draws,np.asarray(initial,dtype=float),targets,labels,task,
                   latency,delay,rate,tau,cost,binary,
                   np.empty(0) if donor is None else donor,trace_mode,codes,attenuate,ordered)
    result = dict(zip(("commands","prob","judgments","pulses","weights","traces","final"),out))
    result["down"] = result["commands"]+latency
    result["up"] = result["down"]+10
    return result
