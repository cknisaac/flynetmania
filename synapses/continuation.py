"""Dependence of the asymptotic crossed response on post-record firing."""
import numpy as np

from .tonic import TAU, LAMBDA, DT


def future(events, seconds, rate):
    """Discounted effect per unit residual visual trace, excluding existing dopamine."""
    events = np.asarray(events) * DT
    if seconds < 0 or np.any(events < 0) or np.any(events >= seconds):
        raise ValueError("Spikes must occur during the continuation")
    spikes = np.exp(-events / TAU).sum()
    return (spikes + np.asarray(rate) * TAU * np.exp(-seconds / TAU)) / (LAMBDA + 1 / TAU)


def limits(fast, pre, drive, discounted):
    """Independent pre-history x future x alignment x slot."""
    existing = drive / (LAMBDA + 1 / TAU)
    load = existing[:, None] + np.asarray(discounted)[None, :]
    return fast[:, None] - load[:, :, None, None] * pre


def criteria(curves):
    """Input axes are initial rate, future, alignment and replay frame."""
    top = curves.max(axis=-1)
    valid = (top > 0) & ((curves == top[..., None]).sum(-1) == 1)
    times = np.where(valid, 5 * (curves.argmax(axis=-1) + 1), -1)
    sign = (curves.mean(-1) > 0).all(axis=-1)
    ordered = valid.all(-1) & (np.diff(times, axis=-1) > 0).all(-1)
    same = (times[0] == times[1]).all(-1)
    passes = sign.all(0) & ordered.all(0) & same
    return sign, ordered, passes, times
