"""Control solutions for the unsaturated continuous learning rule."""
import numpy as np

from .clearance import DT, LAMBDA, TAU

FRAME = 5 * DT


def filters(x, frames):
    """First and second exponential filters of a piecewise constant visual stream."""
    if not 0 < frames <= len(x):
        raise ValueError("Endpoint outside the movie")
    age = np.arange(frames, -1, -1) * FRAME / TAU
    decay = np.exp(-age)
    return np.stack((np.diff(decay), np.diff((1 + age) * decay))) @ x[:frames]


def constant(x, frames, rate):
    """Last axis is cell. Axis before it holds fast and transmitted changes."""
    return np.asarray(rate)[..., None, None] * (TAU / LAMBDA) * filters(x, frames)


def final_drive(events, end_ms, rate):
    """Include every prior spike. Time indices refer to the start of each bin."""
    events = np.asarray(events)
    if np.any(events >= end_ms) or np.any(events < 0):
        raise ValueError("Spikes outside the recording")
    return (np.asarray(rate) / LAMBDA * np.exp(-LAMBDA * DT * end_ms)
            + np.exp(-LAMBDA * DT * (end_ms - events)).sum())


def recovery(changes, pre, drive, rate, seconds):
    """No more visual input. Resume constant release without resetting the state."""
    if seconds < 0:
        raise ValueError("Negative elapsed time")
    h = 1 / TAU
    k = LAMBDA + h
    b = np.asarray(rate)[..., None] / LAMBDA
    a = pre * b * TAU
    d = pre * (np.asarray(drive)[..., None] - b) / k
    fast, transmitted = changes[..., 0, :], changes[..., 1, :]
    limit = fast - a - d
    e = np.exp(-seconds * h)
    g = np.exp(-seconds * k)
    f = limit + a * e + d * g
    w = limit + (transmitted - limit) * e + a * h * seconds * e + d * h * (e - g) / LAMBDA
    return np.stack((f, w), axis=-2), limit
