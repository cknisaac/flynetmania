"""Causal audio transduction for the FlyWire auditory input."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

CACHE = Path(".cache/visual-002")
SAMPLE_RATE = 8000


def waveform(duration_ms, seed):
    """Original percussion on the fixed lane grid, independent of note events."""
    if duration_ms < 0 or int(duration_ms) != duration_ms:
        raise ValueError("duration_ms must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    n = int(duration_ms) * (SAMPLE_RATE // 1000)
    out = np.zeros(n, dtype=np.float64)
    for t in range(800, int(duration_ms), 125):
        size = min(int(.085 * SAMPLE_RATE), n - t * 8)
        u = np.arange(size) / SAMPLE_RATE
        noise = rng.standard_normal(size)
        if (t - 800) % 500 == 0:
            sound = np.sin(2*np.pi*(160*u + 38*(1-np.exp(-u/.018))))
            sound *= np.exp(-u/.035)
        elif (t - 800) % 250 == 0:
            sound = .65*noise*np.exp(-u/.014) + .25*np.sin(2*np.pi*310*u)*np.exp(-u/.025)
        else:
            sound = .28*noise*np.exp(-u/.008)
        sound *= np.minimum(u/.001, 1)
        out[t*8:t*8+size] += sound
    return np.clip(out, -1, 1).astype(np.float32)


@lru_cache(maxsize=4)
def _anatomy(cache):
    neurons = pd.read_csv(cache / "neurons.tsv", sep="\t", usecols=["root_id", "cell_type"], dtype={"root_id": "int64"}, low_memory=False)
    names = dict(zip(neurons.root_id, neurons.cell_type))
    ab = sorted(int(i) for i, name in names.items() if isinstance(name, str) and name.startswith(("JO-A", "JO-B")))
    source = set(ab)
    first = []
    file = cache / "connections_princeton.csv.gz"
    def chunks():
        return pd.read_csv(file, usecols=["pre_root_id", "post_root_id", "syn_count", "neuropil"], dtype={"pre_root_id": "int64", "post_root_id": "int64"}, chunksize=250000)
    for chunk in chunks():
        rows = chunk[chunk.pre_root_id.isin(source)]
        for r in rows.itertuples(index=False):
            if str(r.neuropil).startswith("AMMC"):
                first.append((int(r.pre_root_id), int(r.post_root_id), int(r.syn_count)))
    ammc = {b for _, b, _ in first}
    second = []
    for chunk in chunks():
        rows = chunk[chunk.pre_root_id.isin(ammc)]
        for r in rows.itertuples(index=False):
            if str(r.neuropil).startswith("WED"):
                second.append((int(r.pre_root_id), int(r.post_root_id), int(r.syn_count)))
    return ab, {i: names.get(i, "") for i in set(ab) | {v for a,b,_ in first + second for v in (a,b)}}, first, second


def transduce(audio, count, seed):
    """Causal filter bank and refractory stochastic spike generator at 1 ms."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1 or len(audio) % 8:
        raise ValueError("audio must be mono at 8000 Hz with whole milliseconds")
    if count < 0 or not np.isfinite(audio).all():
        raise ValueError("invalid input")
    rng = np.random.default_rng(seed)
    duration = len(audio) // 8
    if not count or not duration:
        return np.zeros((duration, count), np.float32)
    centers = np.linspace(110, 350, 6)
    envelopes = []
    for center in centers:
        sos = butter(2, [center*.8, center*1.2], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        filtered = sosfilt(sos, audio)
        envelopes.append(np.sqrt(np.mean(filtered.reshape(-1, 8)**2, axis=1)))
    band = np.asarray(envelopes)
    preferred = np.arange(count) % len(centers)
    gains = rng.uniform(.7, 1.3, count)
    rates = np.minimum(0.45, band[preferred].T * gains * 5)
    draws = rng.random((duration, count))
    spikes = np.zeros((duration, count), dtype=np.float32)
    last = np.full(count, -100, dtype=np.int64)
    for t in range(duration):
        fired = (draws[t] < rates[t]) & (t-last >= 3)
        spikes[t] = fired
        last[fired] = t
    return spikes


def build(root_ids, duration_ms, seed, cache=CACHE):
    """Return brain-vector indices, per-ms spikes and JSON-safe anatomy audit."""
    ab, names, first, second = _anatomy(Path(cache))
    roots = np.asarray(root_ids)
    lookup = {int(root): i for i, root in enumerate(roots)}
    missing = [i for i in ab if i not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} auditory roots absent from brain")
    indices = np.array([lookup[i] for i in ab], dtype=np.int64)
    drive = transduce(waveform(duration_ms, seed), len(indices), seed)
    audit = dict(version="FlyWire FAFB v783", roots=[str(i) for i in ab],
                 cell_types=[names[i] for i in ab],
                 pathway_types={str(i): str(n) for i,n in names.items() if isinstance(n, str)},
                 jo_ammc=[[str(a), str(b), n] for a,b,n in first],
                 ammc_wed=[[str(a), str(b), n] for a,b,n in second],
                 caveat="Annotation-based paths; filter gains and spike encoding are phenomenological.")
    return indices, drive, audit
