"""Offline probes for a stationary retinal image versus causal motion history."""
from itertools import product

import numpy as np

WIDTHS = (2, 4, 8, 13, 26, 52)
SPEEDS = (200, 500, 1000, 2000, 4000, 8000)
OFFSETS = (-6, 0, 6, -4, 2, 4)
TASKS = ("position", "direction", "speed")
N_FRAMES = 41


def square(width, speed, x=0, y=0, value=1.0):
    """End a 200 Hz sweep at (208+x,208+y). Negative speed moves upwards."""
    out = np.full((N_FRAMES, 416, 416), 0.5, dtype=np.float32)
    left = 208+x-width//2
    for t in range(N_FRAMES):
        top = 208+y-width//2+round((t+1-N_FRAMES)*speed/200)
        if top < 416 and top+width > 0:
            out[t, max(0, top):top+width, left:left+width] = value
    return out


def cases():
    for width, speed, x, label in product(WIDTHS, SPEEDS, OFFSETS, (0, 1)):
        yield dict(task="grid", group=f"{width}-{speed}", label=label,
                   test=x in OFFSETS[3:], args=dict(width=width, x=x,
                   speed=speed if label else -speed))
    rng = np.random.default_rng(818)
    for task in TASKS:
        for pair in range(200):
            x = int(rng.integers(-30, 31))
            y = int(rng.integers(-5, 6))
            width = int(rng.choice([20, 26, 32, 39, 52]))
            value = float(rng.uniform(0.75, 1))
            speed = int(rng.integers(600, 1401))
            for label in (0, 1):
                dy = (label*2-1)*7 if task == "position" else 0
                v = {"position": speed, "direction": speed*(2*label-1),
                     "speed": speed*(0.6 if label == 0 else 1.4)}[task]
                yield dict(task=task, group=pair, label=label, test=pair >= 100,
                           args=dict(width=width, x=x, y=y+dy, speed=v, value=value))


def predict(train, test, method):
    """Pairs are stored in label order. Decisions use no pair identity at test."""
    train, test = train.astype(float), test.astype(float)
    if method == "centroid":
        centroids = np.stack([train[i::2].mean(0) for i in range(2)])
        scores = -np.sum((test[:, None, :] - centroids)**2, axis=2)
        return np.argmax(scores, axis=1)
    if method != "ridge":
        raise ValueError(method)
    # Fixed dual ridge with intercept and 1% mean self-similarity regularizer.
    center = train.mean(0)
    x = train-center
    gram = x @ x.T
    ridge = max(1e-12, 0.01*gram.diagonal().mean())
    beta = np.linalg.solve(gram+ridge*np.eye(len(gram)), np.tile([-1., 1.], len(x)//2))
    return ((test-center) @ (x.T @ beta) > 0).astype(int)


def audit(records, features, peak):
    results = {"grid": [], "pairs": {}}
    for w, s in product(WIDTHS, SPEEDS):
        ix = [i for i, r in enumerate(records) if r["group"] == f"{w}-{s}"]
        x = features["motion"][ix]
        assert [records[i]["test"] for i in ix] == [False]*6 + [True]*6
        pred = predict(x[:6], x[6:], "centroid")
        correct = int((pred == np.tile([0, 1], 3)).sum())
        strength = float(peak[ix[6:]].min())
        results["grid"].append(dict(width=w, speed=s, correct=correct,
                                    min_peak=strength, passed=correct == 6 and strength > 0.01))
    for task in TASKS:
        ix = [i for i, r in enumerate(records) if r["task"] == task]
        assert [records[i]["test"] for i in ix] == [False]*200 + [True]*200
        results["pairs"][task] = {}
        for key, data in features.items():
            x = data[ix]
            if key == "retina" and task != "position":
                np.testing.assert_array_equal(x[::2], x[1::2])
            pred = predict(x[:200], x[200:], "ridge")
            hits = pred == np.tile([0, 1], 100)
            results["pairs"][task][key] = dict(correct=int(hits.sum()),
                both_correct=int(hits.reshape(-1, 2).all(1).sum()),
                accuracy=float(hits.mean()), predictions="".join(map(str, pred)))
    return results
