"""Read-only time resolution diagnostic. All timestamp selection is offline."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .probes import predict
from .projection import project_activity

SPEEDS = (169, 325, 1000)
SEEDS = (818, 819, 820)
STATES = Path("results/projection-001/states.npz")


def recipes():
    rng = np.random.default_rng(970)
    for speed in SPEEDS:
        for i in range(200):
            yield dict(speed=speed, crossing=int(rng.integers(48, 89)),
                       width=int(rng.choice([20, 26, 32, 40, 52])),
                       x=int(rng.integers(178, 239)), y=int(rng.integers(180, 237)),
                       level=float(rng.uniform(0.75, 1)))


def render(spec, stripe_only=False):
    y, x, half = spec["y"], spec["x"], spec["width"]//2
    t0 = spec["crossing"]
    pixels = np.full((t0+1, 416, 416), 0.5, dtype=np.float32)
    pixels[:, y-2:y+2] = 0.15
    if not stripe_only:
        for t in range(t0+1):
            cy = y+round((t-t0)*spec["speed"]/200)
            if cy+half > 0:
                pixels[t, max(0, cy-half):cy+half, x-half:x+half] = spec["level"]
    return pixels


def record(folder):
    from .frontend import Vision, SHA256
    from .validate import save
    folder.mkdir(parents=True, exist_ok=False)
    sensor = Vision()
    manifest = dict(git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    checkpoint=SHA256, projection=hashlib.sha256(STATES.read_bytes()).hexdigest(),
                    frames_per_second=200, policy=False, cases=list(recipes()), chunks={})
    save(folder/"manifest.json", manifest)
    _, blank = sensor.read(np.full((90,416,416), 0.5, dtype=np.float32))
    np.save(folder/"blank.npy", blank)
    for start in range(0, 600, 20):
        ret, out, control, hashes = [], [], [], []
        for spec in manifest["cases"][start:start+20]:
            for stripe_only in (False, True):
                pixels = render(spec, stripe_only)
                sensor.reset()
                r, a = sensor.read(pixels)
                ix = [-9,-5,-1]
                if stripe_only:
                    control.append(a[ix])
                else:
                    out.append(a[ix])
                    ret.append(r[ix])
                    hashes.append(hashlib.sha256(memoryview(pixels)).hexdigest())
        path = folder/f"{start:03d}.npz"
        np.savez_compressed(path, retina=ret, activity=out, stripe=control, pixels=hashes)
        manifest["chunks"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        save(folder/"manifest.json", manifest)
        print(start+20, flush=True)


def compare(data):
    scores = {}
    groups = data.reshape(3, 200, 3, -1)
    for speed, subset in zip((*SPEEDS, "mixed"), (*np.split(groups, 3), groups), strict=True):
        metrics = []
        for t in (0, 1):
            a = subset[:, :100, t:t+2].reshape(-1, groups.shape[-1])
            b = subset[:, 100:, t:t+2].reshape(-1, groups.shape[-1])
            correct = predict(a, b, "ridge") == np.tile([0,1], len(b)//2)
            metrics.append(float(correct.mean()))
        scores[str(speed)] = metrics
    return scores


def analyze(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["cases"] == list(recipes())
    assert manifest["projection"] == hashlib.sha256(STATES.read_bytes()).hexdigest()
    parts = []
    for name, sha in manifest["chunks"].items():
        path = folder/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with np.load(path) as f:
            parts.append(dict(f))
    def join(key):
        return np.concatenate([part[key] for part in parts])
    hashes = join("pixels")
    assert len(hashes) == 600
    for spec, sha in zip(recipes(), hashes, strict=True):
        assert hashlib.sha256(memoryview(render(spec))).hexdigest() == sha
    ix = np.array([r["crossing"] for r in recipes()])[:, None] + np.array([-8,-4,0])
    neutral = np.load(folder/"blank.npy")
    blank = neutral[ix]
    x = join("activity")
    scores = dict(retina=compare(join("retina")), motion=compare(x[:,:,2:]),
                  all=compare(x), blank=compare(blank), stripe=compare(join("stripe")))
    with np.load(STATES) as f:
        weights = {k:f[k] for k in f if "response" not in k}
    saved = {}
    for seed in SEEDS:
        for kind in ("combined", "shuffled", "random", "stripe"):
            key = f"{kind}_{seed}"
            # Fixed reference from the 41-frame projection calibration. No clock input.
            source = join("stripe") if kind == "stripe" else x
            y = project_activity((source-neutral[40]).reshape(-1,10,721), weights, seed,
                                 "combined" if kind == "stripe" else kind)
            scores[key] = compare(y)
            saved[key] = y.reshape(600,3,-1).astype(np.float32)
    np.savez_compressed(folder/"kc.npz", **saved)
    (folder/"scores.json").write_text(json.dumps(scores, indent=2)+"\n")
    for key, values in scores.items():
        print(key, values)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if "--verify-only" not in sys.argv:
        record(target)
    analyze(target)
