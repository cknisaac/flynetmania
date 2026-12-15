"""Record the sensitivity grid and held-out comparisons for individual FlyVis models."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .ensemble import Models
from .probes import audit, cases, N_FRAMES, square
from .validate import CHANNELS, digest, movie, save


def check(sensor):
    frames = movie("spot", "down")
    sensor.reset()
    retina, response = sensor.read(frames)
    for t, pos in ((30, -100), (50, 0), (70, 100)):
        centroid = np.average(sensor.yx, axis=0, weights=retina[t]-0.5)
        assert np.max(np.abs(centroid-[208+pos, 208])) < 7
    sensor.reset()
    _, first = sensor.read(frames[:47])
    _, rest = sensor.read(frames[47:])
    delta = float(np.max(np.abs(response-np.concatenate([first, rest]))))
    sensor.reset()
    frames[47:] = 0
    _, changed = sensor.read(frames)
    before = float(np.max(np.abs(response[:47]-changed[:47])))
    after = float(np.max(np.abs(response[47:]-changed[47:])))
    assert max(delta, before) <= 1e-4 and after > 1e-3
    return dict(chunk_error=delta, future_effect_on_past=before, effect_after_change=after)


def record(folder, summary):
    selected = json.loads(summary.read_text())["comparison"]
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    models = Models()
    spec = list(cases())
    save(folder/"cases.json", spec)
    metadata = dict(fps=200, n_frames=N_FRAMES, channels=CHANNELS, learning=False,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    selection=digest(np.frombuffer(summary.read_bytes(), dtype=np.uint8)),
                    models={})
    save(folder/"manifest.json", metadata)
    for k in ([0] if selected is None else [0, selected]):
        sensor = models.select(k)
        key = f"{k:03d}"
        run = dict(sha256=models.hashes[k], integrity=check(sensor), chunks={})
        metadata["models"][key] = run
        sensor.reset()
        _, blank = sensor.read(movie("blank", frames=N_FRAMES))
        np.save(folder/f"{key}_blank.npy", blank)
        for start in range(0, len(spec), 48):
            trials = spec[start:start+48]
            last, peaks, screens, retina, trace = [], [], [], [], []
            for case in trials:
                frames = square(**case["args"])
                sensor.reset()
                r, a = sensor.read(frames)
                if not np.isfinite(a).all():
                    raise ValueError(case)
                last.append(a[-1].copy())
                retina.append(r[-1].copy())
                peaks.append(np.max(np.abs((a-blank)[:, 2:])))
                trace.append(a[:, :, 360].copy())
                screens.append(digest(frames))
            name = f"{key}_{start:04d}.npz"
            path = folder/name
            np.savez_compressed(path, final=last, peaks=peaks, retina=retina, center=trace,
                                screens=screens)
            run["chunks"][name] = digest(np.frombuffer(path.read_bytes(), dtype=np.uint8))
            save(folder/"manifest.json", metadata)
            print(key, start+len(trials), flush=True)


def analyze(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    spec = json.loads((folder/"cases.json").read_text())
    if spec != list(cases()):
        raise ValueError("Stimulus generator changed")
    hashes = [digest(square(**entry["args"])) for entry in spec]
    for k, info in meta["models"].items():
        chunks = []
        for name, expected in info["chunks"].items():
            path = folder/name
            if digest(np.frombuffer(path.read_bytes(), dtype=np.uint8)) != expected:
                raise ValueError(name)
            with np.load(path) as f:
                chunks.append(dict(f))
        def join(key):
            return np.concatenate([c[key] for c in chunks])
        if join("screens").tolist() != hashes:
            raise ValueError("Movie replay mismatch")
        a = join("final")
        features = {"retina": join("retina"), "motion": a[:, 2:].reshape(len(a), -1),
                    "all": a.reshape(len(a), -1)}
        results = audit(spec, features, join("peaks"))
        save(folder/f"{k}_results.json", results)
        print(k, sum(g["passed"] for g in results["grid"]), "grid cells passed")
        for task, scores in results["pairs"].items():
            print(task, {key: v["accuracy"] for key, v in scores.items()})


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--verify-only" not in sys.argv:
        record(folder, Path(sys.argv[2]))
    analyze(folder)
