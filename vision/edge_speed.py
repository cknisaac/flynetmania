"""Bounded speed sensitivity test and direct verification of checkpoint 001."""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

from .ensemble import Models, NAMES
from .validate import CHANNELS, DIRECTIONS, TRIALS, digest, flyvis, movie, save


def sweep(name, speed):
    # Crossing at the middle pixel boundary. Keep a grey lead-in and full exit.
    mid = max(50, math.ceil(208*200/speed)+8)
    if speed == 1000:
        return movie(**TRIALS[name]), mid
    frames = np.full((2*mid, 416, 416), 0.5, np.float32)
    if name != "blank":
        pol, direction = name.split("_")
        for t in range(len(frames)):
            n = min(416, max(0, 208+round((t-mid)*speed/200)))
            if n == 0:
                continue
            plane = frames[t].T if direction in ("right", "left") else frames[t]
            line = plane[:n] if direction in ("down", "right") else plane[-n:]
            line[:] = 1.0 if pol == "on" else 0.0
    return frames, mid


def run(ensemble, dest):
    dest.mkdir(parents=True, exist_ok=False)
    models = Models()
    sensor = models.eye
    mask = np.linalg.norm(sensor.yx - 208, axis=1) <= 16
    names = [n for n in NAMES if not n.startswith("flash")]
    outputs, report = {}, {"steps": {}, "pixels": {}, "checkpoint": models.hashes[0]}
    for speed in (1000, 325, 169):
        for dt in (5, 2.5):
            key = f"{speed}_{dt}"
            traces = {}
            for name in names:
                x, mid = sweep(name, speed)
                report["pixels"][f"{name}_{speed}"] = digest(x)
                sensor.reset(dt/1000)
                parts = []
                for start in range(0, len(x), 50):
                    _, a = sensor.read(x[start:start+50])
                    parts.append(a[:, :, mask].copy())
                outputs[f"{name}_{key}"] = np.concatenate(parts)
                traces[name] = outputs[f"{name}_{key}"].mean(-1)[mid-20:mid+40]
            margins = {}
            for i, cell in enumerate(CHANNELS[2:]):
                def peak(name):
                    return float(np.max((traces[name]-traces["blank"])[:, i+2]))
                d, opp = DIRECTIONS[i%4], DIRECTIONS[(i%4)^1]
                pol, other = ("on", "off") if i < 4 else ("off", "on")
                p = peak(f"{pol}_{d}")
                margins[cell] = dict(direction=p-peak(f"{pol}_{opp}"),
                                     contrast=p-peak(f"{other}_{d}"))
            report["steps"][key] = margins
            print(key, "T4d", margins["T4d"], flush=True)
    np.savez_compressed(dest/"traces.npz", **outputs)
    with np.load(dest/"traces.npz") as saved:
        for k in outputs:
            np.testing.assert_array_equal(outputs[k], saved[k])
    # The baseline has already built the shared anatomy cache on Windows.
    view = flyvis.NetworkView("flow/0000/001")
    if hashlib.sha256(Path(view.get_checkpoint()).read_bytes()).hexdigest() != models.hashes[1]:
        raise ValueError("Unexpected checkpoint")
    sensor.net = view.init_network().eval()
    sensor.warm.clear()
    errors = {}
    with np.load(ensemble/"001.npz") as data:
        for name in names:
            sensor.reset()
            _, a = sensor.read(movie(**TRIALS[name]))
            saved = data["centers"][0, NAMES.index(name)]
            errors[name] = float(np.max(np.abs(a[:, :, mask]-saved)))
            np.testing.assert_allclose(a[:, :, mask], saved, atol=1e-4)
    report["direct_reload_max_error"] = errors
    save(dest/"report.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
