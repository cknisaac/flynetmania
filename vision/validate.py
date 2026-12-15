"""Record both integration rates before computing any visual gate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .frontend import CHANNELS, MODEL, SHA256, Vision, flyvis
from .stimuli import movie

DIRECTIONS = ("left", "right", "up", "down")
TRIALS = {"blank": dict(kind="blank"), "still": dict(kind="stationary")}
for label, polarity in [("on", 1), ("off", -1)]:
    TRIALS[f"flash_{label}"] = dict(kind="flash", polarity=polarity)
    for direction in DIRECTIONS:
        TRIALS[f"{label}_{direction}"] = dict(kind="edge", direction=direction,
                                             polarity=polarity)
for direction in DIRECTIONS:
    TRIALS[f"spot_{direction}"] = dict(kind="spot", direction=direction)
for speed in (0.5, 1.5):
    TRIALS[f"speed_{speed}"] = dict(kind="spot", direction="down", speed=speed)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def record(folder):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    sensor = Vision()
    meta = dict(model=MODEL, checkpoint_sha256=SHA256, fps=200, warmup_ms=1000,
                flyvis=flyvis.__version__, torch=torch.__version__, seed=0,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                source={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(__file__).parent.glob("*.py")},
                channels=CHANNELS, trials=TRIALS, frames=100, resolution=[416, 416],
                learning=False, recordings={})
    np.save(folder / "centers.npy", sensor.yx)
    save(folder / "manifest.json", meta)
    for step in (5, 2.5):
        sensor.reset(step / 1000)
        for name, spec in TRIALS.items():
            sensor.reset(step / 1000)
            frames = movie(**spec)
            start = time.perf_counter()
            retina, activity = sensor.read(frames)
            elapsed = time.perf_counter() - start
            key = f"{name}_{step}"
            np.savez_compressed(folder / key, retina=retina, activity=activity)
            meta["recordings"][key] = dict(seconds=round(elapsed, 4),
                                           pixels=digest(frames), retina=digest(retina),
                                           activity=digest(activity))
            save(folder / "manifest.json", meta)
            print(key, round(elapsed, 3))
    return meta


def analyze(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    yx = np.load(folder / "centers.npy")
    central = np.linalg.norm(yx - 208, axis=1) <= 16
    result = {"central_receptors": int(central.sum()), "steps": {}}
    samples = {}
    for step in (5, 2.5):
        traces = {}
        for name, spec in meta["trials"].items():
            key = f"{name}_{step}"
            log = meta["recordings"][key]
            with np.load(folder / f"{key}.npz") as trial:
                eye, activity = trial["retina"], trial["activity"]
            if (digest(movie(**spec)) != log["pixels"] or digest(eye) != log["retina"]
                    or digest(activity) != log["activity"] or not np.isfinite(activity).all()):
                raise ValueError(f"Replay mismatch: {key}")
            traces[name] = activity[:, :, central].mean(axis=-1)
            if name.startswith(("speed", "spot")):
                samples[name] = (eye[50], activity[50, 2:])

        def peak(key, channel):
            curve = traces[key][:, channel]
            return float(curve[25:90].max() - curve[:8].mean())

        groups = {}
        for idx, cell in enumerate(CHANNELS[2:]):
            i = idx + 2
            pol, reverse = ("on", "off") if cell.startswith("T4") else ("off", "on")
            direction = DIRECTIONS[idx % 4]
            opposite = DIRECTIONS[(idx % 4) ^ 1]
            values = {d: peak(f"{pol}_{d}", i) for d in DIRECTIONS}
            diff = values[direction] - values[opposite]
            contrast = values[direction] - peak(f"{reverse}_{direction}", i)
            groups[cell] = dict(expected=direction, strongest=max(values, key=values.get),
                                peaks=values, direction_margin=diff, polarity_margin=contrast,
                                passed=diff > 0 and contrast > 0)
        flashes = {}
        for polarity in ("on", "off"):
            for i in (0, 1):
                curve = traces[f"flash_{polarity}"][:, i]
                response = np.abs(curve[20:40] - curve[:20].mean())
                flashes[f"{polarity}_{CHANNELS[i]}"] = dict(
                    latency_ms=int(response.argmax()+1)*5, amplitude=float(response.max()))
        blank = traces["blank"]
        still = traces["still"]
        checks = {}
        for name in ("spot_up", "speed_0.5", "speed_1.5"):
            x, a = samples["spot_down"]
            y, b = samples[name]
            if not np.array_equal(x, y):
                raise ValueError("Matched-frame probe differed at retina")
            checks[name] = float(np.sqrt(np.mean((a-b)**2)))
        result["steps"][str(step)] = dict(
            subtypes=groups, flashes=flashes,
            blank_max_drift=float(np.abs(blank - blank[0]).max()),
            still_peak=float(np.abs(still[20:80] - blank[20:80]).max()),
            still_sustained=float(np.abs(still[65:80] - blank[65:80]).max()),
            matched_frame_motion_rms_vs_down=checks)
    a, b = result["steps"].values()
    result["flash_stable"] = all(
        abs(a["flashes"][key]["latency_ms"] - b["flashes"][key]["latency_ms"]) <= 5
        and min(a["flashes"][key]["amplitude"], b["flashes"][key]["amplitude"]) > 1e-5
        for key in a["flashes"])
    result["edge_pass"] = all(g["passed"] for s in (a, b) for g in s["subtypes"].values())
    save(folder / "metrics.json", result)
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if "--verify-only" not in sys.argv:
        record(target)
    print(json.dumps(analyze(target), indent=2))
