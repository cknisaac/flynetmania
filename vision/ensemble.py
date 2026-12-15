"""Replay the original central visual measurements across the published ensemble."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import torch

from .frontend import CHANNELS, SHA256, Vision, flyvis
from .validate import DIRECTIONS, TRIALS, digest, movie, save

ARCHIVE = "71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1"
NAMES = [k for k in TRIALS if k.startswith(("blank", "flash", "on_", "off_"))]


class Models:
    def __init__(self):
        raw = (flyvis.root_dir / "results_pretrained_models.zip").read_bytes()
        if hashlib.sha256(raw).hexdigest() != ARCHIVE:
            raise ValueError("Archive differs from the official FlyVis v1.2.0 checksum")
        self.zip = ZipFile(io.BytesIO(raw))
        paths = [f"results/flow/0000/{k:03d}" for k in range(50)]
        if len({self.zip.read(p+"/_meta.yaml") for p in paths}) != 1:
            raise ValueError("Cannot reuse model architecture")
        self.blobs = [self.zip.read(p+"/chkpts/chkpt_00000") for p in paths]
        self.hashes = [hashlib.sha256(blob).hexdigest() for blob in self.blobs]
        if self.hashes[0] != SHA256:
            raise ValueError("Baseline has changed")
        self.eye = Vision()

    def select(self, k):
        params = torch.load(io.BytesIO(self.blobs[k]), map_location=flyvis.device,
                            weights_only=True)["network"]
        self.eye.net.load_state_dict(params, strict=True)
        self.eye.warm.clear()
        self.eye.reset()
        return self.eye


def scores(data):
    """data maps integration step in ms to [trial,time,channel,central position]."""
    records = []
    latency = []
    for step, array in data.items():
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite response")
        traces = dict(zip(NAMES, array.mean(axis=-1), strict=True))
        latency.append([])
        for flash in ("flash_on", "flash_off"):
            d = np.abs(traces[flash][20:40, :2] - traces[flash][:20, :2].mean(0))
            latency[-1].extend(np.where(d.max(0) > 1e-5, d.argmax(0)+1, np.nan))
        for i, name in enumerate(CHANNELS[2:]):
            pol, other = ("on", "off") if i < 4 else ("off", "on")
            d, opp = DIRECTIONS[i%4], DIRECTIONS[(i%4)^1]
            row = dict(step_ms=step, cell=name)
            for mode in ("original", "matched"):
                def peak(key):
                    x = traces[key][:, i+2]
                    base = x[:8].mean() if mode == "original" else traces["blank"][:, i+2]
                    return float((x-base)[25:90].max())
                stim = peak(f"{pol}_{d}")
                row[mode+"_direction"] = stim - peak(f"{pol}_{opp}")
                row[mode+"_contrast"] = stim - peak(f"{other}_{d}")
            records.append(row)
    passed = bool(np.all(np.abs(np.subtract(*latency)) <= 1))
    return records, passed


def summarize(folder):
    rows, eligible = [], []
    original, contrast = [], []
    for k in range(50):
        with np.load(folder/f"{k:03d}.npz") as f:
            if digest(f["centers"]) != str(f["checksum"]):
                raise ValueError(f"Bad trace archive {k}")
            records, flash = scores(dict(zip((5, 2.5), f["centers"], strict=True)))
        rows.extend(dict(model=k, flash_pass=flash, **r) for r in records)
        if all(r["original_direction"] > 0 and r["original_contrast"] > 0 for r in records):
            original.append(k)
            if flash and all(r["matched_direction"] > 0 and r["matched_contrast"] > 0
                             for r in records):
                eligible.append(k)
        if any(r["original_contrast"] <= 0 for r in records if r["cell"] == "T4d"):
            contrast.append(k)
    with (folder/"margins.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(original_edge_pass=original, both_edges_and_flash_pass=eligible,
                  T4d_contrast_failed_either_step=contrast,
                  comparison=next((k for k in eligible if k != 0), None))
    save(folder/"summary.json", result)
    print(result)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    models = Models()
    manifest = dict(checkpoints=models.hashes, archive=ARCHIVE, trials=NAMES,
                    channels=CHANNELS, steps_ms=[5, 2.5], learning=False,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    pixel_hashes={k: digest(movie(**TRIALS[k])) for k in NAMES})
    save(folder/"manifest.json", manifest)
    for k in range(50):
        sensor = models.select(k)
        mask = np.linalg.norm(sensor.yx - 208, axis=1) <= 16
        traces = []
        for step in (5, 2.5):
            clips = []
            for name in NAMES:
                sensor.reset(step/1000)
                _, a = sensor.read(movie(**TRIALS[name]))
                clips.append(a[:, :, mask])
            traces.append(np.stack(clips))
        data = np.stack(traces)
        if k == 0:
            with np.load("results/vision-001/central.npz") as base:
                for j, step in enumerate((5, 2.5)):
                    ref = np.stack([base[f"{name}_{step}"] for name in NAMES])
                    np.testing.assert_allclose(data[j], ref, atol=1e-4)
        np.savez_compressed(folder/f"{k:03d}", centers=data, checksum=digest(data))
        print(f"Recorded {k:03d}", flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--verify-only" not in sys.argv:
        run(folder)
    summarize(folder)
