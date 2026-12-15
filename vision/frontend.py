"""Causal grayscale screen -> BoxEye -> pretrained FlyVis optic lobe."""
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

os.environ.setdefault("FLYVIS_ROOT_DIR", str(Path(".flyvis").resolve()))
import flyvis
from flyvis.datasets.rendering.eye import BoxEye

MODEL = "flow/0000/000"
SHA256 = "d0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f"
CHANNELS = ("L1", "L2", "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")


def _write_cache(path, val):
    # datamate 1.0 unlinks an open file on every fresh dataset (WinError 32).
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", libver="latest") as handle:
        handle["data"] = np.asarray(val)
        handle.swmr_mode = True


def load_network():
    compatibility = (patch("datamate.directory._write_h5", _write_cache)
                     if os.name == "nt" else nullcontext())
    with compatibility:
        view = flyvis.NetworkView(MODEL)
        checkpoint = Path(view.get_checkpoint())
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Unexpected model weights. Check the FlyVis 1.2.0 archive.")
        return view.init_network().eval()


class Vision:
    """One stream. Explicit reset only between independent experiments."""

    def __init__(self):
        self.net = load_network()
        self.eye = BoxEye(extent=15, kernel_size=13)
        self.yx = self.eye.receptor_centers.cpu().numpy() + 208
        nodes = self.net.connectome.nodes
        names = nodes.type[:].astype(str)
        u, v = nodes.u[:], nodes.v[:]
        # Recover the coordinate order explicitly for each retinotopic channel.
        uv = [(i, j) for i in range(-15, 16)
              for j in range(max(-15, -15-i), min(15, 15-i)+1)]
        indexes = []
        for name in CHANNELS:
            lookup = {(u[k], v[k]): k for k in np.flatnonzero(names == name)}
            indexes.append([lookup[point] for point in uv])
        self.index = torch.tensor(indexes, dtype=torch.long, device=flyvis.device)
        self.warm = {}
        self.reset()

    @torch.no_grad()
    def reset(self, dt=0.005):
        if dt not in (0.005, 0.0025):
            raise ValueError("Use 5 ms or 2.5 ms integration at 200 Hz.")
        if dt not in self.warm:
            self.warm[dt] = self.net.steady_state(1.0, dt, 1)
        self.dt, self.state = dt, self.warm[dt]

    @torch.no_grad()
    def read(self, frames):
        """Accept T × 416 × 416 pixels. Return receptors and T × 10 × 721 activity."""
        if frames.ndim != 3 or frames.shape[1:] != (416, 416) or not len(frames):
            raise ValueError("Expected nonempty 416 × 416 grayscale movie.")
        if not (frames.min() >= 0 and frames.max() <= 1):
            raise ValueError("Expected finite luminance in [0,1].")
        x = torch.as_tensor(frames, dtype=torch.float32, device=flyvis.device)
        eye = self.eye(x[None])
        steps = round(0.005 / self.dt)
        states = self.net.simulate(eye.repeat_interleave(steps, dim=1), self.dt,
                                   initial_state=self.state, as_states=True)
        self.state = states[-1]
        output = torch.stack([s.nodes.activity[0, self.index] for s in states[steps-1::steps]])
        return eye[0, :, 0].cpu().numpy(), output.cpu().numpy()
