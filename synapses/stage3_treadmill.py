"""Virtual treadmill with externally imposed forward motion. No game inputs."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .stage3_cord import Cord
from .stage3_data import census
from .stage3_world import Chemotaxis, Plume, antenna_positions


def rotators(nodes):
    result = np.zeros(len(nodes), np.float32)
    for i, n in enumerate(nodes):
        if "sternal posterior rotator muscle motor neuron" in str(n["classes"]):
            side = n["label"].split()[0].split("_")[-1]
            result[i] = {"L": -1, "R": 1}.get(side, 0)
    if not ((result < 0).any() and (result > 0).any()):
        raise ValueError("Missing bilateral rotator motor units")
    return result


def trajectory(cord, weights, seed, side, control):
    cord.reset()
    chemo = Chemotaxis()
    plume = Plume(seed=seed)
    phase = np.zeros(2)
    pos = np.array([6., 2.*side, 0.])
    yaw = math.pi
    trace = []
    for frame in range(100):
        odor = np.zeros((2, 3))
        odor[:, 0] = plume.sample(antenna_positions(pos, yaw), frame*.01)
        if control == "swap":
            odor = odor[::-1]
        contrast = chemo.step(odor)["contrast"]
        rates = .15*np.clip(np.array([contrast, -contrast])*12, 0, 1)
        net = torch.zeros((), device=cord.device)
        for _ in range(10):
            phase += rates
            spikes = np.floor(phase)
            phase %= 1
            world = np.zeros(6)
            if control != "silenced":
                world[4:] = spikes
            cord.step(np.zeros(4), world=world)
            net += torch.dot(weights, cord.spikes)
        turn = net.item()*.003
        yaw += turn
        pos[:2] += .04*np.array([math.cos(yaw), math.sin(yaw)])
        trace.append([*pos[:2], yaw, contrast, turn])
    return trace


def run(path):
    path.mkdir(exist_ok=False, parents=True)
    cord = Cord()
    weights = torch.as_tensor(rotators(census()), device=cord.device)
    for seed in (19, 31):
        for side in (-1, 1):
            for control in ("live", "swap", "silenced"):
                trace = trajectory(cord, weights, seed, side, control)
                (path/f"{seed}_{side}_{control}.json").write_text(json.dumps(trace))
                print(seed, side, control, trace[-1][:2], flush=True)


if __name__ == "__main__":
    run(Path("runs")/sys.argv[1])
