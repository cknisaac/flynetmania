"""Independent, chart-free motor and sensory interventions."""
import json
from pathlib import Path
import sys

import numpy as np

from .stage3_cord import Cord
from .stage3_world import Chemotaxis, Grooming, Looming, Plume, antenna_positions


def stimulus(name, duration=300):
    """Convert causal sensory estimates to six descending spike trains.

    Only the GF and antennal grooming identities are directly annotated.
    The odor-to-DNa02 steering projection is a hypothesis.
    """
    loom, groom, chem = Looming(100), Grooming(), Chemotaxis()
    plume = Plume()
    y, x = np.indices((96, 96)) - 48
    phase = np.zeros(6)
    for t in range(duration):
        if t % 10 == 0:
            radius = 3 + min(32, t*.16) if name == "loom" else 3
            gf = loom.step(x*x+y*y < radius**2)["gf"]
            bristles = np.zeros(6)
            if name.startswith("groom") and t < 200:
                bristles[int(name.endswith("R"))] = 2
            grooming = groom.step(bristles)
            odors = np.zeros((2, 3))
            if name.startswith("odor"):
                odors[:, 0] = plume.sample(antenna_positions([6, 2, 0], 0), t/1000)
                if name.endswith("swap"):
                    odors = odors[::-1]
            contrast = chem.step(odors)["contrast"]
            rate = np.clip([gf, gf, *grooming[:2], 12*contrast, -12*contrast], 0, 1)
        phase += .15*rate
        yield np.floor(phase)
        phase %= 1


def probe(cord, name):
    cord.reset()
    keys, movement, descending, events = [], [], [], []
    for t, world in enumerate(stimulus(name)):
        play = np.array([name == f"tap{k}" and t == 50 for k in range(4)])
        keys.append(cord.step(play, world=world))
        movement.append(cord.legs.stretch.copy())
        descending.append(world)
        events.append(cord.spikes.sum().item())
    changes = np.diff(np.vstack((np.zeros(4), keys)), axis=0)
    return dict(down=[np.flatnonzero(a > 0).tolist() for a in changes.T],
                up=[np.flatnonzero(a < 0).tolist() for a in changes.T],
                world_spikes=np.sum(descending, axis=0).tolist(),
                mn=cord.counts.sum((1, 2)).tolist(), spikes=sum(events),
                stretch=np.asarray(movement).round(6).tolist())


def run(path):
    path.mkdir(exist_ok=False, parents=True)
    cord = Cord()
    for name in ["rest", "tap0", "tap1", "tap2", "tap3", "loom", "groomL",
                 "groomR", "odor", "odor_swap"]:
        result = probe(cord, name)
        (path / (name+".json")).write_text(json.dumps(result))
        print(name, result["down"], result["up"], result["mn"], result["world_spikes"], flush=True)


if __name__ == "__main__":
    run(Path("runs") / sys.argv[1])
