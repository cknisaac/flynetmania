"""Fixed descending replay. Interventions affect the cord only."""
import sys
from pathlib import Path

import numpy as np

from .stage3_cord import Cord


def replay(folder, stop=1600):
    descending = np.load(folder/"descending.npy")[:stop]
    motion = np.load(folder/"motion.npy")
    cord = Cord()
    for feedback in (True, False):
        for ext in (True, False):
            cord.reset()
            cord.feedback = feedback
            travel, spikes, keys = [], [], []
            for dn in descending:
                posture = dn[4:].copy()
                if not ext:
                    posture[4:] = False
                before = cord.counts.copy()
                keys.append(cord.step(dn[:4], posture=posture))
                travel.append(cord.legs.travel.copy())
                spikes.append(cord.counts-before)
            if feedback and ext:
                np.testing.assert_allclose(travel[4::5], motion[:stop//5, 13:17], atol=1e-8)
            path = folder/f"motor-feedback-{feedback}-ext-{ext}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f, travel=travel, counts=spikes, keys=keys)
            changes = np.diff(np.vstack((np.zeros(4), keys)), axis=0)
            print(feedback, ext, [(np.flatnonzero(row > 0)+1).tolist() for row in changes.T],
                  np.sum(spikes[1350:1550], axis=0)[1].tolist(), flush=True)


if __name__ == "__main__":
    replay(Path("runs")/sys.argv[1])
