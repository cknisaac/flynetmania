"""Diagnostic pulse pairs and extensor bursts. No game or training."""
import json
from pathlib import Path
import sys

import numpy as np

from .stage3_cord import Cord


def run(path):
    path.mkdir(exist_ok=False, parents=True)
    cord = Cord()
    for feedback in (True, False):
        cord.feedback = feedback
        for k in range(4):
            for release in (False, True):
                cord.reset()
                keys = []
                for t in range(300):
                    drive = np.zeros(4)
                    drive[k] = t in (50, 60)
                    posture = np.zeros(8)
                    posture[4+k] = release and t in (110, 113, 117, 121, 125)
                    keys.append(cord.step(drive, posture=posture))
                downs = np.diff(np.vstack((np.zeros(4), keys)), axis=0) > 0
                result = dict(channel=k, feedback=feedback, release=release,
                              downs=[(np.flatnonzero(a)+1).tolist() for a in downs.T],
                              mn=cord.counts.tolist())
                print(k, feedback, release, result["downs"], flush=True)
                (path/f"{k}-{feedback}-{release}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    run(Path("runs")/sys.argv[1])
