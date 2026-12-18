"""Compare actual virtual DOWNs against the pinned compiled mania drawable."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .core import play, NAMES

APP = Path(".cache/lazer/lib/app")


def native(data, *args):
    with tempfile.TemporaryDirectory(dir=".cache") as temp:
        path = Path(temp)/"fixtures.json"
        path.write_text(json.dumps(data))
        return subprocess.check_output(["dotnet", "exec", "--depsfile", APP/"osu!.deps.json",
                                        APP/"Native.dll", path, *args], text=True).splitlines()


def taps():
    inputs, expected = [], []
    for attempts in [[], [335, 500], [340, 500], *[[t] for t in range(300, 701, 5)]]:
        draws = np.ones(160)
        for t in attempts:
            draws[(t-20)//5-1] = 0
        r = play(np.zeros((160, 1)), [500], task=2, draws=draws)
        inputs.append([500, *r["down"].tolist()])
        t, result, _ = r["judgments"][0]
        expected.append(f"{t} {NAMES[result]}")
    actual = native(inputs)
    for test, a, b in zip(inputs, actual, expected, strict=True):
        if a != b:
            raise ValueError((test, a, b))
    print(len(inputs), "native tap results and times matched")


if __name__ == "__main__":
    taps()
