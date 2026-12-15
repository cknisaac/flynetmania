"""The single binary-contact sensitivity comparison allowed by Assumptions §3."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .crossing import compare, SEEDS, STATES
from .projection import normalize, project_activity


def compare_binary(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["projection"] == hashlib.sha256(STATES.read_bytes()).hexdigest()
    pieces = []
    for name, sha in manifest["chunks"].items():
        path = folder/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with np.load(path) as f:
            pieces.append(f["activity"])
    x = (np.concatenate(pieces)-np.load(folder/"blank.npy")[40]).reshape(-1,10,721)
    scores = json.loads((folder/"scores.json").read_text())
    with np.load(STATES) as f:
        w = {k:f[k] for k in f if "response" not in k}
    for seed in SEEDS:
        ref = project_activity(x, w, seed).reshape(600, 3, -1)
        assert compare(ref) == scores[f"combined_{seed}"]
    # Change only retained contact gains. Same geometry, masks, mixtures and splits.
    w["relay"] = normalize((w["relay"] > 0).astype(float))
    w["contacts"] = (w["contacts"] > 0).astype(float)
    result = {str(s):compare(project_activity(x, w, s).reshape(600,3,-1)) for s in SEEDS}
    (folder/"binary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    compare_binary(Path(sys.argv[1]))
