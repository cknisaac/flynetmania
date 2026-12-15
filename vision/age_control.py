"""Replay crossing comparisons at exactly matched time since display onset."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import numpy as np

from .crossing import compare, recipes, render, SEEDS, STATES
from .projection import project_activity


def aligned(spec, shift):
    """Negative shift is an earlier crossing. Return exactly the central movie age."""
    return render(dict(spec, crossing=spec["crossing"]+shift))[:spec["crossing"]-3]


def run(folder, dest, record=True):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["cases"] == list(recipes())
    assert manifest["projection"] == hashlib.sha256(STATES.read_bytes()).hexdigest()
    if record:
        from .frontend import Vision, SHA256
        assert SHA256 == manifest["checkpoint"]
        sensor = Vision()
        dest.mkdir(parents=True, exist_ok=False)
        receipts = dict(git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                        parent=hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest(),
                        chunks={})
    else:
        receipts = json.loads((dest/"receipt.json").read_text())
        assert receipts["parent"] == hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest()
    activity, retina, controls = [], [], []
    for name, sha in manifest["chunks"].items():
        src, out = folder/name, dest/name
        assert hashlib.sha256(src.read_bytes()).hexdigest() == sha
        with np.load(src) as f:
            a, r = f["activity"], f["retina"]
            controls.append(np.repeat(f["stripe"][:,1:2], 3, axis=1))
        if record:
            start = int(src.stem)
            hashes = []
            for i, spec in enumerate(manifest["cases"][start:start+len(a)]):
                for j, shift in ((0,4),(2,-4)):
                    x = aligned(spec, shift)
                    assert len(x) == spec["crossing"]-3
                    sensor.reset()
                    eye, states = sensor.read(x)
                    # Same last displayed pixels as the original sample.
                    np.testing.assert_array_equal(eye[-1], r[i,j])
                    a[i,j] = states[-1]
                    hashes.append(hashlib.sha256(memoryview(x)).hexdigest())
            np.savez_compressed(out, activity=a, pixels=hashes)
            receipts["chunks"][name] = hashlib.sha256(out.read_bytes()).hexdigest()
            (dest/"receipt.json").write_text(json.dumps(receipts, indent=2)+"\n")
            print(start+len(a), flush=True)
        assert hashlib.sha256(out.read_bytes()).hexdigest() == receipts["chunks"][name]
        with np.load(out) as f:
            if not record:
                start = int(src.stem)
                check = [hashlib.sha256(memoryview(aligned(spec, shift))).hexdigest()
                         for spec in manifest["cases"][start:start+len(a)] for shift in (4,-4)]
                assert check == f["pixels"].tolist()
            np.testing.assert_array_equal(f["activity"][:,1], a[:,1])
            activity.append(f["activity"])
        retina.append(r)
    x = np.concatenate(activity)
    neutral = np.load(folder/"blank.npy")
    blank = neutral[[s["crossing"]-4 for s in recipes()]]
    scores = dict(all=compare(x), motion=compare(x[:,:,2:]), retina=compare(np.concatenate(retina)),
                  stripe=compare(np.concatenate(controls)),
                  blank=compare(np.repeat(blank[:,None], 3, axis=1)))
    with np.load(STATES) as f:
        weights = {k:f[k] for k in f if "response" not in k}
    saved = {}
    for seed in SEEDS:
        for kind in ("combined", "random", "shuffled"):
            key = f"{kind}_{seed}"
            kc = project_activity((x-neutral[40]).reshape(-1,10,721), weights, seed, kind)
            saved[key] = kc.reshape(600,3,-1)
            scores[key] = compare(saved[key])
    if record:
        np.savez_compressed(dest/"kc.npz", **saved)
        (dest/"scores.json").write_text(json.dumps(scores, indent=2)+"\n")
    else:
        assert scores == json.loads((dest/"scores.json").read_text())
        with np.load(dest/"kc.npz") as f:
            for k, value in saved.items():
                np.testing.assert_allclose(f[k], value, atol=1e-7)
    for key, values in scores.items():
        print(key, values)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--verify-only" not in sys.argv)
