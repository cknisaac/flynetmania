"""Independent checks on the compact, published records. No GPU or download."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from vision.probes import predict

ROOT = Path(__file__).resolve().parents[1] / "results"


def test_ensemble_selection_and_diagnostic():
    directory = ROOT/"vision-002"
    with (directory/"margins.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["model"],r["step_ms"],r["cell"]) for r in rows}
    assert len(rows) == len(keys) == 800
    selection = json.loads((directory/"summary.json").read_text())
    for k in range(50):
        group = [r for r in rows if int(r["model"]) == k]
        assert len(group) == 16
        assert any(float(r["original_direction"]) <= 0 or
                   float(r["original_contrast"]) <= 0 for r in group)
    failure = {int(r["model"]) for r in rows if r["cell"] == "T4d"
               and float(r["original_contrast"]) <= 0}
    assert failure == set(selection["T4d_contrast_failed_either_step"]) == {0,25,33,37}
    report = json.loads((directory/"report.json").read_text())
    with np.load(directory/"traces.npz") as f:
        for key, margins in report["steps"].items():
            traces = f[f"blank_{key}"]
            section = slice(len(traces)//2-20, len(traces)//2+40)
            def peak(prefix):
                v = f[f"{prefix}_down_{key}"][:,5,:] - traces[:,5,:]
                return v[section].mean(1).max()
            assert abs(peak("on")-peak("off")-margins["T4d"]["contrast"]) < 1e-6


def test_projection_replays_from_archived_states():
    directory = ROOT/"projection-001"
    report = json.loads((directory/"results.json").read_text())
    with np.load(directory/"states.npz") as f:
        assert np.count_nonzero(f["contacts"].sum(0)) == report["reachable"] == 142
        for seed, scores in report["runs"].items():
            for kind, values in scores.items():
                x = f[f"{kind}_response_{seed}"]
                assert x.shape[0] == 1200
                assert (x.max(0) > 1e-7).sum() == values["active"]
                for i, name in enumerate(("position","direction","speed")):
                    a = x[i*400:(i+1)*400]
                    result = predict(a[:200],a[200:],"ridge")
                    assert np.mean(result == np.arange(200)%2) == values[name]


def test_crossing_movies_and_saved_probe():
    directory = ROOT/"crossing-001"
    report = json.loads((directory/"scores.json").read_text())
    manifest = json.loads((directory/"manifest.json").read_text())
    assert manifest["projection"] == hashlib.sha256(
        (ROOT/"projection-001/states.npz").read_bytes()).hexdigest()
    assert len(manifest["cases"]) == 600
    with np.load(directory/"kc.npz") as states:
        for key in states:
            a = states[key]
            assert a.shape == (600,3,147)
            assert np.isfinite(a).all()
            sel = np.arange(600)%200 < 100
            for t in (0,1):
                train = a[sel, t:t+2].reshape(600, 147)
                test = a[~sel, t:t+2].reshape(600, 147)
                result = predict(train, test, "ridge")
                assert np.mean(result == np.arange(600)%2) == report[key]["mixed"][t]
