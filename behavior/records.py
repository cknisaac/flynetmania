"""Portable event playback, plus full local decision and eligibility traces."""
import json
from pathlib import Path
import subprocess

import numpy as np
from .core import LIMIT, play
from .screens import ROOT, write, sha, packed, recipe


def begin(name, config):
    out = Path("results")/name
    out.mkdir(parents=True, exist_ok=False)
    (ROOT/name).mkdir()
    write(out/"study.json",dict(git=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), config=config,
        simulation_ms=5, input="visual only", projected_cells=147,
        calibrated_inputs=sha("results/projection-001/states.npz")))
    return out


def replay_score(down, targets, labels, task, delay=0):
    """Independent event audit, in chronological order."""
    out = np.full((len(targets),3),-1,np.int32)
    i = 0
    for j,t in enumerate(targets):
        if task == 1:
            while i<len(down) and down[i]<t:
                i+=1
            seen = i<len(down) and down[i]<t+300
            ok = seen == (labels[j]==int(j>=200))
            out[j] = [t+300+delay,0 if ok else 5,down[i] if seen else -1]
        else:
            while i<len(down) and down[i]<t-161.5:
                i+=1
            if i<len(down) and down[i]<=t+124.5:
                dt = abs(down[i]-t)
                result = sum(dt>w for w in (15.5,37.5,70.5,100.5,124.5))
                out[j] = [down[i],result,down[i]]
                i+=1
            else:
                out[j] = [t+125,5,-1]
    return out


def verify_events(log, targets, labels, task, latency, delay):
    np.testing.assert_array_equal(log["down"],log["commands"]+latency)
    np.testing.assert_array_equal(log["up"],log["down"]+10)
    assert np.all(np.diff(log["down"]) >= latency+50)
    np.testing.assert_array_equal(log["judgments"],
                                  replay_score(log["down"], targets, labels, task, delay))


def capture(out, tag, seed, stage, x, targets, labels, /, *, kind="combined",
            donor_name=None, **params):
    """Persist settings and initial state first. Reopen logs and rerun on identical inputs."""
    raw = ROOT/out.name
    meta = json.loads((ROOT/f"{seed}_{stage}.json").read_text())
    cfg = {k:v for k,v in params.items() if k not in ("donor","initial","draws","codes")}
    width = x.shape[1]
    if "codes" in params:
        width += 2*LIMIT
        cfg["codes_sha256"] = packed(params["codes"])
    if "draws" in params:
        # Only for the random rate comparator. Its command indices recover every draw.
        assert np.isin(params["draws"],[0.,1.]).all() and not params["rate"]
        cfg["random_comparator_commands"] = (np.flatnonzero(params["draws"]==0)+1).tolist()
    cfg["initial"] = np.asarray(params.get("initial",np.zeros(width))).tolist()
    cfg["donor_name"] = donor_name
    cfg.update(sensor=meta,kind=kind,actual_input=packed(x),n_frames=len(x))
    write(raw/f"{tag}.json",cfg)
    result = play(x,targets,labels,**params)
    np.savez_compressed(raw/f"{tag}.npz",**result)
    # Exact replay from the same neural stream includes failed attempts and pauses.
    repeated = play(x,targets,labels,**params)
    with np.load(raw/f"{tag}.npz") as archived:
        for key in repeated:
            np.testing.assert_array_equal(archived[key],repeated[key])
    idx = np.unique(np.r_[np.arange(0,len(targets)+1,250 if params["task"]==2 else 50),len(targets)])
    small = {key:result[key] for key in ("commands","down","up","judgments","final")}
    ticks = np.flatnonzero(result["pulses"])
    np.savez_compressed(out/f"{tag}.npz",**small, checkpoint_at=idx,
        checkpoints=result["weights"][idx], pulse_ms=(ticks+1)*5, pulse=result["pulses"][ticks],
        config=json.dumps(cfg), presentation=targets, condition=labels)
    with np.load(out/f"{tag}.npz") as log:
        verify_events(log,targets,labels,params["task"],params.get("latency",20),params.get("delay",0))
        np.testing.assert_array_equal(log["checkpoints"],result["weights"][idx])
        assert int(log["up"][-1]) <= len(x)*5 if len(log["up"]) else True
    return result


def load_movie(path):
    with np.load(path) as f:
        log = dict(f)
    cfg = json.loads(str(log["config"]))
    sensor = cfg["sensor"]
    bank, ids, t, labels = recipe(sensor["seed"],sensor["stage"])
    assert [packed(bank),packed(ids)] == sensor["pixels"]
    if cfg["task"]:
        np.testing.assert_array_equal(log["presentation"],t)
        np.testing.assert_array_equal(log["condition"],labels)
    verify_events(log,log["presentation"],log["condition"],cfg["task"],
                  cfg.get("latency",20),cfg.get("delay",0))
    return cfg, bank, ids[:cfg["n_frames"]], log
