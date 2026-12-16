"""Four independent choices with shared screen history and private scalar credit."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys
import numpy as np

from .lanes import SEEDS, PHASES, KEYS, movie, load
from .screens import ROOT, sha, packed
from .records import begin, capture, verify_events
from .core import UTILITY
from .verify import replay_local


def arms(phase):
    if phase in ("singles_train","practice"):
        return ("plastic",)
    return ("zero","inherited","trained") if phase=="song" else ("zero","trained")


def file(out,seed,phase,arm,key):
    return out/f"{seed}_{phase}_{arm}_{key}.npz"


def weights(out,seed,phase,key):
    with np.load(file(out,seed,phase,"plastic",key)) as f:
        return f["final"]


def subject(out,seed,previous):
    with np.load(out/f"{seed}_codes.npz") as f:
        table = dict(f)
    for phase in (PHASES[3:] if previous else PHASES[:3]):
        x,times = load(seed,phase)
        for key,t in enumerate(times):
            for arm in arms(phase):
                initial = {}
                if arm!="zero":
                    if phase=="practice" or arm=="inherited":
                        initial["initial"] = weights(previous,seed,PHASES[0],key)
                    elif arm=="trained":
                        initial["initial"] = weights(out,seed,"practice" if previous else PHASES[0],key)
                tag = file(out,seed,phase,arm,key).stem
                capture(out,tag,seed,phase,x,t,np.full(len(t),key,np.int32),
                        seed=seed*100+10*PHASES.index(phase)+key,
                        codes=table[phase],task=2,trace_mode=2,cost=.01,
                        rate=.7 if arm=="plastic" else 0.,**initial)
        print(seed,phase,"all four keys saved and replayed",flush=True)


def open_episode(out,seed,phase,arm):
    bank,ids,times = movie(seed,phase)
    logs = []
    for key,t in enumerate(times):
        with np.load(file(out,seed,phase,arm,key)) as f:
            log = dict(f)
        cfg = json.loads(str(log["config"]))
        assert cfg["sensor"]["pixels"]==bank.digest(ids)
        assert cfg["n_frames"]==len(ids)
        assert cfg["seed"]==seed*100+10*PHASES.index(phase)+key
        np.testing.assert_array_equal(log["presentation"],t)
        np.testing.assert_array_equal(log["condition"],np.full(len(t),key))
        verify_events(log,t,log["condition"],2,20,0)
        np.testing.assert_array_equal(log["pulse_ms"],log["judgments"][:,0])
        np.testing.assert_array_equal(log["pulse"],UTILITY[log["judgments"][:,1]])
        logs.append(log)
    return bank,ids,logs


def verify(out):
    plan = json.loads((out/"study.json").read_text())["config"]
    assert plan["keys"]==list(KEYS) and plan["seeds"]==list(SEEDS)
    previous = out.parent/plan["parent"] if plan["parent"] else None
    for seed in SEEDS:
        src = out/f"{seed}_codes.npz"
        assert sha(src)==plan["codes"][str(seed)]
        with np.load(src) as f:
            birth = f["birth"]
            assert np.all(birth[f["singles_train"]]<=np.arange(len(f["singles_train"])))
            for phase in plan["phases"]:
                codes = f[phase]
                assert codes.min()>=0 and codes.max()<len(birth)
                stream = None
                for arm in arms(phase):
                    _,ids,logs = open_episode(out,seed,phase,arm)
                    assert len(ids)==len(codes)
                    for key,log in enumerate(logs):
                        cfg = json.loads(str(log["config"]))
                        if stream is None:
                            stream = cfg["actual_input"]
                        assert stream==cfg["actual_input"]
                        assert cfg["rate"]==(.7 if arm=="plastic" else 0.)
                        replay_local(log,cfg,codes)
                        expected = np.zeros(2195)
                        if phase=="practice" or arm=="inherited":
                            expected = weights(previous,seed,PHASES[0],key)
                        elif arm=="trained":
                            expected = weights(out,seed,"practice" if previous else PHASES[0],key)
                        np.testing.assert_array_equal(cfg["initial"],expected)
                        np.testing.assert_array_equal(log["checkpoints"][0],expected.astype("f"))
                        if arm=="plastic":
                            assert np.any(log["final"][147:1171]!=expected[147:1171])
                        else:
                            np.testing.assert_array_equal(log["final"],expected)
        print(seed,"inputs, weights, events and checkpoints verified",flush=True)


def run(name,previous=None):
    codes = {seed:sha((previous or ROOT)/f"{seed}_codes.npz") for seed in SEEDS}
    out = begin(name,dict(seeds=list(SEEDS),keys=KEYS,stage=10 if previous else 9,
                phases=PHASES[3:] if previous else PHASES[:3],codes=codes,
                parent=previous.name if previous else None,latency_ms=20,step=250))
    for seed in SEEDS:
        src = ROOT/f"{seed}_codes.npz"
        assert json.loads(src.with_suffix(".json").read_text())["sha256"]==codes[seed]==sha(src)
        shutil.copyfile(src,out/src.name)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(subject,out,seed,previous) for seed in SEEDS]
        for job in jobs:
            job.result()
    verify(out)


if __name__=="__main__":
    if sys.argv[1]=="--verify":
        verify(Path(sys.argv[2]))
    else:
        run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None)
