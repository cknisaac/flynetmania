"""Crossed study with persistent online learning and separate evaluation copies."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys
import numpy as np

from .records import begin, capture
from .screens import ROOT, REPEAT_SEEDS, check, sha
from .repeat_inputs import KINDS, STAGES, REWIRES

RULES = ("original","attenuated")


def subject(out,seed):
    with np.load(out/f"{seed}_codes.npz") as archive:
        tables = dict(archive)
    for kind in KINDS:
        weights = {}
        for i,stage in enumerate(STAGES):
            x,t,v = check(seed,stage,kind)
            for rule in (RULES if not i else ("initial",*RULES)):
                train = i==0
                tag = f"{seed}_{stage}_{kind}_{rule}"
                result = capture(out,tag,seed,stage,x,t,v,kind=kind,task=2,
                    seed=seed+10000*(i+1),trace_mode=2,tau=100.,cost=.01,
                    rate=.7 if train else 0.,attenuate=rule=="attenuated",
                    codes=tables[kind+"_"+stage],
                    **({"initial":weights[rule]} if not train and rule!="initial" else {}))
                if train:
                    weights[rule] = result["final"]
                else:
                    np.testing.assert_array_equal(result["final"],
                        weights.get(rule,np.zeros_like(result["final"])))
                del result
    print(seed,"all recordings saved and replayed",flush=True)


def run(name):
    seeds = list(REPEAT_SEEDS)
    sensors = [json.loads((ROOT/f"{seed}_{stage}.json").read_text())
               for seed in seeds for stage in STAGES]
    files = {"repeat_wiring.npz":sensors[0]["wiring"]}
    assert all(s["wiring"]==files["repeat_wiring.npz"] for s in sensors)
    for seed in seeds:
        src = ROOT/f"{seed}_codes.npz"
        files[src.name] = json.loads(src.with_suffix(".json").read_text())["sha256"]
    for file,digest in files.items():
        assert sha(ROOT/file)==digest
    out = begin(name,dict(seeds=seeds,kinds=KINDS,rules=RULES,stages=STAGES,
        rewires=REWIRES,sensors=sensors,files=files,baseline="zero",rate=.7,
        tau=100,latency=20,cost=.01,attenuation=.1,horizon_ms=150,
        training_notes=2000,bootstrap=6321,resamples=10000))
    for file,digest in files.items():
        shutil.copyfile(ROOT/file,out/file)
        assert sha(out/file)==digest
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(subject,out,seed) for seed in seeds]
        for job in jobs:
            job.result()


if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "repeat-001")
