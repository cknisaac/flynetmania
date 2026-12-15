"""One paired training cohort and terminal evaluations. See research/STUDY.md."""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .records import begin, capture
from .screens import ROOT, SEEDS, LOCAL_SEEDS, STAGES, check, chart, sha

ARMS = ("plastic","frozen","binary","free","yoked","shuffled","random")


def wiring(arm):
    return arm if arm in ("shuffled","random") else "combined"


def memory(out,seed,kind,stage):
    if seed not in LOCAL_SEEDS:
        return {}
    with np.load(out/f"{seed}_codes.npz") as f:
        return {"codes":f[kind+"_"+stage]}


def uniform_commands(frames, count, seed):
    """Uniform discrete trains with exactly count commands and at least 70 ms spacing."""
    choices = frames-6-13*(count-1)
    compressed = np.random.default_rng(seed).choice(choices,count,replace=False)
    draws = np.ones(frames)
    draws[np.sort(compressed)+13*np.arange(count)] = 0
    return draws


def train(out, seed, donor_seed, arms):
    kind = None
    for arm in arms:
        if kind != wiring(arm):
            kind = wiring(arm)
            x,t,v = check(seed,"train",kind)
            local = memory(out,seed,kind,"train")
        donor_name = donor = None
        if arm=="yoked":
            donor_name = f"{donor_seed}_train_plastic"
            with np.load(ROOT/out.name/f"{donor_name}.npz") as f:
                donor = f["pulses"]
            other = chart(donor_seed,"train")[1]
            assert (t==(other+1)*5).mean()<.05
        result = capture(out,f"{seed}_train_{arm}",seed,"train",x,t,v,kind=kind,
                         task=2,seed=seed+10000,rate=0. if arm=="frozen" else .7,
                         trace_mode=2,tau=100.,cost=0. if arm=="free" else .01,
                         binary=arm=="binary",donor=donor,donor_name=donor_name,**local)
        if donor is not None:
            np.testing.assert_array_equal(result["pulses"],donor)
        if arm=="frozen":
            assert not result["weights"].any()


def evaluate(out, seed, stage):
    primary = stage in ("familiar","transfer")
    rng = seed+20000+(10000 if stage=="transfer" else 0)
    weights = {}
    for arm in ARMS:
        with np.load(out/f"{seed}_train_{arm}.npz") as f:
            weights[arm] = f["final"]
    kind = None
    counts = {}
    arms = ["initial","plastic"]
    if primary:
        arms += ["fast","slow","rate_pre","rate_post",*ARMS[1:5],
                 "initial_shuffled","shuffled","initial_random","random"]
    for arm in arms:
        source = arm.removeprefix("initial_")
        if kind != wiring(source):
            kind = wiring(source)
            x,t,v = check(seed,stage,kind)
            local = memory(out,seed,kind,stage)
        initial = weights.get(arm)
        if arm in ("fast","slow"):
            initial = weights["plastic"]
        params = {}
        if arm.startswith("initial"):
            initial = np.zeros_like(weights["plastic"])
        if arm.startswith("rate_"):
            k = counts["plastic" if arm=="rate_post" else "initial"]
            params["draws"] = uniform_commands(len(x),k,rng+20000)
        result = capture(out,f"{seed}_{stage}_{arm}",seed,stage,x,t,v,kind=kind,
                         task=2,seed=rng,trace_mode=2,rate=0.,cost=.01,
                         latency={"fast":10,"slow":40}.get(arm,20),
                         **({} if initial is None else {"initial":initial}),**params,**local)
        counts[arm] = len(result["down"])
        if arm=="initial":
            baseline = result["down"]
        if arm=="frozen" or arm.startswith("initial_"):
            np.testing.assert_array_equal(baseline,result["down"])
        if "draws" in params:
            assert counts[arm]==k


def participant(out,seed,donor,group):
    if group:
        train(out,seed,donor,group)
    else:
        for stage in STAGES[1:]:
            evaluate(out,seed,stage)
    print(seed,group or "evaluations verified",flush=True)


def run(name="timing-001",local=False,workers=1):
    seeds = list(LOCAL_SEEDS if local else SEEDS)
    donors = seeds[1:]+seeds[:1]
    sensors = [json.loads((ROOT/f"{s}_{stage}.json").read_text())
               for s in seeds for stage in STAGES]
    archives = {}
    if local:
        for seed in seeds:
            file = ROOT/f"{seed}_codes.npz"
            digest = json.loads(file.with_suffix(".json").read_text())["sha256"]
            assert digest==sha(file)
            archives[file.name] = digest
    out = begin(name,dict(seeds=seeds,donors=donors,arms=ARMS,sensors=sensors,
                          memory=archives,local=local,
                          stages=STAGES,trace_mode=2,rate=.7,tau=100,cost=.01,
                          latency_ms=[20,10,40],weights="zero",training_notes=2000,
                          bootstrap_seed=39451,resamples=10000))
    for file,digest in archives.items():
        shutil.copyfile(ROOT/file,out/file)
        assert sha(out/file)==digest
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in (ARMS[:1],ARMS[1:],()):
            jobs = [pool.submit(participant,out,s,d,group) for s,d in zip(seeds,donors)]
            for job in jobs:
                job.result()


if __name__=="__main__":
    import sys
    if "--local" in sys.argv:
        run("local-001",local=True,workers=3)
    else:
        run()
