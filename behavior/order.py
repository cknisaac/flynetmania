"""Test temporal-order sensitivity in isolation, then in pixel-driven play."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from .screens import ORDER_SEEDS, ROOT, STAGES, check, packed, write, sha
from .records import capture, begin, load_movie
from .core import play, UTILITY
from .verify import replay_local
from .analysis import score, paired

ARMS = ("ordered","original","yoked")
PHASES = STAGES[:3]


def assay():
    """One active input and one inactive input, no effort and a unit learning rate."""
    values = {}
    for sign in (-1,0,1):
        results = []
        for gap in (-2400,-1200,-20,20,1200,2400):
            command = 2500
            latency = max(20,gap)
            draws = np.ones(1000)
            draws[command//5-1] = 0
            pulse = np.zeros_like(draws)
            pulse[(command+gap)//5-1] = sign
            x = np.zeros((len(draws),2),np.float32)
            x[:,0] = 1
            result = play(x,draws=draws,donor=pulse,codes=np.zeros(len(draws),np.int32),
                          ordered=True,trace_mode=2,latency=latency,rate=1.)
            np.testing.assert_array_equal(result["commands"],[command])
            q = result["final"][2:4]
            expected = sign*np.sign(gap)*np.exp(-abs(gap)/1000)
            np.testing.assert_allclose(q,[expected,0.])
            results.append(dict(gap_ms=gap,active=q[0],inactive=q[1]))
        values[str(sign)] = results
    return values


def next_seed(seed):
    return ORDER_SEEDS[(seed-ORDER_SEEDS.start+1)%len(ORDER_SEEDS)]


def run(name):
    seeds = list(ORDER_SEEDS)
    out = begin(name,dict(seeds=seeds,arms=ARMS,stages=PHASES,trace_ms=1000,
                bootstrap=8421,draws=10000,step=250,stage=8))
    write(out/"assay.json",assay())
    for seed in seeds:
        f = ROOT/f"{seed}_codes.npz"
        assert sha(f)==json.loads(f.with_suffix(".json").read_text())["sha256"]
        shutil.copyfile(f,out/f.name)
    for arm in ARMS:
        for seed in seeds:
            with np.load(out/f"{seed}_codes.npz") as data:
                for i,stage in enumerate(PHASES):
                    x,t,v = check(seed,stage)
                    kwargs = {}
                    if i:
                        kwargs["initial"] = final
                    elif arm=="yoked":
                        donor = f"{next_seed(seed)}_train_ordered"
                        with np.load(ROOT/name/(donor+".npz")) as f:
                            kwargs.update(donor=f["pulses"],donor_name=donor)
                    if i and arm=="ordered":
                        capture(out,f"{seed}_{stage}_zero",seed,stage,x,t,v,
                                seed=seed+10000*(i+1),codes=data["combined_"+stage],
                                task=2,trace_mode=2,cost=.01,rate=0.,ordered=True)
                    record = capture(out,f"{seed}_{stage}_{arm}",seed,stage,x,t,v,
                        seed=seed+10000*(i+1),codes=data["combined_"+stage],
                        task=2,trace_mode=2,cost=.01,rate=0. if i else .7,
                        ordered=arm!="original",**kwargs)
                    if not i:
                        final = record["final"].copy()
                    else:
                        np.testing.assert_array_equal(final,record["final"])
            print(seed,arm,"recorded and replayed",flush=True)
    audit(out)


def audit(out):
    rows = {}
    for seed in ORDER_SEEDS:
        rows[seed] = {}
        with np.load(out/f"{seed}_codes.npz") as data:
            final = {}
            for stage in PHASES:
                train = stage=="train"
                codes = data["combined_"+stage]
                if train:
                    assert (data["combined_birth"][codes]<=np.arange(len(codes))).all()
                row = rows[seed][stage] = {}
                for arm in ARMS if train else (*ARMS,"zero"):
                    cfg,bank,ids,log = load_movie(out/f"{seed}_{stage}_{arm}.npz")
                    del bank
                    assert cfg["ordered"]==(arm!="original")
                    assert cfg["rate"]==(.7 if train else 0.)
                    if arm==ARMS[0]:
                        stream = cfg["actual_input"]
                    assert cfg["actual_input"]==stream
                    if train and arm=="yoked":
                        with np.load(out/f"{next_seed(seed)}_train_ordered.npz") as donor:
                            for k in ("pulse_ms","pulse"):
                                np.testing.assert_array_equal(log[k],donor[k])
                    else:
                        np.testing.assert_array_equal(log["pulse_ms"],log["judgments"][:,0])
                        np.testing.assert_array_equal(log["pulse"],UTILITY[log["judgments"][:,1]])
                    replay_local(log,cfg,codes)
                    np.testing.assert_array_equal(cfg["initial"],final.get(arm,np.zeros(2195)))
                    if train:
                        assert np.all(np.any(np.diff(log["checkpoints"][:,147:1171],axis=0),axis=1))
                        final[arm] = log["final"]
                    else:
                        np.testing.assert_array_equal(log["final"],cfg["initial"])
                    row[arm] = score(log,ids,stage,seed)[0]
    write(out/"measurements.json",rows)
    samples = np.random.default_rng(8421).integers(len(rows),size=(10000,len(rows)))
    report = {}
    for stage in PHASES[1:]:
        stats = report[stage] = {}
        for key in ("first_great","utility","excess","misses"):
            table = {arm:np.array([row[stage][arm][key] for row in rows.values()])
                     for arm in (*ARMS,"zero")}
            stats[key] = dict(means={k:float(v.mean()) for k,v in table.items()},
                versus={k:paired(table["ordered"]-v,samples) for k,v in table.items() if k!="ordered"})
            print(stage,key,stats[key]["means"])
        stats["retained"] = (all(stats[m]["versus"][a]["low"]>0
                            for m in ("first_great","utility") for a in ("zero","yoked"))
                            and stats["excess"]["versus"]["zero"]["high"]<=.02)
        stats["substitute"] = stats["retained"] and all(
            stats[m]["versus"]["original"]["low"]>-.05 for m in ("first_great","utility"))
        print(stage,stats["retained"],stats["substitute"])
    write(out/"summary.json",report)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--audit":
        audit(Path(sys.argv[2]))
    else:
        run(sys.argv[1] if len(sys.argv)>1 else "order-001")
