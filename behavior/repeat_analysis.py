"""Audit every Stage 6 recording and estimate paired seed differences."""
import json
from pathlib import Path
import sys
import numpy as np

from .analysis import audit, paired, score
from .core import BIAS, UTILITY
from .records import verify_events
from .repeat import KINDS, STAGES, RULES, REPEAT_SEEDS
from .screens import recipe, packed, sha, write
from .verify import replay_local


def behavior(t,log,codes):
    downs = log["down"]
    cells = audit(t,downs,log["judgments"])["cell"]
    unique,idx = np.unique(cells,return_index=True)
    early = np.sum(downs[idx]-t[unique]<-37.5)
    q,f = log["final"][147:].reshape(2,-1)
    strong = BIAS+14*q-5*f>=0
    frames = (t[:,None]-20)//5-1+np.arange(-7,8)
    return dict(silent=1-len(idx)/len(t),early_first=early/len(t),
                coverage=strong[codes[frames]].any(axis=1).mean(),
                strong=int(strong.sum()))


def subject(out,seed,plan):
    rows = {}
    with np.load(out/f"{seed}_codes.npz") as f:
        tables = dict(f)
    final = {}
    for i,stage in enumerate(STAGES):
        bank,ids,t,v = recipe(seed,stage)
        hashes = [packed(bank),packed(ids)]
        del bank
        sensor, = [s for s in plan["sensors"] if s["seed"]==seed and s["stage"]==stage]
        assert sensor["pixels"]==hashes
        rows[stage] = {}
        for kind in KINDS:
            codes = tables[kind+"_"+stage]
            birth = tables[kind+"_birth"]
            assert np.all(codes>=0) and np.all(codes<len(birth)) and len(codes)==len(ids)
            if i==0:
                assert (birth[codes]<=np.arange(len(codes))).all()
            data = rows[stage][kind] = {}
            stream = None
            for rule in RULES if not i else ("initial",*RULES):
                with np.load(out/f"{seed}_{stage}_{kind}_{rule}.npz") as f:
                    log = dict(f)
                cfg = json.loads(str(log["config"]))
                assert cfg["sensor"]==sensor and cfg["kind"]==kind
                assert cfg["seed"]==seed+(i+1)*10000 and cfg["n_frames"]==len(ids)
                assert cfg["attenuate"]==(rule=="attenuated")
                assert cfg["rate"]==(.7 if not i else 0.) and cfg["cost"]==.01
                if stream is None:
                    stream = cfg["actual_input"]
                assert stream==cfg["actual_input"]
                np.testing.assert_array_equal(log["presentation"],t)
                np.testing.assert_array_equal(log["condition"],v)
                verify_events(log,t,v,2,20,0)
                np.testing.assert_array_equal(log["pulse_ms"],log["judgments"][:,0])
                np.testing.assert_array_equal(log["pulse"],UTILITY[log["judgments"][:,1]])
                np.testing.assert_array_equal(log["checkpoint_at"],
                    np.unique(np.r_[np.arange(0,len(t),250),len(t)]))
                if not i:
                    assert not np.any(cfg["initial"])
                    final[kind,rule] = log["final"]
                else:
                    w = final.get((kind,rule),np.zeros_like(log["final"]))
                    np.testing.assert_array_equal(w,cfg["initial"])
                    np.testing.assert_array_equal(w,log["final"])
                    if rule=="initial":
                        if kind==KINDS[0]:
                            baseline = log["down"]
                        np.testing.assert_array_equal(baseline,log["down"])
                record,_ = score(log,ids,stage,seed)
                record.update(behavior(t,log,codes))
                record.update(replay_local(log,cfg,codes))
                data[rule] = record
    return rows


def contrast(rows,plan):
    samples = np.random.default_rng(plan["bootstrap"]).integers(
        len(rows),size=(plan["resamples"],len(rows)))
    summary = {}
    for stage in STAGES:
        stats = {}
        for metric in ("first_great","utility","first_hit","silent","early_first","excess",
                       "coverage","strong","losses","eligible","misses","downs"):
            a = np.array([[[row[stage][kind][rule][metric] for rule in RULES]
                           for kind in KINDS] for row in rows.values()])
            original = a[:,0,:]
            shuffled = a[:,1:,:].mean(1)
            groups = {k:a[:,j,:] for j,k in enumerate(KINDS)}
            groups.update(shuffled=shuffled,gap=shuffled-original)
            stats[metric] = {k:dict(original=float(x[:,0].mean()),
                    attenuated=float(x[:,1].mean()),change=paired(x[:,1]-x[:,0],samples))
                    for k,x in groups.items()}
        summary[stage]=stats
    primary = summary["transfer"]
    bounds = {k:v["combined"]["change"] for k,v in primary.items()}
    benefit = (bounds["first_great"]["low"]>0 and bounds["utility"]["low"]>0
               and bounds["silent"]["high"]<0)
    summary["decision"] = dict(benefit=benefit,
        adopt=benefit and max(bounds[k]["high"] for k in ("early_first","excess"))<=.02,
        smaller_gap=primary["first_great"]["gap"]["change"]["high"]<0)
    return summary


def run(out):
    plan = json.loads((out/"study.json").read_text())["config"]
    assert plan["seeds"]==list(REPEAT_SEEDS)
    for file,digest in plan["files"].items():
        assert sha(out/file)==digest
    rows = {}
    for seed in plan["seeds"]:
        rows[str(seed)] = subject(out,seed,plan)
        print(seed,"verified",flush=True)
    write(out/"measurements.json",rows)
    summary = contrast(rows,plan)
    write(out/"summary.json",summary)
    print(summary["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]))
