"""Independent first attempts, judgment utility and paired seed contrasts."""
import json
from pathlib import Path
import sys
import numpy as np
from .core import UTILITY
from .records import verify_events
from .screens import recipe, packed, write, chart


def audit(targets, down, judgments):
    # Use twice the timestamps so that midpoint ties are exact.
    cell = np.searchsorted(targets[:-1]+targets[1:],2*down,side="left")
    size = len(targets)
    count = np.bincount(cell,minlength=size)
    first = np.full(size,-1)
    used = count>0
    first[used] = down[(np.cumsum(count)-count)[used]]
    result = judgments[:,1]
    hit = result<5
    correct = hit & (first==judgments[:,2])
    offsets = judgments[:,2]-targets
    return dict(first_great=correct & (result<=1),first_hit=correct,
                utility=UTILITY[result],excess=np.maximum(count-1,0),
                result=result,hit=hit,offsets=offsets,cell=cell)


def metrics(a):
    r = a["result"]
    offsets = a["offsets"][a["hit"]]
    return dict(notes=len(r),judgment_counts=np.bincount(r,minlength=6).tolist(),
                misses=int((r==5).sum()),early=int((offsets<0).sum()),
                late=int((offsets>0).sum()),exact=int((offsets==0).sum()),
                median_abs_ms=float(np.median(abs(offsets))) if len(offsets) else None,
                signed_sd_ms=float(np.std(offsets)) if len(offsets) else None,
                hit_after_empty=float(1-a["first_hit"].sum()/len(offsets)) if len(offsets) else None,
                **{k:float(a[k].mean()) for k in ("utility","first_great","first_hit","excess")})


def score(log, ids, stage, seed):
    targets,down,j = (log[k] for k in ("presentation","down","judgments"))
    a = audit(targets,down,j)
    blank = ids==0
    blank_ms = int(blank.sum()*5)
    blank_count = int(blank[down//5-1].sum())
    record = dict(**metrics(a),downs=len(down),empty=int(len(down)-(j[:,2]>=0).sum()),
                  blank_ms=blank_ms,blank_count=blank_count,
                  blank_hz=1000*blank_count/blank_ms if blank_ms else None,
                  final_norm=float(np.linalg.norm(log["final"])))
    if stage=="train":
        record["blocks"] = [metrics({k:v[i:i+250] for k,v in a.items() if k!="cell"})
                            for i in range(0,len(targets),250)]
        record["checkpoint_norms"] = np.linalg.norm(log["checkpoints"],axis=1).tolist()
    if stage=="omit":
        _,t,s,_ = chart(seed,stage)
        omitted = (t[s==0]+1)*5
        record["omitted_slots"] = len(omitted)
        record["omitted_taps_within_125ms"] = int((abs(down[:,None]-omitted)<125).sum())
    return record,np.where(a["first_hit"],a["offsets"],np.nan)


def paired(values, samples):
    values = np.asarray(values,dtype=float)
    lo,hi = np.quantile(values[samples].mean(axis=1),[.025,.975])
    return dict(mean=float(values.mean()),low=float(lo),high=float(hi),seeds=values.tolist())


def contrasts(rows, samples):
    output = {}
    passed = True
    for metric in ("utility","first_great","excess","first_hit"):
        def series(arm):
            return np.array([row[arm][metric] for row in rows])
        delta = series("plastic")-series("initial")
        comparisons = {"initial": paired(delta,samples)}
        for arm in ("frozen","yoked","rate_post","binary","free","shuffled","random"):
            pre = "rate_pre" if arm=="rate_post" else "initial"
            comparisons[arm] = paired(delta-(series(arm)-series(pre)),samples)
        output[metric] = comparisons
        if metric in ("utility","first_great"):
            passed &= all(comparisons[k]["low"]>0 for k in ("initial","frozen","yoked","rate_post"))
        if metric=="excess":
            passed &= comparisons["initial"]["high"]<=.02
    output["timing_criterion"] = passed
    return output


def overlap(a,b):
    mask = np.isfinite(a)&np.isfinite(b)
    if not mask.any():
        return dict(n=0)
    x,y = a[mask],b[mask]
    return dict(n=len(x),graded_median=float(np.median(abs(x))),
                binary_median=float(np.median(abs(y))),
                graded_sd=float(x.std()),binary_sd=float(y.std()),
                paired_absolute_delta=float(np.median(abs(x)-abs(y))))


def analyze(out):
    config = json.loads((out/"study.json").read_text())["config"]
    seeds = config["seeds"]
    samples = np.random.default_rng(config["bootstrap_seed"]).integers(
        len(seeds),size=(config["resamples"],len(seeds)))
    report = {}
    for stage in config["stages"]:
        rows = []
        for seed in seeds:
            bank,ids,t,v = recipe(seed,stage)
            hashes = [packed(bank),packed(ids)]
            del bank
            by_arm,errors = {},{}
            prefix = f"{seed}_{stage}_"
            for path in sorted(out.glob(prefix+"*.npz")):
                arm = path.stem[len(prefix):]
                with np.load(path) as f:
                    log = dict(f)
                cfg = json.loads(str(log["config"]))
                assert cfg["sensor"]["pixels"]==hashes and len(ids)==cfg["n_frames"]
                np.testing.assert_array_equal(t,log["presentation"])
                np.testing.assert_array_equal(v,log["condition"])
                verify_events(log,t,v,2,cfg.get("latency",20),0)
                by_arm[arm],errors[arm] = score(log,ids,stage,seed)
            if stage in ("familiar","transfer"):
                by_arm["overlap"] = overlap(errors["plastic"],errors["binary"])
            rows.append(by_arm)
        write(out/f"{stage}.json",dict(zip(map(str,seeds),rows)))
        report[stage] = {k:{m:float(np.mean([r[k][m] for r in rows]))
                            for m in ("utility","first_great","first_hit","excess","misses",
                                      "downs","empty","blank_hz")}
                         for k in rows[0] if k!="overlap"}
        if stage in ("familiar","transfer"):
            result = contrasts(rows,samples)
            if all(r["overlap"]["n"] for r in rows):
                for m in ("paired_absolute_delta","graded_sd","binary_sd","n"):
                    result[m] = paired([r["overlap"][m] for r in rows],samples)
            report[stage]["contrasts"] = result
        print(stage,"audited",flush=True)
    write(out/"summary.json",report)


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
