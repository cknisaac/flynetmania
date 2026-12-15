"""Two phases of contingent and yoked reinforcement. No policy carries over."""
import numpy as np
from .screens import MIXES, check, write
from .records import begin, capture, load_movie


def score(data, labels):
    outcomes = data["judgments"]
    correct = outcomes[:,1]==0
    blocks = correct.reshape(8,50).mean(1)
    p = (outcomes[:,2] >= 0).reshape(8,50)
    first = labels.reshape(8,50)==0
    assert (first.sum(1)==25).all()
    return dict(blocks=blocks.tolist(),phase_end=blocks[[3,7]].tolist(),
                press_a=p[first].reshape(8,25).mean(1).tolist(),
                press_b=p[~first].reshape(8,25).mean(1).tolist(),
                down=len(data["down"]),outside_or_extra=int(len(data["down"])-p.sum()),
                final_norm=float(np.linalg.norm(data["final"])))


def run(name="reversal-001", rate=.7, mode=0, synthetic=False, seeds=MIXES):
    conditions = [(100,0),(100,25),(100,150),(30,0),(300,0)]
    if synthetic:
        conditions = conditions[:1]
    out = begin(name,dict(seeds=seeds,conditions=conditions,rate=rate,mode=mode,
                          synthetic=synthetic,trials=400,reversal_after=200,
                          response_ms=300,weights="zero",stimuli="split field"))
    scores = {}
    for seed in seeds:
        streams = {k:check(seed,k) for k in ("cue","yoke")}
        np.testing.assert_array_equal(streams["cue"][1],streams["yoke"][1])
        for tau,delay in conditions:
            key = f"{seed}_{tau}_{delay}"
            results = {}
            for arm in ("plastic","yoked","frozen"):
                stage = "yoke" if arm=="yoked" else "cue"
                x,times,labels = streams[stage]
                if synthetic:
                    x = np.zeros_like(x)
                    for t,label in zip(times,labels):
                        x[t//5:t//5+60,label] = 1.
                tag = f"{key}_{arm}"
                data = capture(out,tag,seed,stage,x,times,labels,
                               task=1,seed=seed+1400,tau=tau,delay=delay,trace_mode=mode,
                               rate=rate if arm!="frozen" else 0.,
                               donor=donor if arm=="yoked" else None,
                               donor_name=key+"_plastic" if arm=="yoked" else None)
                load_movie(out/f"{tag}.npz")
                if arm=="plastic":
                    donor = data["pulses"]
                elif arm=="yoked":
                    np.testing.assert_array_equal(donor,data["pulses"])
                else:
                    assert not data["weights"].any()
                results[arm] = score(data, labels)
            learn, control = [np.array(results[k]["phase_end"]) for k in ("plastic","yoked")]
            results["passed"] = bool(np.all((learn>=.7)&(learn-control>=.15-1e-10)))
            scores[key] = results
            print(key,learn,control,results["passed"],flush=True)
    scores["gate"] = sum(scores[f"{seed}_100_0"]["passed"] for seed in seeds)>=2
    write(out/"results.json",scores)
    print("Stage 3 criterion",scores["gate"])


if __name__=="__main__":
    run()
