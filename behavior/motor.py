"""Causal weight intervention using the same draws and neutral visual patterns."""
import numpy as np
from .records import begin, capture, load_movie
from .screens import MIXES, check, write
from .core import BIAS


def run():
    out = begin("motor-002", dict(seeds=MIXES, lengths_ms=20000, weight_differences=[-1,0,1],
                                 latencies=[10,20,40], closure=10, recovery=40, rate=0))
    summary = {}
    for seed in MIXES:
        x = check(seed,"cue")[0][:4000]
        actual = {}
        summary[seed] = {}
        for arm, gain, delay in [("naive",0,20),("wait",-1,20),("tap",1,20),
                                 ("cut",1,20),("fast",1,10),("slow",1,40)]:
            stimulus = np.zeros_like(x) if arm=="cut" else x
            weights = np.full(147,float(gain))
            tag = f"{seed}_{arm}"
            result = capture(out,tag,seed,"cue",stimulus,np.array([],int),np.array([],int),
                             task=0,initial=weights,latency=delay,seed=seed+1300)
            load_movie(out/f"{tag}.npz")
            p = 1/(1+np.exp(-BIAS-stimulus@weights))
            actual[arm] = result["down"]
            summary[seed][arm] = dict(presses=len(result["down"]),mean_available_p=float(p.mean()))
        np.testing.assert_array_equal(actual["cut"],actual["naive"])
        for metric in ("presses","mean_available_p"):
            assert summary[seed]["wait"][metric] < summary[seed]["naive"][metric] < summary[seed]["tap"][metric]
    write(out/"results.json",summary)
    print(summary)


if __name__=="__main__":
    run()
