"""Online quantization independent of the chart, decisions and outcomes."""
import numpy as np
from numba import njit
from .screens import ROOT, LOCAL_SEEDS, STAGES, path, sha, write
import json
import time

LIMIT = 1024


@njit(cache=True)
def distance(a,b):
    d = 0.
    for i in range(len(a)):
        x = a[i]-b[i]
        d += x*x
    return d


@njit(cache=True)
def assign(x, prior, grow):
    units = x.shape[1]
    m = len(prior)
    centers = np.zeros((LIMIT,2*units))
    birth = np.full(LIMIT,-1,np.int32)
    centers[:m] = prior
    pair = np.zeros((LIMIT,LIMIT))
    for i in range(m):
        for j in range(i):
            pair[i,j] = pair[j,i] = distance(centers[i],centers[j])
    pattern = np.zeros(2*units)
    codes = np.empty(len(x),np.int32)
    last = 0
    decay = np.exp(-.05)
    for t in range(len(x)):
        pattern[:units] = x[t]
        best = last
        bound = distance(pattern,centers[last]) if m else np.inf
        cutoff = 4*bound+1e-12
        for i in range(m):
            # Triangle inequality rules out distant candidates exactly.
            if i==last or pair[last,i]>cutoff:
                continue
            d = distance(pattern,centers[i])
            if d<bound or (d==bound and i<best):
                best,bound = i,d
        if grow and bound>.1**2 and m<LIMIT:
            best = m
            centers[m] = pattern
            birth[m] = t
            for i in range(m):
                pair[m,i] = pair[i,m] = distance(pattern,centers[i])
            m += 1
        codes[t] = last = best
        for i in range(units):
            pattern[units+i] = decay*pattern[units+i]+(1-decay)*pattern[i]
    return codes,centers[:m].copy(),birth[:m].copy()


def build(seed):
    dest = ROOT/f"{seed}_codes.npz"
    tables = {}
    for kind in ("combined","shuffled","random"):
        prior = np.empty((0,294))
        for stage in STAGES if kind=="combined" else STAGES[:3]:
            meta = json.loads((ROOT/f"{seed}_{stage}.json").read_text())
            source = path(seed,stage,kind)
            assert sha(source)==meta["files"][kind]
            x = np.load(source,mmap_mode="r")
            codes,centers,birth = assign(x,prior,stage=="train")
            if stage=="train":
                prior = centers
                tables[kind+"_centers"] = centers
                tables[kind+"_birth"] = birth
                assert (birth[codes]<=np.arange(len(codes))).all()
            else:
                np.testing.assert_array_equal(centers,prior)
            tables[kind+"_"+stage] = codes
    with dest.open("xb") as f:
        np.savez_compressed(f,**tables)
    write(dest.with_suffix(".json"),dict(sha256=sha(dest)))
    print(seed,[len(v) for k,v in tables.items() if k.endswith("_centers")],flush=True)


if __name__=="__main__":
    for seed in LOCAL_SEEDS:
        for _ in range(180):
            if (ROOT/f"{seed}_blank.json").exists():
                break
            time.sleep(2)
        build(seed)
