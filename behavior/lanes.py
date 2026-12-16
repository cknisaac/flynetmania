"""Original four-column stimuli. Only image batches are handed to FlyVis."""
from itertools import combinations
import json
import subprocess
import numpy as np

from .screens import ROOT, MIXES, path, packed, write, sha
from .memory import assign

SEEDS = range(5201,5204)
KEYS = (2,0,3,1)  # physical switch at each screen position, environment only
PHASES = ("singles_train","singles","chords","practice","song")
# Onsets within a four-beat bar, measured in sixteenths. A negative number
# encodes a two-note chord at the corresponding one-based absolute position.
PRACTICE = ((-1,4,8,12),(0,2,4,7,-9,12),(0,4,6,8,9,10,11,14),(0,-5,8),
            (0,3,6,-9,12,14),(-1,4,6,7,8,12),(0,2,4,6,8,-11,14),(-1,4,8))
SONG = ((-1,3,4,8,11,12),(0,4,6,7,-9,14),(0,2,6,8,-13),(0,1,2,3,8),
        (0,4,-7,8,10,12,15),(-1,4,7,8,12,13,14),(0,2,4,5,6,8,-13),(-1,6,8))


def events(seed,phase):
    rng = np.random.default_rng(seed*100+PHASES.index(phase))
    result = []
    tick = 160
    if phase in PHASES[:3]:
        count = {"singles_train":4000,"singles":400,"chords":200}[phase]
        catalog = list(combinations(range(4),2 if phase=="chords" else 1))
        while len(result)<count:
            for i in rng.permutation(len(catalog)):
                result.append((tick,catalog[i]))
                tick += int(rng.integers(140,181))
                if len(result)==count:
                    break
        return result,tick+40
    patterns,bars = (PRACTICE,128) if phase=="practice" else (SONG,32)
    free = np.zeros(4,int)
    for bar in range(bars):
        for pos in patterns[bar%len(patterns)]:
            t = tick+25*(pos if pos>=0 else -pos-1)
            available = np.flatnonzero(free<=t)
            chosen = rng.choice(available,1+int(pos<0),replace=False)
            free[chosen] = t+100
            result.append((t,tuple(sorted(map(int,chosen)))))
        tick += 400
    return result,tick+160


class Raster:
    """A lossless tile bank so long simultaneous sweeps fit in memory."""
    def __init__(self,tiles,index):
        self.tiles = tiles
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self,i):
        selected = self.tiles[self.index[i]]
        return selected.swapaxes(-3,-2).reshape(*selected.shape[:-3],416,416)

    def digest(self,ids):
        return [packed(self.tiles),packed(self.index),packed(ids)]


def movie(seed,phase):
    timeline,n = events(seed,phase)
    per_key = [[] for _ in KEYS]
    # Compose all visible notes, including tails of previous same-lane taps.
    yy = {}
    for frame,lanes in timeline:
        for lane in lanes:
            per_key[KEYS[lane]].append((frame+1)*5)
            for delta in range(-72,41):
                yy.setdefault((frame+delta,lane),[]).append(272+4*delta)
    table = {():0}
    screen = np.zeros((n,4),np.int32)
    for address,values in yy.items():
        screen[address] = table.setdefault(tuple(values),len(table))
    tiles = np.full((len(table),416,104),.5,np.float32)
    tiles[:,270:274] = .15
    for values,i in table.items():
        for y in values:
            tiles[i,max(y-17,0):y+17,12:92] = 1.
    index,ids = np.unique(screen,axis=0,return_inverse=True)
    targets = [np.asarray(t,dtype=np.int64) for t in per_key]
    assert all(np.all(np.diff(t)>=500) for t in targets)
    return Raster(tiles,index),ids.reshape(-1).astype(np.int32),targets


def load(seed,phase):
    bank,ids,t = movie(seed,phase)
    meta = json.loads((ROOT/f"{seed}_{phase}.json").read_text())
    f = path(seed,phase)
    assert meta["pixels"]==bank.digest(ids) and meta["files"]["combined"]==sha(f)
    return np.load(f,mmap_mode="r"),t


def prepare():
    from .stream import Optics, SHA256, PROJECTION_SHA
    ROOT.mkdir(parents=True,exist_ok=True)
    eye = Optics()
    driver = dict(project=PROJECTION_SHA,checkpoint=SHA256,
        git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        validation=eye.validate())
    print(driver,flush=True)
    for seed,mix in zip(SEEDS,MIXES,strict=True):
        for phase in PHASES:
            meta = ROOT/f"{seed}_{phase}.json"
            if meta.exists():
                load(seed,phase)
                continue
            bank,ids,_ = movie(seed,phase)
            info = dict(**driver,pixels=bank.digest(ids),seed=seed,mix=mix,stage=phase,frames=len(ids))
            write(meta.with_suffix(".pending"),info)
            x = eye.stream(bank,ids,mix)["combined"]
            assert x.shape==(len(ids),147) and np.isfinite(x).all()
            f = path(seed,phase)
            with f.open("xb") as dest:
                np.save(dest,x)
            info["files"] = dict(combined=sha(f))
            write(meta,info)
            print(seed,phase,len(ids),len(bank),flush=True)
        make_codes(seed)


def make_codes(seed):
    prior = np.empty((0,294))
    arrays = {}
    for phase in PHASES:
        x,_ = load(seed,phase)
        learn = phase==PHASES[0]
        codes,centers,birth = assign(x,prior,learn)
        if learn:
            prior = centers
            arrays.update(centers=centers,birth=birth)
            assert np.all(birth[codes]<=np.arange(len(x)))
        else:
            np.testing.assert_array_equal(centers,prior)
        arrays[phase] = codes
    dest = ROOT/f"{seed}_codes.npz"
    if dest.exists():
        with np.load(dest) as saved:
            for k,v in arrays.items():
                np.testing.assert_array_equal(v,saved[k])
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f,**arrays)
        write(dest.with_suffix(".json"),dict(sha256=sha(dest)))
    print(seed,len(prior),"visual prototypes",flush=True)


if __name__=="__main__":
    prepare()
