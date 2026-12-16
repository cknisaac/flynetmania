"""Deterministic stimulus recipes. Only rendered pixels enter the visual model."""
from pathlib import Path
import json
import hashlib
import subprocess
import sys

import numpy as np

ROOT = Path("runs/behavior-001")
MIXES = (818,819,820)
SEEDS = range(1201,1213)
LOCAL_SEEDS = range(2201,2213)
REPEAT_SEEDS = range(3201,3213)
ORDER_SEEDS = range(4201,4207)
STAGES = ("train","familiar","transfer","shift","dense","omit","blank")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def packed(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def cues(seed, permuted=False):
    starts = np.cumsum(np.random.default_rng(seed).integers(110,171,400))
    rng = np.random.default_rng(seed+10000*permuted)
    labels = np.concatenate([rng.permutation(np.arange(50)%2) for _ in range(8)])
    frames = np.full((3,416,416),.5,np.float32)
    frames[1,:,:208],frames[1,:,208:] = 1.,0.
    frames[2] = 1-frames[1]
    ids = np.zeros(starts[-1]+130,dtype=np.int32)
    for onset, label in zip(starts, labels):
        ids[onset:onset+60] = 1+label
    return frames, ids, starts*5, labels


def chart(seed, stage):
    if stage not in STAGES:
        raise ValueError(stage)
    key = "familiar" if stage in ("shift","blank") else stage
    rng = np.random.default_rng(seed*100+STAGES.index(key))
    count = dict(train=2000, familiar=400, transfer=400, dense=120, omit=120)[key]
    if key == "transfer":
        fresh = seed in LOCAL_SEEDS
        pattern = [133,159,193,251,308] if fresh else [131,156,197,245,315]
        speeds = [700,900,1050] if fresh else [725,875,1100]
        if seed in REPEAT_SEEDS:
            pattern,speeds = [136,154,199,248,311],[675,925,1075]
        if seed in ORDER_SEEDS:
            pattern,speeds = [135,155,196,246,312],[690,910,1090]
        gaps = np.concatenate([rng.permutation(pattern) for _ in range(count//5)])
        velocities = rng.choice(speeds,count)
    elif key in ("dense","omit"):
        gaps = rng.choice([65,75,90],count) if key == "dense" else np.full(count,160)
        velocities = np.full(count,800)
    else:
        # Random inter-onsets with fixed sum and an equal recording horizon.
        gaps = rng.permutation(np.tile([144,153,161,168,174,182,189,201,217,281],count//10))
        velocities = rng.choice([650,800,950],count)
        if stage == "train":
            velocities[:500] = 800
    targets = np.cumsum(gaps)+40
    n = int(targets[-1]+150)
    if stage == "omit":
        velocities[4::5] = 0
    return n, targets, velocities, 212 if stage == "shift" else 272


def picture(positions=(), stripe=272):
    frame = np.full((416,416),.5,np.float32)
    frame[stripe-2:stripe+2] = .15
    for y in positions:
        if -17 < y < 433:
            frame[max(0,y-17):y+17,168:248] = 1.
    return frame


def game(seed, stage):
    n, targets, speeds, stripe = chart(seed,stage)
    positions = {}
    if stage != "blank":
        for t,s in zip(targets,speeds):
            if s == 0:
                continue
            for delta in range(-110, 90):
                y = stripe+round(int(delta*s)/200)
                if -17 < y < 433:
                    positions.setdefault(t+delta,[]).append(y)
    keys = list(dict.fromkeys([()]+[tuple(v) for v in positions.values()]))
    index = {k:i for i,k in enumerate(keys)}
    bank = np.stack([picture(k,stripe) for k in keys])
    ids = np.zeros(n,np.int32)
    for t, v in positions.items():
        ids[t] = index[tuple(v)]
    # A target occurs at the end of the displayed frame.
    return bank, ids, (targets[speeds>0]+1)*5, speeds[speeds>0]


def recipe(seed, stage):
    return cues(seed,stage=="yoke") if stage in ("cue","yoke") else game(seed,stage)


def path(seed, stage, kind="combined"):
    return ROOT/f"{seed}_{stage}_{kind}.npy"


def check(seed, stage, kind="combined"):
    record = json.loads((ROOT/f"{seed}_{stage}.json").read_text())
    bank, ids, targets, extra = recipe(seed,stage)
    assert record["pixels"] == [packed(bank),packed(ids)]
    assert sha(path(seed,stage,kind)) == record["files"][kind]
    return np.load(path(seed,stage,kind),mmap_mode="r"), targets, extra


def prepare(diagnostic=False, local=False, order=False):
    from .stream import Optics, SHA256, PROJECTION_SHA
    ROOT.mkdir(parents=True,exist_ok=True)
    optics = Optics()
    driver = dict(project=PROJECTION_SHA, checkpoint=SHA256,
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  validation=optics.validate())
    print(driver,flush=True)
    seeds = LOCAL_SEEDS if local else [1818,1819,1820] if diagnostic else [*MIXES,*SEEDS]
    if order:
        seeds = ORDER_SEEDS
    for seed in seeds:
        stages = ("cue","yoke") if diagnostic or seed in MIXES else STAGES
        mix = seed-1000 if diagnostic else seed if seed in MIXES else MIXES[(seed-1201)%3]
        if local:
            mix = MIXES[(seed-2201)%3]
        if order:
            mix, stages = MIXES[(seed-ORDER_SEEDS.start)%3], STAGES[:3]
        for stage in stages:
            meta = ROOT/f"{seed}_{stage}.json"
            kinds = ("combined","shuffled","random") if not order and stage in STAGES[:3] else ("combined",)
            if meta.exists():
                for kind in kinds:
                    check(seed,stage,kind)
                continue
            bank, ids, _, _ = recipe(seed,stage)
            record = dict(**driver,mix=mix,seed=seed,stage=stage,frames=len(ids),
                          pixels=[packed(bank),packed(ids)],files={})
            write(meta.with_suffix(".pending"),record)
            result = optics.stream(bank, ids, mix, kinds)
            for kind, features in result.items():
                assert features.shape==(len(ids),147) and np.isfinite(features).all()
                f = path(seed,stage,kind)
                with f.open("xb") as dest:
                    np.save(dest,features)
                record["files"][kind] = sha(f)
            write(meta,record)
            print(seed,stage,len(ids),flush=True)


if __name__ == "__main__":
    prepare("--diagnostic" in sys.argv, "--local" in sys.argv, "--order" in sys.argv)
