"""Frozen, pixel-derived histories and crossed rewires for Stage 6."""
import json
import subprocess
import sys
import time
import numpy as np
from .screens import ROOT, REPEAT_SEEDS, MIXES, check, packed, path, sha, recipe, write
from .memory import assign

REWIRES = (6301,6302,6303)
KINDS = ("combined",) + tuple(f"shuffle{i}" for i in REWIRES)
STAGES = ("train","familiar","transfer")


def prepare():
    from .stream import Optics, SHA256, PROJECTION_SHA, torch
    from vision.projection import controls, normalize
    ROOT.mkdir(parents=True,exist_ok=True)
    eye = Optics()
    data = eye.saved
    matrices = {}
    for k,seed in zip(KINDS[1:],REWIRES):
        contacts,_ = controls(data["contacts"],seed)
        w = (data["direct"]+data["relay"]) @ normalize(np.sqrt(contacts))
        for mix in MIXES:
            eye.weights[mix,k] = torch.as_tensor(w,dtype=torch.float)
        matrices[k] = contacts
    assert len(set(map(packed,matrices.values())))==len(REWIRES)
    dest = ROOT/"repeat_wiring.npz"
    if dest.exists():
        with np.load(dest) as f:
            for key in matrices:
                np.testing.assert_array_equal(f[key],matrices[key])
    else:
        np.savez_compressed(dest,**matrices)
    driver = dict(project=PROJECTION_SHA,checkpoint=SHA256,wiring=sha(dest),
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  validation=eye.validate())
    print(driver,flush=True)
    for seed in REPEAT_SEEDS:
        mix = MIXES[(seed-REPEAT_SEEDS.start)%3]
        for stage in STAGES:
            meta = ROOT/f"{seed}_{stage}.json"
            if meta.exists():
                for k in KINDS:
                    check(seed,stage,k)
                continue
            bank,ids,_,_ = recipe(seed,stage)
            record = dict(**driver,mix=mix,seed=seed,stage=stage,frames=len(ids),
                          pixels=[packed(bank),packed(ids)],files={})
            write(meta.with_suffix(".pending"),record)
            start = time.perf_counter()
            hist = eye.stream(bank,ids,mix,KINDS)
            for k,x in hist.items():
                assert x.shape==(len(ids),147) and np.isfinite(x).all()
                file = path(seed,stage,k)
                with file.open("xb") as f:
                    np.save(f,x)
                record["files"][k] = sha(file)
            record["wall_seconds"] = time.perf_counter()-start
            write(meta,record)
            print(seed,stage,round(record["wall_seconds"],1),flush=True)
            del hist,x,bank


def dictionary(seed, kinds=KINDS):
    dest = ROOT/f"{seed}_codes.npz"
    if dest.exists():
        assert sha(dest)==json.loads(dest.with_suffix(".json").read_text())["sha256"]
        return
    tables = {}
    for kind in kinds:
        prior = np.empty((0,294))
        for stage in STAGES:
            source = path(seed,stage,kind)
            meta = json.loads((ROOT/f"{seed}_{stage}.json").read_text())
            assert sha(source)==meta["files"][kind]
            x = np.load(source,mmap_mode="r")
            codes,centers,birth = assign(x,prior,stage=="train")
            if stage=="train":
                prior = centers
                tables[kind+"_centers"] = prior
                tables[kind+"_birth"] = birth
                assert (birth[codes]<=np.arange(len(codes))).all()
            else:
                np.testing.assert_array_equal(prior,centers)
            tables[kind+"_"+stage] = codes
    with dest.open("xb") as f:
        np.savez_compressed(f,**tables)
    write(dest.with_suffix(".json"),dict(sha256=sha(dest)))
    print(seed,"codes saved",flush=True)


if __name__=="__main__":
    if "--codes" in sys.argv:
        for s in REPEAT_SEEDS:
            for _ in range(150):
                if (ROOT/f"{s}_transfer.json").exists():
                    break
                time.sleep(2)
            dictionary(s)
    else:
        prepare()
