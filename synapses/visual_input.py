"""Render an intervention-independent screen and record its causal KC streams."""
import sys
from pathlib import Path
import subprocess
import json
import numpy as np
from .anatomy import digest,save
from behavior.screens import picture,packed,MIXES

DUR = 4600
SPEEDS = (0,650,800,950)
OUT = Path("results/visual-delay-001")


def movie(speed):
    if speed not in SPEEDS:
        raise ValueError(speed)
    keys = [()]
    ids = np.zeros(DUR,np.int32)
    if speed:
        for i in range(DUR):
            y=272+round((i-199)*speed/200)
            if -17<y<433:
                ids[i]=len(keys)
                keys.append((y,))
    return np.stack([picture(k) for k in keys]),ids


def run(out):
    from behavior.stream import Optics, PROJECTION_SHA, SHA256
    eye=Optics()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"capture.json",dict(git=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),checkpoint=SHA256,projection=PROJECTION_SHA,
        validation=eye.validate(),speeds=SPEEDS,mixes=MIXES,frames=DUR,frame_ms=5,
        screen=[416,416],task="open-loop sensory assay",keys=None,judgments=None))
    records={}
    for speed in SPEEDS:
        bank,ids=movie(speed)
        data={}
        for mix in MIXES:
            x=eye.stream(bank,ids,mix)["combined"]
            assert x.shape==(DUR,147) and np.isfinite(x).all() and x.min()>=0
            data[str(mix)]=x
        name=out/f"activity_{speed}.npz"
        np.savez_compressed(name,**data)
        with np.load(name) as f:
            for k,x in data.items():
                np.testing.assert_array_equal(x,f[k])
        records[str(speed)]=dict(pixels=[packed(bank),packed(ids)],data=digest(name))
        print(speed,len(bank),flush=True)
    save(out/"inputs.json",records)


def load(out,speed):
    bank,ids=movie(speed)
    expected=json.loads((out/"inputs.json").read_text())[str(speed)]
    path=out/f"activity_{speed}.npz"
    assert expected["pixels"]==[packed(bank),packed(ids)] and expected["data"]==digest(path)
    with np.load(path) as a:
        return dict(a)


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
