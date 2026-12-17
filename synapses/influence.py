"""Leave out each whole fly at the analysis stage, keeping its three trials together."""
import json
import sys
import numpy as np
from .recorded import (BASES, CLOCKS, READOUTS, MIXES, SPEEDS, VIS, OUT,
                       anatomy, load, peaks, replay, save, observations)


def omissions(x):
    if len(x)<2:
        raise ValueError("Need two or more flies")
    means=np.stack([np.delete(x,i,axis=0).mean(0) for i in range(len(x))])
    ts,ordered=peaks(means)
    signs=(means.mean(-1)>0).all(-1)
    return dict(times=ts.tolist(),expected_sign=signs.tolist(),
                both=(ordered & signs).tolist())


def audit():
    ref=json.loads((OUT/"summary.json").read_text())
    slots,counts=anatomy()
    blank={}
    result={}
    for speed in SPEEDS:
        source=load(VIS,speed)
        for mix in MIXES:
            x=np.repeat(source[str(mix)][:400,slots].astype(float).T,5,axis=1)
            for clock in CLOCKS:
                with np.load(OUT/f"{speed}_{mix}_{clock}.npz") as f:
                    raw=replay(f["changes"],x,counts)
                    np.testing.assert_allclose(raw.mean(2),f["mean_drive_change"],atol=1e-12)
                if not speed:
                    blank[mix,clock]=raw
                    continue
                curves=raw-blank[mix,clock]
                if clock.startswith("shock"):
                    curves=-curves
                for r,rule in enumerate(READOUTS):
                    for b,base in enumerate(BASES):
                        for j in range(2):
                            k=f"{clock}_{rule}_{base}_{speed}_{mix}_{j}"
                            effects=curves[r,b,:,:,j]
                            row=observations(effects)
                            for field,v in row.items():
                                np.testing.assert_allclose(v,ref[k][field],atol=1e-12)
                            result[k]=omissions(effects)
                            if row["ordered"] and row["expected_sign"]:
                                if k.startswith("sucrose5_transmitted_prior"):
                                    print(k,np.flatnonzero(result[k]["both"])+1)
    assert result.keys()==ref.keys()
    passed=[v for k,v in result.items() if ref[k]["ordered"] and ref[k]["expected_sign"]]
    print(len(result),"groups",len(passed),"positive",sum(all(x["both"]) for x in passed),"stable")
    return result


if __name__=="__main__":
    data=audit()
    file=OUT/"influence.json"
    if "--verify" in sys.argv:
        assert data==json.loads(file.read_text())
    else:
        save(file,data)
