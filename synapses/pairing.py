"""Record and re-execute isolated pairing trials on identified edges."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from .anatomy import REPORT, digest, save
from .plasticity import series, MAX

STEPS = (.5,.05,.005,.0025)
CONDITIONS = ("forward","backward","both","no_dan","no_kc")
TYPES = ("discrete","continuous")
OUT = Path("results/pairing-001")


def setup():
    meta = json.loads((REPORT/"anatomy.json").read_text())
    path = REPORT/"circuit.npz"
    assert digest(path)==meta["hashes"][path.name]
    with np.load(path) as archive:
        c,mask = archive["kc_to_mbon"],archive["eligible"]
        types = np.array([meta["cell_labels"][k]["cell_type"] for k in archive["mbon_ids"]])
    return c,mask,types


def probe(dt,condition):
    t = np.arange(round(10/dt))*dt
    first = ((t>=1)&(t<2)).astype(float)
    second = ((t>=2.5)&(t<3.5)).astype(float)
    zero = first*0
    return {"forward":(first,second),"backward":(second,first),"both":(first,first),
            "no_dan":(first,zero),"no_kc":(zero,second)}[condition]


def pairing(c,mask,types):
    # Each trial isolates one active KC. All incident contacts remain in the trial.
    results = {}
    samples = {}
    edges = np.argwhere(mask)
    representatives = [np.flatnonzero(row)[0] for row in mask]
    for name in TYPES:
        for i,dt in enumerate(STEPS):
            for start,initial in (("middle",MAX/2),("ceiling",MAX)):
                for condition in CONDITIONS:
                    x,d = probe(dt,condition)
                    key = f"{name}_{i}_{start}_{condition}"
                    before = []
                    after = []
                    for j,k in edges:
                        target = (types==types[j])
                        drive = d[:,None]*target
                        mat = c[:,k:k+1].copy()
                        allowed = mask[:,k:k+1].copy()
                        hist,evoked,fast,pre,mod = series(x[:,None],drive,mat,allowed,dt,
                                                          name=="discrete",initial)
                        fixed = (~target)|(~allowed[:,0])
                        assert np.all(hist[:,fixed]==hist[0,fixed])
                        if condition in ("both","no_dan","no_kc"):
                            np.testing.assert_allclose(hist,hist[0][None].repeat(len(hist),axis=0),
                                                       rtol=0,atol=1e-14)
                        before.append(hist[0,j,0])
                        after.append(hist[-1,j,0])
                        if k==representatives[j] and i==2:
                            prefix = f"{key}_out{j}"
                            samples[prefix+"_weights"] = hist[:,:,0]
                            samples[prefix+"_input"] = evoked
                            samples[prefix+"_stimulus"] = np.c_[x,drive]
                            samples[prefix+"_states"] = np.r_[fast[:,0],pre,mod]
                    results[key] = np.column_stack((before,after))
    return dict(edges=edges,**results),samples


def replay_inputs(seed=5201):
    from behavior.screens import ROOT,packed,sha,path
    from behavior.lanes import movie
    source = path(seed,"song")
    x = np.load(source,mmap_mode="r")
    cfg = json.loads((ROOT/f"{seed}_song.json").read_text())
    assert sha(source)==cfg["files"]["combined"]
    bank,ids,_ = movie(seed,"song")
    assert bank.digest(ids)==cfg["pixels"]
    with np.load("results/sequence-001/5201_song_trained_0.npz") as record:
        assert packed(x)==json.loads(str(record["config"]))["actual_input"]
    return x.copy(),cfg


def downstream(edges,c,mask,types,x):
    assert x.shape[1]==c.shape[1] and np.isfinite(x).all()
    # Compare the same visual drive with unmodified and independently paired synapses.
    output = dict(kc=x)
    before = (x.astype(float)@c.T)*(MAX/2)
    output["before"] = before
    for condition in ("forward","backward"):
        for kind in TYPES:
            label = f"{kind}_2_middle_{condition}"
            delta = np.diff(edges[label],axis=1)[:,0]
            values = []
            for a,(j,k) in enumerate(edges["edges"]):
                change = delta[a]*c[j,k]*x[:,k].astype(float)
                values.append([np.max(abs(change)),np.mean(change)])
                if k==np.flatnonzero(mask[j])[0]:
                    new = np.where(c>0,MAX/2,0.)
                    eligible = mask[:,k] & (types==types[j])
                    new[eligible,k]+=delta[a]
                    prediction = x.astype(float)@(c*new).T
                    np.testing.assert_allclose(prediction[:,j]-before[:,j],change,atol=1e-12)
                    output[f"{label}_out{j}"] = prediction
            output[label+"_effects"] = np.array(values)
    return output


def describe(edges,down):
    results = {}
    for name in TYPES:
        record = results[name] = {}
        for condition in ("forward","backward"):
            def relative(i,level):
                w=edges[f"{name}_{i}_{level}_{condition}"]
                delta = w[:,1]/w[:,0]-1
                assert np.ptp(delta)<1e-12
                return float(delta[0])
            values=[relative(i,"middle") for i in range(len(STEPS))]
            high = [relative(i,"ceiling") for i in range(len(STEPS))]
            effects = down[f"{name}_2_middle_{condition}_effects"]
            record[condition] = dict(relative=values,initial_max=high,
                relative_step_error=abs(values[-2]/values[-1]-1) if values[-1] else None,
                changed_inputs=int(np.sum(effects[:,0]>1e-12)),
                mean_signed_drive=float(effects[:,1].mean()))
        record["stable"] = bool(all(record[k]["relative_step_error"] is not None
                                   and record[k]["relative_step_error"]<.01
                                   for k in ("forward","backward")))
        record["signs"] = bool(max(record["forward"]["relative"])<0<
                                min(record["backward"]["relative"]))
    return results


def verify(out):
    cfg = json.loads((out/"study.json").read_text())
    assert cfg["step_s"]==list(STEPS) and cfg["circuit"]==digest(REPORT/"circuit.npz")
    c,mask,types = setup()
    with np.load(out/"visual.npz") as visual:
        x=visual["kc"]
    from behavior.screens import packed
    assert packed(x)==cfg["kc_sha256"]
    edges,samples = pairing(c,mask,types)
    visual = downstream(edges,c,mask,types,x)
    for file,arrays in [("edges",edges),("samples",samples),("visual",visual)]:
        with np.load(out/(file+".npz")) as f:
            assert set(f)==set(arrays)
            for k in arrays:
                np.testing.assert_allclose(f[k],arrays[k],atol=1e-12,rtol=1e-10)
    actual = describe(edges,visual)
    saved = json.loads((out/"summary.json").read_text())
    assert actual==saved
    print("Verified",len(edges["edges"]),"edges,",len(x),"pixel-derived frames")


def run(out):
    from behavior.screens import packed
    c,mask,types = setup()
    x,info = replay_inputs()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"study.json",dict(task="isolated physiology and open-loop sensory replay",
        git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        step_s=STEPS,conditions=CONDITIONS,arms=TYPES,baseline=[MAX/2,MAX],
        duration_s=10,pulses_s=[[1,2],[2.5,3.5]],circuit=digest(REPORT/"circuit.npz"),
        kc_sha256=packed(x),sensor=info,keys=None,judgments=None))
    edges,samples = pairing(c,mask,types)
    visual = downstream(edges,c,mask,types,x)
    for name,result in [("edges",edges),("samples",samples),("visual",visual)]:
        np.savez_compressed(out/(name+".npz"),**result)
    report=describe(edges,visual)
    save(out/"summary.json",report)
    print(report)
    verify(out)


if __name__=="__main__":
    if "--verify" in sys.argv:
        verify(Path(sys.argv[2]) if len(sys.argv)>2 else OUT)
    else:
        run(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
