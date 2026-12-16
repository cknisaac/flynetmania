"""Left-eye spatial checks independent of game targets and actions."""
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import io
import json
import subprocess
import sys
import numpy as np

from . import fafb_audit as fafb
from .visual_fields import reconstruct, tables, indexed, matrix
from .projection import centers, evaluate, project_activity, normalize
from .probes import cases
from behavior.screens import sha, write, MIXES

COLUMN_SHA = "bdf4ce7f62cc63493d53eefad3816ff2dfd08b190e97b35a492e0e453df2f0f6"
CACHE = Path(".cache/visual-002")
REFERENCE = Path("results/projection-001/states.npz")


def left_columns(cache):
    name = "column_assignment.csv.gz"
    raw = fafb.verified(cache/name,fafb.ROOT+name,COLUMN_SHA)
    rows = csv.DictReader(io.StringIO(gzip.decompress(raw).decode()))
    labels = fafb.annotations(cache)
    cols = {}
    mismatched = 0
    for row in rows:
        if row["hemisphere"]!="left":
            continue
        ident,typ = row["root_id"],row["type"]
        if labels.get(ident,())[:2]!=(typ,"left"):
            mismatched += 1
            continue
        if typ in fafb.MODELED and typ not in {f"R{i}" for i in range(1,9)}:
            assert ident not in cols
            cols[ident] = (int(row["p"]),int(row["q"]))
    return cols,mismatched


def folds(x,y,groups):
    """Fit only on rows outside each held-out group."""
    a = np.c_[x,np.ones(len(x))]
    estimates = np.empty_like(y,dtype=float)
    mean = np.empty_like(estimates)
    for group in np.unique(groups):
        test = groups==group
        beta,_,rank,_ = np.linalg.lstsq(a[~test],y[~test],rcond=None)
        if rank!=3:
            raise ValueError("Insufficient independent spatial anchors")
        estimates[test] = a[test]@beta
        mean[test] = y[~test].mean(0)
    return estimates,mean


def locate(cache,fields,plane,spacing):
    cols,excluded = left_columns(cache)
    incoming = fafb.read_incoming(cache,set(fields),True)
    anchors = {}
    for vpn in sorted(fields):
        links = incoming[vpn]
        roots = sorted(links.keys() & cols.keys())
        points = [cols[r] for r in roots]
        rays = sorted(i for i in fields[vpn] if i<len(plane))
        if len(set(points))<3 or not rays:
            continue
        center = np.average(points,axis=0,weights=[links[r] for r in roots])
        anchors[vpn] = dict(columns=len(set(points)),pq=center.tolist(),
                            native=plane[rays].mean(0).tolist())
    x,y = (np.array([r[k] for r in anchors.values()]) for k in ("pq","native"))
    rng = np.random.default_rng(7001)
    group = rng.permutation(len(y))%5
    predicted,baseline = folds(x,y,group)
    def error(a,b):
        return np.linalg.norm(a-b,axis=1)/spacing
    distances = error(predicted,y)
    median = np.median(distances)
    null = []
    for _ in range(1000):
        perm = rng.permutation(y)
        null.append(np.median(error(folds(x,perm,group)[0],perm)))
    p = float((1+np.sum(np.asarray(null)<=median))/1001)
    for i,row in enumerate(anchors.values()):
        row.update(prediction=predicted[i].tolist(),fold=int(group[i]),error=distances[i])
    return dict(columns_sha=COLUMN_SHA,excluded_type_side=excluded,matching_roots=len(cols),
                targets=len(y),anchors=anchors,median_error=median,spacing=spacing,
                median_mean_predictor=np.median(error(y,baseline)),
                permutation_median=np.median(null),p=p,
                localized=bool(len(y)>=30 and median<=1 and p<.05))


def sample_fields(plane,spacing,fields,vpns,convert):
    yx = centers()
    xy = np.stack([yx[:,1]/208-2,1-yx[:,0]/208],axis=1)
    distances = np.linalg.norm(xy[:,None]-plane[None],axis=2)
    nearest = distances.argmin(1)
    seen = distances.min(1)<=spacing
    masks = np.zeros((len(plane),len(vpns)))
    for j,vpn in enumerate(vpns):
        key = convert.get(vpn)
        if key in fields:
            masks[sorted(i for i in fields[key] if i<len(plane)),j] = 1.
    pool = masks[nearest]*seen[:,None]
    for i,k in enumerate(nearest):
        expected = [j for j,vpn in enumerate(vpns) if seen[i] and k in fields.get(convert.get(vpn),())]
        np.testing.assert_array_equal(np.flatnonzero(pool[i]),expected)
    return normalize(pool),nearest,seen


def corrected_ids(data,original):
    sources = sorted(matrix(data["revision"]))
    def signatures(key):
        m = matrix(data[key])
        out = defaultdict(list)
        for kc in list(data[key][0])[1:]:
            out[tuple(m[s].get(kc,0) for s in sources)].append(kc)
        return out
    new = signatures("revision")
    before = signatures("Figure5_VPN_LVIN_KC_connectivity")
    assert set(new)==set(before)
    mapping = {}
    for signature,old in before.items():
        assert len(old)==len(new[signature])
        for key in old:
            mapping[key] = new[signature][0] if len(old)==1 else ""
    return np.asarray([mapping[k] for k in original])


def sensory_inputs(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert list(cases())==json.loads((folder/"cases.json").read_text())
    chunks = []
    for file,digest in manifest["models"]["000"]["chunks"].items():
        assert sha(folder/file)==digest
        with np.load(folder/file) as part:
            chunks.append(part["final"])
    keep = [c["task"]!="grid" for c in cases()]
    return np.concatenate(chunks)[keep]-np.load(folder/"000_blank.npy")[-1]


def run(out,cache=CACHE):
    out.mkdir(exist_ok=False,parents=True)
    folder = Path("runs/visibility-001")
    write(out/"study.json",dict(stage=7,step=0,task="visual assay",training=False,
        checkpoint="FlyVis 000",projection_sha=sha(REFERENCE),columns=COLUMN_SHA,
        input_manifest=sha(folder/"manifest.json"),blank=sha(folder/"000_blank.npy"),
        git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    data = tables(cache,False)
    _,_,fields,_ = reconstruct(cache)
    plane = np.array([[-float(x["Moll_x"]),float(x["Moll_y"])] for x in data["lobula_eye_map"]])
    distances = np.linalg.norm(plane[:,None]-plane[None],axis=2)
    np.fill_diagonal(distances,np.inf)
    spacing = np.median(distances.min(1))
    report = locate(cache,fields,plane,spacing)
    write(out/"localization.json",report)
    with np.load(REFERENCE) as file:
        saved = {k:file[k] for k in file if "response" not in k}
    convert = {s:r["updated_id"] for s,r in indexed(data["bank"],"vpn").items()}
    native,nearest,seen = sample_fields(plane,spacing,fields,saved["vpn_ids"],convert)
    disk = saved["pooling"]
    common = (native.sum(0)>0)&(disk.sum(0)>0)
    ids = corrected_ids(data,saved["kc_ids"])
    arrays = dict(nearest=nearest,seen=seen,common=common,revised_ids=ids)
    x = sensory_inputs(folder)
    assert x.shape==(1200,10,721)
    result = dict(receptors_covered=int(seen.sum()),fields=len(common),
                  matched=int(common.sum()),identified_targets=int((ids!="").sum()))
    for variant,pool in (("disk",disk),("native",native)):
        arrays[variant] = pool*common[None,:]
        result[variant]={}
        for seed in MIXES:
            z = project_activity(x,dict(saved,pooling=arrays[variant]),seed)
            arrays[f"{variant}_{seed}"] = z.astype(np.float32)
            result[variant][seed] = evaluate(z)
    result["sensory_pass"] = bool(all(min(v["direction"],v["position"])>=.7
                                  for v in result["native"].values()))
    np.savez_compressed(out/"responses.npz",**arrays)
    with np.load(out/"responses.npz") as disk_data:
        for key,value in arrays.items():
            np.testing.assert_array_equal(value,disk_data[key])
    write(out/"scores.json",result)
    print({k:v for k,v in report.items() if k!="anchors"})
    print(result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
