"""Extract auditable, side-specific KC outputs, DAN inputs and CRE011 contacts."""
import csv
import gzip
from collections import Counter
from pathlib import Path
import json
import hashlib
import sys

import numpy as np
from vision.fafb_audit import ALL_SHA, FILTERED_SHA, ANNOTATION_SHA

CACHE = Path(".cache/visual-002")
SLOTS = Path("results/registration-001/responses.npz")
SOURCE = Path("results/projection-001/states.npz")
LOBE = "MB_ML_L"
PAIRS = {"MBON05":"PAM08","MBON12":"PPL103"}
FILES = {"neurons.tsv":ANNOTATION_SHA,"connections_princeton.csv.gz":FILTERED_SHA,
         "connections_princeton_no_threshold.csv.gz":ALL_SHA}
REPORT = Path("results/synapse-001")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,record):
    with path.open("x",encoding="utf-8") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")


def identify(ids,annotations):
    slots = []
    seen = set()
    for index,key in enumerate(ids):
        r = annotations.get(key)
        if not key:
            reason = "ambiguous signature"
        elif not r:
            reason = "unmatched root"
        elif (r["cell_type"],r["side"])!=("KCg-d","left"):
            reason = "type or side mismatch"
        else:
            if key in seen or "acetylcholine" not in r["known_nt"]:
                raise ValueError("Duplicate or unsupported KC")
            reason = None
            seen.add(key)
        slots.append(dict(index=index,root=key,exclude=reason))
    return slots


def reduce_edges(path,kcs,mbons,dans,recipient):
    kcs,mbons,dans = ({k.encode() for k in keys} for keys in (kcs,mbons,dans))
    recipient = recipient.encode()
    edges = Counter()
    with gzip.open(path,"rb") as f:
        if next(f).strip()!=b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unknown connectivity schema")
        for line in f:
            pre,post,where,count,nt = line.split(b",")
            if post==recipient or pre==recipient or (pre in kcs and post in mbons) or (
                    pre in dans and post in kcs):
                edges[pre.decode(),post.decode(),where.decode(),nt.strip().decode()] += int(count)
    return edges


def compare(unfiltered,filtered):
    totals = Counter()
    for (src,dst,_,_),count in unfiltered.items():
        totals[src,dst] += count
    expected = Counter({key:n for key,n in unfiltered.items() if totals[key[:2]]>=5})
    if expected!=filtered:
        raise ValueError(f"Filter disagreement {sum((expected-filtered).values())}, "
                         f"{sum((filtered-expected).values())}")


def assemble(slots,labels,recipient,edges):
    idx = {r["root"]:r["index"] for r in slots if r["exclude"] is None}
    kc_targets = Counter()
    kc_inputs = Counter()
    receiver = Counter()
    for (a,b,region,_),n in edges.items():
        if region==LOBE:
            if a in idx and labels[b]["cell_type"] in PAIRS:
                kc_targets[b,a]+=n
            if b in idx and labels[a]["cell_type"] in PAIRS.values():
                kc_inputs[a,b]+=n
        if b==recipient:
            receiver[a]+=n
    mb = sorted({m for m,k in kc_targets if receiver[m]})
    dan = sorted({d for d,k in kc_inputs})
    kc = [r["root"] if not r["exclude"] else None for r in slots]
    contact = np.array([[kc_targets[m,k] for k in kc] for m in mb],dtype=np.int32)
    teaching = np.array([[kc_inputs[d,k] for k in kc] for d in dan],dtype=np.int32)
    eligible = np.zeros_like(contact,bool)
    for i,m in enumerate(mb):
        dantype = PAIRS[labels[m]["cell_type"]]
        select = [j for j,d in enumerate(dan) if labels[d]["cell_type"]==dantype]
        if select:
            eligible[i] = (contact[i]>0)&(teaching[select].sum(axis=0)>0)
    values = dict(kc_to_mbon=contact,dan_to_kc=teaching,eligible=eligible,
                  mbon_to_cre=np.array([receiver[m] for m in mb]),
                  mbon_ids=np.asarray(mb),dan_ids=np.asarray(dan),
                  kc_ids=np.array([k or "" for k in kc]))
    detail = []
    for i,m in enumerate(mb):
        detail.append(dict(root=m,type=labels[m]["cell_type"],side=labels[m]["side"],
            presynaptic_kcs=int((contact[i]>0).sum()),contacts=int(contact[i].sum()),
            eligible=int(eligible[i].sum()),to_cre=int(receiver[m])))
    return values,dict(outputs=detail,dan_cells=len(dan),dan_contacts=int(teaching.sum()),
        total_input_to_cre=sum(receiver.values()),selected_input_to_cre=sum(receiver[m] for m in mb),
        cre_direct_descending=sum(n for (a,b,_,_),n in edges.items()
                              if a==recipient and labels.get(b,{}).get("super_class")=="descending"),
        cre_to_pam_ppl=sum(n for (a,b,_,_),n in edges.items() if a==recipient and
                              labels.get(b,{}).get("cell_type","").startswith(("PAM","PPL1"))))


def build(cache,out):
    for name,expected in FILES.items():
        if digest(cache/name)!=expected:
            raise ValueError(f"Unexpected hash for {name}")
    with (cache/"neurons.tsv").open(encoding="utf8") as f:
        labels = {r["root_id"]:{k:r[k] for k in ("cell_type","side","super_class","top_nt","known_nt")}
                  for r in csv.DictReader(f,delimiter="\t")}
    with np.load(SLOTS) as data:
        ids = data["revised_ids"].tolist()
    # Align the optical outputs by incoming signature again before using these IDs.
    from vision.registration import corrected_ids, tables
    with np.load(SOURCE) as data:
        np.testing.assert_array_equal(ids,corrected_ids(tables(cache,False),data["kc_ids"]))
    slots = identify(ids,labels)
    kcs = {r["root"] for r in slots if r["exclude"] is None}
    mbons = {k for k,r in labels.items() if r["cell_type"] in PAIRS}
    dans = {k for k,r in labels.items() if r["cell_type"] in PAIRS.values()}
    recipient, = [k for k,r in labels.items() if r["cell_type"]=="CRE011" and r["side"]=="left"]
    def read(suffix):
        return reduce_edges(cache/("connections_princeton"+suffix+".csv.gz"),kcs,mbons,dans,recipient)
    edges = read("_no_threshold")
    filtered = read("")
    compare(edges,filtered)
    arrays,full = assemble(slots,labels,recipient,edges)
    _,limited = assemble(slots,labels,recipient,filtered)
    roots = {k for key in edges for k in key[:2]}
    report = dict(files=FILES,projection=digest(SOURCE),identity=digest(SLOTS),slots=slots,
        supported=len(kcs),top_nt=dict(Counter(labels[k]["top_nt"] for k in kcs)),
        roi=LOBE,recipient=recipient,all_contacts=full,five_contact=limited,
        cell_labels={k:labels[k] for k in sorted(roots|kcs) if k in labels},
        unknown_partners=sorted(roots-labels.keys()))
    out.mkdir(exist_ok=False,parents=True)
    with (out/"contacts.csv").open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["pre","post","neuropil","nt","contacts","passes_filter"])
        for key,n in sorted(edges.items()):
            writer.writerow([*key,n,int(key in filtered)])
    np.savez_compressed(out/"circuit.npz",**arrays)
    with np.load(out/"circuit.npz") as f:
        for k in arrays:
            np.testing.assert_array_equal(f[k],arrays[k])
    report["hashes"] = {n:digest(out/n) for n in ("contacts.csv","circuit.npz")}
    save(out/"anatomy.json",report)
    print(len(kcs),full,limited,flush=True)


if __name__=="__main__":
    build(CACHE,Path(sys.argv[1]) if len(sys.argv)>1 else REPORT)
