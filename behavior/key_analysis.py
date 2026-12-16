"""Offline multi-key scoring. No target-aligned features enter the policy."""
import json
from pathlib import Path
import sys
import numpy as np
from .analysis import audit, metrics
from .records import replay_score
from .keys import arms, open_episode
from .screens import write


def measure(logs,window,rotate=False):
    expected = np.unique(np.concatenate([log["presentation"] for log in logs]))
    active = np.zeros((len(expected),4),bool)
    pressed = np.zeros_like(active)
    success = np.ones_like(active)
    per_key = []
    arrays = []
    for key,log in enumerate(logs):
        t = log["presentation"]
        down = logs[(key-int(rotate))%4]["down"]
        judgments = replay_score(down,t,(),2)
        if not rotate:
            np.testing.assert_array_equal(judgments,log["judgments"])
        data = audit(t,down,judgments)
        per_key.append(dict(metrics(data),presses=len(down)))
        arrays.append(data)
        ix = expected.searchsorted(t)
        active[ix,key] = True
        success[ix,key] = data["first_great"]
        pressed[:,key] = down.searchsorted(expected+window,"right")>down.searchsorted(expected-window)
    combined = {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0] if k!="cell"}
    onsets = np.concatenate([log["presentation"] for log in logs])
    order = np.argsort(onsets,kind="stable")
    blocks = [metrics({k:v[idx] for k,v in combined.items()})
              for idx in np.array_split(order,min(8,len(order)))]
    exact = (pressed==active).all(1)
    all_great = success.all(1)
    chords = active.sum(1)>1
    return dict(metrics(combined),onsets=len(expected),presses=sum(r["presses"] for r in per_key),
        exact_keys=float(exact.mean()),all_great=float(all_great.mean()),
        wrong_keys=int(np.sum(pressed&~active)),chords=int(chords.sum()),
        chord_great=float(all_great[chords].mean()) if chords.any() else None,
        per_key=per_key,chronological_blocks=blocks)


def criterion(row,sequence):
    base,post = row["zero"],row["trained"]
    fields = ("exact_keys","first_great","utility") if sequence else ("exact_keys","all_great")
    passed = (all(post[k]>base[k] for k in fields) and
              post["all_great"]>row["cyclic"]["all_great"])
    result = dict(learned=passed)
    if sequence:
        result["practice_gain"] = all(post[k]>row["inherited"][k] for k in ("first_great","utility"))
    return result


def run(out):
    plan = json.loads((out/"study.json").read_text())["config"]
    sequence = plan["stage"]==10
    window = 60 if sequence else 125
    rows,summary = {},{}
    for phase in plan["phases"]:
        group = rows[phase] = {}
        for seed in plan["seeds"]:
            row = group[seed] = {}
            for arm in arms(phase):
                _,_,logs = open_episode(out,seed,phase,arm)
                row[arm] = measure(logs,window)
                if arm=="trained":
                    row["cyclic"] = measure(logs,window,True)
                    row["decision"] = criterion(row,sequence)
        stats = summary[phase] = {}
        for arm in row:
            if arm=="decision":
                stats[arm] = {k:[v[arm][k] for v in group.values()] for k in row[arm]}
                continue
            stats[arm] = {k:np.mean([v[arm][k] for v in group.values()]) for k in
                ("first_great","utility","excess","presses","misses","exact_keys",
                 "all_great","wrong_keys","chord_great") if row[arm][k] is not None}
        print(phase,stats.get("decision","training"))
    write(out/"measurements.json",rows)
    write(out/"summary.json",summary)


if __name__=="__main__":
    run(Path(sys.argv[1]))
