"""Independent audit of the compact study records, including every local update."""
import json
from pathlib import Path
import sys
import numpy as np
from .core import BIAS, UTILITY
from .memory import LIMIT
from .screens import packed, sha
from .study import ARMS, wiring


def replay_local(log,cfg,codes):
    assert packed(codes)==cfg["codes_sha256"]
    initial = np.asarray(cfg["initial"],float)
    q,f = initial[147:].reshape(2,LIMIT).copy()
    pulses = dict(zip(log["pulse_ms"],log["pulse"]))
    ids = codes[log["commands"]//5-1]
    pulse_ms = log["pulse_ms"]
    j = 0
    rewarded = [t for t in log["down"] if pulses.get(t,0.)>0]
    recent = {t+delay for t in rewarded for delay in range(5,151,5)}
    counts = dict(eligible=0,losses=0)

    def advance(end):
        nonlocal j
        while j<len(ids) and log["down"][j]<=end:
            code = ids[j]
            reward = pulses.get(log["down"][j],0.)-cfg["cost"]
            if cfg.get("ordered"):
                command = log["commands"][j]
                i = pulse_ms.searchsorted(command,side="right")-1
                past = (pulses[pulse_ms[i]]*np.exp((pulse_ms[i]-command)/1000.)
                        if i>=0 else 0.)
                reward = (pulses.get(log["down"][j],0.)*
                          np.exp((command-log["down"][j])/1000.)-past-cfg["cost"])
            eta = cfg["rate"]
            eligible = log["down"][j] in recent and log["down"][j] not in pulses
            strong = BIAS+14*q[code]-5*f[code]>=0
            if eligible and cfg.get("attenuate"):
                eta *= .1
            q[code] = (1-eta)*q[code]+eta*reward
            f[code] = (1-eta)*f[code]+eta
            if eligible:
                counts["eligible"] += 1
                counts["losses"] += int(strong and BIAS+14*q[code]-5*f[code]<0)
            j += 1

    for n,weights in zip(log["checkpoint_at"],log["checkpoints"]):
        if n:
            advance(log["judgments"][n-1,0])
        np.testing.assert_allclose(weights[147:],np.r_[q,f],atol=1e-7,rtol=1e-7)
    advance(np.inf)
    np.testing.assert_allclose(log["final"][147:],np.r_[q,f],atol=1e-13,rtol=1e-13)
    return counts


def verify(out):
    plan = json.loads((out/"study.json").read_text())["config"]
    count = 0
    for seed,donor in zip(plan["seeds"],plan["donors"]):
        tables = {}
        if plan.get("local"):
            file = out/f"{seed}_codes.npz"
            assert sha(file)==plan["memory"][file.name]
            with np.load(file) as stored:
                tables = dict(stored)
            for kind in ("combined","random","shuffled"):
                birth = tables[kind+"_birth"]
                code = tables[kind+"_train"]
                assert (birth[code]<=np.arange(len(code))).all()
        terminal = {}
        for arm in ARMS:
            with np.load(out/f"{seed}_train_{arm}.npz") as f:
                terminal[arm] = f["final"]
        assert not terminal["frozen"].any()
        for stage in plan["stages"]:
            prefix = f"{seed}_{stage}_"
            logs = {}
            for file in out.glob(prefix+"*.npz"):
                arm = file.stem[len(prefix):]
                with np.load(file) as f:
                    log = dict(f)
                cfg = json.loads(str(log["config"]))
                kind = wiring(arm.removeprefix("initial_"))
                assert cfg["kind"]==kind
                expected = np.zeros_like(terminal["plastic"])
                if stage!="train":
                    assert not cfg["rate"]
                    source = "plastic" if arm in ("fast","slow") else arm
                    expected = terminal.get(source,expected)
                    np.testing.assert_array_equal(log["final"],expected)
                np.testing.assert_array_equal(cfg["initial"],expected)
                np.testing.assert_array_equal(log["checkpoints"][0],expected.astype(np.float32))
                if stage=="train" and arm=="yoked":
                    stem = f"{donor}_train_plastic"
                    assert cfg["donor_name"]==stem
                    with np.load(out/(stem+".npz")) as other:
                        for key in ("pulse_ms","pulse"):
                            np.testing.assert_array_equal(log[key],other[key])
                else:
                    j = log["judgments"]
                    rewards = np.where(j[:,1]<5,1.,-1.) if cfg.get("binary") else UTILITY[j[:,1]]
                    np.testing.assert_array_equal(log["pulse"],rewards)
                    np.testing.assert_array_equal(log["pulse_ms"],j[:,0])
                if tables:
                    replay_local(log,cfg,tables[kind+"_"+stage])
                logs[arm] = log["down"]
                count += 1
            if stage in ("familiar","transfer"):
                assert len(logs)==14
                assert len(logs["rate_pre"])==len(logs["initial"])
                assert len(logs["rate_post"])==len(logs["plastic"])
                for arm in ("frozen","initial_random","initial_shuffled"):
                    np.testing.assert_array_equal(logs[arm],logs["initial"])
            elif stage!="train":
                assert set(logs)=={"plastic","initial"}
    assert count==43*len(plan["seeds"])
    print(count,"episodes verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
