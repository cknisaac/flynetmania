import numpy as np
import pytest
from behavior.memory import LIMIT,assign
from behavior.core import play
from behavior.screens import chart,LOCAL_SEEDS


def test_unsupervised_patterns_and_exact_nearest():
    x = np.random.default_rng(125).random((90,3),dtype=np.float32)
    prior = np.empty((0,6))
    indices,centers,births = assign(x,prior,True)
    prefix = assign(x[:45],prior,True)
    np.testing.assert_array_equal(indices[:45],prefix[0])
    np.testing.assert_array_equal(centers[births<45],prefix[1])
    assert (births[indices]<=np.arange(len(x))).all()
    query = x[::-1].copy()
    code,frozen,_ = assign(query,centers,False)
    np.testing.assert_array_equal(frozen,centers)
    average = np.zeros(3)
    for row,k in zip(query,code):
        assert np.linalg.norm(centers-np.r_[row,average],axis=1).argmin()==k
        average = average*np.exp(-.05)+row.astype(float)*(1-np.exp(-.05))


def test_credit_belongs_to_command_and_uses_only_scalar_pulse():
    x = np.zeros((110,2),np.float32)
    codes = np.ones(len(x),np.int32)
    codes[0] = 2
    draws = np.ones(len(x))
    draws[0] = 0
    args = dict(task=2,draws=draws,trace_mode=2,cost=.01,rate=.7,codes=codes)
    for t,reward in [(25,1.),(55,.8),(160,-1.),(350,0.)]:
        log = play(x,[t],**args)
        q = log["final"][2:2+LIMIT]
        f = log["final"][2+LIMIT:]
        assert q[2]==pytest.approx(.7*(reward-.01))
        assert f[2]==pytest.approx(.7)
        assert np.count_nonzero(q)==np.count_nonzero(f)==1
    donor = np.zeros(len(x))
    donor[4] = .2
    a = play(x,[25],donor=donor,**args)
    b = play(x,[350],donor=donor,**args)
    np.testing.assert_array_equal(a["final"],b["final"])
    assert a["final"][4]==pytest.approx(.7*(.2-.01))
    assert not play(x,[25],**dict(args,rate=0.))["final"].any()


def test_visual_and_action_prefix_invariance():
    rng = np.random.default_rng(73)
    x = rng.random((600,7),dtype=np.float32)
    future = x.copy()
    future[220:] = 0.
    pulse = np.zeros(len(x))
    pulse[[80,140,300]] = [-1.,.8,.2]
    def run(signal,targets):
        codes = assign(signal,np.empty((0,14)),True)[0]
        return play(signal,targets,task=2,trace_mode=2,rate=.7,donor=pulse,
                    cost=.01,seed=333,codes=codes)
    a,b,c = run(x,[400,1100]),run(x,[700,1900]),run(future,[600,1700])
    for key in ("prob","commands","final"):
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(a["prob"][:220],c["prob"][:220])


def test_transfer_rates_are_new_and_yokes_have_separate_schedules():
    for seed,donor in zip(LOCAL_SEEDS,list(LOCAL_SEEDS)[1:]+[2201]):
        _,t,v,_ = chart(seed,"train")
        assert not set(v)&set(chart(seed,"transfer")[2])
        assert (t==chart(donor,"train")[1]).mean()<.05
