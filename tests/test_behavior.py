import numpy as np
import pytest
from behavior.core import change, decide, judge, play, UTILITY, WINDOWS
from behavior.screens import game, cues, SEEDS


def scripted(presses, targets=(500,), **kwargs):
    x = np.zeros((300,2),np.float32)
    draws = np.ones(len(x))
    for t in presses:
        draws[(t-20)//5-1] = 0
    return play(x,targets,task=2,draws=draws,**kwargs)


def test_reference_windows():
    assert WINDOWS == (15.5,37.5,70.5,100.5,124.5,161.5)
    for i,w in enumerate(WINDOWS):
        for sign in (-1,1):
            assert judge(sign*(w-.01)) == judge(sign*w) == i
            assert judge(sign*(w+.01)) == (i+1 if i<5 else -1)


@pytest.mark.parametrize("presses,expected",[
    ([],[625,5,-1]),([335,500],[500,0,500]),([340,500],[340,5,340]),
    ([375],[375,5,375]),([380],[380,4,380]),([620],[620,4,620]),
    ([625],[625,5,-1]),([465],[465,1,465]),([515],[515,0,515])])
def test_taps(presses,expected):
    assert scripted(presses)["judgments"][0].tolist()==expected


def test_recovery_and_no_repeats():
    r=scripted([350,355,360,415,420,500,900],(500,900))
    assert r["down"].tolist()==[350,420,500,900]
    assert r["up"].tolist()==[360,430,510,910]
    assert r["judgments"].tolist()==[[350,5,350],[900,0,900]]


def test_reward_order():
    def utility(t):
        out=scripted(t)
        return UTILITY[out["judgments"][0,1]]-.01*len(out["down"])
    assert utility([500])>utility([580])>utility([])
    assert utility([500])>utility([200,500])>utility(range(25,1400,70))


def test_credit_bounds_decay_and_no_feedback_leak():
    x=np.ones((80,1),np.float32)
    draws=np.ones(len(x))
    draws[0]=0
    p,tap=decide(x[0],np.zeros(1),0.)
    assert tap and abs(p-(1-np.exp(-.005)))<1e-12
    res=play(x,[25],task=2,rate=.7,draws=draws)
    assert res["traces"][0,0]==pytest.approx((1-p)*np.exp(-20/100))
    assert res["final"][0]==pytest.approx(.7*res["traces"][0,0])
    assert not play(x,[25],task=2,draws=draws)["final"].any()
    miss=play(x,[25],task=2,draws=np.ones(len(x)),rate=.7)
    assert miss["traces"][0,0]<0 and miss["final"][0]>0
    weights=np.zeros(1)
    for reward,value in [(0,0),(1,8),(-2,-8)]:
        change(weights,np.ones(1),reward,10.)
        assert weights[0]==value
    for target in [100,200]:
        r=play(x,[target],task=2,draws=draws,rate=0.)
        np.testing.assert_array_equal(r["commands"],res["commands"])


def test_independent_charts_and_balanced_yoke():
    a=cues(818)
    b=cues(818,True)
    assert np.array_equal(a[2],b[2]) and not np.array_equal(a[3],b[3])
    assert all(sum(z)==25 for z in a[3].reshape(8,50))
    from behavior.screens import chart
    streams=[chart(seed,"train") for seed in SEEDS]
    assert len({n for n,_,_,_ in streams})==1
    assert len({t.tobytes() for _,t,_s,_ in streams})==12
    for stage in ["familiar","transfer","dense","shift","omit","blank"]:
        bank,ids,t,v=game(1201,stage)
        assert np.min(np.diff(t))>290
        if stage!="blank":
            assert bank[ids[t[0]//5-1],212 if stage=="shift" else 272,208]==1


def test_action_trace_does_not_collapse_when_waiting_is_certain():
    x = np.ones((80,1),np.float32)
    result = play(x,[25],task=2,initial=np.array([-8.]),trace_mode=1,
                  rate=.7,draws=np.ones(80))
    assert result["traces"][0,0] == pytest.approx(-.015*sum(np.exp(-np.arange(1,30)*.05)))
    assert result["final"][0] > -8
    press = play(x,[25],task=2,trace_mode=1,draws=np.zeros(80))
    assert press["traces"][0,0] == pytest.approx(np.exp(-.2))


def test_prediction_attenuates_updates_and_motor_feedback_decays():
    x=np.ones((100,1),np.float32)
    draws=np.ones(len(x))
    draws[55]=0.
    common=dict(task=1,trace_mode=2,draws=draws,rate=.7)
    result=play(x,[20],[0],**common)
    z=sum((1-np.exp(-.05))*np.exp(-.05*i) for i in range(1,64))
    assert result["traces"][0,0]==pytest.approx(z)
    assert result["final"][0]==pytest.approx(.7*z)
    high=play(x,[20],[0],initial=np.array([4.]),**common)
    assert high["final"][0]-4==pytest.approx(.7*z*(1-z))
    wait=play(x,[20],[1],task=1,trace_mode=2,draws=np.ones(100),rate=.7)
    assert wait["final"][0]==pytest.approx(-.7*z)
