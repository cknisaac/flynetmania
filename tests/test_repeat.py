import numpy as np
import pytest
from behavior.core import play
from behavior.repeat_inputs import REPEAT_SEEDS
from behavior.screens import chart


@pytest.mark.parametrize("gap,expected",[(70,.07),(145,.07),(150,.07),(155,.7)])
def test_discount_only_recent_unrewarded_down(gap,expected):
    x = np.ones((100,2),np.float32)
    codes = np.zeros(100,np.int32)
    draws = np.ones(len(x))
    draws[[0,gap//5]] = 0
    args = dict(codes=codes,trace_mode=2,rate=.7,cost=.01,draws=draws,task=2)
    base = play(x,[25],**args)
    treated = play(x,[25],**args,attenuate=True)
    np.testing.assert_array_equal(treated["down"],[25,25+gap])
    np.testing.assert_array_equal(base["final"][:2],treated["final"][:2])
    assert treated["final"][2]==pytest.approx(.693+expected*(-.01-.693))
    assert treated["final"][1026]==pytest.approx(.7+expected*.3)
    assert base["final"][2]==pytest.approx(.693+.7*(-.01-.693))
    for a,b in ((1,-1),(1,.2),(0,0),(-1,0)):
        pulses = np.zeros(len(x))
        pulses[[4,4+gap//5]] = a,b
        original = play(x,[25],**args,donor=pulses)
        alternative = play(x,[300],**args,donor=pulses,attenuate=True)
        np.testing.assert_array_equal(original["final"],alternative["final"])


def test_no_repeat_label_or_future_data_needed():
    x = np.zeros((140,2),np.float32)
    codes = np.zeros(len(x),np.int32)
    pulses = np.zeros(len(x))
    pulses[4] = .8
    draws = np.ones(len(x))
    draws[[0,14,28,42]] = 0
    args = dict(codes=codes,task=2,trace_mode=2,rate=.7,draws=draws,donor=pulses,attenuate=True)
    a = play(x,[25],**args)
    b = play(x,[460],**args)
    np.testing.assert_array_equal(a["prob"],b["prob"])
    assert a["final"][2]==pytest.approx(.56*.93**2*.3)
    pulses[4] = 0.
    pulses[6] = 1.
    c = play(x,[25],**args)
    assert c["final"][1026]==pytest.approx(1-.3**4)


def test_no_training_speed_repeated_in_transfer():
    for seed in REPEAT_SEEDS:
        _,t,v,_ = chart(seed,"transfer")
        assert set(v)=={675,925,1075}
        assert not set(v)&set(chart(seed,"train")[2])
        assert len(t)==400 and min(np.diff(t))>=136


def test_strong_window_boundaries_early_and_silent():
    from behavior.repeat_analysis import behavior
    t = np.array([500,1000])
    codes = np.zeros(250,np.int32)
    w = np.zeros(2195)
    w[148] = 1.
    log = dict(down=np.array([460]),judgments=np.array([[460,2,460],[1125,5,-1]]),final=w)
    for shift,expected in [(-8,0.),(-7,.5),(7,.5),(8,0.)]:
        codes.fill(0)
        codes[95+shift] = 1
        rec = behavior(t,log,codes)
        assert rec["coverage"]==expected and rec["strong"]==1
        assert rec["early_first"]==rec["silent"]==.5
