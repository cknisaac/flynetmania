import numpy as np
import pytest
from scipy.integrate import solve_ivp
from synapses.transfer import (kernel, REST, THRESHOLD, DELAY, UNIT, crossing,
                               envelope, probe, MAX, PEAK)


@pytest.mark.parametrize("number",[0,24,47,161,162,182,219])
def test_against_independent_integration(number):
    def rhs(t,state):
        v,g=state
        return [(-52-v+g)/20,-g/5]
    def spike(t,state):
        return state[0]+45
    spike.direction=1
    sol=solve_ivp(rhs,[0,80],[REST,number*UNIT],events=spike,rtol=1e-11,atol=1e-12,
                  max_step=.1,dense_output=True)
    t=np.linspace(0,80,300)
    np.testing.assert_allclose(sol.sol(t)[0],REST+UNIT*number*kernel(t),atol=1e-8)
    assert abs(sol.sol(PEAK)[0]-REST-UNIT*number*kernel(PEAK))<1e-7
    if len(sol.t_events[0]):
        assert crossing(number)==pytest.approx(DELAY+sol.t_events[0][0],abs=1e-7)
    else:
        assert crossing(number) is None
    assert crossing(-number) is None


def test_protocol_onsets_durations_and_no_resets():
    x,d,t=envelope([500,-1200])
    assert np.flatnonzero(d)[0]*5==500
    assert np.flatnonzero(x[t[0]:])[0]*5==1200
    assert d.sum()==x.sum()==200
    assert np.sum(np.diff(d.ravel())>0)==10
    a,_,end=probe([500],MAX)
    b,_,ends=probe([500,-1200],MAX)
    np.testing.assert_array_equal(a,b[:len(a)])
    assert ends[0]==end[0] and ends[-1]==len(b)-1
