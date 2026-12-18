import numpy as np
from synapses.receptor_gate import feasible, signal, retention, LAMBDA, TAU
from synapses.clearance import run


def test_activating_branch_integral():
    events = [1,100,840,1010,2876,3100,5999]
    c,a = signal(events,1000,9.)
    _,z,_ = run(np.ones((1000,1)),events,1000,9.,6000,True)
    np.testing.assert_allclose(c,z[1001:,0]*np.exp(.001*LAMBDA))
    np.testing.assert_allclose(a,c.sum()*(-np.expm1(-.001*LAMBDA))/LAMBDA
                               - TAU*(z[-1,1]-z[1000,1]),atol=1e-9)


def test_bounds_and_retention():
    assert not feasible([3,-2],[1,-1])["possible"]
    assert not feasible([1],[0])["possible"]
    assert feasible([1,-2],[1,-1])["possible"]
    y = np.array([[-3,-2],[-1,0]])
    _,prediction = retention(y)
    np.testing.assert_allclose(prediction,[[-2,-1],[-2,-1]])
