import numpy as np
import pytest
from synapses.lateral import (effective, fit, fraction, inputs, RATES,
                              simulate, stimulus, upper_bound)

GATE=(1.005,15,1.282,.168)
DYNAMICS=(1.2,.2,2.,1.)


def test_gate_rates_reach_correct_fixed_point():
    x=np.array([0.,.25,.71,1.,1.5])
    for hz in RATES:
        h=np.zeros_like(x)
        midpoint=GATE[2]+GATE[3]*np.log(hz/30)
        for _ in range(30*hz):
            h=(h+(1-h)/(hz*GATE[0]))/(1+np.exp((x-midpoint)/GATE[3]))
        np.testing.assert_allclose(h,fraction(x,GATE,30),atol=1e-11)
    assert abs(effective(GATE,200)-.71)<.001
    assert effective(GATE,200,False)<.4


def test_dense_reference_and_input_history():
    x=np.array([.32,0,1.,.71,0])
    dt=1/200
    wave=np.zeros(200)
    wave[5:160]=1
    c,l,h,a=np.zeros((4,5))
    mat=(np.ones((5,5))-np.eye(5))*GATE[1]/4
    ref=[l.copy()]
    for v in wave[:-1]:
        signal=x*v/DYNAMICS[1]
        z=np.exp((l-GATE[2])/GATE[3])*30*dt
        next_h=((1-dt/GATE[0])*h+dt/GATE[0]*(mat@l))/(1+z)
        next_l=l+dt*(signal-((1+a)*l+h)/DYNAMICS[0])
        next_c=c+dt*(signal-c*(1+a)/DYNAMICS[0])
        a+=dt*(DYNAMICS[3]*c-a)/DYNAMICS[2]
        c,l,h=np.maximum(next_c,0),np.maximum(next_l,0),next_h
        ref.append(l.copy())
    pred=simulate(wave,x,200,DYNAMICS,GATE)
    np.testing.assert_allclose(pred,np.array(ref)[:,x>0],atol=1e-12)
    np.testing.assert_array_equal(pred[:60],simulate(wave[:60],x,200,DYNAMICS,GATE))


def test_response_and_fit_limits():
    x=inputs()
    assert (x>0).sum()==140 and (x>=.5).sum()==35
    assert stimulus(499).sum()==151
    with pytest.raises(ValueError):
        fit(np.ones((499,4)),1.5)
    assert upper_bound(DYNAMICS,GATE)>0
    assert upper_bound((.01,10.,2.,1.),GATE) is None
    with pytest.raises(ValueError):
        simulate(np.ones(3),x,200,[1.,0.,1.,1.],GATE)
