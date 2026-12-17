import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from synapses.plasticity import MAX, TAU, evolve, series


@pytest.mark.parametrize("u",[0.,.001,-.002,.4,-.7])
def test_closed_form_against_separate_numerical_integration(u):
    def rhs(t,state):
        w,y=state
        return [u*math.exp(-t/5),(np.clip(w,0,.05)-y)/5]
    ref=solve_ivp(rhs,[0,.5],[.017,.033],rtol=1e-11,atol=1e-13,max_step=.001)
    w,y=ref.y[:,-1]
    np.testing.assert_allclose(evolve(.017,.033,u,.5),[np.clip(w,0,MAX),y],atol=1e-10,rtol=1e-9)


def test_against_discrete_source_with_old_traces():
    rng = np.random.default_rng(2026)
    x,d = rng.random((120,5)),rng.random((120,2))
    c=np.ones((2,5))
    w=c*MAX
    hist=series(x,d,c,c>0,.5,True,MAX)[0]
    a,b=np.zeros(5),np.zeros(2)
    for i,(s,r) in enumerate(zip(x,d)):
        delta = np.outer(b,s)-np.outer(r,a)
        fast=np.maximum(0,w+.5*(delta-np.maximum(0,delta-(MAX-w))))
        w=w+.1*(fast-w)
        a,b=.9*a+.1*s,.9*b+.1*r
        np.testing.assert_allclose(w,hist[i+1],atol=1e-12)


def test_synaptic_specificity_and_temporal_order():
    x=np.zeros((100,3))
    d=np.zeros((100,2))
    x[20:40,0]=1.
    d[60:80,0]=1.
    c=np.array([[4,1,0],[2,1,0]])
    mask=c>0
    w,response,*_=series(x,d,c,mask,.05,False,.025)
    reverse=series(x[::-1].copy(),d[::-1].copy(),c,mask,.05,False,.025)[0]
    assert w[-1,0,0]<.025<reverse[-1,0,0]
    assert np.count_nonzero(w[-1]!=w[0])==1
    np.testing.assert_allclose(response[20],[.1,.05])
    assert np.all(w[:,:,2]==0)
    with pytest.raises(ValueError):
        series(x,d,c,np.ones_like(mask),.05,False,.025)


def test_refining_constant_inputs_preserves_continuous_solution():
    x=np.array([[1.],[0.],[1.],[.4],[.6],[.9]])
    d=1-x
    for mode in (False,True):
        def run(n):
            return series(x.repeat(n,axis=0),d.repeat(n,axis=0),
                          np.ones((1,1)),np.ones((1,1),bool),.5/n,mode,.025)[0][::n]
        if mode:
            assert abs(run(1)[-1,0,0]-run(100)[-1,0,0])>.00001
        else:
            np.testing.assert_allclose(run(1),run(100),atol=1e-11)
