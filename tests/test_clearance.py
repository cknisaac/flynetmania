import numpy as np
import pytest
from scipy.integrate import solve_ivp
from synapses.clearance import HEEL, TIP, LAMBDA, DT, TAU, run, kinetics, invariant
from synapses.clearance_study import drives, evaluate


def test_analysis_preserves_delays_and_omits_whole_animals():
    states=np.zeros((3,3,3,2,2,3))
    states[:,:,:,:,0,:]=999
    states[:,:,:,:,1,:]=np.eye(3)[:,None,:]
    states[2,:,:,:,1,:]=-1.5*np.eye(3)[:,None,:]
    result=drives(states,np.eye(3),np.array([[1,1,1],[1,0,0]]))
    assert result.shape==(3,3,3,2,2,3)
    a=evaluate(result[:,:,:,0,0])
    assert a["robust"] and a["empty_passes"]
    assert a["individual"]==[True,True,False]
    assert a["omissions"]==[False,False,True]
    assert not evaluate(result[:,:,:,1,1])["robust"]


@pytest.mark.parametrize("region",[HEEL,TIP])
def test_nonlinear_half_time_and_zero_release_limit(region):
    k,v,peak=region
    theory=kinetics(k,v,peak)
    def solve(initial,t):
        solution=solve_ivp(lambda s,y:-v*y/(k+y),[0,t],[initial],rtol=1e-11,atol=1e-17)
        assert solution.success
        return solution.y[0,-1]/initial
    assert solve(peak,theory["half_s"])==pytest.approx(.5,abs=1e-10)
    assert solve(1e-7,.2)==pytest.approx(theory["remaining_200ms"],abs=1e-7)
    assert solve(peak,.2)>theory["remaining_200ms"]


def test_full_trajectory_against_independent_ode():
    x=np.array([[.2],[.8],[0.],[1.]]*110)
    events=[0,34,38,72,1215,1999,2000,2079]
    start=80
    end=2080
    snapshots,signal,states=run(x,events,start,12.,end,True)
    def flow(t,state):
        c,m,p,f,w=state
        return [-LAMBDA*c,(c-m)/TAU,(value-p)/TAU,value*m-c*p,(f-w)/TAU]
    y=np.array([12/LAMBDA,12/LAMBDA,0.,0.,0.])
    expected=[y.copy()]
    for i in range(end):
        if i in events:
            y[0]+=1
        value=x[(i-start)//5,0] if i>=start else 0.
        y=solve_ivp(flow,(0,DT),y,rtol=1e-11,atol=1e-14).y[:,-1]
        expected.append(y.copy())
    np.testing.assert_allclose(np.column_stack((signal,states[:,[2,0,1],0])),expected,
                               rtol=1e-10,atol=2e-11)
    np.testing.assert_allclose(snapshots[:,:,0],[y[3:]]*2,atol=1e-11)


def test_equilibrium_is_affine_and_future_does_not_leak():
    x=np.ones((600,2))
    x[:240,0]=0
    a,signal,s=run(x,[1,5],10,0,3000,True)
    assert np.all(np.diff(signal[6:,0])<0)
    b,_,_=run(x,[1,5],10,20,3000)
    mid,_,_=run(x,[1,5],10,10,3000)
    np.testing.assert_allclose(mid,(a+b)/2,atol=1e-11)
    x[400:]=.1
    later,_,_=run(x,[1,5,2010],10,0,3000)
    np.testing.assert_array_equal(a[0],later[0])
    assert not np.array_equal(a[1],later[1])
    assert np.all(s[:11]==0)
    with pytest.raises(ValueError):
        run(x,[3000],10,0,3000)


def test_endpoint_peak_change_forces_a_tie_in_between():
    low=np.eye(4)[:3]
    high=np.eye(4)[1:]
    valid=invariant(np.stack([low,2*low]))
    assert valid[-1]
    shifted=invariant(np.stack([low,high]))
    assert shifted[2].all() and not shifted[-1]
    assert not invariant(np.stack([low,(low+high)/2]))[-1]
    assert not invariant(np.stack([low,low-.3]))[-1]
