import numpy as np
from synapses.recorded import segment,history,endpoints,DT,replay,observations
from synapses.plasticity import series
from synapses.influence import omissions


def test_delete_all_delays_of_one_fly_before_scoring():
    data=np.stack([np.eye(3),np.eye(3),np.eye(3)[::-1]*2])
    result=omissions(data)
    assert result["both"]==[False,False,True]
    assert result["times"]==[[15,10,5],[15,10,5],[5,10,15]]


def test_segments_exact_and_strictly_causal():
    x=np.array([0,999,1000,1001,2999,3000])
    s=segment(x,1000,3.)
    assert list(s[2].nonzero()[0])==[0,1,1999]
    np.testing.assert_array_equal(s[0],s[2]-2.)
    np.testing.assert_array_equal(s[1],s[2]-3.)
    np.testing.assert_array_equal(segment(x[:-2],1000,3.)[:,:1999],s[:,:1999])


def test_first_variation_matches_bounded_model_away_from_limits():
    kc=np.random.default_rng(721).uniform(0,1,(4,300))
    dan=segment(np.array([50,204,206,320]),100,3.)[:,:300]
    observed=endpoints(kc,dan)
    counts=np.ones((1,4))
    for i,d in enumerate(dan):
        detail=history(kc,d)
        np.testing.assert_array_equal(detail[:,0],0.)
        np.testing.assert_allclose(detail[:,-1],observed[:,i],atol=1e-12)
        np.testing.assert_allclose(detail[0,-1],-np.sum(kc*d*DT,axis=1),atol=1e-12)
        for scale in (1e-3,1e-4):
            h,_,fast,*_=series(kc.T,(scale*d)[:,None],counts,counts>0,DT,False,.025)
            np.testing.assert_allclose((h[:,0]-.025)/scale,detail[1],atol=1e-10)
            np.testing.assert_allclose((fast[0]-.025)/scale,detail[2,-1],atol=1e-10)


def test_replay_uses_each_outputs_contacts_and_population_before_peak():
    x=np.repeat(np.eye(3),5,axis=1)
    w=np.stack([np.eye(3),np.eye(3)*.5])
    drive=replay(w,x,np.array([[1,2,3],[3,0,0]]))
    first=observations(drive[:,:,0])
    assert first["ordered"] and first["expected_sign"]
    assert first["population_ms"]==[5,10,15]
    np.testing.assert_allclose(first["mean"],[.25,.5,.75])
    assert not observations(drive[:,:,1])["ordered"]
    assert not observations(drive[:,:,1])["expected_sign"]
