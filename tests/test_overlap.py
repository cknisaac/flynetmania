import numpy as np
from synapses.overlap import compare,peaks
from synapses.onset import at_onset, DT, TAU


def test_trace_at_onset_excludes_future_and_integrates_past():
    x=np.ones((201,3))
    x[200]=10000
    x[:200,1]=0
    x[1:200,2]=0
    np.testing.assert_allclose(at_onset(x,200),[1-np.exp(-200*DT/TAU),0,
        (1-np.exp(-DT/TAU))*np.exp(-199*DT/TAU)],atol=1e-14)


def test_geometry_distinguishes_direction_from_magnitude():
    data=compare(np.array([[1.,0],[2.,0],[-1.,0]]))
    assert data["cosine"]==[1,-1,-1]
    assert data["norm"]==[1,2,1]
    assert compare(np.zeros((3,2)))["cosine"]==[None]*3


def test_omitted_terms_need_three_unique_positive_peaks():
    rows=np.stack([np.eye(3),np.eye(3)[::-1],np.ones((3,3)),np.eye(3)-1])
    times,ok=peaks(rows)
    assert times.tolist()==[[5,10,15],[15,10,5],[-1]*3,[-1]*3]
    assert ok.tolist()==[True,False,False,False]
