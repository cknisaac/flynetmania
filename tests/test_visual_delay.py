import numpy as np
from synapses.visual_input import movie, SPEEDS
from synapses.visual_delay import inputs, sweep, summary, ONSETS, response


def test_visual_assay_movie_and_protocol_are_independent():
    for speed in SPEEDS:
        bank,ids=movie(speed)
        assert (bank[ids[199],272,208]==1)==bool(speed)
        assert np.all(ids[400:]==0)
    waves=inputs()
    np.testing.assert_array_equal(waves.argmax(axis=1),ONSETS)
    assert np.all(waves.sum(1)==100)


def test_control_and_order_without_target_labels():
    x=np.zeros((600,3))
    x[250:300,:2]=.45
    waves=inputs()[:,:len(x)].copy()
    results=sweep(x,waves,.025)
    assert np.all(results[0,0,:2]>.025)
    assert np.all(results[-1,0,:2]<.025)
    np.testing.assert_array_equal(results[:,:,2],.025)
    no_dan=sweep(x,np.zeros_like(waves[:1]),.025)
    np.testing.assert_array_equal(no_dan,.025)


def test_peak_must_be_positive_unique_and_ordered():
    d=np.eye(201)
    raw=dict(delta=d,upper=np.zeros(201))
    blank=dict(delta=d*0)
    assert summary(raw,blank)["ordered"]
    assert not summary(raw,raw)["ordered"]
    d[80,81]=1
    assert not summary(raw,blank)["ordered"]


def test_replay_preserves_unmodulated_input():
    x=np.zeros((600,2))
    x[50:70]=1.
    data=response(x,inputs()[:,:600].copy(),.025,np.array([2,3]),np.array([True,False]))
    np.testing.assert_allclose(data["before"][60],.125)
    np.testing.assert_allclose(data["before"][60]-data["delta"][:,60],
                               2*data["states"][:,0,0]+3*.025)
    assert np.all(data["delta"][:,60]>0)
    assert np.all(data["delta"][:,70:]==0)
