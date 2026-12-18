import numpy as np
from synapses.olfactory import calibration, probe, future, run, recovery


def test_full_pulse_followed_by_rest_without_reset():
    first = [5, 703, 1111, 4150, 4999, 6000, 8900]
    later = np.arange(0,5000,75)
    reading = probe(first,4000,10000,10.,np.array([future(later,5.,13.)]))
    cue = np.zeros((2200,1))
    cue[:1000] = 1
    for r,t in [(13.,later)]:
        _, c, w = run(cue, np.r_[first, 10000+t], 4000, 10., 15000, True)
        final,_ = recovery(w[-1,:2], w[-1,2], c[-1,0], r, 295.)
        np.testing.assert_allclose(final[:,0], reading[-1], atol=1e-9)
    np.testing.assert_allclose(reading[:2],w[9000,:2,0],atol=1e-10)


def test_one_population_gain_cannot_reverse_sign():
    y = np.array([-2.,-4.,-6.])
    assert calibration([1.,2.],y)["gain"] == 0
    assert calibration([-2.,-2.],y)["gain"] == 2
    assert not calibration([-1.,1.],y)["within_se"]
