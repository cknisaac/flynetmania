import numpy as np
from synapses.opponent import feedback, GAINS


def test_opponent_matches_explicit_two_output_feedback_without_clipping():
    plus = np.array([2.,3.,1.,5.])
    minus = np.array([1.,1.,4.,2.])
    for gain in GAINS:
        a = b = 0.
        expected = [0.]
        for x,y in zip(plus,minus):
            dan_plus,dan_minus = x+b,y+a
            a,b = a-gain*dan_minus,b-gain*dan_plus
            expected.append(a-b)
        np.testing.assert_allclose(feedback(plus-minus,gain,True),expected)
        np.testing.assert_allclose(feedback(plus-minus,gain,False)[1:],gain*np.cumsum(plus-minus))
        np.testing.assert_array_equal(feedback(plus-plus,gain,True),0.)
