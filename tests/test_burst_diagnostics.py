import numpy as np

from synapses.burst_diagnostics import compare, windows, split
from synapses.continuation import future


def test_half_open_edges():
    x = windows(np.array([3999, 4000, 4099, 4100, 8999, 9000]), 4000, 100)
    assert len(x) == 4901
    assert (x[0], x[1], x[-1]) == (2, 2, 1)


def test_rank_ties():
    score = compare(np.array([0, 2]), np.array([0, 1, 2, 4]))
    assert score["auc"] == .625
    assert score["above"] == .25


def test_tail_accounting():
    for t in (None, np.array([0, 345, 4999])):
        post = future([], 0, 7) if t is None else future(t, 5, 7)
        np.testing.assert_allclose(sum(split(12, 7, t, .6)), .6*(future([], 0, 12)-post))
    np.testing.assert_allclose(split(7, 7, None, .6), 0)
