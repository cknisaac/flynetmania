import numpy as np
from synapses.fast_timing import trace, probe
from synapses.direct_drive import measure


def test_direct_peak():
    x = np.ones((400, 2))
    w = np.array([.25, .75])
    assert measure(x, x, w)["error_ms"] is None
    blank = x.copy()
    x[199, 1] = 0
    assert measure(x, blank, w)["signed"] == -.75
    assert measure(x, blank, w)["error_ms"] == 0
    x[200, 1] = 0
    assert measure(x, blank, w)["error_ms"] is None


def test_pulse_and_inverse():
    x = np.eye(400, 2)
    y, gain = trace(x, 5000)
    np.testing.assert_allclose(y[:, 0], -np.expm1(-.001)*np.exp(-.001*np.arange(400)))
    assert 1414 < gain < 1415
    assert trace(x, 0)[1] == 1


def test_template_ties_and_centers():
    assert probe(np.ones((400, 2)), 50)["errors_ms"] == [None]*3
    x = np.random.default_rng(3).random((400, 5))
    row = probe(x, 0)
    assert row["errors_ms"] == [0]*3
    a, b = x[197], x[200]
    np.testing.assert_allclose(row["gaps"]["15"][0], a@b/np.linalg.norm(a)/np.linalg.norm(b))
