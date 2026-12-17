import numpy as np
from scipy.integrate import solve_ivp

from synapses.continuation import TAU, LAMBDA, future, limits, criteria


def test_spike_tail_with_common_drive_and_independent_rates():
    rates = [8., 16.]
    events = [0, 145, 920, 3275, 4999]
    pre = np.array([.7, .2])
    f = np.array([.1, -.2])
    c = np.array([13., 24.])
    predicted = limits(np.full((2, 1, 1), f[0]-f[1]), pre[0]-pre[1], c, future(events, 5, rates))
    for i, concentration in enumerate(c):
        for j, rate in enumerate(rates):
            y = np.r_[concentration, 5., pre, f, .3, .4]
            def rhs(t, y):
                d, m, a, b, fa, fb, wa, wb = y
                x = .45
                return [release-LAMBDA*d, (d-m)/TAU, (x-a)/TAU, (x-b)/TAU,
                        x*m-d*a, x*m-d*b, (fa-wa)/TAU, (fb-wb)/TAU]
            for start, stop in zip(events+[5000], events[1:]+[5000, 300000]):
                release = rate if start == 5000 else 0.
                if start < 5000:
                    y[0] += 1
                sol = solve_ivp(rhs, (start/1000, stop/1000), y, atol=1e-12, rtol=1e-11)
                assert sol.success
                y = sol.y[:, -1]
            np.testing.assert_allclose(y[-2] - y[-1], predicted[i, j, 0, 0], atol=1e-9)


def test_endpoint_criteria_reject_ordered_but_different_peaks():
    traces = np.tile(np.eye(3, 4), (2, 3, 1, 1))
    traces[1, 1] = np.roll(traces[1, 1], 1, axis=-1)
    traces[1, 2] = -1
    sign, order, robust, times = criteria(traces)
    assert sign[:, 1].all() and order[:, 1].all()
    assert robust.tolist() == [True, False, False]
    assert times[1, 2].tolist() == [-1] * 3
