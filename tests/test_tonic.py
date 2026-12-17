import numpy as np
import pytest
from scipy.integrate import solve_ivp

from synapses.tonic import constant, filters, final_drive, recovery, TAU, LAMBDA, FRAME
from synapses.clearance import run


@pytest.mark.parametrize("rate", [7.825, 11.83, 18.075])
def test_closed_form_matches_continuous_learning(rate):
    x = np.array([[0., 1.], [1., .3], [0., 0.], [1., .2]])
    b = rate / LAMBDA
    y = np.zeros(6)
    for i, value in enumerate(x):
        def rhs(t, state):
            p, fast, w = state.reshape(3, 2)
            return np.concatenate([(value - p) / TAU, value * b - b * p, (fast - w) / TAU])
        y = solve_ivp(rhs, (0, FRAME), y, atol=1e-14, rtol=1e-11).y[:, -1]
        result = constant(x, i + 1, rate)
        np.testing.assert_allclose(result.ravel(), y[2:], atol=1e-13, rtol=1e-10)
    end, limit = recovery(result, y[:2], b, rate, 300)
    np.testing.assert_allclose(end, 0, atol=1e-12)
    np.testing.assert_allclose(limit, 0, atol=1e-12)


def test_tail_keeps_spikes_and_filter_state():
    events = [0, 350, 355, 810, 2139]
    rates = np.array([7.825, 18.075])
    x = np.random.default_rng(42).random((420, 2))
    c = final_drive(events, 2140, rates)
    p = filters(x, 420)[0]
    initial = []
    for rate, drive in zip(rates, c):
        s, dop, history = run(x, events, 40, rate, 2140, True)
        np.testing.assert_allclose(dop[-1, 0], drive, atol=1e-10, rtol=0)
        np.testing.assert_allclose(history[-1, 2], p, atol=1e-12, rtol=0)
        initial.append(s[-1])
    initial = np.array(initial)
    for i, rate in enumerate(rates):
        def rhs(t, state):
            conc, a, b, f, g, w, v = state
            return [rate - LAMBDA*conc, -a/TAU, -b/TAU, -conc*a, -conc*b, (f-w)/TAU, (g-v)/TAU]
        checks = [0., .01, 2., 10., 300.]
        sol = solve_ivp(rhs, (0, 300), np.r_[c[i], p, initial[i].ravel()],
                        t_eval=checks, atol=1e-12, rtol=1e-11)
        assert sol.success
        for time, expected in zip(checks, sol.y[3:].T):
            end, limit = recovery(initial, p, c, rates, time)
            np.testing.assert_allclose(end[i].ravel(), expected, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(end[i, 1], limit[i], atol=1e-12)


def test_linear_cross_and_constant_step():
    x = np.ones((1000, 3))
    rate = np.array([7.825, 18.075])
    s = constant(x, 1000, rate)
    np.testing.assert_allclose(s[:, :, 0], rate[:, None] * TAU / LAMBDA * (1 - np.array([1., 2.])/np.e))
    y = np.random.default_rng(3).random(x.shape)
    np.testing.assert_allclose(s - constant(y, 1000, rate), constant(x-y, 1000, rate), atol=1e-12)
    with pytest.raises(ValueError):
        final_drive([100], 100, rate)
