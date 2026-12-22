import numpy as np
import pytest

from synapses.stage3_legs import SixLegs


def advance(body, spikes, ms):
    for _ in range(ms):
        body.step(spikes)


def test_rest_and_reset_are_deterministic():
    body = SixLegs()
    zeros = np.zeros((6, 2, 2))
    advance(body, zeros, 100)
    assert not body.keys.any()
    before = body.data.qpos.copy()
    body.reset()
    advance(body, zeros, 100)
    np.testing.assert_array_equal(body.data.qpos, before)
    assert np.all((body.stretch >= 0) & (body.stretch <= 1))


@pytest.mark.parametrize('leg', range(4))
def test_physical_key_actuation_and_release(leg):
    body = SixLegs()
    spikes = np.zeros((6, 2, 2))
    advance(body, spikes, 100)
    spikes[leg, 0, :] = 4
    advance(body, spikes, 40)
    assert body.keys[leg]
    assert np.count_nonzero(body.keys) == 1
    assert body.travel[leg] >= .45
    spikes[:] = 0
    advance(body, spikes, 250)
    assert not body.keys.any()


@pytest.mark.parametrize('leg', [4, 5])
def test_rear_legs_are_actuated(leg):
    body = SixLegs()
    spikes = np.zeros((6, 2, 2))
    advance(body, spikes, 100)
    initial = body.stretch.copy()
    spikes[leg, 0, :] = 4
    advance(body, spikes, 40)
    assert body.stretch[leg] < initial[leg] - .1
    assert not body.keys.any()


def test_antagonist_and_nmj_delay():
    body = SixLegs()
    spikes = np.zeros((6, 2, 2))
    spikes[0, 0, 1] = 1
    body.step(spikes)
    spikes[:] = 0
    advance(body, spikes, 4)
    assert not body.activation.any()
    body.step(spikes)
    assert body.activation[0, 0, 1] > 0
    assert not body.activation[0, 1].any()
    advance(body, spikes, 150)
    assert body.activation.max() < .001
    body.reset()
    advance(body, spikes, 100)
    initial = body.stretch[0]
    spikes[0, 1, :] = 4
    advance(body, spikes, 40)
    assert body.stretch[0] > initial
    assert not body.keys.any()


def test_fifty_hz_motor_train_summates():
    body = SixLegs()
    spikes = np.zeros((6, 2, 2))
    advance(body, spikes, 100)
    for t in range(80):
        spikes.fill(0)
        if t % 20 == 0:
            spikes[0, 0, :] = 1
        body.step(spikes)
    assert body.keys[0]
    assert not body.keys[1:].any()
    spikes.fill(0)
    advance(body, spikes, 400)
    assert not body.keys.any()


@pytest.mark.parametrize('bad', [np.zeros((4, 2, 2)), np.full((6, 2, 2), -1), np.full((6, 2, 2), np.nan)])
def test_invalid_spikes_rejected(bad):
    with pytest.raises(ValueError):
        SixLegs().step(bad)


def test_leg_hinge_units_and_normalized_rear_feedback():
    body = SixLegs()
    np.testing.assert_allclose(body._span, [.8]*4 + [.9]*2)
    np.testing.assert_allclose(body._upper, [.35]*4 + [.55]*2)
    for k in (0, 4):
        body.data.qpos[body._knee[k]] = body._upper[k] - body._span[k]/2
    body._sense()
    np.testing.assert_allclose(body.stretch[[0, 4]], .5)
