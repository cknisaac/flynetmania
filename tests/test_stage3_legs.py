import math
import mujoco
import numpy as np
import pytest

from synapses.stage3_legs import KEY_NAMES, LEG_NAMES, SixLegs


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


def test_thorax_degree_limits_and_no_under_keycap_trapping():
    body = SixLegs()
    # Compliant thorax pitch & roll must have real degree limits (~10 deg), not 0.35 deg
    for jname in ("thorax_pitch", "thorax_roll"):
        jid = body.model.joint(jname).id
        rng_deg = np.degrees(body.model.jnt_range[jid])
        np.testing.assert_allclose(rng_deg, [-10.0, 10.0], atol=1e-3)

    # Asymmetric stress: strong flexor on L1+L2 + extreme extensor->flexor reversal on R2
    tids = [mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_GEOM, f"tarsus_tip_{l}") for l in LEG_NAMES[:4]]
    kids = [mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_GEOM, f"keycap_geom_{k}") for k in KEY_NAMES]
    spikes = np.zeros((6, 2, 2))
    for t in range(400):
        spikes.fill(0)
        if t < 150:
            spikes[0, 0, :] = 4
            spikes[1, 0, :] = 4
            spikes[3, 1, :] = 6  # extreme extensor burst on R2
        elif t < 300:
            spikes[0, 0, :] = 4
            spikes[1, 0, :] = 4
            spikes[3, 0, :] = 6  # sudden flexor slam on R2
        body.step(spikes)
        for tid, kid in zip(tids, kids):
            assert body.data.geom_xpos[tid][2] >= body.data.geom_xpos[kid][2]
    # R2 must still cleanly actuate its keycap after stress
    spikes.fill(0)
    advance(body, spikes, 100)
    spikes[3, 0, :] = 4
    advance(body, spikes, 50)
    assert body.keys[3]


def test_single_stray_spike_does_not_actuate_key():
    body = SixLegs()
    zeros = np.zeros((6, 2, 2))
    advance(body, zeros, 50)
    stray = np.zeros((6, 2, 2))
    stray[0, 0, 1] = 1
    body.step(stray)
    peak_travel = 0.0
    for _ in range(80):
        keys = body.step(zeros)
        assert not keys.any()
        peak_travel = max(peak_travel, float(body.travel[0]))
    assert peak_travel < 0.25


def test_flexion_coded_feco_and_cs_zero_at_rest():
    body = SixLegs()
    zeros = np.zeros((6, 2, 2))
    assert np.all(body.feco_claw == 0.0)
    assert np.all(body.feco_hook == 0.0)
    assert np.all(body.feco_club == 0.0)
    assert np.all(body.cs_load == 0.0)
    advance(body, zeros, 100)
    assert np.all(body.feco_claw == 0.0)
    assert np.all(body.cs_load == 0.0)
    # Flexing leg 0 raises claw, hook, club, and CS contact load
    spikes = np.zeros((6, 2, 2))
    spikes[0, 0, :] = 4
    peak_claw = peak_hook = peak_club = peak_cs = 0.0
    for _ in range(40):
        body.step(spikes)
        peak_claw = max(peak_claw, float(body.feco_claw[0]))
        peak_hook = max(peak_hook, float(body.feco_hook[0]))
        peak_club = max(peak_club, float(body.feco_club[0]))
        peak_cs = max(peak_cs, float(body.cs_load[0]))
    assert peak_claw > 0.05
    assert peak_hook > 1.0
    assert peak_club > 0.2
    assert peak_cs > 1.0
