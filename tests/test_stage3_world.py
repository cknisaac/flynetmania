import math

import numpy as np
import pytest

from synapses.stage3_world import (
    BRISTLE_REGIONS, Chemotaxis, DOOR, Grooming, Looming, Plume,
    antenna_positions, candidate_vnc_drives, independent_assays,
)


def disk(radius, center=(40, 40)):
    y, x = np.indices((81, 81))
    return (np.hypot(x-center[0], y-center[1]) > radius).astype(float)


def test_plume_is_spatial_temporal_reproducible_and_3d():
    p = Plume(source=(0., 0., 0.), wind=(8., 0., 0.))
    positions = np.array([[20., 0., 0.], [20., 30., 0.], [20., 0., 30.]])
    a = p.sample(positions, .1)
    np.testing.assert_array_equal(a, p.sample(positions, .1))
    assert a[0] > a[1] and a[0] > a[2]
    assert not np.allclose(a, p.sample(positions, .4))
    assert np.all((a >= 0) & (a <= 1))
    assert not np.allclose(a, Plume(seed=8).sample(positions, .1))
    with pytest.raises(ValueError):
        Plume(wind=(0., 0., 0.)).sample(positions, 0.)


def test_head_rotation_changes_bilateral_sampling():
    a = antenna_positions((1., 2., 3.), 0.)
    b = antenna_positions((1., 2., 3.), math.pi)
    np.testing.assert_allclose(a, b[::-1], atol=1e-12)
    assert a[0, 1] > a[1, 1]


def test_door_bilateral_sign_symmetry_and_causality():
    c = np.zeros((2, 3))
    c[0, 0] = 1
    left = Chemotaxis()
    right = Chemotaxis()
    for _ in range(20):
        a = left.step(c)
        b = right.step(c[::-1])
        assert a["contrast"] == pytest.approx(-b["contrast"])
    assert a["contrast"] > 0
    np.testing.assert_allclose(a["receptors"][0], DOOR[0], atol=.1)
    assert Chemotaxis().step(np.zeros((2, 3)))["food"] == 0
    with pytest.raises(ValueError):
        left.step(-c)


def test_odor_motion_reverses_and_equal_signals_cancel():
    a, b = Chemotaxis(lag_s=.02), Chemotaxis(lag_s=.02)
    samples = [np.array([[1., 0, 0], [0., 0, 0]])]*3 + [
        np.array([[0., 0, 0], [1., 0, 0]])]*3
    motions = []
    for c in samples:
        x, y = a.step(c), b.step(c[::-1])
        motions.append(x["odor_motion_left_to_right"])
        assert x["odor_motion_left_to_right"] == pytest.approx(-y["odor_motion_left_to_right"])
    assert max(motions) > 0
    equal = Chemotaxis()
    for _ in range(20):
        assert equal.step(np.ones((2, 3)))["odor_motion_left_to_right"] == 0


def test_looming_expansion_translation_recession_and_silencing():
    loom = Looming(100)
    assert loom.step(disk(3))["gf"] == 0
    out = loom.step(disk(8))
    assert out["lc4"] > 0 and out["gf"] > 0
    assert loom.step(disk(8, (45, 40)))["lc4"] == pytest.approx(0)
    assert loom.step(disk(3))["lc4"] == 0
    off = Looming(100)
    off.step(disk(3), gf_enabled=False)
    assert off.step(disk(8), gf_enabled=False)["gf"] == 0
    assert Looming(100).step(np.ones((10, 10)))["angular_size"] == 0
    with pytest.raises(ValueError):
        Looming(100).step(np.ones((1, 1)))


def test_grooming_localization_competition_and_silencing():
    g = Grooming()
    d = np.zeros(len(BRISTLE_REGIONS))
    d[4] = 2
    for _ in range(50):
        posterior = g.step(d)
    assert posterior[4] > 0 and posterior[:4].sum() == 0
    d[0] = 2
    for _ in range(50):
        mixed = g.step(d)
    assert mixed[0] > 0 and mixed[4] < posterior[4]
    isolated = Grooming()
    for _ in range(50):
        silenced = isolated.step(d, silenced=(0,))
    assert silenced[0] == 0 and silenced[4] == pytest.approx(posterior[4])
    drives = candidate_vnc_drives({"contrast": -.2}, {"gf": .3}, mixed)
    assert drives["chem_left"] == 0 and drives["chem_right"] == .2
    assert drives["escape_gf"] == .3


def test_independent_sensory_assays():
    report = independent_assays()
    assert all(assay["pass"] for assay in report.values()), report
