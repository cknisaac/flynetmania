import numpy as np
import pytest

from vision.frontend import Vision
from vision.stimuli import movie


@pytest.fixture(scope="module")
def sensor():
    return Vision()


def test_receptors_and_axes(sensor):
    centers = sensor.yx
    assert centers.shape == (721, 2)
    assert len(np.unique(centers, axis=0)) == 721
    assert np.array_equal(centers[360], [208, 208])
    for direction, axis, sign in [("right", 1, 1), ("left", 1, -1),
                                  ("down", 0, 1), ("up", 0, -1)]:
        source = movie("spot", direction)[[30, 50, 70]]
        eye, _ = sensor.read(source)
        for t, pos in enumerate([-100, 0, 100]):
            centroid = np.average(centers, axis=0, weights=eye[t] - 0.5)
            expected = np.full(2, 208)
            expected[axis] += pos * sign
            assert np.max(np.abs(centroid - expected)) < 7
        for k, (y, x) in enumerate(centers):
            expected = source[:, y-6:y+7, x-6:x+7].mean((1, 2))
            np.testing.assert_allclose(eye[:, k], expected, atol=1e-6)


def test_continuity_and_causality(sensor):
    source = movie("spot", "up")
    sensor.reset()
    _, full = sensor.read(source)
    sensor.reset()
    _, first = sensor.read(source[:47])
    _, last = sensor.read(source[47:])
    assert full.shape == (100, 10, 721)
    assert np.isfinite(full).all()
    np.testing.assert_allclose(np.concatenate([first, last]), full, atol=1e-4)
    source[47:] = 0
    sensor.reset()
    _, alternate = sensor.read(source)
    np.testing.assert_allclose(alternate[:47], full[:47], atol=1e-4)
    assert np.max(np.abs(alternate[47:] - full[47:])) > 1e-3


def test_validation(sensor):
    with pytest.raises(ValueError):
        sensor.read(np.ones((1, 100, 416)))
    with pytest.raises(ValueError):
        sensor.read(np.full((1, 416, 416), np.nan))
    with pytest.raises(ValueError):
        sensor.reset(0.01)
