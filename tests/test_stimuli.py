import numpy as np
import pytest

from vision.stimuli import movie


def test_blank_shape_dtype_and_range():
    image = movie("blank")
    assert image.shape == (100, 416, 416)
    assert image.dtype == np.float32
    assert np.all(image == 0.5)


def test_flash_and_stationary_are_temporally_bounded():
    flash = movie("flash", size=64, frames=100, polarity=-1)
    assert np.all(flash[20:40] == 0)
    assert np.all(flash[:20] == 0.5) and np.all(flash[40:] == 0.5)
    still = movie("stationary", size=100)
    assert still[20, 24:76, 24:76].min() == 1
    assert still[19, 24:76, 24:76].max() == 0.5
    assert still[80, 24:76, 24:76].max() == 0.5


@pytest.mark.parametrize("direction", ["right", "left", "up", "down"])
def test_spot_direction_and_speed_share_frame_50_center(direction):
    slow = movie("spot", direction, speed=0.5, size=200)
    fast = movie("spot", direction, speed=2, size=200)
    assert np.array_equal(slow[50], fast[50])
    ys, xs = np.where(slow[50] == 1)
    assert len(ys) == 52**2
    assert np.all(fast[[0, -1]] == 0.5)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (74, 125, 74, 125)
    before = np.where(slow[40] == 1)
    after = np.where(slow[60] == 1)
    axis = 1 if direction in {"right", "left"} else 0
    assert (before[axis].mean() < after[axis].mean()) == (direction in {"right", "down"})


@pytest.mark.parametrize("direction", ["right", "left", "up", "down"])
def test_edge_is_uniform_at_ends_and_moves(direction):
    frames = movie("edge", direction, size=100)
    assert np.all(frames[0] == 0.5) and np.all(frames[-1] == 1)
    assert np.all(np.diff(frames, axis=0) >= 0)
    assert np.any(frames[45] != frames[55])


@pytest.mark.parametrize("kwargs", [
    {"kind": "bad"}, {"kind": "blank", "direction": "diagonal"},
    {"kind": "blank", "polarity": 0}, {"kind": "blank", "size": 0},
    {"kind": "blank", "speed": 0},
])
def test_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        movie(**kwargs)
