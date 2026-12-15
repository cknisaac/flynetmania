import numpy as np

from vision.crossing import compare, recipes, render


def test_final_frame_center_and_displacement():
    trials = list(recipes())
    for s in trials[::200]:
        x = render(s)
        for offset in (-8, -4, 0):
            yy, xx = np.where(x[s["crossing"]+offset] > .5)
            assert yy.mean()+.5 == s["y"] + round(offset*s["speed"]/200)
            assert xx.mean()+.5 == s["x"]
        assert np.all(render(s, True) <= .5)


def test_crossing_split_with_constant_and_resolved_inputs():
    x = np.zeros((600,3,1))
    assert compare(x)["mixed"] == [.5, .5]
    x[:, :, 0] = np.arange(3)
    assert compare(x)["mixed"] == [1, 1]
