import numpy as np

from vision.probes import cases, predict, square


def test_trajectory_splits_and_matched_frames():
    trials = list(cases())
    assert len(trials) == 1632
    for a, b in zip(trials[::2], trials[1::2]):
        assert a["label"] == 0 and b["label"] == 1
        assert (a["group"], a["test"]) == (b["group"], b["test"])
        if a["task"] != "position":
            assert {**a["args"], "speed": b["args"]["speed"]} == b["args"]
    for v in [200, 500, 8000]:
        up, down = square(13, -v), square(13, v)
        np.testing.assert_array_equal(up[-1], down[-1])
        assert (up[-1] == 1).sum() == 169
        assert np.where(up[-2] == 1)[0].mean() > np.where(down[-2] == 1)[0].mean()
    assert np.all(square(52, 8000)[0] == 0.5)


def test_predict_reads_the_pattern_not_the_order():
    x = np.array([[-1, 1], [1, -1]] * 3)
    for mode in ("ridge", "centroid"):
        assert predict(x, x[::-1], mode).tolist() == [1, 0]*3
        assert predict(x, x[[0, 0]], mode).tolist() == [0, 0]
