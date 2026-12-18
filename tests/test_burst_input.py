import numpy as np

from synapses.burst_input import filtered, release, sources


def test_inclusive_and_causal():
    t = np.array([2, 22, 41, 62, 63])
    np.testing.assert_array_equal(release(t, 20), [22, 41, 63])
    np.testing.assert_array_equal(release(t[:3], 20), [22, 41])
    assert not release(t[:1], 20).size
    assert not release(t[:0], 20).size


def test_separate_recordings_and_output():
    key = ("PPL103", "rest", 1)
    output = ("MBON12", "rest", 1)
    block = {1: np.array([1, 3]), 2: np.array([4])}
    result, counts = filtered({key: block, output: block}, 10)
    assert counts == {"rest": 1}
    assert not result[key][2].size
    assert result[output] is block


def test_archive_population():
    groups, _, _ = sources()
    total = sum(sum(map(len, b.values())) for b in groups.values())
    assert total == 75279
    assert sum(sum(map(len, b.values())) for k, b in groups.items()
               if k[0] == "PPL103") == 32468
