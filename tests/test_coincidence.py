import numpy as np

from synapses.coincidence import DT, exposures, response, losses, combine, ordered, peaks


def test_all_gates_against_direct_updates():
    rng = np.random.default_rng(15)
    x, y = rng.integers(0, 20, (2, 400, 6)) / 20
    counts = np.arange(1, 7)
    for train in (False, True):
        for start, rows in zip((180, 200, 220), exposures(train), strict=True):
            assert rows[0] == start
            assert len(rows) == (100 if train else 1)
            if train:
                np.testing.assert_array_equal(rows, [start + 24*i + j for i in range(5) for j in range(20)])
            cuts, times, raw = response(x, y, counts, rows)
            for z, label in [(x, "note"), (y, "stripe")]:
                direct = np.array([np.where(z[rows] > c, z[rows], 0).sum(axis=0) * DT for c in cuts])
                np.testing.assert_allclose(losses(z[rows], cuts), direct)
                np.testing.assert_allclose(raw[label + "_loss"], direct[0])
                np.testing.assert_allclose(raw[label + "_drive_loss"], z @ (counts * direct[0]))
            for c, t in zip(cuts, times):
                effect = np.zeros(400)
                for z, sign in [(x, 1), (y, -1)]:
                    for k in rows:
                        effect += sign * DT * (z @ (counts * z[k] * (z[k] > c)))
                assert peaks(effect[None])[0] == t
            assert times[-1] == -1


def test_shared_partitions_and_ties():
    grid, t = combine([(np.array([0, 1]), np.array([5, -1])),
                       (np.array([0, .5, 1.5]), np.array([10, 15, -1]))])
    np.testing.assert_array_equal(grid, [0, .5, 1, 1.5])
    np.testing.assert_array_equal(t, [[5, 10], [5, 15], [-1, 15], [-1, -1]])
    np.testing.assert_array_equal(peaks(np.array([[0, 0], [1, 1], [-1, -2], [0, 1]])), [-1, -1, -1, 10])
    np.testing.assert_array_equal(ordered(np.array([[5, 10, 15], [-1, 10, 15], [5, 10, 10]])),
                                  [True, False, False])
