import numpy as np
from synapses.tonic_study import mean_change, rest_trials


def test_rest_initialization_excludes_this_trial():
    g = {("PPL103", "rest", i): {j: list(range(5*j)) for j in range(1, 9)} for i in range(1, 21)}
    _, hz = rest_trials(g)
    assert hz.shape == (20, 8)
    np.testing.assert_allclose(hz[0], (36 - np.arange(1, 9)) / 7)
    g["PPL103", "rest", 1][1] = []
    _, updated = rest_trials(g)
    assert hz[0, 0] == updated[0, 0] and hz[0, 1] > updated[0, 1]
    np.testing.assert_array_equal(hz[1:], updated[1:])


def test_mean_matches_four_screen_combinations():
    rng = np.random.default_rng(102)
    a, b = rng.normal(size=(2, 4, 3, 2, 5))
    x, y = rng.random((2, 800, 5))
    c = rng.integers(0, 10, (2, 5))
    def drive(w, z):
        return np.stack([((w[..., 1, :] * counts) @ z[:400].T).mean(-1) for counts in c], axis=-1)
    np.testing.assert_allclose(mean_change(a - b, x - y, c),
                               drive(a, x) - drive(a, y) - drive(b, x) + drive(b, y), atol=1e-13)
