import numpy as np
from synapses.crossed import cross


def test_identical_pixels_can_have_different_diagonal_responses():
    x = np.array([[[2., 1.], [3., 2.]], [[2., 1.], [2., 1.]]])
    w = np.array([[[2., 1.]], [[1., 0.]]])
    drives, diagonal, interaction = cross(w, x, np.array([2, 3]))
    np.testing.assert_array_equal(drives[:, :, 0, 1], [[18, 11], [6, 4]])
    np.testing.assert_array_equal(diagonal, [[7, 14]])
    np.testing.assert_array_equal(interaction, [[0, 5]])
    np.testing.assert_array_equal(cross(w[::-1], x, np.array([2, 3]))[2], -interaction)
    np.testing.assert_array_equal(cross(w, x[::-1], np.array([2, 3]))[2], -interaction)
    np.testing.assert_array_equal(cross(w[[0, 0]], x, np.array([2, 3]))[2], [[0, 0]])
