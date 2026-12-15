import numpy as np

from vision.projection import centers, controls, projection, project_activity


def test_synthetic_field_axes_and_uncovered_input():
    coords = centers()
    fields = np.array([[-1, 0, 22], [-1.25, 0, 22], [-1, .25, 22], [-3, 0, 22]])
    pool, _ = projection(fields, coords)
    selected = coords[pool.argmax(0)]
    assert selected[0].tolist() == [208, 208]
    assert selected[1, 1] < 208 and selected[2, 0] < 208
    np.testing.assert_allclose(pool.sum(0), [1, 1, 1, 0])


def test_controls_preserve_missing_columns():
    w = np.diag(np.arange(12))
    for matrix in controls(w, 818):
        assert not matrix[:, 0].any()
        assert not matrix[0].any()
        assert not np.array_equal(matrix, w)


def test_inactive_and_disconnected_routes_stay_silent():
    saved = dict(pooling=np.eye(2), mix_0=np.ones((1, 2)), direct=np.eye(2),
                 relay=np.zeros((2,2)), contacts=np.diag([1.,0.]))
    x = np.array([[[0.,0.]], [[1.,1.]]])
    a = project_activity(x, saved, 0)
    assert not a[0].any() and not a[:,1].any() and a[1,0] > 0
