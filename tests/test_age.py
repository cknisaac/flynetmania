import numpy as np
from vision.age_control import aligned
from vision.crossing import recipes, render


def test_age_control_matches_position_and_duration():
    for spec in list(recipes())[::100]:
        original = render(spec)
        for shift in (-4, 0, 4):
            pixels = aligned(spec, shift)
            assert len(pixels) == len(original)-4
            np.testing.assert_array_equal(pixels[-1], original[-5-shift])
