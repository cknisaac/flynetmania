from types import SimpleNamespace
import pytest

from synapses.wave2_feedback import EXCESS_PRESS_PULSE, Feedback


def note(key=0, end=1000):
    return SimpleNamespace(start_ms=1000, end_ms=end, key=key, is_ln=end > 1000)


@pytest.mark.parametrize("offset, expected", [
    (-162, EXCESS_PRESS_PULSE), (-161, -1), (-124, .034), (-15, .984), (15, .984),
    (16, .784), (124, .034), (125, -1)])
def test_od9(offset, expected):
    judge = Feedback(SimpleNamespace(notes=[note()]), 100, "compartment_da")
    result = judge.step(1100+offset, [1,0,0,0], [0]*4)
    assert result[0] == pytest.approx(expected)
    assert not result[1:].any()


def test_excess_press_is_suprathreshold_for_ppl1():
    assert -0.50 <= EXCESS_PRESS_PULSE <= -0.35
    # With g_us_exc = 2.1, g_us must clearly exceed the ~0.155 PPL1 LIF threshold.
    assert abs(EXCESS_PRESS_PULSE) * 2.1 >= 0.70
    judge = Feedback(SimpleNamespace(notes=[]), 0, "compartment_da")
    result = judge.step(500, [0, 1, 0, 0], [0] * 4)
    assert result[1] == pytest.approx(EXCESS_PRESS_PULSE)
    assert result[0] == 0 and result[2] == 0 and result[3] == 0


def test_global_release_and_expiry():
    for lane in range(4):
        judge = Feedback(SimpleNamespace(notes=[note(lane,1400)]), 0, "global_da")
        assert judge.step(1000, [i == lane for i in range(4)], [0]*4) == pytest.approx(.984)
        assert judge.step(1400, [0]*4, [i == lane for i in range(4)]) == 1
        judge = Feedback(SimpleNamespace(notes=[note(lane)]), 0, "global_da")
        assert judge.step(1124, [0]*4, [0]*4) == 0
        assert judge.step(1125, [0]*4, [0]*4) == -1
