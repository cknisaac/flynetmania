from types import SimpleNamespace
import pytest

from synapses.wave2_feedback import Feedback


def note(key=0, end=1000):
    return SimpleNamespace(start_ms=1000, end_ms=end, key=key, is_ln=end > 1000)


@pytest.mark.parametrize("offset, expected", [
    (-162, -.016), (-161, -1), (-124, .034), (-15, .984), (15, .984),
    (16, .784), (124, .034), (125, -1)])
def test_od9(offset, expected):
    judge = Feedback(SimpleNamespace(notes=[note()]), 100, "compartment_da")
    result = judge.step(1100+offset, [1,0,0,0], [0]*4)
    assert result[0] == pytest.approx(expected)
    assert not result[1:].any()


def test_global_release_and_expiry():
    for lane in range(4):
        judge = Feedback(SimpleNamespace(notes=[note(lane,1400)]), 0, "global_da")
        assert judge.step(1000, [i == lane for i in range(4)], [0]*4) == pytest.approx(.984)
        assert judge.step(1400, [0]*4, [i == lane for i in range(4)]) == 1
        judge = Feedback(SimpleNamespace(notes=[note(lane)]), 0, "global_da")
        assert judge.step(1124, [0]*4, [0]*4) == 0
        assert judge.step(1125, [0]*4, [0]*4) == -1
