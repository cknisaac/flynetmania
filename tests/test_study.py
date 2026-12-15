import numpy as np
import pytest
from behavior.core import play
from behavior.study import uniform_commands


@pytest.mark.parametrize("k",[0,1,20,71])
def test_random_comparator(k):
    draws = uniform_commands(1000,k,500)
    log = play(np.zeros((1000,1)),[500],task=2,draws=draws)
    np.testing.assert_array_equal(log["commands"],(np.flatnonzero(draws==0)+1)*5)
    assert len(log["down"])==k and np.all(np.diff(log["down"])>=70)
    assert not k or log["up"][-1]<=5000


def test_hidden_data_and_future_frames_do_not_drive_decisions():
    rng = np.random.default_rng(73)
    x = rng.random((600,7),dtype=np.float32)
    future = x.copy()
    future[220:] = 0.
    pulse = np.zeros(len(x))
    pulse[[80,140,300]] = [-1.,.8,.2]
    args = dict(task=2,trace_mode=2,rate=.7,donor=pulse,cost=.01,seed=333)
    a = play(x,[400,1100],[0,1],**args)
    b = play(x,[700,1900],[31,78],**args)
    c = play(future,[600,1700],**args)
    for key in ("prob","commands","final"):
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(a["prob"][:220],c["prob"][:220])
    assert not np.array_equal(a["prob"][220:],c["prob"][220:])
    changed = play(x,[400,1100],**dict(args,draws=np.zeros(len(x))))
    np.testing.assert_array_equal(changed["pulses"],pulse)
    assert len(changed["down"])>len(a["down"])
