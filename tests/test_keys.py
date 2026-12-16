import numpy as np
from behavior.key_analysis import measure, criterion
from behavior.records import replay_score
from behavior.core import play


def history(t,d):
    return dict(presentation=np.array(t),down=np.array(d),judgments=replay_score(np.array(d),t,(),2))


def test_chord_requires_independent_choices_and_no_extra_switches():
    logs = [history([t],[t]) for t in (500,500,1000,1500)]
    perfect = measure(logs,125)
    assert perfect["all_great"]==perfect["chord_great"]==perfect["exact_keys"]==1
    moved = measure(logs,125,True)
    assert moved["all_great"]==moved["exact_keys"]==0
    logs[3] = history([1500],[560,1500])
    assert measure(logs,60)["wrong_keys"]==1
    assert measure(logs,59)["wrong_keys"]==0
    logs[3] = history([1500],[560,1500])
    assert measure(logs,60)["first_great"]==.75
    assert criterion(dict(trained=perfect,zero=moved,cyclic=moved),False)["learned"]


def test_chart_is_invisible_with_identical_pulses():
    rng = np.random.default_rng(7)
    x = rng.normal(0,.03,(1000,147)).astype("f")
    options = dict(task=2,trace_mode=2,rate=.7,seed=7,donor=rng.normal(0,.1,len(x)),
                   codes=np.arange(len(x))%21)
    a = play(x,[500,1000],**options)
    b = play(x,[1500,3000],**options)
    for k in ("prob","commands","down","final"):
        np.testing.assert_array_equal(a[k],b[k])
