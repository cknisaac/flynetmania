import numpy as np
from behavior.analysis import audit, metrics, overlap, contrasts
from behavior.records import replay_score


def test_midpoint_belongs_to_earlier_target_and_empty_before_hit_fails():
    t = np.array([500,1000,1500,2000])
    down = np.array([100,500,750,1015,1120,1340,1500])
    j = replay_score(down,t,[],2)
    a = audit(t,down,j)
    assert a["cell"].tolist()==[0,0,0,1,1,2,2]
    assert a["first_great"].tolist()==[False,True,False,False]
    assert a["excess"].tolist()==[2,1,1,0]
    m = metrics(a)
    assert m["misses"]==2 and m["hit_after_empty"]==.5
    assert m["utility"]==0 and m["first_hit"]==.25
    assert m["late"]==1 and m["exact"]==1


def test_no_hits_and_overlap():
    t = np.array([500,1000])
    down = np.array([],dtype=int)
    m = metrics(audit(t,down,replay_score(down,t,[],2)))
    assert m["median_abs_ms"] is None and m["misses"]==2
    assert overlap(np.array([np.nan]),np.array([2]))=={"n":0}
    both = overlap(np.array([-20,0,np.nan]),np.array([40,-10,0]))
    assert both["n"]==2 and both["paired_absolute_delta"]==-15


def test_more_presses_cannot_pass():
    before = dict(utility=0.,first_great=0.,first_hit=0.,excess=.1)
    row = dict.fromkeys(("initial","frozen","yoked","rate_post","rate_pre",
                         "binary","free","shuffled","random"),before)
    row["plastic"] = dict(before,utility=.5,first_great=.5,excess=.13)
    samples = np.zeros((5,1),int)
    assert not contrasts([row],samples)["timing_criterion"]
    row["plastic"]["excess"] = .1
    assert contrasts([row],samples)["timing_criterion"]
    row["rate_post"] = row["plastic"]
    assert not contrasts([row],samples)["timing_criterion"]
