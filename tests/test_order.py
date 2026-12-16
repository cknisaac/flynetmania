import numpy as np
import pytest
from behavior.order import assay, next_seed
from behavior.core import play


def test_signed_local_pairing():
    table = assay()
    values = np.array([row["active"] for row in table["1"]])
    assert values[2]<values[1]<values[0]<0<values[5]<values[4]<values[3]
    np.testing.assert_allclose(values,[-row["active"] for row in table["-1"]])
    assert all(row["active"]==0 for row in table["0"])
    assert next_seed(4206)==4201


def test_feedback_timing_only_affects_subsequent_decisions():
    x = np.zeros((100,2),np.float32)
    codes = np.zeros(len(x),np.int32)
    draws = np.ones(len(x))
    draws[20] = 0
    donor = np.zeros(len(x))
    params = dict(rate=.7,draws=draws,donor=donor,codes=codes,trace_mode=2,ordered=True)
    a = play(x,**params)
    donor[15] = 1.
    b = play(x,**params)
    np.testing.assert_array_equal(a["prob"][:34],b["prob"][:34])
    assert b["prob"][34]<a["prob"][34]
    with pytest.raises(ValueError):
        play(x,**params,attenuate=True)
