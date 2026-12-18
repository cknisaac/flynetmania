import numpy as np
from synapses.pulse import exact, integrate


def test_constant_and_rate_switch():
    r = np.array([7.825, 18.075])
    start,end = np.meshgrid(r,r,indexing="ij")
    offset, filtered, instant = exact(start,end)
    assert (offset>0).all()
    assert filtered[0,1]<0 and abs(filtered[0,1])<abs(instant[0,1])
    for i, target in enumerate((filtered,instant)):
        assert (np.diag(target)==0).all()
        np.testing.assert_array_equal(target,-target.T)
        a,b = integrate(r,bool(i))
        np.testing.assert_allclose(a,offset,atol=1e-9)
        np.testing.assert_allclose(b,[target,target],atol=1e-9)
