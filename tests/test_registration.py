import numpy as np
import pytest
from vision import registration as reg


def test_folds_predict_unseen_affine_targets():
    x = np.random.default_rng(33).normal(size=(20,2))
    y = x*[-2,3]+4
    g = np.arange(20)%5
    pred,mean = reg.folds(x,y,g)
    np.testing.assert_allclose(pred,y)
    y[g==2] += 100
    other,null = reg.folds(x,y,g)
    np.testing.assert_array_equal(pred[g==2],other[g==2])
    np.testing.assert_array_equal(mean[g==2],null[g==2])
    with pytest.raises(ValueError):
        reg.folds(x*0,y,g)


def test_nearest_sample_requires_coverage_and_identity(monkeypatch):
    monkeypatch.setattr(reg,"centers",lambda:np.array([[208,208],[208,210],[208,416],[0,0]]))
    pool,which,seen = reg.sample_fields(np.array([[-1,0],[0,0]]),.05,
        {"a":{0,20},"b":{1}},["A","B","C"],{"A":"a","B":"b"})
    np.testing.assert_array_equal(which[:3],[0,0,1])
    np.testing.assert_array_equal(seen,[1,1,1,0])
    np.testing.assert_array_equal(pool,[[.5,0,0],[.5,0,0],[0,1,0],[0,0,0]])


def test_indistinguishable_kc_targets_are_unlabelled():
    data = {"revision":[dict(source="1",a="0",b="1",c="0")],
            "Figure5_VPN_LVIN_KC_connectivity":[dict(source="1",a="1",b="0",c="0")]}
    assert reg.corrected_ids(data,["a","b","c"]).tolist()==["b","",""]
