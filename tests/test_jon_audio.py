import json

import numpy as np
import pytest

from synapses import jon_audio as jon


def test_waveform_grid_and_prefix():
    x = jon.waveform(3000, 8)
    assert x.dtype == np.float32
    assert len(x) == 24000
    assert not np.any(x[:800*8])
    assert np.any(x[800*8:925*8])
    np.testing.assert_array_equal(x[:1600*8], jon.waveform(1600, 8))
    assert not np.array_equal(x, jon.waveform(3000, 9))


def test_transducer_causal_and_silent():
    x = jon.waveform(1800, 4)
    altered = x.copy()
    altered[1200*8:] = 0
    a = jon.transduce(x, 12, 7)
    b = jon.transduce(altered, 12, 7)
    assert a.shape == (1800, 12)
    assert set(np.unique(a)) == {0, 1}
    assert np.any(a)
    np.testing.assert_array_equal(a[:1200], b[:1200])
    assert not np.any(jon.transduce(np.zeros_like(x), 12, 7))


def test_build_indices_and_audit(monkeypatch):
    monkeypatch.setattr(jon, "_anatomy", lambda cache: (
        [12, 30], {12: "JO-A1", 30: "JO-B2", 40: "relay"},
        [(12, 40, 5)], [(40, 50, 3)]))
    indices, drive, audit = jon.build(np.array([30, 4, 12]), 1100, 3)
    np.testing.assert_array_equal(indices, [2, 0])
    assert drive.shape == (1100, 2)
    assert audit["jo_ammc"] == [["12", "40", 5]]
    json.dumps(audit, allow_nan=False)
    with pytest.raises(ValueError):
        jon.build([12], 1000, 3)


def test_invalid_audio():
    with pytest.raises(ValueError):
        jon.transduce([0], 1, 0)
    with pytest.raises(ValueError):
        jon.waveform(-1, 0)


def test_frequency_selectivity():
    t = np.arange(8000) / jon.SAMPLE_RATE
    low = jon.transduce(np.sin(2*np.pi*200*t), 6, 9)
    high = jon.transduce(np.sin(2*np.pi*1500*t), 6, 9)
    assert low[100:].sum() > high[100:].sum() * 3
