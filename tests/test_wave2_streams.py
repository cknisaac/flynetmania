import numpy as np
import pytest

from synapses import wave2_streams as w


def test_delay_is_causal_and_never_wraps():
    x = np.arange(40, dtype=np.float32)
    y = w.delay_audio(x, delay_ms=2)
    np.testing.assert_array_equal(y[:16], 0)
    np.testing.assert_array_equal(y[16:], x[:-16])
    np.testing.assert_array_equal(w.delay_audio(x, delay_ms=99), 0)
    np.testing.assert_array_equal(w.delay_audio(x, delay_ms=0), x)
    with pytest.raises(ValueError):
        w.delay_audio(x, delay_ms=-1)


def test_blind_slug_rejected_before_loading():
    with pytest.raises(ValueError, match="Blind map"):
        w.prepare_wave2_inputs(None, None, "unseen_human_pick", 0)


def test_final_claim_is_exclusive(tmp_path):
    marker = tmp_path / "final.started"
    w._claim_blind_evaluation(marker)
    assert marker.is_file()
    with pytest.raises(FileExistsError):
        w._claim_blind_evaluation(marker)
