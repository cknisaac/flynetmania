import numpy as np
import pytest

from synapses.kc_adaptation import adapt_kcs, sweep_with_tau
from synapses.plasticity import TAU
from synapses.visual_delay import DT, inputs, summary, sweep


@pytest.mark.parametrize("mode", ["divisive", "subtractive", "combined"])
def test_strict_causality_and_nonnegativity(mode):
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 0.8, size=(300, 147))
    x_mod = x.copy()
    cutoff = 120
    x_mod[cutoff:] = rng.uniform(0.0, 5.0, size=(300 - cutoff, 147))

    y = adapt_kcs(x, mode=mode)
    y_mod = adapt_kcs(x_mod, mode=mode)

    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.all(y >= 0.0)
    np.testing.assert_array_equal(y[:cutoff], y_mod[:cutoff])
    assert not np.allclose(y[cutoff:], y_mod[cutoff:])


@pytest.mark.parametrize("mode", ["divisive", "subtractive", "combined"])
def test_constant_step_suppression_at_steady_state(mode):
    steps = 400  # 2.0 s at 200 Hz
    x = np.zeros((steps, 147), dtype=np.float64)
    x[:, :60] = 0.25

    y = adapt_kcs(
        x,
        mode=mode,
        tau_apl=0.02,
        sigma=1.0,
        g_div=5.0,
        g_sub=2.0,
        tau_adapt=0.05,
        g_a=1.0,
        dt=DT,
    )
    # Initial onset passes through before SFA builds up
    assert y[0, :60].mean() > 0.05
    # Inactive channels stay strictly zero
    np.testing.assert_array_equal(y[:, 60:], 0.0)
    # Steady state at t >= 0.5 s (idx >= 100) is suppressed > 99%
    assert y[100:, :60].mean() < 0.01 * y[0, :60].mean()
    # Tail is essentially zero
    assert y[-1, :60].max() < 1e-6

    # With g_a > 1.0, steady state hits exact zero well before 0.5 s
    y_over = adapt_kcs(
        x,
        mode=mode,
        tau_apl=0.02,
        sigma=1.0,
        g_div=5.0,
        g_sub=2.0,
        tau_adapt=0.10,
        g_a=1.1,
        dt=DT,
    )
    np.testing.assert_array_equal(y_over[150:, :60], 0.0)


def test_moving_transient_preserved_while_stationary_background_suppressed():
    steps = 400
    x_bg = np.zeros((steps, 147), dtype=np.float64)
    x_bg[:, :50] = 0.2  # Stationary stripe on KCs 0..49

    x_note = x_bg.copy()
    # Brief moving pulse hitting fresh KCs 80..99 around t = 1.0 s (frames 190..210)
    x_note[190:210, 80:100] = 0.7

    y_bg = adapt_kcs(x_bg, mode="combined")
    y_note = adapt_kcs(x_note, mode="combined")

    # Zero leakage before the moving pulse arrives (frames 0..189)
    np.testing.assert_array_equal(y_bg[:190], y_note[:190])
    # Stationary stripe is zeroed after adaptation settle time
    np.testing.assert_array_equal(y_bg[100:], 0.0)
    # Moving pulse evokes strong transient response in KCs 80..99
    assert y_note[190, 80:100].min() > 0.2
    # And adapts down if held
    assert y_note[209, 80:100].max() < y_note[190, 80:100].min()


def test_sweep_with_tau_matches_plasticity_and_detects_timing_order():
    waves = inputs()[:, :500].copy()
    kc = np.zeros((500, 3), dtype=np.float64)
    # Distinct peaked pulses at 900, 1000, 1100 ms (frames 179, 199, 219)
    pulse = np.array([0.2, 0.5, 0.8, 0.5, 0.2])
    kc[177:182, 0] = pulse
    kc[197:202, 1] = pulse
    kc[217:222, 2] = pulse

    ref = sweep(kc, waves, 0.025)[:, 0, :]
    got = sweep_with_tau(kc, waves, 0.025, TAU, DT)
    np.testing.assert_allclose(got, ref, atol=1e-13, rtol=1e-12)

    # With a brief probe pulse and short tau, timing order is strictly increasing.
    short_waves = np.zeros_like(waves)
    for row, start in zip(short_waves, np.arange(100, 301)):
        row[start:start + 2] = 1.0
    w_short = sweep_with_tau(kc, short_waves, 0.025, 0.02, DT)
    delta_short = (0.025 - w_short) @ kc[:400].T
    res_short = summary({"delta": delta_short, "upper": np.zeros(len(waves))}, {"delta": np.zeros_like(delta_short)})
    assert res_short["ordered"]
    assert res_short["probes_ms"] == [900, 1000, 1100]


def test_input_validation():
    with pytest.raises(ValueError):
        adapt_kcs(np.zeros((10,)))
    with pytest.raises(ValueError):
        adapt_kcs(np.zeros((0, 10)))
    with pytest.raises(ValueError):
        adapt_kcs(np.ones((10, 5)), mode="unknown")
    with pytest.raises(ValueError):
        adapt_kcs(np.ones((10, 5)), sigma=0.0)
    with pytest.raises(ValueError):
        adapt_kcs(np.array([[np.nan, 0.0]]))
