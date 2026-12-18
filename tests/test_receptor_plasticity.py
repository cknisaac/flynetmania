import json
from pathlib import Path
import numpy as np

from synapses.olfactory import OUT as BASELINE_OUT
from synapses.receptor_plasticity import (
    DEADZONE_PARAMS,
    OUT,
    RELIEF_PARAMS,
    ReceptorParams,
    _run_continuation_const,
    _run_prefix,
    convergence_check,
    pairing_lag_curve,
    simulate_series,
)
from synapses.tonic import DT, LAMBDA


def test_zero_drift_under_constant_basal_dopamine():
    duration_s = 20.0
    n_steps = int(round(duration_s / DT))
    cue = np.zeros(n_steps, dtype=np.float64)
    cue[0:5000] = 1.0  # 5 s cue followed by 15 s quiet continuation

    for rate_hz in (7.825, 11.83, 18.075):
        n_spikes = int(round(rate_hz * duration_s))
        # Constant basal drive via steady initialization + zero fluctuations (empty spike train, constant rate)
        for params in (DEADZONE_PARAMS, RELIEF_PARAMS):
            dw_hist, c_hist, p_hist, a_hist, m2_hist = simulate_series(
                cue, [], duration_s, rate_hz, params, dt=DT,
                r_const_after_hz=rate_hz, record_end_s=0.0,
            )
            assert np.allclose(dw_hist, 0.0, atol=1e-12)
            assert np.allclose(a_hist, 0.0, atol=1e-12)
            assert np.allclose(c_hist, params.gamma_uM_per_spike * rate_hz / LAMBDA, rtol=1e-9, atol=1e-12)
            assert np.all(np.diff(m2_hist) < 1e-12)
            assert p_hist[5000] > 0.99 and p_hist[-1] < 1e-8
            assert n_spikes > 0


def test_ode_convergence_dt_1ms_vs_02ms():
    conv = convergence_check()
    assert conv["max_abs_diff"] < 1e-4
    assert conv["max_rel_diff"] < 0.01


def test_strict_causality():
    duration_s = 12.0
    n_steps = int(round(duration_s / DT))
    cue_a = np.zeros(n_steps, dtype=np.float64)
    cue_a[2000:4000] = 1.0
    cue_b = cue_a.copy()
    cue_b[6000:8000] = 1.0  # future cue perturbation after t = 6.0 s

    spikes_a = np.array([0.5, 2.2, 2.21, 2.22, 2.23, 2.24, 5.1], dtype=np.float64)
    spikes_b = np.concatenate([spikes_a, np.array([6.05, 6.06, 6.07, 7.5])])

    cut = 6000
    out_a = simulate_series(cue_a, spikes_a, duration_s, 11.83, RELIEF_PARAMS, dt=DT)
    out_b = simulate_series(cue_b, spikes_b, duration_s, 11.83, RELIEF_PARAMS, dt=DT)

    np.testing.assert_array_equal(out_a[0][:cut + 1], out_b[0][:cut + 1])
    for arr_a, arr_b in zip(out_a[1:], out_b[1:]):
        np.testing.assert_array_equal(arr_a[:cut], arr_b[:cut])


def test_numba_prefix_and_continuation_match_python_ode():
    duration_s = 10.0
    cue = np.zeros(10000, dtype=np.float64)
    cue[4000:9000] = 1.0
    spikes_ms = np.array([100, 1200, 4050, 4060, 4070, 4080, 4090, 4100, 6100, 6110, 6120, 8200], dtype=int)
    binned = np.bincount(spikes_ms, minlength=10000).astype(np.float64)

    dw_hist, c_hist, p_hist, a_hist, m2_hist = simulate_series(
        cue, spikes_ms / 1000.0, duration_s, 7.825, RELIEF_PARAMS, dt=DT
    )
    p_args = (
        RELIEF_PARAMS.gamma_uM_per_spike, RELIEF_PARAMS.ec50_d1_uM, RELIEF_PARAMS.ec50_d2_uM,
        RELIEF_PARAMS.c_basal_uM, RELIEF_PARAMS.n1, RELIEF_PARAMS.n2, RELIEF_PARAMS.tau_pre,
        RELIEF_PARAMS.tau_camp, RELIEF_PARAMS.k_dnc, RELIEF_PARAMS.theta_dnc,
        RELIEF_PARAMS.tau_gq_up, RELIEF_PARAMS.tau_gq_dn, RELIEF_PARAMS.m2_basal,
        RELIEF_PARAMS.alpha1, RELIEF_PARAMS.alpha2, RELIEF_PARAMS.alpha_relief,
        RELIEF_PARAMS.theta_relief,
    )
    dw_off, dw_end, p_end, a_end, m2_end, c_end = _run_prefix(binned, 4000, 10000, 7.825, *p_args)
    np.testing.assert_allclose(dw_off, dw_hist[9000], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(dw_end, dw_hist[-1], atol=1e-12, rtol=1e-12)

    # Compare Numba early-exit 300 s continuation against explicit 300 s simulation
    full_cue = np.zeros(310000, dtype=np.float64)
    full_cue[4000:9000] = 1.0
    dw_full, _, _, _, _ = simulate_series(
        full_cue, spikes_ms / 1000.0, 310.0, 7.825, RELIEF_PARAMS, dt=DT,
        r_const_after_hz=18.075, record_end_s=10.0,
    )
    dw_fast = _run_continuation_const(
        dw_end, p_end, a_end, c_end, 18.075, 300.0,
        RELIEF_PARAMS.gamma_uM_per_spike, RELIEF_PARAMS.ec50_d1_uM, RELIEF_PARAMS.c_basal_uM,
        RELIEF_PARAMS.n1, RELIEF_PARAMS.tau_pre, RELIEF_PARAMS.tau_camp,
        RELIEF_PARAMS.k_dnc, RELIEF_PARAMS.theta_dnc, RELIEF_PARAMS.alpha1,
    )
    np.testing.assert_allclose(dw_fast, dw_full[-1], atol=1e-12, rtol=1e-12)


def test_asymmetric_forward_ltd_vs_backward_ltp():
    for params in (DEADZONE_PARAMS, RELIEF_PARAMS):
        lags, dw = pairing_lag_curve(params)
        by_lag = dict(zip(lags.tolist(), dw.tolist()))
        # Backward pairing (DAN precedes KC) yields net LTP (> 0)
        assert by_lag[-2.0] > 0.0
        assert by_lag[-1.0] > 0.0
        assert by_lag[-0.5] > 0.0
        # Forward pairing (KC precedes DAN) yields net LTD (< 0)
        assert by_lag[0.0] < 0.0
        assert by_lag[0.5] < 0.0
        assert by_lag[1.0] < 0.0
        # Peak forward LTD exceeds any backward LTP magnitude
        assert abs(by_lag[0.5]) > by_lag[-1.0]


def test_saved_artifacts_and_baseline_contrast():
    baseline = json.loads((BASELINE_OUT / "summary.json").read_text())
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["baseline_olfactory_001"] == baseline
    assert not baseline["promote"]
    assert not baseline["drift_pass"]
    assert not baseline["direction_pass"]
    assert not baseline["fit"]["within_se"]
    assert baseline["rest_max"] > 80.0

    dz = summary["deadzone_clamped"]
    assert dz["drift_pass"] is True
    assert dz["numerical_zero"] == 26720
    assert dz["correct_sign"]["shock4"] == 326
    assert dz["correct_sign"]["shock5"] == 326
    assert dz["correct_sign"]["sucrose5"] == 0
    assert dz["sucrose5_zero_count"] == 326
    assert dz["direction_pass"] is False
    assert dz["calibration_pass"] is True
    assert dz["asymmetry_pass"] is True
    assert dz["promote"] is False

    rel = summary["tonic_basal_relief"]
    assert rel["drift_pass"] is True
    assert rel["within_fly_drift_pass"] is True
    assert rel["endpoints_drift_pass"] is True
    assert rel["post_cue_continuation_max"] == 0.0
    assert rel["rest_max"] <= 0.05 * rel["reference"]
    assert rel["correct_sign"] == {"shock4": 326, "shock5": 326, "sucrose5": 326}
    assert rel["sucrose5_zero_count"] == 0
    assert rel["direction_pass"] is True
    assert rel["fit"]["within_se"] is True
    assert rel["fit"]["loo_rmse"] < rel["fit"]["null_rmse"]
    assert rel["asymmetry_pass"] is True
    assert rel["promote"] is True

    with np.load(OUT / "states.npz") as z:
        assert "dz_rest" in z.files and "rel_rest" in z.files
        assert z["rel_rest"].shape == (160, 3, 163)
        assert z["rel_shock4"].shape == (12, 2, 163)
        assert z["rel_shock5"].shape == (12, 2, 163)
        assert z["rel_sucrose5"].shape == (10, 2, 163)
