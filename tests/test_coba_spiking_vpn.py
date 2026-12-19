"""Tests for Conductance-Based Two-Compartment (COBA-2C) Dendritic Biophysics &
Spiking Lobula/VPN Projection Layer (`spiking-vpn-coba-001`).
"""
from __future__ import annotations

import json

from numba import njit
import numpy as np

from synapses.bio_fly_bilateral import BILAT_NPZ, load_bilateral_lane_stream
from synapses.coba_spiking_vpn import (
    COBA_2C_PARAMS,
    E_EXC_MV,
    E_INH_MV,
    E_K_MV,
    E_L_MV,
    OUT,
    SPIKING_VPN_PARAMS,
    V_RESET_MV,
    coba_2c_step_1ms,
    coba_kc_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    run_coba_bilateral_episode,
    spiking_vpn_layer,
    spiking_vpn_step_1ms,
    spiking_vpn_to_coba_kc_stream,
    verify_natural_coba_shunting_sublinearity,
    verify_spiking_vpn_sensory_fidelity,
    verify_strict_causality,
    verify_voltage_reversal_bounds,
)
from synapses.vnc_premotor_circuit import (
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)


def test_voltage_reversal_bounds_extreme_bursts():
    """Gate 1: Even under extreme 10x/100x/1000x conductance bursts, E_K <= V_d, V_s <= E_exc."""
    res = verify_voltage_reversal_bounds()
    assert res["passed"] is True
    for name, sc in res["scenarios"].items():
        assert E_K_MV <= sc["vd_min_mv"] <= E_EXC_MV, f"{name} vd_min out of bounds"
        if "vd_max_mv" in sc:
            assert E_K_MV <= sc["vd_max_mv"] <= E_EXC_MV, f"{name} vd_max out of bounds"
        assert E_K_MV <= sc["vs_min_mv"] <= E_EXC_MV, f"{name} vs_min out of bounds"
        if "vs_max_mv" in sc:
            assert E_K_MV <= sc["vs_max_mv"] <= E_EXC_MV, f"{name} vs_max out of bounds"

    # Extra 1000x stress test on single step
    coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=5.0, ref_steps=2)
    vd, vs, ahp, ref = E_L_MV, E_L_MV, 100.0, 0
    for ge, gi in ((2000.0, 0.0), (0.0, 2000.0), (2000.0, 2000.0), (0.0, 0.0)):
        vd, vs, ahp, ref, _ = coba_2c_step_1ms(vd, vs, ahp, ref, ge, gi, ge, gi, coeffs)
        assert np.isfinite(vd) and np.isfinite(vs)
        assert E_K_MV <= vd <= E_EXC_MV
        assert E_K_MV <= vs <= E_EXC_MV


def test_natural_coba_shunting_sublinearity():
    """Gate 2: Natural Ohm's-law 2-lane chord sublinearity (< 1.75) & E_inh=-70 mV divisive shunting."""
    res = verify_natural_coba_shunting_sublinearity()
    assert res["passed"] is True
    assert 1.0 < res["chord_to_single_ratio"] < 1.75
    assert 1.0 < res["live_subthresh_0p6_vs_1p2_ratio"] < 1.75
    assert res["divisive_shunt_reduction"] >= 0.50
    assert res["extreme_inh_200ns_min_vd_mv"] >= E_INH_MV
    assert res["extreme_inh_200ns_min_vs_mv"] >= E_INH_MV
    assert res["tau_eff_shunted_g_ms"] < res["tau_eff_small_g_ms"]


def test_spiking_vpn_layer_raw_and_off_polarity():
    """Direct raw (T, N_vpn) spiking VPN layer supports +1 ON and -1 OFF polarity with 0 steady spikes."""
    coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS)

    # Positive-onset raw VPN step stimulus (40 channels, 2.0 s)
    x_pos = np.zeros((400, 40), dtype=np.float64)
    x_pos[20:, :] = 0.025
    s_pos, sp_pos, vmin_p, vmax_p = spiking_vpn_layer(
        x_pos, 260.0, 0.10, 1.15, +1.0, coeffs, False
    )
    assert s_pos.shape == (400, 40)
    assert int(sp_pos[20:100].sum()) > 0
    assert int(sp_pos[140:].sum()) == 0  # Strictly 0 steady-state spikes after adaptation
    assert E_K_MV <= vmin_p <= vmax_p <= E_EXC_MV

    # Negative-onset OFF-sensitive VPN stimulus (like real FlyWire dn4 pathways)
    x_neg = np.full((400, 4), -0.003, dtype=np.float64)
    x_neg[60:80, :] = -0.015  # dark-to-bright OFF drop
    s_neg, sp_neg, vmin_n, vmax_n = spiking_vpn_layer(
        x_neg, 300.0, 0.25, 1.0, -1.0, coeffs, True
    )
    assert s_neg.shape == (400, 4)
    assert int(sp_neg[:60].sum()) == 0
    assert int(sp_neg[60:90].sum()) > 0
    assert int(sp_neg[180:].sum()) == 0
    assert E_K_MV <= vmin_n <= vmax_n <= E_EXC_MV

    # Raw 254-VPN -> FlyWire v783 proj_to_kc_right (254, 148) -> COBA KC forward pass
    with np.load(BILAT_NPZ) as wb:
        proj_r = np.maximum(wb["proj_to_kc_right"].astype(np.float64), 0.0)
    x_raw = np.zeros((300, proj_r.shape[0]), dtype=np.float64)
    x_raw[20:, :60] = 0.025
    res_raw = spiking_vpn_to_coba_kc_stream(x_raw, SPIKING_VPN_PARAMS, proj_matrix=proj_r)
    assert res_raw["s_kc_5ms"].shape == (300, 148)
    assert int(res_raw["vpn_sp_5ms"][20:100].sum()) > 0
    assert int(res_raw["vpn_sp_5ms"][140:].sum()) == 0
    assert int(res_raw["kc_sp_5ms"][140:].sum()) == 0
    assert int(res_raw["kc_sp_5ms"][20:100].sum()) > 0


def test_spiking_vpn_sensory_fidelity_gate():
    """Gate 3: >= 95% 4-lane decode on 7201_singles, 5-45 Hz onset rates, 0 steady stripe spikes."""
    res = verify_spiking_vpn_sensory_fidelity()
    assert res["passed"] is True
    assert res["decode_7201_singles"]["kc_bilateral_295_hit_pm10"] >= 0.95
    assert res["decode_7201_singles"]["kc_left_147_hit_pm10"] >= 0.95
    assert res["decode_7201_singles"]["kc_right_148_hit_pm10"] >= 0.95
    assert 5.0 <= res["rates_7201_singles"]["vpn_left_onset_hz"] <= 45.0
    assert 5.0 <= res["rates_7201_singles"]["vpn_right_onset_hz"] <= 45.0
    assert res["stripe_controls"]["synthetic_constant"]["vpn_steady_spikes_ge05s"] == 0
    assert res["stripe_controls"]["synthetic_constant"]["kc_steady_spikes_ge05s"] == 0
    for mk, row in res["stripe_controls"]["archived_visual_delay_001"].items():
        assert row["vpn_steady_spikes_ge05s"] == 0, f"Archived stripe {mk} had steady VPN spikes"
        assert row["kc_steady_spikes_ge05s"] == 0, f"Archived stripe {mk} had steady KC spikes"


def test_strict_causality_all_layers():
    """Gate 5: Future perturbations must not alter past traces across all 3 layers."""
    res = verify_strict_causality()
    assert res["passed"] is True
    assert res["coba_2c_causal"] is True
    assert res["spiking_vpn_kc_causal"] is True
    assert res["closed_loop_brain_causal"] is True


@njit
def _dropin_unified_1ms_demo(g_vpn_in, vpn_c, kc_c, dn_c, vnc_st, vnc_n, vnc_s, vnc_f, vnc_e, vnc_c):
    """Verify drop-in composition of all @njit 1 ms primitives in a unified loop."""
    n_ms, n_u = g_vpn_in.shape
    v_vpn = np.full(n_u, E_L_MV)
    ref_vpn = np.zeros(n_u, dtype=np.int32)
    sfa_vpn = np.zeros(n_u)
    s_vpn = np.zeros(n_u)

    v_kc = np.full(n_u, E_L_MV)
    ref_kc = np.zeros(n_u, dtype=np.int32)
    sfa_kc = np.zeros(n_u)
    s_kc = np.zeros(n_u)
    g_kc = np.zeros(n_u)
    s_apl = 0.0

    vd = E_L_MV
    vs = E_L_MV
    ahp = 0.0
    ref_dn = 0
    dn_spikes = 0
    xj_max = -1e9
    v_min = 0.0
    v_max = -100.0

    for step in range(n_ms):
        spiking_vpn_step_1ms(v_vpn, ref_vpn, sfa_vpn, s_vpn, g_vpn_in[step], vpn_c)
        kc_sum = 0.0
        for u in range(n_u):
            g_kc[u] = 0.75 * s_vpn[u]
        s_apl, _, _, _ = coba_kc_step_1ms(v_kc, ref_kc, sfa_kc, s_kc, s_apl, g_kc, kc_c)
        for u in range(n_u):
            kc_sum += s_kc[u]
        vd, vs, ahp, ref_dn, sp = coba_2c_step_1ms(
            vd, vs, ahp, ref_dn, 0.20 * kc_sum, 0.0, 0.0, 0.0, dn_c
        )
        if vd < v_min:
            v_min = vd
        if vs < v_min:
            v_min = vs
        if vd > v_max:
            v_max = vd
        if vs > v_max:
            v_max = vs
        dn_spikes += sp
        xj, _, _, _, _, _ = vnc_premotor_step_1ms(
            vnc_st[0], vnc_n[0], vnc_s[0], vnc_f[0], vnc_e[0], step, float(sp), vnc_c
        )
        if xj > xj_max:
            xj_max = xj
    return dn_spikes, xj_max, v_min, v_max


def test_dropin_njit_composition_with_track3_vnc():
    """Modular @njit steps compose directly with Track 3 `vnc_premotor_step_1ms`."""
    g_in = np.zeros((300, 12), dtype=np.float64)
    g_in[30:120, :] = 4.0
    vpn_c = pack_spiking_vpn_coeffs()
    kc_c = pack_coba_kc_coeffs()
    dn_c = pack_coba_2c_coeffs()
    vnc_c = pack_vnc_premotor_coeffs()
    vst, vn, vs, vf, ve = init_vnc_premotor_state(1)
    dn_sp, xj_max, v_min, v_max = _dropin_unified_1ms_demo(
        g_in, vpn_c, kc_c, dn_c, vst, vn, vs, vf, ve, vnc_c
    )
    assert dn_sp >= 1
    assert xj_max >= 0.12  # Physical micro-switch closure triggered by COBA-2C DN spike
    assert E_K_MV <= v_min <= v_max <= E_EXC_MV


def test_archived_results_and_seed7201_closed_loop_gates():
    """Archived `results/spiking-vpn-coba-001/` passes all 5 gates and matches live mini-episode."""
    summary_path = OUT / "summary.json"
    readme_path = OUT / "README.md"
    assert summary_path.exists()
    assert readme_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    assert summary["all_gates_passed"] is True
    assert all(summary["gates"].values())
    assert set(summary["gates"]) == {
        "voltage_reversal_bounds",
        "natural_coba_shunting_sublinearity",
        "spiking_vpn_sensory_fidelity",
        "closed_loop_coba_learning_seed7201",
        "strict_causality",
    }

    cl = summary["measurements"]["closed_loop_coba_learning_seed7201"]
    assert cl["passed"] is True
    assert cl["all_tasks_beat_rotated"] is True
    assert cl["all_visual_off_lt_1pct"] is True
    assert E_K_MV <= cl["closed_loop_voltage_bounds_mv"][0] <= cl["closed_loop_voltage_bounds_mv"][1] <= E_EXC_MV

    for phase in ("singles", "chords", "song"):
        t = cl["tasks"][phase]
        assert t["trained"]["lazer_acc"] > t["rotated"]["lazer_acc"]
        assert t["trained"]["exact_keys"] > t["rotated"]["exact_keys"]
        assert t["visual_off"]["lazer_acc"] < 0.01

    # Live closed-loop visual_off smoke test on Seed 7201 song (fast: ~0.4 s)
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_bilateral_lane_stream(7201, "song")
    r_voff = run_coba_bilateral_episode(
        kl_sg, kr_sg, d4_sg, t_sg, rng_seed=720140, training=False, visual_off=True
    )
    assert E_K_MV <= r_voff["v_min_mv"] <= r_voff["v_max_mv"] <= E_EXC_MV
    assert sum(len(d) for d in r_voff["downs"]) <= 10
    assert all(8.0 <= hz <= 12.5 for hz in r_voff["mn_ext_hz"])
