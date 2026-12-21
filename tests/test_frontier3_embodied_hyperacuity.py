"""Tests for Frontier 3B: Free-Standing `compliant` 2-DoF Thorax `MANC 3D` + Microsaccadic Retinal Hyperacuity."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.frontier3_embodied_hyperacuity import (
    COMPLIANT_GAIN_SWEEP,
    HYPER_CROSSCHECK_TARGETS,
    HYPER_HIT_HALF_H_PX,
    HYPER_KERNEL_SWEEP,
    HYPER_WINNING_KERNEL_SIZE,
    OPTIC_V7_HYPER_DIR,
    OUT_DIR,
    _eval_hyper_brain_episode,
    build_hyperacuity_projections,
    compute_jack_valley_stats,
    extract_hyperacuity_multistrip,
    get_hyperacuity_boxeye,
    run_manc_3d_thorax_episode,
    verify_hyperacuity_zero_gates,
    verify_manc_compliant_blank_gate,
)
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from synapses.osu_mania_fly_arena import parse_osu_4k
from synapses.osu_optic_lobe_v7 import OPTIC_V7_DIR, compute_optic_v7_streams, load_cached_optic_v7_stream
from synapses.osu_pinnacle import PINNACLE_MANC_TARGETS, PINNACLE_V8_CFG, WEIGHTS_OUT_NPZ, extract_optic_v8_cfg
from synapses.osu_user_pool_multispeed import speed_tag
from synapses.osu_user_pool_trainer import POOL_DIR


def test_compliant_2dof_thorax_blank_gate_and_live_omega():
    """Verify compliant 2-DoF thorax blank-screen 0-press gate, bounded heave/pitch, & high accuracy/LN retention."""
    win_cfg = dict(PINNACLE_V8_CFG)
    win_cfg["g_manc_lc10_hold_ns"] = 6.0
    win_cfg["g_manc_l2_off_ext_ns"] = 6.0
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    bg = verify_manc_compliant_blank_gate(win_cfg, gains=COMPLIANT_GAIN_SWEEP, mconn=mconn, ro_sel=ro_sel)
    assert bg["passed"] is True
    for g in COMPLIANT_GAIN_SWEEP:
        row = bg["per_gain"][f"{g:.1f}"]
        assert row["blank_presses"] == 0
        assert row["peak_contact_n"] == 0.0
        assert float(MANC_VNC_PARAMS["e_k_mv"]) <= row["v_bounds_mv"][0] <= row["v_bounds_mv"][1] <= float(MANC_VNC_PARAMS["e_exc_mv"])

    # Live compliant 2-DoF thorax replay on 04_cc_omega (S=28)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    ep = run_manc_3d_thorax_episode(
        "04_cc_omega",
        28.0,
        win_state,
        win_cfg,
        mode="compliant",
        g_manc_lc10_hold_ns=6.0,
        g_manc_l2_off_ext_ns=6.0,
        conns=conns,
        fconn=fconn,
        mconn=mconn,
        ro_sel=ro_sel,
    )
    tr = ep["trained"]
    ro = ep["rotated"]
    th = ep["thorax_telemetry"]

    assert tr["combined_lazer_acc"] >= 0.995
    assert tr["exact_keys"] >= 0.995
    assert tr["misses"] == 0
    assert tr["max_combo"] == 1145
    assert tr["ln_hold_coverage"] >= 0.92
    assert tr["concurrent_ln_retention"] == 1.0
    assert tr["combined_lazer_acc"] - ro["combined_lazer_acc"] >= 0.70

    # Physical thorax heave & pitch stability
    assert th["thorax_heave_max_abs_mm"] > 0.001
    assert th["thorax_heave_max_abs_mm"] < 0.25
    assert th["thorax_z_std_real_mm"] < 0.05
    assert th["thorax_max_abs_pitch_deg"] > 0.5
    assert th["thorax_max_abs_pitch_deg"] < 10.0
    assert th["peak_contact_n"] > 5.0
    assert float(MANC_VNC_PARAMS["e_k_mv"]) <= th["manc_v_min_mv"] <= th["manc_v_max_mv"] <= float(MANC_VNC_PARAMS["e_exc_mv"])


def test_hyperacuity_boxeye_zero_gates_causality_and_planet_shaper_s20():
    """Verify <1e-6 BoxEye zero-gates, exact 721 coords, strict causality, & live S=20 valley/accuracy gain."""
    # Exact 721 ommatidia coordinates preserved across all kernel sizes
    _, yx_13, _ = get_hyperacuity_boxeye(13, device="cpu")
    assert yx_13.shape == (721, 2)
    for ks in (9, 7, 5):
        eye_k, yx_k, _ = get_hyperacuity_boxeye(ks, device="cpu")
        assert eye_k.hexals == 721
        assert np.array_equal(yx_k, yx_13)
        projs = build_hyperacuity_projections(yx_k, hit_half_h=HYPER_HIT_HALF_H_PX)
        assert len(projs) == 4 and all(p.shape == (721, 4) for p in projs)

    win_cfg = dict(PINNACLE_V8_CFG)
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)

    zg = verify_hyperacuity_zero_gates(
        kernel_sizes=HYPER_KERNEL_SWEEP,
        hit_half_h=HYPER_HIT_HALF_H_PX,
        tol=1e-6,
        cfg=win_cfg,
        init_state=win_state,
        conns=conns,
        fconn=fconn,
    )
    assert zg["passed"] is True
    for ks in HYPER_KERNEL_SWEEP:
        krep = zg["boxeye_zero_gates_by_kernel_size"][str(ks)]
        assert krep["passed"] is True
        for scr in ("blank_hitline", "uniform_0.0", "uniform_0.25", "uniform_0.5", "uniform_0.8", "uniform_1.0"):
            assert krep[scr] < 1e-6
    assert zg["blank_exact_zero"] is True
    assert zg["blank_presses"] == 0
    assert zg["steady_ge05s_presses"] == 0
    assert zg["ramp_ge05s_presses"] == 0
    assert zg["strict_causality_passed"] is True

    # Verify cached hyperacuity strips for 07_planet_shaper S=20 (ks=13 vs ks=5) and jack-valley drop + acc gain
    chart = parse_osu_4k(POOL_DIR / "07_planet_shaper.osu")
    base_v7 = load_cached_optic_v7_stream(chart, "07_planet_shaper", 20.0, cache_dir=OPTIC_V7_DIR, verify_sha=True)
    hyper_ks5 = extract_hyperacuity_multistrip(
        chart, 20.0, kernel_sizes=(HYPER_WINNING_KERNEL_SIZE,),
        hit_half_h=HYPER_HIT_HALF_H_PX, slug="07_planet_shaper", cache_dir=OPTIC_V7_HYPER_DIR, verify_sha=True,
    )[HYPER_WINNING_KERNEL_SIZE]
    assert hyper_ks5["cached"] is True

    val_base = compute_jack_valley_stats(chart, base_v7["s_hit"], lead_in_ms=int(base_v7["lead_in_ms"]))
    val_ks5 = compute_jack_valley_stats(chart, hyper_ks5["s_hit"], lead_in_ms=int(hyper_ks5["lead_in_ms"]))
    assert val_base["median"] > 0.20
    assert val_ks5["median"] < 0.05

    ev_ks5 = _eval_hyper_brain_episode(
        "07_planet_shaper", 20.0, hyper_ks5, win_state, win_cfg, conns=conns, fconn=fconn
    )
    assert ev_ks5["combined_lazer_acc"] >= 0.95
    assert ev_ks5["exact_keys"] >= 0.92
    assert ev_ks5["misses"] <= 250
    assert ev_ks5["ln_hold_coverage"] >= 0.95
    assert ev_ks5["concurrent_ln_retention"] >= 0.96
    assert ev_ks5["combined_lazer_acc"] - ev_ks5["rotated_lazer_acc"] >= 0.50


def test_archived_frontier3_summary_and_readme():
    """Verify archived Frontier 3B results (`summary.json` & `README.md`) cover all required benchmarks & gates."""
    expected = {"README.md", "summary.json"}
    assert {p.name for p in OUT_DIR.iterdir()} == expected
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    readme = (OUT_DIR / "README.md").read_text(encoding="utf8")

    assert summary["study"] == "frontier3-embodied-hyperacuity-001"
    assert summary["cpu_only"] is True
    assert len(readme) > 500

    # Part 1 assertions
    p1 = summary["part1_compliant_thorax"]
    assert p1["blank_gate"]["passed"] is True
    for slug, spd in PINNACLE_MANC_TARGETS:
        tag = speed_tag(slug, spd)
        teth = p1["episodes"][f"{tag}__tethered__g6.0"]
        comp = p1["episodes"][f"{tag}__compliant__g6.0"]
        assert teth["trained"]["combined_lazer_acc"] >= 0.998
        assert comp["trained"]["combined_lazer_acc"] >= 0.995
        assert comp["trained"]["exact_keys"] >= 0.995
        assert comp["trained"]["concurrent_ln_retention"] == 1.0
        assert comp["thorax_telemetry"]["thorax_max_abs_pitch_deg"] > 0.5
        assert comp["thorax_telemetry"]["thorax_heave_max_abs_mm"] < 0.25

    # Part 2 assertions
    p2 = summary["part2_microsaccadic_hyperacuity"]
    assert p2["zero_gates"]["passed"] is True
    sweep = p2["kernel_sweep_planet_shaper_s20"]
    assert [r["kernel_size"] for r in sweep] == list(HYPER_KERNEL_SWEEP)
    # Monotonic valley reduction & accuracy improvement from ks=13 -> ks=5
    assert sweep[0]["jack_valley_90_120ms"]["median"] > 0.20
    assert sweep[-1]["jack_valley_90_120ms"]["median"] < 0.05
    assert sweep[-1]["combined_lazer_acc"] > sweep[0]["combined_lazer_acc"] + 0.10
    assert sweep[-1]["combined_lazer_acc"] >= 0.95
    assert sweep[-1]["misses"] < 0.30 * sweep[0]["misses"]

    # MB necessity >= +40 pp on 07_planet_shaper S=20 ks=5
    mb = p2["mb_necessity_planet_shaper_s20_ks5"]
    assert mb["d_naive_acc"] >= 0.40
    assert mb["d_ablated_acc"] >= 0.40

    # Zero regression on 07_planet_shaper S=28, 04_cc_omega S=20, and gain on 06_cc_insane S=20
    cc = p2["crosscheck_baseline_vs_ks5"]
    for slug, spd in HYPER_CROSSCHECK_TARGETS:
        tag = speed_tag(slug, spd)
        assert tag in cc
        b_row = cc[tag]["baseline_v7"]
        h_row = cc[tag]["hyper_ks5"]
        assert h_row["combined_lazer_acc"] >= b_row["combined_lazer_acc"]
        assert h_row["ln_hold_coverage"] >= b_row["ln_hold_coverage"] - 0.01
        assert h_row["concurrent_ln_retention"] >= b_row["concurrent_ln_retention"] - 0.001
