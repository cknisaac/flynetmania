"""Tests for Phase 8: Connectome Pinnacle Campaign (`osu-pinnacle-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_5k_challenger import OPTIC_V7_KEYS, verify_challenger_v7_gates_and_parity
from synapses.osu_optic_lobe_v7 import compute_optic_v7_streams
from synapses.osu_pinnacle import (
    MB_MIN_ACC_VS_ABLATED,
    MB_MIN_ACC_VS_NAIVE,
    OPTIC_V8_PINNACLE_CFG,
    OUT_DIR,
    PINNACLE_MANC_TARGETS,
    PINNACLE_V8_CFG,
    STAGE_A_SPECS,
    WEIGHTS_OUT_NPZ,
    build_pinnacle_v8_cfg,
    build_stage_c_arm_specs,
    extract_optic_v8_cfg,
)
from synapses.osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    speed_tag,
)
from synapses.osu_user_pool_trainer import POOL_DIR


def test_pinnacle_schedules_and_locked_exports():
    """Verify exported Phase 8 configs, FlyWire background + BK-AHP params, and OD9-bounded schedules."""
    assert set(OPTIC_V8_PINNACLE_CFG.keys()) == set(OPTIC_V7_KEYS)
    assert extract_optic_v8_cfg(PINNACLE_V8_CFG) == OPTIC_V8_PINNACLE_CFG
    assert build_pinnacle_v8_cfg()["g_lal_to_dn3_ns"] == 1.30
    assert PINNACLE_V8_CFG["bg_inh_hz"] == 2000.0
    assert PINNACLE_V8_CFG["g_bg_inh_ns"] == 0.054
    assert PINNACLE_V8_CFG["bg_exc_hz"] == 2000.0
    assert PINNACLE_V8_CFG["g_bg_exc_ns"] == 0.0065
    assert PINNACLE_V8_CFG["tau_ahp_dn_ms"] == 25.0
    assert PINNACLE_V8_CFG["dg_ahp_dn_ns"] == 0.30
    assert PINNACLE_V8_CFG["tau_dn_ad_s"] == 0.25
    assert len(STAGE_A_SPECS) == 32

    anchor_set = set(ANCHOR_SPEEDS)
    c_specs = build_stage_c_arm_specs(STAGE_A_SPECS[:4])
    assert len(c_specs) == 32
    assert sum(1 for a in c_specs if a["init_weights"] == "naive") == 16
    assert sum(1 for a in c_specs if a["init_weights"] == "phase7") == 16
    for arm in c_specs:
        seen_pairs: set[tuple[int, float]] = set()
        for p in arm["schedule"]:
            assert max(p["windows_5"]) <= 124.5
            for mi, spd in enumerate(p["speeds_per_map"]):
                assert float(spd) in anchor_set
                seen_pairs.add((mi, float(spd)))
        assert len(seen_pairs) == 28


def test_pinnacle_v8_19_gates_optic_zero_tonic_and_parity():
    """Verify locked winning config + weights pass 19/19 biophysical gates, Optic-v7 0/0/0 & tonic7, & CPU/GPU parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    for k in (
        "bg_inh_hz", "g_bg_inh_ns", "bg_exc_hz", "g_bg_exc_ns",
        "tau_ahp_dn_ms", "dg_ahp_dn_ns", "tau_dn_ad_s",
        "dn4_w", "l1_w", "tau_mi1_ms", "vs_comp_gain_px", "off_strip_mix", "off_delay_px",
        "dn4_scales", "g_lc10_dn_ns", "g_lc10_vnc_sustain", "g_l2_off_ext_ns", "tonic_hold_thresh",
        "g_mbon35L_to_dn1_ns", "g_mbon27L_to_dn2_ns", "g_m20_to_dn0_ns", "g_mbon32L_to_dn3_ns",
        "g_lal_to_dn3_ns", "g_manc_lc10_hold_ns", "g_manc_l2_off_ext_ns",
    ):
        assert win_cfg[k] == PINNACLE_V8_CFG[k], f"Config mismatch on {k}: {win_cfg[k]} != {PINNACLE_V8_CFG[k]}"
    assert summary["winning_optic_v8_cfg"] == OPTIC_V8_PINNACLE_CFG

    # Strict causality check
    rng = np.random.default_rng(8080)
    T = 80
    d_r = rng.standard_normal((T, 4)).astype(np.float32)
    sh_r = rng.random((T, 4)).astype(np.float32) * 0.6
    sp_r = rng.random((T, 4)).astype(np.float32) * 0.6
    sm_r = rng.random((T, 4)).astype(np.float32) * 0.6
    shi_r = rng.random((T, 4)).astype(np.float32) * 0.6
    full = compute_optic_v7_streams(d_r, sh_r, sp_r, sm_r, shi_r, OPTIC_V8_PINNACLE_CFG)
    half = compute_optic_v7_streams(d_r[:40], sh_r[:40], sp_r[:40], sm_r[:40], shi_r[:40], OPTIC_V8_PINNACLE_CFG)
    assert np.array_equal(full["dn4_eff"][:40], half["dn4_eff"])
    assert np.array_equal(full["tonic4_signed"][:40], half["tonic4_signed"])

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    rep = verify_challenger_v7_gates_and_parity(
        conns=conns, fconn=fconn, init_state=win_state, cfg=win_cfg, pool_dir=POOL_DIR
    )
    assert rep["all_19_gates_passed"] is True
    assert len(rep["gates_19"]) == 19 and all(rep["gates_19"].values())

    z = rep["v2_coupled_zero_spontaneous"]
    assert z["blank_1d_5s_downs"] == 0
    assert z["stripe_1d_steady_ge05s_downs"] == 0
    assert z["blank_3d_5s_downs"] == 0
    assert E_K_MV <= z["v_bounds_mv"][0] <= z["v_bounds_mv"][1] <= E_EXC_MV

    dg = rep["dn4_eff_gate"]
    assert dg["passed"] is True
    assert dg["multistrip_zero"]["passed"] is True
    assert dg["blank_exact_zero"] is True
    assert dg["blank_presses"] == 0
    assert dg["steady_ge05s_presses"] == 0
    assert dg["ramp_ge05s_presses"] == 0

    tg = rep["tonic_gate"]
    assert tg["passed"] is True
    assert tg["omega_with_tonic"]["ln_hold_coverage"] > tg["omega_no_tonic"]["ln_hold_coverage"] + 0.05

    assert rep["parity_ok"] is True
    for slug in ("05_fd_another", "04_cc_omega"):
        assert rep["cuda_vs_cpu_parity"][slug]["abs_diff"] < 0.03


def test_archived_pinnacle_study_mb_necessity_unseen_and_2map_manc3d():
    """Verify archived Phase 8 artifacts, MB necessity (>=+35/+38 pp), unseen, & 2-map MANC 3D."""
    expected_files = {"README.md", "summary.json", "study.json", "pinnacle_v8_20_30_weights.npz"}
    actual_files = {p.name for p in OUT_DIR.iterdir()}
    assert actual_files == expected_files
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    assert summary["study"] == "osu-pinnacle-001"
    assert summary["engine"] == "Level5V2SharedStreamGPU"
    assert summary["optic_lobe"] == "BoxEye4StripOpticV7"
    assert summary["chunk_frames"] == 1000
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert summary["manc_blank_presses"] == 0
    assert len(summary["stage_c_arms"]) == 32
    assert len(summary["maps"]) == 7
    assert len(summary["sub5_miss_maps"]) == 7
    assert len(summary["flywire_fafb_v783_dn_synapses"]["per_dn"]) == 4

    # Hard MB necessity controls (Trained - Naive >= +35 pp & Trained - MB-Ablated >= +38 pp)
    mb = summary["mb_necessity_s28"]
    tr28, nv28, ab28 = mb["trained"], mb["naive"], mb["mb_ablated"]
    assert tr28["combined_lazer_acc"] - nv28["combined_lazer_acc"] >= MB_MIN_ACC_VS_NAIVE
    assert tr28["combined_lazer_acc"] - ab28["combined_lazer_acc"] >= MB_MIN_ACC_VS_ABLATED
    assert nv28["miss_rate"] - tr28["miss_rate"] >= 0.40
    assert ab28["miss_rate"] - tr28["miss_rate"] >= 0.40

    # Major Phase 8 gains over Phase 7
    prior_v7 = summary["prior_v7_overall"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["combined_lazer_acc"] > prior_v7["combined_lazer_acc"] + 0.10
    assert win_ov["combined_lazer_acc"] >= 0.985
    assert win_ov["exact_keys"] >= 0.98
    assert win_ov["share_300_plus"] >= 0.975
    assert win_ov["miss_rate"] <= 0.025
    assert win_ov["ln_hold_coverage"] >= 0.97
    assert win_ov["concurrent_ln_retention"] >= 0.97
    assert win_ov["max_combo_peak"] >= 2500
    assert win_ov["downs_per_note"] <= 1.05
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] >= 0.70
    assert win_ov["visual_off_lazer_acc"] < 0.005

    # Best from-scratch arm explicitly recorded
    sc_ov = summary["best_scratch_multispeed"]["overall"]
    assert sc_ov["combined_lazer_acc"] >= 0.985

    dt_20 = summary["winner_multispeed"]["per_speed"]["20"]["mean_dt_ms"]
    dt_30 = summary["winner_multispeed"]["per_speed"]["30"]["mean_dt_ms"]
    assert abs(dt_20 - dt_30) <= 3.5

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] >= 0.70
        assert pm["visual_off_lazer_acc"] < 0.005
        assert pm["downs_per_note"] <= 1.05

    # Blind interpolation S=22, 27
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]["post"]
            assert row["trained"]["combined_lazer_acc"] >= 0.99
            assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.70
            assert row["visual_off"]["combined_lazer_acc"] < 0.005

    # Untouched unseen_human_pick across S=20..30
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]["post"]
        assert row["trained"]["combined_lazer_acc"] >= 0.995
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.70
        assert row["visual_off"]["combined_lazer_acc"] < 0.005
    assert summary["unseen_speed_ladder"]["20"]["post"]["trained"]["combined_lazer_acc"] == 1.0

    # Focused 2-map MANC v1.2.3 + 3D MuJoCo benchmark (05_fd_another_s28 & 04_cc_omega_s28)
    assert len(PINNACLE_MANC_TARGETS) == 2
    assert set(summary["manc_3d_replays"].keys()) == {"05_fd_another_s28", "04_cc_omega_s28"}
    for slug, spd in PINNACLE_MANC_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        pv7_ev = summary["prior_v7_manc_3d"][key]
        assert ev["trained"]["combined_lazer_acc"] > pv7_ev["trained"]["combined_lazer_acc"] + 0.09
        assert ev["trained"]["combined_lazer_acc"] >= 0.995
        assert ev["trained"]["exact_keys"] >= 0.995
        assert ev["trained"]["ln_hold_coverage"] >= 0.95
        assert ev["trained"]["concurrent_ln_retention"] == 1.0
        assert ev["trained"]["combined_lazer_acc"] > ev["rotated"]["combined_lazer_acc"] + 0.70
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"] + 0.90
        assert ev["trained"]["peak_contact_n"] > 1.0
