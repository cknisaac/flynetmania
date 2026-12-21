"""Tests for Phase 7 Step 3: 5K-Challenger & Multi-Hundred Combo Campaign (`osu-5k-challenger-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_5k_challenger import (
    CHALLENGER_MANC_TARGETS,
    CHALLENGER_V7_CFG,
    MB_MIN_ACC_VS_ABLATED,
    MB_MIN_ACC_VS_NAIVE,
    OPTIC_V7_CHALLENGER_CFG,
    OPTIC_V7_KEYS,
    OUT_DIR,
    STAGE_A_SPECS,
    WEIGHTS_OUT_NPZ,
    build_challenger_v7_cfg,
    build_round2_arm_specs,
    build_stage_c_arm_specs,
    compute_combo_and_ln_metrics,
    extract_optic_v7_cfg,
    verify_challenger_v7_gates_and_parity,
)
from synapses.osu_mania_fly_arena import (
    LANE_TO_KEY,
    OsuChart,
    OsuNote,
    TimingPoint,
    parse_osu_4k,
)
from synapses.osu_optic_lobe_v7 import (
    OPTIC_V7_DIR,
    compute_optic_v7_streams,
    load_cached_optic_v7_stream,
)
from synapses.osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    speed_tag,
)
from synapses.osu_user_pool_trainer import (
    POOL_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


def test_combo_and_ln_metrics_and_locked_exports():
    """Verify `compute_combo_and_ln_metrics`, exported configs, and OD9-bounded Stage A/C/R2 schedules."""
    notes = (
        OsuNote(lane=0, key=LANE_TO_KEY[0], start_ms=1000.0, end_ms=1000.0, is_ln=False),
        OsuNote(lane=1, key=LANE_TO_KEY[1], start_ms=1100.0, end_ms=1600.0, is_ln=True),
        OsuNote(lane=2, key=LANE_TO_KEY[2], start_ms=1250.0, end_ms=1250.0, is_ln=False),  # concurrent with lane 1 LN
        OsuNote(lane=3, key=LANE_TO_KEY[3], start_ms=1800.0, end_ms=2200.0, is_ln=True),
    )
    ch = OsuChart(
        title="combo_test",
        artist="test",
        creator="test",
        version="4K",
        circle_size=4.0,
        overall_difficulty=9.0,
        timing_points=(TimingPoint(0.0, 500.0, 4, True),),
        notes=notes,
        duration_ms=3000,
    )
    downs = [np.empty(0, dtype=np.float64) for _ in range(4)]
    ups = [np.empty(0, dtype=np.float64) for _ in range(4)]
    # Key for lane 0 (tap) + extra unused press
    downs[LANE_TO_KEY[0]] = np.array([1005.0, 2500.0], dtype=np.float64)
    ups[LANE_TO_KEY[0]] = np.array([1045.0, 2540.0], dtype=np.float64)
    # Key for lane 1 (concurrent LN): clean hold +10 ms tail
    downs[LANE_TO_KEY[1]] = np.array([1100.0], dtype=np.float64)
    ups[LANE_TO_KEY[1]] = np.array([1610.0], dtype=np.float64)
    # Key for lane 2 (tap during lane 1 LN)
    downs[LANE_TO_KEY[2]] = np.array([1255.0], dtype=np.float64)
    ups[LANE_TO_KEY[2]] = np.array([1290.0], dtype=np.float64)
    # Key for lane 3 (non-concurrent LN): head hit, tail dropped early (-100ms, still within LN_TAIL_WINDOWS[4]=186.75)
    downs[LANE_TO_KEY[3]] = np.array([1800.0], dtype=np.float64)
    ups[LANE_TO_KEY[3]] = np.array([2100.0], dtype=np.float64)

    cm = compute_combo_and_ln_metrics(ch, downs, ups)
    # 4 heads + 2 LN tails = 6 total judgments, all within OD9/LN_TAIL_WINDOWS[4]
    assert cm["total_judgments_chart"] == 6
    assert cm["max_combo"] == 6
    assert cm["concurrent_ln_total"] == 1
    assert cm["concurrent_ln_retained"] == 1
    assert cm["concurrent_ln_retention"] == 1.0
    assert cm["ln_tail_median_ms"] == -45.0  # median of [+10.0, -100.0]
    assert cm["ln_tail_300p_rate"] == 0.5
    assert cm["tap_median_hold_ms"] == 37.5  # median of [40.0, 35.0]
    assert cm["per_key_unused"][LANE_TO_KEY[0]] == 1
    assert sum(cm["per_key_unused"]) == 1

    # Missing a note breaks combo
    downs_miss = list(downs)
    downs_miss[LANE_TO_KEY[2]] = np.empty(0, dtype=np.float64)
    cm_miss = compute_combo_and_ln_metrics(ch, downs_miss, ups)
    assert cm_miss["max_combo"] == 3  # tail at 1600, head at 1800, tail at 2200 -> 3

    # Locked exports & schedules
    assert set(OPTIC_V7_CHALLENGER_CFG.keys()) == set(OPTIC_V7_KEYS)
    assert extract_optic_v7_cfg(CHALLENGER_V7_CFG) == OPTIC_V7_CHALLENGER_CFG
    assert build_challenger_v7_cfg()["l1_w"] == OPTIC_V7_CHALLENGER_CFG["l1_w"]
    assert len(STAGE_A_SPECS) == 32

    anchor_set = set(ANCHOR_SPEEDS)
    c_specs = build_stage_c_arm_specs(STAGE_A_SPECS[:4])
    assert len(c_specs) == 32
    for arm in c_specs:
        seen_pairs: set[tuple[int, float]] = set()
        for p in arm["schedule"]:
            assert max(p["windows_5"]) <= 124.5
            for mi, spd in enumerate(p["speeds_per_map"]):
                assert float(spd) in anchor_set
                seen_pairs.add((mi, float(spd)))
        assert len(seen_pairs) == 28

    r2_specs = build_round2_arm_specs(CHALLENGER_V7_CFG)
    assert len(r2_specs) == 32
    for arm in r2_specs:
        for p in arm["schedule"]:
            assert max(p["windows_5"]) <= 124.5

    # Verify all 38 optic_v7 caches load cleanly
    slug_to_path = {s: POOL_DIR / fn for s, fn, _ in USER_POOL_MAPS}
    slug_to_path["unseen_human_pick"] = UNSEEN_MAP_PATH
    for slug, _fn, _st in USER_POOL_MAPS:
        ch_m = parse_osu_4k(slug_to_path[slug])
        for spd in ANCHOR_SPEEDS:
            v7 = load_cached_optic_v7_stream(ch_m, slug, spd, cache_dir=OPTIC_V7_DIR, verify_sha=True)
            assert v7["frames"] == len(v7["s_hit"])
    for slug in INTERP_SLUGS:
        ch_m = parse_osu_4k(slug_to_path[slug])
        for spd in INTERP_SPEEDS:
            v7 = load_cached_optic_v7_stream(ch_m, slug, spd, cache_dir=OPTIC_V7_DIR, verify_sha=True)
            assert v7["frames"] == len(v7["s_hit"])
    ch_u = parse_osu_4k(UNSEEN_MAP_PATH)
    for spd in UNSEEN_SPEED_LADDER:
        v7 = load_cached_optic_v7_stream(ch_u, "unseen_human_pick", spd, cache_dir=OPTIC_V7_DIR, verify_sha=True)
        assert v7["frames"] == len(v7["s_hit"])


def test_challenger_v7_19_gates_optic_zero_tonic_and_parity():
    """Verify locked winning config + weights pass 19/19 biophysical gates, Optic-v7 0/0/0 & tonic7, & CPU/GPU parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    for k in (
        "dn4_w", "l1_w", "tau_mi1_ms", "vs_comp_gain_px", "off_strip_mix", "off_delay_px",
        "dn4_scales", "g_lc10_dn_ns", "g_lc10_vnc_sustain", "g_l2_off_ext_ns", "tonic_hold_thresh",
        "g_mbon35L_to_dn1_ns", "g_mbon27L_to_dn2_ns", "g_m20_to_dn0_ns", "g_mbon32L_to_dn3_ns",
        "g_lal_to_dn3_ns", "dg_ahp_dn_ns", "g_manc_lc10_hold_ns", "g_manc_l2_off_ext_ns",
    ):
        assert win_cfg[k] == CHALLENGER_V7_CFG[k], f"Config mismatch on {k}: {win_cfg[k]} != {CHALLENGER_V7_CFG[k]}"
    assert summary["winning_optic_v7_cfg"] == OPTIC_V7_CHALLENGER_CFG

    # Strict Optic-Lobe v7 causality check with locked OPTIC_V7_CHALLENGER_CFG
    rng = np.random.default_rng(7070)
    T = 80
    d_r = rng.standard_normal((T, 4)).astype(np.float32)
    sh_r = rng.random((T, 4)).astype(np.float32) * 0.6
    sp_r = rng.random((T, 4)).astype(np.float32) * 0.6
    sm_r = rng.random((T, 4)).astype(np.float32) * 0.6
    shi_r = rng.random((T, 4)).astype(np.float32) * 0.6
    full = compute_optic_v7_streams(d_r, sh_r, sp_r, sm_r, shi_r, OPTIC_V7_CHALLENGER_CFG)
    half = compute_optic_v7_streams(d_r[:40], sh_r[:40], sp_r[:40], sm_r[:40], shi_r[:40], OPTIC_V7_CHALLENGER_CFG)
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


def test_archived_challenger_study_mb_necessity_unseen_and_2map_manc3d():
    """Verify archived artifacts, MB necessity, Phase 7 gains over 6B, unseen, & 2-map MANC 3D."""
    expected_files = {"README.md", "summary.json", "study.json", "challenger_v7_20_30_weights.npz"}
    actual_files = {p.name for p in OUT_DIR.iterdir()}
    assert actual_files == expected_files
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    assert summary["study"] == "osu-5k-challenger-001"
    assert summary["engine"] == "Level5V2SharedStreamGPU"
    assert summary["optic_lobe"] == "BoxEye4StripOpticV7"
    assert summary["chunk_frames"] == 1000
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert summary["manc_blank_presses"] == 0
    assert len(summary["stage_c_arms"]) == 32
    assert len(summary["maps"]) == 7

    # Mandatory Mushroom Body necessity controls (Trained - Naive >= +12 pp & Trained - MB-Ablated >= +15 pp)
    mb = summary["mb_necessity_s28"]
    tr28, nv28, ab28 = mb["trained"], mb["naive"], mb["mb_ablated"]
    assert tr28["combined_lazer_acc"] - nv28["combined_lazer_acc"] >= MB_MIN_ACC_VS_NAIVE
    assert tr28["combined_lazer_acc"] - ab28["combined_lazer_acc"] >= MB_MIN_ACC_VS_ABLATED
    assert nv28["miss_rate"] - tr28["miss_rate"] >= 0.12
    assert ab28["miss_rate"] - tr28["miss_rate"] >= 0.14

    # Clear Phase 7 gains over Phase 6B
    prior_6b = summary["prior_6b_overall"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["combined_lazer_acc"] > prior_6b["combined_lazer_acc"] + 0.05
    assert win_ov["share_300_plus"] > prior_6b["share_300_plus"] + 0.10
    assert win_ov["exact_keys"] > prior_6b["exact_keys"] + 0.03
    assert win_ov["ln_hold_coverage"] > prior_6b["ln_hold_coverage"] + 0.08
    assert win_ov["miss_rate"] < prior_6b["miss_rate"]
    assert win_ov["downs_per_note"] <= 1.15
    assert win_ov["concurrent_ln_retention"] >= 0.80
    assert win_ov["tap_median_hold_ms"] <= 50.0
    assert abs(win_ov["ln_tail_median_ms"]) <= 20.0
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] >= 0.55
    assert win_ov["visual_off_lazer_acc"] < 0.015

    # Speed invariance S=20 vs S=30 mean_dt aligned within +-4 ms
    dt_20 = summary["winner_multispeed"]["per_speed"]["20"]["mean_dt_ms"]
    dt_30 = summary["winner_multispeed"]["per_speed"]["30"]["mean_dt_ms"]
    assert abs(dt_20 - dt_30) <= 4.0

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] >= 0.50
        assert pm["visual_off_lazer_acc"] < 0.015
        assert pm["downs_per_note"] <= 1.20

    # Blind interpolation S=22, 27
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]["post"]
            assert row["trained"]["combined_lazer_acc"] > 0.85
            assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.50
            assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Untouched unseen_human_pick across S=20..30
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]["post"]
        assert row["trained"]["combined_lazer_acc"] > 0.90
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.55
        assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Focused 2-map MANC v1.2.3 + 3D MuJoCo benchmark (05_fd_another_s28 & 04_cc_omega_s28)
    assert len(CHALLENGER_MANC_TARGETS) == 2
    assert set(summary["manc_3d_replays"].keys()) == {"05_fd_another_s28", "04_cc_omega_s28"}
    for slug, spd in CHALLENGER_MANC_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        p6b_ev = summary["prior_6b_manc_3d"][key]
        assert ev["trained"]["combined_lazer_acc"] > p6b_ev["trained"]["combined_lazer_acc"]
        assert ev["trained"]["ln_hold_coverage"] >= 0.80
        assert ev["trained"]["concurrent_ln_retention"] >= 0.85
        assert ev["trained"]["combined_lazer_acc"] > ev["rotated"]["combined_lazer_acc"] + 0.50
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"] + 0.70
        assert ev["trained"]["peak_contact_n"] > 1.0
