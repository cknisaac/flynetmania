"""Tests for Phase 4 Biological Mi1 Band-Pass & Premotor Rebalance (`osu-mi1-bandpass-goal-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_mania_fly_arena import parse_osu_4k
from synapses.osu_mi1_bandpass_goal import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    MANC_GOAL_TARGETS,
    MI1_BANDPASS_GOAL_CFG,
    OUT_DIR,
    STAGE_A_SPECS,
    UNSEEN_SPEED_LADDER,
    WEIGHTS_OUT_NPZ,
    build_stage_c_arm_specs,
    compute_dn4_eff,
    compute_mi1_on,
    compute_tonic4_eff,
    verify_mi1_bandpass_gates_and_parity,
)
from synapses.osu_user_pool_multispeed import (
    STREAMS_INTERP_DIR,
    STREAMS_S20_DIR,
    STREAMS_S25_DIR,
    STREAMS_S30_DIR,
    load_cached_speed_stream,
    speed_tag,
)
from synapses.osu_user_pool_trainer import (
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


def test_mi1_bandpass_causality_zero_blank_and_strict_unseen_separation():
    """Verify strictly causal `mi1_on`/`dn4_eff`/`tonic4_eff`, zero blank, steady-state zero, and zero unseen leakage."""
    z = np.zeros((100, 4), dtype=np.float32)
    dw = float(MI1_BANDPASS_GOAL_CFG["dn4_w"])
    lw = float(MI1_BANDPASS_GOAL_CFG["l1_w"])
    tau_mi1 = float(MI1_BANDPASS_GOAL_CFG["tau_mi1_ms"])
    off_g = float(MI1_BANDPASS_GOAL_CFG["off_gain"])
    tau_off = float(MI1_BANDPASS_GOAL_CFG["tau_off_ms"])

    assert np.array_equal(compute_mi1_on(z, tau_mi1_ms=tau_mi1), z)
    assert np.array_equal(compute_dn4_eff(z, z, dw, lw, tau_mi1_ms=tau_mi1), z)
    assert np.array_equal(compute_tonic4_eff(z, off_gain=off_g, tau_off_ms=tau_off), z)

    # Steady uniform input -> mi1_on decays to ~0 and dn4_eff converges to constant dn4_w * dn4
    d_steady = np.full((200, 4), 0.01, dtype=np.float32)
    t_steady = np.full((200, 4), 0.35, dtype=np.float32)
    mi1_steady = compute_mi1_on(t_steady, tau_mi1_ms=tau_mi1)
    assert np.max(np.abs(mi1_steady[100:])) < 1e-4
    eff_steady = compute_dn4_eff(d_steady, t_steady, dw, lw, tau_mi1_ms=tau_mi1)
    assert np.allclose(eff_steady[100:], dw * 0.01, atol=1e-5)
    t4_steady = compute_tonic4_eff(t_steady, off_gain=off_g, tau_off_ms=tau_off)
    assert np.allclose(t4_steady, t_steady, atol=0.0)

    # Verify strict causality: prefix [0:T/2] produces identical output to prefix slice of full stream
    rng = np.random.default_rng(2026)
    d_rand = rng.standard_normal((80, 4)).astype(np.float32)
    t_rand = rng.random((80, 4)).astype(np.float32)
    eff_full = compute_dn4_eff(d_rand, t_rand, dw, lw, tau_mi1_ms=tau_mi1)
    eff_pref = compute_dn4_eff(d_rand[:40], t_rand[:40], dw, lw, tau_mi1_ms=tau_mi1)
    assert np.array_equal(eff_full[:40], eff_pref)
    t4_full = compute_tonic4_eff(t_rand, off_gain=off_g, tau_off_ms=tau_off)
    t4_pref = compute_tonic4_eff(t_rand[:40], off_gain=off_g, tau_off_ms=tau_off)
    assert np.array_equal(t4_full[:40], t4_pref)

    # Verify pool separation & Stage C schedule coverage
    pool_slugs = {s for s, _fn, _st in USER_POOL_MAPS}
    assert len(pool_slugs) == 7
    assert "unseen_human_pick" not in pool_slugs
    assert len(STAGE_A_SPECS) == 16

    anchor_set = set(ANCHOR_SPEEDS)
    c_specs = build_stage_c_arm_specs(STAGE_A_SPECS[:3])
    assert len(c_specs) == 16
    for arm in c_specs:
        assert arm["init_weights"] in ("lamina_goal", "naive")
        seen_pairs: set[tuple[int, float]] = set()
        for p in arm["schedule"]:
            assert len(p["speeds_per_map"]) == 7
            for mi, spd in enumerate(p["speeds_per_map"]):
                assert float(spd) in anchor_set
                assert float(spd) not in INTERP_SPEEDS
                seen_pairs.add((mi, float(spd)))
        assert len(seen_pairs) == 28

    expected_dirs = {
        20.0: STREAMS_S20_DIR,
        25.0: STREAMS_S25_DIR,
        28.0: STREAMS_S28_DIR,
        30.0: STREAMS_S30_DIR,
    }
    for slug, fname, _star in USER_POOL_MAPS:
        ch = parse_osu_4k(POOL_DIR / fname)
        for spd, cdir in expected_dirs.items():
            enc = load_cached_speed_stream(ch, slug, spd, streams_dir=cdir, verify_sha=True)
            assert enc["frames"] == len(enc["kc_l"]) == len(enc["tonic4"])

    for slug in INTERP_SLUGS:
        fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
        ch = parse_osu_4k(POOL_DIR / fname)
        for spd in INTERP_SPEEDS:
            enc = load_cached_speed_stream(ch, slug, spd, streams_dir=STREAMS_INTERP_DIR, verify_sha=True)
            assert enc["frames"] == len(enc["kc_l"]) == len(enc["tonic4"])

    ch_u = parse_osu_4k(UNSEEN_MAP_PATH)
    for spd in UNSEEN_SPEED_LADDER:
        cdir = STREAMS_S28_DIR if abs(spd - 28.0) < 1e-6 else STREAMS_INTERP_DIR
        enc_u = load_cached_speed_stream(ch_u, "unseen_human_pick", spd, streams_dir=cdir, verify_sha=True)
        assert enc_u["frames"] == len(enc_u["tonic4"])


def test_mi1_bandpass_19_gates_dn4_eff_tonic_and_cuda_parity():
    """Verify winning config + weights pass 19/19 gates, dn4_eff blank/stripe/ramp, tonic4, and CUDA parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    for k in (
        "dn4_w", "l1_w", "tau_mi1_ms", "off_gain", "tau_off_ms",
        "dn4_scales", "g_vis_dn_ns", "g_vpn_dn_drive_ns", "tau_vpn_ad_s",
        "dg_ahp_dn_ns", "g_lal_to_dn3_ns", "g_mbon32L_to_dn3_ns", "g_mbon35L_to_dn1_ns",
        "g_kc_mbon_exc_ns", "g_kcabp_ab_exc_ns",
    ):
        assert win_cfg[k] == MI1_BANDPASS_GOAL_CFG[k]

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    rep = verify_mi1_bandpass_gates_and_parity(
        conns=conns,
        fconn=fconn,
        init_state=win_state,
        cfg=win_cfg,
        pool_dir=POOL_DIR,
        streams_dir=STREAMS_S28_DIR,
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
    assert dg["blank_exact_zero"] is True
    assert dg["blank_presses"] == 0
    assert dg["steady_ge05s_presses"] == 0
    assert dg["ramp_ge05s_presses"] == 0

    tg = rep["tonic_gate"]
    assert tg["passed"] is True
    assert tg["omega_with_tonic"]["ln_hold_coverage"] > tg["omega_no_tonic"]["ln_hold_coverage"] + 0.05

    assert rep["parity_ok"] is True
    for slug in ("01_aiae_nm", "04_cc_omega"):
        assert rep["cuda_vs_cpu_parity"][slug]["abs_diff"] < 0.03


def test_archived_mi1_bandpass_study_mb_necessity_unseen_and_manc():
    """Verify archived artifacts, MB necessity controls, miss-rate & gap recovery, unseen & MANC 3D."""
    expected_files = {"README.md", "summary.json", "study.json", "mi1_bandpass_20_30_weights.npz"}
    actual_files = {p.name for p in OUT_DIR.iterdir()}
    assert actual_files == expected_files
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    assert summary["engine"] == "Level5V2CudaSRAM"
    assert summary["chunk_frames"] == 1000
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert len(summary["stage_c_arms"]) == 16
    assert len(summary["maps"]) == 7

    # Mandatory Mushroom Body necessity controls (Trained >> Naive & Trained >> MB-Ablated)
    mb = summary["mb_necessity_s28"]
    tr28, nv28, ab28 = mb["trained"], mb["naive"], mb["mb_ablated"]
    assert tr28["combined_lazer_acc"] - nv28["combined_lazer_acc"] >= 0.10
    assert nv28["miss_rate"] - tr28["miss_rate"] >= 0.12
    assert tr28["combined_lazer_acc"] - ab28["combined_lazer_acc"] >= 0.12
    assert ab28["miss_rate"] - tr28["miss_rate"] >= 0.14

    # Major breakthrough vs Phase 3 (`osu-lamina-miss-goal-001`)
    prior_lam = summary["prior_lamina_overall"]
    prior_lam_s28 = summary["prior_lamina_s28"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["miss_rate"] < prior_lam["miss_rate"] - 0.06
    assert win_ov["total_misses"] < prior_lam["total_misses"] - 4000
    assert win_ov["combined_lazer_acc"] > prior_lam["combined_lazer_acc"] + 0.03
    assert win_ov["exact_keys"] > prior_lam["exact_keys"] + 0.03
    assert win_ov["downs_per_note"] <= 1.55
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] >= 0.40
    assert win_ov["visual_off_lazer_acc"] < 0.015

    # S=28 beats Phase 3 S=28 strongly
    s28 = summary["winner_multispeed"]["per_speed"]["28"]
    assert s28["miss_rate"] < prior_lam_s28["miss_rate"] - 0.06
    assert s28["combined_lazer_acc"] > prior_lam_s28["combined_lazer_acc"] + 0.03

    # L2 (K / k3 / DN3) lane balance rescued (~80% vs ~55%)
    assert win_ov["per_lane_hit_rate"]["L2"] >= 0.78

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] >= 0.38
        assert pm["visual_off_lazer_acc"] < 0.015
        assert pm["downs_per_note"] <= 1.55

    # Blind interpolation S=22, 27
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]["post"]
            assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.25
            assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Untouched unseen_human_pick across S=20..30
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]["post"]
        assert row["trained"]["combined_lazer_acc"] > 0.65
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.30
        assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # MANC v1.2.3 3D MuJoCo replays (including 06_cc_insane S=28)
    assert len(MANC_GOAL_TARGETS) == 7
    for slug, spd in MANC_GOAL_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        assert ev["trained"]["combined_lazer_acc"] > ev["rotated"]["combined_lazer_acc"] + 0.18
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"] + 0.30
        assert ev["trained"]["peak_contact_n"] > 1.0
