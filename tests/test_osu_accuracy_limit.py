"""Tests for Phase 6B Accuracy & `300+` Ceiling Polish (`osu-accuracy-limit-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_fast_trainer import (
    fast_asym_l3_sustain,
    fast_compute_dn4_eff,
    fast_mi1_on,
)
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_accuracy_limit import (
    ACCURACY_LIMIT_CFG,
    ACCURACY_MANC_TARGETS,
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    MISS_LOCK_MAX_RATE,
    OUT_DIR,
    PREC_U6_A,
    PREC_U6_B,
    PREC_W5_BRIDGE,
    PREC_W5_OD9,
    PREC_W5_TIGHT,
    STAGE_A_SPECS,
    UNSEEN_SPEED_LADDER,
    WEIGHTS_OUT_NPZ,
    build_stage_c_arm_specs,
    build_stage_d_arm_specs,
    verify_accuracy_limit_gates_and_parity,
)
from synapses.osu_mania_fly_arena import parse_osu_4k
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


def test_accuracy_limit_optics_causality_windows_and_schedules():
    """Verify strictly causal optics, OD9<=124.5ms precision windows, & Stage A/C/D schedules."""
    z = np.zeros((100, 4), dtype=np.float32)
    dw = float(ACCURACY_LIMIT_CFG["dn4_w"])
    lw = float(ACCURACY_LIMIT_CFG["l1_w"])
    tau_mi1 = float(ACCURACY_LIMIT_CFG["tau_mi1_ms"])
    tau_rise = float(ACCURACY_LIMIT_CFG["tau_rise_ms"])
    tau_fall = float(ACCURACY_LIMIT_CFG["tau_fall_ms"])
    off_g = float(ACCURACY_LIMIT_CFG["off_gain"])
    tau_off = float(ACCURACY_LIMIT_CFG["tau_off_ms"])

    assert np.array_equal(fast_mi1_on(z, tau_mi1_ms=tau_mi1), z)
    assert np.array_equal(fast_compute_dn4_eff(z, z, dw, lw, tau_mi1_ms=tau_mi1), z)
    assert np.array_equal(
        fast_asym_l3_sustain(
            z, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_g, tau_off_ms=tau_off
        ),
        z,
    )

    d_steady = np.full((200, 4), 0.01, dtype=np.float32)
    t_steady = np.full((200, 4), 0.35, dtype=np.float32)
    mi1_steady = fast_mi1_on(t_steady, tau_mi1_ms=tau_mi1)
    assert np.max(np.abs(mi1_steady[100:])) < 1e-4
    eff_steady = fast_compute_dn4_eff(d_steady, t_steady, dw, lw, tau_mi1_ms=tau_mi1)
    assert np.allclose(eff_steady[100:], dw * 0.01, atol=1e-5)
    t4_steady = fast_asym_l3_sustain(
        t_steady, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_g, tau_off_ms=tau_off
    )
    assert np.allclose(t4_steady[100:], 0.35, atol=1e-3)

    # Strict causality: prefix [0:T/2] identical to prefix slice of full stream
    rng = np.random.default_rng(2026)
    d_rand = rng.standard_normal((80, 4)).astype(np.float32)
    t_rand = rng.random((80, 4)).astype(np.float32)
    assert np.array_equal(
        fast_compute_dn4_eff(d_rand, t_rand, dw, lw, tau_mi1_ms=tau_mi1)[:40],
        fast_compute_dn4_eff(d_rand[:40], t_rand[:40], dw, lw, tau_mi1_ms=tau_mi1),
    )
    assert np.array_equal(
        fast_asym_l3_sustain(
            t_rand, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_g, tau_off_ms=tau_off
        )[:40],
        fast_asym_l3_sustain(
            t_rand[:40], tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_g, tau_off_ms=tau_off
        ),
    )

    # Strict OD9-bounded shaping windows (<= 124.5 ms) & precision utilities
    assert max(PREC_W5_BRIDGE) <= 124.5
    assert max(PREC_W5_OD9) <= 124.5
    assert max(PREC_W5_TIGHT) <= 124.5
    assert PREC_U6_A[0] > PREC_U6_A[1] > PREC_U6_A[2] > PREC_U6_A[3] > PREC_U6_A[4] > PREC_U6_A[5]
    assert PREC_U6_B[0] > PREC_U6_B[1] > PREC_U6_B[2] > PREC_U6_B[3] > PREC_U6_B[4] > PREC_U6_B[5]

    pool_slugs = {s for s, _fn, _st in USER_POOL_MAPS}
    assert len(pool_slugs) == 7
    assert "unseen_human_pick" not in pool_slugs
    assert len(STAGE_A_SPECS) == 32

    anchor_set = set(ANCHOR_SPEEDS)
    c_specs = build_stage_c_arm_specs(STAGE_A_SPECS[:4])
    assert len(c_specs) == 32
    for arm in c_specs:
        assert arm["init_weights"] in ("miss_limit", "naive")
        seen_pairs: set[tuple[int, float]] = set()
        for p in arm["schedule"]:
            assert max(p["windows_5"]) <= 124.5
            assert len(p["speeds_per_map"]) == 7
            for mi, spd in enumerate(p["speeds_per_map"]):
                assert float(spd) in anchor_set
                assert float(spd) not in INTERP_SPEEDS
                seen_pairs.add((mi, float(spd)))
        assert len(seen_pairs) == 28

    d_specs = build_stage_d_arm_specs(ACCURACY_LIMIT_CFG)
    assert len(d_specs) == 32
    for arm in d_specs:
        for p in arm["schedule"]:
            assert max(p["windows_5"]) <= 124.5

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


def test_accuracy_limit_19_gates_dn4_eff_asym_l3_tonic_and_parity():
    """Verify winning config + weights pass 19/19 gates, dn4_eff/asym_l3 blank/stripe/ramp, tonic4, & parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    for k in (
        "dn4_w", "l1_w", "tau_mi1_ms", "tau_rise_ms", "tau_fall_ms", "off_gain", "tau_off_ms",
        "dn4_scales", "g_vis_dn_ns", "g_vpn_dn_drive_ns", "tau_vpn_ad_s",
        "dg_vpn_sfa_ns", "dg_kc_sfa_ns", "dg_ahp_dn_ns", "g_lc10_dn_ns", "g_lc10_vnc_sustain",
        "tonic_hold_thresh", "g_mbon_base_ns", "g_bg_inh_ns", "g_kc_mbon_exc_ns", "g_kcabp_ab_exc_ns",
    ):
        assert win_cfg[k] == ACCURACY_LIMIT_CFG[k]

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    rep = verify_accuracy_limit_gates_and_parity(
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


def test_archived_accuracy_limit_study_mb_necessity_unseen_and_all7_manc():
    """Verify archived artifacts, MB necessity, Phase 6B Acc/300+/Exact gain over 6A, unseen & all-7 MANC 3D."""
    expected_files = {"README.md", "summary.json", "study.json", "accuracy_limit_20_30_weights.npz"}
    actual_files = {p.name for p in OUT_DIR.iterdir()}
    assert actual_files == expected_files
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    assert summary["engine"] == "Level5V2SharedStreamGPU"
    assert summary["chunk_frames"] == 1000
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert len(summary["stage_c_arms"]) == 32
    assert len(summary["maps"]) == 7

    # Mandatory Mushroom Body necessity controls (Trained >> Naive & Trained >> MB-Ablated)
    mb = summary["mb_necessity_s28"]
    tr28, nv28, ab28 = mb["trained"], mb["naive"], mb["mb_ablated"]
    assert tr28["combined_lazer_acc"] - nv28["combined_lazer_acc"] >= 0.10
    assert nv28["miss_rate"] - tr28["miss_rate"] >= 0.12
    assert tr28["combined_lazer_acc"] - ab28["combined_lazer_acc"] >= 0.12
    assert ab28["miss_rate"] - tr28["miss_rate"] >= 0.14

    # Improvement over Phase 6A (`osu-miss-limit-001`) + hard miss-lock & anti-spam guardrails
    prior_6a = summary["prior_miss_limit_overall"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["combined_lazer_acc"] > prior_6a["combined_lazer_acc"]
    assert win_ov["share_300_plus"] > prior_6a["share_300_plus"]
    assert win_ov["exact_keys"] > prior_6a["exact_keys"]
    assert win_ov["ln_hold_coverage"] > prior_6a["ln_hold_coverage"]
    assert win_ov["miss_rate"] <= MISS_LOCK_MAX_RATE
    assert win_ov["miss_rate"] <= prior_6a["miss_rate"]
    assert win_ov["downs_per_note"] <= 1.30
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] >= 0.52
    assert win_ov["visual_off_lazer_acc"] < 0.015

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] >= 0.45
        assert pm["visual_off_lazer_acc"] < 0.015
        assert pm["downs_per_note"] <= 1.35

    # Blind interpolation S=22, 27
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]["post"]
            assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.45
            assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Untouched unseen_human_pick across S=20..30
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]["post"]
        assert row["trained"]["combined_lazer_acc"] > 0.80
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.45
        assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Complete ALL-7-MAP MANC v1.2.3 3D MuJoCo replays (11 targets: 01_aiae_nm S=20,25,30 + all 7 maps at S=28 + 04 S=25)
    assert len(ACCURACY_MANC_TARGETS) == 11
    s28_manc_slugs = {s for s, spd in ACCURACY_MANC_TARGETS if abs(spd - 28.0) < 1e-6}
    assert len(s28_manc_slugs) == 7
    for slug, spd in ACCURACY_MANC_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        assert ev["trained"]["combined_lazer_acc"] > ev["rotated"]["combined_lazer_acc"] + 0.25
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"] + 0.35
        assert ev["trained"]["peak_contact_n"] > 1.0
