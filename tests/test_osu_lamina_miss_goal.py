"""Tests for Biological Lamina Miss-Rate & Accuracy Breakthrough (`osu-lamina-miss-goal-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_lamina_miss_goal import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    LAMINA_GOAL_CFG,
    MANC_GOAL_TARGETS,
    OUT_DIR,
    STAGE_A_SPECS,
    UNSEEN_SPEED_LADDER,
    WEIGHTS_OUT_NPZ,
    build_stage_c_arm_specs,
    compute_dn4_eff,
    verify_lamina_goal_gates_and_parity,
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


def test_lamina_dn4_eff_causality_zero_blank_and_strict_unseen_separation():
    """Verify causal pixels-only `dn4_eff`, zero blank output, and zero unseen/interp leakage."""
    z = np.zeros((100, 4), dtype=np.float32)
    eff_blank = compute_dn4_eff(z, z, float(LAMINA_GOAL_CFG["dn4_w"]), float(LAMINA_GOAL_CFG["l1_w"]))
    assert eff_blank.dtype == np.float32
    assert np.array_equal(eff_blank, z)

    # Steady uniform input -> constant dn4_eff across time (no drift)
    d_steady = np.full((100, 4), 0.01, dtype=np.float32)
    t_steady = np.full((100, 4), 0.35, dtype=np.float32)
    eff_steady = compute_dn4_eff(d_steady, t_steady, 0.35, 0.022)
    assert np.allclose(eff_steady, eff_steady[0:1], atol=0.0, rtol=0.0)

    # Verify causal point-wise formula (frame f depends only on frame f)
    rng = np.random.default_rng(1234)
    d_rand = rng.standard_normal((50, 4)).astype(np.float32)
    t_rand = rng.random((50, 4)).astype(np.float32)
    eff_full = compute_dn4_eff(d_rand, t_rand, 0.35, 0.022)
    eff_prefix = compute_dn4_eff(d_rand[:25], t_rand[:25], 0.35, 0.022)
    assert np.array_equal(eff_full[:25], eff_prefix)

    # Verify pool separation & Stage C schedule coverage
    pool_slugs = {s for s, _fn, _st in USER_POOL_MAPS}
    assert len(pool_slugs) == 7
    assert "unseen_human_pick" not in pool_slugs
    assert len(STAGE_A_SPECS) == 16

    anchor_set = set(ANCHOR_SPEEDS)
    c_specs = build_stage_c_arm_specs(STAGE_A_SPECS[:3])
    assert len(c_specs) == 16
    for arm in c_specs:
        assert arm["init_weights"] in ("multispeed", "naive")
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


def test_lamina_goal_19_gates_dn4_eff_tonic_and_cuda_parity():
    """Verify winning config + weights pass 19/19 gates, dn4_eff blank/stripe, tonic4, and CUDA parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    for k in ("dn4_w", "l1_w", "dn4_scales", "g_vis_dn_ns", "g_vpn_dn_drive_ns", "tau_vpn_ad_s", "dg_ahp_dn_ns"):
        assert win_cfg[k] == LAMINA_GOAL_CFG[k]

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    rep = verify_lamina_goal_gates_and_parity(
        conns=conns,
        fconn=fconn,
        init_state=win_state,
        cfg=win_cfg,
        dn4_w=float(win_cfg["dn4_w"]),
        l1_w=float(win_cfg["l1_w"]),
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


def test_archived_lamina_goal_study_mb_necessity_unseen_and_manc():
    """Verify archived artifacts, MB necessity controls, miss-rate breakthrough, unseen & MANC 3D."""
    expected_files = {"README.md", "summary.json", "study.json", "lamina_goal_20_30_weights.npz"}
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
    assert nv28["miss_rate"] - tr28["miss_rate"] >= 0.10
    assert tr28["combined_lazer_acc"] - ab28["combined_lazer_acc"] >= 0.12
    assert ab28["miss_rate"] - tr28["miss_rate"] >= 0.12

    # Breakthrough vs multispeed-001 & miss-reduction-001
    prior_ms = summary["prior_multispeed_overall"]
    prior_mr = summary["prior_miss_reduction_s28"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["miss_rate"] < prior_ms["miss_rate"] - 0.05
    assert win_ov["total_misses"] < prior_ms["total_misses"] - 3000
    assert win_ov["combined_lazer_acc"] > prior_ms["combined_lazer_acc"] + 0.15
    assert win_ov["exact_keys"] > prior_ms["exact_keys"] + 0.25
    assert win_ov["downs_per_note"] <= 1.65
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] > 0.20
    assert win_ov["visual_off_lazer_acc"] < 0.015

    # S=28 beats miss-reduction-001 S=28
    s28 = summary["winner_multispeed"]["per_speed"]["28"]
    assert s28["miss_rate"] < prior_mr["miss_rate"] - 0.04
    assert s28["combined_lazer_acc"] > prior_mr["combined_lazer_acc"] + 0.15

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] > 0.20
        assert pm["visual_off_lazer_acc"] < 0.015
        assert pm["downs_per_note"] <= 1.65

    # Blind interpolation S=22, 27
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            row = summary["interp_controls"][slug][sk]["post"]
            assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.20
            assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # Untouched unseen_human_pick across S=20..30
    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        row = summary["unseen_speed_ladder"][sk]["post"]
        assert row["trained"]["combined_lazer_acc"] > 0.65
        assert row["trained"]["combined_lazer_acc"] > row["rotated"]["combined_lazer_acc"] + 0.30
        assert row["visual_off"]["combined_lazer_acc"] < 0.015

    # MANC v1.2.3 3D MuJoCo replays
    for slug, spd in MANC_GOAL_TARGETS:
        key = speed_tag(slug, spd)
        ev = summary["manc_3d_replays"][key]
        assert ev["trained"]["combined_lazer_acc"] > ev["rotated"]["combined_lazer_acc"] + 0.20
        assert ev["trained"]["peak_contact_n"] > 1.0
