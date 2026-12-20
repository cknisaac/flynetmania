"""Tests for Phase 3 Multi-Scroll-Speed (`S = 20-30`) Precision & Anti-Spam Push (`osu-precision-push-001`)."""
from __future__ import annotations

import json

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_mania_fly_arena import parse_osu_4k
from synapses.osu_miss_reduction import verify_miss_reduced_gates_and_parity
from synapses.osu_precision_push import (
    ANCHOR_SPEEDS,
    ARM_SPECS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    MANC_MULTISPEED_TARGETS,
    OUT_DIR,
    PREC_CFG_SPECS,
    STREAMS_INTERP_DIR,
    STREAMS_S20_DIR,
    STREAMS_S25_DIR,
    STREAMS_S30_DIR,
    UNSEEN_SPEED_LADDER,
    WEIGHTS_OUT_NPZ,
    build_precision_cfg,
    compute_precision_diagnostics,
    load_cached_speed_stream,
    speed_tag,
)
from synapses.osu_user_pool_trainer import (
    POOL_DIR,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


def test_precision_manifest_and_strict_unseen_separation():
    """Verify all 16 arms, 8 precision configs, cached S=20..30 streams, and strict unseen separation."""
    pool_slugs = {s for s, _fn, _st in USER_POOL_MAPS}
    assert len(pool_slugs) == 7
    assert "unseen_human_pick" not in pool_slugs
    assert len(PREC_CFG_SPECS) == 8
    assert len(ARM_SPECS) == 16

    anchor_set = set(ANCHOR_SPEEDS)
    for arm in ARM_SPECS:
        assert arm["cfg_name"] in PREC_CFG_SPECS
        assert arm["init_weights"] in ("multispeed", "multiscale")
        cfg = build_precision_cfg(**arm["cfg_overrides"])
        assert cfg["ref_steps"] == 10
        assert len(cfg["dn4_scales"]) == 4
        seen_pairs: set[tuple[int, float]] = set()
        for p in arm["schedule"]:
            assert len(p["speeds_per_map"]) == 7
            for mi, spd in enumerate(p["speeds_per_map"]):
                assert float(spd) in anchor_set
                assert float(spd) not in INTERP_SPEEDS
                seen_pairs.add((mi, float(spd)))
        assert len(seen_pairs) == 28, f"{arm['name']} must train all 7 maps x 4 anchor speeds"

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


def test_precision_diagnostics_helper():
    """Verify `compute_precision_diagnostics` decomposes exact hits, double-taps, and timing stats."""
    ch = parse_osu_4k(POOL_DIR / "01_aiae_nm.osu")
    downs = [[] for _ in range(4)]
    for n in ch.notes:
        downs[n.key].append(int(round(n.start_ms)) + 1000)
    # Inject 1 extra double-tap (+45 ms) on key 0's first note
    if len(downs[0]) > 0:
        downs[0].insert(1, downs[0][0] + 45)
    diag = compute_precision_diagnostics(
        ch, [np.asarray(d, dtype=np.int64) for d in downs], lead_in_ms=1000, scroll_speed=28.0
    )
    assert diag["mean_dt_ms"] == 0.0
    assert diag["std_dt_ms"] == 0.0
    assert diag["press_cats"]["matched"] == len(ch.notes)
    assert diag["press_cats"]["double_tap_same_note"] >= 1
    assert diag["ek_break"]["exact"] >= len(set(int(round(n.start_ms)) for n in ch.notes)) - 1


def test_precision_winning_cfg_19_gates_tonic_and_cuda_parity():
    """Verify winning precision config + weights pass 19/19 gates, tonic4 gate, and CUDA-vs-CPU parity."""
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf8"))
    win_cfg = dict(summary["winning_cfg"])
    win_state = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)

    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    rep = verify_miss_reduced_gates_and_parity(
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

    tg = rep["tonic_gate"]
    assert tg["passed"] is True
    assert tg["omega_with_tonic"]["ln_hold_coverage"] > tg["omega_no_tonic"]["ln_hold_coverage"] + 0.05

    assert rep["parity_ok"] is True
    for slug in ("01_aiae_nm", "04_cc_omega"):
        assert rep["cuda_vs_cpu_parity"][slug]["abs_diff"] < 0.03


def test_archived_precision_push_study_weights_interp_unseen_and_manc():
    """Verify `results/osu-precision-push-001/` artifacts, precision gains, interp, unseen & MANC 3D."""
    summary_p = OUT_DIR / "summary.json"
    study_p = OUT_DIR / "study.json"
    readme_p = OUT_DIR / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and WEIGHTS_OUT_NPZ.exists()
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024
    assert len(list(OUT_DIR.glob("*.npy"))) == 0

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["engine"] == "Level5V2CudaSRAM"
    assert summary["batch_arms"] == 16
    assert summary["max_chunk_replay_s"] < 0.5
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert len(summary["arm_sweep"]) == 16
    assert len(summary["maps"]) == 7

    base_ov = summary["baseline_multispeed"]["overall"]
    win_ov = summary["winner_multispeed"]["overall"]
    assert win_ov["combined_lazer_acc"] >= 0.42
    assert win_ov["exact_keys"] > base_ov["exact_keys"]
    assert win_ov["downs_per_note"] < base_ov["downs_per_note"]
    assert win_ov["excess_per_note"] < base_ov["excess_per_note"]
    assert abs(win_ov["mean_dt_ms"]) < abs(base_ov["mean_dt_ms"])
    assert win_ov["downs_per_note"] <= 2.0
    assert win_ov["miss_rate"] <= 0.40
    assert win_ov["combined_lazer_acc"] - win_ov["rotated_lazer_acc"] > 0.08
    assert win_ov["visual_off_lazer_acc"] < 0.02

    for sk in ("20", "25", "28", "30"):
        pm = summary["winner_multispeed"]["per_speed"][sk]
        assert pm["combined_lazer_acc"] - pm["rotated_lazer_acc"] > 0.08
        assert pm["visual_off_lazer_acc"] < 0.02

    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            sk = f"{int(round(spd))}"
            post = summary["interp_controls"][slug][sk]["post"]
            assert post["trained"]["combined_lazer_acc"] > post["rotated"]["combined_lazer_acc"] + 0.05
            assert post["visual_off"]["combined_lazer_acc"] < 0.02

    for spd in UNSEEN_SPEED_LADDER:
        sk = f"{int(round(spd))}"
        post = summary["unseen_speed_ladder"][sk]["post"]
        assert post["trained"]["combined_lazer_acc"] > post["rotated"]["combined_lazer_acc"]
        assert post["visual_off"]["combined_lazer_acc"] < 0.02

    for slug, spd in MANC_MULTISPEED_TARGETS:
        ev = summary["manc_3d_replays"][speed_tag(slug, spd)]
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"]
        assert ev["trained"]["peak_contact_n"] > 0.0
