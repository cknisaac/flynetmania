"""Tests for Champion Level 5 v2 7-Map Real `.osu` Pool Trainer at S=28 (`osu-user-pool-champion-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_mania_fly_arena import parse_osu_4k
from synapses.osu_user_pool_champion import (
    ARM_SPECS,
    LN_FOCUS_SLUGS,
    MANC_REPLAY_SLUGS,
    OUT_DIR,
    WEIGHTS_OUT_NPZ,
    build_champion_pool_cfg,
    load_cached_s28_stream,
    verify_champion_tonic_gates,
)
from synapses.osu_user_pool_trainer import (
    MULTISCALE_WEIGHTS_NPZ,
    POOL_DIR,
    SCROLL_SPEED,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


def test_cached_s28_streams_and_strict_unseen_separation():
    """Verify all 7 pool maps + unseen cached S=28 streams load with intact SHA256 and zero unseen leakage."""
    pool_slugs = {s for s, _fn, _st in USER_POOL_MAPS}
    assert len(pool_slugs) == 7
    assert "unseen_human_pick" not in pool_slugs
    assert set(LN_FOCUS_SLUGS).issubset(pool_slugs)
    assert set(MANC_REPLAY_SLUGS) == {"01_aiae_nm", "04_cc_omega", "05_fd_another"}

    for slug, fname, _star in USER_POOL_MAPS:
        ch = parse_osu_4k(POOL_DIR / fname)
        enc = load_cached_s28_stream(ch, f"{slug}_s28", streams_dir=STREAMS_S28_DIR, verify_sha=True)
        assert enc["frames"] == len(enc["kc_l"]) == len(enc["tonic4"])
        assert enc["tonic4"].shape[1] == 4

    ch_u = parse_osu_4k(UNSEEN_MAP_PATH)
    enc_u = load_cached_s28_stream(ch_u, "unseen_human_pick_s28", streams_dir=STREAMS_S28_DIR, verify_sha=True)
    assert enc_u["frames"] == len(enc_u["tonic4"])

    assert len(ARM_SPECS) == 4
    for arm in ARM_SPECS:
        for p in arm["schedule"]:
            if p.get("slugs"):
                assert set(p["slugs"]).issubset(pool_slugs)


def test_champion_v2_tonic4_zero_spontaneous_and_fast_cpu_parity():
    """Verify CHAMPION_V2_CFG + tonic4 gives 0 blank presses, bounded V, LN jump & fast CPU parity."""
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    cfg = build_champion_pool_cfg()
    st = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)
    ch_om = parse_osu_4k(POOL_DIR / "04_cc_omega.osu")
    enc_om = load_cached_s28_stream(ch_om, "04_cc_omega_s28", streams_dir=STREAMS_S28_DIR, verify_sha=False)

    gate = verify_champion_tonic_gates(
        connectomes=conns,
        fast_conn=fconn,
        init_state=st,
        cfg=cfg,
        omega_chart=ch_om,
        omega_enc=enc_om,
    )
    assert gate["passed"] is True
    assert gate["blank_presses"] == 0
    assert gate["stripe_ge05s_presses"] == 0
    assert E_K_MV <= gate["v_min_mv"] <= gate["v_max_mv"] <= E_EXC_MV
    assert gate["omega_with_tonic"]["ln_hold_coverage"] > gate["omega_no_tonic"]["ln_hold_coverage"] + 0.05
    assert gate["fast_vs_ref_acc_diff"] < 0.03


def test_archived_champion_pool_study_and_weights_roundtrip():
    """Verify `results/osu-user-pool-champion-001/` artifacts, weights round-trip, 7-map gains & MANC 3D."""
    summary_p = OUT_DIR / "summary.json"
    study_p = OUT_DIR / "study.json"
    readme_p = OUT_DIR / "README.md"
    assert summary_p.exists() and study_p.exists() and readme_p.exists() and WEIGHTS_OUT_NPZ.exists()
    assert WEIGHTS_OUT_NPZ.stat().st_size < 10 * 1024 * 1024
    assert len(list(OUT_DIR.glob("*.npy"))) == 0

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=7201)
    assert len(st) == 27 and all(np.isfinite(arr).all() for arr in st)

    summary = json.loads(summary_p.read_text(encoding="utf8"))
    assert summary["scroll_speed"] == SCROLL_SPEED
    assert summary["engine"] == "run_v2_fast_cpu"
    assert summary["kc_substeps_per_ms"] == 1
    assert summary["champion_tonic_gate"]["passed"] is True
    assert len(summary["arm_sweep"]) == 4
    assert len(summary["maps"]) == 7

    assert summary["pool_post_mean"]["combined_lazer_acc"] > summary["pool_pre_mean"]["combined_lazer_acc"]
    assert summary["pool_post_mean"]["combined_lazer_acc"] > summary["prior_pool_post_mean"]["combined_lazer_acc"]
    assert summary["pool_post_mean"]["ln_hold_coverage"] >= summary["pool_pre_mean"]["ln_hold_coverage"]

    for row in summary["maps"]:
        post = row["post"]
        assert post["trained"]["combined_lazer_acc"] > post["rotated"]["combined_lazer_acc"]
        assert post["visual_off"]["combined_lazer_acc"] < 0.02

    unseen = summary["unseen_control"]["post"]
    assert unseen["trained"]["combined_lazer_acc"] > unseen["rotated"]["combined_lazer_acc"]
    assert unseen["visual_off"]["combined_lazer_acc"] < 0.02

    for slug in MANC_REPLAY_SLUGS:
        ev = summary["manc_3d_replays"][slug]
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"]
        assert ev["trained"]["peak_contact_n"] > 0.0
