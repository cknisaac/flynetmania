"""Tests for Phase 2 Miss-Rate Reduction on User's 7 Real `.osu` Maps at S=28 (`osu-miss-reduction-001`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from synapses.coba_spiking_vpn import E_EXC_MV, E_K_MV
from synapses.level5_v2_fast_engine import prepare_fast_connectomes
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_mania_fly_arena import parse_osu_4k
from synapses.osu_miss_reduction import (
    ARM_SPECS,
    HARD_AND_LN_SLUGS,
    MISS_REDUCED_CFG,
    OUT_DIR,
    WEIGHTS_OUT_NPZ,
    verify_miss_reduced_gates_and_parity,
)
from synapses.osu_user_pool_champion import (
    LN_FOCUS_SLUGS,
    MANC_REPLAY_SLUGS,
    load_cached_s28_stream,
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
    assert set(HARD_AND_LN_SLUGS).issubset(pool_slugs)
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

    assert len(ARM_SPECS) == 8
    for arm in ARM_SPECS:
        assert arm["init_weights"] in ("multiscale", "champion_pool")
        for p in arm["schedule"]:
            if p.get("slugs"):
                assert set(p["slugs"]).issubset(pool_slugs)


def test_miss_reduced_cfg_19_gates_tonic_and_cuda_parity():
    """Verify MISS_REDUCED_CFG passes 19/19 biophysical gates, tonic4 gate, and CUDA SRAM vs CPU parity."""
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    st = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)

    rep = verify_miss_reduced_gates_and_parity(
        conns=conns, fconn=fconn, init_state=st, cfg=MISS_REDUCED_CFG,
        pool_dir=POOL_DIR, streams_dir=STREAMS_S28_DIR,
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


def test_archived_miss_reduction_study_and_anti_spam_gains():
    """Verify `results/osu-miss-reduction-001/` artifacts, 19/19 gates, miss reduction & MANC 3D replays."""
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
    assert summary["engine"] == "Level5V2CudaSRAM"
    assert summary["max_chunk_replay_s"] < 0.5
    assert summary["biophysical_gates"]["passed"] is True
    assert summary["biophysical_gates"]["all_19_gates_passed"] is True
    assert len(summary["arm_sweep"]) == 8
    assert len(summary["maps"]) == 7

    base = summary["baseline_champion_mean"]
    post = summary["pool_post_mean"]
    assert post["combined_lazer_acc"] > summary["baseline_champion_reported"]["combined_lazer_acc"]
    assert post["combined_lazer_acc"] > base["combined_lazer_acc"]
    assert post["total_misses"] < summary["baseline_champion_reported"]["total_misses"]
    assert post["total_misses"] < base["total_misses"]
    assert post["ln_hold_coverage"] > base["ln_hold_coverage"]
    assert post["fast_lt220_hit_rate"] > base["fast_lt220_hit_rate"]
    assert post["per_lane_hit_rate"]["L1"] > base["per_lane_hit_rate"]["L1"] + 0.25
    assert post["per_lane_hit_rate"]["L2"] > base["per_lane_hit_rate"]["L2"] + 0.25
    assert post["downs_per_note"] <= 2.5
    assert post["excess_per_note"] <= 1.5
    assert post["combined_lazer_acc"] - post["rotated_lazer_acc"] > 0.08

    for row in summary["maps"]:
        post_r = row["post"]
        assert post_r["trained"]["combined_lazer_acc"] - post_r["rotated"]["combined_lazer_acc"] > 0.05
        assert post_r["visual_off"]["combined_lazer_acc"] < 0.02
        assert post_r["trained"]["downs_per_note"] <= 5.0

    unseen = summary["unseen_control"]["post"]
    assert unseen["trained"]["combined_lazer_acc"] > unseen["rotated"]["combined_lazer_acc"]
    assert unseen["visual_off"]["combined_lazer_acc"] < 0.02

    for slug in MANC_REPLAY_SLUGS:
        ev = summary["manc_3d_replays"][slug]
        assert ev["trained"]["exact_keys"] > ev["rotated"]["exact_keys"]
        assert ev["trained"]["peak_contact_n"] > 0.0
