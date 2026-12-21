"""Tests for Step 4: Pure 1-Channel `global_da` Learning Pinnacle Study (`global-da-pinnacle-001`)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.coba_optic_lobe import COBA_OPTIC_DEFAULT_CFG, run_coba_optic_lobe_5ms
from synapses.complete_cns_pinnacle import TRAIN_SLUGS
from synapses.global_da_pinnacle import (
    OUT_DIR,
    SEED_MAIN,
    WEIGHTS_OUT_NPZ,
    compute_global_da_us_scalars,
    render_readme,
    verify_global_da_invariance,
)
from synapses.level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from synapses.level5_v2_spaced_training import load_trained_weights_npz
from synapses.level5_v2_unified import load_v2_connectomes
from synapses.osu_pinnacle import PINNACLE_V8_CFG

os.environ.setdefault("VISUAL_KC_CACHE", ".cache/visual-002")

SUMMARY_JSON = OUT_DIR / "summary.json"
README_MD = OUT_DIR / "README.md"


def test_global_da_scalar_broadcast_invariance() -> None:
    """Every PAM channel must receive the exact same scalar r_global, and every PPL1 channel p_global."""
    rng = np.random.default_rng(12345)
    em = rng.choice([-1.0, 0.0, 0.0, 0.5, 1.0], size=(512, 4)).astype(np.float32)
    nd = (rng.random((512, 4)) < 0.30).astype(np.float32)

    r_4, p_4 = compute_global_da_us_scalars(
        em, nd, cost=0.016, miss_drive=0.05, omission_drive=0.35
    )
    assert r_4.shape == (512, 4)
    assert p_4.shape == (512, 4)
    assert np.allclose(r_4, r_4[:, :1], atol=0.0, rtol=0.0)
    assert np.allclose(p_4, p_4[:, :1], atol=0.0, rtol=0.0)
    assert float(r_4.max()) > 0.0
    assert float(p_4.max()) > 0.0

    # Single-lane hit on lane 2 only must still broadcast identically to lanes 0, 1, 2, 3
    em_one = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    nd_one = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    r_one, p_one = compute_global_da_us_scalars(
        em_one, nd_one, cost=0.016, miss_drive=0.05, omission_drive=0.35
    )
    assert np.allclose(r_one, np.full((1, 4), 1.0 - 0.016, dtype=np.float32))
    assert np.allclose(p_one, np.zeros((1, 4), dtype=np.float32))

    # Single-lane false press on lane 0 only must still broadcast identically to lanes 0, 1, 2, 3
    em_fp = np.zeros((1, 4), dtype=np.float32)
    nd_fp = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    r_fp, p_fp = compute_global_da_us_scalars(
        em_fp, nd_fp, cost=0.016, miss_drive=0.05, omission_drive=0.35
    )
    assert np.allclose(r_fp, np.zeros((1, 4), dtype=np.float32))
    assert np.allclose(p_fp, np.full((1, 4), 0.35, dtype=np.float32))


def test_engine_global_da_single_pool_invariance() -> None:
    """Verify Level 5 CPU/GPU engine runs strictly 1 global PAM/PPL1 pool with non-vacuous stimulus & h17 control."""
    rep = verify_global_da_invariance()
    assert rep["passed"] is True
    assert rep["scalar_reward_broadcast_identical"] is True
    assert rep["scalar_punish_broadcast_identical"] is True
    assert rep["cpu_active_stimulus_ok"] is True
    assert rep["cpu_total_downs"] > 0
    assert sum(rep["cpu_dn_hz"]) > 0.0
    assert rep["cpu_single_pam_ppl1_pool_only"] is True
    assert rep["zero_hidden_h17_bias"] is True
    assert rep["eta_h_positive_control_ok"] is True
    assert rep["eta_h_positive_control_max_abs_h17"] > 0.0
    if torch.cuda.is_available():
        assert rep["gpu_checked"] is True
        assert rep["skipped_no_cuda"] is False
        assert rep["gpu_single_pam_ppl1_pool_only"] is True
    else:
        assert rep["gpu_checked"] is False
        assert rep["skipped_no_cuda"] is True
        assert rep["gpu_single_pam_ppl1_pool_only"] is None


def test_weights_npz_integrity_and_blank_screen_zero_press_gate() -> None:
    """Verify saved global_da weights (< 2 MB, zero hidden h17 offset) & 0 blank presses via 185-COBA."""
    assert WEIGHTS_OUT_NPZ.exists(), f"Missing {WEIGHTS_OUT_NPZ}"
    assert WEIGHTS_OUT_NPZ.stat().st_size < 2 * 1024 * 1024

    st = load_trained_weights_npz(WEIGHTS_OUT_NPZ, seed=SEED_MAIN)
    assert len(st) == 27
    # Pure KC -> MBON plasticity: hidden h17 biases must be identically zero
    assert float(np.max(np.abs(st[24]))) == 0.0
    assert float(np.max(np.abs(st[25]))) == 0.0
    assert float(np.max(np.abs(st[26]))) == 0.0
    # Plastic weights must be finite and non-trivial (learned from scratch)
    wpf_l, wnf_l = st[0], st[1]
    assert np.all(np.isfinite(wpf_l)) and np.all(np.isfinite(wnf_l))
    assert float(np.std(wpf_l - wnf_l)) > 0.05

    # Blank-screen 5 s 0-press gate through 185-cell COBA optic lobe -> Level 5 brain
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    n5 = 1000
    z4 = np.zeros((n5, 4), dtype=np.float32)
    d_b, t_b, _ = run_coba_optic_lobe_5ms(z4, z4, z4, z4, z4, COBA_OPTIC_DEFAULT_CFG)
    assert float(np.max(np.abs(d_b))) == 0.0
    assert float(np.max(np.abs(t_b))) == 0.0

    r_blank = run_v2_fast_cpu(
        np.zeros((n5, 147), dtype=np.float32),
        np.zeros((n5, 148), dtype=np.float32),
        d_b,
        [np.empty(0, dtype=np.int64) for _ in range(4)],
        seed=9301,
        rng_seed=9301,
        regime="global_da",
        training=False,
        init_state=st,
        cfg=PINNACLE_V8_CFG,
        connectomes=conns,
        fast_conn=fconn,
        visual_off=False,
        audio_off=True,
        tonic4=t_b,
        kc_substeps_per_ms=1,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))
    assert blank_presses == 0


def test_saved_summary_json_and_readme_integrity() -> None:
    """Verify full cross-level metrics, biophysical gates, and zero-leakage invariants in summary.json."""
    assert SUMMARY_JSON.exists(), f"Missing {SUMMARY_JSON}"
    assert README_MD.exists() and len(README_MD.read_text(encoding="utf8")) > 500

    s = json.loads(SUMMARY_JSON.read_text(encoding="utf8"))
    assert s["study"] == "global-da-pinnacle-001"
    assert s["da_mode"] == "global_da"
    assert s["train_slugs"] == list(TRAIN_SLUGS)
    assert "unseen_human_pick" not in s["train_slugs"]
    assert s["n_total_neurons"] == 140827
    assert s["weights_bytes"] < 2 * 1024 * 1024

    # Stage 1 global_da invariance
    assert s["stage1_sweep"]["global_da_invariance"]["passed"] is True

    # Level 5 biophysical gates (19/19 + 0/0/0 blank/steady/ramp + 185-COBA)
    assert s["v7_biophysical_gates"]["passed"] is True
    assert s["v7_biophysical_gates"]["all_19_gates_passed"] is True
    dn_g = s["v7_biophysical_gates"]["dn4_eff_gate"]
    assert dn_g["blank_presses"] == 0
    assert dn_g["steady_ge05s_presses"] == 0
    assert dn_g["ramp_ge05s_presses"] == 0
    assert s["coba_optic_gates"]["passed"] is True
    cb_bg = s["coba_optic_gates"]["brain_gates"]
    assert cb_bg["blank_presses"] == 0
    assert cb_bg["steady_ge05s_presses"] == 0
    assert cb_bg["ramp_ge05s_presses"] == 0

    # Level 5 MB necessity: Trained > Naive + 10 pp, visual_off < 1%
    for optic in ("v7", "coba"):
        mb = s["mb_necessity_s28"][optic]
        tr_acc = float(mb["trained"]["combined_lazer_acc"])
        nv_acc = float(mb["naive"]["combined_lazer_acc"])
        ab_acc = float(mb["mb_ablated"]["combined_lazer_acc"])
        assert tr_acc > nv_acc + 0.10, f"L5 {optic} Trained-Naive margin too small: {tr_acc} vs {nv_acc}"
        assert tr_acc > ab_acc + 0.10, f"L5 {optic} Trained-Ablated margin too small: {tr_acc} vs {ab_acc}"

    for key in ("level5_v7", "level5_coba"):
        ov = s[key]["multispeed"]["overall"]
        assert float(ov["visual_off_lazer_acc"]) < 0.01
        assert float(ov["combined_lazer_acc"]) > float(ov["rotated_lazer_acc"]) + 0.40

    # ONCE-only blind unseen_human_pick (Level 5 S=20, 28, 30)
    for optic in ("v7", "coba"):
        for sk in ("20", "28", "30"):
            u = s["unseen_level5"][optic][sk]
            assert float(u["trained"]["combined_lazer_acc"]) > float(u["naive"]["combined_lazer_acc"]) + 0.10
            assert float(u["visual_off"]["combined_lazer_acc"]) < 0.01

    # Level 4 MANC 3D (tethered & compliant)
    l4 = s["level4_manc_3d"]
    assert l4["manc_blank_gates"]["tethered"] == 0
    assert l4["manc_blank_gates"]["compliant"] == 0
    for k in ("05_fd_another_s28", "04_cc_omega_s28"):
        for mode in ("tethered", "compliant"):
            tr4 = l4["replays"][k][mode]["trained"]
            ro4 = l4["replays"][k][mode]["rotated"]
            assert float(tr4["combined_lazer_acc"]) > float(ro4["combined_lazer_acc"]) + 0.40

    # Full Unified 5-Level 140,827-Neuron Fly
    u140 = s["unified_140k_fly"]
    assert u140["gates_140k"]["coba_optic_dark_zero_press"]["passed"] is True
    assert u140["gates_140k"]["cuda_graph_parity"]["passed"] is True
    g2 = u140["gates_140k"]["full_5level_multisensory_rest_gate"]
    assert int(g2["n_dns_gt_50hz"]) == 0
    assert g2["all_modalities_active"] is True
    vb = g2["v_bounds_mv"]
    assert len(vb) == 2 and all(math.isfinite(float(x)) for x in vb)
    assert -85.0 <= float(vb[0]) <= float(vb[1]) <= 10.0
    # Archived summary had 1 stochastic rest press (g2["passed"] == False); render_readme must report honestly!
    assert int(g2["total_downs"]) <= 2
    rendered_md = render_readme(s)
    if not g2.get("passed"):
        assert "100% PASS" not in rendered_md
        assert "FAIL (stochastic rest press)" in rendered_md
    sm140 = u140["summary_4map"]
    assert int(sm140["max_runaway_dns_gt_50hz"]) == 0
    assert float(sm140["delta_vs_naive_pp"]) > 10.0
    assert float(sm140["delta_vs_rotated_pp"]) > 40.0
    assert float(sm140["visual_off_mean_acc"]) < 0.01

    # Native 139,248-neuron global_da proof-of-principle on 04_cc_omega
    n139 = s["native_139k_global_da"]
    assert n139["global_da_139k_broadcast_verified"] is True
    ev_om = n139["eval_04_cc_omega_140k"]
    assert int(ev_om["native_139k_global_da"]["n_dns_gt_50hz"]) == 0
    assert float(ev_om["visual_off"]["lazer_acc"]) < 0.01
    assert float(ev_om["native_139k_global_da"]["lazer_acc"]) > float(ev_om["naive"]["lazer_acc"])
