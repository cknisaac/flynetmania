"""Tests for bilateral two-eye FlyVis-24 vision and per-DN direct visual drives."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vision.bilateral_connectome import (
    DN_ORDER,
    DN_SPECS,
    FLYVIS_UV,
    LANE_SEEDS,
    MBON_ORDER,
    OUT,
    PRIOR_LEFT_RUNS,
    RUN_OUT,
    build_bilateral_connectome,
    evaluate_4lane_decode,
    evaluate_dn4_diagnostics,
    evaluate_right_eye_probes,
    load_optic_columns,
    load_weights,
    map_pq_to_flyvis_index,
    run_all,
    verify_rendered_streams,
)
from behavior.lanes import PHASES, events


@pytest.fixture(scope="module")
def built_connectome():
    return build_bilateral_connectome()


def test_optic_column_counts_and_hex_isomorphism():
    col_pq, stats = load_optic_columns()
    assert stats["left_neurons"] == 22595
    assert stats["right_neurons"] == 22933
    assert stats["left_exact_hex_matches"] >= 690
    assert stats["right_exact_hex_matches"] >= 700
    assert len(col_pq) == 22595 + 22933

    # Exact hex isomorphism: (u, v) = (-q, q - p) inside radius 15.
    for p in range(-5, 6):
        for q in range(-5, 6):
            if abs(q - p) <= 15:
                idx = map_pq_to_flyvis_index(p, q)
                assert FLYVIS_UV[idx] == (-q, q - p)

    # Outer-rim coordinates snap cleanly to a valid receptor in [0, 720].
    for p, q in ((19, 17), (-19, -17), (-18, 17), (18, -17)):
        idx = map_pq_to_flyvis_index(p, q)
        assert 0 <= idx < 721


def test_right_eye_kc_connectome_and_probes(built_connectome):
    b = built_connectome
    assert b["types"].shape == (24,)
    assert b["kc_left_ids"].shape == (147,)
    assert b["kc_right_ids"].shape == (148,)
    assert b["kc_bilateral_ids"].shape == (295,)
    assert len(set(b["kc_right_ids"])) == 148

    # Pooling columns are L1-normalized (or all-zero for unmapped VPNs).
    pool = b["pooling_right"]
    assert pool.shape[0] == 721
    col_sums = pool.sum(axis=0)
    nz = col_sums > 0
    assert nz.sum() >= 240
    np.testing.assert_allclose(col_sums[nz], 1.0, atol=1e-12)

    # Channel weights are L2-normalized per nonzero VPN.
    ch_s = b["ch_right_signed"]
    assert ch_s.shape == (24, pool.shape[1])
    norms = np.linalg.norm(ch_s, axis=0)
    nz_ch = norms > 0
    assert nz_ch.sum() >= 180
    np.testing.assert_allclose(norms[nz_ch], 1.0, atol=1e-12)

    # Sensory probe pass (>= 70% on position, direction, speed).
    probe = evaluate_right_eye_probes(b)
    arm = probe["arms"]["direct_signed__kc_nt_signed"]
    assert arm["sensory_pass"] is True
    assert arm["position"] >= 0.80
    assert arm["direction"] >= 0.90
    assert arm["speed"] >= 0.90


def test_per_dn_direct_vpn_identities_and_nt_weights(built_connectome):
    b = built_connectome
    dn_stats = b["stats"]["dn_direct"]
    assert tuple(str(x) for x in b["dn_order"]) == DN_ORDER
    assert tuple(str(x) for x in b["dn_roots"]) == tuple(s[1] for s in DN_SPECS)

    expected_types = {
        "DNp42_L": {"LTe51", "MTe28", "LT67", "LC36"},
        "DNg13_L": {"LTe42b", "LT51"},
        "DNa03_R": {"LT51", "LC33", "LPT04_HST"},
        "DNa02_R": {"LC19", "LC33", "LT51", "LPT22", "LT82a"},
    }
    for dname, want in expected_types.items():
        assert set(dn_stats[dname]["vpn_types"]) == want

    # L1 norm of unsigned weights == 1.0 and signed weights have exact |w_signed| == w_unsigned.
    for w_s, w_u in (
        (b["dn_weights_left_signed"], b["dn_weights_left_unsigned"]),
        (b["dn_weights_right_signed"], b["dn_weights_right_unsigned"]),
    ):
        np.testing.assert_allclose(w_u.sum(axis=0), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.abs(w_s), w_u, atol=1e-12)

    # DNp42_L is 100% ACh (+1); DNa03_R and DNa02_R are predominantly inhibitory (Glut/GABA).
    assert dn_stats["DNp42_L"]["net_signed_ratio"] == pytest.approx(1.0)
    assert dn_stats["DNa03_R"]["net_signed_ratio"] < -0.5
    assert dn_stats["DNa02_R"]["net_signed_ratio"] < -0.5


def test_bilateral_kc_to_mbon_matrix_and_vnc_consistency(built_connectome):
    b = built_connectome
    k2m = b["kc_to_mbon"]
    assert k2m.shape == (8, 295)
    assert k2m.dtype == np.int32
    assert (k2m >= 0).all()
    assert tuple(str(x) for x in b["mbon_names"]) == MBON_ORDER

    # First 4 MBONs receive left KCg-d only; last 4 MBONs receive right KCg-d only.
    assert (k2m[:4, :147].sum(axis=1) > 0).all()
    assert int(k2m[:4, 147:].sum()) == 0
    assert int(k2m[4:, :147].sum()) == 0
    assert (k2m[4:, 147:].sum(axis=1) > 0).all()

    # Exact element-for-element consistency with prior left-only vnc-motor-001 matrix.
    vnc_npz = Path("results/vnc-motor-001/connectome_4dn.npz")
    if vnc_npz.exists():
        with np.load(vnc_npz) as v:
            np.testing.assert_array_equal(k2m[:4, :147], v["kc_to_mbon"])

    # Pooled MBON09_R equals primary + sister MBON09_R_b.
    assert b["kc_to_mbon_all9"].shape == (9, 295)
    np.testing.assert_array_equal(
        b["kc_to_mbon_pooled_mbon09"][7],
        b["kc_to_mbon_all9"][7] + b["kc_to_mbon_all9"][8],
    )


def test_dn4_diagnostics_strict_causality():
    rng = np.random.default_rng(1234)
    n = 600
    ev_list = [(200, (0,)), (300, (1,)), (400, (2,)), (500, (3,))]
    dn_a = rng.normal(0.0, 0.01, size=(n, 4)).astype(np.float32)
    dn_b = dn_a.copy()
    # Mutate strictly after frame 250 — must not alter lane-0 (frame 200) metrics!
    dn_b[250:] += 10.0

    # Compare lane-0 causal peak on [190..210] with same quiet mask by keeping quiet identical before 250.
    # Build two series whose quiet frames are strictly before 250 to test strict causality of the filter.
    ev_early = [(150, (0,)), (170, (1,)), (190, (2,)), (210, (3,))]
    rep_a = evaluate_dn4_diagnostics(dn_a[:240], ev_early)
    dn_c = dn_a[:240].copy()
    dn_c[225:] = 999.0
    rep_c = evaluate_dn4_diagnostics(dn_c, ev_early)
    for dname in DN_ORDER:
        assert rep_a[dname]["causal_neg_onset_peak_by_lane"] == rep_c[dname]["causal_neg_onset_peak_by_lane"]
        assert rep_a[dname]["causal_pos_onset_peak_by_lane"] == rep_c[dname]["causal_pos_onset_peak_by_lane"]


def test_archived_artifacts_and_streams_verify(built_connectome):
    weights_path = OUT / "weights_bilateral.npz"
    summary_path = OUT / "summary.json"
    readme_path = OUT / "README.md"
    assert weights_path.exists(), f"Missing {weights_path}"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert readme_path.exists(), f"Missing {readme_path}"

    # Verify all 15 rendered GPU streams (checksums, shapes, finiteness, prior-left pixel digest match).
    checked = verify_rendered_streams(out=RUN_OUT, prior_left=PRIOR_LEFT_RUNS)
    assert len(checked) == len(LANE_SEEDS) * len(PHASES) == 15

    # Verify archived weights match freshly built connectome exactly.
    saved = load_weights(weights_path)
    for key, value in built_connectome.items():
        if key == "stats":
            continue
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(saved[key], value, atol=1e-12, rtol=0.0)
        else:
            np.testing.assert_array_equal(saved[key], value)

    # Verify 4-lane decode on 7201_singles and full --verify end-to-end replay.
    summary = run_all(verify=True)
    dec = summary["singles_7201_decode"]
    assert dec["kc_left_147"]["hit_window_pm10"]["mean"] >= 0.95
    assert dec["kc_right_148"]["hit_window_pm10"]["mean"] >= 0.95
    assert dec["kc_bilateral_295"]["hit_window_pm10"]["mean"] >= 0.95

    archived = json.loads(summary_path.read_text(encoding="utf8"))
    assert archived == summary
