"""Tests for unseen 3-seed bilateral cohort (7301-7303) & Seed 7201 VPN streams."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from behavior.lanes import PHASES
from vision.bilateral_cohort_streams import (
    BILATERAL_OUT,
    COHORT_SEEDS,
    LEFT_OUT,
    PRIOR_BILATERAL_7201,
    PRIOR_LEFT_7201,
    RECON_TOL,
    RESULTS_OUT,
    VPN_OUT,
    VPN_PHASES,
    VPN_SEED,
    build_vpn_connectome,
    check_vpn_kc_reconstruction,
    load_vpn_connectome,
    run_all,
    verify_bilateral_streams,
    verify_left_streams,
    verify_vpn_streams,
)


@pytest.fixture(scope="module")
def vpn_connectome():
    return build_vpn_connectome()


def test_vpn_connectome_matrices_and_identities(vpn_connectome):
    vc = vpn_connectome
    w_l = vc["W_vpn_kc_l"]
    w_r = vc["W_vpn_kc_r"]
    assert w_l.shape == (117, 147)
    assert w_r.shape == (189, 148)
    assert vc["vpn_ids_l"].shape == (117,)
    assert vc["vpn_ids_r"].shape == (189,)
    assert vc["kc_ids_l"].shape == (147,)
    assert vc["kc_ids_r"].shape == (148,)
    assert vc["kc_ids_bilateral"].shape == (295,)

    # NT-signed connectivity includes both excitatory (ACh) and inhibitory (GABA/Glut) entries.
    assert (w_l > 0).sum() > 0 and (w_l < 0).sum() > 0
    assert (w_r > 0).sum() > 0 and (w_r < 0).sum() > 0

    # Exact algebraic decomposition W = (direct + relay) @ kc_weights.
    np.testing.assert_allclose(
        w_l,
        (vc["direct_l"] + vc["relay_l"]) @ vc["kc_weights_l"],
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        w_r,
        (vc["direct_r"] + vc["relay_r"]) @ vc["kc_weights_r"],
        atol=1e-12,
        rtol=0.0,
    )

    # Archived vpn_connectome.npz matches freshly built arrays identically.
    conn_path = VPN_OUT / "vpn_connectome.npz"
    assert conn_path.exists(), f"Missing {conn_path}"
    saved = load_vpn_connectome(conn_path)
    for key, value in vc.items():
        if key == "stats":
            continue
        assert key in saved, f"Missing key {key} in {conn_path}"
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(saved[key], value, atol=1e-12, rtol=0.0)
        else:
            np.testing.assert_array_equal(saved[key], value)


def test_cohort_left_streams_schema_and_checksums():
    checked = verify_left_streams(out=LEFT_OUT, seeds=COHORT_SEEDS, phases=PHASES)
    assert len(checked) == len(COHORT_SEEDS) * len(PHASES) == 15

    # Exact JSON manifest key schema match against runs/bio-lanes-001/.
    ref_keys = set(
        json.loads((PRIOR_LEFT_7201 / "7201_singles.json").read_text(encoding="utf8")).keys()
    )
    for seed in COHORT_SEEDS:
        for phase in PHASES:
            meta = json.loads((LEFT_OUT / f"{seed}_{phase}.json").read_text(encoding="utf8"))
            assert set(meta.keys()) == ref_keys
            assert set(meta["files"].keys()) == {"kc", "dn", "whole"}


def test_cohort_bilateral_streams_schema_checksums_and_pixel_match():
    checked = verify_bilateral_streams(
        out=BILATERAL_OUT,
        prior_left=LEFT_OUT,
        seeds=COHORT_SEEDS,
        phases=PHASES,
    )
    assert len(checked) == len(COHORT_SEEDS) * len(PHASES) == 15

    # Exact JSON manifest key schema match against runs/bio-lanes-bilateral-001/.
    ref_keys = set(
        json.loads(
            (PRIOR_BILATERAL_7201 / "7201_singles.json").read_text(encoding="utf8")
        ).keys()
    )
    for seed in COHORT_SEEDS:
        for phase in PHASES:
            meta = json.loads(
                (BILATERAL_OUT / f"{seed}_{phase}.json").read_text(encoding="utf8")
            )
            assert set(meta.keys()) == ref_keys
            assert set(meta["files"].keys()) == {"kc_right", "dn4"}


def test_vpn_streams_exact_algebraic_reconstruction(vpn_connectome):
    report = verify_vpn_streams(
        vpn_connectome,
        out=VPN_OUT,
        seed=VPN_SEED,
        phases=VPN_PHASES,
        prior_left=PRIOR_LEFT_7201,
        prior_bilateral=PRIOR_BILATERAL_7201,
        tol=RECON_TOL,
    )
    assert len(report["streams"]) == len(VPN_PHASES) == 3

    for phase in VPN_PHASES:
        entry = report["streams"][f"{VPN_SEED}_{phase}"]
        assert entry["reconstruction_left"]["max_abs_err_f64"] < RECON_TOL
        assert entry["reconstruction_left"]["max_abs_err_f32"] < RECON_TOL
        assert entry["reconstruction_right"]["max_abs_err_f64"] < RECON_TOL
        assert entry["reconstruction_right"]["max_abs_err_f32"] < RECON_TOL

    # Guardrail: perturbation > tol must fail reconstruction verification.
    rng = np.random.default_rng(7)
    vpn = rng.uniform(0.0, 0.2, size=(16, 8)).astype(np.float32)
    w = rng.normal(0.0, 0.3, size=(8, 5)).astype(np.float64)
    kc = np.maximum(vpn.astype(np.float64) @ w, 0.0).astype(np.float32)
    ok = check_vpn_kc_reconstruction(vpn, w, kc, tol=1e-4)
    assert ok["passed"] is True
    kc_bad = kc.copy()
    kc_bad[0, 0] += 5e-4
    with pytest.raises(ValueError, match="exceeded tol"):
        check_vpn_kc_reconstruction(vpn, w, kc_bad, tol=1e-4)


def test_unseen_cohort_4lane_decode_and_verify_replay():
    summary_path = RESULTS_OUT / "summary.json"
    readme_path = RESULTS_OUT / "README.md"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert readme_path.exists(), f"Missing {readme_path}"

    summary = run_all(verify=True)
    for seed in COHORT_SEEDS:
        dec = summary["singles_decode"][f"{seed}_singles"]
        assert dec["kc_left_147"]["hit_window_pm10"]["mean"] >= 0.95
        assert dec["kc_right_148"]["hit_window_pm10"]["mean"] >= 0.95
        assert dec["kc_bilateral_295"]["hit_window_pm10"]["mean"] >= 0.95

    archived = json.loads(summary_path.read_text(encoding="utf8"))
    assert archived == summary
