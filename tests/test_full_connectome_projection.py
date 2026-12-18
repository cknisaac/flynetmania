"""Tests for direct 1-hop full-FlyVis connectome projection and biological visual stream."""
import json
from pathlib import Path

import numpy as np
import pytest

from vision.biological_stream import (
    BiologicalVisualStream,
    CONNECTOME_V1,
    CONNECTOME_V2,
    load_connectome_bundle,
)
from vision.full_connectome_projection import (
    OUT,
    PROBE_CACHE,
    main as full_conn_main,
    nt_sign,
    signed_kc_weights,
    unit_cols,
)

HAS_CACHE = Path(".cache/visual-002/connections_princeton.csv.gz").exists()
HAS_PROBES = PROBE_CACHE.exists()


def test_unit_cols_normalization():
    raw = np.array([[3.0, 0.0, -4.0], [4.0, 0.0, 3.0]], dtype=float)
    normed = unit_cols(raw)
    np.testing.assert_allclose(np.linalg.norm(normed[:, 0]), 1.0, atol=1e-12)
    np.testing.assert_allclose(normed[:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(normed[:, 2]), 1.0, atol=1e-12)
    np.testing.assert_allclose(normed[:, 2], [-0.8, 0.6], atol=1e-12)


def test_nt_sign_handling():
    assert nt_sign("acetylcholine") == 1.0
    assert nt_sign("ACH") == 1.0
    assert nt_sign("gaba") == -1.0
    assert nt_sign("GABA") == -1.0
    assert nt_sign("glutamate") == -1.0
    assert nt_sign("GLUT") == -1.0
    assert nt_sign("") == 1.0
    assert nt_sign("dopamine") == 1.0

    # GABA-only mode leaves glutamate excitatory (+1.0)
    assert nt_sign("gaba", gaba_only=True) == -1.0
    assert nt_sign("glutamate", gaba_only=True) == 1.0
    assert nt_sign("acetylcholine", gaba_only=True) == 1.0


def test_signed_kc_weights_normalization_and_signs():
    contacts = np.array([
        [4.0, 0.0],
        [9.0, 0.0],
        [16.0, 0.0],
    ])
    signs = np.array([1.0, -1.0, 1.0])
    w = signed_kc_weights(contacts, signs)
    # sqrt(contacts) = [2, 3, 4], sum = 9
    expected_col0 = np.array([2.0, -3.0, 4.0]) / 9.0
    np.testing.assert_allclose(w[:, 0], expected_col0, atol=1e-12)
    np.testing.assert_allclose(np.abs(w[:, 0]).sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(w[:, 1], 0.0, atol=1e-12)


def test_biological_stream_shapes_and_causality():
    assert CONNECTOME_V2.exists(), "Expected results/visual-connectome-002/weights.npz"
    stream = BiologicalVisualStream.from_archives(
        prefer="visual-connectome-002",
        signed_flyvis=True,
        kc_sign_mode="nt",
        use_native_fields=HAS_CACHE,
        apply_adaptation=True,
    )
    assert stream.bundle.source_name == "visual-connectome-002"
    n_types = len(stream.bundle.types)
    assert n_types >= 20

    rng = np.random.default_rng(12345)
    t_steps = 80
    dev_a = rng.normal(0.0, 0.25, size=(t_steps, n_types, 721))
    dev_b = dev_a.copy()
    cutoff = 40
    dev_b[cutoff:] = rng.normal(0.5, 0.5, size=(t_steps - cutoff, n_types, 721))

    out_a = stream.project_deviations(dev_a, return_intermediates=True)
    out_b = stream.project_deviations(dev_b, return_intermediates=True)

    assert out_a["vpn"].shape == (t_steps, 250)
    assert out_a["drive"].shape == (t_steps, 79)
    assert out_a["kc"].shape == (t_steps, 147)
    assert np.isfinite(out_a["kc"]).all()
    assert (out_a["kc"] >= 0.0).all()

    # Strict causality: future perturbations at t >= cutoff must not alter t < cutoff.
    np.testing.assert_array_equal(out_a["kc"][:cutoff], out_b["kc"][:cutoff])
    np.testing.assert_array_equal(out_a["kc_rect"][:cutoff], out_b["kc_rect"][:cutoff])
    # Future frames should diverge.
    assert not np.allclose(out_a["kc"][cutoff:], out_b["kc"][cutoff:])

    # Shape / finite validation
    with pytest.raises(ValueError):
        stream.project_deviations(np.zeros((10, n_types + 1, 721)))
    bad = dev_a[:5].copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        stream.project_deviations(bad)


def test_biological_stream_v1_fallback_and_adaptation_suppression():
    assert CONNECTOME_V1.exists()
    bundle_v1 = load_connectome_bundle(
        prefer="visual-connectome-001",
        v2_path=Path("nonexistent_v2_weights.npz"),
        v1_path=CONNECTOME_V1,
        use_native_fields=False,
    )
    assert bundle_v1.source_name == "visual-connectome-001"
    assert len(bundle_v1.types) == 10
    assert bundle_v1.channel_weights.shape == (10, 250)

    stream = BiologicalVisualStream(bundle_v1, apply_adaptation=True)
    # Constant sustained stimulus should be strongly attenuated by causal APL + SFA.
    const_dev = np.full((200, 10, 721), 0.25, dtype=np.float64)
    out = stream.project_deviations(const_dev, return_intermediates=True)
    assert out["kc"].shape == (200, 147)
    assert out["kc"][-1].mean() < out["kc_rect"][-1].mean()


def test_archived_visual_connectome_002_gates():
    summary_path = OUT / "summary.json"
    study_path = OUT / "study.json"
    weights_path = OUT / "weights.npz"
    readme_path = OUT / "README.md"
    for p in (summary_path, study_path, weights_path, readme_path):
        assert p.exists(), f"Missing archived artifact: {p}"

    summary = json.loads(summary_path.read_text())
    cov = summary["coverage"]
    assert cov["resolved_in_v783"] == 240
    assert cov["direct_modeled_types"] == len(summary["types"])
    assert cov["direct_modeled_types"] >= 20
    assert cov["vpns_with_direct_modeled"] >= 150
    assert len(cov["gaba_sources"]) == 5
    assert cov["gaba_total_kc_contacts"] == 275

    for field_name in ("native_matched", "disk_matched"):
        for arm_name, ev in summary["scores"][field_name].items():
            assert ev["position"] >= 0.70, f"{field_name}/{arm_name} position={ev['position']}"
            assert ev["direction"] >= 0.70, f"{field_name}/{arm_name} direction={ev['direction']}"
            assert ev["speed"] >= 0.70, f"{field_name}/{arm_name} speed={ev['speed']}"
            assert ev["sensory_pass"] is True


@pytest.mark.skipif(
    not (HAS_CACHE and HAS_PROBES),
    reason="Requires .cache/visual-002 and cached full-type FlyVis probe matrix",
)
def test_full_connectome_projection_verify():
    out = full_conn_main(verify=True)
    assert all(out["native_pass"].values())
