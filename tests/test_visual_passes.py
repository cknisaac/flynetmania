"""Tests for Visual -> MB Pass 1 (registration-002) and Pass 2 (visual-connectome-001)."""
import json
import os
from pathlib import Path
import numpy as np
import pytest

from vision.registration_pass import forward_mollweide, inverse_mollweide, main as reg_main
from vision.connectome_projection import main as conn_main

HAS_CACHE = bool(os.environ.get("VISUAL_KC_CACHE")) and Path(".cache/visual-002").exists()
HAS_VIS = Path("runs/visibility-001/manifest.json").exists()


def test_mollweide_spherical_inversion_interior():
    # Interior points away from the +/-180 deg seam should invert accurately.
    pts = np.array([[0.0, 0.0], [-0.5, 0.25], [0.75, -0.4], [-1.0, 0.1]])
    xyz = inverse_mollweide(pts)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.0, atol=1e-12)
    back = forward_mollweide(xyz)
    np.testing.assert_allclose(back, pts, atol=1e-9)


def test_archived_visual_passes_present():
    reg = json.loads(Path("results/registration-002/summary.json").read_text())
    assert reg["any_localized"] is False
    assert reg["best"]["median_error"] > 1.0
    assert reg["best"]["p"] < 0.05

    conn = json.loads(Path("results/visual-connectome-001/summary.json").read_text())
    assert conn["coverage"]["vpns_with_1or2hop_exported"] >= 150
    for arm in ("connectome_2hop_unsigned", "connectome_2hop_signed"):
        ev = conn["scores"]["native_matched"][arm]
        assert ev["sensory_pass"] is True
        assert ev["position"] >= 0.70
        assert ev["direction"] >= 0.70
        assert ev["speed"] >= 0.70


@pytest.mark.skipif(not HAS_CACHE, reason="Requires VISUAL_KC_CACHE")
def test_registration_pass_verify():
    out = reg_main(verify=True)
    assert out["any_localized"] is False


@pytest.mark.skipif(not (HAS_CACHE and HAS_VIS), reason="Requires VISUAL_KC_CACHE and runs/visibility-001")
def test_connectome_projection_verify():
    out = conn_main(verify=True)
    assert out["native_connectome_pass"]["connectome_2hop_unsigned"] is True
    assert out["native_connectome_pass"]["connectome_2hop_signed"] is True
