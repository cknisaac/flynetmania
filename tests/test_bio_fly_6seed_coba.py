"""Tests for the 6-seed OOS COBA + fixed global-DA study and live interactive demo."""
import json
from pathlib import Path

from synapses.bio_fly_6seed_coba import DEMO_JSON, OUT, verify_raw_306_vpn_spiking_seed7201
from vision.bilateral_cohort_streams import VPN_OUT
import pytest

HAS_VPN_STREAMS = (VPN_OUT / "7201_singles_vpn_l.npy").exists()


def test_bio_fly_6seed_archived_oos_generalization():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert summary["dev_seeds"] == [7201, 7202, 7203]
    assert summary["oos_seeds"] == [7301, 7302, 7303]
    assert len(summary["all_seeds"]) == 6
    assert study["name"] == "bio-fly-6seed-coba-001"

    # Direct raw 306-VPN spiking check on Seed 7201
    v306 = summary["raw_306_vpn_spiking_seed7201"]
    assert v306["n_vpn_total"] == 306
    assert v306["decode_bilateral_295"] >= 0.98

    # Engine 1: Spiking-VPN + COBA-2C generalizes cleanly to untouched OOS seeds (7301-7303) & all 6 seeds
    for bucket in ("dev_3seed", "oos_3seed", "all_6seed"):
        mc = summary[bucket]["coba_spiking_vpn"]
        assert mc["singles"]["trained"]["lazer_acc"] > 0.45
        assert mc["singles"]["trained"]["exact_keys"] > 8.0 * mc["singles"]["rotated"]["exact_keys"]
        assert mc["singles"]["visual_off"]["lazer_acc"] < 0.01
        assert mc["chords"]["trained"]["chord_exact_keys"] > 3.5 * mc["chords"]["rotated"]["chord_exact_keys"]
        assert mc["song"]["trained"]["lazer_acc"] > 0.40
        assert mc["song"]["trained"]["exact_keys"] > 4.5 * mc["song"]["rotated"]["exact_keys"]
        assert mc["song"]["visual_off"]["lazer_acc"] < 0.01

        # Engine 2: Fixed 1-channel global animal-level DA generalizes to untouched OOS seeds across singles, chords, song
        mg = summary[bucket]["global_da_fixed"]
        assert mg["singles"]["trained"]["lazer_acc"] > 2.5 * mg["singles"]["rotated"]["lazer_acc"]
        assert mg["singles"]["trained"]["exact_keys"] > 2.5 * mg["singles"]["rotated"]["exact_keys"]
        assert mg["singles"]["visual_off"]["lazer_acc"] < 0.01
        assert mg["chords_post"]["trained"]["chord_exact_keys"] > 1.5 * mg["chords_post"]["rotated"]["chord_exact_keys"]
        assert mg["song"]["trained"]["lazer_acc"] > mg["song"]["rotated"]["lazer_acc"]
        assert mg["song"]["trained"]["exact_keys"] > mg["song"]["rotated"]["exact_keys"]
        assert mg["song"]["visual_off"]["lazer_acc"] < 0.01

    # All 6 individual seeds beat rotated on song trained exact keys for BOTH engines
    for s in summary["all_seeds"]:
        for eng in ("coba_spiking_vpn", "global_da_fixed"):
            sg = summary["per_seed"][str(s)][eng]["song"]
            assert sg["trained"]["lazer_acc"] > sg["rotated"]["lazer_acc"]
            assert sg["trained"]["exact_keys"] > sg["rotated"]["exact_keys"]


def test_interactive_demo_assets():
    assert Path("demo.html").exists()
    assert DEMO_JSON.exists()
    data = json.loads(DEMO_JSON.read_text(encoding="utf8"))
    assert data["seed"] == 7201
    assert data["lane_names"] == ["J", "D", "K", "F"]
    assert len(data["dn_by_lane"]) == 4
    assert len(data["notes"]) == 212
    assert len(data["learned_lane_to_dn_matrix"]) == 4
    assert set(data["modes"].keys()) == {"initial", "coba_compartment_da", "global_da_fixed", "visual_off"}
    assert data["modes"]["coba_compartment_da"]["lazer_acc"] > 38.0
    assert data["modes"]["global_da_fixed"]["lazer_acc"] > 14.0
    assert data["modes"]["visual_off"]["lazer_acc"] < 1.0


@pytest.mark.skipif(not HAS_VPN_STREAMS, reason="Requires exported runs/bio-lanes-vpn-001 streams")
def test_raw_306_vpn_spiking_live():
    v = verify_raw_306_vpn_spiking_seed7201()
    assert v["n_vpn_total"] == 306
    assert v["decode_bilateral_295"] >= 0.98
