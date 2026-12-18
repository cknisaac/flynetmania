"""Tests for the 4-lane full-spiking biological OD9 study (bio-lanes-001)."""
import json
from pathlib import Path
import pytest

from synapses.bio_lanes_streams import ROOT as STREAM_ROOT
from synapses.bio_lanes_study import OUT, run_study

HAS_LANE_STREAMS = (STREAM_ROOT / "7201_singles_train_kc.npy").exists()


def test_bio_lanes_archived_summary_and_video():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    study = json.loads((OUT / "study.json").read_text(encoding="utf8"))
    assert (OUT / "song_7201.mp4").exists()
    assert study["video"]["frames"] == 2400

    # Stage 9 singles: trained biological 4-key circuit clearly beats initial, rotated, and visual_off.
    ms = summary["means"]["singles"]
    assert ms["trained"]["lazer_acc"] > ms["initial"]["lazer_acc"]
    assert ms["trained"]["lazer_acc"] > ms["rotated"]["lazer_acc"]
    assert ms["trained"]["exact_keys"] > 3.0 * ms["rotated"]["exact_keys"]
    assert ms["trained"]["utility"] > ms["rotated"]["utility"]
    assert ms["visual_off"]["lazer_acc"] < 0.01

    # Stage 9 chords: trained beats initial, rotated, and visual_off on accuracy & exact chord keys.
    mc = summary["means"]["chords"]
    assert mc["trained"]["lazer_acc"] > mc["initial"]["lazer_acc"]
    assert mc["trained"]["lazer_acc"] > mc["rotated"]["lazer_acc"]
    assert mc["trained"]["chord_exact_keys"] > mc["rotated"]["chord_exact_keys"]
    assert mc["visual_off"]["lazer_acc"] < 0.01

    # Stage 10 song: visual_off collapses; honest check that inherited/trained beat initial.
    msg = summary["means"]["song"]
    assert msg["inherited"]["lazer_acc"] > msg["initial"]["lazer_acc"]
    assert msg["trained"]["lazer_acc"] > msg["initial"]["lazer_acc"]
    assert msg["visual_off"]["lazer_acc"] == 0.0


@pytest.mark.skipif(not HAS_LANE_STREAMS, reason="Requires rendered runs/bio-lanes-001 streams")
def test_bio_lanes_verify():
    out = run_study(verify=True)
    assert out["means"]["singles"]["trained"]["exact_keys"] > 0.20
