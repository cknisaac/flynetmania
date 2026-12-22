import numpy as np
import pytest

from synapses.osu_mania_fly_arena import OsuChart, OsuNote, render_osu_4k_movie
from synapses.wave2_replay import load_replay, save_replay, render_compact_movie
from synapses.wave2_replay import _timeline
from synapses.osu_mania_fly_arena import JUDGMENT_NAMES, score_osu_4k


def test_replay_roundtrip(tmp_path):
    notes = (OsuNote(0, 2, 1000, 1000, False), OsuNote(1, 0, 1500, 1800, True))
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2200)
    bank, ids, _, _, lead = render_osu_4k_movie(chart, 28)
    compact, compact_ids, compact_lead = render_compact_movie(chart)
    assert compact_lead == lead
    np.testing.assert_array_equal(compact_ids, ids)
    sample = np.unique(np.linspace(0, len(ids) - 1, 16, dtype=int))
    np.testing.assert_array_equal(compact[compact_ids[sample]], bank[ids[sample]])
    downs = [np.array([1500.0]), np.array([]), np.array([1000.0]), np.array([])]
    ups = [np.array([1800.0]), np.array([]), np.array([1040.0]), np.array([])]
    score = save_replay(tmp_path, chart, lead, len(ids), downs, ups, {"stage": "test"})
    assert score["misses"] == 0
    rb, ri, rd, ru = load_replay(tmp_path)
    np.testing.assert_array_equal(bank[ids[:5]], rb[ri[:5]])
    np.testing.assert_array_equal(rd[0], downs[0])
    with pytest.raises(FileExistsError):
        save_replay(tmp_path, chart, lead, len(ids), downs, ups, {})


def test_timeline_matches_scorer_with_jacks_and_missed_hold():
    notes = (OsuNote(0, 2, 1000, 1000, False),
             OsuNote(0, 2, 1080, 1080, False),
             OsuNote(1, 0, 1500, 1800, True))
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2200)
    downs = [[], [], [1060.0], []]
    ups = [[], [], [1100.0], []]
    rows = _timeline(chart, downs, ups, 0)
    counts = [0] * 6
    for row in rows:
        counts[JUDGMENT_NAMES.index(row["judgment"])] += 1
        if row["is_ln"]:
            counts[JUDGMENT_NAMES.index(row["tail_judgment"])] += 1
    assert counts == score_osu_4k(chart, downs, ups)["judgment_counts"]
