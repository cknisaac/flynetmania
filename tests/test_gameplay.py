"""Synthetic actuator draws are fixtures only. No learning or closed test data."""
import numpy as np
import pytest

from behavior.core import judge, play
from behavior.records import replay_score
from behavior.lanes import movie
from behavior.screens import game

# Pinned mania difficulty endpoints in tenths of ms, interpolated 4/5
# from OD5 to OD10. Floor to ms and add half a millisecond.
LIMITS = [(mid + 4*hard)//50*100 + 50 for mid, hard in
          [(194,139), (490,340), (820,670), (1120,970), (1360,1210), (1730,1580)]]


def oracle(hundredths):
    return next((i for i, bound in enumerate(LIMITS) if abs(hundredths) <= bound), -1)


def drive(targets, downs, n=240):
    draws = np.ones(n)
    for t in downs:
        draws[(t-20)//5-1] = 0
    r = play(np.zeros((n, 1)), targets, task=2, draws=draws)
    np.testing.assert_array_equal(r["down"], downs)
    np.testing.assert_array_equal(r["up"], np.array(downs)+10)
    np.testing.assert_array_equal(r["judgments"], replay_score(np.array(downs), targets, [], 2))
    pulses = np.zeros(n)
    for t, result, _ in r["judgments"]:
        pulses[t//5-1] = [1, .8, .5, .2, .05, -1][result]
    np.testing.assert_array_equal(r["pulses"], pulses)
    return r["judgments"].tolist()


def test_od9_range_and_expiration():
    for d in range(-20000, 20001):
        assert judge(d/100) == oracle(d)
    for d in range(-200, 201, 5):
        result = oracle(100*d)
        expected = [625, 5, -1] if result < 0 or d >= 125 else [500+d, result, 500+d]
        assert drive([500], [500+d]) == [expected]


def test_nearest_supported_pair():
    assert drive([500,795], [625,795]) == [[625,5,-1], [795,0,795]]
    assert drive([500,795], [635,795]) == [[625,5,-1], [635,5,635]]
    with pytest.raises(ValueError):
        drive([500,790], [])


@pytest.mark.parametrize("t", [500.1, 499, 0, -5, np.nan, np.inf, 1205])
def test_bad_time(t):
    with pytest.raises(ValueError, match="grid"):
        drive([t], [])


def test_single_crossings():
    bank, ids, times, speeds = game(90001, "transfer")
    for t, speed in zip(times, speeds, strict=True):
        for f in (-1, 0, 1):
            line = bank[ids[t//5-1+f], :, 208]
            y = 272+round(f*int(speed)/200)
            np.testing.assert_array_equal(np.flatnonzero(line == 1), np.arange(y-17, y+17))


def test_four_lanes_from_pixels():
    bank, ids, targets = movie(90001, "chords")
    commands = [[] for _ in range(4)]
    # Detect centered white bars at independent lane centers in the tile bank.
    for lane, key in enumerate((2,0,3,1)):
        stripe = bank.tiles[:, :, 52] == 1
        centered = stripe[:,255:289].all(axis=1)
        frames = np.flatnonzero(centered[bank.index[ids, lane]])
        commands[key] = (frames+1)*5
        np.testing.assert_array_equal(commands[key], targets[key])
        assert drive(targets[key], commands[key], len(ids)) == [
            [t, 0, t] for t in commands[key]]
    _, counts = np.unique(np.concatenate(commands), return_counts=True)
    assert len(counts) == 200 and np.all(counts == 2)
