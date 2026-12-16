import numpy as np
from behavior.lanes import SEEDS, PHASES, KEYS, PRACTICE, SONG, events, movie


def test_every_chart_respects_motor_and_score_separation():
    assert not set(PRACTICE)&set(SONG)
    for seed in SEEDS:
        for phase in PHASES:
            timeline,n = events(seed,phase)
            assert timeline[0][0]>=100 and timeline[-1][0]+50<n
            for i in range(4):
                hits = [t for t,lanes in timeline if i in lanes]
                assert min(np.diff(hits))>=100
                if phase=="singles_train":
                    assert len(hits)==1000
            if phase=="song":
                assert min(np.diff([t for t,_ in timeline]))==25
                assert sum(len(lanes) for _,lanes in timeline)==212


def test_screen_columns_and_concurrent_notes():
    for phase in ("singles","chords"):
        bank,ids,targets = movie(5201,phase)
        for t,lanes in events(5201,phase)[0][:12]:
            expected = np.full((416,416),.5,np.float32)
            expected[270:274] = .15
            for lane in lanes:
                expected[255:289,lane*104+12:lane*104+92] = 1
                assert (t+1)*5 in targets[KEYS[lane]]
            np.testing.assert_array_equal(bank[ids[t]],expected)
            np.testing.assert_array_equal(bank[ids[t]:ids[t]+1][0],expected)
        np.testing.assert_array_equal(bank[ids[0]][0],.5)
