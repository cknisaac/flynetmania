import numpy as np
from synapses.specificity import PHASES, analyze, compare


def test_two_sided_exact_test():
    for direction in [-1, 1]:
        stats = compare(np.repeat([0.0, direction], 5))
        assert (stats["allocations"], stats["extreme"]) == (252, 2)
        assert stats["leave_one_out"] == [direction] * 10
    assert compare(np.ones(10))["p"] == 1


def test_gaps_and_independent_groups():
    table = {}
    for (start, end), row, pair in zip(PHASES, [445, 446, 447], [(0, 0), (2, 2), (-1, 2)]):
        for j, (a, b) in enumerate(zip("BCDEFGHIJK", "CDEFGHIJKL")):
            v = pair[j // 5]
            table[b + str(row)] = v
            table[b + "451"] = v / 2
            for i in range(start, end + 1):
                table[a + str(i)] = v
            table[a + "102"] = table[a + "242"] = 999
    stats = analyze(table)
    assert stats["full_block_ratio"] == stats["published_ratio"]
    assert stats["published_ratio"]["means"] == [-.5, 1]
    assert stats["panel_B"]["change_from_da"]["difference"] == 3
