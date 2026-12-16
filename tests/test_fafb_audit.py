"""Small route controls for the release comparison."""
import unittest
from collections import Counter, defaultdict

from vision.fafb_audit import EXPORTED, MODELED, channel_coverage, supported_paths


class CrossRelease(unittest.TestCase):
    def test_type_match_does_not_cross_hemispheres_or_impute_unknown_cells(self):
        neurons = {"1": ("T4a", "left", "", ""), "2": ("T4a", "right", "", ""),
                   "3": ("Tm20", "left", "", "")}
        inputs = {"4": Counter({"1": 4, "2": 10, "3": 6, "9": 8})}
        stats, cells = channel_coverage(inputs, neurons, {"4"}, EXPORTED, 5)
        self.assertEqual(cells, set())
        self.assertEqual(stats["denominator"], 24)
        stats, cells = channel_coverage(inputs, neurons, {"4"}, MODELED, 5)
        self.assertEqual(cells, {"4"})
        self.assertEqual(stats["by_type"], {"Tm20": 6})

    def test_every_hop_and_both_datasets_required(self):
        rows = {"SourceData_Figure3A": [{"source": "1", "2": "8"}],
                "revision": [{"source": "1", "3": "9", "4": "0"},
                             {"source": "2", "3": "7", "4": "6"}]}
        incoming = defaultdict(Counter)
        incoming["2"]["1"] = 4
        incoming["3"]["1"] = 5
        incoming["3"]["2"] = 8
        incoming["4"]["2"] = 8
        incoming["4"]["1"] = 12
        args = rows, incoming, {"1"}, {"3", "4"}
        self.assertEqual(supported_paths(*args, 5), dict(direct=1, via=0, either=1))
        self.assertEqual(supported_paths(*args, 1), dict(direct=1, via=2, either=2))
        self.assertEqual(supported_paths(rows, incoming, {"1"}, {"3"}, 1),
                         dict(direct=1, via=1, either=1))
