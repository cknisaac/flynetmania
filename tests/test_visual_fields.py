"""Standard library tests. Set VISUAL_KC_CACHE to include the pinned source audit."""
import os
import unittest
from pathlib import Path

from vision.visual_fields import (check_identity, hull_centroid, indexed, matrix,
                                  propagate, reconstruct, tables)


class VisualFields(unittest.TestCase):
    def test_exact_id_and_conflict(self):
        ids = ["720575940631706105", "720575940631706106"]
        rows = [dict(source=s, count="9") for s in ids]
        self.assertEqual(list(indexed(rows + rows, "source")), ids)
        with self.assertRaises(ValueError):
            indexed(rows + [dict(source=ids[0], count="8")], "source")

    def test_wrong_target_labels(self):
        data = {"Figure5_VPN_LVIN_KC_connectivity": [{"source": "1", "2": "5", "3": "0"}],
                "shape": [{"Presynaptic neuron": "1", "Postsynaptic neuron": "3",
                           "Presynaptic neuron type": "VPN"}]}
        old = matrix(data["Figure5_VPN_LVIN_KC_connectivity"])
        with self.assertRaises(ValueError):
            check_identity(data, old, ["2", "3"], set())
        result = check_identity(data, {"1": {"3": 5}}, ["2", "3"], set())
        self.assertEqual(result["previous_matches"], 0)
        self.assertEqual(result["revised_matches"], 1)

    def test_hull_and_occluded_routes(self):
        self.assertEqual(hull_centroid([(0, 0), (0, 3), (3, 0), (1, 1)]), (1, 1))
        fields = {"A": {1, 2}, "B": {2, 3}}
        relays = {"B": {"R": 6}, "missing": {"S": 9}}
        final = {"A": {"X": 7}, "R": {"X": 5}, "S": {"Y": 9}}
        paths = propagate(fields, relays, final, ["X", "Y"])
        self.assertEqual(paths["X"], {"direct": {1, 2}, "via": {2, 3}})
        self.assertEqual(paths["Y"], {"direct": set(), "via": set()})

    @unittest.skipUnless(os.getenv("VISUAL_KC_CACHE"), "needs anatomical source cache")
    def test_all_directions_against_source_edges(self):
        cache = Path(os.environ["VISUAL_KC_CACHE"])
        report, axes, fields, paths = reconstruct(cache)
        data = tables(cache, False)
        self.assertEqual(report["identity"]["revised_matches"], 521)
        self.assertEqual(report["coverage"]["original"]["contacts"], 7334)
        self.assertEqual(report["coverage"]["native"]["contacts"], 10836)
        self.assertEqual(report["geometry"]["compared"], 155)
        self.assertLess(report["geometry"]["max_center_error"], 1e-10)
        self.assertEqual((len(axes), len(fields), len(paths)), (776, 224, 147))
        self.assertEqual(len(report["silent"]), 3)
        # Independent forward spot propagation directly through the source CSVs.
        relay = matrix(data["SourceData_Figure3A"])
        final = matrix(data["revision"])
        for i in range(len(axes)):
            vpn = {s for s, field in fields.items() if i in field}
            lvin = {r for s in vpn for r in relay.get(s, {})}
            for route, sources in (("direct", vpn), ("via", lvin)):
                expected = {k for s in sources for k in final.get(s, {})}
                actual = {k for k, masks in paths.items() if i in masks[route]}
                self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()
