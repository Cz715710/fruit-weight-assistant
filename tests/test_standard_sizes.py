import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_sizes import choices, lookup


def coin():
    shape = [[round(100 + 50 * math.cos(i * math.pi / 12)),
              round(100 + 45 * math.sin(i * math.pi / 12))] for i in range(24)]
    return dict(id="ref-4", polygon=shape, measurement_line=[[50, 100], [150, 100]],
                object_family="round_object", object_box=[50, 55, 150, 145],
                parent_outline_status="bounded_candidate", part_kind="diameter",
                measurement_scope="whole")


class StandardSizesTests(unittest.TestCase):
    def test_lookup_needs_no_geometry_and_cannot_mutate_next_result(self):
        specs = lookup("cny1")
        self.assertEqual([s["length_mm"] for s in specs], [25.0, 22.25])
        for spec in specs + lookup("cny1j") + lookup("cny5j"):
            self.assertEqual(set(spec), {"code", "label", "name", "length_mm", "provider", "source_url"})
            self.assertIn(".pbc.gov.cn/", spec["source_url"])
            self.assertEqual(spec["provider"], "nominal_standard")
        specs[0]["length_mm"] = 1
        self.assertEqual(lookup("cny1_old")[0]["length_mm"], 25)
        self.assertEqual(choices("cny1", None), [])
        for unknown in ("", "coin", "1", "菊花一角", None, []):
            self.assertEqual(lookup(unknown), [])

    def test_explicit_denomination_on_detector_rim_without_parent_box(self):
        target = dict(coin(), measurement_scope="visible_outline", parent_outline_status="unverified")
        target.pop("object_box")
        rows = choices("cny1", target)
        self.assertEqual([s["length_mm"] for s in rows], [25.0, 22.25])
        self.assertEqual(choices("cny5j", target)[0]["length_mm"], 20.5)
        self.assertEqual(choices("cny1j", target)[0]["length_mm"], 19)
        rows[0]["measurement_line"][0][0] += 10
        self.assertEqual(rows[1]["measurement_line"], target["measurement_line"])
        self.assertNotIn("object_box", target)
        for edits in ({"part_kind": "edited_edge"}, {"object_family": "tray"},
                      {"measurement_line": [[100, 100], [150, 100]]},
                      {"measurement_line": [[54, 100], [146, 100]]},
                      {"measurement_line": [[100, 50], [100, 150]]},
                      {"object_box": [1, 1, 10, 10]},
                      {"polygon": target["polygon"][:-4]},
                      {"polygon": target["polygon"][:12]}, {"polygon": []}):
            with self.subTest(edits=edits):
                self.assertEqual(choices("cny1", dict(target, **edits)), [])
        self.assertEqual(choices("", target), [])
        self.assertEqual(choices("a4_long", target), [])

    def test_single_rim_outlier_is_not_mirrored_into_a_longer_diameter(self):
        target = coin()
        target["polygon"][3] = [140, 138]
        self.assertEqual(len(choices("cny1", target)), 2)
        # A second, opposite protrusion really does change the longest span.
        target["polygon"][15] = [60, 62]
        self.assertEqual(choices("cny1", target), [])

    def test_yuan_edition_and_jiao(self):
        target = coin()
        self.assertEqual([c["code"] for c in choices("cny1", target)], ["cny1_old", "cny1_new"])
        for code, size in (("cny1_old", 25), ("cny1_new", 22.25), ("cny5j", 20.5), ("cny1j", 19)):
            row, = choices(code, target)
            self.assertEqual(row["length_mm"], size)
            self.assertEqual(row["provider"], "nominal_standard")
            self.assertEqual(row["name"], row["label"])
            self.assertTrue(row["source_url"].startswith("https://"))
            self.assertEqual(row["reference_id"], target["id"])
            self.assertEqual(row["measurement_line"], target["measurement_line"])
        target["measurement_line"][0][0] = 99
        self.assertEqual(row["measurement_line"][0][0], 50)

    def test_reject_unverified_shape_or_span(self):
        target = coin()
        for edits in ({"measurement_scope": "part"}, {"parent_outline_status": "unverified"},
                      {"id": ""}, {"object_box": None}, {"polygon": None}, {"part_kind": "edited_edge"},
                      {"measurement_line": [[50, 102], [85, 102]]},
                      {"measurement_line": [[50, 110], [150, 110]]},
                      {"measurement_line": [[50, True], [150, 100]]},
                      {"measurement_line": [[50, 100], [float("nan"), 100]]},
                      {"polygon": [[50, 55], [150, 55], [150, 145], [50, 145]]}):
            with self.subTest(edits=edits):
                self.assertEqual(choices("cny1_old", dict(target, **edits)), [])
        for code in ("", "1元", "a4_long", "cny1x", None, []):
            self.assertEqual(choices(code, target), [])

    def test_rectangle_requires_correct_axis_and_endpoints(self):
        for code, w, h in (("a4", 297, 210), ("id1", 85.6, 53.98)):
            a, b, c, d = [10, 10], [10 + w, 10], [10 + w, 10 + h], [10, 10 + h]
            target = dict(coin(), object_box=a + c, polygon=[a, b, c, d],
                          object_family="rectangle", part_kind="visible_edge")
            for side, span, size in (("long", [b, a], w), ("short", [b, c], h)):
                row, = choices(code + "_" + side, dict(target, measurement_line=span))
                self.assertEqual(row["length_mm"], size)
            for invalid in ([a, c], [b, c], [a, [w / 2, 10]]):
                self.assertEqual(choices(code + "_long", dict(target, measurement_line=invalid)), [])


if __name__ == "__main__":
    unittest.main()
