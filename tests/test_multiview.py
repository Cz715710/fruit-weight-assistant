import copy
import math
import unittest

from multiview import associate


def view(fruits, scale=1.0, anchor=None):
    """Each test fruit has a physical horizontal center and two diameters in millimetres."""
    reference = {"reference_id": "card", "scale_mm_per_px": scale}
    if anchor is not None:
        reference["measurement_line"] = [[anchor / scale, 0], [(anchor + 85) / scale, 0]]
    items = []
    for identifier, center, width, height in fruits:
        cx = center / scale
        a, b = width / (2 * scale), height / (2 * scale)
        mask = [[cx + a * math.cos(i * math.pi / 8), 100 + b * math.sin(i * math.pi / 8)]
                for i in range(16)]
        items.append({"instance_id": identifier, "mask": mask, "label": "apple", "occluded": False,
                      "metrics": {"centroid": [cx, 100], "major_diameter_px": 2 * max(a, b),
                                  "minor_diameter_px": 2 * min(a, b)}})
    return {"reference": reference, "instances": items}


class MultiviewTests(unittest.TestCase):
    def test_matches_geometry_across_camera_scale_and_reset_ids(self):
        first = view([("i1", 50, 49, 46), ("i2", 180, 85, 80)], scale=0.35, anchor=5)
        other = view([("i1", 200, 83, 65), ("i2", 70, 48, 43)], scale=0.7, anchor=25)
        snapshot = copy.deepcopy(other)
        result = associate(first, other)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["pairs"], [{"base_id": "i1", "view_id": "i2"},
                                           {"base_id": "i2", "view_id": "i1"}])
        self.assertEqual(other, snapshot)

    def test_close_shapes_need_a_complete_bijection(self):
        first = view([("i1", 100, 70, 65), ("i2", 200, 71, 65)])
        other = view([("i1", 100, 72, 55), ("i2", 200, 70, 56)])
        result = associate(first, other)
        self.assertEqual((result["status"], result["pairs"]), ("needs_confirmation", []))
        self.assertEqual(len(result["candidates"]), 4)
        mapping = [{"base_id": "i1", "view_id": "i2"}, {"base_id": "i2", "view_id": "i1"}]
        self.assertEqual(associate(first, other, mapping)["pairs"], mapping)
        for bad in [mapping[:1], [mapping[0], mapping[0]],
                    [mapping[0], {"base_id": "i2", "view_id": "i2"}],
                    [{"base_id": "ghost", "view_id": "i2"}, mapping[1]], [{"a": 1}, 4]]:
            self.assertEqual(associate(first, other, bad)["status"], "needs_confirmation")

    def test_movement_obscured_and_changed_ids(self):
        first = view([("small", 50, 50, 46), ("large", 180, 89, 78)])
        moved = view([("a", 180, 49, 44), ("b", 50, 90, 74)])
        self.assertEqual(associate(first, moved)["status"], "needs_confirmation")
        wrong = [{"base_id": "small", "view_id": "b"}, {"base_id": "large", "view_id": "a"}]
        self.assertEqual(associate(first, moved, wrong)["status"], "needs_confirmation")
        same = copy.deepcopy(first)
        same["instances"][0]["occluded"] = True
        self.assertEqual(associate(first, same)["status"], "needs_confirmation")
        same["instances"].pop()
        self.assertEqual(associate(first, same)["status"], "changed")

    def test_single_fruit_checks_label_and_scale(self):
        first = view([("i1", 100, 75, 72)])
        other = view([("new", 90, 73, 48)], scale=0.4)
        self.assertEqual(associate(first, other)["status"], "matched")
        other["instances"][0]["label"] = "orange"
        self.assertEqual(associate(first, other)["status"], "changed")
        self.assertEqual(associate(first, view([("i1", 100, 140, 70)]))["status"], "changed")
        self.assertEqual(associate(first, view([("i1", 100, 95, 70)]))["status"], "needs_confirmation")
        self.assertEqual(associate(first, view([("i1", 100, 75, 12)]))["status"], "needs_confirmation")
        other["reference"]["scale_mm_per_px"] = 0
        self.assertEqual(associate(first, other)["status"], "needs_confirmation")

    def test_relative_reference_movement_prompts(self):
        first = view([("i1", 100, 70, 64)], anchor=100)
        other = view([("j", 210, 68, 57)], anchor=100)
        self.assertEqual(associate(first, other)["status"], "needs_confirmation")

    def test_maximum_order_handles_competing_permutations(self):
        fruits = [("i" + str(i), i * 74, 70, 65) for i in range(12)]
        result = associate(view(fruits), view(list(reversed(fruits)), scale=0.25))
        self.assertEqual(result["status"], "needs_confirmation")


if __name__ == "__main__":
    unittest.main()
