"""Pixel geometry only: nearby contours merit a review, not a hidden-fruit count."""
import copy
import math
import unittest

from scene_router import close_contours, choose_geometry


def circle(name, x, y, radius=60):
    mask = [[x + radius*math.cos(angle*math.pi/16),
             y + radius*math.sin(angle*math.pi/16)] for angle in range(32)]
    return {"instance_id": name, "mask": mask, "occluded": False}


class ContactGeometryTests(unittest.TestCase):
    def test_vertical_and_horizontal_neighbours_with_a_small_seam(self):
        center = circle("front", 200, 200)
        for dx, dy in ((0, 120), (122, 0), (-120, 0), (0, -122)):
            with self.subTest(offset=(dx, dy)):
                other = circle("behind", 200 + dx, 200 + dy)
                self.assertEqual(close_contours([center, other]), {"front", "behind"})
                self.assertEqual(close_contours([other, center]), {"front", "behind"})

    def test_a_flattened_contact_is_independent_of_polygon_sampling(self):
        top = {"instance_id": "above", "mask": [[50, 50], [90, 90], [88, 150], [12, 150], [10, 90]]}
        bottom = circle("below", 50, 211)
        self.assertEqual(close_contours([top, bottom]), {"above", "below"})
        top["mask"].insert(3, [50, 150])
        self.assertEqual(close_contours([top, bottom]), {"above", "below"})

    def test_separate_fruits_do_not_trigger_review_even_if_their_boxes_overlap(self):
        front = circle("one", 200, 200)
        for dx, dy in ((0, 124), (126, 0), (100, 100)):
            self.assertFalse(close_contours([front, circle("two", 200 + dx, 200 + dy)]))

    def test_contact_only_recommends_a_side_view_on_the_first_photo(self):
        front, back = circle("a", 100, 100), circle("b", 100, 220)
        front.update(roundness=.98, dimensions_mm={"major": 60, "minor": 60},
                     shapes={"revolved": {"weight_g": 70, "volume_ml": 80},
                             "ellipsoid": {"weight_g": 70, "volume_ml": 80,
                                           "reprojection_error_mm": 1}})
        snapshot = copy.deepcopy([front, back])
        touching = "a" in close_contours([front, back])
        for stage, expected in [("first", True), ("side", False)]:
            _, decision = choose_geometry(front, {}, stage, touching)
            self.assertEqual(decision["reason_code"], "touching_contours")
            self.assertEqual(decision["recommend_side"], expected)
        self.assertEqual([front, back], snapshot)
