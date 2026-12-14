"""Pixel-only regressions for a slightly obscured round reference next to fruit."""
import math
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    from reference_proposals import propose_references, recover_reference_region
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class AdjacentRimTests(unittest.TestCase):
    def scene(self, colour, overlap=7, square=False, flip=False):
        image = np.full((370, 560, 3), 203, np.uint8)
        cv2.ellipse(image, (285, 176), (58, 54), 0, 0, 360, (126, 126, 126), -1)
        if square:
            cv2.rectangle(image, (219, 115), (335, 223), colour, -1)
        else:
            cv2.ellipse(image, (277, 169), (58, 54), 0, 0, 360, colour, -1)
        center = (219 - 84 + overlap, 169)
        fruit = cv2.ellipse2Poly(center, (84, 84), 0, 0, 360, 14)
        cv2.circle(image, center, 84, (94, 105, 214), -1)
        if flip:
            image = cv2.flip(image, 1)
            fruit[:, 0] = image.shape[1] - 1 - fruit[:, 0]
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        return jpeg, [{"mask": fruit.tolist()}]

    def circles(self, jpeg, fruits):
        return [p for p in propose_references(cv2.imdecode(jpeg, 1), fruits)
                if p["part_kind"] == "diameter"]

    def test_ends_rest_on_visible_rim_not_shadow_or_fruit(self):
        for colour in ((40, 160, 50), (15, 100, 220), (173, 68, 67)):
            for flip in (False, True):
                with self.subTest(colour=colour, flip=flip):
                    jpeg, fruits = self.scene(colour, flip=flip)
                    candidate, = self.circles(jpeg, fruits)
                    self.assertEqual(candidate["measurement_scope"], "visible_outline")
                    self.assertNotIn("length_mm", candidate)
                    line = candidate["measurement_line"]
                    self.assertAlmostEqual(math.dist(*line), 116, delta=4)
                    for x, y in line:
                        dist = cv2.pointPolygonTest(np.int32(fruits[0]["mask"]), (x, y), True)
                        self.assertLess(dist, -4)
                        radius = math.hypot((x - (282 if flip else 277)) / 58, (y - 169) / 54)
                        self.assertAlmostEqual(radius, 1, delta=.035)

    def test_local_recovery_and_full_scene_select_the_same_rim(self):
        jpeg, fruits = self.scene((45, 195, 65))
        candidate, = self.circles(jpeg, fruits)
        recovered = recover_reference_region(jpeg.tobytes(), [.36, .27, .62, .65], fruits, "圆物")
        self.assertIsNotNone(recovered)
        self.assertAlmostEqual(math.dist(*candidate["measurement_line"]),
                               math.dist(*recovered["measurement_line"]), delta=3)

    def test_no_diameter_on_a_square_or_heavily_obscured_object(self):
        for changes in (dict(square=True), dict(overlap=40)):
            with self.subTest(changes=changes):
                self.assertFalse(self.circles(*self.scene((45, 195, 65), **changes)))

    def test_hand_drawn_diameter_uses_observed_rim_and_retains_rejected_draft(self):
        import reference_assistant as ra
        jpeg, fruits = self.scene((45, 195, 65))
        options = self.circles(jpeg, fruits)
        rim, = options
        line = [[277, 113], [277, 224]]
        pending = dict(image_width=560, image_height=370, detected_instances=fruits)
        previous = dict(guided=True, selection_revision="old", measured_length_mm=165, shopper_object="手机")
        payload = dict(draw_new=True, selection_revision="old", line=line)

        def respond(candidates, *args, **kwargs):
            self.assertTrue(kwargs["check_edited_line"])
            self.assertEqual(candidates[0]["part_kind"], "diameter")
            self.assertFalse(candidates[0]["whole_object"])
            return dict(reference_id=candidates[0]["id"], label="绿色瓶盖外径",
                        placement="same_surface", reply="请核对。")

        with patch.object(ra.cloud, "chat_reference", side_effect=respond):
            state, matched = ra.accept_geometry(jpeg.tobytes(), pending, options, previous, payload, "new")
        self.assertEqual(matched["measurement_line"], rim["measurement_line"])
        self.assertNotEqual(matched["id"], rim["id"])
        self.assertTrue(state["needs_confirmation"])
        self.assertNotIn("measured_length_mm", state)
        self.assertNotIn("shopper_object", state)
        rejected = dict(reference_id="", label="瓶盖", reply="这条线没有对准外缘，请调整。")
        with patch.object(ra.cloud, "chat_reference", return_value=rejected):
            state, matched = ra.accept_geometry(jpeg.tobytes(), pending, options, previous, payload, "new")
            self.assertIsNone(matched)
            self.assertTrue(state["guidance"]["adjustment_rejected"])
            self.assertEqual(state["guidance"]["draft_line"], rim["measurement_line"])
            adjusted = [[277, 114], [277, 224]]
            state, _ = ra.accept_geometry(jpeg.tobytes(), pending, options, state,
                                          dict(payload, line=adjusted, selection_revision="new"), "again")
            self.assertEqual(state["guidance"]["draft_line"], adjusted)

    def test_new_short_or_ambiguous_mark_does_not_snap(self):
        import reference_assistant as ra
        options = self.circles(*self.scene((45, 195, 65)))
        self.assertIsNone(ra._drawn_diameter(options, {"measurement_line": [[245, 169], [307, 169]]}))
        self.assertIsNone(ra._drawn_diameter(options * 2, {"measurement_line": [[221, 169], [334, 169]]}))
