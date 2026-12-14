"""Synthetic pixel-only checks for round reference outlines."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import cv2
    import numpy as np
    from reference_proposals import propose_references, recover_reference_region
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class RoundRimTests(unittest.TestCase):
    def canvas(self):
        return np.full((360, 540, 3), 188, np.uint8)

    def disk(self, colour, shadow=False):
        image = self.canvas()
        if shadow:
            cv2.ellipse(image, (221, 188), (68, 55), 14, 0, 360, (90, 90, 90), -1)
        cv2.ellipse(image, (230, 186), (68, 55), 14, 0, 360, colour, -1)
        return image

    def circles(self, image, fruits=()):
        return [r for r in propose_references(image, fruits) if r["part_kind"] == "diameter"]

    def check_outer(self, candidate):
        line = candidate["measurement_line"]
        self.assertAlmostEqual(math.dist(*line), 136, delta=3)
        self.assertLess(math.dist(np.mean(line, axis=0), (230, 186)), 2)
        self.assertNotIn("length_mm", candidate)

    def test_chromatic_rims_ignore_offset_shadow(self):
        for colour in [(0, 110, 200), (35, 185, 50), (220, 115, 45)]:
            with self.subTest(colour=colour):
                rim, = self.circles(self.disk(colour, shadow=True))
                self.check_outer(rim)

    def test_gray_disk_and_coloured_inset_keep_outer_extent(self):
        image = self.disk((56, 56, 56))
        self.check_outer(self.circles(image)[0])
        cv2.ellipse(image, (230, 186), (60, 48), 14, 0, 360, (0, 110, 200), -1)
        self.check_outer(self.circles(image)[0])

    def test_small_rim_gaps_and_missing_arcs_are_distinct(self):
        for gap in (2, 18):
            image = self.canvas()
            cv2.ellipse(image, (230, 186), (68, 55), 0, 0, 360, (60, 60, 60), -1)
            image[122:141, 230:230+gap] = 188
            image[229:250, 230:230+gap] = 188
            if gap == 2:
                self.check_outer(self.circles(image)[0])
            else:
                self.assertFalse(self.circles(image))

    def test_never_infer_diameters_for_partial_or_blocked_disks_or_rectangles(self):
        colour = (220, 115, 45)
        image = self.disk(colour, shadow=True)
        self.assertFalse(self.circles(image, [{"box": [134, 110, 244, 252]}]))
        image[:, :200] = 188
        self.assertFalse(self.circles(image))
        rect = self.canvas()
        cv2.rectangle(rect, (162, 131), (298, 241), colour, -1)
        self.assertFalse(self.circles(rect))

    def test_jpeg_region_and_full_frame_agree(self):
        jpeg = cv2.imencode(".jpg", self.disk((35, 185, 50), shadow=True),
                           [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        self.check_outer(self.circles(cv2.imdecode(jpeg, 1))[0])
        region = [150/540, 115/360, 310/540, 255/360]
        rim = recover_reference_region(jpeg.tobytes(), region, [], "盖子")
        self.assertIsNotNone(rim)
        self.check_outer(rim)


if __name__ == "__main__":
    unittest.main()
