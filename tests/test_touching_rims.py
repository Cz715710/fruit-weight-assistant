"""Pixel-only regressions for coins with textured faces, contact and shadows."""
import math
import unittest

try:
    import cv2
    import numpy as np
    from reference_proposals import _shadow_free_rim, propose_references
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class TouchingRimTests(unittest.TestCase):
    def compress(self, image):
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        return cv2.imdecode(jpeg, 1)

    def test_two_touching_coins_have_separate_supported_diameters(self):
        for radius in (43, 52):
            with self.subTest(radius=radius):
                image = np.full((400, 600, 3), 205, np.uint8)
                centers = [(260, 200), (260 + 2*radius, 200)]
                for n, (x, y) in enumerate(centers, 1):
                    cv2.circle(image, (x, y), radius, (135,)*3, -1, cv2.LINE_AA)
                    cv2.circle(image, (x, y), radius-4, (143,)*3, 2, cv2.LINE_AA)
                    cv2.circle(image, (x, y), radius-8, (89,)*3, 1, cv2.LINE_AA)
                    cv2.putText(image, str(n), (x-radius//3, y+radius//3),
                                cv2.FONT_HERSHEY_SIMPLEX, .8, (75,)*3, 2, cv2.LINE_AA)
                scene = self.compress(cv2.GaussianBlur(image, (5, 5), 1))
                disks = [p for p in propose_references(scene, []) if p["part_kind"] == "diameter"]
                self.assertEqual(len(disks), 2)
                disks.sort(key=lambda p: p["object_box"][0])
                for i, disk in enumerate(disks):
                    line = disk["measurement_line"]
                    self.assertAlmostEqual(math.dist(*line), 2*radius, delta=4)
                    self.assertNotIn("length_mm", disk)
                    for point in line:
                        self.assertAlmostEqual(math.dist(point, centers[i]), radius, delta=3)
                        self.assertGreater(math.dist(point, centers[1-i]), 1.14*radius)

    def test_cast_shadow_is_excluded_from_measured_diameter(self):
        for radius in (30, 40, 55):
            with self.subTest(radius=radius):
                image = np.full((320, 460, 3), 208, np.uint8)
                center, axes = (190, 155), (radius+10, radius+2)
                cv2.ellipse(image, center, axes, 12, 0, 360, (172,)*3, -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, (73,)*3, -1, cv2.LINE_AA)
                cv2.circle(image, center, radius-5, (132,)*3, 1, cv2.LINE_AA)
                silhouette = cv2.ellipse2Poly(center, axes, 12, 0, 360, 12)
                poly, line = _shadow_free_rim(self.compress(image), silhouette)
                self.assertAlmostEqual(math.dist(*line), 2*radius, delta=2)
                self.assertAlmostEqual(np.ptp(poly[:, 0]), 2*radius, delta=3)
                for point in line:
                    self.assertAlmostEqual(math.dist(point, center), radius, delta=2)

    def test_slanted_coin_keeps_outer_rim_despite_engraving(self):
        image = np.full((320, 460, 3), 208, np.uint8)
        center, axes = (190, 155), (55, 43)
        cv2.ellipse(image, center, axes, 32, 0, 360, (97,)*3, -1, cv2.LINE_AA)
        cv2.circle(image, center, 39, (63,)*3, -1, cv2.LINE_AA)
        silhouette = cv2.ellipse2Poly(center, axes, 32, 0, 360, 12)
        self.assertIsNone(_shadow_free_rim(self.compress(image), silhouette))
