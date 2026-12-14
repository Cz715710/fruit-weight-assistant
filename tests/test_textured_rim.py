"""Geometry-only regression for oblique, engraved round objects on a patterned table."""
import math
import unittest

try:
    import cv2
    import numpy as np
    from reference_proposals import propose_references
    from vision import _reference_options
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class TexturedRimTests(unittest.TestCase):
    def scene(self, rotation=100, cut=False, rectangle=False):
        yy, xx = np.indices((480, 720))
        grain = xx + .21 * yy
        tone = 188 + 14 * np.sin(.65 * grain) + 9 * np.sin(1.6 * grain)
        image = np.repeat(tone[:, :, None], 3, axis=2).astype(np.uint8)
        center = (351, 269)
        if rectangle:
            box = cv2.boxPoints((center, (54, 45), rotation))
            cv2.fillPoly(image, [np.int32(box)], (102, 102, 102))
        else:
            cv2.ellipse(image, center, (27, 22), rotation, 0, 360, (99,)*3, -1, cv2.LINE_AA)
            cv2.ellipse(image, center, (24, 19), rotation, 0, 360, (130,)*3, 1, cv2.LINE_AA)
            cv2.putText(image, "1", (344, 279), cv2.FONT_HERSHEY_SIMPLEX, 54/68, (158,)*3, 2, cv2.LINE_AA)
            cv2.line(image, (333, 259), (351, 260), (183,)*3, 2, cv2.LINE_AA)
            if cut:
                image[269:, 346:356] = 188
        return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])[1], 1)

    def rims(self, image, fruits=()):
        options = propose_references(image, fruits)
        for option in options:
            self.assertNotIn("length_mm", option)
        visible = _reference_options({"reference_options": options}, image.shape[1], image.shape[0])
        return [row for row in visible if row["part_kind"] == "diameter"]

    def test_engraved_disk_on_grain_has_one_verified_pixel_diameter_without_size(self):
        scene = self.scene()
        for image in [scene, 255 - scene, cv2.rotate(scene, cv2.ROTATE_90_CLOCKWISE)]:
            with self.subTest(size=image.shape, background=image[0, 0, 0]):
                candidates = self.rims(image)
                self.assertEqual(len(candidates), 1)
                rim = candidates[0]
                self.assertAlmostEqual(math.dist(*rim["measurement_line"]), 54, delta=3)
                center = (351, 269) if image.shape == scene.shape else (210, 351)
                self.assertLess(math.dist(np.mean(rim["measurement_line"], axis=0), center), 2)
                self.assertEqual(rim["object_family"], "round_object")

    def test_fruit_occlusion_rectangles_and_missing_arcs_do_not_generate_diameters(self):
        self.assertFalse(self.rims(self.scene(), [{"box": [312, 235, 385, 293]}]))
        for rotation in [10, 100]:
            self.assertFalse(self.rims(self.scene(rotation, cut=True)))
            self.assertFalse(self.rims(self.scene(rotation, rectangle=True)))
