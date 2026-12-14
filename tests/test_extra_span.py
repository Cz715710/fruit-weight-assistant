"""An untrusted visual hint must align with a real, visible straight segment."""
import unittest

import cv2
import numpy as np

from reference_proposals import recover_visible_span


def jpeg(gray):
    return cv2.imencode(".jpg", gray)[1].tobytes()


class VisibleSpanTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((400, 500), 42, np.uint8)
        cv2.rectangle(self.gray, (100, 90), (389, 289), 212, -1)
        self.region = [.18, .18, .81, .78]
        self.hint = [[.19, .24], [.79, .24]]

    def recover(self, **changes):
        inputs = dict(jpeg=jpeg(self.gray), region=self.region, edge_line=self.hint,
                      fruits=[], label="盒盖上边缘")
        return recover_visible_span(**{**inputs, **changes})

    def test_locally_snapped_partial_span_and_reverse_order(self):
        for points, expected in ((self.hint, [[100, 90], [389, 90]]),
                                 (self.hint[::-1], [[389, 90], [100, 90]])):
            option = self.recover(edge_line=points)
            self.assertEqual(option["measurement_scope"], "part")
            self.assertNotIn("length_mm", option)
            np.testing.assert_allclose(option["measurement_line"], expected, atol=4)
            self.assertGreater(cv2.contourArea(np.int32(option["polygon"])), 100)

    def test_inexact_vertical_hint_does_not_extend_detected_edge(self):
        gray = np.full((400, 500), 175, np.uint8)
        cv2.fillConvexPoly(gray, np.int32([[93, 60], [226, 60], [244, 330], [111, 330]]), 50)
        option = self.recover(jpeg=jpeg(gray), region=[.4, .05, .5, .94],
                              edge_line=[[.49, .05], [.49, .94]])
        np.testing.assert_allclose(option["measurement_line"], [[226, 60], [244, 330]], atol=4)

    def test_no_guess_on_plain_or_occluded_surface(self):
        self.assertIsNone(self.recover(jpeg=jpeg(np.full_like(self.gray, 180))))
        self.assertIsNone(self.recover(fruits=[{"box": [222, 80, 228, 105]}]))
        self.assertIsNone(self.recover(fruits=[{"mask": [[200, 70], [200, 99], [255, 90]]}]))
        self.gray[:, 199:236] = 42
        self.assertIsNone(self.recover())

    def test_two_equally_close_edges_are_ambiguous(self):
        gray = np.zeros_like(self.gray)
        cv2.rectangle(gray, (100, 90), (389, 101), 255, -1)
        self.assertIsNone(self.recover(jpeg=jpeg(gray)))

    def test_malformed_regions_and_lines(self):
        for updates in ({"edge_line": None}, {"edge_line": [[.2, .2], [.2, .2]]},
                        {"edge_line": [[.2, .25], [.6, float("nan")]]},
                        {"edge_line": [[.2, .2], ["x", .2]]},
                        {"region": [.2, .3, .4, .5]}, {"region": [.2, .3, .1, .5]},
                        {"region": [False, .2, .5, .5]}, {"jpeg": b"invalid"}):
            self.assertIsNone(self.recover(**updates))


if __name__ == "__main__":
    unittest.main()
