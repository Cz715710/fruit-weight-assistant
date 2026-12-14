import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import cv2
    import numpy as np
    from reference_proposals import propose_references, recover_reference_region, tray_reference
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy are required for visual proposals")
class ReferencePartTests(unittest.TestCase):
    def keyboard(self, frame=True, rows=3):
        image = np.full((370, 560, 3), 220, np.uint8)
        if frame:
            cv2.rectangle(image, (55, 50), (405, 240), (80, 80, 80), -1)
        for row in range(rows):
            for column in range(6):
                x, y = 70 + 54 * column, 64 + 53 * row
                cv2.rectangle(image, (x, y), (x + 38, y + 40), (32, 32, 32), -1)
        return image

    def test_grid_reports_observed_parts_under_rotation(self):
        image = self.keyboard(False)
        transform = cv2.getRotationMatrix2D((220, 150), 25, 1)
        tilted = cv2.warpAffine(image, transform, (560, 370), borderValue=(220, 220, 220))
        for view in [image, tilted]:
            with self.subTest(tilted=view is tilted):
                items = propose_references(view, [])
                cap = next(item for item in items if item["part_kind"] == "keycap")
                self.assertEqual((cap["object_family"], cap["measurement_scope"]), ("keyboard", "part"))
                self.assertGreaterEqual(cap["visible_part_count"], 4)
                self.assertLessEqual(len(cap["part_polygons"]), 8)
                self.assertIn(cap["polygon"], cap["part_polygons"])
                line = np.asarray(cap["measurement_line"])
                self.assertTrue(33 < np.linalg.norm(line[1] - line[0]) < 46)
                self.assertNotIn("length_mm", cap)

    def test_cropped_matrix_never_gets_a_whole_device_extent(self):
        image = self.keyboard()[72:231, 74:315].copy()
        box = [0, 0, image.shape[1] - 1, image.shape[0] - 1]
        items = propose_references(image, [], [{"label": "keyboard", "box": box}])
        keyboard = [item for item in items if item["object_family"] == "keyboard"]
        self.assertTrue(keyboard)
        self.assertTrue(all(item["measurement_scope"] == "part" for item in keyboard))
        self.assertTrue(all(item["parent_outline_status"] == "partial" for item in keyboard))
        self.assertFalse(any(item["part_kind"] == "key_cluster_frame" for item in keyboard))

    def test_frame_and_key_have_distinct_measurement_lines(self):
        image = self.keyboard()
        for boxes in [[], [{"label": "keyboard", "box": [55, 50, 405, 240]}]]:
            with self.subTest(semantic_box=bool(boxes)):
                items = propose_references(image, [], boxes)
                keyboard = [item for item in items if item["object_family"] == "keyboard"]
                cap = next(item for item in keyboard if item["part_kind"] == "keycap")
                frame = next(item for item in keyboard if item["part_kind"] != "keycap")
                self.assertEqual(cap["measurement_scope"], "part")
                self.assertEqual(frame["measurement_scope"], "whole" if boxes else "part")
                self.assertEqual(frame["parent_outline_status"], "bounded_candidate" if boxes else "partial")
                line = np.asarray(frame["measurement_line"])
                self.assertTrue(344 < np.linalg.norm(line[1] - line[0]) < 356)

    def test_single_row_is_not_a_keyboard(self):
        items = propose_references(self.keyboard(False, rows=1), [])
        self.assertFalse(any(item["object_family"] == "keyboard" for item in items))

    def test_enclosed_key_bank_does_not_match_a_truncated_device_box(self):
        image = self.keyboard()[48:300, 48:480].copy()
        boxes = [{"label": "keyboard", "box": [0, 0, 367, 200]}]
        items = propose_references(image, [], boxes)
        self.assertTrue(any(item["part_kind"] == "keycap" for item in items))
        self.assertFalse(any(item["parent_outline_status"] == "bounded_candidate" for item in items))

    def test_rod_keeps_visible_axis_and_fruit_exclusion(self):
        image = np.full((320, 480, 3), 225, np.uint8)
        cv2.rectangle(image, (70, 80), (89, 251), (35, 35, 35), -1)
        rod = next(item for item in propose_references(image, []) if item["object_family"] == "rod")
        self.assertEqual(rod["part_kind"], "visible_axis")
        self.assertEqual(rod["parent_outline_status"], "unverified")
        line = np.asarray(rod["measurement_line"])
        self.assertAlmostEqual(np.linalg.norm(line[1] - line[0]), 171, delta=3)
        items = propose_references(image, [{"box": [60, 70, 100, 260]}])
        self.assertFalse(any(item["object_family"] == "rod" for item in items))

    def test_two_colour_rod_has_complete_axis_and_crop_stays_partial(self):
        img = np.full((320, 480, 3), 220, np.uint8)
        cv2.rectangle(img,(65,100),(180,118),(50,60,60),-1)
        cv2.rectangle(img,(181,100),(291,118),(130,135,140),-1)
        cv2.fillConvexPoly(img,np.array([[291,100],[319,110],[291,118]]),(40,60,75))
        rod = next(i for i in propose_references(img,[]) if i["object_family"]=="rod")
        self.assertEqual((rod["measurement_scope"],rod["part_kind"]),("whole","full_axis"))
        ends = sorted(rod["measurement_line"])
        self.assertAlmostEqual(ends[0][0],65,delta=3)
        self.assertAlmostEqual(ends[1][0],319,delta=3)
        for x,y in ends:
            self.assertLessEqual(rod["object_box"][0],x)
            self.assertGreaterEqual(rod["object_box"][2],x)
            self.assertGreaterEqual(cv2.pointPolygonTest(np.asarray(rod["polygon"],np.int32),
                                                       (float(x),float(y)),False),0)
        for cropped in (img[:,110:],img[:,:270]):
            for item in propose_references(cropped,[]):
                if item["object_family"]=="rod":
                    self.assertNotEqual(item["measurement_scope"],"whole")

    def test_isolated_rectangular_card_and_circular_face(self):
        img = np.full((360,560,3),225,np.uint8)
        cv2.rectangle(img,(55,70),(240,183),(75,50,110),-1)
        cv2.circle(img,(392,192),36,(100,56,25),-1)
        whole={c["object_family"] for c in propose_references(img,[]) if c["measurement_scope"]=="whole"}
        self.assertEqual(whole, {"rectangle","round_object"})

    def tray(self):
        image = np.full((590, 720, 3), 68, np.uint8)
        corners = np.array([(220, 90), (520, 100), (611, 497), (116, 491)], np.int32)
        cv2.fillConvexPoly(image, corners, (222, 225, 226))
        angles = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        fruits = []
        for x, y, radius in [(270, 226, 54), (410, 220, 58), (502, 283, 52),
                             (220, 399, 58), (407, 387, 56)]:
            cv2.circle(image, (x, y), radius, (25, 118, 235), -1, cv2.LINE_AA)
            polygon = np.rint(radius * circle + [x, y]).astype(int)
            fruits.append({"mask": polygon.tolist()})
        return image, fruits

    def test_stripes_near_a_line_do_not_supply_an_edge_or_missing_ends(self):
        from reference_proposals import _aligned_edge
        cols = np.arange(20, 180)
        rows = np.full_like(cols, 90)
        edges = np.full((190, 200), 255, np.uint8)
        zero = np.zeros_like(edges, dtype=float)
        strong = zero + 100
        self.assertFalse(_aligned_edge(edges, (strong, zero), cols, rows, 0))
        self.assertTrue(_aligned_edge(edges, (zero, strong), cols, rows, 0))
        edges[:, :55] = 0
        self.assertFalse(_aligned_edge(edges, (zero, strong), cols, rows, 0))

    def test_tray_edge_endpoints_follow_photo_quarter_turns(self):
        image, fruits = self.tray()
        height, width = image.shape[:2]
        expected = [[(520, 100), (611, 497)], [(100, 199), (497, 108)],
                    [(199, 489), (108, 92)], [(489, 520), (92, 611)]]
        for turns, endpoints in enumerate(expected):
            with self.subTest(turns=turns):
                rotated = []
                for fruit in fruits:
                    x, y = np.asarray(fruit["mask"]).T
                    transforms = ((x, y), (y, width - 1 - x),
                                  (width - 1 - x, height - 1 - y), (height - 1 - y, x))
                    rotated.append({"mask": np.column_stack(transforms[turns]).tolist()})
                proposal = tray_reference(np.ascontiguousarray(np.rot90(image, turns)), rotated)
                self.assertIsNotNone(proposal)
                self.assertEqual(proposal["measurement_scope"], "visible_outline")
                self.assertNotIn("length_mm", proposal)
                np.testing.assert_allclose(sorted(proposal["measurement_line"]), sorted(endpoints), atol=3)

    def test_tray_region_requires_both_observed_endpoints(self):
        image, fruits = self.tray()
        height, width = image.shape[:2]
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        scale = np.tile([width, height], 2)
        full_edge = (np.array([509, 91, 623, 504]) / scale).tolist()
        only_lower_end = (np.array([510, 177, 623, 503]) / scale).tolist()
        proposal = recover_reference_region(jpeg, full_edge, fruits, "托盘边")
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal["part_kind"], "tray_rim")
        np.testing.assert_allclose(sorted(proposal["measurement_line"]), [(520, 100), (611, 497)], atol=3)
        self.assertIsNone(recover_reference_region(jpeg, only_lower_end, fruits, "托盘边"))


if __name__ == "__main__":
    unittest.main()
