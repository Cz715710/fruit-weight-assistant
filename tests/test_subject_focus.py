"""Offline regression tests for the first-photo focus review."""
import base64
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import vision_adapter as adapter

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy are required")
class SubjectFocusTests(unittest.TestCase):
    def scene(self, blur=(0,)):
        gray = np.tile(np.linspace(120, 170, 880, dtype=np.uint8), (540, 1))
        masks = []
        for index, sigma in enumerate(blur):
            mask = np.zeros_like(gray)
            cv2.ellipse(mask, (240 + index * 330, 260), (70, 56), 23, 0, 360, 1, -1)
            layer = mask * 45
            if sigma:
                layer = cv2.GaussianBlur(layer, (0, 0), sigma)
            gray -= layer
            masks.append(mask)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), masks

    def analyze(self, image, masks, *, score=.93, iou=.97, label="apple", **fields):
        detections = []
        for i, mask in enumerate(masks):
            x, y, w, h = cv2.boundingRect(mask)
            detections.append(dict(label=label, score=score, box=[x, y, x+w, y+h],
                                   instance_id="i" + str(i+1)))
        request = dict(stage="first", species="auto", suggest_references=True)
        request.update(fields)
        with patch.object(adapter, "model_status", return_value={"models_ready": True}), \
                patch.object(adapter, "decode_image", return_value=image), \
                patch.object(adapter, "detect_instances", return_value=(detections, "test")), \
                patch.object(adapter, "segment_instances", return_value=(
                    masks, [iou] * len(masks), Path("sam2"))) as segment, \
                patch("reference_proposals.propose_references", return_value=[]), \
                patch("reference_proposals.tray_reference", return_value=None):
            result = adapter.analyze_request(request)
        return result, segment.called

    def test_sharp_fruit_on_plain_surface_keeps_global_measurement(self):
        image, masks = self.scene()
        before = adapter.assess_quality(image)
        self.assertFalse(before["focus_ok"])
        self.assertTrue(before["exposure_ok"])
        result, _ = self.analyze(image, masks)
        self.assertEqual(result["status"], "reference_selection")
        quality = result["quality"]
        self.assertEqual(quality["focus_score"], before["focus_score"])
        self.assertEqual(quality["focus_threshold"], before["focus_threshold"])
        self.assertTrue(quality["focus_ok"])
        self.assertEqual(quality["focus_method"], "fruit_edges")
        self.assertEqual(quality["reasons"], [])

    def test_all_instances_must_pass(self):
        for sigmas, expected in [((0, 0), True), ((0, 3), False), ((3, 0), False)]:
            with self.subTest(sigmas=sigmas):
                result, _ = self.analyze(*self.scene(sigmas), label="orange")
                self.assertEqual(result["quality"]["focus_ok"], expected)
                self.assertEqual(len(result["quality"]["subject_focus"]), 2)
                self.assertEqual(result["status"], "reference_selection" if expected else "quality_failed")

    def test_nearby_sharp_detail_cannot_rescue_a_blurry_fruit(self):
        image, masks = self.scene((3,))
        cv2.rectangle(image, (670, 260), (695, 285), (12, 12, 12), -1)
        result, segmented = self.analyze(image, masks)
        self.assertTrue(segmented)
        self.assertEqual(result["status"], "quality_failed")
        self.assertFalse(result["quality"]["focus_ok"])
        self.assertEqual(result["instances"], [])

    def test_exposure_and_weak_detections_remain_blocking(self):
        image, masks = self.scene()
        for frame, score in [(np.full_like(image, 255), .95), (image, .56)]:
            with self.subTest(score=score):
                result, segmented = self.analyze(frame, masks, score=score)
                self.assertEqual(result["status"], "quality_failed")
                self.assertFalse(segmented)

    def test_unreliable_segmentation_does_not_relax_focus(self):
        image, masks = self.scene()
        for score in (None, .4):
            with self.subTest(iou=score):
                result, _ = self.analyze(image, masks, iou=score)
                self.assertEqual(result["status"], "quality_failed")
        masks[0].fill(0)
        result, _ = self.analyze(image, masks)
        self.assertEqual(result["status"], "quality_failed")

    def test_global_pass_and_preview_paths_are_unchanged(self):
        image, masks = self.scene()
        preview, _ = self.analyze(image, masks, label="banana")
        self.assertEqual(preview["status"], "recognition_only")
        self.assertFalse(preview["quality"]["focus_ok"])
        image[::2, ::2] += 8
        normal, _ = self.analyze(image, masks, score=.55)
        self.assertTrue(normal["quality"]["focus_ok"])
        self.assertNotIn("subject_focus", normal["quality"])
        self.assertEqual(normal["status"], "reference_selection")

    @unittest.skipUnless(os.getenv("FRUIT_SUBJECT_FOCUS_PHOTO"), "optional local single-apple photo")
    def test_local_photo_and_upload_size_with_real_models(self):
        raw = Path(os.environ["FRUIT_SUBJECT_FOCUS_PHOTO"]).read_bytes()
        original = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        upload, _ = adapter._resize_max(original, 1400)
        def encode(image):
            return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        for label, data in (("original", raw), ("upload", encode(upload)),
                            ("blur", encode(cv2.GaussianBlur(original, (0, 0), 1.2)))):
            with self.subTest(label=label):
                result = adapter.analyze_request(dict(
                    stage="first", species="auto", suggest_references=True,
                    image_base64=base64.b64encode(data).decode("ascii")))
                if label == "blur":
                    self.assertFalse(result["quality"]["focus_ok"])
                    self.assertNotIn(result["status"], ("ok", "reference_selection"))
                else:
                    self.assertEqual(result["status"], "reference_selection")
                    self.assertEqual([item["label"] for item in result["instances"]], ["apple"])
                    self.assertEqual(result["quality"]["focus_method"], "fruit_edges")
