"""Regression checks for fruit identity, clipping and geometry on first photos."""
import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fruit_open_vocab as vocab
import vision_adapter as adapter

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy are required")
class FruitBatchTests(unittest.TestCase):
    def run_scene(self, rows, *, white=False, blur=0):
        image = np.full((500, 740, 3), 255 if white else 195, dtype=np.uint8)
        masks, boxes = [], []
        for i, (label, center, radius, score) in enumerate(rows):
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.circle(mask, center, radius, 1, -1)
            yy, xx = np.nonzero(mask)
            image[yy, xx] = np.stack((xx % 100 + 15, yy % 95 + 30, xx % 50 + 170), axis=1)
            x, y, w, h = cv2.boundingRect(mask)
            boxes.append(dict(label=label, score=score, box=[x, y, x+w, y+h], instance_id=f"i{i+1}"))
            masks.append(mask)
        if blur:
            image = cv2.GaussianBlur(image, (0, 0), blur)
        with patch.object(adapter, "model_status", return_value={"models_ready": True}), \
                patch.object(adapter, "decode_image", return_value=image), \
                patch.object(adapter, "detect_instances", return_value=(boxes, "test")), \
                patch.object(adapter, "segment_instances", return_value=(masks, [.98]*len(masks), Path("sam2"))), \
                patch("reference_proposals.propose_references", return_value=[]), \
                patch("reference_proposals.tray_reference", return_value=None):
            return adapter.analyze_request(dict(stage="first", species="auto", suggest_references=True))

    def test_mixed_fruit_preserves_selection_and_clipped_background(self):
        result = self.run_scene([
            ("orange", (65, -5), 50, .8),
            ("apple", (400, 240), 150, .96),
            ("orange", (675, 240), 62, .93),
        ])
        self.assertEqual(result["status"], "reference_selection")
        self.assertEqual(result["detected_species"], "mixed")
        items = result["instances"]
        self.assertEqual([item["label"] for item in items], ["orange", "apple", "orange"])
        self.assertEqual([item["truncated"] for item in items], [True, False, False])
        self.assertEqual([item["quality_ok"] for item in items], [False, True, True])
        self.assertTrue(all(item["mask"] for item in items))

    def test_no_usable_whole_fruit_cannot_progress_to_reference(self):
        result = self.run_scene([("apple", (0, 180), 145, .95)])
        self.assertEqual(result["status"], "recognition_only")
        self.assertFalse(result["instances"][0]["quality_ok"])

    def test_group_recovers_lower_scoring_peer_on_white_background(self):
        result = self.run_scene([
            ("strawberry", (200, 250), 104, .93),
            ("strawberry", (505, 250), 85, .53),
        ], white=True)
        self.assertEqual(result["status"], "reference_selection")
        self.assertEqual(result["detected_species"], "strawberry")
        self.assertEqual(result["quality"]["exposure_method"], "fruit_masks")
        self.assertTrue(all(item["quality_ok"] for item in result["instances"]))

    def test_soft_skin_is_not_a_license_to_accept_missing_edges(self):
        subject = [("apple", (380, 230), 160, .94)]
        soft = self.run_scene(subject, blur=1.5)
        self.assertEqual(soft["status"], "reference_selection")
        self.assertEqual(soft["quality"]["focus_method"], "fruit_outline")
        lost = self.run_scene(subject, blur=14.)
        self.assertEqual(lost["status"], "quality_failed")
        self.assertFalse(lost["quality"]["focus_ok"])

    def test_colour_only_proposes_crops_and_skips_known_fruit(self):
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.circle(image, (120, 180), 70, (5, 5, 200), -1)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(vocab, "_load_yolos") as load, \
                patch.object(vocab, "_yolos_crop", return_value=[]):
            Path(folder, "model.safetensors").touch()
            known = [dict(box=[45, 100, 195, 252])]
            self.assertEqual(vocab.detect_strawberries(image, directory=folder, known=known)[0], [])
            load.assert_not_called()
            self.assertEqual(vocab.detect_strawberries(image, directory=folder)[0], [])
            load.assert_called_once()

    def test_touching_pair_and_context_match_preserve_actual_model_scores(self):
        regions = [(30, 10, 210, 100), (290, 10, 380, 100)]
        pair = [dict(label="strawberry", box=box, score=.93)
                for box in ([30, 10, 122, 100], [113, 12, 210, 100])]
        peer = dict(label="strawberry", box=[290, 10, 380, 100], score=.43)
        stray = dict(label="strawberry", box=[220, 10, 310, 100], score=.51)
        with tempfile.TemporaryDirectory() as folder, patch.object(vocab, "_load_yolos"), \
                patch.object(vocab, "_red_regions", return_value=regions), \
                patch.object(vocab, "_yolos_crop", side_effect=[pair, [], [], [peer, stray]]):
            Path(folder, "model.safetensors").touch()
            found, _ = vocab.detect_strawberries(None, directory=folder)
            self.assertEqual(found, pair + [peer])

    def test_close_view_recovery_needs_two_distinct_peers_and_tight_alignment(self):
        regions = [(12, 10, 104, 98), (143, 20, 222, 94), (254, 30, 341, 116)]

        def detect(*, weak_score=.43, shift=0, duplicate=False, best=.92):
            a, b, c = regions
            observations = [dict(label="strawberry", box=a, score=best),
                            dict(label="strawberry", box=a if duplicate else b, score=.57)]
            peer = dict(label="strawberry", box=(c[0]+shift, c[1], c[2]+shift, c[3]), score=weak_score)

            def crop(image, region, pad, engine):
                if region == a:
                    return observations if duplicate else observations[:1]
                if region == b and not duplicate:
                    return observations[1:]
                if region == c and pad == .4:
                    return [peer]
                return []

            with tempfile.TemporaryDirectory() as folder, patch.object(vocab, "_load_yolos"), \
                    patch.object(vocab, "_red_regions", return_value=regions), \
                    patch.object(vocab, "_yolos_crop", side_effect=crop):
                Path(folder, "model.safetensors").touch()
                return vocab.detect_strawberries(None, directory=folder)[0]

        self.assertEqual([d["score"] for d in detect()], [.92, .57, .43])
        self.assertEqual(len(detect(shift=14)), 2)
        self.assertEqual(len(detect(best=.78)), 2)
        self.assertEqual(len(detect(weak_score=.39)), 2)
        self.assertEqual(len(detect(duplicate=True)), 1)

    def test_weak_berry_at_frame_boundary_still_needs_the_whole_contour(self):
        result = self.run_scene([("strawberry", (130, 240), 87, .96),
                                 ("strawberry", (380, 240), 84, .57),
                                 ("strawberry", (697, 240), 83, .43)])
        self.assertEqual(result["status"], "reference_selection")
        self.assertEqual([i["quality_ok"] for i in result["instances"]], [True, True, False])
        self.assertTrue(result["instances"][-1]["truncated"])

    @unittest.skipUnless(os.getenv("FRUIT_BATCH_FIXTURES"), "optional local fixture manifest")
    def test_local_full_size_and_upload(self):
        # JSON array of [relative path, expected species, expected count].
        manifest = Path(os.environ["FRUIT_BATCH_FIXTURES"])
        for path, species, count in json.loads(manifest.read_text(encoding="utf-8")):
            raw = (manifest.parent / path).read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            upload, _ = adapter._resize_max(image, 1400)
            jpeg = cv2.imencode(".jpg", upload, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
            for size, data in (("original", raw), ("upload", jpeg)):
                with self.subTest(path=path, size=size):
                    result = adapter.analyze_request(dict(
                        stage="first", species="auto", suggest_references=True,
                        image_base64=base64.b64encode(data).decode("ascii")))
                    self.assertEqual(result["status"], "reference_selection")
                    self.assertEqual(result["detected_species"], species)
                    self.assertEqual(len(result["instances"]), count)
                    self.assertTrue(all(item["mask"] for item in result["instances"]))
