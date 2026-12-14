"""Order and vision contract checks with synthetic masks, no cloud or detector calls."""
import json
import math
import subprocess
import unittest
from unittest.mock import patch

import orders
import strawberry_mass
import vision


def berry(index=1, major=37, minor=32, **kwargs):
    # A 200 px reference spanning 40 mm puts the silhouette at 5 px/mm.
    x, y = 300 * index, 300
    rx, ry = 2.5 * major, 2.5 * minor
    mask = [[x + rx * math.cos(math.tau * i / 160), y + ry * math.sin(math.tau * i / 160)]
            for i in range(160)]
    return dict({"instance_id": str(index), "label": "strawberry", "mask": mask,
                 "confidence": 0.94, "box": [x - rx, y - ry, x + rx, y + ry]}, **kwargs)


class StrawberryOrders(unittest.TestCase):
    def setUp(self):
        self.context = orders.load_context()

    def new(self, **overrides):
        payload = dict(mode="real", order_id="strawberry-test", species="auto", primary_shape="smart")
        return orders.make_order(dict(payload, **overrides), self.context)

    def manual(self, items, **options):
        order = self.new(**options)
        evidence = {
            "reference": {"reference_id": "iso-id1-card-long", "reference_length_px": 428},
            "instances": items, "quality": {"focus_ok": True, "exposure_ok": True},
        }
        payload = {"stage": "first", "analysis": "manual", "manual_species": "strawberry",
                   "evidence": evidence}
        return orders.capture(order, payload, b"", 1200, 800, None)[0]

    def test_guided_vision_reference_lock_and_verification(self):
        order = self.new(reference_policy="deepseek")
        result = {
            "status": "reference_selection", "detected_species": "strawberry",
            "quality": {"focus_ok": True, "exposure_ok": True}, "model_version": "test-vision",
            "instances": [berry()],
            "reference_options": [{"id": "r1", "label": "积木",
                                   "polygon": [[200, 600], [400, 600], [400, 700], [200, 700]],
                                   "measurement_line": [[200, 600], [400, 600]]}],
        }
        def analyze(image, width, height, payload):
            return vision.analyze(image, width, height, payload, self.context["references"],
                                  self.context["config"])

        response = subprocess.CompletedProcess([], 0, json.dumps(result).encode(), b"")
        payload = {"stage": "first", "analysis": "auto", "suggest_references": True}
        with patch("vision.subprocess.run", return_value=response), patch("scene_router.advisory") as advice:
            with self.assertRaises(orders.Rejected) as found:
                orders.capture(order, payload, b"fixture", 1200, 800, analyze)
            advice.assert_not_called()
        self.assertEqual(found.exception.persist_state, "need_reference")
        pending = dict(found.exception.data, capture_token="photo", image_width=1200, image_height=800,
                       reference_input_version=orders.REFERENCE_INPUT_VERSION,
                       reference_vision_signature=vision.reference_runtime_signature())
        self.assertEqual(pending["detected_species"], "strawberry")
        pending["reference_assist"] = {
            "source": "deepseek", "guided": True, "selection_revision": "selected",
            "reference_input_version": orders.REFERENCE_INPUT_VERSION, "capture_token": "photo",
            "reference_id": "r1", "measured_length_mm": 40, "placement": "same_surface",
        }
        order.update(status="need_reference", observations=[pending])
        request = {"reference_id": "r1", "capture_token": "photo", "selection_revision": "selected"}
        with self.assertRaises(orders.Rejected):
            orders.confirm_reference(order, dict(request, selection_revision="stale"))
        with patch("scene_router.choose_geometry") as choose, patch("orders._volume_shapes") as convert:
            confirmed = orders.confirm_reference(order, request)
            choose.assert_not_called()
            convert.assert_not_called()
        self.assertEqual(confirmed["species"], "strawberry")
        self.assertEqual(confirmed["status"], "awaiting_choice")
        self.assertEqual(confirmed["recommendation"]["decision"], "none")
        self.assertEqual(confirmed["max_followups"], 0)
        draft = confirmed["draft"]
        self.assertFalse(draft["outside_training_range"])
        self.assertFalse(draft["calibrated"])
        self.assertIsNone(draft["density"]["value_g_ml"])
        self.assertEqual(draft["primary_shape"], strawberry_mass.METHOD)
        self.assertEqual(draft["range_basis"], "engineering_margin")
        item, = draft["instances"]
        self.assertEqual(list(item["shapes"]), [strawberry_mass.METHOD])
        self.assertIsNone(item["dimensions_mm"]["thickness"])
        self.assertAlmostEqual(draft["prediction_g"], strawberry_mass.predict(37, 32)["weight_g"], delta=.02)
        self.assertGreaterEqual(item["ambiguity_g"], item["weight_g"] * .25)
        self.assertEqual(item["reducible_g"], 0)
        with self.assertRaises(orders.Rejected):
            orders.capture(confirmed, dict(payload, stage="side"), b"fixture", 1200, 800, None)
        locked = orders.close_order(confirmed, {})
        self.assertEqual(locked["locked_evidence"]["shape"], strawberry_mass.METHOD)
        self.assertEqual(locked["range_g"], draft["range_g"])
        verified = orders.verify_order(locked, {"verification_source": "independent_scale",
                                               "tare_measured": True, "gross_g": 58, "tare_g": 40})
        self.assertEqual(verified["truth_g"], 18)
        self.assertEqual(verified["prediction_g"], draft["prediction_g"])
        json.dumps(verified, allow_nan=False)

    def test_multiple_berries_extrapolation_and_occlusion(self):
        result = self.manual([berry(), berry(2, 20, 18), berry(3, 20, 18, occluded=True)],
                             species="strawberry", primary_shape="ellipsoid")
        draft = result["draft"]
        regular, small, occluded = draft["instances"]
        self.assertTrue(draft["outside_training_range"])
        self.assertFalse(regular["shapes"][strawberry_mass.METHOD]["outside_training_range"])
        self.assertTrue(small["shapes"][strawberry_mass.METHOD]["outside_training_range"])
        self.assertGreaterEqual(small["ambiguity_g"], .4 * small["weight_g"])
        self.assertGreater(occluded["ambiguity_g"], small["ambiguity_g"])
        self.assertEqual(draft["prediction_g"], round(sum(i["weight_g"] for i in draft["instances"]), 2))
        for bound in range(2):
            self.assertEqual(draft["range_g"][bound],
                             round(sum(i["range_g"][bound] for i in draft["instances"]), 2))

    def test_only_selected_berries_in_mixed_photo_are_weighed(self):
        order = self.new(reference_policy="deepseek")
        pending = {
            "stage": "first", "image_width": 1200, "image_height": 800, "capture_token": "mixed",
            "fruit_selection_required": True, "quality": {"focus_ok": True, "exposure_ok": True},
            "model_version": "test-vision", "detected_species": "mixed",
            "reference_input_version": orders.REFERENCE_INPUT_VERSION,
            "reference_vision_signature": vision.reference_runtime_signature(),
            "detected_instances": [berry(), berry(2, label="orange"), berry(3)],
            "reference_options": [{"id": "r1", "label": "积木", "measurement_line": [[200, 600], [400, 600]]}],
        }
        order.update(status="need_reference", observations=[pending])
        with self.assertRaises(orders.Rejected):
            orders.select_fruit(order, {"capture_token": "mixed", "instance_ids": ["1", "2"]})
        selected = orders.select_fruit(order, {"capture_token": "mixed", "instance_ids": ["1", "3"]})
        obs = selected["observations"][-1]
        obs["reference_assist"] = {
            "source": "deepseek", "guided": True, "selection_revision": "selected",
            "reference_input_version": orders.REFERENCE_INPUT_VERSION, "capture_token": obs["capture_token"],
            "reference_id": "r1", "measured_length_mm": 40, "placement": "same_surface",
        }
        draft = orders.confirm_reference(selected, {
            "capture_token": obs["capture_token"], "reference_id": "r1", "selection_revision": "selected",
        })["draft"]
        self.assertEqual([item["instance_id"] for item in draft["instances"]], ["1", "3"])
        self.assertEqual(draft["primary_shape"], strawberry_mass.METHOD)
        self.assertAlmostEqual(draft["prediction_g"], 2 * strawberry_mass.predict(37, 32)["weight_g"], delta=.04)

    def test_impossible_dimensions_and_inconsistent_species_are_rejected(self):
        for item in (berry(2, 130, 100), berry(1, 50, 12), berry(label="apple")):
            with self.subTest(label=item["label"], box=item["box"]), self.assertRaises(orders.Rejected) as exc:
                self.manual([item])
            self.assertEqual(exc.exception.status, 422)

    def test_apple_cultivar_does_not_override_strawberry_model(self):
        result = self.manual([berry()], density_reference_id="apple-fuji-zhu2022")
        self.assertIsNone(result["draft"]["density"]["value_g_ml"])
        self.assertEqual(result["draft"]["density"]["id"], strawberry_mass.VERSION)
        with self.assertRaises(orders.Rejected):
            self.new(species="strawberry", density_reference_id="apple-fuji-zhu2022")
