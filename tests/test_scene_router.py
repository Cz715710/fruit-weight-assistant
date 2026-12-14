import copy
import unittest
from unittest.mock import patch

import orders
import scene_router
import vision
from test_order_chain import HEIGHT, WIDTH, evidence, instance, manual_body


def smart_order():
    return orders.make_order(
        {"mode": "real", "order_id": "scene-test", "species": "apple", "primary_shape": "smart"},
        orders.load_context(),
    )


def rotate_fixture():
    return {
        "occluded": False, "confidence": 0.95, "sam_iou": 0.98, "roundness": 0.79,
        "dimensions_mm": {"major": 69.0, "minor": 60.0, "thickness": 64.0},
        "shapes": {
            "revolved": {"weight_g": 95.0, "volume_ml": 115.0},
            "ellipsoid": {"weight_g": 100.0, "volume_ml": 122.0, "reprojection_error_mm": 4.0},
        },
    }


class SceneRoutingTests(unittest.TestCase):
    def test_regular_round_fruit_blends_and_lock_records_why(self):
        order = smart_order()
        order, _ = orders.capture(order, manual_body([instance(rx=100, ry=98)]), b"jpeg",
                                  WIDTH, HEIGHT, None)
        draft = order["draft"]
        fruit = draft["instances"][0]
        self.assertEqual(fruit["selected_shape"], "geometry_mean")
        self.assertEqual(draft["routing"]["methods"], {"geometry_mean": 1})
        self.assertEqual(fruit["shapes"]["geometry_mean"]["weights"], {"revolved": 0.5, "ellipsoid": 0.5})
        self.assertAlmostEqual(fruit["weight_g"], (fruit["shapes"]["revolved"]["weight_g"]
                                                 + fruit["shapes"]["ellipsoid"]["weight_g"]) / 2, delta=0.01)
        frozen = orders.close_order(order, {})
        self.assertEqual(frozen["locked_evidence"]["routing"]["instances"][0]["reason_code"], "regular_agreement")
        self.assertEqual(frozen["prediction_g"], draft["prediction_g"])

    def test_cloud_cannot_override_occlusion_or_model_disagreement(self):
        advice = {"provider": "deepseek", "status": "ok", "scene": "regular", "suggestion": "use_geometry"}
        fruit = rotate_fixture()
        fruit["occluded"] = True
        selected, route = scene_router.choose_geometry(fruit, advice, "first")
        self.assertEqual((selected, route["reason_code"], route["recommend_side"]),
                         ("revolved", "weak_contour", True))
        fruit["occluded"] = False
        fruit["shapes"]["ellipsoid"]["weight_g"] = 120.0
        selected, route = scene_router.choose_geometry(fruit, advice, "first")
        self.assertEqual((selected, route["reason_code"]), ("revolved", "methods_disagree"))

    def test_cloud_can_only_recommend_borderline_review(self):
        advice = {"provider": "modelarts", "status": "ok", "scene": "irregular", "suggestion": "ask_for_side"}
        picked, route = scene_router.choose_geometry(rotate_fixture(), advice, "first")
        self.assertEqual((picked, route["reason_code"], route["recommend_side"]),
                         ("revolved", "advisory_review", True))
        picked, route = scene_router.choose_geometry(rotate_fixture(), {"status": "timeout"}, "first")
        self.assertEqual((picked, route["reason_code"], route["recommend_side"]),
                         ("revolved", "contour_geometry", False))
        _, route = scene_router.choose_geometry(rotate_fixture(), advice, "side")
        self.assertFalse(route["recommend_side"])

    def test_neighbor_contact_triggers_side_check_without_claiming_occlusion(self):
        first = instance(cx=500, cy=500, rx=100, ry=100)
        second = instance("i2", cx=650, cy=625, rx=100, ry=100)
        self.assertEqual(scene_router.close_contours([first, second]), {"i1", "i2"})
        selected, route = scene_router.choose_geometry(rotate_fixture(), {}, "first", touching=True)
        self.assertEqual((selected, route["reason_code"], route["recommend_side"]),
                         ("revolved", "touching_contours", True))

    @patch("scene_router.advisory")
    def test_unscaled_photo_reports_route_and_never_returns_grams(self, advisory):
        advisory.return_value = {"provider": "modelarts", "status": "ok", "scene": "regular", "suggestion": "use_geometry"}
        body = {"stage": "first", "analysis": "auto"}
        order = smart_order()
        result = {
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_instances": [instance(label="apple")],
            "reference_options": [],
        }
        with self.assertRaises(orders.Rejected) as caught:
            def analyze(*args):
                raise vision.VisionRejected(422, "未找到参照", persist_state="need_reference", data=result)
            orders.capture(order, body, b"jpeg", WIDTH, HEIGHT, analyze)
        self.assertEqual(caught.exception.persist_state, "need_reference")
        self.assertEqual(caught.exception.data["routing"]["reference_state"], "missing")
        self.assertIsNone(order.get("draft"))
        features, _, _, allowed = advisory.call_args.args
        self.assertEqual(features["reference_state"], "missing")
        self.assertFalse(allowed)

    @patch("scene_router.advisory")
    def test_bad_image_skips_cloud_and_manual_evidence_cannot_override_it(self, advisory):
        def analyze(*args):
            raise vision.VisionRejected(
                422, "失焦", persist_state="need_retake",
                data={"quality": {"focus_ok": False, "exposure_ok": True}},
            )
        with self.assertRaises(orders.Rejected):
            orders.capture(smart_order(), {"stage": "first", "analysis": "auto"},
                           b"jpeg", WIDTH, HEIGHT, analyze)
        manual = manual_body([instance(rx=100, ry=100)])
        manual["evidence"]["scene_advice"] = {"provider": "deepseek", "status": "ok"}
        updated, _ = orders.capture(smart_order(), copy.deepcopy(manual), b"jpeg", WIDTH, HEIGHT, None)
        self.assertEqual(updated["draft"]["routing"]["advice"]["status"], "disabled")
        advisory.assert_not_called()

    @patch("scene_router.advisory", return_value={"provider": "deepseek", "status": "timeout"})
    def test_cloud_timeout_falls_back_through_a_real_smart_capture(self, advisory):
        supplied = evidence([instance(rx=100, ry=100, label="apple", confidence=0.92)],
                            source="auto_model", model_version="fixture")
        updated, _ = orders.capture(smart_order(), {"stage": "first", "analysis": "auto"},
                                   b"jpeg", WIDTH, HEIGHT, lambda *args: supplied)
        self.assertGreater(updated["draft"]["prediction_g"], 0)
        self.assertEqual(updated["draft"]["routing"]["advice"]["status"], "timeout")
        self.assertEqual(updated["draft"]["instances"][0]["selected_shape"], "geometry_mean")
        self.assertFalse(advisory.call_args.args[3])
