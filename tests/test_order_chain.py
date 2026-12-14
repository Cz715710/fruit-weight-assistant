import math
import unittest
from pathlib import Path

import orders
import vision

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 1600
HEIGHT = 1200
REFERENCE_ID = "iso-id1-card-long"
REFERENCE_PX = 400.0


def context():
    return orders.load_context()


def ellipse(cx, cy, rx, ry, count=36):
    return [[cx + math.cos(2 * math.pi * index / count) * rx,
             cy + math.sin(2 * math.pi * index / count) * ry] for index in range(count)]


def instance(instance_id="i1", cx=500, cy=500, rx=100, ry=80, **extra):
    item = {
        "instance_id": instance_id,
        "mask": ellipse(cx, cy, rx, ry),
        "occluded": False,
        "occluded_side": "none",
    }
    item.update(extra)
    return item


def evidence(items, focus=True, exposure=True, source="manual", model_version=None):
    data = {
        "analysis_source": source,
        "reference": {"reference_id": REFERENCE_ID, "reference_length_px": REFERENCE_PX},
        "instances": items,
        "quality": {"focus_ok": focus, "exposure_ok": exposure},
    }
    if model_version is not None:
        data["model_version"] = model_version
    return data


def new_order(ctx, price=None):
    payload = {"mode": "real", "order_id": "ORDER-TEST-1", "species": "apple", "primary_shape": "revolved"}
    if price is not None:
        payload["unit_price_per_kg"] = price
    return orders.make_order(payload, ctx)


def capture(order, payload, analyze=None):
    return orders.capture(order, payload, b"jpeg", WIDTH, HEIGHT,
                          analyze or (lambda *args: (_ for _ in ()).throw(AssertionError("不应调用自动适配器"))))


def manual_body(items, stage="first", focus=True, exposure=True):
    return {"stage": stage, "analysis": "manual",
            "evidence": evidence(items, focus=focus, exposure=exposure)}


class GeometryTests(unittest.TestCase):
    def test_square_moments(self):
        metrics = orders.polygon_moments([(0, 0), (100, 0), (100, 100), (0, 100)])
        self.assertAlmostEqual(metrics["area_px"], 10000.0, places=3)
        self.assertAlmostEqual(metrics["major_diameter_px"], 200.0 / math.sqrt(3.0), delta=0.2)
        self.assertAlmostEqual(metrics["minor_diameter_px"], 200.0 / math.sqrt(3.0), delta=0.2)
        self.assertAlmostEqual(metrics["circularity"], math.pi / 4.0, places=4)

    def test_revolved_matches_ellipsoid_for_ellipse(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        estimate = orders.build_estimate(evidence([instance(rx=100, ry=80)]), spec, WIDTH, HEIGHT, "first")
        item = estimate["instances"][0]
        self.assertEqual(item["selected_shape"], "revolved")
        revolved = item["shapes"]["revolved"]
        ellipsoid = item["shapes"]["ellipsoid"]
        self.assertGreater(revolved["weight_g"], 0)
        self.assertLess(abs(revolved["weight_g"] - ellipsoid["weight_g"]), revolved["weight_g"] * 0.03)
        self.assertLess(revolved["reprojection_error_mm"], 1.0)

    def test_shape_comparison_and_unavailable_templates(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        estimate = orders.build_estimate(evidence([instance()]), spec, WIDTH, HEIGHT, "first")
        shapes = estimate["instances"][0]["shapes"]
        self.assertEqual(shapes["revolved"]["state"], "estimated")
        self.assertEqual(shapes["ellipsoid"]["state"], "estimated")
        self.assertEqual(shapes["single_template"]["state"], "unavailable")
        self.assertEqual(shapes["multi_template"]["state"], "unavailable")
        self.assertIn("未接入现场独立去皮复称真值", " ".join(estimate["limitations"]))

    def test_template_shapes_when_real_catalog_present(self):
        ctx = context()
        order = new_order(ctx)
        order["spec"]["templates"] = {
            "templates": [
                {"id": "t1", "species": "apple", "shape_factor": 0.52, "source": "fixture", "calibrated": False, "default": True},
                {"id": "t2", "species": "apple", "shape_factor": 0.50, "source": "fixture", "calibrated": False},
            ]
        }
        estimate = orders.build_estimate(evidence([instance()]), order["spec"], WIDTH, HEIGHT, "first")
        shapes = estimate["instances"][0]["shapes"]
        self.assertEqual(shapes["single_template"]["state"], "estimated")
        self.assertEqual(shapes["multi_template"]["state"], "estimated")
        self.assertFalse(shapes["single_template"]["calibrated"])

    def test_unregistered_reference_rejected(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        bad = evidence([instance()])
        bad["reference"]["reference_id"] = "not-registered"
        with self.assertRaises(orders.Rejected) as caught:
            orders.build_estimate(bad, spec, WIDTH, HEIGHT, "first")
        self.assertEqual(caught.exception.status, 422)
        self.assertIn("未登记", str(caught.exception))

    def test_mask_outside_image_rejected(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        bad = evidence([instance(cx=1590, rx=100)])
        with self.assertRaises(orders.Rejected) as caught:
            orders.build_estimate(bad, spec, WIDTH, HEIGHT, "first")
        self.assertEqual(caught.exception.status, 422)


class EvidenceTests(unittest.TestCase):
    def test_auto_requires_model_version_and_confidence(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        without_model = evidence([instance(confidence=0.9)], source="auto_model")
        with self.assertRaises(orders.Rejected):
            orders.build_estimate(without_model, spec, WIDTH, HEIGHT, "first")
        with_model = evidence([instance()], source="auto_model", model_version="fixture-v1")
        with self.assertRaises(orders.Rejected) as caught:
            orders.build_estimate(with_model, spec, WIDTH, HEIGHT, "first")
        self.assertIn("置信度", str(caught.exception))

    def test_manual_quality_must_be_explicit(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        bad = evidence([instance()])
        bad.pop("quality")
        with self.assertRaises(orders.Rejected):
            orders.build_estimate(bad, spec, WIDTH, HEIGHT, "first")

    def test_auto_missing_models_persists_blocked_state(self):
        ctx = context()
        order = new_order(ctx)
        def missing(*args):
            raise vision.MissingModels()
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, {"stage": "first", "analysis": "auto"}, analyze=missing)
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual(caught.exception.persist_state, "blocked_model_missing")
        self.assertTrue(caught.exception.data["missing_models"])

    def test_auto_reference_rejection_requests_need_reference_not_502(self):
        ctx = context()
        order = new_order(ctx)
        def missing_reference(*args):
            raise vision.VisionRejected(
                422, "已登记模板均未通过凸四角与尺度一致性验收",
                persist_state="need_reference",
                data={"vision_status": "reference_not_found",
                      "reference_candidates": [{"reference_id": "iso-id1-card-long",
                                                "confidence": 0.2, "state": "rejected"}]})
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, {"stage": "first", "analysis": "auto"}, analyze=missing_reference)
        self.assertEqual(caught.exception.status, 422)
        self.assertEqual(caught.exception.persist_state, "need_reference")
        self.assertEqual(caught.exception.data["order_state"], "need_reference")
        self.assertEqual(caught.exception.data["vision_status"], "reference_not_found")
        self.assertTrue(caught.exception.data["reference_candidates"])

        order["status"] = "need_reference"
        recovered, _ = capture(order, manual_body([instance()]))
        self.assertEqual(recovered["status"], "awaiting_choice")

    def test_auto_zero_fruit_requests_retake_not_502(self):
        ctx = context()
        order = new_order(ctx)
        def no_fruit(*args):
            raise vision.VisionRejected(
                422, "RT-DETR 未检测到 apple 整果实例",
                persist_state="need_retake",
                data={"vision_status": "no_instances",
                      "quality": {"focus_ok": True, "exposure_ok": True}})
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, {"stage": "first", "analysis": "auto"}, analyze=no_fruit)
        self.assertEqual(caught.exception.status, 422)
        self.assertEqual(caught.exception.persist_state, "need_retake")
        self.assertEqual(caught.exception.data["order_state"], "need_retake")

    def test_auto_side_rejection_keeps_awaiting_choice(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance()]))
        def side_reject(*args):
            raise vision.VisionRejected(422, "补拍参照缺失", persist_state="need_reference")
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, {"stage": "side", "analysis": "auto"}, analyze=side_reject)
        self.assertEqual(caught.exception.status, 422)
        self.assertEqual(caught.exception.persist_state, "awaiting_choice")
        self.assertIn("补拍未接受", str(caught.exception))

    def test_reference_candidate_confidence_is_preserved(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        data = evidence([instance(confidence=0.91)], source="auto_model", model_version="fixture-v1")
        data["reference"].update({
            "confidence": 0.82,
            "length_axis": "horizontal",
            "candidates": [
                {"reference_id": REFERENCE_ID, "state": "matched", "confidence": 0.82,
                 "inlier_ratio": 0.74, "scale_error": 0.034},
                {"reference_id": "iso-id1-card-short", "state": "rejected", "confidence": 0.31},
            ],
        })
        estimate = orders.build_estimate(data, spec, WIDTH, HEIGHT, "first")
        reference = estimate["reference"]
        self.assertEqual(reference["confidence"], 0.82)
        self.assertEqual(reference["length_axis"], "horizontal")
        self.assertEqual(len(reference["candidates"]), 2)
        self.assertEqual(reference["candidates"][0]["reference_id"], REFERENCE_ID)
        self.assertEqual(reference["candidates"][0]["inlier_ratio"], 0.74)


class LifecycleTests(unittest.TestCase):
    def test_guarded_keep_first_is_bound_to_pending_side_not_a_later_fusion(self):
        order, _ = capture(new_order(context()), manual_body([instance()]))
        first_weight = order["draft"]["prediction_g"]
        order.update(status="need_reference")
        order["observations"].append({"stage": "side", "capture_token": "side-photo"})
        keep = {"expect_side_capture_token": "side-photo", "expected_updated_at": order["updated_at"]}
        for bad in ({"expected_prediction_g": first_weight}, dict(keep, expect_side_capture_token="other"),
                    dict(keep, expect_side_capture_token=None), dict(keep, expected_updated_at="old")):
            with self.subTest(payload=bad), self.assertRaises(orders.Rejected) as conflict:
                orders.close_order(order, bad)
            self.assertEqual(conflict.exception.status, 409)
            self.assertIsNone(order["prediction_g"])
        self.assertEqual(orders.close_order(dict(order), keep)["prediction_g"], first_weight)
        # A second tab accepted the side shot. Reject even if its weight happened to be identical.
        order.update(status="awaiting_choice", draft=dict(order["draft"], stage="side"))
        with self.assertRaises(orders.Rejected) as conflict:
            orders.close_order(order, keep)
        self.assertEqual(conflict.exception.status, 409)
        self.assertEqual(order["status"], "awaiting_choice")

    def test_manual_capture_lock_verify_and_settlement(self):
        ctx = context()
        order = new_order(ctx, price=12.5)
        first = manual_body([instance("i1", 400, 400), instance("i2", 900, 500, rx=110, ry=90)])
        order, seq = capture(order, first)
        self.assertEqual(seq, 1)
        self.assertEqual(order["status"], "awaiting_choice")
        self.assertGreater(order["draft"]["prediction_g"], 0)
        self.assertEqual(order["draft"]["instance_count"], 2)
        self.assertTrue(order["draft"]["range_g"][0] < order["draft"]["prediction_g"] < order["draft"]["range_g"][1])
        self.assertEqual(order["analysis_source"], "manual")
        order = orders.close_order(order, {})
        self.assertEqual(order["status"], "locked")
        self.assertEqual(order["settlement"]["amount"],
                         round(order["prediction_g"] / 1000.0 * 12.5, 2))
        net = order["prediction_g"] + 3.0
        order = orders.verify_order(order, {"verification_source": "independent_scale", "tare_measured": True,
                                            "gross_g": net + 20.0, "tare_g": 20.0})
        self.assertEqual(order["status"], "verified")
        self.assertAlmostEqual(order["truth_g"], net, places=2)
        self.assertEqual(order["error_g"], 3.0)
        with self.assertRaises(orders.Rejected):
            orders.verify_order(order, {"verification_source": "independent_scale", "tare_measured": True,
                                        "gross_g": net, "tare_g": 0})

    def test_verify_requires_independent_scale_and_tare(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance()]))
        order = orders.close_order(order, {})
        for payload in (
            {"gross_g": 100, "tare_g": 5, "tare_measured": True},
            {"gross_g": 100, "tare_g": 5, "verification_source": "independent_scale"},
            {"gross_g": 100, "tare_g": 100, "verification_source": "independent_scale", "tare_measured": True},
        ):
            with self.assertRaises(orders.Rejected):
                orders.verify_order(order, payload)

    def test_premature_verify_rejected(self):
        ctx = context()
        order = new_order(ctx)
        with self.assertRaises(orders.Rejected) as caught:
            orders.verify_order(order, {"verification_source": "independent_scale", "tare_measured": True,
                                        "gross_g": 100, "tare_g": 0})
        self.assertEqual(caught.exception.status, 409)

    def test_quality_failure_requests_retake_without_using_followup(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance()], focus=False))
        self.assertEqual(order["status"], "need_retake")
        self.assertEqual(order["followups_used"], 0)
        with self.assertRaises(orders.Rejected):
            orders.close_order(order, {})
        order, _ = capture(order, manual_body([instance()]))
        self.assertEqual(order["status"], "awaiting_choice")

    def test_side_followup_only_once_and_height_changes_result(self):
        ctx = context()
        order = new_order(ctx)
        top = manual_body([instance("i1", 400, 420, rx=100, ry=80), instance("i2", 900, 460, rx=90, ry=75)])
        order, _ = capture(order, top)
        before = order["draft"]["prediction_g"]
        side = manual_body([instance("i1", 400, 420, rx=100, ry=100), instance("i2", 900, 460, rx=90, ry=86)], stage="side")
        order, seq = capture(order, side)
        self.assertEqual(seq, 2)
        self.assertEqual(order["followups_used"], 1)
        self.assertEqual(order["status"], "awaiting_choice")
        self.assertNotEqual(order["draft"]["prediction_g"], before)
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, side)
        self.assertEqual(caught.exception.status, 409)
        order = orders.close_order(order, {})
        self.assertEqual(order["status"], "locked")

    def test_side_instance_ids_must_match_first(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance("i1")]))
        side = manual_body([instance("i2")], stage="side")
        with self.assertRaises(orders.Rejected) as caught:
            capture(order, side)
        self.assertIn("编号", str(caught.exception))

    def test_followup_quality_failure_consumes_the_single_attempt(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance()]))
        side = manual_body([instance()], stage="side", exposure=False)
        order, _ = capture(order, side)
        self.assertEqual(order["status"], "awaiting_choice")
        self.assertEqual(order["followups_used"], 1)
        self.assertIn("不能再补拍", order["message"])

    def test_catalog_version_change_rejected(self):
        ctx = context()
        order = new_order(ctx)
        with self.assertRaises(orders.Rejected) as caught:
            orders.check_catalog(order, {"catalog_version": "other"})
        self.assertEqual(caught.exception.status, 409)


class RecommendationTests(unittest.TestCase):
    def test_smart_capture_saves_side_recommendation_target(self):
        order = orders.make_order({
            "mode": "practice", "order_id": "SMART-PRACTICE", "species": "apple", "primary_shape": "smart",
        }, context())
        order, sequence = capture(order, manual_body([instance(occluded=True, occluded_side="left")]))

        self.assertEqual(sequence, 1)
        self.assertEqual(order["status"], "awaiting_choice")
        self.assertEqual(order["recommendation"]["decision"], "followup")
        self.assertEqual(order["recommendation"]["target_instance_id"], "i1")
        self.assertIn("i1", order["message"])

    def test_ambiguity_versus_time_cost(self):
        ctx = context()
        order = new_order(ctx)
        order, _ = capture(order, manual_body([instance("i1", 420, 430, rx=300, ry=250),
                                               instance("i2", 1080, 460, rx=280, ry=230)]))
        recommendation = order["recommendation"]
        self.assertEqual(recommendation["decision"], "followup")
        self.assertIn(recommendation["target_instance_id"], ("i1", "i2"))
        self.assertIn(recommendation["side"], ("left", "right"))
        self.assertGreater(recommendation["net_benefit_g"], 0)
        order["spec"]["config"]["time_cost_g_per_s"] = 1000.0
        expensive = orders.recommend_followup(order["draft"], order)
        self.assertEqual(expensive["decision"], "none")

    def test_occluded_instance_has_larger_ambiguity(self):
        ctx = context()
        spec = new_order(ctx)["spec"]
        clear = orders.build_estimate(evidence([instance("i1")]), spec, WIDTH, HEIGHT, "first")
        hidden = orders.build_estimate(evidence([instance("i1", occluded=True, occluded_side="left")]),
                                       spec, WIDTH, HEIGHT, "first")
        self.assertGreater(hidden["instances"][0]["ambiguity_g"], clear["instances"][0]["ambiguity_g"])


if __name__ == "__main__":
    unittest.main()
