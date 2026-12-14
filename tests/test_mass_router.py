import hashlib
import json
import math
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mass_pair_models
import mass_router
import server
from test_server_orders import ellipse


def example_order(jpeg):
    reference = {"measurement_line": [[100, 700], [450, 700]], "length_mm": 140,
                 "scale_mm_per_px": 0.4}
    instances = [{"label": "apple", "mask": ellipse(400, 400, 122, 115), "occluded": False}]
    return {
        "id": "test-order", "status": "awaiting_choice", "mode": "real", "species": "apple",
        "views": [{"image_index": 1, "image_id": hashlib.sha256(jpeg).hexdigest()}],
        "top_evidence": {"reference": reference, "instances": instances, "analysis_source": "auto_model",
                         "quality": {"focus_ok": True, "exposure_ok": True}},
        "draft": {"stage": "first", "prediction_g": 402, "range_g": [370, 450],
                  "reference": reference, "density": {"value_g_ml": 0.82}},
    }


class MassRouterTests(unittest.TestCase):
    def setUp(self):
        self.jpeg = b"local test picture bytes"
        self.order = example_order(self.jpeg)
        models = patch.object(mass_router.mass_pair_models, "available_models", return_value=set(mass_router.METHODS))
        models.start()
        self.addCleanup(models.stop)

    def stored_order(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        database = Path(folder.name) / "pair.sqlite3"
        server.init_db(database)
        db = sqlite3.connect(database)
        self.addCleanup(db.close)
        with db:
            db.execute("INSERT INTO orders(id,state,config) VALUES(?,?,?)",
                       (self.order["id"], json.dumps(self.order), "{}"))
            db.execute("INSERT INTO order_images(order_id,seq,jpeg) VALUES(?,?,?)",
                       (self.order["id"], 1, self.jpeg))
        return db

    def test_cloud_may_choose_any_two_eligible_models(self):
        scene = mass_router.scene_input(self.order)
        with patch.object(mass_router, "select_mass_pair", side_effect=[
            {"provider": "deepseek", "status": "ok", "selected": ["triposr", "moge2"], "reason": "shape"},
            {"provider": "deepseek", "status": "ok", "selected": ["dpf_nutrition", "csic_ridge"], "reason": "evidence"},
        ]) as choose, patch.object(mass_router.mass_pair_models, "predict", side_effect=[310, 270, 260, 284]) as predict:
            first = mass_router.run_pair(scene, self.jpeg)
            second = mass_router.run_pair(scene, self.jpeg)
        self.assertEqual((first["prediction_g"], first["gap_g"]), (290, 40))
        self.assertEqual(second["prediction_g"], 272)
        self.assertEqual([call.args[0] for call in predict.call_args_list],
                         ["triposr", "moge2", "dpf_nutrition", "csic_ridge"])
        self.assertEqual(len(choose.call_args.args[1]), 6)
        scores = choose.call_args.kwargs["pair_scores"]
        self.assertTrue(any(row["n"] == 19 and row["models"] == ["csic_ridge", "dpf_nutrition"]
                            for row in scores))
        self.assertTrue(any(row["n"] == 6 for row in scores))

    def test_no_reference_excludes_metric_methods_and_failed_run_has_no_mean(self):
        evidence = self.order.pop("top_evidence")
        self.order.update(status="need_reference", draft=None, observations=[{
            "stage": "first", "analysis_source": "auto_requested", "quality": evidence["quality"],
            "detected_instances": evidence["instances"],
        }])
        scene = mass_router.scene_input(self.order)
        self.assertEqual(set(mass_router.candidates_for(scene)), {"lian_dinov2", "dpf_nutrition"})
        with patch.object(mass_router, "select_mass_pair", return_value={"provider": "deepseek", "status": "timeout"}), \
                patch.object(mass_router.mass_pair_models, "predict", side_effect=[290, ValueError("failed")]):
            result = mass_router.run_pair(scene, self.jpeg)
        self.assertEqual((result["source"], result["status"], result["prediction_g"]),
                         ("local", "prediction_failed", None))

    def test_confirmed_pair_must_use_scale(self):
        scene = mass_router.scene_input(self.order)
        with patch.object(mass_router, "select_mass_pair", return_value={
            "provider": "deepseek", "status": "ok", "selected": ["dpf_nutrition", "lian_dinov2"],
            "reason": "both image-only",
        }), patch.object(mass_router.mass_pair_models, "predict", side_effect=[290, 270]):
            result = mass_router.run_pair(scene, self.jpeg)
        self.assertEqual((result["source"], result["prediction_g"]), ("local", 280))
        self.assertEqual(result["models"][0]["reference_mm"], 140)
        self.assertNotIn("reference_mm", result["models"][1])
        with patch.object(mass_router.mass_pair_models, "available_models", return_value=mass_router.IMAGE_ONLY_METHODS), \
                patch.object(mass_router, "select_mass_pair") as choose:
            self.assertFalse(mass_router.available())
            result = mass_router.run_pair(scene, self.jpeg)
        self.assertEqual((result["status"], result["prediction_g"]), ("insufficient_candidates", None))
        choose.assert_not_called()

    def test_outside_interval_switches_to_a_compatible_in_range_model(self):
        scene = mass_router.scene_input(self.order)
        self.assertEqual(scene["interval_evidence"]["geometry_range_g"], [370, 450])
        advice = {
            "provider": "deepseek", "status": "ok", "selected": ["moge2", "wur_radial"], "reason": "shape",
            "prediction_interval": {"lower_g": 320, "upper_g": 455, "nominal_probability": 0.8, "unit": "g"},
        }
        with patch.object(mass_router, "select_mass_pair", return_value=advice) as choose, \
                patch.object(mass_router.mass_pair_models, "predict", side_effect=[510, 390, 395]) as predict:
            result = mass_router.run_pair(scene, self.jpeg)

        self.assertEqual(choose.call_count, 1)
        self.assertEqual((result["status"], result["prediction_g"], result["gap_g"]), ("estimated", 392.5, 5))
        self.assertEqual(result["initial_selected"], ["moge2", "wur_radial"])
        self.assertEqual(result["selected"], ["wur_radial", "csic_ridge"])
        self.assertEqual([call.args[0] for call in predict.call_args_list], ["moge2", "wur_radial", "csic_ridge"])
        self.assertEqual([row["within_interval"] for row in result["attempted_models"]], [False, True, True])
        self.assertFalse(result["prediction_interval"]["calibrated"])
        self.assertEqual(result["prediction_interval"]["nominal_probability"], 0.8)
        self.assertTrue(all(row["reference_mm"] == 140 for row in result["models"]))
        self.assertTrue(all("interval_evidence" not in call.args[3] for call in predict.call_args_list))

    def test_in_range_image_only_models_do_not_replace_confirmed_metric_evidence(self):
        scene = mass_router.scene_input(self.order)
        advice = {
            "provider": "deepseek", "status": "ok", "selected": ["moge2", "lian_dinov2"], "reason": "shape",
            "prediction_interval": {"lower_g": 320, "upper_g": 455, "nominal_probability": 0.8, "unit": "g"},
        }
        weights = {"lian_dinov2": 350, "dpf_nutrition": 360}
        with patch.object(mass_router, "select_mass_pair", return_value=advice), \
                patch.object(mass_router.mass_pair_models, "predict", side_effect=lambda key, *_args, **_kw: weights.get(key, 600)):
            result = mass_router.run_pair(scene, self.jpeg)

        self.assertEqual((result["status"], result["prediction_g"], result["models"]), ("interval_unresolved", None, []))
        self.assertEqual({row["id"] for row in result["attempted_models"] if row["within_interval"]},
                         {"dpf_nutrition", "lian_dinov2"})

    def test_invalid_interval_preserves_normal_route(self):
        scene = mass_router.scene_input(self.order)
        for interval in (
            {"lower_g": 350, "upper_g": 420, "nominal_probability": 0.8, "unit": "kg"},
            {"lower_g": 390, "upper_g": 392, "nominal_probability": 0.8, "unit": "g"},
            {"lower_g": 10, "upper_g": 900, "nominal_probability": 0.8, "unit": "g"},
            {"lower_g": 330, "upper_g": math.inf, "nominal_probability": 0.8, "unit": "g"},
        ):
            with self.subTest(interval=interval):
                advice = {"provider": "deepseek", "status": "ok", "selected": ["moge2", "wur_radial"],
                          "reason": "shape", "prediction_interval": interval}
                with patch.object(mass_router, "select_mass_pair", return_value=advice), \
                        patch.object(mass_router.mass_pair_models, "predict", side_effect=[220, 240]) as predict:
                    result = mass_router.run_pair(scene, self.jpeg)
                self.assertEqual((result["status"], result["prediction_g"], result["interval_status"]),
                                 ("estimated", 230, "invalid"))
                self.assertNotIn("prediction_interval", result)
                self.assertEqual(predict.call_count, 2)

    def test_retired_calibration_pair_cannot_supply_interval_thresholds(self):
        before_change = mass_router.scene_input(self.order)
        self.assertIsNotNone(before_change["interval_evidence"])
        advice = {"provider": "deepseek", "status": "ok", "selected": ["moge2", "wur_radial"], "reason": "test",
                  "prediction_interval": {"lower_g": 320, "upper_g": 455, "nominal_probability": 0.8, "unit": "g"}}
        with patch.object(mass_pair_models, "available_models", return_value={"moge2", "wur_radial"}), \
                patch.object(mass_router, "select_mass_pair", return_value=advice) as choose, \
                patch.object(mass_pair_models, "predict", side_effect=[480, 520]):
            self.assertIsNone(mass_router.scene_input(self.order)["interval_evidence"])
            result = mass_router.run_pair(before_change, self.jpeg)
        self.assertIsNone(choose.call_args.kwargs["interval_evidence"])
        self.assertEqual((result["status"], result["prediction_g"]), ("estimated", 500))
        self.assertNotIn("prediction_interval", result)

    def test_route_replay_and_locked_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "pair.sqlite3"
            server.init_db(database)
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("INSERT INTO orders(id,state,config) VALUES(?,?,?)",
                           (self.order["id"], json.dumps(self.order), "{}"))
                db.execute("INSERT INTO order_images(order_id,seq,jpeg) VALUES(?,?,?)",
                           (self.order["id"], 1, self.jpeg))
                db.commit()
                with patch.object(mass_router, "select_mass_pair", return_value={
                    "provider": "deepseek", "status": "ok", "selected": ["csic_ridge", "lian_dinov2"], "reason": "test",
                }), patch.object(mass_router.mass_pair_models, "predict", side_effect=[300, 260]) as predict:
                    result, _ = server.mutate_order(db, "mass-route", self.order["id"], {"request_id": "m1"}, None)
                    db.commit()
                    repeated, _ = server.mutate_order(db, "mass-route", self.order["id"], {"request_id": "m2"}, None)
                    db.commit()
                    self.assertEqual(predict.call_count, 2)
                route = result["mass_route"]
                self.assertEqual(repeated["mass_route"]["token"], route["token"])
                with self.assertRaisesRegex(server.Problem, "双模型结果已失效"):
                    server.mutate_order(db, "close", self.order["id"], {"request_id": "old", "mass_route_token": "wrong"}, None)
                db.rollback()
                closed, _ = server.mutate_order(db, "close", self.order["id"],
                                                {"request_id": "valid", "mass_route_token": route["token"]}, None)
                self.assertEqual(closed["prediction_g"], 280)
                self.assertIsNone(closed["range_g"])
                self.assertEqual(closed["locked_evidence"]["mass_route"], route)

    def test_unused_side_and_oblique_leave_first_view_binding_intact(self):
        db = self.stored_order()
        oid = self.order["id"]
        _, _, image_id, fingerprint = server.mass_route_inputs(db, self.order)
        self.order.update(followups_used=1, observations=[dict(stage="side", accepted=False)],
                          mass_route=dict(policy_version=mass_router.POLICY_VERSION, reference_confirmed=True,
                                          image_id=image_id, binding=fingerprint, token="first-pair",
                                          status="estimated", prediction_g=166.13))
        self.order["views"].extend([dict(stage="side", image_index=2, used=False),
                                    dict(stage="oblique", image_index=3, used=False)])
        self.assertEqual(server.current_mass_route(db, self.order)["prediction_g"], 166.13)
        self.order["views"][1]["used"] = True
        self.assertIsNone(server.current_mass_route(db, self.order))
        self.order["views"][1]["used"] = False
        self.order["status"] = "need_reference"
        self.order["observations"][-1]["capture_token"] = "side-photo"
        with db:
            db.execute("UPDATE orders SET state=? WHERE id=?", (json.dumps(self.order), oid))
        guarded, _ = server.mutate_order(db, "close", oid, {"request_id": "keep-guarded",
                                           "expect_side_capture_token": "side-photo", "mass_route_token": "first-pair"}, None)
        self.assertEqual(guarded["prediction_g"], 166.13)
        db.rollback()
        with db:
            closed, _ = server.mutate_order(db, "close", oid, {"request_id": "keep-first"}, None)
        self.assertEqual(closed["prediction_g"], 166.13)
        self.assertEqual(closed["locked_evidence"]["mass_route"]["token"], "first-pair")

    def test_guarded_close_checks_pair_source_and_displayed_weight_before_locking(self):
        db = self.stored_order()
        oid = self.order["id"]
        _, _, image_id, fingerprint = server.mass_route_inputs(db, self.order)
        self.order.update(updated_at=server.stamp(), mass_route={
            "status": "estimated", "reference_confirmed": True, "policy_version": mass_router.POLICY_VERSION,
            "image_id": image_id, "binding": fingerprint, "token": "pair-1", "prediction_g": 166.13,
        })
        with db:
            db.execute("UPDATE orders SET state=? WHERE id=?", (json.dumps(self.order), oid))
        payload = {"request_id": "save", "expected_updated_at": self.order["updated_at"],
                   "expected_prediction_g": 166.13, "mass_route_token": "pair-1"}
        for bad in (dict(payload, mass_route_token=None), dict(payload, expected_prediction_g=402),
                    dict(payload, expected_prediction_g=166.14), dict(payload, expected_prediction_g=True)):
            with self.subTest(payload=bad), self.assertRaises(server.Problem) as conflict, db:
                server.mutate_order(db, "close", oid, bad, None)
            self.assertEqual(conflict.exception.status, 409)
        # Legacy callers can explicitly choose the geometry result by omitting the pair token.
        geometry, _ = server.mutate_order(db, "close", oid, {"request_id": "legacy"}, None)
        self.assertEqual(geometry["prediction_g"], 402)
        db.rollback()
        with db:
            saved, _ = server.mutate_order(db, "close", oid, payload, None)
        self.assertEqual(saved["prediction_g"], 166.13)
        with db:
            self.assertEqual(server.mutate_order(db, "close", oid, payload, None), (saved, 200))

    def test_side_keep_first_rejects_expired_pair_even_if_token_disappeared(self):
        self.order.update(status="need_reference", observations=[{"stage": "side", "capture_token": "side-2"}],
                          mass_route={"policy_version": "old", "token": "expired", "status": "estimated"})
        db = self.stored_order()
        with self.assertRaises(server.Problem) as conflict, db:
            server.mutate_order(db, "close", self.order["id"],
                                {"request_id": "side", "expect_side_capture_token": "side-2"}, None)
        self.assertEqual(conflict.exception.status, 409)

    def test_model_replacement_invalidates_replay_and_close_token(self):
        db = self.stored_order()
        order_id = self.order["id"]
        advice = {"provider": "deepseek", "status": "ok", "selected": ["csic_ridge", "moge2"], "reason": "test"}
        with patch.object(mass_pair_models, "runtime_signature", return_value=("initial",)) as runtime, \
                patch.object(mass_router, "select_mass_pair", return_value=advice), \
                patch.object(mass_pair_models, "predict", side_effect=[300, 260, 320, 280]) as predict:
            with db:
                result, _ = server.mutate_order(db, "mass-route", order_id, {"request_id": "m1"}, None)
            with db:
                replayed, _ = server.mutate_order(db, "mass-route", order_id, {"request_id": "m1"}, None)
            route = result["mass_route"]
            self.assertEqual(replayed["mass_route"], route)
            self.assertEqual(predict.call_count, 2)
            runtime.return_value = ("replacement",)
            self.assertNotIn("mass_route", server.current_order_response(db, dict(result)))
            with self.assertRaisesRegex(server.Problem, "双模型结果已失效"), db:
                server.mutate_order(db, "mass-route", order_id, {"request_id": "m1"}, None)
            with self.assertRaisesRegex(server.Problem, "双模型结果已失效"), db:
                server.mutate_order(db, "close", order_id,
                                    {"request_id": "old", "mass_route_token": route["token"]}, None)
            with db:
                fresh, _ = server.mutate_order(db, "mass-route", order_id, {"request_id": "m2"}, None)
            self.assertEqual(predict.call_count, 4)
            self.assertNotEqual(fresh["mass_route"]["token"], route["token"])
            self.assertEqual(fresh["mass_route"]["prediction_g"], 300)
            with db:
                db.execute("UPDATE order_images SET jpeg=? WHERE order_id=? AND seq=1", (b"changed JPEG", order_id))
            with self.assertRaisesRegex(server.Problem, "双模型结果已失效"), db:
                server.mutate_order(db, "mass-route", order_id, {"request_id": "m2"}, None)

    def test_stale_interval_failure_does_not_block_confirmed_geometry(self):
        db = self.stored_order()
        order_id = self.order["id"]
        _, _, image_id, fingerprint = server.mass_route_inputs(db, self.order)
        route = {"policy_version": mass_router.POLICY_VERSION, "reference_confirmed": True,
                 "image_id": image_id, "binding": fingerprint, "token": "pending", "status": "interval_unresolved"}
        with db:
            db.execute("UPDATE orders SET state=? WHERE id=?", (json.dumps(dict(self.order, mass_route=route)), order_id))
        with self.assertRaisesRegex(server.Problem, "未得到可靠重量"), db:
            server.mutate_order(db, "close", order_id, {"request_id": "fresh-interval"}, None)
        with patch.object(mass_pair_models, "runtime_signature", return_value=("replacement",)), db:
            result, _ = server.mutate_order(db, "close", order_id, {"request_id": "geometry"}, None)
        self.assertEqual(result["prediction_g"], self.order["draft"]["prediction_g"])
        self.assertNotIn("mass_route", result["locked_evidence"])

    def test_guided_reference_needs_current_input_version(self):
        self.order["reference_policy"] = "deepseek"
        with self.assertRaisesRegex(server.orders.Rejected, "当前参照流程"):
            mass_router.scene_input(self.order)
        version = server.orders.REFERENCE_INPUT_VERSION
        reference = self.order["top_evidence"]["reference"]
        reference["reference_input_version"] = version
        reference["reference_vision_signature"] = "old-detector"
        with self.assertRaisesRegex(server.orders.Rejected, "当前参照流程"):
            mass_router.scene_input(self.order)
        reference["reference_vision_signature"] = server.vision.reference_runtime_signature()
        self.assertEqual(mass_router.scene_input(self.order)["reference_input_version"], version)


class MassRuntimeTests(unittest.TestCase):
    def test_benchmark_checkpoint_is_not_a_serving_candidate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(mass_pair_models, "_root", return_value=Path(folder)):
            program, config = [Path(folder) / path for path in mass_pair_models.MODEL_FILES["csic_ridge"]]
            program.parent.mkdir()
            program.touch()
            config.write_text('{"status":"controlled_benchmark_only"}', encoding="utf-8")
            self.assertNotIn("csic_ridge", mass_pair_models.available_models())
            before = mass_pair_models.runtime_signature()
            config.write_text('{"status":"controlled_benchmark_only","other":"archive change"}', encoding="utf-8")
            self.assertEqual(before, mass_pair_models.runtime_signature())
            config.write_text('{"status":"released"}', encoding="utf-8")
            self.assertIn("csic_ridge", mass_pair_models.available_models())
            self.assertNotEqual(before, mass_pair_models.runtime_signature())

    def test_only_the_pinned_moge_sources_are_available_or_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = mass_pair_models.MODEL_FILES["moge2"]
            for path in paths[:2]:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).touch()
            with patch.object(mass_pair_models, "_root", return_value=root), \
                    patch.object(mass_pair_models, "_installed_packages", return_value=mass_pair_models.MODEL_PACKAGES["moge2"]):
                initial = mass_pair_models.runtime_signature()
                for path in ("MoGe-old/moge/model/v2.py", "utils3d-moge-old/utils3d_moge/__init__.py"):
                    artifact = root / mass_pair_models.MOGE / path
                    artifact.parent.mkdir(parents=True)
                    artifact.touch()
                self.assertEqual(mass_pair_models.runtime_signature(), initial)
                self.assertNotIn("moge2", mass_pair_models.available_models())
                for path in paths[2:]:
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).touch()
                self.assertIn("moge2", mass_pair_models.available_models())
                self.assertNotEqual(mass_pair_models.runtime_signature(), initial)

    def test_provider_model_and_credentials_change_the_opaque_binding(self):
        scene = mass_router.scene_input(example_order(b"test JPEG"))
        config = {"FRUIT_SCENE_CLOUD_PROVIDER": "deepseek", "FRUIT_SCENE_CLOUD_MODEL": "model-a",
                  "FRUIT_SCENE_CLOUD_API_KEY": "non-secret-fixture"}
        with patch.dict(os.environ, config, clear=True), patch.object(mass_pair_models, "runtime_signature", return_value=()):
            original = mass_router.binding(scene, "image")
            self.assertRegex(original, r"^[a-f0-9]{64}$")
            with patch.dict(os.environ, {"FRUIT_SCENE_CLOUD_MODEL": "model-b"}):
                self.assertNotEqual(original, mass_router.binding(scene, "image"))
            with patch.dict(os.environ, {"FRUIT_SCENE_CLOUD_API_KEY": "different-fixture"}):
                self.assertNotEqual(original, mass_router.binding(scene, "image"))
