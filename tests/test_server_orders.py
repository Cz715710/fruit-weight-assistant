import base64
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from unittest.mock import patch

import orders
import server
from fruit_storage import session
from model import load_config


def jpeg_data(width=1600, height=1200):
    sof = (b"\xff\xc0" + struct.pack(">H", 17) + b"\x08" +
           struct.pack(">HH", height, width) + b"\x03" + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01")
    payload = b"\xff\xd8" + sof + b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00" + b"\xff\xd9"
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")


def ellipse(cx, cy, rx, ry, count=36):
    return [[cx + math.cos(2 * math.pi * index / count) * rx,
             cy + math.sin(2 * math.pi * index / count) * ry] for index in range(count)]


def fruit(instance_id="i1", cx=420, cy=420, rx=105, ry=85, **extra):
    item = {"instance_id": instance_id, "mask": ellipse(cx, cy, rx, ry),
            "occluded": False, "occluded_side": "none"}
    item.update(extra)
    return item


class ServerOrderTests(unittest.TestCase):
    def database_target(self):
        return Path(self.temp.name) / "fruit.sqlite3"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = self.database_target()
        self.previous_vision = os.environ.pop("FRUIT_VISION_PYTHON", None)
        self.previous_rtdetr = os.environ.pop("FRUIT_RTDETR_DIR", None)
        self.previous_sam2 = os.environ.pop("FRUIT_SAM2_DIR", None)
        context = orders.load_context()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.API)
        self.httpd.database = self.database
        self.httpd.config = load_config()
        self.httpd.public_origin = None
        self.httpd.order_catalog = context["references"]
        self.httpd.order_density = context["density"]
        self.httpd.order_templates = context["templates"]
        self.httpd.order_config = context["config"]
        server.init_db(self.database)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:{}".format(self.httpd.server_port)
        self.opener = build_opener(ProxyHandler({}))
        self.counter = 0

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(3)
        self.temp.cleanup()
        if self.previous_vision is not None:
            os.environ["FRUIT_VISION_PYTHON"] = self.previous_vision
        else:
            os.environ.pop("FRUIT_VISION_PYTHON", None)
        if self.previous_rtdetr is not None:
            os.environ["FRUIT_RTDETR_DIR"] = self.previous_rtdetr
        else:
            os.environ.pop("FRUIT_RTDETR_DIR", None)
        if self.previous_sam2 is not None:
            os.environ["FRUIT_SAM2_DIR"] = self.previous_sam2
        else:
            os.environ.pop("FRUIT_SAM2_DIR", None)

    def rid(self, label):
        self.counter += 1
        return "{}-{}".format(label, self.counter)

    def call(self, method, path, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            response = self.opener.open(request, timeout=10)
            body = response.read()
            return response.status, body, response.headers.get("Content-Type", "")
        except HTTPError as exc:
            return exc.code, exc.read(), exc.headers.get("Content-Type", "")

    def json_call(self, method, path, payload=None):
        status, body, _ = self.call(method, path, payload)
        try:
            data = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self.fail("响应不是 JSON：{} {}".format(status, body[:200]))
        return status, data

    def create_order(self, mode="real", price=None, species="apple", density_reference_id=None):
        payload = {"order_id": "ORDER-{}".format(self.rid("create")), "mode": mode,
                   "species": species, "primary_shape": "revolved", "request_id": self.rid("create-rid")}
        if price is not None:
            payload["unit_price_per_kg"] = price
        if density_reference_id is not None:
            payload["density_reference_id"] = density_reference_id
        status, order = self.json_call("POST", "/api/orders", payload)
        self.assertEqual(status, 201, order)
        return order

    def capture_payload(self, stage="first", analysis="manual", focus=True, exposure=True,
                        items=None, reference_px=400.0):
        evidence = {
            "reference": {"reference_id": "iso-id1-card-long", "reference_length_px": reference_px},
            "instances": items or [fruit()],
            "quality": {"focus_ok": focus, "exposure_ok": exposure},
        }
        return {"stage": stage, "analysis": analysis, "image_data": jpeg_data(),
                "evidence": evidence, "request_id": self.rid("capture")}

    def test_health_legacy_task_and_get(self):
        status, data = self.json_call("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        create = {"mode": "real", "object_id": "LEGACY-1", "policy": "rule", "request_id": self.rid("legacy")}
        status, task = self.json_call("POST", "/api/tasks", create)
        self.assertEqual(status, 201, task)
        self.assertEqual(task["status"], "open")
        status, loaded = self.json_call("GET", "/api/tasks/{}".format(task["id"]))
        self.assertEqual(status, 200)
        self.assertEqual(loaded["id"], task["id"])

    def test_order_summary_exposes_only_saved_predictions_and_first_photo(self):
        endpoint = "/api/orders/summary"
        self.assertEqual(self.json_call("GET", endpoint), (200, {"orders": []}))
        first = self.create_order()
        url = "/api/orders/" + first["id"]
        status, captured = self.json_call("POST", url + "/capture", self.capture_payload())
        self.assertEqual(status, 200, captured)
        self.assertGreater(captured["draft"]["prediction_g"], 0)
        expected = {key: captured[key] for key in ("id", "order_id", "mode", "status", "species", "created_at")}
        expected.update(prediction_g=None, detected_species=None, has_photo=True)
        self.assertEqual(self.json_call("GET", endpoint), (200, {"orders": [expected]}))
        status, locked = self.json_call("POST", url + "/close", {"request_id": self.rid("save")})
        self.assertEqual(status, 200, locked)
        expected.update(status="locked", prediction_g=locked["prediction_g"])
        self.assertEqual(self.json_call("GET", endpoint), (200, {"orders": [expected]}))

        second = self.create_order(mode="practice")
        status, verified = self.json_call("POST", url + "/verify", {
            "request_id": self.rid("verify"), "gross_g": locked["prediction_g"] + 1, "tare_g": 0,
            "verification_source": "independent_scale", "tare_measured": True,
        })
        self.assertEqual(status, 200, verified)
        expected["status"] = "verified"
        newest = {key: second[key] for key in ("id", "order_id", "mode", "status", "species", "created_at")}
        newest.update(prediction_g=None, detected_species=None, has_photo=False)
        self.assertEqual(self.json_call("GET", endpoint), (200, {"orders": [newest, expected]}))
        status, full = self.json_call("GET", "/api/orders")
        self.assertEqual(status, 200)
        self.assertIn("locked_evidence", full["orders"][1])

    def test_order_summary_ignores_old_route_and_side_photo(self):
        order = self.create_order(species="auto")
        order.update(status="need_reference", prediction_g=123, mass_route={"token": "old"},
                     observations=[{"detected_species": "apple"}, {"detected_species": "orange"}])
        with session(self.database) as db:
            db.execute("UPDATE orders SET state=? WHERE id=?", (server.pack(order), order["id"]))
            db.execute("INSERT INTO order_images VALUES (?,2,?)", (order["id"], b"only side"))
        with patch.object(server, "current_order_response", side_effect=AssertionError), \
                patch.object(server, "current_mass_route", side_effect=AssertionError):
            status, result = self.json_call("GET", "/api/orders/summary")
        self.assertEqual(status, 200, result)
        entry, = result["orders"]
        self.assertEqual(entry["detected_species"], "orange")
        self.assertIsNone(entry["prediction_g"])
        self.assertIs(entry["has_photo"], False)
        self.assertNotIn("mass_route", entry)
        self.assertNotIn("observations", entry)

    def test_confirmed_fuji_changes_mass_not_geometry_and_freezes_provenance(self):
        fuji_id = "apple-fuji-zhu2022"
        status, configuration = self.json_call("GET", "/api/config")
        self.assertEqual(status, 200)
        catalog = configuration["density_catalog"]
        self.assertEqual({row["id"] for row in catalog["choices"]}, {fuji_id, "orange-navel-dirpan2015"})
        default_order = self.create_order()
        fuji_order = self.create_order(density_reference_id=fuji_id)
        estimates = []
        for order in (default_order, fuji_order):
            url = "/api/orders/" + order["id"]
            status, data = self.json_call("POST", url + "/capture", self.capture_payload())
            self.assertEqual(status, 200, data)
            estimates.append(data["draft"])
        default, fuji = estimates
        self.assertEqual((default["density"]["value_g_ml"], fuji["density"]["value_g_ml"]), (0.82, 0.915))
        self.assertEqual(default["density"]["selection"]["basis"], "species_default")
        self.assertEqual(fuji["density"]["selection"]["basis"], "confirmed_cultivar")
        self.assertEqual(fuji["density"]["catalog_version"], catalog["version"])
        self.assertEqual(fuji["density"]["provenance"]["source_id"], "D01")
        self.assertEqual(default["instances"][0]["shapes"]["revolved"]["volume_ml"],
                         fuji["instances"][0]["shapes"]["revolved"]["volume_ml"])
        self.assertAlmostEqual(fuji["prediction_g"], default["prediction_g"] * 0.915 / 0.82, delta=.03)

        url = "/api/orders/" + fuji_order["id"]
        status, locked = self.json_call("POST", url + "/close", {"request_id": self.rid("lock-fuji")})
        self.assertEqual(status, 200, locked)
        self.httpd.order_density["by_id"][fuji_id]["value_g_ml"] = 0.973
        self.assertEqual(self.json_call("GET", url)[1]["locked_evidence"]["density"], fuji["density"])

    def test_auto_density_selection_applies_only_to_its_species(self):
        fuji_id = "apple-fuji-zhu2022"
        for observed, rho, basis in (("apple", .915, "confirmed_cultivar"),
                                     ("orange", .94025, "species_default_mismatch")):
            with self.subTest(observed=observed):
                order = self.create_order(species="auto", density_reference_id=fuji_id)
                url = "/api/orders/" + order["id"] + "/capture"
                status, data = self.json_call("POST", url, dict(self.capture_payload(), manual_species=observed))
                self.assertEqual(status, 200, data)
                density = data["draft"]["density"]
                self.assertEqual((density["value_g_ml"], density["selection"]["basis"]), (rho, basis))
        for invalid_id in ("not-in-catalog", fuji_id):
            status, result = self.json_call("POST", "/api/orders", {
                "order_id": self.rid("wrong-cultivar"), "mode": "real", "species": "orange",
                "density_reference_id": invalid_id, "request_id": self.rid("wrong-cultivar-request"),
            })
            self.assertEqual(status, 422, result)

    def test_in_progress_order_uses_its_density_catalog_snapshot(self):
        old_order = self.create_order()
        old_catalog_version = old_order["spec"]["density_catalog_version"]
        self.httpd.order_density["catalog_version"] = "updated-after-order-creation"
        self.httpd.order_density["by_id"]["apple-zhang2019-cross-cultivar"]["value_g_ml"] = .87
        new_order = self.create_order()
        for order, expected_value, expected_version in (
                (old_order, .82, old_catalog_version),
                (new_order, .87, "updated-after-order-creation")):
            url = "/api/orders/" + order["id"] + "/capture"
            status, data = self.json_call("POST", url, self.capture_payload())
            self.assertEqual(status, 200, data)
            density = data["draft"]["density"]
            self.assertEqual((density["value_g_ml"], density["catalog_version"]), (expected_value, expected_version))

    def test_legacy_observe_still_locks(self):
        create = {"mode": "real", "object_id": "LEGACY-2", "policy": "rule", "request_id": self.rid("legacy2")}
        status, task = self.json_call("POST", "/api/tasks", create)
        self.assertEqual(status, 201, task)
        observe = {
            "request_id": self.rid("legacy-observe"), "view": "top",
            "supported": True, "same_object": True, "reference_ok": True,
            "image_data": jpeg_data(),
            "measurement": {"reference_mm": 85.6, "reference_px": 400.0,
                            "width_px": 500.0, "height_px": 450.0},
        }
        status, updated = self.json_call("POST", "/api/tasks/{}/observe".format(task["id"]), observe)
        self.assertEqual(status, 200, updated)
        self.assertEqual(updated["status"], "locked")
        self.assertGreater(updated["prediction_g"], 0)

    def test_manual_order_capture_close_verify_and_idempotency(self):
        order = self.create_order(price=12.5)
        payload = self.capture_payload(items=[fruit("i1", 420, 420), fruit("i2", 860, 500, 110, 90)])
        status, captured = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), payload)
        self.assertEqual(status, 200, captured)
        self.assertEqual(captured["status"], "awaiting_choice")
        self.assertEqual(captured["analysis_source"], "manual")
        self.assertGreater(captured["draft"]["prediction_g"], 0)
        observation_count = len(captured["observations"])

        status, replay = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), payload)
        self.assertEqual(status, 200, replay)
        self.assertEqual(replay["id"], captured["id"])
        self.assertEqual(len(replay["observations"]), observation_count)

        conflict = dict(payload)
        conflict["evidence"] = dict(payload["evidence"], quality={"focus_ok": False, "exposure_ok": True})
        status, data = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), conflict)
        self.assertEqual(status, 409, data)

        status, locked = self.json_call("POST", "/api/orders/{}/close".format(order["id"]),
                                       {"request_id": self.rid("close"), "currency": "CNY"})
        self.assertEqual(status, 200, locked)
        self.assertEqual(locked["status"], "locked")
        self.assertGreater(locked["settlement"]["amount"], 0)
        self.assertEqual(locked["review"]["b09"], "insufficient_field_evidence")

        net = locked["prediction_g"] + 2.0
        verify = {"request_id": self.rid("verify"), "gross_g": net + 30.0, "tare_g": 30.0,
                  "verification_source": "independent_scale", "tare_measured": True}
        status, verified = self.json_call("POST", "/api/orders/{}/verify".format(order["id"]), verify)
        self.assertEqual(status, 200, verified)
        self.assertEqual(verified["status"], "verified")
        self.assertAlmostEqual(verified["truth_g"], net, places=2)
        self.assertEqual(verified["error_g"], 2.0)

        status, image, mime = self.call("GET", "/api/orders/{}/images/1.jpg".format(order["id"]))
        self.assertEqual(status, 200)
        self.assertEqual(mime, "image/jpeg")
        self.assertTrue(image.startswith(b"\xff\xd8"))

    @patch.object(orders, "stamp", return_value="2026-01-01T00:00:00.000+00:00")
    def test_guarded_close_and_concurrent_verification_retries(self, _stamp):
        order = self.create_order()
        url = "/api/orders/" + order["id"]
        _, first = self.json_call("POST", url + "/capture", self.capture_payload())
        _, side = self.json_call("POST", url + "/capture", self.capture_payload(stage="side"))
        self.assertNotEqual(first["updated_at"], side["updated_at"])
        weight = side["draft"]["prediction_g"]
        save = {"request_id": "save", "expected_updated_at": side["updated_at"], "expected_prediction_g": weight}
        for bad in (dict(save, expected_updated_at=first["updated_at"]), dict(save, expected_prediction_g=weight + 1)):
            self.assertEqual(self.json_call("POST", url + "/close", bad)[0], 409)
        self.assertEqual(self.json_call("GET", url)[1], side)
        status, locked = self.json_call("POST", url + "/close", save)
        self.assertEqual(status, 200, locked)
        self.assertEqual(locked["prediction_g"], weight)
        self.assertEqual(self.json_call("POST", url + "/close", save), (200, locked))
        verify = {"request_id": "verify", "expected_updated_at": locked["updated_at"], "gross_g": 150,
                  "verification_source": "independent_scale", "tare_measured": True}
        stale = dict(verify, expected_updated_at=side["updated_at"])
        self.assertEqual(self.json_call("POST", url + "/verify", stale)[0], 409)
        status, verified = self.json_call("POST", url + "/verify", verify)
        self.assertEqual(status, 200, verified)
        changes = [dict(verify, request_id=f"amend-{g}", gross_g=g, reason="复称更正",
                        expected_updated_at=verified["updated_at"]) for g in (155, 160)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda body: self.json_call("POST", url + "/amend-verify", body), changes))
        self.assertEqual(sorted(status for status, _ in results), [200, 409])
        i = next(i for i, result in enumerate(results) if result[0] == 200)
        saved = results[i][1]
        self.assertEqual(saved["truth_g"], changes[i]["gross_g"])
        self.assertEqual(len(saved["verification_revisions"]), 1)
        self.assertEqual(self.json_call("POST", url + "/amend-verify", changes[i]), (200, saved))
        self.assertEqual(self.json_call("GET", url), (200, saved))

    def test_auto_missing_models_then_manual_fallback(self):
        order = self.create_order()
        auto = {"stage": "first", "analysis": "auto", "image_data": jpeg_data(),
                "request_id": self.rid("auto")}
        status, data = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), auto)
        self.assertEqual(status, 503, data)
        self.assertEqual(data["order_state"], "blocked_model_missing")
        self.assertTrue(data["missing_models"])
        status, replay = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), auto)
        self.assertEqual(status, 503, replay)
        self.assertEqual(replay["order_state"], "blocked_model_missing")
        status, blocked = self.json_call("GET", "/api/orders/{}".format(order["id"]))
        self.assertEqual(status, 200)
        self.assertEqual(blocked["status"], "blocked_model_missing")
        self.assertTrue(blocked["missing_models"])
        self.assertEqual(len(blocked["observations"]), 1)

        manual = self.capture_payload()
        status, recovered = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), manual)
        self.assertEqual(status, 200, recovered)
        self.assertEqual(recovered["status"], "awaiting_choice")
        self.assertEqual(recovered["analysis_source"], "manual")

    def test_quality_retake_and_single_followup(self):
        order = self.create_order()
        bad = self.capture_payload(focus=False)
        status, retake = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), bad)
        self.assertEqual(status, 200, retake)
        self.assertEqual(retake["status"], "need_retake")
        self.assertEqual(retake["followups_used"], 0)
        self.assertEqual(retake["observations"][0]["accepted"], False)

        status, accepted = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]),
                                          self.capture_payload(items=[fruit("i1"), fruit("i2", 860, 500)]))
        self.assertEqual(status, 200, accepted)
        self.assertEqual(accepted["status"], "awaiting_choice")

        side = self.capture_payload(stage="side", items=[fruit("i1", ry=95), fruit("i2", 860, 500, ry=92)])
        status, followed = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), side)
        self.assertEqual(status, 200, followed)
        self.assertEqual(followed["followups_used"], 1)
        self.assertEqual(followed["status"], "awaiting_choice")

        second = dict(side)
        second["request_id"] = self.rid("second-side")
        status, data = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), second)
        self.assertEqual(status, 409, data)

    def test_premature_verify_and_locked_only_close(self):
        order = self.create_order()
        status, data = self.json_call("POST", "/api/orders/{}/verify".format(order["id"]),
                                      {"request_id": self.rid("early"), "gross_g": 100, "tare_g": 0,
                                       "verification_source": "independent_scale", "tare_measured": True})
        self.assertEqual(status, 409, data)
        status, data = self.json_call("POST", "/api/orders/{}/close".format(order["id"]),
                                      {"request_id": self.rid("early-close")})
        self.assertEqual(status, 409, data)

    def test_mobile_page_config_and_references(self):
        status, page, _ = self.call("GET", "/order.html")
        self.assertEqual(status, 200)
        self.assertIn("水果拍照估重", page.decode("utf-8"))
        self.assertIn("保存估重", page.decode("utf-8"))
        self.assertNotIn("复称", page.decode("utf-8"))
        self.assertRegex(page.decode("utf-8"), r'<button\b[^>]*id="verifyWeight"[^>]*\bhidden\b')
        self.assertRegex(page.decode("utf-8"), r'<div\b[^>]*id="weighed"[^>]*\bhidden\b')
        self.assertIn('id="verifyForm"', page.decode("utf-8"))
        status, current = self.json_call("GET", "/api/config")
        self.assertEqual(status, 200)
        self.assertTrue(current["order_api"])
        vision_state = current["vision"]
        self.assertTrue(vision_state["adapter_available"])
        self.assertTrue(str(vision_state["adapter"]).endswith("vision_adapter.py"))
        self.assertIs(vision_state["models_ready"], False)
        self.assertFalse(vision_state["ready"])
        self.assertTrue(vision_state["missing_models"])
        self.assertIn("template-not-registered",
                      [item.get("state") for item in vision_state["missing_models"]])
        self.assertTrue(current["references"])
        status, catalog = self.json_call("GET", "/api/references")
        self.assertEqual(status, 200)
        self.assertIn("iso-id1-card-long", [item["id"] for item in catalog["registrations"]])
        status, home_page, _ = self.call("GET", "/")
        self.assertEqual((status, home_page), (200, page))
        status, legacy_page, _ = self.call("GET", "/index.html")
        self.assertEqual(status, 200)
        self.assertIn("估重与复称测量台", legacy_page.decode("utf-8"))

    def install_adapter(self, result):
        adapter = Path(self.temp.name) / "fake_vision_{}.py".format(self.rid("adapter"))
        adapter.write_text(
            "import json, sys\n"
            "json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
            "json.dump({!r}, sys.stdout)\n".format(result),
            encoding="utf-8")
        os.environ["FRUIT_VISION_PYTHON"] = str(adapter)
        return adapter

    def post_auto(self, order_id):
        payload = {"stage": "first", "analysis": "auto", "image_data": jpeg_data(),
                   "request_id": self.rid("auto-reject")}
        return self.json_call("POST", "/api/orders/{}/capture".format(order_id), payload)

    def test_auto_reference_rejection_is_need_reference_not_502(self):
        preview = {"label": "orange", "confidence": 0.92, "box": [130, 100, 310, 282],
                   "mask": [[135, 140], [195, 100], [303, 182], [189, 268]]}
        self.install_adapter({
            "schema": 1,
            "status": "reference_not_found",
            "reason": "已登记模板均未通过凸四角与尺度一致性验收",
            "quality": {"focus_ok": True, "exposure_ok": True, "focus_score": 88.0},
            "reference": {"state": "not_found", "candidates": [
                {"reference_id": "iso-id1-card-long", "state": "rejected", "confidence": 0.2}]},
            "instances": [preview, {"label": "invalid", "box": [-3, 1, 2, 3]}],
        })
        order = self.create_order()
        url = "/api/orders/{}/capture".format(order["id"])
        payload = {"stage": "first", "analysis": "auto", "image_data": jpeg_data(),
                   "request_id": self.rid("missing-scale-preview")}
        status, data = self.json_call("POST", url, payload)
        self.assertEqual(status, 422, data)
        self.assertEqual(data["order_state"], "need_reference")
        self.assertEqual(data["vision_status"], "reference_not_found")
        self.assertTrue(data["reference_candidates"])
        self.assertEqual(data["detected_instances"], [preview])
        self.assertEqual(self.json_call("POST", url, payload), (status, data))
        status, blocked = self.json_call("GET", "/api/orders/{}".format(order["id"]))
        self.assertEqual(status, 200)
        self.assertEqual(blocked["status"], "need_reference")
        self.assertEqual(blocked["observations"][0]["vision_status"], "reference_not_found")
        self.assertEqual(len(blocked["observations"]), 1)
        self.assertEqual(blocked["observations"][0]["instance_count"], 1)
        self.assertEqual(blocked["observations"][0]["detected_instances"], [preview])
        self.assertIsNone(blocked["prediction_g"])
        self.assertFalse(blocked.get("draft"))

        status, recovered = self.json_call(
            "POST", "/api/orders/{}/capture".format(order["id"]), self.capture_payload())
        self.assertEqual(status, 200, recovered)
        self.assertEqual(recovered["status"], "awaiting_choice")

    def test_auto_zero_fruit_is_need_retake_not_502(self):
        self.install_adapter({
            "schema": 1,
            "status": "no_instances",
            "reason": "RT-DETR 未检测到 apple 整果实例",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "reference": {"state": "matched", "reference_id": "iso-id1-card-long",
                          "reference_length_px": 400.0, "confidence": 0.8, "candidates": []},
            "instances": [],
        })
        order = self.create_order()
        status, data = self.post_auto(order["id"])
        self.assertEqual(status, 422, data)
        self.assertEqual(data["order_state"], "need_retake")
        self.assertEqual(data["vision_status"], "no_instances")
        status, blocked = self.json_call("GET", "/api/orders/{}".format(order["id"]))
        self.assertEqual(blocked["status"], "need_retake")
        self.assertEqual(blocked["observations"][0]["vision_status"], "no_instances")
        status, recovered = self.json_call(
            "POST", "/api/orders/{}/capture".format(order["id"]), self.capture_payload())
        self.assertEqual(status, 200, recovered)

    def test_auto_quality_failure_is_need_retake_not_502(self):
        self.install_adapter({
            "schema": 1,
            "status": "quality_failed",
            "reason": "首图质检未通过：拉普拉斯方差低于清晰度阈值",
            "quality": {"focus_ok": False, "exposure_ok": True, "focus_score": 12.5,
                        "reasons": ["拉普拉斯方差低于清晰度阈值"]},
            "reference": {"state": "not_attempted", "candidates": []},
            "instances": [],
        })
        order = self.create_order()
        status, retake = self.post_auto(order["id"])
        self.assertEqual(status, 200, retake)
        self.assertEqual(retake["status"], "need_retake")
        self.assertEqual(retake["followups_used"], 0)
        observation = retake["observations"][0]
        self.assertEqual(observation["vision_status"], "quality_failed")
        self.assertFalse(observation["quality"]["focus_ok"])
        self.assertIn("拉普拉斯", retake["message"])

    def test_auto_adapter_contract_with_fixture_only(self):
        adapter = Path(self.temp.name) / "fake_vision.py"
        adapter.write_text(
            "import json, sys\n"
            "request = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
            "w = request['image_width']\n"
            "h = request['image_height']\n"
            "def circle(cx, cy, rx, ry):\n"
            "    import math\n"
            "    return [[cx + math.cos(2*math.pi*i/24)*rx, cy + math.sin(2*math.pi*i/24)*ry] for i in range(24)]\n"
            "result = {\n"
            "  'model_version': 'fixture-rtdetr-sam2-contract-v1',\n"
            "  'reference': {'reference_id': 'iso-id1-card-long', 'reference_length_px': 400.0},\n"
            "  'instances': [\n"
            "    {'instance_id': 'i1', 'mask': circle(420, 420, 105, 85), 'confidence': 0.93,\n"
            "     'occluded': False, 'occluded_side': 'none'},\n"
            "    {'instance_id': 'i2', 'mask': circle(860, 500, 110, 90), 'confidence': 0.90,\n"
            "     'occluded': False, 'occluded_side': 'none'}],\n"
            "  'quality': {'focus_ok': True, 'exposure_ok': True}\n"
            "}\n"
            "json.dump(result, sys.stdout)\n",
            encoding="utf-8")
        os.environ["FRUIT_VISION_PYTHON"] = str(adapter)
        order = self.create_order()
        auto = {"stage": "first", "analysis": "auto", "image_data": jpeg_data(),
                "request_id": self.rid("auto-contract")}
        status, captured = self.json_call("POST", "/api/orders/{}/capture".format(order["id"]), auto)
        self.assertEqual(status, 200, captured)
        self.assertEqual(captured["analysis_source"], "auto_model")
        self.assertEqual(captured["model_version"], "fixture-rtdetr-sam2-contract-v1")
        self.assertEqual(captured["draft"]["instance_count"], 2)
        status, current = self.json_call("GET", "/api/config")
        self.assertEqual(status, 200)
        self.assertTrue(current["vision"]["ready"])


    def test_reference_confirmation_is_per_photo_and_uses_measured_length(self):
        outline = [[600, 400], [800, 400], [800, 460], [600, 460]]
        axis = [[600, 430], [800, 430]]
        self.install_adapter({
            "status": "reference_selection",
            "reason": "请选择一个参照物",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "orange",
            "model_version": "fixture",
            "instances": [fruit(label="orange", confidence=0.91, box=[315, 335, 525, 505])],
            "reference_options": [{"id": "r1", "label": "卡片", "axis_label": "长边",
                                   "polygon": outline, "measurement_line": axis}],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        first_status, first = self.post_auto(order["id"])
        second_status, second = self.post_auto(order["id"])
        self.assertEqual((first_status, second_status), (422, 422))
        self.assertNotEqual(first["capture_token"], second["capture_token"])
        pending = self.json_call("GET", url)[1]
        self.assertIsNone(pending["prediction_g"])
        self.assertFalse(pending.get("draft"))
        payload = {"reference_id": "r1", "capture_token": first["capture_token"],
                   "length_mm": 100, "same_plane": True, "request_id": self.rid("stale")}
        self.assertEqual(self.json_call("POST", url + "/reference", payload)[0], 409)
        payload.update(capture_token=second["capture_token"], same_plane=False, request_id=self.rid("plane"))
        self.assertEqual(self.json_call("POST", url + "/reference", payload)[0], 422)
        payload.update(reference_id="not-a-candidate", same_plane=True, request_id=self.rid("unknown-ref"))
        self.assertEqual(self.json_call("POST", url + "/reference", payload)[0], 422)
        payload.update(reference_id="r1", request_id=self.rid("measured"))
        status, confirmed = self.json_call("POST", url + "/reference", payload)
        self.assertEqual(status, 200, confirmed)
        self.assertEqual(confirmed["species"], "orange")
        self.assertGreater(confirmed["draft"]["prediction_g"], 0)
        self.assertEqual(confirmed["draft"]["reference"]["scale_mm_per_px"], 0.5)
        self.assertEqual(confirmed["draft"]["reference"]["source"], "user_measured_for_capture")
        self.assertEqual(confirmed["observations"][-1]["selected_reference"]["measurement_line"], axis)
        self.assertEqual(self.json_call("POST", url + "/reference", payload), (200, confirmed))

    def test_reference_assistant_requires_confirmed_catalog_or_measured_scale(self):
        from PIL import Image

        self.install_adapter({
            "status": "reference_selection", "reason": "有两个参照",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "apple", "model_version": "fixture-assist",
            "instances": [fruit(label="apple", confidence=0.94, box=[280, 305, 510, 530])],
            "reference_options": [
                {"id": "part", "label": "键帽", "axis_label": "局部边",
                 "polygon": [[80, 680], [150, 680], [150, 740], [80, 740]],
                 "measurement_line": [[80, 680], [150, 680]], "measurement_scope": "part"},
                {"id": "whole", "label": "笔", "axis_label": "全长",
                 "polygon": [[600, 400], [800, 400], [800, 460], [600, 460]],
                 "measurement_line": [[600, 430], [800, 430]], "measurement_scope": "whole",
                 "object_family": "rod", "part_kind": "full_axis"},
            ],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        status, first = self.json_call("POST", url + "/capture", {
            "stage": "first", "analysis": "auto", "request_id": self.rid("assisted-capture"),
            "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii"),
        })
        self.assertEqual(status, 422)
        token = {"capture_token": first["capture_token"]}
        with patch("reference_assistant.cloud.identify_reference") as cloud:
            inspect = dict(token, mode="inspect", cloud_consent=False, request_id=self.rid("inspect"))
            status, result = self.json_call("POST", url + "/reference-assist", inspect)
            self.assertEqual(status, 200, result)
            suggestion = result["observations"][-1]["reference_assist"]
            self.assertEqual((suggestion["reference_id"], suggestion["source"], suggestion["spec"]),
                             ("whole", "local", None))
            self.assertEqual(self.json_call("POST", url + "/reference-assist", inspect), (200, result))
            cloud.assert_not_called()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.identify_reference", return_value={
                    "id": "whole", "label": "按动笔", "brand": "", "model": "",
                }) as cloud:
            status, result = self.json_call("POST", url + "/reference-assist",
                                            dict(inspect, cloud_consent=True, request_id=self.rid("cloud")))
        self.assertEqual(status, 200, result)
        assist = result["observations"][-1]["reference_assist"]
        self.assertEqual((assist["reference_id"], assist["source"], assist["label"]),
                         ("whole", "deepseek", "按动笔"))
        crops = cloud.call_args.args[0]
        self.assertEqual([crop["id"] for crop in crops], ["whole"])
        self.assertTrue(crops[0]["image"].startswith("data:image/jpeg;base64,"))
        chat = dict(token, mode="chat", reference_id="whole", cloud_consent=True,
                    message="可以改用键帽吗？", request_id=self.rid("chat"))
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", side_effect=[
                    {"reference_id": "part", "reply": "可以，请量图中标出的键帽边。"},
                    {"reference_id": "whole", "reply": "已切回笔，请核对两端。"},
                    {"reference_id": "whole", "reply": "请核对填写的尺寸。"},
                    None,
                ]) as conversation:
            self.assertEqual(self.json_call("POST", url + "/reference-assist",
                                           dict(chat, cloud_consent=False))[0], 422)
            self.assertEqual(self.json_call("POST", url + "/reference-assist",
                                           dict(chat, reference_id="unknown"))[0], 409)
            status, partial = self.json_call("POST", url + "/reference-assist", chat)
            self.assertEqual(status, 200, partial)
            partial_assist = partial["observations"][-1]["reference_assist"]
            self.assertEqual(partial_assist["reference_id"], "part")
            self.assertFalse(partial_assist["can_lookup"])
            self.assertIsNone(partial.get("draft"))
            self.assertEqual(self.json_call("POST", url + "/reference-assist", chat), (200, partial))
            self.assertEqual(conversation.call_count, 1)
            switch = dict(chat, reference_id="part", message="还是用笔", request_id=self.rid("switch"))
            self.assertEqual(self.json_call("POST", url + "/reference-assist", switch)[0], 200)
            measure = dict(chat, message="14厘米", request_id=self.rid("measurement"))
            status, result = self.json_call("POST", url + "/reference-assist", measure)
            self.assertEqual(status, 200, result)
            turns = result["observations"][-1]["reference_assist"]["chat_turns"]
            self.assertEqual((len(turns), turns[-1]["length_mm"]), (3, 140))
            self.assertIsNone(result.get("draft"))
            self.assertEqual(self.json_call("POST", url + "/reference-assist",
                                           dict(chat, request_id=self.rid("unavailable")))[0], 503)
        rough_request = dict(token, mode="approximate", reference_id="whole", same_plane=True,
                             bounds_mm=[120, 150], request_id=self.rid("rough"))
        status, provisional = self.json_call("POST", url + "/reference-assist", rough_request)
        self.assertEqual(status, 422, provisional)
        self.assertEqual(self.json_call("POST", url + "/mass-route", {"request_id": self.rid("no-scale")})[0], 409)
        self.assertEqual(self.json_call("GET", url), (200, result))
        self.assertEqual(self.json_call("POST", url + "/close", {"request_id": self.rid("no-close")})[0], 409)
        lookup = dict(token, mode="lookup", reference_id="whole", cloud_consent=True,
                      brand="PILOT", model="S20", request_id=self.rid("lookup"))
        status, catalogued = self.json_call("POST", url + "/reference-assist", lookup)
        self.assertEqual(status, 200, catalogued)
        spec = catalogued["observations"][-1]["reference_assist"]["spec"]
        self.assertEqual((spec["provider"], spec["length_mm"]), ("manufacturer_catalog", 145.6))
        confirm = dict(token, reference_id="whole", auto_spec=True, same_plane=True,
                       confirmed_spec=True, request_id=self.rid("confirm"))
        self.assertEqual(self.json_call("POST", url + "/reference", dict(confirm, length_mm=99))[0], 422)
        status, confirmed = self.json_call("POST", url + "/reference", confirm)
        self.assertEqual(status, 200, confirmed)
        self.assertEqual(confirmed["draft"]["reference"]["product_spec"]["source_url"], spec["source_url"])
        self.assertEqual(confirmed["draft"]["reference"]["selection_source"], "deepseek")
        self.assertEqual(server.mass_router.scene_input(confirmed)["reference_state"], "confirmed")
        self.assertEqual(self.json_call("POST", url + "/reference-assist",
                                       dict(inspect, request_id=self.rid("stale")))[0], 409)

    def test_description_can_recover_reference_when_photo_has_no_initial_candidates(self):
        from PIL import Image

        instance = fruit(label="orange", confidence=0.94, box=[280, 305, 510, 530])
        self.install_adapter({
            "status": "reference_selection", "reason": "暂无参照",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "orange", "model_version": "fixture-guided",
            "instances": [instance], "reference_options": [],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        status, first = self.json_call("POST", url + "/capture", {
            "stage": "first", "analysis": "auto", "request_id": self.rid("capture"),
            "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii"),
        })
        self.assertEqual(status, 422)
        self.assertEqual(first["reference_options"], [])
        payload = {"mode": "chat", "request_id": self.rid("locate"), "capture_token": first["capture_token"],
                   "message": "用右边的笔", "cloud_consent": True, "scene_consent": True}
        guide = {"reference_id": "", "reply": "看到了右边的笔。",
                 "label": "右边的笔", "region": [0.55, 0.5, 0.85, 0.65]}
        proposal = {"label": "细长物", "axis_label": "全长",
                    "polygon": [[880, 605], [1330, 605], [1330, 690], [880, 690]],
                    "measurement_line": [[880, 630], [1330, 630]],
                    "measurement_scope": "whole", "part_kind": "full_axis", "object_family": "rod"}
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", return_value=guide) as model, \
                patch("reference_proposals.recover_reference_region", side_effect=[None, proposal]):
            status, preview = self.json_call("POST", url + "/reference-assist", payload)
            self.assertEqual(status, 200, preview)
            obs = preview["observations"][-1]
            self.assertEqual(obs["reference_options"], [])
            self.assertEqual(obs["reference_assist"]["chat_turns"][-1]["preview_region"], guide["region"])
            self.assertTrue(model.call_args.kwargs["scene"].startswith("data:image/jpeg;base64,"))
            located_request = dict(payload, request_id=self.rid("locate"))
            status, located = self.json_call("POST", url + "/reference-assist", located_request)
            self.assertEqual(status, 200, located)
            self.assertEqual(self.json_call("POST", url + "/reference-assist", located_request), (200, located))
            self.assertEqual(model.call_count, 2)
        obs = located["observations"][-1]
        self.assertEqual(len(obs["reference_options"]), 1)
        ref = obs["reference_options"][0]
        self.assertEqual((ref["label"], ref["measurement_line"]), ("右边的笔", proposal["measurement_line"]))
        self.assertEqual(obs["reference_assist"]["reference_id"], ref["id"])
        self.assertIsNone(located.get("draft"))
        confirm = {"request_id": self.rid("confirm"), "capture_token": first["capture_token"],
                   "reference_id": ref["id"], "same_plane": True, "length_mm": 140}
        status, measured = self.json_call("POST", url + "/reference", confirm)
        self.assertEqual(status, 200, measured)
        self.assertEqual(measured["draft"]["reference"]["length_mm"], 140)

    def test_guided_reference_rejects_old_capture_and_excludes_old_model_output(self):
        from PIL import Image

        pen = {"id": "pen", "label": "笔", "axis_label": "全长", "object_family": "rod",
               "polygon": [[600, 400], [800, 400], [800, 460], [600, 460]],
               "measurement_line": [[600, 430], [800, 430]], "measurement_scope": "whole",
               "part_kind": "full_axis"}
        self.install_adapter({"status": "reference_selection", "reason": "待确认", "detected_species": "apple",
                              "model_version": "fixture-guided", "reference_options": [pen],
                              "instances": [fruit(label="apple", confidence=.94, box=[280, 305, 510, 530])],
                              "quality": {"focus_ok": True, "exposure_ok": True}})
        status, order = self.json_call("POST", "/api/orders", {"order_id": "OLDER-GUIDANCE", "mode": "real",
                                                            "species": "apple", "reference_policy": "deepseek"})
        self.assertEqual(status, 201, order)
        url = "/api/orders/" + order["id"]
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        capture = {"stage": "first", "analysis": "auto", "suggest_references": True,
                   "request_id": self.rid("old-photo"),
                   "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii")}
        status, first = self.json_call("POST", url + "/capture", capture)
        self.assertEqual(status, 422, first)

        def replace_saved_observation(update):
            with session(self.database) as db:
                record = json.loads(db.execute("SELECT state FROM orders WHERE id=?", (order["id"],)).fetchone()[0])
                update(record["observations"][-1])
                db.execute("UPDATE orders SET state=? WHERE id=?", (json.dumps(record), order["id"]))

        replace_saved_observation(lambda pending: pending.pop("reference_input_version"))
        ask = {"mode": "guided", "cloud_consent": True, "message": "请用笔的全长"}
        stale = dict(ask, capture_token=first["capture_token"], request_id=self.rid("stale-photo"))
        self.assertEqual(self.json_call("POST", url + "/reference-assist", stale)[0], 409)
        self.assertEqual(self.json_call("POST", url + "/capture", capture)[0], 409)
        status, latest = self.json_call("POST", url + "/capture", dict(capture, request_id=self.rid("fresh-photo")))
        self.assertEqual(status, 422, latest)
        self.assertNotEqual(latest["capture_token"], first["capture_token"])

        def inject_obsolete_candidate(pending):
            pending["reference_options"].append(dict(pending["reference_options"][0], id="located-obsolete"))
            pending["reference_assist"] = {
                "guided": True, "source": "deepseek", "reference_input_version": "old-version",
                "capture_token": first["capture_token"], "reference_id": "located-obsolete",
                "selection_revision": "old-choice", "measured_length_mm": 120, "placement": "same_surface",
                "chat_turns": [{"message": "旧订单中的参照", "reply": "旧模型的猜测"}],
            }

        replace_saved_observation(inject_obsolete_candidate)
        self.assertEqual(self.json_call("POST", url + "/reference", dict(
            capture_token=latest["capture_token"], reference_id="located-obsolete",
            selection_revision="old-choice", request_id=self.rid("stale-choice")))[0], 409)
        answer = {"reference_id": "pen", "label": "笔", "reply": "这条笔边疑似不完整", "placement": "same_surface"}
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", return_value=answer) as deepseek:
            fresh = dict(ask, capture_token=latest["capture_token"], request_id=self.rid("fresh-choice"))
            status, chosen = self.json_call("POST", url + "/reference-assist", fresh)
            self.assertEqual(status, 200, chosen)
            self.assertEqual([item["id"] for item in deepseek.call_args.args[0]], ["pen"])
            self.assertEqual(deepseek.call_args.args[2:4], (None, []))
            pending = chosen["observations"][-1]
            self.assertIsNone(pending["reference_assist"].get("measured_length_mm"))
            self.assertEqual([item["id"] for item in pending["reference_options"]], ["pen"])
            followup = dict(fresh, request_id=self.rid("followup"), message="笔就放在桌上")
            status, updated = self.json_call("POST", url + "/reference-assist", followup)
            self.assertEqual(status, 200, updated)
            self.assertEqual(deepseek.call_args.args[3], [{"message": ask["message"]}])
            self.assertEqual(self.json_call("POST", url + "/reference-assist", fresh)[0], 409)

    def test_manual_coin_on_empty_photo_binds_only_explicit_same_plane_and_catalog_choice(self):
        from PIL import Image
        self.install_adapter({
            "status": "reference_selection", "reason": "待确认", "detected_species": "apple",
            "model_version": "fixture-manual", "reference_options": [],
            "instances": [fruit(label="apple", confidence=.94, box=[280, 305, 510, 530])],
            "quality": {"focus_ok": True, "exposure_ok": True},
        })
        status, order = self.json_call("POST", "/api/orders", {
            "order_id": "DRAW-COIN", "mode": "real", "species": "auto", "reference_policy": "deepseek",
        })
        self.assertEqual(status, 201, order)
        url = "/api/orders/" + order["id"]
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        status, first = self.json_call("POST", url + "/capture", {
            "stage": "first", "analysis": "auto", "suggest_references": True, "multi_view": True,
            "request_id": self.rid("photo"),
            "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii"),
        })
        self.assertEqual(status, 422, first)
        endpoint = url + "/reference-assist"
        revision = self.rid("preview")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", return_value={
                    "reference_id": "", "label": "", "placement": "unknown", "reply": "请标线。"
                }) as cloud:
            status, located = self.json_call("POST", endpoint, {
                "capture_token": first["capture_token"], "mode": "guided", "cloud_consent": True,
                "message": "", "request_id": revision,
            })
            self.assertEqual(status, 200, located)
            draw = dict(mode="guided-coin", capture_token=first["capture_token"], draw_new=True,
                        line=[[670, 550], [740, 550]], selection_revision=revision, same_plane=True,
                        standard_code="cny1_old", request_id=self.rid("draw"))
            for bad, expected in [({"selection_revision": "stale"}, 409), ({"capture_token": "stale"}, 409),
                                  ({"same_plane": False}, 422), ({"length_mm": 24}, 422),
                                  ({"standard_code": "cny1"}, 422), ({"standard_code": "id1_long"}, 422),
                                  ({"line": [[5, 6], [7, 6]]}, 422)]:
                with self.subTest(bad=bad):
                    status, error = self.json_call("POST", endpoint, dict(draw, **bad, request_id=self.rid("bad")))
                    self.assertEqual(status, expected, error)
            status, marked = self.json_call("POST", endpoint, draw)
            self.assertEqual(status, 200, marked)
            self.assertEqual(self.json_call("POST", endpoint, draw), (200, marked))
            cloud.assert_called_once()
            guide = marked["observations"][-1]["reference_assist"]
            self.assertEqual(guide["source"], "manual_coin")
            self.assertEqual(guide["measured_length_mm"], 25)
            self.assertNotIn("spec", guide)
            status, result = self.json_call("POST", url + "/reference", {
                "request_id": self.rid("done"), "selection_revision": guide["selection_revision"],
                "capture_token": first["capture_token"], "reference_id": guide["reference_id"]})
            self.assertEqual(status, 200, result)
            ref = result["views"][0]["reference"]
            self.assertEqual((ref["measurement_line"], ref["length_mm"]), (draw["line"], 25))
            self.assertEqual(ref["source"], "user_measured_for_capture")
            self.assertNotIn("coin_rim", server.mass_router.scene_input(result))

    def test_guided_reference_new_line_without_candidates_needs_fresh_validation_and_size(self):
        from PIL import Image

        self.install_adapter({
            "status": "reference_selection", "reason": "待确认", "detected_species": "orange",
            "model_version": "fixture-guided", "reference_options": [],
            "instances": [fruit(label="orange", confidence=.94, box=[280, 305, 510, 530])],
            "quality": {"focus_ok": True, "exposure_ok": True},
        })
        status, order = self.json_call("POST", "/api/orders", {
            "order_id": "DRAW-NEW", "mode": "real", "species": "auto", "reference_policy": "deepseek",
        })
        self.assertEqual(status, 201, order)
        url = "/api/orders/" + order["id"]
        endpoint = url + "/reference-assist"
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        status, first = self.json_call("POST", url + "/capture", {
            "stage": "first", "analysis": "auto", "suggest_references": True, "multi_view": True,
            "request_id": self.rid("photo"),
            "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii"),
        })
        self.assertEqual((status, first.get("order_state")), (422, "need_reference"), first)
        self.assertEqual(first["reference_options"], [])
        token = {"capture_token": first["capture_token"]}
        ask = dict(token, cloud_consent=True, mode="guided")
        preview = {"reference_id": "", "label": "右侧长条", "region": [.55, .5, .85, .65],
                   "placement": "unknown", "reply": "您说的是右侧的长条吗？"}
        line = [[900, 650], [1320, 650]]

        def approve_new_line(candidates, *args, **kwargs):
            return {"reference_id": candidates[0]["id"], "label": "长条上边", "reply": "请核对长度。",
                    "placement": "same_surface"}

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant._recover_candidate", return_value=None), \
                patch("reference_assistant.cloud.chat_reference", return_value=preview) as deepseek:
            revision = self.rid("preview")
            status, located = self.json_call("POST", endpoint, dict(
                ask, message="左边的东西长18厘米，用它行吗？", request_id=revision))
            self.assertEqual(status, 200, located)
            assist = located["observations"][-1]["reference_assist"]
            self.assertEqual(assist["guidance"]["preview_region"], preview["region"])
            self.assertFalse(assist.get("reference_id"))
            self.assertEqual(assist["selection_revision"], revision)
            draw = dict(ask, mode="guided-confirm", draw_new=True, line=line,
                        selection_revision=revision, request_id=self.rid("draw"))
            for invalid, expected in [({"selection_revision": "stale"}, 409),
                                      ({"capture_token": "stale"}, 409), ({"cloud_consent": False}, 422),
                                      ({"line": [[-1, 650], [1320, 650]]}, 422)]:
                with self.subTest(invalid=invalid):
                    status, error = self.json_call("POST", endpoint, dict(draw, **invalid, request_id=self.rid("bad")))
                    self.assertEqual(status, expected, error)
            deepseek.assert_called_once()
            deepseek.side_effect = approve_new_line
            status, marked = self.json_call("POST", endpoint, draw)
            self.assertEqual(status, 200, marked)
            self.assertEqual(self.json_call("POST", endpoint, draw), (200, marked))
            self.assertEqual(deepseek.call_count, 2)
            self.assertTrue(deepseek.call_args.kwargs["check_edited_line"])
            candidates, _, _, turns, message = deepseek.call_args.args
            self.assertEqual((turns, message), ([], ""))
            obs = marked["observations"][-1]
            assist = obs["reference_assist"]
            chosen = assist["reference_id"]
            self.assertEqual([item["id"] for item in candidates], [chosen])
            self.assertEqual([(o["id"], o["measurement_line"]) for o in obs["reference_options"]], [(chosen, line)])
            self.assertEqual(assist["placement"], "same_surface")
            self.assertIsNone(assist.get("measured_length_mm"))
            self.assertIsNone(marked.get("draft"))
            confirm = dict(token, reference_id=chosen, selection_revision=assist["selection_revision"])
            self.assertEqual(self.json_call("POST", url + "/reference", dict(
                confirm, request_id=self.rid("missing-size")))[0], 422)

            deepseek.side_effect = None
            deepseek.return_value = {"reference_id": chosen, "reply": "请核对。", "placement": "same_surface",
                                     "length_quote": "14厘米"}
            status, measured = self.json_call("POST", endpoint, dict(
                ask, selection_revision=confirm["selection_revision"], message="14厘米", request_id=self.rid("size")))
            self.assertEqual(status, 200, measured)
            sized = measured["observations"][-1]["reference_assist"]
            self.assertEqual(sized["measured_length_mm"], 140)
            deepseek.return_value = {"reference_id": chosen, "reply": "存在高低差。", "placement": "different_surface"}
            status, changed = self.json_call("POST", endpoint, dict(
                ask, selection_revision=sized["selection_revision"], message="这件东西在下层", request_id=self.rid("move")))
            self.assertEqual(status, 200, changed)
            blocked = changed["observations"][-1]["reference_assist"]
            self.assertEqual(blocked["placement"], "different_surface")
            for field in ("measured_length_mm", "proposed_length_mm", "spec"):
                self.assertIsNone(blocked.get(field))
            self.assertEqual(self.json_call("POST", url + "/reference", dict(
                confirm, selection_revision=blocked["selection_revision"], request_id=self.rid("blocked")))[0], 422)

    def test_guided_reference_requires_deepseek_choice_and_current_verified_length(self):
        from PIL import Image

        whole = {"id": "pen", "label": "笔", "axis_label": "全长", "object_family": "rod",
                 "polygon": [[600, 400], [800, 400], [800, 460], [600, 460]],
                 "measurement_line": [[600, 430], [800, 430]], "measurement_scope": "whole",
                 "part_kind": "full_axis"}
        tray = {"id": "tray-rim", "label": "秤盘前沿", "axis_label": "前沿宽度", "part_kind": "tray_rim",
                "polygon": [[480, 720], [880, 720], [880, 750], [480, 750]],
                "measurement_line": [[480, 736], [880, 736]], "measurement_scope": "visible_outline"}
        self.install_adapter({
            "status": "reference_selection", "reason": "待确认", "detected_species": "apple",
            "model_version": "fixture-guided",
            "instances": [fruit(label="apple", confidence=.94, box=[280, 305, 510, 530])],
            "reference_options": [whole, tray],
            "quality": {"focus_ok": True, "exposure_ok": True},
        })
        status, order = self.json_call("POST", "/api/orders", {
            "order_id": "GUIDED", "mode": "real", "species": "apple", "reference_policy": "deepseek",
        })
        self.assertEqual(status, 201)
        url = "/api/orders/" + order["id"]
        self.assertEqual(self.json_call("POST", url + "/capture", self.capture_payload())[0], 422)
        photo_file = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo_file, format="JPEG")
        capture = {"stage": "first", "analysis": "auto", "suggest_references": True,
                   "request_id": self.rid("photo"),
                   "image_data": "data:image/jpeg;base64," + base64.b64encode(photo_file.getvalue()).decode("ascii")}
        status, photo = self.json_call("POST", url + "/capture", capture)
        self.assertEqual((status, photo.get("vision_status")), (422, "reference_selection"), photo)
        token = {"capture_token": photo["capture_token"]}
        self.assertEqual(self.json_call("POST", url + "/reference-assist", dict(
            token, mode="inspect", request_id=self.rid("old")))[0], 422)
        confirm = dict(token, reference_id="tray-rim")
        self.assertEqual(self.json_call("POST", url + "/reference", dict(
            confirm, length_mm=120, request_id=self.rid("unselected")))[0], 409)
        ambiguous = {"reference_id": "pen", "label": "图中笔的全长", "reply": "您说的是这支笔吗？",
                     "length_quote": "14厘米", "placement": "same_surface", "needs_confirmation": True}
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", return_value=ambiguous) as deepseek:
            proposal = self.rid("tentative")
            status, result = self.json_call("POST", url + "/reference-assist", dict(
                token, mode="guided", cloud_consent=True, message="用那个细长的东西，实测14厘米",
                request_id=proposal))
            self.assertEqual(status, 200, result)
            assist = result["observations"][-1]["reference_assist"]
            self.assertEqual(assist["reference_id"], "pen")
            self.assertTrue(assist["needs_confirmation"])
            self.assertIsNone(assist.get("measured_length_mm"))
            self.assertEqual(self.json_call("POST", url + "/reference", dict(
                token, reference_id="pen", selection_revision=proposal, request_id=self.rid("premature")))[0], 422)
            self.assertEqual(self.json_call("POST", url + "/reference-assist", dict(
                token, mode="guided-choice", selection_revision="stale", request_id=self.rid("stale-choice")))[0], 409)
            status, confirmed = self.json_call("POST", url + "/reference-assist", dict(
                token, mode="guided-choice", selection_revision=proposal, request_id=self.rid("choice")))
            self.assertEqual(status, 200, confirmed)
            assist = confirmed["observations"][-1]["reference_assist"]
            self.assertFalse(assist["needs_confirmation"])
            self.assertEqual(assist["measured_length_mm"], 140)
            deepseek.assert_called_once()
        turns = [
            {"reference_id": "tray-rim", "label": "秤盘前沿", "reply": "请量这条边。"},
            {"reference_id": "tray-rim", "label": "秤盘前沿", "reply": "请核对。", "length_quote": "12厘米"},
            {"reference_id": "tray-rim", "label": "秤盘前沿", "reply": "请核对。", "length_quote": "12厘米",
             "placement": "unknown"},
            {"reference_id": "tray-rim", "label": "秤盘前沿", "reply": "请核对。", "length_quote": "12厘米",
             "placement": "different_surface"},
            {"reference_id": "tray-rim", "label": "秤盘前沿", "reply": "请核对。", "length_quote": "12厘米",
             "placement": "same_surface"},
        ]
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", side_effect=turns) as deepseek:
            for message in ("普通托盘边", "大概12厘米", "12厘米", "实测12厘米", "这条边实测12厘米"):
                revision = self.rid("guided")
                status, result = self.json_call("POST", url + "/reference-assist", dict(
                    token, mode="guided", cloud_consent=True, message=message, request_id=revision,
                    reference_id="pen"))
                self.assertEqual(status, 200, result)
                assist = result["observations"][-1]["reference_assist"]
                self.assertEqual((assist["reference_id"], assist["source"]), ("tray-rim", "deepseek"))
                self.assertEqual(assist.get("measured_length_mm"), 120 if "这条边" in message else None)
                if message in ("12厘米", "实测12厘米"):
                    status, refusal = self.json_call("POST", url + "/reference", dict(
                        confirm, selection_revision=revision, request_id=self.rid("unverified-plane")))
                    self.assertEqual(status, 422)
                    self.assertIn("摆放位置" if message == "12厘米" else "高低差", refusal["error"])
            self.assertEqual(deepseek.call_count, len(turns))
            self.assertTrue(deepseek.call_args.kwargs["scene"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(deepseek.call_args.kwargs["fruit_boxes"], [[.175, .254, .319, .442]])
        adjusted_line = [[484, 733], [878, 738]]
        revised = self.rid("adjusted")
        adjustment = dict(token, mode="guided-confirm", cloud_consent=True, selection_revision=revision,
                          line=adjusted_line, request_id=revised)

        def approve_adjustment(candidates, *args, **kwargs):
            self.assertTrue(kwargs["check_edited_line"])
            self.assertEqual(len(candidates), 1)
            return {"reference_id": candidates[0]["id"], "label": "秤盘前沿", "reply": "请核对。",
                    "placement": "same_surface"}

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud.chat_reference", side_effect=approve_adjustment) as deepseek:
            self.assertEqual(self.json_call("POST", url + "/reference-assist", dict(
                adjustment, line=[[-1, 733], [878, 738]], request_id=self.rid("invalid-line")))[0], 422)
            status, result = self.json_call("POST", url + "/reference-assist", adjustment)
            self.assertEqual(status, 200, result)
            self.assertEqual(self.json_call("POST", url + "/reference-assist", adjustment), (200, result))
            deepseek.assert_called_once()
        obs = result["observations"][-1]
        assist = obs["reference_assist"]
        chosen = next(row for row in obs["reference_options"] if row["id"] == assist["reference_id"])
        self.assertEqual((chosen["measurement_line"], assist["measured_length_mm"]), (adjusted_line, 120))
        confirm["reference_id"] = chosen["id"]
        self.assertEqual(self.json_call("POST", url + "/reference", dict(
            confirm, selection_revision="old", request_id=self.rid("stale")))[0], 409)
        self.assertEqual(self.json_call("POST", url + "/reference", dict(
            confirm, selection_revision=revised, length_mm=90, request_id=self.rid("override")))[0], 422)
        confirm_request = dict(confirm, selection_revision=revised, request_id=self.rid("confirmed"))
        status, measured = self.json_call("POST", url + "/reference", confirm_request)
        self.assertEqual(status, 200, measured)
        self.assertEqual((measured["draft"]["reference"]["length_mm"],
                          measured["draft"]["reference"]["selection_source"]), (120, "deepseek"))
        self.assertEqual(measured["observations"][-1]["selected_reference"]["measurement_line"], adjusted_line)
        self.assertEqual(self.json_call("POST", url + "/reference", confirm_request), (200, measured))

    def test_catalog_spec_requires_exact_identity_and_freezes_photo_and_source(self):
        outline = [[600, 400], [800, 400], [800, 460], [600, 460]]
        axis = [[600, 430], [800, 430]]
        reference = {"id": "r1", "label": "细长物（疑似笔或杆）", "axis_label": "全长",
                     "polygon": outline, "measurement_line": axis, "measurement_scope": "whole"}
        self.install_adapter({
            "status": "reference_selection", "reason": "请选择参照物",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "orange", "model_version": "fixture-specs",
            "instances": [fruit(label="orange", confidence=0.91, box=[315, 335, 525, 505])],
            "reference_options": [reference],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        code, first = self.post_auto(order["id"])
        self.assertEqual(code, 422)
        scope = {"capture_token": first["capture_token"], "reference_id": "r1"}
        box = [600, 400, 800, 460]
        self.assertEqual(first["reference_options"][0]["object_box"], box)
        clue_request = dict(scope, request_id=self.rid("clues"), polygon=[[0, 0], [50, 0], [50, 50]])
        with patch("reference_clues.from_jpeg", return_value={
                "status": "ok", "ocr_status": "ok", "brand_hints": ["PILOT"], "model_hints": ["S20"]}) as read:
            status, extracted = self.json_call("POST", url + "/clues", clue_request)
            self.assertEqual(status, 200, extracted)
            self.assertEqual(extracted["reference_region"]["box"], box)
            self.assertEqual(extracted["reference_region"]["polygon"], outline)
            self.assertEqual(extracted["photo_clues"]["model_hints"], ["S20"])
            self.assertEqual(read.call_args.args[1], outline)
            _, saved, _ = self.call("GET", url + "/images/1.jpg")
            self.assertEqual(read.call_args.args[0], saved)
            self.assertEqual(self.json_call("POST", url + "/clues", dict(clue_request, capture_token="old"))[0], 409)
            self.assertEqual(read.call_count, 1)
        query = dict(scope, request_id=self.rid("weak"), layer="product", edge="length")
        status, weak = self.json_call("POST", url + "/specs", query)
        self.assertEqual((status, weak["status"]), (200, "weak_match"))
        weak_id = weak["candidates"][0]["id"]
        select = dict(scope, spec_id=weak_id, confirmed_spec=True, same_plane=True,
                      request_id=self.rid("bad-select"))
        self.assertEqual(self.json_call("POST", url + "/reference", select)[0], 422)

        query.update(brand="PILOT", model="S20", detail_image=jpeg_data(640, 480),
                     request_id=self.rid("exact"))
        status, exact = self.json_call("POST", url + "/specs", query)
        self.assertEqual((status, exact["status"]), (200, "found"))
        self.assertEqual(self.json_call("POST", url + "/specs", query), (200, exact))
        detail = exact["detail_evidence"]
        spec, = exact["candidates"]
        select.update(spec_id=spec["id"], request_id=self.rid("exact-select"))
        self.assertEqual(self.json_call("POST", url + "/reference", dict(select, length_mm=42))[0], 422)
        status, accepted = self.json_call("POST", url + "/reference", select)
        self.assertEqual(status, 200, accepted)
        scale = accepted["draft"]["reference"]
        self.assertEqual((scale["source"], scale["length_mm"]), ("catalog_spec_confirmed", 145.6))
        status, locked = self.json_call("POST", url + "/close", {"request_id": self.rid("close")})
        self.assertEqual(status, 200, locked)
        frozen = locked["locked_evidence"]["views"][0]["reference"]["product_spec"]
        self.assertEqual((frozen["sku"], frozen["detail_evidence"]["sha256"]), ("HPS-2SK-B5", detail["sha256"]))
        code, photo, content = self.call("GET", url + "/documents/" + detail["document_id"] + ".jpg")
        self.assertEqual((code, content, hashlib.sha256(photo).hexdigest()), (200, "image/jpeg", detail["sha256"]))

    def test_order_audio_and_verification_revision_do_not_change_locked_prediction(self):
        order = self.create_order()
        url = "/api/orders/" + order["id"]
        self.assertEqual(self.json_call("POST", url + "/capture", self.capture_payload())[0], 200)
        status, locked = self.json_call("POST", url + "/close", {"request_id": self.rid("close")})
        self.assertEqual(status, 200, locked)
        self.assertEqual(locked["status"], "locked")
        stream = io.BytesIO()
        samples = []
        for index in range(4000):
            time = index / 8000 - 0.15
            tap = math.sin(2 * math.pi * 630 * time) * math.exp(-20 * time) if time >= 0 else 0
            samples.append(round(15000 * tap))
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(struct.pack("<4000h", *samples))
        raw = stream.getvalue()
        audio = {"request_id": self.rid("audio"), "instance_id": "i1",
                 "audio_data": "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii")}
        status, record = self.json_call("POST", url + "/audio", audio)
        self.assertEqual(status, 200, record)
        self.assertEqual(record["status"], "accepted")
        self.assertAlmostEqual(record["features"]["peak_hz"], 630, delta=10)
        self.assertEqual(self.json_call("POST", url + "/audio", dict(audio, request_id=self.rid("audio-retry"))),
                         (200, record))
        self.assertEqual(self.call("GET", url + "/audio/" + record["record_id"] + ".wav"), (200, raw, "audio/wav"))

        verify = {"request_id": self.rid("verify"), "gross_g": 260, "tare_g": 20,
                  "verification_source": "independent_scale", "tare_measured": True}
        self.assertEqual(self.json_call("POST", url + "/verify", verify)[0], 200)
        correction = dict(verify, request_id=self.rid("revise"), gross_g=270, reason="复测确认")
        status, revised = self.json_call("POST", url + "/amend-verify", correction)
        self.assertEqual(status, 200, revised)
        self.assertEqual((revised["truth_g"], revised["verification_revisions"][0]["previous"]["truth_g"]),
                         (250, 240))
        self.assertEqual(revised["prediction_g"], locked["prediction_g"])
        self.assertEqual(revised["locked_evidence"], locked["locked_evidence"])
        self.assertEqual(len(revised["audio_evidence"]), 1)

    def test_multi_view_rejects_same_image_reencoded(self):
        from PIL import Image, ImageDraw

        picture = Image.new("RGB", (1600, 1200), (190, 195, 178))
        painter = ImageDraw.Draw(picture)
        painter.ellipse((316, 334, 523, 505), fill=(195, 58, 33), outline=(44, 10, 5), width=5)
        painter.rectangle((600, 400, 800, 460), fill=(51, 120, 120))

        def encoded(quality):
            output = io.BytesIO()
            picture.save(output, "JPEG", quality=quality)
            return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")

        order = self.create_order()
        url = "/api/orders/" + order["id"]
        first = dict(self.capture_payload(), image_data=encoded(95), multi_view=True)
        side = dict(self.capture_payload(stage="side"), image_data=encoded(70), multi_view=True)
        self.assertNotEqual(first["image_data"], side["image_data"])
        self.assertEqual(self.json_call("POST", url + "/capture", first)[0], 200)
        self.assertEqual(self.json_call("POST", url + "/capture", side)[0], 409)
        _, current = self.json_call("GET", url)
        self.assertEqual([view["image_index"] for view in current["views"]], [1])

    def test_partial_reference_can_be_identified_but_cannot_apply_catalog_length(self):
        outline = [[600, 400], [800, 400], [800, 460], [600, 460]]
        self.install_adapter({
            "status": "reference_selection", "reason": "选择参照",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "orange", "model_version": "reference-part-fixture",
            "instances": [fruit(label="orange", box=[315, 335, 525, 505])],
            "reference_options": [{"id": "ref-key", "label": "键盘可见按键区", "axis_label": "可见边",
                                   "polygon": outline, "measurement_line": [[600, 430], [800, 430]],
                                   "measurement_scope": "part", "object_family": "keyboard",
                                   "part_kind": "key_cluster_frame", "part_polygons": [outline]}],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        code, first = self.post_auto(order["id"])
        self.assertEqual(code, 422)
        candidate, = first["reference_options"]
        self.assertEqual((candidate["measurement_scope"], candidate["visible_part_count"]), ("part", 1))
        scope = {"capture_token": first["capture_token"], "reference_id": "ref-key"}
        self.assertEqual(self.json_call("POST", url + "/clues", dict(scope, request_id=self.rid("part")))[0], 422)
        photos = [jpeg_data(600, 500), jpeg_data(640, 480), jpeg_data(640, 480)]
        query = dict(scope, request_id=self.rid("lookup"), detail_images=photos,
                     brand="Logitech", model="K380", layer="product", edge="width")
        status, specs = self.json_call("POST", url + "/specs", query)
        self.assertEqual(status, 200, specs)
        self.assertEqual(specs["photo_clues"]["photos"][0]["status"], "no_image")
        self.assertEqual(len(specs["detail_evidences"]), 2)
        self.assertEqual(specs["photo_clues"]["photos"][-1]["status"], "duplicate")
        row, = specs["candidates"]
        self.assertEqual((row["length_mm"], row["usable"]), (279, False))
        select = dict(scope, spec_id=row["id"], confirmed_spec=True, same_plane=True,
                      request_id=self.rid("blocked-spec"))
        self.assertEqual(self.json_call("POST", url + "/reference", select)[0], 422)
        unknown = dict(scope, market_image_index=0, request_id=self.rid("no-consent"),
                       detail_images=photos)
        self.assertEqual(self.json_call("POST", url + "/specs", unknown)[0], 400)

    def test_recognition_only_surface_uses_saved_instance_without_estimate(self):
        self.install_adapter({
            "status": "recognition_only", "reason": "香蕉识别预览",
            "quality": {"focus_ok": True, "exposure_ok": True},
            "detected_species": "banana", "model_version": "banana-fixture",
            "instances": [fruit(label="banana", box=[315, 335, 525, 505])],
        })
        order = self.create_order(species="auto")
        url = "/api/orders/" + order["id"]
        code, capture = self.post_auto(order["id"])
        self.assertEqual(code, 422)
        self.assertEqual((capture["vision_status"], capture["detected_species"]), ("recognition_only", "banana"))
        _, before = self.json_call("GET", url)
        body = {"instance_id": "i1", "image_index": 1}
        with patch("object_surface.preview_in_worker", return_value={"available": True, "points": []}) as worker:
            status, response = self.json_call("POST", url + "/surface", body)
            self.assertEqual(status, 200, response)
            self.assertEqual(response["object_label"], "banana")
            saved = worker.call_args.args
            self.assertEqual(hashlib.sha256(saved[0]).hexdigest(), response["photo_sha256"])
            self.assertEqual(saved[1], capture["detected_instances"][0]["mask"])
            self.assertEqual(self.json_call("POST", url + "/surface", dict(body, instance_id="unknown"))[0], 422)
        self.assertIsNone(before["prediction_g"])
        self.assertEqual(self.json_call("GET", url), (200, before))

    def test_automatic_inference_does_not_lock_out_another_order(self):
        detection_order = self.create_order(species="auto")
        other_order = self.create_order()
        running = threading.Event()
        release = threading.Event()
        captured = []

        def slow_inference(*args):
            running.set()
            if not release.wait(5):
                raise AssertionError("another independent order could not update during inference")
            raise server.vision.VisionRejected(422, "识别等待结束", persist_state="need_retake",
                                               data={"vision_status": "recognition_only"})

        with patch("vision.analyze", side_effect=slow_inference):
            thread = threading.Thread(target=lambda: captured.append(self.post_auto(detection_order["id"])))
            thread.start()
            try:
                self.assertTrue(running.wait(3))
                url = "/api/orders/" + other_order["id"]
                status, response = self.json_call("POST", url + "/capture", self.capture_payload())
                self.assertEqual(status, 200, response)
                self.assertTrue(thread.is_alive())
            finally:
                release.set()
                thread.join(10)
        self.assertEqual(captured[0][0], 422)


if __name__ == "__main__":
    unittest.main()
