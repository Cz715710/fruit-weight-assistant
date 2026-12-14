"""A component dimension must stay bound to the edge the shopper confirmed."""

import base64
import io
import os
import unittest
from unittest.mock import patch

from PIL import Image

import test_server_orders as fixtures


class GuidedComponentHTTPTests(unittest.TestCase):
    def setUp(self):
        # Compose the isolated HTTP fixture without inheriting its test methods.
        self.http = fixtures.ServerOrderTests()
        self.http.setUp()
        self.addCleanup(self.http.tearDown)
        self.http.install_adapter({
            "status": "reference_selection", "reason": "待确认", "detected_species": "orange",
            "model_version": "fixture-guided-component",
            "instances": [fixtures.fruit(label="orange", confidence=.94, box=[315, 335, 525, 505])],
            "quality": {"focus_ok": True, "exposure_ok": True},
            "reference_options": [{
                "id": "lid-edge", "label": "盒盖长边", "axis_label": "长边",
                "measurement_scope": "part", "part_kind": "visible_edge",
                "polygon": [[640, 580], [1040, 580], [1040, 780], [640, 780]],
                "measurement_line": [[640, 580], [1040, 580]],
            }],
        })
        status, order = self.http.json_call("POST", "/api/orders", {
            "order_id": "GUIDED-COMPONENT", "mode": "real", "species": "auto", "reference_policy": "deepseek",
        })
        self.assertEqual(status, 201, order)
        self.url = "/api/orders/" + order["id"]
        photo = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(photo, format="JPEG")
        status, capture = self.http.json_call("POST", self.url + "/capture", {
            "stage": "first", "analysis": "auto", "suggest_references": True, "multi_view": True,
            "request_id": self.http.rid("photo"),
            "image_data": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode("ascii"),
        })
        self.assertEqual((status, capture.get("order_state")), (422, "need_reference"), capture)
        self.token = capture["capture_token"]

    def post(self, action, **payload):
        return self.http.json_call("POST", self.url + "/" + action, dict(
            payload, capture_token=self.token, request_id=self.http.rid(action)))

    def test_lookup_survives_edge_confirmation_but_requires_explicit_component_approval(self):
        answer = {
            "reference_id": "lid-edge", "label": "盒盖长边", "placement": "same_surface",
            "needs_confirmation": True, "reply": "您指的是盒盖长边吗？",
            "brand": "Acme", "model": "BOX123", "component": "盒盖",
            "component_axis": "length", "wants_lookup": True,
        }
        source = {
            "length_mm": 120, "source_url": "https://acme.com/box123", "source_title": "Acme BOX123",
            "evidence": "盒盖长度：120 mm", "retrieved_at": "2026-12-12T00:00:00+00:00",
        }
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud._post", side_effect=AssertionError("unexpected cloud call")), \
                patch("reference_assistant.cloud.chat_reference", return_value=answer) as chat, \
                patch("reference_assistant.cloud.search_component_spec", return_value=source) as lookup:
            status, proposed = self.post("reference-assist", mode="guided", cloud_consent=True,
                                         message="请帮我查一下 Acme BOX123 盒盖的长边尺寸")
            self.assertEqual(status, 200, proposed)
            lookup.assert_called_once_with("Acme", "BOX123", "盒盖", "length")
            tentative = proposed["observations"][-1]["reference_assist"]
            self.assertTrue(tentative["needs_confirmation"])
            revision = tentative["selection_revision"]
            status, error = self.post("reference", reference_id="lid-edge", selection_revision=revision,
                                      confirmed_component=True)
            self.assertEqual(status, 422, error)

            # Confirming the line is local and does not grant another cloud request.
            status, approved = self.post("reference-assist", mode="guided-choice", selection_revision=revision)
            self.assertEqual(status, 200, approved)
            chat.assert_called_once()
            lookup.assert_called_once()
        assist = approved["observations"][-1]["reference_assist"]
        self.assertFalse(assist["needs_confirmation"])
        self.assertEqual(assist["component_spec"]["length_mm"], 120)
        self.assertEqual(assist["component_spec"]["source_url"], source["source_url"])
        self.assertIsNone(assist.get("spec"))
        self.assertIsNone(assist.get("measured_length_mm"))
        self.assertIsNone(approved.get("draft"))

        current = {"reference_id": "lid-edge", "selection_revision": assist["selection_revision"]}
        for invalid in ({}, {"auto_spec": True, "confirmed_spec": True}, {"length_mm": 120}):
            with self.subTest(invalid=invalid):
                status, error = self.post("reference", **current, **invalid)
                self.assertEqual(status, 422, error)
        self.assertEqual(self.post("reference", reference_id="lid-edge", selection_revision=revision,
                                   confirmed_component=True)[0], 409)
        status, measured = self.post("reference", **current, confirmed_component=True)
        self.assertEqual(status, 200, measured)
        self.assertEqual(measured["draft"]["reference"]["length_mm"], 120)
        self.assertEqual(measured["observations"][-1]["selected_reference"]["measurement_line"],
                         [[640, 580], [1040, 580]])

    def test_plane_conversion_is_confirmed_locally_before_separate_estimation(self):
        answer = {
            "reference_id": "lid-edge", "label": "盒盖长边", "placement": "different_surface",
            "reply": "盒盖和水果有高低差。", "length_quote": "12厘米",
            "plane_geometry": {
                "direction": "fruit_closer", "parallel": True, "overhead": True,
                "gap_mm": 20, "camera_distance_mm": 400,
                "basis": "水果放在木板上，盒盖放在桌面。",
            },
        }
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-fixture"}), \
                patch("reference_assistant.cloud._post", side_effect=AssertionError("unexpected cloud call")), \
                patch("reference_assistant.cloud.chat_reference", return_value=answer) as chat:
            status, preview = self.post("reference-assist", mode="guided", cloud_consent=True,
                                        message="盒盖长边实测12厘米")
            self.assertEqual(status, 200, preview)
            tentative = preview["observations"][-1]["reference_assist"]
            # 120 mm at the reference plane corresponds to 120 * (400 - 20) / 400 mm.
            self.assertAlmostEqual(tentative["plane"]["equivalent_mm"], 114)
            self.assertFalse(tentative["plane"].get("confirmed"))
            self.assertIsNone(tentative.get("measured_length_mm"))
            self.assertIsNone(preview.get("draft"))
            revision = tentative["selection_revision"]
            status, error = self.post("reference", reference_id="lid-edge", selection_revision=revision,
                                      confirmed_plane=True)
            self.assertIn(status, (409, 422), error)
            status, error = self.post("reference-assist", mode="guided-plane", selection_revision="obsolete")
            self.assertEqual(status, 409, error)
            status, error = self.post("reference-assist", mode="guided-plane", selection_revision=revision,
                                      equivalent_mm=999)
            self.assertIn(status, (400, 422), error)

            status, approved = self.post("reference-assist", mode="guided-plane", selection_revision=revision)
            self.assertEqual(status, 200, approved)
            assist = approved["observations"][-1]["reference_assist"]
            self.assertIs(assist["plane"]["confirmed"], True)
            self.assertAlmostEqual(assist["plane"]["equivalent_mm"], 114)
            self.assertNotEqual(assist["selection_revision"], revision)
            self.assertIsNone(approved.get("draft"))
            current = {"reference_id": "lid-edge", "selection_revision": assist["selection_revision"]}
            for invalid in ({}, {"confirmed_plane": True, "length_mm": 999}):
                with self.subTest(invalid=invalid):
                    status, error = self.post("reference", **current, **invalid)
                    self.assertIn(status, (400, 422), error)
            status, measured = self.post("reference", **current, confirmed_plane=True)
            self.assertEqual(status, 200, measured)
            self.assertAlmostEqual(measured["draft"]["reference"]["length_mm"], 114)
            self.assertGreater(measured["draft"]["prediction_g"], 0)
            chat.assert_called_once()
