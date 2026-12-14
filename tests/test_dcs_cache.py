"""Local deterministic cache checks, and an opt-in TTL test against a Redis endpoint."""
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import uuid

from PIL import Image

import dcs_cache as cache
import reference_assistant as assistant
import reference_assistant_cloud as cloud
import vision


ENV = {"FRUIT_REDIS_URL_FILE": "", "FRUIT_REDIS_URL": "", "FRUIT_CACHE_KEY_FILE": "",
       "FRUIT_REDIS_CA_FILE": "", "FRUIT_CACHE_VERSION": ""}
SPEC = dict(length_mm=60.0, source_url="https://example.org/product", source_title="Test",
            evidence="Width 60 mm", retrieved_at="2026-01-01T12:00:00+00:00")
ROUTE = dict(status="estimated", reference_confirmed=True, prediction_g=105,
             cloud_status="ok", models=[dict(version="A", prediction_g=100),
                                        dict(version="B", prediction_g=110)])
PENDING = dict(capture_token="capture-test", reference_input_version="test", reference_vision_signature="v1",
               image_width=640, image_height=480, detected_instances=[])
ASSIST = dict(capture_token="capture-test", reference_input_version="test", dialogue_id="dialogue-A",
              selection_revision="turn-A", reference_id="refA", guided=True, placement="same_surface",
              measured_length_mm=60.0, guidance={"reply": "请核对。"},
              chat_turns=[dict(dialogue_id="other", reference_id="refA", message="old"),
                          dict(dialogue_id="dialogue-A", reference_id="refA", message="60mm", reply="收到")])
BODY = dict(stage="first", species="apple", suggest_references=True)
SELECTION = dict(vision_status="reference_selection", model_version="v1",
                 detected_instances=[dict(id="a", box=[1, 2, 3, 4])])


class MemoryRedis:
    def __init__(self):
        self.raw = {}
        self.ttl = {}

    def getrange(self, key, start, end):
        return self.raw.get(key, b"")[start:end + 1]

    def set(self, key, data, ex):
        self.raw[key], self.ttl[key] = data, ex
        return True

    def ping(self):
        return True


class FallbackTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("redis") and importlib.util.find_spec("cryptography"),
                         "Optional Redis and AES-GCM dependencies unavailable")
    @patch.dict(os.environ, ENV)
    @patch.object(cache, "_retry_at", 0.0)
    def test_url_file_tls_and_invalid_config(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "url"
        path.write_text("rediss://:placeholder@example.invalid:6379/0\n", encoding="utf-8")
        os.environ.update(FRUIT_REDIS_URL_FILE=str(path), FRUIT_REDIS_CA_FILE="ca.pem")
        client, _, _ = cache._resources()
        options = client.connection_pool.connection_kwargs
        self.assertIs(options["ssl_check_hostname"], True)
        self.assertEqual(options["ssl_cert_reqs"], "required")
        self.assertEqual(options["ssl_ca_certs"], "ca.pem")
        self.assertNotIn("placeholder", repr(cache.status()))
        os.environ["FRUIT_REDIS_URL"] = "redis://localhost"
        self.assertFalse(cache.probe())
        for url in ("redis://example.invalid", "redis://localhost?socket_timeout=300", "http://localhost"):
            with self.assertRaises(ValueError):
                cache._client(url, "")

    @patch.dict(os.environ, ENV)
    def test_no_dependency_or_extra_work_when_disabled(self):
        with patch.object(cache, "_resources") as connect, patch.object(vision, "analyze") as analyze:
            self.assertFalse(cache.probe())
            producer = Mock(return_value=SPEC)
            cache.reference_spec("AC", "B", "width", None, producer)
            cache.reference_spec("AC", "B", "width", None, producer)
            self.assertEqual(producer.call_count, 2)
            cache.analyze("order", b"photo", 640, 480, BODY, {}, {})
            analyze.assert_called_once_with(b"photo", 640, 480, BODY, {}, {})
            project = Mock()
            cache.dialogue(PENDING, ASSIST, project, warm=True)
            project.assert_not_called()
            connect.assert_not_called()

    @patch.dict(os.environ, dict(ENV, FRUIT_REDIS_URL="redis://invalid"))
    @patch.object(cache, "_retry_at", 0.0)
    def test_down_or_missing_driver_runs_original_once_with_cooldown(self):
        for failed in (ImportError(), TimeoutError()):
            cache._retry_at = 0.0
            with patch.object(cache, "_resources", side_effect=failed) as connect:
                producer = Mock(return_value=SPEC)
                for _ in range(2):
                    self.assertIs(cache.reference_spec("AC", "B", "width", None, producer), SPEC)
                self.assertEqual(producer.call_count, 2)
                connect.assert_called_once()
                self.assertTrue(cache.status()["cooldown"])


@unittest.skipUnless(importlib.util.find_spec("cryptography"), "Optional AES-GCM dependency unavailable")
class CacheTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryRedis()
        for helper in (patch.dict(os.environ, dict(ENV, FRUIT_REDIS_URL="redis://localhost:6379")),
                       patch.object(cache, "_retry_at", 0.0),
                       patch.object(cache, "_client", return_value=self.store)):
            helper.start()
            self.addCleanup(helper.stop)

    def test_verified_lookup_only_exact_model_axis_component_and_active_authorization(self):
        with patch.object(cloud, "_key", return_value="test-api-key") as api, \
                patch.object(cloud, "_lookup", side_effect=[None, SPEC, SPEC, SPEC, SPEC]) as lookup:
            self.assertIsNone(cloud.search_reference_spec("Acme", "B123", "width"))
            self.assertEqual(cloud.search_reference_spec("Acme", "B123", "width"), SPEC)
            self.assertEqual(cloud.search_reference_spec("Acme", "B123", "width"), SPEC)
            self.assertEqual(lookup.call_count, 2)
            cloud.search_reference_spec("Acme", "B123", "height")
            cloud.search_reference_spec("Acme", "B124", "width")
            cloud.search_component_spec("Acme", "B123", "盒盖", "width")
            self.assertEqual(lookup.call_count, 5)
            api.return_value = ""
            self.assertIsNone(cloud.search_reference_spec("Acme", "B123", "width"))
        self.assertEqual(set(self.store.ttl.values()), {1800})
        for text in ("test-api-key", "B123", SPEC["source_url"]):
            self.assertNotIn(text, repr(self.store.raw))

    def test_conversation_uses_current_sql_snapshot_and_scoped_exchange(self):
        assistant.warm_dialogue(PENDING, ASSIST)
        self.assertEqual(set(self.store.ttl.values()), {600})
        jpeg = io.BytesIO()
        Image.new("RGB", (640, 480), "gray").save(jpeg, "JPEG")
        edge = dict(id="refA", label="外宽", axis_label="外沿", measurement_line=[[35, 50], [195, 50]])
        answer = dict(reference_id="refA", placement="same_surface", label="盒子外宽", reply="请核对。")
        with patch.object(assistant, "_dialogue", side_effect=AssertionError("expected a hit")), \
                patch.object(cloud, "chat_reference", return_value=answer) as chat:
            assistant.chat(jpeg.getvalue(), PENDING, [edge], ASSIST,
                           dict(message="是这个吗", selection_revision="turn-A"), "turn-B", guided=True)
            context = chat.call_args.kwargs["dialogue"]
            self.assertEqual(context["original_mm"], 60)
            self.assertEqual(context["exchange"], [{"user": "60mm", "assistant": "收到"}])
        project = Mock(wraps=assistant._dialogue)
        revised = dict(ASSIST, measured_length_mm=65)
        self.assertEqual(cache.dialogue(PENDING, revised, project)["original_mm"], 65)
        cache.dialogue(dict(PENDING, reference_vision_signature="v2"), ASSIST, project)
        cache.dialogue(dict(PENDING, capture_token="other"), dict(ASSIST, capture_token="other"), project)
        cache.dialogue(PENDING, dict(ASSIST, selection_revision="turn-B"), project)
        cache.dialogue(PENDING, dict(ASSIST, reference_id="refB"), project)
        self.assertEqual(project.call_count, 5)
        for text in ("capture-test", "60mm", "dialogue-A", "turn-A"):
            self.assertNotIn(text, repr(self.store.raw))

    def test_detection_replays_only_valid_selection_and_rebinds_to_inputs(self):
        def run(order="order", image=b"photo", body=BODY, config=None):
            with self.assertRaises(vision.VisionRejected) as result:
                cache.analyze(order, image, 640, 480, body, {}, config or {})
            self.assertEqual(result.exception.persist_state, "need_reference")
            return result.exception

        error = vision.VisionRejected(422, "请确认参照", "need_reference", data=SELECTION)
        with patch.object(vision, "analyze", side_effect=error) as analyze, \
                patch.object(vision, "reference_runtime_signature", return_value="v1") as version:
            original = run()
            hit = run(body=dict(BODY, request_id="new", image_base64="not used"))
            self.assertIsNot(hit, original)
            self.assertEqual(hit.data, SELECTION)
            hit.data["detected_instances"].clear()
            self.assertEqual(run().data, SELECTION)
            analyze.assert_called_once()
            run("other")
            run(image=b"changed")
            run(body=dict(BODY, species="orange"))
            run(config={"max_mask_points": 200})
            version.return_value = "v2"
            run()
            with patch.dict(os.environ, {"FRUIT_MAX_INSTANCES": "4"}):
                run()
            self.assertEqual(analyze.call_count, 7)
        self.assertEqual(set(self.store.ttl.values()), {300})

    def test_no_write_during_model_upgrade_or_after_failure(self):
        success = dict(vision_status="ok", instances=[{"id": 1}], model_version="new")
        with patch.object(vision, "analyze", return_value=success), \
                patch.object(vision, "reference_runtime_signature", side_effect=["old", "new"]):
            self.assertEqual(cache.analyze("o", b"img", 5, 5, BODY, {}, {}), success)
        with patch.object(vision, "analyze", side_effect=vision.VisionRejected(422, "bad photo")):
            with self.assertRaises(vision.VisionRejected):
                cache.analyze("o", b"img", 5, 5, BODY, {}, {})
        cache.mass_pair("o", "old", lambda: ROUTE, current_binding=lambda: "new")
        cache.mass_pair("o", "old", lambda: dict(ROUTE, cloud_status="timeout"))
        cache.mass_pair("o", "old", lambda: dict(ROUTE, status="prediction_failed"))
        self.assertFalse(self.store.raw)

    def test_pair_binding_order_and_release(self):
        calculate = Mock(return_value=ROUTE)
        for order, fingerprint in [("a", "v1"), ("a", "v1"), ("a", "v2"), ("b", "v2")]:
            self.assertEqual(cache.mass_pair(order, fingerprint, calculate), ROUTE)
        self.assertEqual(calculate.call_count, 3)
        with patch.dict(os.environ, {"FRUIT_CACHE_VERSION": "next"}):
            self.assertEqual(cache.mass_pair("a", "v1", calculate), ROUTE)
        self.assertEqual(calculate.call_count, 4)
        self.assertEqual(set(self.store.ttl.values()), {180})

    def test_ciphertext_swap_corruption_expiry_and_secret_rotation(self):
        secret = self.enterContext(tempfile.TemporaryDirectory())
        key = Path(secret) / "key"
        key.write_bytes(os.urandom(32))
        os.environ["FRUIT_CACHE_KEY_FILE"] = str(key)
        produce = Mock(return_value=SPEC)
        for model in ("m1", "m2"):
            cache.reference_spec("brand", model, "width", None, produce)
        key1, key2 = self.store.raw
        self.store.raw[key1] = self.store.raw[key2]
        self.store.raw[key2] = b"truncated"
        for model in ("m1", "m2"):
            cache.reference_spec("brand", model, "width", None, produce)
        self.assertEqual(produce.call_count, 4)
        with patch.object(time, "time", return_value=time.time() + 1801):
            cache.reference_spec("brand", "m2", "width", None, produce)
        key.write_bytes(os.urandom(32))
        cache.reference_spec("brand", "m1", "width", None, produce)
        self.assertEqual(produce.call_count, 6)

    def test_block_sensitive_fields_oversized_objects_and_binary_data(self):
        for sensitive in ({"image_base64": "photo"}, {"x": b"bytes"}, {"token": "test"},
                          {"nested": [{"api_key": "secret"}]}, {"x": "data:image/jpeg;base64,xxx"},
                          {"message": "sk-1234567890abcdef"}, {"huge": ["x" * 4000] * 80}):
            cache.mass_pair("a", "v", lambda: dict(ROUTE, extra=sensitive))
        self.assertFalse(self.store.raw)

    def test_cache_failure_keeps_output_and_business_error(self):
        self.store.set = Mock(side_effect=TimeoutError())
        producer = Mock(return_value=ROUTE)
        self.assertIs(cache.mass_pair("o", "v", producer), ROUTE)
        producer.assert_called_once()
        cache._retry_at = 0.0
        self.store.getrange = Mock(side_effect=TimeoutError())
        producer = Mock(side_effect=RuntimeError("model unavailable"))
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            cache.mass_pair("o", "v", producer)
        producer.assert_called_once()


@unittest.skipUnless(os.getenv("FRUIT_TEST_REDIS_URL"), "Opt in with FRUIT_TEST_REDIS_URL")
class LiveCacheTests(unittest.TestCase):
    def test_all_scopes_live_with_expiry(self):
        url = os.environ["FRUIT_TEST_REDIS_URL"]
        namespace = uuid.uuid4().hex
        env = dict(ENV, FRUIT_REDIS_URL=url, FRUIT_CACHE_VERSION=namespace,
                   FRUIT_REDIS_CA_FILE=os.getenv("FRUIT_TEST_REDIS_CA_FILE", ""))
        with patch.dict(os.environ, env):
            self.assertTrue(cache.probe(), "Redis ping failed")
            before = cache.status()["counts"]
            with patch.object(vision, "analyze", return_value=dict(
                    vision_status="ok", model_version="test", instances=[{"id": 1}])):
                for _ in range(2):
                    self.assertEqual(cache.reference_spec("Acme", "m", "width", None, lambda: SPEC), SPEC)
                    self.assertEqual(cache.mass_pair("o", "v", lambda: ROUTE), ROUTE)
                    self.assertEqual(cache.dialogue(PENDING, ASSIST, assistant._dialogue)["original_mm"], 60)
                    self.assertEqual(cache.analyze("o", b"img", 5, 5, BODY, {}, {})["vision_status"], "ok")
            after = cache.status()["counts"]
            for kind in ("spec", "dialogue", "vision", "mass"):
                for event in ("writes", "hits"):
                    key = kind + "_" + event
                    self.assertEqual(after.get(key, 0) - before.get(key, 0), 1, key)
            entry = cache._entry("mass", lambda: ["o", "v"])
            self.assertIn(entry.client.ttl(entry.key), range(1, 181))
