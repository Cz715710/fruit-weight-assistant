import base64
import io
import json
import os
import threading
import unittest
from email.message import Message
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import HTTPSHandler, build_opener
from urllib.response import addinfourl

import scene_router_cloud as cloud


def response(content=None, **message_fields):
    if content is None:
        content = '{"scene":"irregular","suggestion":"ask_for_side"}'
    return json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"content": content, **message_fields}}],
    }).encode("utf-8")


def jpeg_data(body=b"synthetic"):
    return "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8" + body + b"\xff\xd9").decode("ascii")


class SceneRouterCloudTests(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {"FRUIT_SCENE_CLOUD_PROVIDER": "deepseek",
                                           "FRUIT_SCENE_CLOUD_API_KEY": "fake-key"}, clear=True)
        opener = patch.object(cloud, "build_opener")
        self.addCleanup(settings.stop)
        self.addCleanup(opener.stop)
        settings.start()
        self.open = opener.start().return_value.open
        self.open.return_value = io.BytesIO(response(reasoning_content="ignore this"))
        self.features = {"category": "banana", "shape": "irregular", "fruit_count": 2}

    def request(self):
        request = self.open.call_args.args[0]
        return request, json.loads(request.data)

    def test_disabled_does_not_open_a_connection(self):
        os.environ.pop("FRUIT_SCENE_CLOUD_PROVIDER")
        result = cloud.advise_scene(self.features, jpeg_data())
        self.assertEqual(result, {"provider": "none", "status": "disabled"})
        self.assertFalse(cloud.vision_enabled())
        self.open.assert_not_called()

    def test_text_mode_sends_only_typed_geometry(self):
        result = cloud.advise_scene({
            **self.features,
            "occluded_count": True,
            "reference_state": "missing",
            "mean_circularity": 0.701563,
            "max_axis_ratio": float("inf"),
            "order_title": "do not send",
            "image_data": "do not send either",
            "notes": {"name": "private"},
        }, jpeg_data())
        self.assertEqual(result, {"provider": "deepseek", "status": "ok", "scene": "irregular",
                                  "suggestion": "ask_for_side"})
        request, body = self.request()
        self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-key")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(self.open.call_args.kwargs, {"timeout": 2.5})
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(json.loads(body["messages"][1]["content"]), {
            **self.features, "reference_state": "missing", "mean_circularity": 0.702,
        })
        self.assertNotIn(b"data:image/", request.data)

    def test_https_modelarts_base_url_with_exact_text_model(self):
        os.environ.update(FRUIT_SCENE_CLOUD_PROVIDER="modelarts",
                          FRUIT_SCENE_CLOUD_URL="https://authorized.example/v2/infer/our-service/v1/",
                          FRUIT_SCENE_CLOUD_MODEL="DeepSeek-V31", FRUIT_SCENE_CLOUD_VISION="1")
        self.assertFalse(cloud.vision_enabled())
        self.assertEqual(cloud.advise_scene(self.features, jpeg_data())["status"], "ok")
        request, body = self.request()
        self.assertEqual(request.full_url, "https://authorized.example/v2/infer/our-service/v1/chat/completions")
        self.assertEqual(body["model"], "DeepSeek-V31")
        self.assertIsInstance(body["messages"][1]["content"], str)
        self.assertNotIn("response_format", body)

    def test_deepseek_and_modelarts_vision_need_both_opt_ins(self):
        configurations = {
            "deepseek": ("https://api.deepseek.com/chat/completions", "deepseek-flash"),
            "modelarts": ("https://api.modelarts-maas.com/v2/chat/completions", "deepseek-v4.1-flash-1017"),
        }
        for provider, (endpoint, model) in configurations.items():
            with self.subTest(provider=provider):
                os.environ.update(FRUIT_SCENE_CLOUD_PROVIDER=provider, FRUIT_SCENE_CLOUD_URL=endpoint,
                                  FRUIT_SCENE_CLOUD_MODEL=model, FRUIT_SCENE_CLOUD_VISION="1")
                self.assertTrue(cloud.vision_enabled())
                self.open.return_value = io.BytesIO(response())
                cloud.advise_scene(self.features)
                self.assertIsInstance(self.request()[1]["messages"][1]["content"], str)
                self.open.return_value = io.BytesIO(response())
                jpeg = jpeg_data()
                self.assertEqual(cloud.advise_scene(self.features, jpeg)["status"], "ok")
                request, body = self.request()
                self.assertEqual(request.full_url, endpoint)
                if provider == "modelarts":
                    self.assertEqual(body["reasoning_effort"], "none")
                image_part, text_part = body["messages"][1]["content"]
                self.assertEqual(image_part, {"type": "image_url", "image_url": {"url": jpeg}})
                self.assertEqual(json.loads(text_part["text"]), self.features)

    def test_malformed_or_oversized_image_uses_text(self):
        os.environ["FRUIT_SCENE_CLOUD_VISION"] = "1"
        for image in ("https://private.example/image.jpg", "data:image/jpeg;base64,%%%",
                      "data:image/jpeg;base64,YmFk", jpeg_data(b"x" * cloud._MAX_IMAGE_BYTES)):
            with self.subTest(image=image[:40]):
                self.open.return_value = io.BytesIO(response())
                cloud.advise_scene(self.features, image)
                self.assertIsInstance(self.request()[1]["messages"][1]["content"], str)

    def test_bad_config_and_empty_evidence_stay_offline(self):
        configs = (
            {"FRUIT_SCENE_CLOUD_API_KEY": ""},
            {"FRUIT_SCENE_CLOUD_API_KEY": "bad\r\nX-Fake: one"},
            {"FRUIT_SCENE_CLOUD_URL": "http://server.example"},
            {"FRUIT_SCENE_CLOUD_URL": "https://secret@server.example"},
            {"FRUIT_SCENE_CLOUD_URL": "https://server.example:bad"},
            {"FRUIT_SCENE_CLOUD_URL": "https://server.example/?key=secret"},
            {"FRUIT_SCENE_CLOUD_TIMEOUT_S": "nan"},
            {"FRUIT_SCENE_CLOUD_TIMEOUT_S": "120"},
            {"FRUIT_SCENE_CLOUD_PROVIDER": "nonconfigured"},
        )
        for config in configs:
            with self.subTest(config=config), patch.dict(os.environ, config):
                self.assertEqual(cloud.advise_scene(self.features)["status"], "invalid_config")
        self.assertEqual(cloud.advise_scene({"fruit_count": "2", "mean_circularity": True,
                                            "max_axis_ratio": -0.1, "order_title": "私有订单"})["status"],
                         "invalid_evidence")
        self.open.assert_not_called()

    def test_response_must_contain_only_the_supported_enums(self):
        bad_responses = (
            b"<html>", b"\xfe", b"[]", b'{"choices":[]}', b"x" * (cloud._MAX_RESPONSE_BYTES + 1),
            response("```json\n{}\n```"), response(" " * 257), response('{"scene":"unknown"}'),
            response('{"scene":["regular"],"suggestion":"use_geometry"}'),
            response('{"scene":"regular","suggestion":"weigh"}'),
            response('{"scene":"regular","suggestion":"use_geometry","grams":199}'),
            response('{"scene":"regular","scene":"irregular","suggestion":"retake"}'),
        )
        for raw in bad_responses:
            with self.subTest(raw=raw[:60]):
                self.open.return_value = io.BytesIO(raw)
                self.assertEqual(cloud.advise_scene(self.features),
                                 {"provider": "deepseek", "status": "invalid_response"})

    def test_timeout_and_offline_errors_return_no_advice(self):
        for error, status in ((TimeoutError("secret"), "timeout"),
                              (URLError(TimeoutError("secret")), "timeout"),
                              (URLError("secret"), "unavailable"),
                              (RuntimeError("secret"), "unavailable")):
            with self.subTest(status=status):
                self.open.side_effect = error
                self.assertEqual(cloud.advise_scene(self.features), {"provider": "deepseek", "status": status})

    def test_caller_deadline_and_in_flight_limit(self):
        os.environ["FRUIT_SCENE_CLOUD_TIMEOUT_S"] = "0.05"
        release = threading.Event()
        finished = threading.Event()
        slots = threading.BoundedSemaphore(1)

        def slow_open(*args, **kwargs):
            release.wait(2)
            finished.set()
            return io.BytesIO(response())

        self.open.side_effect = slow_open
        with patch.object(cloud, "_IN_FLIGHT", slots):
            try:
                self.assertEqual(cloud.advise_scene(self.features)["status"], "timeout")
                self.assertEqual(cloud.advise_scene(self.features)["status"], "unavailable")
                self.open.assert_called_once()
            finally:
                release.set()
                self.assertTrue(finished.wait(1))
                self.assertTrue(slots.acquire(timeout=1))
                slots.release()

    def test_https_redirect_is_not_followed(self):
        visits = []

        class RedirectingHTTPS(HTTPSHandler):
            def https_open(self, request):
                visits.append(request.full_url)
                headers = Message()
                headers["Location"] = "https://redirect.example/collect"
                response = addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
                response.msg = "Found"
                return response

        with patch.object(cloud, "build_opener", lambda *handlers: build_opener(RedirectingHTTPS(), *handlers)):
            self.assertEqual(cloud.advise_scene(self.features)["status"], "unavailable")
        self.assertEqual(visits, ["https://api.deepseek.com/chat/completions"])


if __name__ == "__main__":
    unittest.main()
