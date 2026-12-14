import io
import json
import os
import unittest
from unittest.mock import patch

import scene_router_cloud as cloud


FEATURES = {"category": "banana", "shape": "irregular", "fruit_count": 2}
CANDIDATES = [
    {"id": "contour", "label": "轮廓旋转体", "evidence": "使用全轮廓。"},
    {"id": "ellipse", "label": "椭球", "evidence": "假设外形接近椭球。"},
    {"id": "segments", "label": "分段体", "evidence": "根据局部截面估计。"},
]


def encoded_response(content, finish_reason="stop"):
    return io.BytesIO(json.dumps({
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
    }).encode("utf-8"))


class MassRouterCloudTests(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "official-test-key"}, clear=True)
        opener = patch.object(cloud, "build_opener")
        self.addCleanup(settings.stop)
        self.addCleanup(opener.stop)
        settings.start()
        self.open = opener.start().return_value.open
        self.open.return_value = encoded_response(
            '{"selected":["segments","ellipse"],"reason":"分段截面与整体拟合互补。"}'
        )

    def test_official_deepseek_receives_only_scene_and_catalogue(self):
        self.assertEqual(cloud.advise_scene(FEATURES)["status"], "disabled")
        result = cloud.select_mass_pair({
            **FEATURES, "order_title": "private text", "image_data": "private photo", "weight_g": 200,
        }, [{**candidate, "weight_g": 200} for candidate in CANDIDATES])
        self.assertEqual(result, {
            "provider": "deepseek", "model": "deepseek-flash", "status": "ok",
            "selected": ["segments", "ellipse"], "reason": "分段截面与整体拟合互补。",
        })
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer official-test-key")
        body = json.loads(request.data)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(json.loads(body["messages"][1]["content"]), {
            "scene": FEATURES, "candidates": CANDIDATES,
        })
        self.assertEqual(self.open.call_args.kwargs, {"timeout": 10.0})
        self.open.assert_called_once()

    def test_explicit_off_and_untrusted_endpoint_do_not_use_global_key(self):
        with patch.dict(os.environ, {"FRUIT_SCENE_CLOUD_PROVIDER": "off"}):
            self.assertEqual(cloud.select_mass_pair(FEATURES, CANDIDATES)["status"], "disabled")
        for host in ("api.deepseek.com:777", "api.deepseek.com.other.example", "other.example"):
            with self.subTest(host=host), patch.dict(os.environ, {"FRUIT_SCENE_CLOUD_URL": f"https://{host}"}):
                self.assertEqual(cloud.select_mass_pair(FEATURES, CANDIDATES)["status"], "invalid_config")
        self.open.assert_not_called()

    def test_explicit_modelarts_uses_its_own_key_and_model(self):
        os.environ.update(
            FRUIT_SCENE_CLOUD_PROVIDER="modelarts",
            FRUIT_SCENE_CLOUD_URL="https://workspace.example/v2/",
            FRUIT_SCENE_CLOUD_MODEL="DeepSeek-V31",
            FRUIT_SCENE_CLOUD_API_KEY="modelarts-test-key",
        )
        result = cloud.select_mass_pair(FEATURES, CANDIDATES)
        self.assertEqual((result["provider"], result["model"], result["status"]),
                         ("modelarts", "DeepSeek-V31", "ok"))
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://workspace.example/v2/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer modelarts-test-key")

    def test_pair_timeout_override_has_its_own_limit(self):
        os.environ.update(
            FRUIT_SCENE_CLOUD_PROVIDER="deepseek",
            FRUIT_SCENE_CLOUD_API_KEY="scene-test-key",
            FRUIT_SCENE_CLOUD_TIMEOUT_S="3",
            FRUIT_MASS_CLOUD_TIMEOUT_S="15",
        )
        self.assertEqual(cloud.select_mass_pair(FEATURES, CANDIDATES)["status"], "ok")
        self.assertEqual(self.open.call_args.kwargs, {"timeout": 15.0})
        self.open.return_value = encoded_response('{"scene":"regular","suggestion":"use_geometry"}')
        self.assertEqual(cloud.advise_scene(FEATURES)["status"], "ok")
        self.assertEqual(self.open.call_args.kwargs, {"timeout": 3.0})
        os.environ["FRUIT_MASS_CLOUD_TIMEOUT_S"] = "15.01"
        self.assertEqual(cloud.select_mass_pair(FEATURES, CANDIDATES)["status"], "invalid_config")

    def test_single_pair_request_carries_only_bounded_interval_evidence(self):
        interval = {"lower_g": 80, "upper_g": 160, "nominal_probability": 0.8, "unit": "g"}
        evidence = {"geometry_center_g": 120, "geometry_range_g": [95, 145], "allowed_bounds_g": [22, 218],
                    "minimum_width_g": 46.22, "development_n": 19, "development_mae_g": 23.11,
                    "development_max_error_g": 73.75}
        self.open.return_value = encoded_response(json.dumps({
            "selected": ["segments", "ellipse"], "reason": "互补", "prediction_interval": interval,
        }))
        result = cloud.select_mass_pair(FEATURES, CANDIDATES, interval_evidence={
            **evidence, "image_data": "private photo", "truth_g": 130,
        })
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["prediction_interval"], interval)
        request = json.loads(self.open.call_args.args[0].data)
        self.assertEqual(json.loads(request["messages"][1]["content"])["interval_evidence"], evidence)
        self.assertIn("never calibrated coverage", request["messages"][0]["content"])
        self.open.assert_called_once()

    def test_invalid_response_does_not_return_any_selection(self):
        for content in (
            '{"selected":["contour","contour"],"reason":"重复"}',
            '{"selected":["contour","unknown"],"reason":"不存在"}',
            '{"selected":["contour"],"reason":"缺少"}',
            '{"selected":["contour","ellipse","segments"],"reason":"太多"}',
            '{"selected":["contour",{}],"reason":"类型错误"}',
            '{"selected":["contour","ellipse"],"reason":"文字","weight_g":200}',
            '{"selected":["contour","ellipse"],"reason":"一","reason":"二"}',
            '{"selected":["contour","ellipse"],"reason":" "}',
        ):
            with self.subTest(content=content):
                self.open.return_value = encoded_response(content)
                result = cloud.select_mass_pair(FEATURES, CANDIDATES)
                self.assertEqual(result["status"], "invalid_response")
                self.assertNotIn("selected", result)

    def test_insufficient_catalogue_does_not_use_cloud(self):
        for candidates in (CANDIDATES[:1], [CANDIDATES[0]] * 2):
            with self.subTest(candidates=candidates):
                self.assertEqual(cloud.select_mass_pair(FEATURES, candidates)["status"], "invalid_candidates")
        self.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
