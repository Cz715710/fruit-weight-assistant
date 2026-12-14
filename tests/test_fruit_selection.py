"""Exercise the photo, fruit selection, reference and estimation HTTP transaction offline."""

import base64
import io
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from PIL import Image

import test_server_orders as fixtures


def fruit(key, label, cx, **changes):
    shape = fixtures.fruit(key, cx=cx, cy=350, rx=75, ry=75, label=label, confidence=.95,
                           box=[cx - 75, 275, cx + 75, 425], truncated=False, quality_ok=True)
    shape.update(changes)
    return shape


class FruitSelectionHTTPTests(unittest.TestCase):
    def setUp(self):
        self.http = fixtures.ServerOrderTests()
        self.http.setUp()
        self.addCleanup(self.http.tearDown)
        self.advice = self.enterContext(patch("scene_router.advisory", return_value={"status": "disabled"}))
        self.enterContext(patch("reference_assistant.cloud._post", side_effect=AssertionError("offline")))
        image = io.BytesIO()
        Image.new("RGB", (1600, 1200), "white").save(image, format="JPEG")
        self.image = "data:image/jpeg;base64," + base64.b64encode(image.getvalue()).decode("ascii")

    def setup_photo(self, instances, species="auto"):
        labels = {item["label"] for item in instances}
        self.http.install_adapter(dict(
            status="reference_selection", reason="待选择", model_version="fruit-fixture",
            instances=instances, detected_species=next(iter(labels)) if len(labels) == 1 else "mixed",
            quality=dict(focus_ok=True, exposure_ok=True),
            reference_options=[dict(id="edge", label="纸盒", part_kind="visible_edge",
                                    measurement_scope="whole", object_family="rectangle",
                                    polygon=[[300, 680], [600, 680], [600, 800], [300, 800]],
                                    measurement_line=[[300, 680], [600, 680]])]))
        status, order = self.http.json_call("POST", "/api/orders", dict(
            order_id="fruit-selection", mode="real", species=species,
            reference_policy="deepseek", primary_shape="smart"))
        self.assertEqual(status, 201, order)
        self.url = "/api/orders/" + order["id"]
        self.capture = dict(stage="first", analysis="auto", suggest_references=True,
                            cloud_scene_vision=True, request_id=self.http.rid("photo"), image_data=self.image)
        status, result = self.http.json_call("POST", self.url + "/capture", self.capture)
        self.assertEqual((status, result.get("order_state")), (422, "need_reference"), result)
        self.token = result["capture_token"]
        return result

    def post(self, action="select-fruit", **fields):
        body = dict(capture_token=self.token, request_id=self.http.rid(action))
        body.update(fields)
        return self.http.json_call("POST", self.url + "/" + action, body)

    def test_mixed_select_then_estimate_uses_only_selected_subjects(self):
        result = self.setup_photo([fruit("a", "apple", 180), fruit("b", "orange", 450),
                                   fruit("c", "apple", 680, occluded=True, occluded_side="left")])
        self.assertTrue(result["fruit_selection_required"])
        self.assertEqual(result["detected_species"], "mixed")
        self.assertEqual(len(result["detected_instances"]), 3)
        self.advice.assert_not_called()
        self.assertEqual(self.post("reference", reference_id="edge")[0], 409)
        self.assertEqual(self.post("reference-assist", mode="guided")[0], 409)
        chosen = dict(instance_ids=["c", "a"], request_id="chosen")
        status, order = self.post(**chosen)
        self.assertEqual(status, 200, order)
        self.assertEqual(self.post(**chosen), (200, order))
        self.advice.assert_called_once()
        features, image, subjects, allowed = self.advice.call_args.args
        self.assertEqual((features["fruit_count"], features["category"]), (2, "apple"))
        self.assertTrue(image and allowed)
        obs = order["observations"][-1]
        self.assertEqual((order["status"], obs["instance_count"], obs["detected_species"]),
                         ("need_reference", 2, "apple"))
        self.assertFalse(obs["fruit_selection_required"])
        self.assertEqual(obs["detected_instances"], subjects)
        self.assertEqual(len(obs["excluded_fruit_regions"]), 1)
        self.assertEqual(set(obs["excluded_fruit_regions"][0]), {"box", "mask"})
        self.assertEqual(obs["excluded_fruit_regions"][0]["box"], [375, 275, 525, 425])
        self.assertEqual([item["instance_id"] for item in subjects], ["a", "c"])
        self.assertEqual(subjects[-1]["occluded_side"], "left")
        self.assertNotEqual(obs["capture_token"], self.token)
        self.assertEqual(self.post("reference-assist", mode="guided")[0], 409)
        self.assertEqual(self.post(instance_ids=["a"])[0], 409)
        self.assertEqual(self.http.json_call("POST", self.url + "/capture", self.capture)[0], 409)
        self.token = obs["capture_token"]
        answer = dict(reference_id="edge", label="纸盒", placement="same_surface",
                      length_quote="12厘米", reply="实测12厘米。")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline"}), \
                patch("reference_assistant.cloud.chat_reference", return_value=answer) as review:
            status, guided = self.post("reference-assist", mode="guided", cloud_consent=True,
                                       message="纸盒这条边实测12厘米")
        self.assertEqual(status, 200, guided)
        scene = review.call_args.kwargs["scene"]
        self.assertEqual(len(review.call_args.kwargs["fruit_boxes"]), 2)
        with Image.open(io.BytesIO(base64.b64decode(scene.split(",")[1]))) as preview:
            def pixel(x):
                return preview.getpixel((round(x * preview.width / 1600), round(350 * preview.height / 1200)))
            self.assertGreater(pixel(180)[0], pixel(180)[2])
            self.assertLess(pixel(450)[0], pixel(450)[2])
        assist = guided["observations"][-1]["reference_assist"]
        if assist.get("needs_confirmation"):
            status, confirmed = self.post("reference-assist", mode="guided-choice",
                                          selection_revision=assist["selection_revision"])
            self.assertEqual(status, 200, confirmed)
            assist = confirmed["observations"][-1]["reference_assist"]
        status, measured = self.post("reference", reference_id="edge",
                                     selection_revision=assist["selection_revision"])
        self.assertEqual(status, 200, measured)
        self.assertEqual(measured["species"], "apple")
        self.assertEqual([item["instance_id"] for item in measured["draft"]["instances"]], ["a", "c"])
        self.assertEqual(self.post(**chosen)[0], 409)

    def test_reject_invalid_ids_mixing_bad_quality_and_injected_evidence(self):
        self.setup_photo([fruit("a", "apple", 175), fruit("b", "orange", 400),
                          fruit("c", "strawberry", 650, quality_ok=False),
                          fruit("d", "apple", 880, truncated=True), fruit("e", "banana", 1050),
                          fruit("dup", "orange", 1200), fruit("dup", "orange", 1390)])
        for ids in ([], "a", [[]], [True], ["a", "a"], ["a", "wrong"], ["a", "b"],
                    ["c"], ["d"], ["e"], ["dup"], ["dup", "wrong"]):
            with self.subTest(ids=ids):
                self.assertEqual(self.post(instance_ids=ids)[0], 422)
        self.assertEqual(self.post(instance_ids=["a"], instances=[])[0], 422)
        self.assertEqual(self.post(instance_ids=["a"], capture_token="old")[0], 409)
        self.advice.assert_not_called()
        saved = self.http.json_call("GET", self.url)[1]["observations"][-1]
        self.assertTrue(saved["fruit_selection_required"])
        self.assertEqual(saved["capture_token"], self.token)
        self.assertFalse(saved["detected_instances"][2]["quality_ok"])
        self.assertTrue(saved["detected_instances"][3]["truncated"])

    def test_same_species_subset_and_single_instance_bypass(self):
        for species in ("auto", "strawberry"):
            with self.subTest(species=species):
                result = self.setup_photo([fruit("a", "strawberry", 300), fruit("b", "strawberry", 700)], species)
                self.assertTrue(result["fruit_selection_required"])
                self.assertEqual(result["detected_species"], "strawberry")
                status, saved = self.post(instance_ids=["b"])
                self.assertEqual(status, 200, saved)
                self.assertEqual(saved["observations"][-1]["detected_instances"], result["detected_instances"][1:])
        result = self.setup_photo([fruit("single", "apple", 300)])
        self.assertFalse(result.get("fruit_selection_required"))
        self.assertEqual(self.post(instance_ids=["single"])[0], 409)

    def test_border_masks_excluded_and_selection_status_in_history(self):
        # Some detections only supply an occlusion flag. A mask ending at the top
        # of the frame is sufficient to exclude the incomplete background fruit.
        left = fruit("i1", "orange", 100, box=[0, 0, 169, 68],
                     mask=[[0, 35], [76, 68], [164, 20], [169, 0], [0, 0]])
        right = fruit("i2", "orange", 245, box=[171, 0, 324, 69],
                      mask=[[171, 0], [205, 59], [287, 69], [324, 30], [323, 0]])
        result = self.setup_photo([left, right, fruit("i3", "apple", 750)])
        self.assertEqual([i["truncated"] for i in result["detected_instances"]], [True, True, False])
        def summary():
            status, history = self.http.json_call("GET", "/api/orders/summary")
            self.assertEqual(status, 200)
            return history["orders"][0]
        self.assertIs(summary()["fruit_selection_required"], True)
        self.assertEqual(self.post(instance_ids=["i1", "i2"])[0], 422)
        status, selected = self.post(instance_ids=["i3"])
        self.assertEqual(status, 200, selected)
        self.assertEqual(selected["observations"][-1]["detected_instances"], result["detected_instances"][2:])
        row = summary()
        self.assertFalse(row.get("fruit_selection_required"))
        self.assertEqual(row["detected_species"], "apple")

    def test_new_photo_supersedes_select_in_flight(self):
        self.setup_photo([fruit("a", "apple", 300), fruit("b", "apple", 560)])
        started, resume = threading.Event(), threading.Event()

        def pause(*_):
            started.set()
            resume.wait(5)
            return {"status": "disabled"}

        self.advice.side_effect = pause
        with ThreadPoolExecutor(max_workers=1) as executor:
            selecting = executor.submit(self.post, instance_ids=["a"])
            try:
                self.assertTrue(started.wait(3))
                status, fresh = self.http.json_call("POST", self.url + "/capture",
                                                    dict(self.capture, request_id="new-photo"))
                self.assertEqual(status, 422, fresh)
            finally:
                resume.set()
            self.assertEqual(selecting.result()[0], 409)
        saved = self.http.json_call("GET", self.url)[1]["observations"][-1]
        self.assertEqual(saved["capture_token"], fresh["capture_token"])
        self.assertTrue(saved["fruit_selection_required"])


if __name__ == "__main__":
    unittest.main()
