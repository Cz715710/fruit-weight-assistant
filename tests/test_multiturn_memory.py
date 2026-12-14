"""Dialogue regression tests for three distinct measurements on two support levels."""
import io
import unittest
from unittest.mock import patch

from PIL import Image

import orders
import reference_assistant as ra


class MultiTurnMemoryTests(unittest.TestCase):
    def setUp(self):
        image = io.BytesIO()
        Image.new("RGB", (640, 480), "gray").save(image, "JPEG")
        self.jpeg = image.getvalue()
        self.pending = dict(image_width=640, image_height=480, detected_instances=[])
        self.phone = dict(id="one", label="候选标线", axis_label="外沿",
                          measurement_line=[[35, 50], [195, 50]])
        self.box = dict(id="two", label="候选标线", axis_label="长边",
                        measurement_line=[[300, 200], [495, 200]])
        self.options = [self.phone, self.box]
        self.model = self.enterContext(patch.object(ra.cloud, "chat_reference"))
        self.enterContext(patch.object(ra.cloud, "_post", side_effect=AssertionError("offline test")))
        self.n = 0

    def ask(self, previous, message, **fields):
        self.n += 1
        answer = dict(reference_id="one", label="手机长边", placement="different_surface",
                      reply="两处有高低差。标线两端的实际长度是多少？")
        self.model.return_value = {**answer, **fields}
        payload = dict(message=message, selection_revision=previous.get("selection_revision"))
        return ra.chat(self.jpeg, self.pending, self.options, previous, payload,
                       "turn-" + str(self.n), guided=True)[0]

    def with_length(self, text="16.5cm"):
        state = self.ask({}, "用手机长边", object_quote="手机")
        state = self.ask(state, text, length_quote="16.5cm",
                         reply="拍照时镜头离手机大约多远？")
        self.assertEqual(state["plane"]["original_mm"], 165)
        self.assertRegex(state["guidance"]["reply"], "镜头|拍摄距离|相机")
        return state

    def with_distance(self):
        return self.ask(self.with_length(), "40cm", camera_quote="40cm",
                        reply="水果所在平面比手机高出多少？")

    @staticmethod
    def geometry(distance):
        return dict(camera_distance_mm=distance, gap_mm=20, parallel=True, overhead=True,
                    direction="fruit_closer", basis="手机平放桌面，水果在抬高的平板上")

    def with_projection(self):
        return self.ask(self.with_distance(), "水果这边高2厘米，直接估重", gap_quote="2厘米",
                        plane_geometry=self.geometry(400), estimate_quote="直接估重", reply="请核对换算结果。")

    def test_decimal_punctuation_and_followup_do_not_restart_the_length_question(self):
        for fields in (dict(length_quote="40cm"), dict(invalidate_size=True),
                       dict(length_quote="40cm", camera_quote="40cm", invalidate_size=True)):
            with self.subTest(fields=fields):
                state = self.with_length("16。5cm")
                # The model repeats its old question and may mistake this distance for a new size.
                state = self.ask(state, "40cm", **fields)
                self.assertEqual(state["plane"]["original_mm"], 165)
                self.assertEqual(state["plane"]["inputs"]["camera_distance_mm"], 400)
                self.assertNotIn("measured_length_mm", state)
                self.assertIsNone(orders.current_plane(state, self.phone))
                reply = state["guidance"]["reply"]
                self.assertNotRegex(reply, "实际长度是多少|镜头离.*多远|拍摄距离是多少")
                self.assertRegex(reply, "高出|高低差|高差|高度差|垫高|多高|相差")

    def test_a_side_question_keeps_the_current_reference_and_the_explanation(self):
        state = self.with_length()
        explained = self.ask(state, "为什么还要拍摄距离？", keep_context=True, reference_id="",
                             label="", placement="unknown",
                             reply="高低差会改变照片中的比例，拍摄距离能帮我校正。")
        self.assertEqual(explained["reference_id"], self.phone["id"])
        self.assertEqual(explained["plane"]["original_mm"], 165)
        self.assertIn("比例", explained["guidance"]["reply"])
        self.assertNotIn("estimate_requested", explained["guidance"])
        after = self.ask(explained, "40cm", camera_quote="40cm",
                         reply="手机和水果相差多高？")
        self.assertEqual(after["plane"]["original_mm"], 165)
        self.assertEqual(after["plane"]["inputs"]["camera_distance_mm"], 400)

    def test_projection_is_not_approved_by_a_request_to_estimate(self):
        state = self.with_projection()
        plane = orders.current_plane(state, self.phone)
        self.assertIsNotNone(plane)
        self.assertEqual(plane["original_mm"], 165)
        self.assertEqual(plane["equivalent_mm"], 156.8)
        self.assertFalse(plane["confirmed"])
        self.assertNotIn("estimate_requested", state["guidance"])
        self.assertNotIn("measured_length_mm", state)
        confirmed = ra.accept_plane(self.options, state,
                                    {"selection_revision": state["selection_revision"]}, "approved")
        self.assertTrue(orders.current_plane(confirmed, self.phone)["confirmed"])

    def test_correcting_camera_distance_requires_a_new_projection_approval(self):
        state = self.with_projection()
        approved = ra.accept_plane(self.options, state,
                                   {"selection_revision": state["selection_revision"]}, "approved")
        corrected = self.ask(approved, "刚才说错了，镜头离手机是50厘米", camera_quote="50厘米",
                             plane_geometry=self.geometry(500), reply="请核对新的换算结果。")
        plane = orders.current_plane(corrected, self.phone)
        self.assertIsNotNone(plane)
        self.assertEqual(plane["original_mm"], 165)
        self.assertEqual(plane["inputs"]["camera_distance_mm"], 500)
        self.assertEqual(plane["equivalent_mm"], 158.4)
        self.assertFalse(plane["confirmed"])
        self.assertNotIn("estimate_requested", corrected["guidance"])

    def test_switching_object_drops_old_scale_and_distance(self):
        state = self.with_distance()
        self.assertEqual(state["plane"]["inputs"]["camera_distance_mm"], 400)
        changed = self.ask(state, "改用旁边盒子的长边", reference_id="two", label="盒子长边",
                           object_quote="盒子")
        self.assertEqual(changed["reference_id"], self.box["id"])
        self.assertNotIn("original_mm", changed["plane"])
        self.assertNotIn("camera_distance_mm", changed["plane"].get("inputs", {}))
        self.assertNotIn("geometry", changed["plane"])
        self.assertNotIn("measured_length_mm", changed)
        self.assertIsNone(orders.current_plane(changed, self.box))

    def test_camera_and_gap_remain_attached_when_the_model_loses_the_selection(self):
        state = self.with_length()
        state = self.ask(state, "镜头离手机40公分", camera_quote="40公分",
                         reference_id="", placement="unknown")
        self.assertEqual(state["plane"]["inputs"]["camera_distance_mm"], 400)
        self.assertEqual(state["guidance"]["asking"], "gap_mm")
        for text in ("水果比手机高2厘米", "水果和手机相差2厘米"):
            with self.subTest(text=text):
                after = self.ask(state, text, length_quote="2厘米", invalidate_size=True)
                self.assertEqual(after["plane"]["original_mm"], 165)
                inputs = after["plane"]["inputs"]
                self.assertEqual((inputs["camera_distance_mm"], inputs["gap_mm"]), (400, 20))
                self.assertEqual(inputs.get("direction"), "fruit_closer" if "比" in text else None)
                self.assertNotIn("measured_length_mm", after)

    def test_correcting_just_the_length_keeps_depth_but_invalidates_approval(self):
        state = self.with_projection()
        state = ra.accept_plane(self.options, state,
                                {"selection_revision": state["selection_revision"]}, "approved")
        for invalidated in (False, True):
            after = self.ask(state, "手机长边改为15公分", length_quote="15公分", invalidate_size=invalidated)
            plane = orders.current_plane(after, self.phone)
            self.assertEqual(plane["original_mm"], 150)
            self.assertEqual(plane["inputs"], state["plane"]["inputs"])
            self.assertEqual(plane["equivalent_mm"], 142.5)
            self.assertFalse(plane["confirmed"])
            self.assertNotIn("estimate_requested", after["guidance"])

    def test_context_only_reply_cannot_repeat_known_measurements(self):
        state = self.with_distance()
        for repeat in ("你说手机多长？", "拍照时镜头离手机大约多远？"):
            after = self.ask(state, "这个为什么重要？", keep_context=True, reply=repeat)
            self.assertNotEqual(after["guidance"]["reply"], repeat)
            self.assertEqual(after["guidance"]["asking"], "gap_mm")
            self.assertEqual(after["plane"], state["plane"])

    def test_punctuated_reply_without_a_model_quote(self):
        state = self.ask({}, "用手机长边", object_quote="手机")
        answer = self.ask(state, "16。5公分。")
        self.assertEqual(answer["plane"]["original_mm"], 165)

    def test_spoken_details_without_punctuation_stay_separate(self):
        for text in ("手机长165毫米 镜头距离40厘米 高低差2厘米", "水果垫高2厘米镜头距离40厘米手机长边165毫米"):
            state = self.ask({}, text, length_quote="165毫米", camera_quote="40厘米", gap_quote="2厘米")
            self.assertEqual(state["plane"]["original_mm"], 165)
            self.assertEqual(state["plane"]["inputs"], dict(camera_distance_mm=400, gap_mm=20))
        for text in ("手机长165毫米还是镜头距离40厘米", "手机长165毫米长边150毫米"):
            state = self.ask({}, text, length_quote="165毫米")
            self.assertNotIn("original_mm", state["plane"])

    def test_conversational_distance_answers_do_not_replace_the_span(self):
        for message in ("大概40厘米吧", "40厘米是拍照距离"):
            after = self.ask(self.with_length(), message, length_quote="40厘米", reference_id="", placement="unknown")
            self.assertEqual(after["plane"]["original_mm"], 165)
            self.assertEqual(after["plane"]["inputs"], dict(camera_distance_mm=400))

    def test_spoken_height_comparison_only_needs_the_remaining_geometry(self):
        for clause, obj, direction in (
                ("水果比硬币高2厘米", "硬币", "fruit_closer"),
                ("水果比瓶盖低2厘米", "瓶盖", "reference_closer"),
                ("水果比相机镜头盖高2厘米", "镜头盖", "fruit_closer"),
                ("风铃鸟T60充电盒比苹果低了2厘米", "充电盒", "fruit_closer"),
                ("随手放的纸盒比水果所在平面高出2厘米", "纸盒", "reference_closer")):
            with self.subTest(clause=clause):
                msg = f"{clause}，镜头离{obj}40厘米"
                after = self.ask(self.with_length(), msg, reply="哪边更高？")
                self.assertEqual(after["plane"]["inputs"], dict(
                    gap_mm=20, camera_distance_mm=400, direction=direction))
                self.assertEqual(after["guidance"]["asking"], "overhead")
                self.assertIsNone(orders.current_plane(after, self.phone))
                projected = self.ask(after, "从正上方拍的", plane_geometry=self.geometry(400))
                self.assertEqual(projected["plane"]["geometry"]["direction"], direction)
                self.assertEqual(projected["plane"]["equivalent_mm"], 156.8 if direction == "fruit_closer" else 173.2)
                self.assertFalse(projected["plane"]["confirmed"])

    def test_unclear_height_comparisons_do_not_guess_the_direction(self):
        for text in ("水果和标线相差2厘米", "水果比瓶盖高2厘米吗", "如果硬币比水果低2厘米",
                     "水果顶部比硬币高2厘米", "苹果比橘子高2厘米", "瓶盖比硬币高2厘米"):
            self.assertNotIn("direction", ra.dialogue.facts(text, {}), text)


if __name__ == "__main__":
    unittest.main()
