"""Regression cases for spoken or typed instructions. No user photos or API traffic."""
import io
import unittest
from unittest.mock import patch
from PIL import Image

import orders
import reference_assistant as ra


class DialogueTest(unittest.TestCase):
    def setUp(self):
        f = io.BytesIO()
        Image.new("RGB", (640, 480), "gray").save(f, "JPEG")
        self.jpeg = f.getvalue()
        self.pending = dict(image_width=640, image_height=480, detected_instances=[])
        self.edge = dict(id="one", label="候选标线", axis_label="外沿", measurement_line=[[35, 50], [195, 50]])
        self.options = [self.edge]
        self.n = 0

    def ask(self, state, message, **answer):
        self.n += 1
        default = dict(reference_id="one", placement="same_surface", reply="请核对。", label="盒子外宽")
        with patch.object(ra.cloud, "chat_reference", return_value={**default, **answer}):
            return ra.chat(self.jpeg, self.pending, self.options, state,
                           {"message": message, "selection_revision": state.get("selection_revision")},
                           "turn" + str(self.n), guided=True)[0]

    def test_multiple_instructions_one_turn_requires_current_intent(self):
        state = self.ask({}, "用右侧的盒子，宽60毫米，直接估重", length_quote="60毫米", estimate_quote="直接估重")
        self.assertEqual(state["measured_length_mm"], 60)
        self.assertTrue(state["guidance"]["estimate_requested"])
        for msg in ["先不要估重", "如果直接估重会怎样", "先确认一下", "可以直接估重吗？", "这是什么"]:
            after = self.ask(state, msg, estimate_quote="估重")
            self.assertNotIn("estimate_requested", after["guidance"])
        after = self.ask(state, "确认", estimate_quote="确认")
        self.assertTrue(after["guidance"]["estimate_requested"])
        self.assertNotIn("estimate_requested", self.ask({}, "直接估重", estimate_quote="直接估重")["guidance"])

    def test_model_may_not_invent_measurement_or_trigger_ambiguous_action(self):
        for change in (dict(needs_confirmation=True), dict(needs_clarification=True),
                       dict(placement="unknown"), dict(placement="different_surface"), dict(length_quote="75毫米")):
            fields = dict(length_quote="60毫米", estimate_quote="直接估重")
            state = self.ask({}, "用盒子，60毫米，直接估重", **{**fields, **change})
            self.assertNotIn("estimate_requested", state["guidance"])

    def test_new_line_can_preserve_a_stated_name_without_size(self):
        original = self.ask({}, "手机", object_quote="手机", label="手机长边")
        def check(candidates, *_args, **kwargs):
            self.assertEqual(kwargs["dialogue"]["edit_target"]["name"], "手机")
            return dict(reference_id=candidates[0]["id"], reply="音箱的型号是什么？",
                        label="音箱边", same_object=True, placement="different_surface")
        with patch.object(ra.cloud, "chat_reference", side_effect=check):
            result, _ = ra.accept_geometry(self.jpeg, self.pending, self.options, original,
                                           {"selection_revision": original["selection_revision"],
                                            "draw_new": True, "line": [[32, 90], [198, 90]]}, "redraw")
        self.assertIn("手机", result["label"])
        self.assertNotIn("音箱", result["guidance"]["reply"])
        self.assertNotIn("original_mm", result["plane"])

    def test_declining_more_info_keeps_corrected_size_but_cannot_start(self):
        args = dict(placement="different_surface", needs_confirmation=True)
        state = self.ask({}, "16.5mm", length_quote="16.5mm", **args)
        state = self.ask(state, "165mm", length_quote="165mm", **args)
        state = self.ask(state, "确认")
        self.assertNotIn("补充参照尺寸", state["guidance"]["reply"])
        state = self.ask(state, "不能", reference_id="", label="其他东西")
        self.assertEqual(state["reference_id"], "one")
        self.assertEqual(state["plane"]["original_mm"], 165)
        self.assertNotIn("？", state["guidance"]["reply"])
        self.assertIsNone(orders.current_plane(state, self.edge))
        self.assertNotIn("measured_length_mm", state)

    def test_height_adjustment_requires_review(self):
        geometry = dict(overhead=True, parallel=True, direction="fruit_closer", gap_mm=20,
                        camera_distance_mm=400, basis="水果放在垫起的平板上")
        state = self.ask({}, "用手机长边165毫米，直接估重", placement="different_surface",
                         length_quote="165毫米", estimate_quote="直接估重", plane_geometry=geometry)
        self.assertEqual(state["plane"]["equivalent_mm"], 156.8)
        self.assertFalse(state["plane"]["confirmed"])
        self.assertNotIn("estimate_requested", state["guidance"])

    def test_no_internal_candidate_ids_or_generic_model_question_for_coins(self):
        state = self.ask({}, "一元", label="1元硬币直径", reply="您要用 ref-1 还是 ref-2？")
        self.assertNotIn("ref-", state["guidance"]["reply"])
        self.assertNotIn("型号", state["guidance"]["reply"])

    def test_explicit_instruction_resolves_old_question_but_not_fresh_ambiguity(self):
        state = self.ask({}, "用盒子", needs_confirmation=True)
        msg = "用右边的盒子，左右最宽处60毫米，直接帮我算算"
        after = self.ask(state, msg, length_quote="60毫米", estimate_quote="帮我算算")
        self.assertEqual(after["measured_length_mm"], 60)
        self.assertTrue(after["guidance"]["estimate_requested"])
        for correction in ["60毫米左右，直接估重", "60毫米还是70毫米，直接估重", "先等一下再估重"]:
            review = self.ask(after, correction, length_quote="60毫米", estimate_quote="估重")
            self.assertNotIn("estimate_requested", review["guidance"])

    def test_interval_and_camera_distance_are_not_reference_size(self):
        facts = dict(placement="different_surface", reply="有高低差，需换算。请提供这条边的实际长度。")
        state = self.ask({}, "选左边的盒子", **facts)
        saved = self.ask(state, "165mm", length_quote="165mm", **facts)
        self.assertEqual(saved["plane"]["original_mm"], 165)
        reply = self.ask(saved, "400mm", length_quote="400mm", **facts)
        self.assertEqual(reply["plane"]["original_mm"], 165)
        self.assertNotIn("measured_length_mm", reply)

    def test_a_quick_reply_is_never_an_estimate_instruction(self):
        initial = self.ask({}, "用右边的盒子")
        saved = self.ask(initial, "60毫米", length_quote="60毫米")
        self.assertEqual(saved["measured_length_mm"], 60)
        selected = self.ask(saved, "是这件吗", reply="要用这个盒子吗？",
                            choices=["就用这个", "换一件"], needs_clarification=True)
        self.assertIn("就用这个", selected["guidance"]["choices"])
        response = self.ask(selected, "就用这个", estimate_quote="就用这个")
        self.assertNotIn("estimate_requested", response["guidance"])


if __name__ == "__main__":
    unittest.main()
