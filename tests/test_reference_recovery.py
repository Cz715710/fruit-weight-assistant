"""Isolated guided-reference tests. No real customer photos or network calls."""
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import orders
import reference_assistant as assistant
import reference_assistant_cloud as cloud


class GuidedRecoveryTests(unittest.TestCase):
    @patch("reference_assistant_cloud.time.monotonic")
    def test_nested_reviews_share_a_turn_deadline_and_release_it(self, now):
        now.return_value = 100
        with cloud.turn_budget():
            now.return_value = 168
            with cloud.turn_budget():
                self.assertEqual(cloud._bounded(lambda deadline: deadline, 25), 175)
            now.return_value = 176
            with patch.object(cloud, "_start") as start:
                self.assertIsNone(cloud._bounded(lambda deadline: deadline, 25))
                start.assert_not_called()
        self.assertEqual(cloud._bounded(lambda deadline: deadline, 25), 201)

    def setUp(self):
        output = io.BytesIO()
        Image.new("RGB", (600, 800), "white").save(output, "JPEG")
        self.photo = output.getvalue()
        self.pending = {"image_width": 600, "image_height": 800, "detected_instances": []}
        self.first = {"id": "a", "measurement_line": [[50, 90], [210, 90]],
                      "label": "物品", "axis_label": "长边"}
        self.second = {"id": "b", "measurement_line": [[180, 600], [400, 600]],
                       "label": "物品", "axis_label": "长边"}
        self.rejected = {"reply": "架子比桌面高，物品和水果不在同一层。", "reference_id": "",
                         "region": [.05, .06, .4, .17], "label": "盒盖", "placement": "different_surface"}
        self.alternate = {"reply": "使用这条边。", "reference_id": "b", "label": "木板直边",
                          "placement": "same_surface"}

    def ask(self, previous, payload):
        return assistant.chat(self.photo, self.pending, [self.first, self.second],
                              previous, payload, "turn-2", guided=True)

    @patch("reference_assistant.cloud.chat_reference")
    def test_seek_alternative_without_reusing_the_off_plane_length(self, ask):
        ask.side_effect = [self.rejected, dict(self.alternate, length_quote="8厘米")]
        result, _ = self.ask({}, {"message": "用盖子的短边，8厘米"})
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(ask.call_args.args[2:5], (None, [], ""))
        self.assertEqual(ask.call_args.kwargs["exclude"]["region"], self.rejected["region"])
        self.assertEqual(result["reference_id"], "b")
        self.assertTrue(result["needs_confirmation"])
        self.assertTrue(result["guidance"]["alternative"])
        self.assertIn("木板直边", result["guidance"]["reply"])
        self.assertNotIn("measured_length_mm", result)
        self.assertNotIn("proposed_length_mm", result)
        self.assertEqual(result["chat_turns"][0]["reply"], self.rejected["reply"])

    @patch("reference_assistant.cloud.chat_reference")
    def test_failed_secondary_review_keeps_region_and_never_loops(self, ask):
        for alternate in (self.rejected, None, dict(self.alternate, reference_id="a")):
            ask.reset_mock()
            ask.side_effect = [self.rejected, alternate]
            result, recovered = self.ask({}, {})
            self.assertEqual(ask.call_count, 2)
            self.assertEqual(result["placement"], "different_surface")
            self.assertEqual(result["guidance"]["preview_region"], self.rejected["region"])
            self.assertNotIn("reference_id", result)
            self.assertIsNone(recovered)

    @patch("reference_assistant.cloud.chat_reference")
    def test_explicit_change_excludes_previous_edge_and_stale_revision(self, ask):
        previous = {"guided": True, "guidance": {"id": "old-id"}, "reference_id": "a",
                    "measured_length_mm": 75, "spec": {"length_mm": 76}, "chat_turns": [
                        {"message": "旧尺寸", "reference_id": "a"}]}
        with self.assertRaises(orders.Rejected):
            self.ask(previous, {"find_another": True, "selection_revision": "stale"})
        ask.assert_not_called()
        ask.return_value = self.alternate
        result, _ = self.ask(previous, {"find_another": True, "selection_revision": "old-id"})
        self.assertEqual([c["id"] for c in ask.call_args.args[0]], ["b"])
        self.assertEqual(ask.call_args.args[2:5], (None, [], ""))
        self.assertNotIn("spec", result)
        self.assertNotIn("measured_length_mm", result)
        self.assertTrue(result["needs_confirmation"])

    @patch("reference_assistant.cloud.chat_reference")
    def test_off_plane_decision_clears_all_size_sources(self, ask):
        previous = {"guided": True, "reference_id": "a", "selection_revision": "one",
                    "spec": {"length_mm": 108}, "proposed_length_mm": 110, "measured_length_mm": 112,
                    "model_hint": "X123", "lookup_attempted": True}
        ask.return_value = dict(self.rejected, reference_id="a", length_quote="10厘米")
        result, _ = self.ask(previous, {"message": "实际10厘米"})
        for key in assistant._DIMENSION_FIELDS:
            self.assertNotIn(key, result)
        ask.return_value = dict(self.alternate, reference_id="a")
        result, _ = self.ask(result, {"message": "它也在木板上"})
        self.assertNotIn("measured_length_mm", result)
        self.assertNotIn("spec", result)

    @patch("reference_assistant.cloud.chat_reference")
    def test_legacy_off_plane_record_cannot_resurrect_a_previous_measurement(self, ask):
        previous = {"guided": True, "reference_id": "a", "selection_revision": "old",
                    "placement": "different_surface", "measured_length_mm": 75,
                    "spec": {"length_mm": 76}, "proposed_length_mm": 77}
        ask.return_value = dict(self.alternate, reference_id="a")
        result, _ = self.ask(previous, {"message": "我看错了，它们其实都在桌面上"})
        for key in assistant._DIMENSION_FIELDS:
            self.assertNotIn(key, result)

    @patch("reference_assistant.cloud.chat_reference")
    def test_an_unsuccessful_switch_does_not_accept_the_rejected_edge(self, ask):
        previous = {"guided": True, "reference_id": "a", "selection_revision": "old",
                    "needs_confirmation": True, "proposed_length_mm": 80}
        ask.return_value = {"reference_id": "", "reply": "没有合适的边。", "placement": "unknown"}
        result, _ = self.ask(previous, {"find_another": True, "selection_revision": "old"})
        self.assertNotIn("reference_id", result)
        self.assertNotIn("proposed_length_mm", result)
        self.assertNotIn("needs_confirmation", result)

    @patch("reference_assistant.cloud.chat_reference")
    def test_new_edge_from_overview_needs_a_separate_visual_check(self, ask):
        def respond(candidates, *args, **kwargs):
            if kwargs.get("check_edited_line"):
                self.assertEqual(len(candidates), 1)
                self.assertFalse(candidates[0]["whole_object"])
                return dict(self.alternate, reference_id=candidates[0]["id"])
            return {"reference_id": "", "reply": "核实这条边", "placement": "same_surface",
                    "region": [.1, .2, .7, .6], "label": "木板边缘",
                    "edge_line": [[.12, .25], [.65, .26]]}
        ask.side_effect = respond

        empty, rejected = self.ask({}, {})
        self.assertIsNone(rejected)
        self.assertNotIn("reference_id", empty)
        ask.reset_mock()
        image = Image.new("RGB", (600, 800), "white")
        ImageDraw.Draw(image).polygon([(72, 200), (389, 208), (389, 290), (72, 290)], fill="gray")
        output = io.BytesIO()
        image.save(output, "JPEG")
        self.photo = output.getvalue()
        result, recovered = self.ask({}, {})
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(result["reference_id"], recovered["id"])
        self.assertTrue(result["needs_confirmation"])
        self.assertEqual(recovered["part_kind"], "visible_edge")
        self.assertFalse(recovered.get("shopper_drawn"))
        for point, target in zip(recovered["measurement_line"], [[72, 200], [389, 208]]):
            for coordinate, expected in zip(point, target):
                self.assertAlmostEqual(coordinate, expected, delta=2)
        self.assertNotIn("spec", result)

    @patch("reference_assistant_cloud._key", return_value="fixture")
    @patch("reference_assistant_cloud._post")
    def test_numbered_scene_and_retry_without_implicit_edit_approval(self, post, _key):
        scene = assistant._scene_preview(self.photo, [], guided=True)
        candidate = dict(id="a", line=[[.10, .4], [.8, .4]])
        reply = dict(reply="请调整标线。", keep_context=True, selected_id="")
        post.side_effect = [{"choices": [{"finish_reason": "length"}]},
                            {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]}]
        result = cloud.chat_reference([candidate], [], "a", [], "", scene=scene, guided=True, check_edited_line=True)
        self.assertEqual(result["reference_id"], "")
        self.assertEqual(post.call_count, 2)
        request = post.call_args_list[0].args[1]
        self.assertEqual(request["thinking"]["type"], "enabled")
        self.assertEqual(post.call_args.args[1]["thinking"]["type"], "disabled")
        content = request["messages"][1]["content"]
        self.assertEqual(json.loads(content[0]["text"])["candidates"], [dict(candidate, map_number=1)])
        clean, marked = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
        self.assertEqual(clean, scene)
        self.assertNotEqual(clean, marked)
        self.assertNotIn("map_number", candidate)

    def test_cloud_line_must_be_finite_and_inside_the_preview(self):
        def parse(line):
            raw = dict(self.rejected, selected_id="", edge_line=line)
            response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(raw)}}]}
            return cloud._chat_answer(response, set(), True)
        good = [[.1, .1], [.3, .1]]
        self.assertEqual(parse(good)["edge_line"], good)
        for line in ([[.1,.1], [.7,.1]], [[True,0],[0,0]], [], "bad", [[.2,.1],[float("nan"),.1]]):
            self.assertNotIn("edge_line", parse(line))

    @patch("reference_assistant.cloud.chat_reference")
    def test_lookup_confirmation_continues_with_own_question_and_keeps_only_this_dialogue(self, ask):
        question = "能看清盒底标签上的型号吗？"
        ask.return_value = dict(self.alternate, reply="你指的是图中这条边吗？", needs_confirmation=True,
                                after_choice=question)
        proposed, _ = self.ask({}, {"message": "我这里估计不太准，你帮我检索一下这个规格"})
        for method in ("button", "text"):
            payload = {"selection_revision": "turn-2"}
            if method == "button":
                chosen = assistant.accept_choice([self.second], proposed, payload, "ok")
            else:
                chosen, _ = self.ask(proposed, dict(payload, message="是的"))
            self.assertEqual(chosen["guidance"]["reply"], question)
            self.assertEqual(chosen["lookup_status"], "need_model")
            self.assertNotIn("measured_length_mm", chosen)
        ask.return_value = dict(self.alternate, reply="侧面有可辨认的商标吗？")
        answer, _ = self.ask(chosen, {"message": "底下看不清"})
        self.assertEqual(ask.call_args.kwargs["dialogue"]["last_reply"], question)
        self.assertEqual(answer["guidance"]["reply"], ask.return_value["reply"])
        self.assertEqual(ask.call_count, 2)

    @patch("reference_assistant.cloud.chat_reference")
    def test_multiple_turns_preserve_relevant_context_but_never_execute_instructions(self, ask):
        state = {}
        for i in range(28):
            ask.return_value = dict(self.alternate, reply=f"还能看清第{i}个字吗？")
            state, _ = assistant.chat(self.photo, self.pending, [self.second], state, {"message": f"补充{i}"},
                                      f"id-{i}", guided=True)
        self.assertEqual(len(state["chat_turns"]), 24)
        self.assertEqual(len(ask.call_args.args[3]), 10)
        self.assertEqual(ask.call_args.args[3][-1], {"message": "补充26"})
        for unsafe in ("已经开始估重", "请发送验证码", "请访问 https://example.com", "约重187.2克", "应该是120毫米"):
            ask.return_value = dict(self.alternate, reply=unsafe, length_quote="120毫米")
            state, _ = self.ask(state, {"message": "我不知道"})
            self.assertNotEqual(state["guidance"]["reply"], unsafe)
            self.assertNotIn("measured_length_mm", state)
        ask.return_value = dict(self.alternate, reference_id="a")
        switched, _ = self.ask(state, {"message": "换成另一件"})
        self.ask(switched, {"message": "继续"})
        self.assertEqual(ask.call_args.args[3], [{"message": "换成另一件"}])

    @patch("reference_assistant.cloud.search_component_spec", return_value=None)
    @patch("reference_assistant.cloud.chat_reference")
    def test_retry_only_when_requested_and_dimensions_never_transfer(self, ask, search):
        ask.return_value = dict(self.alternate, brand="Acme", model="B123", component="木板", component_axis="width")
        state, _ = self.ask({}, {"message": "帮我查这个规格"})
        self.assertEqual(state["lookup_status"], "not_found")
        state, _ = self.ask(state, {"message": "还有其他办法吗"})
        self.assertEqual(search.call_count, 1)
        state, _ = self.ask(state, {"message": "再帮我查一下"})
        self.assertEqual(search.call_count, 2)
        ask.return_value = dict(self.alternate, reference_id="a")
        state, _ = self.ask(state, {"message": "换另一件"})
        self.assertNotIn("lookup_status", state)
        self.assertNotIn("brand_hint", state)

    @patch("reference_assistant.cloud.chat_reference")
    def test_camera_distance_never_becomes_length_and_correction_requires_reapproval(self, ask):
        geometry = dict(parallel=True, overhead=True, direction="reference_closer", gap_mm=20,
                        camera_distance_mm=400, basis="参照物垫高了")
        off = dict(self.rejected, reference_id="a", plane_geometry=geometry, length_quote="12厘米")
        ask.return_value = off
        state, _ = self.ask({}, {"message": "盒盖实测12厘米，镜头距桌面40厘米"})
        self.assertEqual(state["plane"]["equivalent_mm"], 126)
        choice = assistant.accept_plane([self.first], state, {"selection_revision": "turn-2"}, "ack")
        ask.return_value = dict(off, length_quote="50厘米", plane_geometry=dict(geometry, camera_distance_mm=500))
        updated, _ = self.ask(choice, {"message": "改一下，镜头距参照物50厘米"})
        self.assertFalse(updated["plane"]["confirmed"])
        self.assertEqual(updated["plane"]["original_mm"], 120)
        self.assertEqual(updated["plane"]["equivalent_mm"], 124.8)
        ask.return_value = dict(self.alternate, reference_id="a")
        same, _ = self.ask(updated, {"message": "其实在同一层"})
        self.assertNotIn("plane", same)
        self.assertNotIn("measured_length_mm", same)
        for patch_values in ({"overhead": 1}, {"gap_mm": -10}, {"gap_mm": 100}, {"basis": ""},
                             {"parallel": False}, {"camera_distance_mm": float("nan")}, {"direction": "unclear"}):
            self.assertIsNone(orders.equivalent_reference_mm(120, dict(geometry, **patch_values)))

    @patch("reference_assistant.cloud.search_component_spec")
    @patch("reference_assistant.cloud.chat_reference")
    def test_preview_requires_real_span_then_rechecks_query_on_draw_or_click(self, ask, search):
        query = "用左侧白色盒盖，Acme Box123，帮我查最宽处的外宽。"
        self.first["polygon"] = [[50, 90], [210, 90], [210, 120], [50, 120]]
        ask.return_value = dict(reference_id="", placement="same_surface", label="白色盒盖",
                                reply="按你给的品牌型号查最宽外宽。", region=[.05, .06, .4, .17],
                                scene_choices=[{"id": "a", "label": "白色盒盖"}])
        state, _ = self.ask({}, {"message": query})
        search.assert_not_called()
        self.assertEqual(state["lookup_status"], "need_span")
        self.assertNotIn("lookup_attempted", state)
        self.assertNotIn("reference_id", state)
        self.assertIn("暂未查询", state["guidance"]["reply"])
        self.assertTrue(state["guidance"]["redraw_required"])
        self.assertEqual(state["chat_turns"][-1]["message"], query)

        def review(candidates, *args, **kwargs):
            self.assertEqual(kwargs["dialogue"]["edit_target"]["lookup_query"], query)
            return dict(reference_id=candidates[0]["id"], same_object=True, label="盒盖外宽",
                        brand="Acme", model="Box123", component="盒盖", component_axis="width",
                        placement="same_surface", reply="我来查一下。")
        ask.side_effect = review
        search.return_value = {"length_mm": 80, "source_url": "https://acme.example/Box123"}
        payload = {"selection_revision": state["selection_revision"]}
        for mode in ("draw", "click"):
            search.reset_mock()
            if mode == "draw":
                ready, _ = assistant.accept_geometry(self.photo, self.pending, [self.first], state,
                    dict(payload, draw_new=True, line=self.first["measurement_line"]), "draw")
            else:
                ready, _ = self.ask(state, dict(payload, clicked_id="a"))
            search.assert_called_once_with("Acme", "Box123", "盒盖", "width")
            self.assertEqual(ready["lookup_status"], "verified")
            self.assertEqual(ready["component_spec"]["reference_id"], ready["reference_id"])
            self.assertNotIn("estimate_requested", ready["guidance"])
            self.assertIn("核对", ready["guidance"]["reply"])

        search.reset_mock()
        ask.side_effect = None
        ask.return_value = dict(self.alternate, reference_id="a", label="盒盖外宽", same_object=False,
                                brand="Acme", model="Box123", component="盒盖", component_axis="width")
        other, _ = self.ask(state, dict(payload, clicked_id="a"))
        search.assert_not_called()
        self.assertNotIn("model_hint", other)
        self.assertIsNone(assistant._pending_lookup(self.pending, state, self.second))

    @patch("reference_assistant.cloud.search_component_spec", return_value={"length_mm": 93})
    @patch("reference_assistant.cloud.chat_reference")
    def test_lookup_with_current_line_waits_for_size_approval(self, ask, search):
        ask.return_value = dict(self.alternate, keep_context=True, brand="Acme", model="BX93",
                                component="木板", component_axis="width", estimate_quote="直接估重",
                                reply="我来查一下，接着估重。")
        ready, _ = self.ask({}, {"message": "帮我查 Acme BX93 木板宽度，直接估重"})
        search.assert_called_once_with("Acme", "BX93", "木板", "width")
        self.assertEqual(ready["lookup_status"], "verified")
        self.assertIn("核对", ready["guidance"]["reply"])
        self.assertNotIn("estimate_requested", ready["guidance"])

    def test_no_substring_or_untrusted_quote(self):
        for msg in ("不是12厘米", "112厘米", "大约12厘米", "12厘米？", "距离为12厘米", "标线长12厘米到15厘米"):
            self.assertIsNone(assistant._quoted_span(msg, "12厘米", {}))

    def test_component_requires_full_span_and_safe_name(self):
        def parse(**changes):
            raw = dict(dict(selected_id="a", label="盒盖长边", reply="这是盒盖吗？",
                            component="盒盖", full_span=True, component_axis="length"), **changes)
            return cloud._chat_answer({"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(raw)}}]}, {"a"})
        self.assertEqual(parse()["component"], "盒盖")
        for fields in ({"full_span": 1}, {"component": "产品"}, {"component_axis": "invalid"},
                       {"label": "整机"}, {"component": []}):
            self.assertNotIn("component", parse(**fields))
