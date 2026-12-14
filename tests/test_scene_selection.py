"""Reference selection on one synthetic photograph. No network or order storage."""
import io
import math
import unittest
from unittest.mock import patch

from PIL import Image

import orders
import reference_assistant as assistant


def circle(key, x, radius):
    return dict(
        id=key, label="圆形物品", axis_label="外径", object_family="round_object",
        part_kind="diameter", measurement_scope="whole", parent_outline_status="bounded_candidate",
        object_box=[x - radius, 100 - radius, x + radius, 100 + radius],
        measurement_line=[[x - radius, 100], [x + radius, 100]],
        polygon=[[round(x + radius * math.cos(i * math.pi / 12)),
                  round(100 + radius * math.sin(i * math.pi / 12))] for i in range(24)],
    )


class SceneSelectionTest(unittest.TestCase):
    def setUp(self):
        output = io.BytesIO()
        Image.new("RGB", (500, 280), "gray").save(output, "JPEG")
        self.photo = output.getvalue()
        self.pending = dict(image_width=500, image_height=280, detected_instances=[])
        self.options = [circle("left", 90, 50), circle("right", 240, 36), circle("other", 410, 40)]
        self.names = [dict(id="left", label="左侧一元硬币"), dict(id="right", label="右侧硬币")]
        self.model = self.enterContext(patch.object(assistant.cloud, "chat_reference"))
        self.enterContext(patch.object(assistant.cloud, "_post", side_effect=AssertionError("offline test")))

    def ask(self, state=None, *, payload=None, **fields):
        state = state or {}
        body = dict(message="", selection_revision=state.get("selection_revision"))
        body.update(payload or {})
        answer = dict(reference_id=body.get("clicked_id", "left"), label="左侧圆片",
                      placement="same_surface", reply="请核对。")
        self.model.return_value = {**answer, **fields}
        rev = "rev-" + str(self.model.call_count + 1)
        return assistant.chat(self.photo, self.pending, self.options, state, body, rev, guided=True)[0]

    def test_only_local_geometry_can_be_offered(self):
        fake = dict(polygon=[[1, 1], [2, 2], [2, 1]], measurement_line=[[1, 1], [4, 4]])
        self.options += [circle("edited-old", 260, 20), dict(circle("partial", 340, 30), polygon=[])]
        names = [dict(self.names[0], **fake), self.names[1], dict(id="invented", label="假的"),
                 dict(id="edited-old", label="旧标线"), dict(id="partial", label="残缺物品")]
        result = self.ask(scene_choices=names)
        self.assertEqual({x["id"] for x in result["scene_choices"]}, {"left", "right"})
        for item, local in zip(result["scene_choices"], self.options):
            self.assertEqual(item["polygon"], local["polygon"])
            self.assertEqual(item["measurement_line"], local["measurement_line"])

    def test_click_must_be_current_visible_and_exclusive(self):
        previous = self.ask(scene_choices=self.names)
        for invalid in (dict(clicked_id="other"), dict(clicked_id="missing"),
                        dict(clicked_id="right", selection_revision="stale"),
                        dict(clicked_id="right", message="25毫米"), dict(clicked_id="right", find_another=True)):
            with self.subTest(invalid=invalid), self.assertRaises(orders.Rejected) as caught:
                self.ask(previous, payload=invalid)
            self.assertEqual(caught.exception.status, 409)
        self.model.assert_called_once()
        with self.assertRaises(orders.Rejected) as caught:
            self.ask(previous, payload=dict(clicked_id="right"), reference_id="left")
        self.assertEqual(caught.exception.status, 422)

    def test_switch_does_not_reuse_size_history_or_confirmation(self):
        previous = self.ask(scene_choices=self.names, standard_code="cny1_old", unit_mark="元")
        self.assertEqual(previous["spec"]["length_mm"], 25)
        previous = self.ask(previous, payload=dict(message="26毫米"), length_quote="26毫米")
        self.assertEqual(previous["measured_length_mm"], 26)
        selected = self.ask(previous, payload=dict(clicked_id="right"), label="右侧硬币")
        self.assertEqual(selected["reference_id"], "right")
        self.assertEqual(selected["scene_choices"], previous["scene_choices"])
        self.assertNotEqual(selected["dialogue_id"], previous["dialogue_id"])
        for field in ("spec", "measured_length_mm", "component_spec", "standard_choices", "plane"):
            self.assertNotIn(field, selected)
        self.assertNotIn("estimate_requested", selected["guidance"])
        candidates, crops, current, turns, message = self.model.call_args.args
        self.assertEqual([item["id"] for item in candidates], ["right"])
        self.assertEqual([item["id"] for item in crops], ["right"])
        self.assertEqual((current, turns, message), ("right", [], ""))
        self.assertEqual(self.model.call_args.kwargs["dialogue"]["clicked_id"], "right")

    def test_parse_only_safe_choices_and_valid_normalized_regions(self):
        region = [.2, .3, .5, .6]
        result = dict(
            scene_choices=[dict(self.names[0], polygon="invented"), self.names[0], self.names[1],
                           dict(id="other", label="额外"), None, dict(id="bad", label="ref-42")],
            choices=["是的", "是的", "不是", "开始估重"],
            extra_regions=[dict(label="盒子", region=region, length_mm=140),
                           dict(label="盒子", region=[0, 0, 1, 1]), dict(label="密钥", region=region)],
        )
        parsed = assistant.cloud._read_choices(result, {"left", "right", "bad"})
        self.assertEqual(parsed["scene_choices"], self.names)
        self.assertEqual(parsed["extra_regions"], [{"label": "盒子", "region": region}])
        self.assertEqual(parsed["choices"], ["是的", "不是"])
        for unsafe in ("25毫米", "直接估重", "验证码", "https://invalid", "ref-1", None, 42):
            self.assertNotIn("choices", assistant.cloud._read_choices({"choices": ["是", unsafe]}, set()))

    def test_unit_contradiction_requires_denomination_before_using_a_standard(self):
        for code, unit in (("cny1_old", "角"), ("cny1_new", "JIAO"), ("cny1j", "元"), ("cny5j", "YUAN")):
            with self.subTest(code=code, unit=unit):
                conflict = self.ask(scene_choices=self.names, standard_code=code, unit_mark=unit)
                self.assertTrue(conflict["denomination_pending"])
                self.assertNotIn("spec", conflict)
                self.assertNotIn("estimate_requested", conflict["guidance"])
                self.assertIn("五角", conflict["guidance"]["choices"])

    def test_too_small_second_yuan_asks_and_keeps_the_clicked_coin(self):
        names = [self.names[0], dict(id="right", label="右侧一元硬币")]
        initial = self.ask(scene_choices=names, standard_code="cny1_old", unit_mark="元")
        self.assertNotIn("一元", initial["scene_choices"][1]["label"])
        conflict = self.ask(initial, payload=dict(clicked_id="right"), standard_code="cny1_old")
        self.assertTrue(conflict["denomination_pending"])
        self.assertNotIn("spec", conflict)
        self.model.reset_mock()
        resolved = self.ask(conflict, payload=dict(message="兰花一角"))
        self.model.assert_not_called()
        self.assertEqual(resolved["spec"]["length_mm"], 19)
        self.assertEqual(resolved["spec"]["reference_id"], "right")
        self.assertNotIn("denomination_pending", resolved)

    def test_denomination_reply_keeps_exact_span_without_reopening_object_selection(self):
        state = self.ask(scene_choices=self.names, label="硬币")
        self.model.reset_mock()
        with self.assertRaises(orders.Rejected):
            self.ask(state, payload=dict(message="五角", selection_revision="old"))
        yuan = self.ask(state, payload=dict(message="一元"))
        self.assertEqual([s["length_mm"] for s in yuan["standard_choices"]], [25, 22.25])
        self.assertNotIn("spec", yuan)
        jiao = self.ask(state, payload=dict(message="五角"))
        self.assertEqual(jiao["spec"]["length_mm"], 20.5)
        self.assertEqual(jiao["reference_id"], state["reference_id"])
        self.assertNotIn("estimate_requested", jiao["guidance"])
        self.options[0]["polygon"] = []
        self.assertNotIn("spec", self.ask(state, payload=dict(message="五角")))
        self.model.assert_not_called()

    def test_neutral_sibling_names_and_uncertain_unit_never_reuse_a_size(self):
        scene = [dict(id="left", label="右下硬币"), dict(id="right", label="上方硬币")]
        original = self.ask(scene_choices=scene, standard_code="cny1", label="硬币", needs_confirmation=True)
        self.assertFalse(original["needs_confirmation"])
        self.assertEqual(len(original["standard_choices"]), 2)
        state = self.ask(original, payload=dict(clicked_id="right"), standard_code="cny1", label="硬币")
        self.assertTrue(state["denomination_pending"])
        after = self.ask(state, payload=dict(message="看不清"), reference_id="", standard_code="cny1_old")
        self.assertEqual(after["reference_id"], "right")
        self.assertNotIn("spec", after)
        self.assertNotIn("standard_choices", after)
        self.assertNotIn("choices", after["guidance"])

    def test_question_gets_quick_replies_but_confirmations_have_their_own_controls(self):
        question = dict(reply="参照物和水果在同一张桌上吗？", choices=["都在桌上", "有高低差"])
        turn = self.ask(**question)["guidance"]
        self.assertEqual(turn["choices"], question["choices"])
        fallback = self.ask(reply="参照物和水果在同一张桌上吗？")
        self.assertIn("是的", fallback["guidance"]["choices"])
        for fields in (dict(needs_confirmation=True), dict(standard_code="cny1")):
            self.assertNotIn("choices", self.ask(**question, **fields)["guidance"])
        self.assertNotIn("choices", self.ask(reply="请核对。", choices=["是", "否"])["guidance"])

    def test_an_unverified_diameter_reports_the_nominal_size_without_applying_it(self):
        self.options[0]["measurement_line"] = [[55, 100], [140, 100]]
        for placement in ("same_surface", "different_surface"):
            with self.subTest(placement=placement):
                state = self.ask(payload=dict(message="一元，帮我查一下"), label="一元硬币直径",
                                 placement=placement, reply="请量一下硬币的外径。", wants_lookup=True)
                self.assertIn("25 毫米", state["guidance"]["reply"])
                self.assertIn("22.25 毫米", state["guidance"]["reply"])
                self.assertIn("外缘", state["guidance"]["reply"])
                self.assertTrue(state["needs_clarification"])
                for key in ("spec", "standard_choices", "plane", "measured_length_mm"):
                    self.assertNotIn(key, state)
                self.assertNotIn("estimate_requested", state["guidance"])

    def test_incompatible_geometry_never_uses_even_an_explicit_measurement(self):
        disk = self.options[0]
        for changes in (dict(part_kind="tray_rim", object_family="tray"),
                        dict(measurement_line=[[55, 100], [140, 100]]),
                        dict(polygon=disk["polygon"][:10])):
            self.options[0] = dict(disk, **changes)
            for placement in ("same_surface", "different_surface"):
                with self.subTest(kind=changes.keys(), placement=placement):
                    state = self.ask(payload={"message": "一元硬币，直径25mm，直接估重"},
                                     label="一元硬币直径", standard_code="cny1_old", placement=placement,
                                     length_quote="25mm", estimate_quote="直接估重", scene_choices=self.names)
                    self.assertTrue(state["guidance"]["redraw_required"])
                    for key in ("spec", "reference_id", "plane", "proposed_length_mm", "measured_length_mm"):
                        self.assertNotIn(key, state)
                    self.assertNotIn("estimate_requested", state["guidance"])
                    self.assertEqual([c["id"] for c in state["scene_choices"]], ["right"])

    def test_parenthetical_direction_cannot_disguise_a_diameter(self):
        edge = dict(self.options[0], object_family="tray", part_kind="tray_rim")
        for label in ("硬币直径（横向）", "硬币(旧版)", "瓶盖（外径）"):
            with self.subTest(label=label):
                self.assertEqual(assistant._span_failure(edge, dict(label=label)), "diameter")
        self.assertIsNone(assistant._span_failure(edge, dict(label="硬币旁的托盘边（左）")))

    def test_reselect_once_without_sending_a_bad_edge_again(self):
        self.options[0].update(object_family="tray", part_kind="tray_rim")
        self.model.side_effect = [
            dict(reference_id="left", label="下方硬币", reply="是这条边吗？", scene_choices=self.names),
            dict(reference_id="right", label="右侧硬币", placement="same_surface", reply="请核对。"),
        ]
        state = self.ask()
        self.assertEqual(state["reference_id"], "right")
        self.assertEqual(self.model.call_count, 2)
        second = self.model.call_args
        self.assertNotIn("left", [c["id"] for c in second.args[0] + second.args[1] + state["scene_choices"]])
        self.assertTrue(second.args[0][0]["verified_diameter"])
        self.assertEqual(second.kwargs["dialogue"], {"rejected_span": "diameter"})

    def test_wrong_location_never_moves_a_clicked_coin_to_another_one(self):
        state = self.ask(scene_choices=self.names)
        picked = self.ask(state, payload=dict(clicked_id="right"), label="右侧硬币",
                          selected_region=[.08, .15, .28, .55])
        self.assertEqual(self.model.call_count, 2)
        self.assertNotIn("reference_id", picked)
        self.assertTrue(picked["guidance"]["redraw_required"])

    def test_clear_rim_with_small_print_needs_only_the_denomination(self):
        self.options = [circle("left", 100, 35)]
        state = self.ask(label="硬币", standard_code="cny1j", unit_mark="角")
        self.assertTrue(state["denomination_pending"])
        self.assertNotIn("spec", state)
        state = self.ask(state, payload={"message": "一元"})
        self.assertEqual(self.model.call_count, 1)
        self.assertEqual([s["length_mm"] for s in state["standard_choices"]], [25, 22.25])

    def test_stale_bad_geometry_cannot_be_accepted_or_committed(self):
        edge = dict(self.options[0], object_family="tray", part_kind="tray_rim")
        assist = dict(source="deepseek", guided=True, reference_id="left", label="下方硬币",
                      needs_confirmation=True, selection_revision="r", placement="same_surface")
        with self.assertRaises(orders.Rejected):
            assistant.accept_choice([edge], assist, dict(selection_revision="r"), "next")
        pending = dict(self.pending, reference_options=[edge], capture_token="now")
        order = dict(status="need_reference", observations=[pending], reference_policy="deepseek")
        assist.update(needs_confirmation=False, measured_length_mm=25)
        with patch.object(orders, "current_reference_assist", return_value=assist):
            for extra in ({}, {"confirmed_plane": True}, {"confirmed_spec": True, "auto_spec": True}):
                with self.assertRaisesRegex(orders.Rejected, "标线不匹配"):
                    orders.confirm_reference(order, dict(reference_id="left", capture_token="now",
                                                         selection_revision="r", **extra))

    def test_edition_buttons_remain_available_after_a_typed_answer(self):
        state = self.ask(payload=dict(message="用一元硬币"), standard_code="cny1", label="一元硬币",
                         needs_clarification=True, reply="是哪一版？")
        self.assertEqual([item["length_mm"] for item in state["standard_choices"]], [25, 22.25])
        self.assertFalse(state.get("needs_clarification"))
        self.assertFalse(state.get("needs_confirmation"))

    def test_standard_size_is_available_to_a_side_question_without_reselecting(self):
        state = self.ask(label="五角硬币", standard_code="cny5j")
        explanation = "这枚五角硬币的直径是20.5毫米。"
        after = self.ask(state, payload=dict(message="刚才那枚多大？"), keep_context=True,
                         reference_id="", placement="unknown", reply=explanation)
        self.assertEqual(self.model.call_args.kwargs["dialogue"]["original_mm"], 20.5)
        self.assertEqual(after["guidance"]["reply"], explanation)
        self.assertEqual(after["spec"], state["spec"])
        self.assertNotIn("estimate_requested", after["guidance"])

    def test_unknown_one_jiao_is_not_automatically_an_orchid(self):
        for label in ("一角硬币", "菊花1角硬币"):
            result = self.ask(label=label)
            self.assertNotIn("spec", result)
            self.assertIn("兰花一角", result["guidance"]["choices"])

    def draw_coin(self, placement="same_surface", **extra):
        def check(candidates, *_args, **kwargs):
            return dict(reference_id=candidates[0]["id"], label="硬币直径", placement=placement,
                        reply="标线两端的实际长度是多少？", **extra)
        self.model.side_effect = check
        state, option = assistant.accept_geometry(
            self.photo, self.pending, [], dict(guided=True, selection_revision="original"),
            dict(draw_new=True, line=[[259, 164], [381, 165]], selection_revision="original"), "draw")
        self.assertEqual(option["part_kind"], "edited_edge")
        self.options = [option]
        self.model.side_effect = AssertionError("Do not reselect an explicitly drawn coin")
        return state

    def test_drawn_coin_never_reasks_diameter_after_plain_input(self):
        state = self.draw_coin("unknown")
        self.assertEqual(state["guidance"]["asking"], "same_surface")
        state = self.ask(state, payload=dict(message="是的"))
        self.assertEqual(state["placement"], "same_surface")
        state = self.ask(state, payload=dict(message="1元"))
        self.assertEqual([x["length_mm"] for x in state["standard_choices"]], [25, 22.25])
        for message in ("25m", "25米"):
            state = self.ask(state, payload=dict(message=message))
            self.assertNotIn("measured_length_mm", state)
            self.assertNotIn("spec", state)
            self.assertIn("单位", state["guidance"]["reply"])
        after = self.ask(state, payload=dict(message="直径25mm"))
        self.assertEqual(after["measured_length_mm"], 25)
        self.assertEqual(after["placement"], "same_surface")
        self.assertEqual(after["reference_id"], self.options[0]["id"])
        self.assertNotIn("？", after["guidance"]["reply"])
        self.assertNotIn("standard_choices", after)
        self.assertFalse(after.get("needs_confirmation"))
        self.assertFalse(after.get("needs_clarification"))
        self.assertNotIn("estimate_requested", after["guidance"])

    def test_drawn_coin_selection_binds_only_the_same_reviewed_line(self):
        state = self.draw_coin(standard_code="cny1")
        self.assertNotIn("spec", state)
        self.assertNotIn("measured_length_mm", state)
        payload = dict(selection_revision=state["selection_revision"], standard_code="cny1_old")
        after = assistant.accept_standard(self.options, state, payload, "selected")
        self.assertEqual(after["measured_length_mm"], 25)
        self.assertNotIn("spec", after)
        for edit in [dict(selection_revision="stale"), dict(length_mm=19), dict(standard_code="cny5j")]:
            with self.assertRaises(orders.Rejected):
                assistant.accept_standard(self.options, state, {**payload, **edit}, "new")
        changed = dict(self.options[0], measurement_line=[[281, 164], [381, 165]])
        with self.assertRaises(orders.Rejected):
            assistant.accept_standard([changed], state, payload, "new")
        with self.assertRaises(orders.Rejected):
            assistant.accept_standard(self.options, dict(state, placement="different_surface"), payload, "new")

    def test_drawn_coin_direct_length_without_denomination(self):
        state = self.draw_coin()
        self.assertEqual(len(state["standard_choices"]), 4)
        after = self.ask(state, payload=dict(message="直径25mm"))
        self.assertEqual(after["measured_length_mm"], 25)
        self.assertEqual(self.model.call_count, 1)


if __name__ == "__main__":
    unittest.main()
