import unittest
from unittest.mock import patch
import cv2
import numpy as np

from ruler_reference import analyze_rulers
import reference_assistant as assistant


def ruler_image(*, cm=10, missing=None, plain=False, gap=None, drift=False):
    image = np.full((300, 720), 220, np.uint8)
    for top in ([30] if gap is None else [30, 110 + gap]):
        cv2.rectangle(image, (30, top), (70 + cm*50, top+80), 150, -1)
        for n in range(cm * 10 + 1):
            if n == missing:
                continue
            x = 50 + 5*n + (2 if drift and n == 7 else 0)
            length = 20 if n % 10 == 0 and not plain else 12
            cv2.line(image, (x, top+2), (x, top+length), 20, 1)
    return cv2.imencode(".jpg", image)[1].tobytes()


def option(key, y, label="直尺长边"):
    return {"id": key, "label": label, "measurement_line": [[32, y], [567, y]],
            "polygon": [[32, y-2], [567, y-2], [567, y+2], [32, y+2]]}


READING = {"id": "a", "start": 0, "end": 10, "unit": "cm"}


class RulerReferenceTests(unittest.TestCase):
    def setUp(self):
        self.photo = ruler_image()
        self.top = option("a", 40)
        self.base = option("b", 100, "下方直尺全长")
        self.coin = option("c", 90, "硬币直径")
        self.choices = [self.top, self.base, self.coin]

    def test_retain_active_and_use_marks_instead_of_outer_edges(self):
        choices, spans = analyze_rulers(self.photo, self.choices, active_id="b", readings=[READING])
        self.assertEqual(choices, [self.base, self.coin])
        self.assertEqual(len(spans), 1)
        span = spans[0]
        self.assertEqual(span["id"], "b")
        self.assertEqual(span["length_mm"], 100)
        self.assertEqual(span["label"], "直尺 0–10 cm")
        np.testing.assert_allclose(span["measurement_line"], [[50, 36], [550, 36]], atol=3)
        self.assertEqual(self.base, option("b", 100, "下方直尺全长"))
        self.assertNotEqual(span["polygon"], self.base["polygon"])

    def test_label_reading_matches_a_different_length(self):
        choice = option("a", 40, "直尺 0–12 厘米")
        _, spans = analyze_rulers(ruler_image(cm=12), [choice])
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["length_mm"], 120)
        np.testing.assert_allclose(spans[0]["measurement_line"], [[50, 36], [650, 36]], atol=3)

    def test_alone_inconsistent_or_non_cm_readings_never_set_size(self):
        for reading in (None, dict(READING, start=1), dict(READING, end=9),
                        dict(READING, unit="mm"), dict(READING, unit=""), dict(READING, id="c"),
                        dict(READING, end=10.1), dict(READING, start=False)):
            with self.subTest(reading=reading):
                choices, spans = analyze_rulers(self.photo, self.choices, readings=[reading])
                self.assertEqual(choices, [self.top, self.coin])
                self.assertFalse(spans)
        for label in ("直尺约0–10厘米", "直尺 0–12 cm", "直尺 0–100 mm", "直尺 10 cm"):
            with self.subTest(label=label):
                choices = [dict(self.top, label=label)]
                self.assertFalse(analyze_rulers(self.photo, choices)[1])
        readings = [READING, dict(READING, id="b", end=11)]
        self.assertFalse(analyze_rulers(self.photo, self.choices, readings=readings)[1])

    def test_must_have_regular_visible_subdivisions_and_distinct_cm_ticks(self):
        for kwargs in (dict(missing=0), dict(missing=100), dict(missing=54),
                       dict(plain=True), dict(drift=True)):
            with self.subTest(kwargs=kwargs):
                _, spans = analyze_rulers(ruler_image(**kwargs), self.choices, readings=[READING])
                self.assertFalse(spans)

    def test_unrelated_or_touching_neighbours_stay_separate(self):
        for gap in (1, 2, 4, 12):
            with self.subTest(gap=gap):
                choices = [self.top, option("d", 130 + gap)]
                keep, _ = analyze_rulers(ruler_image(gap=gap), choices, readings=[READING])
                self.assertEqual(keep, choices)

    def test_neither_lines_alone_nor_invalid_images_can_merge_objects(self):
        blank = cv2.imencode(".jpg", np.full((300, 720), 220, np.uint8))[1].tobytes()
        for img in (blank, b"", b"bad"):
            self.assertEqual(analyze_rulers(img, self.choices, readings=[READING]), (self.choices, []))

    def test_rotated_partial_proposals_on_a_shared_ruler(self):
        image = cv2.imdecode(np.frombuffer(self.photo, np.uint8), cv2.IMREAD_GRAYSCALE)
        photo = cv2.imencode(".jpg", cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))[1].tobytes()
        upper = dict(self.top, measurement_line=[[260, 33], [260, 290]])
        lower = dict(self.base, measurement_line=[[200, 560], [200, 310]])
        choices, spans = analyze_rulers(photo, [upper, lower], readings=[READING])
        self.assertEqual(choices, [upper])
        self.assertEqual(len(spans), 1)
        np.testing.assert_allclose(spans[0]["measurement_line"], [[263, 50], [263, 550]], atol=3)


class RulerDialogueTests(unittest.TestCase):
    def setUp(self):
        self.jpeg = ruler_image()
        self.pending = dict(image_width=720, image_height=300, detected_instances=[])
        self.options = [dict(option(key, y, label), axis_label="可见边")
                        for key, y, label in (("a", 40, "左侧直尺长边"), ("b", 100, "左侧直尺全长"))]
        # The coin must be an independent closed outline, not a copy of a ruler edge.
        self.options.append(dict(id="c", label="右侧硬币", axis_label="外径", object_family="round_object",
                                 part_kind="diameter", measurement_scope="visible_outline",
                                 parent_outline_status="unverified", measurement_line=[[600, 200], [680, 200]],
                                 polygon=cv2.ellipse2Poly((640, 200), (40, 40), 0, 0, 360, 15)[:-1].tolist()))
        self.names = [{"id": o["id"], "label": o["label"]} for o in self.options]
        self.reading = dict(READING, placement="same_surface")
        self.model = self.enterContext(patch.object(assistant.cloud, "chat_reference"))

    def ask(self, selected="c", *, state=None, payload=None, **overrides):
        answer = dict(reference_id=selected, label="直尺" if selected != "c" else "右侧硬币",
                      placement="same_surface", reply="请核对。", scene_choices=self.names,
                      ruler_readings=[self.reading])
        self.model.return_value = {**answer, **overrides}
        result, _ = assistant.chat(self.jpeg, self.pending, self.options, state or {}, payload or {},
                                   "rev-" + str(self.model.call_count), guided=True)
        self.options = assistant.current_options([*self.options, *result.pop("_extra_options", [])],
                                                 result.get("reference_id"))
        return result

    def test_ruler_edge_cannot_double_as_a_coin(self):
        self.options[-1] = dict(option("c", 200, "右侧硬币"), axis_label="可见边")
        state = self.ask(payload={"message": "用硬币"})
        self.assertNotIn("reference_id", state)
        self.assertTrue(state["guidance"]["redraw_required"])
        self.assertNotIn("c", [choice["id"] for choice in state["scene_choices"]])

    def test_prefer_verified_scale_and_confirm_in_two_steps(self):
        state = self.ask(standard_code="cny1")
        self.assertEqual([c["label"] for c in state["scene_choices"]], ["直尺 0–10 cm", "右侧硬币"])
        self.assertEqual({c["id"] for c in state["scene_choices"]}, {o["id"] for o in self.options})
        self.assertEqual(state["reference_id"], state["scene_choices"][0]["id"])
        np.testing.assert_allclose(state["scene_choices"][0]["measurement_line"], [[50, 36], [550, 36]], atol=3)
        self.assertTrue(state["needs_confirmation"])
        self.assertEqual(state["proposed_length_mm"], 100)
        for key in ("standard_choices", "denomination_pending", "spec", "measured_length_mm", "needs_clarification"):
            self.assertNotIn(key, state)
        confirmed = assistant.accept_choice(self.options, state, {"selection_revision": "rev-0"}, "rev-1")
        self.assertEqual(confirmed["measured_length_mm"], 100)
        self.assertNotIn("estimate_requested", confirmed["guidance"])

    def test_no_automatic_switch_without_placement_or_when_user_picked_coin(self):
        for kwargs in (dict(ruler_readings=[READING]), dict(payload={"message": "用硬币"})):
            with self.subTest(kwargs=kwargs):
                original = self.options
                state = self.ask(**kwargs)
                self.assertEqual(state["reference_id"], "c")
                ruler = next(c["id"] for c in state["scene_choices"] if c["id"] != "c")
                switched = self.ask(ruler, state=state, payload={"selection_revision": state["selection_revision"],
                                                                "clicked_id": ruler})
                self.assertEqual(switched["proposed_length_mm"], 100)
                self.assertNotIn("measured_length_mm", switched)
                self.options = original

    def test_no_implied_length_from_ruler_body_or_other_level(self):
        self.jpeg = ruler_image(missing=1)
        original = self.options
        state = self.ask("b")
        self.assertEqual(len(state["scene_choices"]), 2)
        self.assertIn("刻度", state["guidance"]["reply"])
        self.assertNotIn("proposed_length_mm", state)
        self.jpeg = ruler_image()
        self.options = original
        state = self.ask("b", placement="different_surface")
        self.assertNotIn("proposed_length_mm", state)
        self.assertNotIn("measured_length_mm", state)
        self.assertEqual(state["placement"], "different_surface")

    def test_moving_a_verified_line_invalidates_the_size(self):
        state = self.ask("b")
        accepted = assistant.accept_choice(self.options, state, {"selection_revision": "rev-0"}, "rev-1")
        def check(candidates, *args, **kwargs):
            return dict(reference_id=candidates[0]["id"], placement="same_surface", reply="请核对。", label="直尺")
        self.model.side_effect = check
        corrected, option = assistant.accept_geometry(
            self.jpeg, self.pending, self.options, accepted,
            {"selection_revision": "rev-1", "line": [[60, 36], [548, 36]]}, "rev-2")
        self.assertNotIn("ruler_mm", option)
        self.assertNotIn("proposed_length_mm", corrected)
        self.assertNotIn("measured_length_mm", corrected)

    def test_parser_ignores_unbound_readings_and_external_geometry(self):
        parsed = assistant.cloud._read_choices({"ruler_readings": [
            dict(self.reading, polygon="invented", length_mm=800), dict(self.reading, id="fake"),
            dict(self.reading, id=[]), None]}, {"a"})
        self.assertEqual(parsed, {"ruler_readings": [self.reading]})
