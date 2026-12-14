"""Integration contract for retrying compatible, independent mass experts."""
import unittest
from unittest.mock import patch

import mass_router as mr


class ExpertRecovery(unittest.TestCase):
    def run_case(self, methods, values):
        scene = dict(category="apple", fruit_count=1, occluded_count=0, shape="regular",
                     reference_state="confirmed", reference_mm=25, major_mm=80, minor_mm=75)
        advice = dict(status="ok", selected=["moge2", "wur_radial"], provider="test", reason="shape")
        calls = []

        def simulate(key, *_args, **kwargs):
            calls.append(key)
            outcome = values.get(key, ValueError())
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch.object(mr.mass_pair_models, "available_models", return_value=set(methods)), \
             patch.object(mr, "choose_pair", return_value=advice), \
             patch.object(mr.mass_pair_models, "predict", side_effect=simulate):
            return mr.run_pair(scene, b"test-input"), calls

    def test_one_timeout_keeps_good_expert_and_tries_compatible_reserve(self):
        result, calls = self.run_case(["moge2", "wur_radial", "csic_ridge"],
                                      {"wur_radial": 205, "moge2": TimeoutError(), "csic_ridge": 209})
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["prediction_g"], 207)
        self.assertEqual(set(result["selected"]), {"wur_radial", "csic_ridge"})
        self.assertEqual(result["initial_selected"], ["moge2", "wur_radial"])
        self.assertEqual(calls, ["moge2", "wur_radial", "csic_ridge"])

    def test_two_image_experts_cannot_replace_the_scale(self):
        result, calls = self.run_case(["moge2", "wur_radial", "lian_dinov2", "dpf_nutrition"],
                                      {"lian_dinov2": 202, "dpf_nutrition": 210})
        self.assertEqual(result["status"], "prediction_failed")
        self.assertIsNone(result["prediction_g"])
        self.assertEqual(len(calls), len(set(calls)))

    def test_second_selected_timeout_uses_reserve_for_the_pair(self):
        result, calls = self.run_case(["moge2", "wur_radial", "csic_ridge"],
                                      {"moge2": 210, "wur_radial": TimeoutError(), "csic_ridge": 206})
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["prediction_g"], 208)
        self.assertEqual(set(result["selected"]), {"moge2", "csic_ridge"})
        self.assertEqual(result["initial_selected"], ["moge2", "wur_radial"])
        self.assertEqual([row["id"] for row in result["attempted_models"]],
                         ["moge2", "wur_radial", "csic_ridge"])
        self.assertEqual(calls, ["moge2", "wur_radial", "csic_ridge"])

    def test_no_reserve_leaves_prediction_failed_without_fake_mean(self):
        result, calls = self.run_case(["moge2", "wur_radial"],
                                      {"moge2": TimeoutError(), "wur_radial": 205})
        self.assertEqual(result["status"], "prediction_failed")
        self.assertIsNone(result["prediction_g"])
        self.assertEqual(calls, ["moge2", "wur_radial"])
        self.assertEqual(len(calls), len(set(calls)))

    def test_reserve_selection_follows_development_order_and_stops_early(self):
        methods = ["moge2", "wur_radial", "csic_ridge", "lian_dinov2", "triposr"]
        result, calls = self.run_case(methods, {"moge2": TimeoutError(), "wur_radial": 205,
                                                "csic_ridge": 209, "lian_dinov2": 230, "triposr": 250})
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["prediction_g"], 207)
        self.assertEqual(set(result["selected"]), {"wur_radial", "csic_ridge"})
        self.assertEqual(calls, ["moge2", "wur_radial", "csic_ridge"])

    def test_nonfinite_or_negative_predictions_are_not_averaged(self):
        for bad in (float("nan"), float("inf"), -8, True):
            with self.subTest(bad=bad):
                result, calls = self.run_case(["moge2", "wur_radial", "csic_ridge"],
                                               {"moge2": bad, "wur_radial": 154, "csic_ridge": 164})
                self.assertEqual(result["prediction_g"], 159)
                self.assertEqual(len(calls), 3)

    def test_shared_deadline_prevents_extra_tries(self):
        with patch.object(mr, "PAIR_TIMEOUT_S", 0):
            result, calls = self.run_case(["moge2", "wur_radial", "csic_ridge"],
                                          {"wur_radial": 158, "csic_ridge": 162})
        self.assertEqual(result["status"], "prediction_failed")
        self.assertIsNone(result["prediction_g"])
        self.assertEqual(calls, [])
