import unittest

from acceptance import (conformal_upper_grams, evaluate_b09, freeze_predictions, reweigh_candidate,
                        shortage_detection_report)


class AdditiveCalibrationTests(unittest.TestCase):
    def test_rows_in_same_group_count_once_and_additive_rank(self):
        records = [{"group_id": str(n), "truth_g": 102 + n, "baseline_upper_g": 102}
                   for n in range(19)]
        self.assertFalse(conformal_upper_grams(records[:-1] * 2)["finite"])
        records.append({"group_id": "0", "truth_g": 145, "baseline_upper_g": 100})
        result = conformal_upper_grams(records, 200)
        self.assertEqual(result["n_groups"], 19)
        self.assertEqual(result["quantile_g"], 45)
        self.assertEqual(result["weight"]["upper_g"], 245)

    def test_strict_threshold_and_truth_uses_declared_net_weight(self):
        self.assertFalse(reweigh_candidate(95, 100))
        self.assertTrue(reweigh_candidate(94.99, 100))
        rows = [{"order_id": "a", "predicted_g": 180, "truth_g": 80, "merchant_declared_g": 100,
                 "shortage_alert": True},
                {"order_id": "b", "predicted_g": 180, "truth_g": 100, "merchant_declared_g": 100},
                {"order_id": "c", "predicted_g": 180, "truth_g": 100}]
        report = shortage_detection_report(rows)
        self.assertEqual((report["true_shortages"], report["eligible"], report["missing_merchant_declared_weight"]),
                         (1, 2, 1))

    def test_layer_independence_and_shortage_target_gate(self):
        layer = "apple:loose:catalog"
        predictions = [
            {"order_id": f"c{index}", "role": "calibration", "calibration_group": f"g{index}",
             "calibration_layer": layer, "predicted_g": 100, "baseline_upper_g": 100}
            for index in range(19)
        ] + [
            {"order_id": f"t{index}", "role": "test", "batch_id": f"b{index}", "calibration_layer": layer,
             "predicted_g": 100, "baseline_upper_g": 100, "merchant_declared_g": 100}
            for index in range(60)
        ]
        truth = [{"order_id": row["order_id"], "truth_source": "independent", "truth_g": 100,
                  "transaction_label": "normal"} for row in predictions]
        truth[-1].update(truth_g=80, transaction_label="shortage")

        def evaluate():
            freeze = freeze_predictions(predictions, "2026-11-29T00:00:00Z")
            return evaluate_b09(predictions, truth, freeze, "2026-11-29T01:00:00Z")

        result = evaluate()
        self.assertEqual(result["test"]["normal_transactions"], 59)
        self.assertEqual(result["test"]["shortage"]["detection_rate"], 0)
        self.assertIn("shortage_detection_below_80_percent", result["refusal_reasons"])
        predictions[-1]["baseline_upper_g"] = 90
        self.assertEqual(evaluate()["decision"], "pass_logic")
        predictions[-2]["batch_id"] = predictions[-3]["batch_id"]
        self.assertIn("normal_batches_not_independent", evaluate()["refusal_reasons"])
        predictions[-1]["calibration_layer"] = "orange:loose:catalog"
        self.assertIn("mixed_calibration_layers_run_separately", evaluate()["refusal_reasons"])
