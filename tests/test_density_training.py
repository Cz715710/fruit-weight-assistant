import copy
import csv
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import density_training as density


def fixture(index, batch, cultivar="Fuji"):
    timestamp = "2026-11-28T10:00:00+08:00"
    wrinkle = index % 4
    v = 140 + 3 * index
    return {"fruit_id": "F{}".format(index), "batch_id": batch, "species": "apple", "cultivar": cultivar,
            "source_kind": "synthetic", "source_id": "synthetic fixture density and tap",
            "image_ref": "fixture/photo{}".format(index), "observed_at": timestamp, "mass_at": timestamp,
            "volume_at": timestamp, "mass_g": v * (0.88 - wrinkle * 0.012), "volume_ml": v,
            "mass_method": "scale", "volume_method": "displacement", "red_fraction": index / 20,
            "aspect_ratio": 0.88, "wrinkle_grade": wrinkle, "storage_days": index,
            "storage_temp_c": 5.0, "storage_rh_pct": 72, "photo_volume_ml": v + 2,
            "audio_at": timestamp, "device_id": "D1", "tap_protocol": "one-tap"}


def wav(path, freq=450, silence=False):
    rate = 16000
    t = np.arange(rate // 2) / rate
    decay = np.maximum(0, t - 0.14)
    signal = np.where(t >= 0.14, 14000 * np.exp(-28 * decay) * np.sin(2 * np.pi * freq * decay), 0)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes((signal * (0 if silence else 1)).astype("<i2").tobytes())


class DensityTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.csv = self.dir / "paired.csv"
        self.rows = [fixture(i, "A" if i < 4 else "B" if i < 8 else "C") for i in range(10)]

    def run_table(self, rows=None):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=density.HEADERS)
            writer.writeheader()
            writer.writerows(self.rows if rows is None else rows)
        return density.run(self.csv, ["C"])

    def test_holdout_ablation_and_parameter_independence(self):
        report = self.run_table()
        self.assertTrue(report["synthetic_only"])
        self.assertFalse(report["market_validated"])
        self.assertEqual(report["b06_status"], "synthetic_validation_only")
        self.assertEqual(report["b07_status"], "insufficient_paired_audio")
        results = report["b06_storage"]
        self.assertEqual(results["holdout_fruits"], ["F8", "F9"])
        self.assertEqual(len(results["training_fruits"]), 8)
        full = results["methods"]["visual_storage"]
        self.assertIn("wrinkle_grade", full["parameters"]["features"])
        self.assertNotIn("wrinkle_grade", results["methods"]["visual_storage_without_wrinkle"]["parameters"]["features"])
        self.assertIn("visual_storage_vs_visual_storage_without_wrinkle", results["mae_reduction_positive_is_better"])
        self.assertEqual(full["heldout_batch_metrics"]["C"]["n_fruit"], 2)
        expected = self.rows[8]["mass_g"] / self.rows[8]["volume_ml"]
        self.assertAlmostEqual(results["methods"]["cultivar_table"]["predictions"][0]["density_truth_g_ml"], expected)
        self.rows[8]["mass_g"] *= 1.5
        updated = self.run_table()["b06_storage"]["methods"]["visual_storage"]
        self.assertEqual(full["parameters"], updated["parameters"])
        self.assertEqual(full["predictions"][0]["density_pred_g_ml"], updated["predictions"][0]["density_pred_g_ml"])

    def test_paired_wav_control_and_quality(self):
        for i, r in enumerate(self.rows):
            r["wav_path"] = "{}.wav".format(i)
            wav(self.dir / r["wav_path"], 410 + 12 * i, silence=i in (1, 9))
        self.rows[8]["device_id"] = "D2"
        report = self.run_table()
        acoustic = report["b07_by_tap_protocol"]["one-tap"]
        self.assertEqual(report["b07_status"], "synthetic_validation_only")
        self.assertEqual(acoustic["holdout_fruits"], ["F8"])
        self.assertEqual(acoustic["shared_devices"], [])
        self.assertEqual(acoustic["methods"]["visual"]["denominators_fruits"],
                         acoustic["methods"]["visual_audio"]["denominators_fruits"])
        self.assertEqual(report["audio_qc"][9]["status"], "rejected")
        self.assertIn("sha256", report["audio_qc"][8])
        self.assertIn("visual_audio_vs_visual", acoustic["mae_reduction_positive_is_better"])
        self.rows[2]["wav_path"] = self.rows[0]["wav_path"]
        with self.assertRaisesRegex(ValueError, "复用"):
            self.run_table()

    def test_blocks_bad_truth_provenance_and_leakage(self):
        for key, value, message in [
                ("volume_method", "predicted", "测容"), ("fruit_id", "F0", "跨批次"),
                ("mass_at", "2026-11-28T13:00:00+08:00", "时间"), ("image_ref", "fixture/photo0", "重复"),
                ("source_id", "https://doi.org/10.3864/j.issn.0578-1752.2019.01.012", "重合"),
                ("source_kind", "public", "分表"), ("volume_ml", 0, "大于零")]:
            rows = copy.deepcopy(self.rows)
            rows[-1][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                self.run_table(rows)

    def test_absent_state_and_unmatched_cultivar_handling(self):
        self.rows[8]["cultivar"] = "unreported"
        self.rows[8]["wrinkle_grade"] = ""
        self.rows[9]["storage_days"] = ""
        report = self.run_table()
        self.assertEqual(report["b06_visual"]["holdout_fruits"], ["F9"])
        self.assertEqual(report["b06_storage"]["status"], "insufficient_data")
        pred = report["all_paired"]["methods"]["cultivar_table"]["predictions"]
        self.assertEqual(pred[0]["reference_id"], "apple-zhang2019-cross-cultivar")
        self.assertEqual(pred[1]["reference_id"], "apple-fuji-zhu2022")


if __name__ == "__main__":
    unittest.main()
