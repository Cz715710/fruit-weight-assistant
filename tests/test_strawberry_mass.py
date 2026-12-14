import json
import math
import unittest

import strawberry_mass


class StrawberryMassTests(unittest.TestCase):
    def test_unsorted_axes_are_equivalent(self):
        shape = strawberry_mass.predict(37, 32)
        self.assertEqual(shape, strawberry_mass.predict(32, 37))
        self.assertEqual(shape["weight_g"], 17.24)
        self.assertEqual(shape["state"], "estimated")
        self.assertIsNone(shape["volume_ml"])
        self.assertFalse(shape["calibrated"])
        self.assertFalse(shape["outside_training_range"])
        self.assertGreater(strawberry_mass.predict(38, 32)["weight_g"], shape["weight_g"])
        self.assertGreater(strawberry_mass.predict(37, 33)["weight_g"], shape["weight_g"])

    def test_extrapolation_is_visible_without_clipping(self):
        for major, minor in ((24, 22), (62, 51), (49, 29)):
            self.assertFalse(strawberry_mass.predict(major, minor)["outside_training_range"])
        for major, minor in ((23, 22), (24, 21), (50, 29), (63, 51), (62, 52), (16, 14)):
            self.assertTrue(strawberry_mass.predict(major, minor)["outside_training_range"])
        self.assertLess(strawberry_mass.predict(16, 14)["weight_g"],
                        strawberry_mass.predict(24, 22)["weight_g"])

    def test_bad_dimensions_do_not_create_estimates(self):
        for value in (True, "35", None, [], math.nan, math.inf, -math.inf, -1, 0, 2, 121, 10**500):
            with self.subTest(value=value), self.assertRaises(ValueError):
                strawberry_mass.predict(value, 35)
            with self.assertRaises(ValueError):
                strawberry_mass.predict(35, value)
        with self.assertRaises(ValueError):
            strawberry_mass.predict(60, 16)

    def test_similar_small_berries_follow_volume_scaling(self):
        anchor = strawberry_mass.predict(24, 22)
        half = strawberry_mass.predict(12, 11)
        self.assertFalse(anchor["small_size_extrapolation"])
        self.assertTrue(half["small_size_extrapolation"])
        self.assertAlmostEqual(half["weight_g"], anchor["weight_g"] / 8, delta=0.006)
        for major, minor in ((23, 22), (30, 20)):
            self.assertTrue(strawberry_mass.predict(major, minor)["small_size_extrapolation"])
        self.assertFalse(strawberry_mass.predict(63, 52)["small_size_extrapolation"])
        self.assertEqual(anchor["weight_g"], strawberry_mass.predict(24 - 1e-7, 22)["weight_g"])

    def test_metadata_is_detached_and_serializable(self):
        entry = strawberry_mass.model_entry()
        self.assertEqual(entry["id"], strawberry_mass.predict(32, 37)["model_version"])
        self.assertIsNone(entry["value_g_ml"])
        self.assertEqual(entry["species"], "strawberry")
        self.assertFalse(entry["calibrated"])
        self.assertEqual(json.loads(json.dumps(entry, allow_nan=False)), entry)
        entry["provenance"]["major_range_mm"].clear()
        self.assertEqual(strawberry_mass.model_entry()["provenance"]["major_range_mm"], [24, 62])
