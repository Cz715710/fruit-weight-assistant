"""Checks the visible-surface API without downloading or loading a neural network."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import object_surface as surface


class ObjectSurfaceTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((68, 80))
        self.rgb = np.stack((x, y, x * 0 + 117), axis=-1).astype(np.uint8)
        self.region = (x >= 8) & (x < 68) & (y >= 6) & (y < 60)
        depth = 0.8 + ((x - 40) ** 2 + (y - 32) ** 2) / 4000.
        self.xyz = np.stack(((x - 40) * depth / 80, (y - 32) * depth / 80, depth), axis=-1)

    def test_bounded_colored_points_are_from_valid_foreground_pixels(self):
        valid = np.ones(self.region.shape, dtype=bool)
        valid[20:32, 30:50] = False
        self.xyz[40:44, 18:24, 2] = np.nan
        self.xyz[44:48, 22:28, 2] = -1.
        cloud = surface.build_cloud(self.rgb, self.region, self.xyz, valid)
        points = np.asarray(cloud["points"])
        colors = np.asarray(cloud["colors"])
        self.assertGreater(len(points), 0)
        self.assertIs(cloud["available"], True)
        self.assertEqual(cloud["units"], "normalized")
        self.assertEqual(cloud["surface"], "visible_only")
        self.assertLessEqual(len(points), 1500)
        self.assertEqual(points.shape, colors.shape)
        self.assertEqual(points.shape[1], 3)
        self.assertTrue(np.isfinite(points).all())
        self.assertLessEqual(np.abs(points).max(), 1.000001)
        np.testing.assert_array_equal(colors[:, 2], 117)
        x, y = colors[:, 0].astype(int), colors[:, 1].astype(int)
        np.testing.assert_array_equal(cloud["pixel_xy"], np.column_stack((x, y)))
        self.assertTrue(self.region[y, x].all())
        self.assertTrue(valid[y, x].all())
        self.assertTrue(np.isfinite(self.xyz[y, x]).all())
        self.assertTrue((self.xyz[y, x, 2] > 0).all())
        self.assertEqual(len(set(zip(x, y))), len(points))
        # Source colors identify their pixels. A single uniform rescale and
        # translation preserves pairwise lengths, including thickness in Z.
        source_delta = np.linalg.norm(self.xyz[y, x] - self.xyz[y[0], x[0]], axis=1)
        shown_delta = np.linalg.norm(points - points[0], axis=1)
        usable = source_delta > 0.08
        ratios = shown_delta[usable] / source_delta[usable]
        self.assertGreater(len(ratios), 10)
        np.testing.assert_allclose(ratios, np.median(ratios), rtol=0.003, atol=0.001)

    def test_low_coverage_and_degenerate_depth_are_rejected(self):
        sparse = np.zeros_like(self.region)
        sparse[10:20, 10:25] = True
        flat = self.xyz.copy()
        flat[:, :, 2] = 1.0
        for xyz, valid in ((self.xyz, sparse), (flat, self.region),
                           (np.zeros_like(self.xyz), self.region)):
            with self.subTest(valid_pixels=valid.sum(), flat_depth=np.ptp(xyz[:, :, 2]) == 0):
                with self.assertRaises(ValueError):
                    surface.build_cloud(self.rgb, self.region, xyz, valid)

    def test_tiny_region_and_misaligned_maps_are_rejected(self):
        tiny = np.zeros_like(self.region)
        tiny[18:21, 20:24] = True
        with self.assertRaises(ValueError):
            surface.build_cloud(self.rgb, tiny, self.xyz, tiny)
        with self.assertRaises(ValueError):
            surface.build_cloud(self.rgb, self.region, self.xyz[:-1], self.region)

    def test_polygon_rejects_collinear_out_of_bounds_and_full_frame(self):
        for polygon in ([[5, 8], [20, 8], [35, 8]],
                        [[-8, 6], [55, 8], [50, 45], [8, 40]],
                        [[0, 0], [79, 0], [79, 67], [0, 67]]):
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                surface._polygon_mask(polygon, 80, 68)

    def test_missing_checkpoint_and_invalid_jpeg_are_explicit(self):
        data = io.BytesIO()
        Image.fromarray(self.rgb).save(data, format="JPEG")
        with tempfile.TemporaryDirectory() as folder:
            result = surface.surface_from_jpeg(
                data.getvalue(), [[9, 8], [59, 8], [59, 46], [9, 46]],
                checkpoint=Path(folder) / "absent.pt")
        self.assertIs(result["available"], False)
        self.assertTrue(result["reason"])
        self.assertFalse(result.get("points"))
        with self.assertRaises((ValueError, OSError)):
            surface._decode_jpeg(b"not a jpeg file")


if __name__ == "__main__":
    unittest.main()
