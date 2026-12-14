import unittest

import numpy as np

from moge_visible_geometry import calibrate_visible


class VisibleGeometryTests(unittest.TestCase):
    def setUp(self):
        h, w = 30, 40
        y, x = np.indices((h, w))
        k = np.array([[1, 0, .5], [0, w/h, .5], [0, 0, 1.]])
        z = np.ones((h,w)) * 0.4
        xyz = np.stack(((x + .5 - w/2)*z/w, (y + .5 - h/2)*z/w, z), axis=-1)
        self.out = dict(points=xyz, depth=z, intrinsics=k, mask=np.ones((h,w), dtype=bool))
        self.mask = np.zeros((h,w), dtype=bool)
        self.mask[12:22,15:30] = True
        self.fit = {"xy": [[4,5],[14,5]], "source":"test ruler", "length_mm": 50}
        self.check = {"xy": [[4,5],[4,15]], "source":"independent edge", "length_mm": 48}

    def test_visible_cloud_scale_check_and_axial_depth(self):
        self.out["mask"][16,17] = False
        report, arr = calibrate_visible(self.out, self.mask, self.fit, [self.check],
            camera={"width":40,"height":30,"fx_px":40,"fy_px":40,"cx_px":19.5,"cy_px":14.5,"source":"fixture"})
        self.assertAlmostEqual(report["scale_multiplier"], 0.5)
        self.assertAlmostEqual(report["fit_reference"]["raw_residual_mm"], 50)
        self.assertAlmostEqual(report["scale_checks"][0]["scaled_residual_mm"], 2)
        np.testing.assert_allclose(arr["points_mm"][:,2],200)
        self.assertEqual(report["observed_pixels"],149)
        self.assertTrue(arr["invalid_instance"][16,17])
        self.assertEqual(report["surface"],"visible_only")
        self.assertLess(report["max_reprojection_px"],1e-8)

    def test_rejects_incompatible_scale_or_camera(self):
        def attempt(**kwargs):
            return calibrate_visible(self.out,self.mask,kwargs.pop("fit",self.fit),**kwargs)
        for line in ([[4,5],[75,5]], [[10,5],[11,5]]):
            with self.assertRaises(ValueError):
                attempt(fit=dict(self.fit, xy=line))
        with self.assertRaisesRegex(ValueError,"重用"):
            attempt(checks=[dict(self.fit,xy=self.fit["xy"][::-1])])
        with self.assertRaisesRegex(ValueError,"外部标定"):
            attempt(camera={"width":40,"height":30,"fx_px":60,"fy_px":60,"cx_px":19.5,"cy_px":14.5,"source":"wrong"})
        self.out["mask"][5,4] = False
        with self.assertRaisesRegex(ValueError,"端点"):
            attempt()
        self.out["mask"][:] = False
        with self.assertRaisesRegex(ValueError,"覆盖"):
            attempt()

    def test_rejects_near_zero_three_dimensional_baseline(self):
        self.out["points"][5,14] = self.out["points"][5,4]
        with self.assertRaisesRegex(ValueError,"接近零"):
            calibrate_visible(self.out,self.mask,self.fit)

    def test_wrong_depth_definition_rejected(self):
        self.out["depth"] = np.linalg.norm(self.out["points"],axis=-1)
        with self.assertRaisesRegex(ValueError,"轴向"):
            calibrate_visible(self.out,self.mask,self.fit)


if __name__ == "__main__":
    unittest.main()
