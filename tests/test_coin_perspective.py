import math
import unittest

import coin_perspective
import mass_router
from test_mass_router import example_order
from test_scene_selection import circle


class CoinPoseTest(unittest.TestCase):
    def test_projected_sphere_touches_known_plane(self):
        def rim(x, y, r):
            return [[x+r*math.cos(i*math.pi/24), y+r*math.sin(i*math.pi/24)] for i in range(48)]
        # Focal length 1000px, support z=250mm, coin diameter=25mm, sphere radius=40mm.
        radius = 1000*40 / math.sqrt(210**2-40**2)
        args = (rim(700, 500, radius), rim(400, 500, 50), [[350, 500], [450, 500]], 25,
                [[1000, 0, 700], [0, 1000, 500], [0, 0, 1]], [0, 0, -1], round(math.pi*radius**2))
        fit = coin_perspective.calibration(*args)
        self.assertAlmostEqual(fit["diameter_mm"], 80, delta=.05)
        self.assertAlmostEqual(fit["depth_scale"], 1, places=5)
        self.assertLess(fit["shape_scale"], 1)
        for idx, value in [(1, []), (1, [[0, 0]]*10), (2, [[1, 1], [1, 1]]),
                           (3, float("nan")), (4, [[0]*3]*3), (5, [1, 0, 0])]:
            broken = list(args)
            broken[idx] = value
            self.assertIsNone(coin_perspective.calibration(*broken))

    def test_only_current_coin_on_same_plane(self):
        order = example_order(b"photo")
        item = circle("small", 100, 35)
        item.update(placement="same_surface", length_mm=25)
        order["views"][0].update(used=True, reference=item)
        ref = dict(measurement_line=item["measurement_line"], length_mm=25,
                   label="一元硬币", source="user_measured_for_capture")
        self.assertEqual(mass_router._verified_coin(order, ref), item["polygon"])
        self.assertIsNone(mass_router._verified_coin(order, dict(ref, label="瓶盖")))
        self.assertIsNone(mass_router._verified_coin(order, dict(ref, length_mm=24)))
        item["placement"] = "different_surface"
        self.assertIsNone(mass_router._verified_coin(order, ref))

    def test_scale_pair_is_atomic_and_order_independent(self):
        info = {"depth_scale": .9, "shape_scale": 1.1}
        for rev in (False, True):
            pair = [{"id": "moge2", "prediction_g": 200, "_perspective": info},
                    {"id": "wur_radial", "prediction_g": 100}]
            r = dict(models=list(reversed(pair)) if rev else pair)
            mass_router._apply_coin_calibration(r)
            self.assertEqual([m["prediction_g"] for m in pair], [145.8, 133.1])
            self.assertEqual([m["uncorrected_g"] for m in pair], [200, 100])
            self.assertEqual(r["perspective"]["method"], "coin_cone_v1")
        for other, value in [("wur_radial", None), ("triposr", 80)]:
            pair = [{"id": "moge2", "prediction_g": 200, "_perspective": info},
                    {"id": other, "prediction_g": value}]
            mass_router._apply_coin_calibration(dict(models=pair))
            self.assertEqual(pair[0], {"id": "moge2", "prediction_g": 200})
