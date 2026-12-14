import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import geometry_benchmark as geometry


CUBE = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]]
FACES = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]


class GeometryBenchmarkTests(unittest.TestCase):
    def test_signed_volume_units_translation_and_rotation(self):
        self.assertAlmostEqual(geometry.mesh_volume(CUBE, FACES)["volume_ml"], 1)
        # Apply a non-axial angle, translate, and describe the same solid in centimetres.
        c, s = math.cos(0.34), math.sin(0.34)
        points = [[(x*c-z*s)/10 + 1000, y/10-50, (x*s+z*c)/10+32] for x, y, z in CUBE]
        result = geometry.mesh_volume(points, FACES, "cm")
        self.assertAlmostEqual(result["signed_volume_mm3"], 1000, places=6)

    def test_rejects_open_inverted_degenerate_and_inconsistent_mesh(self):
        wrong = copy.deepcopy(FACES)
        wrong[1].reverse()
        for faces, message in [(FACES[:-1], "开放"), ([f[::-1] for f in FACES], "内侧"),
                               (wrong, "不一致"), (FACES + [FACES[0]], "重复"),
                               (FACES[:-1] + [[4, 4, 7]], "退化")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                geometry.mesh_volume(CUBE, faces)
        points = copy.deepcopy(CUBE)
        points[0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "有限"):
            geometry.mesh_volume(points, FACES)
        crossed = copy.deepcopy(CUBE)
        crossed[6] = [4, 2, -6]
        with self.assertRaisesRegex(ValueError, "相交|重叠"):
            geometry.mesh_volume(crossed, FACES)

    def test_disconnected_components(self):
        points = CUBE + [[x + 20, y, z] for x, y, z in CUBE]
        faces = FACES + [[k + 8 for k in f] for f in FACES]
        with self.assertRaisesRegex(ValueError, "连通"):
            geometry.mesh_volume(points, faces)

    def test_compare_tracks_failures_true_common_subset_and_distinct_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"f.obj").write_text("\n".join(
                ["v {} {} {}".format(*p) for p in CUBE] + ["f {} {} {}".format(*(k+1 for k in f)) for f in FACES]
            ), encoding="utf-8")
            (root/"f2.json").write_text(json.dumps({"vertices": [[2*x,y,z] for x,y,z in CUBE],
                "faces": FACES, "unit": "mm"}), encoding="utf-8")
            rows = []
            for fid, path, truth in (("one", "f.obj", 1.05), ("two", "f2.json", 2.0)):
                for method in ("A", "B"):
                    rows.append({"fruit_id": fid, "batch_id": "K", "unit": "mm", "method": method,
                                 "mesh_path": "missing.obj" if method == "B" and fid == "two" else path,
                                 "truth_ml": truth, "source_kind": "synthetic", "mesh_source_id": "fixture/"+fid,
                                 "truth_source_id": "label/"+fid, "truth_method": "displacement"})
            def save():
                with (root/"pairs.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=geometry.FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
            save()
            report = geometry.compare(root/"pairs.csv")
            self.assertEqual(report["paired"][0]["fruit_ids"], ["one"])
            self.assertEqual(report["methods"]["B"]["attempted"], 2)
            self.assertEqual(report["methods"]["B"]["valid"], 1)
            self.assertAlmostEqual(report["methods"]["A"]["mae_ml"], 0.025)
            self.assertFalse(report["market_validated"])
            rows[0]["truth_source_id"] = rows[0]["mesh_source_id"]
            save()
            with self.assertRaisesRegex(ValueError, "独立"):
                geometry.compare(root/"pairs.csv")


if __name__ == "__main__":
    unittest.main()
