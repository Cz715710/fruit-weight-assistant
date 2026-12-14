import csv
import json
import tempfile
import unittest
from pathlib import Path

import scene_evaluation as scene


def make_row(index, split="train", **values):
    return {"order_id":"o%d"%index, "batch_id":"batch%d"%index, "fruit_ids":"fruit%d"%index,
            "species":"orange" if index%2 else "apple", "scene":scene.SCENES[index%4],
            "hidden_truth":"none", "visibility_gate":"pass", "data_origin":"synthetic",
            "truth_source":"independent_scale","truth_id":"weigh%d"%index,
            "gross_g":str(110+index*20),"tare_g":"10","net_method":"",
            "scale_valid":"true","visible_area_cm2":str(10+index),"span_x_cm":str(5+index),
            "span_y_cm":"4","visible_count":"1","split":split, **values}


class SceneTests(unittest.TestCase):
    def test_group_leakage_is_transitive_in_batches_fruits_and_scale_readings(self):
        rows=[make_row(1),make_row(2,batch_id="batch1"),make_row(3,"test",fruit_ids="fruit2")]
        with self.assertRaisesRegex(ValueError,"共享"):
            scene.evaluate(rows)
        rows=[make_row(1),make_row(2,"test",truth_id="weigh1"),make_row(3,"test")]
        with self.assertRaisesRegex(ValueError,"共享"):
            scene.evaluate(rows)
        for r in rows:
            r["split"]=""
        a=scene.evaluate(rows)
        b=scene.evaluate(list(reversed(rows)))
        self.assertEqual(a["split"],b["split"])
        self.assertEqual(a["partition_sha256"],b["partition_sha256"])
        self.assertEqual(a["split"]["o1"],a["split"]["o2"])

    def test_net_truth_and_synthetic_provenance(self):
        test=make_row(2,"test",gross_g="300",tare_g="40",net_g="260")
        out=scene.evaluate([make_row(1),test])
        pred=out["methods"]["train_median"]["orders"][0]
        self.assertEqual(pred["truth_g"],260)
        self.assertFalse(out["is_field_acceptance"])
        for bad in [dict(test,net_g="300"),dict(test,truth_source="seller_report"),
                    dict(test,data_origin="independent_field"),dict(test,tare_g="")]:
            with self.assertRaises(ValueError):
                scene.evaluate([make_row(1),bad])

    def test_no_training_or_prediction_leakage_from_hidden_and_test_truth(self):
        train=[make_row(i) for i in range(1,12)]
        test=make_row(12,"test",hidden_truth="fully_hidden_present")
        baseline=scene.evaluate(train+[test])
        changed=scene.evaluate(train+[dict(test,gross_g="8181",hidden_truth="none",seller_weight_g="10",
                                          fruit_ids="x;y;z",tare_g="12",net_weight_feature="999999")])
        self.assertEqual(baseline["ridge_model"],changed["ridge_model"])
        expected=baseline["methods"]["image_features_ridge"]["orders"][0]
        actual=changed["methods"]["image_features_ridge"]["orders"][0]
        self.assertEqual(expected["prediction_g"],actual["prediction_g"])
        self.assertNotEqual(expected["truth_g"],actual["truth_g"])
        self.assertLess(abs(expected["prediction_g"]-expected["truth_g"]),25)
        self.assertIn("fully_hidden_present",baseline["methods"]["image_features_ridge"]["by_hidden_truth"])

    def test_preserves_all_eight_cells_failures_unlabeled_and_common_denominator(self):
        rows=[make_row(1),make_row(2),make_row(3,"test",scene="bagged_stacked",visibility_gate="retake",
                                            hidden_truth="fully_hidden_present"),
              make_row(4,"test",scale_valid="false"),make_row(5,"test",gross_g="",tare_g=""),
              make_row(6,"test")]
        frozen=[{"order_id":"o4","model_id":"locked-v1","status":"predicted","prediction_g":"175"},
                {"order_id":"o6","model_id":"locked-v1","status":"predicted","prediction_g":"212"}]
        out=scene.evaluate(rows,frozen)
        ridge=out["methods"]["image_features_ridge"]
        self.assertEqual(sum(len(c) for c in ridge["by_scene_species"].values()),8)
        self.assertEqual(ridge["all"]["n_orders"],4)
        self.assertEqual(ridge["all"]["n_with_truth"],3)
        self.assertEqual(ridge["all"]["n_predicted"],2)
        self.assertEqual(ridge["all"]["n_scored"],1)
        self.assertEqual(ridge["all"]["abstention_reasons"],{"retake":1,"missing_verified_scale_or_features":1})
        self.assertEqual(ridge["by_scene_species"]["loose"]["orange"]["n_orders"],0)
        self.assertIsNone(ridge["by_scene_species"]["loose"]["orange"]["mae_g"])
        self.assertEqual(out["methods"]["frozen"]["all"]["abstention_reasons"]["missing_frozen_prediction"],1)
        self.assertTrue(all(c["n_scored"]==1 for c in out["common_labeled_outputs"].values()))
        self.assertEqual(out["common_labeled_outputs"]["frozen"]["mae_g"],8)

    def test_frozen_identity_and_predicted_status(self):
        orders=[make_row(1),make_row(2,"test")]
        prediction={"order_id":"o2","model_id":"v1","status":"predicted","prediction_g":"140"}
        for bad in [[prediction,prediction], [dict(prediction,model_id="")],
                    [dict(prediction,status="abstain")], [dict(prediction,order_id="outside")]]:
            with self.assertRaises(ValueError):
                scene.evaluate(orders,bad)

    def test_portable_csv_cli(self):
        with tempfile.TemporaryDirectory() as path:
            source=Path(path)/"labels.csv"
            target=Path(path)/"report.json"
            rows=[make_row(1),make_row(2,"test")]
            with source.open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            scene.main([str(source),"--out",str(target)])
            report=json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(report["data_origin"],"synthetic")
            self.assertEqual(len(report["orders_sha256"]),64)
            self.assertEqual(report["n_test_groups"],1)


if __name__=="__main__":
    unittest.main()
