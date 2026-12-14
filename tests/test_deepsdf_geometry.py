import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("DeepSDF 离线研究测试需 PyTorch")

import deepsdf_geometry as ds


class DeepSDFGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        torch.set_num_threads(1)
        self.frame={"origin_mm":[0,0,0],"rotation_camera_to_canonical":np.eye(3).tolist()}
        dev=[]
        rng=np.random.default_rng(18)
        cube_faces=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                    [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        for i,half in enumerate((30,36)):
            fid="cube"+str(i)
            verts=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                            [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*half
            mesh=self.root/(fid+".json")
            mesh.write_text(json.dumps({"unit":"mm","vertices":verts.tolist(),"faces":cube_faces}))
            xyz=rng.uniform(-50,50,(512,3))
            delta=np.abs(xyz)-half
            sdf=np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(np.max(delta,axis=1),0)
            samples=self.root/(fid+".npz")
            np.savez(samples,xyz_mm=xyz,sdf_mm=sdf,mesh_sha256=ds.digest(mesh),convention="negative_inside_mm")
            dev.append({"fruit_id":fid,"split":"development","source_kind":"synthetic","batch_id":"devbatch"+str(i),
                        "source":"analytic signed box distance, synthetic","closed_mesh":mesh.name,
                        "signed_samples":samples.name,"frame":self.frame})
        self.hold={"fruit_id":"cube-test","batch_id":"newbatch","split":"holdout","source_kind":"synthetic"}
        self.spec={"canonical_scale_mm":50,"frame_convention":"centred xyz","specimens":dev+[self.hold]}
        self.manifest=self.root/"manifest.json"
        self.manifest.write_text(json.dumps(self.spec))
        self.checkpoint=self.root/"decoder.pt"
        self.points=self.root/"visible.npz"
        front=np.column_stack((rng.uniform(-33,33,(100,2)),np.full(100,33)))
        np.savez(self.points,points_mm=front)
        self.query=dict(self.hold,points_file=self.points.name,surface="visible_only",source="synthetic one face",
                        frame=self.frame,frame_convention="centred xyz",frame_basis="external_fixture")
        self.query_file=self.root/"query.json"
        self.query_file.write_text(json.dumps(self.query))

    def test_training_then_frozen_decoder_on_visible_data_only(self):
        info=ds.train(self.manifest,self.checkpoint,steps=12,samples=32,latent=4,width=32)
        self.assertEqual(len(info["development"]),2)
        self.assertEqual(info["source_kinds"],["synthetic"])
        before=ds.digest(self.checkpoint)
        result=ds.fit(self.checkpoint,self.query_file,self.root/"result",steps=5,samples=25,grid_size=8)
        self.assertTrue(result["decoder_unchanged"])
        self.assertFalse(result["hidden_surface_validated"])
        self.assertTrue(any(abs(z)>0 for z in result["latent"]))
        self.assertEqual(ds.digest(self.checkpoint),before)
        with np.load(self.root/"result"/"predicted_field.npz",allow_pickle=False) as field:
            self.assertEqual(field["sdf_mm"].shape,(8,8,8))
            self.assertTrue(np.isfinite(field["sdf_mm"]).all())
            self.assertAlmostEqual(field["axis_mm"][-1],50)
        self.query["fruit_id"]="cube0"
        self.query_file.write_text(json.dumps(self.query))
        with self.assertRaisesRegex(ValueError,"留出"):
            ds.fit(self.checkpoint,self.query_file,self.root/"overlap",steps=1)

    def test_group_and_label_integrity(self):
        self.spec["specimens"][-1]["batch_id"]="devbatch0"
        self.manifest.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError,"重叠"):
            ds.train(self.manifest,self.checkpoint,steps=2)
        self.spec["specimens"][-1]["batch_id"]="new"
        self.spec["specimens"][0]["signed_samples"]="cube1.npz"
        self.manifest.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError,"哈希"):
            ds.train(self.manifest,self.checkpoint,steps=2)


if __name__=="__main__":
    unittest.main()
