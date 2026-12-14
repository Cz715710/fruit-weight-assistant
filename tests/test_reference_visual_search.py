import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import reference_visual_search as visual

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


class LocalGalleryStatusTests(unittest.TestCase):
    def test_no_gallery_does_not_require_a_decoder(self):
        with patch.dict(os.environ, {"FRUIT_REFERENCE_GALLERY": ""}):
            result = visual.search(object(), None)
        self.assertEqual(result["status"], "unconfigured")
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["provides_scale"])


@unittest.skipUnless(cv2 and hasattr(cv2,"SIFT_create"),"local OpenCV SIFT unavailable")
class LocalGalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.manifest = self.folder / "gallery.json"
        self.face = self._face(42)
        self.other = self._face(103)
        self.entries = []
        for name, image in (("alpha", self.face),("beta", self.other)):
            cv2.imwrite(str(self.folder / (name+".png")), image)
            self.entries.append({"id":name,"label":"自产测试图 "+name,"sku":name.upper(),
                                 "images":[name+".png"],"length_mm":999})
        self.persist(self.entries)

    @staticmethod
    def _face(seed):
        rng = np.random.RandomState(seed)
        image = np.full((260,360),225,np.uint8)
        for i in range(200):
            a,b = rng.randint(8,350),rng.randint(8,250)
            c = int(rng.randint(5,175))
            if i%2:
                cv2.circle(image,(a,b),int(rng.randint(2,8)),c,-1)
            else:
                cv2.line(image,(a,b),(a+int(rng.randint(-10,11)),b+int(rng.randint(-10,11))),c,2)
        return image

    def persist(self, entries):
        self.manifest.write_text(json.dumps({"items":entries}),encoding="utf8")

    def find(self, image, mask=None, details=()):
        return visual.search(image, mask, details, gallery_path=self.manifest)

    def test_partial_crop_then_project_and_select_polygon(self):
        crop = self.face[35:220,62:305]
        h,w = crop.shape
        start = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        finish = np.float32([[68,38],[310,51],[285,237],[53,208]])
        view = cv2.warpPerspective(crop,cv2.getPerspectiveTransform(start,finish),(380,280))
        masked = self.find(view,finish)
        self.assertEqual(masked["status"],"visual_hint",masked)
        self.assertEqual([x["id"] for x in masked["candidates"]],["alpha"])
        hint = masked["candidates"][0]
        self.assertEqual((hint["status"],hint["evidence"]["query_view"]),("visual_hint","target"))
        self.assertGreaterEqual(hint["evidence"]["inliers"],12)
        self.assertFalse(masked["identity_confirmed"])
        self.assertFalse(masked["provides_scale"])
        self.assertNotIn("length_mm",hint)
        self.assertNotIn("corners",hint)

    def test_an_unselected_neighbor_cannot_supply_evidence(self):
        left = np.zeros_like(self.face)
        joined = np.hstack((left,self.face))
        polygon = [[0,0],[355,0],[355,259],[0,259]]
        self.assertEqual(self.find(joined,polygon)["status"],"no_match")
        ok, image_bytes = cv2.imencode(".jpg",self.face[40:215,70:305])
        self.assertTrue(ok)
        result = self.find(joined,polygon,[image_bytes.tobytes()])
        self.assertEqual(result["candidates"][0]["evidence"]["query_view"],"detail_1")

    def test_tiny_shared_patch_and_unrelated_object_are_rejected(self):
        q = np.full_like(self.face,225)
        q[100:144,150:196] = self.face[100:144,150:196]
        self.assertEqual(self.find(q)["status"],"no_match")
        self.assertEqual(self.find(self._face(998))["status"],"no_match")

    def test_lookalike_skus_are_returned_as_hints(self):
        self.entries.append({"id":"alpha-other-size","label":"相同图案","sku":"X","images":["alpha.png"]})
        self.persist(self.entries)
        result = self.find(self.face)
        self.assertEqual({row["sku"] for row in result["candidates"]},{"X","ALPHA"})
        self.assertFalse(result["provides_scale"])

    def test_env_configuration_and_detail_only_capture(self):
        with patch.dict(os.environ, {"FRUIT_REFERENCE_GALLERY": str(self.manifest)}):
            result = visual.search(None, detail_images=[self.face])
        self.assertEqual(result["candidates"][0]["sku"], "ALPHA")
        self.assertEqual(result["candidates"][0]["evidence"]["query_view"], "detail_1")

    def test_external_asset_reference_is_refused(self):
        for name in ("../alpha.png","https://invalid.example/photo.png",r"\\server\share\file.png"):
            row = dict(self.entries[0], images=[name])
            self.persist([row])
            self.assertEqual(self.find(self.face)["status"],"unavailable")


if __name__ == "__main__":
    unittest.main()
