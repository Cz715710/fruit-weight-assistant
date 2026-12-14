import hashlib
import io
import unittest
from unittest.mock import Mock

import reference_multiphoto as identity


TARGET = b"the target scene"
REGION = [[10, 12], [70, 12], [70, 50], [10, 50]]
K380_UPC = "097855117618"
K380_EAN = "0097855117618"
K380_GTIN = "00097855117618"


def clues(brand=(), model=(), gtin=(), **extra):
    return {"status": "ok", "ocr_status": "ok", "brand_hints": list(brand),
            "model_hints": list(model), "barcodes": list(gtin), **extra}


class MultiPhotoTests(unittest.TestCase):
    def test_target_and_details_complement_each_other_with_source_provenance(self):
        reader = Mock(side_effect=[clues(brand=["罗技"]), clues(model=["K380"]), clues(gtin=[K380_UPC])])
        result = identity.collect(TARGET, REGION, [b"back", b"box"], reader=reader)
        self.assertEqual(result["suggested_query"], {"brand": "Logitech", "model": "K380", "barcode": K380_GTIN})
        self.assertEqual(result["catalog_consistency"], "consistent")
        self.assertEqual(result["identity_evidence"]["barcode"], [{"value": K380_GTIN, "sources": ["detail-2"]}])
        self.assertEqual(result["photos"][0]["brand_hints"], ["罗技"])
        self.assertEqual(result["photos"][1]["sha256"], hashlib.sha256(b"back").hexdigest())
        self.assertEqual([args.args for args in reader.call_args_list], [(TARGET, REGION), (b"back", None), (b"box", None)])

    def test_identical_target_cannot_be_reread_as_unscoped_detail_and_duplicates_do_not_vote(self):
        reader = Mock(side_effect=[clues(gtin=[K380_UPC]), clues(gtin=[K380_EAN, K380_GTIN])])
        result = identity.collect(TARGET, REGION, [TARGET, b"back", b"back"], reader=reader)
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(result["photos"][1]["duplicate_of"], "target")
        self.assertEqual(result["photos"][3]["duplicate_of"], "detail-2")
        self.assertEqual(result["barcodes"], [K380_GTIN])
        self.assertEqual(result["identity_evidence"]["barcode"][0]["sources"], ["target", "detail-2"])

    def test_two_variants_of_same_model_are_ambiguous_even_if_majority_agrees(self):
        reader = Mock(side_effect=[clues(model=["MX Keys Mini for Business"]), clues(gtin=["097855172211"]),
                                   clues(gtin=["097855172228"]), clues(gtin=["097855172211"])])
        res = identity.collect(TARGET, REGION, [b"a", b"b", b"c"], reader=reader)
        self.assertEqual(res["status"], "conflict")
        self.assertEqual(res["suggested_query"], {})
        self.assertEqual(res["conflicts"][0]["field"], "barcode")
        self.assertEqual(res["conflicts"][0]["reason"], "multiple_values")
        self.assertEqual(identity.apply_to_query({"barcode":"097855172211"},res)["status"], "conflict")

    def test_cross_field_mismatch_and_unknown_qualifier(self):
        for evidence, reason in [(clues(brand=["PILOT"], model=["S20"]), "catalog_identifiers_disagree"),
                                  (clues(model=["K380 for Mac"]), "unverified_catalog_qualifier")]:
            with self.subTest(reason=reason):
                res = identity.collect(TARGET, REGION, [b"box"], reader=Mock(side_effect=[evidence,clues(gtin=[K380_UPC])]))
                self.assertEqual(res["status"],"conflict")
                self.assertEqual(res["suggested_query"], {})
                self.assertEqual(res["conflicts"][0]["reason"],reason)

    def test_explicit_sku_and_gtin_must_match_photo_and_alias_is_preserved(self):
        res = identity.collect(None,None,[b"box"],reader=Mock(return_value=clues(gtin=[K380_UPC])))
        for request in [{"sku":"920-010594"}, {"gtin":"097855172211"}, {"barcode":"097855117619"},
                        {"query": "PILOT S20"}, {"query": "920-010594"}, {"query":"097855172211"}]:
            combined = identity.apply_to_query(request, res)
            self.assertEqual(combined["status"], "conflict")
            self.assertEqual(combined["query"], request)
            self.assertTrue(combined["conflicts"])
        q={"gtin":K380_EAN, "layer":"packaging", "edge":"length"}
        self.assertEqual(identity.apply_to_query(q,res)["query"],q)
        self.assertNotIn("barcode",q)
        self.assertEqual(identity.apply_to_query({"sku":"920-007558"},res)["query"]["barcode"],K380_GTIN)

    def test_missing_region_unavailable_or_uncalibrated_photos(self):
        reader=Mock(return_value=clues(gtin=["097855117619"], length_mm=279, pixel_length=545,
                                        polygon=REGION, arbitrary="do not propagate"))
        for poly in (None, [], [[1,1],[3,3],[4,4]], [[1,1],[2,2],[float("nan"),1]]):
            res=identity.collect(TARGET,poly,[TARGET,b"detail"],reader=reader)
            self.assertEqual(res["status"],"no_clues")
            self.assertEqual(res["photos"][0]["status"],"no_target_region")
            self.assertEqual(res["photos"][1]["status"],"duplicate")
            for forbidden in ("polygon","length_mm","pixel_length","arbitrary"):
                self.assertNotIn(forbidden,str(res))
        self.assertEqual(reader.call_count,4)
        res=identity.collect(None,None,[b"unreadable"],
                             reader=lambda *args:{"status":"unavailable","ocr_status":"unavailable"})
        self.assertEqual(res["status"],"no_clues")
        self.assertEqual(res["photos"][1]["status"],"unavailable")
        for invalid in (b"not a collection", [b"x"]*4, [None], ["data:image/jpeg;stuff"]):
            with self.assertRaises(ValueError):
                identity.collect(TARGET,REGION,invalid)

    def test_unknown_but_valid_code_keeps_its_own_support_and_never_implies_catalog_identity(self):
        res=identity.collect(TARGET, REGION, [b"box"], reader=Mock(side_effect=[
            clues(model=["K380"]),clues(gtin=["4006381333931"])]))
        self.assertEqual(res["catalog_consistency"],"unverified")
        self.assertEqual(res["suggested_query"]["barcode"],"04006381333931")
        self.assertEqual(identity.product_specs.search(res["suggested_query"])["candidates"], [])

    def test_actual_barcode_in_another_jpeg_with_no_ocr(self):
        try:
            import cv2
            import numpy as np
            import zxingcpp
            from PIL import Image
        except ImportError:
            self.skipTest("optional local ZXing, OpenCV and Pillow required")
        def jpeg(image):
            data=io.BytesIO()
            image.save(data,format="JPEG",quality=96)
            return data.getvalue()
        barcode=zxingcpp.create_barcode(K380_EAN,zxingcpp.BarcodeFormat.EAN13)
        drawn=np.asarray(zxingcpp.write_barcode_to_image(barcode,scale=5))
        detail=jpeg(Image.fromarray(drawn).convert("RGB"))
        target=Image.new("RGB",(1000,450),"white")
        target.paste(Image.fromarray(drawn),(245,80))
        rgb=jpeg(target)
        from unittest.mock import patch
        with patch("reference_clues.read_text",return_value={"status":"not_configured","lines":[]}):
            res=identity.collect(rgb,REGION,[rgb,detail])
        self.assertEqual(res["photos"][0]["barcodes"],[])
        self.assertEqual(res["photos"][1]["status"],"duplicate")
        self.assertEqual(res["identity_evidence"]["barcode"],[{"value":K380_GTIN,"sources":["detail-2"]}])
        self.assertEqual(res["suggested_query"],{"barcode":K380_GTIN})


if __name__=="__main__":
    unittest.main()
