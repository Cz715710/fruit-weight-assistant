import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs

import product_specs as specs


class FakeSeller:
    provider = "test_only"

    def __init__(self, variants=(), status="ok"):
        self.variants, self.status, self.calls = variants, status, []

    def lookup(self, item_id, sku_id):
        self.calls.append((item_id, sku_id))
        return {"status": self.status, "variants": list(self.variants)}


class ProductSpecTests(unittest.TestCase):
    def test_gtin_decoded_from_a_rendered_package_photo(self):
        try:
            import zxingcpp
        except ImportError:
            self.skipTest("ZXing-C++ optional runtime unavailable")
        from PIL import Image
        from reference_clues import from_jpeg

        label = zxingcpp.create_barcode("0097855117618", zxingcpp.BarcodeFormat.EAN13)
        image = Image.fromarray(label.to_image(scale=5)).convert("RGB")
        data = io.BytesIO()
        image.save(data, "JPEG", quality=85)
        clues = from_jpeg(data.getvalue())
        self.assertTrue(clues["barcodes"], clues)
        result = specs.search({"barcode": clues["barcodes"][0], "layer": "product", "edge": "width"})
        self.assertEqual((result["status"], result["candidates"][0]["length_mm"]), ("found", 279))

    def test_true_barcode_and_unit(self):
        for code in ["097855117618", "00097855117618"]:
            result = specs.search({"barcode": code, "layer": "product", "edge": "width"})
            self.assertEqual(result["status"], "found")
            row, = result["candidates"]
            self.assertEqual((row["model"], row["original_value"], row["original_unit"], row["length_mm"]),
                             ("K380", 279, "mm", 279))
            self.assertEqual(row["sku"], "920-007558")
            self.assertEqual(row["source_id"], "logitech-k380")
            self.assertTrue(row["source_url"].startswith("https://www.logitech.com/"))
        self.assertEqual(specs.search({"gtin": "097855117619"})["status"], "invalid_query")
        self.assertEqual(specs.search({"query": "097855117618", "edge": "width"})["status"], "found")
        self.assertEqual(specs.search({"url": "https://id.gs1.org/01/00097855117618",
                                       "edge": "width"})["candidates"][0]["sku"], "920-007558")

    def test_distinct_skus_and_layers(self):
        result = specs.search({"model": "MX Keys Mini for Business"})
        self.assertEqual(result["status"], "choose_variant")
        self.assertEqual(len({r["id"] for r in result["candidates"]}), 12)
        p = specs.search({"sku": "920-010594", "layer": "product", "edge": "width"})["candidates"][0]
        q = specs.search({"sku": "920-010594", "layer": "package", "edge": "length"})["candidates"][0]
        self.assertEqual((p["length_mm"], q["length_mm"], q["original_unit"]), (295.99, 315, "cm"))
        self.assertEqual(q["layer"], "packaging")
        self.assertNotEqual(p["id"], q["id"])
        self.assertEqual(specs.search({"sku": "920-010594", "layer": "shipping_package"})["status"],
                         "missing_dimensions")
        self.assertEqual(specs.search({"sku": "30282946", "layer": "product", "edge": "diameter"})
                         ["candidates"][0]["length_mm"], 100)

    def test_model_and_category(self):
        result = specs.search({"category": "键盘区域（疑似单个键帽）", "edge": "width"})
        self.assertEqual(result["status"], "weak_match")
        self.assertTrue(all(r["match_strength"] == "weak" for r in result["candidates"]))
        self.assertTrue(all(r["requires_edge_confirmation"] for r in result["candidates"]))
        self.assertEqual(specs.search({"brand": "罗技", "model": "K380", "edge": "width"})
                         ["candidates"][0]["length_mm"], 279)
        self.assertEqual(specs.search({"query": "罗技 K380x 键盘"})["status"], "not_found")
        self.assertEqual(specs.search({"query": "K380 for Mac"})["status"], "not_found")
        self.assertEqual(specs.search({"query": "PILOT S20 pen case"})["status"], "not_found")
        self.assertEqual(specs.search({"query": "罗技 K380 键盘", "edge": "width"})["status"], "found")
        self.assertEqual(specs.search({"brand": "IKEA", "model": "K380"})["candidates"], [])
        self.assertEqual(specs.search({"model": "K380", "sku": "920-010594"})["candidates"], [])
        self.assertEqual(specs.search({"brand": "百乐", "model": "S20", "edge": "length"})
                         ["candidates"][0]["length_mm"], 145.6)

    def test_complete_model_in_plain_ocr_without_label(self):
        self.assertEqual(specs.identification_from_text(["PILOT S20", "Logi K380 for Mac"]),
                         [("PILOT", "S20")])
        self.assertEqual(specs.identification_from_text(["K380x", "批次 980", "PILOT S20 pen case"]), [])

    def test_values_are_server_owned(self):
        row, = specs.search({"sku": "920-007558", "length_mm": 500, "source_url": "https://example.org",
                             "layer": "product", "edge": "width"})["candidates"]
        row["length_mm"] = 42
        self.assertEqual(specs.get_spec(row["id"])["length_mm"], 279)
        self.assertIsNone(specs.get_spec("forged"))
        for nonphysical in ("weight", "mass", "capacity", "resolution"):
            self.assertEqual(specs.search({"sku": "920-007558", "edge": nonphysical})["candidates"], [])
        self.assertEqual(specs.search({"dimensions": {"length_mm": 15}})["candidates"], [])

    def test_offline_and_unknown_link(self):
        with patch.dict("os.environ", {}, clear=True), patch("urllib.request.urlopen") as opener:
            result = specs.search({"product_url": "https://item.taobao.com/item.htm?id=123456"})
            self.assertEqual(result["status"], "provider_unavailable")
            for url in ["https://example.org/item.htm?id=123", "https://item.taobao.com.evil.org/item.htm?id=123",
                        "https://item.taobao.com/item.htm?id=123&id=456"]:
                self.assertEqual(specs.search({"url": url})["status"], "invalid_query")
            opener.assert_not_called()

    def test_market_skus_identity_and_unmapped(self):
        adapter = FakeSeller([{"market_sku_id":"21","gtin":"097855117618"},
                              {"market_sku_id":"22","gtin":"097855172211"},
                              {"market_sku_id":"23","gtin":"", "length_mm":14}])
        base = {"product_url": "https://detail.tmall.com/item.htm?id=123", "layer":"product", "edge":"width"}
        result = specs.search(base, adapter=adapter)
        self.assertEqual(result["status"], "choose_variant")
        self.assertEqual(result["variant_count"], 3)
        self.assertEqual(result["unmapped_variants"], 1)
        self.assertEqual({(r["market_sku_id"], r["length_mm"]) for r in result["candidates"]},
                         {("21", 279), ("22", 295.99)})
        result = specs.search(dict(base, product_url=base["product_url"] + "&skuId=22"), adapter=adapter)
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["candidates"][0]["item_id"], "123")
        self.assertEqual(specs.get_spec(result["candidates"][0]["id"])["market_sku_id"], "22")
        same_trade_item = FakeSeller([{"market_sku_id":"21","gtin":"097855117618"},
                                      {"market_sku_id":"28","gtin":"097855117618"}])
        duplicates = specs.search(base, adapter=same_trade_item)["candidates"]
        self.assertEqual(len({row["id"] for row in duplicates}), 2)
        self.assertEqual(specs.search(dict(base, market_sku_id="23"), adapter=adapter)["status"],
                         "missing_dimensions")
        self.assertEqual(specs.search(dict(base, item_id="765"), adapter=adapter)["status"], "invalid_query")
        self.assertEqual(specs.search(base, adapter=FakeSeller(status="rate_limited"))["status"], "rate_limited")

    def test_signed_transport_and_errors_without_real_network(self):
        captured = []
        def offline(req, timeout):
            captured.append((req.full_url, parse_qs(req.data.decode()), timeout))
            response = {"item_seller_get_response":{"item":{"num_iid":123,"outer_id":"920-010594",
                        "skus":{"sku":[{"sku_id":21,"barcode":"097855117618"}]}}}}
            return io.BytesIO(json.dumps(response).encode())
        adapter = specs.TaobaoSellerAdapter("app", "secret", "session", offline)
        result = specs.search({"item_id":"123", "market_sku_id":"21", "edge":"width"}, adapter=adapter)
        self.assertEqual(result["candidates"][0]["length_mm"], 279)
        endpoint, body, timeout = captured[0]
        self.assertEqual(endpoint, "https://eco.taobao.com/router/rest")
        self.assertEqual(body["method"], ["taobao.item.seller.get"])
        self.assertEqual(len(body["sign"][0]), 32)
        self.assertGreater(timeout, 0)
        def limited(req, timeout):
            raise HTTPError(req.full_url, 429, "", {}, None)
        adapter = specs.TaobaoSellerAdapter("app", "secret", "session", limited)
        self.assertEqual(specs.search({"item_id":"123"}, adapter=adapter)["status"], "rate_limited")


if __name__ == "__main__":
    unittest.main()
