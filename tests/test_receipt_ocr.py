import io
import unittest
from unittest.mock import patch

import receipt_ocr as ocr


class ReceiptParsingTests(unittest.TestCase):
    def test_net_variants_from_actual_model_output_preserve_raw_reading(self):
        for glyph in ("凈", "淨"):
            raw = glyph + "重 0.680 kg"
            row, = ocr.parse_lines([raw], "scale")["candidates"]
            self.assertEqual((row["kind"],row["net_g"],row["source_text"]), ("explicit_net",680,raw))
            self.assertFalse(ocr.parse_lines([glyph + "含量 680 g"], "receipt")["candidates"])

    def test_chinese_named_net_and_prices(self):
        lines = ["青禾菜市", "净重：０．５４０ ｋｇ   单价 18 元/kg", "应付 9.72 元"]
        result = ocr.parse_lines(lines, "receipt")
        self.assertEqual(result["status"], "candidates")
        self.assertEqual(result["raw_lines"], lines)
        row, = result["candidates"]
        self.assertEqual(row["net_g"], 540)
        self.assertEqual(row["source_text"], lines[1])
        self.assertEqual(row["line_indices"], [2])
        self.assertTrue(row["requires_confirmation"])

    def test_split_fields_and_same_line_pair(self):
        for lines, indices, net in [
            (["毛重：0.632kg  皮重：32 g"], [1], 600),
            (["毛重", "0.632 公斤", "皮重(g) 32"], [1, 2, 3], 600),
            (["Gross wt. 1 kg", "Tare 0.000 kg"], [1, 2], 1000),
        ]:
            with self.subTest(lines=lines):
                result = ocr.parse_lines(lines, "receipt")
                row, = result["candidates"]
                self.assertEqual(row["net_g"], net)
                self.assertEqual(row["kind"], "gross_minus_tare")
                self.assertEqual(row["line_indices"], indices)

    def test_inverse_ambiguous_and_repeat(self):
        cases = [
            ["毛重 300g", "皮重 350g"],
            ["净重 200g", "净重 320g"],
            ["毛重 350g", "换下一笔", "皮重 20g"],
            ["毛重 800g", "皮重 100g", "净重 640g"],
            ["毛重 800g", "毛重 700g", "皮重 100g"],
        ]
        for lines in cases:
            with self.subTest(lines=lines):
                self.assertEqual(ocr.parse_lines(lines, "receipt")["status"], "ambiguous")
        self.assertEqual(ocr.parse_lines(["净重 700 克", "毛重 800g", "皮重 100g"], "receipt")["status"], "candidates")

    def test_unsupported_price_and_package_lines(self):
        lines = ["红富士规格 500g", "净含量 500 克", "单价 15 元/kg", "金额 ¥8.50",
                 "每500g 6.8元", "苹果 500g×3袋", "净重500g装", "运输包装 300g",
                 "苹果500g", "￥3.00/500g", "净重 -10g", "净重 .5 斤", "票号 0091290"]
        self.assertEqual(ocr.parse_lines(lines, "receipt")["candidates"], [])

    def test_receipt_item_rows_do_not_become_order_net(self):
        lines = ["苹果 0.618kg 单价12元/kg", "甜橙 0.400kg 8.50"]
        result = ocr.parse_lines(lines, "receipt")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual([r["weight_g"] for r in result["candidates"]], [618, 400])
        for row, line in zip(result["candidates"], lines):
            self.assertEqual(row["kind"], "receipt_item")
            self.assertEqual(row["source_text"], line)
            self.assertNotIn("net_g", row)

    def test_scale_display_with_and_without_units(self):
        for lines in [["0.512 kg"], ["0.512", "KG"]]:
            row, = ocr.parse_lines(lines, "scale")["candidates"]
            self.assertEqual(row["kind"], "scale_reading")
            self.assertEqual(row["weight_g"], 512)
            self.assertNotIn("net_g", row)
        for lines in [["0.512"], ["0.512", "8.42"], ["NET 0.512"]]:
            self.assertFalse(ocr.parse_lines(lines, "scale_screen")["candidates"])
        row, = ocr.parse_lines(["净重", "0.512", "千克"], "scale")["candidates"]
        self.assertEqual(row["net_g"], 512)
        self.assertEqual(row["line_indices"], [1,2,3])

    def test_receipt_item_ranking_keeps_ids_and_signals_category_conflict(self):
        parsed = ocr.parse_lines(["脐橙 0.400 kg", "净重 0.618 kg", "苹果 0.618 kg"], "receipt")
        rows = ocr.rank_receipt_candidates(parsed["candidates"], "apple")
        self.assertEqual([item["id"] for item in rows], ["reading-3", "reading-2", "reading-1"])
        self.assertEqual(rows[0]["order_item_match"], "exact_category")
        self.assertEqual(rows[-1]["order_item_match"], "conflict")

    def test_explicit_gross_is_scale_only_and_cannot_supply_net_or_tare(self):
        lines = ["毛重 0.725 kg"]
        row, = ocr.parse_lines(lines, "scale")["candidates"]
        self.assertEqual((row["kind"], row["gross_g"]), ("explicit_gross", 725))
        self.assertNotIn("net_g", row)
        self.assertNotIn("tare_g", row)
        self.assertFalse(ocr.parse_lines(lines, "receipt")["candidates"])
        paired, = ocr.parse_lines(lines + ["皮重 0.045 kg"], "scale")["candidates"]
        self.assertEqual(paired["kind"], "gross_minus_tare")

    def test_injected_local_engine_invoked_only_for_valid_jpeg(self):
        try:
            from PIL import Image
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("image dependencies unavailable")
        pixels = io.BytesIO()
        Image.new("RGB", (16,16)).save(pixels, format="JPEG")
        with patch("reference_clues.read_text", return_value={"status":"ok", "lines":["净重 510g"]}) as reader:
            result = ocr.inspect_jpeg(pixels.getvalue(), "receipt")
            self.assertEqual(result["ocr_status"], "ok")
            self.assertEqual(result["candidates"][0]["net_g"], 510)
            self.assertEqual(ocr.inspect_jpeg(b"not JPEG", "receipt")["status"], "invalid_image")
            reader.assert_called_once()
        with patch("reference_clues.read_text", return_value={"status":"not_configured","lines":[]}):
            result = ocr.inspect_jpeg(pixels.getvalue(), "scale")
            self.assertEqual(result["status"], "not_configured")
            self.assertEqual(result["candidates"], [])


if __name__ == "__main__":
    unittest.main()
