import unittest
from unittest.mock import patch

import reference_assistant_cloud as cloud


class ExactManufacturerLookupTest(unittest.TestCase):
    brand = "Apple"
    model = "iPhone 16"
    url = "https://support.apple.com/en-hk/121029"
    title = "iPhone 16 - Tech Specs - Apple Support (HK)"
    content = "# iPhone 16 - Tech Specs\n### Size and Weight\nHeight: 147.6 mm (5.81 inches)"

    def lookup(self):
        return cloud.search_reference_spec(self.brand, self.model, "height")

    def test_known_publisher_uses_its_own_domains(self):
        names = cloud._brand_names("得力")
        self.assertTrue(cloud._manufacturer_url("https://www.deliworld.com/products", names))
        self.assertFalse(cloud._manufacturer_url("https://other-deliworld.com/", names))
        self.assertFalse(cloud._manufacturer_url("https://deli.example/", names))

    @patch("reference_assistant_cloud._key", return_value="test-key")
    @patch("reference_assistant_cloud._post")
    def test_part_must_be_explicit_in_the_matching_manufacturer_dimension(self, post, _key):
        page = {"url": "https://acme.com/B123", "title": "Acme B123",
                "content": "# Acme B123\n## 产品尺寸\n宽度：270毫米\n盒盖宽度：12厘米"}
        post.return_value = {"results": [page]}
        spec = cloud.search_component_spec("Acme", "B123", "盒盖", "width")
        self.assertEqual(spec["length_mm"], 120)
        self.assertIn("盒盖", post.call_args.args[1]["query"])
        for content in ("宽度：270毫米", "盒盖长度：270毫米", "底座宽度：12厘米",
                        "盒盖宽度：12厘米\n盒盖宽度：13厘米", "### 包装\n盒盖宽度：12厘米"):
            post.side_effect = [{"results": [dict(page, content="## 尺寸\n" + content)]}, None]
            self.assertIsNone(cloud.search_component_spec("Acme", "B123", "盒盖", "width"))

    @patch("reference_assistant_cloud._key", return_value="test-key")
    @patch("reference_assistant_cloud._post")
    def test_reuses_verified_search_page_without_fetch(self, post, _key):
        post.return_value = {
            "results": [
                {"url": "https://example.com/phone", "title": self.title, "content": self.content},
                {"url": self.url, "title": self.title, "content": self.content},
            ],
        }

        spec = self.lookup()

        self.assertEqual(spec["length_mm"], 147.6)
        self.assertEqual(spec["source_url"], self.url)
        self.assertEqual(spec["evidence"], "Height: 147.6 mm (5.81 inches)")
        post.assert_called_once()
        path, request, _, _ = post.call_args.args
        self.assertEqual(path, "/v1/tools/search")
        self.assertIs(request["need_content"], True)

    @patch("reference_assistant_cloud._key", return_value="test-key")
    @patch("reference_assistant_cloud._post")
    def test_fetches_when_search_has_no_verifiable_page_content(self, post, _key):
        search_row = {"url": self.url, "title": self.title, "summary": self.content, "content": ""}
        post.side_effect = [
            {"results": [search_row]},
            {"title": self.title, "content": self.content},
        ]

        spec = self.lookup()

        self.assertEqual(spec["length_mm"], 147.6)
        self.assertEqual(spec["source_url"], self.url)
        self.assertEqual(post.call_args_list[1].args[:2], ("/v1/tools/fetch", {"url": self.url}))

    @patch("reference_assistant_cloud._key", return_value="test-key")
    @patch("reference_assistant_cloud._post")
    def test_does_not_use_search_summary_or_a_different_product_heading(self, post, _key):
        other_model = self.content.replace("iPhone 16", "iPhone 16 Pro")
        post.side_effect = [
            {"results": [{"url": self.url, "title": self.title, "summary": self.content,
                          "content": other_model}]},
            None,
        ]

        self.assertIsNone(self.lookup())

    @patch("reference_assistant_cloud._key", return_value="test-key")
    @patch("reference_assistant_cloud._post")
    def test_rejects_disagreement_between_search_and_fetch_sources(self, post, _key):
        other_url = "https://support.apple.com/en-gb/121029"
        post.side_effect = [
            {"results": [
                {"url": self.url, "title": self.title, "content": self.content},
                {"url": other_url, "title": self.title, "content": ""},
            ]},
            {"title": self.title, "content": "# iPhone 16\n### Size and Weight\nHeight: 149.6 mm"},
        ]

        self.assertIsNone(self.lookup())


if __name__ == "__main__":
    unittest.main()
