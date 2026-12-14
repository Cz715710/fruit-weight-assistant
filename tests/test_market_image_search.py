import base64
import io
import json
import os
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs

from PIL import Image

import market_image_search as market


class ImageSearchTests(unittest.TestCase):
    def setUp(self):
        env = {"FRUIT_EBAY_IMAGE_ENABLED": "1", "FRUIT_EBAY_APP_ID": "key",
               "FRUIT_EBAY_CLIENT_SECRET": "secret"}
        self.enter = patch.dict(os.environ, env, clear=True)
        self.enter.start()
        self.addCleanup(self.enter.stop)
        block_network = patch.object(market.request, "build_opener",
                                     side_effect=AssertionError("live transport forbidden"))
        block_network.start()
        self.addCleanup(block_network.stop)
        self.fixture = io.BytesIO()
        pic = Image.new("RGB", (24, 12), "red")
        exif = Image.Exif()
        exif[270] = "PRIVATE-SOURCE-LOCATION"
        pic.save(self.fixture, "JPEG", exif=exif)
        self.jpeg = self.fixture.getvalue()
        self.detail = {"consent": True, "image_role": "reference_detail"}

    def test_requires_consent_and_separate_image_before_any_transport(self):
        network = Mock(side_effect=AssertionError("network forbidden"))
        for kwargs in ({}, {"image_role": "reference_detail"}, {"consent": True, "image_role": "order_photo"},
                       {"consent": 1, "image_role": "reference_detail"}):
            self.assertEqual(market.search(self.jpeg, opener=network, **kwargs)["status"], "detail_consent_required")
        for key, value, status in (("FRUIT_EBAY_IMAGE_ENABLED", "false", "disabled"),
                                   ("FRUIT_EBAY_CLIENT_SECRET", "", "not_configured"),
                                   ("FRUIT_EBAY_MARKETPLACE_ID", "other\r\nheader", "not_configured")):
            with patch.dict(os.environ, {key: value}):
                self.assertEqual(market.search(self.jpeg, opener=network, **self.detail)["status"], status)
        network.assert_not_called()

    def test_rejects_corrupt_wrong_format_wrong_mime_and_oversize_before_transport(self):
        network = Mock(side_effect=AssertionError("network forbidden"))
        png = io.BytesIO()
        Image.new("RGB", (2, 2)).save(png, "PNG")
        for data, mime in ((b"\xff\xd8\xffcorrupt", "image/jpeg"), (png.getvalue(), "image/jpeg"),
                           (self.jpeg, "image/png"), (b"x" * (market.MAX_DETAIL_BYTES + 1), "image/jpeg")):
            self.assertEqual(market.search(data, mime_type=mime, opener=network, **self.detail)["status"], "invalid_image")
        network.assert_not_called()

    def test_official_request_and_output_boundary(self):
        good = {"itemId": "v1|123|0", "title": "Reference candidate",
                "itemWebUrl": "https://www.ebay.com/itm/123", "width": "56mm", "gtin": "111",
                "price": {"value": "10"}}
        other = dict(good, itemId="second", itemWebUrl="https://www.ebay.com.example.org/itm/123")
        replies = [io.BytesIO(b'{"access_token":"token","expires_in":7200}'),
                   io.BytesIO(json.dumps({"itemSummaries": [good, other]}).encode())]
        network = Mock(side_effect=replies)
        result = market.search(self.jpeg, opener=network, **self.detail)
        token_req, browse_req = [call.args[0] for call in network.call_args_list]
        self.assertEqual(token_req.full_url, market.TOKEN_URL)
        self.assertEqual(token_req.get_header("Authorization"), "Basic " + base64.b64encode(b"key:secret").decode())
        self.assertEqual(parse_qs(token_req.data.decode()), {"grant_type": ["client_credentials"], "scope": [market.SCOPE]})
        self.assertEqual(browse_req.full_url, market.SEARCH_URL)
        self.assertEqual(browse_req.get_method(), "POST")
        self.assertEqual(browse_req.get_header("Authorization"), "Bearer token")
        self.assertEqual(browse_req.get_header("X-ebay-c-marketplace-id"), "EBAY_US")
        outbound = base64.b64decode(json.loads(browse_req.data)["image"], validate=True)
        self.assertNotIn(b"PRIVATE-SOURCE-LOCATION", outbound)
        self.assertEqual(Image.open(io.BytesIO(outbound)).format, "JPEG")
        self.assertEqual(result["status"], "candidates")
        first, second = result["candidates"]
        self.assertEqual(first, {"kind": "visual_hint", "item_id": good["itemId"], "title": good["title"],
                                 "url": good["itemWebUrl"]})
        self.assertEqual(second["url"], "")

    def test_empty_malformed_and_denied_results(self):
        for body, expected in ((b'{"total":0}', "no_match"), (b'{"itemSummaries":"bad"}', "provider_error"),
                               (b"not json", "provider_error")):
            fake = Mock(side_effect=[io.BytesIO(b'{"access_token":"fake"}'), io.BytesIO(body)])
            self.assertEqual(market.search(self.jpeg, opener=fake, **self.detail)["status"], expected)
        for code, expected in ((401, "authorization_failed"), (403, "access_denied"), (429, "rate_limited")):
            failed = HTTPError(market.TOKEN_URL, code, "sensitive provider explanation", {}, None)
            response = market.search(self.jpeg, opener=Mock(side_effect=failed), **self.detail)
            self.assertEqual(response, {"status": expected, "provider": "ebay_browse", "candidates": []})


if __name__ == "__main__":
    unittest.main()
