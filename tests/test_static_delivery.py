"""Exercise the browser's HTTP contract with a separate, disposable web root."""

import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

import server
from deploy import smoke


class StaticDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "web"
        self.enterContext(patch.object(server, "WEB", self.root))
        for relative in (
            *(path.lstrip("/") for path in smoke.STATIC_ASSETS if path != "/"),
            "index.html", "ui/more/main.mjs", "api/missing.js", "internal.py",
        ):
            file = self.root / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(relative, encoding="utf-8")
        self.db = self.root.parent / "orders.sqlite3"
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.API)
        self.httpd.database = self.db
        self.addCleanup(self.httpd.server_close)
        thread = threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.httpd.shutdown)

    def get(self, path):
        client = HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            client.request("GET", path)
            with client.getresponse() as response:
                return response.status, response.headers, response.read()
        finally:
            client.close()

    def test_frontend_and_smoke_check_do_not_depend_on_order_database(self):
        smoke.verify_frontend(build_opener(ProxyHandler({})), "http://127.0.0.1:%d" % self.httpd.server_port)
        self.assertEqual(self.get("/")[2], b"order.html")
        self.assertEqual(self.get("/index.html")[2], b"index.html")
        self.assertFalse(self.db.exists())

    def test_module_requests_ignore_query_strings_and_observe_latest_file(self):
        status, headers, body = self.get("/ui/more/main.mjs?v=7")
        self.assertEqual((status, body), (200, b"ui/more/main.mjs"))
        self.assertEqual(headers["Content-Type"], "application/javascript; charset=utf-8")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Cache-Control"], "no-store")
        (self.root / "ui/more/main.mjs").write_bytes(b"export const changed = true;")
        self.assertEqual(self.get("/ui/more/main.mjs?v=7")[2], b"export const changed = true;")

    def test_unknown_api_path_cannot_fall_back_to_a_file(self):
        status, _, body = self.get("/api/missing.js")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"], "接口不存在")

    def test_invalid_and_nonpublic_paths_do_not_serve_content(self):
        (self.root.parent / "private.js").write_bytes(b"private")
        for path in ("/../private.js", "/%2e%2e%2fprivate.js", "/..%5cprivate.js",
                     "/ui/%2e%2e/order.html", "/ui//api.js", "/ui/", "/order.html%00",
                     "/internal.py", "/.env", "/missing.js"):
            with self.subTest(path=path):
                status, _, body = self.get(path)
                self.assertEqual(status, 404)
                self.assertEqual(json.loads(body)["error"], "资源不存在")

    def test_resolved_path_must_remain_under_web_root(self):
        outside = self.root.parent / "private.js"
        outside.write_bytes(b"private")
        # Windows can deny symlink creation, so exercise the resolved destination directly.
        with patch.object(Path, "resolve", return_value=outside):
            with self.assertRaises(server.Problem) as error:
                server.read_web_asset("/ui/link.js")
        self.assertEqual(error.exception.status, 404)
