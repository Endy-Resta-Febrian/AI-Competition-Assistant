"""Phase 18.1: the local read-only web server."""

import http.client
import json
import os
import shutil
import tempfile
import unittest

from src.ui import server as sv
from src.ui.state import UiError


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="aica_ui_srv_")
        os.makedirs(os.path.join(cls.root, "docs"))
        with open(os.path.join(cls.root, "docs", "ROADMAP.md"), "w", encoding="utf-8") as fh:
            fh.write("| 1 | Application Foundation | READY |\n")
        cls.server, cls.thread = sv.start_in_thread(cls.root)
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)
        shutil.rmtree(cls.root, ignore_errors=True)

    def request(self, method, path, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            headers = {"Host": host} if host else {}
            conn.request(method, path, headers=headers)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_bound_to_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_dashboard_and_api(self):
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Application Foundation", body)
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(headers.get("Cache-Control"), "no-store")
        status, _, body = self.request("GET", "/api/overview?x=1")
        self.assertEqual(json.loads(body)["ready_count"], 1)
        self.assertEqual(json.loads(self.request("GET", "/api/health")[2])["ok"], True)

    def test_unknown_path_is_404_and_no_file_access(self):
        self.assertEqual(self.request("GET", "/nope")[0], 404)
        self.assertEqual(self.request("GET", "/../../etc/passwd")[0], 404)
        self.assertEqual(self.request("GET", "/docs/ROADMAP.md")[0], 404)

    def test_writes_are_refused(self):
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            self.assertEqual(self.request(method, "/")[0], 405, method)

    def test_foreign_host_is_refused(self):
        self.assertEqual(self.request("GET", "/", host="evil.example")[0], 403)
        self.assertEqual(self.request("GET", "/", host=f"localhost:{self.port}")[0], 200)

    def test_bad_port(self):
        with self.assertRaises(UiError):
            sv.make_server(self.root, 70000)


if __name__ == "__main__":
    unittest.main()
