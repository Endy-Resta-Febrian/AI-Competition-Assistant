"""Phase 18.3: model views (read only)."""

import contextlib
import hashlib
import http.client
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from src.model_discovery.hardware_fit import HardwareProfile
from src.model_installation import registry as reg
from src.ui import models as md
from src.ui import server as sv
from src.ui.cli import main
from src.ui.state import UiError


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def make_repo(with_model=True):
    root = tempfile.mkdtemp(prefix="aica_ui_md_")
    os.makedirs(os.path.join(root, "docs"))
    with open(os.path.join(root, "docs", "ROADMAP.md"), "w", encoding="utf-8") as fh:
        fh.write("| 1 | Application Foundation | READY |\n")
    models = os.path.join(root, "models")
    if with_model:
        folder = os.path.join(models, "acme", "tiny-abc")
        os.makedirs(folder)
        payload = b"weights-weights"
        with open(os.path.join(folder, "model.safetensors"), "wb") as fh:
            fh.write(payload)
        entry = {"key": "acme/tiny@abc", "source": "local", "format": "safetensors", "path": folder,
                 "total_bytes": len(payload), "license": {"category": "ALLOWED"}, "registered_at": "2026-12-12T00:00:00Z",
                 "files": [{"path": "model.safetensors", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}]}
        with open(os.path.join(models, reg.REGISTRY_FILE), "w", encoding="utf-8") as fh:
            json.dump({"schema": reg.REGISTRY_SCHEMA, "phase": "12.2", "models": [entry]}, fh)
    return root


class ModelViewTests(unittest.TestCase):
    def setUp(self):
        self.root = make_repo()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.models = md.resolve_models_dir(self.root)

    def test_families(self):
        everything = md.families()
        self.assertGreater(len(everything["families"]), 10)
        some = md.families("tabular", "classification", "small")
        self.assertTrue(some["families"])
        self.assertTrue(all(f["modality"] == "tabular" for f in some["families"]))
        self.assertIsInstance(some["baselines"], list)
        with self.assertRaises(UiError):
            md.families(data_size="huge")

    def test_installed_and_check(self):
        data = md.installed(self.models)
        self.assertTrue(data["models_dir_found"])
        self.assertEqual([m["key"] for m in data["models"]], ["acme/tiny@abc"])
        self.assertEqual(data["usage"]["partial_downloads"], 0)
        self.assertEqual(md.check_model(self.models, "acme/tiny@abc"), {"key": "acme/tiny@abc", "ok": True, "problems": []})
        self.assertIsNone(md.check_model(self.models, "nope"))
        self.assertIsNone(md.check_model(self.models, ""))

    def test_check_detects_a_change(self):
        with open(os.path.join(self.models, "acme", "tiny-abc", "model.safetensors"), "wb") as fh:
            fh.write(b"WEIGHTS-WEIGHTS")
        result = md.check_model(self.models, "acme/tiny@abc")
        self.assertFalse(result["ok"])
        self.assertIn("content changed", result["problems"][0])

    def test_no_models_folder(self):
        data = md.installed(os.path.join(self.root, "none"))
        self.assertFalse(data["models_dir_found"])

    def test_broken_registry(self):
        with open(os.path.join(self.models, reg.REGISTRY_FILE), "w", encoding="utf-8") as fh:
            fh.write("{broken")
        with self.assertRaises(UiError):
            md.installed(self.models)

    def test_hardware_uses_the_detector(self):
        fake = lambda disk_path=".": HardwareProfile(cpu_logical_cores=4, ram_gb=16.0, disk_free_gb=100.0, source="detected")
        self.assertEqual(md.hardware(self.root, detect=fake)["ram_gb"], 16.0)


class ModelServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = make_repo()
        cls.server, cls.thread = sv.start_in_thread(cls.root)
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)
        shutil.rmtree(cls.root, ignore_errors=True)

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_pages(self):
        for path in ("/models", "/models/families", "/models/families?modality=tabular&task=classification",
                     "/models/installed", "/models/check?key=acme/tiny@abc"):
            self.assertEqual(self.get(path)[0], 200, path)
        self.assertIn("acme/tiny@abc", self.get("/models/installed")[1])

    def test_hardware_page_with_a_fake_detector(self):
        fake = lambda disk_path=".": HardwareProfile(cpu_logical_cores=2, ram_gb=8.0, disk_free_gb=50.0, source="detected")
        with mock.patch("src.ui.models.detect_hardware", fake):
            status, body = self.get("/models/hardware")
            self.assertEqual(status, 200)
            self.assertIn("RAM GB: 8.0", body)
            self.assertEqual(json.loads(self.get("/api/models/hardware")[1])["cpu_logical_cores"], 2)

    def test_api_and_errors(self):
        self.assertEqual(json.loads(self.get("/api/models/installed")[1])["models"][0]["format"], "safetensors")
        self.assertTrue(json.loads(self.get("/api/models/families?modality=text")[1])["families"])
        self.assertEqual(self.get("/models/check?key=nope")[0], 404)
        self.assertEqual(self.get("/models/check")[0], 404)
        self.assertEqual(self.get("/models/other")[0], 404)
        self.assertEqual(self.get("/api/models/families?data_size=huge")[0], 500)


class ModelCliTests(unittest.TestCase):
    def setUp(self):
        self.root = make_repo()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_commands(self):
        code, out, _ = run_cli("families", "--modality", "tabular", "--task", "classification")
        self.assertEqual(code, 0)
        self.assertIn("tabular", out)
        code, out, _ = run_cli("installed", "--repo", self.root, "--json")
        self.assertEqual(json.loads(out)["models"][0]["key"], "acme/tiny@abc")
        self.assertEqual(run_cli("check-model", "--repo", self.root, "--key", "acme/tiny@abc")[0], 0)
        self.assertEqual(run_cli("check-model", "--repo", self.root, "--key", "nope")[0], 2)
        self.assertEqual(run_cli("families", "--data-size", "huge")[0], 2)

    def test_commands_do_not_write(self):
        def snapshot():
            return sorted((os.path.join(d, f), os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(self.root) for f in fs)
        before = snapshot()
        run_cli("installed", "--repo", self.root)
        run_cli("check-model", "--repo", self.root, "--key", "acme/tiny@abc")
        self.assertEqual(snapshot(), before)


if __name__ == "__main__":
    unittest.main()
