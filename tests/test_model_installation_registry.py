import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_installation import InstallationError, check_registry, list_models, load_registry, register_local
from src.model_installation.__main__ import run as cli_run
from src.model_installation.registry import REGISTRY_FILE, build_entry, check_entry, inventory
from src.model_recommendation import decide
from tests.test_model_recommendation_decision import Setup, record

PRESENT = lambda name: object()  # noqa: E731


def make_local_decision(tmp, files=None):
    weights = Path(tmp) / "weights"
    weights.mkdir()
    for name, content in (files or {"model.safetensors": b"abc" * 100, "config.json": b"{}"}).items():
        (weights / name).write_bytes(content)
    local = record("acme/efficientnet-b0").with_local_weights(weights)
    s = Setup(tmp, records=[local])
    decide(s.tmp / "rec", s.tmp / "dec", repo_id="acme/efficientnet-b0")
    return s.tmp / "dec", weights


class RegistryTests(unittest.TestCase):
    def test_register_local_weights_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, weights = make_local_decision(tmp)
            models = Path(tmp) / "models"
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                entry = register_local(dec, models, environ={})
            self.assertEqual(entry["key"], "acme/efficientnet-b0@" + "7" * 40)
            self.assertEqual(entry["format"], "safetensors")
            self.assertEqual(entry["path"], str(weights.resolve()))
            self.assertEqual({f["path"] for f in entry["files"]}, {"model.safetensors", "config.json"})
            self.assertEqual(list(weights.iterdir()).__len__(), 2)          # nothing copied into the weights folder
            raw = (models / REGISTRY_FILE).read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertFalse((models / (REGISTRY_FILE + ".tmp")).exists())
            self.assertEqual(len(list_models(models)), 1)
            self.assertEqual(check_registry(models), {entry["key"]: []})
            with self.assertRaises(InstallationError):
                register_local(dec, models, environ={})                     # twice
            (weights / "model.safetensors").write_bytes(b"abd" * 100)       # same size, other content
            self.assertIn("content changed: model.safetensors", check_registry(models, "acme/efficientnet-b0")[entry["key"]])
            (weights / "model.safetensors").write_bytes(b"x")
            (weights / "extra.txt").write_bytes(b"x")
            (weights / "config.json").unlink()
            problems = check_entry(load_registry(models)["models"][0])
            self.assertEqual(sorted(p.split(":")[0] for p in problems), ["extra file not in the registry",
                                                                         "missing file", "size changed"])
            with self.assertRaises(InstallationError):
                check_registry(models, "nope")

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, _ = make_local_decision(tmp)
            entry = register_local(dec, Path(tmp) / "models", dry_run=True, environ={})
            self.assertTrue(entry["files"])
            self.assertFalse((Path(tmp) / "models").exists())

    def test_pickle_only_needs_explicit_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, _ = make_local_decision(tmp, {"pytorch_model.bin": b"x" * 10})
            with self.assertRaises(InstallationError) as raised:
                register_local(dec, Path(tmp) / "models", environ={})
            self.assertIn("pickle", str(raised.exception))
            self.assertFalse((Path(tmp) / "models" / REGISTRY_FILE).exists())
            entry = register_local(dec, Path(tmp) / "models", allow_pickle=True, environ={})
            self.assertEqual(entry["format"], "pickle")

    def test_hub_decision_and_bad_decision_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            decide(s.tmp / "rec", s.tmp / "dec", repo_id="acme/efficientnet-b0")
            with self.assertRaises(InstallationError) as raised:
                register_local(s.tmp / "dec", Path(tmp) / "models", environ={})
            self.assertIn("READY_TO_DOWNLOAD", str(raised.exception))
            manifest = s.tmp / "dec" / "install_manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b" ")
            with self.assertRaises(InstallationError):
                register_local(s.tmp / "dec", Path(tmp) / "models", environ={})
            self.assertFalse((Path(tmp) / "models").exists())

    def test_inventory_and_registry_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InstallationError):
                inventory(Path(tmp) / "missing")
            with self.assertRaises(InstallationError):
                inventory(tmp)                                              # empty
            with self.assertRaises(InstallationError):
                build_entry({}, {"repo_id": "a/b"}, tmp, [{"path": "readme.md", "bytes": 1, "sha256": "0"}])
            (Path(tmp) / REGISTRY_FILE).write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(InstallationError):
                load_registry(tmp)
            self.assertEqual(load_registry(Path(tmp) / "empty")["models"], [])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, weights = make_local_decision(tmp)
            models = str(Path(tmp) / "models")
            out = io.StringIO()
            with redirect_stdout(out), mock.patch("src.model_installation.preflight.importlib.util.find_spec",
                                                  side_effect=PRESENT):
                self.assertEqual(cli_run(["register", "--decision", str(dec), "--models-dir", models]), 0)
                self.assertIn("Nothing was copied", out.getvalue())
                self.assertEqual(cli_run(["list", "--models-dir", models]), 0)
                self.assertIn("safetensors", out.getvalue())
                self.assertEqual(cli_run(["list", "--models-dir", models, "--json"]), 0)
                self.assertEqual(cli_run(["check", "--models-dir", models]), 0)
            (weights / "config.json").write_bytes(b"[]")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["check", "--models-dir", models]), 2)
            self.assertIn("BAD", out.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["register", "--decision", str(Path(tmp) / "nope"),
                                          "--models-dir", models]), 2)
            self.assertEqual(json.loads((Path(models) / REGISTRY_FILE).read_text("utf-8"))["schema"],
                             "aica-model-registry/1")


if __name__ == "__main__":
    unittest.main()
