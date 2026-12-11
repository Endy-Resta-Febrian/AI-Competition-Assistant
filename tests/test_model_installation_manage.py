import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.model_installation import (
    InstallationError,
    clean_leftovers,
    disk_usage,
    install_model,
    load_registry,
    remove_model,
)
from src.model_installation.__main__ import run as cli_run
from src.model_installation.manage import LOG_FILE
from tests.test_model_installation_download import FREE, PRESENT, SHA, FakeApi, FakeDownloader, make_decision
from tests.test_model_installation_registry import make_local_decision
from src.model_installation import register_local


def install_hub(tmp):
    dec = make_decision(tmp)
    models = Path(tmp) / "models"
    install_model(dec, models, online=True, execute=True, api=FakeApi(), downloader=FakeDownloader(),
                  environ={}, find_spec=PRESENT, free_bytes=FREE)
    return models, "acme/efficientnet-b0@" + SHA


class ManageTests(unittest.TestCase):
    def test_usage_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            usage = disk_usage(models)
            self.assertEqual(usage["models"][0]["key"], key)
            self.assertGreater(usage["registered_bytes"], 0)
            self.assertEqual((usage["leftover_bytes"], usage["orphan_bytes"]), (0, 0))
            plan = remove_model(models, key)
            self.assertFalse(plan["executed"])
            self.assertTrue(plan["delete_files"])
            self.assertTrue(Path(plan["path"]).is_dir())
            self.assertEqual(len(load_registry(models)["models"]), 1)
            self.assertFalse((models / LOG_FILE).exists())

    def test_remove_needs_exact_confirmation_then_deletes(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            folder = models / "acme--efficientnet-b0" / SHA
            for confirm in (None, "acme/efficientnet-b0", key.upper()):
                with self.assertRaises(InstallationError):
                    remove_model(models, key, execute=True, confirm=confirm)
                self.assertTrue(folder.is_dir())
            (folder / "model.safetensors").chmod(0o444)
            plan = remove_model(models, "acme/efficientnet-b0", execute=True, confirm=key)
            self.assertTrue(plan["executed"])
            self.assertFalse(folder.exists())
            self.assertFalse(folder.parent.exists())                         # empty owner folder removed
            self.assertEqual(load_registry(models)["models"], [])
            log = [json.loads(line) for line in (models / LOG_FILE).read_bytes().decode().splitlines()]
            self.assertEqual((log[0]["action"], log[0]["key"]), ("remove", key))
            with self.assertRaises(InstallationError):
                remove_model(models, key)

    def test_local_weights_are_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, weights = make_local_decision(tmp)
            models = Path(tmp) / "models"
            entry = register_local(dec, models, environ={})
            plan = remove_model(models, entry["key"], execute=True, confirm=entry["key"])
            self.assertFalse(plan["delete_files"])
            self.assertTrue((weights / "model.safetensors").is_file())
            self.assertEqual(load_registry(models)["models"], [])

    def test_unsafe_registry_paths_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            registry_path = models / "registry.json"
            original = registry_path.read_text("utf-8")
            outside = Path(tmp) / "precious"
            outside.mkdir()
            (outside / "keep.txt").write_text("x", encoding="utf-8")
            for bad in (str(outside), str(models), str(models / "acme--efficientnet-b0")):
                data = json.loads(original)
                data["models"][0]["path"] = bad
                registry_path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(InstallationError, msg=bad):
                    remove_model(models, key, execute=True, confirm=key)
                self.assertTrue((outside / "keep.txt").is_file())
            registry_path.write_text(original, encoding="utf-8")
            folder = models / "acme--efficientnet-b0" / SHA
            (folder / "my_notes.txt").write_text("mine", encoding="utf-8")
            with self.assertRaises(InstallationError) as raised:
                remove_model(models, key, execute=True, confirm=key)
            self.assertIn("my_notes.txt", str(raised.exception))
            self.assertTrue(folder.is_dir())
            plan = remove_model(models, key, execute=True, confirm=key, allow_extra=True)
            self.assertTrue(plan["executed"])
            self.assertFalse(folder.exists())

    def test_symlink_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            folder = models / "acme--efficientnet-b0" / SHA
            real = Path(tmp) / "real"
            folder.rename(real)
            try:
                folder.symlink_to(real, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not available")
            with self.assertRaises(InstallationError):
                remove_model(models, key, execute=True, confirm=key)
            self.assertTrue(real.is_dir())

    def test_clean_removes_partials_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            partial = models / "other--model" / (SHA + ".partial")
            partial.mkdir(parents=True)
            (partial / "x.bin").write_bytes(b"x" * 10)
            (models / "registry.json.tmp").write_text("{}", encoding="utf-8")
            orphan = models / "stray--model" / SHA
            orphan.mkdir(parents=True)
            (orphan / "mine.txt").write_text("keep", encoding="utf-8")
            dry = clean_leftovers(models)
            self.assertEqual((len(dry["removable"]), len(dry["orphans"]), dry["removed"]), (2, 1, []))
            self.assertTrue(partial.is_dir())
            usage = disk_usage(models)
            self.assertEqual((usage["leftover_bytes"] > 0, usage["orphan_bytes"]), (True, 4))
            done = clean_leftovers(models, execute=True)
            self.assertEqual(len(done["removed"]), 2)
            self.assertFalse(partial.exists())
            self.assertFalse(partial.parent.exists())
            self.assertFalse((models / "registry.json.tmp").exists())
            self.assertTrue((orphan / "mine.txt").is_file())                 # orphans are never deleted
            self.assertTrue((models / "acme--efficientnet-b0" / SHA / "model.safetensors").is_file())
            self.assertEqual(len(load_registry(models)["models"]), 1)
            self.assertEqual(clean_leftovers(Path(tmp) / "none")["removable"], [])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, key = install_hub(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["usage", "--models-dir", str(models)]), 0)
                self.assertEqual(cli_run(["usage", "--models-dir", str(models), "--json"]), 0)
                self.assertEqual(cli_run(["remove", "--models-dir", str(models), "--model", key]), 0)
                self.assertEqual(cli_run(["clean", "--models-dir", str(models)]), 0)
            self.assertIn("Would remove", out.getvalue())
            self.assertIn("nothing to clean", out.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["remove", "--models-dir", str(models), "--model", key, "--execute"]), 2)
                self.assertEqual(cli_run(["remove", "--models-dir", str(models), "--model", "nope"]), 2)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_run(["remove", "--models-dir", str(models), "--model", key, "--execute",
                                          "--confirm", key]), 0)
            self.assertEqual(load_registry(models)["models"], [])


if __name__ == "__main__":
    unittest.main()
