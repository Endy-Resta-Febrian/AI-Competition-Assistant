import contextlib
import io
import json
import os
import shutil
import unittest
from pathlib import Path
from unittest import mock

from src.experiment_management import (
    RegistryError,
    capture_environment,
    diff_environments,
    environment_sha,
    get_item,
    list_items,
    note_item,
    read_environment,
    read_registry,
    register,
    scan,
    sync,
    tag_item,
    verify_registry,
)
from src.experiment_management.cli import main
from src.experiment_management.registry import item_id, store_environment
from src.prediction_submission import build_submission_file, validate_submission
from src.shared_training import execute_run
from tests.test_prediction_submission_contract import runner
from tests.test_prediction_submission_mapping import MapBase

FAKE_ENV = {"schema": "aica-environment/1", "captured_at": "2026-12-11T00:00:00+00:00", "python": "3.13.0",
            "implementation": "CPython", "platform": "Linux", "platform_release": "6", "machine": "x86_64",
            "executable_is_venv": True, "packages": {"numpy": "2.0.0", "torch": None},
            "git": {"commit": "a" * 40, "branch": "main", "dirty": False}, "hardware": None}


class EnvironmentTests(unittest.TestCase):
    def test_capture_and_hash(self):
        env = capture_environment(Path.cwd(), hardware=False, git=False)
        self.assertEqual(env["schema"], "aica-environment/1")
        self.assertIn("numpy", env["packages"])
        self.assertEqual(env["git"], None)
        again = capture_environment(Path.cwd(), hardware=False, git=False)
        self.assertEqual(environment_sha(env), environment_sha(again))
        self.assertEqual(len(environment_sha(env)), 64)

    def test_hardware_and_git_are_captured_locally(self):
        env = capture_environment(Path.cwd(), hardware=True, git=True)
        self.assertEqual(set(env["hardware"]), {"cpu_logical_cores", "ram_gb", "gpus"})
        if env["git"]:
            self.assertEqual(len(env["git"]["commit"]), 40)

    def test_diff(self):
        newer = json.loads(json.dumps(FAKE_ENV))
        newer["packages"]["numpy"] = "2.1.0"
        newer["python"] = "3.12.1"
        newer["git"]["commit"] = "b" * 40
        newer["hardware"] = {"gpus": [{"name": "x", "memory_gb": 8}]}
        what = [d["what"] for d in diff_environments(FAKE_ENV, newer)]
        self.assertEqual(what, ["python", "package numpy", "git commit", "gpus"])
        self.assertEqual(diff_environments(FAKE_ENV, FAKE_ENV), [])
        self.assertNotEqual(environment_sha(FAKE_ENV), environment_sha(newer))

    def test_environment_store_is_content_addressed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            sha = store_environment(tmp, FAKE_ENV)
            self.assertEqual(store_environment(tmp, FAKE_ENV), sha)
            self.assertEqual(len(list((Path(tmp) / "environments").iterdir())), 1)
            self.assertEqual(read_environment(tmp, sha)["python"], "3.13.0")
            (Path(tmp) / "environments" / f"{sha}.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(read_environment(tmp, sha))
            self.assertIsNone(read_environment(tmp, "0" * 64))


class RegistryBase(MapBase):
    def setUp(self):
        super().setUp()
        self.reg = self.dir / "registry"

    def register(self, kind, folder):
        return register(self.reg, kind, folder, self.dir, env=FAKE_ENV)


class RegisterTests(RegistryBase):
    def test_a_run_is_registered_once_and_updated_when_it_changes(self):
        entry = self.register("run", self.run)
        self.assertEqual((entry["event"], entry["seq"], entry["kind"]), ("registered", 1, "run"))
        self.assertEqual(entry["facts"]["status"], "COMPLETED")
        self.assertEqual(entry["facts"]["primary_metric"], "f1")
        self.assertEqual(entry["facts"]["validation_primary"]["name"], "f1")
        self.assertEqual(len(entry["facts"]["checkpoint_sha256"]), 64)
        self.assertEqual(entry["environment_sha"], environment_sha(FAKE_ENV))
        self.assertIsNone(self.register("run", self.run))
        planned = self.make_run(complete=False)
        first = self.register("run", planned)
        self.assertEqual(first["facts"]["status"], "PLANNED")
        self.assertEqual(execute_run(planned, runner, base_dir=self.dir)["status"], "COMPLETED")
        second = self.register("run", planned)
        self.assertEqual((second["event"], second["item"]), ("updated", first["item"]))
        item = get_item(self.reg, first["item"])
        self.assertEqual([h["event"] for h in item["history"]], ["registered", "updated"])
        self.assertEqual(item["facts"]["status"], "COMPLETED")

    def test_prediction_and_submission(self):
        pred = self.register("prediction", self.folder)
        self.assertEqual(pred["facts"]["status"], "COMPLETED")
        self.assertEqual(pred["facts"]["test_rows"], 20)
        self.assertEqual(len(pred["facts"]["predictions_sha256"]), 64)
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        sub = self.register("submission", directory)
        self.assertEqual(sub["facts"]["validation"], "NOT_VALIDATED")
        validate_submission(directory, self.dir)
        updated = self.register("submission", directory)
        self.assertEqual((updated["event"], updated["facts"]["validation"]), ("updated", "READY"))
        self.assertEqual(updated["item"], sub["item"])
        self.assertEqual(sub["item"], item_id("submission", sub["facts"]["submission_sha256"]))

    def test_things_that_are_not_valid_are_refused(self):
        with self.assertRaises(RegistryError):
            self.register("run", self.dir)
        with self.assertRaises(RegistryError):
            self.register("prediction", self.dir)
        with self.assertRaises(RegistryError):
            self.register("submission", self.folder)
        with self.assertRaises(RegistryError):
            register(self.reg, "dataset", self.run)
        self.assertFalse((self.reg / "registry.jsonl").exists())

    def test_the_environment_is_stored_once(self):
        self.register("run", self.run)
        self.register("prediction", self.folder)
        self.assertEqual(len(list((self.reg / "environments").iterdir())), 1)


class TagsAndNotesTests(RegistryBase):
    def test_tags_notes_and_list(self):
        run = self.register("run", self.run)["item"]
        pred = self.register("prediction", self.folder)["item"]
        tag_item(self.reg, run, add=["Baseline", "v1"])
        tag_item(self.reg, run, add=["keep"], remove=["v1"])
        tag_item(self.reg, pred, add=["baseline"])
        note_item(self.reg, run, "  first honest baseline  ")
        item = get_item(self.reg, run)
        self.assertEqual(item["tags"], ["baseline", "keep"])
        self.assertEqual(item["notes"][0]["text"], "first honest baseline")
        self.assertEqual([i["item"] for i in list_items(self.reg, tag="baseline")[0]], [run, pred])
        self.assertEqual([i["item"] for i in list_items(self.reg, kind="prediction")[0]], [pred])
        self.assertEqual([i["item"] for i in list_items(self.reg, tag="keep", status="COMPLETED")[0]], [run])
        self.assertEqual(list_items(self.reg, status="FAILED")[0], [])

    def test_bad_input(self):
        run = self.register("run", self.run)["item"]
        for bad in ("Has Space", "", "x" * 41, "-lead"):
            with self.assertRaises(RegistryError):
                tag_item(self.reg, run, add=[bad])
        with self.assertRaises(RegistryError):
            tag_item(self.reg, run)
        with self.assertRaises(RegistryError):
            tag_item(self.reg, "run-nope", add=["a"])
        with self.assertRaises(RegistryError):
            tag_item(self.reg, run, add=[f"t{i}" for i in range(21)])
        for bad in ("", "   ", "x" * 2001, 5):
            with self.assertRaises(RegistryError):
                note_item(self.reg, run, bad)
        with self.assertRaises(RegistryError):
            note_item(self.reg, "run-nope", "x")
        with self.assertRaises(RegistryError):
            get_item(self.reg, "run-nope")


class ChainTests(RegistryBase):
    def test_edits_removals_and_reordering_are_found(self):
        run = self.register("run", self.run)["item"]
        tag_item(self.reg, run, add=["a"])
        note_item(self.reg, run, "hello")
        path = self.reg / "registry.jsonl"
        original = path.read_bytes()
        self.assertEqual(verify_registry(self.reg), {"ok": True, "entries": 3, "problems": []})
        path.write_bytes(original.replace(b'"a"', b'"b"', 1))
        self.assertIn("edited", verify_registry(self.reg)["problems"][0])
        lines = original.split(b"\n")
        path.write_bytes(b"\n".join([lines[0]] + lines[2:]))
        self.assertTrue(any("removed or reordered" in p for p in verify_registry(self.reg)["problems"]))
        path.write_bytes(original + b"junk\n")
        with self.assertRaises(RegistryError) as caught:
            note_item(self.reg, run, "more")
        self.assertIn("nothing was appended", str(caught.exception))
        with self.assertRaises(RegistryError):
            self.register("prediction", self.folder)
        self.assertEqual(path.read_bytes(), original + b"junk\n")
        self.assertEqual(verify_registry(self.dir / "none"), {"ok": True, "entries": 0, "problems": []})
        self.assertEqual(read_registry(self.dir / "none"), ([], []))


class ScanTests(RegistryBase):
    def roots(self):
        return {"runs_root": self.dir / "runs", "predictions_root": self.dir / "preds"}

    def test_scan_and_sync(self):
        found = scan(self.reg, **self.roots())
        kinds = sorted(r["kind"] for r in found["new"])
        self.assertEqual(kinds, ["prediction", "run"])
        self.assertFalse((self.reg / "registry.jsonl").exists())            # scan writes nothing
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV) as cap:
            done = sync(self.reg, base_dir=self.dir, **self.roots())
        self.assertEqual(cap.call_count, 1)
        self.assertEqual(len(done["registered"]), 2)
        again = scan(self.reg, **self.roots())
        self.assertEqual((len(again["new"]), len(again["changed"]), again["unchanged"]), (0, 0, 2))
        planned = self.make_run(complete=False)
        self.assertEqual([r["status"] for r in scan(self.reg, **self.roots())["new"]], ["PLANNED"])
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV):
            sync(self.reg, base_dir=self.dir, **self.roots())
        execute_run(planned, runner, base_dir=self.dir)
        changed = scan(self.reg, **self.roots())["changed"]
        self.assertEqual([r["kind"] for r in changed], ["run"])
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        self.assertEqual([r["kind"] for r in scan(self.reg, **self.roots())["new"]], ["submission"])
        self.assertTrue(directory.is_dir())

    def test_invalid_and_missing(self):
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV):
            sync(self.reg, base_dir=self.dir, **self.roots())
        broken = self.dir / "runs" / "tabular" / "demo" / "broken_run"
        broken.mkdir(parents=True)
        (broken / "run_metadata.json").write_text("{}", encoding="utf-8")
        shutil.rmtree(self.folder)
        found = scan(self.reg, base_dir=self.dir, **self.roots())
        self.assertEqual(len(found["invalid"]), 1)
        self.assertEqual([m["kind"] for m in found["missing"]], ["prediction"])
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV):
            done = sync(self.reg, base_dir=self.dir, **self.roots())
        self.assertEqual(done["registered"], [])
        self.assertEqual(len(done["invalid"]), 1)

    def test_a_broken_registry_blocks_sync(self):
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV):
            sync(self.reg, base_dir=self.dir, **self.roots())
            (self.reg / "registry.jsonl").write_bytes(b"junk\n")
            with self.assertRaises(RegistryError):
                sync(self.reg, base_dir=self.dir, **self.roots())


class CliTests(RegistryBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(argv))
        finally:
            os.chdir(cwd)
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        reg = str(self.reg)
        with mock.patch("src.experiment_management.registry.env_mod.capture_environment", return_value=FAKE_ENV):
            code, out, _ = self.cli("register", "--registry", reg, "--kind", "run", "--path", str(self.run))
            self.assertEqual(code, 0, out)
            self.assertIn("registered", out)
            self.assertIn("nothing changed", self.cli("register", "--registry", reg, "--kind", "run",
                                                      "--path", str(self.run))[1])
            code, out, _ = self.cli("scan", "--registry", reg, "--predictions-root", str(self.dir / "preds"))
            self.assertIn("1 new", out)
            code, out, _ = self.cli("sync", "--registry", reg, "--predictions-root", str(self.dir / "preds"))
            self.assertEqual(code, 0, out)
        items, _ = list_items(self.reg)
        run = [i for i in items if i["kind"] == "run"][0]["item"]
        self.assertEqual(self.cli("tag", "--registry", reg, "--item", run, "--add", "good", "v2")[0], 0)
        self.assertEqual(self.cli("note", "--registry", reg, "--item", run, "--text", "ok")[0], 0)
        code, out, _ = self.cli("list", "--registry", reg, "--tag", "good")
        self.assertIn(run, out)
        self.assertIn("1 item(s).", out)
        code, out, _ = self.cli("show", "--registry", reg, "--item", run)
        self.assertEqual(json.loads(out)["tags"], ["good", "v2"])
        self.assertIn("registry OK.", self.cli("verify", "--registry", reg)[1])
        code, _, err = self.cli("show", "--registry", reg, "--item", "run-nope")
        self.assertEqual(code, 2)
        self.assertIn("Experiment error", err)
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        self.assertEqual(self.cli("verify", "--registry", reg)[0], 2)
        self.assertEqual(self.cli("list", "--registry", reg)[0], 2)

    def test_env_command(self):
        code, out, _ = self.cli("env", "--no-hardware", "--no-git")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["schema"], "aica-environment/1")


if __name__ == "__main__":
    unittest.main()
