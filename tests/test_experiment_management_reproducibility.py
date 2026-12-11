import contextlib
import copy
import io
import json
import os
import unittest
from pathlib import Path

from src.experiment_management import (
    ReproError,
    build_manifest,
    read_manifest,
    reproduce_steps,
    verify_manifest,
    write_manifest,
)
from src.experiment_management import reproducibility as rp
from src.experiment_management.cli import main
from src.prediction_submission import build_submission_file, validate_submission
from tests.test_experiment_management_registry import FAKE_ENV
from tests.test_prediction_submission_mapping import MapBase


class ReproBase(MapBase):
    def manifest(self, kind, folder, **kw):
        return build_manifest(kind, folder, self.dir, env=kw.pop("env", FAKE_ENV), **kw)

    def submission_dir(self):
        return Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent


class BuildTests(ReproBase):
    def test_run_manifest(self):
        m = self.manifest("run", self.run)
        self.assertEqual(m["schema"], rp.MANIFEST_SCHEMA)
        self.assertEqual(m["identity"]["kind"], "run")
        roles = {f["role"] for f in m["files"]}
        self.assertTrue({"run_spec", "run_metadata", "dataset_manifest"} <= roles)
        for f in m["files"]:
            self.assertEqual(len(f["sha256"]), 64, f)
            self.assertNotIn("\\", f["path"])
        self.assertEqual(m["environment"], FAKE_ENV)
        self.assertEqual(len(m["environment_sha"]), 64)
        self.assertIn("training", m["settings"])

    def test_prediction_and_submission_manifest(self):
        p = self.manifest("prediction", self.folder)
        self.assertEqual(p["identity"]["kind"], "prediction")
        self.assertIn("test_predictions", {f["role"] for f in p["files"]})
        self.assertIn("determinism", {g["gap"] for g in p["gaps"]})
        directory = self.submission_dir()
        s = self.manifest("submission", directory)
        self.assertEqual(s["identity"]["kind"], "submission")
        self.assertIn("submission", {f["role"] for f in s["files"]})
        self.assertIn("validation", {g["gap"] for g in s["gaps"]})
        validate_submission(directory, self.dir)
        s2 = self.manifest("submission", directory)
        self.assertNotIn("validation", {g["gap"] for g in s2["gaps"]})
        self.assertIn("validation_report", {f["role"] for f in s2["files"]})

    def test_determinism_gaps(self):
        file = self.folder / "determinism_check.json"
        for status, severity in (("DIFFERENT", rp.FAIL), ("ERROR", rp.WARN)):
            file.write_text(json.dumps({"status": status}), encoding="utf-8")
            gaps = [g for g in self.manifest("prediction", self.folder)["gaps"] if g["gap"] == "determinism"]
            self.assertEqual([g["severity"] for g in gaps], [severity])
        file.write_text(json.dumps({"status": "SAME"}), encoding="utf-8")
        self.assertNotIn("determinism", {g["gap"] for g in self.manifest("prediction", self.folder)["gaps"]})
        file.unlink()

    def test_model_record_without_hashes_is_a_gap(self):
        spec = {"model": {"kind": "x", "key": "k", "initialization": "pretrained"}}
        gaps = []
        record = rp._model_record(spec, None, gaps)
        self.assertIsNone(record["files"])
        self.assertEqual(gaps[0]["gap"], "model_files")
        gaps = []
        rp._model_record({"model": {"initialization": "scratch"}}, None, gaps)
        self.assertEqual(gaps, [])

    def test_refusals(self):
        with self.assertRaises(ReproError):
            self.manifest("dataset", self.run)
        with self.assertRaises(ReproError):
            self.manifest("run", self.dir)
        with self.assertRaises(ReproError):
            self.manifest("prediction", self.dir)
        with self.assertRaises(ReproError):
            self.manifest("submission", self.folder)

    def test_environment_gaps(self):
        env = copy.deepcopy(FAKE_ENV)
        env["git"]["dirty"] = True
        kinds = {g["gap"] for g in self.manifest("run", self.run, env=env)["gaps"]}
        self.assertIn("code_version", kinds)
        env["git"] = None
        kinds = {g["gap"] for g in self.manifest("run", self.run, env=env)["gaps"]}
        self.assertIn("code_version", kinds)


class WriteReadTests(ReproBase):
    def test_write_is_new_file_only_and_reads_back(self):
        m = self.manifest("run", self.run)
        path = self.dir / "out" / "manifest.json"
        sha = write_manifest(m, path)
        self.assertEqual(len(sha), 64)
        self.assertNotIn(b"\r", path.read_bytes())
        self.assertEqual(read_manifest(path)["item"], m["item"])
        before = path.read_bytes()
        with self.assertRaises(ReproError):
            write_manifest(m, path)
        self.assertEqual(path.read_bytes(), before)
        bad = self.dir / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        with self.assertRaises(ReproError):
            read_manifest(bad)

    def test_manifest_is_the_same_twice(self):
        a, b = self.manifest("run", self.run), self.manifest("run", self.run)
        a.pop("created_at"), b.pop("created_at")
        self.assertEqual(a, b)


class VerifyTests(ReproBase):
    def test_match_and_environment_differs(self):
        m = self.manifest("run", self.run)
        result = verify_manifest(m, self.dir, env=FAKE_ENV)
        self.assertEqual(result["verdict"], rp.MATCH, result)
        self.assertTrue(result["same_environment"])
        newer = copy.deepcopy(FAKE_ENV)
        newer["packages"]["numpy"] = "9.9.9"
        result = verify_manifest(m, self.dir, env=newer)
        self.assertEqual(result["verdict"], rp.ENV_DIFFERS)
        self.assertEqual(result["environment"][0]["what"], "package numpy")

    def test_a_changed_or_missing_file_is_inputs_changed(self):
        m = self.manifest("prediction", self.folder)
        target = [f for f in m["files"] if f["role"] == "test_predictions"][0]
        path = rp._resolve(target["path"], self.dir)
        original = path.read_bytes()
        path.write_bytes(original + b"x")
        result = verify_manifest(m, self.dir, env=FAKE_ENV)
        self.assertEqual(result["verdict"], rp.INPUTS_CHANGED)
        self.assertIn("CHANGED", {r["status"] for r in result["files"]})
        path.write_bytes(original)
        self.assertEqual(verify_manifest(m, self.dir, env=FAKE_ENV)["verdict"], rp.MATCH)
        path.unlink()
        result = verify_manifest(m, self.dir, env=FAKE_ENV)
        self.assertEqual(result["verdict"], rp.INPUTS_CHANGED)
        self.assertIn("MISSING", {r["status"] for r in result["files"]})

    def test_a_fatal_gap_is_incomplete(self):
        m = self.manifest("run", self.run)
        m["gaps"].append(rp._gap("determinism", rp.FAIL, "x"))
        self.assertEqual(verify_manifest(m, self.dir, env=FAKE_ENV)["verdict"], rp.INCOMPLETE)

    def test_file_recorded_as_missing_is_not_recorded(self):
        m = self.manifest("run", self.run)
        m["files"].append({"role": "extra", "path": "nope.txt", "missing": True})
        rows = verify_manifest(m, self.dir, env=FAKE_ENV)["files"]
        self.assertEqual(rows[-1]["status"], "NOT_RECORDED")

    def test_unknown_is_never_match(self):
        m = self.manifest("run", self.run)
        m["files"][0]["sha256"] = "0" * 64
        self.assertEqual(verify_manifest(m, self.dir, env=FAKE_ENV)["verdict"], rp.INPUTS_CHANGED)


class StepsTests(ReproBase):
    def test_steps_per_kind(self):
        for kind, folder in (("run", self.run), ("prediction", self.folder)):
            steps = reproduce_steps(self.manifest(kind, folder))
            self.assertGreaterEqual(len(steps), 4)
            self.assertIn("3.13.0", steps[1])
            self.assertIn("a" * 40, steps[2])
        steps = reproduce_steps(self.manifest("submission", self.submission_dir()))
        self.assertTrue(any("map-build" in s for s in steps))
        self.assertTrue(all(isinstance(s, str) for s in steps))


class CliTests(ReproBase):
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

    def test_manifest_verify_and_steps(self):
        target = str(self.dir / "m" / "run.json")
        code, out, err = self.cli("manifest", "--kind", "run", "--path", str(self.run), "--output", target)
        self.assertEqual(code, 0, err)
        self.assertIn("manifest written", out)
        self.assertEqual(self.cli("manifest", "--kind", "run", "--path", str(self.run), "--output", target)[0], 2)
        code, out, _ = self.cli("reproduce-steps", "--manifest", target)
        self.assertEqual(code, 0)
        self.assertIn("Nothing was run.", out)
        data = json.loads(Path(target).read_text(encoding="utf-8"))
        data["files"][0]["sha256"] = "0" * 64
        Path(target).write_text(json.dumps(data), encoding="utf-8")
        code, out, _ = self.cli("verify-manifest", "--manifest", target)
        self.assertEqual(code, 2)
        self.assertIn("INPUTS_CHANGED", out)
        self.assertEqual(self.cli("verify-manifest", "--manifest", str(self.dir / "none.json"))[0], 2)


if __name__ == "__main__":
    unittest.main()
