"""Phase 17.3: cross-test guard.

The tests never change the current folder and remove their temp folders
with ignore_errors, so Windows can always clean up.
"""

import contextlib
import io
import json
import shutil
import socket
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import fixtures as fx
from src.cross_testing import guard as gd
from src.cross_testing import runner as rn
from src.cross_testing.cli import main

SCENARIOS = ["tab-binary-basic", "text-binary-sentiment"]
OWN = [("fixture_contract", rn.step_fixture_contract), ("reference_baseline", rn.step_reference_baseline),
       ("score", rn.step_score)]


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def by_name(guard):
    return {c["check"]: c for c in guard["checks"]}


class GuardBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p173_")
        cls.fixtures = Path(cls._tmp) / "fixtures"
        fx.make_fixtures(cls.fixtures, SCENARIOS)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def new_dir(self):
        path = tempfile.mkdtemp(prefix="aica_p173_")
        self.addCleanup(shutil.rmtree, path, True)
        return Path(path)

    def guarded(self, steps, **kw):
        out = self.new_dir()
        kw.setdefault("temp_dirs", [str(out / "faketemp")])
        record, guard = gd.guarded_run(self.fixtures, out / "run", steps=steps, **kw)
        return out, record, guard


class CleanRunTests(GuardBase):
    def test_clean_run_passes_and_writes_report(self):
        out, record, guard = self.guarded(OWN, repeat=True)
        checks = by_name(guard)
        self.assertEqual(guard["verdict"], "PASS", guard)
        for name in ("truth_access", "network", "programs", "writes_outside", "determinism", "run_record",
                     "record_paths", "output_paths", "fixtures_unchanged"):
            self.assertEqual(checks[name]["status"], "PASS", checks[name])
        self.assertIn("score step", checks["truth_access"]["detail"])
        self.assertEqual(gd.read_guard(out / "run")["run_result_sha256"], record["result_sha256"])
        self.assertTrue((out / "run" / gd.REPEAT_DIR / rn.RUN_FILE).is_file())
        self.assertEqual(gd.guard_status(out / "run", self.fixtures)["verdict"], "PASS")

    def test_hook_is_idle_outside_a_guarded_run(self):
        self.guarded(OWN)
        self.assertIsNone(gd._STATE["monitor"])
        out = self.new_dir() / "plain"
        rn.run_scenarios(self.fixtures, out, steps=OWN)
        self.assertIsNone(gd.read_guard(out))
        status = gd.guard_status(out, self.fixtures)
        self.assertFalse(status["monitored"])
        self.assertEqual(status["verdict"], "PASS")


class ViolationTests(GuardBase):
    def truth_of(self, ctx):
        return ctx.truth_path

    def test_truth_read_by_another_step_fails(self):
        def peek(ctx):
            with open(ctx.truth_path, encoding="utf-8") as handle:
                handle.read()
            return rn.PASS, "peeked", {}
        steps = [("fixture_contract", rn.step_fixture_contract), ("modality_profile", peek),
                 ("reference_baseline", rn.step_reference_baseline), ("score", rn.step_score)]
        _, _, guard = self.guarded(steps)
        check = by_name(guard)["truth_access"]
        self.assertEqual(check["status"], "FAIL")
        self.assertEqual({i["step"] for i in check["items"]}, {"modality_profile"})
        self.assertEqual(guard["verdict"], "FAIL")

    def test_network_fails_and_is_not_sent(self):
        def call(ctx):
            try:
                socket.create_connection(("127.0.0.1", 9), timeout=0.2)
            except OSError:
                pass
            return rn.PASS, "tried", {}
        _, _, guard = self.guarded([("fixture_contract", call)])
        self.assertEqual(by_name(guard)["network"]["status"], "FAIL")

    def test_write_outside_fails_temp_only_warns(self):
        side = self.new_dir()

        def write_outside(ctx):
            (side / "leak.txt").write_text("x", encoding="utf-8")
            return rn.PASS, "wrote", {}
        _, _, guard = self.guarded([("fixture_contract", write_outside)])
        check = by_name(guard)["writes_outside"]
        self.assertEqual(check["status"], "FAIL")
        self.assertIn("leak.txt", json.dumps(check["items"]))

        faketemp = self.new_dir() / "faketemp"
        faketemp.mkdir()

        def write_temp(ctx):
            (faketemp / "scratch.txt").write_text("x", encoding="utf-8")
            return rn.PASS, "wrote", {}
        out = self.new_dir()
        _, guard = gd.guarded_run(self.fixtures, out / "run", steps=[("fixture_contract", write_temp)],
                                  temp_dirs=[str(faketemp)])
        self.assertEqual(by_name(guard)["writes_outside"]["status"], "WARN")
        self.assertEqual(guard["verdict"], "WARN")

    def test_changing_result_fails_determinism(self):
        counter = {"n": 0}

        def flaky(ctx):
            counter["n"] += 1
            return rn.PASS, f"call {counter['n']}", {}
        _, _, guard = self.guarded([("fixture_contract", flaky)], repeat=True)
        self.assertEqual(by_name(guard)["determinism"]["status"], "FAIL")

    def test_second_guarded_run_is_refused(self):
        gd._STATE["monitor"] = gd.Monitor([], {})
        try:
            with self.assertRaises(gd.GuardError):
                gd.guarded_run(self.fixtures, self.new_dir() / "run", steps=OWN)
        finally:
            gd._STATE["monitor"] = None


class StaticCheckTests(GuardBase):
    def make_run(self):
        out = self.new_dir()
        rn.run_scenarios(self.fixtures, out / "run", steps=OWN)
        return out / "run"

    def test_edited_record_fails(self):
        run = self.make_run()
        data = json.loads((run / rn.RUN_FILE).read_text(encoding="utf-8"))
        data["scenarios"][0]["steps"][0]["status"] = "FAIL"
        (run / rn.RUN_FILE).write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(by_name({"checks": gd.check_run(run)})["run_record"]["status"], "FAIL")

    def test_absolute_path_and_secret_in_outputs(self):
        run = self.make_run()
        (run / "tab-binary-basic" / "note.json").write_text('{"p": "C:\\\\Users\\\\x\\\\data"}', encoding="utf-8")
        checks = by_name({"checks": gd.check_run(run)})
        self.assertEqual(checks["output_paths"]["status"], "WARN")
        (run / "tab-binary-basic" / "key.txt").write_text("sk-" + "a" * 30, encoding="utf-8")
        checks = by_name({"checks": gd.check_run(run)})
        self.assertEqual(checks["output_paths"]["status"], "FAIL")
        text = json.dumps(checks)
        self.assertNotIn("a" * 30, text)

    def test_changed_fixtures_fail(self):
        run = self.make_run()
        copy = self.new_dir() / "fx"
        shutil.copytree(self.fixtures, copy)
        self.assertEqual(by_name({"checks": gd.check_run(run, copy)})["fixtures_unchanged"]["status"], "PASS")
        (copy / "tab-binary-basic" / "train.csv").write_text("id\n", encoding="utf-8")
        self.assertEqual(by_name({"checks": gd.check_run(run, copy)})["fixtures_unchanged"]["status"], "FAIL")

    def test_stale_guard_report_fails(self):
        out, _, _ = self.guarded(OWN)
        report = out / "run" / gd.GUARD_FILE
        data = json.loads(report.read_text(encoding="utf-8"))
        data["run_result_sha256"] = "0" * 64
        report.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(by_name(gd.guard_status(out / "run"))["guard_matches_run"]["status"], "FAIL")


class CliTests(GuardBase):
    def test_cli_guard_run_and_guard_command(self):
        out = self.new_dir()
        run = out / "run"
        code, text, err = run_cli("run", "--fixtures", str(self.fixtures), "--output-dir", str(run),
                                  "--step", "fixture_contract", "--step", "reference_baseline", "--step", "score",
                                  "--guard", "--repeat")
        self.assertEqual(code, 0, err)
        self.assertIn("Cross-test guard: PASS", text)
        code, text, _ = run_cli("guard", "--run", str(run), "--fixtures", str(self.fixtures))
        self.assertEqual(code, 0)
        self.assertIn("determinism", text)
        code, text, _ = run_cli("guard", "--run", str(run), "--json")
        self.assertEqual(json.loads(text)["verdict"], "PASS")
        code, _, err = run_cli("run", "--fixtures", str(self.fixtures), "--output-dir", str(out / "r2"), "--repeat")
        self.assertEqual(code, 2)
        self.assertIn("--repeat needs --guard", err)

    def test_source_has_no_network_or_subprocess(self):
        source = Path(gd.__file__).read_text(encoding="utf-8")
        for word in ("import subprocess", "import socket", "import urllib", "import requests", "http.client"):
            self.assertNotIn(word, source)


if __name__ == "__main__":
    unittest.main()
