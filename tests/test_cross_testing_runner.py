"""Phase 17.2: scenario runner.

The tests never change the current folder and remove their temp folders
with ignore_errors, so Windows can always clean up.
"""

import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import fixtures as fx
from src.cross_testing import runner as rn
from src.cross_testing.cli import main

SCENARIOS = ["tab-binary-missing", "tab-regression-basic", "text-multiclass-unicode", "audio-binary-tones"]
OWN = [("fixture_contract", rn.step_fixture_contract), ("reference_baseline", rn.step_reference_baseline),
       ("score", rn.step_score)]


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def listing(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*"))


class RunnerBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p172_")
        cls.fixtures = Path(cls._tmp) / "fixtures"
        fx.make_fixtures(cls.fixtures, SCENARIOS)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def new_dir(self):
        path = tempfile.mkdtemp(prefix="aica_p172_")
        self.addCleanup(shutil.rmtree, path, True)
        return Path(path)


class ScoreTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(rn.score_predictions("accuracy", ["a", "b", "a", "a"], ["a", "a", "a", "a"]), 0.75)
        self.assertAlmostEqual(rn.score_predictions("f1", ["1", "0", "1", "1"], ["1", "1", "0", "1"], positive="1"), 2 / 3)
        self.assertEqual(rn.score_predictions("f1", ["1", "0"], ["0", "0"], positive="1"), 0.0)
        self.assertAlmostEqual(rn.score_predictions("f1_macro", ["a", "b"], ["a", "a"]), (2 / 3 + 0) / 2)
        self.assertAlmostEqual(rn.score_predictions("rmse", ["1", "3"], ["2", "2"]), 1.0)
        self.assertAlmostEqual(rn.score_predictions("mae", ["1", "4"], ["2", "2"]), 1.5)
        self.assertAlmostEqual(rn.score_predictions("r2", ["1", "3"], ["2", "2"]), 0.0)
        with self.assertRaises(ValueError):
            rn.score_predictions("accuracy", ["a"], [])
        with self.assertRaises(rn.StepSkip):
            rn.score_predictions("roc_auc", ["1"], ["1"])


class RunnerLogicTests(RunnerBase):
    def test_statuses_dependencies_and_errors(self):
        path_text = str(self.fixtures / "x.csv")

        def ok(ctx):
            return rn.PASS, f"read {path_text}", {"where": path_text}

        def broken(ctx):
            raise RuntimeError("stage broke")

        def missing(ctx):
            raise ImportError("no module", name="some_optional_package")

        steps = [("fixture_contract", ok), ("reference_baseline", broken), ("modality_profile", missing),
                 ("score", ok)]
        record = rn.run_scenarios(self.fixtures, self.new_dir() / "run", ["tab-binary-missing"], steps=steps)
        got = {s["step"]: s for s in record["scenarios"][0]["steps"]}
        self.assertEqual(got["fixture_contract"]["status"], "PASS")
        self.assertIn("<fixtures>", got["fixture_contract"]["detail"])
        self.assertNotIn(str(self.fixtures), json.dumps(record))
        self.assertEqual(got["reference_baseline"]["status"], "FAIL")
        self.assertIn("RuntimeError: stage broke", got["reference_baseline"]["detail"])
        self.assertEqual(got["modality_profile"]["status"], "SKIP")
        self.assertIn("some_optional_package", got["modality_profile"]["detail"])
        self.assertEqual(got["score"]["status"], "SKIP")
        self.assertIn("needs reference_baseline", got["score"]["detail"])
        self.assertEqual(record["verdict"], "FAIL")
        self.assertEqual(record["totals"], {"PASS": 1, "FAIL": 1, "SKIP": 2})

    def test_refusals_leave_nothing(self):
        out = self.new_dir()
        (out / "taken").mkdir()
        with self.assertRaises(rn.RunError):
            rn.run_scenarios(self.fixtures, out / "taken", steps=OWN)
        with self.assertRaises(rn.RunError):
            rn.run_scenarios(self.fixtures, out / "a", ["image-multiclass-shapes"], steps=OWN)
        with self.assertRaises(rn.RunError):
            rn.run_scenarios(self.fixtures, out / "b", step_names=["nope"], steps=OWN)
        self.assertEqual(listing(out), ["taken"])

    def test_tampered_fixtures_are_refused(self):
        copy = self.new_dir() / "fx"
        shutil.copytree(self.fixtures, copy)
        (copy / "tab-binary-missing" / "test.csv").write_text("id\nx\n", encoding="utf-8")
        with self.assertRaises(rn.RunError):
            rn.run_scenarios(copy, copy.parent / "run", steps=OWN)
        self.assertFalse((copy.parent / "run").exists())

    def test_crash_removes_partial_folder(self):
        out = self.new_dir()

        def stop(sid, result):
            raise RuntimeError("stop")

        with self.assertRaises(RuntimeError):
            rn.run_scenarios(self.fixtures, out / "run", steps=OWN, progress=stop)
        self.assertEqual(listing(out), [])


class OwnStepsTests(RunnerBase):
    def test_contract_baseline_and_score(self):
        run = self.new_dir() / "run"
        record = rn.run_scenarios(self.fixtures, run, steps=OWN)
        self.assertEqual(record["verdict"], "PASS", rn.render_run(record))
        self.assertEqual([s["id"] for s in record["scenarios"]], SCENARIOS)
        for scenario in record["scenarios"]:
            score = scenario["steps"][-1]["observations"]
            self.assertEqual(score["metric"], scenario["metric"])
            self.assertIsInstance(score["value"], float)
        with open(run / "tab-regression-basic" / "submission.csv", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["id", "price"])
        self.assertEqual(len({r[1] for r in rows[1:]}), 1)
        with open(run / rn.RESULTS_FILE, encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), len(SCENARIOS) * len(OWN))

    def test_same_fixtures_same_result_and_tamper_detected(self):
        a = rn.run_scenarios(self.fixtures, self.new_dir() / "a", steps=OWN)
        run_b = self.new_dir() / "b"
        b = rn.run_scenarios(self.fixtures, run_b, steps=OWN)
        self.assertEqual(a["result_sha256"], b["result_sha256"])
        self.assertEqual(rn.read_run(run_b)["result_sha256"], b["result_sha256"])
        data = json.loads((run_b / rn.RUN_FILE).read_text(encoding="utf-8"))
        data["scenarios"][0]["steps"][0]["status"] = "FAIL"
        (run_b / rn.RUN_FILE).write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(rn.RunError):
            rn.read_run(run_b)


class FullRunTests(RunnerBase):
    """The real stages on four scenarios. A stage FAIL here is a finding, so only
    the runner's own steps must pass; every step must end PASS, FAIL or SKIP."""

    def test_full_run_writes_only_into_the_run_folder(self):
        before = listing(self.fixtures)
        out = self.new_dir()
        run = out / "run"
        code, text, err = run_cli("run", "--fixtures", str(self.fixtures), "--output-dir", str(run))
        self.assertIn(code, (0, 3), err)
        record = rn.read_run(run)
        self.assertEqual(record["steps"], list(rn.STEP_NAMES))
        for scenario in record["scenarios"]:
            got = {s["step"]: s["status"] for s in scenario["steps"]}
            self.assertEqual(set(got), set(rn.STEP_NAMES))
            self.assertTrue(set(got.values()) <= {"PASS", "FAIL", "SKIP"})
            for own in ("fixture_contract", "reference_baseline", "score"):
                self.assertEqual(got[own], "PASS", scenario)
        self.assertEqual(listing(self.fixtures), before)
        self.assertEqual(fx.check_fixtures(self.fixtures)["verdict"], "PASS")
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["run"])
        self.assertNotIn(str(self.fixtures), (run / rn.RUN_FILE).read_text(encoding="utf-8"))
        code, text, _ = run_cli("results", "--run", str(run))
        self.assertIn(code, (0, 3))
        self.assertIn("tab-binary-missing", text)


if __name__ == "__main__":
    unittest.main()
