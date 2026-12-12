"""Phase 17.4: result matrix, run comparison and report.

Run records are built in memory or by the runner's own cheap steps only,
and every temp folder is removed with ignore_errors (Windows-safe).
"""

import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx
from src.cross_testing import matrix as mx
from src.cross_testing import runner as rn
from src.cross_testing.cli import main

SCENARIOS = ["tab-binary-basic", "tab-regression-basic", "text-binary-sentiment"]
OWN = [("fixture_contract", rn.step_fixture_contract), ("reference_baseline", rn.step_reference_baseline),
       ("score", rn.step_score)]


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class MatrixBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p174_")
        cls.fixtures = Path(cls._tmp) / "fixtures"
        fx.make_fixtures(cls.fixtures, SCENARIOS)
        cls.run_a = Path(cls._tmp) / "run_a"
        cls.record = rn.run_scenarios(cls.fixtures, cls.run_a, steps=OWN)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def new_dir(self):
        path = tempfile.mkdtemp(prefix="aica_p174_")
        self.addCleanup(shutil.rmtree, path, True)
        return Path(path)

    def changed(self, edit):
        record = copy.deepcopy(self.record)
        edit(record)
        record["result_sha256"] = rn._canonical(rn._result_core(record["scenarios"]))
        return record


class MatrixTests(MatrixBase):
    def test_cells_and_untested(self):
        matrix = mx.build_matrix(self.record)
        self.assertEqual(matrix["cells"]["tabular"]["binary_classification"], "PASS")
        self.assertEqual(matrix["cells"]["tabular"]["regression"], "PASS")
        self.assertEqual(matrix["cells"]["text"]["binary_classification"], "PASS")
        self.assertEqual(matrix["cells"]["text"]["multiclass_classification"], "untested")
        self.assertEqual(matrix["cells"]["image"]["binary_classification"], "-")
        self.assertIn("image-multiclass-shapes", matrix["untested_scenarios"])
        self.assertEqual(matrix["edge_cases"]["outliers"]["status"], "PASS")
        self.assertEqual(matrix["edge_cases"]["media_files"]["status"], "untested")
        self.assertEqual(matrix["edge_cases"]["string_labels"]["tested"], ["text-binary-sentiment"])

    def test_worst_status_wins(self):
        def edit(record):
            record["scenarios"][1]["steps"][1]["status"] = "FAIL"
            record["scenarios"][0]["steps"][2]["status"] = "SKIP"
        matrix = mx.build_matrix(self.changed(edit))
        self.assertEqual(matrix["cells"]["tabular"]["regression"], "FAIL")
        self.assertEqual(matrix["cells"]["tabular"]["binary_classification"], "SKIP")
        self.assertEqual(matrix["edge_cases"]["outliers"]["status"], "FAIL")
        self.assertIn("tabular", mx.render_matrix(matrix))


class CompareTests(MatrixBase):
    def test_same_run(self):
        result = mx.compare_runs(self.record, copy.deepcopy(self.record))
        self.assertEqual(result["verdict"], "SAME")
        self.assertTrue(result["same_result"])

    def test_status_regression_and_improvement(self):
        def worse(record):
            record["scenarios"][0]["steps"][1]["status"] = "FAIL"
        result = mx.compare_runs(self.record, self.changed(worse))
        self.assertEqual(result["verdict"], "REGRESSION")
        self.assertEqual(result["regressions"][0]["after"], "FAIL")
        back = mx.compare_runs(self.changed(worse), self.record)
        self.assertEqual(back["verdict"], "IMPROVED")
        self.assertEqual(back["regressions"], [])

    def test_score_direction_depends_on_metric(self):
        def move(record, factor):
            for s in record["scenarios"]:
                for st in s["steps"]:
                    if st["step"] == "score":
                        st["observations"]["value"] = round(st["observations"]["value"] * factor + 0.5, 6)
        up = mx.compare_runs(self.record, self.changed(lambda r: move(r, 1.0)))
        by = {c["scenario"]: c["direction"] for c in up["score_changes"]}
        self.assertEqual(by["tab-binary-basic"], "better")      # accuracy up
        self.assertEqual(by["tab-regression-basic"], "worse")   # rmse up
        self.assertEqual(up["verdict"], "REGRESSION")
        tiny = mx.compare_runs(self.record, self.changed(lambda r: [st["observations"].__setitem__(
            "value", st["observations"]["value"] + 1e-9) for s in r["scenarios"] for st in s["steps"] if st["step"] == "score"]))
        self.assertEqual(tiny["verdict"], "SAME")
        with self.assertRaises(mx.MatrixError):
            mx.compare_runs(self.record, self.record, tolerance=-1)

    def test_added_removed_and_other_fixtures(self):
        smaller = self.changed(lambda r: r["scenarios"].pop())
        result = mx.compare_runs(self.record, smaller)
        self.assertEqual(result["scenarios_removed"], ["text-binary-sentiment"])
        self.assertEqual(result["verdict"], "REGRESSION")
        grown = mx.compare_runs(smaller, self.record)
        self.assertEqual(grown["scenarios_added"], ["text-binary-sentiment"])
        self.assertEqual(grown["verdict"], "IMPROVED")
        other = self.changed(lambda r: r["fixtures"].update(fixtures_sha256="f" * 64))
        result = mx.compare_runs(self.record, other)
        self.assertEqual(result["verdict"], "DIFFERENT_FIXTURES")
        self.assertEqual(result["score_changes"], [])


class ReportTests(MatrixBase):
    def test_report_text_and_write_once(self):
        text = mx.render_report(self.record, self.record)
        for part in ("# Cross-dataset", "## Result matrix", "## Edge cases", "## Steps", "## Reference baseline scores",
                     "## Findings", "## Comparison with the earlier run", "Verdict: **SAME**"):
            self.assertIn(part, text)
        self.assertNotIn("\r", text)
        target = self.new_dir() / "sub" / "report.md"
        self.assertEqual(Path(mx.write_report(text, target)), target)
        self.assertEqual(target.read_text(encoding="utf-8"), text)
        with self.assertRaises(mx.MatrixError):
            mx.write_report(text, target)
        self.assertEqual(target.read_text(encoding="utf-8"), text)

    def test_findings_and_refusals(self):
        def edit(record):
            record["scenarios"][0]["steps"][1]["status"] = "FAIL"
            record["scenarios"][0]["steps"][1]["detail"] = "boom | with pipe"
        text = mx.render_report(self.changed(edit))
        self.assertIn("FAIL tab-binary-basic / reference_baseline: boom / with pipe", text)
        folder = self.new_dir()
        for bad in ("see C:\\Users\\x\\data", "key sk-" + "a" * 30, "in /home/user/x"):
            with self.assertRaises(mx.MatrixError):
                mx.write_report(bad, folder / "bad.md")
        self.assertEqual(list(folder.iterdir()), [])

    def test_blocked_checks_are_summarised(self):
        def edit(record):
            for s in record["scenarios"]:
                s["steps"].append({"step": "dataset_intelligence", "status": "PASS", "detail": "ok", "seconds": 0,
                                   "observations": {"blocked_checks": ["feature_schema", "duplicate_rows"]}})
        text = mx.render_report(self.changed(edit))
        self.assertIn("BLOCKED by `feature_schema` in 3 scenario(s)", text)


class CliTests(MatrixBase):
    def test_cli_matrix_compare_report(self):
        code, text, _ = run_cli("matrix", "--run", str(self.run_a))
        self.assertEqual(code, 0)
        self.assertIn("tabular", text)
        code, text, _ = run_cli("matrix", "--run", str(self.run_a), "--json")
        self.assertEqual(json.loads(text)["cells"]["tabular"]["regression"], "PASS")
        run_b = self.new_dir() / "run_b"
        rn.run_scenarios(self.fixtures, run_b, ["tab-binary-basic"], steps=OWN)
        code, text, _ = run_cli("compare", "--base", str(self.run_a), "--other", str(run_b))
        self.assertEqual(code, 3)
        self.assertIn("REGRESSION", text)
        code, text, _ = run_cli("compare", "--base", str(self.run_a), "--other", str(self.run_a), "--json")
        self.assertEqual((code, json.loads(text)["verdict"]), (0, "SAME"))
        out = self.new_dir() / "r.md"
        code, text, err = run_cli("report", "--run", str(self.run_a), "--output", str(out), "--base", str(run_b))
        self.assertEqual(code, 0, err)
        self.assertTrue(out.is_file())
        code, _, err = run_cli("report", "--run", str(self.run_a), "--output", str(out))
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)

    def test_edited_run_is_refused(self):
        run = self.new_dir() / "run"
        rn.run_scenarios(self.fixtures, run, ["tab-binary-basic"], steps=OWN)
        data = json.loads((run / rn.RUN_FILE).read_text(encoding="utf-8"))
        data["scenarios"][0]["steps"][0]["status"] = "FAIL"
        (run / rn.RUN_FILE).write_text(json.dumps(data), encoding="utf-8")
        code, _, err = run_cli("matrix", "--run", str(run))
        self.assertEqual(code, 2)
        self.assertIn("changed after the run", err)

    def test_catalog_constant_is_used(self):
        self.assertEqual(set(mx.build_matrix(self.record)["edge_cases"]), set(cat.EDGE_CASES))


if __name__ == "__main__":
    unittest.main()
