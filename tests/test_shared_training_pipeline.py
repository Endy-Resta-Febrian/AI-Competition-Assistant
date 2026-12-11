import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.shared_training import ComparisonError, build_report, run_stage13_report, write_split
from src.shared_training.cli import main
from tests.test_shared_training_comparison import Base


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class ReportTests(Base):
    def test_no_runs_and_no_comparable_runs(self):
        self.runs.mkdir()
        self.assertEqual(build_report(self.runs)["status"], "NO_RUNS")
        self.make("model_a", 1, 2, status="STOPPED")
        report = build_report(self.runs)
        self.assertEqual(report["status"], "NO_COMPARABLE_RUNS")
        self.assertEqual(report["runs"]["by_status"], {"STOPPED": 1})

    def test_needs_more_seeds_then_ready_then_final_test(self):
        self.make("model_a", 1, 2)
        self.make("model_b", 1, 12)
        report = build_report(self.runs)
        self.assertEqual(report["status"], "NEEDS_MORE_SEEDS")
        self.assertIn("repeat --run", report["next_steps"][0])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name) / "runs"
        for seed, errors in ((1, 2), (2, 3), (3, 4)):
            self.make("model_a", seed, errors)
        for seed, errors in ((1, 12), (2, 13), (3, 14)):
            self.make("model_b", seed, errors)
        report = build_report(self.runs)
        self.assertEqual(report["status"], "READY_FOR_FINAL_TEST")
        self.assertIn("ONCE", report["next_steps"][0])
        self.assertEqual(report["best"]["model_id"], "model_a")
        self.make("model_a", 4, 3, use_test=True)
        self.assertEqual(build_report(self.runs)["status"], "FINAL_TEST_DONE")

    def test_contract_problem(self):
        folder = self.make("model_a", 1, 2)
        spec_file = Path(folder) / "run_spec.json"
        data = json.loads(spec_file.read_text(encoding="utf-8"))
        data["spec"]["training"]["max_epochs"] = 99
        spec_file.write_text(json.dumps(data), encoding="utf-8")
        report = build_report(self.runs)
        self.assertEqual(report["status"], "PROBLEMS")
        self.assertIn("changed after the run was created", report["contract_problems"][0]["problem"])

    def test_split_report_is_tied_to_the_runs(self):
        raw = self.dir / "raw.csv"
        raw.write_text("id,label\n" + "".join(f"r{i},{i % 2}\n" for i in range(40)), encoding="utf-8")
        out = self.dir / "split"
        write_split(raw, out, "stratified", 3, id_column="id", label_column="label")
        self.make("model_a", 1, 2, manifest=out / "split_manifest.csv")
        report = build_report(self.runs, split_report=out / "split_report.json")
        self.assertTrue(report["split"]["leakage_ok"])
        self.assertTrue(report["split"]["runs_use_this_manifest"])
        self.assertEqual(report["status"], "NEEDS_MORE_SEEDS")
        self.make("model_b", 1, 5)
        mismatch = build_report(self.runs, split_report=out / "split_report.json")
        self.assertEqual(mismatch["status"], "PROBLEMS")
        self.assertIn("split manifest", mismatch["contract_problems"][0]["problem"])
        with self.assertRaises(ComparisonError):
            build_report(self.runs, split_report=raw)

    def test_files_and_cli(self):
        for seed, errors in ((1, 2), (2, 3), (3, 4)):
            self.make("model_a", seed, errors)
        out = self.dir / "report"
        report = run_stage13_report(self.runs, out)
        self.assertEqual(report["files"], ["best_run.json", "comparison.json", "comparison.md",
                                           "comparison_evidence.csv", "stage13_report.json", "stage13_summary.md"])
        stored = json.loads((out / "stage13_report.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["schema"], "aica-stage13-report/1")
        self.assertNotIn(b"\r", (out / "stage13_summary.md").read_bytes())
        self.assertIn("Status: **READY_FOR_FINAL_TEST**", (out / "stage13_summary.md").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ComparisonError, "new or empty"):
            run_stage13_report(self.runs, out)
        code, text, _ = cli("report", "--runs-root", str(self.runs), "--output-dir", str(self.dir / "r2"))
        self.assertEqual(code, 0, text)
        self.assertIn("READY_FOR_FINAL_TEST", text)
        empty = self.dir / "none"
        empty.mkdir()
        code, text, _ = cli("report", "--runs-root", str(empty), "--output-dir", str(self.dir / "r3"))
        self.assertEqual(code, 2)
        self.assertIn("NO_RUNS", text)


if __name__ == "__main__":
    unittest.main()
