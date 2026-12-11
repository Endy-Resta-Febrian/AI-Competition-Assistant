import contextlib
import io
import json
import os
import unittest
from pathlib import Path

from src.prediction_submission import (
    build_report,
    build_submission_file,
    create_blend,
    record_event,
    record_prepared,
    render_summary,
    run_stage14_report,
    validate_submission,
)
from src.prediction_submission.cli import main
from src.prediction_submission.pipeline import ReportError, find_predictions
from tests.test_prediction_submission_ledger import BlendBase


class ReportTests(BlendBase):
    def report(self, ledger=None):
        return build_report(self.dir / "preds", ledger)

    def test_status_follows_the_work(self):
        with self.assertRaises(ReportError):
            build_report(self.dir / "nope")
        empty = self.dir / "empty"
        empty.mkdir()
        self.assertEqual(build_report(empty)["status"], "NO_PREDICTIONS")
        self.assertIn("from-source", build_report(empty)["next_steps"][0])
        self.assertEqual(self.report()["status"], "NEEDS_SUBMISSION")
        self.assertIn("map-propose", self.report()["next_steps"][0])
        planned = Path(self.new_prediction(name="later")["folder"])
        self.assertEqual(len(find_predictions(self.dir / "preds")), 2)
        self.assertEqual(self.report()["predictions"]["by_status"], {"COMPLETED": 1, "PLANNED": 1})
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        report = self.report()
        self.assertEqual(report["status"], "NEEDS_VALIDATION")
        self.assertEqual(report["submissions"][0]["state"], "NOT_VALIDATED")
        validate_submission(directory, self.dir)
        report = self.report()
        self.assertEqual((report["status"], report["submissions"][0]["state"]), ("READY_TO_SUBMIT", "READY"))
        self.assertIn("ledger-add", report["next_steps"][0])
        ledger = self.dir / "ledger" / "ledger.jsonl"
        sha = record_prepared(ledger, directory, self.dir)["submission_sha256"]
        report = self.report(ledger)
        self.assertEqual(report["status"], "READY_TO_SUBMIT")
        self.assertIn("hand", report["next_steps"][0])
        record_event(ledger, sha, "submitted")
        self.assertEqual(self.report(ledger)["status"], "WAITING_FOR_SCORE")
        record_event(ledger, sha, "scored", public_score=0.2, metric="f1")
        report = self.report(ledger)
        self.assertEqual(report["status"], "SCORED")
        self.assertEqual(report["counts"]["scored"], 1)
        gap = report["public_vs_validation"][0]
        self.assertEqual(gap["metric"], "f1")
        self.assertTrue(gap["large"])
        text = render_summary(report)
        self.assertIn("Status: **SCORED**", text)
        self.assertIn("large gap", text)
        self.assertNotEqual(planned.name, "")

    def test_problems_come_first(self):
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        validate_submission(directory, self.dir)
        (directory / "sample_submission.csv").write_text("id,Survived\n", encoding="utf-8")
        report = self.report()
        self.assertEqual(report["status"], "PROBLEMS")
        self.assertEqual(report["submissions"][0]["state"], "CHANGED")
        self.assertIn("changed after it was recorded", report["next_steps"][0])
        (self.folder / "test_predictions.csv").write_bytes(b"id,y_pred\n")
        self.assertTrue(any("changed after it was recorded" in p["problem"] for p in self.report()["contract_problems"]))

    def test_a_broken_ledger_is_a_problem(self):
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        validate_submission(directory, self.dir)
        ledger = self.dir / "ledger.jsonl"
        record_prepared(ledger, directory, self.dir)
        ledger.write_bytes(ledger.read_bytes().replace(b"prepared", b"submitted"))
        report = self.report(ledger)
        self.assertEqual(report["status"], "PROBLEMS")
        self.assertFalse(report["ledger"]["ok"])
        self.assertIn("CHAIN BROKEN", render_summary(report))

    def test_blends_and_determinism_are_listed(self):
        from src.prediction_submission import check_determinism
        from tests.test_prediction_submission_inference import good_loader
        other = self.second()
        create_blend([self.folder, other], "blend1", self.dir / "preds", base_dir=self.dir)
        check_determinism(other, good_loader, sample=4, base_dir=self.dir)
        report = self.report()
        self.assertEqual([b["ok"] for b in report["blends"]], [True])
        self.assertEqual(report["blends"][0]["method"], "equal")
        self.assertEqual(report["determinism"][0]["status"], "IDENTICAL")
        self.assertIn("Blends:", render_summary(report))
        self.assertIn("Determinism:", render_summary(report))
        (other / "test_predictions.csv").write_bytes(b"x")
        self.assertEqual(self.report()["status"], "PROBLEMS")

    def test_writing_the_report(self):
        out = self.dir / "report"
        report = run_stage14_report(self.dir / "preds", out)
        self.assertEqual(report["files"], ["stage14_report.json", "stage14_summary.md"])
        data = json.loads((out / "stage14_report.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "aica-stage14-report/1")
        self.assertNotIn(b"\r", (out / "stage14_summary.md").read_bytes())
        with self.assertRaises(ReportError):
            run_stage14_report(self.dir / "preds", out)

    def test_cli(self):
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["report", "--predictions-root", str(self.dir / "preds"), "--output-dir", "rep"])
                again = main(["report", "--predictions-root", str(self.dir / "preds"), "--output-dir", "rep"])
        finally:
            os.chdir(cwd)
        self.assertEqual((code, again), (0, 2))
        self.assertIn("status: NEEDS_SUBMISSION", out.getvalue())
        self.assertIn("must be new or empty", err.getvalue())


if __name__ == "__main__":
    unittest.main()
