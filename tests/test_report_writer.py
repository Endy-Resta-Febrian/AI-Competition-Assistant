import json
import tempfile
import unittest
from pathlib import Path

from src.technical_evaluation.result import TechnicalEvaluationResult
from src.technical_evaluation.report_writer import ReportWriter


class TestReportWriter(unittest.TestCase):

    def setUp(self):
        self.result = TechnicalEvaluationResult.from_checks(
            competition_name="Test Competition",
            checks={
                "dataset_integrity": {
                    "status": "PASS",
                    "issues": [],
                },
                "feature_validation": {
                    "status": "WARNING",
                    "issues": [{
                        "level": "WARNING",
                        "message": "Constant feature detected.",
                    }],
                },
                "submission_validation": {
                    "status": "NOT_CHECKED",
                    "issues": [
                        "Submission was not provided."
                    ],
                },
            },
        )

    def test_to_dict_contains_expected_sections(self):
        writer = ReportWriter()
        report = writer.to_dict(self.result)

        self.assertEqual(
            set(report),
            {
                "competition_name",
                "overall_status",
                "generated_at",
                "summary",
                "checks",
                "issues",
            },
        )

    def test_to_json_is_valid_json(self):
        writer = ReportWriter()
        payload = writer.to_json(self.result)

        report = json.loads(payload)

        self.assertEqual(
            report["competition_name"],
            "Test Competition",
        )

    def test_report_preserves_overall_status(self):
        writer = ReportWriter()
        report = writer.to_dict(self.result)

        self.assertEqual(report["overall_status"], "WARNING")

    def test_report_preserves_all_checks(self):
        writer = ReportWriter()
        report = writer.to_dict(self.result)

        self.assertEqual(len(report["checks"]), 3)
        self.assertIn("dataset_integrity", report["checks"])

    def test_report_preserves_string_and_dict_issues(self):
        writer = ReportWriter()
        report = writer.to_dict(self.result)

        self.assertEqual(len(report["issues"]), 2)
        self.assertTrue(
            any(
                issue["message"] == "Submission was not provided."
                for issue in report["issues"]
            )
        )

    def test_write_creates_json_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = ReportWriter(temp_dir)

            path = writer.write(
                self.result,
                filename="test_report.json",
            )

            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".json")

            with path.open(encoding="utf-8") as file:
                report = json.load(file)

            self.assertEqual(
                report["competition_name"],
                "Test Competition",
            )

    def test_write_generates_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = ReportWriter(temp_dir)
            path = writer.write(self.result)

            self.assertTrue(path.exists())
            self.assertTrue(
                path.name.startswith("test_competition_")
            )

    def test_summary_matches_report_checks(self):
        writer = ReportWriter()
        report = writer.to_dict(self.result)

        self.assertEqual(
            report["summary"]["overall_status"],
            report["overall_status"],
        )
        self.assertEqual(
            report["summary"]["total_checks"],
            len(report["checks"]),
        )
        self.assertEqual(
            report["summary"]["status_counts"]["PASS"],
            1,
        )
        self.assertEqual(
            report["summary"]["status_counts"]["WARNING"],
            1,
        )
        self.assertEqual(
            report["summary"]["status_counts"]["NOT_CHECKED"],
            1,
        )

    def test_empty_checks_report_not_checked(self):
        result = TechnicalEvaluationResult.from_checks(
            competition_name="Empty Audit",
            checks={},
        )

        report = ReportWriter().to_dict(result)

        self.assertEqual(report["overall_status"], "NOT_CHECKED")
        self.assertEqual(
            report["summary"]["overall_status"],
            "NOT_CHECKED",
        )
        self.assertEqual(report["summary"]["total_checks"], 0)

    def test_to_json_rejects_non_finite_numbers(self):
        result = TechnicalEvaluationResult.from_checks(
            competition_name="Invalid Numeric Report",
            checks={
                "numeric_check": {
                    "status": "PASS",
                    "issues": [],
                    "value": float("nan"),
                },
            },
        )

        with self.assertRaises(ValueError):
            ReportWriter().to_json(result)

    def test_rejects_unsafe_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = ReportWriter(temp_dir)

            with self.assertRaises(ValueError):
                writer.write(
                    self.result,
                    filename="../outside.json",
                )


if __name__ == "__main__":
    unittest.main()
