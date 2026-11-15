import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.technical_evaluation.engine import TechnicalEvaluationEngine
from src.technical_evaluation.report_writer import ReportWriter


class TestTechnicalEvaluationIntegration(unittest.TestCase):

    def test_engine_to_json_report(self):
        train_df = pd.DataFrame({
            "claim_id": range(1, 21),
            "umur": [25, 30, 35, 40, 45] * 4,
            "biaya": [100, 120, 140, 160, 180] * 4,
            "label": [0, 1] * 10,
        })

        test_df = pd.DataFrame({
            "claim_id": range(21, 26),
            "umur": [28, 33, 38, 43, 48],
            "biaya": [110, 130, 150, 170, 190],
        })

        engine = TechnicalEvaluationEngine()

        result = engine.evaluate(
            competition_name="Integration Test",
            train_df=train_df,
            test_df=test_df,
            feature_columns=["umur", "biaya"],
            id_column="claim_id",
            target_column="label",
            task_type="classification",
            metric_name="F1 Score",
            prediction_type="class_label",
            numerical_columns=["umur", "biaya"],
            categorical_columns=[],
            ordinal_columns=[],
            excluded_columns=[],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            writer = ReportWriter(temp_dir)

            report_path = writer.write(
                result,
                filename="integration_report.json",
            )

            self.assertTrue(report_path.exists())

            with report_path.open(encoding="utf-8") as file:
                report = json.load(file)

            self.assertEqual(
                report["competition_name"],
                "Integration Test",
            )

            self.assertIn(
                report["overall_status"],
                {"PASS", "WARNING", "FAIL", "NOT_CHECKED"},
            )

            self.assertIn("summary", report)
            self.assertIn("checks", report)
            self.assertIn("issues", report)

            expected_checks = {
                "dataset_integrity",
                "feature_validation",
            "schema_profiling",
                "leakage_detection",
                "metric_detection",
                "metric_compatibility",
                "constraint_validation",
                "submission_validation",
            }

            self.assertEqual(
                set(report["checks"]),
                expected_checks,
            )


if __name__ == "__main__":
    unittest.main()
