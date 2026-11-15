import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.technical_evaluation.workflow import (
    TechnicalEvaluationWorkflow,
)


class TestTechnicalEvaluationWorkflow(unittest.TestCase):

    def _create_spec(self, root, invalid_test=False):
        root = Path(root)

        train_path = root / "train.csv"
        test_path = root / "test.csv"
        sample_path = root / "sample_submission.csv"
        spec_path = root / "competition.json"

        pd.DataFrame({
            "claim_id": [1, 2, 3, 4, 5, 6],
            "feature": [10, 20, 30, 40, 50, 60],
            "label": [0, 1, 0, 1, 0, 1],
        }).to_csv(train_path, index=False)

        test_data = {"claim_id": [7, 8]}
        if not invalid_test:
            test_data["feature"] = [70, 80]

        pd.DataFrame(test_data).to_csv(test_path, index=False)

        pd.DataFrame({
            "claim_id": [7, 8],
            "prediction": [0.0, 0.0],
        }).to_csv(sample_path, index=False)

        spec = {
            "name": "Synthetic Classification Competition",
            "task_type": "classification",
            "target_column": "label",
            "id_column": "claim_id",
            "constraints": [
                "Do not use test labels for training."
            ],
            "dataset": {
                "train_path": str(train_path),
                "test_path": str(test_path),
                "sample_submission_path": str(sample_path),
                "id_column": "claim_id",
                "target_column": "label",
                "feature_columns": ["feature"],
                "numerical_columns": ["feature"],
            },
            "issues": [{
                "category": "label_definition_review",
                "message": "Confirm the official target definition.",
                "severity": "warning",
                "source": "Synthetic test specification",
                "resolution_required": True,
            }],
            "metadata": {},
        }

        spec_path.write_text(
            json.dumps(spec, indent=2),
            encoding="utf-8",
        )

        return spec_path

    def test_creates_report_and_preserves_competition_issues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec_path = self._create_spec(root)

            output_dir = root / "reports"

            workflow = TechnicalEvaluationWorkflow(
                spec_path,
                output_dir=output_dir,
            )
            result = workflow.run()

            self.assertTrue(result.report_path.is_file())
            self.assertEqual(
                result.evaluation_result.checks[
                    "competition_issues"
                ]["status"],
                "WARNING",
            )

            declared = result.evaluation_result.checks[
                "declared_constraints"
            ]
            self.assertEqual(declared["status"], "NOT_CHECKED")
            self.assertIn(
                "Do not use test labels for training.",
                declared["items"],
            )

            report = json.loads(
                result.report_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                report["competition_name"],
                "Synthetic Classification Competition",
            )
            self.assertIn("competition_issues", report["checks"])
            self.assertIn("dataset_mapping", report["checks"])

    def test_stops_when_dataset_mapping_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec_path = self._create_spec(
                root,
                invalid_test=True,
            )

            output_dir = root / "reports"

            workflow = TechnicalEvaluationWorkflow(
                spec_path,
                output_dir=output_dir,
            )

            with self.assertRaisesRegex(
                ValueError,
                "Dataset mapping failed",
            ):
                workflow.run()

            self.assertFalse(output_dir.exists())


    def test_passes_metric_variant_and_evaluator_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec_path = self._create_spec(root)

            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            spec["evaluation_metric"] = "log_loss"
            spec["metadata"] = {
                "technical_evaluation": {
                    "task_variant": "binary",
                    "evaluator_input_contract": (
                        "binary_probability_vector"
                    ),
                },
                "submission": {
                    "prediction_type": "probability",
                },
            }
            spec_path.write_text(
                json.dumps(spec, indent=2),
                encoding="utf-8",
            )

            workflow = TechnicalEvaluationWorkflow(
                spec_path,
                output_dir=root / "reports",
            )
            result = workflow.run()

            detection = result.evaluation_result.checks[
                "metric_detection"
            ]
            compatibility = result.evaluation_result.checks[
                "metric_compatibility"
            ]

            self.assertEqual(detection["status"], "PASS")
            self.assertEqual(detection["task_variant"], "binary")
            self.assertEqual(
                detection["evaluator_name"],
                "binary_classification",
            )
            self.assertEqual(compatibility["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
