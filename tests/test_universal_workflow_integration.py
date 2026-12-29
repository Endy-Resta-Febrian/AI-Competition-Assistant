from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.competition.spec import CompetitionSpec, DatasetMapping
from src.competition.universal_workflow import UniversalCompetitionWorkflow
from src.competition.workflow_contracts import WorkflowStatus
from src.submission.engine import SubmissionEngine


class TestUniversalWorkflowIntegration(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.n_train = 400
        self.n_test = 40

        rng = np.random.default_rng(42)

        signal = np.linspace(0.01, 0.99, self.n_train)
        regions = np.array(["north", "south", "east", "west"])

        train_features = pd.DataFrame({
            "signal": signal,
            "region": regions[
                np.arange(self.n_train) % len(regions)
            ],
        })

        test_signal = np.linspace(1.01, 1.10, self.n_test)

        test_features = pd.DataFrame({
            "signal": test_signal,
            "region": regions[
                np.arange(self.n_test) % len(regions)
            ],
        })

        self.train_ids = np.arange(1001, 1001 + self.n_train)
        self.test_ids = np.arange(5001, 5001 + self.n_test)

        self.test_features = test_features

        self.train_path = self.root / "train.csv"
        self.test_path = self.root / "test.csv"
        self.submission_path = self.root / "sample_submission.csv"

        self.regression_train = train_features.copy()
        self.regression_train["record_id"] = self.train_ids
        self.regression_train["target"] = (
            10.0 * signal
            + np.sin(signal * 8.0)
            + rng.normal(0, 0.03, self.n_train)
        )

        self.classification_train = train_features.copy()
        self.classification_train["record_id"] = self.train_ids

        classification_noise = rng.normal(
            0, 0.12, self.n_train
        )

        self.classification_train["target"] = (
            signal + classification_noise > 0.5
        ).astype(int)

        test_dataframe = test_features.copy()
        test_dataframe["record_id"] = self.test_ids

        self.test_dataframe = test_dataframe

    def tearDown(self):
        self.temp.cleanup()

    def _make_spec(self, task_type):
        if task_type == "regression":
            prediction_column = "prediction"
            metric = "rmse"
            direction = "minimize"
            audit_fraction = None
            metadata = {}
        elif task_type == "classification":
            prediction_column = "prediction"
            metric = "normalized_recall_at_k"
            direction = "maximize"
            audit_fraction = 0.05
            metadata = {
                "positive_label": 1,
            }
        else:
            raise ValueError(task_type)

        mapping = DatasetMapping(
            train_path=str(self.train_path),
            test_path=str(self.test_path),
            sample_submission_path=str(self.submission_path),
            id_column="record_id",
            target_column="target",
            feature_columns=["signal", "region"],
            categorical_columns=["region"],
            numerical_columns=["signal"],
            excluded_columns=[],
        )

        return CompetitionSpec(
            name=f"Synthetic {task_type} Competition",
            task_type=task_type,
            target_column="target",
            id_column="record_id",
            evaluation_metric=metric,
            metric_direction=direction,
            audit_fraction=audit_fraction,
            prediction_column=prediction_column,
            dataset=mapping,
            metadata=metadata,
        )

    def _run_workflow(self, task_type):
        if task_type == "regression":
            training_data = self.regression_train
        else:
            training_data = self.classification_train

        training_data.to_csv(self.train_path, index=False)
        self.test_dataframe.to_csv(self.test_path, index=False)

        pd.DataFrame({
            "record_id": self.test_ids,
            "prediction": np.zeros(self.n_test),
        }).to_csv(self.submission_path, index=False)

        spec = self._make_spec(task_type)

        workflow = UniversalCompetitionWorkflow(
            spec_path="synthetic-spec.json",
            spec_loader=lambda _path: spec,
            run_id_factory=lambda: f"synthetic-{task_type}",
            submission_engine=SubmissionEngine(
                output_dir=self.root / f"outputs_{task_type}"
            ),
        )

        return workflow.run()

    def _assert_submission_created(self, result):
        self.assertIsNotNone(result.submission_path)

        output_path = Path(result.submission_path)
        self.assertTrue(output_path.is_file())

        generated = pd.read_csv(output_path)

        self.assertEqual(
            generated.columns.tolist(),
            ["record_id", "prediction"],
        )
        self.assertEqual(
            generated["record_id"].tolist(),
            self.test_ids.tolist(),
        )
        self.assertEqual(len(generated), self.n_test)

        values = generated["prediction"].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(values).all())

        if result.task_type == "classification":
            self.assertTrue((values >= 0).all())
            self.assertTrue((values <= 1).all())

        self.assertEqual(
            result.artifacts["submission_rows"],
            self.n_test,
        )

    def test_regression_runs_end_to_end(self):
        result = self._run_workflow("regression")

        self.assertEqual(
            result.status,
            WorkflowStatus.COMPLETED,
            msg=str(result.errors),
        )

        self._assert_submission_created(result)
        self.assertEqual(result.task_type, "regression")
        self.assertIsNotNone(result.readiness_certificate)
        self.assertIsNotNone(result.training_result)
        self.assertIsNotNone(result.comparison_result)
        self.assertIsNotNone(result.selection_result)
        self.assertIsNotNone(result.final_evaluation_result)
        self.assertIsNotNone(result.final_model)

        self.assertEqual(
            result.selection_result.selection_metric,
            "rmse",
        )

        self.assertIsInstance(result.predictions, pd.Series)
        self.assertEqual(len(result.predictions), self.n_test)
        self.assertTrue(np.isfinite(result.predictions).all())

    def _run_reviewed_claims(self, reviewed_findings):
        """Duplicate rows, a constant column and a numeric ordinal column."""
        train = self.classification_train.copy()
        train["severity"] = np.arange(self.n_train) % 4
        train["constant"] = 0
        copies = train.iloc[:20].copy()
        copies["record_id"] = np.arange(9001, 9021)
        train = pd.concat([train, copies], ignore_index=True)
        train.to_csv(self.train_path, index=False)

        test = self.test_dataframe.copy()
        test["severity"] = np.arange(self.n_test) % 4
        test["constant"] = 0
        test.to_csv(self.test_path, index=False)

        pd.DataFrame({
            "record_id": self.test_ids,
            "prediction": np.zeros(self.n_test),
        }).to_csv(self.submission_path, index=False)

        spec = self._make_spec("classification")
        spec.dataset.feature_columns = []
        spec.dataset.categorical_columns = []
        spec.dataset.numerical_columns = []
        spec.dataset.excluded_columns = ["constant"]
        spec.metadata["feature_roles"] = {
            "categorical": ["region"],
            "ordinal": ["severity"],
            "numerical": ["signal"],
        }
        spec.metadata["reviewed_findings"] = reviewed_findings

        return UniversalCompetitionWorkflow(
            spec_path="synthetic-spec.json",
            spec_loader=lambda _path: spec,
            run_id_factory=lambda: "synthetic-reviewed",
            submission_engine=SubmissionEngine(
                output_dir=self.root / "outputs_reviewed"
            ),
        ).run()

    def test_reviewed_findings_and_numeric_ordinal_complete(self):
        result = self._run_reviewed_claims({
            "duplicate_rows": "Separate claims can share one profile.",
        })

        self.assertEqual(
            result.status,
            WorkflowStatus.COMPLETED,
            msg=str(result.errors),
        )
        self._assert_submission_created(result)

    def test_duplicates_without_review_are_reported(self):
        result = self._run_reviewed_claims({})

        self.assertEqual(
            result.status, WorkflowStatus.COMPLETED, msg=str(result.errors)
        )
        self.assertIn("duplicate_rows: 20 baris", " ".join(result.warnings))

    def test_binary_classification_runs_end_to_end(self):
        result = self._run_workflow("classification")

        self.assertEqual(
            result.status,
            WorkflowStatus.COMPLETED,
            msg=str(result.errors),
        )

        self._assert_submission_created(result)
        self.assertEqual(result.task_type, "classification")
        self.assertIsNotNone(result.readiness_certificate)
        self.assertIsNotNone(result.training_result)
        self.assertIsNotNone(result.comparison_result)
        self.assertIsNotNone(result.selection_result)
        self.assertIsNotNone(result.final_evaluation_result)
        self.assertIsNotNone(result.final_model)

        self.assertEqual(
            result.selection_result.selection_metric,
            "normalized_recall_at_k",
        )

        self.assertIsInstance(result.predictions, pd.Series)
        self.assertEqual(len(result.predictions), self.n_test)

        probabilities = result.predictions.to_numpy(dtype=float)

        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())


if __name__ == "__main__":
    unittest.main()
