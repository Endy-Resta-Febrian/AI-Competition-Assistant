import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.competition.universal_workflow import (
    UniversalCompetitionWorkflow,
)
from src.competition.workflow_contracts import (
    CompetitionTaskAdapter,
    PreparedCompetitionData,
    WorkflowStatus,
)
from src.submission.engine import SubmissionEngine


class FakeRegressionAdapter(CompetitionTaskAdapter):

    def __init__(self, fail_prepare=False):
        self.fail_prepare = fail_prepare
        self.calls = []

        self.certificate = {
            "status": "READY",
            "ready": True,
            "target_column": "target",
            "task_type": "regression",
            "feature_columns": ["feature"],
        }

    @property
    def task_type(self):
        return "regression"

    def prepare(self, train_dataframe, spec, mapping):
        self.calls.append("prepare")

        if self.fail_prepare:
            raise ValueError(
                "Dataset readiness BLOCKED. Training is prohibited."
            )

        preprocessing_result = SimpleNamespace(
            readiness_certificate=self.certificate
        )

        return PreparedCompetitionData(
            preprocessing_result=preprocessing_result,
            readiness_certificate=self.certificate,
            feature_columns=["feature"],
            target_column="target",
            task_type="regression",
        )

    def train(self, prepared_data, spec):
        self.calls.append("train")
        return SimpleNamespace(models={"model_a": object()})

    def compare(self, training_result, prepared_data, spec):
        self.calls.append("compare")
        return SimpleNamespace(comparison_table=pd.DataFrame())

    def select_model(
        self, comparison_result, training_result, prepared_data, spec
    ):
        self.calls.append("select")
        return SimpleNamespace(
            selected_model_name="model_a",
            selection_metric="rmse",
        )

    def final_evaluate(
        self, selection_result, training_result, prepared_data, spec
    ):
        self.calls.append("final_evaluate")
        return SimpleNamespace(
            pipeline=object(),
            metrics={"rmse": 1.0},
        )

    def predict(self, final_evaluation_result, test_features, spec, mapping):
        self.calls.append("predict")
        return pd.Series(
            [10.0] * len(test_features),
            index=test_features.index,
            name="prediction",
        )


class FakeMapper:

    def __init__(self, spec, mapping):
        self.mapping = mapping

    def map(self):
        return self.mapping


class FakeRegistry:

    def __init__(self, adapter=None, error=None):
        self.adapter = adapter
        self.error = error

    def resolve(self, task_type):
        if self.error:
            raise self.error
        return self.adapter


class TestUniversalCompetitionWorkflow(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.train_path = self.root / "train.csv"
        self.test_path = self.root / "test.csv"
        self.sample_submission_path = (
            self.root / "sample_submission.csv"
        )

        pd.DataFrame({
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [2.0, 4.0, 6.0, 8.0],
        }).to_csv(self.train_path, index=False)

        pd.DataFrame({
            "record_id": [101, 102],
            "feature": [5.0, 6.0],
        }).to_csv(self.test_path, index=False)

        pd.DataFrame({
            "record_id": [101, 102],
            "prediction": [0.0, 0.0],
        }).to_csv(self.sample_submission_path, index=False)

        self.spec = SimpleNamespace(
            name="Example Competition",
            task_type="regression",
            target_column="target",
            id_column="record_id",
            prediction_column="prediction",
            evaluation_metric="rmse",
            issues=[],
            dataset=SimpleNamespace(
                train_path=str(self.train_path),
                test_path=str(self.test_path),
                sample_submission_path=str(
                    self.sample_submission_path
                ),
            ),
        )

        self.mapping = {
            "valid": True,
            "feature_columns": ["feature"],
            "checks": {
                "target_absent_from_test": True,
            },
            "errors": [],
            "warnings": [],
        }

        self.adapter = FakeRegressionAdapter()

    def tearDown(self):
        self.temp.cleanup()

    def make_workflow(self, mapping=None, adapter=None, spec=None, registry=None):
        selected_mapping = (
            self.mapping if mapping is None else mapping
        )

        selected_spec = self.spec if spec is None else spec
        selected_adapter = self.adapter if adapter is None else adapter

        def mapper_factory(_spec):
            return FakeMapper(_spec, selected_mapping)

        return UniversalCompetitionWorkflow(
            spec_path="unused.json",
            task_registry=(
                registry or FakeRegistry(adapter=selected_adapter)
            ),
            mapper_factory=mapper_factory,
            spec_loader=lambda _path: selected_spec,
            run_id_factory=lambda: "test-run-001",
            submission_engine=SubmissionEngine(
                output_dir=self.root / "outputs"
            ),
        )

    def test_runs_complete_pipeline_and_inference(self):
        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.COMPLETED)
        self.assertEqual(result.run_id, "test-run-001")
        self.assertEqual(result.competition_name, "Example Competition")
        self.assertEqual(result.task_type, "regression")
        self.assertIsNotNone(result.readiness_certificate)
        self.assertEqual(result.predictions.tolist(), [10.0, 10.0])
        self.assertEqual(
            self.adapter.calls,
            [
                "prepare",
                "train",
                "compare",
                "select",
                "final_evaluate",
                "predict",
            ],
        )
        self.assertIsNotNone(result.submission_path)
        self.assertTrue(Path(result.submission_path).is_file())
        self.assertEqual(result.artifacts["submission_rows"], 2)
        self.assertNotIn("submission_pending", result.artifacts)

        saved_submission = pd.read_csv(result.submission_path)
        self.assertEqual(
            saved_submission["record_id"].tolist(),
            [101, 102],
        )
        self.assertEqual(
            saved_submission["prediction"].tolist(),
            [10.0, 10.0],
        )

    def test_unresolved_competition_issue_blocks_before_mapping(self):
        self.spec.issues = [
            SimpleNamespace(
                message="Target semantics unresolved.",
                severity="warning",
                resolution_required=True,
            )
        ]

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])
        self.assertIn("require resolution", result.errors[0])

    def test_error_severity_issue_blocks(self):
        self.spec.issues = [
            SimpleNamespace(
                message="Competition rule conflict.",
                severity="error",
                resolution_required=False,
            )
        ]

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])

    def test_non_blocking_issue_is_preserved_as_warning(self):
        self.spec.issues = [
            SimpleNamespace(
                message="Optional information missing.",
                severity="warning",
                resolution_required=False,
            )
        ]

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.COMPLETED)
        self.assertTrue(
            any(
                "Optional information missing" in warning
                for warning in result.warnings
            )
        )

    def test_invalid_mapping_blocks_before_preparation(self):
        mapping = dict(self.mapping)
        mapping["valid"] = False
        mapping["errors"] = ["Train ID conflict."]

        result = self.make_workflow(mapping=mapping).run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])
        self.assertIn("Train ID conflict", result.errors[0])

    def test_target_present_in_test_blocks_workflow(self):
        mapping = dict(self.mapping)
        mapping["checks"] = {
            "target_absent_from_test": False,
        }

        result = self.make_workflow(mapping=mapping).run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])

    def test_missing_test_feature_blocks_workflow(self):
        pd.DataFrame({
            "record_id": [101, 102],
            "different_feature": [5.0, 6.0],
        }).to_csv(self.test_path, index=False)

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])

    def test_readiness_failure_blocks_before_training(self):
        adapter = FakeRegressionAdapter(fail_prepare=True)

        result = self.make_workflow(adapter=adapter).run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(adapter.calls, ["prepare"])
        self.assertIsNone(result.training_result)

    def test_unsupported_task_is_blocked(self):
        registry = FakeRegistry(
            error=ValueError("Unsupported competition task 'segmentation'.")
        )

        result = self.make_workflow(registry=registry).run()

        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertEqual(self.adapter.calls, [])

    def test_missing_training_file_fails(self):
        self.spec.dataset.train_path = str(
            self.root / "missing_train.csv"
        )

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertEqual(self.adapter.calls, [])

    def test_prediction_count_mismatch_fails(self):
        class BadPredictionAdapter(FakeRegressionAdapter):
            def predict(
                self, final_evaluation_result, test_features, spec, mapping
            ):
                self.calls.append("predict")
                return pd.Series([1.0])

        adapter = BadPredictionAdapter()
        result = self.make_workflow(adapter=adapter).run()

        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertIn("Prediction count", result.errors[0])


    def test_missing_sample_submission_fails(self):
        self.spec.dataset.sample_submission_path = str(
            self.root / "missing_sample_submission.csv"
        )

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertEqual(self.adapter.calls, [])
        self.assertIsNone(result.submission_path)

    def test_sample_submission_id_mismatch_fails(self):
        pd.DataFrame({
            "record_id": [102, 101],
            "prediction": [0.0, 0.0],
        }).to_csv(self.sample_submission_path, index=False)

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertIsNone(result.submission_path)
        self.assertIn("same order", result.errors[0])

    def test_existing_submission_is_not_overwritten(self):
        output_dir = self.root / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)

        existing_path = (
            output_dir / "Example_Competition_test-run-001.csv"
        )
        existing_path.write_text(
            "preserve this file",
            encoding="utf-8",
        )

        result = self.make_workflow().run()

        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertIsNone(result.submission_path)
        self.assertEqual(
            existing_path.read_text(encoding="utf-8"),
            "preserve this file",
        )
        self.assertIn("already exists", result.errors[0])


if __name__ == "__main__":
    unittest.main()
