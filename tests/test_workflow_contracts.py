import unittest
from types import SimpleNamespace

from src.competition.workflow_contracts import (
    CompetitionRunResult,
    PreparedCompetitionData,
    WorkflowStatus,
)


class TestPreparedCompetitionData(unittest.TestCase):

    def setUp(self):
        self.certificate = {
            "status": "READY",
            "ready": True,
            "target_column": "label",
            "task_type": "classification",
            "feature_columns": ["age", "income"],
        }
        self.preprocessing_result = SimpleNamespace(
            readiness_certificate=self.certificate
        )

    def test_accepts_ready_certificate(self):
        result = PreparedCompetitionData(
            preprocessing_result=self.preprocessing_result,
            readiness_certificate=self.certificate,
            feature_columns=["age", "income"],
            target_column="label",
            task_type="classification",
        )

        self.assertEqual(result.feature_columns, ["age", "income"])
        self.assertEqual(result.task_type, "classification")

    def test_rejects_blocked_certificate(self):
        with self.assertRaisesRegex(ValueError, "READY"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate={
                    "status": "BLOCKED",
                    "ready": False,
                },
                feature_columns=["age"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_certificate_without_explicit_ready(self):
        with self.assertRaisesRegex(ValueError, "ready=True"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate={"status": "READY"},
                feature_columns=["age"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_empty_feature_columns(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=self.certificate,
                feature_columns=[],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_target_inside_features(self):
        with self.assertRaisesRegex(ValueError, "Target column"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=self.certificate,
                feature_columns=["age", "label"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_duplicate_feature_columns(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=self.certificate,
                feature_columns=["age", "age"],
                target_column="label",
                task_type="classification",
            )


    def test_rejects_mismatched_certificate_target(self):
        certificate = dict(self.certificate)
        certificate["target_column"] = "other_target"

        with self.assertRaisesRegex(ValueError, "target_column"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=certificate,
                feature_columns=["age", "income"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_mismatched_certificate_task(self):
        certificate = dict(self.certificate)
        certificate["task_type"] = "regression"

        with self.assertRaisesRegex(ValueError, "task_type"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=certificate,
                feature_columns=["age", "income"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_mismatched_certificate_features(self):
        with self.assertRaisesRegex(ValueError, "exactly match"):
            PreparedCompetitionData(
                preprocessing_result=self.preprocessing_result,
                readiness_certificate=self.certificate,
                feature_columns=["income", "age"],
                target_column="label",
                task_type="classification",
            )

    def test_rejects_certificate_from_another_preprocessing_result(self):
        other_result = SimpleNamespace(
            readiness_certificate={
                **self.certificate,
                "feature_columns": ["other_feature"],
            }
        )

        with self.assertRaisesRegex(ValueError, "does not match"):
            PreparedCompetitionData(
                preprocessing_result=other_result,
                readiness_certificate=self.certificate,
                feature_columns=["age", "income"],
                target_column="label",
                task_type="classification",
            )

class TestCompetitionRunResult(unittest.TestCase):

    def test_default_status_is_initialized(self):
        result = CompetitionRunResult(
            run_id="run-001",
            competition_name="Example",
            task_type="regression",
        )

        self.assertEqual(result.status, WorkflowStatus.INITIALIZED)
        self.assertFalse(result.is_successful)

    def test_completed_status_is_successful(self):
        result = CompetitionRunResult(
            run_id="run-002",
            competition_name="Example",
            task_type="classification",
            status="completed",
        )

        self.assertEqual(result.status, WorkflowStatus.COMPLETED)
        self.assertTrue(result.is_successful)

    def test_mutable_defaults_are_independent(self):
        first = CompetitionRunResult(
            run_id="run-003",
            competition_name="Example",
            task_type="regression",
        )
        second = CompetitionRunResult(
            run_id="run-004",
            competition_name="Example",
            task_type="regression",
        )

        first.errors.append("sample error")
        first.artifacts["model"] = "model.pkl"

        self.assertEqual(second.errors, [])
        self.assertEqual(second.artifacts, {})

    def test_rejects_empty_run_id(self):
        with self.assertRaisesRegex(ValueError, "run_id"):
            CompetitionRunResult(
                run_id=" ",
                competition_name="Example",
                task_type="regression",
            )







if __name__ == "__main__":
    unittest.main()
