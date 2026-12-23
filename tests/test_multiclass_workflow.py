"""The general competition flow with three or more classes."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.competition.multiclass import (
    plain_labels,
    probability_columns,
    uses_multiclass,
)
from src.competition.spec import CompetitionSpec, DatasetMapping
from src.competition.universal_workflow import UniversalCompetitionWorkflow
from src.competition.workflow_contracts import WorkflowStatus
from src.submission.engine import SubmissionEngine

TRAIN, TEST = 360, 30


class MulticlassCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(3)
        self.group = np.arange(TRAIN) % 3
        self.expected = np.arange(TEST) % 3
        self.train = self.features(self.group, 1000, rng)
        self.test = self.features(self.expected, 5000, rng)

    @staticmethod
    def features(group, first_id, rng):
        return pd.DataFrame({
            "record_id": np.arange(first_id, first_id + len(group)),
            "signal": group * 3.0 + rng.normal(0, 0.4, len(group)),
            "region": np.array(["north", "south"])[
                rng.integers(0, 2, len(group))
            ],
        })

    def spec(self, metric, **metadata):
        return CompetitionSpec(
            name="Synthetic multiclass",
            task_type="classification",
            target_column="target",
            id_column="record_id",
            evaluation_metric=metric,
            prediction_column="target" if metric != "log_loss" else None,
            dataset=DatasetMapping(
                train_path=str(self.root / "train.csv"),
                test_path=str(self.root / "test.csv"),
                sample_submission_path=str(self.root / "sample.csv"),
                id_column="record_id",
                target_column="target",
            ),
            metadata=metadata,
        )

    def run_flow(self, spec, labels, sample_columns):
        labels = np.asarray(labels)
        self.train.assign(target=labels[self.group]).to_csv(
            self.root / "train.csv", index=False
        )
        self.test.to_csv(self.root / "test.csv", index=False)
        sample = self.test[["record_id"]].copy()
        for column in sample_columns:
            sample[column] = 0
        sample.to_csv(self.root / "sample.csv", index=False)
        return UniversalCompetitionWorkflow(
            spec_path="spec.json",
            spec_loader=lambda _path: spec,
            run_id_factory=lambda: "multiclass",
            submission_engine=SubmissionEngine(output_dir=self.root / "out"),
        ).run()


class TestMulticlassWorkflow(MulticlassCase):
    def test_text_labels_are_written_as_predicted_classes(self):
        labels = ["bird", "cat", "dog"]
        result = self.run_flow(self.spec("macro_f1"), labels, ["target"])
        self.assertEqual(
            result.status, WorkflowStatus.COMPLETED, msg=str(result.errors)
        )
        self.assertEqual(result.selection_result.task_type, "multiclass")
        self.assertGreater(
            result.final_evaluation_result.metrics["macro_f1"], 0.9
        )
        written = pd.read_csv(result.submission_path)
        self.assertEqual(list(written.columns), ["record_id", "target"])
        accuracy = np.mean(
            written["target"] == np.asarray(labels)[self.expected]
        )
        self.assertGreater(accuracy, 0.9)

    def test_integer_labels_stay_integers(self):
        result = self.run_flow(self.spec("accuracy"), [1, 2, 3], ["target"])
        self.assertEqual(
            result.status, WorkflowStatus.COMPLETED, msg=str(result.errors)
        )
        text = Path(result.submission_path).read_text(encoding="utf-8-sig")
        self.assertRegex(text.splitlines()[1], r"^5000,[123]$")

    def test_log_loss_writes_mapped_probability_columns_in_sample_order(self):
        spec = self.spec(
            "log_loss",
            class_columns={"0": "p_zero", "1": "p_one", "2": "p_two"},
        )
        sample = ["p_two", "p_zero", "p_one"]
        result = self.run_flow(spec, [0, 1, 2], sample)
        self.assertEqual(
            result.status, WorkflowStatus.COMPLETED, msg=str(result.errors)
        )
        written = pd.read_csv(result.submission_path)
        self.assertEqual(list(written.columns), ["record_id", *sample])
        values = written[["p_zero", "p_one", "p_two"]].to_numpy()
        np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1e-6)
        self.assertGreater(
            np.mean(values.argmax(axis=1) == self.expected), 0.9
        )

    def test_wrong_probability_columns_fail_before_training(self):
        result = self.run_flow(
            self.spec("log_loss"), ["a", "b", "c"], ["a", "b", "other"]
        )
        self.assertEqual(result.status, WorkflowStatus.BLOCKED)
        self.assertIsNone(result.training_result)
        self.assertIn("class_columns", str(result.errors))

    def test_mapper_leaves_two_class_log_loss_to_the_adapter(self):
        result = self.run_flow(
            self.spec("log_loss"), ["a", "b", "b"], ["target"]
        )
        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertIn("fewer than three classes", str(result.errors))

    def test_two_classes_are_rejected_before_training(self):
        result = self.run_flow(
            self.spec("macro_f1"), ["a", "b", "b"], ["target"]
        )
        self.assertEqual(result.status, WorkflowStatus.FAILED)
        self.assertIsNone(result.training_result)
        self.assertIn("fewer than three classes", str(result.errors))


class TestMulticlassRules(MulticlassCase):
    def test_kind_follows_metric_and_positive_label(self):
        self.assertTrue(uses_multiclass(self.spec("macro_f1")))
        self.assertFalse(uses_multiclass(self.spec("roc_auc")))
        self.assertFalse(
            uses_multiclass(self.spec("log_loss", positive_label=1))
        )
        self.assertTrue(uses_multiclass(self.spec(
            "log_loss", positive_label=1, classification_type="multiclass"
        )))
        with self.assertRaisesRegex(ValueError, "classification_type"):
            uses_multiclass(self.spec("log_loss", classification_type="x"))

    def test_plain_labels_undo_float_reading(self):
        self.assertEqual(plain_labels(np.array([1.0, 2.0])), [1, 2])
        self.assertEqual(plain_labels(np.array([1.5, 2.0])), [1.5, 2.0])

    def test_class_columns_must_cover_the_sample(self):
        spec = self.spec("log_loss")
        self.assertEqual(
            probability_columns(spec, ["a", "b"], ["id", "b", "a"], "id"),
            ["a", "b"],
        )
        with self.assertRaisesRegex(ValueError, "class_columns"):
            probability_columns(spec, ["a", "b"], ["id", "a"], "id")

    def test_engine_rejects_probabilities_that_do_not_sum_to_one(self):
        sample = pd.DataFrame({"record_id": [1], "a": [0], "b": [0], "c": [0]})
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            SubmissionEngine().build_submission(
                pd.DataFrame({"a": [0.5], "b": [0.1], "c": [0.1]}),
                pd.DataFrame({"record_id": [1]}),
                sample,
                self.spec("log_loss"),
                {"valid": True, "submission": {
                    "id_order_matches": True, "id_set_matches": True,
                }},
            )


if __name__ == "__main__":
    unittest.main()
