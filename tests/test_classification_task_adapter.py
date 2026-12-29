import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.competition.adapters.classification import (
    ClassificationTaskAdapter,
)
from src.competition.workflow_contracts import PreparedCompetitionData


class TestClassificationTaskAdapter(unittest.TestCase):

    def setUp(self):
        self.adapter = ClassificationTaskAdapter()

        self.spec = SimpleNamespace(
            task_type="classification",
            target_column="label",
            evaluation_metric="normalized_recall_at_k",
            metric_direction="maximize",
            audit_fraction=0.05,
            prediction_column="positive_probability",
            metadata={"positive_label": 1},
        )

        self.certificate = {
            "status": "READY",
            "ready": True,
            "target_column": "label",
            "task_type": "classification",
            "feature_columns": ["age", "region"],
        }

        self.preprocessing_result = SimpleNamespace(
            readiness_certificate=self.certificate,
            classes=[0, 1],
        )

        self.prepared = PreparedCompetitionData(
            preprocessing_result=self.preprocessing_result,
            readiness_certificate=self.certificate,
            feature_columns=["age", "region"],
            target_column="label",
            task_type="classification",
        )

        self.mapping = {
            "valid": True,
            "feature_columns": ["age", "region"],
            "feature_roles": {
                "numerical": ["age"],
                "categorical": ["region"],
                "ordinal": [],
            },
        }

    def test_task_type(self):
        self.assertEqual(self.adapter.task_type, "classification")

    def test_rejects_wrong_task(self):
        spec = SimpleNamespace(
            task_type="regression",
            evaluation_metric="rmse",
            metadata={"positive_label": 1},
            audit_fraction=0.05,
        )

        with self.assertRaisesRegex(ValueError, "only supports"):
            self.adapter._validate_spec(spec)

    def test_rejects_missing_positive_label(self):
        self.spec.metadata = {}

        with self.assertRaisesRegex(ValueError, "positive_label"):
            self.adapter._validate_spec(self.spec)

    def test_rejects_missing_audit_fraction(self):
        self.spec.audit_fraction = None

        with self.assertRaisesRegex(ValueError, "audit_fraction"):
            self.adapter._validate_spec(self.spec)

    def test_audit_fraction_is_only_needed_for_ranking_metrics(self):
        self.spec.audit_fraction = None

        for metric in ("roc_auc", "accuracy", "f1", "macro_f1"):
            with self.subTest(metric=metric):
                self.spec.evaluation_metric = metric
                self.adapter._validate_spec(self.spec)

    def test_rejects_metric_not_supported_by_binary_evaluator(self):
        self.spec.evaluation_metric = "ks_statistic"

        with self.assertRaisesRegex(ValueError, "not supported"):
            self.adapter._validate_spec(self.spec)

    def test_rejects_direction_conflict(self):
        self.spec.metric_direction = "minimize"

        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.adapter._validate_spec(self.spec)

    def test_rejects_multiclass_before_training(self):
        preprocessor = Mock()
        preprocessor.prepare.return_value = SimpleNamespace(
            readiness_certificate=self.certificate,
            classes=[0, 1, 2],
        )

        adapter = ClassificationTaskAdapter(preprocessor=preprocessor)

        dataframe = pd.DataFrame({
            "age": [20, 30, 40],
            "region": ["north", "south", "east"],
            "label": [0, 1, 2],
        })

        with self.assertRaisesRegex(ValueError, "only supports binary"):
            adapter.prepare(dataframe, self.spec, self.mapping)

    def test_prepare_uses_only_mapped_columns(self):
        preprocessor = Mock()
        preprocessor.prepare.return_value = self.preprocessing_result

        adapter = ClassificationTaskAdapter(preprocessor=preprocessor)

        dataframe = pd.DataFrame({
            "age": [20, 30, 40, 50],
            "region": ["north", "south", "east", "west"],
            "label": [0, 1, 0, 1],
            "record_id": [10, 11, 12, 13],
            "unused": ["a", "b", "c", "d"],
        })

        result = adapter.prepare(dataframe, self.spec, self.mapping)

        self.assertEqual(
            result.feature_columns,
            ["age", "region"],
        )

        passed_dataframe = preprocessor.prepare.call_args.args[0]

        self.assertEqual(
            list(passed_dataframe.columns),
            ["age", "region", "label"],
        )

        self.assertEqual(
            preprocessor.prepare.call_args.kwargs[
                "class_imbalance_strategy"
            ],
            None,
        )

    def test_prepare_rejects_invalid_mapping(self):
        mapping = dict(self.mapping)
        mapping["valid"] = False

        with self.assertRaisesRegex(ValueError, "not valid"):
            self.adapter.prepare(
                pd.DataFrame(),
                self.spec,
                mapping,
            )

    def test_train_uses_configured_positive_label(self):
        trainer = Mock()
        trainer.train.return_value = SimpleNamespace(
            models={"model_a": object()},
            positive_label=1,
        )

        adapter = ClassificationTaskAdapter(trainer=trainer)
        result = adapter.train(self.prepared, self.spec)

        trainer.train.assert_called_once_with(self.preprocessing_result)
        self.assertIn("model_a", result.models)

    def test_train_rejects_positive_label_mismatch(self):
        trainer = Mock()
        trainer.train.return_value = SimpleNamespace(
            models={"model_a": object()},
            positive_label=0,
        )

        adapter = ClassificationTaskAdapter(trainer=trainer)

        with self.assertRaisesRegex(ValueError, "does not match"):
            adapter.train(self.prepared, self.spec)

    def test_compare_passes_configured_audit_fraction(self):
        training_result = SimpleNamespace(positive_label=1)
        comparator = Mock()
        comparator.compare.return_value = "comparison"

        adapter = ClassificationTaskAdapter(comparator=comparator)

        result = adapter.compare(
            training_result,
            self.prepared,
            self.spec,
        )

        comparator.compare.assert_called_once_with(
            training_result,
            self.preprocessing_result,
        )
        self.assertEqual(result, "comparison")

    def test_select_model_uses_configured_metric(self):
        training_result = SimpleNamespace(
            positive_label=1,
            models={
                "model_a": object(),
                "model_b": object(),
            },
        )

        comparison = SimpleNamespace(
            task_type="binary",
            comparison_table=pd.DataFrame({
                "model_name": ["model_a", "model_b"],
                "normalized_recall_at_k": [0.75, 0.95],
                "average_precision": [0.80, 0.85],
            }),
        )

        self.spec.metadata = {
            "positive_label": 1,
            "metric_tie_breakers": ["pr_auc"],
        }

        result = self.adapter.select_model(
            comparison,
            training_result,
            self.prepared,
            self.spec,
        )

        self.assertEqual(result.selected_model_name, "model_b")
        self.assertEqual(result.selection_metric, "normalized_recall_at_k")
        self.assertEqual(result.task_type, "binary")
        self.assertAlmostEqual(result.audit_fraction, 0.05)

    def test_select_rejects_multiclass_comparison(self):
        training_result = SimpleNamespace(
            positive_label=1,
            models={"model_a": object()},
        )

        comparison = SimpleNamespace(
            task_type="multiclass",
            comparison_table=pd.DataFrame(),
        )

        with self.assertRaisesRegex(ValueError, "binary"):
            self.adapter.select_model(
                comparison,
                training_result,
                self.prepared,
                self.spec,
            )

    def test_final_evaluation_uses_existing_result(self):
        training_result = SimpleNamespace(positive_label=1)

        selection = SimpleNamespace(
            training_result=training_result,
            task_type="binary",
            audit_fraction=0.05,
        )

        evaluator = Mock()
        evaluator.evaluate.return_value = "final-result"

        adapter = ClassificationTaskAdapter(final_evaluator=evaluator)

        result = adapter.final_evaluate(
            selection,
            training_result,
            self.prepared,
            self.spec,
        )

        evaluator.evaluate.assert_called_once_with(
            selection,
            training_result,
            self.preprocessing_result,
        )
        self.assertEqual(result, "final-result")

    def test_final_evaluation_rejects_different_training_result(self):
        selection = SimpleNamespace(
            training_result=object(),
            task_type="binary",
            audit_fraction=0.05,
        )

        with self.assertRaisesRegex(ValueError, "differ"):
            self.adapter.final_evaluate(
                selection,
                object(),
                self.prepared,
                self.spec,
            )

    def test_predict_returns_positive_class_probability(self):
        model = SimpleNamespace(
            classes_=np.array([0, 1]),
            predict_proba=Mock(
                return_value=np.array([
                    [0.8, 0.2],
                    [0.1, 0.9],
                ])
            ),
        )

        final_result = SimpleNamespace(
            model=model,
            model_input_type="processed",
            classes=[0, 1],
            positive_label=1,
            categorical_features=["region"],
        )

        test_features = pd.DataFrame({
            "region": ["north", "south"],
            "age": [20, 30],
            "record_id": [101, 102],
        })

        result = self.adapter.predict(
            final_result,
            test_features,
            self.spec,
            self.mapping,
        )

        self.assertEqual(
            result.name,
            "positive_probability",
        )
        self.assertEqual(
            result.tolist(),
            [0.2, 0.9],
        )

    def test_predict_rejects_missing_feature(self):
        model = SimpleNamespace(
            classes_=np.array([0, 1]),
            predict_proba=Mock(),
        )

        final_result = SimpleNamespace(
            model=model,
            model_input_type="processed",
            classes=[0, 1],
        )

        with self.assertRaisesRegex(ValueError, "missing certified"):
            self.adapter.predict(
                final_result,
                pd.DataFrame({"age": [20]}),
                self.spec,
                self.mapping,
            )

    def test_predict_rejects_invalid_probability_matrix(self):
        model = SimpleNamespace(
            classes_=np.array([0, 1]),
            predict_proba=Mock(
                return_value=np.array([[0.2, 0.2]])
            ),
        )

        final_result = SimpleNamespace(
            model=model,
            model_input_type="processed",
            classes=[0, 1],
        )

        with self.assertRaisesRegex(ValueError, "sum to 1"):
            self.adapter.predict(
                final_result,
                pd.DataFrame({
                    "age": [20],
                    "region": ["north"],
                }),
                self.spec,
                self.mapping,
            )


if __name__ == "__main__":
    unittest.main()
