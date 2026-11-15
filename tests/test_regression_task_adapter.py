import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.competition.adapters.regression import RegressionTaskAdapter
from src.competition.workflow_contracts import PreparedCompetitionData


class TestRegressionTaskAdapter(unittest.TestCase):

    def setUp(self):
        self.adapter = RegressionTaskAdapter()

        self.spec = SimpleNamespace(
            task_type="regression",
            target_column="target",
            evaluation_metric="rmse",
            metric_direction="minimize",
            prediction_column="predicted_value",
            metadata={},
        )

        self.certificate = {
            "status": "READY",
            "ready": True,
            "target_column": "target",
            "task_type": "regression",
            "feature_columns": ["feature_a", "feature_b"],
        }

        self.preprocessing_result = SimpleNamespace(
            readiness_certificate=self.certificate,
        )

        self.prepared = PreparedCompetitionData(
            preprocessing_result=self.preprocessing_result,
            readiness_certificate=self.certificate,
            feature_columns=["feature_a", "feature_b"],
            target_column="target",
            task_type="regression",
        )

        self.mapping = {
            "valid": True,
            "feature_columns": ["feature_a", "feature_b"],
            "feature_roles": {
                "numerical": ["feature_a", "feature_b"],
                "categorical": [],
                "ordinal": [],
            },
        }

    def test_task_type(self):
        self.assertEqual(self.adapter.task_type, "regression")

    def test_rejects_wrong_task(self):
        spec = SimpleNamespace(
            task_type="classification",
            evaluation_metric="rmse",
            metric_direction="minimize",
        )

        with self.assertRaisesRegex(ValueError, "only supports"):
            self.adapter._validate_spec(spec)

    def test_rejects_unknown_metric(self):
        spec = SimpleNamespace(
            task_type="regression",
            evaluation_metric="unknown_metric",
            metric_direction="minimize",
        )

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.adapter._validate_spec(spec)

    def test_rejects_direction_conflict(self):
        spec = SimpleNamespace(
            task_type="regression",
            evaluation_metric="rmse",
            metric_direction="maximize",
        )

        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.adapter._validate_spec(spec)

    def test_prepare_uses_only_mapped_columns(self):
        preprocessor = Mock()
        preprocessor.prepare.return_value = self.preprocessing_result

        adapter = RegressionTaskAdapter(preprocessor=preprocessor)

        dataframe = pd.DataFrame({
            "feature_a": [1.0, 2.0],
            "feature_b": [3.0, 4.0],
            "target": [5.0, 6.0],
            "record_id": [10, 11],
            "unused": ["x", "y"],
        })

        result = adapter.prepare(
            dataframe,
            self.spec,
            self.mapping,
        )

        self.assertEqual(
            result.feature_columns,
            ["feature_a", "feature_b"],
        )

        passed_dataframe = preprocessor.prepare.call_args.args[0]
        self.assertEqual(
            list(passed_dataframe.columns),
            ["feature_a", "feature_b", "target"],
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

    def test_train_uses_existing_preprocessing_result(self):
        trainer = Mock()
        trainer.train.return_value = SimpleNamespace(
            models={"model_a": object()}
        )

        adapter = RegressionTaskAdapter(trainer=trainer)
        result = adapter.train(self.prepared, self.spec)

        trainer.train.assert_called_once_with(self.preprocessing_result)
        self.assertIsNotNone(result.models)

    def test_compare_uses_existing_training_result(self):
        training_result = SimpleNamespace(models={"model_a": object()})
        comparator = Mock()
        comparator.compare.return_value = "comparison"

        adapter = RegressionTaskAdapter(comparator=comparator)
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

    def test_select_model_uses_competition_metric(self):
        training_result = SimpleNamespace(
            models={"model_a": object(), "model_b": object()}
        )

        comparison = SimpleNamespace(
            comparison_table=pd.DataFrame({
                "model_name": ["model_a", "model_b"],
                "rmse": [2.0, 1.0],
                "mae": [1.5, 0.8],
            })
        )

        self.spec.metadata = {
            "metric_tie_breakers": ["mae"]
        }

        result = self.adapter.select_model(
            comparison,
            training_result,
            self.prepared,
            self.spec,
        )

        self.assertEqual(result.selected_model_name, "model_b")
        self.assertEqual(result.selection_metric, "rmse")
        self.assertIs(result.training_result, training_result)

    def test_final_evaluation_uses_existing_training_result(self):
        training_result = SimpleNamespace(models={"model_a": object()})
        selection = SimpleNamespace(training_result=training_result)
        evaluator = Mock()
        evaluator.evaluate.return_value = "final-result"

        adapter = RegressionTaskAdapter(final_evaluator=evaluator)
        result = adapter.final_evaluate(
            selection,
            training_result,
            self.prepared,
            self.spec,
        )

        evaluator.evaluate.assert_called_once_with(
            selection,
            self.preprocessing_result,
        )
        self.assertEqual(result, "final-result")

    def test_final_evaluation_rejects_different_training_result(self):
        selection = SimpleNamespace(training_result=object())

        with self.assertRaisesRegex(ValueError, "differ"):
            self.adapter.final_evaluate(
                selection,
                object(),
                self.prepared,
                self.spec,
            )

    def test_predict_returns_named_series(self):
        final_result = SimpleNamespace(
            pipeline=SimpleNamespace(
                predict=Mock(return_value=np.array([10.0, 20.0]))
            ),
        )

        test_features = pd.DataFrame({
            "feature_b": [3.0, 4.0],
            "feature_a": [1.0, 2.0],
            "record_id": [10, 11],
        })

        predictions = self.adapter.predict(
            final_result,
            test_features,
            self.spec,
            self.mapping,
        )

        self.assertEqual(
            predictions.name,
            "predicted_value",
        )
        self.assertEqual(predictions.tolist(), [10.0, 20.0])

    def test_predict_rejects_missing_certified_feature(self):
        final_result = SimpleNamespace(
            pipeline=SimpleNamespace(
                predict=Mock(return_value=np.array([1.0]))
            ),
            readiness_certificate=self.certificate,
        )

        test_features = pd.DataFrame({
            "feature_a": [1.0],
        })

        with self.assertRaisesRegex(ValueError, "missing certified"):
            self.adapter.predict(
                final_result,
                test_features,
                self.spec,
                self.mapping,
            )


if __name__ == "__main__":
    unittest.main()
