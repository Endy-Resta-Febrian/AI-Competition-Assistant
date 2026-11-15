import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation.model_selection import RegressionModelSelector


class TestRegressionModelSelector(unittest.TestCase):

    def setUp(self):
        self.preprocessing_result = SimpleNamespace(
            X_train_raw=pd.DataFrame({"feature": [1, 2, 3, 4, 5]}),
            y_train=pd.Series([10, 20, 30, 40, 50]),
            X_train=np.array([[1], [2], [3]]),
            X_validation=np.array([[4], [5]]),
            y_validation=pd.Series([40, 50]),
            readiness_certificate={
                "status": "READY",
                "ready": True,
                "target_column": "target",
                "task_type": "regression",
                "feature_columns": ["feature"],
                "feature_roles": {
                    "numerical": ["feature"],
                    "categorical": [],
                    "ordinal": [],
                },
            },
        )

    def make_cv_result(self, rows, failed=None, errors=None):
        return SimpleNamespace(
            summary_table=pd.DataFrame(rows),
            failed_models=failed or [],
            errors=errors or {},
        )

    def make_training_result(self, failed=None, errors=None):
        return SimpleNamespace(
            models={"model_a": object(), "model_b": object()},
            failed_models=failed or [],
            errors=errors or {},
        )

    def make_validation_result(self, rows, failed=None, errors=None):
        return SimpleNamespace(
            comparison_table=pd.DataFrame(rows),
            failed_models=failed or [],
            errors=errors or {},
        )

    def run_selector(self, cv_result, training_result, validation_result):
        with (
            patch(
                "src.evaluation.model_selection.RegressionCrossValidator"
            ) as cv_mock,
            patch(
                "src.evaluation.model_selection.RegressionTrainer"
            ) as trainer_mock,
            patch(
                "src.evaluation.model_selection.ModelComparison"
            ) as comparison_mock,
        ):
            cv_mock.return_value.evaluate.return_value = cv_result
            trainer_mock.return_value.train.return_value = training_result
            comparison_mock.return_value.compare.return_value = validation_result

            result = RegressionModelSelector().select(
                self.preprocessing_result
            )

        return result

    def make_results(self):
        cv = self.make_cv_result([
            {
                "model_name": "model_a",
                "mean_rmse": 10.0,
                "std_rmse": 2.0,
            },
            {
                "model_name": "model_b",
                "mean_rmse": 20.0,
                "std_rmse": 1.0,
            },
        ])

        training = self.make_training_result()

        validation = self.make_validation_result([
            {
                "model_name": "model_a",
                "rmse": 15.0,
                "mae": 12.0,
                "r2": 0.8,
            },
            {
                "model_name": "model_b",
                "rmse": 5.0,
                "mae": 4.0,
                "r2": 0.9,
            },
        ])

        return cv, training, validation

    def test_selects_lowest_mean_cv_rmse(self):
        result = self.run_selector(*self.make_results())

        self.assertEqual(result.selected_model_name, "model_a")

    def test_std_rmse_breaks_mean_rmse_tie(self):
        cv, training, validation = self.make_results()

        cv.summary_table["mean_rmse"] = [10.0, 10.0]
        cv.summary_table["std_rmse"] = [3.0, 1.0]

        result = self.run_selector(cv, training, validation)

        self.assertEqual(result.selected_model_name, "model_b")

    def test_validation_rmse_breaks_remaining_tie(self):
        cv, training, validation = self.make_results()

        cv.summary_table["mean_rmse"] = [10.0, 10.0]
        cv.summary_table["std_rmse"] = [2.0, 2.0]

        validation.comparison_table["rmse"] = [8.0, 5.0]

        result = self.run_selector(cv, training, validation)

        self.assertEqual(result.selected_model_name, "model_b")

    def test_selection_table_is_sorted(self):
        result = self.run_selector(*self.make_results())

        self.assertTrue(
            result.selection_table["mean_rmse"].is_monotonic_increasing
        )

    def test_evaluated_models_are_intersection(self):
        cv, training, validation = self.make_results()

        validation.comparison_table = (
            validation.comparison_table.iloc[[0]].copy()
        )

        result = self.run_selector(cv, training, validation)

        self.assertEqual(result.evaluated_models, ["model_a"])

    def test_failed_models_are_combined(self):
        cv, training, validation = self.make_results()

        cv.failed_models = ["model_c"]
        training.failed_models = ["model_d"]
        validation.failed_models = ["model_e"]

        result = self.run_selector(cv, training, validation)

        self.assertEqual(
            result.failed_models,
            ["model_c", "model_d", "model_e"],
        )

    def test_no_common_successful_model_raises_error(self):
        cv, training, validation = self.make_results()

        validation.comparison_table = pd.DataFrame([
            {
                "model_name": "unknown_model",
                "rmse": 10.0,
                "mae": 8.0,
                "r2": 0.5,
            }
        ])

        with self.assertRaises(RuntimeError):
            self.run_selector(cv, training, validation)

    def test_missing_required_attribute_raises_error(self):
        invalid_input = SimpleNamespace(
            X_train_raw=pd.DataFrame({"feature": [1, 2]}),
            y_train=pd.Series([10, 20]),
        )

        with self.assertRaises(TypeError):
            RegressionModelSelector().select(invalid_input)


if __name__ == "__main__":
    unittest.main()
