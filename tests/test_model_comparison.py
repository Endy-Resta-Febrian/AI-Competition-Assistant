import unittest

import pandas as pd

from src.cleaning.preprocessing import RegressionPreprocessor
from src.training.regression_trainer import RegressionTrainer
from src.evaluation.model_comparison import ModelComparison


class TestModelComparison(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": [
                22, 25, 28, 30, 32,
                35, 38, 40, 42, 45,
                48, 50, 52, 55, 58,
                60, 62, 65, 68, 70
            ],
            "experience": [
                1, 2, 4, 5, 7,
                8, 10, 12, 13, 15,
                17, 19, 20, 22, 24,
                25, 27, 29, 30, 32
            ],
            "income": [
                2000, 2200, 2500, 2700, 3000,
                3200, 3500, 3700, 3900, 4200,
                4500, 4700, 5000, 5200, 5500,
                5700, 6000, 6200, 6500, 6800
            ]
        })

        self.preprocessing_result = RegressionPreprocessor(
            random_state=42
        ).prepare(
            self.df,
            target="income",
            feature_roles={
                "numerical": ["age", "experience"],
                "categorical": [],
                "ordinal": [],
            },
        )

        self.training_result = RegressionTrainer(
            random_state=42
        ).train(self.preprocessing_result)

        self.comparison = ModelComparison()

    def test_compare_all_models_successfully(self):
        result = self.comparison.compare(
            self.training_result,
            self.preprocessing_result
        )

        self.assertEqual(len(result.comparison_table), 4)
        self.assertEqual(len(result.evaluated_models), 4)

    def test_expected_metrics_columns(self):
        result = self.comparison.compare(
            self.training_result,
            self.preprocessing_result
        )

        expected_columns = {
            "model_name",
            "mae",
            "mse",
            "rmse",
            "r2",
            "adjusted_r2",
            "mape",
            "sample_count",
            "feature_count"
        }

        self.assertTrue(
            expected_columns.issubset(
                set(result.comparison_table.columns)
            )
        )

    def test_models_sorted_by_rmse(self):
        result = self.comparison.compare(
            self.training_result,
            self.preprocessing_result
        )

        rmse_values = result.comparison_table["rmse"].tolist()

        self.assertEqual(
            rmse_values,
            sorted(rmse_values)
        )

    def test_best_model_matches_lowest_rmse(self):
        result = self.comparison.compare(
            self.training_result,
            self.preprocessing_result
        )

        self.assertEqual(
            result.best_model_name,
            result.comparison_table.iloc[0]["model_name"]
        )

    def test_validation_sample_count(self):
        result = self.comparison.compare(
            self.training_result,
            self.preprocessing_result
        )

        self.assertTrue(
            (result.comparison_table["sample_count"] == 3).all()
        )

    def test_failed_model_does_not_stop_comparison(self):
        class BrokenModel:

            def predict(self, X):
                raise RuntimeError("Simulated prediction failure")

        class MixedTrainingResult:
            models = {
                "working_model": self.training_result.models[
                    "linear_regression"
                ],
                "broken_model": BrokenModel()
            }

        result = self.comparison.compare(
            MixedTrainingResult(),
            self.preprocessing_result
        )

        self.assertEqual(
            result.evaluated_models,
            ["working_model"]
        )

        self.assertEqual(
            result.failed_models,
            ["broken_model"]
        )

        self.assertIn(
            "RuntimeError",
            result.errors["broken_model"]
        )

    def test_invalid_training_result_raises_type_error(self):
        with self.assertRaises(TypeError):
            self.comparison.compare(
                object(),
                self.preprocessing_result
            )

    def test_empty_models_raises_value_error(self):
        class EmptyTrainingResult:
            models = {}

        with self.assertRaises(ValueError):
            self.comparison.compare(
                EmptyTrainingResult(),
                self.preprocessing_result
            )


if __name__ == "__main__":
    unittest.main()
