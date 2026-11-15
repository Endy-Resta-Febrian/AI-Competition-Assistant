import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.cleaning.preprocessing import RegressionPreprocessor
from src.evaluation.final_evaluation import RegressionFinalEvaluator


class TestRegressionFinalEvaluator(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        size = 40
        X = pd.DataFrame({
            "experience": np.random.uniform(1, 15, size),
            "education_years": np.random.randint(9, 20, size),
            "department": np.random.choice(
                ["A", "B", "C"],
                size=size,
            ),
        })

        department_effect = X["department"].map({
            "A": 100,
            "B": 250,
            "C": 400,
        })

        y = (
            1000
            + 500 * X["experience"]
            + 200 * X["education_years"]
            + department_effect
        )

        self.preprocessing_result = (
            RegressionPreprocessor().prepare(
                pd.concat(
                    [X, y.rename("target")],
                    axis=1,
                ),
                "target",
                feature_roles={
                    "numerical": [
                        "experience",
                        "education_years",
                    ],
                    "categorical": ["department"],
                    "ordinal": [],
                },
            )
        )

        fitted_estimator = LinearRegression().fit(
            np.array([[0], [1], [2]]),
            np.array([0, 1, 2]),
        )

        self.selection_result = SimpleNamespace(
            selected_model_name="linear_regression",
            training_result=SimpleNamespace(
                models={
                    "linear_regression": fitted_estimator,
                }
            ),
        )

        self.evaluator = RegressionFinalEvaluator()

    def test_final_evaluation_runs_successfully(self):
        result = self.evaluator.evaluate(
            self.selection_result,
            self.preprocessing_result,
        )

        self.assertEqual(
            result.selected_model_name,
            "linear_regression",
        )
        self.assertEqual(
            result.training_samples,
            len(self.preprocessing_result.X_train_raw)
            + len(self.preprocessing_result.X_validation_raw),
        )
        self.assertEqual(
            result.test_samples,
            len(self.preprocessing_result.X_test_raw),
        )
        self.assertEqual(
            len(result.predictions),
            result.test_samples,
        )
        self.assertTrue(
            np.isfinite(result.predictions.to_numpy()).all()
        )
        self.assertIn("rmse", result.metrics)
        self.assertIsNotNone(result.pipeline)

    def test_selected_model_is_cloned(self):
        original_model = (
            self.selection_result.training_result.models[
                "linear_regression"
            ]
        )

        result = self.evaluator.evaluate(
            self.selection_result,
            self.preprocessing_result,
        )

        final_model = result.pipeline.named_steps["model"]

        self.assertIsNot(original_model, final_model)
        self.assertTrue(hasattr(final_model, "coef_"))

    def test_test_data_is_not_in_training_count(self):
        result = self.evaluator.evaluate(
            self.selection_result,
            self.preprocessing_result,
        )

        expected_training = (
            len(self.preprocessing_result.X_train_raw)
            + len(self.preprocessing_result.X_validation_raw)
        )

        self.assertEqual(result.training_samples, expected_training)
        self.assertNotEqual(
            result.training_samples,
            expected_training + result.test_samples,
        )

    def test_duplicate_test_index_is_rejected(self):
        self.preprocessing_result.X_test_raw.index = [0] * len(
            self.preprocessing_result.X_test_raw
        )
        self.preprocessing_result.y_test.index = (
            self.preprocessing_result.X_test_raw.index
        )

        with self.assertRaisesRegex(ValueError, "Index partisi test harus unik"):
            self.evaluator.evaluate(
                self.selection_result,
                self.preprocessing_result,
            )

    def test_test_index_overlapping_train_is_rejected(self):
        overlapping_index = self.preprocessing_result.X_train_raw.index[
            :len(self.preprocessing_result.X_test_raw)
        ]
        self.preprocessing_result.X_test_raw.index = overlapping_index
        self.preprocessing_result.y_test.index = overlapping_index

        with self.assertRaisesRegex(
            ValueError, "memiliki index yang tumpang tindih"
        ):
            self.evaluator.evaluate(
                self.selection_result,
                self.preprocessing_result,
            )

    def test_missing_selected_model_raises_error(self):
        invalid_selection = SimpleNamespace(
            selected_model_name="missing_model",
            training_result=SimpleNamespace(models={}),
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                invalid_selection,
                self.preprocessing_result,
            )

    def test_mismatched_test_columns_raise_error(self):
        self.preprocessing_result.X_test_raw = (
            self.preprocessing_result.X_test_raw.rename(
                columns={"experience": "wrong_column"}
            )
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.selection_result,
                self.preprocessing_result,
            )

    def test_misaligned_test_target_index_raises_error(self):
        self.preprocessing_result.y_test = (
            self.preprocessing_result.y_test.reset_index(drop=True)
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.selection_result,
                self.preprocessing_result,
            )


if __name__ == "__main__":
    unittest.main()
