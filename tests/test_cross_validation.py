import unittest

import numpy as np
import pandas as pd

from src.evaluation.cross_validation import RegressionCrossValidator
from src.dataset.readiness_integration import create_readiness_certificate


class TestRegressionCrossValidator(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": [
                20, 22, 24, 26, 28,
                30, 32, 34, 36, 38,
                40, 42, 44, 46, 48,
                50, 52, 54, 56, 58
            ],
            "experience": [
                1, 2, 3, 4, 5,
                6, 7, 8, 9, 10,
                11, 12, 13, 14, 15,
                16, 17, 18, 19, 20
            ],
            "department": [
                "A", "B", "A", "C", "B",
                "A", "C", "B", "A", "C",
                "B", "A", "C", "B", "A",
                "C", "B", "A", "C", "B"
            ],
            "income": [
                2000, 2200, 2400, 2600, 2800,
                3000, 3200, 3400, 3600, 3800,
                4000, 4200, 4400, 4600, 4800,
                5000, 5200, 5400, 5600, 5800
            ]
        })

        self.X_train_raw = self.df.drop(columns=["income"])
        self.y_train = self.df["income"]

        self.readiness_certificate = create_readiness_certificate(
            dataframe=self.df,
            target="income",
            task_type="regression",
            feature_roles={
                "numerical": ["age", "experience"],
                "categorical": ["department"],
                "ordinal": [],
            },
        )

        self.validator = RegressionCrossValidator(
            n_splits=5,
            random_state=42
        )

    def evaluate(self, X=None, y=None):
        return self.validator.evaluate(
            self.X_train_raw if X is None else X,
            self.y_train if y is None else y,
            readiness_certificate=self.readiness_certificate,
        )

    def test_evaluate_all_models_successfully(self):
        result = self.evaluate()

        self.assertEqual(len(result.summary_table), 4)
        self.assertEqual(result.failed_models, [])

    def test_expected_fold_count(self):
        result = self.evaluate()

        self.assertEqual(result.n_splits, 5)
        self.assertEqual(len(result.fold_results), 20)

        counts = result.fold_results.groupby(
            "model_name"
        )["fold"].count()

        self.assertTrue((counts == 5).all())

    def test_expected_summary_columns(self):
        result = self.evaluate()

        expected = {
            "model_name",
            "mean_mae",
            "std_mae",
            "mean_mse",
            "std_mse",
            "mean_rmse",
            "std_rmse",
            "mean_r2",
            "std_r2",
            "mean_mape",
            "std_mape",
            "fold_count"
        }

        self.assertTrue(
            expected.issubset(result.summary_table.columns)
        )

    def test_summary_sorted_by_rmse(self):
        result = self.evaluate()
        values = result.summary_table["mean_rmse"].to_numpy()
        self.assertTrue(np.all(values[:-1] <= values[1:]))

    def test_best_model_matches_first_summary_row(self):
        result = self.evaluate()

        self.assertEqual(
            result.best_model_name,
            result.summary_table.iloc[0]["model_name"]
        )

    def test_fold_sample_counts_cover_training_data(self):
        result = self.evaluate()

        for _, group in result.fold_results.groupby("model_name"):
            self.assertEqual(
                int(group["sample_count"].sum()),
                len(self.X_train_raw)
            )

    def test_numeric_infinity_is_treated_as_missing(self):
        X = self.X_train_raw.copy()
        X["age"] = X["age"].astype(float)
        X.loc[X.index[0], "age"] = np.inf

        result = self.evaluate(X=X)
        self.assertEqual(result.failed_models, [])

    def test_missing_readiness_certificate_is_rejected(self):
        with self.assertRaises(ValueError):
            self.validator.evaluate(
                self.X_train_raw,
                self.y_train,
            )

    def test_mismatched_feature_and_target_rows_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.evaluate(y=self.y_train.iloc[:-1])

    def test_non_finite_target_raises_value_error(self):
        y = self.y_train.astype(float).copy()
        y.iloc[0] = np.inf

        with self.assertRaises(ValueError):
            self.evaluate(y=y)

    def test_invalid_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            self.validator.evaluate([], self.y_train)

    def test_insufficient_samples_raises_value_error(self):
        with self.assertRaises(ValueError):
            RegressionCrossValidator(
                n_splits=5
            ).evaluate(
                self.X_train_raw.iloc[:4],
                self.y_train.iloc[:4]
            )


if __name__ == "__main__":
    unittest.main()
