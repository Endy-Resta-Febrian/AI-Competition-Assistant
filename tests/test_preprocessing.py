import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.cleaning.preprocessing import RegressionPreprocessor


class TestRegressionPreprocessor(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": [
                20, 22, 24, np.nan, 28,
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

        self.feature_roles = {
            "numerical": ["age", "experience"],
            "categorical": ["department"],
            "ordinal": [],
        }

    def _prepare(self, dataframe, target):
        return RegressionPreprocessor().prepare(
            dataframe,
            target=target,
            feature_roles=self.feature_roles,
        )

    def test_prepare_successfully(self):
        result = self._prepare(
            self.df,
            target="income"
        )

        self.assertEqual(len(result.X_train), 14)
        self.assertEqual(len(result.X_validation), 3)
        self.assertEqual(len(result.X_test), 3)
        self.assertEqual(len(result.y_train), 14)
        self.assertEqual(len(result.y_validation), 3)
        self.assertEqual(len(result.y_test), 3)

    def test_raw_feature_splits_are_preserved(self):
        result = self._prepare(
            self.df,
            target="income"
        )

        self.assertIsInstance(result.X_train_raw, pd.DataFrame)
        self.assertIsInstance(result.X_validation_raw, pd.DataFrame)
        self.assertIsInstance(result.X_test_raw, pd.DataFrame)

        self.assertEqual(
            list(result.X_train_raw.columns),
            ["age", "experience", "department"]
        )

        self.assertEqual(
            len(result.X_train_raw),
            len(result.y_train)
        )
        self.assertEqual(
            len(result.X_validation_raw),
            len(result.y_validation)
        )
        self.assertEqual(
            len(result.X_test_raw),
            len(result.y_test)
        )

        self.assertTrue(
            result.X_train_raw.index.equals(result.y_train.index)
        )
        self.assertTrue(
            result.X_validation_raw.index.equals(
                result.y_validation.index
            )
        )
        self.assertTrue(
            result.X_test_raw.index.equals(result.y_test.index)
        )

        train_indices = set(result.X_train_raw.index)
        validation_indices = set(result.X_validation_raw.index)
        test_indices = set(result.X_test_raw.index)

        self.assertTrue(train_indices.isdisjoint(validation_indices))
        self.assertTrue(train_indices.isdisjoint(test_indices))
        self.assertTrue(validation_indices.isdisjoint(test_indices))

        pd.testing.assert_frame_equal(
            result.X_train_raw,
            self.df.loc[result.X_train_raw.index, [
                "age", "experience", "department"
            ]]
        )

    def test_numeric_and_categorical_features_detected(self):
        result = self._prepare(
            self.df,
            target="income"
        )

        self.assertEqual(
            result.numeric_features,
            ["age", "experience"]
        )

        self.assertEqual(
            result.categorical_features,
            ["department"]
        )

    def test_missing_numeric_values_are_imputed(self):
        result = self._prepare(
            self.df,
            target="income"
        )

        self.assertTrue(
            np.isfinite(result.X_train.toarray()
                        if hasattr(result.X_train, "toarray")
                        else result.X_train).all()
        )

    def test_target_missing_rows_are_dropped(self):
        df = self.df.copy()
        df["income"] = df["income"].astype("object")
        df.loc[0, "income"] = np.nan
        df.loc[1, "income"] = "invalid"

        result = self._prepare(
            df,
            target="income"
        )

        self.assertEqual(result.dropped_target_rows, 2)
        self.assertEqual(
            len(result.y_train) + len(result.y_validation) + len(result.y_test),
            18
        )

    def test_scaler_fits_training_data_only(self):
        result = self._prepare(
            self.df,
            target="income"
        )

        numeric_pipeline = (
            result.preprocessor
            .named_transformers_["numeric"]
        )

        scaler = numeric_pipeline.named_steps["scaler"]

        expected_mean = (
            result.y_train.index.to_series()
        )

        train_age = self.df.loc[
            expected_mean.index, "age"
        ]

        expected_mean_after_imputation = (
            train_age.fillna(train_age.median()).mean()
        )

        self.assertAlmostEqual(
            scaler.mean_[0],
            expected_mean_after_imputation
        )

    def test_build_pipeline_handles_numeric_infinity(self):
        df = self.df.copy()
        df.loc[0, "age"] = np.inf
        df.loc[1, "age"] = -np.inf

        pipeline = RegressionPreprocessor().build_pipeline(
            df,
            target="income",
            model=LinearRegression(),
            feature_roles=self.feature_roles,
        )

        X = df.drop(columns=["income"])
        y = df["income"]

        pipeline.fit(X, y)
        predictions = pipeline.predict(X)

        self.assertEqual(len(predictions), len(df))
        self.assertTrue(np.isfinite(predictions).all())

    def test_duplicate_source_index_is_rejected(self):
        df = self.df.copy()
        df.index = [0] * len(df)

        with self.assertRaisesRegex(ValueError, "Index dataset harus unik"):
            self._prepare(df, target="income")

    def test_invalid_target_raises_error(self):
        with self.assertRaises(ValueError):
            self._prepare(
                self.df,
                target="unknown"
            )

    def test_empty_dataset_raises_error(self):
        with self.assertRaises(ValueError):
            self._prepare(
                pd.DataFrame(),
                target="income"
            )

    def test_unsupported_feature_type_raises_error(self):
        df = self.df.copy()
        df["created_at"] = pd.date_range(
            "2026-01-01",
            periods=len(df)
        )

        with self.assertRaises(ValueError):
            self._prepare(
                df,
                target="income"
            )


if __name__ == "__main__":
    unittest.main()
