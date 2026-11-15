import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)


class TestClassificationPreprocessor(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": list(range(20, 120)),
            "income": list(range(1000, 1100)),
            "department": [
                "A", "B", "C", "A", "B"
            ] * 20,
            "label": [0, 1] * 50,
        })

        self.preprocessor = ClassificationPreprocessor(
            random_state=42
        )

    def _fixture_roles(self, dataframe, target):
        features = [
            column for column in dataframe.columns
            if column != target
        ]
        numerical = [
            column for column in features
            if pd.api.types.is_numeric_dtype(dataframe[column].dtype)
        ]
        categorical = [
            column for column in features
            if column not in numerical
        ]
        return {
            "numerical": numerical,
            "categorical": categorical,
            "ordinal": [],
        }

    def _prepare(self, *args, **kwargs):
        dataframe = args[0] if args else kwargs.get("df")
        target = kwargs.get("target")

        if "feature_roles" not in kwargs:
            kwargs["feature_roles"] = self._fixture_roles(
                dataframe, target
            )

        return self.preprocessor.prepare(*args, **kwargs)

    def test_prepare_successfully(self):
        result = self._prepare(
            self.df,
            target="label"
        )

        self.assertEqual(len(result.X_train), 70)
        self.assertEqual(len(result.X_validation), 15)
        self.assertEqual(len(result.X_test), 15)

        self.assertEqual(len(result.y_train), 70)
        self.assertEqual(len(result.y_validation), 15)
        self.assertEqual(len(result.y_test), 15)

    def test_stratified_split_preserves_class_distribution(self):
        result = self._prepare(
            self.df,
            target="label"
        )

        for target in [
            result.y_train,
            result.y_validation,
            result.y_test,
        ]:
            self.assertEqual(target.nunique(), 2)

        self.assertAlmostEqual(
            result.y_train.mean(),
            0.5,
            delta=0.03
        )

        self.assertAlmostEqual(
            result.y_validation.mean(),
            0.5,
            delta=0.10
        )

        self.assertAlmostEqual(
            result.y_test.mean(),
            0.5,
            delta=0.10
        )

    def test_raw_splits_preserve_original_features(self):
        result = self._prepare(
            self.df,
            target="label"
        )

        self.assertEqual(
            list(result.X_train_raw.columns),
            ["age", "income", "department"]
        )

        for X, y in [
            (result.X_train_raw, result.y_train),
            (result.X_validation_raw, result.y_validation),
            (result.X_test_raw, result.y_test),
        ]:
            self.assertTrue(X.index.equals(y.index))

        partitions = [
            set(result.X_train_raw.index),
            set(result.X_validation_raw.index),
            set(result.X_test_raw.index),
        ]

        self.assertTrue(partitions[0].isdisjoint(partitions[1]))
        self.assertTrue(partitions[0].isdisjoint(partitions[2]))
        self.assertTrue(partitions[1].isdisjoint(partitions[2]))

    def test_feature_types_are_detected(self):
        result = self._prepare(
            self.df,
            target="label"
        )

        self.assertEqual(
            result.numeric_features,
            ["age", "income"]
        )

        self.assertEqual(
            result.categorical_features,
            ["department"]
        )

    def test_missing_numeric_values_are_imputed(self):
        df = self.df.copy()
        df.loc[0, "age"] = np.nan

        result = self._prepare(
            df,
            target="label"
        )

        processed = np.asarray(result.X_train)

        self.assertTrue(np.isfinite(processed).all())

    def test_numeric_infinities_are_handled(self):
        df = self.df.copy()
        df["age"] = df["age"].astype(float)
        df.loc[0, "age"] = np.inf
        df.loc[1, "age"] = -np.inf

        result = self._prepare(
            df,
            target="label"
        )

        self.assertTrue(
            np.isfinite(np.asarray(result.X_train)).all()
        )

    def test_missing_target_rows_are_dropped(self):
        df = self.df.copy()
        df.loc[0, "label"] = np.nan

        result = self._prepare(
            df,
            target="label"
        )

        self.assertEqual(result.dropped_target_rows, 1)
        self.assertEqual(
            len(result.y_train)
            + len(result.y_validation)
            + len(result.y_test),
            99
        )

    def test_string_binary_target_is_preserved(self):
        df = self.df.copy()
        df["label"] = df["label"].map({
            0: "normal",
            1: "fraud"
        })

        result = self._prepare(
            df,
            target="label"
        )

        self.assertEqual(
            set(result.classes),
            {"normal", "fraud"}
        )

        self.assertEqual(
            set(result.y_train.unique()),
            {"normal", "fraud"}
        )

    def test_preprocessor_fits_training_data_only(self):
        result = self._prepare(
            self.df,
            target="label"
        )

        numeric_pipeline = (
            result.preprocessor.named_transformers_["numeric"]
        )

        scaler = numeric_pipeline.named_steps["scaler"]

        train_age = result.X_train_raw["age"]

        self.assertAlmostEqual(
            scaler.mean_[0],
            train_age.mean()
        )

    def test_build_pipeline_successfully(self):
        pipeline = self.preprocessor.build_pipeline(
            self.df,
            target="label",
            model=LogisticRegression(),
            feature_roles=self._fixture_roles(self.df, "label"),
        )

        X = self.df.drop(columns=["label"])
        y = self.df["label"]

        pipeline.fit(X, y)
        probabilities = pipeline.predict_proba(X)

        self.assertEqual(probabilities.shape, (100, 2))
        self.assertTrue(np.isfinite(probabilities).all())

    def test_duplicate_source_index_is_rejected(self):
        df = self.df.copy()
        df.index = [0] * len(df)

        with self.assertRaisesRegex(ValueError, "Index dataset harus unik"):
            self._prepare(df, target="label")

    def test_invalid_target_raises_error(self):
        with self.assertRaises(ValueError):
            self._prepare(
                self.df,
                target="unknown"
            )

    def test_single_class_raises_error(self):
        df = self.df.copy()
        df["label"] = 0

        with self.assertRaises(ValueError):
            self._prepare(
                df,
                target="label"
            )

    def test_three_class_target_is_supported(self):
        df = self.df.copy()
        df["label"] = [0, 1, 2, 0, 1] * 20

        result = self._prepare(
            df,
            target="label"
        )

        self.assertEqual(set(result.classes), {0, 1, 2})

        for target in [
            result.y_train,
            result.y_validation,
            result.y_test,
        ]:
            self.assertEqual(set(target.unique()), {0, 1, 2})

        self.assertEqual(len(result.y_train), 70)
        self.assertEqual(len(result.y_validation), 15)
        self.assertEqual(len(result.y_test), 15)
    def test_insufficient_class_samples_raise_error(self):
        df = pd.DataFrame({
            "feature": range(10),
            "label": [0] * 8 + [1] * 2,
        })

        with self.assertRaises(ValueError):
            self._prepare(
                df,
                target="label"
            )

    def test_empty_dataset_raises_error(self):
        with self.assertRaises(ValueError):
            self._prepare(
                pd.DataFrame(),
                target="label"
            )


    def test_explicit_feature_roles_handle_numeric_codes_and_ordinal(self):
        df = self.df.copy()
        df["severitylevel"] = [0, 1, 2, 3] * 25

        feature_roles = {
            "categorical": ["age", "department"],
            "ordinal": ["severitylevel"],
            "numerical": ["income"],
        }

        result = self._prepare(
            df,
            target="label",
            feature_roles=feature_roles,
        )

        self.assertEqual(
            result.categorical_features,
            ["age", "department"],
        )
        self.assertEqual(
            result.numeric_features,
            ["income", "severitylevel"],
        )

    def test_explicit_feature_roles_require_all_features(self):
        feature_roles = {
            "categorical": ["department"],
            "ordinal": [],
            "numerical": ["age"],
        }

        with self.assertRaisesRegex(ValueError, "belum mencakup"):
            self._prepare(
                self.df,
                target="label",
                feature_roles=feature_roles,
            )

    def test_explicit_feature_roles_reject_overlapping_columns(self):
        feature_roles = {
            "categorical": ["age", "department"],
            "ordinal": ["age"],
            "numerical": ["income"],
        }

        with self.assertRaisesRegex(ValueError, "tumpang tindih"):
            self._prepare(
                self.df,
                target="label",
                feature_roles=feature_roles,
            )

    def test_explicit_feature_roles_reject_unknown_columns(self):
        feature_roles = {
            "categorical": ["department", "unknown_feature"],
            "ordinal": [],
            "numerical": ["age", "income"],
        }

        with self.assertRaisesRegex(ValueError, "tidak ditemukan"):
            self._prepare(
                self.df,
                target="label",
                feature_roles=feature_roles,
            )

    def test_explicit_numeric_roles_require_numeric_dtype(self):
        df = self.df.copy()
        df["age"] = df["age"].astype(str)

        feature_roles = {
            "categorical": ["department"],
            "ordinal": ["age"],
            "numerical": ["income"],
        }

        with self.assertRaisesRegex(ValueError, "harus bertipe numerik"):
            self._prepare(
                df,
                target="label",
                feature_roles=feature_roles,
            )


if __name__ == "__main__":
    unittest.main()
