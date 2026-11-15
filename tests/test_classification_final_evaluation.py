import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)
from src.evaluation.classification_final_evaluation import (
    ClassificationFinalEvaluator,
)
from src.evaluation.classification_model_comparison import (
    ClassificationTrainerInput,
)


class RawProbabilityClassifier(ClassifierMixin, BaseEstimator):

    def fit(self, X, y, cat_features=None):
        self.classes_ = np.unique(y)
        self.cat_features_ = list(cat_features or [])
        self.feature_count_ = X.shape[1]
        return self

    def predict_proba(self, X):
        positive = 0.2 + 0.6 * (
            (np.arange(len(X)) % 7) / 6
        )
        return np.column_stack([
            1.0 - positive,
            positive,
        ])


class ControlledProbabilityClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, mode="valid", reverse_classes=False):
        self.mode = mode
        self.reverse_classes = reverse_classes

    def fit(self, X, y):
        self.classes_ = np.unique(y)

        if self.reverse_classes:
            self.classes_ = self.classes_[::-1]

        return self

    def predict_proba(self, X):
        size = len(X)
        probabilities = np.tile(
            np.array([[0.7, 0.3]]),
            (size, 1),
        )

        if self.mode == "nan":
            probabilities[0, 0] = np.nan
        elif self.mode == "infinity":
            probabilities[0, 0] = np.inf
        elif self.mode == "negative":
            probabilities[0, 0] = -0.1
            probabilities[0, 1] = 1.1
        elif self.mode == "above_one":
            probabilities[0, 0] = 1.1
            probabilities[0, 1] = -0.1
        elif self.mode == "bad_sum":
            probabilities[0] = [0.2, 0.2]
        elif self.mode == "wrong_rows":
            return probabilities[:-1]
        elif self.mode == "wrong_columns":
            return probabilities[:, :1]
        elif self.mode == "one_dimension":
            return probabilities[:, 1]

        return probabilities


class TestClassificationFinalEvaluator(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)
        size = 240

        X = pd.DataFrame({
            "age": rng.integers(18, 70, size),
            "claim_amount": rng.uniform(100, 10000, size),
            "facility_type": rng.choice(
                ["A", "B", "C"],
                size=size,
            ),
        })

        y = pd.Series(
            np.tile([0, 1], size // 2),
            index=X.index,
            name="label",
        )

        self.feature_roles = {
            "categorical": ["facility_type"],
            "ordinal": [],
            "numerical": ["age", "claim_amount"],
        }

        self.preprocessing_result = (
            ClassificationPreprocessor(
                random_state=42,
            ).prepare(
                pd.concat([X, y], axis=1),
                "label",
                feature_roles=self.feature_roles,
            )
        )

        self.selection_result = SimpleNamespace(
            task_type="binary",
            selected_model_name="dummy",
            audit_fraction=0.05,
        )

        self.evaluator = ClassificationFinalEvaluator(
            audit_fraction=0.05,
        )

    def _processed_training_result(self):
        model = DummyClassifier(strategy="prior")
        model.fit(
            self.preprocessing_result.X_train,
            self.preprocessing_result.y_train,
        )

        return SimpleNamespace(
            models={"dummy": model},
            model_input_types={"dummy": "processed"},
            positive_label=1,
        )

    def _raw_training_result(self):
        model = RawProbabilityClassifier()

        X_raw = ClassificationTrainerInput.prepare_raw(
            self.preprocessing_result.X_train_raw,
            self.preprocessing_result.categorical_features,
        )

        model.fit(
            X_raw,
            self.preprocessing_result.y_train.to_numpy(),
            cat_features=self.preprocessing_result.categorical_features,
        )

        return SimpleNamespace(
            models={"dummy": model},
            model_input_types={"dummy": "raw"},
            positive_label=1,
        )

    def test_processed_model_evaluation(self):
        result = self.evaluator.evaluate(
            self.selection_result,
            self._processed_training_result(),
            self.preprocessing_result,
        )

        self.assertEqual(result.model_input_type, "processed")
        self.assertIsNotNone(result.pipeline)
        self.assertEqual(
            result.training_samples,
            len(self.preprocessing_result.X_train_raw)
            + len(self.preprocessing_result.X_validation_raw),
        )
        self.assertEqual(
            result.holdout_samples,
            len(self.preprocessing_result.X_test_raw),
        )
        self.assertEqual(
            len(result.probabilities),
            result.holdout_samples,
        )
        self.assertEqual(
            result.probabilities.name,
            "fraud_probability",
        )
        self.assertTrue(
            result.probabilities.between(0, 1).all()
        )
        self.assertIn(
            "normalized_recall_at_k",
            result.metrics,
        )

    def test_raw_model_evaluation(self):
        result = self.evaluator.evaluate(
            self.selection_result,
            self._raw_training_result(),
            self.preprocessing_result,
        )

        self.assertEqual(result.model_input_type, "raw")
        self.assertIsNone(result.pipeline)
        self.assertIsInstance(
            result.model,
            RawProbabilityClassifier,
        )
        self.assertEqual(
            result.model.cat_features_,
            self.preprocessing_result.categorical_features,
        )
        self.assertEqual(
            result.feature_count,
            self.preprocessing_result.X_train_raw.shape[1],
        )
        self.assertTrue(
            result.probabilities.between(0, 1).all()
        )

    def test_original_model_is_not_modified(self):
        training_result = self._processed_training_result()
        original_model = training_result.models["dummy"]
        original_classes = original_model.classes_.copy()
        original_feature_count = original_model.n_features_in_

        result = self.evaluator.evaluate(
            self.selection_result,
            training_result,
            self.preprocessing_result,
        )

        final_model = result.pipeline.named_steps["model"]

        self.assertIsNot(final_model, original_model)
        np.testing.assert_array_equal(
            original_model.classes_,
            original_classes,
        )
        self.assertEqual(
            original_model.n_features_in_,
            original_feature_count,
        )

    def test_invalid_audit_fraction_is_rejected(self):
        invalid_selection = SimpleNamespace(
            task_type="binary",
            selected_model_name="dummy",
            audit_fraction=0.10,
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                invalid_selection,
                self._processed_training_result(),
                self.preprocessing_result,
            )

    def test_invalid_audit_fraction_types_and_ranges_are_rejected(self):
        invalid_values = [
            True,
            np.bool_(True),
            "0.05",
            0,
            -0.1,
            1.1,
            np.nan,
            np.inf,
            -np.inf,
        ]

        evaluator = ClassificationFinalEvaluator(
            audit_fraction=1.0,
        )
        training_result = self._processed_training_result()

        for invalid_value in invalid_values:
            with self.subTest(audit_fraction=invalid_value):
                invalid_selection = SimpleNamespace(
                    task_type="binary",
                    selected_model_name="dummy",
                    audit_fraction=invalid_value,
                )

                with self.assertRaises(ValueError):
                    evaluator.evaluate(
                        invalid_selection,
                        training_result,
                        self.preprocessing_result,
                    )

    def test_duplicate_holdout_index_is_rejected(self):
        preprocessing = self.preprocessing_result
        duplicated_index = preprocessing.X_test_raw.index.to_list()
        duplicated_index[1] = duplicated_index[0]

        preprocessing.X_test_raw.index = duplicated_index
        preprocessing.y_test.index = duplicated_index

        with self.assertRaisesRegex(ValueError, "harus unik"):
            self.evaluator.evaluate(
                self.selection_result,
                self._processed_training_result(),
                preprocessing,
            )

    def test_overlapping_train_and_holdout_index_is_rejected(self):
        preprocessing = self.preprocessing_result
        holdout_index = preprocessing.X_test_raw.index.to_list()
        holdout_index[0] = preprocessing.X_train_raw.index[0]

        preprocessing.X_test_raw.index = holdout_index
        preprocessing.y_test.index = holdout_index

        with self.assertRaisesRegex(ValueError, "tumpang tindih"):
            self.evaluator.evaluate(
                self.selection_result,
                self._processed_training_result(),
                preprocessing,
            )

    def test_holdout_class_mismatch_is_rejected(self):
        preprocessing = self.preprocessing_result
        preprocessing.y_test = pd.Series(
            np.zeros(len(preprocessing.y_test), dtype=int),
            index=preprocessing.X_test_raw.index,
            name=preprocessing.y_test.name,
        )

        with self.assertRaisesRegex(ValueError, "tepat dua kelas"):
            self.evaluator.evaluate(
                self.selection_result,
                self._processed_training_result(),
                preprocessing,
            )

    def test_unknown_positive_label_is_rejected(self):
        training_result = self._processed_training_result()
        training_result.positive_label = 9

        with self.assertRaisesRegex(ValueError, "positive_label"):
            self.evaluator.evaluate(
                self.selection_result,
                training_result,
                self.preprocessing_result,
            )

    def test_invalid_probability_outputs_are_rejected(self):
        modes_and_errors = [
            ("nan", "non-finite"),
            ("infinity", "non-finite"),
            ("negative", "rentang 0-1"),
            ("above_one", "rentang 0-1"),
            ("bad_sum", "(?i)jumlah probabilitas"),
            ("wrong_rows", "Dimensi"),
            ("wrong_columns", "Dimensi"),
            ("one_dimension", "dua dimensi"),
        ]

        for mode, expected_error in modes_and_errors:
            with self.subTest(mode=mode):
                model = ControlledProbabilityClassifier(mode=mode)
                model.fit(
                    self.preprocessing_result.X_train,
                    self.preprocessing_result.y_train,
                )

                training_result = SimpleNamespace(
                    models={"dummy": model},
                    model_input_types={"dummy": "processed"},
                    positive_label=1,
                )

                with self.assertRaisesRegex(
                    ValueError,
                    expected_error,
                ):
                    self.evaluator.evaluate(
                        self.selection_result,
                        training_result,
                        self.preprocessing_result,
                    )

    def test_estimator_class_order_mismatch_is_rejected(self):
        training_result = self._processed_training_result()
        model = training_result.models["dummy"]
        model.classes_ = model.classes_[::-1]

        with self.assertRaisesRegex(ValueError, "Kelas estimator"):
            self.evaluator.evaluate(
                self.selection_result,
                training_result,
                self.preprocessing_result,
            )

    def test_final_model_class_order_change_is_rejected(self):
        model = ControlledProbabilityClassifier(
            reverse_classes=True,
        )
        model.classes_ = np.array([0, 1])

        training_result = SimpleNamespace(
            models={"dummy": model},
            model_input_types={"dummy": "processed"},
            positive_label=1,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Kelas model final berubah",
        ):
            self.evaluator.evaluate(
                self.selection_result,
                training_result,
                self.preprocessing_result,
            )

    def test_missing_selected_model_is_rejected(self):
        invalid_selection = SimpleNamespace(
            task_type="binary",
            selected_model_name="missing",
            audit_fraction=0.05,
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                invalid_selection,
                self._processed_training_result(),
                self.preprocessing_result,
            )


if __name__ == "__main__":
    unittest.main()
