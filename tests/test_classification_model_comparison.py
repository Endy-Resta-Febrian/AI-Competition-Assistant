import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.evaluation.classification_model_comparison import (
    ClassificationModelComparison,
)


class FakeModel:

    def __init__(self, probabilities, classes=(0, 1)):
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.classes_ = np.asarray(classes)

    def predict_proba(self, X):
        return self.probabilities


class FailingModel:

    def predict_proba(self, X):
        raise RuntimeError("Simulated prediction failure")




class InputCheckingModel:

    def __init__(self, expected_type, probabilities, classes=(0, 1)):
        self.expected_type = expected_type
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.classes_ = np.asarray(classes)
        self.received_input = None

    def predict_proba(self, X):
        self.received_input = X

        if self.expected_type == "raw":
            if not isinstance(X, pd.DataFrame):
                raise TypeError("Expected raw DataFrame input.")
        elif self.expected_type == "processed":
            if isinstance(X, pd.DataFrame):
                raise TypeError("Expected processed matrix input.")

        return self.probabilities


class TestClassificationModelComparison(unittest.TestCase):

    def setUp(self):
        self.X_validation = np.zeros((20, 3))
        self.y_validation = np.array([1, 0] * 10)

        positive_first = np.column_stack([
            np.where(self.y_validation == 1, 0.95, 0.05),
            np.where(self.y_validation == 1, 0.05, 0.95),
        ])

        negative_first = np.column_stack([
            np.where(self.y_validation == 0, 0.95, 0.05),
            np.where(self.y_validation == 0, 0.05, 0.95),
        ])

        self.good_model = FakeModel(
            positive_first,
            classes=(1, 0),
        )

        self.bad_model = FakeModel(
            negative_first,
            classes=(0, 1),
        )

        self.training_result = SimpleNamespace(
            models={
                "good_model": self.good_model,
                "bad_model": self.bad_model,
            },
            positive_label=1,
        )

        self.preprocessing_result = SimpleNamespace(
            X_validation=self.X_validation,
            y_validation=self.y_validation,
        )



    def test_routes_raw_input_to_catboost(self):
        raw_model = InputCheckingModel("raw", self.good_model.probabilities)

        raw_validation = pd.DataFrame({
            "age": [30] * 20,
            "region": ["north", None] * 10,
        })

        training_result = SimpleNamespace(
            models={"catboost": raw_model},
            positive_label=1,
            model_input_types={"catboost": "raw"},
        )

        preprocessing_result = SimpleNamespace(
            X_validation=self.X_validation,
            X_validation_raw=raw_validation,
            y_validation=self.y_validation,
            categorical_features=["region"],
        )

        result = ClassificationModelComparison(
            audit_fraction=0.2
        ).compare(training_result, preprocessing_result)

        self.assertEqual(result.evaluated_models, ["catboost"])
        self.assertIsInstance(raw_model.received_input, pd.DataFrame)
        self.assertEqual(
            raw_model.received_input["region"].tolist(),
            ["north", "__missing__"] * 10,
        )

    def test_routes_processed_input_to_other_models(self):
        model_names = [
            "logistic_regression",
            "random_forest",
            "lightgbm",
        ]

        models = {
            name: InputCheckingModel(
                "processed",
                self.good_model.probabilities,
            )
            for name in model_names
        }

        training_result = SimpleNamespace(
            models=models,
            positive_label=1,
            model_input_types={
                name: "processed" for name in model_names
            },
        )

        result = ClassificationModelComparison(
            audit_fraction=0.2
        ).compare(training_result, self.preprocessing_result)

        self.assertEqual(set(result.evaluated_models), set(model_names))

        for model in models.values():
            self.assertIs(model.received_input, self.X_validation)

    def test_selects_best_model_by_normalized_recall(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        result = comparator.compare(
            self.training_result,
            self.preprocessing_result,
        )

        self.assertEqual(
            result.best_model_name,
            "good_model",
        )

        self.assertEqual(
            result.comparison_table.iloc[0]["model_name"],
            "good_model",
        )

    def test_uses_positive_label_position_from_model_classes(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        result = comparator.compare(
            SimpleNamespace(
                models={"reversed_classes": self.good_model},
                positive_label=1,
            ),
            self.preprocessing_result,
        )

        metrics = result.best_model_metrics

        self.assertEqual(
            metrics["normalized_recall_at_k"],
            1.0,
        )

        self.assertEqual(
            metrics["positive_label"],
            1,
        )

    def test_returns_expected_result_attributes(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        result = comparator.compare(
            self.training_result,
            self.preprocessing_result,
        )

        self.assertIn("good_model", result.evaluated_models)
        self.assertIn("bad_model", result.evaluated_models)
        self.assertEqual(result.failed_models, [])
        self.assertEqual(result.errors, {})
        self.assertIsInstance(
            result.comparison_table,
            type(__import__("pandas").DataFrame()),
        )

    def test_records_failed_model_and_continues(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        training_result = SimpleNamespace(
            models={
                "good_model": self.good_model,
                "failed_model": FailingModel(),
            },
            positive_label=1,
        )

        result = comparator.compare(
            training_result,
            self.preprocessing_result,
        )

        self.assertEqual(
            result.evaluated_models,
            ["good_model"],
        )

        self.assertEqual(
            result.failed_models,
            ["failed_model"],
        )

        self.assertIn("RuntimeError", result.errors["failed_model"])

    def test_raises_when_all_models_fail(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        training_result = SimpleNamespace(
            models={"failed_model": FailingModel()},
            positive_label=1,
        )

        with self.assertRaises(RuntimeError):
            comparator.compare(
                training_result,
                self.preprocessing_result,
            )

    def test_rejects_invalid_audit_fraction(self):
        for value in [0, -0.1, 1.1, True, None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ClassificationModelComparison(
                        audit_fraction=value
                    )

    def test_rejects_missing_training_models_attribute(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        with self.assertRaises(TypeError):
            comparator.compare(
                SimpleNamespace(),
                self.preprocessing_result,
            )

    def test_rejects_missing_validation_attribute(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        with self.assertRaises(TypeError):
            comparator.compare(
                self.training_result,
                SimpleNamespace(X_validation=self.X_validation),
            )

    def test_rejects_none_validation_data(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        preprocessing_result = SimpleNamespace(
            X_validation=None,
            y_validation=self.y_validation,
        )

        with self.assertRaises(ValueError):
            comparator.compare(
                self.training_result,
                preprocessing_result,
            )

    def test_rejects_empty_validation_data(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        preprocessing_result = SimpleNamespace(
            X_validation=np.empty((0, 3)),
            y_validation=np.array([]),
        )

        with self.assertRaises(ValueError):
            comparator.compare(
                self.training_result,
                preprocessing_result,
            )

    def test_rejects_mismatched_validation_rows(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        preprocessing_result = SimpleNamespace(
            X_validation=np.zeros((10, 3)),
            y_validation=self.y_validation,
        )

        with self.assertRaises(ValueError):
            comparator.compare(
                self.training_result,
                preprocessing_result,
            )

    def test_rejects_validation_without_features(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        preprocessing_result = SimpleNamespace(
            X_validation=np.empty((20, 0)),
            y_validation=self.y_validation,
        )

        with self.assertRaises(ValueError):
            comparator.compare(
                self.training_result,
                preprocessing_result,
            )

    def test_rejects_non_one_dimensional_target(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        preprocessing_result = SimpleNamespace(
            X_validation=self.X_validation,
            y_validation=self.y_validation.reshape(-1, 1),
        )

        with self.assertRaises(ValueError):
            comparator.compare(
                self.training_result,
                preprocessing_result,
            )

    def test_records_model_without_predict_proba(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        training_result = SimpleNamespace(
            models={"invalid_model": object()},
            positive_label=1,
        )

        with self.assertRaises(RuntimeError):
            comparator.compare(
                training_result,
                self.preprocessing_result,
            )

    def test_records_model_without_positive_class(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        invalid_model = FakeModel(
            np.full((20, 2), 0.5),
            classes=(0, 2),
        )

        training_result = SimpleNamespace(
            models={"invalid_model": invalid_model},
            positive_label=1,
        )

        with self.assertRaises(RuntimeError):
            comparator.compare(
                training_result,
                self.preprocessing_result,
            )

    def test_rejects_wrong_probability_row_count(self):
        comparator = ClassificationModelComparison(
            audit_fraction=0.2
        )

        invalid_model = FakeModel(
            np.full((10, 2), 0.5),
            classes=(0, 1),
        )

        training_result = SimpleNamespace(
            models={"invalid_model": invalid_model},
            positive_label=1,
        )

        with self.assertRaises(RuntimeError):
            comparator.compare(
                training_result,
                self.preprocessing_result,
            )


    def test_multiclass_comparison_uses_macro_f1(self):
        y_true = np.array([0, 1, 2] * 10)
        X = np.zeros((30, 2))

        probabilities = np.full((30, 3), 0.05)
        for index, label in enumerate(y_true):
            probabilities[index, label] = 0.90

        model = FakeModel(
            probabilities,
            classes=(0, 1, 2),
        )

        training_result = SimpleNamespace(
            models={"multiclass_model": model},
            classes=[0, 1, 2],
            positive_label=1,
        )

        preprocessing_result = SimpleNamespace(
            X_validation=X,
            y_validation=y_true,
        )

        result = ClassificationModelComparison().compare(
            training_result,
            preprocessing_result,
        )

        self.assertEqual(result.task_type, "multiclass")
        self.assertEqual(result.best_model_name, "multiclass_model")
        self.assertAlmostEqual(
            result.best_model_metrics["macro_f1"],
            1.0,
        )
        self.assertIn("weighted_f1", result.best_model_metrics)
        self.assertIn("log_loss", result.best_model_metrics)
        self.assertNotIn(
            "normalized_recall_at_k",
            result.best_model_metrics,
        )

    def test_multiclass_respects_model_class_probability_order(self):
        y_true = np.array([0, 1, 2] * 10)
        X = np.zeros((30, 2))

        # Kolom probabilitas mengikuti classes_ = [2, 0, 1].
        probabilities = np.zeros((30, 3))
        for index, label in enumerate(y_true):
            column = {2: 0, 0: 1, 1: 2}[label]
            probabilities[index, column] = 1.0

        model = FakeModel(
            probabilities,
            classes=(2, 0, 1),
        )

        training_result = SimpleNamespace(
            models={"reordered_model": model},
            classes=[0, 1, 2],
        )

        preprocessing_result = SimpleNamespace(
            X_validation=X,
            y_validation=y_true,
        )

        result = ClassificationModelComparison().compare(
            training_result,
            preprocessing_result,
        )

        self.assertEqual(result.evaluated_models, ["reordered_model"])
        self.assertAlmostEqual(
            result.best_model_metrics["macro_f1"],
            1.0,
        )

    def test_multiclass_rejects_model_with_missing_class(self):
        y_true = np.array([0, 1, 2] * 10)
        X = np.zeros((30, 2))
        probabilities = np.full((30, 2), 0.5)

        model = FakeModel(
            probabilities,
            classes=(0, 1),
        )

        training_result = SimpleNamespace(
            models={"invalid_model": model},
            classes=[0, 1, 2],
        )

        preprocessing_result = SimpleNamespace(
            X_validation=X,
            y_validation=y_true,
        )

        with self.assertRaises(RuntimeError):
            ClassificationModelComparison().compare(
                training_result,
                preprocessing_result,
            )

    def test_multiclass_comparison_rejects_invalid_probability_sums(self):
        y_true = np.array([0, 1, 2] * 10)
        X = np.zeros((30, 2))
        probabilities = np.full((30, 3), 0.5)

        model = FakeModel(
            probabilities,
            classes=(0, 1, 2),
        )

        training_result = SimpleNamespace(
            models={"invalid_model": model},
            classes=[0, 1, 2],
        )

        preprocessing_result = SimpleNamespace(
            X_validation=X,
            y_validation=y_true,
        )

        with self.assertRaises(RuntimeError):
            ClassificationModelComparison().compare(
                training_result,
                preprocessing_result,
            )


if __name__ == "__main__":
    unittest.main()
