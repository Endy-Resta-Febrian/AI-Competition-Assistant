import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier

from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)
from src.training.classification_trainer import ClassificationTrainer


class TestClassificationTrainer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": list(range(20, 60)),
            "income": [value * 100 for value in range(40)],
            "region": ["north", "south", None, "east"] * 10,
            "label": [0, 1] * 20,
        })

        self.preprocessing_result = ClassificationPreprocessor(
            random_state=42
        ).prepare(
            self.df,
            target="label",
            feature_roles={
                "numerical": ["age", "income"],
                "categorical": ["region"],
                "ordinal": [],
            },
        )

        self.trainer = ClassificationTrainer(random_state=42)

    def test_train_all_models_successfully(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(len(result.models), 4)
        self.assertEqual(len(result.model_names), 4)
        self.assertEqual(result.failed_models, [])

    def test_expected_model_names(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(
            set(result.model_names),
            {
                "logistic_regression",
                "random_forest",
                "lightgbm",
                "catboost",
            },
        )

    def test_model_input_types_are_correct(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(
            result.model_input_types,
            {
                "logistic_regression": "processed",
                "random_forest": "processed",
                "lightgbm": "processed",
                "catboost": "raw",
            },
        )

    def test_training_sample_count(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(
            result.training_samples,
            len(self.preprocessing_result.y_train),
        )

    def test_feature_count(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(
            result.feature_count,
            self.preprocessing_result.X_train.shape[1],
        )

    def test_models_return_valid_probabilities(self):
        result = self.trainer.train(self.preprocessing_result)

        for model_name, model in result.models.items():
            if result.model_input_types[model_name] == "raw":
                X_test = self.trainer._prepare_catboost_data(
                    self.preprocessing_result.X_test_raw,
                    self.preprocessing_result.categorical_features,
                )
            else:
                X_test = self.preprocessing_result.X_test

            probabilities = model.predict_proba(X_test)

            self.assertEqual(
                probabilities.shape[0],
                X_test.shape[0],
            )
            self.assertTrue(np.isfinite(probabilities).all())
            self.assertTrue(
                ((probabilities >= 0) & (probabilities <= 1)).all()
            )
            self.assertTrue(
                np.allclose(probabilities.sum(axis=1), 1.0)
            )
            self.assertIn(1, model.classes_)

    def test_catboost_uses_native_categorical_features(self):
        result = self.trainer.train(self.preprocessing_result)

        self.assertIn("catboost", result.models)
        self.assertIn(
            "region",
            self.preprocessing_result.categorical_features,
        )

        raw_data = self.trainer._prepare_catboost_data(
            self.preprocessing_result.X_train_raw,
            self.preprocessing_result.categorical_features,
        )

        self.assertTrue(
            raw_data["region"].map(lambda value: isinstance(value, str)).all()
        )
        self.assertFalse(raw_data["region"].isna().any())

    def test_result_contains_positive_label(self):
        result = self.trainer.train(self.preprocessing_result)
        self.assertEqual(result.positive_label, 1)

    def test_invalid_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            self.trainer.train(object())

    def test_none_training_data_raises_value_error(self):
        class InvalidResult:
            X_train = None
            y_train = None

        with self.assertRaises(ValueError):
            self.trainer.train(InvalidResult())

    def test_single_class_target_is_rejected(self):
        class InvalidResult:
            X_train = np.ones((4, 2))
            y_train = np.ones(4)

        with self.assertRaises(ValueError):
            self.trainer.train(InvalidResult())

    def test_missing_positive_label_is_rejected(self):
        class InvalidResult:
            X_train = np.ones((4, 2))
            y_train = np.array([0, 0, 0, 2])

        with self.assertRaises(ValueError):
            self.trainer.train(InvalidResult())

    @patch(
        "src.training.classification_trainer."
        "ClassificationTrainer._build_models"
    )
    def test_training_continues_when_one_model_fails(
        self,
        mock_build_models,
    ):
        mock_build_models.return_value = {
            "working_model": DummyClassifier(strategy="prior"),
            "failing_model": None,
        }

        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(result.model_names, ["working_model"])
        self.assertEqual(result.failed_models, ["failing_model"])
        self.assertEqual(
            result.model_input_types["working_model"],
            "processed",
        )
        self.assertIn("AttributeError", result.errors["failing_model"])

    @patch(
        "src.training.classification_trainer."
        "ClassificationTrainer._build_models"
    )
    def test_all_models_failing_raises_runtime_error(
        self,
        mock_build_models,
    ):
        mock_build_models.return_value = {
            "failing_model_1": None,
            "failing_model_2": None,
        }

        with self.assertRaises(RuntimeError):
            self.trainer.train(self.preprocessing_result)


    def test_train_supports_three_classes(self):
        df = self.df.copy()
        df["label"] = [0, 1, 2, 0] * 10

        preprocessing_result = ClassificationPreprocessor(
            random_state=42
        ).prepare(
            df,
            target="label",
            feature_roles={
                "numerical": ["age", "income"],
                "categorical": ["region"],
                "ordinal": [],
            },
        )

        trainer = ClassificationTrainer(random_state=42)

        with patch.object(
            trainer,
            "_build_models",
            return_value={
                "dummy": DummyClassifier(strategy="prior")
            },
        ):
            result = trainer.train(preprocessing_result)

        model = result.models["dummy"]
        probabilities = model.predict_proba(
            preprocessing_result.X_test
        )

        self.assertEqual(set(model.classes_), {0, 1, 2})
        self.assertEqual(probabilities.shape[1], 3)
        self.assertTrue(
            np.allclose(probabilities.sum(axis=1), 1.0)
        )

    def test_training_result_contains_all_classes(self):
        df = self.df.copy()
        df["label"] = [0, 1, 2, 0] * 10

        preprocessing_result = ClassificationPreprocessor(
            random_state=42
        ).prepare(
            df,
            target="label",
            feature_roles={
                "numerical": ["age", "income"],
                "categorical": ["region"],
                "ordinal": [],
            },
        )

        trainer = ClassificationTrainer(random_state=42)

        with patch.object(
            trainer,
            "_build_models",
            return_value={
                "dummy": DummyClassifier(strategy="prior")
            },
        ):
            result = trainer.train(preprocessing_result)

        self.assertEqual(set(result.classes), {0, 1, 2})

if __name__ == "__main__":
    unittest.main()
