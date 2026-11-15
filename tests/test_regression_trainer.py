import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor

from src.cleaning.preprocessing import RegressionPreprocessor
from src.training.regression_trainer import RegressionTrainer


class TestRegressionTrainer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": [22, 25, 28, 30, 32, 35, 38, 40, 42, 45,
                    48, 50, 52, 55, 58, 60, 62, 65, 68, 70],
            "experience": [1, 2, 4, 5, 7, 8, 10, 12, 13, 15,
                           17, 19, 20, 22, 24, 25, 27, 29, 30, 32],
            "income": [2000, 2200, 2500, 2700, 3000, 3200, 3500,
                       3700, 3900, 4200, 4500, 4700, 5000, 5200,
                       5500, 5700, 6000, 6200, 6500, 6800]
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

        self.trainer = RegressionTrainer(random_state=42)

    def test_train_all_models_successfully(self):
        result = self.trainer.train(self.preprocessing_result)
        self.assertEqual(len(result.models), 4)
        self.assertEqual(len(result.model_names), 4)

    def test_expected_model_names(self):
        result = self.trainer.train(self.preprocessing_result)

        expected = {
            "linear_regression",
            "ridge",
            "random_forest",
            "extra_trees"
        }

        self.assertEqual(set(result.model_names), expected)

    def test_training_sample_count(self):
        result = self.trainer.train(self.preprocessing_result)
        self.assertEqual(
            result.training_samples,
            len(self.preprocessing_result.y_train)
        )

    def test_feature_count(self):
        result = self.trainer.train(self.preprocessing_result)
        self.assertEqual(
            result.feature_count,
            self.preprocessing_result.X_train.shape[1]
        )

    def test_models_can_predict(self):
        result = self.trainer.train(self.preprocessing_result)

        for model in result.models.values():
            predictions = model.predict(
                self.preprocessing_result.X_test
            )

            self.assertEqual(
                len(predictions),
                len(self.preprocessing_result.y_test)
            )
            self.assertTrue(np.isfinite(predictions).all())

    def test_invalid_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            self.trainer.train(object())

    def test_none_training_data_raises_value_error(self):
        class InvalidResult:
            X_train = None
            y_train = None

        with self.assertRaises(ValueError):
            self.trainer.train(InvalidResult())

    @patch("src.training.regression_trainer.RegressionTrainer._build_models")
    def test_training_continues_when_one_model_fails(self, mock_build_models):
        mock_build_models.return_value = {
            "working_model": DummyRegressor(),
            "failing_model": None
        }

        result = self.trainer.train(self.preprocessing_result)

        self.assertEqual(result.model_names, ["working_model"])
        self.assertEqual(result.failed_models, ["failing_model"])
        self.assertIn("AttributeError", result.errors["failing_model"])

    @patch("src.training.regression_trainer.RegressionTrainer._build_models")
    def test_all_models_failing_raises_runtime_error(self, mock_build_models):
        mock_build_models.return_value = {
            "failing_model_1": None,
            "failing_model_2": None
        }

        with self.assertRaises(RuntimeError):
            self.trainer.train(self.preprocessing_result)


if __name__ == "__main__":
    unittest.main()
