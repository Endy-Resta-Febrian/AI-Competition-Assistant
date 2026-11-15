import unittest
import pandas as pd

from src.technical_evaluation.validators.dataset_integrity import (
    DatasetIntegrityValidator,
)


class TestDatasetIntegrityValidator(unittest.TestCase):

    def setUp(self):
        self.validator = DatasetIntegrityValidator()
        self.train = pd.DataFrame({
            "claim_id": [1, 2, 3, 4],
            "age": [20, 30, 40, 50],
            "income": [100, 200, 300, 400],
            "label": [0, 1, 0, 1],
        })
        self.test = pd.DataFrame({
            "claim_id": [5, 6],
            "age": [25, 35],
            "income": [150, 250],
        })

    def test_valid_datasets(self):
        result = self.validator.validate(
            self.train, self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "PASS")

    def test_empty_training_dataset(self):
        result = self.validator.validate(
            pd.DataFrame(), self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")

    def test_missing_target_column(self):
        result = self.validator.validate(
            self.train.drop(columns=["label"]),
            self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")

    def test_duplicate_training_ids(self):
        train = self.train.copy()
        train.loc[1, "claim_id"] = 1
        result = self.validator.validate(
            train, self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")

    def test_missing_feature_values_warning(self):
        train = self.train.copy()
        train.loc[0, "age"] = None
        result = self.validator.validate(
            train, self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "WARNING")

    def test_single_class_target(self):
        train = self.train.copy()
        train["label"] = 1
        result = self.validator.validate(
            train, self.test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")

    def test_feature_mismatch(self):
        test = self.test.drop(columns=["income"])
        result = self.validator.validate(
            self.train, test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")

    def test_target_leakage_in_test(self):
        test = self.test.copy()
        test["label"] = [0, 1]
        result = self.validator.validate(
            self.train, test, "claim_id", "label", "classification"
        )
        self.assertEqual(result.status, "FAIL")


if __name__ == "__main__":
    unittest.main()
