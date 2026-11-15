import unittest

import pandas as pd

from src.technical_evaluation.validators.leakage_detector import (
    LeakageDetector,
)


class TestLeakageDetector(unittest.TestCase):

    def setUp(self):
        self.detector = LeakageDetector()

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

    def test_clean_dataset(self):
        result = self.detector.detect(
            self.train, self.test,
            ["age", "income"], "claim_id", "label"
        )
        self.assertEqual(result.status, "PASS")

    def test_target_in_features(self):
        result = self.detector.detect(
            self.train, self.test,
            ["age", "label"], "claim_id", "label"
        )
        self.assertEqual(result.status, "FAIL")

    def test_id_in_features(self):
        result = self.detector.detect(
            self.train, self.test,
            ["claim_id", "age"], "claim_id", "label"
        )
        self.assertEqual(result.status, "FAIL")

    def test_feature_identical_to_target(self):
        train = self.train.copy()
        train["fraud_flag"] = train["label"]

        result = self.detector.detect(
            train, self.test,
            ["age", "fraud_flag"], "claim_id", "label"
        )
        self.assertEqual(result.status, "FAIL")
        self.assertIn(
            "fraud_flag",
            result.checks["target_identical_features"],
        )

    def test_suspicious_feature_name(self):
        train = self.train.copy()
        train["audit_result"] = [1, 1, 0, 0]

        result = self.detector.detect(
            train, self.test,
            ["age", "audit_result"], "claim_id", "label"
        )
        self.assertEqual(result.status, "WARNING")

    def test_overlapping_train_test_ids(self):
        test = self.test.copy()
        test.loc[0, "claim_id"] = 1

        result = self.detector.detect(
            self.train, test,
            ["age", "income"], "claim_id", "label"
        )
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(
            result.checks["train_test_id_overlap_count"], 1
        )

    def test_overlapping_feature_rows_warning(self):
        test = pd.DataFrame({
            "claim_id": [5],
            "age": [20],
            "income": [100],
        })

        result = self.detector.detect(
            self.train, test,
            ["age", "income"], "claim_id", "label"
        )
        self.assertEqual(result.status, "WARNING")

    def test_no_train_test_overlap(self):
        result = self.detector.detect(
            self.train, self.test,
            ["age", "income"], "claim_id", "label"
        )
        self.assertEqual(
            result.checks["train_test_id_overlap"], False
        )
        self.assertEqual(result.status, "PASS")


if __name__ == "__main__":
    unittest.main()
