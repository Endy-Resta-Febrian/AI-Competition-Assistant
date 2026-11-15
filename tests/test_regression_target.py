import unittest

import pandas as pd

from src.eda.regression_target import RegressionTargetAnalyzer


class TestRegressionTargetAnalyzer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "feature": list(range(1, 11)),
            "income": [2, 4, 6, 8, 10, 12, 14, 16, 18, 100]
        })

    def test_basic_statistics(self):
        result = RegressionTargetAnalyzer(
            self.df, "income"
        ).analyze()

        self.assertTrue(result["available"])
        self.assertEqual(result["statistics"]["count"], 10)
        self.assertEqual(result["statistics"]["minimum"], 2.0)
        self.assertEqual(result["statistics"]["maximum"], 100.0)
        self.assertIsNotNone(result["statistics"]["mean"])

    def test_outlier_detection(self):
        result = RegressionTargetAnalyzer(
            self.df, "income"
        ).analyze()

        outliers = result["outlier_analysis"]

        self.assertEqual(outliers["method"], "IQR")
        self.assertEqual(outliers["count"], 1)
        self.assertGreater(outliers["percentage"], 0)

    def test_feature_correlation(self):
        result = RegressionTargetAnalyzer(
            self.df, "income"
        ).analyze()

        correlation = result["feature_correlations"]["feature"]

        self.assertIsNotNone(correlation["correlation"])
        self.assertGreater(correlation["correlation"], 0)
        self.assertEqual(correlation["sample_size"], 10)

    def test_missing_target_values(self):
        df = pd.DataFrame({
            "feature": [1, 2, 3, 4],
            "target": [10, 20, None, 40]
        })

        result = RegressionTargetAnalyzer(
            df, "target"
        ).analyze()

        self.assertEqual(result["statistics"]["count"], 3)
        self.assertEqual(result["statistics"]["missing_count"], 1)

    def test_nonnumeric_target(self):
        df = pd.DataFrame({
            "feature": [1, 2, 3],
            "target": ["low", "medium", "high"]
        })

        result = RegressionTargetAnalyzer(
            df, "target"
        ).analyze()

        self.assertFalse(result["available"])
        self.assertEqual(result["invalid_count"], 3)

    def test_constant_target(self):
        df = pd.DataFrame({
            "feature": [1, 2, 3, 4],
            "target": [5, 5, 5, 5]
        })

        result = RegressionTargetAnalyzer(
            df, "target"
        ).analyze()

        self.assertTrue(result["available"])
        self.assertIsNone(
            result["feature_correlations"]["feature"]["correlation"]
        )

    def test_missing_target_column(self):
        with self.assertRaises(ValueError):
            RegressionTargetAnalyzer(
                self.df, "unknown"
            )


if __name__ == "__main__":
    unittest.main()
