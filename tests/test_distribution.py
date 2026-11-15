import unittest
import pandas as pd

from src.eda.distribution import DistributionAnalyzer


class TestDistributionAnalyzer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "normal": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            "skewed": [1, 1, 1, 2, 2, 3, 4, 8, 12, 20],
            "constant": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            "missing": [None] * 10,
            "quality": [3, 4, 5, 5, 5, 6, 6, 6, 7, 8]
        })

        self.engine = DistributionAnalyzer(self.df)

    def test_numeric_columns(self):
        result = self.engine.analyze_numeric()
        self.assertIn("normal", result)
        self.assertIn("skewed", result)

    def test_skewness_calculation(self):
        result = self.engine.analyze_numeric()
        self.assertIsInstance(result["skewed"]["skewness"], float)

    def test_kurtosis_calculation(self):
        result = self.engine.analyze_numeric()
        self.assertIsInstance(result["normal"]["kurtosis"], float)

    def test_constant_column(self):
        result = self.engine.analyze_numeric()
        self.assertIsNone(result["constant"]["normality"])
        self.assertIsNotNone(result["constant"]["warning"])

    def test_all_missing_column(self):
        result = self.engine.analyze_numeric()
        self.assertEqual(result["missing"]["count"], 0)
        self.assertIsNone(result["missing"]["skewness"])

    def test_target_distribution(self):
        result = self.engine.analyze_target_distribution("quality")
        self.assertEqual(result["count"], 10)
        self.assertEqual(result["unique_values"], 6)
        self.assertAlmostEqual(
            sum(
                item["percentage"]
                for item in result["distribution"].values()
            ),
            100.0
        )

    def test_mixed_type_target_distribution(self):
        dataframe = pd.DataFrame({
            "label": [1, "two", 1, "three", "two"]
        })
        result = DistributionAnalyzer(
            dataframe
        ).analyze_target_distribution("label")

        self.assertEqual(result["count"], 5)
        self.assertEqual(result["unique_values"], 3)
        self.assertAlmostEqual(
            sum(x["percentage"] for x in result["distribution"].values()),
            100.0,
        )

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            self.engine.analyze_target_distribution("unknown")


if __name__ == "__main__":
    unittest.main()
