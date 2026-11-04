import unittest
import pandas as pd

from src.dataset.quality import DataQualityChecker


class TestDataQuality(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "feature": [1, 2, 2, 100, None],
            "category": ["A", "B", "B", "A", "A"],
            "constant": [1, 1, 1, 1, 1],
            "quality": [5, 6, 6, 7, 5]
        })

        self.checker = DataQualityChecker(self.df)

    def test_missing_values(self):
        result = self.checker.check_missing()
        self.assertEqual(result["feature"]["count"], 1)

    def test_duplicates(self):
        result = self.checker.check_duplicates()
        self.assertEqual(result["duplicate_rows"], 1)

    def test_constant_columns(self):
        result = self.checker.check_constant_columns()
        self.assertIn("constant", result)

    def test_outlier_detection(self):
        result = self.checker.check_outliers()
        self.assertIn("feature", result)
        self.assertGreater(result["feature"]["outlier_count"], 0)

    def test_leakage_name_check(self):
        df = self.df.copy()
        df["predicted_quality"] = [5, 6, 6, 7, 5]

        checker = DataQualityChecker(df)
        result = checker.check_potential_leakage("quality")

        self.assertTrue(
            any(x["column"] == "predicted_quality" for x in result)
        )

    def test_percentage_is_python_float(self):
        result = self.checker.check_duplicates()
        self.assertIsInstance(result["percentage"], float)


if __name__ == "__main__":
    unittest.main()
