import unittest
import pandas as pd

from src.eda.descriptive import DescriptiveStatistics


class TestDescriptiveStatistics(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "age": [20, 30, 40, 50],
            "salary": [1000, 2000, 3000, 4000],
            "department": ["IT", "HR", "IT", "Finance"],
            "constant": [1, 1, 1, 1],
            "missing": [None, None, None, None]
        })

        self.engine = DescriptiveStatistics(self.df)

    def test_numeric_statistics(self):
        result = self.engine.analyze_numeric()

        self.assertAlmostEqual(
            result["age"]["statistics"]["mean"], 35.0
        )

        self.assertEqual(
            result["age"]["statistics"]["median"], 35.0
        )

    def test_numeric_missing_values(self):
        result = self.engine.analyze()

        self.assertEqual(
            result["all_missing_columns"]["missing"]["missing"],
            4
        )

        self.assertIsNone(
            result["all_missing_columns"]["missing"]["statistics"]
        )

    def test_constant_column(self):
        result = self.engine.analyze_numeric()

        self.assertEqual(
            result["constant"]["warning"], "Kolom konstan."
        )

    def test_categorical_statistics(self):
        result = self.engine.analyze_categorical()

        self.assertEqual(
            result["department"]["unique"], 3
        )

        self.assertEqual(
            result["department"]["top_values"]["IT"], 2
        )

    def test_dataset_shape(self):
        result = self.engine.analyze()

        self.assertEqual(result["dataset"]["rows"], 4)
        self.assertEqual(result["dataset"]["columns"], 5)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            DescriptiveStatistics([1, 2, 3])

    def test_empty_dataframe(self):
        with self.assertRaises(ValueError):
            DescriptiveStatistics(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
