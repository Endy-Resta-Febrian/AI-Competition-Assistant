import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.prediction_analysis import PredictionAnalysis


class TestPredictionAnalysis(unittest.TestCase):

    def setUp(self):
        self.actual = [100, 200, 0, 400]
        self.predicted = [110, 180, 50, 400]

    def test_analysis_returns_result(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(len(result.predictions_table), 4)
        self.assertIsInstance(result.summary, dict)

    def test_prediction_table_columns(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        expected = [
            "sample_id",
            "actual",
            "predicted",
            "error",
            "absolute_error",
            "absolute_percentage_error"
        ]
        self.assertEqual(
            list(result.predictions_table.columns),
            expected
        )

    def test_error_direction(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.predictions_table["error"].tolist(),
            [-10.0, 20.0, -50.0, 0.0]
        )

    def test_absolute_error(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.predictions_table["absolute_error"].tolist(),
            [10.0, 20.0, 50.0, 0.0]
        )

    def test_zero_actual_percentage_is_nan(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        value = result.predictions_table.loc[
            2, "absolute_percentage_error"
        ]
        self.assertTrue(np.isnan(value))

    def test_mape_excludes_zero_actual(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertAlmostEqual(
            result.summary["mape"],
            20.0 / 3.0
        )

    def test_error_counts(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.summary["overprediction_count"], 2
        )
        self.assertEqual(
            result.summary["underprediction_count"], 1
        )
        self.assertEqual(
            result.summary["exact_prediction_count"], 1
        )

    def test_maximum_error(self):
        result = PredictionAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.summary["max_absolute_error"], 50.0
        )
        self.assertEqual(
            result.summary["max_error_sample_id"], 2
        )

    def test_custom_sample_ids(self):
        result = PredictionAnalysis.analyze(
            self.actual,
            self.predicted,
            sample_ids=["A", "B", "C", "D"]
        )
        self.assertEqual(
            result.predictions_table["sample_id"].tolist(),
            ["A", "B", "C", "D"]
        )

    def test_empty_data_raises_error(self):
        with self.assertRaises(ValueError):
            PredictionAnalysis.analyze([], [])

    def test_mismatched_lengths_raise_error(self):
        with self.assertRaises(ValueError):
            PredictionAnalysis.analyze([1, 2], [1])

    def test_non_finite_data_raises_error(self):
        with self.assertRaises(ValueError):
            PredictionAnalysis.analyze([1, np.inf], [1, 2])

    def test_invalid_sample_ids_raise_error(self):
        with self.assertRaises(ValueError):
            PredictionAnalysis.analyze(
                self.actual,
                self.predicted,
                sample_ids=["A", "B"]
            )

    def test_csv_export(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "predictions" / "analysis.csv"

            result = PredictionAnalysis.analyze(
                self.actual,
                self.predicted,
                output_path=output
            )

            self.assertTrue(output.exists())
            self.assertEqual(result.csv_path, str(output))

            import pandas as pd
            saved = pd.read_csv(output)
            self.assertEqual(len(saved), 4)


if __name__ == "__main__":
    unittest.main()
