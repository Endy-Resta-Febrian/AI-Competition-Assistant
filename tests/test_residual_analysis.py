import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.residual_analysis import ResidualAnalysis


class TestResidualAnalysis(unittest.TestCase):

    def setUp(self):
        self.actual = [100, 200, 300, 400, 500]
        self.predicted = [110, 190, 310, 390, 500]

    def test_analysis_returns_result(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(len(result.residuals_table), 5)
        self.assertIsInstance(result.summary, dict)

    def test_residual_table_columns(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            list(result.residuals_table.columns),
            [
                "sample_id",
                "actual",
                "predicted",
                "residual",
                "absolute_residual"
            ]
        )

    def test_residual_direction(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.residuals_table["residual"].tolist(),
            [-10.0, 10.0, -10.0, 10.0, 0.0]
        )

    def test_absolute_residual(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.residuals_table["absolute_residual"].tolist(),
            [10.0, 10.0, 10.0, 10.0, 0.0]
        )

    def test_summary_sample_count(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(result.summary["sample_count"], 5)

    def test_mean_residual(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(result.summary["mean_residual"], 0.0)

    def test_maximum_residual(self):
        result = ResidualAnalysis.analyze(
            self.actual, self.predicted
        )
        self.assertEqual(
            result.summary["max_absolute_residual"], 10.0
        )
        self.assertEqual(
            result.summary["max_error_sample_id"], 0
        )

    def test_custom_sample_ids(self):
        result = ResidualAnalysis.analyze(
            self.actual,
            self.predicted,
            sample_ids=["A", "B", "C", "D", "E"]
        )
        self.assertEqual(
            result.residuals_table["sample_id"].tolist(),
            ["A", "B", "C", "D", "E"]
        )

    def test_empty_data_raises_error(self):
        with self.assertRaises(ValueError):
            ResidualAnalysis.analyze([], [])

    def test_mismatched_lengths_raise_error(self):
        with self.assertRaises(ValueError):
            ResidualAnalysis.analyze([1, 2], [1])

    def test_non_finite_data_raises_error(self):
        with self.assertRaises(ValueError):
            ResidualAnalysis.analyze([1, np.inf], [1, 2])

    def test_invalid_sample_ids_raise_error(self):
        with self.assertRaises(ValueError):
            ResidualAnalysis.analyze(
                self.actual,
                self.predicted,
                sample_ids=["A"]
            )

    def test_single_sample_skewness_is_none(self):
        result = ResidualAnalysis.analyze([10], [8])
        self.assertIsNone(result.summary["skewness"])
        self.assertIsNone(result.summary["kurtosis"])

    def test_csv_and_plot_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = ResidualAnalysis.analyze(
                self.actual,
                self.predicted,
                output_dir=temp_dir,
                prefix="test"
            )

            self.assertTrue(Path(result.csv_path).exists())
            self.assertEqual(len(result.diagnostic_plots), 3)

            for path in result.diagnostic_plots.values():
                self.assertTrue(Path(path).exists())

            saved = pd.read_csv(result.csv_path)
            self.assertEqual(len(saved), 5)


if __name__ == "__main__":
    unittest.main()
