import unittest

import numpy as np

from src.evaluation.regression_metrics import RegressionMetrics


class TestRegressionMetrics(unittest.TestCase):

    def test_calculate_all_metrics(self):
        y_true = [3, 5, 7, 9]
        y_pred = [2, 5, 8, 10]

        result = RegressionMetrics.calculate(
            y_true,
            y_pred,
            feature_count=1
        )

        self.assertAlmostEqual(result["mae"], 0.75)
        self.assertAlmostEqual(result["mse"], 0.75)
        self.assertAlmostEqual(result["rmse"], np.sqrt(0.75))
        self.assertIsInstance(result["r2"], float)
        self.assertIsInstance(result["adjusted_r2"], float)
        self.assertIsInstance(result["mape"], float)
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["feature_count"], 1)

    def test_perfect_predictions(self):
        y_true = [10, 20, 30, 40]
        y_pred = [10, 20, 30, 40]

        result = RegressionMetrics.calculate(y_true, y_pred)

        self.assertEqual(result["mae"], 0.0)
        self.assertEqual(result["mse"], 0.0)
        self.assertEqual(result["rmse"], 0.0)
        self.assertAlmostEqual(result["r2"], 1.0)
        self.assertAlmostEqual(result["mape"], 0.0)

    def test_adjusted_r2_unavailable_for_small_sample(self):
        result = RegressionMetrics.calculate(
            [1, 2, 3],
            [1, 2, 2],
            feature_count=2
        )

        self.assertIsNone(result["adjusted_r2"])

    def test_mape_ignores_zero_actual_values(self):
        result = RegressionMetrics.calculate(
            [100, 0, 200],
            [110, 50, 180]
        )

        self.assertAlmostEqual(result["mape"], 10.0)

    def test_mape_none_when_all_actual_values_are_zero(self):
        result = RegressionMetrics.calculate(
            [0, 0, 0],
            [1, 2, 3]
        )

        self.assertIsNone(result["mape"])

    def test_empty_data_raises_error(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate([], [])

    def test_mismatched_lengths_raise_error(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate([1, 2, 3], [1, 2])

    def test_non_finite_actual_values_raise_error(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate([1, np.nan, 3], [1, 2, 3])

    def test_non_finite_predictions_raise_error(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate([1, 2, 3], [1, np.inf, 3])

    def test_negative_feature_count_raises_error(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate(
                [1, 2, 3],
                [1, 2, 3],
                feature_count=-1
            )


    def test_rejects_non_integer_feature_count(self):
        for invalid in [1.5, True, "2", None]:
            with self.subTest(feature_count=invalid):
                with self.assertRaises(ValueError):
                    RegressionMetrics.calculate(
                        [1, 2, 3],
                        [1, 2, 3],
                        feature_count=invalid
                    )

    def test_rejects_multidimensional_y_true(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate(
                [[1, 2], [3, 4]],
                [1, 2, 3, 4]
            )

    def test_rejects_multidimensional_y_pred(self):
        with self.assertRaises(ValueError):
            RegressionMetrics.calculate(
                [1, 2, 3, 4],
                [[1, 2], [3, 4]]
            )

    def test_accepts_zero_feature_count(self):
        result = RegressionMetrics.calculate(
            [1, 2, 3],
            [1, 2, 3],
            feature_count=0
        )

        self.assertEqual(result["feature_count"], 0)
        self.assertAlmostEqual(result["r2"], 1.0)


if __name__ == "__main__":
    unittest.main()
