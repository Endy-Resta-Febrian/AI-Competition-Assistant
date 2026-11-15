import unittest

import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import ClassificationMetrics


class TestClassificationMetrics(unittest.TestCase):

    def test_normalized_recall_at_5_percent(self):
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        y_prob = np.array([0.99, 0.95, 0.90, 0.80, 0.70,
                           0.60, 0.50, 0.40, 0.30, 0.20,
                           0.10, 0.09, 0.08, 0.07, 0.06,
                           0.05, 0.04, 0.03, 0.02, 0.01])

        result = ClassificationMetrics.calculate(
            y_true, y_prob, audit_fraction=0.05
        )

        self.assertEqual(result["audit_budget"], 1)
        self.assertEqual(result["true_positives_at_k"], 1)
        self.assertAlmostEqual(
            result["normalized_recall_at_k"], 1.0
        )

    def test_normalization_when_positive_count_below_budget(self):
        y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        y_prob = np.linspace(0.99, 0.01, 20)

        result = ClassificationMetrics.calculate(
            y_true, y_prob, audit_fraction=0.25
        )

        self.assertEqual(result["audit_budget"], 5)
        self.assertEqual(result["normalization_denominator"], 1)
        self.assertAlmostEqual(
            result["normalized_recall_at_k"], 1.0
        )

    def test_accepts_custom_positive_label(self):
        y_true = np.array(["fraud", "safe", "safe", "safe"])
        y_prob = np.array([0.9, 0.8, 0.2, 0.1])

        result = ClassificationMetrics.calculate(
            y_true,
            y_prob,
            audit_fraction=0.25,
            positive_label="fraud"
        )

        self.assertEqual(result["positive_count"], 1)
        self.assertEqual(result["true_positives_at_k"], 1)

    def test_rejects_invalid_probability(self):
        with self.assertRaises(ValueError):
            ClassificationMetrics.calculate(
                [0, 1], [0.2, 1.5]
            )

    def test_rejects_single_class_target(self):
        with self.assertRaises(ValueError):
            ClassificationMetrics.calculate(
                [1, 1, 1], [0.9, 0.8, 0.7]
            )

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            ClassificationMetrics.calculate(
                [0, 1], [0.5]
            )

    def test_rejects_missing_target(self):
        with self.assertRaises(ValueError):
            ClassificationMetrics.calculate(
                [0, 1, np.nan, 0],
                [0.1, 0.9, 0.5, 0.2]
            )

    def test_rejects_all_common_missing_target_values(self):
        missing_values = [
            None,
            pd.NA,
            pd.NaT,
            np.datetime64("NaT"),
        ]

        for missing_value in missing_values:
            with self.subTest(missing_value=repr(missing_value)):
                with self.assertRaises(ValueError):
                    ClassificationMetrics.calculate(
                        [0, 1, missing_value, 0],
                        [0.1, 0.9, 0.5, 0.2]
                    )

    def test_rejects_non_finite_probability(self):
        for invalid_probability in [np.nan, np.inf, -np.inf]:
            with self.subTest(probability=invalid_probability):
                with self.assertRaises(ValueError):
                    ClassificationMetrics.calculate(
                        [0, 1],
                        [0.2, invalid_probability]
                    )

    def test_rejects_invalid_audit_fraction(self):
        for fraction in [0, -0.1, 1.1, True, None]:
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    ClassificationMetrics.calculate(
                        [0, 1, 0, 1],
                        [0.1, 0.9, 0.2, 0.8],
                        audit_fraction=fraction
                    )

    def test_rejects_zero_audit_budget(self):
        with self.assertRaises(ValueError):
            ClassificationMetrics.calculate(
                [0, 1, 0, 1],
                [0.1, 0.9, 0.2, 0.8],
                audit_fraction=0.01
            )

    def test_stable_tie_policy(self):
        result = ClassificationMetrics.calculate(
            [1, 0, 0, 1],
            [0.9, 0.9, 0.1, 0.1],
            audit_fraction=0.25
        )

        # Dua skor tertinggi sama; posisi asli pertama dipilih.
        self.assertEqual(result["true_positives_at_k"], 1)
        self.assertEqual(
            result["tie_policy"],
            "stable_original_order"
        )

    def test_probability_outside_range_is_rejected(self):
        for probability in [-0.01, 1.01]:
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    ClassificationMetrics.calculate(
                        [0, 1],
                        [0.2, probability]
                    )

    def test_pr_auc_matches_average_precision(self):
        result = ClassificationMetrics.calculate(
            [0, 1, 0, 1],
            [0.1, 0.9, 0.3, 0.7],
            audit_fraction=0.25
        )

        self.assertIn("pr_auc", result)
        self.assertAlmostEqual(
            result["pr_auc"],
            result["average_precision"]
        )


    def test_audit_budget_uses_floor(self):
        y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        y_prob = np.linspace(0.99, 0.01, len(y_true))

        result = ClassificationMetrics.calculate(
            y_true, y_prob, audit_fraction=0.05
        )

        self.assertEqual(result["audit_budget"], 1)

    def test_normalized_recall_for_partial_detection(self):
        y_true = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        y_prob = np.array([0.99, 0.95, 0.90, 0.85, 0.80,
                           0.75, 0.70, 0.65, 0.60, 0.55,
                           0.50, 0.45, 0.40, 0.35, 0.30,
                           0.25, 0.20, 0.15, 0.10, 0.05])

        result = ClassificationMetrics.calculate(
            y_true, y_prob, audit_fraction=0.10
        )

        self.assertEqual(result["audit_budget"], 2)
        self.assertEqual(result["true_positives_at_k"], 1)
        self.assertEqual(result["normalization_denominator"], 2)
        self.assertAlmostEqual(
            result["normalized_recall_at_k"], 0.5
        )

    def test_normalized_recall_across_audit_capacities(self):
        y_true = np.array(
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 10
        )
        y_prob = np.linspace(0.99, 0.01, len(y_true))

        expected_budgets = {
            0.03: 3,
            0.05: 5,
            0.07: 7,
        }

        for fraction, expected_budget in expected_budgets.items():
            with self.subTest(fraction=fraction):
                result = ClassificationMetrics.calculate(
                    y_true, y_prob, audit_fraction=fraction
                )

                self.assertEqual(
                    result["audit_budget"], expected_budget
                )
                self.assertGreaterEqual(
                    result["normalized_recall_at_k"], 0.0
                )
                self.assertLessEqual(
                    result["normalized_recall_at_k"], 1.0
                )

    def test_average_precision_against_known_value(self):
        y_true = np.array([1, 0, 1, 0])
        y_prob = np.array([0.9, 0.8, 0.7, 0.1])

        result = ClassificationMetrics.calculate(
            y_true, y_prob, audit_fraction=0.25
        )

        self.assertAlmostEqual(
            result["average_precision"], 5 / 6
        )

if __name__ == "__main__":
    unittest.main()
