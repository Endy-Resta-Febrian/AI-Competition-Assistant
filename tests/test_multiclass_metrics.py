import unittest

import numpy as np

from src.evaluation.multiclass_metrics import MulticlassMetrics


class TestMulticlassMetrics(unittest.TestCase):

    def setUp(self):
        self.y_true = np.array([0, 1, 2, 0, 1, 2])
        self.y_prob = np.array([
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.05, 0.90],
            [0.80, 0.10, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.10, 0.80],
        ])
        self.labels = [0, 1, 2]

    def test_perfect_predictions(self):
        result = MulticlassMetrics.calculate(
            self.y_true, self.y_prob, labels=self.labels
        )

        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 1.0)
        self.assertAlmostEqual(result["micro_f1"], 1.0)
        self.assertAlmostEqual(result["weighted_f1"], 1.0)
        self.assertEqual(result["classes"], self.labels)

    def test_returns_confusion_matrix(self):
        result = MulticlassMetrics.calculate(
            self.y_true, self.y_prob, labels=self.labels
        )

        self.assertEqual(
            result["confusion_matrix"],
            [
                [2, 0, 0],
                [0, 2, 0],
                [0, 0, 2],
            ],
        )

    def test_returns_per_class_metrics(self):
        result = MulticlassMetrics.calculate(
            self.y_true, self.y_prob, labels=self.labels
        )

        self.assertEqual(
            set(result["per_class_metrics"].keys()),
            {0, 1, 2},
        )

        for metrics in result["per_class_metrics"].values():
            self.assertAlmostEqual(metrics["precision"], 1.0)
            self.assertAlmostEqual(metrics["recall"], 1.0)
            self.assertAlmostEqual(metrics["f1"], 1.0)
            self.assertEqual(metrics["support"], 2)

    def test_returns_log_loss(self):
        result = MulticlassMetrics.calculate(
            self.y_true, self.y_prob, labels=self.labels
        )

        self.assertIn("log_loss", result)
        self.assertGreaterEqual(result["log_loss"], 0.0)

    def test_supports_string_labels(self):
        y_true = ["aman", "rusak", "lainnya"] * 2
        y_prob = np.tile(
            [0.90, 0.05, 0.05],
            (6, 1),
        )
        y_prob[1::3] = [0.05, 0.90, 0.05]
        y_prob[2::3] = [0.05, 0.05, 0.90]

        result = MulticlassMetrics.calculate(
            y_true,
            y_prob,
            labels=["aman", "rusak", "lainnya"],
        )

        self.assertAlmostEqual(result["accuracy"], 1.0)

    def test_supports_explicit_label_order(self):
        labels = [2, 0, 1]
        y_prob = self.y_prob[:, [2, 0, 1]]

        result = MulticlassMetrics.calculate(
            self.y_true, y_prob, labels=labels
        )

        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertEqual(result["classes"], labels)

    def test_supports_class_absent_from_validation_target(self):
        y_true = [0, 1, 0, 1]
        y_prob = np.array([
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.80, 0.10, 0.10],
            [0.10, 0.80, 0.10],
        ])

        result = MulticlassMetrics.calculate(
            y_true, y_prob, labels=[0, 1, 2]
        )

        self.assertEqual(result["classes"], [0, 1, 2])
        self.assertEqual(
            result["per_class_metrics"][2]["support"], 0
        )

    def test_rejects_less_than_three_target_classes(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                [0, 1, 0, 1],
                [[0.9, 0.1], [0.1, 0.9],
                 [0.8, 0.2], [0.2, 0.8]],
                labels=[0, 1],
            )

    def test_rejects_one_dimensional_probabilities(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                labels=self.labels,
            )

    def test_rejects_wrong_probability_column_count(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                np.ones((6, 2)) / 2,
                labels=self.labels,
            )

    def test_rejects_mismatched_row_count(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                np.ones((5, 3)) / 3,
                labels=self.labels,
            )

    def test_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                [],
                np.empty((0, 3)),
                labels=self.labels,
            )

    def test_rejects_missing_target(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                [0, 1, np.nan],
                np.array([
                    [0.8, 0.1, 0.1],
                    [0.1, 0.8, 0.1],
                    [0.1, 0.1, 0.8],
                ]),
                labels=self.labels,
            )

    def test_rejects_non_finite_probabilities(self):
        for invalid in [np.nan, np.inf, -np.inf]:
            with self.subTest(invalid=invalid):
                probabilities = self.y_prob.copy()
                probabilities[0, 0] = invalid

                with self.assertRaises(ValueError):
                    MulticlassMetrics.calculate(
                        self.y_true,
                        probabilities,
                        labels=self.labels,
                    )

    def test_rejects_probabilities_outside_range(self):
        for invalid in [-0.01, 1.01]:
            with self.subTest(invalid=invalid):
                probabilities = self.y_prob.copy()
                probabilities[0, 0] = invalid

                with self.assertRaises(ValueError):
                    MulticlassMetrics.calculate(
                        self.y_true,
                        probabilities,
                        labels=self.labels,
                    )

    def test_rejects_probability_rows_not_summing_to_one(self):
        probabilities = self.y_prob.copy()
        probabilities[0] = [0.5, 0.3, 0.1]

        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                probabilities,
                labels=self.labels,
            )

    def test_rejects_duplicate_labels(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                self.y_prob,
                labels=[0, 1, 1],
            )

    def test_rejects_labels_not_covering_target_classes(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true,
                self.y_prob,
                labels=[0, 1, 3],
            )

    def test_rejects_missing_labels_argument(self):
        with self.assertRaises(ValueError):
            MulticlassMetrics.calculate(
                self.y_true, self.y_prob
            )


if __name__ == "__main__":
    unittest.main()
