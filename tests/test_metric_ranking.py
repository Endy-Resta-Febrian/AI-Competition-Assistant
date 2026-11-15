import unittest

import pandas as pd

from src.evaluation.metric_ranking import MetricRanker


class TestMetricRanker(unittest.TestCase):

    def setUp(self):
        self.ranker = MetricRanker()

    def test_regression_rmse_minimize(self):
        table = pd.DataFrame({
            "model_name": ["A", "B", "C"],
            "rmse": [2.0, 1.0, 3.0],
        })

        ranked = self.ranker.rank(
            table, "rmse", "regression"
        )

        self.assertEqual(
            ranked["model_name"].tolist(),
            ["B", "A", "C"],
        )

    def test_regression_r2_maximize(self):
        table = pd.DataFrame({
            "model_name": ["A", "B", "C"],
            "r2": [0.8, 0.95, 0.6],
        })

        ranked = self.ranker.rank(
            table, "r2", "regression"
        )

        self.assertEqual(
            ranked["model_name"].tolist(),
            ["B", "A", "C"],
        )

    def test_classification_metric_alias(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "average_precision": [0.7, 0.9],
        })

        ranked = self.ranker.rank(
            table,
            "pr_auc",
            "classification",
        )

        self.assertEqual(
            ranked.iloc[0]["model_name"],
            "B",
        )

    def test_normalized_recall_ranking(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "normalized_recall_at_k": [0.75, 0.95],
        })

        ranked = self.ranker.rank(
            table,
            "NormalizedRecall@5%",
            "classification",
        )

        self.assertEqual(
            ranked.iloc[0]["model_name"],
            "B",
        )

    def test_explicit_tie_breaker_uses_own_direction(self):
        table = pd.DataFrame({
            "model_name": ["A", "B", "C"],
            "macro_f1": [0.9, 0.9, 0.8],
            "log_loss": [0.4, 0.2, 0.1],
        })

        ranked = self.ranker.rank(
            table,
            "macro_f1",
            "classification",
            tie_breakers=["log_loss"],
        )

        self.assertEqual(
            ranked["model_name"].tolist(),
            ["B", "A", "C"],
        )

    def test_select_best_returns_complete_metric_row(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "rmse": [2.0, 1.0],
            "mae": [1.5, 0.8],
        })

        selected = self.ranker.select_best(
            table,
            "rmse",
            "regression",
            tie_breakers=["mae"],
        )

        self.assertEqual(selected["model_name"], "B")
        self.assertEqual(selected["rmse"], 1.0)

    def test_missing_metric_blocks_without_fallback(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "rmse": [1.0, 2.0],
        })

        with self.assertRaisesRegex(ValueError, "No fallback"):
            self.ranker.rank(
                table,
                "adjusted_r2",
                "regression",
            )

    def test_unknown_metric_is_rejected(self):
        table = pd.DataFrame({
            "model_name": ["A"],
            "rmse": [1.0],
        })

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.ranker.rank(
                table,
                "unknown_metric",
                "regression",
            )

    def test_metric_for_wrong_task_is_rejected(self):
        table = pd.DataFrame({
            "model_name": ["A"],
            "rmse": [1.0],
        })

        with self.assertRaisesRegex(ValueError, "not"):
            self.ranker.rank(
                table,
                "rmse",
                "classification",
            )

    def test_rejects_empty_table(self):
        table = pd.DataFrame(
            columns=["model_name", "rmse"]
        )

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
            )

    def test_rejects_missing_model_name(self):
        table = pd.DataFrame({
            "rmse": [1.0],
        })

        with self.assertRaisesRegex(ValueError, "model_name"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
            )

    def test_rejects_duplicate_model_names(self):
        table = pd.DataFrame({
            "model_name": ["A", "A"],
            "rmse": [1.0, 2.0],
        })

        with self.assertRaisesRegex(ValueError, "unique"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
            )

    def test_rejects_missing_metric_values(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "rmse": [1.0, None],
        })

        with self.assertRaisesRegex(ValueError, "missing"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
            )

    def test_rejects_non_finite_metric_values(self):
        table = pd.DataFrame({
            "model_name": ["A", "B"],
            "rmse": [1.0, float("inf")],
        })

        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
            )

    def test_rejects_duplicate_tie_breaker(self):
        table = pd.DataFrame({
            "model_name": ["A"],
            "rmse": [1.0],
        })

        with self.assertRaisesRegex(ValueError, "duplicated"):
            self.ranker.rank(
                table,
                "rmse",
                "regression",
                tie_breakers=["rmse"],
            )


if __name__ == "__main__":
    unittest.main()
