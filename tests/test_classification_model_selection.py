import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.evaluation.classification_model_selection import (
    ClassificationModelSelector,
)


class TestClassificationModelSelector(unittest.TestCase):

    def setUp(self):
        self.comparison_result = SimpleNamespace(
            task_type="binary",
            comparison_table=pd.DataFrame([
                {
                    "model_name": "model_a",
                    "normalized_recall_at_k": 0.80,
                    "pr_auc": 0.85,
                    "brier_score": 0.20,
                    "audit_fraction": 0.05,
                },
                {
                    "model_name": "model_b",
                    "normalized_recall_at_k": 0.90,
                    "pr_auc": 0.80,
                    "brier_score": 0.25,
                    "audit_fraction": 0.05,
                },
                {
                    "model_name": "model_c",
                    "normalized_recall_at_k": 0.90,
                    "pr_auc": 0.90,
                    "brier_score": 0.15,
                    "audit_fraction": 0.05,
                },
            ]),
            evaluated_models=["model_a", "model_b", "model_c"],
            failed_models=["model_d"],
            errors={"model_d": "RuntimeError: simulated failure"},
        )

    def test_selects_highest_normalized_recall(self):
        result = ClassificationModelSelector().select(
            self.comparison_result
        )
        self.assertEqual(result.selected_model_name, "model_c")

    def test_uses_pr_auc_as_first_tiebreaker(self):
        result = ClassificationModelSelector().select(
            self.comparison_result
        )
        self.assertEqual(
            result.ranking_table.iloc[0]["pr_auc"],
            0.90,
        )

    def test_uses_brier_score_as_second_tiebreaker(self):
        table = self.comparison_result.comparison_table.copy()
        table.loc[1, "pr_auc"] = 0.90
        table.loc[2, "pr_auc"] = 0.90

        self.comparison_result.comparison_table = table

        result = ClassificationModelSelector().select(
            self.comparison_result
        )
        self.assertEqual(result.selected_model_name, "model_c")

    def test_preserves_failed_model_information(self):
        result = ClassificationModelSelector().select(
            self.comparison_result
        )
        self.assertEqual(result.failed_models, ["model_d"])
        self.assertIn("model_d", result.errors)

    def test_returns_selection_metadata(self):
        result = ClassificationModelSelector().select(
            self.comparison_result
        )
        self.assertEqual(result.selection_metric, "normalized_recall_at_k")
        self.assertEqual(result.audit_fraction, 0.05)
        self.assertEqual(result.task_type, "binary")

    def test_rejects_multiclass_result(self):
        self.comparison_result.task_type = "multiclass"
        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_missing_required_column(self):
        self.comparison_result.comparison_table = (
            self.comparison_result.comparison_table.drop(
                columns=["normalized_recall_at_k"]
            )
        )
        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_invalid_metric_values(self):
        self.comparison_result.comparison_table.loc[
            0, "normalized_recall_at_k"
        ] = float("nan")

        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_mismatched_audit_fraction(self):
        with self.assertRaises(ValueError):
            ClassificationModelSelector(
                expected_audit_fraction=0.10
            ).select(self.comparison_result)

    def test_rejects_boolean_audit_fraction(self):
        table = self.comparison_result.comparison_table.copy()
        table["audit_fraction"] = True
        self.comparison_result.comparison_table = table

        selector = ClassificationModelSelector(
            expected_audit_fraction=1.0,
        )

        with self.assertRaises(ValueError):
            selector.select(self.comparison_result)

    def test_rejects_infinite_metric_values(self):
        table = self.comparison_result.comparison_table.copy()
        table.loc[0, "pr_auc"] = np.inf
        self.comparison_result.comparison_table = table

        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_metric_values_outside_range(self):
        table = self.comparison_result.comparison_table.copy()
        table.loc[0, "brier_score"] = 1.5
        self.comparison_result.comparison_table = table

        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_evaluated_models_mismatch(self):
        self.comparison_result.evaluated_models = [
            "model_a",
            "model_b",
        ]

        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )

    def test_rejects_empty_comparison_table(self):
        self.comparison_result.comparison_table = (
            self.comparison_result.comparison_table.iloc[0:0]
        )
        with self.assertRaises(ValueError):
            ClassificationModelSelector().select(
                self.comparison_result
            )


if __name__ == "__main__":
    unittest.main()
