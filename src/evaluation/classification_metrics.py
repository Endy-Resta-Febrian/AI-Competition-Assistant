import numpy as np

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


class ClassificationMetrics:

    @staticmethod
    def calculate(
        y_true,
        y_prob,
        audit_fraction=0.05,
        positive_label=1,
    ):
        if (
            isinstance(audit_fraction, bool)
            or not isinstance(audit_fraction, (int, float))
            or not 0 < audit_fraction <= 1
        ):
            raise ValueError(
                "audit_fraction must be greater than 0 and at most 1."
            )

        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)

        if y_true.ndim != 1 or y_prob.ndim != 1:
            raise ValueError("Inputs must be one-dimensional.")

        if len(y_true) == 0:
            raise ValueError("Evaluation data must not be empty.")

        if len(y_true) != len(y_prob):
            raise ValueError("Input lengths must match.")

        if pd_is_missing(y_true):
            raise ValueError("Target contains missing values.")

        if not np.isfinite(y_prob).all():
            raise ValueError("Probabilities must be finite.")

        if ((y_prob < 0) | (y_prob > 1)).any():
            raise ValueError("Probabilities must be between 0 and 1.")

        try:
            classes = np.unique(y_true)
        except TypeError as exc:
            raise ValueError(
                "Target classes must be mutually comparable."
            ) from exc

        if len(classes) != 2:
            raise ValueError("Exactly two target classes are required.")

        if not np.any(classes == positive_label):
            raise ValueError("positive_label is not present in y_true.")

        y_binary = (y_true == positive_label).astype(int)

        total_rows = len(y_true)
        positive_count = int(y_binary.sum())
        negative_count = total_rows - positive_count
        audit_budget = int(total_rows * audit_fraction)

        if audit_budget < 1:
            raise ValueError("Audit budget is zero.")

        ranking = np.argsort(-y_prob, kind="mergesort")
        top_indices = ranking[:audit_budget]

        true_positives_at_k = int(y_binary[top_indices].sum())
        denominator = min(positive_count, audit_budget)

        precision_at_k = true_positives_at_k / audit_budget
        recall_at_k = true_positives_at_k / positive_count
        normalized_recall = true_positives_at_k / denominator
        baseline_precision = positive_count / total_rows
        lift_at_k = precision_at_k / baseline_precision

        pr_auc = float(
            average_precision_score(y_binary, y_prob)
        )

        # The class with the highest probability; a tie goes to the negative class.
        chosen = (y_prob > 0.5).astype(int)

        def f1(average):
            return float(f1_score(
                y_binary, chosen, average=average, zero_division=0
            ))

        return {
            "accuracy": float(accuracy_score(y_binary, chosen)),
            "f1": f1("binary"),
            "macro_f1": f1("macro"),
            "micro_f1": f1("micro"),
            "weighted_f1": f1("weighted"),
            "normalized_recall_at_k": float(normalized_recall),
            "precision_at_k": float(precision_at_k),
            "recall_at_k": float(recall_at_k),
            "lift_at_k": float(lift_at_k),
            "pr_auc": pr_auc,
            "average_precision": pr_auc,
            "roc_auc": float(roc_auc_score(y_binary, y_prob)),
            "brier_score": float(
                brier_score_loss(y_binary, y_prob)
            ),
            "log_loss": float(
                log_loss(y_binary, y_prob, labels=[0, 1])
            ),
            "total_rows": int(total_rows),
            "audit_fraction": float(audit_fraction),
            "audit_budget": int(audit_budget),
            "positive_label": positive_label,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "true_positives_at_k": true_positives_at_k,
            "normalization_denominator": denominator,
            "tie_policy": "stable_original_order",
        }


def pd_is_missing(values):
    import pandas as pd

    try:
        return bool(np.asarray(pd.isna(values)).any())
    except (TypeError, ValueError):
        return True
