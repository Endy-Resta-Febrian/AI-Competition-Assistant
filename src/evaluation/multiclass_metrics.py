import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)


class MulticlassMetrics:

    @staticmethod
    def calculate(y_true, y_prob, labels=None):
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)

        if y_true.ndim != 1:
            raise ValueError("Target must be one-dimensional.")

        if y_prob.ndim != 2:
            raise ValueError(
                "Probabilities must be a two-dimensional array."
            )

        if len(y_true) == 0:
            raise ValueError("Evaluation data must not be empty.")

        if len(y_true) != len(y_prob):
            raise ValueError("Input row counts must match.")

        if pd.isna(y_true).any():
            raise ValueError("Target contains missing values.")

        if labels is None:
            raise ValueError("Explicit class labels are required.")

        labels = list(labels)

        if len(labels) < 3:
            raise ValueError(
                "At least three class labels are required."
            )

        try:
            if len(set(labels)) != len(labels):
                raise ValueError("Class labels must be unique.")
        except TypeError as exc:
            raise ValueError("Class labels must be hashable.") from exc

        if y_prob.shape[1] != len(labels):
            raise ValueError(
                "Probability column count must match class labels."
            )

        try:
            if not all(value in labels for value in np.unique(y_true)):
                raise ValueError(
                    "Class labels must cover every target class."
                )
        except TypeError as exc:
            raise ValueError(
                "Target classes must be compatible with class labels."
            ) from exc

        if not np.isfinite(y_prob).all():
            raise ValueError("Probabilities must be finite.")

        if ((y_prob < 0) | (y_prob > 1)).any():
            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

        if not np.allclose(
            y_prob.sum(axis=1),
            1.0,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                "Each probability row must sum to 1."
            )

        predicted_indices = np.argmax(y_prob, axis=1)
        y_pred = np.asarray(labels)[predicted_indices]

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=labels,
                zero_division=0,
            )
        )

        per_class_metrics = {}

        for index, class_label in enumerate(labels):
            per_class_metrics[class_label] = {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        log_loss_labels = sorted(labels)
        log_loss_indices = [
            labels.index(class_label)
            for class_label in log_loss_labels
        ]
        log_loss_probabilities = y_prob[:, log_loss_indices]

        return {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "macro_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "micro_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average="micro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "log_loss": float(
                log_loss(
                    y_true,
                    log_loss_probabilities,
                    labels=log_loss_labels,
                )
            ),
            "confusion_matrix": matrix.tolist(),
            "per_class_metrics": per_class_metrics,
            "classes": labels,
            "total_rows": int(len(y_true)),
        }
