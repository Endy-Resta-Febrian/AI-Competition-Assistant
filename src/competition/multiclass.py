"""Rules shared by the adapter, the dataset mapper and the submission engine
for competitions with three or more classes.

A specification is multiclass when ``metadata.classification_type`` says so, or
when it names no ``metadata.positive_label`` and its metric works on several
classes. Label metrics write the predicted class in ``prediction_column``;
log loss writes one probability column per class.
"""

import numpy as np

from src.evaluation.metric_registry import EvaluationMetricRegistry

LABEL_METRICS = frozenset({
    "accuracy",
    "macro_f1",
    "micro_f1",
    "weighted_f1",
})
MULTICLASS_METRICS = LABEL_METRICS | {"log_loss"}


def _metric_name(spec, registry=None):
    try:
        return (registry or EvaluationMetricRegistry()).resolve(
            getattr(spec, "evaluation_metric", None)
        )
    except ValueError:
        return None


def uses_multiclass(spec, registry=None):
    if getattr(spec, "task_type", None) != "classification":
        return False

    metadata = getattr(spec, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    declared = metadata.get("classification_type")

    if declared is not None:
        if declared not in ("binary", "multiclass"):
            raise ValueError(
                "metadata.classification_type must be 'binary' "
                "or 'multiclass'."
            )
        return declared == "multiclass"

    return (
        "positive_label" not in metadata
        and _metric_name(spec, registry) in MULTICLASS_METRICS
    )


def writes_labels(spec):
    """The submission holds the predicted class, for two classes or more."""
    if getattr(spec, "task_type", None) != "classification":
        return False
    metric = _metric_name(spec)
    return metric in LABEL_METRICS or (
        metric == "f1" and not uses_multiclass(spec)
    )


def writes_probability_columns(spec):
    return uses_multiclass(spec) and _metric_name(spec) == "log_loss"


def plain_labels(classes):
    """Python values; whole-number floats become integers.

    A target with missing values is read as float, so class 1 would otherwise
    be written as 1.0.
    """
    labels = np.asarray(classes).tolist()

    if labels and all(
        isinstance(label, float) and label.is_integer() for label in labels
    ):
        return [int(label) for label in labels]

    return labels


def probability_columns(spec, classes, sample_columns, id_column):
    """Sample submission column of every class, in the order of ``classes``.

    ``metadata.class_columns`` maps a class to its column; without it the
    column must have the name of the class.
    """
    configured = spec.metadata.get("class_columns", {})

    if not isinstance(configured, dict):
        raise ValueError("metadata.class_columns must be a dictionary.")

    names = [str(label) for label in plain_labels(classes)]
    columns = [configured.get(name, name) for name in names]
    expected = [column for column in sample_columns if column != id_column]

    if len(set(columns)) != len(columns) or set(columns) != set(expected):
        raise ValueError(
            f"Sample submission columns {expected} do not match the classes "
            f"{names}. Set metadata.class_columns to map each class to its "
            "column."
        )

    return columns
