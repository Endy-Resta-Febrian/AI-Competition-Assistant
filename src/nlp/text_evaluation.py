"""Phase 6.7 - Text evaluation, model recommendation and submission files.

Pieces:

* ``resolve_metric_name`` / ``evaluate_text_metrics``: competition metric
  names (with common aliases such as ``f1_macro`` or ``qwk``) mapped to the
  Phase 6.5 metrics plus ``mcc``, ``cohen_kappa`` and
  ``quadratic_weighted_kappa``. Every metric here is "higher is better".
  Metrics are computed on validation labels only; test labels are never
  read.
* ``majority_class_reference``: score of always predicting the most
  frequent training label, used as a sanity floor.
* ``recommend_text_model``: a simple, explainable rule on validation
  results (best primary metric; a more complex model must beat the
  simpler one by ``min_improvement``; warn when the winner does not beat
  the majority-class reference).
* ``TextSubmissionConfig`` / ``build_text_submission`` /
  ``validate_text_submission`` / ``save_text_submission``: submission
  file with an id column and a target column, configurable column
  names, label mapping, optional sample-submission order, row/ID checks,
  and no overwriting of existing files.

Validation scores are computed on the provided data only. They are not a
claim about real-world or leaderboard performance.
"""

import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

from src.nlp.text_baseline import (
    DISCLAIMER,
    SUPPORTED_METRICS as BASE_METRICS,
    _json_safe,
    _to_native,
    evaluate_text_predictions,
)


PHASE = "6.7"
EXTRA_METRICS = ("mcc", "cohen_kappa", "quadratic_weighted_kappa")
SUPPORTED_EVALUATION_METRICS = tuple(BASE_METRICS) + EXTRA_METRICS
METRIC_ALIASES = {
    "acc": "accuracy",
    "accuracy_score": "accuracy",
    "balanced_acc": "balanced_accuracy",
    "f1_macro": "macro_f1",
    "macro_f1_score": "macro_f1",
    "f1_weighted": "weighted_f1",
    "precision_macro": "macro_precision",
    "recall_macro": "macro_recall",
    "matthews_corrcoef": "mcc",
    "kappa": "cohen_kappa",
    "qwk": "quadratic_weighted_kappa",
    "quadratic_kappa": "quadratic_weighted_kappa",
}
MODEL_COMPLEXITY = {"majority_reference": 0, "baseline": 1, "transformer": 2}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def resolve_metric_name(name):
    """Map a metric name (case, spaces and dashes ignored) to a supported one."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Metric name must be a non-empty string.")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = METRIC_ALIASES.get(key, key)
    if key not in SUPPORTED_EVALUATION_METRICS:
        raise ValueError(
            f"Unsupported metric '{name}'. Supported: "
            f"{list(SUPPORTED_EVALUATION_METRICS)}; aliases: "
            f"{sorted(METRIC_ALIASES)}. Binary F1, AUC and log loss are "
            "not supported by the text pipeline yet."
        )
    return key


def resolve_metric_names(metrics):
    if isinstance(metrics, str):
        metrics = [metrics]
    if metrics is None:
        raise ValueError("At least one metric is required.")
    resolved = []
    for name in metrics:
        key = resolve_metric_name(name)
        if key not in resolved:
            resolved.append(key)
    if not resolved:
        raise ValueError("At least one metric is required.")
    return resolved


def _numeric_labels(values):
    converted = pd.to_numeric(pd.Series(list(values), dtype=object), errors="coerce")
    if converted.isna().any():
        raise ValueError(
            "quadratic_weighted_kappa needs ordinal numeric labels; "
            "the labels are not numeric."
        )
    return converted.to_numpy(dtype=float)


def evaluate_text_metrics(y_true, y_pred, metrics, labels=None):
    """Compute the selected metrics plus per-class report and confusion matrix.

    ``y_true`` must be validation labels. Returns the Phase 6.5 evaluation
    layout with the extra metrics added to ``metrics``.
    """
    metrics = resolve_metric_names(metrics)
    base = [name for name in metrics if name in BASE_METRICS] or ["accuracy"]
    evaluation = evaluate_text_predictions(y_true, y_pred, metrics=base, labels=labels)
    values = dict(evaluation["metrics"])
    true_list = [_to_native(value) for value in y_true]
    pred_list = [_to_native(value) for value in y_pred]
    true_str = [str(value) for value in true_list]
    pred_str = [str(value) for value in pred_list]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in metrics:
            if name == "mcc":
                values[name] = float(matthews_corrcoef(true_str, pred_str))
            elif name == "cohen_kappa":
                values[name] = float(cohen_kappa_score(true_str, pred_str))
            elif name == "quadratic_weighted_kappa":
                values[name] = float(
                    cohen_kappa_score(
                        _numeric_labels(true_list),
                        _numeric_labels(pred_list),
                        weights="quadratic",
                    )
                )
    for name, value in list(values.items()):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            values[name] = 0.0
    evaluation["metrics"] = {name: values[name] for name in metrics}
    evaluation["metric_direction"] = "maximize"
    return _json_safe(evaluation)


def majority_class_reference(train_labels, valid_labels, metrics):
    """Score of predicting the most frequent training label for every row."""
    train_labels = pd.Series(list(train_labels), dtype=object).dropna()
    if train_labels.empty:
        raise ValueError("Training labels are empty.")
    counts = train_labels.map(str).value_counts()
    top = counts.index[0]
    label = next(value for value in train_labels if str(value) == top)
    label = _to_native(label)
    predictions = [label] * len(list(valid_labels))
    evaluation = evaluate_text_metrics(valid_labels, predictions, metrics)
    return _json_safe(
        {
            "name": "majority_class_reference",
            "family": "majority_reference",
            "predicted_label": label,
            "metrics": evaluation["metrics"],
        }
    )


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------


def recommend_text_model(
    candidates,
    primary_metric,
    min_improvement=0.01,
    reference=None,
    valid_rows=None,
    min_valid_rows=50,
):
    """Recommend one candidate from validation results.

    ``candidates`` is a list of dicts with ``name``, ``family``
    (``baseline`` or ``transformer``) and ``metrics``. The rule:

    1. Rank by the primary metric (higher is better); ties go to the
       simpler family, then to the earlier candidate.
    2. If the top candidate is more complex than the best simpler
       candidate but wins by less than ``min_improvement``, the simpler
       candidate is recommended.
    3. Cautions are added when the recommended model does not beat the
       majority-class reference or when the validation split is small.
    """
    primary_metric = resolve_metric_name(primary_metric)
    if (
        isinstance(min_improvement, bool)
        or not isinstance(min_improvement, (int, float))
        or not math.isfinite(min_improvement)
        or min_improvement < 0
    ):
        raise ValueError("min_improvement must be a finite number >= 0.")
    candidates = list(candidates or [])
    if not candidates:
        raise ValueError("At least one candidate is required.")
    for index, item in enumerate(candidates):
        if not isinstance(item, dict) or "metrics" not in item or "name" not in item:
            raise ValueError(f"Candidate {index} must be a dict with name and metrics.")
        if item.get("family") not in ("baseline", "transformer"):
            raise ValueError(f"Candidate {index} family must be 'baseline' or 'transformer'.")
        if primary_metric not in item["metrics"]:
            raise ValueError(f"Candidate '{item['name']}' has no '{primary_metric}' score.")

    def score(index):
        return float(candidates[index]["metrics"][primary_metric])

    order = sorted(
        range(len(candidates)),
        key=lambda i: (-score(i), MODEL_COMPLEXITY[candidates[i]["family"]], i),
    )
    ranking = [
        {
            "rank": rank + 1,
            "name": candidates[index]["name"],
            "family": candidates[index]["family"],
            "score": score(index),
            "metrics": candidates[index]["metrics"],
        }
        for rank, index in enumerate(order)
    ]
    chosen = order[0]
    reason = (
        f"Highest validation {primary_metric} "
        f"({score(chosen):.4f}) among {len(candidates)} candidate(s)."
    )
    top_family = candidates[chosen]["family"]
    simpler = [
        i for i in order
        if MODEL_COMPLEXITY[candidates[i]["family"]] < MODEL_COMPLEXITY[top_family]
    ]
    if simpler:
        best_simple = simpler[0]
        gain = score(chosen) - score(best_simple)
        if gain < min_improvement:
            reason = (
                f"'{candidates[chosen]['name']}' scored {score(chosen):.4f}, only "
                f"{gain:+.4f} above '{candidates[best_simple]['name']}' "
                f"({score(best_simple):.4f}), below min_improvement "
                f"{min_improvement}; the simpler model is recommended."
            )
            chosen = best_simple

    cautions = []
    if reference is not None and primary_metric in reference.get("metrics", {}):
        floor = float(reference["metrics"][primary_metric])
        if score(chosen) <= floor:
            cautions.append(
                f"The recommended model does not beat the majority-class reference "
                f"({primary_metric} {floor:.4f}). Check the data and labels before "
                "submitting."
            )
    if valid_rows is not None and valid_rows < min_valid_rows:
        cautions.append(
            f"Only {valid_rows} validation rows; differences between models are "
            "likely noise."
        )
    if len(candidates) == 1:
        cautions.append("Only one candidate was evaluated.")
    return _json_safe(
        {
            "phase": PHASE,
            "primary_metric": primary_metric,
            "metric_direction": "maximize",
            "min_improvement": float(min_improvement),
            "recommended": {
                "name": candidates[chosen]["name"],
                "family": candidates[chosen]["family"],
                "score": score(chosen),
                "index": chosen,
            },
            "reason": reason,
            "ranking": ranking,
            "reference": reference,
            "cautions": cautions,
            "selection_split": "valid",
            "disclaimer": DISCLAIMER,
        }
    )


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextSubmissionConfig:
    """Submission layout. Every option is recorded in reports."""

    id_column: str
    target_column: str
    output_id_column: str | None = None
    label_mapping: dict | None = None
    allowed_labels: tuple | None = None
    separator: str = ","
    encoding: str = "utf-8"

    def __post_init__(self):
        for name in ("id_column", "target_column"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if self.output_id_column is not None and (
            not isinstance(self.output_id_column, str) or not self.output_id_column.strip()
        ):
            raise ValueError("output_id_column must be None or a non-empty string.")
        if self.resolved_output_id_column == self.target_column:
            raise ValueError("The id and target columns of the submission must differ.")
        if self.label_mapping is not None and not isinstance(self.label_mapping, dict):
            raise TypeError("label_mapping must be a dict or None.")
        if self.allowed_labels is not None and not isinstance(self.allowed_labels, (tuple, list)):
            raise TypeError("allowed_labels must be a tuple, list, or None.")
        if not isinstance(self.separator, str) or len(self.separator) != 1:
            raise ValueError("separator must be a single character.")
        if not isinstance(self.encoding, str) or not self.encoding.strip():
            raise ValueError("encoding must be a non-empty string.")

    @property
    def resolved_output_id_column(self):
        return self.output_id_column or self.id_column

    def to_dict(self):
        data = asdict(self)
        if self.label_mapping is not None:
            data["label_mapping"] = {str(k): v for k, v in self.label_mapping.items()}
        return _json_safe(data)


def _check_ids(ids, label):
    if ids.isna().any():
        raise ValueError(f"{label} IDs contain missing values.")
    if not ids.is_unique:
        raise ValueError(f"{label} IDs must be unique.")


def build_text_submission(test_frame, predictions, config, sample_submission=None):
    """Build a submission DataFrame from test predictions.

    ``predictions`` is a sequence (same order as ``test_frame``) or a
    Series/DataFrame with a ``prediction`` column whose index matches
    ``test_frame``. When ``sample_submission`` is given, its columns and
    row order are used and its IDs must match the test IDs exactly (as a
    set). Returns ``(submission, report)``.
    """
    if not isinstance(config, TextSubmissionConfig):
        raise TypeError("config must be a TextSubmissionConfig.")
    if not isinstance(test_frame, pd.DataFrame):
        raise TypeError("test_frame must be a pandas DataFrame.")
    if test_frame.empty:
        raise ValueError("test_frame must not be empty.")
    if config.id_column not in test_frame.columns:
        raise ValueError(f"ID column '{config.id_column}' is missing from the test data.")
    ids = test_frame[config.id_column].reset_index(drop=True)
    _check_ids(ids, "Test")

    if isinstance(predictions, pd.DataFrame):
        if "prediction" not in predictions.columns:
            raise ValueError("Prediction DataFrame needs a 'prediction' column.")
        if not predictions.index.equals(test_frame.index):
            raise ValueError("Prediction index must match the test data index.")
        values = list(predictions["prediction"])
    elif isinstance(predictions, pd.Series):
        if not predictions.index.equals(test_frame.index):
            raise ValueError("Prediction index must match the test data index.")
        values = list(predictions)
    else:
        values = list(predictions)
    if len(values) != len(test_frame):
        raise ValueError(
            f"Prediction count ({len(values)}) does not match test rows ({len(test_frame)})."
        )
    values = [_to_native(value) for value in values]
    if any(value is None or (isinstance(value, float) and math.isnan(value)) for value in values):
        raise ValueError("Predictions contain missing values.")

    mapped = values
    if config.label_mapping is not None:
        lookup = {str(key): value for key, value in config.label_mapping.items()}
        missing = sorted({str(value) for value in values if str(value) not in lookup})
        if missing:
            raise ValueError(f"label_mapping has no entry for predicted labels: {missing}")
        mapped = [lookup[str(value)] for value in values]

    id_out = config.resolved_output_id_column
    submission = pd.DataFrame({id_out: ids.to_numpy(), config.target_column: mapped})
    reordered = False
    if sample_submission is not None:
        if not isinstance(sample_submission, pd.DataFrame):
            raise TypeError("sample_submission must be a pandas DataFrame.")
        expected = [id_out, config.target_column]
        if sorted(map(str, sample_submission.columns)) != sorted(expected):
            raise ValueError(
                f"Sample submission columns {list(sample_submission.columns)} do not "
                f"match {expected}."
            )
        sample_ids = sample_submission[id_out].reset_index(drop=True)
        _check_ids(sample_ids, "Sample submission")
        if len(sample_ids) != len(ids):
            raise ValueError("Test and sample submission row counts do not match.")
        test_keys = ids.astype(str)
        sample_keys = sample_ids.astype(str)
        if set(test_keys) != set(sample_keys):
            raise ValueError("Test IDs and sample submission IDs do not match.")
        if not test_keys.equals(sample_keys):
            position = {key: i for i, key in enumerate(test_keys)}
            submission = submission.iloc[[position[key] for key in sample_keys]].reset_index(
                drop=True
            )
            submission[id_out] = sample_ids.to_numpy()
            reordered = True
        submission = submission[list(sample_submission.columns)]

    validation = validate_text_submission(
        submission,
        expected_ids=ids,
        config=config,
    )
    report = {
        "phase": PHASE,
        "rows": int(len(submission)),
        "columns": [str(column) for column in submission.columns],
        "config": config.to_dict(),
        "reordered_to_sample": reordered,
        "sample_submission_used": sample_submission is not None,
        "prediction_distribution": {
            str(key): int(value)
            for key, value in submission[config.target_column].astype(str).value_counts().items()
        },
        "validation": validation,
        "test_labels_used": False,
    }
    return submission, _json_safe(report)


def validate_text_submission(submission, expected_ids, config):
    """Check row count, ID set, uniqueness, missing values and labels."""
    if not isinstance(config, TextSubmissionConfig):
        raise TypeError("config must be a TextSubmissionConfig.")
    id_out = config.resolved_output_id_column
    for column in (id_out, config.target_column):
        if column not in submission.columns:
            raise ValueError(f"Submission is missing column '{column}'.")
    expected_ids = pd.Series(list(expected_ids), dtype=object)
    ids = submission[id_out].reset_index(drop=True)
    _check_ids(ids, "Submission")
    if len(submission) != len(expected_ids):
        raise ValueError(
            f"Submission has {len(submission)} rows; expected {len(expected_ids)}."
        )
    if set(ids.astype(str)) != set(expected_ids.astype(str)):
        raise ValueError("Submission IDs do not match the test IDs.")
    if submission[config.target_column].isna().any():
        raise ValueError("Submission target column contains missing values.")
    if config.allowed_labels is not None:
        allowed = {str(value) for value in config.allowed_labels}
        bad = sorted(
            {str(value) for value in submission[config.target_column] if str(value) not in allowed}
        )
        if bad:
            raise ValueError(f"Submission contains labels outside allowed_labels: {bad}")
    return {"valid": True, "rows": int(len(submission)), "unique_ids": int(ids.nunique())}


def save_text_submission(submission, path, config, overwrite=False):
    """Write the submission CSV. Existing files are not overwritten by default."""
    if not isinstance(config, TextSubmissionConfig):
        raise TypeError("config must be a TextSubmissionConfig.")
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Submission path must end with .csv.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing submission: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, sep=config.separator, encoding=config.encoding)
    reread = pd.read_csv(path, sep=config.separator, encoding=config.encoding)
    if len(reread) != len(submission) or list(reread.columns) != list(map(str, submission.columns)):
        raise RuntimeError("Submission file check after writing failed.")
    return str(path)
