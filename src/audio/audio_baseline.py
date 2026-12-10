"""Phase 7.4 - Classical audio classification baseline on Phase 7.3 features.

Input is the Phase 7.3 output folder (``features.csv`` +
``feature_names.json``) or an equivalent DataFrame with ``row``,
``segment``, ``split``, ``label`` and numeric feature columns
(MFCC / log-mel / spectral summary statistics).

* ``AudioBaselineConfig``: model (``majority`` reference,
  ``logistic_regression``, ``linear_svc``, ``random_forest``,
  ``lightgbm``), seed, class weighting, and model options.
* ``AudioBaselineClassifier``: ``fit`` uses TRAIN rows only. The
  ``StandardScaler`` is part of the pipeline, so its mean/std are fitted
  on train only. Prediction reads only the feature columns; a label
  column in the input is never used.
* Segment aggregation: when Phase 7.2 cut a file into chunks, the
  segment scores (probabilities, or decision scores for ``linear_svc``)
  are averaged per file and metrics are computed per file
  (``level="file"``, default) or per segment (``level="segment"``).
* ``evaluate_audio_predictions``: selected metrics (accuracy,
  balanced accuracy, macro/weighted F1, macro precision/recall), a
  per-class report, and a confusion matrix.
* ``run_audio_baseline`` / ``run_audio_baselines``: fit on train,
  evaluate on valid, predict test without test labels, rank models on a
  validation metric, compare with the majority-class reference, and give
  a simple recommendation.
* ``save_audio_baseline_artifacts`` and the CLI
  ``python -m src.audio.audio_baseline FEATURES_DIR --output OUT_DIR``.

LightGBM is optional and imported lazily; when it cannot be imported the
model is skipped with a warning. Nothing is downloaded.

Metrics are validation-split metrics on the data provided. They are not
a claim about real-world or leaderboard performance.
"""

import argparse
import importlib
import json
import math
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


__all__ = [
    "DEFAULT_METRICS",
    "DEFAULT_MODELS",
    "DISCLAIMER",
    "SUPPORTED_METRICS",
    "SUPPORTED_MODELS",
    "AudioBaselineClassifier",
    "AudioBaselineConfig",
    "AudioBaselineResult",
    "aggregate_segment_scores",
    "evaluate_audio_predictions",
    "lightgbm_available",
    "load_feature_table",
    "run_audio_baseline",
    "run_audio_baselines",
    "save_audio_baseline_artifacts",
    "build_parser",
    "main",
]

PHASE = "7.4"
SUPPORTED_MODELS = (
    "majority",
    "logistic_regression",
    "linear_svc",
    "random_forest",
    "lightgbm",
)
DEFAULT_MODELS = ("logistic_regression", "linear_svc", "random_forest", "lightgbm")
REFERENCE_MODEL = "majority"
SUPPORTED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
)
DEFAULT_METRICS = ("accuracy", "macro_f1", "weighted_f1")
LEVELS = ("file", "segment")
ID_COLUMNS = ("row", "segment", "split", "label", "relative_path",
              "source_path", "sample_rate", "sha256")
PREDICTION_COLUMN = "prediction"
MIN_ROWS_PER_CLASS_WARNING = 5
RECOMMENDATION_MARGIN = 0.02
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard "
    "performance."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_json_safe(item) for item in value]
    return str(value)


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def lightgbm_available():
    """True when ``lightgbm`` can be imported (no installation attempted)."""
    try:
        importlib.import_module("lightgbm")
    except Exception:  # a broken install counts as unavailable
        return False
    return True


def _versions():
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        versions["lightgbm"] = importlib.import_module("lightgbm").__version__
    except Exception:
        versions["lightgbm"] = None
    return versions


def _check_positive_int(name, value, allow_none=False):
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be an int >= 1{suffix}.")


def _check_positive_float(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioBaselineConfig:
    """Model options. Every option is recorded in the JSON report."""

    model: str = "logistic_regression"
    seed: int = 42
    class_weight: str | None = None
    scale_features: bool = True
    C: float = 1.0
    max_iter: int = 2000
    n_estimators: int = 200
    max_depth: int | None = None
    min_samples_leaf: int = 1
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 5

    def __post_init__(self):
        if self.model not in SUPPORTED_MODELS:
            raise ValueError(f"model must be one of {SUPPORTED_MODELS}.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, (int, np.integer))
            or self.seed < 0
        ):
            raise ValueError("seed must be an int >= 0.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if not isinstance(self.scale_features, bool):
            raise TypeError("scale_features must be a bool.")
        _check_positive_float("C", self.C)
        _check_positive_float("learning_rate", self.learning_rate)
        _check_positive_int("max_iter", self.max_iter)
        _check_positive_int("n_estimators", self.n_estimators)
        _check_positive_int("max_depth", self.max_depth, allow_none=True)
        _check_positive_int("min_samples_leaf", self.min_samples_leaf)
        _check_positive_int("min_child_samples", self.min_child_samples)
        if (
            isinstance(self.num_leaves, bool)
            or not isinstance(self.num_leaves, (int, np.integer))
            or self.num_leaves < 2
        ):
            raise ValueError("num_leaves must be an int >= 2.")

    def to_dict(self):
        return _json_safe(asdict(self))

    @classmethod
    def from_dict(cls, data):
        return cls(**dict(data))


# ---------------------------------------------------------------------------
# Feature table
# ---------------------------------------------------------------------------


def load_feature_table(features_dir):
    """Read a Phase 7.3 output folder.

    Returns ``(table, feature_names, state)``. Identifier columns are read
    as strings (an empty label stays empty), feature columns as float.
    ``state`` is ``feature_state.json`` or ``{}`` when it is missing.
    """
    folder = Path(features_dir)
    features_csv = folder / "features.csv"
    names_json = folder / "feature_names.json"
    if not features_csv.is_file():
        raise FileNotFoundError(f"features.csv not found in {folder} (Phase 7.3 output expected).")
    if not names_json.is_file():
        raise FileNotFoundError(f"feature_names.json not found in {folder}.")
    feature_names = json.loads(names_json.read_text(encoding="utf-8"))
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("feature_names.json must hold a non-empty list.")
    header = pd.read_csv(features_csv, nrows=0).columns
    missing = [name for name in feature_names if name not in header]
    if missing:
        raise ValueError(f"features.csv lacks feature columns: {missing[:5]}")
    dtypes = {column: str for column in header if column not in feature_names}
    dtypes.update({name: np.float64 for name in feature_names})
    table = pd.read_csv(features_csv, dtype=dtypes, keep_default_na=False,
                        na_values={name: ["", "nan", "NaN"] for name in feature_names})
    state = {}
    state_json = folder / "feature_state.json"
    if state_json.is_file():
        state = json.loads(state_json.read_text(encoding="utf-8"))
    return table, list(feature_names), state


def _check_table(table, feature_names, target_column, split_column):
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    feature_names = list(feature_names)
    if not feature_names:
        raise ValueError("At least one feature column is required.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must be unique.")
    for column in (target_column, split_column):
        if column not in table.columns:
            raise ValueError(f"Column '{column}' does not exist in the feature table.")
        if column in feature_names:
            raise ValueError(f"Column '{column}' cannot also be a feature column.")
    missing = [name for name in feature_names if name not in table.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing[:5]}")
    return feature_names


def _split_frames(table, split_column):
    split = table[split_column].map(_text).str.strip().str.lower()
    split = split.replace({"val": "valid", "validation": "valid", "dev": "valid"})
    return (
        table[split == "train"],
        table[split == "valid"],
        table[split == "test"],
    )


def _file_keys(frame, key_column):
    if key_column is not None and key_column in frame.columns:
        return frame[key_column].map(_text).tolist()
    return [str(index) for index in frame.index]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


class AudioBaselineClassifier:
    """Scaler + classical classifier, fitted on training rows only."""

    def __init__(self, feature_names, config=None):
        feature_names = list(feature_names)
        if not feature_names:
            raise ValueError("At least one feature column is required.")
        if config is None:
            config = AudioBaselineConfig()
        if not isinstance(config, AudioBaselineConfig):
            raise TypeError("config must be an AudioBaselineConfig.")
        self.feature_names = feature_names
        self.config = config
        self.pipeline_ = None
        self.classes_ = None
        self.fit_rows_ = None
        self.fit_warnings_ = []
        self.is_fitted = False

    @property
    def score_type(self):
        return "decision_function" if self.config.model == "linear_svc" else "probability"

    def _matrix(self, frame):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing[:5]}")
        values = frame[self.feature_names].to_numpy(dtype=np.float64)
        if values.size and not np.all(np.isfinite(values)):
            bad = int((~np.isfinite(values)).any(axis=1).sum())
            raise ValueError(f"{bad} row(s) contain NaN or infinite feature values.")
        return values

    def _estimator(self):
        config = self.config
        seed = int(config.seed)
        if config.model == "majority":
            return DummyClassifier(strategy="prior")
        if config.model == "logistic_regression":
            return LogisticRegression(C=float(config.C), class_weight=config.class_weight,
                                      max_iter=config.max_iter, random_state=seed)
        if config.model == "linear_svc":
            return LinearSVC(C=float(config.C), class_weight=config.class_weight,
                             max_iter=config.max_iter, random_state=seed)
        if config.model == "random_forest":
            return RandomForestClassifier(
                n_estimators=config.n_estimators, max_depth=config.max_depth,
                min_samples_leaf=config.min_samples_leaf,
                class_weight=config.class_weight, random_state=seed, n_jobs=1)
        if not lightgbm_available():
            raise ImportError("lightgbm is not installed; the lightgbm model is unavailable.")
        lightgbm = importlib.import_module("lightgbm")
        return lightgbm.LGBMClassifier(
            n_estimators=config.n_estimators, learning_rate=float(config.learning_rate),
            num_leaves=config.num_leaves,
            max_depth=-1 if config.max_depth is None else config.max_depth,
            min_child_samples=config.min_child_samples,
            class_weight=config.class_weight, random_state=seed,
            deterministic=True, force_col_wise=True, n_jobs=1, verbose=-1)

    def fit(self, train_frame, target_column="label"):
        if not isinstance(train_frame, pd.DataFrame):
            raise TypeError("train_frame must be a pandas DataFrame.")
        if target_column not in train_frame.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in train.")
        if target_column in self.feature_names:
            raise ValueError("Target column cannot also be a feature column.")
        if train_frame.empty:
            raise ValueError("Cannot fit on an empty training table.")
        labels = train_frame[target_column].map(_text)
        if (labels.str.strip() == "").any():
            raise ValueError("Training labels contain missing values.")
        if labels.nunique() < 2:
            raise ValueError("At least two classes are required in train.")
        values = self._matrix(train_frame)
        steps = []
        if self.config.scale_features:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", self._estimator()))
        pipeline = Pipeline(steps)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if self.config.model == "lightgbm":
                frame = pd.DataFrame(values, columns=[f"f{i}" for i in range(values.shape[1])])
                pipeline.set_output(transform="pandas")
                pipeline.fit(frame, labels.to_numpy())
            else:
                pipeline.fit(values, labels.to_numpy())
        self.fit_warnings_ = sorted(
            {f"{item.category.__name__}: {item.message}" for item in caught}
        )
        self.pipeline_ = pipeline
        self.classes_ = [str(label) for label in pipeline.classes_]
        self.fit_rows_ = int(len(train_frame))
        self.is_fitted = True
        return self

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("AudioBaselineClassifier must be fitted before use.")

    def _input(self, frame):
        values = self._matrix(frame)
        if self.config.model == "lightgbm":
            return pd.DataFrame(values, columns=[f"f{i}" for i in range(values.shape[1])])
        return values

    def scores(self, frame):
        """Per-class scores, shape ``(rows, n_classes)``, order ``classes_``.

        Probabilities for every model except ``linear_svc``, which returns
        decision scores (a binary problem is expanded to ``[-s, s]``).
        """
        self._check_fitted()
        if len(frame) == 0:
            return np.zeros((0, len(self.classes_)), dtype=np.float64)
        data = self._input(frame)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.score_type == "probability":
                return np.asarray(self.pipeline_.predict_proba(data), dtype=np.float64)
            raw = np.asarray(self.pipeline_.decision_function(data), dtype=np.float64)
        if raw.ndim == 1:
            raw = np.column_stack([-raw, raw])
        return raw

    def predict(self, frame):
        """Segment-level labels using only the feature columns."""
        scores = self.scores(frame)
        classes = np.array(self.classes_, dtype=object)
        return classes[np.argmax(scores, axis=1)] if len(scores) else np.array([], dtype=object)

    def feature_importance(self, top=15):
        """Largest absolute importances (tree models) or mean |coef| (linear)."""
        self._check_fitted()
        model = self.pipeline_.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_, dtype=np.float64)
            kind = "split_or_impurity_importance"
        elif hasattr(model, "coef_"):
            values = np.abs(np.asarray(model.coef_, dtype=np.float64)).mean(axis=0)
            kind = "mean_abs_coefficient_on_scaled_features"
        else:
            return None
        order = np.argsort(-values, kind="stable")[: int(top)]
        return {
            "kind": kind,
            "top": [{"feature": self.feature_names[i], "value": float(values[i])}
                    for i in order],
        }

    def get_state(self):
        self._check_fitted()
        return _json_safe({
            "config": self.config.to_dict(),
            "classes": list(self.classes_),
            "n_features": len(self.feature_names),
            "fit_rows": self.fit_rows_,
            "fit_split": "train",
            "scaler_fit_on": "train" if self.config.scale_features else None,
            "score_type": self.score_type,
            "fit_warnings": list(self.fit_warnings_),
            "feature_importance": self.feature_importance(),
        })


# ---------------------------------------------------------------------------
# Segment aggregation and evaluation
# ---------------------------------------------------------------------------


def aggregate_segment_scores(keys, scores, classes):
    """Average segment scores per file key.

    Returns ``(file_keys, mean_scores, segment_counts)`` with file keys in
    order of first appearance. Ties go to the first class in ``classes``.
    """
    keys = [str(key) for key in keys]
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != len(keys) or scores.shape[1] != len(classes):
        raise ValueError("scores must have shape (len(keys), len(classes)).")
    order = list(dict.fromkeys(keys))
    position = {key: index for index, key in enumerate(order)}
    sums = np.zeros((len(order), scores.shape[1]), dtype=np.float64)
    counts = np.zeros(len(order), dtype=np.int64)
    for key, row in zip(keys, scores):
        sums[position[key]] += row
        counts[position[key]] += 1
    means = sums / np.maximum(counts, 1)[:, None]
    return order, means, counts


def evaluate_audio_predictions(y_true, y_pred, metrics=DEFAULT_METRICS, labels=None):
    """Selected metrics, per-class report, and confusion matrix (labels as str)."""
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("At least one metric is required.")
    unknown = [name for name in metrics if name not in SUPPORTED_METRICS]
    if unknown:
        raise ValueError(f"Unsupported metrics {unknown}; use {SUPPORTED_METRICS}.")
    y_true = [_text(label) for label in y_true]
    y_pred = [_text(label) for label in y_pred]
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Cannot evaluate an empty prediction set.")
    if any(label.strip() == "" for label in y_true):
        raise ValueError("y_true contains missing labels.")
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    labels = list(dict.fromkeys(str(label) for label in labels))
    for label in sorted(set(y_true) | set(y_pred)):
        if label not in labels:
            labels.append(label)
    true = np.asarray(y_true, dtype=object)
    pred = np.asarray(y_pred, dtype=object)
    calculators = {
        "accuracy": lambda: accuracy_score(true, pred),
        "balanced_accuracy": lambda: balanced_accuracy_score(true, pred),
        "macro_f1": lambda: f1_score(true, pred, labels=labels, average="macro",
                                     zero_division=0),
        "weighted_f1": lambda: f1_score(true, pred, labels=labels, average="weighted",
                                        zero_division=0),
        "macro_precision": lambda: precision_score(true, pred, labels=labels,
                                                   average="macro", zero_division=0),
        "macro_recall": lambda: recall_score(true, pred, labels=labels,
                                             average="macro", zero_division=0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = {name: float(calculators[name]()) for name in metrics}
        report = classification_report(true, pred, labels=labels, target_names=labels,
                                       output_dict=True, zero_division=0)
    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    matrix = confusion_matrix(true, pred, labels=labels)
    return _json_safe({
        "metrics": values,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "rows": "true label",
            "columns": "predicted label",
            "matrix": matrix.tolist(),
        },
        "rows": len(y_true),
    })


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioBaselineResult:
    classifier: AudioBaselineClassifier
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    report: dict = field(default_factory=dict)


def _distribution(values):
    counts = pd.Series([_text(value) for value in values], dtype=object).value_counts()
    return {str(key): int(value) for key, value in counts.items()}


def _first_values(frame, keys, column):
    if column not in frame.columns:
        return [""] * len(keys)
    mapping = {}
    for key, value in zip(_file_keys(frame, "row"), frame[column].map(_text)):
        mapping.setdefault(key, value)
    return [mapping.get(key, "") for key in keys]


def _predict_frame(classifier, frame, level, key_column, target_column=None):
    """Prediction table at file or segment level for one split."""
    scores = classifier.scores(frame)
    classes = list(classifier.classes_)
    if level == "file":
        keys = _file_keys(frame, key_column)
        keys, scores, counts = aggregate_segment_scores(keys, scores, classes)
        output = pd.DataFrame({key_column or "row_index": keys})
        output["segments"] = counts
        for column in ("relative_path",):
            if column in frame.columns and key_column == "row":
                output[column] = _first_values(frame, keys, column)
        if target_column is not None:
            truth = {}
            for key, value in zip(_file_keys(frame, key_column),
                                  frame[target_column].map(_text)):
                truth.setdefault(key, set()).add(value)
            conflicting = sorted(key for key, value in truth.items() if len(value) > 1)
            if conflicting:
                raise ValueError(
                    f"Segments of the same file have different labels: {conflicting[:5]}")
            output[target_column] = [next(iter(truth[key])) for key in keys]
    else:
        output = pd.DataFrame(index=range(len(frame)))
        for column in ("row", "segment", "relative_path"):
            if column in frame.columns:
                output[column] = frame[column].map(_text).to_numpy()
        if target_column is not None:
            output[target_column] = frame[target_column].map(_text).to_numpy()
    predictions = (np.array(classes, dtype=object)[np.argmax(scores, axis=1)]
                   if len(scores) else np.array([], dtype=object))
    output[PREDICTION_COLUMN] = predictions
    if classifier.score_type == "probability" and len(scores):
        output["confidence"] = scores.max(axis=1)
        for index, label in enumerate(classes):
            output[f"proba_{label}"] = scores[:, index]
    return output


def _resolve_metrics(metrics):
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    unknown = [name for name in metrics if name not in SUPPORTED_METRICS]
    if unknown or not metrics:
        raise ValueError(f"metrics must be a non-empty subset of {SUPPORTED_METRICS}.")
    return metrics


def run_audio_baseline(table, feature_names, config=None, metrics=DEFAULT_METRICS,
                       level="file", target_column="label", split_column="split",
                       key_column="row", feature_state=None):
    """Fit on train, evaluate on valid, and predict test without labels.

    ``table`` holds every split (column ``split`` = train / valid / test).
    Test labels, if present, are blanked before prediction and never read.
    """
    if config is None:
        config = AudioBaselineConfig()
    if not isinstance(config, AudioBaselineConfig):
        raise TypeError("config must be an AudioBaselineConfig.")
    metrics = _resolve_metrics(metrics)
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}.")
    feature_names = _check_table(table, feature_names, target_column, split_column)
    if level == "file" and key_column is not None and key_column not in table.columns:
        key_column = None
    train, valid, test = _split_frames(table, split_column)
    if train.empty:
        raise ValueError("No training rows (split == 'train').")
    if valid.empty:
        raise ValueError("No validation rows (split == 'valid'); run Phase 7.2 with a valid split.")
    if (valid[target_column].map(_text).str.strip() == "").any():
        raise ValueError("Validation labels contain missing values.")

    classifier = AudioBaselineClassifier(feature_names, config)
    classifier.fit(train, target_column)

    report_warnings = list(classifier.fit_warnings_)
    train_labels = train[target_column].map(_text)
    small = sorted(label for label, count in train_labels.value_counts().items()
                   if count < MIN_ROWS_PER_CLASS_WARNING)
    if small:
        report_warnings.append(
            f"Classes with fewer than {MIN_ROWS_PER_CLASS_WARNING} training rows: {small}")
    unseen = sorted(set(valid[target_column].map(_text)) - set(classifier.classes_))
    if unseen:
        report_warnings.append(
            f"Validation labels not present in train (never predicted): {unseen}")
    if key_column is not None and key_column in table.columns:
        overlap = (set(_file_keys(train, key_column))
                   & set(_file_keys(valid, key_column)))
        if overlap:
            report_warnings.append(
                f"{len(overlap)} file key(s) appear in both train and valid.")
    if "sha256" in table.columns:
        shared = (set(train["sha256"].map(_text)) - {""}) & set(valid["sha256"].map(_text))
        if shared:
            report_warnings.append(
                f"{len(shared)} identical audio segment(s) (sha256) in both train and valid.")

    valid_predictions = _predict_frame(classifier, valid, level, key_column, target_column)
    evaluation = evaluate_audio_predictions(
        valid_predictions[target_column], valid_predictions[PREDICTION_COLUMN],
        metrics=metrics,
        labels=list(classifier.classes_) + unseen)
    valid_predictions["correct"] = (
        valid_predictions[target_column] == valid_predictions[PREDICTION_COLUMN])

    test_predictions = None
    test_report = None
    if not test.empty:
        test_input = test.copy()
        labels_present = int((test_input[target_column].map(_text).str.strip() != "").sum())
        test_input[target_column] = ""
        if labels_present:
            report_warnings.append(
                f"Test rows had {labels_present} non-empty label(s); they were blanked and not used.")
        test_predictions = _predict_frame(classifier, test_input, level, key_column)
        test_report = {
            "segments": int(len(test_input)),
            "rows": int(len(test_predictions)),
            "labels_used": False,
            "labels_blanked": labels_present,
            "prediction_distribution": _distribution(test_predictions[PREDICTION_COLUMN]),
        }

    primary = metrics[0]
    report = {
        "phase": PHASE,
        "task": "audio_classification_baseline",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(config.seed),
        "model": config.model,
        "config": config.to_dict(),
        "evaluation_level": level,
        "key_column": key_column,
        "score_aggregation": ("mean of segment " + classifier.score_type
                              if level == "file" else None),
        "target_column": target_column,
        "classes": list(classifier.classes_),
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "segments": {"train": int(len(train)), "valid": int(len(valid)),
                     "test": int(len(test))},
        "rows": {"valid": int(len(valid_predictions)),
                 "test": None if test_predictions is None else int(len(test_predictions))},
        "label_distribution": {
            "train": _distribution(train[target_column]),
            "valid": _distribution(valid_predictions[target_column]),
        },
        "model_state": classifier.get_state(),
        "validation": evaluation,
        "primary_metric": {"name": primary, "value": evaluation["metrics"][primary]},
        "test": test_report,
        "leakage_guards": {
            "fit_on": "train",
            "scaler_fit_on": "train" if config.scale_features else None,
            "valid_used_for": "evaluation and model ranking only",
            "test_labels_used": False,
        },
        "features": None,
        "versions": _versions(),
        "warnings": report_warnings,
        "disclaimer": DISCLAIMER,
    }
    if feature_state:
        report["features"] = {
            "phase": feature_state.get("phase"),
            "config_id": feature_state.get("config_id"),
            "config": feature_state.get("config"),
            "source": feature_state.get("source"),
        }
    return AudioBaselineResult(
        classifier=classifier,
        valid_predictions=valid_predictions,
        test_predictions=test_predictions,
        report=_json_safe(report),
    )


def _recommend(results, ranking, primary_metric, reference_index):
    if reference_index is None:
        best = results[ranking[0]].report
        return {
            "model": best["model"],
            "reason": f"Highest validation {primary_metric}; no majority reference was run.",
            "beats_reference": None,
        }
    reference_value = results[reference_index].report["validation"]["metrics"][primary_metric]
    candidates = [index for index in ranking if index != reference_index]
    if not candidates:
        return {"model": None, "reason": "Only the majority reference was run.",
                "beats_reference": None}
    best_index = candidates[0]
    best = results[best_index].report
    value = best["validation"]["metrics"][primary_metric]
    margin = value - reference_value
    if margin > RECOMMENDATION_MARGIN:
        reason = (f"{best['model']} has the highest validation {primary_metric} "
                  f"({value:.4f}), {margin:.4f} above the majority reference "
                  f"({reference_value:.4f}). Validation only; confirm with more data "
                  f"or cross-validation before relying on it.")
        beats = True
    else:
        reason = (f"No model beats the majority reference ({reference_value:.4f}) by more "
                  f"than {RECOMMENDATION_MARGIN} on validation {primary_metric}; check "
                  f"labels, data size, and features before tuning models.")
        beats = False
    return {"model": best["model"], "index": best_index, "reason": reason,
            "beats_reference": beats, "reference_value": reference_value,
            "margin": margin}


def run_audio_baselines(table, feature_names, models=DEFAULT_MODELS, configs=None,
                        metrics=DEFAULT_METRICS, primary_metric=None, seed=42,
                        class_weight=None, include_reference=True, **kwargs):
    """Run several models and rank them by a validation metric.

    ``configs`` (a list of ``AudioBaselineConfig``) overrides ``models``.
    The majority-class reference is added unless ``include_reference`` is
    False. An unavailable LightGBM is skipped with a warning. Returns
    ``(results, comparison)``.
    """
    metrics = _resolve_metrics(metrics)
    if primary_metric is None:
        primary_metric = metrics[0]
    if primary_metric not in metrics:
        raise ValueError("primary_metric must be one of the selected metrics.")
    if configs is None:
        if isinstance(models, str):
            models = [models]
        models = list(dict.fromkeys(models))
        unknown = [name for name in models if name not in SUPPORTED_MODELS]
        if unknown:
            raise ValueError(f"Unknown models {unknown}; use {SUPPORTED_MODELS}.")
        configs = [AudioBaselineConfig(model=name, seed=seed, class_weight=class_weight)
                   for name in models]
    configs = list(configs)
    for config in configs:
        if not isinstance(config, AudioBaselineConfig):
            raise TypeError("configs must contain AudioBaselineConfig objects.")
    if include_reference and not any(c.model == REFERENCE_MODEL for c in configs):
        base_seed = configs[0].seed if configs else seed
        configs = [AudioBaselineConfig(model=REFERENCE_MODEL, seed=base_seed)] + configs
    skipped = []
    if not lightgbm_available():
        kept = [c for c in configs if c.model != "lightgbm"]
        if len(kept) != len(configs):
            skipped.append({"model": "lightgbm", "reason": "lightgbm is not installed"})
        configs = kept
    if not configs:
        raise ValueError("No model left to run.")

    results = [run_audio_baseline(table, feature_names, config=config, metrics=metrics,
                                  **kwargs)
               for config in configs]
    ranking = sorted(
        range(len(results)),
        key=lambda i: (-results[i].report["validation"]["metrics"][primary_metric], i),
    )
    reference_index = next((i for i, r in enumerate(results)
                            if r.report["model"] == REFERENCE_MODEL), None)
    recommendation = _recommend(results, ranking, primary_metric, reference_index)
    comparison = _json_safe({
        "phase": PHASE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "primary_metric": primary_metric,
        "metrics": metrics,
        "selection_split": "valid",
        "ranking": [
            {
                "rank": rank + 1,
                "index": index,
                "model": results[index].report["model"],
                "is_reference": results[index].report["model"] == REFERENCE_MODEL,
                "seed": results[index].report["seed"],
                "metrics": results[index].report["validation"]["metrics"],
                "warnings": len(results[index].report["warnings"]),
            }
            for rank, index in enumerate(ranking)
        ],
        "best_index": ranking[0],
        "recommendation": recommendation,
        "skipped_models": skipped,
        "disclaimer": DISCLAIMER,
    })
    return results, comparison


def save_audio_baseline_artifacts(results, comparison, output_dir):
    """Write comparison.json and one folder per model. Never overwrites.

    ``output_dir`` must be new or empty. Each model folder holds
    ``baseline_report.json``, ``valid_predictions.csv`` and (when a test
    split exists) ``test_predictions.csv``.
    """
    if isinstance(results, AudioBaselineResult):
        results = [results]
    results = list(results)
    if not results or not all(isinstance(r, AudioBaselineResult) for r in results):
        raise TypeError("results must be AudioBaselineResult objects.")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    used = {}
    for index, result in enumerate(results):
        name = result.report["model"]
        used[name] = used.get(name, 0) + 1
        folder_name = name if used[name] == 1 else f"{name}_{used[name]}"
        folder = output / folder_name
        folder.mkdir()
        entry = {}
        report_path = folder / "baseline_report.json"
        report_path.write_text(json.dumps(result.report, indent=2, ensure_ascii=False),
                               encoding="utf-8")
        entry["report"] = str(report_path)
        valid_path = folder / "valid_predictions.csv"
        result.valid_predictions.to_csv(valid_path, index=False, lineterminator="\n")
        entry["valid_predictions"] = str(valid_path)
        if result.test_predictions is not None:
            test_path = folder / "test_predictions.csv"
            result.test_predictions.to_csv(test_path, index=False, lineterminator="\n")
            entry["test_predictions"] = str(test_path)
        paths[f"{index}:{folder_name}"] = entry
    if comparison is not None:
        comparison_path = output / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        paths["comparison"] = str(comparison_path)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _csv_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.audio.audio_baseline",
        description="Phase 7.4 audio classification baseline on Phase 7.3 features "
                    "(scikit-learn, optional LightGBM). Validation metrics only.")
    parser.add_argument("features_dir", help="Phase 7.3 output folder (features.csv).")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help=f"Comma list from {','.join(SUPPORTED_MODELS)}.")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help=f"Comma list from {','.join(SUPPORTED_METRICS)}.")
    parser.add_argument("--primary-metric", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--level", choices=LEVELS, default="file")
    parser.add_argument("--no-reference", action="store_true",
                        help="Do not add the majority-class reference.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        table, feature_names, state = load_feature_table(args.features_dir)
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        results, comparison = run_audio_baselines(
            table, feature_names, models=_csv_list(args.models),
            metrics=_csv_list(args.metrics), primary_metric=args.primary_metric,
            seed=args.seed,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            include_reference=not args.no_reference, level=args.level,
            feature_state=state)
        save_audio_baseline_artifacts(results, comparison, output)
    except (ValueError, TypeError, ImportError, FileExistsError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    primary = comparison["primary_metric"]
    print(f"Validation {primary} (level={args.level}):")
    for entry in comparison["ranking"]:
        tag = " (reference)" if entry["is_reference"] else ""
        print(f"  {entry['rank']}. {entry['model']}{tag}: {entry['metrics'][primary]:.4f}")
    for item in comparison["skipped_models"]:
        print(f"  skipped {item['model']}: {item['reason']}")
    print(f"Recommendation: {comparison['recommendation']['reason']}")
    print(f"Output: {output}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
