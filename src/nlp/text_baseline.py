"""Phase 6.5 - TF-IDF + linear model baseline for text classification.

This module trains a simple, reproducible baseline on top of the
Phase 6.4 output (``PreparedTextData``) or on plain train/valid/test
DataFrames:

* ``TextBaselineConfig``: TF-IDF options (word n-grams, optional
  character n-grams) and the linear model (``logistic_regression`` or
  ``linear_svc``), plus the random seed.
* ``TextBaselineClassifier``: ``fit`` uses the training split only
  (vectorizer vocabulary, IDF weights, and model). ``predict`` reads
  only the text columns, so a label column in the input is never used.
* ``evaluate_text_predictions``: accuracy, macro/weighted F1 and other
  selected metrics, a per-class report, and a confusion matrix.
* ``run_text_baseline`` / ``run_text_baselines``: fit on train,
  evaluate on valid, predict test without test labels, and build a
  JSON-safe report (configuration, seed, metrics, warnings).
* ``save_text_baseline_artifacts``: writes the JSON report and the
  prediction CSV files; existing files are never overwritten.

Metrics are validation-split metrics on the data provided. They are not
a claim about real-world or leaderboard performance.
"""

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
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
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.nlp.text_preprocessor import PreparedTextData


PHASE = "6.5"
SUPPORTED_MODELS = ("logistic_regression", "linear_svc")
SUPPORTED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
)
DEFAULT_METRICS = ("accuracy", "macro_f1", "weighted_f1")
PREDICTION_COLUMN = "prediction"
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard "
    "performance."
)
MIN_ROWS_PER_CLASS_WARNING = 5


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


def _normalize_columns(text_columns):
    if isinstance(text_columns, str):
        text_columns = [text_columns]
    if text_columns is None:
        raise ValueError("text_columns must not be None.")
    columns = list(text_columns)
    if not columns:
        raise ValueError("At least one text column is required.")
    for column in columns:
        if not isinstance(column, str) or not column.strip():
            raise ValueError("Text column names must be non-empty strings.")
    if len(set(columns)) != len(columns):
        raise ValueError("Text columns must be unique.")
    return columns


def _check_ngram_range(name, value):
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or value[0] < 1
        or value[1] < value[0]
    ):
        raise ValueError(f"{name} must be a tuple (min_n, max_n) with 1 <= min_n <= max_n.")


def _check_df(name, value):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int >= 1 or a float in (0, 1].")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"{name} must be an int >= 1 or a float in (0, 1].")
        return
    if isinstance(value, float):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be an int >= 1 or a float in (0, 1].")
        return
    raise ValueError(f"{name} must be an int >= 1 or a float in (0, 1].")


def _label_key(label):
    return (type(label).__name__, str(label))


def _to_native(label):
    if isinstance(label, np.generic):
        return label.item()
    return label


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextBaselineConfig:
    """TF-IDF + linear model options. Every option is recorded in reports."""

    model: str = "logistic_regression"
    word_ngram_range: tuple = (1, 2)
    use_char_ngrams: bool = False
    char_ngram_range: tuple = (2, 5)
    lowercase: bool = True
    min_df: object = 1
    max_df: object = 1.0
    max_features: int | None = None
    sublinear_tf: bool = True
    C: float = 1.0
    class_weight: str | None = None
    max_iter: int = 2000
    seed: int = 42

    def __post_init__(self):
        if self.model not in SUPPORTED_MODELS:
            raise ValueError(f"model must be one of {SUPPORTED_MODELS}.")
        _check_ngram_range("word_ngram_range", self.word_ngram_range)
        _check_ngram_range("char_ngram_range", self.char_ngram_range)
        for name in ("use_char_ngrams", "lowercase", "sublinear_tf"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        _check_df("min_df", self.min_df)
        _check_df("max_df", self.max_df)
        if self.max_features is not None and (
            isinstance(self.max_features, bool)
            or not isinstance(self.max_features, int)
            or self.max_features < 1
        ):
            raise ValueError("max_features must be None or an int >= 1.")
        if (
            isinstance(self.C, bool)
            or not isinstance(self.C, (int, float))
            or not math.isfinite(self.C)
            or self.C <= 0
        ):
            raise ValueError("C must be a positive finite number.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be an int >= 1.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, (int, np.integer))
            or self.seed < 0
        ):
            raise ValueError("seed must be an int >= 0.")

    def to_dict(self):
        data = asdict(self)
        data["word_ngram_range"] = list(self.word_ngram_range)
        data["char_ngram_range"] = list(self.char_ngram_range)
        return _json_safe(data)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


def combine_text_columns(dataframe, text_columns):
    """Join the text columns into one string per row.

    Missing or non-string cells become empty strings. Only the given
    text columns are read.
    """
    text_columns = _normalize_columns(text_columns)
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")
    missing = [column for column in text_columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Missing text columns: {missing}")
    parts = []
    for column in text_columns:
        values = dataframe[column].map(
            lambda value: value if isinstance(value, str) else ""
        )
        parts.append(values)
    combined = parts[0]
    for values in parts[1:]:
        combined = combined.str.cat(values, sep=" ")
    return combined.str.strip().tolist()


class TextBaselineClassifier:
    """TF-IDF features + linear classifier, fitted on training data only."""

    def __init__(self, text_columns, config=None):
        self.text_columns = _normalize_columns(text_columns)
        if config is None:
            config = TextBaselineConfig()
        if not isinstance(config, TextBaselineConfig):
            raise TypeError("config must be a TextBaselineConfig.")
        self.config = config
        self.pipeline_ = None
        self.classes_ = None
        self.fit_rows_ = None
        self.fit_warnings_ = []
        self.is_fitted = False

    def _build_pipeline(self):
        config = self.config
        vectorizers = [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=config.word_ngram_range,
                    lowercase=config.lowercase,
                    min_df=config.min_df,
                    max_df=config.max_df,
                    max_features=config.max_features,
                    sublinear_tf=config.sublinear_tf,
                    dtype=np.float64,
                ),
            )
        ]
        if config.use_char_ngrams:
            vectorizers.append(
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=config.char_ngram_range,
                        lowercase=config.lowercase,
                        min_df=config.min_df,
                        max_df=config.max_df,
                        max_features=config.max_features,
                        sublinear_tf=config.sublinear_tf,
                        dtype=np.float64,
                    ),
                )
            )
        if config.model == "logistic_regression":
            model = LogisticRegression(
                C=float(config.C),
                class_weight=config.class_weight,
                max_iter=config.max_iter,
                random_state=int(config.seed),
            )
        else:
            model = LinearSVC(
                C=float(config.C),
                class_weight=config.class_weight,
                max_iter=config.max_iter,
                random_state=int(config.seed),
            )
        return Pipeline(
            [("features", FeatureUnion(vectorizers)), ("model", model)]
        )

    def fit(self, train_dataframe, target_column):
        if not isinstance(train_dataframe, pd.DataFrame):
            raise TypeError("train_dataframe must be a pandas DataFrame.")
        if not isinstance(target_column, str) or target_column not in train_dataframe.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in train.")
        if target_column in self.text_columns:
            raise ValueError("Target column cannot also be a text column.")
        if train_dataframe.empty:
            raise ValueError("Cannot fit on an empty training DataFrame.")
        labels = train_dataframe[target_column]
        if labels.isna().any():
            raise ValueError("Training labels contain missing values.")
        if labels.nunique() < 2:
            raise ValueError("At least two classes are required in train.")
        texts = combine_text_columns(train_dataframe, self.text_columns)
        if not any(text.strip() for text in texts):
            raise ValueError("All training texts are empty.")

        pipeline = self._build_pipeline()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                pipeline.fit(texts, labels.to_numpy())
            except ValueError as error:
                if "empty vocabulary" in str(error):
                    raise ValueError(
                        "TF-IDF vocabulary is empty; check min_df/max_df "
                        "and the training texts."
                    ) from error
                raise
        self.fit_warnings_ = sorted(
            {f"{item.category.__name__}: {item.message}" for item in caught}
        )
        self.pipeline_ = pipeline
        self.classes_ = [_to_native(label) for label in pipeline.classes_]
        self.fit_rows_ = int(len(train_dataframe))
        self.is_fitted = True
        return self

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("TextBaselineClassifier must be fitted before use.")

    def predict(self, dataframe):
        """Predict labels using only the text columns of ``dataframe``."""
        self._check_fitted()
        texts = combine_text_columns(dataframe, self.text_columns)
        if not texts:
            return np.array([], dtype=object)
        return self.pipeline_.predict(texts)

    def decision_scores(self, dataframe):
        """Raw decision function scores (one column per class for >2 classes)."""
        self._check_fitted()
        texts = combine_text_columns(dataframe, self.text_columns)
        return self.pipeline_.decision_function(texts)

    def feature_counts(self):
        self._check_fitted()
        features = self.pipeline_.named_steps["features"]
        counts = {}
        for name, vectorizer in features.transformer_list:
            counts[name] = int(len(vectorizer.vocabulary_))
        counts["total"] = int(sum(counts.values()))
        return counts

    def top_features(self, per_class=10):
        """Largest positive coefficients per class (for inspection only)."""
        self._check_fitted()
        if isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1:
            raise ValueError("per_class must be an int >= 1.")
        features = self.pipeline_.named_steps["features"]
        names = []
        for name, vectorizer in features.transformer_list:
            names.extend(f"{name}:{term}" for term in vectorizer.get_feature_names_out())
        names = np.array(names, dtype=object)
        coef = self.pipeline_.named_steps["model"].coef_
        result = {}
        if coef.shape[0] == 1 and len(self.classes_) == 2:
            order = np.argsort(-coef[0], kind="stable")[:per_class]
            result[str(self.classes_[1])] = names[order].tolist()
            order = np.argsort(coef[0], kind="stable")[:per_class]
            result[str(self.classes_[0])] = names[order].tolist()
        else:
            for row, label in enumerate(self.classes_):
                order = np.argsort(-coef[row], kind="stable")[:per_class]
                result[str(label)] = names[order].tolist()
        return result

    def get_state(self):
        self._check_fitted()
        return _json_safe(
            {
                "text_columns": list(self.text_columns),
                "config": self.config.to_dict(),
                "classes": list(self.classes_),
                "fit_rows": self.fit_rows_,
                "fit_split": "train",
                "feature_counts": self.feature_counts(),
                "fit_warnings": list(self.fit_warnings_),
            }
        )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _ordered_labels(classes, *label_arrays):
    labels = [_to_native(label) for label in classes]
    seen = {_label_key(label) for label in labels}
    extras = []
    for array in label_arrays:
        for label in array:
            label = _to_native(label)
            key = _label_key(label)
            if key not in seen:
                seen.add(key)
                extras.append(label)
    extras.sort(key=_label_key)
    return labels + extras


def _homogeneous_labels(y_true, y_pred, labels):
    """Return arrays sklearn accepts: all-numeric or all-string labels.

    Mixed label types are compared as strings.
    """
    values = list(y_true) + list(y_pred) + list(labels)
    if all(isinstance(value, str) for value in values):
        kind = object
    elif all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        kind = None
    else:
        y_true = [str(value) for value in y_true]
        y_pred = [str(value) for value in y_pred]
        labels = list(dict.fromkeys(str(value) for value in labels))
        kind = object
    return (
        np.asarray(y_true, dtype=kind),
        np.asarray(y_pred, dtype=kind),
        labels,
    )


def evaluate_text_predictions(y_true, y_pred, metrics=DEFAULT_METRICS, labels=None):
    """Selected metrics, per-class report, and confusion matrix."""
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("At least one metric is required.")
    unknown = [name for name in metrics if name not in SUPPORTED_METRICS]
    if unknown:
        raise ValueError(f"Unsupported metrics {unknown}; use {SUPPORTED_METRICS}.")
    y_true = [_to_native(label) for label in y_true]
    y_pred = [_to_native(label) for label in y_pred]
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty prediction set.")
    if pd.isna(pd.Series(y_true, dtype=object)).any():
        raise ValueError("y_true contains missing labels.")
    if labels is None:
        labels = _ordered_labels([], y_true, y_pred)
    labels = [_to_native(label) for label in labels]
    y_true, y_pred, labels = _homogeneous_labels(y_true, y_pred, labels)

    calculators = {
        "accuracy": lambda: accuracy_score(y_true, y_pred),
        "balanced_accuracy": lambda: balanced_accuracy_score(y_true, y_pred),
        "macro_f1": lambda: f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "weighted_f1": lambda: f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        ),
        "macro_precision": lambda: precision_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "macro_recall": lambda: recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = {name: float(calculators[name]()) for name in metrics}
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[str(label) for label in labels],
            output_dict=True,
            zero_division=0,
        )
    per_class = {}
    for label in labels:
        entry = report[str(label)]
        per_class[str(label)] = {
            "precision": float(entry["precision"]),
            "recall": float(entry["recall"]),
            "f1": float(entry["f1-score"]),
            "support": int(entry["support"]),
        }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return _json_safe(
        {
            "metrics": values,
            "per_class": per_class,
            "confusion_matrix": {
                "labels": labels,
                "rows": "true label",
                "columns": "predicted label",
                "matrix": matrix.tolist(),
            },
            "rows": int(len(y_true)),
        }
    )


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextBaselineResult:
    classifier: TextBaselineClassifier
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    report: dict = field(default_factory=dict)


def _distribution(series):
    counts = series.value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _prediction_frame(dataframe, predictions, id_column):
    output = pd.DataFrame(index=dataframe.index)
    output.index.name = "row_index"
    if id_column is not None:
        output[id_column] = dataframe[id_column].to_numpy()
    output[PREDICTION_COLUMN] = [_to_native(value) for value in predictions]
    return output


def _resolve_inputs(prepared, train, valid, test, text_columns, target_column):
    if prepared is not None:
        if not isinstance(prepared, PreparedTextData):
            raise TypeError("prepared must be a PreparedTextData (Phase 6.4).")
        if any(item is not None for item in (train, valid, test)):
            raise ValueError("Pass either prepared or train/valid/test, not both.")
        train, valid, test = prepared.train, prepared.valid, prepared.test
        if text_columns is None:
            text_columns = list(prepared.preprocessor.text_columns)
        if target_column is None:
            target_column = prepared.report.get("target_column")
    if train is None or valid is None:
        raise ValueError("train and valid DataFrames are required.")
    for name, frame in (("train", train), ("valid", valid)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
    if test is not None and not isinstance(test, pd.DataFrame):
        raise TypeError("test must be a pandas DataFrame or None.")
    if target_column is None:
        raise ValueError("A target column is required for classification.")
    if target_column not in valid.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in valid.")
    text_columns = _normalize_columns(text_columns)
    return train, valid, test, text_columns, target_column


def run_text_baseline(
    prepared=None,
    config=None,
    metrics=DEFAULT_METRICS,
    train=None,
    valid=None,
    test=None,
    text_columns=None,
    target_column=None,
    id_column=None,
):
    """Fit on train, evaluate on valid, and predict test without labels.

    Either pass ``prepared`` (Phase 6.4 ``PreparedTextData``) or the
    ``train``/``valid``/``test`` DataFrames with ``text_columns`` and
    ``target_column``. Test labels, if present, are dropped before
    prediction and never read.
    """
    if config is None:
        config = TextBaselineConfig()
    if not isinstance(config, TextBaselineConfig):
        raise TypeError("config must be a TextBaselineConfig.")
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    unknown = [name for name in metrics if name not in SUPPORTED_METRICS]
    if unknown or not metrics:
        raise ValueError(f"metrics must be a non-empty subset of {SUPPORTED_METRICS}.")

    train, valid, test, text_columns, target_column = _resolve_inputs(
        prepared, train, valid, test, text_columns, target_column
    )
    if id_column is not None:
        for name, frame in (("train", train), ("valid", valid), ("test", test)):
            if frame is not None and id_column not in frame.columns:
                raise ValueError(f"id_column '{id_column}' does not exist in {name}.")
        if id_column in text_columns or id_column == target_column:
            raise ValueError("id_column must differ from text and target columns.")

    if valid.empty:
        raise ValueError("Validation DataFrame is empty.")
    if valid[target_column].isna().any():
        raise ValueError("Validation labels contain missing values.")

    classifier = TextBaselineClassifier(text_columns, config)
    classifier.fit(train, target_column)

    report_warnings = list(classifier.fit_warnings_)
    train_counts = train[target_column].value_counts()
    small = sorted(
        str(label)
        for label, count in train_counts.items()
        if count < MIN_ROWS_PER_CLASS_WARNING
    )
    if small:
        report_warnings.append(
            f"Classes with fewer than {MIN_ROWS_PER_CLASS_WARNING} training rows: {small}"
        )
    train_keys = {_label_key(_to_native(label)) for label in classifier.classes_}
    unseen = sorted(
        {
            str(label)
            for label in valid[target_column]
            if _label_key(_to_native(label)) not in train_keys
        }
    )
    if unseen:
        report_warnings.append(
            f"Validation labels not present in train (never predicted): {unseen}"
        )

    valid_pred = classifier.predict(valid)
    labels = _ordered_labels(classifier.classes_, valid[target_column], valid_pred)
    evaluation = evaluate_text_predictions(
        valid[target_column], valid_pred, metrics=metrics, labels=labels
    )
    valid_predictions = _prediction_frame(valid, valid_pred, id_column)
    valid_predictions.insert(
        len(valid_predictions.columns) - 1,
        target_column,
        [_to_native(value) for value in valid[target_column]],
    )
    valid_predictions["correct"] = (
        valid_predictions[target_column].astype(str)
        == valid_predictions[PREDICTION_COLUMN].astype(str)
    )

    test_predictions = None
    test_report = None
    if test is not None:
        dropped = []
        test_input = test
        if target_column in test_input.columns:
            test_input = test_input.drop(columns=[target_column])
            dropped.append(target_column)
            report_warnings.append(
                "Test data had a target column; it was dropped and not used."
            )
        empty_texts = sum(
            1 for text in combine_text_columns(test_input, text_columns) if not text
        )
        test_pred = classifier.predict(test_input)
        test_predictions = _prediction_frame(test_input, test_pred, id_column)
        test_report = {
            "rows": int(len(test_input)),
            "labels_used": False,
            "dropped_columns": dropped,
            "empty_text_rows": int(empty_texts),
            "prediction_distribution": _distribution(
                test_predictions[PREDICTION_COLUMN]
            ),
        }

    primary = metrics[0]
    report = {
        "phase": PHASE,
        "task": "text_classification_baseline",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(config.seed),
        "config": config.to_dict(),
        "text_columns": list(text_columns),
        "target_column": target_column,
        "id_column": id_column,
        "classes": list(classifier.classes_),
        "rows": {
            "train": int(len(train)),
            "valid": int(len(valid)),
            "test": None if test is None else int(len(test)),
        },
        "label_distribution": {
            "train": _distribution(train[target_column]),
            "valid": _distribution(valid[target_column]),
        },
        "model_state": classifier.get_state(),
        "validation": evaluation,
        "primary_metric": {"name": primary, "value": evaluation["metrics"][primary]},
        "test": test_report,
        "leakage_guards": {
            "fit_on": "train",
            "valid_used_for": "evaluation only",
            "test_labels_used": False,
        },
        "preprocessing": None,
        "warnings": report_warnings,
        "disclaimer": DISCLAIMER,
    }
    if prepared is not None:
        report["preprocessing"] = {
            "seed": prepared.report.get("seed"),
            "source_path": prepared.report.get("source_path"),
            "split": prepared.report.get("split"),
            "cleaning_config": prepared.report.get("cleaning_config"),
        }
    return TextBaselineResult(
        classifier=classifier,
        valid_predictions=valid_predictions,
        test_predictions=test_predictions,
        report=_json_safe(report),
    )


def run_text_baselines(
    prepared=None,
    configs=None,
    metrics=DEFAULT_METRICS,
    primary_metric=None,
    **kwargs,
):
    """Run several configurations and rank them by a validation metric.

    Default configurations: logistic regression and linear SVC with the
    same TF-IDF settings and seed. Returns ``(results, comparison)``.
    """
    if configs is None:
        configs = [TextBaselineConfig(model=name) for name in SUPPORTED_MODELS]
    configs = list(configs)
    if not configs:
        raise ValueError("At least one configuration is required.")
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if primary_metric is None:
        primary_metric = metrics[0] if metrics else None
    if primary_metric not in metrics:
        raise ValueError("primary_metric must be one of the selected metrics.")
    results = [
        run_text_baseline(prepared=prepared, config=config, metrics=metrics, **kwargs)
        for config in configs
    ]
    ranking = sorted(
        range(len(results)),
        key=lambda i: (-results[i].report["validation"]["metrics"][primary_metric], i),
    )
    comparison = _json_safe(
        {
            "phase": PHASE,
            "primary_metric": primary_metric,
            "ranking": [
                {
                    "rank": rank + 1,
                    "index": index,
                    "model": results[index].report["config"]["model"],
                    "config": results[index].report["config"],
                    "metrics": results[index].report["validation"]["metrics"],
                }
                for rank, index in enumerate(ranking)
            ],
            "best_index": ranking[0],
            "selection_split": "valid",
            "disclaimer": DISCLAIMER,
        }
    )
    return results, comparison


def save_text_baseline_artifacts(result, output_dir):
    """Write the JSON report and prediction CSVs. Never overwrites files."""
    if not isinstance(result, TextBaselineResult):
        raise TypeError("result must be a TextBaselineResult.")
    output_dir = Path(output_dir)
    targets = {
        "report": output_dir / "baseline_report.json",
        "valid_predictions": output_dir / "valid_predictions.csv",
    }
    if result.test_predictions is not None:
        targets["test_predictions"] = output_dir / "test_predictions.csv"
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing artifacts: {existing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    targets["report"].write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    result.valid_predictions.to_csv(targets["valid_predictions"], encoding="utf-8")
    if result.test_predictions is not None:
        result.test_predictions.to_csv(targets["test_predictions"], encoding="utf-8")
    return {name: str(path) for name, path in targets.items()}
