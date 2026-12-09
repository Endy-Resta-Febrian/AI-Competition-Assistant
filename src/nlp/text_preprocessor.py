"""Leakage-safe text preprocessing on top of ``TextDataset``.

Main pieces:

* ``TextCleaningConfig`` and ``clean_text``: deterministic normalization
  (Unicode NFKC, zero-width characters, HTML tags/entities, URLs,
  optional lowercase, whitespace).
* ``quarantine_empty_texts``: rows whose text is missing, blank, not a
  string, or empty after cleaning are moved to a quarantine table with a
  reason. Nothing is deleted permanently; the quarantine table is part of
  the result and of the audit log.
* ``split_train_valid``: reproducible train/valid split with a recorded
  seed. Classification targets are stratified when possible and
  duplicate texts (after normalization) are kept in the same split via
  group splitting, so the same text never appears on both sides.
* ``TextPreprocessor``: fit/transform pipeline. ``fit`` only receives the
  training texts (never labels) and learns the vocabulary; ``transform``
  applies the same rules to train, valid, and test.
* ``prepare_text_dataset``: end-to-end helper that combines the steps,
  never uses test labels, and verifies that the original DataFrames were
  not modified.
* ``PreprocessingAuditLog``: every change (cleaning rules applied per
  row, quarantine, split, ignored test labels) is recorded.

No new dependencies are used (pandas, numpy, scikit-learn only).
"""

import hashlib
import html
import json
import math
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    train_test_split,
)

from src.nlp.text_loader import TextDataset
from src.nlp.text_profiler import normalize_text as normalize_for_duplicates


_URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_HTML_BLOCK_PATTERN = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_PATTERN = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
_HTML_ENTITY_PATTERN = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
_ZERO_WIDTH_PATTERN = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_WORD_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)

URL_MODES = ("replace", "remove", "keep")
EMPTY_POLICIES = ("all", "any")
SPLIT_NAMES = ("train", "valid", "test")


def _json_safe(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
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
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _preview(text, limit=80):
    if not isinstance(text, str):
        return None
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _frame_fingerprint(dataframe):
    """Stable fingerprint used to prove a DataFrame was not modified."""
    hashed = pd.util.hash_pandas_object(dataframe, index=True)
    digest = hashlib.sha256(hashed.to_numpy().tobytes())
    digest.update(
        json.dumps([str(column) for column in dataframe.columns]).encode()
    )
    digest.update(
        json.dumps([str(dtype) for dtype in dataframe.dtypes]).encode()
    )
    return digest.hexdigest()


def _normalize_columns(text_columns):
    if isinstance(text_columns, str):
        text_columns = [text_columns]
    elif isinstance(text_columns, (list, tuple)):
        text_columns = list(text_columns)
    else:
        raise TypeError("text_columns must be a string, list, or tuple.")
    if not text_columns:
        raise ValueError("text_columns must not be empty.")
    if not all(isinstance(column, str) for column in text_columns):
        raise TypeError("Every text column name must be a string.")
    if len(text_columns) != len(set(text_columns)):
        raise ValueError("text_columns contains duplicates.")
    return text_columns


def _validate_frame(dataframe, text_columns, name="dataframe"):
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    missing = set(text_columns) - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"Text columns do not exist in {name}: {sorted(missing)}"
        )
    if not dataframe.index.is_unique:
        raise ValueError(
            f"{name} index must be unique so every change can be audited."
        )


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextCleaningConfig:
    """Deterministic text normalization options.

    The defaults keep letter case (``lowercase=False``) because case can
    carry signal; enable it explicitly when the model benefits from it.
    """

    unicode_normalization: str | None = "NFKC"
    remove_zero_width: bool = True
    strip_html: bool = True
    unescape_html_entities: bool = True
    url_mode: str = "replace"
    url_token: str = "[URL]"
    lowercase: bool = False
    collapse_whitespace: bool = True
    min_token_frequency: int = 1
    max_vocab_size: int | None = None
    oov_token: str | None = None

    def __post_init__(self):
        if self.unicode_normalization not in (None, "NFC", "NFKC"):
            raise ValueError(
                "unicode_normalization must be None, 'NFC', or 'NFKC'."
            )
        for name in (
            "remove_zero_width",
            "strip_html",
            "unescape_html_entities",
            "lowercase",
            "collapse_whitespace",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        if self.url_mode not in URL_MODES:
            raise ValueError(f"url_mode must be one of {URL_MODES}.")
        if not isinstance(self.url_token, str) or not self.url_token.strip():
            raise ValueError("url_token must be a non-empty string.")
        if (
            isinstance(self.min_token_frequency, bool)
            or not isinstance(self.min_token_frequency, int)
            or self.min_token_frequency < 1
        ):
            raise ValueError("min_token_frequency must be an integer >= 1.")
        if self.max_vocab_size is not None and (
            isinstance(self.max_vocab_size, bool)
            or not isinstance(self.max_vocab_size, int)
            or self.max_vocab_size < 1
        ):
            raise ValueError("max_vocab_size must be None or an integer >= 1.")
        if self.oov_token is not None and (
            not isinstance(self.oov_token, str) or not self.oov_token.strip()
        ):
            raise ValueError("oov_token must be None or a non-empty string.")

    @property
    def uses_vocabulary_filter(self):
        return self.oov_token is not None

    def to_dict(self):
        return asdict(self)


def clean_text(text, config=None):
    """Clean one string. Returns ``(cleaned_text, applied_rules)``.

    ``applied_rules`` only lists rules that actually changed the text, so
    it can be written to the audit log.
    """
    if config is None:
        config = TextCleaningConfig()
    if not isinstance(text, str):
        raise TypeError("clean_text expects a string.")

    applied = []

    def apply(rule, function, value):
        updated = function(value)
        if updated != value:
            applied.append(rule)
        return updated

    value = text
    if config.unicode_normalization is not None:
        form = config.unicode_normalization
        value = apply(
            "unicode_normalized",
            lambda item: unicodedata.normalize(form, item),
            value,
        )
    if config.remove_zero_width:
        value = apply(
            "zero_width_removed",
            lambda item: _ZERO_WIDTH_PATTERN.sub("", item),
            value,
        )
    if config.strip_html:
        value = apply(
            "html_removed",
            lambda item: _HTML_TAG_PATTERN.sub(
                " ", _HTML_BLOCK_PATTERN.sub(" ", item)
            ),
            value,
        )
    if config.unescape_html_entities:
        value = apply(
            "html_entities_unescaped",
            lambda item: (
                html.unescape(item)
                if _HTML_ENTITY_PATTERN.search(item)
                else item
            ),
            value,
        )
    if config.url_mode == "replace":
        value = apply(
            "url_replaced",
            lambda item: _URL_PATTERN.sub(f" {config.url_token} ", item),
            value,
        )
    elif config.url_mode == "remove":
        value = apply(
            "url_removed",
            lambda item: _URL_PATTERN.sub(" ", item),
            value,
        )
    if config.lowercase:
        value = apply("lowercased", lambda item: item.lower(), value)
        if config.url_mode == "replace":
            # Keep the URL placeholder stable regardless of lowercasing.
            value = value.replace(config.url_token.lower(), config.url_token)
    if config.collapse_whitespace:
        value = apply(
            "whitespace_normalized",
            lambda item: _WHITESPACE_PATTERN.sub(" ", item).strip(),
            value,
        )
    return value, applied


def _cell_problem(value, config):
    """Return why a text cell is unusable, or None if it is usable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "missing"
    if value is pd.NA or value is pd.NaT:
        return "missing"
    if not isinstance(value, str):
        return "non_string"
    if not value.strip():
        return "blank"
    cleaned, _ = clean_text(value, config)
    if not cleaned.strip():
        return "empty_after_cleaning"
    return None


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


class PreprocessingAuditLog:
    """Append-only record of every preprocessing change."""

    COLUMNS = (
        "event_id",
        "step",
        "action",
        "split",
        "row_index",
        "column",
        "reason",
        "details",
    )

    def __init__(self):
        self._events = []

    def record(
        self,
        step,
        action,
        split=None,
        row_index=None,
        column=None,
        reason=None,
        details=None,
    ):
        event = {
            "event_id": len(self._events) + 1,
            "step": str(step),
            "action": str(action),
            "split": split,
            "row_index": _json_safe(row_index),
            "column": column,
            "reason": reason,
            "details": _json_safe(details) if details is not None else None,
        }
        self._events.append(event)
        return event

    @property
    def events(self):
        return [dict(event) for event in self._events]

    def __len__(self):
        return len(self._events)

    def summary(self):
        counts = Counter(
            f"{event['step']}:{event['action']}" for event in self._events
        )
        return dict(sorted(counts.items()))

    def to_dataframe(self):
        rows = []
        for event in self._events:
            row = dict(event)
            if row["details"] is not None:
                row["details"] = json.dumps(row["details"], sort_keys=True)
            rows.append(row)
        return pd.DataFrame(rows, columns=list(self.COLUMNS))

    def write_jsonl(self, path, overwrite=False):
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for event in self._events:
                file.write(json.dumps(event, ensure_ascii=False))
                file.write("\n")
        return path


# ---------------------------------------------------------------------------
# Quarantine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuarantineResult:
    kept: pd.DataFrame
    quarantined: pd.DataFrame
    reasons: dict

    @property
    def quarantined_count(self):
        return int(len(self.quarantined))

    def reason_counts(self):
        counter = Counter()
        for reason in self.reasons.values():
            for part in reason.split(";"):
                counter[part.split(":", 1)[-1]] += 1
        return dict(sorted(counter.items()))


def quarantine_empty_texts(
    dataframe,
    text_columns,
    policy="all",
    config=None,
    target_column=None,
    audit_log=None,
    split="train",
):
    """Move unusable rows into a quarantine table (never deleted).

    ``policy="all"`` quarantines a row only when every text column is
    unusable; ``policy="any"`` quarantines when at least one is. Rows with
    a missing label are quarantined too when ``target_column`` is given
    (use this only for labeled training data, never for test data).
    The input DataFrame is not modified.
    """
    text_columns = _normalize_columns(text_columns)
    _validate_frame(dataframe, text_columns)
    if policy not in EMPTY_POLICIES:
        raise ValueError(f"policy must be one of {EMPTY_POLICIES}.")
    if config is None:
        config = TextCleaningConfig()
    if target_column is not None and target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    reasons = {}
    for index, row in dataframe[text_columns].iterrows():
        problems = []
        for column in text_columns:
            problem = _cell_problem(row[column], config)
            if problem is not None:
                problems.append(f"{column}:{problem}")
        if policy == "all":
            bad = len(problems) == len(text_columns)
        else:
            bad = len(problems) > 0
        parts = problems if bad else []
        if target_column is not None and pd.isna(
            dataframe.at[index, target_column]
        ):
            parts = parts + [f"{target_column}:missing_label"]
        if parts:
            reasons[index] = ";".join(parts)

    mask = dataframe.index.isin(list(reasons))
    kept = dataframe.loc[~mask].copy()
    quarantined = dataframe.loc[mask].copy()
    quarantined["quarantine_reason"] = [
        reasons[index] for index in quarantined.index
    ]

    if audit_log is not None:
        for index in quarantined.index:
            audit_log.record(
                step="quarantine",
                action="row_quarantined",
                split=split,
                row_index=index,
                reason=reasons[index],
                details={"policy": policy},
            )

    return QuarantineResult(kept=kept, quarantined=quarantined, reasons=reasons)


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def make_duplicate_groups_keys(dataframe, text_columns):
    """Normalized text key per row (NFKC, casefold, collapsed spaces)."""
    keys = []
    for _, row in dataframe[text_columns].iterrows():
        keys.append("\u241f".join(
            normalize_for_duplicates(row[column])
            if isinstance(row[column], str)
            else ""
            for column in text_columns
        ))
    return keys


def make_duplicate_groups(dataframe, text_columns):
    """Group id per row; rows with the same normalized text share a group."""
    text_columns = _normalize_columns(text_columns)
    _validate_frame(dataframe, text_columns)
    keys = make_duplicate_groups_keys(dataframe, text_columns)
    codes, _ = pd.factorize(pd.Series(keys, index=dataframe.index))
    return pd.Series(codes, index=dataframe.index, name="duplicate_group")


def _is_classification_target(series, max_classes=50):
    values = series.dropna()
    if values.empty:
        return False
    if pd.api.types.is_bool_dtype(values):
        return True
    if pd.api.types.is_float_dtype(values):
        if not np.all(np.isclose(values, np.round(values))):
            return False
    if pd.api.types.is_numeric_dtype(values):
        return values.nunique() <= max_classes
    return True


def _distribution(series):
    counts = series.value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


@dataclass(frozen=True)
class SplitResult:
    train_index: list
    valid_index: list
    seed: int
    valid_size: float
    strategy: str
    stratified: bool
    grouped: bool
    group_count: int
    duplicate_rows_grouped: int
    groups_crossing_splits: int
    class_distribution: dict
    warnings: list

    @property
    def actual_valid_ratio(self):
        total = len(self.train_index) + len(self.valid_index)
        return len(self.valid_index) / total if total else 0.0

    def to_dict(self):
        return {
            "seed": self.seed,
            "valid_size": self.valid_size,
            "actual_valid_ratio": _json_safe(self.actual_valid_ratio),
            "strategy": self.strategy,
            "stratified": self.stratified,
            "grouped": self.grouped,
            "train_rows": len(self.train_index),
            "valid_rows": len(self.valid_index),
            "group_count": self.group_count,
            "duplicate_rows_grouped": self.duplicate_rows_grouped,
            "groups_crossing_splits": self.groups_crossing_splits,
            "class_distribution": _json_safe(self.class_distribution),
            "warnings": list(self.warnings),
        }

    def manifest(self):
        rows = [(index, "train") for index in self.train_index]
        rows += [(index, "valid") for index in self.valid_index]
        return pd.DataFrame(rows, columns=["row_index", "split"])


def split_train_valid(
    dataframe,
    text_columns,
    target_column=None,
    valid_size=0.2,
    seed=42,
    stratify="auto",
    group_duplicates=True,
    max_classes=50,
):
    """Reproducible train/valid split. The seed is stored in the result.

    * ``stratify``: ``"auto"`` stratifies classification-like targets when
      every class has at least two rows, ``True`` requires it, ``False``
      disables it.
    * ``group_duplicates``: rows with identical normalized text are kept
      in the same split (prevents duplicate leakage into validation).
    """
    text_columns = _normalize_columns(text_columns)
    _validate_frame(dataframe, text_columns)
    if (
        isinstance(valid_size, bool)
        or not isinstance(valid_size, (int, float))
        or not 0 < valid_size < 1
    ):
        raise ValueError("valid_size must be a float between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")
    if stratify not in ("auto", True, False):
        raise ValueError("stratify must be 'auto', True, or False.")
    if target_column is not None and target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")
    if len(dataframe) < 2:
        raise ValueError("At least two rows are required to split.")

    seed = int(seed)
    notes = []

    labels = None
    use_stratify = False
    if target_column is not None and stratify is not False:
        labels = dataframe[target_column]
        if labels.isna().any():
            if stratify is True:
                raise ValueError(
                    "Cannot stratify: target has missing labels. "
                    "Quarantine them first."
                )
            notes.append("stratify_skipped_missing_labels")
        elif not _is_classification_target(labels, max_classes):
            if stratify is True:
                raise ValueError(
                    "Cannot stratify a continuous or high-cardinality target."
                )
            notes.append("stratify_skipped_non_classification_target")
        else:
            counts = labels.value_counts()
            if counts.min() < 2:
                if stratify is True:
                    raise ValueError(
                        "Cannot stratify: some classes have fewer than "
                        "two rows."
                    )
                notes.append("stratify_skipped_rare_class")
            else:
                use_stratify = True
    elif stratify is True:
        raise ValueError("stratify=True requires a target_column.")

    groups = make_duplicate_groups(dataframe, text_columns)
    group_count = int(groups.nunique())
    duplicate_rows = int(len(groups) - group_count)
    use_groups = bool(group_duplicates) and duplicate_rows > 0
    if use_groups and group_count < 2:
        raise ValueError(
            "All rows share the same normalized text; cannot split by group."
        )

    positions = np.arange(len(dataframe))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if use_groups and use_stratify:
            n_splits = max(2, int(round(1 / valid_size)))
            n_splits = min(n_splits, group_count)
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            train_pos, valid_pos = next(
                splitter.split(positions, labels.astype(str), groups)
            )
            strategy = "stratified_group_kfold_first_fold"
        elif use_groups:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=valid_size, random_state=seed
            )
            train_pos, valid_pos = next(
                splitter.split(positions, groups=groups)
            )
            strategy = "group_shuffle_split"
        elif use_stratify:
            train_pos, valid_pos = train_test_split(
                positions,
                test_size=valid_size,
                random_state=seed,
                stratify=labels.astype(str),
            )
            strategy = "stratified_shuffle_split"
        else:
            train_pos, valid_pos = train_test_split(
                positions,
                test_size=valid_size,
                random_state=seed,
                shuffle=True,
            )
            strategy = "shuffle_split"
    for item in caught:
        notes.append(f"sklearn_warning: {item.message}")

    train_pos = np.sort(np.asarray(train_pos))
    valid_pos = np.sort(np.asarray(valid_pos))
    if len(train_pos) == 0 or len(valid_pos) == 0:
        raise ValueError(
            "Split produced an empty train or valid set; "
            "use more data or a different valid_size."
        )

    train_index = [_json_safe(item) for item in dataframe.index[train_pos]]
    valid_index = [_json_safe(item) for item in dataframe.index[valid_pos]]

    train_groups = set(groups.iloc[train_pos])
    valid_groups = set(groups.iloc[valid_pos])
    crossing = len(train_groups & valid_groups)
    if not use_groups and crossing:
        notes.append("duplicate_texts_cross_splits")

    distribution = {}
    if target_column is not None:
        target = dataframe[target_column]
        distribution = {
            "train": _distribution(target.iloc[train_pos]),
            "valid": _distribution(target.iloc[valid_pos]),
        }
        if use_stratify:
            missing_valid = sorted(
                set(distribution["train"]) - set(distribution["valid"])
            )
            if missing_valid:
                notes.append(f"classes_missing_in_valid: {missing_valid}")

    return SplitResult(
        train_index=train_index,
        valid_index=valid_index,
        seed=seed,
        valid_size=float(valid_size),
        strategy=strategy,
        stratified=use_stratify,
        grouped=use_groups,
        group_count=group_count,
        duplicate_rows_grouped=duplicate_rows if use_groups else 0,
        groups_crossing_splits=int(crossing),
        class_distribution=distribution,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Fit / transform
# ---------------------------------------------------------------------------


class TextPreprocessor:
    """Fit/transform text cleaner.

    ``fit`` receives only the training texts. It never reads labels, so
    target information cannot leak into the learned state. The learned
    state is the training vocabulary (token counts after cleaning, with
    ``min_token_frequency`` and ``max_vocab_size``). When
    ``config.oov_token`` is set, tokens outside the training vocabulary
    are replaced by it in ``transform``; otherwise the vocabulary is only
    used to report out-of-vocabulary rates.
    """

    def __init__(self, text_columns, config=None):
        self.text_columns = _normalize_columns(text_columns)
        if config is None:
            config = TextCleaningConfig()
        if not isinstance(config, TextCleaningConfig):
            raise TypeError("config must be a TextCleaningConfig.")
        self.config = config
        self.is_fitted = False
        self.vocabulary_ = None
        self.fit_rows_ = None
        self.fit_fingerprint_ = None

    def _token_key(self, token):
        return token if self.config.lowercase else token.casefold()

    def fit(self, dataframe):
        _validate_frame(dataframe, self.text_columns, "train dataframe")
        if dataframe.empty:
            raise ValueError("Cannot fit on an empty training DataFrame.")
        counts = Counter()
        for column in self.text_columns:
            for value in dataframe[column]:
                if not isinstance(value, str):
                    continue
                cleaned, _ = clean_text(value, self.config)
                counts.update(
                    self._token_key(token)
                    for token in _WORD_PATTERN.findall(cleaned)
                )
        items = [
            (token, count)
            for token, count in counts.items()
            if count >= self.config.min_token_frequency
        ]
        items.sort(key=lambda item: (-item[1], item[0]))
        if self.config.max_vocab_size is not None:
            items = items[: self.config.max_vocab_size]
        self.vocabulary_ = dict(items)
        self.fit_rows_ = int(len(dataframe))
        self.fit_fingerprint_ = _frame_fingerprint(
            dataframe[self.text_columns]
        )
        self.is_fitted = True
        return self

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("TextPreprocessor must be fitted before use.")

    def _replace_oov(self, text):
        token = self.config.oov_token

        def replace(match):
            word = match.group(0)
            if self._token_key(word) in self.vocabulary_:
                return word
            return token

        return _WORD_PATTERN.sub(replace, text)

    def transform(self, dataframe, split, audit_log=None):
        """Return a cleaned copy. The input DataFrame is never modified."""
        self._check_fitted()
        if split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}.")
        _validate_frame(dataframe, self.text_columns, f"{split} dataframe")

        output = dataframe.copy(deep=True)
        stats = {}
        for column in self.text_columns:
            cleaned_values = []
            changed = 0
            empty_after = 0
            tokens_total = 0
            tokens_oov = 0
            for index, value in dataframe[column].items():
                if not isinstance(value, str):
                    cleaned_values.append(value)
                    continue
                cleaned, rules = clean_text(value, self.config)
                words = [
                    self._token_key(word)
                    for word in _WORD_PATTERN.findall(cleaned)
                ]
                tokens_total += len(words)
                oov = sum(word not in self.vocabulary_ for word in words)
                tokens_oov += oov
                if self.config.uses_vocabulary_filter and oov:
                    replaced = self._replace_oov(cleaned)
                    if replaced != cleaned:
                        cleaned = replaced
                        rules = rules + ["oov_replaced"]
                if not cleaned.strip():
                    empty_after += 1
                if rules:
                    changed += 1
                    if audit_log is not None:
                        audit_log.record(
                            step="clean",
                            action="text_changed",
                            split=split,
                            row_index=index,
                            column=column,
                            reason=",".join(rules),
                            details={
                                "chars_before": len(value),
                                "chars_after": len(cleaned),
                            },
                        )
                cleaned_values.append(cleaned)
            output[column] = pd.Series(
                cleaned_values, index=dataframe.index, dtype=object
            )
            stats[column] = {
                "rows": int(len(dataframe)),
                "rows_changed": changed,
                "empty_after_cleaning": empty_after,
                "token_count": tokens_total,
                "oov_tokens": tokens_oov,
                "oov_rate": _json_safe(
                    tokens_oov / tokens_total if tokens_total else None
                ),
            }
        self.last_transform_stats_ = stats
        return output

    def fit_transform(self, dataframe, audit_log=None):
        return self.fit(dataframe).transform(
            dataframe, split="train", audit_log=audit_log
        )

    def get_state(self):
        self._check_fitted()
        return {
            "text_columns": list(self.text_columns),
            "config": self.config.to_dict(),
            "fit_rows": self.fit_rows_,
            "fit_fingerprint": self.fit_fingerprint_,
            "vocabulary_size": len(self.vocabulary_),
        }


# ---------------------------------------------------------------------------
# End-to-end helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedTextData:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame | None
    quarantined: pd.DataFrame
    split: SplitResult
    preprocessor: TextPreprocessor
    audit_log: PreprocessingAuditLog
    report: dict


def _resolve_text_columns(dataset, text_columns):
    if text_columns is None:
        text_columns = list(dataset.text_columns)
    text_columns = _normalize_columns(text_columns)
    if dataset.target_column in text_columns:
        raise ValueError("Target column cannot also be a text column.")
    return text_columns


def prepare_text_dataset(
    dataset,
    test_dataset=None,
    text_columns=None,
    config=None,
    valid_size=0.2,
    seed=42,
    stratify="auto",
    group_duplicates=True,
    empty_policy="all",
):
    """Quarantine, split, fit on train only, and transform all splits.

    * Test rows are never quarantined or dropped (a submission needs every
      row); empty test texts are only reported.
    * A target column present in the test data is ignored and removed from
      the transformed test output; it is never read.
    * Original DataFrames are fingerprinted before and after; a
      ``RuntimeError`` is raised if either was modified.
    """
    if not isinstance(dataset, TextDataset):
        raise TypeError("dataset must be a TextDataset.")
    if test_dataset is not None and not isinstance(
        test_dataset, (TextDataset, pd.DataFrame)
    ):
        raise TypeError("test_dataset must be a TextDataset or DataFrame.")
    if config is None:
        config = TextCleaningConfig()

    text_columns = _resolve_text_columns(dataset, text_columns)
    target_column = dataset.target_column
    source = dataset.dataframe
    _validate_frame(source, text_columns, "train dataset")

    test_source = None
    if test_dataset is not None:
        test_source = (
            test_dataset.dataframe
            if isinstance(test_dataset, TextDataset)
            else test_dataset
        )
        _validate_frame(test_source, text_columns, "test dataset")

    source_fingerprint = _frame_fingerprint(source)
    test_fingerprint = (
        _frame_fingerprint(test_source) if test_source is not None else None
    )

    audit = PreprocessingAuditLog()
    audit.record(
        step="config",
        action="pipeline_started",
        details={
            "seed": int(seed),
            "valid_size": valid_size,
            "stratify": str(stratify),
            "group_duplicates": bool(group_duplicates),
            "empty_policy": empty_policy,
            "text_columns": text_columns,
            "target_column": target_column,
            "cleaning": config.to_dict(),
            "source_fingerprint": source_fingerprint,
        },
    )

    working = source.copy(deep=True)

    quarantine = quarantine_empty_texts(
        working,
        text_columns,
        policy=empty_policy,
        config=config,
        target_column=target_column,
        audit_log=audit,
        split="train",
    )
    if len(quarantine.kept) < 2:
        raise ValueError(
            "Fewer than two usable rows remain after quarantine."
        )

    split = split_train_valid(
        quarantine.kept,
        text_columns,
        target_column=target_column,
        valid_size=valid_size,
        seed=seed,
        stratify=stratify,
        group_duplicates=group_duplicates,
    )
    audit.record(
        step="split",
        action="train_valid_split",
        details=split.to_dict(),
    )

    train_raw = quarantine.kept.loc[split.train_index]
    valid_raw = quarantine.kept.loc[split.valid_index]

    preprocessor = TextPreprocessor(text_columns, config)
    preprocessor.fit(train_raw[text_columns])
    audit.record(
        step="fit",
        action="fitted_on_train_only",
        split="train",
        details=preprocessor.get_state(),
    )

    train = preprocessor.transform(train_raw, "train", audit)
    train_stats = preprocessor.last_transform_stats_
    valid = preprocessor.transform(valid_raw, "valid", audit)
    valid_stats = preprocessor.last_transform_stats_

    test = None
    test_stats = None
    test_report = None
    if test_source is not None:
        test_input = test_source.copy(deep=True)
        ignored = []
        if target_column is not None and target_column in test_input.columns:
            ignored.append(target_column)
            test_input = test_input.drop(columns=[target_column])
            audit.record(
                step="leakage_guard",
                action="test_target_ignored",
                split="test",
                column=target_column,
                reason="test labels are never used",
            )
        empty_rows = []
        for index, row in test_input[text_columns].iterrows():
            if all(
                _cell_problem(row[column], config) is not None
                for column in text_columns
            ):
                empty_rows.append(index)
                audit.record(
                    step="quarantine",
                    action="test_row_flagged_kept",
                    split="test",
                    row_index=index,
                    reason="all text columns empty; kept for submission",
                )
        test = preprocessor.transform(test_input, "test", audit)
        test_stats = preprocessor.last_transform_stats_

        train_keys = set(
            make_duplicate_groups_keys(train_raw, text_columns)
        )
        test_keys = make_duplicate_groups_keys(test_input, text_columns)
        overlap = int(sum(key in train_keys for key in test_keys))
        if overlap:
            audit.record(
                step="leakage_check",
                action="train_test_text_overlap",
                split="test",
                details={"rows": overlap},
            )
        test_report = {
            "rows": int(len(test_input)),
            "ignored_columns": ignored,
            "empty_rows_kept": int(len(empty_rows)),
            "rows_with_text_seen_in_train": overlap,
            "cleaning": test_stats,
        }

    if _frame_fingerprint(source) != source_fingerprint:
        raise RuntimeError("Original training DataFrame was modified.")
    if test_source is not None and (
        _frame_fingerprint(test_source) != test_fingerprint
    ):
        raise RuntimeError("Original test DataFrame was modified.")

    audit.record(
        step="integrity",
        action="originals_unchanged_verified",
        details={
            "source_fingerprint": source_fingerprint,
            "test_fingerprint": test_fingerprint,
        },
    )

    report = {
        "seed": int(seed),
        "source_path": dataset.source_path,
        "text_columns": text_columns,
        "target_column": target_column,
        "cleaning_config": config.to_dict(),
        "rows": {
            "input": int(len(source)),
            "quarantined": quarantine.quarantined_count,
            "train": int(len(train)),
            "valid": int(len(valid)),
        },
        "quarantine": {
            "policy": empty_policy,
            "reason_counts": quarantine.reason_counts(),
        },
        "split": split.to_dict(),
        "preprocessor": preprocessor.get_state(),
        "cleaning": {"train": train_stats, "valid": valid_stats},
        "test": test_report,
        "originals_unchanged": True,
        "audit_summary": audit.summary(),
    }

    return PreparedTextData(
        train=train,
        valid=valid,
        test=test,
        quarantined=quarantine.quarantined,
        split=split,
        preprocessor=preprocessor,
        audit_log=audit,
        report=_json_safe(report),
    )


def save_preprocessing_artifacts(prepared, output_dir):
    """Write report, audit log, quarantine table, and split manifest.

    Existing files are never overwritten.
    """
    if not isinstance(prepared, PreparedTextData):
        raise TypeError("prepared must be a PreparedTextData.")
    output_dir = Path(output_dir)
    targets = {
        "report": output_dir / "preprocessing_report.json",
        "audit": output_dir / "audit_log.jsonl",
        "quarantine": output_dir / "quarantine.csv",
        "manifest": output_dir / "split_manifest.csv",
    }
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing artifacts: {existing}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    targets["report"].write_text(
        json.dumps(prepared.report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    prepared.audit_log.write_jsonl(targets["audit"])
    prepared.quarantined.to_csv(
        targets["quarantine"], index_label="row_index", encoding="utf-8"
    )
    prepared.split.manifest().to_csv(
        targets["manifest"], index=False, encoding="utf-8"
    )
    return {name: str(path) for name, path in targets.items()}
