"""Phase 7.6 - Submission files for audio classification.

Input is a FILE-level prediction table (one row per audio file, as made
by the Phase 7.4 / 7.5 prediction code with ``level="file"``): columns
``row``, ``relative_path`` and ``prediction`` (optionally ``proba_*``).

* ``AudioSubmissionConfig``: id / target column names, where the id comes
  from (``filename``, ``stem``, ``relative_path``, ``row`` or ``auto``),
  optional label mapping and allowed labels.
* ``audio_file_ids``: id strings for each prediction row.
* ``build_audio_submission``: submission DataFrame. With a sample
  submission, ``id_source="auto"`` picks the id kind whose id set matches
  the sample exactly, and the sample's row order and column order are
  used. Without one, ``auto`` means ``filename``.
* ``validate_audio_submission``: row count, id set, unique ids, no missing
  targets, allowed labels.
* ``save_audio_submission``: writes the CSV, never overwrites by default,
  and reads it back to check it.

Test labels are never read here: only predictions are used.
"""

import math
import posixpath
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .audio_baseline import PREDICTION_COLUMN, _json_safe, _text


__all__ = [
    "ID_SOURCES",
    "AudioSubmissionConfig",
    "audio_file_ids",
    "build_audio_submission",
    "read_sample_submission",
    "save_audio_submission",
    "validate_audio_submission",
]

PHASE = "7.6"
ID_SOURCES = ("auto", "filename", "stem", "relative_path", "row")
_AUTO_ORDER = ("filename", "stem", "relative_path", "row")


@dataclass(frozen=True)
class AudioSubmissionConfig:
    """Submission layout. Every option is recorded in the reports."""

    id_column: str = "id"
    target_column: str = "label"
    id_source: str = "auto"
    label_mapping: dict | None = None
    allowed_labels: tuple | None = None
    separator: str = ","
    encoding: str = "utf-8"

    def __post_init__(self):
        for name in ("id_column", "target_column"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if self.id_column == self.target_column:
            raise ValueError("id_column and target_column must differ.")
        if self.id_source not in ID_SOURCES:
            raise ValueError(f"id_source must be one of {ID_SOURCES}.")
        if self.label_mapping is not None and not isinstance(self.label_mapping, dict):
            raise TypeError("label_mapping must be a dict or None.")
        if self.allowed_labels is not None:
            if not isinstance(self.allowed_labels, (tuple, list)) or not self.allowed_labels:
                raise TypeError("allowed_labels must be a non-empty tuple/list or None.")
            object.__setattr__(self, "allowed_labels", tuple(self.allowed_labels))
        if not isinstance(self.separator, str) or len(self.separator) != 1:
            raise ValueError("separator must be a single character.")
        if not isinstance(self.encoding, str) or not self.encoding.strip():
            raise ValueError("encoding must be a non-empty string.")

    def to_dict(self):
        data = asdict(self)
        if self.label_mapping is not None:
            data["label_mapping"] = {str(k): v for k, v in self.label_mapping.items()}
        if self.allowed_labels is not None:
            data["allowed_labels"] = list(self.allowed_labels)
        return _json_safe(data)

    @classmethod
    def from_dict(cls, data):
        return cls(**dict(data))


def _posix(path_text):
    return _text(path_text).strip().replace("\\", "/")


def audio_file_ids(predictions, id_source):
    """Id strings for every row of a file-level prediction table."""
    if id_source not in _AUTO_ORDER:
        raise ValueError(f"id_source must be one of {_AUTO_ORDER} here.")
    if id_source == "row":
        if "row" not in predictions.columns:
            raise ValueError("Predictions have no 'row' column.")
        return [_text(value).strip() for value in predictions["row"]]
    if "relative_path" not in predictions.columns:
        raise ValueError(
            "Predictions have no 'relative_path' column; use id_source='row'.")
    paths = [_posix(value) for value in predictions["relative_path"]]
    if any(not path for path in paths):
        raise ValueError("Some predictions have an empty relative_path; use id_source='row'.")
    if id_source == "relative_path":
        return paths
    names = [posixpath.basename(path) for path in paths]
    if id_source == "filename":
        return names
    return [posixpath.splitext(name)[0] for name in names]


def read_sample_submission(path, separator=",", encoding="utf-8"):
    """Read a sample submission with every column as text (ids keep leading zeros)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sample submission not found: {path}")
    return pd.read_csv(path, sep=separator, encoding=encoding, dtype=str,
                       keep_default_na=False)


def _check_ids(ids, what):
    ids = [str(value) for value in ids]
    if any(not value.strip() for value in ids):
        raise ValueError(f"{what} ids contain empty values.")
    seen, duplicates = set(), []
    for value in ids:
        if value in seen:
            duplicates.append(value)
        seen.add(value)
    if duplicates:
        raise ValueError(f"{what} ids are not unique (e.g. {sorted(set(duplicates))[:5]}).")
    return ids


def _resolve_columns(config, sample):
    """Column names, taken from a two-column sample when the config ones are absent."""
    id_column, target_column = config.id_column, config.target_column
    if sample is None:
        return id_column, target_column, False
    columns = [str(column) for column in sample.columns]
    if id_column in columns and target_column in columns:
        if len(columns) != 2:
            raise ValueError(f"Sample submission must have exactly two columns, got {columns}.")
        return id_column, target_column, False
    if len(columns) == 2:
        return columns[0], columns[1], True
    raise ValueError(
        f"Sample submission columns {columns} do not contain '{id_column}' and "
        f"'{target_column}'.")


def build_audio_submission(predictions, config=None, sample_submission=None):
    """Build ``(submission, report)`` from a file-level prediction table."""
    config = config or AudioSubmissionConfig()
    if not isinstance(config, AudioSubmissionConfig):
        raise TypeError("config must be an AudioSubmissionConfig.")
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame.")
    if predictions.empty:
        raise ValueError("There are no test predictions.")
    if PREDICTION_COLUMN not in predictions.columns:
        raise ValueError(f"Predictions need a '{PREDICTION_COLUMN}' column.")
    if "segment" in predictions.columns:
        raise ValueError("Predictions must be at file level (one row per file), "
                         "not segment level.")
    if sample_submission is not None and not isinstance(sample_submission, pd.DataFrame):
        raise TypeError("sample_submission must be a pandas DataFrame.")
    values = [_text(value) for value in predictions[PREDICTION_COLUMN]]
    if any(not value.strip() for value in values):
        raise ValueError("Predictions contain missing values.")

    id_column, target_column, columns_from_sample = _resolve_columns(config, sample_submission)
    sample_ids = None
    if sample_submission is not None:
        sample_ids = _check_ids(sample_submission[id_column].map(_text).str.strip(),
                                "Sample submission")
        if len(sample_ids) != len(predictions):
            raise ValueError(
                f"Sample submission has {len(sample_ids)} rows; there are "
                f"{len(predictions)} test files.")

    tried = {}
    if config.id_source == "auto":
        candidates = _AUTO_ORDER if sample_ids is not None else ("filename",)
    else:
        candidates = (config.id_source,)
    chosen, ids = None, None
    for source in candidates:
        try:
            candidate_ids = audio_file_ids(predictions, source)
        except ValueError as exc:
            tried[source] = str(exc)
            continue
        if sample_ids is not None and set(candidate_ids) != set(sample_ids):
            missing = sorted(set(sample_ids) - set(candidate_ids))[:3]
            tried[source] = f"id set differs from the sample (e.g. sample has {missing})"
            continue
        if len(set(candidate_ids)) != len(candidate_ids):
            tried[source] = "ids are not unique"
            if config.id_source != "auto":
                _check_ids(candidate_ids, "Test file")
            continue
        chosen, ids = source, candidate_ids
        break
    if chosen is None:
        raise ValueError(
            "Could not build unique submission ids that match"
            + (" the sample submission" if sample_ids is not None else "")
            + f": {tried}. Choose another id source (filename, stem, relative_path, row).")

    mapped = values
    if config.label_mapping is not None:
        lookup = {str(key): value for key, value in config.label_mapping.items()}
        missing = sorted({value for value in values if value not in lookup})
        if missing:
            raise ValueError(f"label_mapping has no entry for predicted labels: {missing}")
        mapped = [lookup[value] for value in values]

    submission = pd.DataFrame({id_column: ids, target_column: mapped})
    reordered = False
    if sample_ids is not None:
        position = {key: index for index, key in enumerate(ids)}
        order = [position[key] for key in sample_ids]
        reordered = order != list(range(len(order)))
        submission = submission.iloc[order].reset_index(drop=True)
        submission = submission[[str(c) for c in sample_submission.columns]]

    used = AudioSubmissionConfig(
        id_column=id_column, target_column=target_column, id_source=chosen,
        label_mapping=config.label_mapping, allowed_labels=config.allowed_labels,
        separator=config.separator, encoding=config.encoding)
    validation = validate_audio_submission(
        submission, sample_ids if sample_ids is not None else ids, used)
    report = {
        "phase": PHASE,
        "rows": int(len(submission)),
        "columns": [str(column) for column in submission.columns],
        "config": config.to_dict(),
        "id_column": id_column,
        "target_column": target_column,
        "columns_from_sample": columns_from_sample,
        "id_source": chosen,
        "id_sources_rejected": tried,
        "sample_submission_used": sample_submission is not None,
        "reordered_to_sample": reordered,
        "prediction_distribution": {
            str(key): int(value)
            for key, value in submission[target_column].astype(str).value_counts().items()
        },
        "validation": validation,
        "test_labels_used": False,
    }
    return submission, _json_safe(report)


def validate_audio_submission(submission, expected_ids, config):
    """Check row count, id set, unique ids, missing targets and allowed labels."""
    if not isinstance(config, AudioSubmissionConfig):
        raise TypeError("config must be an AudioSubmissionConfig.")
    if not isinstance(submission, pd.DataFrame):
        raise TypeError("submission must be a pandas DataFrame.")
    for column in (config.id_column, config.target_column):
        if column not in submission.columns:
            raise ValueError(f"Submission is missing column '{column}'.")
    expected = [str(value) for value in expected_ids]
    ids = _check_ids(submission[config.id_column].map(_text), "Submission")
    if len(ids) != len(expected):
        raise ValueError(f"Submission has {len(ids)} rows; expected {len(expected)}.")
    if set(ids) != set(expected):
        raise ValueError("Submission ids do not match the expected test ids.")
    targets = submission[config.target_column]
    if targets.isna().any() or any(
            isinstance(v, float) and math.isnan(v) for v in targets) or any(
            _text(v).strip() == "" for v in targets):
        raise ValueError("Submission target column contains missing values.")
    if config.allowed_labels is not None:
        allowed = {str(value) for value in config.allowed_labels}
        bad = sorted({str(v) for v in targets if str(v) not in allowed})
        if bad:
            raise ValueError(f"Submission contains labels outside allowed_labels: {bad}")
    return {"valid": True, "rows": int(len(ids)), "unique_ids": int(len(set(ids)))}


def save_audio_submission(submission, path, config=None, overwrite=False):
    """Write the submission CSV and read it back. Never overwrites by default."""
    config = config or AudioSubmissionConfig()
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Submission path must end with .csv.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing submission: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, sep=config.separator, encoding=config.encoding,
                      lineterminator="\n")
    reread = pd.read_csv(path, sep=config.separator, encoding=config.encoding, dtype=str,
                         keep_default_na=False)
    if (len(reread) != len(submission)
            or list(reread.columns) != [str(c) for c in submission.columns]
            or list(reread.iloc[:, 0]) != [_text(v) for v in submission.iloc[:, 0]]):
        raise RuntimeError("Submission file check after writing failed.")
    return str(path)
