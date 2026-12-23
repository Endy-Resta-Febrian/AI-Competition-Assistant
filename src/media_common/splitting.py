"""Train/valid split and the audit log of the preprocessing steps.

Shared by audio, video and multimodal. Identical files, and files of the same
group when a group key is given, stay in one split.
"""

import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TRAIN = "train"
VALID = "valid"
TEST = "test"
SPLIT_ALIASES = {
    "train": TRAIN, "training": TRAIN,
    "val": VALID, "valid": VALID, "validation": VALID, "dev": VALID,
    "test": TEST, "testing": TEST,
}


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
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


class PreprocessingAuditLog:
    """Append-only record of every preprocessing decision and change."""

    def __init__(self):
        self._events = []

    def record(self, step, action, split=None, row=None, relative_path=None,
               reason=None, details=None):
        event = {
            "event_id": len(self._events) + 1,
            "step": str(step),
            "action": str(action),
            "split": split,
            "row": _json_safe(row),
            "relative_path": relative_path,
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
        counts = Counter(f"{e['step']}:{e['action']}" for e in self._events)
        return dict(sorted(counts.items()))

    def write_jsonl(self, path, overwrite=False):
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for event in self._events:
                handle.write(json.dumps(event, ensure_ascii=False))
                handle.write("\n")
        return path


@dataclass(frozen=True)
class SplitResult:
    train_rows: list
    valid_rows: list
    seed: int
    valid_size: float
    strategy: str
    stratified: bool
    grouped: bool
    group_count: int
    duplicate_rows_grouped: int
    groups_crossing_splits: int
    class_distribution: dict
    warnings: list = field(default_factory=list)

    def to_dict(self):
        total = len(self.train_rows) + len(self.valid_rows)
        return {
            "seed": self.seed,
            "valid_size": self.valid_size,
            "actual_valid_ratio": (
                len(self.valid_rows) / total if total else 0.0
            ),
            "strategy": self.strategy,
            "stratified": self.stratified,
            "grouped": self.grouped,
            "train_rows": len(self.train_rows),
            "valid_rows": len(self.valid_rows),
            "group_count": self.group_count,
            "duplicate_rows_grouped": self.duplicate_rows_grouped,
            "groups_crossing_splits": self.groups_crossing_splits,
            "class_distribution": _json_safe(self.class_distribution),
            "warnings": list(self.warnings),
        }


def _distribution(values):
    counts = Counter(str(v) for v in values if v is not None)
    return dict(sorted(counts.items()))


def _split_groups(records, group_key, group_duplicates):
    """Group id per record: rows that share a group value stay together, and
    (with ``group_duplicates``) so do groups that share an identical file."""
    parent = {}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    nodes = []
    for record in records:
        value = record.get(group_key)
        if value is None or not str(value).strip():
            raise ValueError(
                f"Row {record['row']} has no '{group_key}' value; every "
                "train/valid file needs one for a grouped split.")
        node = ("group", str(value).strip())
        parent.setdefault(node, node)
        if group_duplicates and record.get("sha256"):
            other = ("sha256", record["sha256"])
            parent.setdefault(other, other)
            parent[find(other)] = find(node)
        nodes.append(node)
    return np.array(["|".join(find(node)) for node in nodes], dtype=object)


def split_train_valid(records, valid_size=0.2, seed=42,
                      stratify="auto", group_duplicates=True,
                      group_key=None):
    """Split records (dicts with ``row``, ``label``, ``sha256``).

    Identical files (same SHA-256) stay in the same split when
    ``group_duplicates`` is True. The seed is stored in the result.
    With ``group_key`` (a record key such as ``"group"``) all records with
    the same value, for example one person, stay in the same split.
    """
    from sklearn.model_selection import (
        GroupShuffleSplit,
        StratifiedGroupKFold,
        train_test_split,
    )

    if isinstance(valid_size, bool) or not 0 < valid_size < 1:
        raise ValueError("valid_size must be a float between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")
    if stratify not in ("auto", True, False):
        raise ValueError("stratify must be 'auto', True, or False.")
    records = list(records)
    if len(records) < 2:
        raise ValueError("At least two records are required to split.")
    seed = int(seed)
    notes = []
    labels = [r.get("label") for r in records]
    use_stratify = False
    if stratify is not False:
        if any(label is None for label in labels):
            if stratify is True:
                raise ValueError("Cannot stratify: some labels are missing.")
            if any(label is not None for label in labels):
                notes.append("stratify_skipped_missing_labels")
        else:
            counts = Counter(labels)
            if len(counts) < 2:
                notes.append("stratify_skipped_single_class")
            elif min(counts.values()) < 2:
                if stratify is True:
                    raise ValueError(
                        "Cannot stratify: a class has fewer than two files."
                    )
                notes.append("stratify_skipped_rare_class")
            else:
                use_stratify = True

    groups = np.array([
        r.get("sha256") or f"row:{r['row']}" for r in records
    ], dtype=object)
    group_count = int(len(set(groups)))
    duplicate_rows = int(len(groups) - group_count)
    use_groups = bool(group_duplicates) and duplicate_rows > 0
    if group_key is not None:
        groups = _split_groups(records, group_key, group_duplicates)
        group_count = int(len(set(groups)))
        use_groups = True
        if group_count < 2:
            raise ValueError(
                "A grouped split needs at least two independent groups; "
                f"'{group_key}' gives {group_count}.")
    if use_groups and group_count < 2:
        raise ValueError("All files are identical; cannot split by group.")

    positions = np.arange(len(records))
    label_array = np.array([str(label) for label in labels], dtype=object)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if use_groups and use_stratify:
            n_splits = max(2, int(round(1 / valid_size)))
            n_splits = min(n_splits, group_count)
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            train_pos, valid_pos = next(
                splitter.split(positions, label_array, groups)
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
                positions, test_size=valid_size, random_state=seed,
                stratify=label_array,
            )
            strategy = "stratified_shuffle_split"
        else:
            train_pos, valid_pos = train_test_split(
                positions, test_size=valid_size, random_state=seed,
                shuffle=True,
            )
            strategy = "shuffle_split"
    for item in caught:
        notes.append(f"sklearn_warning: {item.message}")
    train_pos = np.sort(np.asarray(train_pos))
    valid_pos = np.sort(np.asarray(valid_pos))
    if len(train_pos) == 0 or len(valid_pos) == 0:
        raise ValueError(
            "Split produced an empty train or valid set; use more data or "
            "a different valid_size."
        )
    crossing = len(set(groups[train_pos]) & set(groups[valid_pos]))
    if crossing and not use_groups:
        notes.append("duplicate_files_cross_splits")
    distribution = {}
    if any(label is not None for label in labels):
        distribution = {
            TRAIN: _distribution(labels[i] for i in train_pos),
            VALID: _distribution(labels[i] for i in valid_pos),
        }
        missing = sorted(set(distribution[TRAIN]) - set(distribution[VALID]))
        if use_stratify and missing:
            notes.append(f"classes_missing_in_valid: {missing}")
        missing = sorted(set(distribution[VALID]) - set(distribution[TRAIN]))
        if group_key is not None and missing:
            notes.append(f"classes_missing_in_train: {missing}")
    return SplitResult(
        train_rows=[records[i]["row"] for i in train_pos],
        valid_rows=[records[i]["row"] for i in valid_pos],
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


def _canonical_split(value):
    if value is None:
        return None
    return SPLIT_ALIASES.get(str(value).strip().casefold())
