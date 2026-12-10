"""Phase 9.1 - Read-only multimodal dataset profiler and quarantine helper.

``MultimodalProfiler.profile`` inspects every asset of a
``MultimodalDataset`` with the existing single-modality inspectors
(Stage 5 ``ImageInspector``, Stage 7 ``inspect_audio_file``, Stage 8
``inspect_video_file``; text is read as UTF-8 and normalised with the
Stage 6 ``normalize_text``) and returns a JSON-serializable report with:

* per-modality and per-column availability, missing rate (no value), and
  broken rate (value present but file missing/empty/corrupt/unsupported),
  overall, per split, and per label;
* broken paths and inspector statuses;
* modality-combination counts (which modalities each sample really has),
  overall, per split, and per label;
* duplicates and leakage: identical files or normalised texts shared by
  several samples (cross-label, cross-split, cross-modality), identical
  whole samples, and missingness that depends on the label or the split;
* label distribution and imbalance, per-split distribution;
* light per-modality metadata (image size, audio/video duration, text
  length, tabular missing rates);
* quarantine candidates with reasons and a readiness verdict.

Media are not decoded beyond what the inspectors already do (image
verify/load, audio/video header parsing). ``quarantine_multimodal_samples``
COPIES the files of candidate samples into a separate folder and writes a
manifest plus one JSON per sample with its inline text and tabular values.
Original files are never modified, moved, or deleted.

CLI::

    python -m src.multimodal.multimodal_profiler MANIFEST_OR_DIR --output OUT
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.audio.audio_inspector import (
    available_audio_backends,
    inspect_audio_file,
)
from src.multimodal.multimodal_loader import (
    FILE_MODALITIES,
    MODALITIES,
    MODALITY_AUDIO,
    MODALITY_IMAGE,
    MODALITY_TABULAR,
    MODALITY_TEXT,
    MODALITY_VIDEO,
    MultimodalDataset,
    load_multimodal_dataset,
)
from src.nlp.text_profiler import normalize_text, tokenize_words
from src.video.video_inspector import (
    available_video_backends,
    file_sha256,
    inspect_video_file,
)
from src.vision.image_inspector import ImageInspector


STATUS_OK = "ok"
STATUS_ABSENT = "absent"
STATUS_MISSING = "missing"
STATUS_EMPTY = "empty"
STATUS_CORRUPT = "corrupt"
STATUS_UNSUPPORTED = "unsupported_format"
STATUS_DEPENDENCY = "dependency_missing"
STATUS_NO_VIDEO = "no_video_stream"

ASSET_STATUSES = (
    STATUS_OK,
    STATUS_ABSENT,
    STATUS_MISSING,
    STATUS_EMPTY,
    STATUS_CORRUPT,
    STATUS_UNSUPPORTED,
    STATUS_DEPENDENCY,
    STATUS_NO_VIDEO,
)
BROKEN_STATUSES = frozenset({
    STATUS_MISSING, STATUS_EMPTY, STATUS_CORRUPT, STATUS_UNSUPPORTED,
    STATUS_NO_VIDEO,
})
_BROKEN_REASON = {
    STATUS_MISSING: "missing_file",
    STATUS_EMPTY: "empty_file",
    STATUS_CORRUPT: "corrupt_file",
    STATUS_UNSUPPORTED: "unsupported_format",
    STATUS_NO_VIDEO: "no_video_stream",
}

QUARANTINE_REASONS = frozenset({
    "missing_file",
    "empty_file",
    "corrupt_file",
    "unsupported_format",
    "no_video_stream",
    "too_few_modalities",
    "missing_required_modality",
    "duplicate_sample_id",
    "exact_duplicate_sample",
    "cross_label_duplicate",
})


def _to_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def numeric_summary(values):
    values = [float(v) for v in values if v is not None]
    values = [v for v in values if not (math.isnan(v) or math.isinf(v))]
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "median": None, "std": None, "p05": None, "p95": None}
    series = pd.Series(values, dtype="float64")
    return {
        "count": int(series.size),
        "min": _to_float(series.min()),
        "max": _to_float(series.max()),
        "mean": _to_float(series.mean()),
        "median": _to_float(series.median()),
        "std": _to_float(series.std(ddof=0)),
        "p05": _to_float(series.quantile(0.05)),
        "p95": _to_float(series.quantile(0.95)),
    }


def _counter_dict(values):
    counts = Counter(str(v) for v in values if v is not None)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _clean_value(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _rate(part, whole):
    return float(part / whole) if whole else None


def _text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _combination_key(modalities):
    ordered = [m for m in MODALITIES if m in modalities]
    return "+".join(ordered) if ordered else "none"


# ---------------------------------------------------------------------------
# Single-asset inspection (delegates to the Stage 5/6/7/8 components)
# ---------------------------------------------------------------------------

def _blank_asset(asset):
    return {
        "row": int(asset["row"]),
        "sample_id": asset["sample_id"],
        "label": None,
        "split": None,
        "modality": asset["modality"],
        "column": asset["column"],
        "present": bool(asset["present"]),
        "inline": bool(asset["inline"]),
        "status": None,
        "error": None,
        "flags": [],
        "relative_path": _clean_value(asset["relative_path"]),
        "path": _clean_value(asset["path"]),
        "extension": _clean_value(asset["extension"]),
        "size_bytes": None,
        "sha256": None,
        "content_key": None,
        "details": {},
    }


def _file_preamble(record):
    """Common missing/empty/hash handling for file assets."""
    path = Path(record["path"])
    if not path.is_file():
        record["status"] = STATUS_MISSING
        record["error"] = "File does not exist."
        return None
    record["size_bytes"] = int(path.stat().st_size)
    if record["size_bytes"] == 0:
        record["status"] = STATUS_EMPTY
        record["error"] = "File is empty (0 bytes)."
        return None
    return path


def _inspect_image(record, compute_hash, supported):
    path = _file_preamble(record)
    if path is None:
        return
    if compute_hash:
        record["sha256"] = file_sha256(path)
    if not supported:
        record["status"] = STATUS_UNSUPPORTED
        record["error"] = (
            f"Unsupported image extension '{record['extension']}'.")
        return
    result = ImageInspector().inspect(path, compute_hash=False)
    if result["is_valid"]:
        record["status"] = STATUS_OK
        record["details"] = {
            "format": result["format"],
            "width": result["width"],
            "height": result["height"],
            "mode": result["mode"],
            "channels": result["channels"],
            "is_animated": result["is_animated"],
        }
    else:
        record["status"] = STATUS_CORRUPT
        record["error"] = result["error"]


def _inspect_audio(record, compute_hash):
    result = inspect_audio_file(
        record["path"], compute_hash=compute_hash, analyze_signal=False)
    record["status"] = result["status"]
    record["error"] = result["error"]
    record["flags"].extend(result["flags"])
    record["size_bytes"] = result["size_bytes"]
    record["sha256"] = result["sha256"]
    if result["status"] == STATUS_OK:
        record["details"] = {
            "container": result["container"],
            "sample_rate": result["sample_rate"],
            "channels": result["channels"],
            "duration_seconds": result["duration_seconds"],
        }


def _inspect_video(record, compute_hash):
    result = inspect_video_file(record["path"], compute_hash=compute_hash)
    record["status"] = result["status"]
    record["error"] = result["error"]
    record["flags"].extend(result["flags"])
    record["size_bytes"] = result["size_bytes"]
    record["sha256"] = result["sha256"]
    if result["status"] == STATUS_OK:
        record["details"] = {
            "container": result["container"],
            "width": result["display_width"],
            "height": result["display_height"],
            "fps": result["fps"],
            "num_frames": result["num_frames"],
            "duration_seconds": result["duration_seconds"],
            "has_audio": result["has_audio"],
        }


def _text_details(text):
    return {
        "chars": len(text),
        "words": len(tokenize_words(text)),
    }


def _inspect_text(record, raw_value, compute_hash, supported):
    if record["inline"]:
        text = str(raw_value)
        record["status"] = STATUS_OK
        record["details"] = {**_text_details(text), "source": "inline"}
        record["content_key"] = f"text:{_text_hash(text)}"
        return
    path = _file_preamble(record)
    if path is None:
        return
    if compute_hash:
        record["sha256"] = file_sha256(path)
    if not supported:
        record["status"] = STATUS_UNSUPPORTED
        record["error"] = f"Unsupported text extension '{record['extension']}'."
        return
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (UnicodeDecodeError, OSError) as exc:
        record["status"] = STATUS_CORRUPT
        record["error"] = f"{type(exc).__name__}: {exc}"
        return
    if not text.strip():
        record["status"] = STATUS_EMPTY
        record["error"] = "Text file contains only whitespace."
        return
    record["status"] = STATUS_OK
    record["details"] = {**_text_details(text), "source": "file"}
    record["content_key"] = f"text:{_text_hash(text)}"


def inspect_asset(asset, compute_hash=True):
    """Inspect one asset row of ``MultimodalDataset.assets``."""
    record = _blank_asset(asset)
    if not record["present"]:
        record["status"] = STATUS_ABSENT
        return record
    modality = record["modality"]
    supported = bool(asset["supported_extension"])
    if modality == MODALITY_TEXT:
        _inspect_text(record, asset["raw_value"], compute_hash, supported)
    elif modality == MODALITY_IMAGE:
        _inspect_image(record, compute_hash, supported)
    elif modality == MODALITY_AUDIO:
        _inspect_audio(record, compute_hash)
    elif modality == MODALITY_VIDEO:
        _inspect_video(record, compute_hash)
    else:
        raise ValueError(f"Unsupported asset modality: {modality}")
    if record["content_key"] is None and record["sha256"]:
        record["content_key"] = f"file:{record['sha256']}"
    return record


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

class MultimodalProfiler:
    """Profile a ``MultimodalDataset`` without modifying any file."""

    def __init__(
        self,
        required_modalities=(),
        min_modalities=1,
        max_missing_rate=0.2,
        missingness_gap_threshold=0.3,
        min_group_size=5,
        imbalance_ratio_threshold=3.0,
        min_samples_per_class=2,
        compute_hash=True,
    ):
        required = tuple(required_modalities or ())
        unknown = sorted(set(required) - set(MODALITIES))
        if unknown:
            raise ValueError(f"Unknown required modalities: {unknown}")
        if min_modalities < 1:
            raise ValueError("min_modalities must be >= 1.")
        if not 0 <= max_missing_rate <= 1:
            raise ValueError("max_missing_rate must be in [0, 1].")
        if not 0 < missingness_gap_threshold <= 1:
            raise ValueError("missingness_gap_threshold must be in (0, 1].")
        if min_group_size < 1:
            raise ValueError("min_group_size must be >= 1.")
        if imbalance_ratio_threshold <= 1:
            raise ValueError("imbalance_ratio_threshold must be > 1.")
        if min_samples_per_class < 1:
            raise ValueError("min_samples_per_class must be >= 1.")
        self.required_modalities = required
        self.min_modalities = int(min_modalities)
        self.max_missing_rate = float(max_missing_rate)
        self.missingness_gap_threshold = float(missingness_gap_threshold)
        self.min_group_size = int(min_group_size)
        self.imbalance_ratio_threshold = float(imbalance_ratio_threshold)
        self.min_samples_per_class = int(min_samples_per_class)
        self.compute_hash = bool(compute_hash)

    def config(self):
        return {
            "required_modalities": list(self.required_modalities),
            "min_modalities": self.min_modalities,
            "max_missing_rate": self.max_missing_rate,
            "missingness_gap_threshold": self.missingness_gap_threshold,
            "min_group_size": self.min_group_size,
            "imbalance_ratio_threshold": self.imbalance_ratio_threshold,
            "min_samples_per_class": self.min_samples_per_class,
            "compute_hash": self.compute_hash,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _sample_frame_values(dataset):
        frame = dataset.dataframe
        labels = [None] * len(frame)
        splits = [None] * len(frame)
        if dataset.label_column is not None:
            labels = [
                None if _clean_value(v) is None else str(v)
                for v in frame[dataset.label_column]
            ]
        if dataset.split_column is not None:
            splits = [
                None if _clean_value(v) is None else str(v)
                for v in frame[dataset.split_column]
            ]
        return labels, splits

    def _inspect_assets(self, dataset, labels, splits):
        records = []
        for asset in dataset.assets.to_dict("records"):
            record = inspect_asset(asset, compute_hash=self.compute_hash)
            record["label"] = labels[record["row"]]
            record["split"] = splits[record["row"]]
            records.append(record)
        return records

    def _build_samples(self, dataset, records, labels, splits):
        frame = dataset.dataframe
        tabular_columns = dataset.columns_for(MODALITY_TABULAR)
        by_row = defaultdict(list)
        for record in records:
            by_row[record["row"]].append(record)
        samples = []
        for position in range(len(frame)):
            assets = by_row.get(position, [])
            available = set()
            present = set()
            broken = []
            dependency = []
            for record in assets:
                if record["present"]:
                    present.add(record["modality"])
                if record["status"] == STATUS_OK:
                    available.add(record["modality"])
                elif record["status"] in BROKEN_STATUSES:
                    broken.append(record)
                elif record["status"] == STATUS_DEPENDENCY:
                    dependency.append(record)
            tabular_values = {
                column: _clean_value(frame.iloc[position][column])
                for column in tabular_columns
            }
            if any(v is not None for v in tabular_values.values()):
                available.add(MODALITY_TABULAR)
                present.add(MODALITY_TABULAR)
            samples.append({
                "row": position,
                "sample_id": str(frame.iloc[position]["sample_id"]),
                "label": labels[position],
                "split": splits[position],
                "available_modalities": [
                    m for m in MODALITIES if m in available],
                "present_modalities": [
                    m for m in MODALITIES if m in present],
                "combination": _combination_key(available),
                "n_available": len(available),
                "broken_assets": [
                    f"{r['column']}:{r['status']}" for r in broken],
                "dependency_missing_assets": [
                    r["column"] for r in dependency],
                "missing_tabular_columns": sorted(
                    c for c, v in tabular_values.items() if v is None),
                "tabular_values": tabular_values,
                "flags": [],
                "_broken_statuses": [r["status"] for r in broken],
                "_assets": assets,
            })
        return samples

    # ------------------------------------------------------------------
    @staticmethod
    def _asset_duplicates(records, samples):
        groups = defaultdict(list)
        for record in records:
            if record["content_key"] and record["status"] != STATUS_ABSENT:
                groups[record["content_key"]].append(record)
        result = []
        for key, members in sorted(groups.items()):
            sample_rows = sorted({m["row"] for m in members})
            columns = sorted({m["column"] for m in members})
            if len(members) < 2:
                continue
            labels = sorted({m["label"] for m in members if m["label"]})
            splits = sorted({m["split"] for m in members if m["split"]})
            modalities = sorted({m["modality"] for m in members})
            cross_sample = len(sample_rows) > 1
            entry = {
                "content_key": key,
                "kind": key.split(":", 1)[0],
                "count": len(members),
                "sample_ids": [samples[r]["sample_id"] for r in sample_rows],
                "columns": columns,
                "modalities": modalities,
                "relative_paths": sorted({
                    m["relative_path"] for m in members
                    if m["relative_path"]}),
                "labels": labels,
                "splits": splits,
                "cross_sample": cross_sample,
                "cross_label": cross_sample and len(labels) > 1,
                "cross_split": cross_sample and len(splits) > 1,
                "cross_modality": len(modalities) > 1,
                "within_sample": len(sample_rows) < len(members),
            }
            for member in members:
                member["flags"].append("duplicate_content")
                if entry["cross_label"]:
                    member["flags"].append("cross_label_duplicate")
                if entry["cross_split"]:
                    member["flags"].append("cross_split_duplicate")
                if entry["cross_modality"]:
                    member["flags"].append("cross_modality_duplicate")
            for row in sample_rows:
                flags = samples[row]["flags"]
                if entry["cross_split"] and (
                        "shares_asset_across_splits" not in flags):
                    flags.append("shares_asset_across_splits")
                if entry["cross_label"] and (
                        "shares_asset_across_labels" not in flags):
                    flags.append("shares_asset_across_labels")
            result.append(entry)
        return result

    @staticmethod
    def _sample_duplicates(samples):
        groups = defaultdict(list)
        for sample in samples:
            if sample["n_available"] == 0:
                continue
            parts = []
            for record in sorted(sample["_assets"],
                                 key=lambda r: r["column"]):
                if record["status"] == STATUS_ABSENT:
                    parts.append((record["column"], None))
                else:
                    parts.append((record["column"],
                                  record["content_key"] or
                                  f"{record['status']}:{record['path']}"))
            for column, value in sorted(sample["tabular_values"].items()):
                parts.append((column, None if value is None else repr(value)))
            groups[tuple(parts)].append(sample)
        result = []
        for members in groups.values():
            if len(members) < 2:
                continue
            labels = sorted({m["label"] for m in members if m["label"]})
            splits = sorted({m["split"] for m in members if m["split"]})
            cross_label = len(labels) > 1
            ordered = sorted(members, key=lambda m: m["row"])
            for index, member in enumerate(ordered):
                member["flags"].append("duplicate_sample")
                if cross_label:
                    member["flags"].append("cross_label_duplicate")
                elif index > 0:
                    member["flags"].append("exact_duplicate_sample")
                if len(splits) > 1:
                    member["flags"].append("cross_split_duplicate_sample")
            result.append({
                "count": len(members),
                "sample_ids": [m["sample_id"] for m in ordered],
                "labels": labels,
                "splits": splits,
                "cross_label": cross_label,
                "cross_split": len(splits) > 1,
                "kept": None if cross_label else ordered[0]["sample_id"],
            })
        return sorted(result, key=lambda g: g["sample_ids"])

    # ------------------------------------------------------------------
    def _availability(self, dataset, records, samples):
        n = len(samples)
        by_column = defaultdict(list)
        for record in records:
            by_column[record["column"]].append(record)

        def group_rates(items, key, ok):
            totals = Counter()
            oks = Counter()
            for item in items:
                group = item[key] or "unspecified"
                totals[group] += 1
                if ok(item):
                    oks[group] += 1
            return {g: _rate(oks[g], totals[g]) for g in sorted(totals)}

        columns = {}
        for modality in MODALITIES:
            if modality == MODALITY_TABULAR:
                continue
            for column in dataset.columns_for(modality):
                items = by_column.get(column, [])
                status_counts = Counter(r["status"] for r in items)
                present = sum(1 for r in items if r["present"])
                ok = status_counts.get(STATUS_OK, 0)
                broken = sum(
                    status_counts.get(s, 0) for s in BROKEN_STATUSES)
                columns[column] = {
                    "modality": modality,
                    "samples": n,
                    "present": int(present),
                    "available": int(ok),
                    "missing_rate": _rate(n - present, n),
                    "broken_rate": _rate(broken, n),
                    "availability_rate": _rate(ok, n),
                    "status_counts": {
                        s: int(status_counts.get(s, 0))
                        for s in ASSET_STATUSES},
                    "availability_by_split": group_rates(
                        items, "split", lambda r: r["status"] == STATUS_OK),
                    "availability_by_label": group_rates(
                        [r for r in items if r["label"] is not None],
                        "label", lambda r: r["status"] == STATUS_OK),
                }
        for column in dataset.columns_for(MODALITY_TABULAR):
            items = [{
                "split": s["split"], "label": s["label"],
                "ok": s["tabular_values"][column] is not None,
            } for s in samples]
            present = sum(1 for item in items if item["ok"])
            columns[column] = {
                "modality": MODALITY_TABULAR,
                "samples": n,
                "present": int(present),
                "available": int(present),
                "missing_rate": _rate(n - present, n),
                "broken_rate": 0.0 if n else None,
                "availability_rate": _rate(present, n),
                "status_counts": {
                    STATUS_OK: int(present), STATUS_ABSENT: int(n - present)},
                "availability_by_split": group_rates(
                    items, "split", lambda r: r["ok"]),
                "availability_by_label": group_rates(
                    [i for i in items if i["label"] is not None], "label",
                    lambda r: r["ok"]),
            }

        modalities = {}
        for modality in dataset.modalities:
            items = [{
                "split": s["split"], "label": s["label"],
                "ok": modality in s["available_modalities"],
                "present": modality in s["present_modalities"],
            } for s in samples]
            ok = sum(1 for i in items if i["ok"])
            present = sum(1 for i in items if i["present"])
            modalities[modality] = {
                "columns": dataset.columns_for(modality),
                "samples_with_value": int(present),
                "samples_available": int(ok),
                "missing_rate": _rate(n - present, n),
                "broken_rate": _rate(present - ok, n),
                "availability_rate": _rate(ok, n),
                "availability_by_split": group_rates(
                    items, "split", lambda r: r["ok"]),
                "availability_by_label": group_rates(
                    [i for i in items if i["label"] is not None], "label",
                    lambda r: r["ok"]),
            }
        return columns, modalities

    def _missingness_risks(self, columns, labels_report, samples):
        """Availability that depends on the label or on the split.

        Only labels/splits with at least ``min_group_size`` samples are
        compared, so tiny groups do not raise noisy warnings.
        """
        eligible = {
            label for label, count in labels_report["counts"].items()
            if count >= max(self.min_samples_per_class, self.min_group_size)
        }
        split_sizes = Counter(s["split"] or "unspecified" for s in samples)
        eligible_splits = {
            split for split, count in split_sizes.items()
            if count >= self.min_group_size
        }
        label_dependent = []
        split_dependent = []
        for column, info in columns.items():
            by_label = {
                k: v for k, v in info["availability_by_label"].items()
                if k in eligible and v is not None
            }
            if len(by_label) >= 2:
                gap = max(by_label.values()) - min(by_label.values())
                if gap >= self.missingness_gap_threshold:
                    label_dependent.append({
                        "column": column,
                        "modality": info["modality"],
                        "gap": float(gap),
                        "availability_by_label": by_label,
                    })
            by_split = {
                k: v for k, v in info["availability_by_split"].items()
                if v is not None and k in eligible_splits
            }
            if len(by_split) >= 2:
                gap = max(by_split.values()) - min(by_split.values())
                absent_in = sorted(k for k, v in by_split.items() if v == 0)
                if gap >= self.missingness_gap_threshold or (
                        absent_in and max(by_split.values()) > 0):
                    split_dependent.append({
                        "column": column,
                        "modality": info["modality"],
                        "gap": float(gap),
                        "unavailable_in_splits": absent_in,
                        "availability_by_split": by_split,
                    })
        return label_dependent, split_dependent

    def _labels(self, samples):
        labeled = [s for s in samples if s["label"] is not None]
        counts = Counter(s["label"] for s in labeled)
        total = sum(counts.values())
        if not counts:
            return {
                "labeled_samples": 0, "unlabeled_samples": len(samples),
                "n_classes": 0, "counts": {}, "usable_counts": {},
                "proportions": {}, "majority_class": None,
                "minority_class": None, "imbalance_ratio": None,
                "is_imbalanced": False, "classes_below_min_samples": [],
                "by_split": {},
            }
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        majority, majority_count = ordered[0]
        minority, minority_count = ordered[-1]
        ratio = majority_count / minority_count if minority_count else None
        by_split = defaultdict(Counter)
        for sample in labeled:
            by_split[sample["split"] or "unspecified"][sample["label"]] += 1
        usable = Counter(
            s["label"] for s in labeled if not s["quarantine_reasons"])
        return {
            "labeled_samples": int(total),
            "unlabeled_samples": int(len(samples) - total),
            "n_classes": int(len(counts)),
            "counts": dict(ordered),
            "usable_counts": dict(sorted(usable.items())),
            "proportions": {k: float(v / total) for k, v in ordered},
            "majority_class": majority,
            "minority_class": minority,
            "imbalance_ratio": _to_float(ratio),
            "is_imbalanced": bool(
                ratio is not None and ratio >= self.imbalance_ratio_threshold
            ),
            "classes_below_min_samples": sorted(
                k for k, v in counts.items()
                if v < self.min_samples_per_class),
            "by_split": {
                split: dict(sorted(counter.items()))
                for split, counter in sorted(by_split.items())
            },
        }

    @staticmethod
    def _combinations(samples):
        overall = Counter(s["combination"] for s in samples)
        by_split = defaultdict(Counter)
        by_label = defaultdict(Counter)
        for sample in samples:
            by_split[sample["split"] or "unspecified"][
                sample["combination"]] += 1
            if sample["label"] is not None:
                by_label[sample["label"]][sample["combination"]] += 1
        return {
            "counts": dict(sorted(overall.items(),
                                  key=lambda item: (-item[1], item[0]))),
            "n_combinations": int(len(overall)),
            "complete_samples": None,
            "by_split": {k: dict(sorted(v.items()))
                         for k, v in sorted(by_split.items())},
            "by_label": {k: dict(sorted(v.items()))
                         for k, v in sorted(by_label.items())},
        }

    @staticmethod
    def _metadata(dataset, records, samples):
        ok = defaultdict(list)
        for record in records:
            if record["status"] == STATUS_OK:
                ok[record["modality"]].append(record["details"])
        metadata = {}
        if dataset.columns_for(MODALITY_TEXT):
            items = ok[MODALITY_TEXT]
            metadata[MODALITY_TEXT] = {
                "chars": numeric_summary(d["chars"] for d in items),
                "words": numeric_summary(d["words"] for d in items),
                "sources": _counter_dict(d["source"] for d in items),
            }
        if dataset.columns_for(MODALITY_IMAGE):
            items = ok[MODALITY_IMAGE]
            sizes = _counter_dict(
                f"{d['width']}x{d['height']}" for d in items)
            metadata[MODALITY_IMAGE] = {
                "formats": _counter_dict(d["format"] for d in items),
                "modes": _counter_dict(d["mode"] for d in items),
                "resolutions": sizes,
                "mixed_resolutions": len(sizes) > 1,
                "width": numeric_summary(d["width"] for d in items),
                "height": numeric_summary(d["height"] for d in items),
            }
        if dataset.columns_for(MODALITY_AUDIO):
            items = ok[MODALITY_AUDIO]
            rates = _counter_dict(d["sample_rate"] for d in items)
            metadata[MODALITY_AUDIO] = {
                "containers": _counter_dict(d["container"] for d in items),
                "sample_rates": rates,
                "mixed_sample_rates": len(rates) > 1,
                "channels": _counter_dict(d["channels"] for d in items),
                "duration_seconds": numeric_summary(
                    d["duration_seconds"] for d in items),
            }
        if dataset.columns_for(MODALITY_VIDEO):
            items = ok[MODALITY_VIDEO]
            sizes = _counter_dict(
                f"{d['width']}x{d['height']}" for d in items
                if d["width"] and d["height"])
            metadata[MODALITY_VIDEO] = {
                "containers": _counter_dict(d["container"] for d in items),
                "resolutions": sizes,
                "mixed_resolutions": len(sizes) > 1,
                "fps": numeric_summary(d["fps"] for d in items),
                "duration_seconds": numeric_summary(
                    d["duration_seconds"] for d in items),
                "has_audio": _counter_dict(d["has_audio"] for d in items),
            }
        tabular = dataset.columns_for(MODALITY_TABULAR)
        if tabular:
            columns = {}
            for column in tabular:
                values = [s["tabular_values"][column] for s in samples]
                present = [v for v in values if v is not None]
                numeric = pd.to_numeric(pd.Series(present, dtype=object),
                                        errors="coerce")
                is_numeric = bool(present) and bool(numeric.notna().all())
                columns[column] = {
                    "kind": "numeric" if is_numeric else "categorical",
                    "missing_rate": _rate(len(values) - len(present),
                                          len(values)),
                    "n_unique": int(len({repr(v) for v in present})),
                    "constant": len({repr(v) for v in present}) <= 1,
                    "summary": numeric_summary(numeric.tolist())
                    if is_numeric else None,
                }
            metadata[MODALITY_TABULAR] = {"columns": columns}
        return metadata

    # ------------------------------------------------------------------
    def _quarantine_reasons(self, sample, duplicate_id_rows):
        reasons = []
        for status in sample["_broken_statuses"]:
            reason = _BROKEN_REASON[status]
            if reason not in reasons:
                reasons.append(reason)
        if sample["n_available"] < self.min_modalities:
            reasons.append("too_few_modalities")
        missing_required = [
            m for m in self.required_modalities
            if m not in sample["available_modalities"]
        ]
        if missing_required:
            reasons.append("missing_required_modality")
        if sample["row"] in duplicate_id_rows:
            reasons.append("duplicate_sample_id")
        for flag in ("exact_duplicate_sample", "cross_label_duplicate"):
            if flag in sample["flags"] and flag not in reasons:
                reasons.append(flag)
        sample["missing_required_modalities"] = missing_required
        return reasons

    def profile(self, dataset):
        if not isinstance(dataset, MultimodalDataset):
            raise TypeError("dataset must be a MultimodalDataset.")
        labels, splits = self._sample_frame_values(dataset)
        records = self._inspect_assets(dataset, labels, splits)
        samples = self._build_samples(dataset, records, labels, splits)
        asset_groups = self._asset_duplicates(records, samples)
        sample_groups = self._sample_duplicates(samples)

        duplicate_id_rows = {
            issue["row"] for issue in dataset.issues
            if issue.get("issue") == "duplicate_sample_id"
        }
        candidates = []
        for sample in samples:
            reasons = self._quarantine_reasons(sample, duplicate_id_rows)
            sample["quarantine_reasons"] = reasons
            if reasons:
                candidates.append({
                    "row": sample["row"],
                    "sample_id": sample["sample_id"],
                    "label": sample["label"],
                    "split": sample["split"],
                    "reasons": reasons,
                    "broken_assets": sample["broken_assets"],
                })
        usable = [s for s in samples if not s["quarantine_reasons"]]

        columns, modalities = self._availability(dataset, records, samples)
        labels_report = self._labels(samples)
        label_dependent, split_dependent = self._missingness_risks(
            columns, labels_report, samples)
        combinations = self._combinations(samples)
        combinations["complete_samples"] = int(sum(
            1 for s in samples
            if len(s["available_modalities"]) == len(dataset.modalities)
        ))

        status_counts = Counter(r["status"] for r in records)
        flag_counts = Counter(
            flag for r in records for flag in r["flags"])
        flag_counts.update(flag for s in samples for flag in s["flags"])

        split_ids = defaultdict(set)
        for sample in samples:
            split_ids[sample["sample_id"]].add(sample["split"] or
                                               "unspecified")
        ids_across_splits = sorted(
            sid for sid, values in split_ids.items() if len(values) > 1)
        leakage = {
            "cross_split_asset_groups": int(sum(
                1 for g in asset_groups if g["cross_split"])),
            "cross_split_asset_groups_by_modality": dict(sorted(Counter(
                m for g in asset_groups if g["cross_split"]
                for m in g["modalities"]).items())),
            "samples_sharing_assets_across_splits": int(sum(
                1 for s in samples
                if "shares_asset_across_splits" in s["flags"])),
            "cross_split_duplicate_samples": int(sum(
                1 for g in sample_groups if g["cross_split"])),
            "sample_ids_in_several_splits": ids_across_splits,
            "label_dependent_missingness": label_dependent,
            "split_dependent_missingness": split_dependent,
        }

        broken = []
        for record in records:
            if record["status"] in BROKEN_STATUSES or (
                    record["status"] == STATUS_DEPENDENCY):
                broken.append({
                    "sample_id": record["sample_id"],
                    "column": record["column"],
                    "modality": record["modality"],
                    "relative_path": record["relative_path"],
                    "status": record["status"],
                    "error": record["error"],
                })

        for sample in samples:
            sample.pop("_assets")
            sample.pop("_broken_statuses")

        report = {
            "report_version": "9.1",
            "source": {
                "source_kind": dataset.source_kind,
                "source_path": dataset.source_path,
                "root_dir": dataset.root_dir,
                "id_column": dataset.id_column,
                "label_column": dataset.label_column,
                "split_column": dataset.split_column,
                "modality_columns": {
                    k: list(v) for k, v in dataset.modality_columns.items()},
                "modality_inference": dataset.modality_inference,
                "ignored_files": int(dataset.ignored_files),
            },
            "config": self.config(),
            "backends": {
                "audio": available_audio_backends(),
                "video": available_video_backends(),
            },
            "summary": {
                "total_samples": int(len(samples)),
                "usable_samples": int(len(usable)),
                "quarantine_candidates": int(len(candidates)),
                "modalities": dataset.modalities,
                "total_assets": int(sum(
                    1 for r in records if r["present"])),
                "ok_assets": int(status_counts.get(STATUS_OK, 0)),
                "broken_assets": int(sum(
                    status_counts.get(s, 0) for s in BROKEN_STATUSES)),
                "dependency_missing_assets": int(
                    status_counts.get(STATUS_DEPENDENCY, 0)),
                "complete_samples": combinations["complete_samples"],
            },
            "asset_status_counts": {
                s: int(status_counts.get(s, 0)) for s in ASSET_STATUSES},
            "flag_counts": dict(sorted(flag_counts.items())),
            "modalities": modalities,
            "columns": columns,
            "combinations": combinations,
            "metadata": self._metadata(dataset, records, samples),
            "labels": labels_report,
            "duplicates": {
                "asset_groups": asset_groups,
                "asset_duplicate_groups": int(len(asset_groups)),
                "cross_sample_asset_groups": int(sum(
                    1 for g in asset_groups if g["cross_sample"])),
                "cross_label_asset_groups": int(sum(
                    1 for g in asset_groups if g["cross_label"])),
                "cross_modality_asset_groups": int(sum(
                    1 for g in asset_groups if g["cross_modality"])),
                "within_sample_asset_groups": int(sum(
                    1 for g in asset_groups if g["within_sample"])),
                "sample_groups": sample_groups,
                "duplicate_sample_groups": int(len(sample_groups)),
                "cross_label_sample_groups": int(sum(
                    1 for g in sample_groups if g["cross_label"])),
            },
            "leakage": leakage,
            "broken_assets": broken,
            "loader_issues": list(dataset.issues),
            "quarantine_candidates": candidates,
            "schema_profile": dataset.schema_profile,
            "samples": samples,
            "assets": records,
        }
        report["readiness"] = self._readiness(report)
        return report

    def _readiness(self, report):
        blocking = []
        warnings = []
        summary = report["summary"]
        if summary["usable_samples"] == 0:
            blocking.append("No usable samples.")
        for modality in self.required_modalities:
            info = report["modalities"].get(modality)
            if info is None or not info["samples_available"]:
                blocking.append(
                    f"Required modality '{modality}' is not available in "
                    "any sample.")
        labels = report["labels"]
        if labels["n_classes"] == 0:
            warnings.append("No labels found (inference-only dataset?).")
        elif labels["n_classes"] == 1:
            blocking.append("Only one label class found.")
        if summary["quarantine_candidates"]:
            warnings.append(
                f"{summary['quarantine_candidates']} sample(s) are "
                "quarantine candidates.")
        if summary["dependency_missing_assets"]:
            warnings.append(
                f"{summary['dependency_missing_assets']} asset(s) could not "
                "be inspected: optional audio/video backend missing.")
        if labels["is_imbalanced"]:
            warnings.append(
                f"Class imbalance ratio {labels['imbalance_ratio']:.2f}.")
        if labels["classes_below_min_samples"]:
            warnings.append(
                "Classes below minimum samples: "
                f"{labels['classes_below_min_samples']}.")
        for column, info in report["columns"].items():
            if (info["missing_rate"] is not None
                    and info["missing_rate"] > self.max_missing_rate):
                warnings.append(
                    f"Column '{column}' ({info['modality']}) has no value "
                    f"in {info['missing_rate']:.0%} of samples.")
            if info["broken_rate"]:
                warnings.append(
                    f"Column '{column}' ({info['modality']}) has broken "
                    f"files in {info['broken_rate']:.0%} of samples.")
        leakage = report["leakage"]
        if leakage["cross_split_asset_groups"]:
            warnings.append(
                f"{leakage['cross_split_asset_groups']} identical file/text "
                "group(s) appear in different splits (leakage risk).")
        if leakage["sample_ids_in_several_splits"]:
            warnings.append(
                f"{len(leakage['sample_ids_in_several_splits'])} sample "
                "id(s) appear in several splits (leakage risk).")
        for item in leakage["label_dependent_missingness"]:
            warnings.append(
                f"Availability of '{item['column']}' depends on the label "
                f"(gap {item['gap']:.2f}): missingness may leak the label.")
        for item in leakage["split_dependent_missingness"]:
            if item["unavailable_in_splits"]:
                warnings.append(
                    f"Column '{item['column']}' is unavailable in split(s) "
                    f"{item['unavailable_in_splits']}.")
            else:
                warnings.append(
                    f"Availability of '{item['column']}' differs between "
                    f"splits (gap {item['gap']:.2f}).")
        duplicates = report["duplicates"]
        if duplicates["cross_label_asset_groups"]:
            warnings.append(
                "Identical files/texts carry different labels "
                f"({duplicates['cross_label_asset_groups']} group(s)).")
        if duplicates["cross_modality_asset_groups"]:
            warnings.append(
                "The same file is used for different modalities "
                f"({duplicates['cross_modality_asset_groups']} group(s)).")
        if duplicates["duplicate_sample_groups"]:
            warnings.append(
                f"{duplicates['duplicate_sample_groups']} group(s) of "
                "identical samples.")
        combinations = report["combinations"]
        if combinations["n_combinations"] > 1:
            warnings.append(
                f"{combinations['n_combinations']} modality combinations: "
                "the model must handle missing modalities.")
        for modality in (MODALITY_IMAGE, MODALITY_VIDEO):
            if report["metadata"].get(modality, {}).get("mixed_resolutions"):
                warnings.append(
                    f"Mixed {modality} resolutions: resize before batching.")
        if report["metadata"].get(MODALITY_AUDIO, {}).get(
                "mixed_sample_rates"):
            warnings.append("Mixed audio sample rates: resample first.")
        if blocking:
            status = "not_ready"
        elif warnings:
            status = "needs_review"
        else:
            status = "ready"
        return {"status": status, "blocking": blocking, "warnings": warnings}


# ---------------------------------------------------------------------------
# Convenience API, persistence, quarantine
# ---------------------------------------------------------------------------

def profile_multimodal_dataset(source, profiler=None, **loader_kwargs):
    """Load (if needed) and profile a multimodal dataset."""
    if isinstance(source, MultimodalDataset):
        if loader_kwargs:
            raise ValueError(
                "loader keyword arguments are not allowed with a "
                "MultimodalDataset.")
        dataset = source
    else:
        dataset = load_multimodal_dataset(source, **loader_kwargs)
    return (profiler or MultimodalProfiler()).profile(dataset)


def select_usable_samples(report):
    """Sample entries without quarantine reasons."""
    return [s for s in report["samples"] if not s["quarantine_reasons"]]


def _csv_value(value):
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          default=str)
    if value is None:
        return ""
    return value


_SAMPLE_CSV_COLUMNS = (
    "row", "sample_id", "label", "split", "combination", "n_available",
    "available_modalities", "present_modalities", "broken_assets",
    "dependency_missing_assets", "missing_tabular_columns",
    "missing_required_modalities", "flags", "quarantine_reasons",
)
_ASSET_CSV_COLUMNS = (
    "row", "sample_id", "label", "split", "modality", "column", "present",
    "inline", "status", "error", "flags", "relative_path", "extension",
    "size_bytes", "sha256", "content_key", "details", "path",
)


def save_multimodal_profile(report, output_dir):
    """Write multimodal_profile.json and samples/assets/quarantine CSVs."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "multimodal_profile.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    paths = {"profile_json": str(json_path)}
    for name, rows, columns in (
        ("samples_csv", report["samples"], _SAMPLE_CSV_COLUMNS),
        ("assets_csv", report["assets"], _ASSET_CSV_COLUMNS),
    ):
        path = output / (
            "multimodal_samples.csv" if name == "samples_csv"
            else "multimodal_assets.csv")
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for row in rows:
                writer.writerow([_csv_value(row.get(c)) for c in columns])
        paths[name] = str(path)
    candidates_path = output / "quarantine_candidates.csv"
    with candidates_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "sample_id", "label", "split", "reasons",
                         "broken_assets"])
        for item in report["quarantine_candidates"]:
            writer.writerow([_csv_value(item[k]) for k in (
                "row", "sample_id", "label", "split", "reasons",
                "broken_assets")])
    paths["quarantine_candidates_csv"] = str(candidates_path)
    return paths


def _is_inside(child, parent):
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _safe_name(text):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    return cleaned or "sample"


def quarantine_multimodal_samples(report, output_dir, reasons=None):
    """COPY the files of quarantine candidate samples into ``output_dir``.

    For each candidate sample every existing file asset is copied to
    ``output_dir/files/<relative_path>`` and a ``samples/<id>.json`` keeps
    the sample's reasons, inline text values, and tabular values. The
    original dataset is never modified. For folder datasets ``output_dir``
    must be outside the dataset root so the copies are not re-indexed.
    """
    output = Path(output_dir).resolve()
    root = Path(report["source"]["root_dir"]).resolve()
    if report["source"]["source_kind"] == "folder" and (
            output == root or _is_inside(output, root)):
        raise ValueError(
            "Quarantine folder must be outside the dataset root: "
            f"{output} is inside {root}.")
    selected = None
    if reasons is not None:
        selected = set(reasons)
        unknown = selected - QUARANTINE_REASONS
        if unknown:
            raise ValueError(f"Unknown quarantine reasons: {sorted(unknown)}")

    assets_by_row = defaultdict(list)
    for asset in report["assets"]:
        assets_by_row[asset["row"]].append(asset)
    samples_by_row = {s["row"]: s for s in report["samples"]}

    files_dir = output / "files"
    samples_dir = output / "samples"
    rows = []
    copied = 0
    samples_listed = 0
    for item in report["quarantine_candidates"]:
        if selected is not None and not selected.intersection(
                item["reasons"]):
            continue
        samples_listed += 1
        sample = samples_by_row[item["row"]]
        inline_text = {}
        for asset in assets_by_row[item["row"]]:
            if not asset["present"]:
                continue
            if asset["inline"]:
                inline_text[asset["column"]] = None
                continue
            source = Path(asset["path"]) if asset["path"] else None
            relative = asset["relative_path"] or Path(asset["path"]).name
            destination = files_dir / relative
            if not _is_inside(destination.resolve(), files_dir.resolve()):
                destination = (files_dir / "_external"
                               / _safe_name(item["sample_id"])
                               / Path(relative).name)
            was_copied = False
            note = ""
            if source is not None and source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    note = "already present"
                else:
                    shutil.copy2(source, destination)
                was_copied = True
                copied += 1
            else:
                note = "source file missing; nothing copied"
            rows.append({
                "sample_id": item["sample_id"],
                "column": asset["column"],
                "modality": asset["modality"],
                "original_path": asset["path"],
                "quarantine_path": str(destination) if was_copied else "",
                "status": asset["status"],
                "label": item["label"],
                "split": item["split"],
                "reasons": ";".join(item["reasons"]),
                "copied": was_copied,
                "note": note,
            })
        samples_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "sample_id": item["sample_id"],
            "row": item["row"],
            "label": item["label"],
            "split": item["split"],
            "reasons": item["reasons"],
            "broken_assets": item["broken_assets"],
            "inline_text_columns": sorted(inline_text),
            "tabular_values": sample["tabular_values"],
        }
        name = f"{item['row']:06d}_{_safe_name(item['sample_id'])}.json"
        (samples_dir / name).write_text(
            json.dumps(record, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "quarantine_manifest.csv"
    fields = ["sample_id", "column", "modality", "original_path",
              "quarantine_path", "status", "label", "split", "reasons",
              "copied", "note"]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(v) for k, v in row.items()})
    return {
        "quarantine_dir": str(output),
        "manifest_csv": str(manifest_path),
        "samples_listed": int(samples_listed),
        "files_listed": int(len(rows)),
        "copied": int(copied),
        "originals_modified": False,
    }


def format_multimodal_profile_summary(report):
    summary = report["summary"]
    labels = report["labels"]
    lines = [
        "Multimodal dataset profile (Phase 9.1)",
        f"  source        : {report['source']['source_kind']} "
        f"{report['source']['source_path']}",
        f"  samples       : {summary['total_samples']} total, "
        f"{summary['usable_samples']} usable, "
        f"{summary['complete_samples']} with every modality",
        f"  modalities    : {report['source']['modality_columns']}",
    ]
    for modality, info in report["modalities"].items():
        lines.append(
            f"  {modality:<13} : available={info['availability_rate']} "
            f"missing={info['missing_rate']} broken={info['broken_rate']}")
    lines += [
        f"  combinations  : {report['combinations']['counts']}",
        f"  asset status  : {report['asset_status_counts']}",
        f"  labels        : {labels['counts']}",
        f"  imbalance     : {labels['imbalance_ratio']}",
        f"  duplicates    : "
        f"{report['duplicates']['asset_duplicate_groups']} asset groups, "
        f"{report['duplicates']['duplicate_sample_groups']} sample groups",
        f"  leakage       : "
        f"{report['leakage']['cross_split_asset_groups']} cross-split "
        "asset groups",
        f"  quarantine    : {summary['quarantine_candidates']} candidates",
        f"  readiness     : {report['readiness']['status']}",
    ]
    for warning in report["readiness"]["warnings"]:
        lines.append(f"    warning: {warning}")
    for blocking in report["readiness"]["blocking"]:
        lines.append(f"    blocking: {blocking}")
    return "\n".join(lines)


def _parse_modality_args(values):
    if not values:
        return None
    mapping = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"--modality expects MODALITY=COL[,COL...], got '{value}'.")
        modality, columns = value.split("=", 1)
        modality = modality.strip()
        cols = [c.strip() for c in columns.split(",") if c.strip()]
        mapping.setdefault(modality, []).extend(cols)
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Profile a multimodal dataset (read-only, Phase 9.1)."
    )
    parser.add_argument("source",
                        help="CSV manifest or per-sample folder root.")
    parser.add_argument("--output", required=True,
                        help="Folder for profile JSON/CSV output.")
    parser.add_argument("--modality", action="append", default=None,
                        metavar="MODALITY=COL[,COL]",
                        help="Manifest column(s) of a modality, repeatable "
                             "(text, image, audio, video, tabular). "
                             "Default: inferred.")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--required", default="",
                        help="Comma-separated modalities every usable "
                             "sample must have.")
    parser.add_argument("--min-modalities", type=int, default=1)
    parser.add_argument("--max-missing-rate", type=float, default=0.2)
    parser.add_argument("--no-hash", action="store_true",
                        help="Skip SHA-256 (no file duplicate check).")
    parser.add_argument("--quarantine-dir", default=None,
                        help="Copy quarantine candidates here (optional).")
    args = parser.parse_args(argv)

    source = Path(args.source)
    loader_kwargs = {}
    if source.is_file():
        loader_kwargs = {
            "modality_columns": _parse_modality_args(args.modality),
            "id_column": args.id_column,
            "label_column": args.label_column,
            "split_column": args.split_column,
            "data_root": args.data_root,
        }
    elif args.modality or args.data_root:
        parser.error("--modality and --data-root need a CSV manifest.")
    profiler = MultimodalProfiler(
        required_modalities=[
            m.strip() for m in args.required.split(",") if m.strip()],
        min_modalities=args.min_modalities,
        max_missing_rate=args.max_missing_rate,
        compute_hash=not args.no_hash,
    )
    report = profile_multimodal_dataset(
        source, profiler=profiler, **loader_kwargs)
    paths = save_multimodal_profile(report, args.output)
    print(format_multimodal_profile_summary(report))
    print(f"Saved: {paths['profile_json']}")
    if args.quarantine_dir:
        result = quarantine_multimodal_samples(report, args.quarantine_dir)
        print(
            f"Quarantine: {result['copied']} file(s) of "
            f"{result['samples_listed']} sample(s) copied to "
            f"{result['quarantine_dir']} (originals unchanged).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
