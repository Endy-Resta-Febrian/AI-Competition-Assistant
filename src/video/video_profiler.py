"""Phase 8.1 - Read-only video dataset profiler and quarantine helper.

``VideoProfiler.profile`` inspects every file in a ``VideoDataset`` and
returns a JSON-serializable report with:

* status counts (ok, missing, empty, corrupt, unsupported, dependency,
  no video stream),
* metadata distributions (container, video/audio codec, resolution,
  display resolution, frame rate, rotation, audio track presence),
* duration, frame-count, and frame-rate statistics overall and per label,
* label distribution, imbalance ratio, and per-split distribution,
* exact duplicate files by SHA-256 (including cross-label and cross-split
  duplicates, which are leakage or label-conflict risks),
* quality flags (too short, too long, too few frames, low resolution,
  low frame rate, variable frame rate, rotated, truncated),
* a frame-sampling hint for Phase 8.2 (frames per clip that every usable
  video can provide), quarantine candidates with reasons, and a simple
  readiness verdict.

No frame is decoded in Phase 8.1: all numbers come from container
metadata. ``quarantine_video_files`` COPIES candidate files into a
separate folder with a manifest. Original files are never modified,
moved, or deleted.

CLI::

    python -m src.video.video_profiler DATA_DIR_OR_MANIFEST --output OUT_DIR
"""

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.video.video_inspector import (
    ALL_STATUSES,
    STATUS_DEPENDENCY,
    STATUS_MISSING,
    STATUS_OK,
    available_video_backends,
    empty_video_record,
    inspect_video_file,
)
from src.video.video_loader import VideoDataset, load_video_dataset


QUARANTINE_REASONS = frozenset({
    "missing",
    "empty",
    "corrupt",
    "unsupported_format",
    "no_video_stream",
    "too_short",
    "too_few_frames",
    "truncated_data",
    "exact_duplicate",
    "cross_label_duplicate",
})

DEFAULT_SAMPLING_FRAMES = (8, 16, 32)


def _to_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def numeric_summary(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {
            "count": 0, "total": 0.0, "min": None, "max": None,
            "mean": None, "median": None, "std": None,
            "p05": None, "p95": None,
        }
    series = pd.Series(values, dtype="float64")
    return {
        "count": int(series.size),
        "total": _to_float(series.sum()),
        "min": _to_float(series.min()),
        "max": _to_float(series.max()),
        "mean": _to_float(series.mean()),
        "median": _to_float(series.median()),
        "std": _to_float(series.std(ddof=0)),
        "p05": _to_float(series.quantile(0.05)),
        "p95": _to_float(series.quantile(0.95)),
    }


def _counter_dict(values):
    counts = Counter(str(value) for value in values if value is not None)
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


def _resolution(width, height):
    if not width or not height:
        return None
    return f"{int(width)}x{int(height)}"


class VideoProfiler:
    """Profile a ``VideoDataset`` without modifying or decoding any file."""

    def __init__(
        self,
        min_duration_seconds=0.5,
        max_duration_seconds=None,
        min_frames=8,
        min_side_pixels=32,
        min_fps=5.0,
        imbalance_ratio_threshold=3.0,
        min_samples_per_class=2,
        compute_hash=True,
        use_backend_for_native=False,
    ):
        if min_duration_seconds is not None and min_duration_seconds < 0:
            raise ValueError("min_duration_seconds must be >= 0 or None.")
        if max_duration_seconds is not None:
            if max_duration_seconds <= 0:
                raise ValueError("max_duration_seconds must be positive.")
            if (
                min_duration_seconds is not None
                and max_duration_seconds <= min_duration_seconds
            ):
                raise ValueError(
                    "max_duration_seconds must exceed min_duration_seconds."
                )
        if min_frames is not None and min_frames < 1:
            raise ValueError("min_frames must be >= 1 or None.")
        if min_side_pixels is not None and min_side_pixels < 1:
            raise ValueError("min_side_pixels must be >= 1 or None.")
        if min_fps is not None and min_fps <= 0:
            raise ValueError("min_fps must be positive or None.")
        if imbalance_ratio_threshold <= 1:
            raise ValueError("imbalance_ratio_threshold must be > 1.")
        if min_samples_per_class < 1:
            raise ValueError("min_samples_per_class must be >= 1.")

        self.min_duration_seconds = min_duration_seconds
        self.max_duration_seconds = max_duration_seconds
        self.min_frames = min_frames
        self.min_side_pixels = min_side_pixels
        self.min_fps = min_fps
        self.imbalance_ratio_threshold = float(imbalance_ratio_threshold)
        self.min_samples_per_class = int(min_samples_per_class)
        self.compute_hash = bool(compute_hash)
        self.use_backend_for_native = bool(use_backend_for_native)

    def config(self):
        return {
            "min_duration_seconds": self.min_duration_seconds,
            "max_duration_seconds": self.max_duration_seconds,
            "min_frames": self.min_frames,
            "min_side_pixels": self.min_side_pixels,
            "min_fps": self.min_fps,
            "imbalance_ratio_threshold": self.imbalance_ratio_threshold,
            "min_samples_per_class": self.min_samples_per_class,
            "compute_hash": self.compute_hash,
            "use_backend_for_native": self.use_backend_for_native,
        }

    # ------------------------------------------------------------------
    def _inspect_rows(self, dataset):
        frame = dataset.dataframe
        label_column = dataset.label_column
        split_column = dataset.split_column
        records = []
        for position, row in frame.iterrows():
            video_path = row.get("video_path")
            if video_path is None or (
                isinstance(video_path, float) and math.isnan(video_path)
            ):
                record = empty_video_record(None)
                record["status"] = STATUS_MISSING
                record["error"] = "Manifest row has an empty path."
            else:
                record = inspect_video_file(
                    video_path,
                    compute_hash=self.compute_hash,
                    use_backend_for_native=self.use_backend_for_native,
                )
            record["row"] = _clean_value(position)
            record["relative_path"] = _clean_value(row.get("relative_path"))
            record["label"] = (
                None if label_column is None
                else _clean_value(row.get(label_column))
            )
            if record["label"] is not None:
                record["label"] = str(record["label"])
            record["split"] = (
                None if split_column is None
                else _clean_value(row.get(split_column))
            )
            if record["split"] is not None:
                record["split"] = str(record["split"])
            self._quality_flags(record)
            records.append(record)
        return records

    def _quality_flags(self, record):
        if record["status"] != STATUS_OK:
            return
        flags = record["flags"]
        duration = record["duration_seconds"]
        if (
            duration is not None
            and self.min_duration_seconds is not None
            and duration < self.min_duration_seconds
        ):
            flags.append("too_short")
        if (
            duration is not None
            and self.max_duration_seconds is not None
            and duration > self.max_duration_seconds
        ):
            flags.append("too_long")
        frames = record["num_frames"]
        if (
            frames is not None
            and self.min_frames is not None
            and frames < self.min_frames
        ):
            flags.append("too_few_frames")
        width, height = record["width"], record["height"]
        if (
            self.min_side_pixels is not None
            and width and height
            and min(width, height) < self.min_side_pixels
        ):
            flags.append("low_resolution")
        fps = record["fps"]
        if fps is not None and self.min_fps is not None and fps < self.min_fps:
            flags.append("low_fps")

    # ------------------------------------------------------------------
    @staticmethod
    def _duplicates(records):
        groups = defaultdict(list)
        for record in records:
            if record["sha256"] and record["status"] != STATUS_MISSING:
                groups[record["sha256"]].append(record)
        result = []
        for digest, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            labels = sorted({m["label"] for m in members if m["label"]})
            splits = sorted({m["split"] for m in members if m["split"]})
            cross_label = len(labels) > 1
            cross_split = len(splits) > 1
            ordered = sorted(
                members, key=lambda m: (m["relative_path"] or "", m["row"])
            )
            for index, member in enumerate(ordered):
                member["flags"].append("duplicate")
                if cross_label:
                    member["flags"].append("cross_label_duplicate")
                elif index > 0:
                    member["flags"].append("exact_duplicate")
                if cross_split:
                    member["flags"].append("cross_split_duplicate")
            result.append({
                "sha256": digest,
                "count": len(members),
                "relative_paths": [m["relative_path"] for m in ordered],
                "labels": labels,
                "splits": splits,
                "cross_label": cross_label,
                "cross_split": cross_split,
                "kept": ordered[0]["relative_path"]
                if not cross_label else None,
            })
        return result

    def _labels(self, records):
        labeled = [r for r in records if r["label"] is not None]
        counts = Counter(r["label"] for r in labeled)
        usable_counts = Counter(
            r["label"] for r in labeled if r["status"] == STATUS_OK
        )
        total = sum(counts.values())
        if not counts:
            return {
                "labeled_files": 0,
                "unlabeled_files": len(records),
                "n_classes": 0,
                "counts": {},
                "usable_counts": {},
                "proportions": {},
                "majority_class": None,
                "minority_class": None,
                "imbalance_ratio": None,
                "is_imbalanced": False,
                "classes_below_min_samples": [],
                "by_split": {},
            }
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        majority, majority_count = ordered[0]
        minority, minority_count = ordered[-1]
        ratio = majority_count / minority_count if minority_count else None
        by_split = defaultdict(Counter)
        for record in labeled:
            by_split[record["split"] or "unspecified"][record["label"]] += 1
        return {
            "labeled_files": int(total),
            "unlabeled_files": int(len(records) - total),
            "n_classes": int(len(counts)),
            "counts": dict(ordered),
            "usable_counts": dict(sorted(usable_counts.items())),
            "proportions": {
                label: float(count / total) for label, count in ordered
            },
            "majority_class": majority,
            "minority_class": minority,
            "imbalance_ratio": _to_float(ratio),
            "is_imbalanced": bool(
                ratio is not None and ratio >= self.imbalance_ratio_threshold
            ),
            "classes_below_min_samples": sorted(
                label for label, count in counts.items()
                if count < self.min_samples_per_class
            ),
            "by_split": {
                split: dict(sorted(counter.items()))
                for split, counter in sorted(by_split.items())
            },
        }

    @staticmethod
    def _quarantine_reasons(record):
        reasons = []
        if record["status"] not in (STATUS_OK, STATUS_DEPENDENCY):
            reasons.append(record["status"])
        for flag in record["flags"]:
            if flag in QUARANTINE_REASONS and flag not in reasons:
                reasons.append(flag)
        return reasons

    @staticmethod
    def _sampling_hint(usable):
        frames = [r["num_frames"] for r in usable if r["num_frames"]]
        if not frames:
            return {
                "usable_with_frame_count": 0,
                "min_frames": None,
                "median_frames": None,
                "max_frames": None,
                "coverage": {},
                "suggested_frames_per_clip": None,
                "note": "No frame counts available.",
            }
        series = pd.Series(frames, dtype="float64")
        coverage = {
            str(k): float((series >= k).mean())
            for k in DEFAULT_SAMPLING_FRAMES
        }
        minimum = int(series.min())
        suggested = None
        for k in sorted(DEFAULT_SAMPLING_FRAMES, reverse=True):
            if minimum >= k:
                suggested = k
                break
        if suggested is None:
            suggested = minimum
        return {
            "usable_with_frame_count": int(series.size),
            "min_frames": minimum,
            "median_frames": _to_float(series.median()),
            "max_frames": int(series.max()),
            "coverage": coverage,
            "suggested_frames_per_clip": int(suggested),
            "note": (
                "Largest of 8/16/32 frames that every usable video can "
                "provide without repeating frames (uniform sampling in "
                "Phase 8.2). Counts come from container metadata; some "
                "are estimates."
            ),
        }

    # ------------------------------------------------------------------
    def profile(self, dataset):
        if not isinstance(dataset, VideoDataset):
            raise TypeError("dataset must be a VideoDataset.")

        records = self._inspect_rows(dataset)
        duplicates = self._duplicates(records)

        candidates = []
        for record in records:
            reasons = self._quarantine_reasons(record)
            record["quarantine_reasons"] = reasons
            if reasons:
                candidates.append({
                    "row": record["row"],
                    "relative_path": record["relative_path"],
                    "video_path": record["video_path"],
                    "label": record["label"],
                    "split": record["split"],
                    "sha256": record["sha256"],
                    "reasons": reasons,
                })

        ok_records = [r for r in records if r["status"] == STATUS_OK]
        usable = [r for r in ok_records if not r["quarantine_reasons"]]
        status_counts = {status: 0 for status in ALL_STATUSES}
        for record in records:
            status_counts[record["status"]] = (
                status_counts.get(record["status"], 0) + 1
            )
        flag_counts = Counter(
            flag for record in records for flag in record["flags"]
        )

        per_label_duration = defaultdict(list)
        per_label_frames = defaultdict(list)
        for record in ok_records:
            if record["label"] is not None:
                per_label_duration[record["label"]].append(
                    record["duration_seconds"])
                per_label_frames[record["label"]].append(
                    record["num_frames"])

        resolutions = _counter_dict(
            _resolution(r["width"], r["height"]) for r in ok_records
        )
        display = _counter_dict(
            _resolution(r["display_width"], r["display_height"])
            for r in ok_records
        )
        fps_values = _counter_dict(
            None if r["fps"] is None else f"{r['fps']:g}" for r in ok_records
        )
        orientation = Counter()
        for record in ok_records:
            w, h = record["display_width"], record["display_height"]
            if not w or not h:
                continue
            orientation[
                "landscape" if w > h else "portrait" if h > w else "square"
            ] += 1
        labels = self._labels(records)

        issues = []
        for record in records:
            if record["status"] != STATUS_OK:
                issues.append({
                    "relative_path": record["relative_path"],
                    "issue": record["status"],
                    "detail": record["error"],
                })
            for flag in record["flags"]:
                if flag == "duplicate":
                    continue
                issues.append({
                    "relative_path": record["relative_path"],
                    "issue": flag,
                    "detail": None,
                })

        report = {
            "report_version": "8.1",
            "source": {
                "source_kind": dataset.source_kind,
                "source_path": dataset.source_path,
                "root_dir": dataset.root_dir,
                "label_column": dataset.label_column,
                "split_column": dataset.split_column,
                "ignored_non_video_files": int(dataset.ignored_files),
            },
            "config": self.config(),
            "backends": available_video_backends(),
            "summary": {
                "total_entries": int(len(records)),
                "ok_files": int(len(ok_records)),
                "usable_files": int(len(usable)),
                "problem_files": int(len(records) - len(ok_records)),
                "quarantine_candidates": int(len(candidates)),
                "total_duration_seconds": _to_float(sum(
                    r["duration_seconds"] or 0.0 for r in ok_records
                )),
                "total_frames": int(sum(
                    r["num_frames"] or 0 for r in ok_records
                )),
                "total_size_bytes": int(sum(
                    r["size_bytes"] or 0 for r in records
                )),
            },
            "status_counts": status_counts,
            "flag_counts": dict(sorted(flag_counts.items())),
            "metadata": {
                "containers": _counter_dict(
                    r["container"] for r in ok_records
                ),
                "video_codecs": _counter_dict(
                    r["video_codec"] for r in ok_records
                ),
                "audio_codecs": _counter_dict(
                    r["audio_codec"] for r in ok_records
                ),
                "has_audio": _counter_dict(
                    r["has_audio"] for r in ok_records
                ),
                "resolutions": resolutions,
                "display_resolutions": display,
                "orientation": dict(sorted(orientation.items())),
                "fps": fps_values,
                "fps_modes": _counter_dict(
                    r["fps_mode"] for r in ok_records
                ),
                "rotations": _counter_dict(
                    r["rotation"] for r in ok_records
                ),
                "extensions": _counter_dict(
                    r["extension"] for r in records
                ),
                "backends_used": _counter_dict(
                    r["backend"] for r in records
                ),
                "mixed_resolutions": len(display) > 1,
                "mixed_fps": len(fps_values) > 1,
                "variable_frame_rate_files": int(sum(
                    1 for r in ok_records if r["fps_mode"] == "variable"
                )),
                "rotated_files": int(sum(
                    1 for r in ok_records if r["rotation"]
                )),
            },
            "duration": {
                "overall": numeric_summary(
                    r["duration_seconds"] for r in ok_records
                ),
                "per_label": {
                    label: numeric_summary(values)
                    for label, values in sorted(per_label_duration.items())
                },
            },
            "frames": {
                "overall": numeric_summary(
                    r["num_frames"] for r in ok_records
                ),
                "per_label": {
                    label: numeric_summary(values)
                    for label, values in sorted(per_label_frames.items())
                },
                "fps": numeric_summary(r["fps"] for r in ok_records),
                "width": numeric_summary(
                    r["display_width"] for r in ok_records),
                "height": numeric_summary(
                    r["display_height"] for r in ok_records),
            },
            "sampling_hint": self._sampling_hint(usable),
            "labels": labels,
            "duplicates": {
                "groups": duplicates,
                "duplicate_groups": int(len(duplicates)),
                "redundant_copies": int(sum(
                    group["count"] - 1 for group in duplicates
                )),
                "cross_label_groups": int(sum(
                    1 for group in duplicates if group["cross_label"]
                )),
                "cross_split_groups": int(sum(
                    1 for group in duplicates if group["cross_split"]
                )),
            },
            "issues": issues,
            "loader_issues": list(dataset.issues),
            "quarantine_candidates": candidates,
            "schema_profile": dataset.schema_profile,
            "files": records,
        }
        report["readiness"] = self._readiness(report)
        return report

    @staticmethod
    def _readiness(report):
        blocking = []
        warnings = []
        summary = report["summary"]
        status_counts = report["status_counts"]
        metadata = report["metadata"]
        if summary["usable_files"] == 0:
            blocking.append("No usable video files.")
        if status_counts.get(STATUS_DEPENDENCY):
            warnings.append(
                f"{status_counts[STATUS_DEPENDENCY]} file(s) could not be "
                "inspected: optional video backend (ffprobe, opencv-python "
                "or av) missing."
            )
        if summary["quarantine_candidates"]:
            warnings.append(
                f"{summary['quarantine_candidates']} file(s) are quarantine "
                "candidates."
            )
        labels = report["labels"]
        if labels["n_classes"] == 0:
            warnings.append("No labels found (inference-only dataset?).")
        elif labels["n_classes"] == 1:
            blocking.append("Only one label class found.")
        if labels["is_imbalanced"]:
            warnings.append(
                f"Class imbalance ratio {labels['imbalance_ratio']:.2f}."
            )
        if labels["classes_below_min_samples"]:
            warnings.append(
                "Classes below minimum samples: "
                f"{labels['classes_below_min_samples']}."
            )
        if report["duplicates"]["cross_label_groups"]:
            warnings.append(
                "Identical files carry different labels "
                f"({report['duplicates']['cross_label_groups']} group(s))."
            )
        if report["duplicates"]["cross_split_groups"]:
            warnings.append(
                "Identical files appear in different splits (leakage risk)."
            )
        if metadata["mixed_resolutions"]:
            warnings.append(
                "Mixed display resolutions: frames must be resized."
            )
        if metadata["mixed_fps"]:
            warnings.append(
                "Mixed frame rates: sample frames by time, not by index."
            )
        if metadata["variable_frame_rate_files"]:
            warnings.append(
                f"{metadata['variable_frame_rate_files']} file(s) have a "
                "variable frame rate."
            )
        if metadata["rotated_files"]:
            warnings.append(
                f"{metadata['rotated_files']} file(s) carry a rotation "
                "flag: apply it when decoding frames."
            )
        flag_counts = report["flag_counts"]
        for flag, text in (
            ("low_resolution", "a low resolution"),
            ("low_fps", "a low frame rate"),
            ("too_long", "a duration above max_duration_seconds"),
        ):
            if flag_counts.get(flag):
                warnings.append(f"{flag_counts[flag]} file(s) have {text}.")
        if flag_counts.get("frame_count_unknown"):
            warnings.append(
                f"{flag_counts['frame_count_unknown']} file(s) have no "
                "frame count in their metadata."
            )
        if blocking:
            status = "not_ready"
        elif warnings:
            status = "needs_review"
        else:
            status = "ready"
        return {"status": status, "blocking": blocking, "warnings": warnings}


def profile_video_dataset(source, profiler=None, **loader_kwargs):
    """Load (if needed) and profile a video dataset."""
    if isinstance(source, VideoDataset):
        if loader_kwargs:
            raise ValueError(
                "loader keyword arguments are not allowed with a "
                "VideoDataset."
            )
        dataset = source
    else:
        dataset = load_video_dataset(source, **loader_kwargs)
    return (profiler or VideoProfiler()).profile(dataset)


def select_usable_records(report):
    """Records with status ok and no quarantine reason."""
    return [
        record for record in report["files"]
        if record["status"] == STATUS_OK and not record["quarantine_reasons"]
    ]


_FILE_CSV_COLUMNS = (
    "row", "relative_path", "label", "split", "status", "error", "flags",
    "quarantine_reasons", "container", "video_codec", "audio_codec",
    "has_audio", "backend", "width", "height", "rotation", "display_width",
    "display_height", "fps", "fps_mode", "num_frames", "duration_seconds",
    "bit_rate", "size_bytes", "sha256", "video_path",
)


def _csv_value(value):
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    if value is None:
        return ""
    return value


def save_video_profile(report, output_dir):
    """Write video_profile.json, video_files.csv, and quarantine CSV."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "video_profile.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    files_path = output / "video_files.csv"
    with files_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_FILE_CSV_COLUMNS)
        for record in report["files"]:
            writer.writerow(
                [_csv_value(record.get(column)) for column in _FILE_CSV_COLUMNS]
            )
    candidates_path = output / "quarantine_candidates.csv"
    with candidates_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "relative_path", "label", "split", "reasons",
                         "sha256", "video_path"])
        for item in report["quarantine_candidates"]:
            writer.writerow([
                _csv_value(item["row"]), _csv_value(item["relative_path"]),
                _csv_value(item["label"]), _csv_value(item["split"]),
                _csv_value(item["reasons"]), _csv_value(item["sha256"]),
                _csv_value(item["video_path"]),
            ])
    return {
        "profile_json": str(json_path),
        "files_csv": str(files_path),
        "quarantine_candidates_csv": str(candidates_path),
    }


def _is_inside(child, parent):
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def quarantine_video_files(report, output_dir, reasons=None):
    """COPY quarantine candidates into ``output_dir/files``.

    The original dataset is never modified. For folder datasets
    ``output_dir`` must be outside the dataset root so quarantined copies
    are not re-indexed by the next folder scan.
    Files that are missing are listed in the manifest with copied=False.
    Returns a summary dictionary.
    """
    output = Path(output_dir).resolve()
    root = Path(report["source"]["root_dir"]).resolve()
    folder_mode = report["source"]["source_kind"] == "folder"
    if folder_mode and (output == root or _is_inside(output, root)):
        raise ValueError(
            "Quarantine folder must be outside the dataset root: "
            f"{output} is inside {root}."
        )
    selected = None
    if reasons is not None:
        selected = set(reasons)
        unknown = selected - QUARANTINE_REASONS
        if unknown:
            raise ValueError(f"Unknown quarantine reasons: {sorted(unknown)}")

    files_dir = output / "files"
    rows = []
    copied = 0
    for item in report["quarantine_candidates"]:
        item_reasons = item["reasons"]
        if selected is not None and not selected.intersection(item_reasons):
            continue
        source = Path(item["video_path"]) if item["video_path"] else None
        relative = item["relative_path"] or f"row_{item['row']}"
        destination = files_dir / relative
        if not _is_inside(destination.resolve(), files_dir.resolve()):
            destination = files_dir / "_external" / Path(relative).name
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
            "relative_path": item["relative_path"],
            "original_path": item["video_path"],
            "quarantine_path": str(destination) if was_copied else "",
            "label": item["label"],
            "split": item["split"],
            "reasons": ";".join(item_reasons),
            "sha256": item["sha256"] or "",
            "copied": was_copied,
            "note": note,
        })

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "quarantine_manifest.csv"
    fields = ["relative_path", "original_path", "quarantine_path", "label",
              "split", "reasons", "sha256", "copied", "note"]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(v) for k, v in row.items()})
    return {
        "quarantine_dir": str(output),
        "manifest_csv": str(manifest_path),
        "listed": int(len(rows)),
        "copied": int(copied),
        "originals_modified": False,
    }


def format_video_profile_summary(report):
    summary = report["summary"]
    labels = report["labels"]
    duration = report["duration"]["overall"]
    frames = report["frames"]["overall"]
    metadata = report["metadata"]
    hint = report["sampling_hint"]
    lines = [
        "Video dataset profile (Phase 8.1)",
        f"  source        : {report['source']['source_kind']} "
        f"{report['source']['source_path']}",
        f"  files         : {summary['total_entries']} total, "
        f"{summary['ok_files']} ok, {summary['usable_files']} usable",
        f"  status        : {report['status_counts']}",
        f"  containers    : {metadata['containers']}",
        f"  video codecs  : {metadata['video_codecs']}",
        f"  resolutions   : {metadata['display_resolutions']}",
        f"  fps           : {metadata['fps']}",
        f"  audio track   : {metadata['has_audio']}",
        f"  duration (s)  : total={duration['total']} min={duration['min']} "
        f"max={duration['max']} mean={duration['mean']}",
        f"  frames        : total={summary['total_frames']} "
        f"min={frames['min']} max={frames['max']}",
        f"  frames/clip   : suggested={hint['suggested_frames_per_clip']}",
        f"  labels        : {labels['counts']}",
        f"  imbalance     : {labels['imbalance_ratio']}",
        f"  duplicates    : {report['duplicates']['duplicate_groups']} groups",
        f"  quarantine    : {summary['quarantine_candidates']} candidates",
        f"  readiness     : {report['readiness']['status']}",
    ]
    for warning in report["readiness"]["warnings"]:
        lines.append(f"    warning: {warning}")
    for blocking in report["readiness"]["blocking"]:
        lines.append(f"    blocking: {blocking}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Profile a video dataset (read-only, Phase 8.1)."
    )
    parser.add_argument("source", help="Video folder or CSV manifest.")
    parser.add_argument("--output", required=True,
                        help="Folder for profile JSON/CSV output.")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--video-root", default=None)
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--min-side", type=int, default=32)
    parser.add_argument("--min-fps", type=float, default=5.0)
    parser.add_argument("--use-backend", action="store_true",
                        help="Use ffprobe/OpenCV/PyAV (if installed) also "
                             "for MP4/MOV/AVI/MKV/WebM.")
    parser.add_argument("--quarantine-dir", default=None,
                        help="Copy quarantine candidates here (optional).")
    args = parser.parse_args(argv)

    source = Path(args.source)
    loader_kwargs = {}
    if source.is_file():
        loader_kwargs = {
            "path_column": args.path_column,
            "label_column": args.label_column,
            "split_column": args.split_column,
            "video_root": args.video_root,
        }
    profiler = VideoProfiler(
        min_duration_seconds=args.min_duration,
        max_duration_seconds=args.max_duration,
        min_frames=args.min_frames,
        min_side_pixels=args.min_side,
        min_fps=args.min_fps,
        use_backend_for_native=args.use_backend,
    )
    report = profile_video_dataset(source, profiler=profiler, **loader_kwargs)
    paths = save_video_profile(report, args.output)
    print(format_video_profile_summary(report))
    print(f"Saved: {paths['profile_json']}")
    if args.quarantine_dir:
        result = quarantine_video_files(report, args.quarantine_dir)
        print(
            f"Quarantine: {result['copied']} file(s) copied to "
            f"{result['quarantine_dir']} (originals unchanged)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
