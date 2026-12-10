"""Phase 7.1 - Read-only audio dataset profiler and quarantine helper.

``AudioProfiler.profile`` inspects every file in an ``AudioDataset`` and
returns a JSON-serializable report with:

* status counts (ok, missing, empty, corrupt, unsupported, dependency),
* metadata distributions (sample rate, channels, bit depth, container),
* duration statistics overall and per label,
* label distribution, imbalance ratio, and per-split distribution,
* exact duplicate files by SHA-256 (including cross-label and cross-split
  duplicates, which are leakage or label-conflict risks),
* quality flags (too short, too long, silent, truncated),
* quarantine candidates with reasons, and a simple readiness verdict.

``quarantine_audio_files`` COPIES candidate files into a separate folder
with a manifest. Original files are never modified, moved, or deleted.

CLI::

    python -m src.audio.audio_profiler DATA_DIR_OR_MANIFEST --output OUT_DIR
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

from src.audio.audio_inspector import (
    ALL_STATUSES,
    STATUS_DEPENDENCY,
    STATUS_MISSING,
    STATUS_OK,
    available_audio_backends,
    empty_audio_record,
    inspect_audio_file,
)
from src.audio.audio_loader import AudioDataset, load_audio_dataset


QUARANTINE_REASONS = frozenset({
    "missing",
    "empty",
    "corrupt",
    "unsupported_format",
    "too_short",
    "silent",
    "truncated_data",
    "exact_duplicate",
    "cross_label_duplicate",
})


def _to_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def duration_summary(values):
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


class AudioProfiler:
    """Profile an ``AudioDataset`` without modifying any file."""

    def __init__(
        self,
        min_duration_seconds=0.1,
        max_duration_seconds=None,
        silence_threshold_dbfs=-60.0,
        imbalance_ratio_threshold=3.0,
        min_samples_per_class=2,
        compute_hash=True,
        analyze_signal=True,
        max_signal_seconds=None,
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
        if silence_threshold_dbfs is not None and silence_threshold_dbfs >= 0:
            raise ValueError("silence_threshold_dbfs must be negative.")
        if imbalance_ratio_threshold <= 1:
            raise ValueError("imbalance_ratio_threshold must be > 1.")
        if min_samples_per_class < 1:
            raise ValueError("min_samples_per_class must be >= 1.")

        self.min_duration_seconds = min_duration_seconds
        self.max_duration_seconds = max_duration_seconds
        self.silence_threshold_dbfs = silence_threshold_dbfs
        self.imbalance_ratio_threshold = float(imbalance_ratio_threshold)
        self.min_samples_per_class = int(min_samples_per_class)
        self.compute_hash = bool(compute_hash)
        self.analyze_signal = bool(analyze_signal)
        self.max_signal_seconds = max_signal_seconds

    def config(self):
        return {
            "min_duration_seconds": self.min_duration_seconds,
            "max_duration_seconds": self.max_duration_seconds,
            "silence_threshold_dbfs": self.silence_threshold_dbfs,
            "imbalance_ratio_threshold": self.imbalance_ratio_threshold,
            "min_samples_per_class": self.min_samples_per_class,
            "compute_hash": self.compute_hash,
            "analyze_signal": self.analyze_signal,
            "max_signal_seconds": self.max_signal_seconds,
        }

    # ------------------------------------------------------------------
    def _inspect_rows(self, dataset):
        frame = dataset.dataframe
        label_column = dataset.label_column
        split_column = dataset.split_column
        records = []
        for position, row in frame.iterrows():
            audio_path = row.get("audio_path")
            if audio_path is None or (
                isinstance(audio_path, float) and math.isnan(audio_path)
            ):
                record = empty_audio_record(None)
                record["status"] = STATUS_MISSING
                record["error"] = "Manifest row has an empty path."
            else:
                record = inspect_audio_file(
                    audio_path,
                    compute_hash=self.compute_hash,
                    analyze_signal=self.analyze_signal,
                    max_signal_seconds=self.max_signal_seconds,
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
        duration = record["duration_seconds"]
        if (
            duration is not None
            and self.min_duration_seconds is not None
            and duration < self.min_duration_seconds
        ):
            record["flags"].append("too_short")
        if (
            duration is not None
            and self.max_duration_seconds is not None
            and duration > self.max_duration_seconds
        ):
            record["flags"].append("too_long")
        peak = record.get("peak_amplitude")
        if peak is not None and self.silence_threshold_dbfs is not None:
            if peak <= 10 ** (self.silence_threshold_dbfs / 20.0):
                record["flags"].append("silent")

    # ------------------------------------------------------------------
    @staticmethod
    def _duplicates(records):
        groups = defaultdict(list)
        for record in records:
            if record["sha256"] and record["status"] not in ("missing",):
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

    # ------------------------------------------------------------------
    def profile(self, dataset):
        if not isinstance(dataset, AudioDataset):
            raise TypeError("dataset must be an AudioDataset.")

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
                    "audio_path": record["audio_path"],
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

        per_label = defaultdict(list)
        for record in ok_records:
            if record["label"] is not None:
                per_label[record["label"]].append(record["duration_seconds"])

        sample_rates = _counter_dict(r["sample_rate"] for r in ok_records)
        channels = _counter_dict(r["channels"] for r in ok_records)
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
            "report_version": "7.1",
            "source": {
                "source_kind": dataset.source_kind,
                "source_path": dataset.source_path,
                "root_dir": dataset.root_dir,
                "label_column": dataset.label_column,
                "split_column": dataset.split_column,
                "ignored_non_audio_files": int(dataset.ignored_files),
            },
            "config": self.config(),
            "backends": available_audio_backends(),
            "summary": {
                "total_entries": int(len(records)),
                "ok_files": int(len(ok_records)),
                "usable_files": int(len(usable)),
                "problem_files": int(len(records) - len(ok_records)),
                "quarantine_candidates": int(len(candidates)),
                "total_duration_seconds": _to_float(sum(
                    r["duration_seconds"] or 0.0 for r in ok_records
                )),
            },
            "status_counts": status_counts,
            "flag_counts": dict(sorted(flag_counts.items())),
            "metadata": {
                "sample_rates": sample_rates,
                "channels": channels,
                "bit_depths": _counter_dict(
                    r["bit_depth"] for r in ok_records
                ),
                "containers": _counter_dict(
                    r["container"] for r in ok_records
                ),
                "extensions": _counter_dict(
                    r["extension"] for r in records
                ),
                "mixed_sample_rates": len(sample_rates) > 1,
                "mixed_channels": len(channels) > 1,
            },
            "duration": {
                "overall": duration_summary(
                    r["duration_seconds"] for r in ok_records
                ),
                "per_label": {
                    label: duration_summary(values)
                    for label, values in sorted(per_label.items())
                },
            },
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
        if summary["usable_files"] == 0:
            blocking.append("No usable audio files.")
        if report["status_counts"].get(STATUS_DEPENDENCY):
            warnings.append(
                f"{report['status_counts'][STATUS_DEPENDENCY]} file(s) could "
                "not be inspected: optional audio backend missing."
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
        if report["metadata"]["mixed_sample_rates"]:
            warnings.append("Mixed sample rates: resampling will be needed.")
        if report["metadata"]["mixed_channels"]:
            warnings.append("Mixed channel counts: mono/stereo conversion.")
        if blocking:
            status = "not_ready"
        elif warnings:
            status = "needs_review"
        else:
            status = "ready"
        return {"status": status, "blocking": blocking, "warnings": warnings}


def profile_audio_dataset(source, profiler=None, **loader_kwargs):
    """Load (if needed) and profile an audio dataset."""
    if isinstance(source, AudioDataset):
        if loader_kwargs:
            raise ValueError(
                "loader keyword arguments are not allowed with an "
                "AudioDataset."
            )
        dataset = source
    else:
        dataset = load_audio_dataset(source, **loader_kwargs)
    return (profiler or AudioProfiler()).profile(dataset)


def select_usable_records(report):
    """Records with status ok and no quarantine reason."""
    return [
        record for record in report["files"]
        if record["status"] == STATUS_OK and not record["quarantine_reasons"]
    ]


_FILE_CSV_COLUMNS = (
    "row", "relative_path", "label", "split", "status", "error", "flags",
    "quarantine_reasons", "container", "codec", "backend", "sample_rate",
    "channels", "bit_depth", "num_frames", "duration_seconds",
    "size_bytes", "sha256", "peak_dbfs", "rms_dbfs", "audio_path",
)


def _csv_value(value):
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    if value is None:
        return ""
    return value


def save_audio_profile(report, output_dir):
    """Write audio_profile.json, audio_files.csv, and quarantine CSV."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "audio_profile.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    files_path = output / "audio_files.csv"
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
                         "sha256", "audio_path"])
        for item in report["quarantine_candidates"]:
            writer.writerow([
                _csv_value(item["row"]), _csv_value(item["relative_path"]),
                _csv_value(item["label"]), _csv_value(item["split"]),
                _csv_value(item["reasons"]), _csv_value(item["sha256"]),
                _csv_value(item["audio_path"]),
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


def quarantine_audio_files(report, output_dir, reasons=None):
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
        source = Path(item["audio_path"]) if item["audio_path"] else None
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
            "original_path": item["audio_path"],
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


def format_audio_profile_summary(report):
    summary = report["summary"]
    labels = report["labels"]
    duration = report["duration"]["overall"]
    lines = [
        "Audio dataset profile (Phase 7.1)",
        f"  source        : {report['source']['source_kind']} "
        f"{report['source']['source_path']}",
        f"  files         : {summary['total_entries']} total, "
        f"{summary['ok_files']} ok, {summary['usable_files']} usable",
        f"  status        : {report['status_counts']}",
        f"  sample rates  : {report['metadata']['sample_rates']}",
        f"  channels      : {report['metadata']['channels']}",
        f"  duration (s)  : total={duration['total']} min={duration['min']} "
        f"max={duration['max']} mean={duration['mean']}",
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
        description="Profile an audio dataset (read-only, Phase 7.1)."
    )
    parser.add_argument("source", help="Audio folder or CSV manifest.")
    parser.add_argument("--output", required=True,
                        help="Folder for profile JSON/CSV output.")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--min-duration", type=float, default=0.1)
    parser.add_argument("--max-duration", type=float, default=None)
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
            "audio_root": args.audio_root,
        }
    profiler = AudioProfiler(
        min_duration_seconds=args.min_duration,
        max_duration_seconds=args.max_duration,
    )
    report = profile_audio_dataset(source, profiler=profiler, **loader_kwargs)
    paths = save_audio_profile(report, args.output)
    print(format_audio_profile_summary(report))
    print(f"Saved: {paths['profile_json']}")
    if args.quarantine_dir:
        result = quarantine_audio_files(report, args.quarantine_dir)
        print(
            f"Quarantine: {result['copied']} file(s) copied to "
            f"{result['quarantine_dir']} (originals unchanged)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
