"""Phase 8.2 - Leakage-safe video frame extraction on top of ``VideoDataset``.

``prepare_video_frames`` turns a video dataset into a frame cache:

1. profile the dataset (Phase 8.1) and COPY problem files into a
   quarantine folder (never delete or modify originals);
2. map split names (``train``/``valid``/``test`` and aliases), drop test
   labels (they are never used or written);
3. split train/valid with a recorded seed, stratified by label when
   possible and grouped by SHA-256 so identical files never land on both
   sides (``split_audio_train_valid`` from Phase 7.2 is reused; it only
   needs row, label and sha256). A predefined ``valid`` split is kept;
4. "fit" on train only: ``num_frames="auto"`` is the largest of 8/16/32
   frames that every TRAIN clip provides (container metadata), and the
   per-channel mean/std of the sampled TRAIN frames is recorded for later
   phases. Valid and test never influence these values;
5. decode each clip with ``decode_clip`` (time-based sampling, rotation,
   resize), check black/frozen frames, and write one compressed ``.npz``
   per clip (``frames`` uint8 (N, H, W, 3), ``timestamps``,
   ``source_indices``, ``target_times``) into a new output folder;
6. write ``frames_manifest.csv``, ``split_manifest.csv``,
   ``quarantine_manifest.csv``, ``frames_state.json`` and a JSONL audit
   log, and verify that the original files were not modified.

CLI::

    python -m src.video.video_preprocessor DATA_DIR_OR_MANIFEST --output OUT
"""

import argparse
import csv
import json
import math
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_preprocessor import (
    SPLIT_ALIASES,
    TEST,
    TRAIN,
    VALID,
    AudioPreprocessingAuditLog,
    split_audio_train_valid,
)
from src.video.video_frames import (
    INSTALL_HINT,
    RESIZE_MODES,
    SAMPLING_MODES,
    VideoDecodeError,
    VideoDecoderMissingError,
    available_video_decoders,
    decode_clip,
)
from src.video.video_inspector import STATUS_DEPENDENCY, STATUS_OK
from src.video.video_loader import VideoDataset, load_video_dataset
from src.video.video_profiler import VideoProfiler


PHASE = "8.2"
DECODER_CHOICES = ("auto", "av", "cv2", "ffmpeg", "builtin")
AUTO_FRAME_CHOICES = (8, 16, 32)
DEFAULT_QUARANTINE_REASONS = (
    "missing",
    "empty",
    "corrupt",
    "unsupported_format",
    "no_video_stream",
    "too_short",
    "too_few_frames",
    "truncated_data",
    "cross_label_duplicate",
)
OPTIONAL_QUARANTINE_REASONS = ("exact_duplicate", "too_long",
                               "low_resolution", "low_fps")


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


@dataclass
class VideoFrameConfig:
    num_frames: object = "auto"
    sampling: str = "uniform"
    frame_size: object = 224
    resize_mode: str = "letterbox"
    decoder: str = "auto"
    black_threshold: float = 8.0
    frozen_threshold: float = 0.5
    quarantine_black: bool = True
    quarantine_frozen: bool = False
    compress: bool = True

    def __post_init__(self):
        frames = self.num_frames
        if not (frames == "auto" or (
            isinstance(frames, int) and not isinstance(frames, bool)
            and 1 <= frames <= 512
        )):
            raise ValueError("num_frames must be 'auto' or an int in 1..512.")
        if self.sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}.")
        if self.resize_mode not in RESIZE_MODES:
            raise ValueError(f"resize_mode must be one of {RESIZE_MODES}.")
        size = self.frame_size
        if self.resize_mode != "none":
            if isinstance(size, (list, tuple)):
                if len(size) != 2 or any(
                    isinstance(v, bool) or not isinstance(v, int) or v < 8
                    for v in size
                ):
                    raise ValueError(
                        "frame_size must be an int >= 8 or (height, width).")
                self.frame_size = [int(size[0]), int(size[1])]
            elif isinstance(size, bool) or not isinstance(size, int) or (
                    size < 8):
                raise ValueError(
                    "frame_size must be an int >= 8 or (height, width).")
        if self.decoder not in DECODER_CHOICES:
            raise ValueError(f"decoder must be one of {DECODER_CHOICES}.")
        if self.black_threshold < 0 or self.frozen_threshold < 0:
            raise ValueError("thresholds must be >= 0.")

    def to_dict(self):
        return _json_safe(asdict(self))


class VideoPreprocessingAuditLog(AudioPreprocessingAuditLog):
    """Append-only record of every frame-extraction decision."""


def resolve_num_frames(config, train_records):
    """``num_frames`` for this run, decided from TRAIN metadata only."""
    if config.num_frames != "auto":
        return int(config.num_frames), "configured"
    counts = [r.get("num_frames") for r in train_records
              if r.get("num_frames")]
    if not counts:
        return 16, "default_no_frame_counts"
    minimum = int(min(counts))
    for choice in sorted(AUTO_FRAME_CHOICES, reverse=True):
        if minimum >= choice:
            return choice, f"auto_min_train_frames_{minimum}"
    return max(1, minimum), f"auto_min_train_frames_{minimum}"


class _ChannelStats:
    """Streaming per-channel mean/std on [0, 1] pixel values."""

    def __init__(self):
        self.count = 0
        self.total = np.zeros(3, dtype=np.float64)
        self.squares = np.zeros(3, dtype=np.float64)
        self.clips = 0

    def update(self, frames):
        values = frames.reshape(-1, 3).astype(np.float64) / 255.0
        self.count += values.shape[0]
        self.total += values.sum(axis=0)
        self.squares += (values ** 2).sum(axis=0)
        self.clips += 1

    def result(self):
        if not self.count:
            return None
        mean = self.total / self.count
        variance = np.maximum(self.squares / self.count - mean ** 2, 0.0)
        return {
            "mean_rgb": [float(v) for v in mean],
            "std_rgb": [float(v) for v in np.sqrt(variance)],
            "train_clips": int(self.clips),
            "pixels": int(self.count),
        }


@dataclass(frozen=True)
class PreparedVideoFrames:
    output_dir: str
    frames: pd.DataFrame
    split_manifest: pd.DataFrame
    quarantine: pd.DataFrame
    split: dict
    state: dict
    audit_log: VideoPreprocessingAuditLog
    originals_unchanged: bool
    paths: dict
    warnings: list = field(default_factory=list)


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _fingerprint(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(text, fallback="file"):
    cleaned = _SAFE.sub("_", str(text)).strip("._")
    return cleaned[:80] or fallback


def _canonical_split(value):
    if value is None:
        return None
    return SPLIT_ALIASES.get(str(value).strip().casefold())


def _distribution(values):
    counts = {}
    for value in values:
        if value is not None:
            counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _copy_to_quarantine(record, quarantine_dir, reasons):
    files_dir = Path(quarantine_dir) / "files"
    source = Path(record["video_path"]) if record.get("video_path") else None
    relative = record.get("relative_path") or f"row_{record['row']}"
    destination = files_dir / relative
    if not _is_inside(destination, files_dir):
        destination = files_dir / "_external" / Path(relative).name
    copied = False
    note = ""
    if source is not None and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            note = "already present"
        else:
            shutil.copy2(source, destination)
        copied = True
    else:
        note = "source file missing; nothing copied"
    return {
        "row": record["row"],
        "relative_path": record.get("relative_path"),
        "original_path": record.get("video_path"),
        "quarantine_path": str(destination) if copied else "",
        "split": record.get("_split") or record.get("split"),
        "reasons": ";".join(reasons),
        "sha256": record.get("sha256") or "",
        "copied": copied,
        "note": note,
    }


def _write_csv(path, rows, columns):
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ";".join(map(str, value))
                if isinstance(value, (list, tuple))
                else ("" if value is None else value)
                for key, value in ((c, row.get(c)) for c in columns)
            })
    return path


FRAME_COLUMNS = (
    "row", "split", "label", "relative_path", "frames_path", "num_frames",
    "height", "width", "decoder", "rotation", "duration_seconds",
    "original_height", "original_width", "sha256", "flags",
    "mean_brightness", "mean_motion", "group",
)
_QUARANTINE_COLUMNS = (
    "row", "relative_path", "original_path", "quarantine_path", "split",
    "reasons", "sha256", "copied", "note",
)
_SPLIT_COLUMNS = ("row", "relative_path", "split", "label", "sha256",
                  "group")


def prepare_video_frames(
    source,
    output_dir,
    config=None,
    valid_size=0.2,
    seed=42,
    stratify="auto",
    group_duplicates=True,
    respect_existing_split=True,
    quarantine_reasons=DEFAULT_QUARANTINE_REASONS,
    profiler=None,
    **loader_kwargs,
):
    """Profile, quarantine, split, and extract sampled frames per clip.

    ``source`` is a folder, a CSV manifest, or a ``VideoDataset``.
    ``output_dir`` must be new or empty and, for folder datasets, outside
    the dataset root. Original files are never modified or deleted.
    Labels of test rows are never used and are not written to outputs.

    When the dataset has groups (``group_from_folder`` or ``group_column``,
    see ``load_video_dataset``), all clips of a group go to one side of the
    train/valid split. A predefined split is kept, with a warning when a group
    is on both sides.
    """
    if config is None:
        config = VideoFrameConfig()
    if not isinstance(config, VideoFrameConfig):
        raise TypeError("config must be a VideoFrameConfig.")
    if isinstance(source, VideoDataset):
        if loader_kwargs:
            raise ValueError("loader kwargs are not allowed with a dataset.")
        dataset = source
    else:
        dataset = load_video_dataset(source, **loader_kwargs)

    output = Path(output_dir).resolve()
    root = Path(dataset.root_dir).resolve()
    if output == root or (
        dataset.source_kind == "folder" and _is_inside(output, root)
    ):
        raise ValueError(
            f"output_dir must be outside the dataset root ({root})."
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output_dir is not empty: {output}. Choose a new folder; "
            "existing outputs are never overwritten."
        )
    allowed = set(DEFAULT_QUARANTINE_REASONS) | set(
        OPTIONAL_QUARANTINE_REASONS)
    unknown = set(quarantine_reasons) - allowed
    if unknown:
        raise ValueError(f"Unknown quarantine reasons: {sorted(unknown)}")
    selected_reasons = set(quarantine_reasons)

    audit = VideoPreprocessingAuditLog()
    notes = []
    decoders = available_video_decoders()
    report = (profiler or VideoProfiler()).profile(dataset)
    records = report["files"]
    group_column = dataset.group_column
    groups = ([None] * len(dataset.dataframe) if group_column is None
              else dataset.dataframe[group_column].tolist())
    for record in records:
        value = groups[int(record["row"])]
        text = "" if value is None or pd.isna(value) else str(value).strip()
        record["group"] = text or None
    group_hint = next((i["detail"] for i in dataset.issues
                       if i["issue"] == "possible_groups_ignored"), None)
    before = {
        r["video_path"]: _fingerprint(r["video_path"])
        for r in records if r.get("video_path")
    }
    audit.record("profile", "dataset_profiled", details={
        "files": len(records),
        "status_counts": report["status_counts"],
        "readiness": report["readiness"]["status"],
        "decoders": decoders,
    })

    output.mkdir(parents=True, exist_ok=True)
    quarantine_dir = output / "quarantine"
    quarantine_rows = []

    def quarantine(record, reasons, step):
        row = _copy_to_quarantine(record, quarantine_dir, reasons)
        quarantine_rows.append(row)
        audit.record(step, "file_quarantined", split=record.get("_split"),
                     row=record["row"],
                     relative_path=record.get("relative_path"),
                     reason=";".join(reasons),
                     details={"copied": row["copied"]})

    # 1. canonical splits; test labels are dropped here and never used.
    test_labels_ignored = 0
    for record in records:
        canonical = _canonical_split(record.get("split"))
        if record.get("split") is not None and canonical is None:
            notes.append(f"unknown_split_value: {record['split']}")
        record["_split"] = canonical
        if canonical == TEST and record.get("label") is not None:
            record["label"] = None
            test_labels_ignored += 1
    if test_labels_ignored:
        audit.record("labels", "test_labels_ignored", split=TEST,
                     details={"rows": test_labels_ignored})

    # 2. quarantine from the profile (copy only).
    labeled_dataset = dataset.label_column is not None
    usable = []
    for record in records:
        reasons = [r for r in record.get("quarantine_reasons", [])
                   if r in selected_reasons]
        for flag in record.get("flags", []):
            if flag in selected_reasons and flag not in reasons:
                reasons.append(flag)
        if record["status"] != STATUS_OK and record["status"] not in reasons:
            reasons.append(record["status"])
        if (
            labeled_dataset and record["_split"] != TEST
            and record.get("label") is None
        ):
            reasons.append("missing_label")
        if reasons:
            quarantine(record, reasons, "quarantine")
        else:
            usable.append(record)
    if any(r["status"] == STATUS_DEPENDENCY for r in records):
        notes.append("some files need an optional backend: " + INSTALL_HINT)

    # 3. split.
    test_records = [r for r in usable if r["_split"] == TEST]
    pool = [r for r in usable if r["_split"] != TEST]
    predefined_valid = [r for r in pool if r["_split"] == VALID]
    if not pool:
        raise ValueError("No usable train/valid videos after quarantine.")
    if respect_existing_split and predefined_valid:
        train_records = [r for r in pool if r["_split"] != VALID]
        valid_records = predefined_valid
        train_hashes = {r["sha256"] for r in train_records if r["sha256"]}
        crossing = sum(
            1 for h in {r["sha256"] for r in valid_records if r["sha256"]}
            if h in train_hashes
        )
        crossing_groups = sorted(
            {r["group"] for r in train_records if r["group"]}
            & {r["group"] for r in valid_records if r["group"]})
        split_info = {
            "seed": int(seed),
            "strategy": "predefined",
            "stratified": False,
            "grouped": False,
            "train_rows": len(train_records),
            "valid_rows": len(valid_records),
            "groups_crossing_splits": int(crossing),
            "class_distribution": {
                TRAIN: _distribution(r["label"] for r in train_records),
                VALID: _distribution(r["label"] for r in valid_records),
            },
            "warnings": (
                ["duplicate_files_cross_predefined_splits"]
                if crossing else []
            ) + (
                [f"groups_cross_predefined_splits: {len(crossing_groups)}"]
                if crossing_groups else []
            ),
        }
    else:
        result = split_audio_train_valid(
            pool, valid_size=valid_size, seed=seed, stratify=stratify,
            group_duplicates=group_duplicates,
            group_key="group" if group_column is not None else None,
        )
        valid_set = set(result.valid_rows)
        train_records = [r for r in pool if r["row"] not in valid_set]
        valid_records = [r for r in pool if r["row"] in valid_set]
        split_info = result.to_dict()
        if group_hint:
            split_info["warnings"].append(
                "possible_groups_ignored: " + group_hint)
    if not train_records:
        raise ValueError("Training split is empty after quarantine.")
    test_hashes = {r["sha256"] for r in test_records if r["sha256"]}
    leaking = {
        r["sha256"] for r in train_records + valid_records
        if r["sha256"] in test_hashes
    }
    if leaking:
        split_info["warnings"].append(
            f"duplicate_files_shared_with_test: {len(leaking)}"
        )
    split_info["test_rows"] = len(test_records)
    split_info["group_column"] = group_column
    if group_column is not None:
        named = {name: {r["group"] for r in part if r["group"]}
                 for name, part in ((TRAIN, train_records),
                                    (VALID, valid_records),
                                    (TEST, test_records))}
        split_info["groups"] = {name: len(v) for name, v in named.items()}
        # None: the test clips have no group names, so it cannot be known
        split_info["test_groups_seen_in_train_valid"] = (
            len(named[TEST] & (named[TRAIN] | named[VALID]))
            if named[TEST] else None)
    for record in train_records:
        record["_split"] = TRAIN
    for record in valid_records:
        record["_split"] = VALID
    audit.record("split", "train_valid_split", details=split_info)
    notes.extend(split_info["warnings"])

    # 4. "fit" on train metadata only.
    num_frames, num_frames_source = resolve_num_frames(config, train_records)
    audit.record("fit", "num_frames_resolved", split=TRAIN, details={
        "num_frames": num_frames, "source": num_frames_source,
    })

    # 5. decode and write frames.
    frames_dir = output / "frames"
    frame_rows = []
    stats = _ChannelStats()
    decoder_missing = 0
    saver = np.savez_compressed if config.compress else np.savez
    for split_name, split_records in (
        (TRAIN, train_records), (VALID, valid_records), (TEST, test_records)
    ):
        for record in split_records:
            try:
                clip = decode_clip(
                    record["video_path"],
                    num_frames=num_frames,
                    sampling=config.sampling,
                    size=config.frame_size,
                    resize_mode=config.resize_mode,
                    decoder=config.decoder,
                    record=record,
                    black_threshold=config.black_threshold,
                    frozen_threshold=config.frozen_threshold,
                )
            except VideoDecoderMissingError as exc:
                decoder_missing += 1
                quarantine(record, ["decoder_missing"], "decode")
                audit.record("decode", "decoder_missing", split=split_name,
                             row=record["row"], reason=str(exc)[:300])
                continue
            except VideoDecodeError as exc:
                quarantine(record, ["decode_failed"], "decode")
                audit.record("decode", "decode_failed", split=split_name,
                             row=record["row"], reason=str(exc)[:300])
                continue
            reasons = []
            if config.quarantine_black and "black_video" in clip.flags:
                reasons.append("black_video")
            if config.quarantine_frozen and "frozen_video" in clip.flags:
                reasons.append("frozen_video")
            if reasons:
                quarantine(record, reasons, "quality")
                continue
            label = record.get("label") if split_name != TEST else None
            folder = frames_dir / split_name
            if label is not None:
                folder = folder / _safe_name(label, "label")
            folder.mkdir(parents=True, exist_ok=True)
            stem = _safe_name(Path(record.get("relative_path") or "").stem)
            target = folder / f"{int(record['row']):06d}_{stem}.npz"
            saver(
                target,
                frames=clip.frames,
                timestamps=np.asarray(clip.timestamps, dtype=np.float64),
                source_indices=np.asarray(clip.source_indices,
                                          dtype=np.int64),
                target_times=np.asarray(clip.target_times, dtype=np.float64),
            )
            if split_name == TRAIN:
                stats.update(clip.frames)
            frame_rows.append({
                "row": record["row"],
                "split": split_name,
                "label": label,
                "relative_path": record.get("relative_path"),
                "frames_path": target.relative_to(output).as_posix(),
                "num_frames": int(clip.frames.shape[0]),
                "height": int(clip.frames.shape[1]),
                "width": int(clip.frames.shape[2]),
                "decoder": clip.decoder,
                "rotation": clip.rotation,
                "duration_seconds": clip.duration_seconds,
                "original_height": clip.original_size[0],
                "original_width": clip.original_size[1],
                "sha256": record.get("sha256"),
                "flags": clip.flags,
                "mean_brightness": round(clip.stats["mean_brightness"], 4),
                "mean_motion": None if clip.stats["mean_motion"] is None
                else round(clip.stats["mean_motion"], 4),
                "group": record.get("group"),
            })
            audit.record("decode", "clip_extracted", split=split_name,
                         row=record["row"],
                         relative_path=record.get("relative_path"),
                         details={"decoder": clip.decoder,
                                  "flags": clip.flags,
                                  "source_indices": clip.source_indices})
    if decoder_missing:
        notes.append(
            f"{decoder_missing} file(s) need a video decoder: " + INSTALL_HINT)
    if not any(row["split"] == TRAIN for row in frame_rows):
        hint = (" " + INSTALL_HINT) if decoder_missing else ""
        raise ValueError(
            "No training clip could be extracted. See "
            f"{quarantine_dir} and the audit log." + hint)

    # 6. integrity check and outputs.
    after = {path: _fingerprint(path) for path in before}
    unchanged = before == after
    audit.record("integrity", "originals_checked",
                 details={"files": len(before), "unchanged": unchanged})
    if not unchanged:
        notes.append("original_files_changed_during_preprocessing")

    split_rows = []
    for record in train_records + valid_records + test_records:
        split_rows.append({
            "row": record["row"],
            "relative_path": record.get("relative_path"),
            "split": record["_split"],
            "label": record.get("label") if record["_split"] != TEST
            else None,
            "sha256": record.get("sha256"),
            "group": record.get("group"),
        })
    paths = {
        "frames_manifest": str(_write_csv(
            output / "frames_manifest.csv", frame_rows, FRAME_COLUMNS)),
        "split_manifest": str(_write_csv(
            output / "split_manifest.csv", split_rows, _SPLIT_COLUMNS)),
        "quarantine_manifest": str(_write_csv(
            output / "quarantine_manifest.csv", quarantine_rows,
            _QUARANTINE_COLUMNS)),
    }
    channel_stats = stats.result()
    state = {
        "phase": PHASE,
        "source": report["source"],
        "seed": int(seed),
        "valid_size": float(valid_size),
        "config": config.to_dict(),
        "num_frames": int(num_frames),
        "num_frames_source": num_frames_source,
        "frame_shape": None if not frame_rows else [
            frame_rows[0]["num_frames"], frame_rows[0]["height"],
            frame_rows[0]["width"], 3,
        ],
        "train_channel_stats": channel_stats,
        "decoders_available": decoders,
        "decoders_used": _distribution(r["decoder"] for r in frame_rows),
        "split": split_info,
        "quarantine_reasons_applied": sorted(selected_reasons),
        "counts": {
            "input_files": len(records),
            "quarantined": len(quarantine_rows),
            "train_clips": sum(1 for r in frame_rows if r["split"] == TRAIN),
            "valid_clips": sum(1 for r in frame_rows if r["split"] == VALID),
            "test_clips": sum(1 for r in frame_rows if r["split"] == TEST),
            "decoder_missing": decoder_missing,
        },
        "test_labels_ignored": test_labels_ignored,
        "originals_unchanged": unchanged,
        "warnings": notes,
    }
    state_path = output / "frames_state.json"
    state_path.write_text(json.dumps(_json_safe(state), indent=2),
                          encoding="utf-8")
    paths["state_json"] = str(state_path)
    audit.record("output", "artifacts_written", details=paths)
    paths["audit_log"] = str(audit.write_jsonl(output / "audit_log.jsonl"))

    return PreparedVideoFrames(
        output_dir=str(output),
        frames=pd.DataFrame(frame_rows, columns=FRAME_COLUMNS),
        split_manifest=pd.DataFrame(split_rows, columns=_SPLIT_COLUMNS),
        quarantine=pd.DataFrame(quarantine_rows, columns=_QUARANTINE_COLUMNS),
        split=split_info,
        state=_json_safe(state),
        audit_log=audit,
        originals_unchanged=unchanged,
        paths=paths,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Reading the cache (for Phase 8.3 onward)
# ---------------------------------------------------------------------------

def load_frame_manifest(output_dir):
    """Read ``frames_manifest.csv`` and ``frames_state.json`` of a run."""
    output = Path(output_dir)
    manifest = output / "frames_manifest.csv"
    state_path = output / "frames_state.json"
    if not manifest.is_file() or not state_path.is_file():
        raise FileNotFoundError(
            f"{output} is not a Phase 8.2 output (frames_manifest.csv / "
            "frames_state.json missing).")
    frame = pd.read_csv(manifest, dtype={"label": str, "split": str, "group": str},
                        keep_default_na=False, na_values=[""])
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return frame, state


def load_clip_frames(output_dir, frames_path):
    """Load one cached clip: dict with frames (uint8) and timestamps."""
    output = Path(output_dir).resolve()
    target = (output / frames_path).resolve()
    if not _is_inside(target, output):
        raise ValueError("frames_path must stay inside output_dir.")
    with np.load(target, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def format_frames_summary(result):
    state = result.state
    counts = state["counts"]
    lines = [
        "Video frame extraction (Phase 8.2)",
        f"  output        : {result.output_dir}",
        f"  frames/clip   : {state['num_frames']} "
        f"({state['num_frames_source']}), shape {state['frame_shape']}",
        f"  decoders      : available {state['decoders_available']}, "
        f"used {state['decoders_used']}",
        f"  clips         : train={counts['train_clips']} "
        f"valid={counts['valid_clips']} test={counts['test_clips']}",
        f"  quarantined   : {counts['quarantined']} "
        f"(decoder missing: {counts['decoder_missing']})",
        f"  split         : {state['split'].get('strategy')} "
        f"seed={state['seed']}"
        + (f", groups {state['split']['groups']}"
           if state["split"].get("groups") else ""),
        f"  originals     : unchanged={state['originals_unchanged']}",
    ]
    for warning in state["warnings"]:
        lines.append(f"    warning: {warning}")
    return "\n".join(lines)


def _frames_arg(value):
    if value == "auto":
        return value
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract sampled frames from a video dataset "
                    "(Phase 8.2, originals are never modified)."
    )
    parser.add_argument("source", help="Video folder or CSV manifest.")
    parser.add_argument("--output", required=True,
                        help="New or empty output folder.")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--video-root", default=None)
    parser.add_argument("--group-column", default=None,
                        help="CSV manifest column (e.g. subject) whose clips "
                             "must stay in one split.")
    parser.add_argument("--group-from-folder", action="store_true",
                        help="Folder dataset class/subject/clip: keep every "
                             "subject folder in one split.")
    parser.add_argument("--num-frames", type=_frames_arg, default="auto")
    parser.add_argument("--sampling", choices=SAMPLING_MODES,
                        default="uniform")
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=RESIZE_MODES,
                        default="letterbox")
    parser.add_argument("--decoder", choices=DECODER_CHOICES,
                        default="auto")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-frames", type=int, default=8,
                        help="Profiler threshold for too_few_frames.")
    parser.add_argument("--keep-black", action="store_true",
                        help="Do not quarantine all-black clips.")
    parser.add_argument("--quarantine-frozen", action="store_true")
    parser.add_argument("--quarantine-exact-duplicates",
                        action="store_true")
    args = parser.parse_args(argv)

    source = Path(args.source)
    loader_kwargs = {"group_column": args.group_column,
                     "group_from_folder": args.group_from_folder}
    if source.is_file():
        loader_kwargs |= {
            "path_column": args.path_column,
            "label_column": args.label_column,
            "split_column": args.split_column,
            "video_root": args.video_root,
        }
    config = VideoFrameConfig(
        num_frames=args.num_frames,
        sampling=args.sampling,
        frame_size=args.frame_size,
        resize_mode=args.resize_mode,
        decoder=args.decoder,
        quarantine_black=not args.keep_black,
        quarantine_frozen=args.quarantine_frozen,
    )
    reasons = list(DEFAULT_QUARANTINE_REASONS)
    if args.quarantine_exact_duplicates:
        reasons.append("exact_duplicate")
    result = prepare_video_frames(
        source, args.output, config=config, valid_size=args.valid_size,
        seed=args.seed, quarantine_reasons=reasons,
        profiler=VideoProfiler(min_frames=args.min_frames),
        **loader_kwargs,
    )
    print(format_frames_summary(result))
    print(f"Saved: {result.paths['frames_manifest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
