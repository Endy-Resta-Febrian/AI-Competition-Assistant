"""Phase 9.2 - Multimodal preprocessing and modality alignment.

Two entry points:

* ``align_modality_tables`` joins separate per-modality tables (for
  example ``images.csv``, ``audio.csv``, ``texts.csv``, ``meta.csv``) on a
  sample id into one manifest that the Phase 9.1 loader reads. Ids can be
  normalised (strip, case-fold, file stem); ids missing from a source,
  duplicate ids, label/split conflicts, and normalisation collisions are
  reported.
* ``prepare_multimodal_dataset`` profiles a dataset with Phase 9.1, applies
  a missing-modality policy per modality (``drop``, ``mask``, ``impute``),
  makes a leakage-safe train/valid split (samples that share any file or
  normalised text stay together), fits every statistic on TRAIN samples
  only, and preprocesses each modality with the existing components:

  - text: Stage 6 ``clean_text`` (``TextCleaningConfig``);
  - image: Pillow decode + Stage 8 ``resize_frame``;
  - audio: Stage 7 ``AudioPreprocessor`` (fit on TRAIN files only);
  - video: Stage 8 ``decode_clip`` (optional decoders stay lazy);
  - tabular: train median / most-frequent imputation, train mean/std and
    category lists recorded (not applied).

  When a sample has both an audio and a video column, audio windows are
  cut around every sampled video frame time (temporal sync), and duration
  mismatches are flagged.

Outputs go to a NEW folder: ``samples.csv``, ``arrays/<sample>.npz``,
``dropped.csv``, ``split_manifest.csv``, ``preprocess_state.json``,
``audit_log.jsonl``, the Phase 9.1 profile, and quarantine copies.
Original files are only read; the run checks that their size and
modification time did not change.

CLI::

    python -m src.multimodal.multimodal_preprocessor SOURCE --output OUT
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_preprocessor import (
    AudioDecodeError,
    AudioDependencyError,
    AudioPreprocessingConfig,
    AudioPreprocessor,
    decode_audio,
    resample_audio,
    to_mono,
)
from src.media_common.splitting import PreprocessingAuditLog, split_train_valid
from src.multimodal.multimodal_loader import (
    MODALITIES,
    MODALITY_AUDIO,
    MODALITY_IMAGE,
    MODALITY_TABULAR,
    MODALITY_TEXT,
    MODALITY_VIDEO,
    MultimodalDataset,
    load_multimodal_dataset,
)
from src.multimodal.multimodal_profiler import (
    MultimodalProfiler,
    quarantine_multimodal_samples,
    save_multimodal_profile,
)
from src.nlp.text_preprocessor import TextCleaningConfig, clean_text
from src.video.video_frames import (
    RESIZE_MODES,
    VideoDecodeError,
    VideoDecoderMissingError,
    decode_clip,
    resize_frame,
)

TRAIN = "train"
VALID = "valid"
TEST = "test"
SPLIT_ALIASES = {
    "train": TRAIN, "training": TRAIN,
    "val": VALID, "valid": VALID, "validation": VALID, "dev": VALID,
    "test": TEST, "testing": TEST,
}

MISSING_POLICIES = ("drop", "mask", "impute")
DEFAULT_MISSING_POLICY = {
    MODALITY_TEXT: "impute",
    MODALITY_IMAGE: "mask",
    MODALITY_AUDIO: "mask",
    MODALITY_VIDEO: "mask",
    MODALITY_TABULAR: "impute",
}
BROKEN_ASSET_POLICIES = ("quarantine", "as_missing")
ID_NORMALIZATIONS = ("none", "strip", "casefold", "stem")
JOIN_MODES = ("outer", "inner")
AV_MISMATCH_POLICIES = ("flag", "drop")
UNSEEN_CATEGORY = "__unseen__"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class MultimodalPreprocessingError(ValueError):
    """Raised for invalid inputs or an impossible preprocessing run."""


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _is_blank(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(value, str) and not value.strip()


def _safe_name(text, fallback="sample"):
    cleaned = _SAFE.sub("_", str(text)).strip("._")
    return cleaned[:80] or fallback


def _canonical_split(value):
    if _is_blank(value):
        return None
    return SPLIT_ALIASES.get(str(value).strip().casefold())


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


# ---------------------------------------------------------------------------
# Sample-id alignment of separate per-modality tables
# ---------------------------------------------------------------------------

def normalize_sample_id(value, mode="strip"):
    """Normalise one id. ``stem`` drops folders and the file extension."""
    if mode not in ID_NORMALIZATIONS:
        raise ValueError(f"mode must be one of {ID_NORMALIZATIONS}.")
    if _is_blank(value):
        return None
    text = str(value)
    if mode == "none":
        return text
    text = text.strip()
    if mode == "casefold":
        return text.casefold()
    if mode == "stem":
        name = text.replace("\\", "/").rsplit("/", 1)[-1]
        return Path(name).stem if "." in name else name
    return text


def _read_table(source, encoding="utf-8-sig"):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(8192)
    if not sample.strip():
        raise MultimodalPreprocessingError(f"Table is empty: {path}")
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return pd.read_csv(path, sep=delimiter, encoding=encoding, dtype=str,
                       keep_default_na=False, na_values=[""])


def align_modality_tables(
    sources,
    id_column="id",
    how="outer",
    id_normalization="strip",
    shared_columns=("label", "split"),
):
    """Join per-modality tables on a sample id.

    ``sources`` maps a source name to a CSV path or a DataFrame. The id
    column is ``id_column`` (a string for all sources, or a dict per
    source). ``how="outer"`` keeps every id (a missing source becomes a
    missing modality); ``"inner"`` keeps ids present in every source.
    Columns that exist in several sources are renamed
    ``<source>__<column>``, except ``shared_columns`` (label, split),
    which are merged and checked for conflicts.

    Returns ``(aligned_dataframe, report)``. The first column of the
    result is ``sample_id``; ``source_<name>`` columns say whether the id
    was found in each source. Nothing is written to disk.
    """
    if not isinstance(sources, dict) or len(sources) < 2:
        raise MultimodalPreprocessingError(
            "sources must be a dict with at least two tables.")
    if how not in JOIN_MODES:
        raise ValueError(f"how must be one of {JOIN_MODES}.")
    if id_normalization not in ID_NORMALIZATIONS:
        raise ValueError(
            f"id_normalization must be one of {ID_NORMALIZATIONS}.")
    shared = tuple(shared_columns or ())
    tables = {}
    report = {
        "how": how,
        "id_normalization": id_normalization,
        "sources": {},
        "renamed_columns": {},
        "conflicts": [],
    }
    column_owners = defaultdict(list)
    for name, source in sources.items():
        frame = _read_table(source)
        key = id_column[name] if isinstance(id_column, dict) else id_column
        if key not in frame.columns:
            raise MultimodalPreprocessingError(
                f"Id column '{key}' missing in source '{name}'. "
                f"Columns: {list(frame.columns)}")
        raw_ids = frame[key]
        ids = [normalize_sample_id(v, id_normalization) for v in raw_ids]
        collisions = defaultdict(set)
        for raw, normalised in zip(raw_ids, ids):
            if normalised is not None:
                collisions[normalised].add(str(raw))
        frame = frame.drop(columns=[key])
        frame.insert(0, "sample_id", ids)
        blank = int(frame["sample_id"].isna().sum())
        frame = frame[frame["sample_id"].notna()]
        duplicated = frame["sample_id"].duplicated(keep="first")
        report["sources"][name] = {
            "rows": int(len(raw_ids)),
            "blank_ids": blank,
            "duplicate_ids": sorted(
                frame.loc[duplicated, "sample_id"].unique().tolist()),
            "normalisation_collisions": {
                k: sorted(v) for k, v in collisions.items() if len(v) > 1},
        }
        frame = frame[~duplicated].set_index("sample_id")
        tables[name] = frame
        for column in frame.columns:
            column_owners[column].append(name)

    all_ids = [set(t.index) for t in tables.values()]
    if how == "inner":
        keep = set.intersection(*all_ids)
    else:
        keep = set.union(*all_ids)
    ordered_ids = []
    seen = set()
    for table in tables.values():
        for sample_id in table.index:
            if sample_id in keep and sample_id not in seen:
                seen.add(sample_id)
                ordered_ids.append(sample_id)
    result = pd.DataFrame({"sample_id": ordered_ids})
    for name, table in tables.items():
        result[f"source_{name}"] = result["sample_id"].isin(table.index)
        report["sources"][name]["ids"] = int(len(table.index))
        report["sources"][name]["ids_missing_here"] = int(
            (~result[f"source_{name}"]).sum())
    for column, owners in column_owners.items():
        if column in shared:
            continue
        for name in owners:
            target = column if len(owners) == 1 else f"{name}__{column}"
            if target != column:
                report["renamed_columns"][f"{name}.{column}"] = target
            if target in result.columns:
                raise MultimodalPreprocessingError(
                    f"Column name clash after alignment: {target}")
            result[target] = result["sample_id"].map(tables[name][column])
    for column in shared:
        owners = column_owners.get(column, [])
        if not owners:
            continue
        values = []
        for sample_id in result["sample_id"]:
            found = {}
            for name in owners:
                table = tables[name]
                if sample_id in table.index:
                    value = table.at[sample_id, column]
                    if not _is_blank(value):
                        found[name] = str(value).strip()
            distinct = sorted(set(found.values()))
            if len(distinct) > 1:
                report["conflicts"].append({
                    "sample_id": sample_id, "column": column,
                    "values": found})
            values.append(next(iter(found.values())) if found else None)
        result[column] = values
    report["aligned_samples"] = int(len(result))
    report["complete_samples"] = int(
        result[[f"source_{n}" for n in tables]].all(axis=1).sum())
    return result, report


def write_aligned_manifest(aligned, path):
    """Write an aligned table as a NEW CSV manifest for Phase 9.1."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(path, index=False, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _default_audio_config():
    return AudioPreprocessingConfig(
        target_sample_rate=16000, length_mode="fixed",
        target_duration_seconds=1.0)


@dataclass
class MultimodalPreprocessingConfig:
    missing_policy: dict = field(default_factory=dict)
    broken_asset_policy: str = "quarantine"
    required_modalities: tuple = ()
    min_modalities: int = 1
    valid_size: float = 0.2
    seed: int = 42
    stratify: object = "auto"
    make_valid_split: bool = True
    text_config: object = None
    text_placeholder: str = "[NO_TEXT]"
    image_size: object = 64
    image_resize_mode: str = "letterbox"
    audio_config: object = None
    video_num_frames: int = 8
    video_frame_size: object = 64
    video_resize_mode: str = "letterbox"
    video_decoder: str = "auto"
    av_sync: bool = True
    av_window_seconds: float = 0.5
    av_offset_seconds: float = 0.0
    av_offset_column: object = None
    av_tolerance_seconds: float = 0.5
    av_mismatch_policy: str = "flag"
    compress: bool = True

    def __post_init__(self):
        policy = dict(DEFAULT_MISSING_POLICY)
        for modality, value in dict(self.missing_policy or {}).items():
            if modality not in MODALITIES:
                raise ValueError(f"Unknown modality '{modality}'.")
            if value not in MISSING_POLICIES:
                raise ValueError(
                    f"missing_policy must be one of {MISSING_POLICIES}.")
            policy[modality] = value
        for modality in (MODALITY_IMAGE, MODALITY_AUDIO, MODALITY_VIDEO):
            if policy[modality] == "impute":
                raise ValueError(
                    f"'impute' is only defined for text and tabular; use "
                    f"'mask' or 'drop' for {modality}.")
        self.missing_policy = policy
        self.required_modalities = tuple(self.required_modalities or ())
        unknown = set(self.required_modalities) - set(MODALITIES)
        if unknown:
            raise ValueError(f"Unknown required modalities: {sorted(unknown)}")
        if self.broken_asset_policy not in BROKEN_ASSET_POLICIES:
            raise ValueError(
                f"broken_asset_policy must be one of {BROKEN_ASSET_POLICIES}.")
        if isinstance(self.min_modalities, bool) or self.min_modalities < 1:
            raise ValueError("min_modalities must be >= 1.")
        if isinstance(self.valid_size, bool) or not 0 < self.valid_size < 1:
            raise ValueError("valid_size must be between 0 and 1.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.stratify not in ("auto", True, False):
            raise ValueError("stratify must be 'auto', True, or False.")
        if self.text_config is None:
            self.text_config = TextCleaningConfig()
        if not isinstance(self.text_config, TextCleaningConfig):
            raise TypeError("text_config must be a TextCleaningConfig.")
        if self.audio_config is None:
            self.audio_config = _default_audio_config()
        if not isinstance(self.audio_config, AudioPreprocessingConfig):
            raise TypeError("audio_config must be an AudioPreprocessingConfig.")
        for name in ("image_resize_mode", "video_resize_mode"):
            if getattr(self, name) not in RESIZE_MODES[:-1]:
                raise ValueError(
                    f"{name} must be one of {RESIZE_MODES[:-1]} (all arrays "
                    "of one column need the same shape).")
        for name in ("image_size", "video_frame_size"):
            value = getattr(self, name)
            if isinstance(value, (list, tuple)):
                if len(value) != 2 or any(
                        isinstance(v, bool) or not isinstance(v, int) or v < 8
                        for v in value):
                    raise ValueError(f"{name} must be an int >= 8 or (h, w).")
                setattr(self, name, [int(value[0]), int(value[1])])
            elif isinstance(value, bool) or not isinstance(value, int) or (
                    value < 8):
                raise ValueError(f"{name} must be an int >= 8 or (h, w).")
        if isinstance(self.video_num_frames, bool) or not isinstance(
                self.video_num_frames, int) or not 1 <= self.video_num_frames <= 512:
            raise ValueError("video_num_frames must be an int in 1..512.")
        if self.av_window_seconds <= 0:
            raise ValueError("av_window_seconds must be positive.")
        if self.av_tolerance_seconds < 0:
            raise ValueError("av_tolerance_seconds must be >= 0.")
        if self.av_mismatch_policy not in AV_MISMATCH_POLICIES:
            raise ValueError(
                f"av_mismatch_policy must be one of {AV_MISMATCH_POLICIES}.")
        if not isinstance(self.text_placeholder, str):
            raise TypeError("text_placeholder must be a string.")

    def to_dict(self):
        data = asdict(self)
        data["text_config"] = self.text_config.to_dict()
        data["audio_config"] = self.audio_config.to_dict()
        return _json_safe(data)


@dataclass(frozen=True)
class PreparedMultimodalData:
    output_dir: str
    samples: pd.DataFrame
    dropped: pd.DataFrame
    split_manifest: pd.DataFrame
    state: dict
    audit_log: PreprocessingAuditLog
    originals_unchanged: bool
    paths: dict
    warnings: list


# ---------------------------------------------------------------------------
# Grouping and split
# ---------------------------------------------------------------------------

def _content_groups(report):
    """Union-find over samples that share any file or normalised text."""
    rows = [s["row"] for s in report["samples"]]
    parent = {row: row for row in rows}

    def find(row):
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    by_key = defaultdict(list)
    for asset in report["assets"]:
        if asset["content_key"] and asset["status"] != "absent":
            by_key[asset["content_key"]].append(asset["row"])
    for members in by_key.values():
        first = find(members[0])
        for other in members[1:]:
            root = find(other)
            if root != first:
                parent[root] = first
    return {row: f"group_{find(row)}" for row in rows}


def _assign_splits(samples, groups, config, audit, excluded=()):
    """Return {row: split} and a split summary (TRAIN/VALID/TEST).

    Rows in ``excluded`` (already dropped) keep their original split and
    take no part in the automatic train/valid split.
    """
    excluded = set(excluded)
    canonical = {}
    unknown = sorted({
        str(s["split"]) for s in samples
        if s["split"] is not None and _canonical_split(s["split"]) is None})
    if unknown:
        raise MultimodalPreprocessingError(
            f"Unknown split names {unknown}; use train/valid/test.")
    for sample in samples:
        canonical[sample["row"]] = _canonical_split(sample["split"]) or TRAIN
    has_valid = VALID in canonical.values()
    summary = {"strategy": "predefined", "seed": config.seed,
               "valid_size": config.valid_size, "warnings": []}
    train_rows = [r for r, s in canonical.items()
                  if s == TRAIN and r not in excluded]
    if not has_valid and config.make_valid_split and len(train_rows) >= 2:
        by_row = {s["row"]: s for s in samples}
        records = [{"row": r, "label": by_row[r]["label"],
                    "sha256": groups[r]} for r in train_rows]
        try:
            result = split_train_valid(
                records, valid_size=config.valid_size, seed=config.seed,
                stratify=config.stratify, group_duplicates=True)
        except ValueError as exc:
            raise MultimodalPreprocessingError(
                f"Cannot carve a valid split from train: {exc}") from exc
        for row in result.valid_rows:
            canonical[row] = VALID
        summary.update(result.to_dict())
        summary["strategy"] = "split_from_train:" + result.strategy
        audit.record("split", "train_valid_split", details=result.to_dict())
    elif not has_valid:
        summary["warnings"].append("no_valid_split")
    crossing = defaultdict(set)
    for row, split in canonical.items():
        if row not in excluded:
            crossing[groups[row]].add(split)
    summary["groups_crossing_splits"] = int(sum(
        1 for splits in crossing.values() if len(splits) > 1))
    if summary["groups_crossing_splits"]:
        summary["warnings"].append(
            "content_shared_across_predefined_splits")
        audit.record("split", "leakage_warning",
                     reason="content_shared_across_splits",
                     details={"groups": summary["groups_crossing_splits"]})
    summary["counts"] = dict(sorted(Counter(
        s for r, s in canonical.items() if r not in excluded).items()))
    return canonical, summary


# ---------------------------------------------------------------------------
# Per-modality helpers
# ---------------------------------------------------------------------------

def _load_image(path, size, mode):
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return resize_frame(rgb, size, mode)


def _size_tuple(size):
    if isinstance(size, (list, tuple)):
        return int(size[0]), int(size[1])
    return int(size), int(size)


class _ChannelStats:
    def __init__(self):
        self.count = 0
        self.total = np.zeros(3)
        self.total_sq = np.zeros(3)

    def update(self, array):
        pixels = np.asarray(array, dtype=np.float64).reshape(-1, 3) / 255.0
        self.count += pixels.shape[0]
        self.total += pixels.sum(axis=0)
        self.total_sq += (pixels ** 2).sum(axis=0)

    def result(self):
        if not self.count:
            return None
        mean = self.total / self.count
        var = np.maximum(self.total_sq / self.count - mean ** 2, 0.0)
        return {"mean": mean.round(6).tolist(),
                "std": np.sqrt(var).round(6).tolist(),
                "pixels": int(self.count)}


def _audio_windows(signal, rate, centers, window_seconds):
    """(T, W) audio windows centred on ``centers`` (seconds), zero-padded."""
    width = max(1, int(round(window_seconds * rate)))
    half = width // 2
    windows = np.zeros((len(centers), width), dtype=np.float32)
    covered = 0
    total = len(signal)
    for index, center in enumerate(centers):
        start = int(round(center * rate)) - half
        stop = start + width
        lo, hi = max(start, 0), min(stop, total)
        if hi > lo:
            windows[index, lo - start:hi - start] = signal[lo:hi]
            covered += hi - lo
    coverage = covered / (width * len(centers)) if len(centers) else 0.0
    return windows, float(coverage)


def _sync_signal(path, target_rate):
    """Untrimmed mono signal for A/V sync (trimming would shift time)."""
    samples, rate, _ = decode_audio(path)
    mono = to_mono(samples, "mean")[:, 0]
    if target_rate is not None and rate != target_rate:
        mono = resample_audio(mono[:, None], rate, target_rate)[:, 0]
        rate = target_rate
    return mono.astype(np.float32), int(rate)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def prepare_multimodal_dataset(
    source,
    output_dir,
    config=None,
    profiler=None,
    **loader_kwargs,
):
    """Profile, align, split, fit on TRAIN, and preprocess every sample.

    ``source`` is a ``MultimodalDataset``, a CSV manifest, or a per-sample
    folder (loader keyword arguments are passed to
    ``load_multimodal_dataset``). ``output_dir`` must be new or empty and,
    for folder datasets, outside the dataset root.
    """
    config = config or MultimodalPreprocessingConfig()
    if not isinstance(config, MultimodalPreprocessingConfig):
        raise TypeError("config must be a MultimodalPreprocessingConfig.")
    if isinstance(source, MultimodalDataset):
        if loader_kwargs:
            raise ValueError("loader arguments are not allowed with a dataset.")
        dataset = source
    else:
        dataset = load_multimodal_dataset(source, **loader_kwargs)

    split_values = dataset.dataframe[dataset.split_column] if (
        dataset.split_column) else []
    unknown = sorted({str(v) for v in split_values
                      if not _is_blank(v) and _canonical_split(v) is None})
    if unknown:
        raise MultimodalPreprocessingError(
            f"Unknown split names {unknown}; use train/valid/test.")

    output = Path(output_dir).resolve()
    root = Path(dataset.root_dir).resolve()
    if dataset.source_kind == "folder" and (output == root or _is_inside(
            output, root)):
        raise MultimodalPreprocessingError(
            f"output_dir must be outside the dataset root {root}.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output_dir is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    arrays_dir = output / "arrays"
    arrays_dir.mkdir()

    audit = PreprocessingAuditLog()
    warnings = []
    profiler = profiler or MultimodalProfiler(
        required_modalities=config.required_modalities,
        min_modalities=config.min_modalities)
    report = profiler.profile(dataset)
    audit.record("profile", "profiled", details=report["summary"])
    originals = {
        a["path"]: _fingerprint(a["path"])
        for a in report["assets"] if a["path"]}
    profile_paths = save_multimodal_profile(report, output / "profile")

    columns = {m: dataset.columns_for(m) for m in MODALITIES}
    samples = report["samples"]
    assets_by_row = defaultdict(dict)
    for asset in report["assets"]:
        assets_by_row[asset["row"]][asset["column"]] = asset

    # 1. Quarantine / broken assets ---------------------------------------
    dropped = {}
    quarantine_info = None
    if report["quarantine_candidates"]:
        quarantine_info = quarantine_multimodal_samples(
            report, output / "quarantine")
        audit.record("quarantine", "copied", details=quarantine_info)
    unavailable = defaultdict(set)   # row -> columns treated as missing
    is_test = {s["row"]: _canonical_split(s["split"]) == TEST
               for s in samples}
    kept_test = defaultdict(list)    # row -> reasons a drop was skipped
    for sample in samples:
        row = sample["row"]
        reasons = list(sample["quarantine_reasons"])
        broken_only = {"missing_file", "empty_file", "corrupt_file",
                       "unsupported_format", "no_video_stream"}
        if is_test[row]:
            # Test rows are never dropped: a submission needs every row.
            # Broken assets become missing; duplicates are only reported.
            if reasons:
                kept_test[row].extend(reasons)
            reasons = []
        elif config.broken_asset_policy == "as_missing":
            reasons = [r for r in reasons if r not in broken_only
                       and r not in ("too_few_modalities",
                                     "missing_required_modality")]
        for column, asset in assets_by_row[row].items():
            if asset["status"] != "ok":
                unavailable[row].add(column)
        if reasons:
            dropped[row] = reasons
            audit.record("quarantine", "dropped", row=row,
                         reason=";".join(reasons),
                         details={"sample_id": sample["sample_id"]})

    # 2. Missing-modality policy (before fitting) --------------------------
    def available_modalities(row):
        found = set()
        for modality in (MODALITY_TEXT, MODALITY_IMAGE, MODALITY_AUDIO,
                         MODALITY_VIDEO):
            if any(c not in unavailable[row] for c in columns[modality]):
                found.add(modality)
        if columns[MODALITY_TABULAR]:
            tab = samples_by_row[row]["tabular_values"]
            if any(v is not None for v in tab.values()):
                found.add(MODALITY_TABULAR)
        return found

    samples_by_row = {s["row"]: s for s in samples}

    def apply_missing_policy(row):
        if row in dropped:
            return
        found = available_modalities(row)
        reasons = []
        for modality in dataset.modalities:
            if modality in found:
                continue
            if (config.missing_policy[modality] == "drop"
                    or modality in config.required_modalities):
                reasons.append(f"missing_{modality}")
        if len(found) < config.min_modalities:
            reasons.append("too_few_modalities")
        if reasons and is_test[row]:
            kept_test[row].extend(reasons)
            audit.record("missing_policy", "kept_test_row", row=row,
                         split=TEST, reason=";".join(reasons))
        elif reasons:
            dropped[row] = reasons
            audit.record("missing_policy", "dropped", row=row,
                         split=_canonical_split(samples_by_row[row]["split"])
                         or TRAIN, reason=";".join(reasons))

    for sample in samples:
        apply_missing_policy(sample["row"])

    groups = _content_groups(report)
    splits, split_summary = _assign_splits(samples, groups, config, audit,
                                           excluded=set(dropped))
    warnings.extend(split_summary["warnings"])
    if any(kept_test.values()):
        warnings.append("test_rows_kept_despite_policy")

    # 3. Fit on TRAIN only --------------------------------------------------
    def train_rows():
        return [s["row"] for s in samples
                if splits[s["row"]] == TRAIN and s["row"] not in dropped]

    state = {"columns": {}, "fitted_on": TRAIN, "uses_labels": False}
    audio_processors = {}
    for column in columns[MODALITY_AUDIO]:
        paths = [assets_by_row[r][column]["path"] for r in train_rows()
                 if column not in unavailable[r]]
        if not paths:
            warnings.append(f"no_train_audio:{column}")
            state["columns"][column] = {"modality": MODALITY_AUDIO,
                                        "fitted": False}
            continue
        try:
            processor = AudioPreprocessor(config.audio_config).fit(paths)
        except (ValueError, AudioDependencyError) as exc:
            raise MultimodalPreprocessingError(
                f"Audio column '{column}' cannot be fitted: {exc}") from exc
        audio_processors[column] = processor
        state["columns"][column] = {"modality": MODALITY_AUDIO,
                                    "fitted": True, **processor.get_state()}
        audit.record("fit", "audio", details={"column": column,
                                              "files": len(paths)})

    tabular_state = {}
    for column in columns[MODALITY_TABULAR]:
        values = [samples_by_row[r]["tabular_values"][column]
                  for r in train_rows()]
        present = [v for v in values if v is not None]
        numeric = pd.to_numeric(pd.Series(present, dtype=object),
                                errors="coerce")
        if present and numeric.notna().all():
            series = numeric.astype(float)
            info = {
                "kind": "numeric",
                "median": float(series.median()),
                "mean": float(series.mean()),
                "std": float(series.std(ddof=0)),
            }
        else:
            counts = Counter(str(v) for v in present)
            mode = (sorted(counts.items(), key=lambda i: (-i[1], i[0]))[0][0]
                    if counts else None)
            info = {"kind": "categorical", "mode": mode,
                    "categories": sorted(counts)}
        info["train_missing_rate"] = (
            (len(values) - len(present)) / len(values) if values else None)
        tabular_state[column] = info
        state["columns"][column] = {"modality": MODALITY_TABULAR, **info}

    # 4. Transform ----------------------------------------------------------
    image_stats = defaultdict(_ChannelStats)
    video_stats = defaultdict(_ChannelStats)
    image_shape = (*_size_tuple(config.image_size), 3)
    video_shape = (config.video_num_frames,
                   *_size_tuple(config.video_frame_size), 3)
    av_pair = None
    if (config.av_sync and columns[MODALITY_AUDIO]
            and columns[MODALITY_VIDEO]):
        av_pair = (columns[MODALITY_AUDIO][0], columns[MODALITY_VIDEO][0])
    frame = dataset.dataframe
    output_rows = []

    def processing_order():
        order = {TRAIN: 0, VALID: 1, TEST: 2}
        return sorted(samples, key=lambda s: (order[splits[s["row"]]],
                                              s["row"]))

    for sample in processing_order():
        row = sample["row"]
        if row in dropped:
            continue
        split = splits[row]
        arrays = {}
        record = {
            "sample_id": sample["sample_id"],
            "split": split,
            "original_split": sample["split"],
            "label": None if split == TEST else sample["label"],
            "group_id": groups[row],
        }
        flags = []
        failed = []

        for column in columns[MODALITY_TEXT]:
            asset = assets_by_row[row][column]
            text = None
            if column not in unavailable[row]:
                if asset["inline"]:
                    text = str(frame.iloc[row][column])
                else:
                    text = Path(asset["path"]).read_text(encoding="utf-8-sig")
                text, _ = clean_text(text, config.text_config)
                if not text.strip():
                    text = None
                    flags.append(f"{column}:empty_after_cleaning")
            record[f"column_mask_{column}"] = int(text is not None)
            if text is None and config.missing_policy[MODALITY_TEXT] == "impute":
                text = config.text_placeholder
            record[column] = text if text is not None else ""

        for column in columns[MODALITY_IMAGE]:
            ok = column not in unavailable[row]
            if ok:
                try:
                    array = _load_image(assets_by_row[row][column]["path"],
                                        config.image_size,
                                        config.image_resize_mode)
                except (OSError, ValueError) as exc:
                    ok = False
                    failed.append(f"{column}:{type(exc).__name__}")
            if ok:
                if split == TRAIN:
                    image_stats[column].update(array)
            else:
                array = np.zeros(image_shape, dtype=np.uint8)
            arrays[column] = array
            record[f"column_mask_{column}"] = int(ok)

        audio_signals = {}
        for column in columns[MODALITY_AUDIO]:
            processor = audio_processors.get(column)
            ok = column not in unavailable[row] and processor is not None
            target = None
            if processor is not None:
                target = processor.state_["target_frames"]
            if ok:
                try:
                    segments, rate, _info = processor.transform_file(
                        assets_by_row[row][column]["path"])
                    array = np.asarray(segments[0][:, 0], dtype=np.float32)
                except (AudioDecodeError, AudioDependencyError) as exc:
                    ok = False
                    failed.append(f"{column}:{exc}")
            if not ok:
                array = np.zeros(target or 1, dtype=np.float32)
            arrays[column] = array
            record[f"column_mask_{column}"] = int(ok)
            audio_signals[column] = ok

        clips = {}
        for column in columns[MODALITY_VIDEO]:
            ok = column not in unavailable[row]
            if ok:
                try:
                    clip = decode_clip(
                        assets_by_row[row][column]["path"],
                        num_frames=config.video_num_frames,
                        size=config.video_frame_size,
                        resize_mode=config.video_resize_mode,
                        decoder=config.video_decoder)
                    clips[column] = clip
                    array = clip.frames
                    arrays[f"{column}__timestamps"] = np.asarray(
                        clip.timestamps, dtype=np.float64)
                    if split == TRAIN:
                        video_stats[column].update(array)
                except VideoDecoderMissingError:
                    ok = False
                    flags.append(f"{column}:decoder_missing")
                except (VideoDecodeError, OSError, ValueError) as exc:
                    ok = False
                    failed.append(f"{column}:{type(exc).__name__}")
            if not ok:
                array = np.zeros(video_shape, dtype=np.uint8)
                arrays[f"{column}__timestamps"] = np.zeros(
                    video_shape[0], dtype=np.float64)
            arrays[column] = array
            record[f"column_mask_{column}"] = int(ok)

        for column in columns[MODALITY_TABULAR]:
            value = sample["tabular_values"][column]
            info = tabular_state[column]
            record[f"column_mask_{column}"] = int(value is not None)
            if info["kind"] == "categorical" and value is not None and (
                    str(value) not in info["categories"]):
                flags.append(f"{column}:unseen_category")
                value = UNSEEN_CATEGORY
            if value is None and config.missing_policy[
                    MODALITY_TABULAR] == "impute":
                value = info["median"] if info["kind"] == "numeric" else (
                    info["mode"])
            record[column] = value

        if failed:
            for item in failed:
                column = item.split(":", 1)[0]
                unavailable[row].add(column)
                record[f"column_mask_{column}"] = 0
            audit.record("transform", "asset_failed", row=row, split=split,
                         reason=";".join(failed))
            if config.broken_asset_policy == "quarantine" and not is_test[row]:
                dropped[row] = ["preprocess_failed"]
                continue
            apply_missing_policy(row)
            if row in dropped:
                continue
        for flag in flags:
            if flag.endswith(":decoder_missing"):
                unavailable[row].add(flag.split(":", 1)[0])
        if any(f.endswith(":decoder_missing") for f in flags):
            apply_missing_policy(row)
            if row in dropped:
                continue

        # A/V temporal sync
        record["av_duration_gap_seconds"] = None
        record["av_coverage"] = None
        if av_pair is not None:
            audio_col, video_col = av_pair
            if audio_signals.get(audio_col) and video_col in clips:
                clip = clips[video_col]
                offset = config.av_offset_seconds
                if config.av_offset_column is not None:
                    raw = frame.iloc[row].get(config.av_offset_column)
                    if not _is_blank(raw):
                        offset = float(raw)
                rate_target = audio_processors[audio_col].state_[
                    "target_sample_rate"]
                signal, rate = _sync_signal(
                    assets_by_row[row][audio_col]["path"], rate_target)
                centers = [t + offset for t in clip.timestamps]
                windows, coverage = _audio_windows(
                    signal, rate, centers, config.av_window_seconds)
                gap = abs(len(signal) / rate - clip.duration_seconds)
                arrays[f"av__{audio_col}__{video_col}"] = windows
                record["av_duration_gap_seconds"] = round(gap, 6)
                record["av_coverage"] = round(coverage, 6)
                if gap > config.av_tolerance_seconds:
                    flags.append("av_duration_mismatch")
                    audit.record("av_sync", "duration_mismatch", row=row,
                                 split=split, details={"gap_seconds": gap})
                    if config.av_mismatch_policy == "drop" and not is_test[row]:
                        dropped[row] = ["av_duration_mismatch"]
                        continue
        for modality in dataset.modalities:
            mask_columns = [f"column_mask_{c}" for c in columns[modality]]
            record[f"modality_mask_{modality}"] = int(
                any(record.get(c) for c in mask_columns))
        if kept_test.get(row):
            flags.append("test_kept:" + ",".join(sorted(set(kept_test[row]))))
        record["flags"] = ";".join(flags)
        name = f"{row:06d}_{_safe_name(sample['sample_id'])}.npz"
        saver = np.savez_compressed if config.compress else np.savez
        saver(arrays_dir / name, **arrays)
        record["arrays_path"] = f"arrays/{name}"
        output_rows.append(record)

    if not output_rows:
        raise MultimodalPreprocessingError(
            "No sample is left after quarantine and missing-modality "
            "policies.")

    for column in columns[MODALITY_IMAGE]:
        state["columns"][column] = {
            "modality": MODALITY_IMAGE, "shape": list(image_shape),
            "resize_mode": config.image_resize_mode,
            "train_channel_stats": image_stats[column].result()}
    for column in columns[MODALITY_VIDEO]:
        state["columns"][column] = {
            "modality": MODALITY_VIDEO, "shape": list(video_shape),
            "resize_mode": config.video_resize_mode,
            "train_channel_stats": video_stats[column].result()}
    for column in columns[MODALITY_TEXT]:
        state["columns"][column] = {
            "modality": MODALITY_TEXT,
            "placeholder": config.text_placeholder
            if config.missing_policy[MODALITY_TEXT] == "impute" else None}
    if av_pair is not None:
        state["av_sync"] = {
            "audio_column": av_pair[0], "video_column": av_pair[1],
            "array_key": f"av__{av_pair[0]}__{av_pair[1]}",
            "window_seconds": config.av_window_seconds,
            "offset_seconds": config.av_offset_seconds,
            "offset_column": config.av_offset_column,
            "audio_trimmed": False,
        }

    # 5. Write outputs ------------------------------------------------------
    samples_frame = pd.DataFrame(output_rows)
    samples_path = output / "samples.csv"
    samples_frame.to_csv(samples_path, index=False, encoding="utf-8")
    dropped_rows = [{
        "sample_id": samples_by_row[r]["sample_id"],
        "split": splits[r],
        "reasons": ";".join(reasons),
    } for r, reasons in sorted(dropped.items())]
    dropped_frame = pd.DataFrame(dropped_rows,
                                 columns=["sample_id", "split", "reasons"])
    dropped_path = output / "dropped.csv"
    dropped_frame.to_csv(dropped_path, index=False, encoding="utf-8")
    split_frame = pd.DataFrame([{
        "sample_id": s["sample_id"],
        "original_split": s["split"],
        "split": splits[s["row"]],
        "group_id": groups[s["row"]],
        "kept": s["row"] not in dropped,
    } for s in samples])
    split_path = output / "split_manifest.csv"
    split_frame.to_csv(split_path, index=False, encoding="utf-8")

    unchanged = all(
        _fingerprint(path) == before for path, before in originals.items())
    if not unchanged:
        warnings.append("original_files_changed_during_run")
    full_state = {
        "phase": "9.2",
        "config": config.to_dict(),
        "source": report["source"],
        "split": split_summary,
        "state": _json_safe(state),
        "counts": {
            "samples": len(samples),
            "kept": len(output_rows),
            "dropped": len(dropped),
            "kept_by_split": dict(sorted(Counter(
                r["split"] for r in output_rows).items())),
        },
        "quarantine": quarantine_info,
        "originals_unchanged": unchanged,
        "warnings": sorted(set(warnings)),
        "audit_summary": audit.summary(),
    }
    state_path = output / "preprocess_state.json"
    state_path.write_text(json.dumps(full_state, indent=2, default=str),
                          encoding="utf-8")
    audit_path = audit.write_jsonl(output / "audit_log.jsonl")
    return PreparedMultimodalData(
        output_dir=str(output),
        samples=samples_frame,
        dropped=dropped_frame,
        split_manifest=split_frame,
        state=full_state,
        audit_log=audit,
        originals_unchanged=unchanged,
        paths={
            "samples_csv": str(samples_path),
            "dropped_csv": str(dropped_path),
            "split_manifest_csv": str(split_path),
            "state_json": str(state_path),
            "audit_log": str(audit_path),
            "arrays_dir": str(arrays_dir),
            **profile_paths,
        },
        warnings=full_state["warnings"],
    )


def load_prepared_multimodal(output_dir):
    """Read ``samples.csv`` and ``preprocess_state.json`` of a 9.2 run."""
    output = Path(output_dir)
    samples = pd.read_csv(output / "samples.csv", keep_default_na=False,
                          na_values=[""], dtype={"sample_id": str,
                                                 "label": str})
    state = json.loads((output / "preprocess_state.json").read_text("utf-8"))
    return samples, state


def load_sample_arrays(output_dir, arrays_path):
    """Arrays of one sample as a dict (``allow_pickle`` is off)."""
    path = Path(output_dir) / arrays_path
    if not _is_inside(path, Path(output_dir) / "arrays"):
        raise ValueError("arrays_path must point inside the arrays folder.")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def format_prepared_summary(prepared):
    state = prepared.state
    lines = [
        "Multimodal preprocessing (Phase 9.2)",
        f"  output        : {prepared.output_dir}",
        f"  samples       : {state['counts']['samples']} total, "
        f"{state['counts']['kept']} kept, {state['counts']['dropped']} dropped",
        f"  kept by split : {state['counts']['kept_by_split']}",
        f"  split         : {state['split']['strategy']}",
        f"  originals     : "
        f"{'unchanged' if prepared.originals_unchanged else 'CHANGED'}",
    ]
    for warning in prepared.warnings:
        lines.append(f"    warning: {warning}")
    return "\n".join(lines)


def _policy_args(values):
    policy = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"--missing expects MODALITY=POLICY, got {value}")
        modality, choice = value.split("=", 1)
        policy[modality.strip()] = choice.strip()
    return policy


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Preprocess a multimodal dataset (Phase 9.2).")
    parser.add_argument("source", help="CSV manifest or sample folder root.")
    parser.add_argument("--output", required=True, help="New output folder.")
    parser.add_argument("--modality", action="append", default=None,
                        metavar="MODALITY=COL[,COL]")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--missing", action="append", default=None,
                        metavar="MODALITY=drop|mask|impute")
    parser.add_argument("--broken", default="quarantine",
                        choices=BROKEN_ASSET_POLICIES)
    parser.add_argument("--required", default="")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--video-frames", type=int, default=8)
    parser.add_argument("--video-size", type=int, default=64)
    parser.add_argument("--audio-rate", type=int, default=16000)
    parser.add_argument("--audio-seconds", type=float, default=1.0)
    parser.add_argument("--av-window", type=float, default=0.5)
    parser.add_argument("--av-offset-column", default=None)
    parser.add_argument("--no-av-sync", action="store_true")
    args = parser.parse_args(argv)

    from src.multimodal.multimodal_profiler import _parse_modality_args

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
    config = MultimodalPreprocessingConfig(
        missing_policy=_policy_args(args.missing),
        broken_asset_policy=args.broken,
        required_modalities=tuple(
            m.strip() for m in args.required.split(",") if m.strip()),
        valid_size=args.valid_size,
        seed=args.seed,
        image_size=args.image_size,
        video_num_frames=args.video_frames,
        video_frame_size=args.video_size,
        audio_config=AudioPreprocessingConfig(
            target_sample_rate=args.audio_rate, length_mode="fixed",
            target_duration_seconds=args.audio_seconds),
        av_sync=not args.no_av_sync,
        av_window_seconds=args.av_window,
        av_offset_column=args.av_offset_column,
    )
    prepared = prepare_multimodal_dataset(
        source, args.output, config=config, **loader_kwargs)
    print(format_prepared_summary(prepared))
    print(f"Saved: {prepared.paths['samples_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
