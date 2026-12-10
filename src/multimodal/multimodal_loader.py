"""Phase 9.1 - Multimodal dataset loader.

``load_multimodal_dataset`` builds a per-sample index for datasets in which
one sample combines several modalities (text, image, audio, video, and
tabular columns). Two layouts are supported:

* a CSV manifest: one row per sample, with one or more columns per
  modality (inline text or a path to a ``.txt`` file, image/audio/video
  file paths, plain tabular columns), an optional id, label, and split
  column;
* a per-sample folder layout::

      root/[split/][label/]<sample>/
          image.jpg  audio.wav  clip.mp4  text.txt  meta.json

  Every directory that directly contains at least one file of a known
  modality is one sample. ``split`` and ``label`` come from the parent
  folders (same rules as the audio/video loaders). ``*.json`` files are
  flat key/value tabular features; a ``label`` key is used as the label
  when no label folder exists.

The loader only lists, reads, and validates. It does not decode media (see
the Stage 5/7/8 inspectors used by ``multimodal_profiler``) and never
modifies, moves, or deletes files. Missing values in a modality column are
normal for multimodal data and are reported by the profiler, not raised.
Folder names are candidate labels, not verified annotations.
"""

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.audio.audio_inspector import (
    KNOWN_UNSUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_AUDIO_EXTENSIONS,
)
from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.video.video_inspector import (
    KNOWN_UNSUPPORTED_VIDEO_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from src.vision.image_inspector import ImageInspector


MODALITY_TEXT = "text"
MODALITY_IMAGE = "image"
MODALITY_AUDIO = "audio"
MODALITY_VIDEO = "video"
MODALITY_TABULAR = "tabular"

MODALITIES = (
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_VIDEO,
    MODALITY_TABULAR,
)
FILE_MODALITIES = (MODALITY_IMAGE, MODALITY_AUDIO, MODALITY_VIDEO)

SUPPORTED_IMAGE_EXTENSIONS = frozenset(ImageInspector.SUPPORTED_EXTENSIONS)
KNOWN_UNSUPPORTED_IMAGE_EXTENSIONS = frozenset({
    ".heic", ".heif", ".avif", ".svg", ".ico", ".psd", ".raw", ".cr2",
    ".nef", ".dng",
})
TEXT_FILE_EXTENSIONS = frozenset({".txt", ".md"})
TABULAR_FILE_EXTENSIONS = frozenset({".json"})

SUPPORTED_EXTENSIONS = {
    MODALITY_IMAGE: SUPPORTED_IMAGE_EXTENSIONS,
    MODALITY_AUDIO: frozenset(SUPPORTED_AUDIO_EXTENSIONS),
    MODALITY_VIDEO: frozenset(SUPPORTED_VIDEO_EXTENSIONS),
    MODALITY_TEXT: TEXT_FILE_EXTENSIONS,
}

# Extension -> modality used to sort files of a sample folder. Supported
# extensions win over "known unsupported" ones (.gif is an image, .mp4 and
# .webm are video). The order of the passes defines the priority.
_EXTENSION_PASSES = (
    (MODALITY_IMAGE, SUPPORTED_IMAGE_EXTENSIONS),
    (MODALITY_VIDEO, frozenset(SUPPORTED_VIDEO_EXTENSIONS)),
    (MODALITY_AUDIO, frozenset(SUPPORTED_AUDIO_EXTENSIONS)),
    (MODALITY_TEXT, TEXT_FILE_EXTENSIONS),
    (MODALITY_TABULAR, TABULAR_FILE_EXTENSIONS),
    (MODALITY_IMAGE, KNOWN_UNSUPPORTED_IMAGE_EXTENSIONS),
    (MODALITY_VIDEO, frozenset(KNOWN_UNSUPPORTED_VIDEO_EXTENSIONS)),
    (MODALITY_AUDIO, frozenset(KNOWN_UNSUPPORTED_AUDIO_EXTENSIONS)),
)


def modality_for_extension(extension):
    """Modality of a file extension (lower-case, with dot), or None."""
    extension = (extension or "").lower()
    for modality, extensions in _EXTENSION_PASSES:
        if extension in extensions:
            return modality
    return None


SPLIT_NAMES = frozenset({
    "train", "training",
    "val", "valid", "validation",
    "dev",
    "test", "testing",
})

ID_COLUMN_CANDIDATES = ("sample_id", "id", "uid", "uuid", "key")
LABEL_COLUMN_CANDIDATES = ("label", "target", "class")
SPLIT_COLUMN_CANDIDATES = ("split", "fold_split", "subset")

SAMPLE_ID = "sample_id"
SAMPLE_DIR = "sample_dir"

ASSET_COLUMNS = (
    "row",
    "sample_id",
    "modality",
    "column",
    "raw_value",
    "present",
    "inline",
    "path",
    "relative_path",
    "extension",
    "file_exists",
    "supported_extension",
)

_NAME_HINTS = (
    (MODALITY_IMAGE, re.compile(
        r"(^|_)(image|img|photo|picture|pic|frame|thumbnail|xray|scan)"
        r"s?($|_)")),
    (MODALITY_AUDIO, re.compile(
        r"(^|_)(audio|sound|speech|voice|wav|recording|clip_audio)s?($|_)")),
    (MODALITY_VIDEO, re.compile(r"(^|_)(video|movie|clip|mp4)s?($|_)")),
    (MODALITY_TEXT, re.compile(
        r"(^|_)(text|caption|description|desc|comment|review|title|"
        r"sentence|question|answer|transcript|content|body|abstract|"
        r"summary|note|notes|tweet|message)s?($|_)")),
)

_MIN_TEXT_MEAN_CHARS = 20
_EXTENSION_SHARE = 0.5


@dataclass(frozen=True)
class MultimodalDataset:
    """Per-sample index of a multimodal dataset.

    ``dataframe`` has one row per sample (``sample_id``, label, split, the
    raw modality columns, and tabular columns). ``assets`` is a long table
    with one row per (sample, modality column) for text/image/audio/video
    columns: whether a value is present, whether it is inline text, the
    resolved path, and whether the file exists.
    """

    dataframe: pd.DataFrame
    assets: pd.DataFrame
    root_dir: str
    source_kind: str
    source_path: str
    id_column: str
    label_column: str | None
    split_column: str | None
    modality_columns: dict
    modality_inference: dict
    schema_profile: dict
    issues: list = field(default_factory=list)
    ignored_files: int = 0

    @property
    def sample_count(self):
        return int(len(self.dataframe))

    @property
    def labels(self):
        if self.label_column is None:
            return []
        return sorted(
            str(value)
            for value in self.dataframe[self.label_column].dropna().unique()
        )

    @property
    def modalities(self):
        return [m for m in MODALITIES if self.modality_columns.get(m)]

    def columns_for(self, modality):
        return list(self.modality_columns.get(modality, ()))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _is_blank(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return not str(value).strip()


def _relative_text(path, root):
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except (ValueError, OSError):
        return Path(path).as_posix()


def _read_manifest(path, encoding):
    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported manifest extension: {path.suffix}. "
            "Use a .csv manifest."
        )
    with path.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(8192)
    if not sample.strip():
        raise ValueError("Manifest CSV is empty or has no header.")
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    try:
        return pd.read_csv(
            path, sep=delimiter, encoding=encoding, dtype=str,
            keep_default_na=False, na_values=[""],
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Manifest CSV is empty or has no header.") from exc


def _normalise_modality_columns(modality_columns, available):
    """Validate a user mapping ``{modality: column or [columns]}``."""
    if not isinstance(modality_columns, dict):
        raise TypeError("modality_columns must be a dict.")
    result = {}
    owner = {}
    for modality, columns in modality_columns.items():
        if modality not in MODALITIES:
            raise ValueError(
                f"Unknown modality '{modality}'. Use one of {MODALITIES}."
            )
        if isinstance(columns, str):
            columns = [columns]
        columns = list(columns or [])
        for column in columns:
            if column not in available:
                raise ValueError(
                    f"Column '{column}' for modality '{modality}' does not "
                    f"exist. Columns: {list(available)}"
                )
            if column in owner:
                raise ValueError(
                    f"Column '{column}' is assigned to both "
                    f"'{owner[column]}' and '{modality}'."
                )
            owner[column] = modality
        if columns:
            result[modality] = tuple(columns)
    return result


def _name_hint(column):
    name = re.sub(r"[^a-z0-9]+", "_", str(column).casefold()).strip("_")
    for modality, pattern in _NAME_HINTS:
        if pattern.search(name):
            return modality
    return None


def _extension_vote(values):
    """Modality that most non-empty values point to by extension."""
    counts = {}
    total = 0
    for value in values:
        if _is_blank(value):
            continue
        total += 1
        text = str(value).strip()
        if "\n" in text or len(text) > 1024:
            continue
        modality = modality_for_extension(Path(text.replace("\\", "/"))
                                          .suffix)
        if modality is not None:
            counts[modality] = counts.get(modality, 0) + 1
    if not total or not counts:
        return None, 0.0
    modality, count = max(counts.items(), key=lambda item: item[1])
    return modality, count / total


def infer_modality_columns(frame, exclude=()):
    """Guess the modality of each manifest column.

    Rules, in order: (1) at least half of the non-empty values end with a
    known file extension -> that modality (``.txt``/``.md`` -> text,
    ``.json`` -> tabular); (2) a column name hint (``image``, ``audio``,
    ``video``, ``caption``, ``text``...) for text columns, or for media
    columns whose values look like paths; (3) string values with a mean
    length >= 20 characters and at least one space -> text; (4) anything
    else -> tabular. Returns ``(mapping, reasons)``. This is a heuristic:
    pass ``modality_columns`` explicitly when it guesses wrong.
    """
    mapping = {modality: [] for modality in MODALITIES}
    reasons = {}
    for column in frame.columns:
        if column in exclude:
            continue
        values = frame[column]
        non_empty = [v for v in values if not _is_blank(v)]
        by_extension, share = _extension_vote(non_empty)
        if by_extension is not None and share >= _EXTENSION_SHARE:
            mapping[by_extension].append(column)
            reasons[column] = {
                "modality": by_extension,
                "rule": "file_extension",
                "share": round(float(share), 4),
            }
            continue
        hint = _name_hint(column)
        text_values = [str(v) for v in non_empty]
        mean_chars = (
            sum(len(v) for v in text_values) / len(text_values)
            if text_values else 0.0
        )
        has_spaces = any(" " in v.strip() for v in text_values)
        numeric_share = 0.0
        if text_values:
            numeric = pd.to_numeric(pd.Series(text_values), errors="coerce")
            numeric_share = float(numeric.notna().mean())
        if hint == MODALITY_TEXT and numeric_share < 0.5:
            modality, rule = MODALITY_TEXT, "column_name"
        elif hint in FILE_MODALITIES and numeric_share < 0.5 and (
                not text_values or any(
                    ("/" in v or "\\" in v or "." in v) and " " not in v
                    for v in text_values)):
            modality, rule = hint, "column_name"
        elif (numeric_share < 0.5 and mean_chars >= _MIN_TEXT_MEAN_CHARS
              and has_spaces):
            modality, rule = MODALITY_TEXT, "long_strings"
        else:
            modality, rule = MODALITY_TABULAR, "default"
        mapping[modality].append(column)
        reasons[column] = {"modality": modality, "rule": rule}
    mapping = {k: tuple(v) for k, v in mapping.items() if v}
    return mapping, reasons


def _schema_profile(dataframe, label_column, identifier_columns):
    view = dataframe.copy()
    view = view.loc[:, view.notna().any(axis=0)]
    if view.empty or view.shape[1] == 0:
        return {"schema_version": "1.0", "columns": [], "shape": {
            "rows": int(len(dataframe)), "columns": 0}}
    roles = {
        column: "identifier"
        for column in identifier_columns
        if column in view.columns and column != label_column
    }
    target = label_column if label_column in view.columns else None
    return UniversalSchemaProfiler(view).profile(
        target_column=target,
        declared_roles=roles,
    )


def _asset_row(row, sample_id, modality, column, raw_value, root):
    record = {
        "row": int(row),
        "sample_id": sample_id,
        "modality": modality,
        "column": column,
        "raw_value": None if _is_blank(raw_value) else str(raw_value),
        "present": not _is_blank(raw_value),
        "inline": False,
        "path": None,
        "relative_path": None,
        "extension": None,
        "file_exists": False,
        "supported_extension": False,
    }
    if not record["present"]:
        return record
    text = str(raw_value)
    if modality == MODALITY_TEXT:
        stripped = text.strip()
        suffix = Path(stripped.replace("\\", "/")).suffix.lower()
        looks_like_path = (
            suffix in TEXT_FILE_EXTENSIONS
            and "\n" not in stripped
            and len(stripped) < 1024
        )
        if not looks_like_path:
            record["inline"] = True
            record["supported_extension"] = True
            return record
    candidate = Path(text.strip().replace("\\", "/"))
    if not candidate.is_absolute():
        candidate = root / candidate
    record["path"] = str(candidate)
    record["relative_path"] = _relative_text(candidate, root)
    record["extension"] = candidate.suffix.lower()
    record["file_exists"] = bool(candidate.is_file())
    record["supported_extension"] = (
        record["extension"] in SUPPORTED_EXTENSIONS.get(modality, ())
    )
    return record


def _asset_issues(assets):
    issues = []
    for asset in assets:
        if not asset["present"] or asset["inline"]:
            continue
        where = {
            "sample_id": asset["sample_id"],
            "row": asset["row"],
            "modality": asset["modality"],
            "column": asset["column"],
            "relative_path": asset["relative_path"],
        }
        if not asset["file_exists"]:
            issues.append({**where, "issue": "missing_file",
                           "detail": f"File not found: {asset['path']}"})
        if not asset["supported_extension"]:
            issues.append({
                **where, "issue": "unsupported_extension",
                "detail": (
                    f"Extension '{asset['extension']}' is not supported "
                    f"for modality '{asset['modality']}'."
                ),
            })
    return issues


# ---------------------------------------------------------------------------
# Manifest mode
# ---------------------------------------------------------------------------

def _pick_column(requested, candidates, columns, kind):
    if requested is not None:
        if requested not in columns:
            raise ValueError(f"{kind} column '{requested}' does not exist.")
        return requested
    lowered = {str(column).casefold(): column for column in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def _load_from_manifest(
    source_path,
    modality_columns,
    id_column,
    label_column,
    split_column,
    data_root,
    encoding,
):
    manifest = _read_manifest(source_path, encoding)
    if manifest.empty:
        raise ValueError("Manifest has no rows.")
    if manifest.columns.duplicated().any():
        raise ValueError("Manifest contains duplicate column names.")
    columns = list(manifest.columns)

    resolved_id = _pick_column(id_column, ID_COLUMN_CANDIDATES, columns, "Id")
    resolved_label = _pick_column(
        label_column, LABEL_COLUMN_CANDIDATES, columns, "Label")
    resolved_split = _pick_column(
        split_column, SPLIT_COLUMN_CANDIDATES, columns, "Split")
    special = [c for c in (resolved_id, resolved_label, resolved_split) if c]
    if len(set(special)) != len(special):
        raise ValueError("Id, label, and split columns must be different.")
    if SAMPLE_ID in columns and resolved_id != SAMPLE_ID:
        raise ValueError(
            f"Manifest uses the reserved column name '{SAMPLE_ID}' but it "
            "is not the id column."
        )

    if modality_columns is None:
        mapping, reasons = infer_modality_columns(manifest, exclude=special)
        inference = {"mode": "inferred", "columns": reasons}
    else:
        mapping = _normalise_modality_columns(modality_columns, columns)
        clash = sorted(
            set(special) & {c for cols in mapping.values() for c in cols})
        if clash:
            raise ValueError(
                f"Columns {clash} cannot be both a modality column and the "
                "id/label/split column."
            )
        inference = {
            "mode": "explicit",
            "columns": {
                column: {"modality": modality, "rule": "explicit"}
                for modality, cols in mapping.items() for column in cols
            },
        }
    if not any(mapping.get(m) for m in MODALITIES):
        raise ValueError("No modality column found in the manifest.")

    if data_root is None:
        root = source_path.resolve().parent
    else:
        root = Path(data_root)
        if not root.is_dir():
            raise NotADirectoryError(
                f"data_root is not a directory: {data_root}"
            )
        root = root.resolve()

    issues = []
    dataframe = manifest.copy()
    if resolved_id is None:
        dataframe.insert(0, SAMPLE_ID, [f"row_{i}" for i in range(len(manifest))])
    else:
        ids = dataframe[resolved_id]
        blank = ids.map(_is_blank)
        for position in dataframe.index[blank]:
            issues.append({
                "sample_id": None, "row": int(position),
                "issue": "missing_sample_id",
                "detail": f"Row {position} has no id; row_{position} used.",
            })
        values = [
            f"row_{i}" if blank.iloc[i] else str(ids.iloc[i]).strip()
            for i in range(len(ids))
        ]
        if resolved_id == SAMPLE_ID:
            dataframe[SAMPLE_ID] = values
        else:
            dataframe.insert(0, SAMPLE_ID, values)

    seen = {}
    for position, sample_id in enumerate(dataframe[SAMPLE_ID]):
        if sample_id in seen:
            issues.append({
                "sample_id": sample_id, "row": int(position),
                "issue": "duplicate_sample_id",
                "detail": f"Same id as row {seen[sample_id]}.",
            })
        else:
            seen[sample_id] = position

    if resolved_label is not None:
        for position in dataframe.index[dataframe[resolved_label].map(
                _is_blank)]:
            issues.append({
                "sample_id": dataframe.at[position, SAMPLE_ID],
                "row": int(position), "issue": "missing_label",
                "detail": f"Row {position} has no label.",
            })

    assets = []
    for modality in MODALITIES:
        if modality == MODALITY_TABULAR:
            continue
        for column in mapping.get(modality, ()):
            for position, raw in enumerate(manifest[column]):
                assets.append(_asset_row(
                    position, dataframe.at[position, SAMPLE_ID], modality,
                    column, raw, root))
    issues.extend(_asset_issues(assets))

    tabular = list(mapping.get(MODALITY_TABULAR, ()))
    for column in tabular:
        converted = pd.to_numeric(dataframe[column], errors="coerce")
        present = dataframe[column].notna()
        if present.any() and converted[present].notna().all():
            dataframe[column] = converted

    identifier_columns = [SAMPLE_ID]
    if resolved_id:
        identifier_columns.append(resolved_id)
    for modality in FILE_MODALITIES:
        identifier_columns.extend(mapping.get(modality, ()))
    schema = _schema_profile(dataframe, resolved_label, identifier_columns)
    return {
        "dataframe": dataframe,
        "assets": assets,
        "root": root,
        "id_column": resolved_id or SAMPLE_ID,
        "label_column": resolved_label,
        "split_column": resolved_split,
        "mapping": mapping,
        "inference": inference,
        "schema": schema,
        "issues": issues,
        "ignored": 0,
    }


# ---------------------------------------------------------------------------
# Folder mode
# ---------------------------------------------------------------------------

def _read_json_features(path):
    """Flat scalar key/value pairs from a JSON object file."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("JSON tabular file must contain an object.")
    features = {}
    skipped = []
    for key, value in data.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            features[str(key)] = value
        else:
            skipped.append(str(key))
    return features, skipped


def _load_from_folder(root, label_from_folder):
    files_by_dir = {}
    ignored = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        modality = modality_for_extension(path.suffix)
        if modality is None:
            ignored += 1
            continue
        files_by_dir.setdefault(path.parent, []).append((modality, path))

    issues = []
    sample_dirs = sorted(d for d in files_by_dir if d != root)
    if root in files_by_dir:
        for _, path in files_by_dir[root]:
            ignored += 1
            issues.append({
                "sample_id": None, "row": None,
                "relative_path": path.relative_to(root).as_posix(),
                "issue": "file_outside_sample_folder",
                "detail": "Files directly in the root are not a sample.",
            })
    if not sample_dirs:
        raise ValueError(
            f"No sample folders found in: {root}. Expected "
            "root/[split/][label/]<sample>/ with modality files."
        )
    sample_set = set(sample_dirs)

    rows = []
    assets = []
    columns_seen = {m: [] for m in MODALITIES}
    for position, sample_dir in enumerate(sample_dirs):
        relative_dir = sample_dir.relative_to(root).as_posix()
        parents = list(Path(relative_dir).parts[:-1])
        split = None
        if parents and parents[0].casefold() in SPLIT_NAMES:
            split = parents.pop(0)
        label = parents[0] if (parents and label_from_folder) else None
        if len(parents) > 1:
            issues.append({
                "sample_id": relative_dir, "row": position,
                "issue": "deep_nesting",
                "detail": (
                    f"Label taken from '{parents[0]}'; extra folders "
                    f"{parents[1:]} ignored."
                ),
            })
        nested = [d for d in sample_set
                  if d != sample_dir and sample_dir in d.parents]
        if nested:
            issues.append({
                "sample_id": relative_dir, "row": position,
                "issue": "nested_sample_folders",
                "detail": (
                    f"{len(nested)} sample folder(s) inside this sample "
                    "folder; each is indexed as its own sample."
                ),
            })
        row = {SAMPLE_ID: relative_dir, SAMPLE_DIR: relative_dir,
               "label": label, "split": split}
        per_modality = {}
        for modality, path in files_by_dir[sample_dir]:
            per_modality.setdefault(modality, []).append(path)
        for modality, paths in per_modality.items():
            if modality == MODALITY_TABULAR:
                for path in paths:
                    relative = path.relative_to(root).as_posix()
                    try:
                        features, skipped = _read_json_features(path)
                    except (OSError, ValueError) as exc:
                        issues.append({
                            "sample_id": relative_dir, "row": position,
                            "relative_path": relative,
                            "issue": "unreadable_tabular_file",
                            "detail": f"{type(exc).__name__}: {exc}",
                        })
                        continue
                    if skipped:
                        issues.append({
                            "sample_id": relative_dir, "row": position,
                            "relative_path": relative,
                            "issue": "nested_tabular_values_skipped",
                            "detail": f"Keys {skipped} are not scalars.",
                        })
                    for key, value in features.items():
                        if key in ("label", "target"):
                            text = None if value is None else str(value)
                            if label is None:
                                row["label"] = text
                            elif text is not None and text != label:
                                issues.append({
                                    "sample_id": relative_dir,
                                    "row": position,
                                    "relative_path": relative,
                                    "issue": "label_conflict",
                                    "detail": (
                                        f"Folder label '{label}' differs "
                                        f"from JSON {key} '{text}'; folder "
                                        "label kept."
                                    ),
                                })
                            continue
                        column = key
                        if column in (SAMPLE_ID, SAMPLE_DIR, "label",
                                      "split") or column in (
                                m for m in MODALITIES
                                if m != MODALITY_TABULAR):
                            column = f"tabular_{key}"
                        if column in row:
                            issues.append({
                                "sample_id": relative_dir, "row": position,
                                "relative_path": relative,
                                "issue": "duplicate_tabular_key",
                                "detail": f"Key '{key}' appears twice.",
                            })
                            continue
                        row[column] = value
                        if column not in columns_seen[MODALITY_TABULAR]:
                            columns_seen[MODALITY_TABULAR].append(column)
                continue
            if len(paths) > 1:
                issues.append({
                    "sample_id": relative_dir, "row": position,
                    "modality": modality,
                    "issue": "multiple_files_for_modality",
                    "detail": (
                        f"{len(paths)} {modality} files; columns "
                        f"{modality}, {modality}_2, ... (a file named "
                        f"'{modality}.*' first, then by file name)."
                    ),
                })
            ordered_paths = sorted(
                paths,
                key=lambda p, m=modality: (p.stem.casefold() != m,
                                           p.name.casefold()),
            )
            for index, path in enumerate(ordered_paths):
                column = modality if index == 0 else f"{modality}_{index + 1}"
                relative = path.relative_to(root).as_posix()
                row[column] = relative
                if column not in columns_seen[modality]:
                    columns_seen[modality].append(column)
        rows.append(row)

    dataframe = pd.DataFrame(rows)
    mapping = {}
    for modality in MODALITIES:
        if not columns_seen[modality]:
            continue
        if modality == MODALITY_TABULAR:
            ordered = sorted(columns_seen[modality])
        else:
            ordered = sorted(
                columns_seen[modality],
                key=lambda c, m=modality: (
                    0 if c == m else int(c[len(m) + 1:])),
            )
        mapping[modality] = tuple(ordered)
        for column in ordered:
            if column not in dataframe.columns:
                dataframe[column] = None
    ordered_columns = [SAMPLE_ID, SAMPLE_DIR, "label", "split"] + [
        column for modality in MODALITIES
        for column in mapping.get(modality, ())
    ]
    dataframe = dataframe[ordered_columns].copy()
    for column in mapping.get(MODALITY_TABULAR, ()):
        converted = pd.to_numeric(dataframe[column], errors="coerce")
        present = dataframe[column].notna()
        if present.any() and converted[present].notna().all():
            dataframe[column] = converted
    dataframe["label"] = dataframe["label"].astype(object)
    dataframe["split"] = dataframe["split"].astype(object)

    for modality in MODALITIES:
        if modality == MODALITY_TABULAR:
            continue
        for column in mapping.get(modality, ()):
            for position, raw in enumerate(dataframe[column]):
                assets.append(_asset_row(
                    position, dataframe.at[position, SAMPLE_ID], modality,
                    column, raw, root))
    issues.extend(_asset_issues(assets))

    label_column = "label" if dataframe["label"].notna().any() else None
    split_column = "split" if dataframe["split"].notna().any() else None
    if label_column is not None:
        for position in dataframe.index[dataframe["label"].isna()]:
            issues.append({
                "sample_id": dataframe.at[position, SAMPLE_ID],
                "row": int(position), "issue": "missing_label",
                "detail": "Sample is not inside a label folder.",
            })
    identifier_columns = [SAMPLE_ID, SAMPLE_DIR]
    for modality in FILE_MODALITIES:
        identifier_columns.extend(mapping.get(modality, ()))
    schema = _schema_profile(dataframe, label_column, identifier_columns)
    inference = {
        "mode": "folder_extensions",
        "columns": {
            column: {"modality": modality, "rule": (
                "json_key" if modality == MODALITY_TABULAR
                else "file_extension")}
            for modality, cols in mapping.items() for column in cols
        },
    }
    return {
        "dataframe": dataframe,
        "assets": assets,
        "root": root,
        "id_column": SAMPLE_ID,
        "label_column": label_column,
        "split_column": split_column,
        "mapping": mapping,
        "inference": inference,
        "schema": schema,
        "issues": issues,
        "ignored": ignored,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_multimodal_dataset(
    source,
    modality_columns=None,
    id_column=None,
    label_column=None,
    split_column=None,
    data_root=None,
    label_from_folder=True,
    encoding="utf-8-sig",
):
    """Index a multimodal dataset from a CSV manifest or sample folders.

    Manifest mode (``source`` is a .csv file):

    * ``modality_columns`` maps a modality to one column or a list of
      columns, for example ``{"text": "caption", "image": ["front",
      "back"], "audio": "wav", "tabular": ["age", "price"]}``. When it
      is None the columns are inferred (see ``infer_modality_columns``)
      and the reasons are stored in ``modality_inference``.
    * File paths are relative to ``data_root`` (default: the manifest's
      folder) or absolute. A text cell is inline text unless it is a
      single-line value ending in ``.txt``/``.md``, which is read as a
      file by the profiler.
    * ``id_column``, ``label_column``, ``split_column`` default to
      ``sample_id``/``id``, ``label``/``target``/``class``, and
      ``split``/``subset`` when such columns exist.

    Folder mode (``source`` is a directory): see the module docstring.
    Files directly in the root are ignored (reported as issues).
    """
    source_path = Path(source)
    if source_path.is_dir():
        if modality_columns is not None:
            raise ValueError(
                "modality_columns is only used with a CSV manifest; folder "
                "modalities come from file extensions."
            )
        if data_root is not None:
            raise ValueError("data_root is only used with a CSV manifest.")
        root = source_path.resolve()
        loaded = _load_from_folder(root, label_from_folder)
        source_kind = "folder"
    elif source_path.is_file():
        loaded = _load_from_manifest(
            source_path, modality_columns, id_column, label_column,
            split_column, data_root, encoding,
        )
        source_kind = "manifest"
    else:
        raise FileNotFoundError(source_path)

    assets = pd.DataFrame(loaded["assets"], columns=list(ASSET_COLUMNS))
    return MultimodalDataset(
        dataframe=loaded["dataframe"],
        assets=assets,
        root_dir=str(loaded["root"]),
        source_kind=source_kind,
        source_path=str(source_path),
        id_column=loaded["id_column"],
        label_column=loaded["label_column"],
        split_column=loaded["split_column"],
        modality_columns=dict(loaded["mapping"]),
        modality_inference=loaded["inference"],
        schema_profile=loaded["schema"],
        issues=loaded["issues"],
        ignored_files=int(loaded["ignored"]),
    )
