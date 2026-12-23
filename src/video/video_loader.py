"""Phase 8.1 - Video dataset loader.

``load_video_dataset`` builds an index of video files from either:

* a folder (labels inferred from sub-folder names, with an optional
  split folder such as ``train/`` or ``valid/`` on top), or
* a CSV manifest with a path column and an optional label column.

The loader only lists and validates paths. It does not decode video (see
``video_inspector``) and never modifies, moves, or deletes files. Folder
names are reported as candidate labels; they are not verified annotations.
Missing files and unsupported extensions stay in the index with flags so
that the profiler can report and quarantine them.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.video.video_inspector import (
    KNOWN_UNSUPPORTED_VIDEO_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from src.dataset.schema_profiler import UniversalSchemaProfiler


SPLIT_NAMES = frozenset({
    "train", "training",
    "val", "valid", "validation",
    "dev",
    "test", "testing",
})

INDEX_COLUMNS = (
    "video_path",
    "relative_path",
    "extension",
    "file_exists",
    "supported_extension",
)


@dataclass(frozen=True)
class VideoDataset:
    dataframe: pd.DataFrame
    root_dir: str
    source_kind: str
    source_path: str
    path_column: str
    label_column: str | None
    split_column: str | None
    schema_profile: dict
    issues: list = field(default_factory=list)
    ignored_files: int = 0
    group_column: str | None = None

    @property
    def file_count(self):
        return int(len(self.dataframe))

    @property
    def labels(self):
        if self.label_column is None:
            return []
        return sorted(
            str(value)
            for value in self.dataframe[self.label_column].dropna().unique()
        )


def _infer_folder_candidates(relative_path):
    parts = Path(relative_path).parts
    if not parts:
        return None, None
    first = parts[0]
    if first.casefold() in SPLIT_NAMES:
        label = parts[1] if len(parts) >= 3 else None
        return first, label
    label = first if len(parts) >= 2 else None
    return None, label


def _infer_folder_group(relative_path):
    """Folder right below the class folder, e.g. ``cheat/subject_1/a.mp4``.

    Without a class folder (``test/subject_1/a.mp4``) the folder next to the
    file is the only candidate, so the result is None there."""
    folders = Path(relative_path).parts[:-1]
    if folders and folders[0].casefold() in SPLIT_NAMES:
        folders = folders[1:]
    return folders[1] if len(folders) >= 2 else None


def _is_candidate_video(path):
    extension = path.suffix.lower()
    return (
        extension in SUPPORTED_VIDEO_EXTENSIONS
        or extension in KNOWN_UNSUPPORTED_VIDEO_EXTENSIONS
    )


def _relative_text(path, root):
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _schema_profile(dataframe, label_column, identifier_columns):
    columns = [
        column for column in dataframe.columns
        if column not in INDEX_COLUMNS or column == "relative_path"
    ]
    view = dataframe[columns].copy()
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


def _load_from_folder(root, label_from_folder):
    rows = []
    ignored = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not _is_candidate_video(path):
            ignored += 1
            continue
        relative = path.relative_to(root).as_posix()
        split, label = _infer_folder_candidates(relative)
        extension = path.suffix.lower()
        rows.append({
            "video_path": str(path),
            "relative_path": relative,
            "label": label if label_from_folder else None,
            "split": split,
            "extension": extension,
            "file_exists": True,
            "supported_extension": extension in SUPPORTED_VIDEO_EXTENSIONS,
        })
    return rows, ignored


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


def load_video_dataset(
    source,
    path_column="path",
    label_column=None,
    split_column=None,
    video_root=None,
    label_from_folder=True,
    encoding="utf-8-sig",
    group_column=None,
    group_from_folder=False,
):
    """Index a video dataset from a folder or a CSV manifest.

    Folder mode (``source`` is a directory): every file with a known video
    extension is listed recursively. ``label`` comes from the first
    sub-folder (or the second when the first is a split name such as
    ``train``). Files directly in the root get no label.

    Manifest mode (``source`` is a .csv file): ``path_column`` holds file
    paths, relative to ``video_root`` (default: the manifest's folder) or
    absolute. ``label_column`` defaults to ``label`` when that column
    exists. Extra manifest columns are preserved.

    Groups (one person, one camera session...) keep related clips in one
    split. Folder mode: ``group_from_folder=True`` takes the folder below the
    class folder (``class/subject_1/clip.mp4``). Manifest mode:
    ``group_column`` names a column. Without them, a folder dataset that has
    such sub-folders gets a ``possible_groups_ignored`` issue.
    """
    source_path = Path(source)
    issues = []
    if source_path.is_dir() and group_column is not None:
        raise ValueError(
            "group_column needs a CSV manifest; use group_from_folder for a "
            "folder dataset.")
    if source_path.is_file() and group_from_folder:
        raise ValueError(
            "group_from_folder needs a folder dataset; use group_column for "
            "a CSV manifest.")

    if source_path.is_dir():
        root = source_path.resolve()
        rows, ignored = _load_from_folder(root, label_from_folder)
        if not rows:
            raise ValueError(
                f"No video files found in folder: {source_path}. "
                f"Supported extensions: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )
        dataframe = pd.DataFrame(rows)
        dataframe["label"] = dataframe["label"].astype(object)
        dataframe["split"] = dataframe["split"].astype(object)
        resolved_label = (
            "label"
            if label_from_folder and dataframe["label"].notna().any()
            else None
        )
        resolved_split = (
            "split" if dataframe["split"].notna().any() else None
        )
        if resolved_label is not None:
            unlabeled = dataframe.loc[
                dataframe["label"].isna(), "relative_path"
            ]
            for relative in unlabeled:
                issues.append({
                    "relative_path": relative,
                    "issue": "no_label_folder",
                    "detail": "File is not inside a class sub-folder.",
                })
        found = [_infer_folder_group(r) for r in dataframe["relative_path"]]
        resolved_group = None
        if group_from_folder:
            if not any(found):
                raise ValueError(
                    "group_from_folder found no folder below the class "
                    "folders (expected class/group/clip).")
            dataframe["group"] = pd.Series(found, index=dataframe.index,
                                           dtype=object)
            resolved_group = "group"
        elif len({g for g in found if g}) > 1:
            issues.append({
                "relative_path": None,
                "issue": "possible_groups_ignored",
                "detail": (
                    f"{len({g for g in found if g})} sub-folders below the "
                    "class folders look like groups (for example persons). "
                    "Clips of one group can land in both train and valid; use "
                    "group_from_folder (--group-from-folder) to prevent it."),
            })
        source_kind = "folder"
        resolved_path_column = "relative_path"
        identifier_columns = ["relative_path"]
    elif source_path.is_file():
        if not isinstance(path_column, str) or not path_column:
            raise ValueError("path_column must be a non-empty string.")
        manifest = _read_manifest(source_path, encoding)
        if manifest.empty:
            raise ValueError("Manifest has no rows.")
        if manifest.columns.duplicated().any():
            raise ValueError("Manifest contains duplicate column names.")
        if path_column not in manifest.columns:
            raise ValueError(
                f"Path column '{path_column}' does not exist in manifest. "
                f"Columns: {list(manifest.columns)}"
            )
        reserved = set(INDEX_COLUMNS) - {path_column}
        clashing = sorted(reserved & set(manifest.columns))
        if clashing:
            raise ValueError(
                f"Manifest uses reserved column names: {clashing}"
            )

        if label_column is None:
            resolved_label = "label" if "label" in manifest.columns else None
        else:
            if label_column not in manifest.columns:
                raise ValueError(
                    f"Label column '{label_column}' does not exist."
                )
            resolved_label = label_column
        if split_column is not None:
            if split_column not in manifest.columns:
                raise ValueError(
                    f"Split column '{split_column}' does not exist."
                )
        resolved_split = split_column
        if group_column is not None:
            if group_column not in manifest.columns:
                raise ValueError(
                    f"Group column '{group_column}' does not exist."
                )
            if group_column in (path_column, resolved_label, split_column):
                raise ValueError(
                    "Group column cannot be the path, label or split column.")
        resolved_group = group_column
        if resolved_label is not None and resolved_label == path_column:
            raise ValueError("Label column cannot be the path column.")

        if video_root is None:
            root = source_path.resolve().parent
        else:
            root = Path(video_root)
            if not root.is_dir():
                raise NotADirectoryError(
                    f"video_root is not a directory: {video_root}"
                )
            root = root.resolve()

        video_paths = []
        relatives = []
        extensions = []
        exists = []
        supported = []
        seen = {}
        for position, raw_value in enumerate(manifest[path_column]):
            if pd.isna(raw_value) or not str(raw_value).strip():
                video_paths.append(None)
                relatives.append(None)
                extensions.append(None)
                exists.append(False)
                supported.append(False)
                issues.append({
                    "relative_path": None,
                    "row": int(position),
                    "issue": "empty_path",
                    "detail": f"Row {position} has an empty path.",
                })
                continue
            text = str(raw_value).strip().replace("\\", "/")
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = root / candidate
            relative = _relative_text(candidate, root)
            extension = candidate.suffix.lower()
            is_file = candidate.is_file()
            video_paths.append(str(candidate))
            relatives.append(relative)
            extensions.append(extension)
            exists.append(bool(is_file))
            supported.append(extension in SUPPORTED_VIDEO_EXTENSIONS)
            if not is_file:
                issues.append({
                    "relative_path": relative,
                    "row": int(position),
                    "issue": "missing_file",
                    "detail": f"File not found: {candidate}",
                })
            if extension not in SUPPORTED_VIDEO_EXTENSIONS:
                issues.append({
                    "relative_path": relative,
                    "row": int(position),
                    "issue": "unsupported_extension",
                    "detail": f"Extension '{extension}' is not supported.",
                })
            key = str(candidate.resolve()).casefold()
            if key in seen:
                issues.append({
                    "relative_path": relative,
                    "row": int(position),
                    "issue": "duplicate_manifest_entry",
                    "detail": f"Same file as row {seen[key]}.",
                })
            else:
                seen[key] = position

        dataframe = manifest.copy()
        dataframe["video_path"] = video_paths
        dataframe["relative_path"] = relatives
        dataframe["extension"] = extensions
        dataframe["file_exists"] = exists
        dataframe["supported_extension"] = supported
        if resolved_label is not None:
            missing_labels = dataframe[resolved_label].isna()
            for position in dataframe.index[missing_labels]:
                issues.append({
                    "relative_path": dataframe.at[position, "relative_path"],
                    "row": int(position),
                    "issue": "missing_label",
                    "detail": f"Row {position} has no label.",
                })
        ignored = 0
        source_kind = "manifest"
        resolved_path_column = path_column
        identifier_columns = [path_column]
    else:
        raise FileNotFoundError(source_path)

    schema_profile = _schema_profile(
        dataframe,
        resolved_label,
        identifier_columns,
    )

    return VideoDataset(
        dataframe=dataframe,
        root_dir=str(root),
        source_kind=source_kind,
        source_path=str(source_path),
        path_column=resolved_path_column,
        label_column=resolved_label,
        split_column=resolved_split,
        schema_profile=schema_profile,
        issues=issues,
        ignored_files=int(ignored),
        group_column=resolved_group,
    )
