"""Local model source: models whose weights are already on this machine.

Phase 10.1. This is the "local weights only" side of discovery: it reads
metadata from folders that already exist and never downloads anything.
Two layouts are recognised under each root:

* Hugging Face cache layout:
  ``<root>/models--<org>--<name>/snapshots/<commit sha>/...``
  (repo id ``org/name``, revision = snapshot folder name;
  ``refs/<branch>`` files are read to name the branch).
* Plain model folders: any folder (up to ``max_depth`` below the root)
  that holds a ``config.json`` or a weight file. The repo id is the
  folder path relative to the root.

Metadata comes from ``README.md`` YAML front matter (license,
pipeline_tag, tags, datasets, base_model, language; small YAML subset),
``config.json`` (architectures, model_type), file sizes, and the JSON
header of ``.safetensors`` files (dtype and shape per tensor, used for an
exact parameter count). Weights are never loaded and no framework is
imported. Files are only read.
"""

import json
import os
from dataclasses import replace
import struct
from pathlib import Path

from src.model_discovery.model_card import (
    GATED_UNKNOWN,
    SOURCE_LOCAL,
    ModelCardRecord,
    ModelFile,
    estimate_hardware,
    extract_license,
    modality_for_pipeline_tag,
    utc_now_iso,
    weight_format_for_path,
    _as_tuple,
)

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
MAX_TEXT_BYTES = 2 * 1024 * 1024
SKIP_FOLDERS = {".git", "__pycache__", ".cache", "blobs", ".venv", "node_modules"}


class LocalSourceError(ValueError):
    """Raised when a local root cannot be used."""


# ---------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------

def _read_text(path):
    try:
        if path.stat().st_size > MAX_TEXT_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _scalar(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def parse_front_matter(text):
    """Parse the YAML front matter of a model card (small subset).

    Supported: ``key: value``, ``key: [a, b]``, and ``key:`` followed by
    ``- item`` lines. Nested mappings are skipped. Returns a dict.
    """
    if not text:
        return {}
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}
    data = {}
    current = None
    for line in lines[1:]:
        if line.strip() in ("---", "..."):
            return data
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith((" ", "\t", "-")):
            item = line.strip()
            if current is not None and item.startswith("- "):
                value = _scalar(item[2:])
                if value and ":" not in value.split(" ", 1)[0]:
                    data.setdefault(current, [])
                    if isinstance(data[current], list):
                        data[current].append(value)
            continue
        if ":" not in line:
            current = None
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not value:
            current = key
            data[key] = []
        elif value.startswith("[") and value.endswith("]"):
            current = None
            data[key] = [_scalar(v) for v in value[1:-1].split(",") if _scalar(v)]
        else:
            current = None
            data[key] = _scalar(value)
    return {}  # no closing marker: not front matter


def read_safetensors_parameter_counts(path, max_header_bytes=MAX_SAFETENSORS_HEADER_BYTES):
    """Return {dtype: parameter count} from a .safetensors header, or None.

    Only the 8-byte length and the JSON header are read; tensor data is not.
    """
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            (length,) = struct.unpack("<Q", prefix)
            if length <= 0 or length > max_header_bytes:
                return None
            header = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    counts = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        shape = info.get("shape")
        dtype = info.get("dtype")
        if not isinstance(shape, list) or not isinstance(dtype, str):
            return None
        total = 1
        for dim in shape:
            if not isinstance(dim, int) or dim < 0:
                return None
            total *= dim
        counts[dtype.upper()] = counts.get(dtype.upper(), 0) + total
    return counts


# ---------------------------------------------------------------------------
# Folder discovery
# ---------------------------------------------------------------------------

def _list_files(folder):
    files = []
    broken = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_FOLDERS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            relative = path.relative_to(folder).as_posix()
            try:
                size = path.stat().st_size  # follows symlinks (HF cache)
            except OSError:
                broken.append(relative)
                continue
            files.append((relative, path, size))
    return files, broken


def _looks_like_model_folder(folder):
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.name == "config.json" or (weight_format_for_path(entry.name) and entry.is_file()):
            return True
    return False


def _hf_cache_snapshots(repo_folder):
    """Yield (repo_id, snapshot folder, branch names) for a models--x--y folder."""
    parts = repo_folder.name.split("--")
    if len(parts) < 2 or parts[0] != "models" or not all(parts[1:]):
        return
    repo_id = "/".join(parts[1:])
    refs = {}
    refs_folder = repo_folder / "refs"
    if refs_folder.is_dir():
        for ref in sorted(refs_folder.rglob("*")):
            if ref.is_file():
                sha = (_read_text(ref) or "").strip()
                if sha:
                    refs.setdefault(sha, []).append(ref.relative_to(refs_folder).as_posix())
    snapshots = repo_folder / "snapshots"
    if not snapshots.is_dir():
        return
    for snapshot in sorted(p for p in snapshots.iterdir() if p.is_dir()):
        yield repo_id, snapshot, tuple(refs.get(snapshot.name, ()))


def build_local_record(folder, repo_id, revision=None, branches=(), retrieved_at=None):
    folder = Path(folder)
    warnings = []
    listed, broken = _list_files(folder)
    if broken:
        warnings.append("unreadable or broken file links: " + ", ".join(broken[:5]))
    files = tuple(
        ModelFile(path=relative, size_bytes=size, weight_format=weight_format_for_path(relative))
        for relative, _, size in listed
    )
    front = parse_front_matter(_read_text(folder / "README.md")) if (folder / "README.md").is_file() else {}
    if not front:
        warnings.append("no model card front matter (README.md)")
    config = {}
    if (folder / "config.json").is_file():
        try:
            loaded = json.loads(_read_text(folder / "config.json") or "")
            config = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            warnings.append("config.json is not valid JSON")

    tags = _as_tuple(front.get("tags"))
    license_text, license_source = extract_license(front, tags)
    if license_text is None:
        warnings.append("no license in model card")
    pipeline_tag = front.get("pipeline_tag")
    pipeline_tag = pipeline_tag.strip().lower() if isinstance(pipeline_tag, str) and pipeline_tag.strip() else None
    if pipeline_tag is None:
        warnings.append("no pipeline_tag: task is unknown")

    parameter_counts = {}
    for relative, path, _ in listed:
        if weight_format_for_path(relative) == "safetensors":
            counts = read_safetensors_parameter_counts(path)
            if counts is None:
                parameter_counts = None
                warnings.append(f"safetensors header not readable: {relative}")
                break
            for dtype, count in counts.items():
                parameter_counts[dtype] = parameter_counts.get(dtype, 0) + count
    hardware = estimate_hardware(parameter_counts or None, files)
    if hardware.parameter_source == "safetensors_metadata":
        hardware = replace(hardware, parameter_source="safetensors_header",
                           basis=hardware.basis.replace("safetensors parameter count", "safetensors header parameter count"))

    weight_formats = tuple(sorted({f.weight_format for f in files if f.weight_format}))
    if not weight_formats:
        warnings.append("no weight files found in the folder")
    if revision is None:
        warnings.append("no revision: local folder is not pinned to a commit")
    if branches:
        tags = tags + tuple(f"local_ref:{b}" for b in branches)

    library = front.get("library_name") if isinstance(front.get("library_name"), str) else None
    model_type = config.get("model_type") if isinstance(config.get("model_type"), str) else None
    return ModelCardRecord(
        source=SOURCE_LOCAL,
        repo_id=repo_id,
        revision=revision,
        url=None,
        author=repo_id.split("/", 1)[0] if "/" in repo_id else None,
        pipeline_tag=pipeline_tag,
        modality=modality_for_pipeline_tag(pipeline_tag),
        library_name=library,
        architectures=_as_tuple(config.get("architectures")),
        model_type=model_type,
        license=license_text,
        license_source=license_source,
        base_models=_as_tuple(front.get("base_model")),
        datasets=_as_tuple(front.get("datasets")),
        languages=_as_tuple(front.get("language")),
        tags=tags,
        gated=GATED_UNKNOWN,
        files=files,
        weight_formats=weight_formats,
        has_safetensors="safetensors" in weight_formats,
        hardware=hardware,
        weights_available_locally=bool(weight_formats),
        local_path=str(folder),
        warnings=tuple(warnings),
        retrieved_at=retrieved_at or utc_now_iso(),
    )


class LocalModelSource:
    """Read-only scan of local model folders (no download, no weight loading)."""

    def __init__(self, roots, max_depth=3, max_models=500):
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        self.roots = [Path(r) for r in roots]
        if max_depth < 0:
            raise LocalSourceError("max_depth must be >= 0")
        self.max_depth = int(max_depth)
        self.max_models = int(max_models)

    def scan(self):
        """Return (records, warnings)."""
        records = []
        warnings = []
        retrieved_at = utc_now_iso()
        for root in self.roots:
            if not root.is_dir():
                warnings.append(f"local root not found: {root}")
                continue
            for record in self._scan_root(root.resolve(), retrieved_at):
                if len(records) >= self.max_models:
                    warnings.append(f"stopped after {self.max_models} local models")
                    return records, warnings
                records.append(record)
        return records, warnings

    def _scan_root(self, root, retrieved_at):
        stack = [(root, 0)]
        while stack:
            folder, depth = stack.pop()
            if folder.name.startswith("models--") and (folder / "snapshots").is_dir():
                for repo_id, snapshot, branches in _hf_cache_snapshots(folder):
                    yield build_local_record(snapshot, repo_id, snapshot.name, branches, retrieved_at)
                continue
            if folder != root and _looks_like_model_folder(folder):
                yield build_local_record(folder, folder.relative_to(root).as_posix(), None, (), retrieved_at)
                continue
            if depth >= self.max_depth:
                continue
            try:
                children = sorted((p for p in folder.iterdir()
                                   if p.is_dir() and not p.is_symlink() and p.name not in SKIP_FOLDERS),
                                  reverse=True)
            except OSError:
                continue
            stack.extend((child, depth + 1) for child in children)
        if _looks_like_model_folder(root):
            yield build_local_record(root, root.name, None, (), retrieved_at)


def mark_local_availability(records, local_records):
    """Set ``weights_available_locally`` on hub records that exist locally.

    A hub record matches a local record with the same repo id and either
    the same commit sha or (when the hub record has no sha) any revision.
    """
    local_index = {}
    for local in local_records:
        if local.weights_available_locally:
            local_index.setdefault(local.repo_id.lower(), []).append(local)
    marked = []
    for record in records:
        match = None
        for local in local_index.get(record.repo_id.lower(), ()):
            if record.revision is None or local.revision == record.revision:
                match = local
                break
        marked.append(record.with_local_weights(match.local_path) if match else record)
    return marked
