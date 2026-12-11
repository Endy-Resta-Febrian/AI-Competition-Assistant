"""Local model registry and reuse of weights already on disk (Stage 12, Phase 12.2).

``<models-dir>/registry.json`` (``aica-model-registry/1``) lists the
models Stage 12 knows about: where their weights are, which files they
consist of (size and SHA-256), the decision they came from, and the
license recorded at decision time. Registering weights that already
exist on disk copies nothing and downloads nothing: the entry points at
the existing folder and fixes its content by hash, so a later change is
detected by ``check_entry`` before the model is used.

Rules:

* only a decision whose pre-flight (Phase 12.1) says ``REUSE_LOCAL`` can
  be registered;
* a folder with only pickle weights (``.bin`` / ``.pt``) is refused
  unless ``allow_pickle`` is given (pickle files can run code);
* the same ``repo_id@revision`` cannot be registered twice;
* the registry is replaced atomically and written as UTF-8 with LF.

Standard library only; no network.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.model_installation.preflight import (
    PICKLE_SUFFIXES,
    REUSE,
    WEIGHT_SUFFIXES,
    InstallationError,
    preflight,
)
from src.model_recommendation.decision import MANIFEST_FILE, load_decision

PHASE_12_2 = "12.2"
REGISTRY_SCHEMA = "aica-model-registry/1"
REGISTRY_FILE = "registry.json"
MAX_FILES = 2000
CHUNK = 1024 * 1024


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def entry_key(repo_id, revision):
    return f"{repo_id}@{revision or 'local'}"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(folder):
    """Every file under ``folder`` as ``{path (relative, /), bytes, sha256}``."""
    root = Path(folder)
    if not root.is_dir():
        raise InstallationError(f"not a folder: {folder}")
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if len(files) >= MAX_FILES:
            raise InstallationError(f"more than {MAX_FILES} files in {folder}; point to the model folder itself")
        files.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                      "sha256": file_sha256(path)})
    if not files:
        raise InstallationError(f"no files in {folder}")
    return files


def _weight_format(files):
    names = [f["path"].lower() for f in files]
    if any(n.endswith(WEIGHT_SUFFIXES) for n in names):
        return "safetensors"
    if any(n.endswith(PICKLE_SUFFIXES) for n in names):
        return "pickle"
    return "none"


def load_registry(models_dir):
    path = Path(models_dir) / REGISTRY_FILE
    if not path.exists():
        return {"schema": REGISTRY_SCHEMA, "phase": PHASE_12_2, "models": []}
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (ValueError, OSError) as error:
        raise InstallationError(f"cannot read {path}: {error}") from error
    if not isinstance(data, dict) or data.get("schema") != REGISTRY_SCHEMA or not isinstance(data.get("models"), list):
        raise InstallationError(f"{path} is not a model registry")
    return data


def save_registry(models_dir, registry):
    folder = Path(models_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / REGISTRY_FILE
    temporary = folder / (REGISTRY_FILE + ".tmp")
    temporary.write_bytes((json.dumps(registry, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(temporary, target)
    return str(target)


def find_entry(registry, key):
    for entry in registry["models"]:
        if entry.get("key") == key or entry.get("repo_id") == key:
            return entry
    return None


def build_entry(decision, manifest, weights_path, files, allow_pickle=False, note=None, source="local"):
    """The registry entry for local weights. Raises ``InstallationError`` when it must not be registered."""
    fmt = _weight_format(files)
    if fmt == "none":
        raise InstallationError("no weight files (.safetensors / .bin / .pt) in the folder")
    if fmt == "pickle" and not allow_pickle:
        raise InstallationError("only pickle weights (.bin / .pt); they can run code when loaded. Convert to "
                                "safetensors, or register with allow_pickle if you trust the source")
    repo_id = manifest.get("repo_id")
    revision = manifest.get("revision")
    return {
        "key": entry_key(repo_id, revision), "repo_id": repo_id, "revision": revision,
        "source": source, "path": str(Path(weights_path).resolve()), "format": fmt,
        "files": files, "total_bytes": sum(f["bytes"] for f in files), "registered_at": _now(),
        "license": dict(manifest.get("license") or {}),
        "decision": {"decided_at": decision.get("decided_at"),
                     "install_manifest_sha256": (decision.get("hashes") or {}).get("install_manifest")},
        "note": note,
    }


def register_local(decision_dir, models_dir, allow_pickle=False, note=None, dry_run=False, environ=None):
    """Register weights that already exist on disk, from a verified Stage 11 decision. Returns the entry."""
    pre = preflight(decision_dir, models_dir, environ=environ)
    if pre["overall"] != REUSE:
        reason = "; ".join(c["detail"] for c in pre["checks"] if c["status"] == "FAIL") or pre["overall"]
        raise InstallationError(f"pre-flight is {pre['overall']}, not {REUSE}: {reason}")
    folder = Path(decision_dir)
    decision = load_decision(folder)
    manifest = json.loads((folder / MANIFEST_FILE).read_bytes().decode("utf-8-sig"))
    files = inventory(manifest["local_path"])
    entry = build_entry(decision, manifest, manifest["local_path"], files, allow_pickle, note)
    if not dry_run:
        add_entry(models_dir, entry)
    elif find_entry(load_registry(models_dir), entry["key"]) is not None:
        raise InstallationError(f"already registered: {entry['key']}")
    return entry


def add_entry(models_dir, entry):
    """Append an entry to the registry (refuses a key that is already there)."""
    registry = load_registry(models_dir)
    if find_entry(registry, entry["key"]) is not None:
        raise InstallationError(f"already registered: {entry['key']}")
    registry["models"].append(entry)
    registry["phase"] = PHASE_12_2
    return save_registry(models_dir, registry)


def update_entry(models_dir, key, changes):
    """Merge ``changes`` into one entry (for example ``last_verified``). Returns the registry path."""
    registry = load_registry(models_dir)
    entry = find_entry(registry, key)
    if entry is None:
        raise InstallationError(f"not in the registry: {key}")
    entry.update(changes)
    return save_registry(models_dir, registry)


def check_entry(entry):
    """Re-hash the files of one entry. Returns a list of problems (empty = unchanged)."""
    root = Path(entry.get("path") or "")
    if not root.is_dir():
        return [f"folder is missing: {root}"]
    problems = []
    expected = {f["path"]: f for f in entry.get("files") or []}
    present = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    for name in sorted(set(expected) - set(present)):
        problems.append(f"missing file: {name}")
    for name in sorted(set(present) - set(expected)):
        problems.append(f"extra file not in the registry: {name}")
    for name in sorted(set(expected) & set(present)):
        if present[name].stat().st_size != expected[name]["bytes"]:
            problems.append(f"size changed: {name}")
        elif file_sha256(present[name]) != expected[name]["sha256"]:
            problems.append(f"content changed: {name}")
    return problems


def check_registry(models_dir, key=None):
    """``{key: [problems]}`` for one entry or all of them."""
    registry = load_registry(models_dir)
    entries = registry["models"]
    if key is not None:
        entry = find_entry(registry, key)
        if entry is None:
            raise InstallationError(f"not in the registry: {key}")
        entries = [entry]
    return {entry["key"]: check_entry(entry) for entry in entries}


def list_models(models_dir):
    """Short rows for display (no file list)."""
    rows = []
    for entry in load_registry(models_dir)["models"]:
        rows.append({"key": entry["key"], "source": entry.get("source"), "format": entry.get("format"),
                     "total_gb": round(entry.get("total_bytes", 0) / 1024 ** 3, 3), "path": entry.get("path"),
                     "license": (entry.get("license") or {}).get("category"),
                     "registered_at": entry.get("registered_at")})
    return rows


__all__ = ["update_entry", "add_entry", "REGISTRY_FILE", "REGISTRY_SCHEMA", "build_entry", "check_entry", "check_registry", "entry_key",
           "file_sha256", "find_entry", "inventory", "list_models", "load_registry", "register_local",
           "save_registry"]
