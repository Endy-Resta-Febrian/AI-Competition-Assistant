"""Usage, safe removal and clean-up of the models folder (Stage 12, Phase 12.5).

* ``disk_usage``  size of every registered model and of leftovers;
* ``remove_model``  dry-run by default; ``execute`` needs ``confirm`` to
  be the exact registry key. A model that Stage 12 downloaded
  (``source: hub``) has its folder deleted; weights that were only
  registered in place (``source: local``) are NEVER deleted, the entry is
  just unregistered. A folder is deleted only if it lies inside the
  models folder, is not a link, and contains nothing that is not in the
  registry (``allow_extra`` overrides the last rule). Every removal is
  appended to ``removal_log.jsonl``;
* ``clean_leftovers``  removes interrupted downloads (``*.partial``) and
  a stale ``registry.json.tmp``. Folders that are not in the registry
  (orphans) are only reported, never deleted: they may be your files.

No network. Nothing outside ``<models-dir>`` is ever deleted.
"""

import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.model_installation.preflight import InstallationError
from src.model_installation.registry import REGISTRY_FILE, find_entry, load_registry, save_registry

PHASE_12_5 = "12.5"
LOG_FILE = "removal_log.jsonl"
PARTIAL_SUFFIX = ".partial"


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _tree_bytes(path):
    total = 0
    for item in Path(path).rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def _readonly_handler(function, path, error=None):
    try:
        os.chmod(path, stat.S_IWRITE)
        function(path)
    except OSError:
        raise


def _rmtree(path):
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=lambda f, p, e: _readonly_handler(f, p, e))
    else:
        shutil.rmtree(path, onerror=lambda f, p, e: _readonly_handler(f, p, e))


def disk_usage(models_dir):
    root = Path(models_dir)
    registry = load_registry(root)
    rows, registered = [], set()
    for entry in registry["models"]:
        path = Path(entry.get("path") or "")
        present = path.is_dir()
        rows.append({"key": entry["key"], "source": entry.get("source"), "path": str(path), "present": present,
                     "bytes": _tree_bytes(path) if present else 0})
        try:
            registered.add(path.resolve())
        except OSError:
            pass
    leftovers = find_leftovers(root, registered)
    return {"models": rows, "registered_bytes": sum(r["bytes"] for r in rows),
            "leftover_bytes": sum(i["bytes"] for i in leftovers["partial"] + leftovers["temporary"]),
            "orphan_bytes": sum(i["bytes"] for i in leftovers["orphans"]), "leftovers": leftovers}


def find_leftovers(models_dir, registered=None):
    """``{partial, temporary, orphans}``: interrupted downloads, stale temp file, unregistered folders."""
    root = Path(models_dir)
    result = {"partial": [], "temporary": [], "orphans": []}
    if not root.is_dir():
        return result
    if registered is None:
        registered = set()
        for entry in load_registry(root)["models"]:
            try:
                registered.add(Path(entry.get("path") or "").resolve())
            except OSError:
                pass
    temporary = root / (REGISTRY_FILE + ".tmp")
    if temporary.is_file():
        result["temporary"].append({"path": str(temporary), "bytes": temporary.stat().st_size})
    for owner in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
        for child in sorted(p for p in owner.iterdir() if p.is_dir()):
            item = {"path": str(child), "bytes": _tree_bytes(child)}
            if child.name.endswith(PARTIAL_SUFFIX):
                result["partial"].append(item)
            elif child.resolve() not in registered:
                result["orphans"].append(item)
    return result


def clean_leftovers(models_dir, execute=False):
    """Remove ``*.partial`` folders and a stale ``registry.json.tmp``. Orphans are reported only."""
    root = Path(models_dir).resolve()
    leftovers = find_leftovers(root)
    removable = leftovers["partial"] + leftovers["temporary"]
    removed = []
    for item in removable:
        path = Path(item["path"]).resolve()
        if root not in path.parents:
            raise InstallationError(f"refusing to touch a path outside the models folder: {path}")
    if execute:
        for item in removable:
            path = Path(item["path"])
            if path.is_dir():
                _rmtree(path)
            else:
                path.unlink()
            removed.append(item["path"])
            parent = path.parent
            if parent != root and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        if removed:
            _log(root, {"action": "clean", "removed": removed})
    return {"executed": bool(execute), "removable": removable, "removed": removed, "orphans": leftovers["orphans"],
            "freed_bytes": sum(i["bytes"] for i in removable) if execute else 0}


def _log(root, record):
    record = dict(record, at=_now(), phase=PHASE_12_5)
    with open(Path(root) / LOG_FILE, "ab") as handle:
        handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))


def plan_removal(models_dir, key, allow_extra=False):
    root = Path(models_dir).resolve()
    registry = load_registry(root)
    entry = find_entry(registry, key)
    if entry is None:
        raise InstallationError(f"not in the registry: {key}")
    plan = {"key": entry["key"], "source": entry.get("source"), "path": entry.get("path"), "delete_files": False,
            "files": len(entry.get("files") or []), "bytes": entry.get("total_bytes", 0), "notes": []}
    if entry.get("source") != "hub":
        plan["notes"].append("weights were registered in place: the folder is NOT deleted, only the registry "
                             "entry is removed")
        return plan
    raw = Path(entry.get("path") or "")
    if raw.is_symlink():
        raise InstallationError(f"refusing to delete a link: {raw}")
    target = raw.resolve()
    if target == root or root not in target.parents or len(target.relative_to(root).parts) != 2:
        raise InstallationError(f"registered path is not <models-dir>/<owner>--<name>/<revision>: {target}")
    plan["delete_files"] = True
    plan["path"] = str(target)
    if not target.is_dir():
        plan["delete_files"] = False
        plan["notes"].append("folder is already gone; only the registry entry is removed")
        return plan
    expected = {f["path"] for f in entry.get("files") or []}
    present = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    extra = sorted(present - expected)
    if extra and not allow_extra:
        raise InstallationError(f"the folder has {len(extra)} file(s) that are not in the registry "
                                f"({', '.join(extra[:3])}); check them, or use allow_extra")
    if extra:
        plan["notes"].append(f"{len(extra)} extra file(s) will be deleted too")
    plan["bytes"] = _tree_bytes(target)
    return plan


def remove_model(models_dir, key, execute=False, confirm=None, allow_extra=False):
    """Plan (default) or perform the removal of one registered model. Returns the plan with ``executed``."""
    plan = plan_removal(models_dir, key, allow_extra)
    plan["executed"] = False
    if not execute:
        plan["notes"].append("dry run: nothing was deleted; add --execute --confirm KEY")
        return plan
    if confirm != plan["key"]:
        raise InstallationError(f"to remove, confirm with the exact key: --confirm {plan['key']}")
    root = Path(models_dir).resolve()
    if plan["delete_files"]:
        target = Path(plan["path"])
        _rmtree(target)
        parent = target.parent
        if parent != root and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    registry = load_registry(root)
    registry["models"] = [e for e in registry["models"] if e.get("key") != plan["key"]]
    save_registry(root, registry)
    _log(root, {"action": "remove", "key": plan["key"], "source": plan["source"], "deleted_files": plan["delete_files"],
                "bytes": plan["bytes"]})
    plan["executed"] = True
    return plan
