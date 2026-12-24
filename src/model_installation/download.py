"""Controlled download from the Hugging Face Hub (Stage 12, Phase 12.3).

``install_model`` installs the model of a verified Stage 11 decision
folder. Three levels, each explicit:

1. default (offline): shows what would be downloaded, from the manifest
   only; no network;
2. ``online``: asks the Hub API for the file list of the PINNED revision
   (metadata only, nothing is downloaded) and shows the exact files,
   their total size and the disk check;
3. ``online`` + ``execute``: downloads exactly those files with
   ``huggingface_hub`` into ``<destination>.partial``, checks every file
   (size, and SHA-256 for LFS files or the git blob id for the others),
   moves the folder to ``<models-dir>/<owner>--<name>/<revision>`` and
   registers it (Phase 12.2). On any problem the partial folder is
   removed and nothing is registered.

Rules: the Phase 12.1 pre-flight must say ``READY_TO_DOWNLOAD`` (decision
verified, revision pinned, destination empty, disk space, gated token);
only the manifest's file patterns are used, safetensors first (pickle
weights only with ``allow_pickle``); unsafe file names, a Hub revision
that differs from the pinned one, ``HF_HUB_OFFLINE``, and a download
over ``max_gb`` are refused. A token is read from ``HF_TOKEN`` /
``HUGGING_FACE_HUB_TOKEN`` and passed to the Hub only; it is never
written to a file or printed.

``huggingface_hub`` is imported only when the network is used; ``api``
and ``downloader`` can be injected (tests do).
"""

import fnmatch
import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath

from src.model_installation.preflight import (
    DEFAULT_DISK_MARGIN,
    DEFAULT_MODELS_DIR,
    READY,
    TOKEN_VARIABLES,
    WEIGHT_SUFFIXES,
    InstallationError,
    _free_bytes,
    preflight,
)
from src.model_installation.registry import (
    add_entry,
    build_entry,
    file_sha256,
    find_entry,
    inventory,
    load_registry,
)
from src.model_recommendation.decision import MANIFEST_FILE, load_decision

PHASE_12_3 = "12.3"
PARTIAL_SUFFIX = ".partial"
GB = 1024 ** 3


def default_api():
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise InstallationError("huggingface_hub is not installed: run  .\\.venv\\Scripts\\python.exe -m pip "
                                "install huggingface_hub") from error
    return HfApi()


def default_downloader(**kwargs):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise InstallationError("huggingface_hub is not installed") from error
    return snapshot_download(**kwargs)


def _token(environ):
    for name in TOKEN_VARIABLES:
        value = str(environ.get(name) or "").strip()
        if value:
            return value
    return None


def _scrub(text, token):
    return str(text).replace(token, "***") if token else str(text)


def safe_name(name):
    """True for a plain relative file name inside the repo (no '..', no drive, no backslash)."""
    if not isinstance(name, str) or not name or "//" in name or name.endswith("/") or "\\" in name or ":" in name or name.startswith("/"):
        return False
    return all(part not in ("", ".", "..") for part in PurePosixPath(name).parts) and len(name) < 300


def git_blob_sha1(path):
    size = Path(path).stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lfs_sha256(sibling):
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    value = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    return value if isinstance(value, str) and len(value) == 64 else None


def select_files(siblings, allow_patterns, fallback_patterns, allow_pickle=False):
    """Pick the files to download. Returns ``(selected, warnings)``; raises when nothing safe can be picked."""
    names = [getattr(s, "rfilename", None) for s in siblings]
    bad = [n for n in names if not safe_name(n)]
    if bad:
        raise InstallationError(f"unsafe file name in the repository: {bad[0]!r}")
    selected = [s for s in siblings if any(fnmatch.fnmatchcase(s.rfilename, p) for p in allow_patterns)]
    warnings = []
    if not any(s.rfilename.lower().endswith(WEIGHT_SUFFIXES) for s in selected):
        pickle = [s for s in siblings if any(fnmatch.fnmatchcase(s.rfilename, p) for p in fallback_patterns)]
        if not pickle:
            raise InstallationError("the revision has no .safetensors weights and no .bin / .pt fallback")
        if not allow_pickle:
            raise InstallationError("the revision has only pickle weights (.bin / .pt), which can run code when "
                                    "loaded; use allow_pickle if you trust the source")
        selected += [s for s in pickle if s not in selected]
        warnings.append("pickle weights selected (no safetensors in this revision)")
    if not selected:
        raise InstallationError("no file matches the manifest patterns")
    unknown = [s.rfilename for s in selected if not isinstance(getattr(s, "size", None), int)]
    if unknown:
        warnings.append(f"size unknown for {len(unknown)} file(s); the disk check uses the known sizes")
    return selected, warnings


def _verify_file(path, sibling):
    expected_size = getattr(sibling, "size", None)
    if isinstance(expected_size, int) and path.stat().st_size != expected_size:
        return f"size {path.stat().st_size} != {expected_size}: {sibling.rfilename}"
    sha256 = _lfs_sha256(sibling)
    if sha256:
        if file_sha256(path) != sha256:
            return f"SHA-256 mismatch: {sibling.rfilename}"
        return None
    blob = getattr(sibling, "blob_id", None)
    if isinstance(blob, str) and len(blob) == 40 and git_blob_sha1(path) != blob:
        return f"git blob id mismatch: {sibling.rfilename}"
    return None


def place_files(repo_id, revision, selected, destination, models_dir, make_entry, downloader=None, token=None):
    """Download exactly ``selected``, check every file, move them to ``destination`` and register them.

    ``make_entry(destination, files)`` builds the registry entry. On any problem
    nothing is left behind and nothing is registered. Returns the entry.
    """
    destination = Path(destination)
    partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
    if partial.exists():
        raise InstallationError(f"leftover partial download: {partial} (remove it and run again)")
    downloader = downloader if downloader is not None else default_downloader
    partial.mkdir(parents=True)
    moved = False
    try:
        try:
            downloader(repo_id=repo_id, revision=revision, local_dir=str(partial),
                       allow_patterns=[s.rfilename for s in selected], token=token)
        except InstallationError:
            raise
        except Exception as error:
            raise InstallationError(f"download failed: {type(error).__name__}: {_scrub(error, token)}") from error
        cache = partial / ".cache"
        if cache.exists():
            shutil.rmtree(cache)
        wanted = {s.rfilename: s for s in selected}
        present = {p.relative_to(partial).as_posix(): p for p in partial.rglob("*") if p.is_file()}
        problems = [f"missing after download: {n}" for n in sorted(set(wanted) - set(present))]
        problems += [f"unexpected file: {n}" for n in sorted(set(present) - set(wanted))]
        for name in sorted(set(wanted) & set(present)):
            problem = _verify_file(present[name], wanted[name])
            if problem:
                problems.append(problem)
        if problems:
            raise InstallationError("verification failed: " + "; ".join(problems[:10]))
        files = inventory(partial)
        if destination.exists():
            destination.rmdir()
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(partial, destination)
        moved = True
        entry = make_entry(destination, files)
        add_entry(models_dir, entry)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        if moved:
            shutil.rmtree(destination, ignore_errors=True)
        raise
    return entry


def install_model(decision_dir, models_dir=DEFAULT_MODELS_DIR, online=False, execute=False, allow_pickle=False,
                  max_gb=None, disk_margin=DEFAULT_DISK_MARGIN, environ=None, api=None, downloader=None,
                  find_spec=None, free_bytes=_free_bytes):
    """Plan or perform the download of a decided model. Returns a result dict."""
    environ = os.environ if environ is None else environ
    if execute and not online:
        raise InstallationError("--execute needs --online (the download uses the network)")
    kwargs = {"environ": environ, "free_bytes": free_bytes}
    if find_spec is not None:
        kwargs["find_spec"] = find_spec
    pre = preflight(decision_dir, models_dir, disk_margin, **kwargs)
    if pre["overall"] != READY:
        reason = "; ".join(c["detail"] for c in pre["checks"] if c["status"] == "FAIL") or pre["overall"]
        raise InstallationError(f"pre-flight is {pre['overall']}, not {READY}: {reason}")
    folder = Path(decision_dir)
    decision = load_decision(folder)
    manifest = json.loads((folder / MANIFEST_FILE).read_bytes().decode("utf-8-sig"))
    repo_id, revision = manifest["repo_id"], manifest["revision"]
    key = f"{repo_id}@{revision}"
    if find_entry(load_registry(models_dir), key) is not None:
        raise InstallationError(f"already registered: {key}")
    result = {"phase": PHASE_12_3, "mode": "offline_plan", "repo_id": repo_id, "revision": revision,
              "destination": pre["destination"], "allow_patterns": pre["allow_patterns"],
              "fallback_patterns": pre["fallback_patterns"], "estimated_download_gb": pre["estimated_download_gb"],
              "files": [], "total_bytes": None, "warnings": [], "downloaded": False}
    if not online:
        result["warnings"].append("offline plan from the manifest; add --online to list the exact files "
                                  "(metadata only), and --execute to download")
        return result
    if str(environ.get("HF_HUB_OFFLINE") or "").strip().lower() in ("1", "true", "yes", "on"):
        raise InstallationError("HF_HUB_OFFLINE is set; unset it to use the network")
    token = _token(environ)
    api = api if api is not None else default_api()
    try:
        info = api.model_info(repo_id, revision=revision, files_metadata=True, token=token)
    except InstallationError:
        raise
    except Exception as error:  # network / auth errors from huggingface_hub
        raise InstallationError(f"cannot list {repo_id}@{revision}: {type(error).__name__}: "
                                f"{_scrub(error, token)}") from error
    if getattr(info, "sha", None) != revision:
        raise InstallationError(f"the Hub reports revision {getattr(info, 'sha', None)!r}, not the pinned "
                                f"{revision}")
    selected, warnings = select_files(list(getattr(info, "siblings", None) or []), pre["allow_patterns"],
                                      pre["fallback_patterns"], allow_pickle)
    total = sum(s.size for s in selected if isinstance(getattr(s, "size", None), int))
    result.update({"mode": "online_plan", "files": [{"path": s.rfilename, "bytes": getattr(s, "size", None)}
                                                    for s in selected],
                   "total_bytes": total, "warnings": result["warnings"] + warnings})
    if max_gb is not None and total > max_gb * GB:
        raise InstallationError(f"download is {total / GB:.2f} GB, over --max-gb {max_gb:g}")
    try:
        free = free_bytes(models_dir)
    except OSError:
        free = None
    if free is not None and total * disk_margin > free:
        raise InstallationError(f"not enough disk space: need {total * disk_margin / GB:.2f} GB "
                                f"({total / GB:.2f} GB x {disk_margin:g}), {free / GB:.2f} GB free")
    if not execute:
        result["warnings"].append("nothing was downloaded; add --execute to download these files")
        return result
    entry = place_files(repo_id, revision, selected, pre["destination"], models_dir,
                        lambda path, files: build_entry(decision, manifest, path, files, allow_pickle, source="hub"),
                        downloader, token)
    result.update({"mode": "downloaded", "downloaded": True, "registry_key": entry["key"], "format": entry["format"]})
    return result


def render_install(result):
    lines = [f"# Model download ({result['mode']})", "", f"{result['repo_id']} at {result['revision']}",
             f"Destination: {result['destination']}"]
    if result["files"]:
        lines += ["", "Files:"] + [f"- {f['path']} ({f['bytes']} bytes)" for f in result["files"]]
        lines.append(f"Total: {result['total_bytes'] / GB:.3f} GB")
    elif result.get("estimated_download_gb") is not None:
        lines.append(f"Estimated download: {result['estimated_download_gb']} GB")
    lines += [f"Patterns: {', '.join(result['allow_patterns'])}"] if not result["files"] else []
    lines += [""] + [f"Note: {w}" for w in result["warnings"]]
    if result["downloaded"]:
        lines.append(f"Downloaded, verified and registered as {result['registry_key']}.")
    return "\n".join(lines) + "\n"
