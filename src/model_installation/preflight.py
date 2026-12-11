"""Install pre-flight (Stage 12, Phase 12.1).

Reads a Stage 11 decision folder (``model_decision.json`` +
``install_manifest.json``), re-verifies it, and answers one question
before anything is installed: *can this model be installed here, and
how?* Nothing is downloaded or written into the models folder.

Checks (each PASS / WARN / FAIL / NOT_APPLICABLE):

* ``decision_verified``  ``verify_decision`` passes (hashes of the
  manifest, the recommendation and the Stage 10 report still match);
* ``manifest_matches``  the manifest names the same model and revision
  as the decision, with a known status;
* ``revision_pinned``  a Hub model has a 40-character commit sha;
* ``repo_id_safe``  the repo id cannot escape the models folder;
* ``destination``  the target folder is new or empty;
* ``disk_space``  free space covers the estimated download with a margin
  (an unknown estimate is a WARN, never a pass);
* ``gated_access``  a gated model needs a Hugging Face token (only its
  presence is checked, it is never read into a report);
* ``local_weights``  weights already on disk can be reused;
* ``downloader``  ``huggingface_hub`` is installed (needed from 12.3);
* ``dependencies``  a baseline's Python packages can be imported.

Overall: ``READY_TO_DOWNLOAD``, ``REUSE_LOCAL``, ``NOTHING_TO_INSTALL``
(baseline with its packages present) or ``BLOCKED``. Standard library
only; no network.
"""

import importlib.util
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.model_recommendation.decision import MANIFEST_FILE, DecisionError, load_decision, verify_decision

PHASE_12_1 = "12.1"
PREFLIGHT_SCHEMA = "aica-install-preflight/1"
RESULT_FILE = "install_preflight.json"
SUMMARY_FILE = "install_preflight.md"
PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "NOT_APPLICABLE"
READY, REUSE, NOTHING, BLOCKED = "READY_TO_DOWNLOAD", "REUSE_LOCAL", "NOTHING_TO_INSTALL", "BLOCKED"
DEFAULT_MODELS_DIR = "models"
DEFAULT_DISK_MARGIN = 1.25
MANIFEST_STATUSES = ("PENDING_STAGE_12", "NOTHING_TO_DOWNLOAD")
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
IMPORT_NAMES = {"scikit-learn": "sklearn", "pillow": "PIL", "opencv-python": "cv2", "pyyaml": "yaml",
                "torch": "torch", "lightgbm": "lightgbm", "catboost": "catboost", "xgboost": "xgboost"}
WEIGHT_SUFFIXES = (".safetensors",)
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt")


class InstallationError(ValueError):
    """The decision folder cannot be read or the output cannot be written."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def safe_destination(models_dir, repo_id, revision):
    """``<models_dir>/<owner>--<name>/<revision>``; raises if the pieces are not plain names."""
    if not isinstance(repo_id, str) or not REPO_RE.match(repo_id) or ".." in repo_id:
        raise InstallationError(f"unsafe repo id: {repo_id!r}")
    if not isinstance(revision, str) or not SHA_RE.match(revision):
        raise InstallationError(f"revision is not a 40-character commit sha: {revision!r}")
    root = Path(models_dir).resolve()
    target = (root / repo_id.replace("/", "--") / revision).resolve()
    if root != target and root not in target.parents:
        raise InstallationError("destination would leave the models folder")
    return target


def _free_bytes(path):
    probe = Path(path).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _gated_state(value):
    """'open', 'gated' or 'unknown' from the Stage 10 gated field (False / 'none' / 'manual' / 'auto' ...)."""
    if value is None or value is False:
        return "open"
    if value is True:
        return "gated"
    text = str(value).strip().lower()
    if text in ("", "none", "false", "no", "open"):
        return "open"
    if text in ("unknown", "null"):
        return "unknown"
    return "gated"


def _token_present(environ):
    return any(str(environ.get(name) or "").strip() for name in TOKEN_VARIABLES)


def _import_name(package):
    key = str(package).split("[")[0].split("=")[0].split("<")[0].split(">")[0].strip()
    return IMPORT_NAMES.get(key.lower(), key.lower().replace("-", "_"))


def _local_weights(path):
    folder = Path(path)
    if not folder.is_dir():
        return None
    files = sorted(p.name for p in folder.rglob("*") if p.is_file())
    safe = [f for f in files if f.lower().endswith(WEIGHT_SUFFIXES)]
    pickle = [f for f in files if f.lower().endswith(PICKLE_SUFFIXES)]
    return {"files": len(files), "safetensors": safe[:20], "pickle": pickle[:20]}


def evaluate(decision, manifest, models_dir=DEFAULT_MODELS_DIR, disk_margin=DEFAULT_DISK_MARGIN, environ=None,
             find_spec=importlib.util.find_spec, free_bytes=_free_bytes):
    """Pure pre-flight on an already verified decision and manifest. Returns the result dict."""
    environ = os.environ if environ is None else environ
    checks = []
    choice = decision.get("choice") or {}
    status = manifest.get("status")
    problems = []
    if manifest.get("schema") != "aica-install-manifest/1":
        problems.append("unknown manifest schema")
    if status not in MANIFEST_STATUSES:
        problems.append(f"manifest status {status!r} is not one of {', '.join(MANIFEST_STATUSES)}")
    if choice.get("kind") == "baseline":
        if manifest.get("baseline_id") != choice.get("baseline_id"):
            problems.append("manifest baseline differs from the decision")
    else:
        if manifest.get("repo_id") != choice.get("repo_id"):
            problems.append("manifest repo id differs from the decision")
        if manifest.get("revision") != choice.get("revision"):
            problems.append("manifest revision differs from the decision")
    checks.append(_check("manifest_matches", FAIL if problems else PASS, "; ".join(problems) or
                         "manifest and decision name the same choice"))
    result = {"schema": PREFLIGHT_SCHEMA, "phase": PHASE_12_1, "created_at": _now(), "overall": BLOCKED,
              "choice": dict(choice), "destination": None, "download_needed": False, "estimated_download_gb": None,
              "allow_patterns": list(manifest.get("allow_patterns") or []),
              "fallback_patterns": list(manifest.get("fallback_patterns") or []), "checks": checks,
              "next_steps": []}
    if choice.get("kind") == "baseline":
        missing = []
        for package in manifest.get("dependencies") or []:
            if find_spec(_import_name(package)) is None:
                missing.append(str(package))
        checks.append(_check("dependencies", WARN if missing else PASS,
                             ("not importable here: " + ", ".join(missing)) if missing else
                             "every package of the baseline can be imported"))
        if not any(c["status"] == FAIL for c in checks):
            result["overall"] = NOTHING
            result["next_steps"] = (["install the missing packages into the project environment: "
                                     + ", ".join(missing)] if missing else []) + [
                "no weights to install; Stage 13 trains this baseline"]
        return result
    repo_id, revision = manifest.get("repo_id"), manifest.get("revision")
    local_path = manifest.get("local_path")
    local = bool(manifest.get("weights_available_locally"))
    if local:
        checks.append(_check("revision_pinned", SKIP, "local weights; no Hub revision needed"))
    elif isinstance(revision, str) and SHA_RE.match(revision):
        checks.append(_check("revision_pinned", PASS, revision))
    else:
        checks.append(_check("revision_pinned", FAIL, f"revision {revision!r} is not a 40-character commit sha"))
    destination = None
    if local:
        checks.append(_check("repo_id_safe", SKIP, "no download"))
    else:
        try:
            destination = safe_destination(models_dir, repo_id, revision)
            checks.append(_check("repo_id_safe", PASS, str(destination)))
        except InstallationError as error:
            checks.append(_check("repo_id_safe", FAIL, str(error)))
    if destination is not None:
        result["destination"] = str(destination)
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            checks.append(_check("destination", FAIL, f"not empty: {destination} (already installed? use a new "
                                                      "models folder or remove it yourself)"))
        else:
            checks.append(_check("destination", PASS, "new or empty"))
    else:
        checks.append(_check("destination", SKIP, "no download target"))
    estimate = manifest.get("estimated_download_gb")
    result["estimated_download_gb"] = estimate
    if local:
        checks.append(_check("disk_space", SKIP, "no download"))
    elif isinstance(estimate, (int, float)) and not isinstance(estimate, bool) and estimate >= 0:
        need = float(estimate) * float(disk_margin)
        try:
            free = free_bytes(models_dir) / 1024 ** 3
        except OSError as error:
            checks.append(_check("disk_space", WARN, f"free space unknown ({error})"))
        else:
            ok = free >= need
            checks.append(_check("disk_space", PASS if ok else FAIL,
                                 f"{free:.1f} GB free, need {need:.1f} GB ({estimate:g} GB x {disk_margin:g})"))
    else:
        checks.append(_check("disk_space", WARN, "download size unknown; the file list is read in Phase 12.3"))
    if local:
        checks.append(_check("gated_access", SKIP, "no download"))
    elif _gated_state(manifest.get("gated")) == "unknown":
        checks.append(_check("gated_access", WARN, f"gated status unknown ({manifest.get('gated')!r}); set "
                                                  "HF_TOKEN if the download is refused"))
    elif _gated_state(manifest.get("gated")) == "gated":
        if _token_present(environ):
            checks.append(_check("gated_access", PASS, "a Hugging Face token is set (value not read)"))
        else:
            checks.append(_check("gated_access", FAIL, "gated model: set HF_TOKEN after accepting the terms on "
                                                      "the model page"))
    else:
        checks.append(_check("gated_access", PASS, "not gated"))
    reuse = None
    if local:
        reuse = _local_weights(local_path) if local_path else None
        if reuse is None:
            checks.append(_check("local_weights", FAIL, f"local path is not a folder: {local_path}"))
        elif reuse["safetensors"]:
            checks.append(_check("local_weights", PASS, f"{len(reuse['safetensors'])} safetensors file(s) in "
                                                       f"{local_path}"))
        elif reuse["pickle"]:
            checks.append(_check("local_weights", WARN, "only pickle weights (.bin / .pt): loading can run code; "
                                                       "convert to safetensors if you can"))
        else:
            checks.append(_check("local_weights", FAIL, f"no weight files found in {local_path}"))
        result["local_weights"] = reuse
    else:
        checks.append(_check("local_weights", SKIP, "weights are not local"))
    if local:
        checks.append(_check("downloader", SKIP, "no download"))
    elif find_spec("huggingface_hub") is None:
        checks.append(_check("downloader", WARN, "huggingface_hub is not installed; needed from Phase 12.3 "
                                                 "(pip install huggingface_hub)"))
    else:
        checks.append(_check("downloader", PASS, "huggingface_hub is installed"))
    failed = [c for c in checks if c["status"] == FAIL]
    if failed:
        result["overall"] = BLOCKED
        result["next_steps"] = [f"fix {c['check']}: {c['detail']}" for c in failed]
    elif local:
        result["overall"] = REUSE
        result["next_steps"] = [f"register the local weights in {local_path} (Phase 12.2); nothing to download"]
    else:
        result["overall"] = READY
        result["download_needed"] = True
        result["next_steps"] = ["download is a separate, explicit step (Phase 12.3); nothing was downloaded"]
    return result


def preflight(decision_dir, models_dir=DEFAULT_MODELS_DIR, disk_margin=DEFAULT_DISK_MARGIN, check_sources=True,
              environ=None, find_spec=importlib.util.find_spec, free_bytes=_free_bytes):
    """Verify the decision folder, then evaluate it. A folder that does not verify is BLOCKED."""
    folder = Path(decision_dir)
    problems = verify_decision(folder, check_sources=check_sources)
    if problems:
        return {"schema": PREFLIGHT_SCHEMA, "phase": PHASE_12_1, "created_at": _now(), "overall": BLOCKED,
                "choice": None, "destination": None, "download_needed": False, "estimated_download_gb": None,
                "allow_patterns": [], "fallback_patterns": [],
                "checks": [_check("decision_verified", FAIL, "; ".join(problems))],
                "next_steps": ["re-run 'decide' (Stage 11) or restore the decision folder; do not edit its files"]}
    try:
        decision = load_decision(folder)
        manifest = json.loads((folder / MANIFEST_FILE).read_bytes().decode("utf-8-sig"))
    except (DecisionError, ValueError, OSError) as error:
        raise InstallationError(str(error)) from error
    if not isinstance(manifest, dict):
        raise InstallationError("install_manifest.json is not a JSON object")
    result = evaluate(decision, manifest, models_dir, disk_margin, environ, find_spec, free_bytes)
    result["checks"].insert(0, _check("decision_verified", PASS, "hashes match" if check_sources else
                                      "manifest hash matches (sources not re-hashed)"))
    result["decision"] = str(folder)
    return result


def render_preflight(result):
    lines = ["# Install Pre-flight", "", f"Phase {result['phase']}, {result['created_at']}.", "",
             f"**Overall: {result['overall']}**"]
    choice = result.get("choice") or {}
    if choice.get("kind") == "baseline":
        lines.append(f"Choice: non-pretrained baseline {choice.get('baseline_id')}")
    elif choice:
        lines.append(f"Choice: {choice.get('repo_id')} at {choice.get('revision')}")
    if result.get("destination"):
        lines.append(f"Destination: {result['destination']}")
    lines += ["", "| Check | Status | Detail |", "|---|---|---|"]
    for check in result["checks"]:
        lines.append(f"| {check['check']} | {check['status']} | {str(check['detail']).replace('|', '/')} |")
    lines += ["", "Next:"] + [f"- {step}" for step in result["next_steps"]]
    lines.append("")
    lines.append("Nothing was downloaded or installed.")
    return "\n".join(lines) + "\n"


def _write_lf(path, text):
    Path(path).write_bytes(text.encode("utf-8"))


def write_preflight(result, output_dir):
    folder = Path(output_dir)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise InstallationError(f"output folder must be new or empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    _write_lf(folder / RESULT_FILE, json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    _write_lf(folder / SUMMARY_FILE, render_preflight(result))
    return {"result": str(folder / RESULT_FILE), "summary": str(folder / SUMMARY_FILE)}
