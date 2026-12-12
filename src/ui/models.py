"""Phase 18.3: model views for the UI (read only).

Three read-only views over Stages 10-12: the model-family knowledge base
(Stage 11, static data), the models already registered on this machine
(Stage 12 registry file and folder sizes) and the detected hardware (Stage 10,
local only; may run ``nvidia-smi`` if present). Nothing goes online, nothing is
downloaded, installed, registered or removed. Re-hashing a model's files is
done only for ONE model, on request.
"""

import os

from src.model_discovery.hardware_fit import detect_hardware
from src.model_installation import manage, registry
from src.model_installation.preflight import InstallationError
from src.model_recommendation import knowledge_base as kb
from src.ui.state import UiError


def resolve_models_dir(repo_root, models_dir=None):
    return os.path.abspath(models_dir) if models_dir else os.path.join(os.path.abspath(repo_root), "models")


def families(modality=None, task=None, data_size=None):
    """Model families (and, with both modality and task, the baselines) of the Stage 11 knowledge base."""
    if data_size not in (None, "") and data_size not in kb.DATA_SIZES:
        raise UiError("data size must be one of: " + ", ".join(kb.DATA_SIZES))
    modality, task, data_size = modality or None, task or None, data_size or None
    found = [p.to_dict() for p in kb.list_families(modality, task)]
    result = {"modality": modality, "task": task, "families": found, "baselines": []}
    if modality and task:
        try:
            result["baselines"] = kb.baseline_dicts(modality, task, data_size)
        except kb.KnowledgeError as error:
            raise UiError(str(error))
    return result


def installed(models_dir):
    """Registered models and disk use (reads the registry file and folder sizes; hashes nothing)."""
    if not os.path.isdir(models_dir):
        return {"models_dir_found": False, "models": [], "usage": None}
    try:
        rows = registry.list_models(models_dir)
        usage = manage.disk_usage(models_dir)
    except InstallationError as error:
        raise UiError(str(error))
    gb = 1024 ** 3
    return {"models_dir_found": True, "models": rows,
            "usage": {"registered_gb": round(usage["registered_bytes"] / gb, 3),
                      "leftover_gb": round(usage["leftover_bytes"] / gb, 3),
                      "orphan_gb": round(usage["orphan_bytes"] / gb, 3),
                      "missing_folders": [r["key"] for r in usage["models"] if not r["present"]],
                      "partial_downloads": len(usage["leftovers"]["partial"]),
                      "orphan_folders": len(usage["leftovers"]["orphans"])}}


def check_model(models_dir, key):
    """Re-hash ONE registered model. Returns None when the key is not registered."""
    if not key or not os.path.isdir(models_dir):
        return None
    try:
        if registry.find_entry(registry.load_registry(models_dir), key) is None:
            return None
        problems = registry.check_registry(models_dir, key)[key]
    except InstallationError as error:
        raise UiError(str(error))
    return {"key": key, "ok": not problems, "problems": problems}


def hardware(repo_root, detect=None):
    detect = detect or detect_hardware
    return detect(disk_path=os.path.abspath(repo_root)).to_dict()
