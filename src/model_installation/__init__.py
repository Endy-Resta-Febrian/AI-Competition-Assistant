"""Model installation and local runtime components (Stage 12).

Phase 12.1: ``preflight`` (``preflight.py``) re-verifies a Stage 11
decision folder and checks whether its model can be installed on this
machine (pinned revision, safe destination, disk space, gated token,
local weights, downloader, baseline packages). It answers
READY_TO_DOWNLOAD, REUSE_LOCAL, NOTHING_TO_INSTALL or BLOCKED. Nothing
is downloaded or installed; standard library only.

Phase 12.2: ``register_local`` (``registry.py``) records weights that
already exist on disk in ``<models-dir>/registry.json`` (path, file list
with size and SHA-256, license, decision hash) without copying anything;
``check_registry`` re-hashes them before use; ``list_models`` shows the
registry. Pickle-only weights are refused unless allowed.

Phase 12.3: ``install_model`` (``download.py``) downloads the decided
model with ``huggingface_hub``: offline plan by default, ``online`` lists
the files of the pinned revision (metadata only), ``online`` + ``execute``
downloads exactly those files into a partial folder, verifies every file
(size, SHA-256 / git blob id), moves it into the models folder and
registers it. Nothing is registered when a step fails.

Phase 12.4: ``verify_model`` (``verify.py``) checks a registered model:
files still match their SHA-256, every ``.safetensors`` header is valid
(tensor ranges inside the file, sizes equal shape x dtype, no overlap;
a truncated download fails), ``config.json`` parses, Python / pickle
files are warned about; ``smoke`` also opens the weights with the
``safetensors`` library. Read-only; no inference, no model code.

Phase 12.5: ``disk_usage``, ``remove_model`` and ``clean_leftovers``
(``manage.py``). Removal is a dry run unless ``execute`` and the exact
key as ``confirm``; downloaded models lose their folder (only inside the
models folder, never a link, nothing unregistered), weights registered in
place are never deleted, only unregistered. Interrupted downloads can be
cleaned; unregistered folders are only reported.

Phase 12.6: ``run_install_report`` (``pipeline.py``, CLI ``report``) runs
the pre-flight, the download when asked (``online`` + ``execute``),
registration of local weights when asked, and the verification, and
writes ``stage12_report.json`` / ``stage12_summary.md``. Read-only agent
tools (``src/agent/model_installation_tools.py``) and the orchestrator
command ``/model-install`` cover the checks; installing, removing and
cleaning stay user commands.
"""

from src.model_installation.download import install_model, render_install, select_files
from src.model_installation.verify import read_safetensors_header, verify_model
from src.model_installation.pipeline import run_install_report
from src.model_installation.manage import clean_leftovers, disk_usage, remove_model
from src.model_installation.registry import (
    check_entry,
    check_registry,
    list_models,
    load_registry,
    register_local,
)
from src.model_installation.preflight import (
    BLOCKED,
    NOTHING,
    READY,
    REUSE,
    InstallationError,
    evaluate,
    preflight,
    render_preflight,
    safe_destination,
    write_preflight,
)

__all__ = ["run_install_report", "clean_leftovers", "disk_usage", "remove_model", "read_safetensors_header", "verify_model", "install_model", "render_install", "select_files", "check_entry", "check_registry", "list_models", "load_registry", "register_local",
           "BLOCKED", "NOTHING", "READY", "REUSE", "InstallationError", "evaluate", "preflight",
           "render_preflight", "safe_destination", "write_preflight"]
