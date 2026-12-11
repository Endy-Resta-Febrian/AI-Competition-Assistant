"""Notebook and experiment management (Stage 15).

Phase 15.6: the one-stop report (``pipeline.py``), the read-only agent tools and ``/experiments``.

Phase 15.5: lineage, tag queries and stale records (``lineage.py``); reads only.

Phase 15.4: the notebook guard (``notebook_guard.py``): checks a notebook without running it.

Phase 15.3: notebooks written from the records (``notebooks.py``); never executed.

Phase 15.2: reproducibility manifests and their verification (``reproducibility.py``).

Phase 15.1: the experiment registry (``registry.py``): a local, append-only,
hash-chained index of Stage 13 runs, Stage 14 predictions and submissions,
with the environment they were made in (``environment.py``), tags and notes.
It reads the folders it indexes and changes nothing there. Notebooks are
written, never executed, by this stage.
"""

from src.experiment_management.environment import capture_environment, diff_environments, environment_sha
from src.experiment_management.pipeline import build_report, render_summary, run_stage15_report
from src.experiment_management.lineage import build_lineage, query_items, stale_records, trace
from src.experiment_management.notebook_guard import check_notebook, check_notebook_dict, write_guard_report
from src.experiment_management.notebooks import (
    NotebookError,
    build_notebook,
    generate_notebook,
    read_notebook,
    write_notebook,
)
from src.experiment_management.reproducibility import (
    ReproError,
    build_manifest,
    read_manifest,
    reproduce_steps,
    verify_manifest,
    write_manifest,
)
from src.experiment_management.registry import (
    RegistryError,
    current_items,
    get_item,
    list_items,
    note_item,
    read_environment,
    read_registry,
    register,
    scan,
    sync,
    tag_item,
    verify_registry,
)

__all__ = ["build_report", "render_summary", "run_stage15_report", "build_lineage", "query_items", "stale_records", "trace", "check_notebook", "check_notebook_dict", "write_guard_report", "NotebookError", "build_notebook", "generate_notebook", "read_notebook", "write_notebook",
           "RegistryError", "ReproError", "build_manifest", "read_manifest", "reproduce_steps", "verify_manifest",
           "write_manifest", "capture_environment", "current_items", "diff_environments", "environment_sha",
           "get_item", "list_items", "note_item", "read_environment", "read_registry", "register", "scan", "sync",
           "tag_item", "verify_registry"]
