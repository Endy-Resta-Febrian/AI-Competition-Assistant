"""Read-only Stage 18 user-interface tools for the agent (Phase 18.6).

Registered by ``create_default_tool_registry(include_ui=True)``.
The tools read paths inside the registry's allowed roots only. They never
start a job, never start the server, never write a file, use no network, and
return counts, statuses and relative names only (no cell value, no absolute
path). Starting jobs stays a user action (``/ui serve --allow-run`` in the
orchestrator or ``python -m src.ui serve --allow-run``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

UI_TOOL_NAMES = ("ui_overview", "ui_status", "ui_datasets")
_MAX_LIST = 50


def register_ui_tools(registry):
    """Add the read-only user-interface tools to ``registry``."""
    roots = registry.allowed_roots

    def repo_dir(path):
        from src.ui.state import default_repo_root

        return _resolve_allowed_path(path or default_repo_root(), roots)

    def ui_overview_tool(repo=None):
        from src.ui.state import project_overview

        data = project_overview(repo_dir(repo))
        data["note"] = "Read-only: the stage table of docs/ROADMAP.md and which packages are installed."
        return data

    def ui_status_tool(repo=None, data_dir=None, models_dir=None, runs_dir=None, registry_dir=None, graph_dir=None, vault_dir=None):
        from src.ui.status import ui_status

        pick = lambda value: _resolve_allowed_path(value, roots) if value else None
        data = ui_status(repo_dir(repo), pick(data_dir), pick(models_dir), pick(runs_dir), pick(registry_dir), pick(graph_dir), pick(vault_dir))
        data["note"] = "Read-only: nothing was started or written."
        return data

    def ui_datasets_tool(data_dir, path=None):
        from src.ui import datasets as ds

        folder = _resolve_allowed_path(data_dir, roots)
        if path:
            record = ds.dataset_detail(folder, path)
            if record is None:
                raise ValueError("dataset not found in the data folder")
            return dict(record, note="Read-only: column names and counts only, no cell value.")
        listing = ds.list_datasets(folder)
        listing["files"] = listing["files"][:_MAX_LIST]
        listing["note"] = "Read-only: relative names and sizes only."
        return listing

    folder = {"type": "string", "minLength": 1, "maxLength": 4096}
    registry.register(ToolDefinition(
        name="ui_overview",
        description="Stage table of the project (READY / NEXT / PENDING) and which stage packages are installed. Read-only.",
        parameters={"type": "object", "properties": {"repo": folder}, "additionalProperties": False},
        handler=ui_overview_tool, read_only=True))
    registry.register(ToolDefinition(
        name="ui_status",
        description=("One-stop status of the user interface: stages, data and models folders, competitions, jobs by status, "
                     "and whether the experiment registry and knowledge graph are set. Reads paths inside the allowed roots "
                     "only. Read-only."),
        parameters={"type": "object", "properties": {k: folder for k in (
            "repo", "data_dir", "models_dir", "runs_dir", "registry_dir", "graph_dir", "vault_dir")}, "additionalProperties": False},
        handler=ui_status_tool, read_only=True))
    registry.register(ToolDefinition(
        name="ui_datasets",
        description=("List the CSV files of a data folder, or inspect one of them (rows, columns, modality, detected target "
                     "and task, checks; never a cell value). Read-only."),
        parameters={"type": "object", "properties": {"data_dir": folder, "path": {"type": "string", "minLength": 1, "maxLength": 1024}},
                    "required": ["data_dir"], "additionalProperties": False},
        handler=ui_datasets_tool, read_only=True))
    return registry
