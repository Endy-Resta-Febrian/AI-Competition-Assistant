"""Read-only Stage 9 multimodal tools for the agent (Phase 9.6).

Registered by ``create_default_tool_registry(include_multimodal=True)``.
Both tools only read files inside the registry's allowed roots; running
the full pipeline (which writes files) stays a user command
(``/multimodal`` in the orchestrator or
``python -m src.multimodal.multimodal_pipeline``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

MULTIMODAL_TOOL_NAMES = ("detect_multimodal_dataset",
                         "summarize_multimodal_run")
_MAX_LIST = 20


def _summarize_report(report):
    selection = report.get("selection") or {}
    submission = report.get("submission") or {}
    return {
        "phase": report.get("phase"),
        "status": report.get("status"),
        "source_kind": report.get("source_kind"),
        "rows": report.get("rows"),
        "classes": (report.get("classes") or [])[:_MAX_LIST],
        "modalities": report.get("modalities"),
        "chosen_strategy": report.get("chosen_strategy"),
        "chosen_family": report.get("chosen_family"),
        "selection_reason": selection.get("reason"),
        "cautions": selection.get("cautions", []),
        "valid_evaluation": report.get("valid_evaluation"),
        "missing_combinations": (report.get("missing_combinations")
                                 or [])[:_MAX_LIST],
        "per_modality": (report.get("per_modality") or [])[:_MAX_LIST],
        "neural": report.get("neural"),
        "submission_rows": submission.get("rows"),
        "submission_path": (report.get("paths") or {}).get("submission"),
        "warnings": (report.get("warnings") or [])[:_MAX_LIST],
        "disclaimer": report.get("disclaimer"),
    }


def register_multimodal_tools(registry):
    """Add the read-only multimodal tools to ``registry``."""
    roots = registry.allowed_roots

    def detect_multimodal_dataset_tool(path, id_column=None,
                                       label_column=None,
                                       split_column=None):
        from src.multimodal.multimodal_pipeline import (
            route_multimodal_dataset,
        )

        resolved = _resolve_allowed_path(path, roots)
        kwargs = {}
        if resolved.is_file():
            kwargs = {"id_column": id_column, "label_column": label_column,
                      "split_column": split_column}
        return route_multimodal_dataset(resolved, **kwargs)

    def summarize_multimodal_run_tool(path):
        from src.multimodal.multimodal_pipeline import (
            load_multimodal_pipeline_report,
        )

        resolved = _resolve_allowed_path(path, roots)
        if not resolved.is_dir():
            raise NotADirectoryError(
                "path must be a multimodal pipeline output folder.")
        return _summarize_report(load_multimodal_pipeline_report(resolved))

    column = {"type": "string", "minLength": 1, "maxLength": 256}
    registry.register(ToolDefinition(
        name="detect_multimodal_dataset",
        description=(
            "Detect the modalities (text, image, audio, video, tabular) of "
            "a CSV manifest, a per-sample folder, or a Stage 9 output "
            "folder, and say which pipeline fits. Read-only."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1,
                         "maxLength": 4096,
                         "description": "Manifest or folder inside an "
                                        "allowed filesystem root."},
                "id_column": dict(column),
                "label_column": dict(column),
                "split_column": dict(column),
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=detect_multimodal_dataset_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="summarize_multimodal_run",
        description=(
            "Summarise a finished Stage 9 multimodal pipeline run: chosen "
            "fusion strategy, validation metrics, per-modality scores, "
            "errors per missing-modality combination, submission. "
            "Read-only."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1,
                         "maxLength": 4096,
                         "description": "Pipeline output folder inside an "
                                        "allowed filesystem root."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=summarize_multimodal_run_tool,
        read_only=True,
    ))
    return registry
