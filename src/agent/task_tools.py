"""Read-only multi-table task tools for the agent (Phase 19).

Registered by ``create_default_tool_registry(include_task=True)``.
``task_data_map`` scans a data folder inside the allowed roots and returns
tables, keys, relations and the join plan (column names and counts only, no
cell value). ``task_spec_show`` reads a result folder written by
``/task understand``. Neither writes a file or calls a model.
"""

import json
from pathlib import Path

from src.agent.tools import ToolDefinition, _resolve_allowed_path

TASK_TOOL_NAMES = ("task_data_map", "task_spec_show")
_MAX_COLUMNS = 60


def register_task_tools(registry):
    roots = registry.allowed_roots

    def task_data_map_tool(data_dir, sample_rows=20000):
        from src.task_intelligence.schema import build_data_map, join_plan

        folder = _resolve_allowed_path(data_dir, roots)
        dm = build_data_map(folder, sample_rows=int(sample_rows), exact_rows=False)
        tables = {}
        for t in dm.tables:
            if t.name in tables:
                tables[t.name]["splits"].append(t.split)
                continue
            tables[t.name] = {"role": t.role, "primary_key": t.primary_key, "splits": [t.split],
                              "columns": t.column_names[:_MAX_COLUMNS], "n_columns": len(t.columns)}
        return {"main_table": dm.main_table, "id_column": dm.id_column, "target_candidates": dm.target_columns,
                "submission_columns": dm.submission_columns, "tables": tables,
                "relations": [f"{r.child_table}.{r.child_column} -> {r.parent_table}.{r.parent_column}"
                              for r in dm.relations],
                "join_plan": join_plan(dm), "warnings": dm.warnings,
                "note": "Read-only: found by code from a sample; no cell value is returned."}

    def task_spec_show_tool(out_dir):
        folder = _resolve_allowed_path(out_dir, roots)
        spec_path = Path(folder) / "competition_spec.json"
        if not spec_path.is_file():
            raise FileNotFoundError("competition_spec.json not found; run /task understand first")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        meta = spec.get("metadata", {})
        return {"name": spec.get("name"), "task_type": meta.get("task_type_detail") or spec.get("task_type"),
                "target_column": spec.get("target_column"), "id_column": spec.get("id_column"),
                "evaluation_metric": spec.get("evaluation_metric"), "metric_direction": spec.get("metric_direction"),
                "classes": meta.get("classes"), "prediction_kind": meta.get("prediction_kind"),
                "policies": meta.get("policies"), "rules": spec.get("constraints"),
                "field_sources": meta.get("field_sources"),
                "needs_review": [i.get("message") for i in spec.get("issues", []) if i.get("resolution_required")],
                "join_plan": meta.get("multi_table", {}).get("join_plan"),
                "note": "Read-only: saved result of /task understand."}

    folder = {"type": "string", "minLength": 1, "maxLength": 4096}
    registry.register(ToolDefinition(
        name="task_data_map",
        description=("Map a competition data folder with several related CSV tables: main table, id, target candidates, "
                     "lookup and child tables, keys, relations and the join plan. Found by code. Read-only."),
        parameters={"type": "object", "properties": {
            "data_dir": folder, "sample_rows": {"type": "integer", "minimum": 1000, "maximum": 200000}},
            "required": ["data_dir"], "additionalProperties": False},
        handler=task_data_map_tool, read_only=True))
    registry.register(ToolDefinition(
        name="task_spec_show",
        description=("Show the saved task understanding (task type, target, id, metric, classes, submission kind, rules, "
                     "fields that need review) from a /task understand result folder. Read-only."),
        parameters={"type": "object", "properties": {"out_dir": folder}, "required": ["out_dir"],
                    "additionalProperties": False},
        handler=task_spec_show_tool, read_only=True))
    return registry
