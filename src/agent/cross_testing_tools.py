"""Read-only Stage 17 cross-testing tools for the agent (Phase 17.6).

Registered by ``create_default_tool_registry(include_crosstest=True)``.
The tools read paths inside the registry's allowed roots only. They never
write a fixtures folder, a run, a report or a sweep file, never run a stage
on a scenario, use no network, and return counts, statuses and relative names
only (no cell value, no absolute path). Writing (``make``, ``run``,
``report``, ``sweep --report``) stays a user command (``/crosstest`` in the
orchestrator or ``python -m src.cross_testing``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

CROSSTEST_TOOL_NAMES = ("crosstest_catalog", "crosstest_status", "crosstest_matrix", "crosstest_compare",
                        "crosstest_sweep")
_MAX_LIST = 30


def register_crosstest_tools(registry):
    """Add the read-only cross-testing tools to ``registry``."""
    roots = registry.allowed_roots

    def crosstest_catalog_tool(modality=None, task=None, tag=None):
        from src.cross_testing import catalog as cat

        rows = cat.list_scenarios(modality, task, tag)
        return {"count": len(rows), "scenarios": [{k: r[k] for k in ("id", "modality", "task", "metric", "edge_cases")}
                                                  for r in rows[:_MAX_LIST]],
                "coverage": cat.coverage(), "note": "Read-only: the catalog is data in the code."}

    def crosstest_status_tool(run_dir=None, fixtures_dir=None, base_run_dir=None):
        from src.cross_testing.pipeline import crosstest_status

        status = crosstest_status(_resolve_allowed_path(fixtures_dir, roots) if fixtures_dir else None,
                                  _resolve_allowed_path(run_dir, roots) if run_dir else None,
                                  _resolve_allowed_path(base_run_dir, roots) if base_run_dir else None)
        status["note"] = "Read-only: nothing was run or written."
        return status

    def crosstest_matrix_tool(run_dir):
        from src.cross_testing import matrix as mx

        matrix = mx.build_matrix(mx.load(_resolve_allowed_path(run_dir, roots)))
        matrix["note"] = "Read-only. untested = in the catalog but not in this run."
        return matrix

    def crosstest_compare_tool(base_run_dir, other_run_dir):
        from src.cross_testing import matrix as mx

        result = mx.compare_runs(mx.load(_resolve_allowed_path(base_run_dir, roots)),
                                 mx.load(_resolve_allowed_path(other_run_dir, roots)))
        for key in ("status_changes", "score_changes", "regressions", "improvements"):
            result[key] = result[key][:_MAX_LIST]
        result["note"] = "Read-only. base is the earlier run."
        return result

    def crosstest_sweep_tool(data_dir, spec=None):
        from src.cross_testing import sweep as sw

        report = sw.sweep_datasets(_resolve_allowed_path(data_dir, roots),
                                   sw.load_spec(_resolve_allowed_path(spec, roots)) if spec else None)
        report["datasets"] = report["datasets"][:_MAX_LIST]
        report["note"] = "Read-only: column names and counts only, no cell value; nothing was trained or written."
        return report

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    registry.register(ToolDefinition(
        name="crosstest_catalog",
        description=("List the Stage 17 test scenarios (modality, task, metric, edge cases) and the coverage of the "
                     "catalog. Read-only."),
        parameters={"type": "object", "properties": {
            "modality": {"type": "string", "enum": ["tabular", "text", "image", "audio", "video", "multimodal"]},
            "task": {"type": "string", "enum": ["binary_classification", "multiclass_classification", "regression"]},
            "tag": {"type": "string", "minLength": 1, "maxLength": 50}}, "additionalProperties": False},
        handler=crosstest_catalog_tool, read_only=True))
    registry.register(ToolDefinition(
        name="crosstest_status",
        description=("One-stop status of cross-testing: catalog, a fixtures folder, a run, its guard and an optional "
                     "comparison, and whether the evidence is complete. Reads paths inside the allowed roots only. "
                     "Read-only."),
        parameters={"type": "object", "properties": {"run_dir": path, "fixtures_dir": path, "base_run_dir": path},
                    "additionalProperties": False},
        handler=crosstest_status_tool, read_only=True))
    registry.register(ToolDefinition(
        name="crosstest_matrix",
        description="Modality by task result matrix of a cross-testing run, with edge cases. Read-only.",
        parameters={"type": "object", "properties": {"run_dir": path}, "required": ["run_dir"],
                    "additionalProperties": False},
        handler=crosstest_matrix_tool, read_only=True))
    registry.register(ToolDefinition(
        name="crosstest_compare",
        description="Compare two cross-testing runs: status changes, score changes, regressions. Read-only.",
        parameters={"type": "object", "properties": {"base_run_dir": path, "other_run_dir": path},
                    "required": ["base_run_dir", "other_run_dir"], "additionalProperties": False},
        handler=crosstest_compare_tool, read_only=True))
    registry.register(ToolDefinition(
        name="crosstest_sweep",
        description=("Check the CSV datasets under a folder for compatibility (readable, modality, target and task, "
                     "missing values, duplicates, media files, train/test pairs). Column names and counts only. "
                     "Read-only; nothing is trained."),
        parameters={"type": "object", "properties": {"data_dir": path, "spec": path}, "required": ["data_dir"],
                    "additionalProperties": False},
        handler=crosstest_sweep_tool, read_only=True))
    return registry
