"""Read-only Stage 13 shared training tools for the agent (Phase 13.6).

Registered by ``create_default_tool_registry(include_shared_training=True)``.
The tools never train, never use the network and never write a file.
They read paths inside the registry's allowed roots only. Starting,
resuming and stopping runs, scoring into a run folder, and splitting
data (which writes files) stay user commands (``/shared-training`` in the
orchestrator or ``python -m src.shared_training``). The test split is
never scored by an agent tool.
"""

from pathlib import Path

from src.agent.tools import ToolDefinition, _resolve_allowed_path

SHARED_TRAINING_TOOL_NAMES = ("validate_run_spec", "plan_training_run", "check_split_leakage", "score_predictions",
                              "compare_training_runs")
_MAX_LIST = 20


def register_shared_training_tools(registry):
    """Add the read-only shared training tools to ``registry``."""
    roots = registry.allowed_roots

    def _checks(items):
        return [{"check": c["check"], "status": c["status"], "detail": c["detail"]} for c in items][:_MAX_LIST]

    def validate_run_spec_tool(spec, models_dir=None):
        from src.shared_training.contract import load_spec, validate_spec

        models = _resolve_allowed_path(models_dir, roots) if models_dir else None
        result = validate_spec(load_spec(_resolve_allowed_path(spec, roots)), models, base_dir=Path.cwd())
        return {"ok": result["ok"], "checks": _checks(result["checks"]),
                "note": "Read-only check. Nothing was created or trained."}

    def plan_training_run_tool(spec, models_dir=None, ram_gb=None, gpu_vram_gb=None):
        from src.model_discovery.hardware_fit import hardware_from_mapping
        from src.shared_training.adapters import plan_run
        from src.shared_training.contract import load_spec

        declared = {k: v for k, v in (("ram_gb", ram_gb), ("gpu_vram_gb", gpu_vram_gb)) if v is not None}
        hardware = hardware_from_mapping(declared) if declared else None
        models = _resolve_allowed_path(models_dir, roots) if models_dir else None
        plan = plan_run(load_spec(_resolve_allowed_path(spec, roots)), models, Path.cwd(), hardware)
        resources = plan.get("resources") or {}
        return {"ready": plan["ready"], "checks": _checks(plan["checks"]), "entry": plan.get("entry"),
                "config_ignored": sorted((plan.get("config") or {}).get("ignored", {}))[:_MAX_LIST],
                "memory": resources.get("memory"), "verdict": resources.get("verdict"),
                "time_hours": (resources.get("time") or {}).get("hours_total"),
                "note": "Dry run: nothing was written or trained. Estimates are orders of magnitude."}

    def check_split_leakage_tool(manifest, split_column="split", id_column=None, label_column=None,
                                 group_column=None, time_column=None, content_column=None):
        from src.shared_training.splits import check_leakage, make_split, read_manifest

        columns, rows = read_manifest(_resolve_allowed_path(manifest, roots), id_column)
        assignment = make_split(columns, rows, "manifest", 0, split_column=split_column)
        result = check_leakage(rows, assignment, label_column, group_column, time_column, content_column)
        return {"ok": result["ok"], "checks": _checks(result["checks"])}

    def score_predictions_tool(predictions, task, split="validation", metric=None, positive_label=None):
        from src.shared_training.evaluation import evaluate_predictions

        if str(split).strip().lower() in ("test", "testing"):
            raise PermissionError("the test split is scored by the user for one final result, not by an agent tool")
        summary = evaluate_predictions(_resolve_allowed_path(predictions, roots), task, split, metric, (),
                                       positive_label)
        return {"task_type": summary["task_type"], "split": summary["evaluation_split"], "rows": summary["rows"],
                "primary": summary["primary"], "metrics": summary["metrics"], "unavailable": summary["unavailable"],
                "metric_sources": summary["metric_sources"], "note": "Nothing was written."}

    def compare_training_runs_tool(runs_root, dataset=None):
        from src.shared_training.comparison import collect_runs, compare_runs

        comparison = compare_runs(collect_runs(_resolve_allowed_path(runs_root, roots)), dataset=dataset)
        return {"key": comparison["key"], "best": comparison["best"],
                "groups": [{"rank": g["rank"], "model": g["model"], "runs": g["primary"]["n"],
                            "mean": g["primary"]["mean"], "std": g["primary"]["std"]}
                           for g in comparison["groups"]][:_MAX_LIST],
                "excluded": comparison["excluded"][:_MAX_LIST], "warnings": comparison["warnings"][:_MAX_LIST],
                "note": "Validation split only. Nothing was written."}

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    name = {"type": "string", "minLength": 1, "maxLength": 200}
    number = {"type": "number", "exclusiveMinimum": 0}
    registry.register(ToolDefinition(
        name="validate_run_spec",
        description=("Check a training run spec file (hashes, Stage 11 decision, split rules, bounds). "
                     "Reads paths inside the allowed roots only. Read-only."),
        parameters={"type": "object", "properties": {"spec": path, "models_dir": path}, "required": ["spec"],
                    "additionalProperties": False},
        handler=validate_run_spec_tool, read_only=True))
    registry.register(ToolDefinition(
        name="plan_training_run",
        description=("Dry run of a run spec: libraries, the pipeline's own config, data, and a memory / time "
                     "estimate (optionally against declared ram_gb and gpu_vram_gb). Trains nothing. Read-only."),
        parameters={"type": "object", "properties": {"spec": path, "models_dir": path, "ram_gb": number,
                                                     "gpu_vram_gb": number},
                    "required": ["spec"], "additionalProperties": False},
        handler=plan_training_run_tool, read_only=True))
    registry.register(ToolDefinition(
        name="check_split_leakage",
        description=("Leakage checks (ids, groups, duplicate content, time order, label coverage) of a manifest "
                     "that already has a split column. Read-only."),
        parameters={"type": "object", "properties": {"manifest": path, "split_column": name, "id_column": name,
                                                     "label_column": name, "group_column": name,
                                                     "time_column": name, "content_column": name},
                    "required": ["manifest"], "additionalProperties": False},
        handler=check_split_leakage_tool, read_only=True))
    registry.register(ToolDefinition(
        name="score_predictions",
        description=("Score a prediction file (aica-predictions/1) on the validation split with the shared "
                     "evaluation. The test split is refused. Writes nothing. Read-only."),
        parameters={"type": "object", "properties": {"predictions": path, "task": name, "split": name,
                                                     "metric": name, "positive_label": name},
                    "required": ["predictions", "task"], "additionalProperties": False},
        handler=score_predictions_tool, read_only=True))
    registry.register(ToolDefinition(
        name="compare_training_runs",
        description=("Compare the finished runs under a runs folder (mean over seeds, best configuration and how "
                     "sure that is). Validation split only. Read-only."),
        parameters={"type": "object", "properties": {"runs_root": path, "dataset": name},
                    "required": ["runs_root"], "additionalProperties": False},
        handler=compare_training_runs_tool, read_only=True))
    return registry
