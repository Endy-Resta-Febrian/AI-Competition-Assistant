"""Read-only Stage 14 prediction and submission tools for the agent (Phase 14.6).

Registered by ``create_default_tool_registry(include_prediction_submission=True)``.
The tools never predict, never use the network, never upload and never
write into your folders. They read paths inside the registry's allowed
roots only. Running a prediction, building a submission, writing the
ledger and blending (which write files) stay user commands
(``/submission`` in the orchestrator or ``python -m src.prediction_submission``).
"""

from pathlib import Path

from src.agent.tools import ToolDefinition, _resolve_allowed_path

PREDICTION_SUBMISSION_TOOL_NAMES = ("check_prediction_spec", "plan_prediction_run", "check_submission_mapping",
                                    "validate_submission_file", "plan_prediction_blend",
                                    "submission_ledger_status")
_MAX_LIST = 20


def register_prediction_submission_tools(registry):
    """Add the read-only prediction and submission tools to ``registry``."""
    roots = registry.allowed_roots

    def _checks(items):
        return [{"check": c["check"], "status": c["status"], "detail": c["detail"]} for c in items][:_MAX_LIST]

    def check_prediction_spec_tool(spec, models_dir=None):
        from src.prediction_submission.contract import load_spec, validate_predict_spec

        models = _resolve_allowed_path(models_dir, roots) if models_dir else None
        result = validate_predict_spec(load_spec(_resolve_allowed_path(spec, roots)), models, Path.cwd())
        return {"ok": result["ok"], "checks": _checks(result["checks"]), "test_rows": result.get("test_rows"),
                "note": "Read-only check. Nothing was created or predicted."}

    def plan_prediction_run_tool(prediction, models_dir=None, ram_gb=None, gpu_vram_gb=None):
        from src.model_discovery.hardware_fit import hardware_from_mapping
        from src.prediction_submission.inference import plan_prediction

        declared = {k: v for k, v in (("ram_gb", ram_gb), ("gpu_vram_gb", gpu_vram_gb)) if v is not None}
        hardware = hardware_from_mapping(declared) if declared else None
        models = _resolve_allowed_path(models_dir, roots) if models_dir else None
        plan = plan_prediction(_resolve_allowed_path(prediction, roots), models, Path.cwd(), hardware)
        resources = plan.get("resources") or {}
        return {"ready": plan["ready"], "checks": _checks(plan["checks"]), "rows": plan.get("rows"),
                "memory": resources.get("memory"), "verdict": resources.get("verdict"),
                "time_hours": (resources.get("time") or {}).get("hours_total"),
                "note": "Dry run: nothing was written or predicted. Estimates are orders of magnitude."}

    def check_submission_mapping_tool(prediction, mapping):
        from src.prediction_submission.mapping import check_submission_map, load_map

        result = check_submission_map(load_map(_resolve_allowed_path(mapping, roots)),
                                      _resolve_allowed_path(prediction, roots), Path.cwd())
        return {"ok": result["ok"], "checks": _checks(result["checks"]), "rows": result.get("rows"),
                "note": "Read-only check. No submission file was written."}

    def validate_submission_file_tool(submission, sample, id_column):
        from src.prediction_submission.validation import validate_file

        report = validate_file(_resolve_allowed_path(submission, roots), _resolve_allowed_path(sample, roots),
                               id_column)
        return {"status": report["status"], "ready": report["ready"], "checks": _checks(report["checks"]),
                "rows": report["rows"], "note": "File-only checks. Nothing was written or uploaded."}

    def plan_prediction_blend_tool(predictions, method="equal", weights=None):
        from src.prediction_submission.blend import plan_blend

        folders = [_resolve_allowed_path(p, roots) for p in predictions]
        plan, _ = plan_blend(folders, method, weights)
        validation = plan.get("validation") or {}
        return {"ok": plan["ok"], "checks": _checks(plan["checks"]), "weights": plan["weights"],
                "validation": {k: validation.get(k) for k in ("available", "reason", "metric", "value",
                                                              "improves_on_best_single") if k in validation},
                "note": "Weights come from the validation split only. Nothing was written."}

    def submission_ledger_status_tool(ledger):
        from src.prediction_submission.ledger import ledger_summary

        summary = ledger_summary(_resolve_allowed_path(ledger, roots))
        return {"ok": summary["ok"], "entries": summary["entries"], "problems": summary["problems"][:_MAX_LIST],
                "submissions": [{"name": s["name"], "state": s["state"], "model_id": s["model_id"],
                                 "validation_primary": s["validation_primary"], "public_scores": s["public_scores"]}
                                for s in summary["submissions"]][:_MAX_LIST],
                "note": "Read-only. 'submitted' and 'scored' are what the person reported."}

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    name = {"type": "string", "minLength": 1, "maxLength": 200}
    number = {"type": "number", "exclusiveMinimum": 0}
    registry.register(ToolDefinition(
        name="check_prediction_spec",
        description=("Check a prediction spec file (source run COMPLETED and unchanged, checkpoint hash, test file "
                     "hash and ids, no overlap with training data). Reads paths inside the allowed roots only. "
                     "Read-only."),
        parameters={"type": "object", "properties": {"spec": path, "models_dir": path}, "required": ["spec"],
                    "additionalProperties": False},
        handler=check_prediction_spec_tool, read_only=True))
    registry.register(ToolDefinition(
        name="plan_prediction_run",
        description=("Dry run of a prepared prediction folder: libraries, test rows, checkpoint, memory and time "
                     "estimate (optionally against declared ram_gb and gpu_vram_gb). Predicts nothing. Read-only."),
        parameters={"type": "object", "properties": {"prediction": path, "models_dir": path, "ram_gb": number,
                                                     "gpu_vram_gb": number},
                    "required": ["prediction"], "additionalProperties": False},
        handler=plan_prediction_run_tool, read_only=True))
    registry.register(ToolDefinition(
        name="check_submission_mapping",
        description=("Check a submission mapping file against a COMPLETED prediction and its sample_submission "
                     "(ids, columns, label map, probabilities). Writes no submission. Read-only."),
        parameters={"type": "object", "properties": {"prediction": path, "mapping": path},
                    "required": ["prediction", "mapping"], "additionalProperties": False},
        handler=check_submission_mapping_tool, read_only=True))
    registry.register(ToolDefinition(
        name="validate_submission_file",
        description=("Guard checks of a submission CSV against its sample: shape, ids and order, empty / NaN cells, "
                     "numbers, duplicates. Read-only."),
        parameters={"type": "object", "properties": {"submission": path, "sample": path, "id_column": name},
                    "required": ["submission", "sample", "id_column"], "additionalProperties": False},
        handler=validate_submission_file_tool, read_only=True))
    registry.register(ToolDefinition(
        name="plan_prediction_blend",
        description=("Check a blend of two or more COMPLETED predictions and score it on the validation split "
                     "(weights from validation only). Writes nothing. Read-only."),
        parameters={"type": "object", "properties": {
            "predictions": {"type": "array", "items": path, "minItems": 2, "maxItems": 10},
            "method": {"type": "string", "enum": ["equal", "score", "explicit"]},
            "weights": {"type": "array", "items": {"type": "number", "minimum": 0}, "maxItems": 10}},
            "required": ["predictions"], "additionalProperties": False},
        handler=plan_prediction_blend_tool, read_only=True))
    registry.register(ToolDefinition(
        name="submission_ledger_status",
        description=("Summary of a submission ledger file: chain check, and per submission its state, validation "
                     "score and the public scores the person reported. Read-only."),
        parameters={"type": "object", "properties": {"ledger": path}, "required": ["ledger"],
                    "additionalProperties": False},
        handler=submission_ledger_status_tool, read_only=True))
    return registry
