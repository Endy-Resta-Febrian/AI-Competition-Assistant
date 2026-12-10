"""Read-only Stage 11 model recommendation tools for the agent (Phase 11.6).

Registered by ``create_default_tool_registry(include_model_recommendation=True)``.
The tools never use the network and never write: they summarise a
recommendation or check a decision folder inside the registry's allowed
roots, and answer from the offline knowledge base. Running a
recommendation and recording a decision stay user commands
(``/model-recommend`` in the orchestrator or
``python -m src.model_recommendation``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

MODEL_RECOMMENDATION_TOOL_NAMES = ("summarize_model_recommendation",
                                   "list_architecture_families",
                                   "suggest_baselines",
                                   "verify_model_decision")
_MAX_LIST = 20
_MODALITIES = ["image", "text", "audio", "video", "tabular", "multimodal"]


def _model_brief(model):
    plan = model.get("training_plan") or {}
    return {
        "repo_id": model.get("repo_id"),
        "role": model.get("role"),
        "score": model.get("score"),
        "competition_status": model.get("competition_status"),
        "family": model.get("family"),
        "suggested_mode": model.get("suggested_mode"),
        "hardware_verdict": model.get("hardware_verdict"),
        "license_category": model.get("license_category"),
        "conditions": list(model.get("conditions") or [])[:_MAX_LIST],
        "cautions": list(model.get("cautions") or [])[:_MAX_LIST],
        "training_approach": plan.get("approach"),
    }


def _summarize_recommendation(data, top=5):
    portfolio = data.get("portfolio") or {}
    return {
        "phase": data.get("phase"),
        "status": data.get("status"),
        "headline": data.get("headline"),
        "primary": _model_brief(data["primary"]) if data.get("primary") else None,
        "alternatives": [_model_brief(m) for m in (data.get("alternatives") or [])[:top]],
        "provisional": [_model_brief(m) for m in (data.get("provisional") or [])[:top]],
        "rejected": [{"repo_id": r.get("repo_id"), "reason": r.get("reason")}
                     for r in (data.get("rejected") or [])[:_MAX_LIST]],
        "baselines": [b.get("baseline_id") for b in (data.get("baselines") or [])],
        "shortlist": [m.get("repo_id") for m in (portfolio.get("members") or [])],
        "summary": data.get("summary"),
        "warnings": (data.get("warnings") or [])[:_MAX_LIST],
        "note": ("Recommendation only. PROVISIONAL models must not be used; the choice is recorded "
                 "by the user with 'decide', and nothing is downloaded before Stage 12."),
    }


def register_model_recommendation_tools(registry):
    """Add the read-only model recommendation tools to ``registry``."""
    roots = registry.allowed_roots

    def summarize_model_recommendation_tool(path, top=5):
        from src.model_recommendation.recommender import load_recommendation

        resolved = _resolve_allowed_path(path, roots)
        return _summarize_recommendation(load_recommendation(resolved), top)

    def list_architecture_families_tool(modality=None, task=None):
        from src.model_recommendation.knowledge_base import list_families

        items = list_families(modality, task)
        return {
            "families": [{
                "family": p.family,
                "modality": p.modality,
                "tasks": list(p.tasks),
                "params_m": list(p.params_m),
                "speed": p.speed,
                "data_sizes": list(p.data_sizes),
                "strengths": list(p.strengths),
                "weaknesses": list(p.weaknesses),
            } for p in items[:40]],
            "note": "Offline rules of thumb, not benchmark results.",
        }

    def suggest_baselines_tool(modality, task, data_size=None, limit=3):
        from src.model_recommendation.knowledge_base import baseline_dicts
        from src.model_recommendation.training_strategy import baseline_hint

        items = baseline_dicts(modality, task, data_size, limit)
        for item in items:
            item["start"] = baseline_hint(item["baseline_id"])
        return {"baselines": items,
                "note": "Methods that need no pretrained weights. Offline knowledge base."}

    def verify_model_decision_tool(path, check_sources=True):
        from src.model_recommendation.decision import load_decision, verify_decision

        resolved = _resolve_allowed_path(path, roots)
        folder = resolved if resolved.is_dir() else resolved.parent
        problems = verify_decision(folder, check_sources=check_sources)
        result = {"ok": not problems, "problems": problems[:_MAX_LIST]}
        if not problems:
            decision = load_decision(folder)
            result["choice"] = decision.get("choice")
            result["decided_at"] = decision.get("decided_at")
        return result

    text = {"type": "string", "minLength": 1, "maxLength": 64}
    path_property = {"type": "string", "minLength": 1, "maxLength": 4096}
    registry.register(ToolDefinition(
        name="summarize_model_recommendation",
        description=(
            "Summarise a Stage 11 model_recommendation.json (or its folder) inside the "
            "allowed roots: status, primary, alternatives, conditions, rejected models. Read-only."),
        parameters={
            "type": "object",
            "properties": {"path": path_property,
                           "top": {"type": "integer", "minimum": 1, "maximum": 20}},
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=summarize_model_recommendation_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="list_architecture_families",
        description=(
            "List offline architecture family profiles (tasks, size, speed, data-size fit, "
            "strengths, weaknesses). Read-only."),
        parameters={
            "type": "object",
            "properties": {"modality": {"type": "string", "enum": _MODALITIES},
                           "task": text},
            "additionalProperties": False,
        },
        handler=list_architecture_families_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="suggest_baselines",
        description=(
            "Suggest non-pretrained baselines for a task from the offline knowledge base. "
            "Read-only."),
        parameters={
            "type": "object",
            "properties": {"modality": {"type": "string", "enum": _MODALITIES},
                           "task": text,
                           "data_size": {"type": "string", "enum": ["small", "medium", "large"]},
                           "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
            "required": ["modality", "task"],
            "additionalProperties": False,
        },
        handler=suggest_baselines_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="verify_model_decision",
        description=(
            "Re-check a Stage 11 decision folder inside the allowed roots (hashes of the decision, "
            "install manifest, recommendation and report). Writes nothing. Read-only."),
        parameters={
            "type": "object",
            "properties": {"path": path_property,
                           "check_sources": {"type": "boolean"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=verify_model_decision_tool,
        read_only=True,
    ))
    return registry
