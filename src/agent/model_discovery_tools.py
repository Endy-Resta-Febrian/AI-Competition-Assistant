"""Read-only Stage 10 model discovery tools for the agent (Phase 10.6).

Registered by ``create_default_tool_registry(include_model_discovery=True)``.
The tools never use the network: ``rank_cached_models`` answers from the
on-disk discovery cache only, and ``summarize_model_discovery_report``
only reads a report inside the registry's allowed roots. Going online,
checking a policy, or writing a report stays a user command
(``/model-discovery`` in the orchestrator or
``python -m src.model_discovery``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

MODEL_DISCOVERY_TOOL_NAMES = ("plan_model_discovery",
                              "rank_cached_models",
                              "summarize_model_discovery_report")
_MAX_LIST = 20


def _profile(modality, task, num_classes=None, num_samples=None,
             language=None):
    from src.model_discovery.task_profile import build_task_profile

    return build_task_profile(modality, task, num_classes=num_classes,
                              num_samples=num_samples, language=language)


def _summarize_report(report, top=10):
    models = []
    for model in (report.get("models") or [])[:top]:
        models.append({
            "rank": model.get("rank"),
            "repo_id": model.get("repo_id"),
            "score": (model.get("relevance") or {}).get("score"),
            "license_category": (model.get("license") or {}).get("category"),
            "competition_status": (model.get("competition") or {}).get("status"),
            "hardware": {mode: item.get("verdict") for mode, item
                         in (model.get("hardware") or {}).items()},
            "overall": (model.get("overall") or {}).get("status"),
            "next_step": (model.get("overall") or {}).get("next_step"),
        })
    return {
        "phase": report.get("phase"),
        "created_at": report.get("created_at"),
        "profile": report.get("profile"),
        "policy": report.get("policy"),
        "summary": report.get("summary"),
        "models": models,
        "warnings": (report.get("warnings") or [])[:_MAX_LIST],
        "disclaimer": report.get("disclaimer"),
    }


def register_model_discovery_tools(registry, cache_dir=None):
    """Add the read-only model discovery tools to ``registry``."""
    roots = registry.allowed_roots

    def plan_model_discovery_tool(modality, task, num_classes=None,
                                  num_samples=None, language=None):
        from src.model_discovery.task_profile import plan_queries

        plan = plan_queries(_profile(modality, task, num_classes,
                                     num_samples, language))
        data = plan.to_dict()
        data["note"] = ("Plan only: nothing was sent. Queries contain only "
                        "pipeline tags and architecture family names.")
        return data

    def rank_cached_models_tool(modality, task, num_classes=None,
                                num_samples=None, language=None, top=10):
        from src.model_discovery.hub_client import (
            DEFAULT_CACHE_DIR,
            DiscoveryConfig,
            HubDiscoveryClient,
        )
        from src.model_discovery.ranking import discover_for_task

        client = HubDiscoveryClient(DiscoveryConfig(
            allow_network=False, cache_dir=cache_dir or DEFAULT_CACHE_DIR))
        report = discover_for_task(
            client, _profile(modality, task, num_classes, num_samples,
                             language), top=top)
        return {
            "offline": True,
            "origin": report.origin,
            "models": [{
                "rank": item.rank,
                "repo_id": item.record.repo_id,
                "score": item.score,
                "pipeline_tag": item.record.pipeline_tag,
                "license": item.record.license,
                "flags": list(item.flags),
                "competition_status": item.record.competition_status,
            } for item in report.ranking.ranked],
            "warnings": report.warnings[:_MAX_LIST],
            "note": ("Offline, cache only. Relevance ranking, not "
                     "permission: competition status is UNKNOWN until a "
                     "policy check."),
        }

    def summarize_model_discovery_report_tool(path, top=10):
        from src.model_discovery.discovery_report import load_model_report

        resolved = _resolve_allowed_path(path, roots)
        return _summarize_report(load_model_report(resolved), top)

    text = {"type": "string", "minLength": 1, "maxLength": 64}
    profile_properties = {
        "modality": {"type": "string",
                     "enum": ["image", "text", "audio", "video", "tabular",
                              "multimodal"]},
        "task": dict(text, description="Task, e.g. classification, "
                                       "detection, asr, regression."),
        "num_classes": {"type": "integer", "minimum": 1,
                        "maximum": 100000},
        "num_samples": {"type": "integer", "minimum": 1,
                        "maximum": 1000000000},
        "language": {"type": "string", "minLength": 2, "maxLength": 3},
    }
    registry.register(ToolDefinition(
        name="plan_model_discovery",
        description=(
            "Show which Hugging Face queries Stage 10 would send for a task "
            "(pipeline tags and architecture families). Sends nothing. "
            "Read-only."),
        parameters={
            "type": "object",
            "properties": dict(profile_properties),
            "required": ["modality", "task"],
            "additionalProperties": False,
        },
        handler=plan_model_discovery_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="rank_cached_models",
        description=(
            "Rank models for a task from the local discovery cache only "
            "(no network). Relevance only, not permission. Read-only."),
        parameters={
            "type": "object",
            "properties": dict(profile_properties,
                               top={"type": "integer", "minimum": 1,
                                    "maximum": 50}),
            "required": ["modality", "task"],
            "additionalProperties": False,
        },
        handler=rank_cached_models_tool,
        read_only=True,
    ))
    registry.register(ToolDefinition(
        name="summarize_model_discovery_report",
        description=(
            "Summarise a Stage 10 model discovery report (relevance, "
            "license, competition status, hardware fit, next step per "
            "model). Read-only."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1,
                         "maxLength": 4096,
                         "description": "Report JSON or report folder "
                                        "inside an allowed filesystem "
                                        "root."},
                "top": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=summarize_model_discovery_report_tool,
        read_only=True,
    ))
    return registry
