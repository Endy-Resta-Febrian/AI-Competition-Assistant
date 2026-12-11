"""Read-only Stage 12 model installation tools for the agent (Phase 12.6).

Registered by ``create_default_tool_registry(include_model_installation=True)``.
The tools never use the network, never download, delete or register
anything, and only read paths inside the registry's allowed roots.
Installing, removing and cleaning stay user commands (``/model-install``
in the orchestrator or ``python -m src.model_installation``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

MODEL_INSTALLATION_TOOL_NAMES = ("check_install_readiness",
                                 "list_installed_models",
                                 "verify_installed_model",
                                 "model_disk_usage")
_MAX_LIST = 20


def register_model_installation_tools(registry):
    """Add the read-only model installation tools to ``registry``."""
    roots = registry.allowed_roots

    def check_install_readiness_tool(decision, models_dir):
        from src.model_installation.preflight import preflight

        folder = _resolve_allowed_path(decision, roots)
        models = _resolve_allowed_path(models_dir, roots)
        result = preflight(folder, models)
        return {"overall": result["overall"], "choice": result.get("choice"),
                "checks": [{"check": c["check"], "status": c["status"], "detail": c["detail"]}
                           for c in result["checks"]],
                "next_steps": result["next_steps"][:_MAX_LIST],
                "note": "Read-only check. Nothing was downloaded or installed."}

    def list_installed_models_tool(models_dir):
        from src.model_installation.registry import list_models

        return {"models": list_models(_resolve_allowed_path(models_dir, roots))[:50]}

    def verify_installed_model_tool(models_dir, key, smoke=False):
        from src.model_installation.verify import verify_model

        result = verify_model(_resolve_allowed_path(models_dir, roots), key, smoke=smoke, record=False)
        return {"key": result["key"], "overall": result["overall"], "smoke": result["smoke"],
                "checks": [{"check": c["check"], "status": c["status"], "detail": c["detail"]}
                           for c in result["checks"]], "note": result["note"]}

    def model_disk_usage_tool(models_dir):
        from src.model_installation.manage import disk_usage

        usage = disk_usage(_resolve_allowed_path(models_dir, roots))
        return {"models": usage["models"][:50], "registered_bytes": usage["registered_bytes"],
                "leftover_bytes": usage["leftover_bytes"], "orphan_bytes": usage["orphan_bytes"]}

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    registry.register(ToolDefinition(
        name="check_install_readiness",
        description=("Pre-flight of a Stage 11 decision folder: can its model be installed here, and how? "
                     "Reads paths inside the allowed roots only. Read-only."),
        parameters={"type": "object", "properties": {"decision": path, "models_dir": path},
                    "required": ["decision", "models_dir"], "additionalProperties": False},
        handler=check_install_readiness_tool, read_only=True))
    registry.register(ToolDefinition(
        name="list_installed_models",
        description="List the models registered in a models folder inside the allowed roots. Read-only.",
        parameters={"type": "object", "properties": {"models_dir": path}, "required": ["models_dir"],
                    "additionalProperties": False},
        handler=list_installed_models_tool, read_only=True))
    registry.register(ToolDefinition(
        name="verify_installed_model",
        description=("Integrity check (hashes, safetensors headers, optional smoke load) of a registered model. "
                     "Read-only: nothing is saved."),
        parameters={"type": "object", "properties": {"models_dir": path,
                                                     "key": {"type": "string", "minLength": 1, "maxLength": 300},
                                                     "smoke": {"type": "boolean"}},
                    "required": ["models_dir", "key"], "additionalProperties": False},
        handler=verify_installed_model_tool, read_only=True))
    registry.register(ToolDefinition(
        name="model_disk_usage",
        description="Disk use of the registered models, interrupted downloads and unregistered folders. Read-only.",
        parameters={"type": "object", "properties": {"models_dir": path}, "required": ["models_dir"],
                    "additionalProperties": False},
        handler=model_disk_usage_tool, read_only=True))
    return registry
