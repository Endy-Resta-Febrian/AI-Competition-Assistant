from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

from src.core.config import PROJECT_ROOT, load_config
from src.dataset.inspector import inspect_csv, inspect_directory


NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict
    handler: object
    read_only: bool = True
    requires_confirmation: bool = False

    def to_model_schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.parameters),
            },
        }


class ToolRegistry:
    """Allowlisted tool registry with argument and permission checks."""

    def __init__(self, allowed_roots=None):
        roots = (
            allowed_roots
            if allowed_roots is not None
            else [PROJECT_ROOT]
        )

        if not roots:
            raise ValueError(
                "At least one allowed filesystem root is required."
            )

        resolved_roots = []

        for root in roots:
            resolved = Path(root).expanduser().resolve()

            if not resolved.is_dir():
                raise NotADirectoryError(
                    f"Allowed root is not a directory: {resolved}"
                )

            if resolved not in resolved_roots:
                resolved_roots.append(resolved)

        self.allowed_roots = tuple(resolved_roots)
        self._tools = {}

    @property
    def names(self):
        return tuple(self._tools.keys())

    def register(self, definition):
        if not isinstance(definition, ToolDefinition):
            raise TypeError(
                "definition must be a ToolDefinition."
            )

        if (
            not isinstance(definition.name, str)
            or not NAME_PATTERN.fullmatch(definition.name)
        ):
            raise ValueError(
                f"Invalid tool name: {definition.name!r}"
            )

        if definition.name in self._tools:
            raise ValueError(
                f"Tool already registered: {definition.name}"
            )

        if (
            not isinstance(definition.description, str)
            or not definition.description.strip()
        ):
            raise ValueError(
                "Tool description must be non-empty."
            )

        if not isinstance(definition.parameters, dict):
            raise TypeError(
                "Tool parameters must be a JSON schema object."
            )

        if definition.parameters.get("type") != "object":
            raise ValueError(
                "Tool parameters schema must have type 'object'."
            )

        if not isinstance(
            definition.parameters.get("properties", {}),
            dict,
        ):
            raise TypeError(
                "Tool schema properties must be an object."
            )

        if not callable(definition.handler):
            raise TypeError(
                "Tool handler must be callable."
            )

        if not isinstance(definition.read_only, bool):
            raise TypeError("read_only must be a boolean.")

        if not isinstance(
            definition.requires_confirmation,
            bool,
        ):
            raise TypeError(
                "requires_confirmation must be a boolean."
            )

        if (
            definition.requires_confirmation
            and definition.read_only
        ):
            raise ValueError(
                "A read-only tool cannot require mutation confirmation."
            )

        self._tools[definition.name] = definition

    def get(self, name):
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown tool: {name}"
            ) from exc

    def model_schemas(self):
        return [
            tool.to_model_schema()
            for tool in self._tools.values()
        ]

    def describe(self):
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "read_only": tool.read_only,
                "requires_confirmation": (
                    tool.requires_confirmation
                ),
            }
            for tool in self._tools.values()
        ]

    @staticmethod
    def _validate_arguments(definition, arguments):
        if not isinstance(arguments, dict):
            raise TypeError(
                "Tool arguments must be a JSON object."
            )

        schema = definition.parameters
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if not isinstance(required, list):
            raise TypeError(
                "Tool schema required must be a list."
            )

        missing = [
            name for name in required
            if name not in arguments
        ]

        if missing:
            raise ValueError(
                f"Missing required tool arguments: {missing}"
            )

        if schema.get("additionalProperties", True) is False:
            unexpected = set(arguments) - set(properties)

            if unexpected:
                raise ValueError(
                    f"Unexpected tool arguments: "
                    f"{sorted(unexpected)}"
                )

        validators = {
            "string": lambda value: isinstance(value, str),
            "integer": lambda value: (
                isinstance(value, int)
                and not isinstance(value, bool)
            ),
            "number": lambda value: (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ),
            "boolean": lambda value: isinstance(value, bool),
            "object": lambda value: isinstance(value, dict),
            "array": lambda value: isinstance(value, list),
        }

        for name, value in arguments.items():
            property_schema = properties.get(name)

            if property_schema is None:
                continue

            if not isinstance(property_schema, dict):
                raise TypeError(
                    f"Invalid schema for argument {name!r}."
                )

            expected_type = property_schema.get("type")
            validator = validators.get(expected_type)

            if validator is None:
                raise ValueError(
                    f"Unsupported schema type for {name!r}: "
                    f"{expected_type}"
                )

            if not validator(value):
                raise TypeError(
                    f"Argument {name!r} must have type "
                    f"{expected_type}."
                )

            if expected_type == "number":
                if not isfinite(value):
                    raise ValueError(
                        f"Argument {name!r} must be finite."
                    )

            if expected_type in {"number", "integer"}:
                lowest = property_schema.get("minimum")
                above = property_schema.get("exclusiveMinimum")
                highest = property_schema.get("maximum")

                if (
                    (lowest is not None and value < lowest)
                    or (above is not None and value <= above)
                    or (highest is not None and value > highest)
                ):
                    raise ValueError(
                        f"Argument {name!r} is out of range."
                    )

            if expected_type == "string":
                minimum = property_schema.get("minLength")
                maximum = property_schema.get("maxLength")

                if minimum is not None and len(value) < minimum:
                    raise ValueError(
                        f"Argument {name!r} is too short."
                    )

                if maximum is not None and len(value) > maximum:
                    raise ValueError(
                        f"Argument {name!r} is too long."
                    )

            allowed_values = property_schema.get("enum")

            if (
                allowed_values is not None
                and value not in allowed_values
            ):
                raise ValueError(
                    f"Argument {name!r} must be one of "
                    f"{allowed_values}."
                )

    def execute(
        self,
        name,
        arguments,
        *,
        confirmed=False,
    ):
        definition = self.get(name)

        if isinstance(arguments, dict):
            # Models write null for an optional argument they do not use.
            required = definition.parameters.get("required", [])
            arguments = {
                key: value for key, value in arguments.items()
                if value is not None or key in required
            }

        self._validate_arguments(
            definition,
            arguments,
        )

        if (
            definition.requires_confirmation
            and confirmed is not True
        ):
            raise PermissionError(
                f"Tool {name!r} requires explicit user confirmation."
            )

        return definition.handler(
            **deepcopy(arguments)
        )


def _resolve_allowed_path(raw_path, allowed_roots):
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(
            "path must be a non-empty string."
        )

    if len(raw_path) > 4096:
        raise ValueError("path is too long.")

    candidate = Path(raw_path).expanduser()

    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate

    resolved = candidate.resolve(strict=True)

    is_allowed = any(
        resolved == root or resolved.is_relative_to(root)
        for root in allowed_roots
    )

    if not is_allowed:
        raise PermissionError(
            "Path is outside the allowed filesystem roots."
        )

    return resolved


def create_default_tool_registry(allowed_roots=None, include_multimodal=False,
                                 include_model_discovery=False,
                                 include_model_recommendation=False,
                                 include_model_installation=False,
                                 include_shared_training=False,
                                 include_prediction_submission=False,
                                 include_experiments=False,
                                 include_knowledge=False,
                                 include_crosstest=False,
                                 include_ui=False,
                                 include_task=False):
    """Create the registry containing three initial read-only tools."""

    registry = ToolRegistry(
        allowed_roots=allowed_roots
    )

    roots = registry.allowed_roots

    def inspect_csv_tool(path):
        resolved = _resolve_allowed_path(path, roots)
        return inspect_csv(resolved)

    def inspect_directory_tool(path):
        resolved = _resolve_allowed_path(path, roots)
        return inspect_directory(resolved)

    def get_project_status_tool():
        config = load_config()

        llm = config.get("llm", {})
        agent = config.get("agent", {})
        security = config.get("security", {})

        if not isinstance(agent, dict):
            agent = {}

        agent_enabled = bool(agent.get("enabled", False))

        return {
            "project_root": str(PROJECT_ROOT),
            "environment": config.get(
                "environment",
                "unknown",
            ),
            "provider": llm.get(
                "provider",
                "unknown",
            ),
            "configured_chat_model": llm.get(
                "model",
                "unknown",
            ),
            "agent_enabled": agent_enabled,
            "configured_agent_model": (
                agent.get("model")
                if agent_enabled
                else None
            ),
            "cloud_fallback_enabled": bool(
                security.get(
                    "allow_cloud_fallback",
                    False,
                )
            ),
            "registered_tool_count": len(
                registry.names
            ),
        }

    registry.register(
        ToolDefinition(
            name="inspect_csv",
            description=(
                "Inspect a CSV file and return its row count, "
                "column names, column count, path, and file size. "
                "Read-only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "CSV path inside an allowed filesystem root."
                        ),
                        "minLength": 1,
                        "maxLength": 4096,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=inspect_csv_tool,
            read_only=True,
        )
    )

    registry.register(
        ToolDefinition(
            name="inspect_directory",
            description=(
                "Count supported files by extension in the immediate "
                "directory level. Does not recurse. Read-only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory inside an allowed filesystem root."
                        ),
                        "minLength": 1,
                        "maxLength": 4096,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=inspect_directory_tool,
            read_only=True,
        )
    )

    registry.register(
        ToolDefinition(
            name="get_project_status",
            description=(
                "Read non-secret project configuration metadata: "
                "environment, local provider, model, and cloud policy."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=get_project_status_tool,
            read_only=True,
        )
    )

    if include_multimodal:
        # Phase 9.6: read-only Stage 9 multimodal tools (opt-in).
        from src.agent.multimodal_tools import register_multimodal_tools

        register_multimodal_tools(registry)

    if include_model_discovery:
        # Phase 10.6: read-only Stage 10 model discovery tools (opt-in).
        from src.agent.model_discovery_tools import (
            register_model_discovery_tools,
        )

        register_model_discovery_tools(registry)

    if include_model_recommendation:
        # Phase 11.6: read-only Stage 11 model recommendation tools (opt-in).
        from src.agent.model_recommendation_tools import (
            register_model_recommendation_tools,
        )

        register_model_recommendation_tools(registry)

    if include_model_installation:
        # Phase 12.6: read-only Stage 12 model installation tools (opt-in).
        from src.agent.model_installation_tools import (
            register_model_installation_tools,
        )

        register_model_installation_tools(registry)

    if include_shared_training:
        # Phase 13.6: read-only Stage 13 shared training tools (opt-in).
        from src.agent.shared_training_tools import (
            register_shared_training_tools,
        )

        register_shared_training_tools(registry)

    if include_prediction_submission:
        # Phase 14.6: read-only Stage 14 prediction and submission tools (opt-in).
        from src.agent.prediction_submission_tools import (
            register_prediction_submission_tools,
        )

        register_prediction_submission_tools(registry)

    if include_experiments:
        # Phase 15.6: read-only Stage 15 experiment management tools (opt-in).
        from src.agent.experiment_management_tools import (
            register_experiment_tools,
        )

        register_experiment_tools(registry)

    if include_knowledge:
        # Phase 16.6: read-only Stage 16 knowledge management tools (opt-in).
        from src.agent.knowledge_management_tools import (
            register_knowledge_tools,
        )

        register_knowledge_tools(registry)

    if include_crosstest:
        # Phase 17.6: read-only Stage 17 cross-testing tools (opt-in).
        from src.agent.cross_testing_tools import (
            register_crosstest_tools,
        )

        register_crosstest_tools(registry)

    if include_ui:
        # Phase 18.6: read-only Stage 18 user-interface tools (opt-in).
        from src.agent.ui_tools import register_ui_tools

        register_ui_tools(registry)

    if include_task:
        # Phase 19: read-only multi-table task tools (opt-in).
        from src.agent.task_tools import register_task_tools

        register_task_tools(registry)

    return registry
