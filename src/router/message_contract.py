import json
from collections.abc import Mapping


ALLOWED_CHAT_ROLES = {
    "system",
    "user",
    "assistant",
    "tool",
}


def _normalize_tool_calls(tool_calls, message_index):
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError(
            f"tool_calls at message {message_index} must be a non-empty list."
        )

    normalized = []

    for index, call in enumerate(tool_calls):
        if not isinstance(call, Mapping):
            raise TypeError(
                f"Tool call {index} at message {message_index} "
                "must be a mapping."
            )

        call_id = call.get("id")
        call_type = call.get("type")
        function = call.get("function")

        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError(
                f"Tool call {index} has an invalid ID."
            )

        if call_type != "function":
            raise ValueError(
                f"Tool call {index} must have type 'function'."
            )

        if not isinstance(function, Mapping):
            raise TypeError(
                f"Tool call {index} must contain a function object."
            )

        name = function.get("name")
        arguments = function.get("arguments")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Tool call {index} has an invalid function name."
            )

        if not isinstance(arguments, str):
            raise TypeError(
                f"Arguments for tool call {index} must be a JSON string."
            )

        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Arguments for tool call {index} are invalid JSON."
            ) from exc

        if not isinstance(parsed_arguments, dict):
            raise ValueError(
                f"Arguments for tool call {index} must decode to an object."
            )

        normalized.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        })

    return normalized


def normalize_chat_messages(messages):
    """Validate and normalize text and structured tool conversation messages."""

    if not isinstance(messages, list) or not messages:
        raise ValueError(
            "messages must be a non-empty list."
        )

    normalized = []

    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(
                f"Message at index {index} must be a mapping."
            )

        role = message.get("role")

        if role not in ALLOWED_CHAT_ROLES:
            raise ValueError(
                f"Unsupported chat role at index {index}: {role!r}"
            )

        content = message.get("content")

        if role in {"system", "user"}:
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Message content at index {index} "
                    "must be non-empty text."
                )

            normalized.append({
                "role": role,
                "content": content,
            })
            continue

        if role == "assistant":
            tool_calls = message.get("tool_calls")

            if tool_calls is not None:
                if content is not None and not isinstance(content, str):
                    raise TypeError(
                        f"Assistant content at message {index} "
                        "must be text or None."
                    )

                normalized.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": _normalize_tool_calls(
                        tool_calls,
                        index,
                    ),
                })
                continue

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Assistant message at index {index} "
                    "must contain text or tool_calls."
                )

            normalized.append({
                "role": "assistant",
                "content": content,
            })
            continue

        if role == "tool":
            tool_call_id = message.get("tool_call_id")

            if (
                not isinstance(tool_call_id, str)
                or not tool_call_id.strip()
            ):
                raise ValueError(
                    f"Tool message at index {index} "
                    "must contain a valid tool_call_id."
                )

            if not isinstance(content, str):
                raise TypeError(
                    f"Tool content at index {index} must be text."
                )

            normalized_tool = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            }

            name = message.get("name")

            if name is not None:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"Tool name at message {index} is invalid."
                    )

                normalized_tool["name"] = name

            normalized.append(normalized_tool)

    return normalized
