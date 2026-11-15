import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from src.router.message_contract import normalize_chat_messages


class LMStudioClient:
    def __init__(self, base_url, model, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, endpoint, payload=None):
        url = f"{self.base_url}/{endpoint}"
        data = None
        headers = {}

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(url, data=data, headers=headers)

        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"LM Studio HTTP error {error.code}: {detail}"
            ) from error
        except URLError as error:
            raise ConnectionError(
                f"Cannot connect to LM Studio: {error}"
            ) from error

    def list_models(self):
        result = self._request("models")
        return [item["id"] for item in result.get("data", [])]


    def chat_completion(
        self,
        messages,
        *,
        tools=None,
        tool_choice="auto",
        temperature=0.2,
    ):
        """Return the complete Chat Completion response envelope."""

        normalized_messages = normalize_chat_messages(messages)

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
        ):
            raise TypeError("temperature must be a number.")

        import math
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        payload = {
            "model": self.model,
            "messages": normalized_messages,
            "temperature": temperature,
            "stream": False,
        }

        if tools is not None:
            if not isinstance(tools, list) or not tools:
                raise ValueError("tools must be a non-empty list.")

            for index, tool in enumerate(tools):
                if not isinstance(tool, dict):
                    raise TypeError(
                        f"Tool at index {index} must be a dictionary."
                    )

                if tool.get("type") != "function":
                    raise ValueError(
                        f"Tool at index {index} must have type 'function'."
                    )

                function = tool.get("function")

                if not isinstance(function, dict):
                    raise ValueError(
                        f"Tool at index {index} must contain a function object."
                    )

                name = function.get("name")
                parameters = function.get("parameters")

                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"Tool at index {index} has an invalid function name."
                    )

                if (
                    not isinstance(parameters, dict)
                    or parameters.get("type") != "object"
                ):
                    raise ValueError(
                        f"Tool at index {index} has an invalid parameters schema."
                    )

            if tool_choice not in {"auto", "none", "required"}:
                raise ValueError(
                    "tool_choice must be auto, none, or required."
                )

            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        elif tool_choice != "auto":
            raise ValueError(
                "tool_choice other than auto requires tools."
            )

        result = self._request("chat/completions", payload)

        if not isinstance(result, dict):
            raise RuntimeError(
                "LM Studio returned an invalid completion response."
            )

        choices = result.get("choices")

        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                "LM Studio returned no response choices."
            )

        message = choices[0].get("message")

        if not isinstance(message, dict):
            raise RuntimeError(
                "LM Studio returned an invalid response message."
            )

        # Preserve the complete response, including tool_calls.
        return result

    def chat_messages(self, messages):
        """Return text content from a conversation completion."""

        result = self.chat_completion(
            messages,
            temperature=0.2,
        )

        content = result["choices"][0]["message"].get("content")

        if content is None:
            return ""

        if not isinstance(content, str):
            raise RuntimeError(
                "LM Studio returned invalid message content."
            )

        return content

    def chat(self, message):
        """Backward-compatible single-message chat interface."""

        return self.chat_messages([
            {"role": "user", "content": message}
        ])
