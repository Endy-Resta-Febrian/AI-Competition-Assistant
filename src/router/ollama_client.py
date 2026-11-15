import json
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from src.router.message_contract import normalize_chat_messages


class OllamaClient:
    def __init__(self, base_url, model, timeout=90):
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
            raise RuntimeError(f"Ollama HTTP error {error.code}: {detail}") from error
        except URLError as error:
            raise ConnectionError(
                f"Cannot connect to local Ollama at {self.base_url}: {error}"
            ) from error

    def list_models(self):
        result = self._request("api/tags")
        return [item["name"] for item in result.get("models", [])]

    def chat_messages(self, messages):
        normalized_messages = normalize_chat_messages(messages)

        result = self._request(
            "api/chat",
            {
                "model": self.model,
                "messages": normalized_messages,
                "stream": False,
            },
        )

        return result.get("message", {}).get("content", "")

    def chat(self, message):
        """Backward-compatible single-message chat interface."""
        return self.chat_messages([
            {"role": "user", "content": message}
        ])
