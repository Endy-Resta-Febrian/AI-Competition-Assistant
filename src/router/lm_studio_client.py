import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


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

    def chat(self, message):
        result = self._request(
            "chat/completions",
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": message
                    }
                ],
                "temperature": 0.2,
                "stream": False
            }
        )

        choices = result.get("choices", [])

        if not choices:
            raise RuntimeError("LM Studio returned no response choices.")

        return choices[0]["message"]["content"]