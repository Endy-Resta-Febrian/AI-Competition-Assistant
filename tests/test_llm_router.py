import unittest
from unittest.mock import patch

from src.router.factory import (
    create_llm_client,
    validate_local_base_url,
)
from src.router.lm_studio_client import LMStudioClient
from src.router.ollama_client import OllamaClient
from src.orchestrator.app import CompetitionAssistant


class TestLocalEndpointValidation(unittest.TestCase):

    def test_accepts_localhost(self):
        self.assertEqual(
            validate_local_base_url("http://localhost:1235/v1"),
            "http://localhost:1235/v1",
        )

    def test_accepts_ipv4_loopback(self):
        self.assertEqual(
            validate_local_base_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434",
        )

    def test_accepts_ipv6_loopback(self):
        self.assertEqual(
            validate_local_base_url("http://[::1]:11434"),
            "http://[::1]:11434",
        )

    def test_removes_trailing_slash(self):
        self.assertEqual(
            validate_local_base_url("http://localhost:1235/v1/"),
            "http://localhost:1235/v1",
        )

    def test_rejects_external_domain(self):
        with self.assertRaisesRegex(ValueError, "Non-local"):
            validate_local_base_url("https://example.com/v1")

    def test_rejects_private_network_ip(self):
        with self.assertRaisesRegex(ValueError, "Non-local"):
            validate_local_base_url("http://192.168.1.10:1235/v1")

    def test_rejects_bind_all_address(self):
        with self.assertRaisesRegex(ValueError, "Non-local"):
            validate_local_base_url("http://0.0.0.0:1235")

    def test_rejects_non_http_scheme(self):
        with self.assertRaisesRegex(ValueError, "HTTP or HTTPS"):
            validate_local_base_url("ftp://localhost:1235")

    def test_rejects_embedded_credentials(self):
        with self.assertRaisesRegex(ValueError, "Credentials"):
            validate_local_base_url("http://user:pass@localhost:1235")

    def test_rejects_query_string(self):
        with self.assertRaisesRegex(ValueError, "query or fragment"):
            validate_local_base_url("http://localhost:1235/v1?token=x")

    def test_rejects_invalid_port(self):
        with self.assertRaises(ValueError):
            validate_local_base_url("http://localhost:99999")

    def test_rejects_empty_url(self):
        with self.assertRaises(ValueError):
            validate_local_base_url("")


class TestLLMProviderFactory(unittest.TestCase):

    def test_creates_lm_studio_client(self):
        client = create_llm_client({
            "provider": "lm_studio",
            "base_url": "http://localhost:1235/v1",
            "model": "local-model",
        })

        self.assertIsInstance(client, LMStudioClient)
        self.assertEqual(client.model, "local-model")
        self.assertEqual(client.timeout, 120.0)

    def test_creates_ollama_client(self):
        client = create_llm_client({
            "provider": "ollama",
            "base_url": "http://localhost:11434",
            "model": "llama3.2:3b",
        })

        self.assertIsInstance(client, OllamaClient)
        self.assertEqual(client.model, "llama3.2:3b")
        self.assertEqual(client.timeout, 90.0)

    def test_provider_is_case_and_whitespace_normalized(self):
        client = create_llm_client({
            "provider": " OLLAMA ",
            "base_url": "http://localhost:11434",
            "model": "llama3.2:3b",
        })

        self.assertIsInstance(client, OllamaClient)

    def test_rejects_unknown_provider(self):
        with self.assertRaisesRegex(ValueError, "Unsupported local LLM provider"):
            create_llm_client({
                "provider": "cloud_provider",
                "base_url": "http://localhost:1234",
                "model": "model",
            })

    def test_rejects_missing_provider(self):
        with self.assertRaisesRegex(ValueError, "provider"):
            create_llm_client({
                "base_url": "http://localhost:1234",
                "model": "model",
            })

    def test_rejects_remote_endpoint(self):
        with self.assertRaisesRegex(ValueError, "Non-local"):
            create_llm_client({
                "provider": "lm_studio",
                "base_url": "https://example.com/v1",
                "model": "model",
            })

    def test_rejects_missing_model(self):
        with self.assertRaisesRegex(ValueError, "model"):
            create_llm_client({
                "provider": "lm_studio",
                "base_url": "http://localhost:1235/v1",
                "model": "",
            })

    def test_rejects_invalid_timeout(self):
        for value in (True, 0, -1, float("nan"), float("inf"), "120"):
            with self.subTest(timeout=value):
                with self.assertRaises(ValueError):
                    create_llm_client({
                        "provider": "lm_studio",
                        "base_url": "http://localhost:1235/v1",
                        "model": "model",
                        "timeout_seconds": value,
                    })

    def test_application_uses_configured_ollama_provider(self):
        config = {
            "llm": {
                "provider": "ollama",
                "base_url": "http://localhost:11434",
                "model": "llama3.2:3b",
            }
        }

        with patch("src.orchestrator.app.load_config", return_value=config):
            assistant = CompetitionAssistant()

        self.assertIsInstance(assistant.client, OllamaClient)


if __name__ == "__main__":
    unittest.main()


class TestProviderStatus(unittest.TestCase):

    def _build_assistant(self, provider):
        from unittest.mock import Mock
        from src.orchestrator.app import CompetitionAssistant

        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        assistant.config = {
            "environment": "local",
            "llm": {
                "provider": provider,
                "model": "test-model",
            },
        }
        assistant.client = Mock()
        return assistant

    def test_status_displays_ollama_when_connected(self):
        import io
        from contextlib import redirect_stdout

        assistant = self._build_assistant("ollama")
        assistant.client.list_models.return_value = ["llama3.2:3b"]

        output = io.StringIO()
        with redirect_stdout(output):
            assistant.status()

        result = output.getvalue()
        self.assertIn("Provider    : Ollama", result)
        self.assertIn("Ollama : Connected", result)
        self.assertIn("llama3.2:3b", result)
        self.assertNotIn("LM Studio   : Connected", result)

    def test_status_displays_lm_studio_when_connected(self):
        import io
        from contextlib import redirect_stdout

        assistant = self._build_assistant("lm_studio")
        assistant.client.list_models.return_value = ["qwen2.5-coder-7b-instruct"]

        output = io.StringIO()
        with redirect_stdout(output):
            assistant.status()

        result = output.getvalue()
        self.assertIn("Provider    : LM Studio", result)
        self.assertIn("LM Studio : Connected", result)

    def test_status_displays_active_provider_on_connection_error(self):
        import io
        from contextlib import redirect_stdout

        assistant = self._build_assistant("ollama")
        assistant.client.list_models.side_effect = ConnectionError("service unavailable")

        output = io.StringIO()
        with redirect_stdout(output):
            assistant.status()

        result = output.getvalue()
        self.assertIn("Ollama : Not available", result)
        self.assertNotIn("LM Studio   : Not available", result)
