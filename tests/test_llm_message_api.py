import unittest
from unittest.mock import patch

from src.router.lm_studio_client import LMStudioClient
from src.router.ollama_client import OllamaClient


class TestLMStudioMessageAPI(unittest.TestCase):

    def setUp(self):
        self.client = LMStudioClient(
            base_url="http://localhost:1235/v1",
            model="test-model",
        )

    def test_chat_messages_sends_conversation_history(self):
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Continue"},
        ]

        expected_payload = {
            "model": "test-model",
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }

        with patch.object(
            self.client,
            "_request",
            return_value={
                "choices": [
                    {"message": {"content": "Continuation"}}
                ]
            },
        ) as request:
            result = self.client.chat_messages(messages)

        self.assertEqual(result, "Continuation")
        request.assert_called_once_with(
            "chat/completions",
            expected_payload,
        )

    def test_chat_preserves_single_message_interface(self):
        with patch.object(
            self.client,
            "_request",
            return_value={
                "choices": [{"message": {"content": "Hello back"}}]
            },
        ) as request:
            result = self.client.chat("Hello")

        self.assertEqual(result, "Hello back")
        payload = request.call_args.args[1]
        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": "Hello"}],
        )

    def test_chat_messages_rejects_empty_choices(self):
        with patch.object(
            self.client,
            "_request",
            return_value={"choices": []},
        ):
            with self.assertRaisesRegex(RuntimeError, "no response choices"):
                self.client.chat_messages([
                    {"role": "user", "content": "Hello"}
                ])


class TestOllamaMessageAPI(unittest.TestCase):

    def setUp(self):
        self.client = OllamaClient(
            base_url="http://localhost:11434",
            model="llama3.2:3b",
        )

    def test_chat_messages_sends_conversation_history(self):
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Continue"},
        ]

        expected_payload = {
            "model": "llama3.2:3b",
            "messages": messages,
            "stream": False,
        }

        with patch.object(
            self.client,
            "_request",
            return_value={
                "message": {"content": "Continuation"}
            },
        ) as request:
            result = self.client.chat_messages(messages)

        self.assertEqual(result, "Continuation")
        request.assert_called_once_with(
            "api/chat",
            expected_payload,
        )

    def test_chat_preserves_single_message_interface(self):
        with patch.object(
            self.client,
            "_request",
            return_value={"message": {"content": "Hello back"}},
        ) as request:
            result = self.client.chat("Hello")

        self.assertEqual(result, "Hello back")
        payload = request.call_args.args[1]
        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": "Hello"}],
        )


class TestChatMessageValidation(unittest.TestCase):

    def setUp(self):
        self.lm_client = LMStudioClient(
            "http://localhost:1235/v1",
            "test-model",
        )
        self.ollama_client = OllamaClient(
            "http://localhost:11434",
            "test-model",
        )

    def test_rejects_empty_message_list(self):
        for client in (self.lm_client, self.ollama_client):
            with self.subTest(client=type(client).__name__):
                with self.assertRaises(ValueError):
                    client.chat_messages([])

    def test_rejects_non_list_messages(self):
        for client in (self.lm_client, self.ollama_client):
            with self.subTest(client=type(client).__name__):
                with self.assertRaises(ValueError):
                    client.chat_messages("Hello")

    def test_rejects_unsupported_role(self):
        for client in (self.lm_client, self.ollama_client):
            with self.subTest(client=type(client).__name__):
                with self.assertRaises(ValueError):
                    client.chat_messages([
                        {"role": "tool", "content": "result"}
                    ])

    def test_rejects_empty_content(self):
        for client in (self.lm_client, self.ollama_client):
            with self.subTest(client=type(client).__name__):
                with self.assertRaises(ValueError):
                    client.chat_messages([
                        {"role": "user", "content": "   "}
                    ])

    def test_rejects_non_mapping_message(self):
        for client in (self.lm_client, self.ollama_client):
            with self.subTest(client=type(client).__name__):
                with self.assertRaises(TypeError):
                    client.chat_messages(["Hello"])

    def test_does_not_mutate_input_messages(self):
        messages = [
            {"role": "user", "content": "Hello", "metadata": "ignored"}
        ]

        with patch.object(
            self.lm_client,
            "_request",
            return_value={
                "choices": [{"message": {"content": "Hi"}}]
            },
        ) as request:
            self.lm_client.chat_messages(messages)

        self.assertEqual(
            messages,
            [{"role": "user", "content": "Hello", "metadata": "ignored"}],
        )
        self.assertEqual(
            request.call_args.args[1]["messages"],
            [{"role": "user", "content": "Hello"}],
        )


if __name__ == "__main__":
    unittest.main()
