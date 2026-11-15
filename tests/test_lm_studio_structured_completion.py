import unittest
from unittest.mock import patch

from src.router.lm_studio_client import LMStudioClient


class TestLMStudioStructuredCompletion(unittest.TestCase):

    def setUp(self):
        self.client = LMStudioClient(
            base_url="http://localhost:1235/v1",
            model="google/gemma-4-e2b",
        )

        self.messages = [
            {"role": "system", "content": "Use registered tools."},
            {"role": "user", "content": "Check project status."},
        ]

        self.tool = {
            "type": "function",
            "function": {
                "name": "get_project_status",
                "description": "Read project status.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        }

        self.tool_response = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "test-call-123",
                                "type": "function",
                                "function": {
                                    "name": "get_project_status",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                }
            ]
        }

    def test_returns_complete_tool_call_response(self):
        with patch.object(
            self.client,
            "_request",
            return_value=self.tool_response,
        ) as request:
            result = self.client.chat_completion(
                self.messages,
                tools=[self.tool],
                tool_choice="required",
            )

        self.assertEqual(result, self.tool_response)

        payload = request.call_args.args[1]

        self.assertEqual(payload["model"], "google/gemma-4-e2b")
        self.assertEqual(payload["tools"], [self.tool])
        self.assertEqual(payload["tool_choice"], "required")
        self.assertFalse(payload["stream"])

    def test_chat_messages_still_returns_text(self):
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello from Gemma.",
                    }
                }
            ]
        }

        with patch.object(
            self.client,
            "_request",
            return_value=response,
        ):
            result = self.client.chat_messages(self.messages)

        self.assertEqual(result, "Hello from Gemma.")

    def test_chat_messages_returns_empty_for_tool_only_response(self):
        with patch.object(
            self.client,
            "_request",
            return_value=self.tool_response,
        ):
            result = self.client.chat_messages(self.messages)

        self.assertEqual(result, "")

    def test_rejects_required_tool_choice_without_tools(self):
        with patch.object(self.client, "_request") as request:
            with self.assertRaises(ValueError):
                self.client.chat_completion(
                    self.messages,
                    tool_choice="required",
                )

        request.assert_not_called()

    def test_rejects_invalid_tool_choice(self):
        with patch.object(self.client, "_request") as request:
            with self.assertRaises(ValueError):
                self.client.chat_completion(
                    self.messages,
                    tools=[self.tool],
                    tool_choice="invalid",
                )

        request.assert_not_called()

    def test_rejects_tool_without_function(self):
        with patch.object(self.client, "_request") as request:
            with self.assertRaises(ValueError):
                self.client.chat_completion(
                    self.messages,
                    tools=[{"type": "function"}],
                )

        request.assert_not_called()

    def test_rejects_invalid_temperature(self):
        for temperature in (-0.1, 2.1, float("nan"), True):
            with self.subTest(temperature=temperature):
                with self.assertRaises((ValueError, TypeError)):
                    self.client.chat_completion(
                        self.messages,
                        temperature=temperature,
                    )

    def test_rejects_empty_choices(self):
        with patch.object(
            self.client,
            "_request",
            return_value={"choices": []},
        ):
            with self.assertRaisesRegex(RuntimeError, "no response choices"):
                self.client.chat_completion(self.messages)

    def test_rejects_invalid_response_message(self):
        with patch.object(
            self.client,
            "_request",
            return_value={"choices": [{"message": None}]},
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid response message"):
                self.client.chat_completion(self.messages)


if __name__ == "__main__":
    unittest.main()
