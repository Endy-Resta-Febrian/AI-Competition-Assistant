import unittest

from src.router.message_contract import normalize_chat_messages


class TestMessageContract(unittest.TestCase):

    def test_normalizes_standard_conversation(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        self.assertEqual(
            normalize_chat_messages(messages),
            messages,
        )

    def test_preserves_assistant_tool_call(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-123",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        ]

        self.assertEqual(
            normalize_chat_messages(messages),
            messages,
        )

    def test_preserves_assistant_text_with_tool_calls(self):
        messages = [
            {
                "role": "assistant",
                "content": "Checking the project.",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        ]

        result = normalize_chat_messages(messages)

        self.assertEqual(
            result[0]["content"],
            "Checking the project.",
        )
        self.assertEqual(
            result[0]["tool_calls"][0]["id"],
            "call-1",
        )

    def test_preserves_tool_result_message(self):
        messages = [
            {
                "role": "tool",
                "tool_call_id": "call-123",
                "name": "get_project_status",
                "content": '{"provider": "lm_studio"}',
            }
        ]

        self.assertEqual(
            normalize_chat_messages(messages),
            messages,
        )

    def test_tool_result_without_optional_name(self):
        messages = [
            {
                "role": "tool",
                "tool_call_id": "call-123",
                "content": '{"ok": true}',
            }
        ]

        self.assertEqual(
            normalize_chat_messages(messages),
            messages,
        )

    def test_preserves_complete_tool_round_trip(self):
        messages = [
            {
                "role": "system",
                "content": "Use tools.",
            },
            {
                "role": "user",
                "content": "Check project status.",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-123",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-123",
                "name": "get_project_status",
                "content": '{"environment": "local"}',
            },
            {
                "role": "assistant",
                "content": "The environment is local.",
            },
        ]

        result = normalize_chat_messages(messages)
        self.assertEqual(result, messages)

    def test_rejects_empty_messages(self):
        with self.assertRaises(ValueError):
            normalize_chat_messages([])

    def test_rejects_unknown_role(self):
        with self.assertRaises(ValueError):
            normalize_chat_messages([
                {"role": "unknown", "content": "text"}
            ])

    def test_rejects_empty_user_content(self):
        with self.assertRaises(ValueError):
            normalize_chat_messages([
                {"role": "user", "content": "  "}
            ])

    def test_rejects_assistant_without_content_or_tool_calls(self):
        with self.assertRaises(ValueError):
            normalize_chat_messages([
                {"role": "assistant", "content": None}
            ])

    def test_rejects_tool_message_without_call_id(self):
        with self.assertRaises(ValueError):
            normalize_chat_messages([
                {
                    "role": "tool",
                    "content": '{"ok": true}',
                }
            ])

    def test_rejects_invalid_tool_call_json(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{invalid",
                        },
                    }
                ],
            }
        ]

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            normalize_chat_messages(messages)

    def test_rejects_tool_arguments_that_are_not_objects(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "[]",
                        },
                    }
                ],
            }
        ]

        with self.assertRaisesRegex(ValueError, "must decode to an object"):
            normalize_chat_messages(messages)

    def test_rejects_tool_call_without_id(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        ]

        with self.assertRaises(ValueError):
            normalize_chat_messages(messages)

    def test_rejects_invalid_tool_call_type(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "unknown",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        ]

        with self.assertRaises(ValueError):
            normalize_chat_messages(messages)

    def test_rejects_non_string_tool_arguments(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": {},
                        },
                    }
                ],
            }
        ]

        with self.assertRaises(TypeError):
            normalize_chat_messages(messages)

    def test_does_not_mutate_input(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_project_status",
                            "arguments": "{}",
                            "extra": "ignored",
                        },
                    }
                ],
            }
        ]

        normalized = normalize_chat_messages(messages)

        self.assertIn(
            "extra",
            messages[0]["tool_calls"][0]["function"],
        )
        self.assertNotIn(
            "extra",
            normalized[0]["tool_calls"][0]["function"],
        )


if __name__ == "__main__":
    unittest.main()
