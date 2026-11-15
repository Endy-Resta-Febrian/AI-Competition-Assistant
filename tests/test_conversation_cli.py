import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from src.orchestrator.app import CompetitionAssistant
from src.router.conversation import ConversationManager


class FakeChatClient:

    def __init__(self):
        self.calls = []

    def chat_messages(self, messages):
        self.calls.append([dict(message) for message in messages])
        return f"response-{len(self.calls)}"


class TestConversationCLI(unittest.TestCase):

    def setUp(self):
        self.assistant = CompetitionAssistant.__new__(
            CompetitionAssistant
        )
        self.assistant.config = {
            "environment": "local",
            "llm": {
                "provider": "lm_studio",
                "model": "test-model",
            },
        }
        self.client = FakeChatClient()
        self.assistant.client = self.client
        self.assistant.conversation = ConversationManager(self.client)

    def test_multiline_ask_uses_conversation_manager(self):
        with patch(
            "builtins.input",
            side_effect=["Baris pertama", "Baris kedua", "/send"],
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.ask_multiline()

        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(
            self.client.calls[0][-1],
            {
                "role": "user",
                "content": "Baris pertama\nBaris kedua",
            },
        )
        self.assertEqual(len(self.assistant.conversation.history), 2)
        self.assertIn("response-1", output.getvalue())

    def test_multiline_cancel_does_not_send_message(self):
        with patch("builtins.input", side_effect=["draft", "/cancel"]):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.ask_multiline()

        self.assertEqual(self.client.calls, [])
        self.assertEqual(self.assistant.conversation.history, [])
        self.assertIn("dibatalkan", output.getvalue().lower())

    def test_generic_cli_messages_share_conversation_context(self):
        commands = [
            "Pertanyaan pertama",
            "Pertanyaan lanjutan",
            "/quit",
        ]

        with patch("builtins.input", side_effect=commands):
            with redirect_stdout(io.StringIO()):
                self.assistant.run()

        self.assertEqual(len(self.client.calls), 2)
        second_call = self.client.calls[1]

        self.assertEqual(
            second_call[-3:],
            [
                {"role": "user", "content": "Pertanyaan pertama"},
                {"role": "assistant", "content": "response-1"},
                {"role": "user", "content": "Pertanyaan lanjutan"},
            ],
        )

    def test_reset_command_clears_conversation(self):
        self.assistant.conversation.send("Previous question")

        commands = ["/reset", "/quit"]
        with patch("builtins.input", side_effect=commands):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.run()

        self.assertEqual(self.assistant.conversation.history, [])
        self.assertIn("dihapus", output.getvalue().lower())

    def test_history_command_displays_session_messages(self):
        self.assistant.conversation.send("What is regression?")

        commands = ["/history", "/quit"]
        with patch("builtins.input", side_effect=commands):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.run()

        result = output.getvalue()
        self.assertIn("CONVERSATION HISTORY (1 turns)", result)
        self.assertIn("What is regression?", result)
        self.assertIn("response-1", result)

    def test_reset_does_not_delete_client_or_change_provider(self):
        self.assistant.conversation.send("Question")

        with patch("builtins.input", side_effect=["/reset", "/quit"]):
            with redirect_stdout(io.StringIO()):
                self.assistant.run()

        self.assertIs(self.assistant.client, self.client)
        self.assertEqual(
            self.assistant.config["llm"]["provider"],
            "lm_studio",
        )


if __name__ == "__main__":
    unittest.main()
