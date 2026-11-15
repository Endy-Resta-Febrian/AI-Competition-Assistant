import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from src.orchestrator.app import CompetitionAssistant


class FakeAgent:

    def __init__(self):
        self.calls = []
        self.history = []
        self.last_trace = []

    def run(self, message):
        self.calls.append(message)

        self.history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": "agent-response"},
        ])

        return "agent-response"

    def reset(self):
        self.calls.clear()
        self.history.clear()
        self.last_trace.clear()


class TestAgentCLI(unittest.TestCase):

    def setUp(self):
        self.assistant = CompetitionAssistant.__new__(
            CompetitionAssistant
        )

        self.assistant.config = {
            "environment": "local",
            "llm": {
                "provider": "lm_studio",
                "model": "qwen-test",
            },
            "agent": {
                "enabled": True,
                "model": "gemma-test",
            },
        }

        self.assistant.agent_enabled = True
        self.assistant.agent = FakeAgent()

    def test_run_agent_sends_prompt(self):
        with redirect_stdout(io.StringIO()):
            result = self.assistant.run_agent("Inspect this dataset.")

        self.assertEqual(result, "agent-response")
        self.assertEqual(
            self.assistant.agent.calls,
            ["Inspect this dataset."],
        )

    def test_agent_multiline_sends_combined_prompt(self):
        with patch(
            "builtins.input",
            side_effect=[
                "First line",
                "Second line",
                "/send",
            ],
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.ask_agent_multiline()

        self.assertEqual(
            self.assistant.agent.calls,
            ["First line\nSecond line"],
        )
        self.assertIn("agent-response", output.getvalue())

    def test_agent_multiline_cancel_does_not_send(self):
        with patch(
            "builtins.input",
            side_effect=["Draft prompt", "/cancel"],
        ):
            with redirect_stdout(io.StringIO()):
                self.assistant.ask_agent_multiline()

        self.assertEqual(self.assistant.agent.calls, [])

    def test_agent_history_displays_messages(self):
        self.assistant.agent.run("Check project status.")

        output = io.StringIO()
        with redirect_stdout(output):
            self.assistant.show_agent_history()

        result = output.getvalue()

        self.assertIn("AGENT HISTORY (1 turns)", result)
        self.assertIn("Check project status.", result)
        self.assertIn("agent-response", result)

    def test_agent_reset_clears_only_agent_history(self):
        self.assistant.agent.run("Question")

        output = io.StringIO()
        with redirect_stdout(output):
            self.assistant.reset_agent()

        self.assertEqual(self.assistant.agent.history, [])
        self.assertIn("berhasil dihapus", output.getvalue())

        self.assertEqual(
            self.assistant.config["llm"]["model"],
            "qwen-test",
        )

    def test_agent_disabled_blocks_execution(self):
        self.assistant.agent_enabled = False

        with self.assertRaisesRegex(RuntimeError, "disabled"):
            self.assistant.run_agent("Do something.")

        self.assertEqual(self.assistant.agent.calls, [])

    def test_cli_agent_command_routes_to_agent(self):
        commands = [
            "/agent Inspect the current project.",
            "/quit",
        ]

        with patch("builtins.input", side_effect=commands):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assistant.run()

        self.assertEqual(
            self.assistant.agent.calls,
            ["Inspect the current project."],
        )
        self.assertIn("agent-response", output.getvalue())

    def test_chat_and_agent_model_configuration_remain_separate(self):
        self.assertEqual(
            self.assistant.config["llm"]["model"],
            "qwen-test",
        )
        self.assertEqual(
            self.assistant.config["agent"]["model"],
            "gemma-test",
        )


if __name__ == "__main__":
    unittest.main()
