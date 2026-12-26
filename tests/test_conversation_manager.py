import unittest

from src.router.conversation import (
    DEFAULT_SYSTEM_PROMPT,
    ConversationManager,
)


class FakeClient:

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []
        self.error = None

    def chat_messages(self, messages):
        self.calls.append([dict(item) for item in messages])

        if self.error is not None:
            raise self.error

        if not self.responses:
            return "default response"

        return self.responses.pop(0)


class TestConversationManager(unittest.TestCase):

    def test_default_system_prompt_is_included(self):
        client = FakeClient(["hello"])
        manager = ConversationManager(client)

        result = manager.send("Hi")

        self.assertEqual(result, "hello")
        self.assertEqual(
            client.calls[0][0],
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        )

    def test_custom_system_prompt_is_used(self):
        client = FakeClient(["answer"])
        manager = ConversationManager(
            client,
            system_prompt="You are a statistics assistant.",
        )

        manager.send("Explain regression")

        self.assertEqual(
            client.calls[0][0]["content"],
            "You are a statistics assistant.",
        )

    def test_second_turn_receives_previous_context(self):
        client = FakeClient(["first answer", "second answer"])
        manager = ConversationManager(client)

        manager.send("My name is Endy.")
        manager.send("What is my name?")

        second_call = client.calls[1]
        self.assertEqual(
            second_call[-3:],
            [
                {"role": "user", "content": "My name is Endy."},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "What is my name?"},
            ],
        )

    def test_history_contains_only_successful_turns(self):
        client = FakeClient(["answer one", "answer two"])
        manager = ConversationManager(client)

        manager.send("question one")
        manager.send("question two")

        self.assertEqual(
            manager.history,
            [
                {"role": "user", "content": "question one"},
                {"role": "assistant", "content": "answer one"},
                {"role": "user", "content": "question two"},
                {"role": "assistant", "content": "answer two"},
            ],
        )

    def test_history_is_limited_to_max_turns(self):
        client = FakeClient(["a1", "a2", "a3"])
        manager = ConversationManager(client, max_turns=2)

        manager.send("q1")
        manager.send("q2")
        manager.send("q3")

        self.assertEqual(
            manager.history,
            [
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "q3"},
                {"role": "assistant", "content": "a3"},
            ],
        )

    def test_reset_clears_history(self):
        client = FakeClient(["answer one", "answer two"])
        manager = ConversationManager(client)

        manager.send("first question")
        manager.reset()
        manager.send("second question")

        second_call = client.calls[1]
        self.assertEqual(
            second_call,
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": "second question"},
            ],
        )
        self.assertEqual(len(manager.history), 2)

    def test_empty_message_is_rejected(self):
        client = FakeClient()
        manager = ConversationManager(client)

        for message in ("", "   ", None, 123):
            with self.subTest(message=message):
                with self.assertRaises(ValueError):
                    manager.send(message)

        self.assertEqual(client.calls, [])
        self.assertEqual(manager.history, [])

    def test_thinking_is_removed_from_answer_and_history(self):
        client = FakeClient(["<think>plan the code</think>\nfinal answer"])
        manager = ConversationManager(client)

        self.assertEqual(manager.send("Hi"), "final answer")
        self.assertEqual(manager.history[1]["content"], "final answer")

    def test_only_thinking_is_an_error_and_not_committed(self):
        client = FakeClient(["<think>still thinking when cut off"])
        manager = ConversationManager(client)

        with self.assertRaises(RuntimeError):
            manager.send("Hi")

        self.assertEqual(manager.history, [])

    def test_failed_client_call_does_not_commit_turn(self):
        client = FakeClient()
        client.error = ConnectionError("server unavailable")
        manager = ConversationManager(client)

        with self.assertRaises(ConnectionError):
            manager.send("question")

        self.assertEqual(manager.history, [])

    def test_empty_model_response_does_not_commit_turn(self):
        client = FakeClient(["   "])
        manager = ConversationManager(client)

        with self.assertRaisesRegex(RuntimeError, "empty or invalid"):
            manager.send("question")

        self.assertEqual(manager.history, [])

    def test_non_string_model_response_does_not_commit_turn(self):
        client = FakeClient([None])
        manager = ConversationManager(client)

        with self.assertRaisesRegex(RuntimeError, "empty or invalid"):
            manager.send("question")

        self.assertEqual(manager.history, [])

    def test_history_property_returns_defensive_copy(self):
        client = FakeClient(["answer"])
        manager = ConversationManager(client)
        manager.send("question")

        exposed_history = manager.history
        exposed_history.clear()

        self.assertEqual(len(manager.history), 2)

    def test_rejects_invalid_max_turns(self):
        client = FakeClient()

        for value in (0, -1, True, 1.5, "10"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ConversationManager(client, max_turns=value)

    def test_rejects_client_without_chat_messages(self):
        with self.assertRaisesRegex(TypeError, "chat_messages"):
            ConversationManager(object())

    def test_rejects_empty_system_prompt(self):
        client = FakeClient()

        with self.assertRaises(ValueError):
            ConversationManager(client, system_prompt="   ")


if __name__ == "__main__":
    unittest.main()
