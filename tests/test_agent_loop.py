import json
import unittest
from pathlib import Path

from src.agent.loop import AgentLoop
from src.agent.tools import ToolDefinition, ToolRegistry


def final_response(content):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                },
            }
        ]
    }


def tool_response(*calls):
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for call_id, name, arguments in calls
                    ],
                },
            }
        ]
    }


class FakeClient:

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_completion(self, messages, **kwargs):
        self.calls.append({
            "messages": json.loads(json.dumps(messages)),
            "kwargs": kwargs,
        })

        if not self.responses:
            raise RuntimeError("No fake response available.")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def create_registry(handler=None, read_only=True, confirmation=False):
    registry = ToolRegistry(allowed_roots=[Path.cwd()])

    registry.register(
        ToolDefinition(
            name="echo_tool",
            description="Echo a supplied value.",
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                },
                "required": ["value"],
                "additionalProperties": False,
            },
            handler=handler or (
                lambda value: {"echo": value}
            ),
            read_only=read_only,
            requires_confirmation=confirmation,
        )
    )

    return registry


class TestAgentLoop(unittest.TestCase):

    def test_returns_final_text_without_tool_call(self):
        client = FakeClient([
            final_response("Hello from agent.")
        ])
        agent = AgentLoop(client, create_registry())

        result = agent.run("Say hello.")

        self.assertEqual(result, "Hello from agent.")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(agent.history), 2)

    def test_executes_tool_and_returns_followup_answer(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"echo": value}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "hello"})
            ),
            final_response("The tool returned hello."),
        ])

        agent = AgentLoop(
            client,
            create_registry(handler=handler),
        )

        result = agent.run("Use the echo tool.")

        self.assertEqual(result, "The tool returned hello.")
        self.assertEqual(executions, ["hello"])
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(
            client.calls[1]["messages"][-2]["role"],
            "assistant",
        )
        self.assertEqual(
            client.calls[1]["messages"][-1]["role"],
            "tool",
        )
        self.assertIn(
            '"echo": "hello"',
            client.calls[1]["messages"][-1]["content"],
        )

    def test_unknown_tool_returns_error_to_model(self):
        client = FakeClient([
            tool_response(
                ("call-1", "missing_tool", {})
            ),
            final_response("The requested tool was unavailable."),
        ])

        agent = AgentLoop(client, create_registry())

        result = agent.run("Use a missing tool.")

        self.assertEqual(
            result,
            "The requested tool was unavailable.",
        )

        tool_message = client.calls[1]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertIn("Unknown tool", tool_message["content"])

        self.assertEqual(
            agent.last_trace[0]["status"],
            "error",
        )

    def test_invalid_tool_arguments_do_not_execute_handler(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"echo": value}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {})
            ),
            final_response("The arguments were invalid."),
        ])

        agent = AgentLoop(
            client,
            create_registry(handler=handler),
        )

        agent.run("Call echo tool.")

        self.assertEqual(executions, [])
        self.assertIn(
            "Missing required",
            client.calls[1]["messages"][-1]["content"],
        )

    def test_tool_exception_is_returned_as_error_message(self):
        def handler(value):
            raise RuntimeError("controlled test error")

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "test"})
            ),
            final_response("The tool encountered an error."),
        ])

        agent = AgentLoop(
            client,
            create_registry(handler=handler),
        )

        result = agent.run("Run the tool.")

        self.assertEqual(
            result,
            "The tool encountered an error.",
        )
        self.assertIn(
            "controlled test error",
            client.calls[1]["messages"][-1]["content"],
        )

    def test_mutating_tool_is_blocked_without_approval(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"changed": True}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "change"})
            ),
            final_response("The action was blocked."),
        ])

        registry = create_registry(
            handler=handler,
            read_only=False,
            confirmation=True,
        )

        agent = AgentLoop(client, registry)
        result = agent.run("Change something.")

        self.assertEqual(result, "The action was blocked.")
        self.assertEqual(executions, [])
        self.assertIn(
            "explicit user approval",
            client.calls[1]["messages"][-1]["content"],
        )

    def test_mutating_tool_runs_after_explicit_approval(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"changed": value}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "approved"})
            ),
            final_response("Action completed."),
        ])

        registry = create_registry(
            handler=handler,
            read_only=False,
            confirmation=True,
        )

        approvals = []

        def approve(definition, arguments):
            approvals.append(definition.name)
            return True

        agent = AgentLoop(
            client,
            registry,
            approval_callback=approve,
        )

        result = agent.run("Perform approved action.")

        self.assertEqual(result, "Action completed.")
        self.assertEqual(executions, ["approved"])
        self.assertEqual(approvals, ["echo_tool"])

    def test_max_tool_calls_prevents_entire_excess_batch(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"echo": value}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "one"}),
                ("call-2", "echo_tool", {"value": "two"}),
            )
        ])

        agent = AgentLoop(
            client,
            create_registry(handler=handler),
            max_tool_calls=1,
        )

        result = agent.run("Call two tools.")

        self.assertIn("tool call limit", result)
        self.assertEqual(executions, [])
        self.assertEqual(len(agent.history), 2)

    def test_max_steps_prevents_last_tool_execution(self):
        executions = []

        def handler(value):
            executions.append(value)
            return {"echo": value}

        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "one"})
            ),
            tool_response(
                ("call-2", "echo_tool", {"value": "two"})
            ),
        ])

        agent = AgentLoop(
            client,
            create_registry(handler=handler),
            max_steps=2,
        )

        result = agent.run("Keep using tools.")

        self.assertIn("step limit", result)
        self.assertEqual(executions, ["one"])
        self.assertEqual(len(client.calls), 2)

    def test_rejects_invalid_tool_call_json_without_execution(self):
        client = FakeClient([
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "echo_tool",
                                        "arguments": "{invalid",
                                    },
                                }
                            ],
                        },
                    }
                ]
            }
        ])

        agent = AgentLoop(client, create_registry())

        with self.assertRaises(ValueError):
            agent.run("Call the tool.")

        self.assertEqual(agent.history, [])

    def test_rejects_duplicate_tool_call_ids(self):
        client = FakeClient([
            tool_response(
                ("same-id", "echo_tool", {"value": "one"}),
                ("same-id", "echo_tool", {"value": "two"}),
            )
        ])

        agent = AgentLoop(client, create_registry())

        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            agent.run("Call tools.")

        self.assertEqual(agent.history, [])

    def test_rejects_tool_calls_with_wrong_finish_reason(self):
        response = tool_response(
            ("call-1", "echo_tool", {"value": "one"})
        )
        response["choices"][0]["finish_reason"] = "stop"

        client = FakeClient([response])
        agent = AgentLoop(client, create_registry())

        with self.assertRaisesRegex(RuntimeError, "finish_reason"):
            agent.run("Call the tool.")

        self.assertEqual(agent.history, [])

    def test_rejects_empty_final_response(self):
        client = FakeClient([
            final_response("   ")
        ])
        agent = AgentLoop(client, create_registry())

        with self.assertRaisesRegex(RuntimeError, "empty final"):
            agent.run("Say something.")

        self.assertEqual(agent.history, [])

    def test_model_connection_error_does_not_commit_history(self):
        client = FakeClient([
            ConnectionError("server unavailable")
        ])
        agent = AgentLoop(client, create_registry())

        with self.assertRaises(ConnectionError):
            agent.run("Hello.")

        self.assertEqual(agent.history, [])

    def test_reset_clears_history_and_trace(self):
        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "hello"})
            ),
            final_response("Done."),
        ])

        agent = AgentLoop(client, create_registry())
        agent.run("Use the tool.")

        self.assertTrue(agent.history)
        self.assertTrue(agent.last_trace)

        agent.reset()

        self.assertEqual(agent.history, [])
        self.assertEqual(agent.last_trace, [])

    def test_history_is_limited_by_complete_user_turns(self):
        client = FakeClient([
            final_response("answer 1"),
            final_response("answer 2"),
            final_response("answer 3"),
        ])

        agent = AgentLoop(
            client,
            create_registry(),
            max_turns=2,
        )

        agent.run("question 1")
        agent.run("question 2")
        agent.run("question 3")

        self.assertEqual(
            [item["content"] for item in agent.history],
            [
                "question 2",
                "answer 2",
                "question 3",
                "answer 3",
            ],
        )

    def test_history_property_returns_copy(self):
        client = FakeClient([
            final_response("answer")
        ])

        agent = AgentLoop(client, create_registry())
        agent.run("question")

        exposed = agent.history
        exposed.clear()

        self.assertEqual(len(agent.history), 2)

    def test_tool_result_is_truncated(self):
        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "large"})
            ),
            final_response("Received truncated result."),
        ])

        registry = create_registry(
            handler=lambda value: {"data": "x" * 2000}
        )

        agent = AgentLoop(
            client,
            registry,
            max_tool_result_chars=300,
        )

        agent.run("Get a large result.")

        tool_content = client.calls[1]["messages"][-1]["content"]
        parsed = json.loads(tool_content)

        self.assertTrue(parsed["truncated"])
        self.assertLessEqual(len(tool_content), 300)

    def test_rejects_client_without_structured_completion(self):
        with self.assertRaises(TypeError):
            AgentLoop(
                object(),
                create_registry(),
            )

    def test_rejects_invalid_max_steps(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AgentLoop(
                        FakeClient([]),
                        create_registry(),
                        max_steps=value,
                    )

    def test_rejects_invalid_max_tool_calls(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AgentLoop(
                        FakeClient([]),
                        create_registry(),
                        max_tool_calls=value,
                    )

    def test_last_trace_records_successful_tool(self):
        client = FakeClient([
            tool_response(
                ("call-1", "echo_tool", {"value": "trace"})
            ),
            final_response("Completed."),
        ])

        agent = AgentLoop(client, create_registry())
        agent.run("Use the tool.")

        self.assertEqual(
            agent.last_trace[0]["tool"],
            "echo_tool",
        )
        self.assertEqual(
            agent.last_trace[0]["status"],
            "success",
        )


    def test_empty_tool_calls_with_stop_is_treated_as_final_response(self):
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Gemma answered normally.",
                        "tool_calls": [],
                    },
                }
            ]
        }

        client = FakeClient([response])
        agent = AgentLoop(client, create_registry())

        result = agent.run("Answer normally.")

        self.assertEqual(result, "Gemma answered normally.")
        self.assertEqual(agent.last_trace, [])
        self.assertEqual(len(agent.history), 2)

    def test_empty_tool_calls_with_tool_calls_finish_reason_is_rejected(self):
        response = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [],
                    },
                }
            ]
        }

        client = FakeClient([response])
        agent = AgentLoop(client, create_registry())

        with self.assertRaisesRegex(
            RuntimeError,
            "returned no tool calls",
        ):
            agent.run("Call a tool.")

        self.assertEqual(agent.history, [])


if __name__ == "__main__":
    unittest.main()
