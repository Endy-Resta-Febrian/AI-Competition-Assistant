"""Conversation with the main model and with the agent."""

from src.orchestrator.model_commands import ensure_task_model


def read_multiline(prompt, cancelled, interrupted):
    """Lines up to /send, or None when the user cancels."""
    print("Ketik /send pada baris tersendiri untuk mengirim.")
    print("Ketik /cancel untuk membatalkan.\n")
    lines = []

    while True:
        try:
            line = input(prompt)
        except (KeyboardInterrupt, EOFError):
            print(f"\n{interrupted}")
            return None

        if line.strip() == "/send":
            return "\n".join(lines).strip()

        if line.strip() == "/cancel":
            print(cancelled)
            return None

        lines.append(line)


class ChatCommandsMixin:
    def ask_multiline(self):
        print("\nMode input panjang aktif.")
        print("Tempel atau tulis prompt dalam beberapa baris.")
        message = read_multiline(
            "... ", "Prompt dibatalkan.", "Input dibatalkan."
        )

        if message is None:
            return

        if not message:
            print("Prompt kosong. Tidak dikirim.")
            return

        print("\nMengirim seluruh prompt ke model lokal...")
        ensure_task_model(self, "code")

        try:
            response = self.conversation.send(message)
            print(f"\nAssistant > {response}")
        except Exception as error:
            print(f"\nLocal model error: {error}")

    def show_history(self):
        history = self.conversation.history
        print(f"\n=== CONVERSATION HISTORY ({len(history) // 2} turns) ===")

        if not history:
            print("Belum ada percakapan.")

        for message in history:
            print(f"\n{message['role'].upper()}:")
            print(message["content"])

    def run_agent(self, message):
        if not getattr(self, "agent_enabled", False) or self.agent is None:
            raise RuntimeError("Agent is disabled in app.json.")
        ensure_task_model(self, "agent")

        response = self.agent.run(message)

        print(f"\nAgent > {response}")

        trace = self.agent.last_trace

        if trace:
            print("\n=== AGENT TOOL TRACE ===")

            for item in trace:
                print(
                    f"Tool: {item.get('tool')} | "
                    f"Status: {item.get('status')} | "
                    f"Step: {item.get('step')}"
                )

        return response

    def ask_agent_multiline(self):
        print("\nAgent mode aktif.")
        print("Tulis prompt dalam beberapa baris.")
        message = read_multiline(
            "agent ... ", "Agent prompt dibatalkan.", "Agent input dibatalkan."
        )

        if message is None:
            return

        if not message:
            print("Agent prompt kosong. Tidak dikirim.")
            return

        try:
            self.run_agent(message)
        except Exception as error:
            print(f"\nAgent error: {error}")

    def show_agent_history(self):
        if not getattr(self, "agent_enabled", False) or self.agent is None:
            print("Agent tidak aktif.")
            return

        history = self.agent.history
        turns = sum(
            1 for item in history
            if item.get("role") == "user"
        )

        print(f"\n=== AGENT HISTORY ({turns} turns) ===")

        if not history:
            print("Belum ada percakapan agent.")
            return

        for message in history:
            role = message.get("role", "unknown").upper()
            content = message.get("content")

            print(f"\n{role}:")

            if content:
                print(content)

            for tool_call in message.get("tool_calls", []):
                function = tool_call.get("function", {})
                print(
                    f"Tool call: {function.get('name')} "
                    f"Arguments: {function.get('arguments')}"
                )

            if message.get("role") == "tool":
                print(f"Tool call ID: {message.get('tool_call_id')}")

    def reset_agent(self):
        if not getattr(self, "agent_enabled", False) or self.agent is None:
            print("Agent tidak aktif.")
            return

        self.agent.reset()
        print("Riwayat agent berhasil dihapus.")
