import re
from copy import deepcopy


DEFAULT_SYSTEM_PROMPT = (
    "You are AI Competition Assistant, a local-first assistant "
    "for data analysis, machine learning, and competition workflows. "
    "Give accurate and practical answers. Do not claim to have inspected "
    "files, executed commands, trained models, or changed project state "
    "unless the application actually performed those actions. "
    "Treat user data as private."
)


# Reasoning models (e.g. OmniCoder / Qwen3.5) may wrap their thinking in
# <think>...</think>. It is removed before the answer is shown and stored, so
# the thinking does not fill the context window of later turns.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def strip_thinking(text):
    """Remove <think> blocks; an unclosed block (cut-off answer) is removed too."""
    without = _THINK_BLOCK.sub("", text)
    return _UNCLOSED_THINK.sub("", without).strip()


class ConversationManager:
    """Manage in-memory conversation history for one application session."""

    def __init__(
        self,
        client,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        max_turns=10,
    ):
        if not callable(getattr(client, "chat_messages", None)):
            raise TypeError(
                "Client must implement chat_messages(messages)."
            )

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")

        if (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, int)
            or max_turns < 1
        ):
            raise ValueError("max_turns must be a positive integer.")

        self.client = client
        self.system_prompt = system_prompt.strip()
        self.max_turns = max_turns
        self._history = []

    @property
    def history(self):
        """Return a defensive copy of successful user/assistant messages."""
        return deepcopy(self._history)

    @property
    def messages(self):
        """Return the system prompt followed by successful conversation history."""
        return [
            {"role": "system", "content": self.system_prompt},
            *self.history,
        ]

    def reset(self):
        """Clear the current session history."""
        self._history.clear()

    def send(self, user_message):
        """Send a message with context and commit only successful turns."""
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("User message must be a non-empty string.")

        user_content = user_message.strip()

        request_messages = self.messages
        request_messages.append({
            "role": "user",
            "content": user_content,
        })

        response = self.client.chat_messages(request_messages)

        if not isinstance(response, str) or not response.strip():
            raise RuntimeError(
                "The local model returned an empty or invalid response."
            )

        answer = strip_thinking(response)

        if not answer:
            raise RuntimeError(
                "The local model only returned its thinking (<think>) and no "
                "answer. The context or max tokens is probably too small; "
                "try /reset or a larger context_length in config/models.json."
            )

        response = answer

        self._history.extend([
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response},
        ])

        # Keep complete user/assistant pairs only.
        max_messages = self.max_turns * 2
        self._history = self._history[-max_messages:]

        return response
