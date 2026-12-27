"""The assistant as a child process of the terminal view.

It is the same ``CompetitionAssistant`` as in the plain terminal. It runs apart
from the screen so that a long command can be stopped, and so that nothing a
library prints can damage the view.

stdin: one JSON object per line, ``{"type": "start" | "run" | "reply" | "stop", ...}``.
stdout: the normal output of the commands. Between it are events, written as
``\\x1e<nonce><json>\\x1e``; the nonce comes from the parent in "start".
"""

import _thread
import builtins
import json
import os
import queue
import sys
import threading


class Channel:
    """The private side of stdin and stdout."""

    def __init__(self, stdin, nonce):
        self._stdin, self.nonce = stdin, nonce
        self.lines, self.replies = queue.Queue(), queue.Queue()
        self.busy = False

    def send(self, kind, **data):
        sys.stdout.flush()
        text = json.dumps({"type": kind, **data}, ensure_ascii=True, default=str)
        sys.stdout.buffer.write(f"\x1e{self.nonce}{text}\x1e".encode("ascii"))
        sys.stdout.buffer.flush()

    def listen(self):
        """Reader thread; the end of stdin means that the view is gone."""
        for raw in self._stdin:
            message = json.loads(raw)
            if message["type"] == "run":
                self.lines.put(message["line"])
            elif message["type"] == "reply":
                self.replies.put(message["text"])
            elif message["type"] == "stop" and self.busy:
                _thread.interrupt_main()
        os._exit(0)

    def ask(self, prompt=""):
        """Replaces ``input``: the view shows the prompt and sends the answer."""
        while not self.replies.empty():
            self.replies.get_nowait()
        self.send("input", prompt=str(prompt))
        return _wait(self.replies)


def _wait(source):
    # A wait without a time limit cannot be interrupted on Windows.
    while True:
        try:
            return source.get(timeout=0.2)
        except queue.Empty:
            continue


def run_line(assistant, line):
    """One line, handled as in ``CompetitionAssistant.run``."""
    if line == "/quit":
        from src.integrations.auto_vault import on_quit
        on_quit()
    elif not assistant._run_command(line):
        assistant._chat(line)


def _histories(assistant):
    agent = getattr(assistant, "agent", None)
    return {"chat": assistant.conversation.history, "agent": agent.history if agent else []}


def _restore(assistant, histories):
    assistant.conversation._history = list(histories.get("chat") or [])
    if getattr(assistant, "agent", None):
        assistant.agent._history = list(histories.get("agent") or [])


def _report_connection(channel, assistant):
    """Runs in a thread: a server that does not answer must not hold the commands up."""
    from src.router.factory import create_llm_client
    try:
        models = create_llm_client({**assistant.config["llm"], "timeout_seconds": 3}).list_models()
        channel.send("connection", ok=True, models=models)
    except Exception as error:
        channel.send("connection", ok=False, error=str(error))


def _check_connection(channel, assistant):
    threading.Thread(target=_report_connection, args=(channel, assistant), daemon=True).start()


def serve(channel, assistant):
    config = assistant.config
    channel.send("ready", provider=config["llm"]["provider"], chat_model=config["llm"]["model"],
                 agent_model=config["agent"]["model"] if getattr(assistant, "agent", None) else None)
    _check_connection(channel, assistant)
    while True:
        try:
            line = _wait(channel.lines)
        except KeyboardInterrupt:       # a stop that came just after the command had ended
            continue
        stopped = False
        try:
            channel.busy = True
            run_line(assistant, line)
        except KeyboardInterrupt:
            stopped = True
        except EOFError:
            pass
        except (Exception, SystemExit) as error:
            print(f"\nError: {error}")
        finally:
            channel.busy = False
        channel.send("done", stopped=stopped, histories=_histories(assistant))
        _check_connection(channel, assistant)


def main():
    # Keep the message pipe away from the commands and the programs they start.
    private = os.fdopen(os.dup(0), "r", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)

    start = json.loads(private.readline())
    channel = Channel(private, start["nonce"])
    builtins.input = channel.ask
    threading.Thread(target=channel.listen, daemon=True).start()
    try:
        from src.orchestrator.app import CompetitionAssistant
        assistant = CompetitionAssistant()
        _restore(assistant, start.get("histories") or {})
    except Exception as error:
        channel.send("failed", error=f"{type(error).__name__}: {error}")
        return 1
    serve(channel, assistant)


if __name__ == "__main__":
    sys.exit(main())
