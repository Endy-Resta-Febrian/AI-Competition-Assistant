"""The view's side of ``src.tui.worker``: start it, read it, stop it."""

import codecs
import json
import os
import secrets
import subprocess
import sys
import threading

from src.ui.chat_run import CommandRunner

MARK = "\x1e"


class EventReader:
    """Splits the worker's stream into ("text", str) and ("event", dict)."""

    def __init__(self, nonce):
        self._start = MARK + nonce
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._rest = ""

    def feed(self, chunk, final=False):
        data = self._rest + self._decoder.decode(chunk, final)
        self._rest = ""
        found = []

        def text(value):
            if value:
                found.append(("text", value))

        while data:
            begin = data.find(MARK)
            if begin < 0:
                text(data)
                break
            text(data[:begin])
            data = data[begin:]
            if not data.startswith(self._start):
                if self._start.startswith(data) and not final:
                    self._rest = data
                    break
                text(data[:1])          # a program printed this character itself
                data = data[1:]
                continue
            end = data.find(MARK, len(self._start))
            if end < 0:
                self._rest = "" if final else data
                break
            found.append(("event", json.loads(data[len(self._start):end])))
            data = data[end + 1:]
        return found


class AssistantProcess:
    """One worker process. ``listener(process, kind, value)`` is called from a reader thread."""

    def __init__(self, repo_root, listener, options=None, histories=None, argv=None):
        self.listener = listener
        self._lock = threading.Lock()
        nonce = secrets.token_hex(8)
        environment = dict(os.environ, PYTHONIOENCODING="utf-8")
        environment.pop("PYTHONUNBUFFERED", None)       # the worker needs its buffer to write an event in one piece
        settings = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
                    "cwd": repo_root, "env": environment}
        if os.name == "nt":
            settings["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            settings["start_new_session"] = True
        self._process = subprocess.Popen(argv or [sys.executable, "-m", "src.tui.worker"], **settings)
        self._send({"type": "start", "nonce": nonce, "histories": histories or {},
                    "options": {**(options or {}), "repo_root": repo_root}})
        threading.Thread(target=self._read, args=(EventReader(nonce),), daemon=True).start()

    def _send(self, message):
        try:
            with self._lock:
                self._process.stdin.write((json.dumps(message) + "\n").encode("ascii"))
                self._process.stdin.flush()
        except (OSError, ValueError):
            pass                        # the process has ended; the listener gets "exit"

    def _read(self, reader):
        stream = self._process.stdout
        while chunk := stream.read1(65536):
            for kind, value in reader.feed(chunk):
                self.listener(self, kind, value)
        for kind, value in reader.feed(b"", final=True):
            self.listener(self, kind, value)
        self.listener(self, "exit", self._process.wait())

    def ask(self, text, mode):
        self._send({"type": "ask", "text": text, "mode": mode})

    def stop(self):
        """Stop the answer in progress."""
        self._send({"type": "stop"})

    def confirm(self, card):
        self._send({"type": "confirm", "id": card})

    def cancel(self, job):
        self._send({"type": "cancel", "id": job})

    def close(self, seconds=8):
        """Let the worker stop its jobs and end; after ``seconds`` it is ended by force."""
        try:
            self._process.stdin.close()
            self._process.wait(seconds)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()

    def kill(self):
        """End the process and every program it started."""
        CommandRunner._kill(self._process)
