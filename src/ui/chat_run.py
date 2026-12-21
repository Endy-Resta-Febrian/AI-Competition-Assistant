"""Phase 18.8: run the terminal commands of the orchestrator from the chat page.

The page never builds a command line. A confirmed command is ONE line of text that is written to the standard
input of ``python -m src.main`` (the same program you use in the terminal), followed by ``/quit``. No shell is used.
The line must start with a command name found in src/orchestrator/app.py, must be a single line, and is shown to
you on a confirmation card first; the server keeps the exact text and only that text can be started, once, within
5 minutes. One command at a time, with a time limit and a cancel button. Output is kept in memory only.
"""

import os
import secrets
import signal
import subprocess
import sys
import threading
import time

from src.ui.state import UiError

# Commands that only make sense inside one interactive terminal session (the page has its own chat and clear).
SESSION_ONLY = ("/quit", "/ask", "/agent", "/agent-history", "/agent-reset", "/history", "/reset", "/send", "/cancel")
MAX_COMMAND = 2000
MAX_OUTPUT = 400000
CONFIRM_TTL = 300
_BANNER = ("AI Competition Assistant", "Ketik /help untuk melihat perintah.", "Ketik /quit untuk keluar.")


def check_command(text, known):
    """Return (name, line) for a runnable command line or raise UiError."""
    line = (text or "").strip()
    if not line.startswith("/") or len(line) > MAX_COMMAND:
        raise UiError("not a command line")
    if any(ord(c) < 32 or ord(c) == 127 for c in line):
        raise UiError("a command must be a single line without control characters")
    name = line.split()[0].lower()
    if name in SESSION_ONLY:
        raise UiError(f"{name} only works inside one terminal session; in this page just type your message (it goes to the agent), "
                      "and use /clear to start over")
    if name not in known:
        raise UiError(f"{name} is not a command of the program")
    return name, line


def clean_output(text):
    """Drop the program banner, the prompt text and the goodbye line from the captured output."""
    lines = [l.rstrip("\r") for l in text.replace("\r\n", "\n").split("\n")]
    lines = [l for l in lines if l.strip() not in _BANNER]
    out = "\n".join(lines).replace("You > ", "")
    out = out.replace("Assistant stopped.", "").strip("\n")
    return out


class CommandRunner:
    """One terminal command at a time, with confirmation, time limit and cancel."""

    def __init__(self, repo_root, argv=None, timeout=3600):
        self.repo_root = repo_root
        self.argv = list(argv) if argv else [sys.executable, "-m", "src.main"]
        self.timeout = timeout
        self._lock = threading.Lock()
        self._pending = {}
        self._runs = {}
        self._active = None

    # ------------------------------------------------------------ confirmation
    def propose(self, line):
        now = time.time()
        for key in [k for k, v in self._pending.items() if now - v[1] > CONFIRM_TTL]:
            del self._pending[key]
        if len(self._pending) >= 20:
            self._pending.clear()
        key = secrets.token_urlsafe(12)
        self._pending[key] = (line, now, None)
        return key

    def propose_argv(self, label, argv, cwd=None):
        """Like propose(), for a program the chat page built itself (never from page text): argv list, no stdin."""
        key = self.propose(label)
        self._pending[key] = (label, self._pending[key][1], {"argv": list(argv), "cwd": cwd})
        return key

    def start(self, key):
        item = self._pending.pop(key, None)
        if item is None or time.time() - item[1] > CONFIRM_TTL:
            raise UiError("the confirmation expired or was already used; send the command again")
        line, spec = item[0], item[2]
        with self._lock:
            if self._active is not None and self._runs[self._active]["state"] == "running":
                raise UiError("another command is still running; wait or cancel it first")
            run_id = secrets.token_urlsafe(8)
            options = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "cwd": (spec or {}).get("cwd") or self.repo_root,
                       "env": dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")}
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                options["start_new_session"] = True
            try:
                proc = subprocess.Popen((spec or {}).get("argv") or self.argv, **options)
            except OSError as error:
                raise UiError(f"cannot start the program ({type(error).__name__})")
            run = {"line": line, "proc": proc, "buf": bytearray(), "state": "running", "started": time.time(),
                   "code": None, "cancel": False, "cut": False, "ended": None}
            self._runs[run_id] = run
            self._active = run_id
            threading.Thread(target=self._pump, args=(run,), daemon=True).start()
            threading.Thread(target=self._feed, args=(run, None if spec else line), daemon=True).start()
            threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        return run_id

    # ------------------------------------------------------------ threads
    def _feed(self, run, line):
        try:
            if line is not None:
                run["proc"].stdin.write((line + "\n/quit\n").encode("utf-8"))
                run["proc"].stdin.flush()
            run["proc"].stdin.close()
        except OSError:
            pass

    def _pump(self, run):
        stream = run["proc"].stdout
        while True:
            chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
            if not chunk:
                break
            if len(run["buf"]) < MAX_OUTPUT:
                run["buf"].extend(chunk)
            else:
                run["cut"] = True
        code = run["proc"].wait()
        run["ended"] = time.time()
        try:
            stream.close()
        except OSError:
            pass
        run["code"] = code
        if run["state"] == "running":
            run["state"] = "cancelled" if run["cancel"] else ("done" if code == 0 else "failed")

    def _watch(self, run):
        while run["state"] == "running":
            if time.time() - run["started"] > self.timeout:
                run["state"] = "timeout"
                self._kill(run["proc"])
                return
            time.sleep(0.5)

    @staticmethod
    def _kill(proc):
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass

    # ------------------------------------------------------------ status
    def cancel(self, run_id):
        run = self._runs.get(run_id)
        if run is None:
            raise UiError("unknown run")
        if run["state"] == "running":
            run["cancel"] = True
            run["state"] = "cancelled"
            self._kill(run["proc"])
        return self.status(run_id)

    def status(self, run_id):
        run = self._runs.get(run_id)
        if run is None:
            raise UiError("unknown run")
        text = clean_output(bytes(run["buf"]).decode("utf-8", errors="replace"))
        if run["cut"] or len(text) > 200000:
            text = "[...output cut...]\n" + text[-200000:]
        return {"id": run_id, "command": run["line"], "state": run["state"], "exit_code": run["code"],
                "seconds": round(time.time() - run["started"], 1) if run["state"] == "running" else None,
                "elapsed": round((run["ended"] or time.time()) - run["started"], 1), "text": text}
