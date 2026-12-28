"""The assistant as a child process of the terminal view.

It runs apart from the screen so that an answer can be stopped, and so that
nothing a library prints can damage the view.

stdin: one JSON object per line. "start" comes first; then "ask" (a prompt),
"stop" (the answer in progress), "confirm" and "cancel" (a card or its job).
stdout: normal output. Between it are events, written as
``\\x1e<nonce><json>\\x1e``; the nonce comes from the parent in "start".
"""

import _thread
import http.client
import json
import os
import queue
import select
import socket
import sys
import threading
import time

JOB_SECONDS = 0.5               # how often a running job is looked at
WAIT_SECONDS = 0.2              # how long a stop can take to be noticed


class PatientSocket(socket.socket):
    """Waits for an answer in short steps. Windows cannot interrupt one long wait, so a stop would do nothing."""

    def recv_into(self, *args):
        limit = self.gettimeout()
        end = None if limit is None else time.monotonic() + limit
        while not select.select([self], [], [], WAIT_SECONDS)[0]:
            if end is not None and time.monotonic() > end:
                raise TimeoutError("timed out")
        return super().recv_into(*args)


def make_requests_stoppable():
    """HTTP requests of this process can be interrupted while the model is thinking."""
    connect = http.client.HTTPConnection.connect

    def connect_patiently(connection):
        connect(connection)
        if type(connection.sock) is socket.socket:
            limit = connection.sock.gettimeout()
            connection.sock = PatientSocket(fileno=connection.sock.detach())
            connection.sock.settimeout(limit)
    http.client.HTTPConnection.connect = connect_patiently


class Worker:
    def __init__(self, stdin, nonce):
        self._stdin, self._nonce = stdin, nonce
        self._lines, self._lock = queue.Queue(), threading.Lock()
        self._busy = False
        self.engine = None

    def send(self, kind, **data):
        text = json.dumps({"type": kind, **data}, ensure_ascii=True, default=str)
        sys.stdout.flush()
        # One call, so that text of another thread cannot get inside the event.
        sys.stdout.buffer.write(f"\x1e{self._nonce}{text}\x1e".encode("ascii"))
        sys.stdout.buffer.flush()

    # ------------------------------------------------------------ messages of the view
    def listen(self):
        """Reader thread; the end of stdin means that the view is gone."""
        for raw in self._stdin:
            request = json.loads(raw)
            kind = request["type"]
            if kind == "ask":
                self._lines.put((request["text"], request["mode"]))
            elif kind == "stop":
                self._stop()
            elif kind == "confirm":
                threading.Thread(target=self._run_job, args=(request["id"],), daemon=True).start()
            elif kind == "cancel":
                threading.Thread(target=self.engine.session.job_cancel, args=(request["id"],), daemon=True).start()
        try:
            if self.engine:
                self.engine.stop_jobs()
        finally:
            os._exit(0)

    def _stop(self):
        with self._lock:
            if self._busy:
                _thread.interrupt_main()

    def _run_job(self, card):
        """Start what a card asked for and report until it has ended."""
        session = self.engine.session
        try:
            status = session.confirm_start(card)
            self.send("job", card=card, status=status)
            while status["state"] == "running":
                time.sleep(JOB_SECONDS)
                before, status = status, session.job_status(status["id"])
                if (status["state"], status["text"]) != (before["state"], before["text"]):
                    self.send("job", card=card, status=status)
        except Exception as error:
            self.send("refused", card=card, error=str(error) or type(error).__name__)

    # ------------------------------------------------------------ answers
    def _next(self):
        # A wait without a time limit cannot be interrupted on Windows.
        while True:
            try:
                return self._lines.get(timeout=WAIT_SECONDS)
            except queue.Empty:
                continue

    def _answer(self, text, mode):
        """(messages, stopped)"""
        messages, stopped = [], False
        try:
            self._busy = True
            messages = self.engine.answer(text, mode)
            with self._lock:
                self._busy = False
        except KeyboardInterrupt:
            stopped = True
        except (Exception, SystemExit) as error:
            messages = [{"kind": "error", "text": f"{type(error).__name__}: {error}"}]
        self._busy = False
        return ([] if stopped else messages), stopped

    def serve(self):
        self.send("ready", **self.engine.info(), pins=self.engine.pins())
        self._check_connection()
        while True:
            try:
                text, mode = self._next()
            except KeyboardInterrupt:   # a stop that came just after the answer
                continue
            messages, stopped = self._answer(text, mode)
            self.send("done", messages=messages, stopped=stopped, histories=self.engine.histories(),
                      pins=self.engine.pins())
            self._check_connection()

    def _check_connection(self):
        """In a thread: a server that does not answer must not hold the prompts up."""
        from src.router.factory import create_llm_client

        def check():
            try:
                create_llm_client({**self.engine.config["llm"], "timeout_seconds": 3}).list_models()
                self.send("connection", ok=True)
            except Exception:
                self.send("connection", ok=False)
        threading.Thread(target=check, daemon=True).start()


def main():
    # Keep the message pipe away from the programs that are started.
    private = os.fdopen(os.dup(0), "r", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr = sys.stdout

    start = json.loads(private.readline())
    make_requests_stoppable()
    worker = Worker(private, start["nonce"])
    threading.Thread(target=worker.listen, daemon=True).start()
    try:
        from src.tui.engine import Engine
        worker.engine = Engine(start.get("options"), start.get("histories"))
    except Exception as error:
        worker.send("failed", error=f"{type(error).__name__}: {error}")
        return 1
    worker.serve()


if __name__ == "__main__":
    sys.exit(main())
