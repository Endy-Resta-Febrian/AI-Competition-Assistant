"""Phase 18.14: open Jupyter Lab, or run a notebook, from the chat page (always after a confirmation card).

``/jupyter open NOTEBOOK.ipynb``  starts ``python -m jupyterlab`` on 127.0.0.1 with a random token for the allowed folder that
                                  holds the notebook, and gives you the link. ``/jupyter stop`` stops it.
``/jupyter run NOTEBOOK.ipynb [--timeout SECONDS]``  runs every cell with ``jupyter nbconvert --execute`` and saves the result as a NEW
                                  notebook next to it (``NAME_executed_TIMESTAMP.ipynb``); the original is never changed.

Running a notebook runs its code on this computer with your permissions; the confirmation card says so. Only notebooks inside
the allowed folders (and not on the deny list) are accepted. Nothing is installed: if jupyterlab or nbconvert is missing the
command says so.
"""

import importlib.util
import os
import secrets
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from src.ui.state import UiError

DEFAULT_TIMEOUT = 3600


def _require(module, hint):
    if importlib.util.find_spec(module) is None:
        raise UiError(f"{module} is not installed in this Python ({sys.executable}). Install it yourself first: {hint}")


def _notebook(files, raw):
    real = files.resolve(raw)
    if not os.path.isfile(real) or not real.lower().endswith(".ipynb"):
        raise UiError("that is not a .ipynb notebook")
    return real


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def plan_open(files, args):
    if len(args) != 1:
        raise UiError("Pakai: /jupyter open NOTEBOOK.ipynb")
    _require("jupyterlab", "pip install jupyterlab")
    real = _notebook(files, args[0])
    root = files.root_of(real)
    return {"notebook": real, "root": root, "rel": os.path.relpath(real, root).replace("\\", "/")}


def open_card(p):
    return ("Buka Jupyter Lab?\n\n"
            f"  Notebook : {p['notebook']}\n  Folder   : {p['root']} (seluruh folder ini bisa dibuka di Jupyter)\n"
            "  Alamat   : 127.0.0.1 saja, dengan token acak\n\n"
            "Di Jupyter Anda menjalankan kode di komputer ini dengan izin Anda sendiri. Hentikan dengan /jupyter stop atau tombol Hentikan.")


def plan_run(files, args):
    timeout, pos, i = DEFAULT_TIMEOUT, [], 0
    while i < len(args):
        if args[i] == "--timeout" and i + 1 < len(args):
            try:
                timeout = int(args[i + 1])
            except ValueError:
                raise UiError("--timeout must be a whole number of seconds")
            if not 10 <= timeout <= 86400:
                raise UiError("--timeout must be 10-86400 seconds")
            i += 2
        elif args[i].startswith("--"):
            raise UiError(f"opsi tidak dikenal: {args[i]}")
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 1:
        raise UiError("Pakai: /jupyter run NOTEBOOK.ipynb [--timeout DETIK]")
    _require("nbconvert", "pip install nbconvert ipykernel")
    real = _notebook(files, pos[0])
    folder = os.path.dirname(real)
    stem = os.path.splitext(os.path.basename(real))[0]
    out_name = f"{stem}_executed_{time.strftime('%Y%m%d_%H%M%S')}.ipynb"
    output = files.resolve(os.path.join(folder, out_name), must_exist=False)
    if os.path.exists(output):
        raise UiError("the result file already exists; try again")
    argv = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output", out_name,
            "--output-dir", folder, f"--ExecutePreprocessor.timeout={timeout}", "--ExecutePreprocessor.kernel_name=python3", real]
    return {"notebook": real, "output": output, "argv": argv, "cwd": folder, "timeout": timeout}


def run_card(p):
    return ("Jalankan seluruh notebook ini?\n\n"
            f"  Notebook : {p['notebook']}\n  Hasil    : {p['output']} (file baru; yang asli tidak diubah)\n"
            f"  Batas    : {p['timeout']} detik per sel\n\n"
            "Semua sel dijalankan di komputer ini dengan izin Anda sendiri (bisa menulis file, memakai GPU, dan lama). "
            "Kernel yang dipakai adalah python3 dari Python yang menjalankan chat ini; ipykernel harus terpasang.")


class JupyterServer:
    """One Jupyter Lab process started by the chat page."""

    def __init__(self, plan, argv=None, wait=20):
        self.plan = plan
        self.token = secrets.token_urlsafe(24)
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.url = f"{self.base}/lab/tree/{quote(plan['rel'])}?token={self.token}"
        self.started = time.time()
        self.ended = None
        self.state = "running"
        command = argv(self.port, self.token) if callable(argv) else argv or [sys.executable, "-m", "jupyterlab", "--no-browser", "--ip=127.0.0.1", f"--port={self.port}",
                           "--port-retries=0", f"--ServerApp.token={self.token}", f"--ServerApp.root_dir={plan['root']}",
                           "--ServerApp.password=", "--ServerApp.open_browser=False"]
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "cwd": plan["root"]}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            options["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(command, **options)
        except OSError as error:
            raise UiError(f"cannot start jupyterlab ({type(error).__name__})")
        self.ready = self._wait(wait)

    def _wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            try:
                with urlopen(self.base + "/api", timeout=2):
                    return True
            except HTTPError:               # any HTTP answer means the server is up
                return True
            except (URLError, OSError):
                time.sleep(0.4)
        return False

    def stop(self):
        if self.proc.poll() is None:
            from src.ui.chat_run import CommandRunner

            CommandRunner._kill(self.proc)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                pass
        if self.state == "running":
            self.state = "cancelled"
            self.ended = time.time()

    cancel = stop

    def status(self, job_id=""):
        if self.state == "running" and self.proc.poll() is not None:
            self.state = "failed" if not self.ready else "done"
            self.ended = time.time()
        text = f"Jupyter Lab: {self.url}\n\n" if self.state == "running" else "Jupyter Lab berhenti.\n"
        if self.state == "running" and not self.ready:
            text += "Server belum menjawab; tunggu beberapa detik lalu buka tautannya.\n"
        if self.state == "failed":
            text += "Jupyter berhenti sebelum siap (port dipakai, atau jupyterlab rusak). Coba jalankan sendiri: python -m jupyterlab\n"
        return {"id": job_id, "command": "jupyter lab " + self.plan["rel"], "state": self.state, "exit_code": None, "url": self.url if self.state == "running" else None,
                "seconds": round(time.time() - self.started, 1) if self.state == "running" else None,
                "elapsed": round((self.ended or time.time()) - self.started, 1), "text": text}
