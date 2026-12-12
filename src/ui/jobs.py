"""Phase 18.4: run workflows from the UI (the only part of Stage 18 that writes).

A job is one of a fixed list of commands (no shell, no free-form command line):
``crosstest-make``, ``crosstest-run`` and ``sweep``. Each job runs in its own
NEW folder ``<runs>/<job id>/`` holding ``job.json``, ``log.txt`` and what the
command writes (``out/`` or ``report.json``). The command is started with the
interpreter that runs the UI, in the repository folder, with the existing
Stage 17 CLI, which itself refuses a folder that exists. One job at a time.
Nothing goes online and nothing outside the job folder is written by the UI.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time

from src.ui import datasets as ds
from src.ui.state import UiError, default_repo_root

JOBS_SCHEMA = "aica-ui-job/1"
JOB_FILE = "job.json"
LOG_FILE = "log.txt"
JOB_ID = re.compile(r"^\d{8}-\d{6}-[a-z]+(?:-[a-z]+)*-\d{3}$")
DEFAULT_TIMEOUT = 1800
LOG_TAIL_BYTES = 65536
RUNNING, DONE, FAILED, TIMEOUT, CANCELLED, ERROR, INTERRUPTED = (
    "running", "done", "failed", "timeout", "cancelled", "error", "interrupted")
MAX_SEED = 2 ** 31 - 1


def _scenario_ids():
    from src.cross_testing import catalog
    return {s["id"] for s in catalog.SCENARIOS}


def _words(value):
    return [w for w in re.split(r"[\s,]+", str(value or "").strip()) if w]


def _flag(value):
    return str(value).lower() in ("1", "true", "on", "yes")


def _scenarios(params):
    ids = _words(params.get("scenario"))
    unknown = sorted(set(ids) - _scenario_ids())
    if unknown:
        raise UiError("unknown scenario(s): " + ", ".join(unknown))
    out = []
    for s in ids:
        out += ["--scenario", s]
    return out


def build_make(params, ctx):
    argv = ["-m", "src.cross_testing", "make", "--output-dir", os.path.join(ctx["job_dir"], "out")]
    argv += _scenarios(params)
    if str(params.get("seed", "")).strip():
        try:
            seed = int(str(params["seed"]).strip())
        except ValueError:
            raise UiError("seed must be a whole number")
        if not 0 <= seed <= MAX_SEED:
            raise UiError(f"seed must be 0-{MAX_SEED}")
        argv += ["--seed", str(seed)]
    return argv


def build_run(params, ctx):
    ref = str(params.get("fixtures_job", ""))
    if not JOB_ID.match(ref):
        raise UiError("choose a finished 'crosstest-make' job as fixtures")
    base = ctx["manager"].get_job(ref)
    fixtures = os.path.join(ctx["manager"].runs_root, ref, "out")
    if base is None or base["kind"] != "crosstest-make" or base["status"] != DONE or not os.path.isdir(fixtures):
        raise UiError("fixtures job must be a finished 'crosstest-make' job")
    guard, repeat = _flag(params.get("guard")), _flag(params.get("repeat"))
    if repeat and not guard:
        raise UiError("repeat needs guard")
    argv = ["-m", "src.cross_testing", "run", "--fixtures", fixtures, "--output-dir", os.path.join(ctx["job_dir"], "out")]
    argv += _scenarios(params)
    if guard:
        argv.append("--guard")
    if repeat:
        argv.append("--repeat")
    return argv


def build_sweep(params, ctx):
    return ["-m", "src.cross_testing", "sweep", "--data", ds.resolve_data_dir(ctx["repo_root"], ctx["data_dir"]),
            "--report", os.path.join(ctx["job_dir"], "report.json")]


KINDS = {
    "crosstest-make": {"label": "Write synthetic test datasets (Stage 17 make)", "build": build_make,
                       "fields": [("seed", "Seed (optional)", "text"), ("scenario", "Scenario ids (optional, space separated)", "text")]},
    "crosstest-run": {"label": "Run the scenarios on a fixtures job (Stage 17 run)", "build": build_run,
                      "fields": [("fixtures_job", "Fixtures job", "job:crosstest-make"), ("scenario", "Scenario ids (optional)", "text"),
                                 ("guard", "Guard", "check"), ("repeat", "Repeat (needs guard)", "check")]},
    "sweep": {"label": "Sweep your data folder (Stage 17 sweep)", "build": build_sweep, "fields": []},
}


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


class JobManager:
    def __init__(self, runs_root, repo_root=None, data_dir=None, kinds=None, python=None, timeout=DEFAULT_TIMEOUT):
        self.runs_root = os.path.abspath(runs_root)
        self.repo_root = os.path.abspath(repo_root or default_repo_root())
        self.data_dir = data_dir
        self.kinds = KINDS if kinds is None else kinds
        self.python = python or sys.executable
        self.timeout = timeout
        self._lock = threading.Lock()
        self._active = {}                     # job id -> (process, thread)
        self._cancelled = set()

    # ------------------------------------------------------------------ files
    def _dir(self, job_id):
        if not JOB_ID.match(str(job_id)):
            raise UiError("bad job id")
        return os.path.join(self.runs_root, job_id)

    def _write(self, job):
        path = os.path.join(self._dir(job["id"]), JOB_FILE)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(job, fh, indent=2)
        os.replace(tmp, path)

    def get_job(self, job_id):
        if not JOB_ID.match(str(job_id)):
            return None
        try:
            with open(os.path.join(self.runs_root, job_id, JOB_FILE), encoding="utf-8") as fh:
                job = json.load(fh)
        except (OSError, ValueError):
            return None
        if not isinstance(job, dict) or job.get("id") != job_id:
            return None
        if job.get("status") == RUNNING and job_id not in self._active:
            job["status"] = INTERRUPTED
        return job

    def list_jobs(self):
        if not os.path.isdir(self.runs_root):
            return []
        jobs = [self.get_job(n) for n in sorted(os.listdir(self.runs_root), reverse=True) if JOB_ID.match(n)]
        return [j for j in jobs if j]

    def tail_log(self, job_id):
        if self.get_job(job_id) is None:
            return None
        try:
            with open(os.path.join(self._dir(job_id), LOG_FILE), "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - LOG_TAIL_BYTES))
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    # ------------------------------------------------------------------ run
    def _new_dir(self, kind):
        os.makedirs(self.runs_root, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        for n in range(1000):
            job_id = f"{stamp}-{kind}-{n:03d}"
            try:
                os.mkdir(os.path.join(self.runs_root, job_id))
                return job_id
            except FileExistsError:
                continue
        raise UiError("could not create a job folder")

    def start(self, kind, params=None):
        params = dict(params or {})
        if kind not in self.kinds:
            raise UiError("unknown job kind")
        with self._lock:
            if self._active:
                raise UiError("a job is already running")
            job_id = self._new_dir(kind)
            job_dir = self._dir(job_id)
            ctx = {"job_dir": job_dir, "repo_root": self.repo_root, "data_dir": self.data_dir, "manager": self}
            try:
                args = self.kinds[kind]["build"](params, ctx)
            except Exception:
                os.rmdir(job_dir)               # nothing was written yet: undo the empty folder
                raise
            argv = [self.python] + list(args)
            job = {"schema": JOBS_SCHEMA, "id": job_id, "kind": kind, "status": RUNNING, "started": _now(), "finished": None,
                   "exit_code": None, "command": [os.path.basename(argv[0])] + [self._short(a) for a in argv[1:]]}
            self._write(job)
            log = open(os.path.join(job_dir, LOG_FILE), "wb")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            try:
                proc = subprocess.Popen(argv, cwd=self.repo_root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            except OSError as error:
                log.close()
                job.update(status=ERROR, finished=_now(), error=type(error).__name__)
                self._write(job)
                return job
            thread = threading.Thread(target=self._watch, args=(job, proc, log), daemon=True)
            self._active[job_id] = (proc, thread)
            thread.start()
        return job

    def _short(self, arg):
        """Paths in the stored command are shown relative to the job folder / repository."""
        for root in (self.runs_root, self.repo_root):
            if arg.startswith(root + os.sep):
                return os.path.relpath(arg, root).replace(os.sep, "/")
        return arg

    def _watch(self, job, proc, log):
        try:
            try:
                code = proc.wait(timeout=self.timeout)
                status = DONE if code == 0 else FAILED
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                code, status = proc.returncode, TIMEOUT
            if job["id"] in self._cancelled:
                status = CANCELLED
        finally:
            log.close()
        job.update(status=status, finished=_now(), exit_code=code)
        try:
            self._write(job)
        except OSError:
            pass                                # the job folder was removed meanwhile; nothing else to do
        with self._lock:
            self._active.pop(job["id"], None)
            self._cancelled.discard(job["id"])

    def cancel(self, job_id):
        with self._lock:
            item = self._active.get(job_id)
            if not item:
                return False
            self._cancelled.add(job_id)
            item[0].kill()
        return True

    def wait(self, job_id, timeout=60):
        """For tests and scripts: wait until the job has finished. Returns the job."""
        item = self._active.get(job_id)
        if item:
            item[1].join(timeout)
        return self.get_job(job_id)
