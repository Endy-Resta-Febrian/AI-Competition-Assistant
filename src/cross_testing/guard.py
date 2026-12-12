"""Cross-test guard (Stage 17, Phase 17.3).

Two parts:

* ``guarded_run`` runs the Phase 17.2 steps while a Python audit hook
  watches what the stages do, step by step:

  - ``truth_access``: ``scoring/test_truth.csv`` may be opened only by the
    ``score`` step (and hashed by ``fixture_contract``); any other step that
    opens it is a FAIL, because a stage must never see the test answers
  - ``network``: a socket connect or name lookup is a FAIL
  - ``programs``: a started program (for example ffprobe) is a WARN
  - ``writes_outside``: a file written, created, renamed or deleted outside
    the run folder is a FAIL; the system temp folder and tool caches
    (matplotlib, fontconfig, ``.cache``) are a WARN; ``__pycache__`` is ignored
  - ``determinism`` (with ``repeat=True``): a second run into
    ``<run>/repeat`` must give the same ``result_sha256``

* ``check_run`` (also part of a guarded run) reads a run folder:
  ``run_record`` (``run.json`` not edited), ``record_paths`` (no absolute
  path or secret in ``run.json`` / ``results.csv``), ``output_paths``
  (stage outputs with an absolute path: WARN) and ``fixtures_unchanged``.

Limits, said plainly: the hook sees what Python code opens; a file opened
by native code (OpenCV, ffmpeg) is not seen. The hook is added once per
process (Python cannot remove one) and does nothing unless a guarded run is
active. A guarded run writes ``guard_report.json`` into the run folder;
``check_run`` alone writes nothing.
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from src.cross_testing import fixtures as fx
from src.cross_testing import runner as rn

PHASE_17_3 = "17.3"
GUARD_SCHEMA = "aica-cross-guard/1"
GUARD_FILE = "guard_report.json"
REPEAT_DIR = "repeat"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
TRUTH_ALLOWED_STEPS = ("fixture_contract", "score")
TEXT_SUFFIXES = (".json", ".csv", ".txt", ".md", ".html", ".log", ".yaml", ".yml")
MAX_SCAN_BYTES = 5 * 1024 * 1024
MAX_ITEMS = 20
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}|\bsk-[A-Za-z0-9_-]{20,}"
                    r"|\bhf_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}")
CACHE_PART = re.compile(r"(?i)^(?:\.cache|\.matplotlib|matplotlib|fontconfig|\.fontconfig|\.config|numba_cache)$")
NETWORK_EVENTS = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto", "urllib.Request")
PROGRAM_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile")
CHANGE_EVENTS = ("os.remove", "os.rename", "os.replace", "os.mkdir", "os.rmdir", "shutil.rmtree", "os.truncate")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

_STATE = {"monitor": None, "hooked": False}


class GuardError(ValueError):
    """A guard check cannot run."""


def _hook(event, args):
    monitor = _STATE["monitor"]
    if monitor is None or monitor.step is None:
        return
    try:
        monitor.event(event, args)
    except Exception:  # an audit hook must never break the code it watches
        pass


def _install_hook():
    if not _STATE["hooked"]:
        sys.addaudithook(_hook)
        _STATE["hooked"] = True


def _norm(path):
    return os.path.normcase(os.path.abspath(os.fsdecode(path)))


def _inside(path, root):
    return path == root or path.startswith(root.rstrip("\\/") + os.sep)


class Monitor:
    """Collects what the stages do while a step runs (see the module text)."""

    def __init__(self, run_roots, truth_paths, temp_dirs=None):
        self.run_roots = [_norm(r) for r in run_roots]
        self.truth = {_norm(p): sid for sid, p in truth_paths.items()}
        dirs = [tempfile.gettempdir()] if temp_dirs is None else list(temp_dirs)
        self.temp_dirs = [_norm(d) for d in dirs]
        self.step = None
        self.scenario = None
        self.truth_reads, self.network, self.programs, self.writes = [], [], [], []

    def _where(self):
        return f"{self.scenario} / {self.step}"

    def _outside(self, path, action):
        if any(_inside(path, root) for root in self.run_roots):
            return
        parts = Path(path).parts
        if "__pycache__" in parts:
            return
        if any(_inside(path, d) for d in self.temp_dirs):
            kind = "temp"
        elif any(CACHE_PART.match(part) for part in parts):
            kind = "cache"
        else:
            kind = "other"
        self.writes.append({"where": self._where(), "kind": kind, "action": action, "path": path})

    def event(self, event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if path is None or isinstance(path, int):
                return
            path = _norm(path)
            if path in self.truth:
                self.truth_reads.append({"where": self._where(), "step": self.step, "scenario": self.scenario,
                                         "truth_of": self.truth[path]})
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                    (mode is None and isinstance(flags, int) and flags & WRITE_FLAGS)
            if write:
                self._outside(path, "write")
        elif event in CHANGE_EVENTS:
            for value in args[:2]:
                if isinstance(value, (str, bytes, os.PathLike)):
                    self._outside(_norm(value), event)
        elif event in NETWORK_EVENTS:
            self.network.append({"where": self._where(), "event": event, "target": str(args[0])[:80] if args else ""})
        elif event in PROGRAM_EVENTS:
            program = args[0] if args else ""
            if isinstance(program, (list, tuple)):
                program = program[0] if program else ""
            self.programs.append({"where": self._where(), "event": event,
                                  "program": Path(os.fsdecode(program)).name if program else ""})


def _wrap(name, function, monitor):
    def inner(ctx):
        monitor.scenario, monitor.step = ctx.scenario["id"], name
        try:
            return function(ctx)
        finally:
            monitor.step = None
    return inner


def _check(name, status, detail, items=None):
    return {"check": name, "status": status, "detail": detail, "items": (items or [])[:MAX_ITEMS]}


def _scrub_items(items, roots):
    return [rn._clean(item, roots) for item in items]


def monitor_checks(monitor, roots):
    checks = []
    bad = [r for r in monitor.truth_reads if r["step"] not in TRUTH_ALLOWED_STEPS]
    scored = sum(1 for r in monitor.truth_reads if r["step"] == "score")
    checks.append(_check("truth_access", FAIL if bad else PASS,
                         f"test answers opened by {len(bad)} step(s) that must not see them" if bad else
                         f"test answers opened only by the score step ({scored} time(s)) and the fixture hash check",
                         _scrub_items(bad, roots)))
    checks.append(_check("network", FAIL if monitor.network else PASS,
                         f"{len(monitor.network)} network call(s)" if monitor.network else "no network call",
                         _scrub_items(monitor.network, roots)))
    checks.append(_check("programs", WARN if monitor.programs else PASS,
                         f"{len(monitor.programs)} program start(s): " + ", ".join(sorted({p['program'] for p in monitor.programs}))
                         if monitor.programs else "no program started", _scrub_items(monitor.programs, roots)))
    other = [w for w in monitor.writes if w["kind"] == "other"]
    soft = [w for w in monitor.writes if w["kind"] != "other"]
    if other:
        status, detail = FAIL, f"{len(other)} change(s) outside the run folder"
    elif soft:
        status, detail = WARN, f"{len(soft)} change(s) in the temp folder or a tool cache only"
    else:
        status, detail = PASS, "nothing changed outside the run folder"
    checks.append(_check("writes_outside", status, detail, _scrub_items(other + soft, roots)))
    return checks


def _scan(path):
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def check_run(run_dir, fixtures_dir=None):
    """Static checks of a run folder (reads only). Returns a list of checks."""
    run = Path(run_dir)
    checks = []
    try:
        record = rn.read_run(run)
        checks.append(_check("run_record", PASS, f"run.json verifies ({record['verdict']}, result {record['result_sha256'][:16]})"))
    except rn.RunError as error:
        record = None
        checks.append(_check("run_record", FAIL, str(error)))
    leaks = []
    for name in (rn.RUN_FILE, rn.RESULTS_FILE):
        text = _scan(run / name) if (run / name).is_file() else None
        if text is None:
            continue
        if fx.ABSOLUTE.search(text):
            leaks.append({"file": name, "reason": "absolute path"})
        if SECRET.search(text):
            leaks.append({"file": name, "reason": "looks like a secret"})
    checks.append(_check("record_paths", FAIL if leaks else PASS,
                         "absolute path or secret in the run record" if leaks else "run record holds no absolute path or secret",
                         leaks))
    found = []
    for path in sorted(run.rglob("*")):
        rel = path.relative_to(run).as_posix()
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES or rel in (rn.RUN_FILE, rn.RESULTS_FILE, GUARD_FILE):
            continue
        text = _scan(path)
        if text is None:
            continue
        if SECRET.search(text):
            found.append({"file": rel, "reason": "looks like a secret"})
        elif fx.ABSOLUTE.search(text):
            found.append({"file": rel, "reason": "absolute path"})
    secrets = [f for f in found if f["reason"] != "absolute path"]
    checks.append(_check("output_paths", FAIL if secrets else WARN if found else PASS,
                         f"{len(found)} stage output file(s) hold an absolute path or a secret" if found
                         else "no stage output holds an absolute path or a secret", found))
    if fixtures_dir is not None:
        report = fx.check_fixtures(fixtures_dir)
        same = record is None or report.get("fixtures_sha256") == record["fixtures"]["fixtures_sha256"]
        ok = report["verdict"] == "PASS" and same
        checks.append(_check("fixtures_unchanged", PASS if ok else FAIL,
                             "fixtures verify and are the ones the run used" if ok else
                             "; ".join(report["problems"][:5]) or "these are not the fixtures the run used"))
    return checks


def _verdict(checks):
    statuses = {c["status"] for c in checks}
    return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS


def guarded_run(fixtures_dir, output_dir, scenario_ids=None, step_names=None, steps=None, repeat=False,
                progress=None, temp_dirs=None):
    """Run the steps under the guard; write ``guard_report.json`` into the run folder. Returns (run, guard)."""
    if _STATE["monitor"] is not None:
        raise GuardError("a guarded run is already active in this process")
    fixtures = Path(fixtures_dir)
    output = Path(output_dir)
    manifest = fx.read_manifest(fixtures)
    truth = {e["scenario"]: fixtures.joinpath(*e["path"].split("/")) for e in manifest["files"] if e["role"] == "truth"}
    monitor = Monitor([output], truth, temp_dirs)
    wrapped = tuple((name, _wrap(name, function, monitor)) for name, function in (steps or rn.STEPS))
    _install_hook()
    _STATE["monitor"] = monitor
    second = None
    try:
        record = rn.run_scenarios(fixtures, output, scenario_ids, step_names, steps=wrapped, progress=progress)
        if repeat:
            second = rn.run_scenarios(fixtures, output / REPEAT_DIR, scenario_ids, step_names, steps=wrapped,
                                      progress=progress)
    finally:
        _STATE["monitor"] = None
    roots = [("<run>", output.resolve()), ("<fixtures>", fixtures.resolve())]
    checks = monitor_checks(monitor, [(p, _norm(r)) for p, r in roots] + roots)
    if second is not None:
        same = second["result_sha256"] == record["result_sha256"]
        diff = []
        if not same:
            first = {(s["id"], st["step"]): st["status"] for s in record["scenarios"] for st in s["steps"]}
            for s in second["scenarios"]:
                for st in s["steps"]:
                    if first.get((s["id"], st["step"])) != st["status"]:
                        diff.append({"scenario": s["id"], "step": st["step"], "first": first.get((s["id"], st["step"])),
                                     "repeat": st["status"]})
        checks.append(_check("determinism", PASS if same else FAIL,
                             "the repeat run gave the same result_sha256" if same else
                             "the repeat run differs (status or detail of a step changed)", diff))
    checks += check_run(output, fixtures)
    guard = {"schema": GUARD_SCHEMA, "phase": PHASE_17_3, "run_result_sha256": record["result_sha256"],
             "monitored": True, "repeat": bool(repeat), "checks": checks, "verdict": _verdict(checks),
             "limits": "files opened by native code (OpenCV, ffmpeg) are not seen by the audit hook"}
    with open(output / GUARD_FILE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(guard, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return record, guard


def read_guard(run_dir):
    path = Path(run_dir) / GUARD_FILE
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise GuardError(f"cannot read {GUARD_FILE}: {error}") from error
    if not isinstance(data, dict) or data.get("schema") != GUARD_SCHEMA:
        raise GuardError(f"{GUARD_FILE} is not a {GUARD_SCHEMA} report")
    return data


def guard_status(run_dir, fixtures_dir=None):
    """The stored guard report (if any) with fresh static checks. Reads only."""
    stored = read_guard(run_dir)
    static = check_run(run_dir, fixtures_dir)
    checks = [c for c in (stored or {}).get("checks", []) if c["check"] in
              ("truth_access", "network", "programs", "writes_outside", "determinism")] + static
    if stored is not None:
        try:
            current = rn.read_run(run_dir)["result_sha256"]
        except rn.RunError:
            current = None
        if current != stored.get("run_result_sha256"):
            checks.append(_check("guard_matches_run", FAIL, "guard_report.json belongs to another run result"))
    return {"schema": GUARD_SCHEMA, "monitored": stored is not None, "checks": checks, "verdict": _verdict(checks)}


def render_guard(guard):
    lines = [f"Cross-test guard: {guard['verdict']}" + ("" if guard.get("monitored") else
                                                        "  (static checks only; run with --guard to watch the stages)")]
    for c in guard["checks"]:
        lines.append(f"  {c['status']:<4} {c['check']:<19} {c['detail']}")
        for item in c.get("items", [])[:5]:
            lines.append("         - " + ", ".join(f"{k} {v}" for k, v in item.items()))
    return "\n".join(lines)
