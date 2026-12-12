"""Phase 18.6: one-stop status and self-test of the user interface (Stage 18 close-out).

``ui_status`` reads: the roadmap, the folders the UI would use and simple
counts. ``selftest`` starts the server on a free 127.0.0.1 port with a
temporary runs folder, requests every read-only page, checks the refusals
(starting a job while jobs are off, writes, foreign Host, path traversal) and
checks that nothing was written into the runs folder. It starts no job, runs
no model and no program (the hardware page is not requested), and uses no
network beyond the loopback.
"""

import http.client
import json
import os
import shutil
import tempfile

from src.ui import datasets as ds
from src.ui import jobs as jb
from src.ui import models as md
from src.ui import records as rc
from src.ui import server as sv
from src.ui.state import UiError, default_repo_root, project_overview

STATUS_SCHEMA = "aica-ui-status/1"
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
READ_PAGES = ["/", "/api/health", "/api/overview", "/competitions", "/api/competitions", "/models", "/models/families",
              "/models/families?modality=tabular&task=classification", "/models/installed", "/api/models/installed",
              "/runs", "/api/runs", "/experiments", "/knowledge", "/crosstest", "/api/crosstest"]
DATA_PAGES = ["/datasets", "/api/datasets"]


def _folder(path):
    return os.path.abspath(path) if path else None


def ui_status(repo_root=None, data_dir=None, models_dir=None, runs_dir=None, registry_dir=None, graph_dir=None, vault_dir=None):
    root = os.path.abspath(repo_root or default_repo_root())
    ov = project_overview(root)
    data = ds.resolve_data_dir(root, data_dir) if os.path.isdir(os.path.join(root, "data")) or data_dir else None
    models = md.resolve_models_dir(root, models_dir)
    runs = os.path.abspath(runs_dir) if runs_dir else os.path.join(root, "runs", "ui")
    by_status = {}
    if os.path.isdir(runs):
        for job in jb.JobManager(runs, root).list_jobs():
            by_status[job["status"]] = by_status.get(job["status"], 0) + 1
    status = {
        "schema": STATUS_SCHEMA, "phase": "18.6",
        "stages": {"ready": ov["ready_count"], "total": ov["total"], "next_not_ready": ov["next_stage"]},
        "data": {"found": bool(data), "csv_files": len(ds.list_datasets(data)["files"]) if data else 0},
        "competitions": len(ds.list_competitions(root)["competitions"]),
        "models": {"found": os.path.isdir(models), "registered": len(md.installed(models)["models"]) if os.path.isdir(models) else 0},
        "runs": {"found": os.path.isdir(runs), "jobs_by_status": by_status},
        "experiments": rc.experiments(registry_dir) if registry_dir else {"configured": False},
        "knowledge": {"configured": bool(graph_dir)},
        "next_steps": [],
    }
    if status["experiments"].get("items") is not None:
        status["experiments"] = {k: status["experiments"][k] for k in ("configured", "found", "ok", "total")}
    if graph_dir:
        try:
            status["knowledge"]["graph_ok"] = rc.knowledge(graph_dir, vault_dir)["status"]["graph"]["ok"]
        except UiError as error:
            status["knowledge"]["graph_ok"] = False
            status["knowledge"]["problem"] = str(error)[:200]
    steps = status["next_steps"]
    if not status["data"]["found"]:
        steps.append("put your CSV datasets in <repo>\\data (or start the server with --data FOLDER) to see them on /datasets")
    if not registry_dir:
        steps.append("start the server with --registry, --graph and --vault to see Stage 15 and 16 on the pages")
    steps.append("python -m src.ui selftest checks every page and every refusal")
    steps.append("python -m src.ui serve starts the interface (read-only; add --allow-run to start jobs)")
    return status


def render_status(status):
    s = status["stages"]
    lines = [f"UI status (phase {status['phase']}): stages READY {s['ready']} of {s['total']}",
             f"  data folder: {'found' if status['data']['found'] else 'not found'} ({status['data']['csv_files']} CSV file(s))",
             f"  competitions: {status['competitions']}",
             f"  models folder: {'found' if status['models']['found'] else 'not found'} ({status['models']['registered']} registered)",
             f"  runs: {status['runs']['jobs_by_status'] or 'no job yet'}",
             f"  experiments: {status['experiments']}", f"  knowledge: {status['knowledge']}"]
    lines += [f"  next: {step}" for step in status["next_steps"]]
    return "\n".join(lines)


def _check(name, ok, detail="", skip=False):
    return {"check": name, "status": SKIP if skip else PASS if ok else FAIL, "detail": detail}


def _request(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def selftest(repo_root=None, data_dir=None, models_dir=None, registry_dir=None, graph_dir=None, vault_dir=None):
    root = os.path.abspath(repo_root or default_repo_root())
    data = None
    try:
        data = ds.resolve_data_dir(root, data_dir)
    except UiError:
        pass
    temp = tempfile.mkdtemp(prefix="aica_ui_selftest_")
    runs = os.path.join(temp, "runs")
    checks = []
    server, thread = sv.start_in_thread(root, data_dir=data, models_dir=models_dir, runs_dir=runs, allow_run=False,
                                        registry_dir=registry_dir, graph_dir=graph_dir, vault_dir=vault_dir)
    port = server.server_address[1]
    try:
        checks.append(_check("loopback_only", server.server_address[0] == "127.0.0.1", server.server_address[0]))
        for path in READ_PAGES:
            code, _ = _request(port, "GET", path)
            checks.append(_check(f"GET {path}", code == 200, f"HTTP {code}"))
        for path in DATA_PAGES:
            if data is None:
                checks.append(_check(f"GET {path}", True, "no data folder", skip=True))
                continue
            code, _ = _request(port, "GET", path)
            checks.append(_check(f"GET {path}", code == 200, f"HTTP {code}"))
        if data is not None:
            code, _ = _request(port, "GET", "/datasets/view?path=../outside.csv")
            checks.append(_check("path traversal refused", code == 404, f"HTTP {code}"))
        else:
            checks.append(_check("path traversal refused", True, "no data folder", skip=True))
        code, body = _request(port, "GET", "/runs")
        checks.append(_check("token hidden while jobs are off", server.ui_token not in body))
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        payload = f"token={server.ui_token}&kind=sweep"
        code, _ = _request(port, "POST", "/runs/start", form, payload)
        checks.append(_check("starting a job is refused (jobs off)", code == 403, f"HTTP {code}"))
        code, _ = _request(port, "POST", "/", form, "x=1")
        checks.append(_check("POST elsewhere refused", code == 405, f"HTTP {code}"))
        code, _ = _request(port, "PUT", "/")
        checks.append(_check("PUT refused", code == 405, f"HTTP {code}"))
        code, _ = _request(port, "GET", "/", {"Host": "evil.example"})
        checks.append(_check("foreign Host refused", code == 403, f"HTTP {code}"))
        code, _ = _request(port, "GET", "/nope")
        checks.append(_check("unknown page is 404", code == 404, f"HTTP {code}"))
        left = [n for n in os.listdir(runs)] if os.path.isdir(runs) else []
        checks.append(_check("nothing written to the runs folder", not left, f"{len(left)} entries"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        shutil.rmtree(temp, ignore_errors=True)
    verdict = FAIL if any(c["status"] == FAIL for c in checks) else PASS
    return {"schema": STATUS_SCHEMA, "phase": "18.6", "verdict": verdict, "checks": checks,
            "note": "starts no job, runs no model or program; the hardware page is not requested"}


def render_selftest(result):
    lines = [f"UI self-test: {result['verdict']}"]
    for c in result["checks"]:
        lines.append(f"  {c['status']:<4} {c['check']}" + (f"  ({c['detail']})" if c["detail"] else ""))
    return "\n".join(lines)
