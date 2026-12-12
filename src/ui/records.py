"""Phase 18.5: experiment, knowledge and cross-testing views for the UI (read only).

Folders are given once (``--registry``, ``--graph``, ``--vault`` on ``serve``);
a page never takes a folder from the request. Cross-testing runs are the
``crosstest-run`` jobs of the UI runs folder, picked by job id. Everything is
read with the existing Stage 15, 16 and 17 readers; nothing is written, run,
trained or uploaded.
"""

import json
import os

from src.cross_testing import catalog as cat
from src.cross_testing import matrix as mx
from src.experiment_management import registry as reg
from src.knowledge_management import graph as kg
from src.knowledge_management import pipeline as kp
from src.knowledge_management import query as kq
from src.ui.state import UiError

MAX_ITEMS = 500
MAX_JSON = 20000


def _folder(path):
    return os.path.abspath(path) if path else None


# ------------------------------------------------------------------ Stage 15
def experiments(registry_dir):
    if not registry_dir:
        return {"configured": False}
    registry_dir = _folder(registry_dir)
    if not os.path.isdir(registry_dir):
        return {"configured": True, "found": False}
    try:
        items, problems = reg.list_items(registry_dir)
    except (reg.RegistryError, OSError, UnicodeDecodeError) as error:
        raise UiError(f"cannot read the registry: {type(error).__name__}")
    rows = [{"id": i["item"], "kind": i["kind"], "status": (i.get("facts") or {}).get("status"), "tags": list(i.get("tags") or [])}
            for i in items[:MAX_ITEMS]]
    return {"configured": True, "found": True, "ok": not problems, "problems": problems[:5], "total": len(items), "items": rows}


def experiment_item(registry_dir, item):
    if not registry_dir or not item or not os.path.isdir(_folder(registry_dir)):
        return None
    try:
        found = reg.get_item(_folder(registry_dir), item)
    except reg.RegistryError:
        return None
    shown = dict(found, notes=f"{len(found.get('notes') or [])} note(s) (text not shown here)")
    text = json.dumps(shown, indent=2, default=str)
    return {"id": item, "json": text[:MAX_JSON], "truncated": len(text) > MAX_JSON}


# ------------------------------------------------------------------ Stage 16
def _graph(graph_dir):
    if not graph_dir:
        return None
    try:
        return kg.read_graph(_folder(graph_dir))
    except kg.GraphError as error:
        raise UiError(str(error).replace(_folder(graph_dir), "<graph>")[:300])


def knowledge(graph_dir, vault_dir=None):
    if not graph_dir:
        return {"configured": False}
    graph = _graph(graph_dir)
    vault = _folder(vault_dir) if vault_dir and os.path.isdir(_folder(vault_dir)) else None
    status = kp.knowledge_status(graph, vault)
    return {"configured": True, "status": json.loads(json.dumps(status, default=str))}


def knowledge_find(graph_dir, kind=None, tag=None, text=None):
    graph = _graph(graph_dir)
    if graph is None:
        return {"configured": False, "rows": []}
    try:
        rows = kq.find_nodes(graph, kind or None, tag or None, text or None)
    except (kg.GraphError, ValueError) as error:
        raise UiError(str(error)[:300])
    return {"configured": True, "total": len(rows), "rows": rows[:MAX_ITEMS]}


# ------------------------------------------------------------------ Stage 17
def _run_dir(manager, job_id):
    job = manager.get_job(job_id)
    path = os.path.join(manager.runs_root, job_id, "out") if job else None
    if job is None or job["kind"] != "crosstest-run" or not os.path.isdir(path):
        return None
    return path


def crosstest_overview(manager):
    runs = []
    for job in manager.list_jobs():
        if job["kind"] == "crosstest-run" and job["status"] in ("done", "failed") and _run_dir(manager, job["id"]):
            runs.append({"id": job["id"], "status": job["status"], "started": job["started"]})
    return {"coverage": cat.coverage(), "modalities": list(cat.MODALITIES), "tasks": list(cat.TASKS), "runs": runs}


def crosstest_matrix(manager, job_id):
    path = _run_dir(manager, job_id)
    if path is None:
        return None
    try:
        run = mx.load(path)
    except mx.MatrixError as error:
        raise UiError(str(error).replace(path, "<run>")[:300])
    return {"job": job_id, "verdict": run.get("verdict"), "totals": run.get("totals"), "matrix": mx.build_matrix(run),
            "modalities": list(cat.MODALITIES), "tasks": list(cat.TASKS)}


def crosstest_compare(manager, base_id, other_id, tolerance=mx.DEFAULT_TOLERANCE):
    a, b = _run_dir(manager, base_id), _run_dir(manager, other_id)
    if a is None or b is None:
        return None
    try:
        return {"base": base_id, "other": other_id, "compare": mx.compare_runs(mx.load(a), mx.load(b), tolerance)}
    except mx.MatrixError as error:
        raise UiError(str(error).replace(manager.runs_root, "<runs>")[:300])
