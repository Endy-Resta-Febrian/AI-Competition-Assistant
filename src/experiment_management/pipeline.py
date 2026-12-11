"""One-stop Stage 15 report (Phase 15.6).

``run_stage15_report`` reads the experiment registry (Phase 15.1) and, when
given them, the manifests folder (15.2), the notebooks folder (15.3, 15.4),
the submission ledger and the runs and predictions folders, and writes into
one new folder the answer to *do my experiment records still tell the
truth?*:

* the registry: items by kind, status and tag, and whether its chain verifies;
* what is new or changed on disk and not yet registered (``sync``);
* lineage: links, unresolved parents, links that went stale (15.5);
* stale, missing and invalid records (15.5);
* the manifests: each verified against the files and machine now (15.2), and
  the items that have none;
* the notebooks: each checked by the guard without running it (15.4), and the
  items that have none;
* a status and the exact next command.

Reads only; nothing is trained, predicted, executed or changed. Writes
``stage15_report.json`` and ``stage15_summary.md`` (LF).
"""

import json
from pathlib import Path

from src.experiment_management import environment as env_mod
from src.experiment_management import lineage as lin
from src.experiment_management import notebook_guard as ng
from src.experiment_management import notebooks as nbk
from src.experiment_management import registry as reg
from src.experiment_management import reproducibility as rp

PHASE_15_6 = "15.6"
REPORT_SCHEMA = "aica-stage15-report/1"
REPORT_FILE = "stage15_report.json"
SUMMARY_FILE = "stage15_summary.md"
NO_ITEMS = "NO_ITEMS"
PROBLEMS = "PROBLEMS"
NEEDS_SYNC = "NEEDS_SYNC"
STALE_RECORDS = "STALE_RECORDS"
NEEDS_MANIFESTS = "NEEDS_MANIFESTS"
NEEDS_NOTEBOOKS = "NEEDS_NOTEBOOKS"
UP_TO_DATE = "UP_TO_DATE"
MAX_FILES = 500


class ReportError(reg.RegistryError):
    """The report cannot be built or written."""


def _count(items, key):
    result = {}
    for item in items:
        value = item.get(key) or "unknown"
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))


def _quote(path):
    text = str(path)
    return f'"{text}"' if " " in text else text


def _manifests(folder, base_dir):
    rows = []
    if not folder:
        return rows
    folder = Path(folder)
    if not folder.is_dir():
        raise ReportError(f"manifests folder not found: {folder}")
    env = env_mod.capture_environment(base_dir)
    for path in sorted(folder.rglob("*.json"))[:MAX_FILES]:
        data = reg._read_json(path)
        if not isinstance(data, dict) or data.get("schema") != rp.MANIFEST_SCHEMA:
            continue
        result = rp.verify_manifest(data, base_dir, env)
        rows.append({"file": path.name, "item": data.get("item"), "verdict": result["verdict"],
                     "files_not_ok": sum(1 for r in result["files"] if r["status"] != "OK"),
                     "environment_differences": len(result["environment"])})
    return rows


def _notebooks(folder):
    rows = []
    if not folder:
        return rows
    folder = Path(folder)
    if not folder.is_dir():
        raise ReportError(f"notebooks folder not found: {folder}")
    for path in sorted(folder.rglob("*.ipynb"))[:MAX_FILES]:
        if ".ipynb_checkpoints" in path.parts:
            continue
        report = ng.check_notebook(path)
        data = reg._read_json(path) or {}
        meta = ((data.get("metadata") or {}).get(nbk.AICA_KEY) or {}) if isinstance(data, dict) else {}
        rows.append({"file": path.name, "item": meta.get("item"), "verdict": report["verdict"],
                     "fail": report["counts"]["FAIL"], "warn": report["counts"]["WARN"],
                     "generated_by_aica": report["generated_by_aica"]})
    return rows


def build_report(registry, ledger=None, manifests=None, notebooks=None, runs_root=None, predictions_root=None,
                 base_dir=None):
    """Build the report dict (nothing is written)."""
    base_dir = Path(base_dir or Path.cwd())
    entries, registry_problems = reg.read_registry(registry)
    items = reg.current_items(entries)
    stale = lin.stale_records(registry, base_dir, ledger)
    graph = lin.build_lineage(registry, ledger, base_dir)
    found = reg.scan(registry, runs_root, predictions_root, base_dir) if (runs_root or predictions_root) else None
    manifest_rows, notebook_rows = _manifests(manifests, base_dir), _notebooks(notebooks)
    with_manifest = {r["item"] for r in manifest_rows if r["verdict"] != rp.INPUTS_CHANGED}
    with_notebook = {r["item"] for r in notebook_rows if r["verdict"] != ng.VERDICT_FAIL}
    records = [{"item": i, "kind": it["kind"], "name": lin._name(it), "status": it["facts"].get("status")
                or it["facts"].get("validation"), "tags": it["tags"], "notes": len(it["notes"])}
               for i, it in sorted(items.items(), key=lambda kv: kv[1]["updated_seq"])]
    tag_counts = {}
    for it in items.values():
        for tag in it["tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    bad = [r for r in stale["items"] if r["status"] in lin.BAD]
    without_manifest = [i for i in items if manifests and i not in with_manifest]
    without_notebook = [i for i in items if notebooks and i not in with_notebook]
    problems = [f"registry: {p}" for p in registry_problems] + [f"ledger: {p}" for p in stale["ledger_problems"]]
    problems += [f"notebook {r['file']} fails the guard" for r in notebook_rows if r["verdict"] == ng.VERDICT_FAIL]
    problems += [f"manifest {r['file']} is {r['verdict']}" for r in manifest_rows if r["verdict"] == rp.INCOMPLETE]
    unsynced = bool(found and (found["new"] or found["changed"]))
    if registry_problems or stale["ledger_problems"]:
        status = PROBLEMS
    elif not items and not unsynced:
        status = NO_ITEMS
    elif problems:
        status = PROBLEMS
    elif unsynced:
        status = NEEDS_SYNC
    elif bad or any(e["stale"] for e in graph["edges"]) or any(r["verdict"] == rp.INPUTS_CHANGED for r in manifest_rows):
        status = STALE_RECORDS
    elif without_manifest:
        status = NEEDS_MANIFESTS
    elif without_notebook:
        status = NEEDS_NOTEBOOKS
    else:
        status = UP_TO_DATE
    steps = []
    shown = _quote(registry)
    if status == NO_ITEMS:
        steps.append(f"python -m src.experiment_management sync --registry {shown} --runs-root RUNS "
                     "--predictions-root PREDICTIONS")
    elif status == PROBLEMS:
        steps += [f"fix: {p}" for p in problems[:5]]
    elif status == NEEDS_SYNC:
        steps.append(f"python -m src.experiment_management sync --registry {shown}"
                     + (f" --runs-root {_quote(runs_root)}" if runs_root else "")
                     + (f" --predictions-root {_quote(predictions_root)}" if predictions_root else "")
                     + f"   ({len(found['new'])} new, {len(found['changed'])} changed)")
    elif status == STALE_RECORDS:
        steps.append(f"python -m src.experiment_management stale --registry {shown}   (then sync after you "
                     "have looked at why they changed)")
        steps += [f"{r['status']} {r['item']}: {r['reasons'][0]}" for r in bad[:3] if r["reasons"]]
    elif status == NEEDS_MANIFESTS:
        first = items[without_manifest[0]]
        steps.append(f"python -m src.experiment_management manifest --kind {first['kind']} --path "
                     f"{_quote(first['path'])} --output {_quote(Path(manifests) / (without_manifest[0] + '.json'))}"
                     f"   ({len(without_manifest)} item(s) have no manifest)")
    elif status == NEEDS_NOTEBOOKS:
        first = items[without_notebook[0]]
        steps.append(f"python -m src.experiment_management notebook --kind {first['kind']} --path "
                     f"{_quote(first['path'])} --output {_quote(Path(notebooks) / (without_notebook[0] + '.ipynb'))}"
                     f"   ({len(without_notebook)} item(s) have no notebook)")
    else:
        steps.append("records, manifests and notebooks agree with the folders; tag the items you rely on "
                     "(tag --item ID --add final) and keep this report with the submission")
    return {"schema": REPORT_SCHEMA, "phase": PHASE_15_6, "registry": str(registry), "status": status,
            "registry_ok": not registry_problems, "registry_problems": registry_problems,
            "items": {"total": len(records), "by_kind": _count(records, "kind"), "by_status": _count(records, "status"),
                      "by_tag": dict(sorted(tag_counts.items()))},
            "records": records,
            "unsynced": None if found is None else {"new": found["new"], "changed": found["changed"],
                                                    "invalid": found["invalid"], "missing": found["missing"]},
            "lineage": {"nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
                        "unresolved": graph["unresolved"], "stale_links": [e for e in graph["edges"] if e["stale"]],
                        "ledger_unregistered": graph["ledger_unregistered"]},
            "stale": {"counts": stale["counts"], "items": [r for r in stale["items"] if r["status"] != lin.CURRENT]},
            "manifests": manifest_rows, "items_without_manifest": without_manifest,
            "notebooks": notebook_rows, "items_without_notebook": without_notebook,
            "ledger_problems": stale["ledger_problems"], "next_steps": steps}


def render_summary(report):
    items = report["items"]
    lines = ["# Stage 15 report", "", f"Status: **{report['status']}**", "",
             f"Registry: {items['total']} item(s)" + (" (" + ", ".join(f"{k} {v}" for k, v in items["by_kind"].items()) + ")"
                                                      if items["total"] else "")
             + ("" if report["registry_ok"] else " - CHAIN BROKEN")]
    if items["by_tag"]:
        lines.append("Tags: " + ", ".join(f"{k} ({v})" for k, v in items["by_tag"].items()))
    if report["unsynced"]:
        lines.append(f"Not yet registered: {len(report['unsynced']['new'])} new, {len(report['unsynced']['changed'])} changed")
    counts = report["stale"]["counts"]
    lines += ["", "Records: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n)]
    for row in report["stale"]["items"][:10]:
        lines.append(f"- {row['status']} {row['item']}: " + "; ".join(row["reasons"][:2]))
    lineage = report["lineage"]
    lines += ["", f"Lineage: {lineage['nodes']} nodes, {lineage['edges']} links, {len(lineage['unresolved'])} unresolved, "
                  f"{len(lineage['stale_links'])} stale"]
    if report["manifests"]:
        lines += ["", "Manifests:"] + [f"- {r['file']}: {r['verdict']}" for r in report["manifests"][:15]]
    if report["items_without_manifest"]:
        lines.append(f"Without a manifest: {len(report['items_without_manifest'])}")
    if report["notebooks"]:
        lines += ["", "Notebooks:"] + [f"- {r['file']}: {r['verdict']}" for r in report["notebooks"][:15]]
    if report["items_without_notebook"]:
        lines.append(f"Without a notebook: {len(report['items_without_notebook'])}")
    lines += ["", "Next:"] + [f"- {s}" for s in report["next_steps"]]
    return "\n".join(lines) + "\n"


def run_stage15_report(registry, output_dir, ledger=None, manifests=None, notebooks=None, runs_root=None,
                       predictions_root=None, base_dir=None):
    """Build the report and write it into a new or empty folder."""
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ReportError(f"output folder must be new or empty: {out}")
    report = build_report(registry, ledger, manifests, notebooks, runs_root, predictions_root, base_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_bytes((json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
                                    .encode("utf-8"))
    (out / SUMMARY_FILE).write_bytes(render_summary(report).encode("utf-8"))
    report["files"] = [REPORT_FILE, SUMMARY_FILE]
    return report
