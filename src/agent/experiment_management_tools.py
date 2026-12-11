"""Read-only Stage 15 experiment management tools for the agent (Phase 15.6).

Registered by ``create_default_tool_registry(include_experiments=True)``.
The tools never train, predict, run a notebook, use the network or write into
your folders. They read paths inside the registry's allowed roots only.
Writing the registry, manifests and notebooks (``sync``, ``tag``, ``note``,
``manifest``, ``notebook``) stays a user command (``/experiments`` in the
orchestrator or ``python -m src.experiment_management``).
"""

from pathlib import Path

from src.agent.tools import ToolDefinition, _resolve_allowed_path

EXPERIMENT_TOOL_NAMES = ("experiment_registry_status", "list_experiments", "experiment_lineage",
                         "stale_experiment_records", "check_notebook_file", "verify_repro_manifest")
_MAX_LIST = 25


def register_experiment_tools(registry):
    """Add the read-only experiment management tools to ``registry``."""
    roots = registry.allowed_roots

    def _row(item):
        facts = item["facts"]
        return {"item": item["item"], "kind": item["kind"], "name": facts.get("run_name") or facts.get("predict_name")
                or facts.get("name"), "status": facts.get("status") or facts.get("validation"), "tags": item["tags"],
                "notes": len(item["notes"])}

    def experiment_registry_status_tool(registry_dir):
        from src.experiment_management import registry as reg

        root = _resolve_allowed_path(registry_dir, roots)
        entries, problems = reg.read_registry(root)
        items = reg.current_items(entries)
        by_kind = {}
        for item in items.values():
            by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
        return {"ok": not problems, "entries": len(entries), "problems": problems[:_MAX_LIST], "items": len(items),
                "by_kind": by_kind, "note": "Read-only. Nothing was registered or changed."}

    def list_experiments_tool(registry_dir, kind=None, tags_all=None, tags_any=None, tags_not=None, status=None,
                              text=None, descends_from=None):
        from src.experiment_management.lineage import query_items

        found, problems = query_items(_resolve_allowed_path(registry_dir, roots), tags_all or (), tags_any or (),
                                      tags_not or (), kind, status, text, descends_from)
        return {"ok": not problems, "problems": problems[:_MAX_LIST], "count": len(found),
                "items": [_row(i) for i in found][:_MAX_LIST],
                "note": "Every given condition must match. Read-only."}

    def experiment_lineage_tool(registry_dir, item, ledger=None):
        from src.experiment_management import lineage as lin

        graph = lin.build_lineage(_resolve_allowed_path(registry_dir, roots),
                                  _resolve_allowed_path(ledger, roots) if ledger else None, Path.cwd())
        info = lin.trace(graph, item)
        return {"item": item, "ancestors": info["ancestors"][:_MAX_LIST], "descendants": info["descendants"][:_MAX_LIST],
                "links": [{"from": e["from"], "to": e["to"], "relation": e["relation"], "stale": e["stale"]}
                          for e in info["edges"]][:_MAX_LIST], "unresolved": info["unresolved"][:_MAX_LIST],
                "tree": lin.render(graph, item)[:_MAX_LIST],
                "note": "Links come from ids and hashes in the registry. Read-only."}

    def stale_experiment_records_tool(registry_dir, ledger=None):
        from src.experiment_management import lineage as lin

        report = lin.stale_records(_resolve_allowed_path(registry_dir, roots), Path.cwd(),
                                   _resolve_allowed_path(ledger, roots) if ledger else None)
        return {"counts": report["counts"], "registry_problems": report["registry_problems"][:_MAX_LIST],
                "ledger_problems": report["ledger_problems"][:_MAX_LIST],
                "items": [{"item": r["item"], "kind": r["kind"], "status": r["status"], "reasons": r["reasons"][:3]}
                          for r in report["items"] if r["status"] != lin.CURRENT][:_MAX_LIST],
                "note": "Re-reads the folders. Writes nothing; run sync yourself after looking at why they changed."}

    def check_notebook_file_tool(notebook):
        from src.experiment_management.notebook_guard import check_notebook

        report = check_notebook(_resolve_allowed_path(notebook, roots))
        return {"verdict": report["verdict"], "cells": report["cells"], "generated_by_aica": report["generated_by_aica"],
                "counts": report["counts"], "findings": report["findings"][:_MAX_LIST],
                "note": "The notebook is read as text and never run. Secret values are not shown."}

    def verify_repro_manifest_tool(manifest):
        from src.experiment_management import reproducibility as rp

        result = rp.verify_manifest(rp.read_manifest(_resolve_allowed_path(manifest, roots)), Path.cwd())
        return {"verdict": result["verdict"],
                "files_not_ok": [r for r in result["files"] if r["status"] != "OK"][:_MAX_LIST],
                "environment_differences": result["environment"][:_MAX_LIST], "gaps": result["gaps"][:_MAX_LIST],
                "note": "Re-hashes files and reads versions. Nothing is run or written."}

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    word = {"type": "string", "minLength": 1, "maxLength": 200}
    tags = {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 40}, "maxItems": 20}
    registry.register(ToolDefinition(
        name="experiment_registry_status",
        description=("Summary of an experiment registry folder: chain check, number of items by kind (runs, "
                     "predictions, submissions). Reads paths inside the allowed roots only. Read-only."),
        parameters={"type": "object", "properties": {"registry_dir": path}, "required": ["registry_dir"],
                    "additionalProperties": False},
        handler=experiment_registry_status_tool, read_only=True))
    registry.register(ToolDefinition(
        name="list_experiments",
        description=("Find registered runs, predictions and submissions by tags (all, any, none of), kind, status, "
                     "text in the name or notes, or descent from another item. Read-only."),
        parameters={"type": "object", "properties": {
            "registry_dir": path, "kind": {"type": "string", "enum": ["run", "prediction", "submission"]},
            "tags_all": tags, "tags_any": tags, "tags_not": tags, "status": word, "text": word,
            "descends_from": word}, "required": ["registry_dir"], "additionalProperties": False},
        handler=list_experiments_tool, read_only=True))
    registry.register(ToolDefinition(
        name="experiment_lineage",
        description=("Where an item came from and what came from it: data, run, prediction, blend components, "
                     "submission, and the ledger state of a submission. Read-only."),
        parameters={"type": "object", "properties": {"registry_dir": path, "item": word, "ledger": path},
                    "required": ["registry_dir", "item"], "additionalProperties": False},
        handler=experiment_lineage_tool, read_only=True))
    registry.register(ToolDefinition(
        name="stale_experiment_records",
        description=("Which registered items no longer match their folder (STALE, MISSING, INVALID) or were made "
                     "from a parent that changed. Re-reads folders; writes nothing. Read-only."),
        parameters={"type": "object", "properties": {"registry_dir": path, "ledger": path},
                    "required": ["registry_dir"], "additionalProperties": False},
        handler=stale_experiment_records_tool, read_only=True))
    registry.register(ToolDefinition(
        name="check_notebook_file",
        description=("Guard checks of a notebook file without running it: structure, secrets, absolute paths, "
                     "test-label access, cells that write or use the network, outputs. Read-only."),
        parameters={"type": "object", "properties": {"notebook": path}, "required": ["notebook"],
                    "additionalProperties": False},
        handler=check_notebook_file_tool, read_only=True))
    registry.register(ToolDefinition(
        name="verify_repro_manifest",
        description=("Compare a reproducibility manifest with the files and the environment now: MATCH, "
                     "INPUTS_MATCH_ENVIRONMENT_DIFFERS, INPUTS_CHANGED or INCOMPLETE. Read-only."),
        parameters={"type": "object", "properties": {"manifest": path}, "required": ["manifest"],
                    "additionalProperties": False},
        handler=verify_repro_manifest_tool, read_only=True))
    return registry
