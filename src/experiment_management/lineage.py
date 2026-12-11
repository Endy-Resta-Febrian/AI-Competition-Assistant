"""Lineage, tag queries and stale records (Stage 15, Phase 15.5).

Reads the registry of Phase 15.1 (and, if given, the submission ledger of
Phase 14.5) and answers three questions. Nothing is written, nothing is run,
no network is used.

* lineage: which data a run was trained on, which run a prediction came from,
  which test data it predicted, which predictions a submission was built
  from, which blend components a blend has, and what the ledger says about a
  submission. Links come from ids and hashes recorded in the registry, never
  from folder names.
* query: items by tags (all of, any of, none of), kind, status, text in the
  name or notes, or descent from another item.
* stale: which records no longer describe their folder (changed, missing,
  invalid), or were made from a parent that has since changed.

``UNKNOWN is never permission``: an item whose folder cannot be read is
MISSING or INVALID, never CURRENT. A link whose parent is not in the
registry is reported as unresolved, not guessed.
"""

from pathlib import Path

from src.experiment_management import registry as reg
from src.prediction_submission import contract as pc
from src.prediction_submission import ledger as ledger_mod

PHASE_15_5 = "15.5"
CURRENT, STALE, MISSING, INVALID, UNLINKED = "CURRENT", "STALE", "MISSING", "INVALID", "UNLINKED"
BAD = (STALE, MISSING, INVALID)
TRAINED_ON, SOURCE_RUN, TEST_DATA, PREDICTIONS, BLEND_COMPONENT = (
    "trained_on", "source_run", "test_data", "predictions", "blend_component")


def _data_id(sha):
    return f"data-{str(sha)[:12]}"


def _edge(parent, child, relation, stale=False, reason=None):
    return {"from": parent, "to": child, "relation": relation, "stale": stale, "reason": reason}


def _resolve(path, base_dir):
    path = Path(path)
    return path if path.is_absolute() else Path(base_dir) / path


def build_lineage(root, ledger=None, base_dir=None):
    """The graph of the registry: ``{nodes, edges, unresolved, registry_problems, ledger_problems}``."""
    base_dir = Path(base_dir or Path.cwd())
    entries, problems = reg.read_registry(root)
    items = reg.current_items(entries)
    nodes = {i: {"id": i, "kind": it["kind"], "name": _name(it), "status": it["facts"].get("status"),
                 "tags": it["tags"], "path": it["path"]} for i, it in items.items()}
    edges, unresolved = [], []
    runs = {}
    predictions = {}
    by_pred_sha = {}
    for i, it in items.items():
        f = it["facts"]
        if it["kind"] == "run":
            runs.setdefault(f.get("run_id"), []).append(i)
        elif it["kind"] == "prediction":
            predictions.setdefault(f.get("predict_id"), []).append(i)
            if f.get("predictions_sha256"):
                by_pred_sha.setdefault(f["predictions_sha256"], []).append(i)

    def data_node(sha, name):
        node = _data_id(sha)
        nodes.setdefault(node, {"id": node, "kind": "data", "name": name, "manifest_sha256": sha, "tags": []})
        return node

    for i, it in sorted(items.items()):
        f = it["facts"]
        if it["kind"] == "run" and f.get("manifest_sha256"):
            edges.append(_edge(data_node(f["manifest_sha256"], f.get("dataset")), i, TRAINED_ON))
        elif it["kind"] == "prediction":
            if f.get("test_manifest_sha256"):
                edges.append(_edge(data_node(f["test_manifest_sha256"], f.get("dataset")), i, TEST_DATA))
            parents = runs.get(f.get("source_run_id"), [])
            if parents:
                run = items[parents[0]]["facts"]
                same = run.get("spec_sha256") == f.get("source_spec_sha256")
                edges.append(_edge(parents[0], i, SOURCE_RUN, not same,
                                   None if same else "the run's spec changed since this prediction was made"))
            elif not f.get("blend"):
                unresolved.append({"item": i, "relation": SOURCE_RUN,
                                   "detail": f"run {f.get('source_run_id')} is not in the registry"})
            if f.get("blend"):
                folder = _resolve(it["path"], base_dir)
                meta = pc._read_json(folder / pc.METADATA_FILE) or {}
                for comp in (meta.get("blend") or {}).get("components", []) if isinstance(meta.get("blend"), dict) else []:
                    found = by_pred_sha.get(comp.get("predictions_sha256"), [])
                    if found:
                        edges.append(_edge(found[0], i, BLEND_COMPONENT))
                    else:
                        unresolved.append({"item": i, "relation": BLEND_COMPONENT,
                                           "detail": "a blend component is not in the registry (its predictions hash "
                                                     "matches no registered prediction)"})
                if not (meta.get("blend") or {}):
                    unresolved.append({"item": i, "relation": BLEND_COMPONENT,
                                       "detail": "the blend's components cannot be read (folder not found)"})
        elif it["kind"] == "submission":
            parents = predictions.get(f.get("predict_id"), [])
            if parents:
                pred = items[parents[0]]["facts"]
                same = pred.get("predictions_sha256") == f.get("predictions_sha256")
                edges.append(_edge(parents[0], i, PREDICTIONS, not same,
                                   None if same else "the prediction file changed since this submission was built"))
            else:
                unresolved.append({"item": i, "relation": PREDICTIONS,
                                   "detail": f"prediction {f.get('predict_id')} is not in the registry"})
    ledger_problems, ledger_rows = [], {}
    if ledger:
        summary = ledger_mod.ledger_summary(ledger)
        ledger_problems = summary["problems"]
        ledger_rows = {r["submission_sha256"]: r for r in summary["submissions"]}
        for i, it in items.items():
            if it["kind"] == "submission":
                row = ledger_rows.get(it["facts"].get("submission_sha256"))
                nodes[i]["ledger"] = None if not row else {"state": row["state"], "public_scores": row["public_scores"],
                                                            "validation_primary": row["validation_primary"]}
    return {"phase": PHASE_15_5, "nodes": nodes, "edges": edges, "unresolved": unresolved,
            "registry_problems": problems, "ledger_problems": ledger_problems,
            "ledger_unregistered": sorted(
                sha for sha in ledger_rows if sha not in {it["facts"].get("submission_sha256") for it in items.values()
                                                          if it["kind"] == "submission"})}


def _name(item):
    f = item["facts"]
    return f.get("run_name") or f.get("predict_name") or f.get("name")


def _walk(graph, start, forward):
    seen, order, queue = set(), [], [start]
    while queue:
        current = queue.pop(0)
        for e in graph["edges"]:
            a, b = (e["from"], e["to"]) if forward else (e["to"], e["from"])
            if a == current and b not in seen:
                seen.add(b)
                order.append(b)
                queue.append(b)
    return order


def trace(graph, item):
    """Ancestors (nearest first), descendants and the edges between them for one item."""
    if item not in graph["nodes"]:
        raise reg.RegistryError(f"no item {item!r} in the registry")
    up, down = _walk(graph, item, False), _walk(graph, item, True)
    keep = {item, *up, *down}
    return {"item": item, "ancestors": up, "descendants": down,
            "edges": [e for e in graph["edges"] if e["from"] in keep and e["to"] in keep],
            "unresolved": [u for u in graph["unresolved"] if u["item"] in keep]}


def render(graph, item=None):
    """Text lines: a tree from each root (data nodes and unlinked items), or the family of one item."""
    children = {}
    for e in graph["edges"]:
        children.setdefault(e["from"], []).append(e)
    has_parent = {e["to"] for e in graph["edges"]}
    lines = []

    def label(node_id):
        n = graph["nodes"][node_id]
        extra = ""
        if n.get("ledger"):
            scores = n["ledger"]["public_scores"]
            extra = f" ledger:{n['ledger']['state']}" + (f" score:{scores[-1]['score']}" if scores else "")
        tags = f" [{','.join(n['tags'])}]" if n.get("tags") else ""
        return f"{n['kind']} {node_id} {n.get('name') or ''}{tags}{extra}".rstrip()

    def walk(node_id, depth, via, seen):
        mark = "  (STALE LINK: " + via["reason"] + ")" if via and via["stale"] else ""
        lines.append("  " * depth + (f"{via['relation']}: " if via else "") + label(node_id) + mark)
        if node_id in seen:
            return
        for e in sorted(children.get(node_id, []), key=lambda e: e["to"]):
            walk(e["to"], depth + 1, e, seen | {node_id})

    if item:
        info = trace(graph, item)
        roots = [a for a in info["ancestors"] if a not in has_parent] or [item]
        for root in sorted(roots):
            walk(root, 0, None, set())
        for u in info["unresolved"]:
            lines.append(f"unresolved {u['item']} {u['relation']}: {u['detail']}")
        return lines
    for node_id in sorted(graph["nodes"]):
        if node_id not in has_parent:
            walk(node_id, 0, None, set())
    for u in graph["unresolved"]:
        lines.append(f"unresolved {u['item']} {u['relation']}: {u['detail']}")
    return lines


def query_items(root, tags_all=(), tags_any=(), tags_not=(), kind=None, status=None, text=None,
                descends_from=None, graph=None):
    """Items that match every given condition. Returns ``(items, problems)``."""
    entries, problems = reg.read_registry(root)
    items = reg.current_items(entries)
    allowed = None
    if descends_from:
        graph = graph or build_lineage(root)
        if descends_from not in graph["nodes"]:
            raise reg.RegistryError(f"no item {descends_from!r} in the registry")
        allowed = set(_walk(graph, descends_from, True))
    tags_all, tags_any, tags_not = ([str(t).strip().lower() for t in group] for group in (tags_all, tags_any, tags_not))
    needle = text.lower() if text else None
    found = []
    for i, it in items.items():
        tags = set(it["tags"])
        if kind and it["kind"] != kind:
            continue
        if status and it["facts"].get("status") != status and it["facts"].get("validation") != status:
            continue
        if not set(tags_all) <= tags or (tags_any and not (set(tags_any) & tags)) or (set(tags_not) & tags):
            continue
        if allowed is not None and i not in allowed:
            continue
        if needle:
            haystack = " ".join([i, str(_name(it) or "")] + [n["text"] for n in it["notes"]]).lower()
            if needle not in haystack:
                continue
        found.append(it)
    return sorted(found, key=lambda it: it["updated_seq"]), problems


def stale_records(root, base_dir=None, ledger=None):
    """One row per registered item: ``{item, kind, status, reasons}``. Reads folders; writes nothing."""
    base_dir = Path(base_dir or Path.cwd())
    entries, problems = reg.read_registry(root)
    items = reg.current_items(entries)
    graph = build_lineage(root, ledger, base_dir)
    order = {"run": 0, "prediction": 1, "submission": 2}
    rows = {}
    for i, it in sorted(items.items(), key=lambda kv: (order[kv[1]["kind"]], kv[0])):
        reasons, status = [], CURRENT
        folder = _resolve(it["path"], base_dir)
        if not folder.is_dir():
            status = MISSING
            reasons.append(f"folder not found: {it['path']}")
        else:
            try:
                _, _, facts = reg.DESCRIBE[it["kind"]](folder)
                if reg.state_sha(facts) != it["state_sha"]:
                    status = STALE
                    changed = sorted(k for k in set(facts) | set(it["facts"]) if facts.get(k) != it["facts"].get(k))
                    reasons.append("the folder changed since it was registered (run sync): " + ", ".join(changed[:6]))
            except reg.RegistryError as error:
                status = INVALID
                reasons.append(f"the folder no longer passes its checks: {error}"[:300])
        for e in graph["edges"]:
            if e["to"] != i:
                continue
            if e["stale"] and status == CURRENT:
                status = STALE
            if e["stale"]:
                reasons.append(f"{e['relation']} {e['from']}: {e['reason']}")
        unresolved = [u for u in graph["unresolved"] if u["item"] == i]
        for u in unresolved:
            reasons.append(f"{u['relation']}: {u['detail']}")
        if status == CURRENT and unresolved:
            status = UNLINKED
        if it["kind"] == "submission" and (graph["nodes"][i].get("ledger") or {}).get("state") in ("submitted", "scored") \
                and it["facts"].get("validation") != "READY":
            reasons.append("the ledger says it was submitted, but its validation is not READY now")
        rows[i] = {"item": i, "kind": it["kind"], "name": _name(it), "status": status, "reasons": reasons}
    for _ in range(len(rows)):                                  # a stale parent makes its children stale, down the chain
        moved = False
        for e in graph["edges"]:
            parent, child = rows.get(e["from"]), rows.get(e["to"])
            if parent and child and parent["status"] in BAD and child["status"] not in BAD:
                child["status"] = STALE
                child["reasons"].append(f"{e['relation']} {e['from']} is {parent['status']}")
                moved = True
        if not moved:
            break
    return {"phase": PHASE_15_5, "items": list(rows.values()), "registry_problems": problems,
            "ledger_problems": graph["ledger_problems"], "ledger_unregistered": graph["ledger_unregistered"],
            "counts": {s: sum(1 for r in rows.values() if r["status"] == s) for s in (CURRENT, STALE, MISSING, INVALID, UNLINKED)}}
