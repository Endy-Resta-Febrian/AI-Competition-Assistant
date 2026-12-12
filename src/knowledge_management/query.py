"""Graph queries, the knowledge report and the Graphify input folder (Stage 16, Phase 16.5).

Queries on a knowledge graph (Phase 16.1), all in memory and read only:

* ``find_nodes``: by kind, tag, text in the id or title, and fact values
* ``lineage``: what an item comes from (up) or leads to (down), with distance
* ``path_between``: the shortest chain of relations between two items
* ``insights``: open ends worth a look (runs without predictions, predictions
  never submitted, submissions not scored, stale links, items with no link)
  and the best public scores you reported

``render_report`` turns these into one Markdown report; ``write_report``
writes it into a new file.

``prepare_graphify`` writes a NEW folder that you may give to Graphify
yourself: the notes of the vault (tool regions; your "My notes" text only
with ``include_my_notes``), the report and a README. Graphify is never run,
imported or installed by this tool: for documents Graphify uses an AI model
(your assistant's or a configured API key), so the text can leave your
machine; that step stays your decision. Every file is checked for secrets,
absolute paths and test-label files before anything is written.
"""

import hashlib
import json
from collections import deque
from pathlib import Path

from src.experiment_management import notebook_guard as ng
from src.knowledge_management import graph as kg
from src.knowledge_management import notes as kn
from src.knowledge_management import vault as kv

PHASE_16_5 = "16.5"
GRAPHIFY_SCHEMA = "aica-graphify-input/1"
GRAPHIFY_FILE = ".aica-graphify.json"


class QueryError(kg.GraphError):
    """A query or the Graphify folder cannot be done."""


def _checked(graph):
    problems = kg.check_graph(graph)
    if problems:
        raise QueryError("the graph does not verify: " + problems[0])
    return {n["id"]: n for n in graph["nodes"]}


def _row(node, **extra):
    row = {"id": node["id"], "kind": node["kind"], "title": kv._text(node["title"]) or node["id"], "tags": list(node["tags"])}
    row.update(extra)
    return row


def find_nodes(graph, kind=None, tag=None, text=None, where=None):
    """Nodes that match every given filter. ``where`` is ``{fact: value}``; values compare as text, case ignored."""
    nodes = _checked(graph)
    text = (text or "").lower()
    rows = []
    for node in nodes.values():
        if kind and node["kind"] != kind:
            continue
        if tag and tag.lower() not in node["tags"]:
            continue
        if text and text not in node["id"].lower() and text not in str(node["title"]).lower():
            continue
        if where and any(str(node["attrs"].get(k, "")).lower() != str(v).lower() for k, v in where.items()):
            continue
        rows.append(_row(node))
    return rows


def lineage(graph, item, direction="up", depth=None):
    """Items reached from ``item`` going up (what it comes from), down (what it leads to) or both.

    Returns rows with ``distance`` (1 = direct), ``relation`` and ``via`` (the item one step closer), nearest first.
    """
    nodes = _checked(graph)
    if item not in nodes:
        raise QueryError(f"no item {item!r} in the graph")
    if direction not in ("up", "down", "both"):
        raise QueryError("direction is up, down or both")
    steps = []
    if direction in ("up", "both"):
        steps.append(("to", "from", "up"))
    if direction in ("down", "both"):
        steps.append(("from", "to", "down"))
    seen, rows, queue = {item}, [], deque([(item, 0)])
    while queue:
        current, distance = queue.popleft()
        if depth is not None and distance >= depth:
            continue
        for here, there, way in steps:
            for edge in graph["edges"]:
                if edge[here] == current and edge[there] not in seen:
                    seen.add(edge[there])
                    rows.append(_row(nodes[edge[there]], distance=distance + 1, relation=edge["relation"], via=current,
                                     direction=way, stale=edge["stale"]))
                    queue.append((edge[there], distance + 1))
    return sorted(rows, key=lambda r: (r["distance"], r["direction"], r["id"]))


def path_between(graph, start, goal):
    """The shortest chain of edges between two items, whatever their direction, or ``None``.

    Each step is ``{from, to, relation, stale}`` as stored in the graph.
    """
    nodes = _checked(graph)
    for item in (start, goal):
        if item not in nodes:
            raise QueryError(f"no item {item!r} in the graph")
    back, queue = {start: None}, deque([start])
    while queue:
        current = queue.popleft()
        if current == goal:
            break
        for edge in graph["edges"]:
            for here, there in (("from", "to"), ("to", "from")):
                if edge[here] == current and edge[there] not in back:
                    back[edge[there]] = (current, edge)
                    queue.append(edge[there])
    if goal not in back:
        return None
    chain, current = [], goal
    while back[current] is not None:
        current, edge = back[current]
        chain.append(dict(edge))
    return list(reversed(chain))


def insights(graph):
    """Open ends and highlights of a graph (read only)."""
    nodes = _checked(graph)
    out_rel, in_rel, linked = {}, {}, set()
    for e in graph["edges"]:
        out_rel.setdefault(e["from"], set()).add(e["relation"])
        in_rel.setdefault(e["to"], set()).add(e["relation"])
        linked.update((e["from"], e["to"]))
    by_kind = lambda kind: [n for n in nodes.values() if n["kind"] == kind]  # noqa: E731
    scores = []
    for node in by_kind("submission"):
        for s in node["attrs"].get("public_scores") or []:
            if isinstance(s, dict) and isinstance(s.get("score"), (int, float)) and not isinstance(s.get("score"), bool):
                scores.append(_row(node, score=s["score"], metric=kv._text(s.get("metric") or "-", 40)))
    best = {}
    for row in scores:
        best.setdefault(row["metric"], []).append(row)
    tags = {}
    for node in nodes.values():
        for tag in node["tags"]:
            tags[tag] = tags.get(tag, 0) + 1
    return {
        "counts": dict(sorted(graph.get("counts", {}).items())),
        "edges": len(graph["edges"]),
        "tags": dict(sorted(tags.items())),
        "runs_without_predictions": [_row(n) for n in by_kind("run") if n["id"] not in out_rel],
        "predictions_not_submitted": [_row(n) for n in by_kind("prediction") if n["id"] not in out_rel],
        "submissions_not_scored": [_row(n, ledger_state=n["attrs"].get("ledger_state") or "not in the ledger")
                                   for n in by_kind("submission") if n["attrs"].get("ledger_state") != "scored"],
        "stale_links": [dict(e) for e in graph["edges"] if e["stale"]],
        "unlinked": [_row(n) for n in nodes.values() if n["id"] not in linked],
        "best_scores": {metric: sorted(rows, key=lambda r: -r["score"])[:5] for metric, rows in sorted(best.items())},
        "unresolved": len(graph.get("unresolved") or []),
        "dropped": len(graph.get("dropped") or []),
    }


def _list(rows, empty="none"):
    if not rows:
        return [f"- {empty}"]
    return [f"- `{r['id']}` {r['title']}" + (f" ({r['ledger_state']})" if "ledger_state" in r else "") for r in rows]


def render_report(graph):
    """The knowledge report as Markdown (ASCII, LF, no absolute paths or note text)."""
    info = insights(graph)
    lines = ["# Knowledge report", "",
             f"Graph `{graph['graph_sha256'][:16]}`: " + (", ".join(f"{v} {k}(s)" for k, v in info["counts"].items())
                                                      or "no items") + f"; {info['edges']} link(s).", "",
             "Made from the Stage 15 records by Phase 16.5. Public scores are the ones you reported; test labels are "
             "never used.", "", "## Best public scores", ""]
    if info["best_scores"]:
        for metric, rows in info["best_scores"].items():
            lines += [f"### {kv._text(metric, 40)}", "", "| Submission | Score |", "|---|---|"]
            lines += [f"| `{r['id']}` {r['title']} | {r['score']} |" for r in rows] + [""]
    else:
        lines += ["- no scores reported yet", ""]
    lines += ["## Open ends", "", "Runs without predictions:", ""] + _list(info["runs_without_predictions"]) + [""]
    lines += ["Predictions never submitted:", ""] + _list(info["predictions_not_submitted"]) + [""]
    lines += ["Submissions not scored:", ""] + _list(info["submissions_not_scored"]) + [""]
    lines += ["Stale links (the item changed after the link was made):", ""]
    lines += [f"- `{e['from']}` --{e['relation']}--> `{e['to']}`" for e in info["stale_links"]] or ["- none"]
    lines += ["", "Items with no link:", ""] + _list(info["unlinked"]) + [""]
    lines += ["## Tags", ""] + ([f"- {kv._text(t, 40)}: {n}" for t, n in info["tags"].items()] or ["- none"]) + [""]
    lines += [f"Unresolved references: {info['unresolved']}. Values dropped as unsafe: {info['dropped']}.", ""]
    text = "\n".join(lines)
    _guard_text(text, "the report")
    return text


def _guard_text(text, where):
    problems = [name for name, pattern in ng.SECRET_PATTERNS if pattern.search(text)]
    if problems:
        raise QueryError(f"{where} would hold a {problems[0]}; nothing was written")
    if ng.ABSOLUTE_PATH.search(text):
        raise QueryError(f"{where} would hold an absolute path; nothing was written")
    if ng.LABEL_FILE.search(text):
        raise QueryError(f"{where} names a label, solution or answer file; nothing was written")


def write_report(graph, path):
    """Write ``render_report`` into a new file. Returns the path."""
    path = Path(path)
    if path.exists():
        raise QueryError(f"report file already exists, not overwritten: {path}")
    text = render_report(graph)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(text.encode("ascii"))
    return str(path)


README_GRAPHIFY = """# Graphify input (prepared by AI Competition Assistant, Phase 16.5)

This folder was prepared for Graphify. The assistant did NOT run Graphify and
never will: running it is your decision.

Before you run it, know this: Graphify reads code locally, but documents like
these Markdown notes get a semantic pass by an AI model (your assistant's
model or an API key you configured). The text of these notes can leave your
machine. {mine}

What is here:

- `notes/`: one note per item of the knowledge graph, with its links
- `KNOWLEDGE_REPORT.md`: counts, best public scores and open ends
- `.aica-graphify.json`: the SHA-256 of every file (hidden)

Every file was checked for secrets, absolute paths and test-label files.

If you decide to run it, follow the Graphify documentation for your
assistant and point it at this folder (for example `/graphify .` inside this
folder). Graphify writes its results into `graphify-out/` here; the vault and
the graph of the assistant are not changed.
"""


def plan_graphify(graph, vault=None, include_my_notes=False):
    """``{relative path: text}`` of the Graphify folder. Raises ``QueryError`` when a file is not safe."""
    files = {}
    planned = kv.plan_vault(graph)
    mine = {}
    if include_my_notes:
        if vault is None:
            raise QueryError("--include-my-notes needs --vault (your text is read from the vault)")
        for row in kn.read_vault_notes(vault)["notes"]:
            if row["state"] == "ok" and row["chars"]:
                mine[row["path"]] = row["text"]
    elif vault is not None:
        kn.read_record(vault)
    for rel, text in sorted(planned.items()):
        managed, _ = kn.split_note(text)
        body = managed
        if rel in mine:
            body += "\n" + mine[rel] + "\n"
        files["notes/" + rel] = body
    files["KNOWLEDGE_REPORT.md"] = render_report(graph)
    note = ("Your own text under '## My notes' IS included (you asked for it)." if include_my_notes
            else "Your own text under '## My notes' is NOT included.")
    files["README_GRAPHIFY.md"] = README_GRAPHIFY.format(mine=note)
    for rel, text in files.items():
        _guard_text(text, rel)
    return files


def prepare_graphify(graph, output_dir, vault=None, include_my_notes=False):
    """Write the Graphify input into a new or empty folder (outside the vault). Graphify is not run."""
    files = plan_graphify(graph, vault, include_my_notes)
    out = Path(output_dir)
    if vault is not None:
        root = Path(vault).resolve()
        target = out.resolve()
        if target == root or root in target.parents:
            raise QueryError("the Graphify folder must be outside the vault")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise QueryError(f"output folder must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for rel, text in sorted(files.items()):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("utf-8")
        target.write_bytes(data)
        rows[rel] = hashlib.sha256(data).hexdigest()
    manifest = {"schema": GRAPHIFY_SCHEMA, "phase": PHASE_16_5, "graph_sha256": graph["graph_sha256"],
                "include_my_notes": bool(include_my_notes), "graphify_run": False, "files": rows}
    (out / GRAPHIFY_FILE).write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii"))
    return {"folder": str(out), "files": len(rows), "include_my_notes": bool(include_my_notes),
            "graph_sha256": graph["graph_sha256"]}
