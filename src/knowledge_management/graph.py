"""Local knowledge graph of the experiment records (Stage 16, Phase 16.1).

Turns what Stage 15 knows (the registry, lineage, reproducibility manifests,
notebooks and the submission ledger) into one graph with stable ids and
hashes, and writes it as ``graph.json`` and ``graph.graphml``. Later phases
write an Obsidian vault and queries from this graph.

Local only: no network, no AI model, no third-party package. The graph
reads folders and files; it never changes them, runs a notebook or
uploads anything. Private text is kept out on purpose: a node carries the
number of notes, never their text; every path is relative; a secret or an
absolute path found in a field is dropped and reported.

Identity: a node id is stable (the registry item id, ``data-<12 hex>`` for
a data manifest, ``manifest-<12 hex>`` and ``notebook-<12 hex>`` from what
they describe). ``graph_sha256`` fingerprints nodes and edges only, so the
same records always give the same hash, whatever the time or the order.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from src.experiment_management import lineage as lin
from src.experiment_management import notebook_guard as ng
from src.experiment_management import notebooks as nbk
from src.experiment_management import registry as reg
from src.experiment_management import reproducibility as rp

PHASE_16_1 = "16.1"
GRAPH_SCHEMA = "aica-knowledge-graph/1"
GRAPH_FILE = "graph.json"
GRAPHML_FILE = "graph.graphml"
MAX_FILES = 500
KIND_FIELDS = {
    "run": ("run_name", "status", "modality", "task_type", "model_id", "pretrained", "seed", "primary_metric",
            "validation_primary", "spec_sha256", "checkpoint_sha256", "epochs_done", "test_split_used"),
    "prediction": ("predict_name", "status", "modality", "task_type", "model_id", "test_rows", "predictions_sha256",
                   "blend", "spec_sha256", "validation_primary"),
    "submission": ("name", "task_type", "model_id", "rows", "validation", "submission_sha256", "predictions_sha256"),
}
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}|\bsk-[A-Za-z0-9_-]{20,}"
                    r"|\bhf_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}")
ABSOLUTE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|(?<![\w.:/-])/(?:home|Users|mnt|root|tmp|var|etc|opt)/|(?<![\w\\])\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+")


class GraphError(reg.RegistryError):
    """The graph cannot be built, written or read."""


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _clean(value, dropped, where):
    """Drop (and report) a string that holds a secret or an absolute path; recurse into lists and dicts."""
    if isinstance(value, str):
        if SECRET.search(value):
            dropped.append({"where": where, "reason": "looks like a secret"})
            return None
        if ABSOLUTE.search(value):
            dropped.append({"where": where, "reason": "absolute path"})
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _clean(v, dropped, f"{where}.{k}") for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_clean(v, dropped, where) for v in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def _node(node_id, kind, title, attrs, tags, dropped, **extra):
    node = {"id": node_id, "kind": kind, "title": title or node_id, "tags": sorted(tags or []),
            "attrs": _clean(attrs, dropped, node_id)}
    node.update(extra)
    return node


def _scan_manifests(folder, base_dir):
    rows = []
    if not folder:
        return rows
    folder = Path(folder)
    if not folder.is_dir():
        raise GraphError(f"manifests folder not found: {folder}")
    for path in sorted(folder.rglob("*.json"))[:MAX_FILES]:
        data = reg._read_json(path)
        if isinstance(data, dict) and data.get("schema") == rp.MANIFEST_SCHEMA and data.get("item"):
            rows.append({"file": path.name, "item": data["item"], "environment_sha256": data.get("environment_sha"),
                         "gaps": len(data.get("gaps") or []), "files": len(data.get("files") or []),
                         "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return rows


def _scan_notebooks(folder):
    rows = []
    if not folder:
        return rows
    folder = Path(folder)
    if not folder.is_dir():
        raise GraphError(f"notebooks folder not found: {folder}")
    for path in sorted(folder.rglob("*.ipynb"))[:MAX_FILES]:
        if ".ipynb_checkpoints" in path.parts:
            continue
        data = reg._read_json(path)
        meta = ((data.get("metadata") or {}).get(nbk.AICA_KEY) or {}) if isinstance(data, dict) else {}
        report = ng.check_notebook(path)
        rows.append({"file": path.name, "item": meta.get("item"), "verdict": report["verdict"],
                     "cells": report["cells"], "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return rows


def build_graph(registry, ledger=None, manifests=None, notebooks=None, base_dir=None, now=None):
    """The graph dict (nothing is written). Raises ``GraphError`` when the registry does not verify."""
    base_dir = Path(base_dir or Path.cwd())
    entries, problems = reg.read_registry(registry)
    if problems:
        raise GraphError("the registry does not verify, no graph was built: " + "; ".join(problems[:3]))
    items = reg.current_items(entries)
    lineage = lin.build_lineage(registry, ledger, base_dir)
    if lineage["ledger_problems"]:
        raise GraphError("the ledger does not verify, no graph was built: " + "; ".join(lineage["ledger_problems"][:3]))
    dropped, nodes, edges = [], {}, []
    for node_id, info in lineage["nodes"].items():
        if info["kind"] == "data":
            nodes[node_id] = _node(node_id, "data", info.get("name"), {"manifest_sha256": info["manifest_sha256"]},
                                   [], dropped)
            continue
        item = items[node_id]
        facts = {k: item["facts"].get(k) for k in KIND_FIELDS[item["kind"]] if item["facts"].get(k) is not None}
        facts["notes"] = len(item["notes"])
        facts["registered_seq"] = item["history"][0]["seq"]
        facts["updated_seq"] = item["updated_seq"]
        facts["path"] = item["path"]
        if info.get("ledger"):
            facts["ledger_state"] = info["ledger"]["state"]
            facts["public_scores"] = info["ledger"]["public_scores"]
        nodes[node_id] = _node(node_id, item["kind"], lin._name(item), facts, item["tags"], dropped,
                               environment_sha256=item.get("environment_sha"))
    for e in lineage["edges"]:
        edges.append({"from": e["from"], "to": e["to"], "relation": e["relation"], "stale": bool(e["stale"])})
    for row in _scan_manifests(manifests, base_dir):
        if row["item"] not in nodes:
            dropped.append({"where": f"manifest {row['file']}", "reason": "its item is not in the registry"})
            continue
        node_id = f"manifest-{row['file_sha256'][:12]}"
        nodes[node_id] = _node(node_id, "manifest", row["file"], {k: row[k] for k in ("environment_sha256", "gaps",
                                                                                      "files", "file_sha256")}, [],
                               dropped)
        edges.append({"from": node_id, "to": row["item"], "relation": "documents", "stale": False})
    for row in _scan_notebooks(notebooks):
        if row["item"] not in nodes:
            dropped.append({"where": f"notebook {row['file']}", "reason": "not made by this tool for a registered item"})
            continue
        node_id = f"notebook-{row['file_sha256'][:12]}"
        nodes[node_id] = _node(node_id, "notebook", row["file"], {k: row[k] for k in ("verdict", "cells", "file_sha256")},
                               [], dropped)
        edges.append({"from": node_id, "to": row["item"], "relation": "describes", "stale": False})
    edges = sorted(edges, key=lambda e: (e["from"], e["to"], e["relation"]))
    ordered = [nodes[k] for k in sorted(nodes)]
    body = {"nodes": ordered, "edges": edges}
    counts = {}
    for n in ordered:
        counts[n["kind"]] = counts.get(n["kind"], 0) + 1
    return {"schema": GRAPH_SCHEMA, "phase": PHASE_16_1,
            "created_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
            "graph_sha256": _canonical(body), "counts": counts, "nodes": ordered, "edges": edges,
            "unresolved": lineage["unresolved"], "dropped": dropped}


def check_graph(graph):
    """Problems of a graph dict (empty list = consistent). Never raises on a bad graph."""
    problems = []
    if not isinstance(graph, dict) or graph.get("schema") != GRAPH_SCHEMA:
        return [f"not a knowledge graph ({GRAPH_SCHEMA})"]
    nodes, edges = graph.get("nodes"), graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return ["nodes and edges must be lists"]
    ids = [n.get("id") for n in nodes if isinstance(n, dict)]
    if len(ids) != len(nodes):
        problems.append("a node is not an object")
    if len(set(ids)) != len(ids):
        problems.append("duplicate node ids")
    known = set(ids)
    for e in edges:
        if not isinstance(e, dict) or e.get("from") not in known or e.get("to") not in known:
            problems.append(f"edge {e.get('from') if isinstance(e, dict) else '?'} -> "
                            f"{e.get('to') if isinstance(e, dict) else '?'} points at a node that does not exist")
    if _canonical({"nodes": nodes, "edges": edges}) != graph.get("graph_sha256"):
        problems.append("graph_sha256 does not match the nodes and edges (the file was edited)")
    for n in nodes:
        text = json.dumps(n, ensure_ascii=False)
        if isinstance(n, dict) and (SECRET.search(text) or ABSOLUTE.search(text)):
            problems.append(f"node {n.get('id')} holds a secret or an absolute path")
    return problems[:50]


def render_graphml(graph):
    """GraphML text (ASCII, LF). Attributes are kept as one JSON string per node."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
             '  <key id="kind" for="node" attr.name="kind" attr.type="string"/>',
             '  <key id="title" for="node" attr.name="title" attr.type="string"/>',
             '  <key id="tags" for="node" attr.name="tags" attr.type="string"/>',
             '  <key id="attrs" for="node" attr.name="attrs" attr.type="string"/>',
             '  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>',
             '  <key id="stale" for="edge" attr.name="stale" attr.type="boolean"/>',
             '  <graph id="aica" edgedefault="directed">']
    for n in graph["nodes"]:
        lines.append(f"    <node id={quoteattr(n['id'])}>")
        lines.append(f"      <data key=\"kind\">{escape(n['kind'])}</data>")
        lines.append(f"      <data key=\"title\">{escape(str(n['title']))}</data>")
        lines.append(f"      <data key=\"tags\">{escape(','.join(n['tags']))}</data>")
        lines.append(f"      <data key=\"attrs\">{escape(json.dumps(n['attrs'], sort_keys=True))}</data>")
        lines.append("    </node>")
    for number, e in enumerate(graph["edges"], 1):
        lines.append(f"    <edge id=\"e{number}\" source={quoteattr(e['from'])} target={quoteattr(e['to'])}>")
        lines.append(f"      <data key=\"relation\">{escape(e['relation'])}</data>")
        lines.append(f"      <data key=\"stale\">{'true' if e['stale'] else 'false'}</data>")
        lines.append("    </edge>")
    lines += ["  </graph>", "</graphml>"]
    return "\n".join(lines) + "\n"


def write_graph(graph, output_dir):
    """Write ``graph.json`` and ``graph.graphml`` into a new or empty folder (ASCII, LF)."""
    problems = check_graph(graph)
    if problems:
        raise GraphError("the graph is not consistent, nothing was written: " + problems[0])
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise GraphError(f"output folder must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(graph, indent=2, ensure_ascii=True) + "\n"
    (out / GRAPH_FILE).write_bytes(text.encode("ascii"))
    (out / GRAPHML_FILE).write_bytes(render_graphml(graph).encode("ascii"))
    return {"folder": str(out), "files": [GRAPH_FILE, GRAPHML_FILE], "graph_sha256": graph["graph_sha256"]}


def read_graph(folder):
    """The graph written by ``write_graph``. Raises ``GraphError`` when it is missing or does not verify."""
    path = Path(folder) / GRAPH_FILE
    data = reg._read_json(path)
    if data is None:
        raise GraphError(f"{path}: cannot read the graph")
    problems = check_graph(data)
    if problems:
        raise GraphError(f"{path}: {problems[0]}")
    return data


def neighbours(graph, node_id):
    """``{in: [...], out: [...]}`` edges around one node."""
    if node_id not in {n["id"] for n in graph["nodes"]}:
        raise GraphError(f"no node {node_id!r} in the graph")
    return {"in": [e for e in graph["edges"] if e["to"] == node_id], "out": [e for e in graph["edges"] if e["from"] == node_id]}
