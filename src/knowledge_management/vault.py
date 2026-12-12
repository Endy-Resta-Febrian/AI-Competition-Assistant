"""Obsidian vault writer (Stage 16, Phase 16.2).

Writes a knowledge graph (Phase 16.1) as a folder of Markdown notes that
Obsidian opens as a vault: one note per node with YAML frontmatter, tags and
``[[wikilinks]]`` to its parents and children, plus ``Index.md`` and one
note per tag. Plain files only: Obsidian does not have to be installed,
nothing is run, no network, no AI model.

Layout::

    Index.md                       counts, and every node by kind
    Runs/ Predictions/ Submissions/ Data/ Manifests/ Notebooks/   <id>.md
    Tags/<tag>.md                  the nodes that carry the tag
    .aica-vault.json               what was written and its SHA-256 (hidden)

Every note keeps what the tool writes between ``<!-- aica:begin -->`` and
``<!-- aica:end -->`` and leaves a ``## My notes`` section below the block
for your own text; Phase 16.3 rewrites only the block. The vault is written
into a new or empty folder, never over an existing one. Private text stays
out: the graph carries no note text, and every note is scanned for secrets
and absolute paths before anything is written.
"""

import hashlib
import json
import re
from pathlib import Path

from src.knowledge_management import graph as kg

PHASE_16_2 = "16.2"
VAULT_SCHEMA = "aica-vault/1"
VAULT_FILE = ".aica-vault.json"
BEGIN, END = "<!-- aica:begin -->", "<!-- aica:end -->"
MY_NOTES = "## My notes"
KIND_DIRS = {"run": "Runs", "prediction": "Predictions", "submission": "Submissions", "data": "Data",
             "manifest": "Manifests", "notebook": "Notebooks"}
KIND_LABEL = {"run": "Run", "prediction": "Prediction", "submission": "Submission", "data": "Data manifest",
              "manifest": "Reproducibility manifest", "notebook": "Notebook"}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,80}$")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")
MAX_VALUE = 200


class VaultError(kg.GraphError):
    """The vault cannot be written or read."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _text(value, limit=MAX_VALUE):
    """One safe line of text: no newlines, no markdown link or table characters."""
    text = re.sub(r"\s+", " ", str(value)).strip()
    text = re.sub(r"[|\[\]#^<>`]", " ", text)
    text = re.sub(r" {2,}", " ", text).strip()
    return text[:limit]


def _yaml(value):
    return json.dumps(value, ensure_ascii=True)


def note_path(node):
    return f"{KIND_DIRS[node['kind']]}/{node['id']}.md"


def _link(node):
    return f"[[{node['id']}|{_text(node['title'], 80) or node['id']}]]"


def _scalar(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (dict, list)):
        return "`" + _text(json.dumps(value, sort_keys=True, ensure_ascii=True), MAX_VALUE) + "`"
    return _text(value) if value is not None else "-"


def render_note(node, parents, children, graph_sha):
    """The Markdown text of one node. ``parents`` and ``children`` are lists of ``(edge, other_node)``."""
    tags = ["aica/" + node["kind"]] + [t for t in node["tags"] if TAG_RE.match(t)]
    front = ["---", f"id: {_yaml(node['id'])}", f"kind: {_yaml(node['kind'])}", f"title: {_yaml(_text(node['title']))}",
             f"aliases: [{_yaml(_text(node['title']))}]", "tags:"] + [f"  - {_yaml(t)}" for t in tags]
    status = node["attrs"].get("status") or node["attrs"].get("validation") or node["attrs"].get("verdict")
    if status:
        front.append(f"status: {_yaml(_text(status))}")
    front += [f"aica_graph: {_yaml(graph_sha[:16])}", "aica_generated: true", "---"]
    body = [BEGIN, f"# {_text(node['title']) or node['id']}", "",
            f"{KIND_LABEL[node['kind']]} `{node['id']}`", ""]
    facts = [(k, v) for k, v in sorted(node["attrs"].items()) if v is not None and k not in ("public_scores",)]
    if facts:
        body += ["| Fact | Value |", "|---|---|"] + [f"| {_text(k, 60)} | {_scalar(v)} |" for k, v in facts] + [""]
    scores = node["attrs"].get("public_scores") or []
    if scores:
        body += ["Public scores (what you reported): " + ", ".join(
            f"{_scalar(s.get('score'))} {_text(s.get('metric') or '')}".strip() for s in scores), ""]
    if parents:
        body += ["## Comes from", ""] + [f"- {e['relation']}: {_link(other)}" + (" (stale link)" if e["stale"] else "")
                                         for e, other in parents] + [""]
    if children:
        body += ["## Leads to", ""] + [f"- {e['relation']}: {_link(other)}" + (" (stale link)" if e["stale"] else "")
                                       for e, other in children] + [""]
    body.append(END)
    return "\n".join(front) + "\n\n" + "\n".join(body) + "\n\n" + MY_NOTES + "\n\n"


def render_index(graph):
    by_kind = {}
    for node in graph["nodes"]:
        by_kind.setdefault(node["kind"], []).append(node)
    lines = ["---", 'title: "Index"', "tags:", '  - "aica/index"', "aica_generated: true", "---", "", BEGIN,
             "# Experiment knowledge base", "",
             f"Made from the Stage 15 records (graph `{graph['graph_sha256'][:16]}`): "
             + ", ".join(f"{len(v)} {KIND_LABEL[k].lower()}(s)" for k, v in sorted(by_kind.items())) + ".", ""]
    for kind in KIND_DIRS:
        if kind in by_kind:
            lines += [f"## {KIND_DIRS[kind]}", ""] + [f"- {_link(n)}" for n in by_kind[kind]] + [""]
    tags = sorted({t for n in graph["nodes"] for t in n["tags"] if TAG_RE.match(t)})
    if tags:
        lines += ["## Tags", ""] + [f"- [[tag-{t}|{t}]]" for t in tags] + [""]
    lines += [END, "", MY_NOTES, "", ""]
    return "\n".join(lines)


def render_tag(tag, nodes):
    lines = ["---", f"title: {_yaml('tag ' + tag)}", "tags:", '  - "aica/tag"', "aica_generated: true", "---", "", BEGIN,
             f"# Tag {tag}", ""] + [f"- {_link(n)} ({n['kind']})" for n in nodes] + ["", END, "", MY_NOTES, "", ""]
    return "\n".join(lines)


def plan_vault(graph):
    """``{relative path: text}`` for the whole vault. Raises ``VaultError`` for a bad graph or unsafe text."""
    problems = kg.check_graph(graph)
    if problems:
        raise VaultError("the graph does not verify, no vault was written: " + problems[0])
    nodes = {n["id"]: n for n in graph["nodes"]}
    for node in nodes.values():
        if not ID_RE.match(node["id"]) or node["kind"] not in KIND_DIRS:
            raise VaultError(f"node {node['id']!r} has an id or kind that cannot be a note")
    files = {"Index.md": render_index(graph)}
    for node_id, node in nodes.items():
        parents = [(e, nodes[e["from"]]) for e in graph["edges"] if e["to"] == node_id]
        children = [(e, nodes[e["to"]]) for e in graph["edges"] if e["from"] == node_id]
        files[note_path(node)] = render_note(node, parents, children, graph["graph_sha256"])
    by_tag = {}
    for node in graph["nodes"]:
        for tag in node["tags"]:
            if TAG_RE.match(tag):
                by_tag.setdefault(tag, []).append(node)
    for tag, members in sorted(by_tag.items()):
        files[f"Tags/tag-{tag}.md"] = render_tag(tag, members)
    for path, text in files.items():
        if kg.SECRET.search(text) or kg.ABSOLUTE.search(text):
            raise VaultError(f"{path} would hold a secret or an absolute path; nothing was written")
        text.encode("ascii")
    return files


def write_vault(graph, output_dir):
    """Write the vault into a new or empty folder (ASCII, LF). Returns ``{folder, notes, graph_sha256}``."""
    files = plan_vault(graph)
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise VaultError(f"output folder must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for rel, text in sorted(files.items()):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("ascii")
        target.write_bytes(data)
        rows[rel] = _sha(data)
    manifest = {"schema": VAULT_SCHEMA, "phase": PHASE_16_2, "graph_sha256": graph["graph_sha256"], "files": rows}
    (out / VAULT_FILE).write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii"))
    return {"folder": str(out), "notes": len(files), "graph_sha256": graph["graph_sha256"]}


def verify_vault(folder):
    """Compare a vault with what was written. Returns ``{ok, missing, edited, extra, graph_sha256}``; edited notes
    are reported, not errors by themselves (``## My notes`` is yours)."""
    folder = Path(folder)
    path = folder / VAULT_FILE
    try:
        manifest = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise VaultError(f"{path}: cannot read the vault record: {type(error).__name__}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != VAULT_SCHEMA or not isinstance(manifest.get("files"), dict):
        raise VaultError(f"{path} is not a vault record ({VAULT_SCHEMA})")
    missing, edited = [], []
    for rel, sha in sorted(manifest["files"].items()):
        target = folder / rel
        if not target.is_file():
            missing.append(rel)
        elif _sha(target.read_bytes()) != sha:
            edited.append(rel)
    known = set(manifest["files"]) | {VAULT_FILE}
    extra = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                   if p.is_file() and p.relative_to(folder).as_posix() not in known
                   and not p.relative_to(folder).as_posix().startswith(".obsidian/"))
    return {"ok": not missing, "missing": missing, "edited": edited, "extra": extra,
            "graph_sha256": manifest.get("graph_sha256")}


def block_of(text):
    """The tool-written block of a note (between the markers), or ``None``."""
    start, end = text.find(BEGIN), text.find(END)
    if start < 0 or end < start:
        return None
    return text[start:end + len(END)]
