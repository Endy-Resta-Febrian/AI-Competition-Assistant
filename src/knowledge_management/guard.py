"""Vault guard (Stage 16, Phase 16.4).

Checks an Obsidian vault (Phase 16.2, synced by Phase 16.3) WITHOUT changing
it. Every Markdown file is read as text, also your own notes and files you
added; nothing is run, opened in Obsidian or sent anywhere.

Checks:

* secrets (token and key shapes) and absolute paths, with the patterns of the
  Stage 15 notebook guard; a found value is never printed or saved, only the
  file, the line and the kind
* test labels: names of label, solution or answer files anywhere, and
  test-label names inside fenced code blocks
* links: every ``[[wikilink]]`` and ``![[embed]]`` must point at a file in the
  vault; a broken link in the tool's region is a FAIL, in your text a WARN.
  Two notes with the same name make a link ambiguous (WARN)
* orphans: notes that no other note links to (WARN)
* structure: the vault record, recorded notes that are missing, managed
  regions you edited (sync skips them), files that are not UTF-8, leftover
  temporary files, and a vault older than a given graph

``UNKNOWN is never permission``: a vault that cannot be read is a FAIL.
Verdicts: ``PASS``, ``PASS_WITH_WARNINGS``, ``FAIL``.
"""

import json
import re
from pathlib import Path, PurePosixPath

from src.experiment_management import notebook_guard as ng
from src.knowledge_management import graph as kg
from src.knowledge_management import notes as kn
from src.knowledge_management import vault as kv

PHASE_16_4 = "16.4"
GUARD_SCHEMA = "aica-vault-guard/1"
PASS, WARN, FAIL = ng.PASS, ng.WARN, ng.FAIL
VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL = ng.VERDICT_PASS, ng.VERDICT_WARN, ng.VERDICT_FAIL
MAX_BYTES = 2 * 1024 * 1024
MAX_PER_CHECK = 20
SKIP_DIRS = (".obsidian", ".trash", ".git")
WIKILINK = re.compile(r"(!?)\[\[([^\[\]\n]*)\]\]")
MDLINK = re.compile(r"(?<!!)\[[^\[\]\n]*\]\(([^()\s]+\.md)(?:#[^()\s]*)?\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def _finding(check, severity, path, detail, line=None, region=None):
    return {"check": check, "severity": severity, "path": path, "line": line, "region": region, "detail": detail}


def _line_of(text, index):
    return text.count("\n", 0, index) + 1


def _clean_name(value):
    return kv._text(value, 80) or "(empty)"


def _files(folder):
    """Relative POSIX paths of every file in the vault, without Obsidian's own folders."""
    rows = []
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if path.is_file() and rel.split("/")[0] not in SKIP_DIRS:
            rows.append(rel)
    return rows


def _code_lines(text):
    """Line numbers (from 1) that lie inside fenced code blocks."""
    inside, lines = False, set()
    for number, line in enumerate(text.split("\n"), 1):
        if FENCE.match(line):
            inside = not inside
            continue
        if inside:
            lines.add(number)
    return lines


def _scan_content(text, rel, region, offset, findings):
    """Secrets, absolute paths and test labels in one region; ``offset`` is the first line of the region."""
    seen = {}

    def add(check, line, detail):
        key = (check, rel, region)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= MAX_PER_CHECK:
            findings.append(_finding(check, FAIL if check != "test_label_name" else WARN, rel, detail, line, region))

    for name, pattern in ng.SECRET_PATTERNS:
        for match in pattern.finditer(text):
            add("secret", offset + _line_of(text, match.start()) - 1, f"looks like a {name} (the value is not shown)")
    for match in ng.ABSOLUTE_PATH.finditer(text):
        add("absolute_path", offset + _line_of(text, match.start()) - 1,
            "contains an absolute path (it reveals user and machine names; use a path relative to the repository)")
    for match in ng.LABEL_FILE.finditer(text):
        add("test_labels", offset + _line_of(text, match.start()) - 1,
            "names a label, solution or answer file (test labels must never be used)")
    code = _code_lines(text)
    for number, line in enumerate(text.split("\n"), 1):
        if number in code and ng.LABEL_NAME.search(line):
            add("test_label_name", offset + number - 1, "code mentions test labels; make sure they are never used")


def _link_target(raw):
    """``(name, is_note)`` of a wikilink body (``Runs/x.md#Heading|alias`` gives ``("x", True)``), or ``None``."""
    target = raw.split("|", 1)[0].split("#", 1)[0].split("^", 1)[0].strip()
    if not target:
        return None
    name = PurePosixPath(target.replace("\\", "/")).name
    if name.lower().endswith(".md"):
        return name[:-3], True
    if "." in name and not name.endswith("."):
        return name, False
    return name, True


def check_vault(folder, graph=None):
    """Check the vault in ``folder``; reads only. Returns the guard report (see module docs)."""
    folder = Path(folder)
    findings = []
    report = {"schema": GUARD_SCHEMA, "phase": PHASE_16_4, "notes": 0, "links": 0, "graph_sha256": None,
              "stale": None, "findings": findings}
    if not folder.is_dir():
        findings.append(_finding("vault", FAIL, ".", "the vault folder does not exist or cannot be read"))
        return _finish(report)
    try:
        record = kn.read_record(folder)
        report["graph_sha256"] = record.get("graph_sha256")
    except kv.VaultError as error:
        record = None
        findings.append(_finding("record", FAIL, kv.VAULT_FILE, "the vault record cannot be used: "
                                 + _clean_name(str(error).replace(str(folder), "<vault>"))))
    if graph is not None:
        problems = kg.check_graph(graph)
        if problems:
            findings.append(_finding("graph", FAIL, ".", "the graph does not verify: " + _clean_name(problems[0])))
        elif record is not None:
            report["stale"] = record.get("graph_sha256") != graph.get("graph_sha256")
            if report["stale"]:
                findings.append(_finding("stale", WARN, kv.VAULT_FILE, "the vault is older than the graph; run sync"))
    files = _files(folder)
    managed = set(record["files"]) if record else set()
    retired = set(record.get("retired", [])) if record else set()
    for rel in sorted(managed):
        if rel not in files:
            findings.append(_finding("missing", WARN, rel, "a recorded note is missing (sync writes it again)"))
    for rel in files:
        if rel.endswith(".aica-tmp"):
            findings.append(_finding("temporary", WARN, rel, "a temporary file of a sync that stopped; you may delete it"))
    names = {}
    for rel in files:
        stem = PurePosixPath(rel).name
        key = (stem[:-3] if stem.lower().endswith(".md") else stem).lower()
        names.setdefault(key, []).append(rel)
    notes = [rel for rel in files if rel.lower().endswith(".md")]
    report["notes"] = len(notes)
    for key, paths in sorted(names.items()):
        md = [p for p in paths if p.lower().endswith(".md")]
        if len(md) > 1:
            findings.append(_finding("ambiguous", WARN, md[0], f"{len(md)} notes have this name, so links to it are "
                                                              "ambiguous: " + ", ".join(md)))
    inbound = {rel: set() for rel in notes}
    for rel in notes:
        target = folder / rel
        if target.stat().st_size > MAX_BYTES:
            findings.append(_finding("size", WARN, rel, f"larger than {MAX_BYTES // (1024 * 1024)} MB; not checked"))
            continue
        try:
            text, _ = kn._decode(target.read_bytes())
        except (UnicodeDecodeError, ValueError) as error:
            reason = "not UTF-8" if isinstance(error, UnicodeDecodeError) else str(error)
            findings.append(_finding("encoding", FAIL, rel, f"cannot be read as text ({reason}); not checked"))
            continue
        regions = [("yours", text, 1)]
        if rel in managed:
            head, mine = kn.split_note(text)
            if head is None:
                findings.append(_finding("managed", WARN, rel, f"{mine}; sync will not touch this note"))
            else:
                regions = [("tool", head, 1), ("yours", mine, _line_of(head, len(head)))]
                if not kn._managed_ok(record, rel, head) and rel not in retired:
                    findings.append(_finding("managed", WARN, rel, "the tool's region (above '## My notes') was edited; "
                                                                   "sync skips this note until it is fixed or reset"))
        for region, part, offset in regions:
            _scan_content(part, rel, region, offset, findings)
            broken = 0
            for match in WIKILINK.finditer(part):
                parsed = _link_target(match.group(2))
                if parsed is None:
                    continue
                report["links"] += 1
                name, is_note = parsed
                hits = [h for h in names.get(name.lower(), [])
                        if h.lower().endswith(".md") or (not is_note and PurePosixPath(h).name.lower() == name.lower())]
                if not hits:
                    broken += 1
                    if broken <= MAX_PER_CHECK:
                        severity = FAIL if region == "tool" else WARN
                        kind = "embed" if match.group(1) else "link"
                        findings.append(_finding("broken_link", severity, rel, f"{kind} to a missing file: "
                                                 f"{_clean_name(name)}", offset + _line_of(part, match.start()) - 1, region))
                    continue
                for hit in hits:
                    if hit != rel and hit in inbound:
                        inbound[hit].add(rel)
            for match in MDLINK.finditer(part):
                link = match.group(1)
                if "://" in link:
                    continue
                report["links"] += 1
                resolved = (PurePosixPath(rel).parent / link.replace("%20", " ")).as_posix()
                parts = []
                for piece in resolved.split("/"):
                    if piece == "..":
                        if parts:
                            parts.pop()
                    elif piece not in ("", "."):
                        parts.append(piece)
                resolved = "/".join(parts)
                if resolved in inbound:
                    if resolved != rel:
                        inbound[resolved].add(rel)
                else:
                    findings.append(_finding("broken_link", FAIL if region == "tool" else WARN, rel,
                                             f"link to a missing note: {_clean_name(link)}",
                                             offset + _line_of(part, match.start()) - 1, region))
    for rel in notes:
        if rel == "Index.md" or inbound.get(rel) or rel in retired:
            continue
        findings.append(_finding("orphan", WARN, rel, "no other note links to this note"))
    return _finish(report)


def _finish(report):
    findings = report["findings"]
    findings.sort(key=lambda f: ({FAIL: 0, WARN: 1}.get(f["severity"], 2), f["path"], f["line"] or 0, f["check"]))
    report["counts"] = {FAIL: sum(1 for f in findings if f["severity"] == FAIL),
                        WARN: sum(1 for f in findings if f["severity"] == WARN)}
    if report["counts"][FAIL]:
        report["verdict"] = VERDICT_FAIL
    elif report["counts"][WARN]:
        report["verdict"] = VERDICT_WARN
    else:
        report["verdict"] = VERDICT_PASS
    return report


def write_guard_report(report, path, vault=None):
    """Write the report as JSON into a new file outside the vault. It holds paths and line numbers, no note text."""
    path = Path(path)
    if path.exists():
        raise kv.VaultError(f"report file already exists, not overwritten: {path}")
    if vault is not None:
        root = Path(vault).resolve()
        if root in path.resolve().parents:
            raise kv.VaultError("the report must be written outside the vault")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("ascii"))
    return str(path)
