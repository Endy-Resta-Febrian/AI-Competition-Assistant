"""Notebook validation and guard (Stage 15, Phase 15.4).

Checks a notebook file (one made by Phase 15.3 or any ``.ipynb``) WITHOUT
running it: the file is parsed as JSON and its cells are read as text and,
for code cells, as a syntax tree. Nothing is executed, imported or started.

Checks: structure (nbformat 4, cell types, unique ids, size), secrets
(token and key shapes; the value is never printed), absolute paths and user
names, access to test labels (names and strings in code cells), cells that
write files, start programs or use the network, and outputs (a notebook that
was run carries data and paths in its outputs). A notebook made by this
tool is held to the strict rules (a write or network cell is a FAIL); any
other notebook gets a warning for those.

``UNKNOWN is never permission``: a notebook that cannot be read, or has no
cells, is a FAIL, not a pass.
"""

import ast
import json
import os
import re
from pathlib import Path

from src.experiment_management import notebooks as nbk

GUARD_SCHEMA = "aica-notebook-guard/1"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL = "PASS", "PASS_WITH_WARNINGS", "FAIL"
MAX_BYTES = 8 * 1024 * 1024
MAX_CELLS = 2000

SECRET_PATTERNS = (
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}")),
    ("OpenAI/Anthropic style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("bearer token", re.compile(r"[Bb]earer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("assigned secret", re.compile(r"""(?i)\b(?:api[_-]?key|secret|passwd|password|token|kaggle_key)\b\s*[:=]\s*['"][^'"\s]{8,}['"]""")),
    ("Kaggle credentials", re.compile(r'"username"\s*:\s*"[^"]+"\s*,\s*"key"\s*:\s*"[0-9a-f]{20,}"')),
)
ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|(?<![\w.:/-])/(?:home|Users|mnt|root|tmp|var|etc|opt)/|(?<![\w\\.])\\{2,4}[A-Za-z0-9_.-]+\\{1,2}[A-Za-z0-9_$.-]+")
LABEL_NAME = re.compile(r"(?i)(?:^|[^a-z])(?:y_true|y_test|test_?labels?|test_?y|test_?targets?|ground_?truth|solution|answers?)(?:[^a-z]|$)")
LABEL_FILE = re.compile(r"(?i)(?:test[_-]?labels?|solution|answers?|ground[_-]?truth)[^/\\]*\.(?:csv|json|parquet|txt|npy)")
RISKY_CALLS = {
    "write_text": "writes a file", "write_bytes": "writes a file", "to_csv": "writes a file", "to_json": "writes a file",
    "to_parquet": "writes a file", "to_pickle": "writes a file", "savefig": "writes a file", "save": "writes a file",
    "remove": "deletes a file", "unlink": "deletes a file", "rmtree": "deletes files", "rmdir": "deletes a folder",
    "system": "starts a program", "popen": "starts a program", "run": "starts a program",
    "check_output": "starts a program", "check_call": "starts a program", "urlopen": "uses the network",
    "urlretrieve": "uses the network", "get": None, "post": None,
}
RISKY_MODULES = {"subprocess": "starts a program", "requests": "uses the network", "urllib": "uses the network",
                 "socket": "uses the network", "http": "uses the network", "ftplib": "uses the network",
                 "smtplib": "uses the network", "shutil": "changes files", "paramiko": "uses the network"}
WRITE_MODES = re.compile(r"[wax+]")


def _finding(check, severity, cell, detail):
    return {"check": check, "severity": severity, "cell": cell, "detail": detail}


def _source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source) if isinstance(source, str) else None


def _output_text(cell):
    texts = []
    for output in cell.get("outputs") or []:
        if not isinstance(output, dict):
            continue
        for key in ("text", "evalue", "traceback"):
            value = output.get(key)
            texts.append("".join(value) if isinstance(value, list) else str(value or ""))
        data = output.get("data")
        if isinstance(data, dict):
            for mime, value in data.items():
                if mime.startswith("text/") or mime == "application/json":
                    texts.append("".join(value) if isinstance(value, list) else json.dumps(value))
    return "\n".join(texts)


def _scan_text(text, where, findings, label_rules=False):
    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(_finding("secret", FAIL, where, f"looks like a {name} (the value is not shown)"))
    if ABSOLUTE_PATH.search(text):
        findings.append(_finding("absolute_path", FAIL, where, "contains an absolute path (use paths relative to the "
                                                               "notebook; absolute paths reveal user and machine names)"))


def _code_findings(source, where, strict, findings):
    cleaned = []
    for number, line in enumerate(source.split("\n"), 1):
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            severity = FAIL if strict else WARN
            findings.append(_finding("magic", severity, where, f"line {number}: shell or magic command "
                                                                f"`{stripped.split()[0] if stripped.split() else stripped}`"))
            cleaned.append("pass")
        else:
            cleaned.append(line)
    if LABEL_FILE.search(source):
        findings.append(_finding("test_labels", FAIL, where, "names a label, solution or answer file"))
    try:
        tree = ast.parse("\n".join(cleaned))
    except SyntaxError as error:
        findings.append(_finding("syntax", WARN, where, f"the cell does not parse: line {error.lineno}"))
        if LABEL_NAME.search(source):
            findings.append(_finding("test_labels", FAIL, where, "mentions test labels (could not parse to be sure)"))
        return
    severity = FAIL if strict else WARN
    reported = set()
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.append(node.value)
        for name in names:
            if len(name) < 80 and LABEL_NAME.search(name) and ("label", name) not in reported:
                reported.add(("label", name))
                findings.append(_finding("test_labels", FAIL, where, f"uses `{name[:40]}`: test labels must never be "
                                                                     "read or used in a notebook"))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                root = module.split(".")[0]
                if root in RISKY_MODULES and ("module", root) not in reported:
                    reported.add(("module", root))
                    findings.append(_finding("risky_cell", severity, where, f"imports `{root}`: {RISKY_MODULES[root]}"))
        if isinstance(node, ast.Call):
            func = node.func
            attr = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if attr == "open" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                    and isinstance(node.args[1].value, str) and WRITE_MODES.search(node.args[1].value):
                findings.append(_finding("risky_cell", severity, where, "opens a file for writing"))
            elif attr in RISKY_CALLS and RISKY_CALLS[attr] and ("call", attr) not in reported:
                reported.add(("call", attr))
                findings.append(_finding("risky_cell", severity, where, f"calls `{attr}`: {RISKY_CALLS[attr]}"))
            elif attr in ("exec", "eval", "compile", "__import__") and isinstance(func, ast.Name):
                findings.append(_finding("risky_cell", WARN, where, f"calls `{attr}`: runs code built at run time"))
            if attr == "fit" and re.search(r"(?i)test", ast.unparse(node)):
                findings.append(_finding("test_labels", FAIL, where, "a `fit` call involves test data: never train on "
                                                                     "the test split"))


def check_notebook(path):
    """Check one notebook file. Nothing is run. Returns the report dict."""
    path = Path(path)
    findings = []
    report = {"schema": GUARD_SCHEMA, "phase": "15.4", "file": path.name, "generated_by_aica": False,
              "cells": 0, "findings": findings}
    try:
        size = path.stat().st_size
        if size > MAX_BYTES:
            findings.append(_finding("structure", FAIL, None, f"the file is {size} bytes (limit {MAX_BYTES})"))
            return _finish(report)
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as error:
        findings.append(_finding("structure", FAIL, None, f"cannot read the notebook as JSON: {type(error).__name__}"))
        return _finish(report)
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        findings.append(_finding("structure", FAIL, None, "not a notebook: there is no `cells` list"))
        return _finish(report)
    if data.get("nbformat") != 4:
        findings.append(_finding("structure", FAIL, None, f"nbformat {data.get('nbformat')!r} is not supported (need 4)"))
    cells = data["cells"]
    report["cells"] = len(cells)
    if not cells:
        findings.append(_finding("structure", FAIL, None, "the notebook has no cells"))
    if len(cells) > MAX_CELLS:
        findings.append(_finding("structure", FAIL, None, f"{len(cells)} cells (limit {MAX_CELLS})"))
        return _finish(report)
    meta = (data.get("metadata") or {}).get(nbk.AICA_KEY)
    strict = isinstance(meta, dict) and meta.get("schema") == nbk.AICA_SCHEMA
    report["generated_by_aica"] = strict
    if strict and meta.get("executed") is not False:
        findings.append(_finding("structure", FAIL, None, "marked as generated but not recorded as unexecuted"))
    _scan_text(json.dumps(data.get("metadata") or {}), "metadata", findings)
    seen = set()
    for index, cell in enumerate(cells):
        where = index
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("markdown", "code", "raw"):
            findings.append(_finding("structure", FAIL, where, "unknown cell type"))
            continue
        text = _source(cell)
        if text is None:
            findings.append(_finding("structure", FAIL, where, "the cell source is not text"))
            continue
        cell_id = cell.get("id")
        if cell_id is not None:
            if cell_id in seen:
                findings.append(_finding("structure", FAIL, where, "duplicate cell id"))
            seen.add(cell_id)
        _scan_text(text, where, findings)
        if cell["cell_type"] == "code":
            _code_findings(text, where, strict, findings)
            if cell.get("outputs") or cell.get("execution_count") is not None:
                findings.append(_finding("outputs", FAIL if strict else WARN, where,
                                         "the cell has outputs or an execution count: outputs can hold data, paths and "
                                         "secrets (clear them before sharing)"))
                _scan_text(_output_text(cell), where, findings)
    return _finish(report)


def _finish(report):
    severities = {f["severity"] for f in report["findings"]}
    report["verdict"] = VERDICT_FAIL if FAIL in severities else VERDICT_WARN if WARN in severities else VERDICT_PASS
    report["counts"] = {s: sum(1 for f in report["findings"] if f["severity"] == s) for s in (FAIL, WARN)}
    return report


def write_guard_report(report, path):
    """Write the report to a NEW file (ASCII JSON, LF). Returns the path."""
    path = Path(path)
    if path.exists():
        raise nbk.NotebookError(f"report file exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes((json.dumps(report, indent=2, ensure_ascii=True) + "\n").encode("ascii"))
    os.replace(tmp, path)
    return str(path)


def check_notebook_dict(notebook, name="notebook"):
    """Check an in-memory notebook (used before a file is written). Returns the report."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.ipynb"
        path.write_bytes(json.dumps(notebook, ensure_ascii=True).encode("ascii"))
        report = check_notebook(path)
    report["file"] = name
    return report
