"""Phase 18.7: read-only folder and file access for the chat page.

Everything here only READS. A path must be inside one of the allowed roots
(``config/chat.json`` and ``--root``), after resolving symbolic links, ``..`` and
Windows junctions. Names that usually hold secrets (.env, keys, .git, ...) are
refused. Binary files are never returned. Nothing is written, moved or deleted
and nothing is executed. Standard library only.
"""

import fnmatch
import json
import os

from src.ui.state import UiError

CHAT_SCHEMA = "aica-chat-1"
DEFAULT_DENY = (".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12", "*.kdbx", "id_rsa*", "id_ed25519*",
                ".git", ".ssh", ".aws", "*secret*", "*credential*", "*.token", "*.sqlite-wal")
DEFAULT_LIMITS = {"max_read_bytes": 200000, "max_read_lines": 400, "max_list_entries": 200,
                  "max_find_results": 100, "max_grep_hits": 60, "max_scan_files": 3000,
                  "max_grep_file_bytes": 1000000, "max_depth": 6}
_SKIP_DIRS = {"__pycache__", "node_modules", ".venv", "venv", ".idea", ".vscode"}


def _norm(path):
    return os.path.normcase(os.path.realpath(path))


def _inside(path, root):
    try:
        return os.path.commonpath([_norm(path), _norm(root)]) == _norm(root)
    except ValueError:                      # different drives on Windows
        return False


def load_chat_config(repo_root, extra_roots=(), config_path=None):
    """Read config/chat.json (optional) and return {roots, deny, limits}. Relative roots are relative to the repo."""
    repo_root = os.path.abspath(repo_root)
    path = config_path or os.path.join(repo_root, "config", "chat.json")
    raw = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8-sig") as fh:
                raw = json.load(fh)
        except (OSError, ValueError) as error:
            raise UiError(f"config/chat.json cannot be read ({type(error).__name__})")
        if not isinstance(raw, dict):
            raise UiError("config/chat.json must be a JSON object")
    configured = raw.get("allowed_roots", ["."])
    if not isinstance(configured, list) or not all(isinstance(r, str) and r.strip() for r in configured):
        raise UiError("allowed_roots must be a list of folder names")
    roots = []
    for item in list(configured) + [str(r) for r in extra_roots]:
        full = item if os.path.isabs(os.path.expanduser(item)) else os.path.join(repo_root, item)
        full = os.path.realpath(os.path.expanduser(full))
        if os.path.isdir(full) and full not in roots:
            roots.append(full)
    if not roots:
        raise UiError("no allowed folder exists (check allowed_roots in config/chat.json)")
    deny = tuple(DEFAULT_DENY) + tuple(str(x) for x in raw.get("deny_names", []) if isinstance(x, str))
    limits = dict(DEFAULT_LIMITS)
    for key, value in (raw.get("limits") or {}).items():
        if key in limits and isinstance(value, int) and not isinstance(value, bool) and value > 0:
            limits[key] = value
    agent = raw.get("agent", True)
    run = raw.get("run") if isinstance(raw.get("run"), dict) else {}
    timeout = run.get("timeout_seconds", 3600)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 10 <= timeout <= 86400:
        timeout = 3600
    return {"roots": roots, "deny": deny, "limits": limits, "agent": bool(agent) if isinstance(agent, bool) else True,
            "run": run.get("enabled", True) is not False, "run_timeout": timeout,
            "vision": raw.get("vision") if isinstance(raw.get("vision"), dict) else {},
            "pip_allow": [x for x in raw.get("pip_allow", []) if isinstance(x, str)] if isinstance(raw.get("pip_allow"), list) else [],
            "notebook_dir": raw["notebook_dir"].strip() if isinstance(raw.get("notebook_dir"), str) and raw["notebook_dir"].strip() else None,
            "pin_chars": raw["pin_chars"] if isinstance(raw.get("pin_chars"), int) and not isinstance(raw.get("pin_chars"), bool) and 2000 <= raw["pin_chars"] <= 60000 else None}


class ChatFiles:
    """Read-only view of the allowed roots."""

    def __init__(self, roots, deny=DEFAULT_DENY, limits=None):
        self.roots = [os.path.realpath(r) for r in roots]
        if not self.roots:
            raise UiError("at least one allowed folder is required")
        self.deny = tuple(deny)
        self.limits = dict(DEFAULT_LIMITS, **(limits or {}))

    # ------------------------------------------------------------ path checks
    def _denied(self, name):
        low = name.lower()
        return any(fnmatch.fnmatch(low, pattern.lower()) for pattern in self.deny)

    def root_of(self, real):
        for root in self.roots:
            if _inside(real, root):
                return root
        return None

    def resolve(self, raw, must_exist=True):
        """Return the real path of ``raw`` or raise UiError. Relative names are relative to the first root."""
        text = (raw or "").strip().strip('"').strip("'")
        if not text:
            return self.roots[0]
        if "\x00" in text or len(text) > 4096:
            raise UiError("invalid path")
        expanded = os.path.expanduser(text)
        full = expanded if os.path.isabs(expanded) else os.path.join(self.roots[0], expanded)
        real = os.path.realpath(full)
        root = self.root_of(real)
        if root is None:
            raise UiError("that path is outside the allowed folders (see /roots)")
        rel = os.path.relpath(real, root)
        parts = [] if rel == "." else rel.replace("\\", "/").split("/")
        if any(self._denied(p) for p in parts):
            raise UiError("that name is on the deny list (it may hold secrets)")
        if must_exist and not os.path.exists(real):
            raise UiError("not found")
        return real

    def display(self, real):
        """Path shown to the user: relative to its root when it is the first root, absolute otherwise."""
        root = self.root_of(real)
        if root is None:
            return "?"
        if root == self.roots[0]:
            rel = os.path.relpath(real, root)
            return "." if rel == "." else rel.replace("\\", "/")
        return real

    # ------------------------------------------------------------ operations
    def list_roots(self):
        return [{"root": r, "exists": os.path.isdir(r)} for r in self.roots]

    def list_dir(self, raw=""):
        real = self.resolve(raw)
        if not os.path.isdir(real):
            raise UiError("not a folder (use /read for a file)")
        limit = self.limits["max_list_entries"]
        entries, hidden, total = [], 0, 0
        try:
            names = sorted(os.listdir(real), key=lambda n: (not os.path.isdir(os.path.join(real, n)), n.lower()))
        except OSError as error:
            raise UiError(f"cannot list the folder ({type(error).__name__})")
        for name in names:
            if self._denied(name):
                hidden += 1
                continue
            total += 1
            if len(entries) >= limit:
                continue
            full = os.path.join(real, name)
            isdir = os.path.isdir(full)
            try:
                size = None if isdir else os.path.getsize(full)
            except OSError:
                size = None
            entries.append({"name": name, "type": "dir" if isdir else "file", "size": size, "path": full})
        return {"path": real, "entries": entries, "total": total, "truncated": total > len(entries), "hidden_by_deny_list": hidden}

    pdf_cache = None                      # chat_pdf.VisionCache set by the chat session (text the vision model read from picture pages)

    def _read_pdf(self, real, first_line, last_line):
        from src.ui import chat_pdf
        if first_line < 1:
            raise UiError("line numbers start at 1")
        max_bytes, max_lines = self.limits["max_read_bytes"], self.limits["max_read_lines"]
        lines = chat_pdf.document_text(real, self.pdf_cache).split("\n")
        last = min(last_line if last_line is not None else first_line + max_lines - 1, first_line + max_lines - 1)
        if last < first_line:
            raise UiError("the last line is before the first line")
        chosen = lines[first_line - 1:last]
        truncated = len(lines) > last
        used, kept = 0, []
        for line in chosen:
            used += len(line.encode("utf-8")) + 1
            if used > max_bytes:
                truncated = True
                break
            kept.append(line)
        return {"path": real, "binary": False, "size": os.path.getsize(real), "first_line": first_line, "last_line": first_line + len(kept) - 1,
                "text": "\n".join(kept), "truncated": truncated}

    def read_text(self, raw, first_line=1, last_line=None):
        real = self.resolve(raw)
        if not os.path.isfile(real):
            raise UiError("not a file (use /ls for a folder)")
        if real.lower().endswith(".pdf"):
            return self._read_pdf(real, first_line, last_line)
        size = os.path.getsize(real)
        max_bytes, max_lines = self.limits["max_read_bytes"], self.limits["max_read_lines"]
        if first_line < 1:
            raise UiError("line numbers start at 1")
        if last_line is None:
            last_line = first_line + max_lines - 1
        if last_line < first_line:
            raise UiError("the last line is before the first line")
        last_line = min(last_line, first_line + max_lines - 1)
        with open(real, "rb") as fh:
            head = fh.read(8192)
            if b"\x00" in head:
                return {"path": real, "binary": True, "size": size, "text": "", "note": "binary file: not shown"}
            fh.seek(0)
            lines, used, truncated, number = [], 0, False, 0
            for chunk in fh:
                number += 1
                if number < first_line:
                    continue
                if number > last_line:
                    truncated = True
                    break
                text = chunk.decode("utf-8", errors="replace").rstrip("\r\n")
                used += len(chunk)
                if used > max_bytes:
                    truncated = True
                    break
                lines.append(text)
        return {"path": real, "binary": False, "size": size, "first_line": first_line, "last_line": first_line + len(lines) - 1,
                "text": "\n".join(lines), "truncated": truncated}

    def _walk(self, real):
        depth_limit = self.limits["max_depth"]
        base_depth = real.rstrip(os.sep).count(os.sep)
        for current, dirs, files in os.walk(real):
            dirs[:] = sorted(d for d in dirs if not self._denied(d) and d not in _SKIP_DIRS and not d.lower().startswith((".venv", "venv_"))
                             and not os.path.islink(os.path.join(current, d)))
            if current.rstrip(os.sep).count(os.sep) - base_depth >= depth_limit:
                dirs[:] = []
            for name in sorted(files):
                if not self._denied(name):
                    yield os.path.join(current, name)

    def find(self, needle, raw=""):
        text = (needle or "").strip().lower()
        if not text:
            raise UiError("give a part of the file name")
        real = self.resolve(raw)
        if not os.path.isdir(real):
            raise UiError("not a folder")
        hits, scanned = [], 0
        for path in self._walk(real):
            scanned += 1
            if scanned > self.limits["max_scan_files"]:
                break
            if text in os.path.basename(path).lower():
                hits.append(path)
                if len(hits) >= self.limits["max_find_results"]:
                    break
        return {"path": real, "matches": hits, "scanned": min(scanned, self.limits["max_scan_files"]),
                "truncated": scanned > self.limits["max_scan_files"] or len(hits) >= self.limits["max_find_results"]}

    def grep(self, needle, raw=""):
        text = (needle or "").strip()
        if not text:
            raise UiError("give the text to search")
        real = self.resolve(raw)
        files = [real] if os.path.isfile(real) else self._walk(real)
        hits, scanned = [], 0
        low = text.lower()
        for path in files:
            scanned += 1
            if scanned > self.limits["max_scan_files"]:
                break
            try:
                if os.path.getsize(path) > self.limits["max_grep_file_bytes"]:
                    continue
                with open(path, "rb") as fh:
                    if b"\x00" in fh.read(4096):
                        continue
                    fh.seek(0)
                    for number, chunk in enumerate(fh, 1):
                        line = chunk.decode("utf-8", errors="replace").rstrip("\r\n")
                        if low in line.lower():
                            hits.append({"path": path, "line": number, "text": line[:300]})
                            if len(hits) >= self.limits["max_grep_hits"]:
                                break
            except OSError:
                continue
            if len(hits) >= self.limits["max_grep_hits"]:
                break
        return {"path": real, "hits": hits, "scanned": min(scanned, self.limits["max_scan_files"]),
                "truncated": len(hits) >= self.limits["max_grep_hits"] or scanned > self.limits["max_scan_files"]}


def register_chat_file_tools(registry, files):
    """Add read-only folder/file tools (same limits and deny list as the chat page) to an agent ToolRegistry."""
    from src.agent.tools import ToolDefinition

    def guard(call):
        def run(**kw):
            try:
                return call(**kw)
            except UiError as error:
                raise ValueError(str(error))
        return run

    text = {"type": "string", "minLength": 1, "maxLength": 4096}
    optional_text = {"type": "string", "maxLength": 4096}

    def list_folder(path=""):
        data = files.list_dir(path)
        return {"path": data["path"], "entries": [{k: e[k] for k in ("name", "type", "size")} for e in data["entries"]],
                "truncated": data["truncated"]}

    def read_file(path, first_line=1, last_line=None):
        return files.read_text(path, first_line, last_line)

    registry.register(ToolDefinition(
        name="list_folder", description="List a folder inside the allowed roots (names, types, sizes). Read-only.",
        parameters={"type": "object", "properties": {"path": optional_text}, "additionalProperties": False},
        handler=guard(list_folder), read_only=True))
    registry.register(ToolDefinition(
        name="read_text_file", description="Read lines of a text file inside the allowed roots (binary files are refused). Read-only.",
        parameters={"type": "object", "properties": {"path": text, "first_line": {"type": "integer", "minimum": 1},
                                                      "last_line": {"type": "integer", "minimum": 1}},
                    "required": ["path"], "additionalProperties": False},
        handler=guard(read_file), read_only=True))
    registry.register(ToolDefinition(
        name="find_files", description="Find files whose name contains the text, under a folder of the allowed roots. Read-only.",
        parameters={"type": "object", "properties": {"name_part": text, "path": optional_text}, "required": ["name_part"],
                    "additionalProperties": False},
        handler=guard(lambda name_part, path="": files.find(name_part, path)), read_only=True))
    registry.register(ToolDefinition(
        name="search_text", description="Search text inside the text files under a path of the allowed roots. Read-only.",
        parameters={"type": "object", "properties": {"text": text, "path": optional_text}, "required": ["text"],
                    "additionalProperties": False},
        handler=guard(lambda text, path="": files.grep(text, path)), read_only=True))
    return registry
