"""Keeps the graphs of the terminal view, and finds the one that a new prompt belongs to.

Each graph is a small file in ``artifacts/terminal_graphs`` (not in Git) with
the prompts, the paths they name and the names of the tools; no answers and no
file contents. ``/code lanjutkan`` opens the graph with the run it continues.
Earlier runs that no graph has, such as those of the web page, are added from
their ``run.json``.
"""

import json
import os
import re
import secrets
import time
from pathlib import Path

from src.code_assistant import history
from src.tui.graph import SessionGraph

SCHEMA = "aica-terminal-graph-1"
MAX_EARLIER_RUNS = 10           # runs added from run.json at once
_OPTION = re.compile(r"""(--[\w-]+)\s*""")
_VALUE = re.compile(r"""("[^"]*"|'[^']*'|\S+)\s*""")


def continued_run(arguments, runs_dir):
    """The folder that this /code request will continue, or None. The rules are those of ``parse_code_arguments``."""
    options, rest = {}, arguments.strip()
    while match := _OPTION.match(rest):
        name, rest = match[1], rest[match.end():]
        options[name] = ""
        if name not in ("--continue", "--sample-only") and (value := _VALUE.match(rest)):
            options[name], rest = value[1].strip("\"'"), rest[value.end():]
    if not ("--from" in options or "--continue" in options
            or "--train" not in options and history.CONTINUE_WORD.match(rest)):
        return None
    try:
        return history.find(runs_dir, options.get("--from")).folder
    except (OSError, ValueError):
        return None                     # /code itself tells what is wrong


def _settings(folder):
    try:
        settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError):
        return {}


class GraphStore:
    def __init__(self, root):
        self.root = str(root)
        self.folder = Path(root) / "artifacts" / "terminal_graphs"
        self.runs_dir = Path(root) / "artifacts" / "code"
        self._open = {}                 # name -> graph; a job may still add to one that is not shown

    def new(self):
        graph = SessionGraph(self.root)
        graph.name = f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
        self._open[graph.name] = graph
        return graph

    def save(self, graph):
        if not graph.prompts:
            return
        path = self.folder / f"{graph.name}.json"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".tmp")
            part.write_text(json.dumps({"schema": SCHEMA, "prompts": graph.prompts}, ensure_ascii=False), encoding="utf-8")
            os.replace(part, path)
        except OSError:
            pass                        # a graph that cannot be saved must not stop the chat

    def _load(self, path):
        if path.stem in self._open:
            return self._open[path.stem]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["schema"] != SCHEMA:
                return None
            graph = SessionGraph(self.root)
            graph.restore(data["prompts"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        graph.name = path.stem
        return graph

    def _saved(self):
        """Newest first."""
        def changed(path):
            try:
                return path.stat().st_mtime_ns
            except OSError:
                return 0
        for path in sorted(self.folder.glob("*.json"), key=changed, reverse=True):
            if graph := self._load(path):
                yield graph

    def _find(self, fits, current=None):
        """(graph, prompt id) of the newest prompt that fits; the current graph goes first."""
        for graph in ([current] if current else []) + list(self._saved()):
            for prompt in reversed(graph.prompts):
                if fits(prompt):
                    self._open[graph.name] = graph
                    return graph, prompt["id"]
        return None, None

    def with_file(self, paths):
        """The graph that already has one of these files."""
        wanted = {os.path.normcase(SessionGraph.full_path(self.root, path)) for path in paths}
        wanted = {path for path in wanted if os.path.isfile(path)}
        if not wanted:
            return None, None
        return self._find(lambda p: any(link[0] == "file" and os.path.normcase(link[1]) in wanted for link in p["links"]))

    def with_run(self, folder, current):
        """The graph of a /code run, with the runs before it that it lacks."""
        missing, seen = [], set()
        while folder and folder.name not in seen and len(missing) < MAX_EARLIER_RUNS:
            graph, parent = self._find(lambda p: folder.name in p["runs"], current)
            if graph:
                break
            seen.add(folder.name)
            missing.append(folder)
            before = _settings(folder).get("continued_from")
            folder = Path(before) if isinstance(before, str) else None
        else:
            graph, parent = self.new() if current.prompts else current, None
        for run in reversed(missing):
            settings = _settings(run)
            tables = settings.get("tables")
            files = [p for p in tables.values() if isinstance(p, str)] if isinstance(tables, dict) else []
            key = f"run:{run.name}"
            graph.add_prompt(key, f"/code {settings.get('request') or run.name}", "command", parent)
            graph.add_files(key, files + [str(run / "script.py")], run.name)
            parent = f"prompt:{key}"
        return graph, parent
