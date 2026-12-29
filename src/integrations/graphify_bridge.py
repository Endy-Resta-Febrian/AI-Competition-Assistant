"""Graphify side. Calls the graphify CLI (installed in its own venv) as a subprocess with safe defaults.

Defaults: code-only (local tree-sitter parse, no LLM, no API key, nothing leaves the machine); output goes to a NEW
folder; folders that hold datasets/backups are refused as scan scope.
"""
from __future__ import annotations

import fnmatch
import subprocess
import time
from pathlib import Path

from . import settings


class BridgeError(Exception):
    pass


def _exe(cfg: dict) -> str:
    exe = cfg.get("graphify_exe") or ""
    if not exe or not Path(exe).is_file():
        raise BridgeError("graphify is not installed or graphify_exe is not set in config/integrations.json "
                          "(run the installer with $InstallGraphify = $true)")
    return exe


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    # shell=False and a list of arguments: nothing from the command line is interpreted by a shell.
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def check_scope(scope: Path, cfg: dict) -> None:
    scope = Path(scope).resolve()
    if not scope.is_dir():
        raise BridgeError(f"scope is not a folder: {scope}")
    blocked = {b.lower() for b in cfg["blocked_scope_parts"]}
    parts = {p.lower() for p in scope.parts[-3:]}
    hit = sorted(p for p in parts if any(fnmatch.fnmatchcase(p, b) for b in blocked))
    if hit:
        raise BridgeError(f"refusing to scan {scope}: it looks like data/backups/venv ({', '.join(hit)}). "
                          "Point --scope at source code, e.g. the src folder.")


def new_out_dir(cfg: dict, repo_root: Path, name: str) -> Path:
    root = Path(cfg.get("graphify_out_root") or (Path(repo_root) / "reports" / "graphify"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = root / f"{name}_{stamp}"
    if d.exists():
        raise BridgeError(f"output folder already exists: {d}")
    return d


def build_graph(cfg: dict, repo_root: Path, scope: str, out_dir: str | None = None, timeout: int = 1800) -> dict:
    exe = _exe(cfg)
    scope_p = Path(scope).resolve()
    check_scope(scope_p, cfg)
    out = Path(out_dir) if out_dir else new_out_dir(cfg, repo_root, "graph")
    if out.exists() and any(out.iterdir()):
        raise BridgeError(f"output folder is not empty: {out}")
    gb = settings.free_gb(out)
    if gb < cfg["min_free_gb"]:
        raise BridgeError(f"only {gb:.1f} GB free; need at least {cfg['min_free_gb']} GB")
    out.mkdir(parents=True, exist_ok=True)
    r = _run([exe, "extract", str(scope_p), "--code-only", "--out", str(out)], timeout)
    if r.returncode != 0:
        raise BridgeError(f"graphify failed ({r.returncode}): {(r.stderr or r.stdout)[-1500:]}")
    graph = out / "graphify-out" / "graph.json"
    return {"out_dir": str(out), "graph": str(graph), "graph_exists": graph.is_file(), "stdout_tail": r.stdout[-800:]}


def export_vault(cfg: dict, graph_json: str, vault_dir: str, timeout: int = 900) -> dict:
    exe = _exe(cfg)
    g = Path(graph_json)
    if not g.is_file():
        raise BridgeError(f"graph.json not found: {g}")
    v = Path(vault_dir)
    if v.exists() and any(v.iterdir()) and not (v / ".graphify_obsidian_manifest.json").is_file():
        raise BridgeError(f"{v} is not empty and was not written by Graphify; use a new folder "
                          "(your Stage 16 vault is never touched this way)")
    r = _run([exe, "export", "obsidian", "--graph", str(g), "--dir", str(v)], timeout)
    if r.returncode != 0:
        raise BridgeError(f"graphify export failed ({r.returncode}): {(r.stderr or r.stdout)[-1500:]}")
    return {"vault": str(v), "stdout_tail": r.stdout[-800:]}


def query(cfg: dict, graph_json: str, question: str, timeout: int = 300) -> str:
    exe = _exe(cfg)
    r = _run([exe, "query", question, "--graph", str(graph_json)], timeout)
    if r.returncode != 0:
        raise BridgeError(f"graphify query failed ({r.returncode}): {(r.stderr or r.stdout)[-1500:]}")
    return r.stdout


def version(cfg: dict) -> str:
    exe = cfg.get("graphify_exe") or ""
    if not exe or not Path(exe).is_file():
        return ""
    try:
        r = _run([exe, "--version"], 60)
        return (r.stdout or r.stderr).strip()
    except Exception:
        return ""
