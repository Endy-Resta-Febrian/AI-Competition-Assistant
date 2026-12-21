"""Settings for the integrations. Read from config/integrations.json (never overwritten by this code)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

DEFAULTS = {
    "obsidian_releases_path": "",   # folder of your downloaded obsidian-releases repo
    "obsidian_app_path": "",        # Obsidian.exe (auto-detected if empty)
    "graphify_exe": "",             # graphify.exe inside its own venv (set by the installer)
    "graphify_repo_path": "",       # optional: a clone of Graphify-Labs/graphify, for reading only
    "graphify_out_root": "",        # where new graph/vault folders are created
    "min_free_gb": 3.0,
    "blocked_scope_parts": ["data", "task-1-datavidia", "datavidia", "artifacts", "backups", "uploads", ".git", "venv"],
}


def config_path(repo_root: Path) -> Path:
    return Path(repo_root) / "config" / "integrations.json"


def load(repo_root: Path) -> dict:
    cfg = dict(DEFAULTS)
    p = config_path(repo_root)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("config/integrations.json must be a JSON object")
        cfg.update({k: v for k, v in data.items() if k in DEFAULTS})
    return cfg


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1024 ** 3


def detect_obsidian_app() -> str:
    cands = []
    for env in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(env)
        if base:
            cands += [Path(base) / "Programs" / "Obsidian" / "Obsidian.exe", Path(base) / "Obsidian" / "Obsidian.exe"]
    for c in cands:
        if c.is_file():
            return str(c)
    return ""


def detect_obsidian_releases(search_roots: list[Path]) -> str:
    """Look only in the folders you pass (e.g. Downloads, D:\\) at depth <= 2 for a folder named obsidian-releases."""
    for root in search_roots:
        root = Path(root)
        if not root.is_dir():
            continue
        try:
            for depth1 in root.iterdir():
                if not depth1.is_dir():
                    continue
                for cand in (depth1, *[d for d in _safe_iter(depth1)]):
                    if cand.name.lower().startswith("obsidian-releases") and (cand / "desktop-releases.json").is_file():
                        return str(cand)
        except OSError:
            continue
    return ""


def _safe_iter(p: Path):
    try:
        return [d for d in p.iterdir() if d.is_dir()]
    except OSError:
        return []
