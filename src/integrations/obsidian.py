"""Obsidian side. Reads obsidian-releases JSON (read-only) and builds obsidian:// links."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def releases_info(releases_dir: str) -> dict:
    root = Path(releases_dir)
    f = root / "desktop-releases.json"
    if not f.is_file():
        raise FileNotFoundError(f"desktop-releases.json not found in {root}; is this the obsidian-releases folder?")
    d = _read_json(f)
    plugins = root / "community-plugins.json"
    themes = root / "community-css-themes.json"
    return {
        "latest_version": d.get("latestVersion"),
        "minimum_version": d.get("minimumVersion"),
        "download_url": d.get("downloadUrl"),
        "plugins_listed": len(_read_json(plugins)) if plugins.is_file() else None,
        "themes_listed": len(_read_json(themes)) if themes.is_file() else None,
        "note": "This repo is a release manifest and plugin/theme registry. It contains no Obsidian source code.",
    }


def find_plugin(releases_dir: str, query: str, limit: int = 10) -> list[dict]:
    f = Path(releases_dir) / "community-plugins.json"
    if not f.is_file():
        raise FileNotFoundError(f"community-plugins.json not found in {releases_dir}")
    q = query.strip().lower()
    out = []
    for p in _read_json(f):
        hay = " ".join(str(p.get(k, "")) for k in ("id", "name", "author", "description")).lower()
        if q and q in hay:
            out.append({k: p.get(k) for k in ("id", "name", "author", "description", "repo")})
            if len(out) >= limit:
                break
    return out


def vault_uri(vault_dir: str) -> str:
    """Documented Obsidian URI: obsidian://open?path=<absolute path>. Opens the folder if it is, or can be, a vault."""
    return "obsidian://open?path=" + quote(str(Path(vault_dir).resolve()), safe="")


def open_vault(vault_dir: str, app_path: str = "") -> str:
    """Only called when you pass --launch. Opens the URI with the OS handler (Windows: startfile)."""
    uri = vault_uri(vault_dir)
    if not Path(vault_dir).is_dir():
        raise FileNotFoundError(f"vault folder does not exist: {vault_dir}")
    if os.name == "nt":
        os.startfile(uri)  # type: ignore[attr-defined]
    elif app_path:
        subprocess.Popen([app_path, uri])
    else:
        raise RuntimeError("cannot launch Obsidian on this OS without --app; open the printed link yourself")
    return uri
