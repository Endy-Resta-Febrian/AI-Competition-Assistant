"""python -m src.integrations <command>. Commands only read, or write into NEW folders. Nothing is uploaded."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import graphify_bridge as gb
from . import obsidian as ob
from . import settings as st

REPO = Path(__file__).resolve().parents[2]


def _p(s):
    print(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.integrations", description="Obsidian + Graphify integration (Stage 20)")
    ap.add_argument("--repo-root", default=str(REPO))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="show what is configured and found (read-only)")
    sub.add_parser("obsidian-info", help="read desktop-releases.json from your obsidian-releases folder")
    pl = sub.add_parser("obsidian-plugin", help="search community-plugins.json")
    pl.add_argument("query")
    ou = sub.add_parser("obsidian-open", help="print (and with --launch, open) the obsidian:// link for a vault folder")
    ou.add_argument("--vault", required=True)
    ou.add_argument("--launch", action="store_true")
    b = sub.add_parser("graphify-build", help="Graphify code-only graph of a source folder into a NEW folder")
    b.add_argument("--scope", required=True)
    b.add_argument("--out-dir")
    v = sub.add_parser("graphify-vault", help="Graphify graph.json -> Obsidian vault in a NEW folder")
    v.add_argument("--graph", required=True)
    v.add_argument("--vault-dir", required=True)
    q = sub.add_parser("graphify-query", help="ask a question of a graph.json (read-only)")
    q.add_argument("--graph", required=True)
    q.add_argument("question")
    a = ap.parse_args(argv)
    root = Path(a.repo_root)
    try:
        cfg = st.load(root)
        if a.cmd == "status":
            rel = cfg["obsidian_releases_path"]
            app = cfg["obsidian_app_path"] or st.detect_obsidian_app()
            _p(f"config file       : {st.config_path(root)} ({'found' if st.config_path(root).is_file() else 'missing, using defaults'})")
            _p(f"obsidian-releases : {rel or '(not set)'}  {'OK' if rel and (Path(rel) / 'desktop-releases.json').is_file() else ''}")
            _p(f"Obsidian app      : {app or '(not found; set obsidian_app_path)'}")
            _p(f"graphify          : {gb.version(cfg) or '(not installed)'}")
            _p(f"graphify repo     : {cfg['graphify_repo_path'] or '(none; not needed to run Graphify)'}")
            _p(f"free space        : {st.free_gb(root):.1f} GB on the drive of {root}")
            return 0
        if a.cmd == "obsidian-info":
            _p(json.dumps(ob.releases_info(cfg["obsidian_releases_path"]), indent=2, ensure_ascii=False)); return 0
        if a.cmd == "obsidian-plugin":
            for p in ob.find_plugin(cfg["obsidian_releases_path"], a.query):
                _p(f"{p['id']}  |  {p['name']}  |  {p['author']}  |  https://github.com/{p['repo']}")
            return 0
        if a.cmd == "obsidian-open":
            _p(ob.open_vault(a.vault, cfg["obsidian_app_path"] or st.detect_obsidian_app()) if a.launch else ob.vault_uri(a.vault))
            return 0
        if a.cmd == "graphify-build":
            _p(json.dumps(gb.build_graph(cfg, root, a.scope, a.out_dir), indent=2)); return 0
        if a.cmd == "graphify-vault":
            _p(json.dumps(gb.export_vault(cfg, a.graph, a.vault_dir), indent=2)); return 0
        if a.cmd == "graphify-query":
            _p(gb.query(cfg, a.graph, a.question)); return 0
    except (gb.BridgeError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 1
