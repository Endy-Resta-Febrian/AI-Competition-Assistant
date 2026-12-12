"""CLI for knowledge management (Stage 16).

``python -m src.knowledge_management build --registry DIR --output-dir NEW_DIR [--ledger FILE] [--manifests DIR] [--notebooks DIR]``
``python -m src.knowledge_management check --graph DIR``                                          (Phase 16.1)
``python -m src.knowledge_management show --graph DIR [--item ID]``
``python -m src.knowledge_management vault --graph DIR --output-dir NEW_DIR``                       (Phase 16.2)
``python -m src.knowledge_management vault-verify --vault DIR``
``python -m src.knowledge_management notes --vault DIR [--note PATH]``                               (Phase 16.3)
``python -m src.knowledge_management sync --graph DIR --vault DIR [--apply] [--reset PATH --backup-dir DIR]``
``python -m src.knowledge_management guard --vault DIR [--graph DIR] [--report NEW_FILE] [--strict]``   (Phase 16.4)
``python -m src.knowledge_management find --graph DIR [--kind K] [--tag T] [--text S] [--where FACT=VALUE]`` (Phase 16.5)
``python -m src.knowledge_management lineage --graph DIR --item ID [--direction up|down|both] [--depth N]``
``python -m src.knowledge_management path --graph DIR --from ID --to ID``
``python -m src.knowledge_management report --graph DIR [--output NEW_FILE]``
``python -m src.knowledge_management graphify-prepare --graph DIR --output-dir NEW_DIR [--vault DIR] [--include-my-notes]``
``python -m src.knowledge_management status --graph DIR [--vault DIR] [--json]``                     (Phase 16.6)

Builds, checks and shows the local knowledge graph. It only reads the
Stage 15 records and writes into a new folder; nothing is run or uploaded.
``notes`` and ``sync`` without ``--apply`` only read; ``sync --apply`` writes
new notes and unedited managed regions and never your "My notes" text.
``guard`` only reads the vault (``--report`` writes a new file outside it).
``find``, ``lineage``, ``path`` and ``report`` only read; ``report --output`` and
``graphify-prepare`` write a new file or folder. Graphify itself is never run.
``status`` only reads: graph, vault, notes, sync plan and guard in one view.
"""

import argparse
import json
import sys
from pathlib import Path

from src.knowledge_management import graph as kg
from src.knowledge_management import guard as kgd
from src.knowledge_management import notes as kn
from src.knowledge_management import pipeline as kp
from src.knowledge_management import query as kq
from src.knowledge_management import vault as kv


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.knowledge_management",
                                     description="Stage 16 knowledge management. Phase 16.1: the knowledge graph. Phase 16.2: the Obsidian vault. Phase 16.3: your notes and safe sync. Phase 16.4: the vault guard. Phase 16.5: queries, report, Graphify input. Phase 16.6: one-stop status.")
    sub = parser.add_subparsers(dest="command")
    bd = sub.add_parser("build", help="build the graph from the Stage 15 records into a new folder")
    bd.add_argument("--registry", required=True)
    bd.add_argument("--output-dir", required=True)
    bd.add_argument("--ledger")
    bd.add_argument("--manifests")
    bd.add_argument("--notebooks")
    ck = sub.add_parser("check", help="check a written graph (hash, edges, secrets, paths)")
    ck.add_argument("--graph", required=True)
    sh = sub.add_parser("show", help="show a written graph, or the neighbours of one node")
    sh.add_argument("--graph", required=True)
    sh.add_argument("--item")
    vl = sub.add_parser("vault", help="write an Obsidian vault from a graph into a new folder")
    vl.add_argument("--graph", required=True)
    vl.add_argument("--output-dir", required=True)
    vv = sub.add_parser("vault-verify", help="compare a vault with what was written (reads only)")
    vv.add_argument("--vault", required=True)
    nt = sub.add_parser("notes", help="list the notes that hold your text, or print one (reads only)")
    nt.add_argument("--vault", required=True)
    nt.add_argument("--note", help="relative note path, for example Runs/<id>.md, or an item id")
    sy = sub.add_parser("sync", help="update a vault from a new graph; shows the plan unless --apply")
    sy.add_argument("--graph", required=True)
    sy.add_argument("--vault", required=True)
    sy.add_argument("--apply", action="store_true", help="write new notes and unedited managed regions")
    sy.add_argument("--reset", action="append", default=[], metavar="PATH",
                    help="replace the edited managed region of this conflict note (your notes are kept); needs --backup-dir")
    sy.add_argument("--backup-dir", help="folder outside the vault for copies of reset notes")
    gd = sub.add_parser("guard", help="check a vault for secrets, absolute paths, test labels, broken links, orphans (reads only)")
    gd.add_argument("--vault", required=True)
    gd.add_argument("--graph", help="graph folder, to tell whether the vault is older than the graph")
    gd.add_argument("--report", help="write the report as JSON into this new file (outside the vault)")
    gd.add_argument("--strict", action="store_true", help="warnings also fail (exit code 3)")
    fd = sub.add_parser("find", help="find items by kind, tag, text or fact (reads only)")
    fd.add_argument("--graph", required=True)
    fd.add_argument("--kind", choices=sorted(kv.KIND_DIRS))
    fd.add_argument("--tag")
    fd.add_argument("--text")
    fd.add_argument("--where", action="append", default=[], metavar="FACT=VALUE")
    ln = sub.add_parser("lineage", help="what an item comes from or leads to (reads only)")
    ln.add_argument("--graph", required=True)
    ln.add_argument("--item", required=True)
    ln.add_argument("--direction", choices=("up", "down", "both"), default="both")
    ln.add_argument("--depth", type=int)
    ph = sub.add_parser("path", help="the shortest chain of links between two items (reads only)")
    ph.add_argument("--graph", required=True)
    ph.add_argument("--from", dest="start", required=True)
    ph.add_argument("--to", dest="goal", required=True)
    rp = sub.add_parser("report", help="the knowledge report (prints it, or writes it into a new file)")
    rp.add_argument("--graph", required=True)
    rp.add_argument("--output")
    gp = sub.add_parser("graphify-prepare", help="write a new folder you may give to Graphify yourself (Graphify is not run)")
    gp.add_argument("--graph", required=True)
    gp.add_argument("--output-dir", required=True)
    gp.add_argument("--vault", help="the vault, needed for --include-my-notes")
    gp.add_argument("--include-my-notes", action="store_true",
                    help="also copy your '## My notes' text (Graphify may send documents to an AI model)")
    st = sub.add_parser("status", help="one-stop status of the graph and the vault (reads only)")
    st.add_argument("--graph", required=True)
    st.add_argument("--vault")
    st.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            graph = kg.build_graph(args.registry, args.ledger, args.manifests, args.notebooks, Path.cwd())
            written = kg.write_graph(graph, args.output_dir)
            print("nodes: " + ", ".join(f"{k} {v}" for k, v in sorted(graph["counts"].items())) + f"; edges: {len(graph['edges'])}")
            for row in graph["unresolved"]:
                print(f"unresolved {row['item']} {row['relation']}: {row['detail']}")
            for row in graph["dropped"]:
                print(f"dropped {row['where']}: {row['reason']}")
            print(f"graph sha256: {graph['graph_sha256']}")
            print("files: " + ", ".join(str(Path(written['folder']) / f) for f in written["files"]))
            return 0
        if args.command == "check":
            path = Path(args.graph) / kg.GRAPH_FILE
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            problems = kg.check_graph(data) if data is not None else [f"{path} not found"]
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            print("graph OK." if not problems else "graph does NOT verify.")
            return 0 if not problems else 2
        if args.command == "show":
            graph = kg.read_graph(args.graph)
            if args.item:
                around = kg.neighbours(graph, args.item)
                for e in around["in"]:
                    print(f"{e['from']} --{e['relation']}--> {args.item}" + ("  (stale)" if e["stale"] else ""))
                for e in around["out"]:
                    print(f"{args.item} --{e['relation']}--> {e['to']}" + ("  (stale)" if e["stale"] else ""))
                return 0
            for node in graph["nodes"]:
                print(f"{node['id']:<26} {node['kind']:<10} {node['title']}  tags: {','.join(node['tags']) or '-'}")
            print(f"{len(graph['nodes'])} node(s), {len(graph['edges'])} edge(s).")
            return 0
        if args.command == "vault":
            written = kv.write_vault(kg.read_graph(args.graph), args.output_dir)
            print(f"vault written: {written['folder']}  notes: {written['notes']}  graph {written['graph_sha256'][:16]}")
            print("Open the folder as a vault in Obsidian. Your text goes under '## My notes' in each note.")
            return 0
        if args.command == "vault-verify":
            result = kv.verify_vault(args.vault)
            for rel in result["missing"]:
                print(f"missing  {rel}")
            for rel in result["edited"]:
                print(f"edited   {rel}")
            for rel in result["extra"]:
                print(f"extra    {rel}")
            print(f"{len(result['missing'])} missing, {len(result['edited'])} edited, {len(result['extra'])} extra. "
                  "Nothing was changed.")
            return 0 if result["ok"] else 2
        if args.command == "notes":
            result = kn.read_vault_notes(args.vault)
            if args.note:
                wanted = args.note.replace("\\", "/")
                rows = [r for r in result["notes"] if r["path"] == wanted or Path(r["path"]).stem == wanted]
                if not rows:
                    print(f"Knowledge error: no recorded note {args.note!r}", file=sys.stderr)
                    return 2
                row = rows[0]
                print(f"# {row['path']}  ({row['state']}{': ' + row['reason'] if row['reason'] else ''})")
                print(row["text"] if row["text"] else "(no text under '## My notes')")
                return 0
            for row in result["notes"]:
                if row["chars"] or row["state"] != "ok":
                    extra = f"  {row['reason']}" if row["reason"] else ""
                    print(f"{row['state']:<9} {row['lines']:>4} line(s)  {row['path']}{' (retired)' if row['retired'] else ''}{extra}")
            print(f"{len(result['notes'])} note(s): {result['with_text']} with your text, {result['conflicts']} conflict(s). "
                  "Nothing was changed.")
            return 0
        if args.command == "sync":
            graph = kg.read_graph(args.graph)
            reset = [r.replace("\\", "/") for r in args.reset]
            if reset and not args.apply:
                print("note: --reset only acts with --apply", file=sys.stderr)
            if args.apply:
                plan = kn.apply_sync(graph, args.vault, reset, args.backup_dir)
            else:
                plan = kn.plan_sync(graph, args.vault, reset)
            for row in plan["actions"]:
                if row["action"] != "unchanged":
                    keeps = "  (your notes kept)" if row["keeps_text"] else ""
                    print(f"{row['action']:<9} {row['path']}{keeps}  {row['reason']}")
            counts = plan["counts"]
            print(", ".join(f"{counts[a]} {a}" for a in kn.ACTIONS) + f"; graph {plan['graph_sha256'][:16]}")
            if args.apply:
                print(f"written: {len(plan['written'])} note(s). Your text under '## My notes' was not changed.")
            else:
                print("Plan only, nothing was written. Run again with --apply to write.")
            return 0 if counts["conflict"] == 0 else 3
        if args.command == "guard":
            graph = kg.read_graph(args.graph) if args.graph else None
            report = kgd.check_vault(args.vault, graph)
            for f in report["findings"]:
                where = f["path"] + (f":{f['line']}" if f["line"] else "") + (f" ({f['region']})" if f["region"] else "")
                print(f"{f['severity']:<4} {f['check']:<16} {where}  {f['detail']}")
            print(f"verdict: {report['verdict']}  ({report['counts']['FAIL']} FAIL, {report['counts']['WARN']} WARN; "
                  f"{report['notes']} note(s), {report['links']} link(s)). Nothing in the vault was changed.")
            if args.report:
                print("report: " + kgd.write_guard_report(report, args.report, args.vault))
            if report["verdict"] == kgd.VERDICT_FAIL or (args.strict and report["verdict"] != kgd.VERDICT_PASS):
                return 3
            return 0
        if args.command == "find":
            where = {}
            for pair in args.where:
                if "=" not in pair:
                    raise ValueError(f"--where needs FACT=VALUE, got {pair!r}")
                key, value = pair.split("=", 1)
                where[key.strip()] = value.strip()
            rows = kq.find_nodes(kg.read_graph(args.graph), args.kind, args.tag, args.text, where)
            for row in rows:
                print(f"{row['id']:<26} {row['kind']:<10} {row['title']}  tags: {','.join(row['tags']) or '-'}")
            print(f"{len(rows)} item(s).")
            return 0
        if args.command == "lineage":
            rows = kq.lineage(kg.read_graph(args.graph), args.item, args.direction, args.depth)
            for row in rows:
                arrow = "comes from" if row["direction"] == "up" else "leads to"
                print(f"{row['distance']:>2} {arrow:<10} {row['id']:<26} {row['kind']:<10} via {row['relation']} of "
                      f"{row['via']}" + ("  (stale)" if row["stale"] else ""))
            print(f"{len(rows)} item(s).")
            return 0
        if args.command == "path":
            chain = kq.path_between(kg.read_graph(args.graph), args.start, args.goal)
            if chain is None:
                print("no chain of links between these items.")
                return 1
            for e in chain:
                print(f"{e['from']} --{e['relation']}--> {e['to']}" + ("  (stale)" if e["stale"] else ""))
            print(f"{len(chain)} step(s).")
            return 0
        if args.command == "report":
            graph = kg.read_graph(args.graph)
            if args.output:
                print("report written: " + kq.write_report(graph, args.output))
            else:
                print(kq.render_report(graph))
            return 0
        if args.command == "graphify-prepare":
            done = kq.prepare_graphify(kg.read_graph(args.graph), args.output_dir, args.vault, args.include_my_notes)
            print(f"Graphify input written: {done['folder']}  files: {done['files']}  "
                  f"your notes included: {'yes' if done['include_my_notes'] else 'no'}")
            print("Graphify was NOT run. If you run it, documents may be sent to an AI model; see README_GRAPHIFY.md.")
            return 0
        if args.command == "status":
            status = kp.knowledge_status(kg.read_graph(args.graph), args.vault)
            print(json.dumps(status, indent=2, sort_keys=True) if args.json else kp.render_status(status))
            vault = status["vault"]
            bad = vault is not None and (not vault["folder_ok"] or vault["guard"]["verdict"] == "FAIL")
            return 3 if bad else 0
    except (kg.GraphError, OSError, ValueError, KeyError) as error:
        print(f"Knowledge error: {error}", file=sys.stderr)
        return 2
    build_parser().print_help()
    return 2
