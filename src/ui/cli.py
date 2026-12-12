"""CLI for the user interface (Stage 18).

``python -m src.ui serve [--port 8765] [--repo DIR]``   (Phase 18.1; reads only, 127.0.0.1)
``python -m src.ui overview [--repo DIR] [--json]``     (reads only)
``python -m src.ui render --output NEW_FILE [--repo DIR]`` (writes ONE new HTML file, refused if it exists)
``python -m src.ui check [--repo DIR]``                 (reads only)
``python -m src.ui datasets [--repo DIR] [--data DIR] [--json]``      (Phase 18.2; reads only)
``python -m src.ui dataset --path REL.csv [--repo DIR] [--data DIR] [--json]``   (reads only)
``python -m src.ui competitions [--repo DIR] [--json]``               (reads only)
``python -m src.ui families [--modality M] [--task T] [--data-size S] [--json]``   (Phase 18.3; reads only)
``python -m src.ui installed [--repo DIR] [--models DIR] [--json]``                 (reads only)
``python -m src.ui check-model --key KEY [--repo DIR] [--models DIR] [--json]``     (reads only; re-hashes ONE model)
``python -m src.ui hardware [--repo DIR] [--json]``                                  (reads only; may run nvidia-smi)
``python -m src.ui runs [--repo DIR] [--runs DIR] [--json]``                        (Phase 18.4; reads only)
``python -m src.ui run-status --id JOB [--repo DIR] [--runs DIR] [--json]``         (reads only)
``python -m src.ui serve --allow-run [--runs DIR]``  turns on starting jobs from the page (WRITES, but only
into a new folder per job under <repo>/runs/ui, with the Stage 17 commands make, run and sweep; one job at a time).
Without --allow-run the server stays read-only.
``python -m src.ui experiments --registry DIR [--json]``                          (Phase 18.5; reads only)
``python -m src.ui knowledge --graph DIR [--vault DIR] [--json]``                    (reads only)
``python -m src.ui crosstest [--runs DIR] [--run JOB] [--compare BASE OTHER] [--json]``   (reads only)
``python -m src.ui status [--repo DIR] [--data DIR] [--models DIR] [--runs DIR] [--registry DIR] [--graph DIR] [--vault DIR] [--json]``   (Phase 18.6; reads only)
``python -m src.ui selftest [same folder options] [--json]``   (starts the server on a free loopback port and a temporary runs folder; starts no job; exit 1 on FAIL)
``serve`` also takes ``--registry DIR``, ``--graph DIR`` and ``--vault DIR`` for the /experiments and /knowledge pages
(/crosstest reads the finished crosstest-run jobs of the runs folder). The pages never take a folder from the request.
``serve`` also takes ``--models DIR`` (default: <repo>/models) and serves /models/... ;
``serve`` also takes ``--data DIR`` (default: <repo>/data) and serves /datasets, /datasets/view, /datasets/sweep, /competitions.

No network beyond the local loopback, no AI model, standard library only.
"""

import argparse
import json
import os
import sys

from src.ui import datasets as ds
from src.ui import jobs as jb
from src.ui import models as md
from src.ui import records as rc
from src.ui import status as stt
from src.ui import pages, server
from src.ui import state as st


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.ui", description="Stage 18 user interface. Phase 18.1: local read-only web UI.")
    sub = parser.add_subparsers(dest="command")
    sv = sub.add_parser("serve", help="serve the dashboard on 127.0.0.1 (reads only)")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--repo")
    sv.add_argument("--data")
    sv.add_argument("--models")
    sv.add_argument("--runs")
    sv.add_argument("--allow-run", action="store_true")
    sv.add_argument("--registry")
    sv.add_argument("--graph")
    sv.add_argument("--vault")
    ov = sub.add_parser("overview", help="print the project overview (reads only)")
    ov.add_argument("--repo")
    ov.add_argument("--json", action="store_true")
    rd = sub.add_parser("render", help="write the dashboard as one NEW HTML file")
    rd.add_argument("--output", required=True)
    rd.add_argument("--repo")
    ck = sub.add_parser("check", help="check that the UI can read the project (reads only)")
    ck.add_argument("--repo")
    dl = sub.add_parser("datasets", help="list the CSV files of the data folder (reads only)")
    dl.add_argument("--repo")
    dl.add_argument("--data")
    dl.add_argument("--json", action="store_true")
    dd = sub.add_parser("dataset", help="inspect one CSV file of the data folder (reads only)")
    dd.add_argument("--path", required=True)
    dd.add_argument("--repo")
    dd.add_argument("--data")
    dd.add_argument("--json", action="store_true")
    cp = sub.add_parser("competitions", help="list the competition files (reads only)")
    cp.add_argument("--repo")
    cp.add_argument("--json", action="store_true")
    fm = sub.add_parser("families", help="model families and baselines of the Stage 11 knowledge base (reads only)")
    fm.add_argument("--modality")
    fm.add_argument("--task")
    fm.add_argument("--data-size")
    fm.add_argument("--json", action="store_true")
    ins = sub.add_parser("installed", help="models registered on this machine (reads only)")
    ins.add_argument("--repo")
    ins.add_argument("--models")
    ins.add_argument("--json", action="store_true")
    cm = sub.add_parser("check-model", help="re-hash the files of ONE registered model (reads only)")
    cm.add_argument("--key", required=True)
    cm.add_argument("--repo")
    cm.add_argument("--models")
    cm.add_argument("--json", action="store_true")
    hw = sub.add_parser("hardware", help="detected hardware of this machine (reads only)")
    hw.add_argument("--repo")
    hw.add_argument("--json", action="store_true")
    rl = sub.add_parser("runs", help="list the jobs of the runs folder (reads only)")
    rl.add_argument("--repo")
    rl.add_argument("--runs")
    rl.add_argument("--json", action="store_true")
    rt = sub.add_parser("run-status", help="show one job (reads only)")
    rt.add_argument("--id", required=True)
    rt.add_argument("--repo")
    rt.add_argument("--runs")
    rt.add_argument("--json", action="store_true")
    ex = sub.add_parser("experiments", help="list the Stage 15 registry (reads only)")
    ex.add_argument("--registry", required=True)
    ex.add_argument("--json", action="store_true")
    kn = sub.add_parser("knowledge", help="status of the Stage 16 graph and vault (reads only)")
    kn.add_argument("--graph", required=True)
    kn.add_argument("--vault")
    kn.add_argument("--json", action="store_true")
    ct = sub.add_parser("crosstest", help="Stage 17 runs started from the UI: list, matrix, compare (reads only)")
    ct.add_argument("--repo")
    ct.add_argument("--runs")
    ct.add_argument("--run")
    ct.add_argument("--compare", nargs=2, metavar=("BASE", "OTHER"))
    ct.add_argument("--json", action="store_true")
    for name, text in (("status", "one-stop status of the UI (reads only)"), ("selftest", "check every page and refusal on a temporary loopback server")):
        sp = sub.add_parser(name, help=text)
        for opt in ("--repo", "--data", "--models", "--runs", "--registry", "--graph", "--vault"):
            sp.add_argument(opt)
        sp.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        if args.command == "serve":
            return server.serve(args.repo, args.port, data_dir=args.data, models_dir=args.models, runs_dir=args.runs, allow_run=args.allow_run,
                            registry_dir=args.registry, graph_dir=args.graph, vault_dir=args.vault)
        if args.command == "experiments":
            data = rc.experiments(args.registry)
            if args.json:
                print(json.dumps(data, indent=2))
            elif not data.get("found"):
                print("registry folder not found")
            else:
                print(f"{data['total']} item(s); chain {'verifies' if data['ok'] else 'HAS PROBLEMS'}")
                for i in data["items"]:
                    print(f"  {i['id']}  {i['kind']}  {i['status']}")
            return 0 if data.get("ok", False) else 1
        if args.command == "knowledge":
            data = rc.knowledge(args.graph, args.vault)
            g = data["status"]["graph"]
            if args.json:
                print(json.dumps(data, indent=2))
            else:
                print(f"graph {'ok' if g['ok'] else 'has problems'}; counts: {g.get('counts')}")
                for s in data["status"]["next_steps"]:
                    print(f"  next: {s}")
            return 0 if g["ok"] else 1
        if args.command == "crosstest":
            root = args.repo or st.default_repo_root()
            manager = jb.JobManager(args.runs or os.path.join(os.path.abspath(root), "runs", "ui"), root)
            if args.compare:
                data = rc.crosstest_compare(manager, *args.compare)
            elif args.run:
                data = rc.crosstest_matrix(manager, args.run)
            else:
                data = rc.crosstest_overview(manager)
            if data is None:
                raise st.UiError("run not found (use the id of a finished crosstest-run job)")
            if args.json:
                print(json.dumps(data, indent=2))
            elif args.compare:
                print(f"{data['base']} vs {data['other']}: {data['compare']['verdict']}")
            elif args.run:
                print(f"{data['job']}: {data['verdict']}")
                for m in data["modalities"]:
                    print("  " + f"{m:<11}" + "  ".join(f"{data['matrix']['cells'][m][t]:>10}" for t in data["tasks"]))
            else:
                print(f"{data['coverage']['scenarios']} scenario(s) in the catalog; {len(data['runs'])} finished run(s)")
                for r in data["runs"]:
                    print(f"  {r['id']}  {r['status']}")
            return 0
        if args.command in ("status", "selftest"):
            folders = dict(data_dir=args.data, models_dir=args.models, registry_dir=args.registry, graph_dir=args.graph, vault_dir=args.vault)
            if args.command == "status":
                data = stt.ui_status(args.repo, runs_dir=args.runs, **folders)
                print(json.dumps(data, indent=2) if args.json else stt.render_status(data))
                return 0
            data = stt.selftest(args.repo, **folders)
            print(json.dumps(data, indent=2) if args.json else stt.render_selftest(data))
            return 0 if data["verdict"] == stt.PASS else 1
        if args.command in ("runs", "run-status"):
            root = args.repo or st.default_repo_root()
            manager = jb.JobManager(args.runs or os.path.join(os.path.abspath(root), "runs", "ui"), root)
            if args.command == "runs":
                data = manager.list_jobs()
                if args.json:
                    print(json.dumps({"jobs": data}, indent=2))
                else:
                    print(f"{len(data)} job(s)")
                    for j in data:
                        print(f"  {j['id']}  {j['status']}")
                return 0
            job = manager.get_job(args.id)
            if job is None:
                raise st.UiError("job not found")
            if args.json:
                print(json.dumps(dict(job, log=manager.tail_log(args.id)), indent=2))
            else:
                print(f"{job['id']}: {job['status']} (exit code {job['exit_code']})")
            return 0
        if args.command == "families":
            data = md.families(args.modality, args.task, args.data_size)
            if args.json:
                print(json.dumps(data, indent=2))
            else:
                print(f"{len(data['families'])} family(ies)")
                for f in data["families"]:
                    print(f"  {f['modality']:<10} {f['family']:<22} {', '.join(f['tasks'])}")
                for b in data["baselines"]:
                    print(f"  baseline: {b.get('name')} ({b.get('baseline_id')})")
            return 0
        if args.command in ("installed", "check-model"):
            folder = md.resolve_models_dir(args.repo or st.default_repo_root(), args.models)
            if args.command == "installed":
                data = md.installed(folder)
                if args.json:
                    print(json.dumps(data, indent=2))
                elif not data["models_dir_found"]:
                    print("No models folder found.")
                else:
                    print(f"{len(data['models'])} registered model(s); {data['usage']['registered_gb']} GB")
                    for m in data["models"]:
                        print(f"  {m['key']}  {m['format']}  {m['total_gb']} GB")
                return 0
            data = md.check_model(folder, args.key)
            if data is None:
                raise st.UiError("model not found in the registry")
            print(json.dumps(data, indent=2) if args.json else
                  f"{data['key']}: " + ("unchanged" if data["ok"] else "; ".join(data["problems"])))
            return 0 if data["ok"] else 1
        if args.command == "hardware":
            data = md.hardware(args.repo or st.default_repo_root())
            if args.json:
                print(json.dumps(data, indent=2))
            else:
                print(f"cores {data['cpu_logical_cores']}, RAM {data['ram_gb']} GB, free disk {data['disk_free_gb']} GB, GPUs {len(data['gpus'])}")
            return 0
        if args.command in ("datasets", "dataset"):
            folder = ds.resolve_data_dir(args.repo or st.default_repo_root(), args.data)
            if args.command == "datasets":
                listing = ds.list_datasets(folder)
                if args.json:
                    print(json.dumps(listing, indent=2))
                else:
                    print(f"{len(listing['files'])} CSV file(s)")
                    for f in listing["files"]:
                        print(f"  {f['path']}  ({f['bytes']} bytes)")
                return 0
            rec = ds.dataset_detail(folder, args.path)
            if rec is None:
                raise st.UiError("dataset not found in the data folder")
            if args.json:
                print(json.dumps(rec, indent=2))
            else:
                print(f"{rec['path']}: {rec['status']}")
                for c in rec["checks"]:
                    print(f"  {c['status']:<4} {c['check']}: {c['detail']}")
            return 0
        if args.command == "competitions":
            data = ds.list_competitions(args.repo or st.default_repo_root())
            if args.json:
                print(json.dumps(data, indent=2))
            else:
                for c in data["competitions"]:
                    print(f"{c['file']}: {c.get('name') or c.get('error')}")
                    for k in ds.COMPETITION_KEYS:
                        if k in c:
                            print(f"  {k}: {c[k]}")
            return 0
        ov = st.project_overview(args.repo)
        if args.command == "overview":
            print(json.dumps(ov, indent=2) if args.json else st.render_overview_text(ov))
            return 0
        if args.command == "check":
            print(f"roadmap found: {ov['roadmap_found']}; stages READY: {ov['ready_count']} of {ov['total']}")
            return 0 if ov["roadmap_found"] else 1
        if args.command == "render":
            if os.path.exists(args.output):
                raise st.UiError("output file already exists (refused)")
            parent = os.path.dirname(os.path.abspath(args.output))
            if not os.path.isdir(parent):
                raise st.UiError("output folder does not exist")
            with open(args.output, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(pages.render_dashboard(ov))
            print(f"Wrote {args.output}")
            return 0
    except st.UiError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0
