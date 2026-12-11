"""CLI for experiment management (Stage 15).

``python -m src.experiment_management env [--no-hardware]``                                       (Phase 15.1)
``python -m src.experiment_management register --registry DIR --kind run|prediction|submission --path FOLDER``
``python -m src.experiment_management scan --registry DIR [--runs-root DIR] [--predictions-root DIR]``
``python -m src.experiment_management sync --registry DIR [--runs-root DIR] [--predictions-root DIR]``
``python -m src.experiment_management tag --registry DIR --item ID [--add T ...] [--remove T ...]``
``python -m src.experiment_management note --registry DIR --item ID --text TEXT``
``python -m src.experiment_management list --registry DIR [--kind K] [--tag T] [--status S]``
``python -m src.experiment_management show --registry DIR --item ID``
``python -m src.experiment_management verify --registry DIR``
``python -m src.experiment_management manifest --kind run|prediction|submission --path FOLDER --output FILE [--models-dir DIR]``
``python -m src.experiment_management verify-manifest --manifest FILE``                          (Phase 15.2)
``python -m src.experiment_management reproduce-steps --manifest FILE``
``python -m src.experiment_management notebook --kind run|prediction|submission --path FOLDER --output FILE.ipynb [--models-dir DIR]``   (Phase 15.3)
``python -m src.experiment_management notebook-check --notebook FILE [FILE ...] [--report FILE]``   (Phase 15.4)
``python -m src.experiment_management lineage --registry DIR [--item ID] [--ledger FILE] [--json]``     (Phase 15.5)
``python -m src.experiment_management query --registry DIR [--tag-all T ...] [--tag-any T ...] [--tag-not T ...] [--kind K] [--status S] [--text WORD] [--descends-from ID]``
``python -m src.experiment_management stale --registry DIR [--ledger FILE]``
``python -m src.experiment_management report --registry DIR --output-dir NEW_DIR [--ledger FILE] [--manifests DIR] [--notebooks DIR] [--runs-root DIR] [--predictions-root DIR]``   (Phase 15.6)

The registry only reads the folders it indexes. Nothing is trained, predicted,
uploaded or executed.
"""

import argparse
import json
import sys
from pathlib import Path

from src.experiment_management import environment as env_mod
from src.experiment_management import lineage as lin
from src.experiment_management import notebook_guard as guard
from src.experiment_management import notebooks as nbk
from src.experiment_management import pipeline as pipe
from src.experiment_management import registry as reg
from src.experiment_management import reproducibility as rp


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.experiment_management",
                                     description="Stage 15 experiment management. Phase 15.1: the registry. "
                                                 "Phase 15.2: reproducibility manifests. "
                                                 "Phase 15.3: notebooks. Phase 15.4: notebook guard. Phase 15.5: lineage, queries, stale records. "
                                                 "Phase 15.6: report.")
    sub = parser.add_subparsers(dest="command")
    ev = sub.add_parser("env", help="print the environment of this machine (local only)")
    ev.add_argument("--no-hardware", action="store_true")
    ev.add_argument("--no-git", action="store_true")
    rg = sub.add_parser("register", help="index one run, prediction or submission folder")
    rg.add_argument("--registry", required=True)
    rg.add_argument("--kind", required=True, choices=reg.KINDS)
    rg.add_argument("--path", required=True)
    for name, text in (("scan", "list what is new or changed (writes nothing)"),
                       ("sync", "register what is new or changed")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--registry", required=True)
        sp.add_argument("--runs-root")
        sp.add_argument("--predictions-root")
    tg = sub.add_parser("tag", help="add or remove tags of an item")
    tg.add_argument("--registry", required=True)
    tg.add_argument("--item", required=True)
    tg.add_argument("--add", nargs="*", default=[])
    tg.add_argument("--remove", nargs="*", default=[])
    nt = sub.add_parser("note", help="add a note to an item")
    nt.add_argument("--registry", required=True)
    nt.add_argument("--item", required=True)
    nt.add_argument("--text", required=True)
    ls = sub.add_parser("list", help="list items")
    ls.add_argument("--registry", required=True)
    ls.add_argument("--kind", choices=reg.KINDS)
    ls.add_argument("--tag")
    ls.add_argument("--status")
    sh = sub.add_parser("show", help="show one item")
    sh.add_argument("--registry", required=True)
    sh.add_argument("--item", required=True)
    vf = sub.add_parser("verify", help="check the hash chain of the registry")
    vf.add_argument("--registry", required=True)
    mf = sub.add_parser("manifest", help="write a reproducibility manifest for one folder (new file only)")
    mf.add_argument("--kind", required=True, choices=reg.KINDS)
    mf.add_argument("--path", required=True)
    mf.add_argument("--output", required=True)
    mf.add_argument("--models-dir")
    vm = sub.add_parser("verify-manifest", help="compare a manifest with the files and machine now (writes nothing)")
    vm.add_argument("--manifest", required=True)
    rs = sub.add_parser("reproduce-steps", help="print the steps to reproduce an item (nothing is run)")
    rs.add_argument("--manifest", required=True)
    nb = sub.add_parser("notebook", help="write a notebook for one folder (new file only; it is never executed)")
    nb.add_argument("--kind", required=True, choices=reg.KINDS)
    nb.add_argument("--path", required=True)
    nb.add_argument("--output", required=True)
    nb.add_argument("--models-dir")
    nc = sub.add_parser("notebook-check", help="check notebooks without running them (secrets, paths, labels, writes)")
    nc.add_argument("--notebook", required=True, nargs="+")
    nc.add_argument("--report")
    ln = sub.add_parser("lineage", help="show how items derive from data, runs and predictions (reads only)")
    ln.add_argument("--registry", required=True)
    ln.add_argument("--item")
    ln.add_argument("--ledger")
    ln.add_argument("--json", action="store_true")
    qy = sub.add_parser("query", help="find items by tags, kind, status, text or descent (reads only)")
    qy.add_argument("--registry", required=True)
    qy.add_argument("--tag-all", nargs="*", default=[])
    qy.add_argument("--tag-any", nargs="*", default=[])
    qy.add_argument("--tag-not", nargs="*", default=[])
    qy.add_argument("--kind", choices=reg.KINDS)
    qy.add_argument("--status")
    qy.add_argument("--text")
    qy.add_argument("--descends-from")
    st = sub.add_parser("stale", help="list records that no longer match their folder or parents (reads only)")
    st.add_argument("--registry", required=True)
    st.add_argument("--ledger")
    rpt = sub.add_parser("report", help="one-stop Stage 15 report into a new folder (reads only)")
    rpt.add_argument("--registry", required=True)
    rpt.add_argument("--output-dir", required=True)
    rpt.add_argument("--ledger")
    rpt.add_argument("--manifests")
    rpt.add_argument("--notebooks")
    rpt.add_argument("--runs-root")
    rpt.add_argument("--predictions-root")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "env":
            print(json.dumps(env_mod.capture_environment(Path.cwd(), hardware=not args.no_hardware,
                                                         git=not args.no_git), indent=2, ensure_ascii=False))
            return 0
        if args.command == "register":
            entry = reg.register(args.registry, args.kind, args.path, Path.cwd())
            print("already registered, nothing changed." if entry is None
                  else f"recorded #{entry['seq']} {entry['event']}: {entry['item']}")
            return 0
        if args.command in ("scan", "sync"):
            if args.command == "scan":
                found = reg.scan(args.registry, args.runs_root, args.predictions_root)
                for key in ("new", "changed"):
                    for row in found[key]:
                        print(f"{key:<8} {row['kind']:<10} {row['item']}  {row['status'] or ''}  {row['path']}")
                for row in found["missing"]:
                    print(f"missing  {row['kind']:<10} {row['item']}  {row['path']}")
                for row in found["invalid"]:
                    print(f"invalid  {row['kind']:<10} {row['problem']}")
                print(f"{len(found['new'])} new, {len(found['changed'])} changed, {found['unchanged']} unchanged, "
                      f"{len(found['invalid'])} invalid, {len(found['missing'])} missing. Nothing was written.")
                return 2 if found["registry_problems"] else 0
            done = reg.sync(args.registry, args.runs_root, args.predictions_root, Path.cwd())
            for row in done["registered"]:
                print(f"{row['event']:<10} {row['kind']:<10} {row['item']}")
            print(f"{len(done['registered'])} recorded, {done['unchanged']} unchanged, {len(done['invalid'])} invalid, "
                  f"{len(done['missing'])} missing.")
            return 0
        if args.command == "tag":
            entry = reg.tag_item(args.registry, args.item, args.add, args.remove)
            print(f"recorded #{entry['seq']} tagged: {args.item}")
            return 0
        if args.command == "note":
            entry = reg.note_item(args.registry, args.item, args.text)
            print(f"recorded #{entry['seq']} noted: {args.item}")
            return 0
        if args.command == "list":
            items, problems = reg.list_items(args.registry, args.kind, args.tag, args.status)
            for item in items:
                facts = item["facts"]
                name = facts.get("run_name") or facts.get("predict_name") or facts.get("name")
                print(f"{item['item']:<24} {item['kind']:<10} {facts.get('status') or facts.get('validation') or '-':<12} "
                      f"{name}  tags: {','.join(item['tags']) or '-'}")
            print(f"{len(items)} item(s)." + (" REGISTRY DOES NOT VERIFY: " + "; ".join(problems) if problems else ""))
            return 2 if problems else 0
        if args.command == "show":
            print(json.dumps(reg.get_item(args.registry, args.item), indent=2, ensure_ascii=False))
            return 0
        if args.command == "verify":
            result = reg.verify_registry(args.registry)
            for problem in result["problems"]:
                print(f"problem: {problem}", file=sys.stderr)
            print(f"{result['entries']} entries; " + ("registry OK." if result["ok"] else "registry does NOT verify."))
            return 0 if result["ok"] else 2
        if args.command == "manifest":
            manifest = rp.build_manifest(args.kind, args.path, Path.cwd(), args.models_dir)
            sha = rp.write_manifest(manifest, args.output)
            print(f"manifest written: {args.output}  sha256 {sha}  gaps: {len(manifest['gaps'])}")
            for gap in manifest["gaps"]:
                print(f"  {gap['severity']:<5} {gap['gap']}: {gap['detail']}")
            return 0
        if args.command == "verify-manifest":
            result = rp.verify_manifest(rp.read_manifest(args.manifest), Path.cwd())
            for row in result["files"]:
                if row["status"] != "OK":
                    print(f"{row['status']:<12} {row['role']}  {row['path']}  {row['detail']}")
            for row in result["environment"]:
                print(f"environment  {row['what']}: {row['old']} -> {row['new']}")
            for gap in result["gaps"]:
                print(f"gap {gap['severity']:<5} {gap['gap']}: {gap['detail']}")
            print(f"verdict: {result['verdict']}")
            return 0 if result["verdict"] in (rp.MATCH, rp.ENV_DIFFERS) else 2
        if args.command == "notebook":
            made = nbk.generate_notebook(args.kind, args.path, args.output, Path.cwd(), args.models_dir)
            print(f"notebook written: {made['path']}  sha256 {made['sha256']}  cells: {made['cells']}")
            for gap in made["gaps"]:
                print(f"  {gap['severity']:<5} {gap['gap']}: {gap['detail']}")
            print("The notebook was not executed. Open it in Jupyter and run the cells yourself.")
            return 0
        if args.command == "notebook-check":
            worst, reports = 0, []
            for name in args.notebook:
                found = guard.check_notebook(name)
                reports.append(found)
                print(f"{found['verdict']:<18} {name}  ({found['cells']} cells, {found['counts']['FAIL']} fail, "
                      f"{found['counts']['WARN']} warn)")
                for item in found["findings"]:
                    where = "file" if item["cell"] is None else f"cell {item['cell']}"
                    print(f"  {item['severity']:<4} {where:<9} {item['check']}: {item['detail']}")
                worst = max(worst, 2 if found["verdict"] == guard.VERDICT_FAIL else 0)
            if args.report:
                body = reports[0] if len(reports) == 1 else {"schema": guard.GUARD_SCHEMA, "reports": reports}
                print(f"report written: {guard.write_guard_report(body, args.report)}")
            print("Nothing was run.")
            return worst
        if args.command == "lineage":
            graph = lin.build_lineage(args.registry, args.ledger, Path.cwd())
            if args.json:
                print(json.dumps(lin.trace(graph, args.item) if args.item else graph, indent=2, ensure_ascii=False))
            else:
                for line in lin.render(graph, args.item):
                    print(line)
            problems = graph["registry_problems"] + graph["ledger_problems"]
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            return 2 if problems else 0
        if args.command == "query":
            found, problems = lin.query_items(args.registry, args.tag_all, args.tag_any, args.tag_not, args.kind,
                                              args.status, args.text, args.descends_from)
            for item in found:
                facts = item["facts"]
                print(f"{item['item']:<24} {item['kind']:<10} {facts.get('status') or facts.get('validation') or '-':<12} "
                      f"{facts.get('run_name') or facts.get('predict_name') or facts.get('name')}  "
                      f"tags: {','.join(item['tags']) or '-'}")
            print(f"{len(found)} item(s)." + (" REGISTRY DOES NOT VERIFY: " + "; ".join(problems) if problems else ""))
            return 2 if problems else 0
        if args.command == "stale":
            report = lin.stale_records(args.registry, Path.cwd(), args.ledger)
            for row in report["items"]:
                if row["status"] != lin.CURRENT:
                    print(f"{row['status']:<9} {row['kind']:<10} {row['item']}  {row['name'] or ''}")
                    for reason in row["reasons"]:
                        print(f"    {reason}")
            for sha in report["ledger_unregistered"]:
                print(f"ledger has a submission that is not in the registry: {sha[:16]}")
            counts = ", ".join(f"{n} {s}" for s, n in report["counts"].items())
            print(counts + ". Nothing was changed.")
            problems = report["registry_problems"] + report["ledger_problems"]
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            bad = problems or any(r["status"] in lin.BAD for r in report["items"])
            return 2 if bad else 0
        if args.command == "report":
            report = pipe.run_stage15_report(args.registry, args.output_dir, args.ledger, args.manifests, args.notebooks,
                                             args.runs_root, args.predictions_root, Path.cwd())
            print(f"status: {report['status']}  items: {report['items']['total']}  "
                  f"stale: {len(report['stale']['items'])}  manifests: {len(report['manifests'])}  "
                  f"notebooks: {len(report['notebooks'])}")
            for step in report["next_steps"]:
                print(f"next: {step}")
            print("files: " + ", ".join(str(Path(args.output_dir) / f) for f in report["files"]))
            return 0
        if args.command == "reproduce-steps":
            for number, step in enumerate(rp.reproduce_steps(rp.read_manifest(args.manifest)), 1):
                print(f"{number}. {step}")
            print("Nothing was run.")
            return 0
    except (reg.RegistryError, OSError, ValueError, KeyError) as error:
        print(f"Experiment error: {error}", file=sys.stderr)
        return 2
    build_parser().print_help()
    return 2
