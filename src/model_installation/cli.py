"""CLI for model installation (Stage 12).

``python -m src.model_installation preflight --decision DIR [--models-dir DIR] [--output-dir DIR]``  (Phase 12.1)
``python -m src.model_installation register --decision DIR --models-dir DIR [--allow-pickle] [--dry-run]``  (Phase 12.2)
``python -m src.model_installation list --models-dir DIR``                        (Phase 12.2)
``python -m src.model_installation check --models-dir DIR [--model KEY]``         (Phase 12.2)

``python -m src.model_installation download --decision DIR --models-dir DIR [--online] [--execute]``  (Phase 12.3)

``python -m src.model_installation verify --models-dir DIR [--model KEY] [--smoke] [--record]``  (Phase 12.4)

``python -m src.model_installation usage|remove|clean --models-dir DIR ...``  (Phase 12.5)

``python -m src.model_installation report --decision DIR --models-dir DIR --output-dir DIR [...]``  (Phase 12.6)

Only ``download --online --execute`` uses the network and writes model files;
``register`` only records weights that are already on disk.
"""

import argparse
import json
import sys

from src.model_installation.download import install_model, render_install
from src.model_installation.verify import FAILED, render_verification, verify_model, write_verification
from src.model_installation.pipeline import run_install_report
from src.model_installation.manage import clean_leftovers, disk_usage, remove_model
from src.model_installation.registry import check_registry, list_models, register_local
from src.model_installation.preflight import (
    BLOCKED,
    DEFAULT_DISK_MARGIN,
    DEFAULT_MODELS_DIR,
    InstallationError,
    preflight,
    render_preflight,
    write_preflight,
)


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.model_installation",
                                     description="Stage 12 model installation. Phase 12.1: pre-flight only.")
    sub = parser.add_subparsers(dest="command")
    pre = sub.add_parser("preflight", help="check that a Stage 11 decision can be installed here")
    pre.add_argument("--decision", required=True, help="Stage 11 decision folder (model_decision.json)")
    pre.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="where models will be installed")
    pre.add_argument("--disk-margin", type=float, default=DEFAULT_DISK_MARGIN,
                     help="free space must be this many times the estimated download")
    pre.add_argument("--no-sources", action="store_true", help="do not re-hash the recommendation and report")
    pre.add_argument("--output-dir", help="NEW or empty folder for install_preflight.json/.md")
    pre.add_argument("--json", action="store_true", help="print JSON instead of the Markdown summary")
    reg = sub.add_parser("register", help="register weights that are already on disk (from a decision folder)")
    reg.add_argument("--decision", required=True)
    reg.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    reg.add_argument("--allow-pickle", action="store_true", help="accept .bin / .pt weights (can run code)")
    reg.add_argument("--note")
    reg.add_argument("--dry-run", action="store_true", help="run the checks and hashing; write nothing")
    dl = sub.add_parser("download", help="download the decided model from the Hub (dry-run unless --execute)")
    dl.add_argument("--decision", required=True)
    dl.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    dl.add_argument("--online", action="store_true", help="contact huggingface.co (file list; with --execute: files)")
    dl.add_argument("--execute", action="store_true", help="really download (needs --online)")
    dl.add_argument("--allow-pickle", action="store_true", help="accept .bin / .pt weights (can run code)")
    dl.add_argument("--max-gb", type=float, help="refuse a download larger than this")
    dl.add_argument("--disk-margin", type=float, default=DEFAULT_DISK_MARGIN)
    dl.add_argument("--json", action="store_true")
    ver = sub.add_parser("verify", help="integrity check and smoke test of a registered model (read-only)")
    ver.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ver.add_argument("--model", help="registry key or repo id (default: every registered model)")
    ver.add_argument("--smoke", action="store_true", help="also open the weights with the safetensors library")
    ver.add_argument("--record", action="store_true", help="save the result in the registry entry")
    ver.add_argument("--output-dir", help="NEW or empty folder for model_verification.json/.md (one model only)")
    ver.add_argument("--json", action="store_true")
    rpt = sub.add_parser("report", help="one-stop report: pre-flight, download (if asked), verification")
    rpt.add_argument("--decision", required=True)
    rpt.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    rpt.add_argument("--output-dir", required=True, help="NEW or empty folder for stage12_report.json/.md")
    rpt.add_argument("--online", action="store_true")
    rpt.add_argument("--execute", action="store_true", help="download (needs --online)")
    rpt.add_argument("--allow-pickle", action="store_true")
    rpt.add_argument("--register-local", action="store_true", help="register weights already on disk")
    rpt.add_argument("--smoke", action="store_true")
    rpt.add_argument("--max-gb", type=float)
    use = sub.add_parser("usage", help="disk use of the registered models and leftovers")
    use.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    use.add_argument("--json", action="store_true")
    rem = sub.add_parser("remove", help="remove a registered model (dry-run unless --execute --confirm KEY)")
    rem.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    rem.add_argument("--model", required=True, help="registry key or repo id")
    rem.add_argument("--execute", action="store_true")
    rem.add_argument("--confirm", help="the exact registry key, to confirm --execute")
    rem.add_argument("--allow-extra", action="store_true", help="also delete files that are not in the registry")
    cln = sub.add_parser("clean", help="remove interrupted downloads (*.partial); orphans are only reported")
    cln.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    cln.add_argument("--execute", action="store_true")
    lst = sub.add_parser("list", help="list the registered models")
    lst.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    lst.add_argument("--json", action="store_true")
    chk = sub.add_parser("check", help="re-hash registered files; exit 2 if anything changed")
    chk.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    chk.add_argument("--model", help="registry key or repo id (default: all)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "download":
        try:
            result = install_model(args.decision, args.models_dir, args.online, args.execute, args.allow_pickle,
                                   args.max_gb, args.disk_margin)
        except (InstallationError, OSError, ValueError) as error:
            print(f"Model installation error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render_install(result))
        return 0
    if args.command == "report":
        try:
            report = run_install_report(args.decision, args.models_dir, args.output_dir, args.online, args.execute,
                                        args.allow_pickle, args.register_local, args.smoke, args.max_gb)
        except (InstallationError, OSError, ValueError) as error:
            print(f"Model installation error: {error}", file=sys.stderr)
            return 2
        print(f"Status: {report['status']}")
        print(f"written: {report['files']['report']}")
        print(f"written: {report['files']['summary']}")
        return 2 if report["status"] in (BLOCKED, "INSTALLED_BUT_FAILED_VERIFICATION") else 0
    if args.command == "verify":
        return _verify_command(args)
    if args.command in ("usage", "remove", "clean"):
        return _manage_command(args)
    if args.command in ("register", "list", "check"):
        return _registry_command(args)
    if args.command != "preflight":
        parser.print_help()
        return 2
    try:
        result = preflight(args.decision, args.models_dir, args.disk_margin, check_sources=not args.no_sources)
        if args.output_dir:
            paths = write_preflight(result, args.output_dir)
            print(f"{result['overall']}")
            print(f"written: {paths['result']}")
            print(f"written: {paths['summary']}")
        elif args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(render_preflight(result))
    except (InstallationError, OSError, ValueError) as error:
        print(f"Model installation error: {error}", file=sys.stderr)
        return 2
    return 2 if result["overall"] == BLOCKED else 0


def _registry_command(args):
    try:
        if args.command == "register":
            entry = register_local(args.decision, args.models_dir, args.allow_pickle, args.note, args.dry_run)
            print(f"{'Would register' if args.dry_run else 'Registered'} {entry['key']}: {len(entry['files'])} "
                  f"files, {entry['total_bytes'] / 1024 ** 3:.3f} GB, {entry['format']}, at {entry['path']}")
            print("Nothing was copied or downloaded.")
            return 0
        if args.command == "list":
            rows = list_models(args.models_dir)
            if args.json:
                print(json.dumps(rows, indent=2, ensure_ascii=False))
            elif not rows:
                print("no registered models")
            for row in rows if not args.json else []:
                print(f"{row['key']}: {row['format']}, {row['total_gb']} GB, license {row['license']}, {row['path']}")
            return 0
        results = check_registry(args.models_dir, args.model)
        bad = False
        for key, problems in results.items():
            print(f"{'OK   ' if not problems else 'BAD  '}{key}")
            for problem in problems:
                print(f"       {problem}")
            bad = bad or bool(problems)
        if not results:
            print("no registered models")
        return 2 if bad else 0
    except (InstallationError, OSError, ValueError) as error:
        print(f"Model installation error: {error}", file=sys.stderr)
        return 2


def _verify_command(args):
    try:
        keys = [args.model] if args.model else [row["key"] for row in list_models(args.models_dir)]
        if not keys:
            print("no registered models")
            return 0
        if args.output_dir and len(keys) != 1:
            raise InstallationError("--output-dir needs one model: give --model")
        failed = False
        for key in keys:
            result = verify_model(args.models_dir, key, args.smoke, args.record)
            print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render_verification(result))
            if args.output_dir:
                write_verification(result, args.output_dir)
            failed = failed or result["overall"] == FAILED
        return 2 if failed else 0
    except (InstallationError, OSError, ValueError) as error:
        print(f"Model installation error: {error}", file=sys.stderr)
        return 2


def _manage_command(args):
    gb = 1024 ** 3
    try:
        if args.command == "usage":
            usage = disk_usage(args.models_dir)
            if args.json:
                print(json.dumps(usage, indent=2, ensure_ascii=False))
                return 0
            for row in usage["models"]:
                print(f"{row['key']}: {row['bytes'] / gb:.3f} GB ({row['source']}){'' if row['present'] else ' MISSING'}"
                      f" {row['path']}")
            print(f"registered {usage['registered_bytes'] / gb:.3f} GB, leftovers {usage['leftover_bytes'] / gb:.3f} "
                  f"GB, unregistered folders {usage['orphan_bytes'] / gb:.3f} GB")
            return 0
        if args.command == "remove":
            plan = remove_model(args.models_dir, args.model, args.execute, args.confirm, args.allow_extra)
            action = "Removed" if plan["executed"] else "Would remove"
            print(f"{action} {plan['key']}: {'deletes ' + str(plan['path']) if plan['delete_files'] else 'registry entry only'}"
                  f" ({plan['bytes'] / gb:.3f} GB)")
            for note in plan["notes"]:
                print(f"  note: {note}")
            return 0
        result = clean_leftovers(args.models_dir, args.execute)
        for item in result["removable"]:
            print(f"{'removed' if result['executed'] else 'would remove'}: {item['path']} ({item['bytes']} bytes)")
        for item in result["orphans"]:
            print(f"not in the registry (kept, check it yourself): {item['path']} ({item['bytes']} bytes)")
        if not result["removable"]:
            print("nothing to clean")
        return 0
    except (InstallationError, OSError, ValueError) as error:
        print(f"Model installation error: {error}", file=sys.stderr)
        return 2
