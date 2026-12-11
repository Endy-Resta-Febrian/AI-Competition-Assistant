"""CLI for shared training (Stage 13).

``python -m src.shared_training template [--task T] [--modality M]``                         (Phase 13.1)
``python -m src.shared_training from-decision --decision DIR --task T --modality M --dataset-name N --manifest F --output FILE``  (Phase 13.1)
``python -m src.shared_training validate --spec FILE [--models-dir DIR]``                      (Phase 13.1)
``python -m src.shared_training init --spec FILE --runs-root DIR [--models-dir DIR]``          (Phase 13.1)
``python -m src.shared_training check --run DIR``                                               (Phase 13.1)

``python -m src.shared_training split --manifest F --policy P --seed N --ratios 0.8,0.1,0.1 --output-dir DIR [...]``  (Phase 13.2)
``python -m src.shared_training leakage --manifest F [--split-column split] [--json] [...]``    (Phase 13.2)

``python -m src.shared_training evaluate --predictions F (--run DIR | --task T) [--split validation] [...]``  (Phase 13.3)

``python -m src.shared_training plan (--run DIR | --spec FILE) [--models-dir D] [--hardware FILE | --detect-hardware] [--write]``  (Phase 13.4)
``python -m src.shared_training run --run DIR --runner package.module:function``                    (Phase 13.4)
``python -m src.shared_training resume --run DIR --runner package.module:function``                 (Phase 13.4)
``python -m src.shared_training stop --run DIR [--now] [--force] [--reason TEXT]``                  (Phase 13.4)
``python -m src.shared_training status --run DIR``                                                  (Phase 13.4)

``python -m src.shared_training compare --runs-root DIR [--dataset N] [--task T] [--metric M] [--output-dir DIR]``  (Phase 13.5)
``python -m src.shared_training repeat --run DIR --seeds 1,2,3 [--output-dir DIR] [--runs-root DIR]``             (Phase 13.5)

``python -m src.shared_training report --runs-root DIR --output-dir DIR [--dataset N] [--split-report F]``     (Phase 13.6)

Phases 13.1 to 13.6 validate, prepare, split, score and manage runs; this
program never trains: training happens in the runner you name.
"""

import argparse
import json
import sys
from pathlib import Path

from src.shared_training.contract import (
    MODALITIES,
    TASKS,
    ContractError,
    check_run_folder,
    example_spec,
    file_sha256,
    init_run,
    load_spec,
    spec_from_decision,
    validate_spec,
)
from src.shared_training.adapters import plan_run
from src.shared_training.comparison import (
    ComparisonError,
    collect_runs,
    compare_runs,
    plan_repeats,
    write_comparison,
)
from src.shared_training.evaluation import SUPPORTED_TASKS, EvalError, evaluate_predictions, evaluate_run
from src.shared_training.lifecycle import (
    LifecycleError,
    execute_run,
    request_stop,
    resume_run,
    run_status,
    stop_run,
)
from src.shared_training.pipeline import run_stage13_report
from src.shared_training.splits import (
    DEFAULT_RATIOS,
    POLICIES,
    SplitError,
    check_leakage,
    make_split,
    read_manifest,
    write_split,
)


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.shared_training",
                                     description="Stage 13 shared training. Phases 13.1 (run contract), 13.2 (splits, leakage guard), 13.3 (evaluation), 13.4 (adapters, lifecycle), 13.5 (comparison), 13.6 (report).")
    sub = parser.add_subparsers(dest="command")
    tpl = sub.add_parser("template", help="print an example run spec")
    tpl.add_argument("--task", default="multiclass_classification", choices=tuple(TASKS))
    tpl.add_argument("--modality", default="image", choices=MODALITIES)
    fd = sub.add_parser("from-decision", help="write a starting spec from a Stage 11 decision folder")
    fd.add_argument("--decision", required=True)
    fd.add_argument("--task", required=True, choices=tuple(TASKS))
    fd.add_argument("--modality", required=True, choices=MODALITIES)
    fd.add_argument("--dataset-name", required=True)
    fd.add_argument("--manifest", required=True, help="dataset manifest file (its SHA-256 is computed)")
    fd.add_argument("--run-name", default="run1")
    fd.add_argument("--metric")
    fd.add_argument("--output", required=True, help="spec file to write (must not exist)")
    val = sub.add_parser("validate", help="check a run spec; writes nothing")
    val.add_argument("--spec", required=True)
    val.add_argument("--models-dir")
    val.add_argument("--no-hash-files", action="store_true", help="do not re-hash the registered model files")
    ini = sub.add_parser("init", help="validate a spec and create the PLANNED run folder")
    ini.add_argument("--spec", required=True)
    ini.add_argument("--runs-root", required=True)
    ini.add_argument("--models-dir")
    chk = sub.add_parser("check", help="contract check of a run folder")
    chk.add_argument("--run", required=True)
    spl = sub.add_parser("split", help="deterministic train/validation/test split of a manifest CSV")
    spl.add_argument("--manifest", required=True)
    spl.add_argument("--output-dir", required=True, help="new or empty folder for split_manifest.csv and split_report.json")
    spl.add_argument("--policy", default="random", choices=POLICIES)
    spl.add_argument("--seed", type=int, default=42)
    spl.add_argument("--ratios", default=",".join(f"{r:g}" for r in DEFAULT_RATIOS),
                     help="train,validation,test (add up to 1)")
    _add_columns(spl)
    spl.add_argument("--split-column", default="split")
    leak = sub.add_parser("leakage", help="leakage checks of a manifest that already has a split column")
    leak.add_argument("--manifest", required=True)
    leak.add_argument("--split-column", default="split")
    leak.add_argument("--require-test", action="store_true")
    leak.add_argument("--json", action="store_true")
    _add_columns(leak)
    ev = sub.add_parser("evaluate", help="score a prediction file; with --run the summary is written into the run")
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--run", help="run folder (Phase 13.1); its spec gives the task and the metrics")
    ev.add_argument("--task", choices=SUPPORTED_TASKS, help="task, when there is no --run")
    ev.add_argument("--split", default="validation")
    ev.add_argument("--metric", help="primary metric, when there is no --run")
    ev.add_argument("--positive-label")
    ev.add_argument("--split-manifest", help="split_manifest.csv: ids, splits and labels are checked against it")
    ev.add_argument("--id-column")
    ev.add_argument("--label-column")
    ev.add_argument("--split-column", default="split")
    ev.add_argument("--overwrite", action="store_true", help="replace an existing validation summary of the run")
    ev.add_argument("--output", help="without --run: write the summary JSON here (must not exist)")
    ev.add_argument("--json", action="store_true")
    pl = sub.add_parser("plan", help="dry run: checks, pipeline config and resource estimate; trains nothing")
    pl.add_argument("--run")
    pl.add_argument("--spec")
    pl.add_argument("--models-dir")
    pl.add_argument("--hardware", help="JSON file: ram_gb, gpu_vram_gb, disk_free_gb, cpu_cores")
    pl.add_argument("--detect-hardware", action="store_true", help="detect this machine (local only)")
    pl.add_argument("--write", action="store_true", help="with --run: write training_plan.json into the run folder")
    pl.add_argument("--json", action="store_true")
    for name, text in (("run", "start a PLANNED run and call the runner"), ("resume", "resume a STOPPED run")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--run", required=True)
        sp.add_argument("--runner", required=True, help="package.module:function that trains (receives a context)")
        sp.add_argument("--models-dir")
    st = sub.add_parser("stop", help="ask a running run to stop (default), or mark it STOPPED (--now)")
    st.add_argument("--run", required=True)
    st.add_argument("--now", action="store_true")
    st.add_argument("--force", action="store_true", help="with --now: also when it reported progress recently")
    st.add_argument("--reason", default="stopped by the user")
    stt = sub.add_parser("status", help="status, progress and resume options of a run")
    stt.add_argument("--run", required=True)
    cmp_ = sub.add_parser("compare", help="compare the finished runs under a folder; writes nothing without --output-dir")
    cmp_.add_argument("--runs-root", required=True)
    cmp_.add_argument("--dataset")
    cmp_.add_argument("--modality", choices=MODALITIES)
    cmp_.add_argument("--task", choices=tuple(TASKS))
    cmp_.add_argument("--metric", help="compare only runs whose primary metric is this one")
    cmp_.add_argument("--output-dir", help="write comparison.json, best_run.json, comparison.md, "
                                          "comparison_evidence.csv here (new or empty folder)")
    cmp_.add_argument("--json", action="store_true")
    rep = sub.add_parser("repeat", help="specs (and PLANNED run folders) for more seeds of a run")
    rep.add_argument("--run", required=True)
    rep.add_argument("--seeds", required=True, help="comma-separated whole numbers, e.g. 1,2,3")
    rep.add_argument("--output-dir", help="write the spec files here (new or empty folder)")
    rep.add_argument("--runs-root", help="also create the PLANNED run folders here (and refuse seeds already used)")
    rep.add_argument("--models-dir")
    rp = sub.add_parser("report", help="one-stop report: runs, split, comparison, best run, next step")
    rp.add_argument("--runs-root", required=True)
    rp.add_argument("--output-dir", required=True, help="new or empty folder")
    rp.add_argument("--dataset")
    rp.add_argument("--split-report", help="split_report.json of Phase 13.2")
    return parser


def _add_columns(sub):
    sub.add_argument("--id-column")
    sub.add_argument("--label-column")
    sub.add_argument("--group-column")
    sub.add_argument("--time-column")
    sub.add_argument("--content-column", help="text or hash column: identical values in two splits are a leak")
    sub.add_argument("--hash-files-root", help="folder of the data files; with --path-column their SHA-256 is compared")
    sub.add_argument("--path-column")


def _ratios(text):
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError as error:
        raise SplitError("ratios must look like 0.8,0.1,0.1") from error
    return tuple(values)


def _print_checks(checks):
    for check in checks:
        print(f"{check['status']:<5} {check['check']}: {check['detail']}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            print(json.dumps(example_spec(args.task, args.modality), indent=2, ensure_ascii=False))
            return 0
        if args.command == "from-decision":
            output = Path(args.output)
            if output.exists():
                raise ContractError(f"output file exists: {output}")
            manifest = Path(args.manifest)
            if not manifest.is_file():
                raise ContractError(f"manifest not found: {manifest}")
            dataset = {"name": args.dataset_name, "manifest": str(manifest), "manifest_sha256": file_sha256(manifest)}
            spec = spec_from_decision(args.decision, None, args.task, args.modality, dataset, args.run_name,
                                      args.metric)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes((json.dumps(spec, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            print(f"written: {output}")
            print("Check the model key and the training section, then run 'validate'. Nothing was trained.")
            return 0
        if args.command == "validate":
            spec_path = Path(args.spec)
            result = validate_spec(load_spec(spec_path), args.models_dir, base_dir=Path.cwd(),
                                   check_files=not args.no_hash_files)
            _print_checks(result["checks"])
            print("Spec OK." if result["ok"] else "Spec is NOT valid.")
            return 0 if result["ok"] else 2
        if args.command == "init":
            created = init_run(load_spec(args.spec), args.runs_root, args.models_dir, base_dir=Path.cwd())
            _print_checks(created["checks"])
            print(f"Run folder created (status PLANNED): {created['folder']}")
            print("Nothing was trained.")
            return 0
        if args.command == "check":
            problems = check_run_folder(args.run)
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            if not problems:
                print("Run folder OK.")
            return 2 if problems else 0
        if args.command == "split":
            report = write_split(args.manifest, args.output_dir, args.policy, args.seed, _ratios(args.ratios),
                                 args.id_column, args.label_column, args.group_column, args.time_column,
                                 args.content_column, args.split_column, args.hash_files_root, args.path_column)
            _print_checks(report["leakage"]["checks"])
            print("counts: " + ", ".join(f"{k} {v}" for k, v in report["counts"].items()))
            print(f"written: {Path(args.output_dir) / 'split_manifest.csv'} and split_report.json")
            print("Nothing was trained.")
            return 0
        if args.command == "leakage":
            columns, rows = read_manifest(args.manifest, args.id_column)
            if args.split_column not in columns:
                raise SplitError(f"the manifest has no {args.split_column!r} column")
            assignment = make_split(columns, rows, "manifest", 0, DEFAULT_RATIOS, split_column=args.split_column)
            result = check_leakage(rows, assignment, args.label_column, args.group_column, args.time_column,
                                   args.content_column, args.hash_files_root, args.path_column, args.require_test)
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                _print_checks(result["checks"])
                print("No leakage found." if result["ok"] else "LEAKAGE FOUND.")
            return 0 if result["ok"] else 2
        if args.command == "evaluate":
            if bool(args.run) == bool(args.task):
                raise EvalError("give either --run or --task")
            if args.run:
                summary = evaluate_run(args.run, args.predictions, args.split, args.split_manifest, args.id_column,
                                       args.split_column, args.label_column, args.positive_label, args.overwrite)
            else:
                summary = evaluate_predictions(args.predictions, args.task, args.split, args.metric, (),
                                               args.positive_label, args.split_manifest, args.id_column,
                                               args.split_column, args.label_column)
                if args.output:
                    target = Path(args.output)
                    if target.exists():
                        raise EvalError(f"output file exists: {target}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes((json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            if args.json:
                print(json.dumps(summary, indent=2, ensure_ascii=False))
                return 0
            _print_checks(summary["checks"])
            print(f"{summary['task_type']} / {summary['evaluation_split']} / {summary['rows']} rows")
            for name, value in summary["metrics"].items():
                mark = "*" if summary["primary"] and summary["primary"]["name"] == name else " "
                print(f" {mark} {name:<20} {value:.6g}   [{summary['metric_sources'][name]}]")
            for warning in summary["warnings"]:
                print(f"warn  {warning}")
            if args.run:
                print("written: " + ", ".join(summary["files"]) + f" (in {args.run})")
            print("Nothing was trained.")
            return 0
        if args.command == "plan":
            if bool(args.run) == bool(args.spec):
                raise ContractError("give either --run or --spec")
            hardware = None
            if args.hardware or args.detect_hardware:
                from src.model_discovery.hardware_fit import detect_hardware, hardware_from_mapping, merge_hardware
                declared = hardware_from_mapping(json.loads(Path(args.hardware).read_bytes().decode("utf-8-sig"))) \
                    if args.hardware else None
                hardware = merge_hardware(detect_hardware(".") if args.detect_hardware else None, declared)
            if args.run:
                spec = json.loads((Path(args.run) / "run_spec.json").read_bytes().decode("utf-8-sig"))["spec"]
            else:
                spec = load_spec(args.spec)
            plan = plan_run(spec, args.models_dir, Path.cwd(), hardware, args.run, args.write and bool(args.run))
            if args.json:
                print(json.dumps(plan, indent=2, ensure_ascii=False, default=str))
            else:
                _print_checks(plan["checks"])
                resources = plan.get("resources") or {}
                if resources.get("memory"):
                    print(f"memory: about {resources['memory']['required_gb']} GB ({resources['mode']}, "
                          f"{resources['dtype']}); parameters {resources['parameters']:,} ({resources['parameter_source']})")
                if (resources.get("time") or {}).get("hours_total") is not None:
                    print(f"time: about {resources['time']['hours_total']} h (order of magnitude; {resources['time']['formula']})")
                for note in resources.get("notes", []):
                    print(f"note  {note}")
                print("Dry run OK." if plan["ready"] else "Dry run FAILED.")
                if plan.get("file"):
                    print(f"written: {plan['file']}")
                print("Nothing was trained.")
            return 0 if plan["ready"] else 2
        if args.command in ("run", "resume"):
            action = execute_run if args.command == "run" else resume_run
            outcome = action(args.run, args.runner, models_dir=args.models_dir)
            print(f"run finished with status {outcome['status']}")
            if outcome.get("evaluation"):
                print(f"validation: {outcome['evaluation']['primary']['name']} = "
                      f"{outcome['evaluation']['primary']['value']:.6g} on {outcome['evaluation']['rows']} rows")
            if outcome.get("error"):
                print(f"reason: {outcome['error']}", file=sys.stderr)
            return 0 if outcome["status"] == "COMPLETED" else 2
        if args.command == "stop":
            if args.now:
                stop_run(args.run, args.reason, args.force)
                print("Run marked STOPPED.")
            else:
                print(f"Stop requested: {request_stop(args.run)} (the runner stops at its next check)")
            return 0
        if args.command == "status":
            report = run_status(args.run)
            print(f"{report['run_name']}: {report['status']}" + (" (stop requested)" if report["stop_requested"] else ""))
            state = report["state"]
            if state:
                print(f"epochs done {state['epochs_done']} of {report['max_epochs']}; resumes {state.get('resumes', 0)}; "
                      f"last progress {state['heartbeat_at']}")
                if state["best"]:
                    print(f"best {state['best']['metric']} = {state['best']['value']:.6g} at epoch {state['best']['epoch']}")
            print(f"resume: {report['resume']['reason'] or 'not applicable'}")
            return 0
        if args.command == "compare":
            comparison = compare_runs(collect_runs(args.runs_root), args.dataset, args.modality, args.task,
                                      args.metric)
            written = write_comparison(comparison, args.output_dir) if args.output_dir else []
            if args.json:
                print(json.dumps(comparison, indent=2, ensure_ascii=False, default=str))
                return 0 if comparison["groups"] else 2
            if not comparison["groups"]:
                for warning in comparison["warnings"]:
                    print(f"warn  {warning}")
                for item in comparison["excluded"][:10]:
                    print(f"skip  {item['run_name']}: {item['reason']}")
                return 2
            key = comparison["key"]
            print(f"{key['task_type']} / {key['modality']} / {key['dataset']} / {key['primary_metric']} "
                  f"({key['direction']} is better)")
            for group in comparison["groups"]:
                p = group["primary"]
                std = "n/a" if p["std"] is None else f"{p['std']:.4g}"
                print(f" {group['rank']:>2}. {group['model']:<40} n={p['n']} mean={p['mean']:.5g} std={std}")
            for reason in comparison["best"]["reasons"]:
                print(f"  - {reason}")
            print(f"confidence: {comparison['best']['confidence']}")
            for item in comparison["excluded"][:10]:
                print(f"skip  {item['run_name']}: {item['reason']}")
            for warning in comparison["warnings"]:
                print(f"warn  {warning}")
            if written:
                print("written: " + ", ".join(Path(w).name for w in written) + f" (in {args.output_dir})")
            print("Nothing was trained.")
            return 0
        if args.command == "repeat":
            try:
                seeds = [int(part) for part in args.seeds.split(",")]
            except ValueError as error:
                raise ComparisonError("seeds must look like 1,2,3") from error
            result = plan_repeats(args.run, seeds, args.output_dir, args.runs_root, args.models_dir, Path.cwd())
            for path in result["spec_files"]:
                print(f"spec: {path}")
            for folder in result["run_folders"]:
                print(f"run folder (PLANNED): {folder}")
            print(result["note"])
            print("Nothing was trained.")
            return 0
        if args.command == "report":
            report = run_stage13_report(args.runs_root, args.output_dir, args.dataset, args.split_report)
            print(f"Stage 13 status: {report['status']}")
            print(f"runs: {report['runs']['total']} " + str(report["runs"]["by_status"]))
            if report["best"]:
                best = report["best"]
                print(f"best: {best['model']} mean {best['mean']:.5g} over {best['runs']} run(s) "
                      f"({best['confidence']})")
            for problem in report["contract_problems"][:10]:
                print(f"problem: {problem['problem']}")
            for step in report["next_steps"]:
                print(f"next: {step}")
            print("written: " + ", ".join(report["files"]) + f" (in {args.output_dir})")
            print("Nothing was trained.")
            return 0 if report["status"] in ("READY_FOR_FINAL_TEST", "FINAL_TEST_DONE", "NEEDS_MORE_SEEDS") else 2
    except (ContractError, SplitError, EvalError, LifecycleError, ComparisonError, OSError, ValueError) as error:
        print(f"Shared training error: {error}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2
