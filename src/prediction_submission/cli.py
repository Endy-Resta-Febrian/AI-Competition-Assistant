"""CLI for prediction and submission (Stage 14).

``python -m src.prediction_submission template``                                                 (Phase 14.1)
``python -m src.prediction_submission from-source --source RUN_OR_BEST_RUN --test-manifest F --id-column C --output FILE``
``python -m src.prediction_submission validate --spec FILE [--models-dir DIR]``
``python -m src.prediction_submission init --spec FILE --predictions-root DIR [--models-dir DIR]``
``python -m src.prediction_submission check --prediction DIR``
``python -m src.prediction_submission check-predictions --predictions F --test-manifest F --id-column C [--run DIR]``

``python -m src.prediction_submission plan --prediction DIR [--models-dir D] [--hardware FILE | --detect-hardware] [--write]``  (Phase 14.2)
``python -m src.prediction_submission run --prediction DIR --loader package.module:function``       (Phase 14.2)
``python -m src.prediction_submission resume --prediction DIR --loader package.module:function``    (Phase 14.2)
``python -m src.prediction_submission status --prediction DIR``                                      (Phase 14.2)
``python -m src.prediction_submission stop --prediction DIR [--force --reason TEXT]``                (Phase 14.2)
``python -m src.prediction_submission determinism --prediction DIR --loader package.module:function [--sample N]``

``python -m src.prediction_submission map-propose --prediction DIR --sample FILE --id-column C --output FILE [--name N]``  (Phase 14.3)
``python -m src.prediction_submission map-check --prediction DIR --map FILE``                         (Phase 14.3)
``python -m src.prediction_submission map-build --prediction DIR --map FILE``                         (Phase 14.3)

``python -m src.prediction_submission validate-submission --dir SUBMISSION_DIR [--no-write]``       (Phase 14.4)
``python -m src.prediction_submission validate-file --submission F --sample F --id-column C``      (Phase 14.4)

``python -m src.prediction_submission blend-plan --predictions DIR DIR [DIR ...] [--method equal|score|explicit] [--weights W W ...]``  (Phase 14.5)
``python -m src.prediction_submission blend-build --predictions DIR DIR ... --name N --predictions-root DIR [--method ...] [--allow-unscored]``
``python -m src.prediction_submission ledger-add --ledger FILE --dir SUBMISSION_DIR``
``python -m src.prediction_submission ledger-event --ledger FILE --event submitted|scored|note (--dir SUBMISSION_DIR | --submission-sha SHA) [--note T] [--public-score X --metric M]``
``python -m src.prediction_submission ledger-show --ledger FILE`` and ``ledger-verify --ledger FILE``

``python -m src.prediction_submission report --predictions-root DIR --output-dir NEW_DIR [--ledger FILE]``  (Phase 14.6)

The program never predicts by itself: prediction happens in the loader you name
(it loads the weights of the run's checkpoint and returns predict_batch(rows)).
"""

import argparse
import json
import sys
from pathlib import Path

from src.prediction_submission.contract import (
    PredictionError,
    check_prediction_folder,
    check_test_predictions,
    example_spec,
    file_sha256,
    init_prediction,
    load_spec,
    read_test_predictions,
    spec_from_source,
    validate_predict_spec,
)
from src.prediction_submission.inference import (
    check_determinism,
    execute_prediction,
    plan_prediction,
    prediction_status,
    request_stop,
    resume_prediction,
    stop_prediction,
)
from src.prediction_submission.mapping import (
    build_submission_file,
    check_submission_map,
    load_map,
    propose_map,
)
from src.prediction_submission.validation import validate_file, validate_submission, validation_is_current
from src.prediction_submission.blend import create_blend, plan_blend
from src.prediction_submission.ledger import ledger_summary, record_event, record_prepared, verify_ledger
from src.prediction_submission.pipeline import run_stage14_report
from src.shared_training import contract as run_contract


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.prediction_submission",
                                     description="Stage 14 prediction and submission. Phase 14.1 contract, 14.2 inference, 14.3 submission mapping, 14.4 submission validation, 14.5 ledger and blending, 14.6 report.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("template", help="print an example prediction spec")
    fs = sub.add_parser("from-source", help="write a starting spec from a Stage 13 run folder or best_run.json")
    fs.add_argument("--source", required=True)
    fs.add_argument("--test-manifest", required=True)
    fs.add_argument("--id-column", required=True)
    fs.add_argument("--test-name", default="hidden_test")
    fs.add_argument("--name", default="final1")
    fs.add_argument("--output", required=True, help="spec file to write (must not exist)")
    val = sub.add_parser("validate", help="check a prediction spec; writes nothing")
    val.add_argument("--spec", required=True)
    val.add_argument("--models-dir")
    val.add_argument("--no-hash-files", action="store_true", help="do not re-hash the checkpoint and model files")
    ini = sub.add_parser("init", help="validate a spec and create the PLANNED prediction folder")
    ini.add_argument("--spec", required=True)
    ini.add_argument("--predictions-root", required=True)
    ini.add_argument("--models-dir")
    chk = sub.add_parser("check", help="contract check of a prediction folder")
    chk.add_argument("--prediction", required=True)
    cp = sub.add_parser("check-predictions", help="check a test prediction file against the test manifest")
    cp.add_argument("--predictions", required=True)
    cp.add_argument("--test-manifest", required=True)
    cp.add_argument("--id-column", required=True)
    cp.add_argument("--run", help="Stage 13 run folder: gives the task and the labels")
    cp.add_argument("--task")
    cp.add_argument("--labels", help="comma-separated labels the model knows")
    pl = sub.add_parser("plan", help="dry run of a prediction folder (writes only with --write)")
    pl.add_argument("--prediction", required=True)
    pl.add_argument("--models-dir")
    pl.add_argument("--hardware", help="JSON file: ram_gb, gpu_vram_gb, disk_free_gb, cpu_cores")
    pl.add_argument("--detect-hardware", action="store_true", help="detect this machine (local only)")
    pl.add_argument("--write", action="store_true", help="write prediction_plan.json into the folder")
    for name, text in (("run", "start a PLANNED prediction and call the loader"),
                       ("resume", "resume a STOPPED prediction after its last whole batch")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--prediction", required=True)
        sp.add_argument("--loader", required=True, help="package.module:function that loads the model")
        sp.add_argument("--models-dir")
    st = sub.add_parser("status", help="status, progress and determinism of a prediction folder")
    st.add_argument("--prediction", required=True)
    sg = sub.add_parser("stop", help="ask a RUNNING prediction to stop, or mark a dead one STOPPED (--force)")
    sg.add_argument("--prediction", required=True)
    sg.add_argument("--force", action="store_true")
    sg.add_argument("--reason", default="stopped")
    dt = sub.add_parser("determinism", help="predict a sample three ways and compare (repeatable, batch invariant)")
    dt.add_argument("--prediction", required=True)
    dt.add_argument("--loader", required=True)
    dt.add_argument("--sample", type=int, default=16)
    dt.add_argument("--tolerance", type=float, default=1e-6)
    dt.add_argument("--models-dir")
    mp = sub.add_parser("map-propose", help="propose a mapping from the prediction and a sample_submission file")
    mp.add_argument("--prediction", required=True)
    mp.add_argument("--sample", required=True)
    mp.add_argument("--id-column", required=True)
    mp.add_argument("--name", default="sub1")
    mp.add_argument("--output", required=True, help="mapping file to write (must not exist)")
    mc = sub.add_parser("map-check", help="check a mapping against a COMPLETED prediction; writes nothing")
    mc.add_argument("--prediction", required=True)
    mc.add_argument("--map", required=True)
    mb = sub.add_parser("map-build", help="write the submission file in the shape of the sample")
    mb.add_argument("--prediction", required=True)
    mb.add_argument("--map", required=True)
    vs = sub.add_parser("validate-submission", help="guard: validate a built submission against its sources")
    vs.add_argument("--dir", required=True, help="<prediction folder>\\submissions\\<name>")
    vs.add_argument("--no-write", action="store_true", help="do not write submission_validation.json")
    vf = sub.add_parser("validate-file", help="file-only checks of a submission against its sample")
    vf.add_argument("--submission", required=True)
    vf.add_argument("--sample", required=True)
    vf.add_argument("--id-column", required=True)
    for name, text in (("blend-plan", "check a blend and score it on validation; writes nothing"),
                       ("blend-build", "make the blend as a new prediction folder")):
        bp = sub.add_parser(name, help=text)
        bp.add_argument("--predictions", nargs="+", required=True, help="two or more COMPLETED prediction folders")
        bp.add_argument("--method", choices=("equal", "score", "explicit"), default="equal")
        bp.add_argument("--weights", nargs="+", type=float, help="for --method explicit")
        if name == "blend-build":
            bp.add_argument("--name", required=True)
            bp.add_argument("--predictions-root", required=True)
            bp.add_argument("--models-dir")
            bp.add_argument("--allow-unscored", action="store_true")
    la = sub.add_parser("ledger-add", help="record a validated submission as prepared")
    la.add_argument("--ledger", required=True)
    la.add_argument("--dir", required=True)
    le = sub.add_parser("ledger-event", help="record what you report: submitted, scored or note")
    le.add_argument("--ledger", required=True)
    le.add_argument("--event", required=True, choices=("submitted", "scored", "note"))
    le.add_argument("--dir")
    le.add_argument("--submission-sha")
    le.add_argument("--note")
    le.add_argument("--public-score", type=float)
    le.add_argument("--metric")
    for name in ("ledger-show", "ledger-verify"):
        sub.add_parser(name).add_argument("--ledger", required=True)
    rp = sub.add_parser("report", help="one-stop Stage 14 report into a new folder (reads only)")
    rp.add_argument("--predictions-root", required=True)
    rp.add_argument("--output-dir", required=True)
    rp.add_argument("--ledger")
    return parser


def _print_checks(checks):
    for check in checks:
        print(f"{check['status']:<5} {check['check']}: {check['detail']}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            print(json.dumps(example_spec(), indent=2, ensure_ascii=False))
            return 0
        if args.command == "from-source":
            output = Path(args.output)
            if output.exists():
                raise PredictionError(f"output file exists: {output}")
            spec = spec_from_source(args.source, args.test_manifest, args.id_column, args.test_name, args.name,
                                    Path.cwd())
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes((json.dumps(spec, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            print(f"written: {output}")
            print("Run 'validate' next. Nothing was predicted.")
            return 0
        if args.command == "validate":
            result = validate_predict_spec(load_spec(args.spec), args.models_dir, Path.cwd(),
                                           not args.no_hash_files)
            _print_checks(result["checks"])
            print("Spec OK." if result["ok"] else "Spec is NOT valid.")
            return 0 if result["ok"] else 2
        if args.command == "init":
            created = init_prediction(load_spec(args.spec), args.predictions_root, args.models_dir, Path.cwd())
            _print_checks(created["checks"])
            print(f"Prediction folder created (status PLANNED): {created['folder']}")
            print("Nothing was predicted.")
            return 0
        if args.command == "check":
            problems = check_prediction_folder(args.prediction)
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            if not problems:
                print("Prediction folder OK.")
            return 2 if problems else 0
        if args.command == "check-predictions":
            test = Path(args.test_manifest)
            if not test.is_file():
                raise PredictionError(f"test manifest not found: {test}")
            from src.prediction_submission.contract import _read_ids
            columns, ids = _read_ids(test, args.id_column)
            if args.id_column not in columns:
                raise PredictionError(f"id column {args.id_column!r} is not in the test manifest")
            task, labels = args.task, [x for x in (args.labels or "").split(",") if x] or None
            if args.run:
                meta = run_contract.read_metadata(args.run)
                task = task or meta.get("task_type")
                summary = json.loads((Path(args.run) / "validation_summary.json").read_bytes().decode("utf-8-sig"))
                labels = labels or summary.get("labels")
            pred_columns, rows = read_test_predictions(args.predictions)
            result = check_test_predictions(pred_columns, rows, ids, task, labels)
            _print_checks(result["checks"])
            print(f"sha256 {file_sha256(args.predictions)}")
            print("Predictions OK." if result["ok"] else "Predictions are NOT valid.")
            return 0 if result["ok"] else 2
        if args.command == "plan":
            hardware = None
            if args.hardware or args.detect_hardware:
                from src.model_discovery.hardware_fit import detect_hardware, hardware_from_mapping, merge_hardware
                declared = hardware_from_mapping(json.loads(Path(args.hardware).read_bytes().decode("utf-8-sig"))) \
                    if args.hardware else None
                hardware = merge_hardware(detect_hardware(".") if args.detect_hardware else None, declared)
            plan = plan_prediction(args.prediction, args.models_dir, Path.cwd(), hardware, args.write)
            _print_checks(plan["checks"])
            resources = plan.get("resources") or {}
            if resources.get("time") and resources["time"].get("hours_total") is not None:
                print(f"estimated time: about {resources['time']['hours_total']} hours (order of magnitude)")
            for note in resources.get("notes", []):
                print(f"note: {note}")
            if plan.get("file"):
                print(f"plan written: {plan['file']}")
            print("Dry run OK. Nothing was predicted." if plan["ready"] else "Dry run FAILED. Nothing was predicted.")
            return 0 if plan["ready"] else 2
        if args.command in ("run", "resume"):
            action = execute_prediction if args.command == "run" else resume_prediction
            outcome = action(args.prediction, args.loader, models_dir=args.models_dir, base_dir=Path.cwd())
            print(f"status: {outcome['status']}  rows: {outcome['rows_done']}/{outcome['rows']}")
            if outcome.get("error"):
                print(f"reason: {outcome['error']}")
            if outcome.get("sha256"):
                print(f"test_predictions.csv sha256 {outcome['sha256']}")
            return 0 if outcome["status"] == "COMPLETED" else 2
        if args.command == "status":
            print(json.dumps(prediction_status(args.prediction), indent=2, ensure_ascii=False))
            return 0
        if args.command == "stop":
            if args.force:
                stop_prediction(args.prediction, args.reason, force=True)
                print("Marked STOPPED.")
            else:
                print(f"Stop requested: {request_stop(args.prediction)} (the prediction stops after its current batch)")
            return 0
        if args.command == "determinism":
            report = check_determinism(args.prediction, args.loader, args.sample, args.tolerance, Path.cwd(),
                                       args.models_dir)
            if report["status"] == "ERROR":
                print(f"the predictor failed: {report['error']}")
            else:
                for key in ("repeatable", "batch_invariant"):
                    r = report[key]
                    print(f"{key}: {r['status']} (mismatched rows {r['mismatched_rows']}, max probability "
                          f"difference {r['max_probability_difference']:.3g})")
            print(f"determinism: {report['status']}  written: {report['file']}")
            return 0 if report["status"] in ("IDENTICAL", "WITHIN_TOLERANCE") else 2
        if args.command == "map-propose":
            output = Path(args.output)
            if output.exists():
                raise PredictionError(f"output file exists: {output}")
            proposal = propose_map(args.prediction, args.sample, args.id_column, args.name, Path.cwd())
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes((json.dumps(proposal["map"], indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            print(f"written: {output}")
            for note in proposal["notes"]:
                print(f"note: {note}")
            print("Read the mapping, then run map-check. No submission was made.")
            return 0
        if args.command == "map-check":
            result = check_submission_map(load_map(args.map), args.prediction, Path.cwd())
            _print_checks(result["checks"])
            print("Mapping OK." if result["ok"] else "Mapping is NOT valid.")
            return 0 if result["ok"] else 2
        if args.command == "map-build":
            record = build_submission_file(load_map(args.map), args.prediction, Path.cwd())
            print(f"submission written: {record['path']}")
            print(f"rows {record['rows']}  sha256 {record['submission_sha256']}")
            print("Local file only. Nothing was uploaded.")
            return 0
        if args.command == "validate-submission":
            report = validate_submission(args.dir, Path.cwd(), write=not args.no_write)
            _print_checks(report["checks"])
            print(f"validation: {report['status']}  ready: {'yes' if report['ready'] else 'no'}")
            if report.get("file"):
                print(f"report written: {report['file']}")
                ok, reason = validation_is_current(args.dir)
                print(reason)
            return 0 if report["ready"] else 2
        if args.command == "validate-file":
            report = validate_file(args.submission, args.sample, args.id_column)
            _print_checks(report["checks"])
            print(f"validation: {report['status']}  ready: {'yes' if report['ready'] else 'no'}")
            return 0 if report["ready"] else 2
        if args.command in ("blend-plan", "blend-build"):
            if args.command == "blend-plan":
                plan, _ = plan_blend(args.predictions, args.method, args.weights)
                _print_checks(plan["checks"])
                print("Blend OK. Nothing was written." if plan["ok"] else "Blend is NOT possible.")
                return 0 if plan["ok"] else 2
            made = create_blend(args.predictions, args.name, args.predictions_root, args.method, args.weights,
                                args.models_dir, Path.cwd(), args.allow_unscored)
            _print_checks(made["plan"]["checks"])
            print(f"blend folder: {made['folder']}")
            print(f"status: {made['outcome']['status']}")
            return 0 if made["outcome"]["status"] == "COMPLETED" else 2
        if args.command == "ledger-add":
            entry = record_prepared(args.ledger, args.dir, Path.cwd())
            print(f"recorded #{entry['seq']} prepared: {entry['name']} sha256 {entry['submission_sha256']}")
            return 0
        if args.command == "ledger-event":
            sha = args.submission_sha
            if not sha and args.dir:
                from src.prediction_submission.mapping import RECORD_FILE, _read_json
                record = _read_json(Path(args.dir) / RECORD_FILE)
                sha = (record or {}).get("submission_sha256")
            if not sha:
                raise PredictionError("give --dir (a submission folder) or --submission-sha")
            entry = record_event(args.ledger, sha, args.event, args.note, args.public_score, args.metric)
            print(f"recorded #{entry['seq']} {entry['event']} (reported by you; nothing was uploaded)")
            return 0
        if args.command == "ledger-show":
            summary = ledger_summary(args.ledger)
            for row in summary["submissions"]:
                scores = ", ".join(f"{x['score']:g}" for x in row["public_scores"]) or "-"
                primary = (row["validation_primary"] or {}).get("value")
                print(f"{row['state']:<9} {row['name']}  {row['submission_sha256'][:12]}  model {row['model_id']}  "
                      f"validation {primary if primary is not None else '-'}  public {scores}")
            print(f"{summary['entries']} entries; " + ("chain OK" if summary["ok"] else "CHAIN BROKEN: "
                                                       + "; ".join(summary["problems"])))
            return 0 if summary["ok"] else 2
        if args.command == "ledger-verify":
            result = verify_ledger(args.ledger)
            for problem in result["problems"]:
                print(f"problem: {problem}", file=sys.stderr)
            print(f"{result['entries']} entries; " + ("ledger OK." if result["ok"] else "ledger does NOT verify."))
            return 0 if result["ok"] else 2
        if args.command == "report":
            report = run_stage14_report(args.predictions_root, args.output_dir, args.ledger)
            print(f"status: {report['status']}  predictions: {report['predictions']['total']}  "
                  f"submissions: {len(report['submissions'])}")
            for step in report["next_steps"]:
                print(f"next: {step}")
            print("files: " + ", ".join(str(Path(args.output_dir) / f) for f in report["files"]))
            return 0
    except (PredictionError, run_contract.ContractError, OSError, ValueError, KeyError) as error:
        print(f"Prediction error: {error}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2
