"""CLI for model recommendation (Stage 11).

``python -m src.model_recommendation recommend --report FOLDER_OR_JSON [options]``  (Phase 11.1)
``python -m src.model_recommendation families [--modality M] [--task T]``         (Phase 11.2)
``python -m src.model_recommendation baselines --modality M --task T [--data-size S]``  (Phase 11.2)
``recommend ... --gpu-tflops N --cpu-tflops N --no-training-plan``                (Phase 11.3)
``recommend ... --evidence-root DIR --evidence-file F --portfolio N --time-budget-hours H``  (Phase 11.4)
``python -m src.model_recommendation evidence --evidence-root DIR [--evidence-file F] [--metric M]``  (Phase 11.4)
``python -m src.model_recommendation decide --recommendation DIR --model REPO --output-dir DIR [...]``  (Phase 11.5)
``python -m src.model_recommendation verify --decision DIR``                      (Phase 11.5)
``python -m src.model_recommendation report [Stage 10 options] --output-dir DIR [Stage 11 options]``  (Phase 11.6)

Reads a Phase 10.6 model discovery report; never goes online, never
downloads or installs anything. ``report`` runs Stage 10 first, which is
offline too unless you pass its ``--online`` option.
"""

import argparse
import json
import sys
from pathlib import Path

from src.model_recommendation.decision import DecisionError, decide, verify_decision
from src.model_recommendation.evidence import (
    DEFAULT_EVIDENCE_WEIGHT,
    EvidenceError,
    collect_evidence,
    summarize_evidence,
)
from src.model_recommendation.knowledge_base import (
    DATA_SIZES,
    KnowledgeError,
    baseline_dicts,
    list_families,
)
from src.model_recommendation.pipeline import run_pipeline
from src.model_recommendation.recommender import (
    DEFAULT_ALTERNATIVES,
    DEFAULT_BASELINES,
    DEFAULT_MODE,
    DEFAULT_OBJECTIVE,
    DEFAULT_PROVISIONAL,
    MODES,
    OBJECTIVES,
    RecommendationConfig,
    RecommendationError,
    recommend_from_file,
    render_recommendation,
    write_recommendation,
)
from src.model_recommendation.training_strategy import DEFAULT_CPU_TFLOPS, DEFAULT_GPU_TFLOPS, baseline_hint


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.model_recommendation",
        description="Stage 11 model recommendation from a Stage 10 (Phase 10.6) discovery report. "
                    "Offline; nothing is downloaded or installed.")
    sub = parser.add_subparsers(dest="command")
    rec = sub.add_parser("recommend", help="recommend a model from a Phase 10.6 report")
    rec.add_argument("--report", required=True,
                     help="model_discovery_report.json or the folder that contains it")
    _recommend_arguments(rec, "--mode")
    rec.add_argument("--output-dir", help="NEW or empty folder for model_recommendation.json/.md")
    rec.add_argument("--json", action="store_true", help="print JSON instead of the Markdown summary")
    sub.add_parser("objectives", help="show the objective weight presets")
    run = sub.add_parser("report", allow_abbrev=False,
                         help="one-stop run: Stage 10 report + Stage 11 recommendation in one folder (Phase 11.6)",
                         description="Runs the Stage 10 combined report (every unknown option, for example "
                                     "--modality, --task, --policy, --online, --mode, is passed to Stage 10) "
                                     "and the Stage 11 recommendation. Use --target-mode for the Stage 11 "
                                     "planned use.")
    run.add_argument("--from-discovery-report",
                     help="use an existing Phase 10.6 report instead of running Stage 10")
    _recommend_arguments(run, "--target-mode")
    run.add_argument("--output-dir", required=True,
                     help="NEW or empty folder (discovery/, recommendation/, stage11_summary.md)")
    dec = sub.add_parser("decide", help="record your model choice and write the Stage 12 install manifest")
    dec.add_argument("--recommendation", required=True, help="model_recommendation.json or its folder")
    choice = dec.add_mutually_exclusive_group(required=True)
    choice.add_argument("--model", help="repo id of the primary or an alternative")
    choice.add_argument("--baseline", help="baseline id (non-pretrained) instead of a model")
    dec.add_argument("--report", help="Stage 10 report (default: the one named in the recommendation)")
    dec.add_argument("--accept-conditions", action="store_true", help="accept every RESTRICTED condition")
    dec.add_argument("--acknowledge-license", action="store_true", help="you read the license text")
    dec.add_argument("--acknowledge-gated", action="store_true", help="you will accept the gated access terms")
    dec.add_argument("--decided-by", help="your name or initials (stays on this machine)")
    dec.add_argument("--note")
    dec.add_argument("--audit-log", help="JSON-lines file that gets one line per decision")
    dec.add_argument("--dry-run", action="store_true", help="run the checks only; write nothing")
    dec.add_argument("--output-dir", required=True, help="NEW or empty folder for the decision files")
    ver = sub.add_parser("verify", help="re-check a decision folder before Stage 12")
    ver.add_argument("--decision", required=True)
    ver.add_argument("--no-sources", action="store_true", help="do not re-hash the recommendation and report")
    ev = sub.add_parser("evidence", help="show local experiment evidence (Phase 11.4)")
    _evidence_arguments(ev)
    fam = sub.add_parser("families", help="offline architecture family profiles (Phase 11.2)")
    fam.add_argument("--modality")
    fam.add_argument("--task")
    base = sub.add_parser("baselines", help="non-pretrained baselines for a task (Phase 11.2)")
    base.add_argument("--modality", required=True)
    base.add_argument("--task", required=True)
    base.add_argument("--data-size", choices=DATA_SIZES)
    base.add_argument("--limit", type=int, default=5)
    return parser


def _recommend_arguments(parser, mode_flag):
    parser.add_argument("--objective", default=DEFAULT_OBJECTIVE, choices=tuple(OBJECTIVES))
    parser.add_argument("--weights-json", help="JSON object with component weights (overrides the objective)")
    parser.add_argument(mode_flag, dest="mode", default=DEFAULT_MODE, choices=MODES,
                        help="planned use (default finetune_full)")
    parser.add_argument("--alternatives", type=int, default=DEFAULT_ALTERNATIVES)
    parser.add_argument("--provisional", type=int, default=DEFAULT_PROVISIONAL)
    parser.add_argument("--no-conditions", action="store_true", help="do not recommend RESTRICTED models")
    parser.add_argument("--commercial-use-required", action="store_true")
    parser.add_argument("--require-local", action="store_true", help="only models whose weights are already local")
    parser.add_argument("--max-parameters", type=int)
    parser.add_argument("--exclude", action="append", default=[], help="repo id to leave out (repeatable)")
    parser.add_argument("--baselines", type=int, default=DEFAULT_BASELINES,
                        help="number of non-pretrained baselines to list (0 = none)")
    parser.add_argument("--no-training-plan", action="store_true", help="leave out the Phase 11.3 training plans")
    parser.add_argument("--gpu-tflops", type=float, default=DEFAULT_GPU_TFLOPS,
                        help="assumed effective GPU speed for the time estimate")
    parser.add_argument("--cpu-tflops", type=float, default=DEFAULT_CPU_TFLOPS,
                        help="assumed effective CPU speed for the time estimate")
    _evidence_arguments(parser)
    parser.add_argument("--evidence-weight", type=float, default=DEFAULT_EVIDENCE_WEIGHT)
    parser.add_argument("--portfolio", type=int, default=3, help="size of the diverse shortlist (0 = none)")
    parser.add_argument("--time-budget-hours", type=float, help="training-time budget for the shortlist")


def _config(args):
    weights = None
    if args.weights_json:
        weights = json.loads(Path(args.weights_json).read_text(encoding="utf-8-sig"))
    return RecommendationConfig(
        objective=args.objective, weights=weights, target_mode=args.mode,
        alternatives=args.alternatives, provisional=args.provisional,
        allow_conditions=not args.no_conditions, commercial_use_required=args.commercial_use_required,
        require_local_weights=args.require_local, max_parameters=args.max_parameters,
        exclude=tuple(args.exclude), baselines=args.baselines,
        training_plans=not args.no_training_plan, gpu_tflops=args.gpu_tflops, cpu_tflops=args.cpu_tflops,
        evidence_weight=args.evidence_weight, portfolio_size=args.portfolio,
        time_budget_hours=args.time_budget_hours)


def _evidence_arguments(parser):
    parser.add_argument("--evidence-root", action="append", default=[],
                        help="folder with experiment run folders, for example artifacts (repeatable)")
    parser.add_argument("--evidence-file", action="append", default=[],
                        help="CSV / JSON with model, metric, value[, split, dataset, pretrained] (repeatable)")
    parser.add_argument("--evidence-metric", help="metric to compare (default: first of macro_f1, f1, ...)")
    parser.add_argument("--evidence-dataset", help="dataset key to compare (default: the one with most runs)")
    parser.add_argument("--allow-test-split", action="store_true", help="also use results on a test split")


def _evidence(args):
    if not args.evidence_root and not args.evidence_file:
        return None
    runs, warnings = collect_evidence(args.evidence_root, args.evidence_file)
    return summarize_evidence(runs, args.evidence_metric, args.evidence_dataset, args.allow_test_split, warnings)


def _print_evidence(summary):
    print(f"metric {summary.metric} ({'higher' if summary.higher_is_better else 'lower'} is better), dataset "
          f"{summary.dataset}: {summary.runs_used} of {summary.runs_total} runs used")
    for family, best in sorted(summary.family_best.items(), key=lambda kv: -summary.family_scores[kv[0]]):
        print(f"  {family}: best {best['value']:g} ({best['model']}, pretrained {best['pretrained']}), "
              f"scaled {summary.family_scores[family]}")
    for run in summary.baseline_runs:
        print(f"  (no family) {run['model']}: {run['value']:g}")
    for warning in summary.warnings:
        print(f"  warning: {warning}")


def _print_families(modality, task):
    items = list_families(modality, task)
    if not items:
        print("no family profile for this modality / task")
        return
    for p in items:
        print(f"{p.family} [{p.modality}] tasks {', '.join(p.tasks)}; {p.params_m[0]}-{p.params_m[1]}M params; "
              f"{p.typical_input}; speed {p.speed}; suits {'/'.join(p.data_sizes)} data")
        print(f"    + {'; '.join(p.strengths)}")
        print(f"    - {'; '.join(p.weaknesses)}")


def _print_baselines(modality, task, data_size, limit):
    items = baseline_dicts(modality, task, data_size, limit)
    if not items:
        print("no non-pretrained baseline for this modality / task")
        return
    for b in items:
        module = f" [project: {b['project_module']}]" if b.get("project_module") else ""
        print(f"{b['baseline_id']}: {b['name']}{module}; speed {b['speed']}; needs {', '.join(b['dependencies'])}")
        print(f"    {b['description']}" + (f" Note: {b['note']}." if b.get("note") else ""))
        hint = baseline_hint(b["baseline_id"])
        if hint:
            print(f"    start: {hint}")


def main(argv=None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "report":
        parser.error("unrecognized arguments: " + " ".join(extra))
    if args.command == "objectives":
        for name, weights in OBJECTIVES.items():
            print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in weights.items()))
        return 0
    if args.command == "decide":
        try:
            decision = decide(args.recommendation, args.output_dir, args.model, args.baseline, args.report,
                              args.accept_conditions, args.acknowledge_license, args.acknowledge_gated,
                              args.decided_by, args.note, args.audit_log, dry_run=args.dry_run)
        except DecisionError as error:
            print(f"Model decision refused: {error}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as error:
            print(f"Model decision error: {error}", file=sys.stderr)
            return 2
        for check in decision["checks"]:
            print(f"{check['status']:<15} {check['check']}: {check['detail']}")
        if args.dry_run:
            print("Dry run: all checks passed; nothing was written.")
        else:
            print(f"Decision recorded in {args.output_dir} (model_decision.json, install_manifest.json, "
                  "model_decision.md). Nothing was downloaded.")
        return 0
    if args.command == "verify":
        problems = verify_decision(args.decision, check_sources=not args.no_sources)
        if problems:
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            return 2
        print("Decision folder OK: hashes match.")
        return 0
    if args.command == "evidence":
        try:
            summary = _evidence(args)
        except (EvidenceError, OSError) as error:
            print(f"Model recommendation error: {error}", file=sys.stderr)
            return 2
        if summary is None:
            print("give --evidence-root and / or --evidence-file", file=sys.stderr)
            return 2
        _print_evidence(summary)
        return 0
    if args.command == "families":
        _print_families(args.modality, args.task)
        return 0
    if args.command == "baselines":
        try:
            _print_baselines(args.modality, args.task, args.data_size, args.limit)
        except KnowledgeError as error:
            print(f"Model recommendation error: {error}", file=sys.stderr)
            return 2
        return 0
    if args.command == "report":
        try:
            run = run_pipeline(args.output_dir, _config(args), extra, args.from_discovery_report, _evidence(args))
        except (RecommendationError, EvidenceError, OSError, ValueError) as error:
            print(f"Model recommendation error: {error}", file=sys.stderr)
            return 2
        print(run["result"].headline())
        print(f"written: {run['recommendation']}")
        print(f"written: {run['summary']}")
        print("Next: read stage11_summary.md, then record your choice with 'decide' (nothing was downloaded).")
        return 0
    if args.command != "recommend":
        parser.print_help()
        return 2
    try:
        config = _config(args)
        result = recommend_from_file(args.report, config, _evidence(args))
        if args.output_dir:
            paths = write_recommendation(result, args.output_dir)
            print(result.headline())
            print(f"written: {paths['result']}")
            print(f"written: {paths['summary']}")
        elif args.json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(render_recommendation(result))
    except (RecommendationError, EvidenceError, OSError, ValueError) as error:
        print(f"Model recommendation error: {error}", file=sys.stderr)
        return 2
    return 0
