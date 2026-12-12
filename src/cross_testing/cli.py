"""CLI for cross-dataset and cross-modality testing (Stage 17).

``python -m src.cross_testing list [--modality M] [--task T] [--tag EDGE] [--json]``     (Phase 17.1)
``python -m src.cross_testing show --scenario ID``
``python -m src.cross_testing coverage [--json]``
``python -m src.cross_testing make --output-dir NEW_DIR [--scenario ID ...] [--seed N]``
``python -m src.cross_testing check --fixtures DIR [--deep] [--json]``
``python -m src.cross_testing run --fixtures DIR --output-dir NEW_DIR [--scenario ID ...] [--step NAME ...]``  (Phase 17.2)
``python -m src.cross_testing results --run DIR [--failures] [--json]``
``python -m src.cross_testing run ... --guard [--repeat]``                                          (Phase 17.3)
``python -m src.cross_testing guard --run DIR [--fixtures DIR] [--json]``
``python -m src.cross_testing matrix --run DIR [--json]``                                          (Phase 17.4)
``python -m src.cross_testing compare --base DIR --other DIR [--tolerance X] [--json]``
``python -m src.cross_testing report --run DIR --output NEW_FILE [--base DIR]``
``python -m src.cross_testing status [--fixtures DIR] [--run DIR] [--base DIR] [--deep] [--json]``   (Phase 17.6)
``python -m src.cross_testing sweep --data DIR [--spec FILE] [--report NEW_FILE] [--json]``          (Phase 17.5)

``list``, ``show``, ``coverage``, ``check`` and ``results`` only read. ``make`` writes the
synthetic datasets into a NEW folder (refused if it exists) and nothing else.
``run`` runs the existing stages on the fixtures and writes only into a NEW run
folder; only its score step reads the test answers. ``run --guard`` watches the
stages (test answers, network, programs, writes outside the run folder) and
writes ``guard_report.json`` into the run folder; ``--repeat`` runs twice and
compares. ``guard``, ``matrix`` and ``compare`` only read; ``report`` writes one new
Markdown file. ``status`` only reads. ``sweep`` only reads your data folder (``--report`` writes one new JSON file).
No network, no AI model, standard library only.
"""

import argparse
import json
import sys

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx
from src.cross_testing import guard as gd
from src.cross_testing import matrix as mx
from src.cross_testing import pipeline as pl
from src.cross_testing import sweep as sw
from src.cross_testing import runner as rn


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.cross_testing",
                                     description="Stage 17 cross-dataset and cross-modality testing. "
                                                 "Phase 17.1: scenario catalog and synthetic fixtures. "
                                                 "Phase 17.2: scenario runner. Phase 17.3: guard. Phase 17.4: matrix, compare, report. Phase 17.5: sweep of your own datasets. Phase 17.6: one-stop status.")
    sub = parser.add_subparsers(dest="command")
    ls = sub.add_parser("list", help="list the scenarios (reads only)")
    ls.add_argument("--modality", choices=cat.MODALITIES)
    ls.add_argument("--task", choices=cat.TASKS)
    ls.add_argument("--tag", choices=cat.EDGE_CASES)
    ls.add_argument("--json", action="store_true")
    sh = sub.add_parser("show", help="show one scenario (reads only)")
    sh.add_argument("--scenario", required=True)
    cv = sub.add_parser("coverage", help="modality x task coverage of the catalog (reads only)")
    cv.add_argument("--json", action="store_true")
    mk = sub.add_parser("make", help="write synthetic datasets into a NEW folder")
    mk.add_argument("--output-dir", required=True)
    mk.add_argument("--scenario", action="append", default=[])
    mk.add_argument("--seed", type=int, default=fx.DEFAULT_SEED)
    ck = sub.add_parser("check", help="verify a fixtures folder (reads only)")
    ck.add_argument("--fixtures", required=True)
    ck.add_argument("--deep", action="store_true", help="also rebuild every file in memory and compare")
    ck.add_argument("--json", action="store_true")
    rr = sub.add_parser("run", help="run the existing stages on the fixtures into a NEW run folder")
    rr.add_argument("--fixtures", required=True)
    rr.add_argument("--output-dir", required=True)
    rr.add_argument("--scenario", action="append", default=[])
    rr.add_argument("--step", action="append", default=[], choices=rn.STEP_NAMES)
    rr.add_argument("--guard", action="store_true", help="watch the stages and write guard_report.json")
    rr.add_argument("--repeat", action="store_true", help="with --guard: run twice and compare (second run in <run>/repeat)")
    rs = sub.add_parser("results", help="show a run (reads only)")
    rs.add_argument("--run", required=True)
    rs.add_argument("--failures", action="store_true", help="list only steps that did not pass")
    rs.add_argument("--json", action="store_true")
    gd_ = sub.add_parser("guard", help="check a run folder, with its guard report if there is one (reads only)")
    gd_.add_argument("--run", required=True)
    gd_.add_argument("--fixtures")
    gd_.add_argument("--json", action="store_true")
    mt = sub.add_parser("matrix", help="modality x task result matrix of a run (reads only)")
    mt.add_argument("--run", required=True)
    mt.add_argument("--json", action="store_true")
    cp = sub.add_parser("compare", help="compare two runs (reads only)")
    cp.add_argument("--base", required=True, help="the earlier run")
    cp.add_argument("--other", required=True)
    cp.add_argument("--tolerance", type=float, default=mx.DEFAULT_TOLERANCE)
    cp.add_argument("--json", action="store_true")
    rp = sub.add_parser("report", help="write a Markdown report of a run into a NEW file")
    rp.add_argument("--run", required=True)
    rp.add_argument("--output", required=True)
    rp.add_argument("--base", help="an earlier run to compare with")
    sp = sub.add_parser("sweep", help="check your own CSV datasets for compatibility (reads only)")
    sp.add_argument("--data", required=True)
    sp.add_argument("--spec", help="JSON with what you know per file (target, task, id_column, sep, encoding)")
    sp.add_argument("--report", help="write the result into a NEW JSON file")
    sp.add_argument("--json", action="store_true")
    st = sub.add_parser("status", help="one-stop status of Stage 17 (reads only)")
    st.add_argument("--fixtures")
    st.add_argument("--run")
    st.add_argument("--base", help="an earlier run to compare with (needs --run)")
    st.add_argument("--deep", action="store_true", help="also rebuild the fixtures in memory and compare")
    st.add_argument("--json", action="store_true")
    return parser


def _progress(scenario_id, result):
    print(f"  {result['status']:<4} {scenario_id} / {result['step']} ({result['seconds']:.1f} s)", flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            rows = cat.list_scenarios(args.modality, args.task, args.tag)
            if args.json:
                print(json.dumps(rows, indent=2, sort_keys=True))
                return 0
            for s in rows:
                print(f"{s['id']:<26} {s['modality']:<10} {s['task']:<26} {s['metric']:<9} "
                      f"train {s['train_rows']:>4} test {s['test_rows']:>3}  {','.join(s['edge_cases']) or '-'}")
            print(f"{len(rows)} scenario(s).")
            return 0
        if args.command == "show":
            print(json.dumps(cat.get_scenario(args.scenario), indent=2, sort_keys=True))
            return 0
        if args.command == "coverage":
            cov = cat.coverage()
            print(json.dumps(cov, indent=2, sort_keys=True) if args.json else cat.render_coverage(cov))
            return 0
        if args.command == "make":
            manifest = fx.make_fixtures(args.output_dir, args.scenario or None, args.seed)
            totals = manifest["totals"]
            print(f"fixtures written: {args.output_dir}  scenarios {totals['scenarios']}, files {totals['files']}, "
                  f"{totals['bytes']} bytes, seed {manifest['seed']}")
            print(f"fixtures_sha256: {manifest['fixtures_sha256']}")
            print("scoring/test_truth.csv in each scenario is for the scorer only; do not give it to a model.")
            return 0
        if args.command == "check":
            report = fx.check_fixtures(args.fixtures, deep=args.deep)
            print(json.dumps(report, indent=2, sort_keys=True) if args.json else fx.render_check(report))
            return 0 if report["verdict"] == "PASS" else 3
        if args.command == "run":
            if args.repeat and not args.guard:
                raise ValueError("--repeat needs --guard")
            if args.guard:
                record, guard = gd.guarded_run(args.fixtures, args.output_dir, args.scenario or None, args.step or None,
                                               repeat=args.repeat, progress=_progress)
            else:
                record, guard = rn.run_scenarios(args.fixtures, args.output_dir, args.scenario or None, args.step or None,
                                                 progress=_progress), None
            print()
            print(rn.render_run(record))
            if guard:
                print(gd.render_guard(guard))
            print(f"run written: {args.output_dir}  (run.json, results.csv" + (", guard_report.json)" if guard else ")"))
            bad = record["verdict"] != "PASS" or (guard and guard["verdict"] == "FAIL")
            return 3 if bad else 0
        if args.command == "guard":
            guard = gd.guard_status(args.run, args.fixtures)
            print(json.dumps(guard, indent=2, sort_keys=True) if args.json else gd.render_guard(guard))
            return 3 if guard["verdict"] == "FAIL" else 0
        if args.command == "results":
            record = rn.read_run(args.run)
            print(json.dumps(record, indent=2, sort_keys=True) if args.json else rn.render_run(record, args.failures))
            return 0 if record["verdict"] == "PASS" else 3
        if args.command == "matrix":
            matrix = mx.build_matrix(mx.load(args.run))
            print(json.dumps(matrix, indent=2, sort_keys=True) if args.json else mx.render_matrix(matrix))
            return 0
        if args.command == "compare":
            result = mx.compare_runs(mx.load(args.base), mx.load(args.other), args.tolerance)
            print(json.dumps(result, indent=2, sort_keys=True) if args.json else mx.render_compare(result))
            return 3 if result["verdict"] == "REGRESSION" else 0
        if args.command == "report":
            run = mx.load(args.run)
            base = mx.load(args.base) if args.base else None
            text = mx.render_report(run, base, gd.guard_status(args.run))
            print(f"report written: {mx.write_report(text, args.output)}")
            return 0
        if args.command == "status":
            if args.base and not args.run:
                raise ValueError("--base needs --run")
            result = pl.crosstest_status(args.fixtures, args.run, args.base, args.deep)
            print(json.dumps(result, indent=2, sort_keys=True) if args.json else pl.render_status(result))
            return 3 if result["verdict"] == "FAIL" else 0
        if args.command == "sweep":
            result = sw.sweep_datasets(args.data, sw.load_spec(args.spec) if args.spec else None)
            print(json.dumps(result, indent=2, sort_keys=True) if args.json else sw.render_sweep(result))
            if args.report:
                print(f"report written: {sw.write_sweep_report(result, args.report)}")
            return 3 if result["verdict"] == "FAIL" else 0
    except (cat.CatalogError, fx.FixtureError, rn.RunError, gd.GuardError, mx.MatrixError, sw.SweepError, OSError, ValueError) as error:
        print(f"Cross-testing error: {error}", file=sys.stderr)
        return 2
    build_parser().print_help()
    return 2
