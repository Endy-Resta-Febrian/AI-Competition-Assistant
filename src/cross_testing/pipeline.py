"""One-stop status of Stage 17 (Phase 17.6).

``crosstest_status`` reads, side by side: the scenario catalog (17.1), a
fixtures folder (17.1), a run (17.2), its guard (17.3), the result matrix and
an optional comparison with an earlier run (17.4). It READS ONLY and answers:
what is the state, and is this run enough evidence that the system works on
every scenario (``ready``)? ``ready`` needs all of: a valid catalog, fixtures
that verify, a run that covers every scenario with no FAIL step, a guarded
run (the stages were watched) without a guard FAIL, and a repeat run that
gave the same result.

Counts, statuses and relative names only: no cell value, no absolute path.
"""

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx
from src.cross_testing import guard as gd
from src.cross_testing import matrix as mx
from src.cross_testing import runner as rn

PHASE_17_6 = "17.6"
STATUS_SCHEMA = "aica-cross-status/1"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_ORDER = {PASS: 0, WARN: 1, FAIL: 2}


def _worse(a, b):
    return a if _ORDER[a] >= _ORDER[b] else b


def crosstest_status(fixtures_dir=None, run_dir=None, base_run_dir=None, deep=False):
    """The state of Stage 17 as a dict. Reads only; never raises for a bad folder (it reports FAIL)."""
    problems = cat.validate_catalog()
    coverage = cat.coverage()
    status = {"schema": STATUS_SCHEMA, "phase": PHASE_17_6,
              "catalog": {"scenarios": coverage["scenarios"], "problems": problems,
                          "modalities_missing": coverage["modalities_missing"], "tasks_missing": coverage["tasks_missing"]},
              "fixtures": None, "run": None, "matrix": None, "guard": None, "compare": None}
    verdict = FAIL if problems or coverage["modalities_missing"] or coverage["tasks_missing"] else PASS
    criteria = {"catalog_valid": not problems and not coverage["modalities_missing"] and not coverage["tasks_missing"],
                "fixtures_verify": False, "run_covers_all": False, "run_has_no_fail": False,
                "guard_watched": False, "guard_no_fail": False, "repeat_same_result": False}
    if fixtures_dir is not None:
        report = fx.check_fixtures(fixtures_dir, deep=deep)
        status["fixtures"] = {"verdict": report["verdict"], "scenarios": len(report.get("scenarios", [])),
                              "files": report.get("files", 0), "seed": report.get("seed"), "deep": bool(deep),
                              "fixtures_sha256": report.get("fixtures_sha256"), "problems": report["problems"][:10]}
        criteria["fixtures_verify"] = report["verdict"] == PASS
        if report["verdict"] != PASS:
            verdict = FAIL
    record = None
    if run_dir is not None:
        try:
            record = rn.read_run(run_dir)
        except rn.RunError as error:
            status["run"] = {"verdict": FAIL, "error": str(error)}
            verdict = FAIL
    if record is not None:
        matrix = mx.build_matrix(record)
        status["run"] = {"verdict": record["verdict"], "totals": record["totals"],
                         "result_sha256": record["result_sha256"], "scenarios_run": len(record["scenarios"]),
                         "steps": record["steps"], "python": record.get("python"), "system": record.get("system")}
        status["matrix"] = {"untested_scenarios": matrix["untested_scenarios"],
                            "not_pass_cells": sorted(f"{m}/{t}={s}" for m, row in matrix["cells"].items()
                                                     for t, s in row.items() if s not in ("PASS", "-")),
                            "edge_cases_not_pass": sorted(c for c, v in matrix["edge_cases"].items()
                                                          if v["status"] not in ("PASS", "none"))}
        criteria["run_covers_all"] = not matrix["untested_scenarios"] and set(record["steps"]) == set(rn.STEP_NAMES)
        criteria["run_has_no_fail"] = record["totals"]["FAIL"] == 0
        if not criteria["run_has_no_fail"]:
            verdict = FAIL
        elif not criteria["run_covers_all"]:
            verdict = _worse(verdict, WARN)
        try:
            guard = gd.guard_status(run_dir, fixtures_dir)
        except gd.GuardError as error:
            guard = {"monitored": False, "verdict": FAIL, "checks": [{"check": "guard_report", "status": FAIL,
                                                                        "detail": str(error)}]}
        by = {c["check"]: c["status"] for c in guard["checks"]}
        status["guard"] = {"verdict": guard["verdict"], "monitored": guard["monitored"], "checks": by}
        criteria["guard_watched"] = bool(guard["monitored"])
        criteria["guard_no_fail"] = guard["verdict"] != FAIL
        criteria["repeat_same_result"] = by.get("determinism") == PASS
        if guard["verdict"] == FAIL:
            verdict = FAIL
        elif guard["verdict"] == WARN or not guard["monitored"]:
            verdict = _worse(verdict, WARN)
        if base_run_dir is not None:
            try:
                comparison = mx.compare_runs(mx.load(base_run_dir), record)
                status["compare"] = {"verdict": comparison["verdict"], "same_result": comparison["same_result"],
                                     "regressions": len(comparison["regressions"]),
                                     "improvements": len(comparison["improvements"])}
                if comparison["verdict"] == "REGRESSION":
                    verdict = FAIL
            except mx.MatrixError as error:
                status["compare"] = {"verdict": FAIL, "error": str(error)}
                verdict = FAIL
    status["criteria"] = criteria
    status["ready"] = all(criteria.values())
    status["verdict"] = verdict
    status["next_steps"] = next_steps(status, fixtures_dir is not None, run_dir is not None)
    return status


def next_steps(status, has_fixtures, has_run):
    steps = []
    if not has_fixtures:
        steps.append("make fixtures: python -m src.cross_testing make --output-dir NEW_DIR")
    if not has_run:
        steps.append("run them under the guard: python -m src.cross_testing run --fixtures DIR --output-dir NEW_DIR --guard --repeat")
    c = status["criteria"]
    if has_run and not c["run_covers_all"]:
        steps.append("the run does not cover every scenario and step; run all of them")
    if has_run and not c["guard_watched"]:
        steps.append("this run was not guarded; run again with --guard")
    if has_run and c["guard_watched"] and not c["repeat_same_result"]:
        steps.append("no passing repeat check; run again with --guard --repeat")
    if has_run and not c["run_has_no_fail"]:
        steps.append("fix the failing steps (python -m src.cross_testing results --run DIR --failures)")
    if status["ready"]:
        steps.append("evidence complete: run the full regression, then mark_stage17_ready")
    steps.append("check your own data: python -m src.cross_testing sweep --data data\\raw")
    return steps


def render_status(status):
    lines = [f"Cross-testing status: {status['verdict']}  (ready for Stage 17 mark: {'yes' if status['ready'] else 'no'})"]
    cat_ = status["catalog"]
    lines.append(f"  catalog   : {cat_['scenarios']} scenarios, "
                 + ("valid" if not cat_["problems"] else f"{len(cat_['problems'])} problem(s)"))
    f = status["fixtures"]
    if f:
        lines.append(f"  fixtures  : {f['verdict']} ({f['scenarios']} scenarios, {f['files']} files, seed {f['seed']}"
                     + (", deep" if f["deep"] else "") + ")")
        lines += [f"              {p}" for p in f["problems"][:5]]
    r = status["run"]
    if r and "error" in r:
        lines.append(f"  run       : FAIL ({r['error']})")
    elif r:
        t = r["totals"]
        lines.append(f"  run       : {r['verdict']} (PASS {t['PASS']}, FAIL {t['FAIL']}, SKIP {t['SKIP']}; "
                     f"{r['scenarios_run']} scenarios; Python {r.get('python')})")
        m = status["matrix"]
        if m["untested_scenarios"]:
            lines.append(f"  matrix    : not in this run: {', '.join(m['untested_scenarios'])}")
        if m["not_pass_cells"]:
            lines.append(f"  matrix    : not PASS: {', '.join(m['not_pass_cells'])}")
    g = status["guard"]
    if g:
        notes = ", ".join(f"{k} {v}" for k, v in g["checks"].items() if v != "PASS")
        lines.append(f"  guard     : {g['verdict']} ({'watched' if g['monitored'] else 'static checks only'}"
                     + (f"; {notes}" if notes else "") + ")")
    c = status["compare"]
    if c:
        lines.append(f"  compare   : {c.get('verdict')}" + (f" ({c['regressions']} regression(s), {c['improvements']} improvement(s))"
                                                             if "regressions" in c else f" ({c.get('error')})"))
    lines.append("  criteria  : " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in status["criteria"].items()))
    lines.append("Next steps:")
    lines += [f"  - {s}" for s in status["next_steps"]]
    return "\n".join(lines)
