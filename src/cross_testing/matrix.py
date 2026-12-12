"""Result matrix, run comparison and report (Stage 17, Phase 17.4).

Reads run folders written by Phase 17.2 (``run.json``, checked for edits)
and the catalog; never changes a run.

* ``build_matrix(run)``: modality x task, every cell the worst step status
  of its scenarios (``PASS`` < ``SKIP`` < ``FAIL``; ``-`` = no scenario;
  ``untested`` = scenarios in the catalog but not in this run), plus every
  edge case with the scenarios that carry it and their worst status.
* ``compare_runs(base, other)``: step status changes, score changes (better
  or worse by the direction of the metric), scenarios added or removed, and
  a verdict ``SAME``, ``IMPROVED``, ``REGRESSION`` or ``DIFFERENT_FIXTURES``
  (the runs used other fixtures, so only statuses are compared).
* ``render_report(run, base=None)`` and ``write_report``: Markdown, written
  to a NEW file only; refused when the text holds an absolute path or a
  secret. Details already in ``run.json`` are shortened, never expanded.

Local only, standard library, no network.
"""

from pathlib import Path

from src.cross_testing import catalog as cat
from src.cross_testing import guard as gd
from src.cross_testing import runner as rn

PHASE_17_4 = "17.4"
MATRIX_SCHEMA = "aica-cross-matrix/1"
COMPARE_SCHEMA = "aica-cross-compare/1"
RANK = {"PASS": 0, "SKIP": 1, "FAIL": 2}
HIGHER_IS_BETTER = {"accuracy": True, "f1": True, "f1_macro": True, "roc_auc": True, "r2": True,
                    "rmse": False, "mae": False}
DEFAULT_TOLERANCE = 1e-6


class MatrixError(ValueError):
    """A matrix, comparison or report cannot be made."""


def _scenario_status(scenario):
    worst = "PASS"
    for step in scenario["steps"]:
        if RANK[step["status"]] > RANK[worst]:
            worst = step["status"]
    return worst


def _worst(statuses):
    return max(statuses, key=lambda s: RANK[s]) if statuses else "PASS"


def build_matrix(run):
    """Matrix of one run record (from ``read_run``). The catalog gives the cells that exist."""
    done = {s["id"]: s for s in run["scenarios"]}
    cells = {m: {t: "-" for t in cat.TASKS} for m in cat.MODALITIES}
    counts = {m: {t: 0 for t in cat.TASKS} for m in cat.MODALITIES}
    for item in cat.SCENARIOS:
        m, t = item["modality"], item["task"]
        counts[m][t] += 1
        if item["id"] in done:
            status = _scenario_status(done[item["id"]])
            cells[m][t] = status if cells[m][t] in ("-", "untested") else _worst([cells[m][t], status])
        elif cells[m][t] == "-":
            cells[m][t] = "untested"
    edge = {}
    for case in cat.EDGE_CASES:
        ids = [s["id"] for s in cat.SCENARIOS if case in s["edge_cases"]]
        ran = [i for i in ids if i in done]
        if not ids:
            status = "none"
        elif not ran:
            status = "untested"
        else:
            status = _worst([_scenario_status(done[i]) for i in ran])
        edge[case] = {"scenarios": ids, "tested": ran, "status": status}
    untested = [s["id"] for s in cat.SCENARIOS if s["id"] not in done]
    return {"schema": MATRIX_SCHEMA, "run_result_sha256": run["result_sha256"], "cells": cells, "counts": counts,
            "edge_cases": edge, "untested_scenarios": untested,
            "extra_scenarios": sorted(set(done) - {s["id"] for s in cat.SCENARIOS})}


def render_matrix(matrix):
    width = max(len(m) for m in cat.MODALITIES)
    lines = ["Result matrix (worst step status per modality and task)",
             " " * width + "  " + "  ".join(f"{t.split('_')[0]:>10}" for t in cat.TASKS)]
    for m in cat.MODALITIES:
        lines.append(f"{m:<{width}}  " + "  ".join(f"{matrix['cells'][m][t]:>10}" for t in cat.TASKS))
    lines.append("Edge cases: " + ", ".join(f"{c} {v['status']}" for c, v in matrix["edge_cases"].items()
                                           if v["status"] != "none"))
    if matrix["untested_scenarios"]:
        lines.append("Not in this run: " + ", ".join(matrix["untested_scenarios"]))
    return "\n".join(lines)


def _steps(run):
    return {(s["id"], st["step"]): st for s in run["scenarios"] for st in s["steps"]}


def _scores(run):
    out = {}
    for s in run["scenarios"]:
        for st in s["steps"]:
            if st["step"] == "score" and st["status"] == "PASS":
                obs = st.get("observations") or {}
                if isinstance(obs.get("value"), (int, float)):
                    out[s["id"]] = (obs.get("metric") or s["metric"], float(obs["value"]))
    return out


def compare_runs(base, other, tolerance=DEFAULT_TOLERANCE):
    """Compare two run records. ``base`` is the earlier run."""
    if tolerance < 0:
        raise MatrixError("tolerance must not be negative")
    same_fixtures = base["fixtures"]["fixtures_sha256"] == other["fixtures"]["fixtures_sha256"]
    a, b = _steps(base), _steps(other)
    changes, regressions, improvements = [], [], []
    for key in sorted(set(a) | set(b)):
        before = a[key]["status"] if key in a else None
        after = b[key]["status"] if key in b else None
        if before == after:
            continue
        row = {"scenario": key[0], "step": key[1], "before": before, "after": after}
        changes.append(row)
        if after is None or (before is not None and RANK[after] > RANK[before]):
            regressions.append(row)
        elif before is None or RANK[after] < RANK[before]:
            improvements.append(row)
    scores = []
    if same_fixtures:
        sa, sb = _scores(base), _scores(other)
        for sid in sorted(set(sa) & set(sb)):
            (metric, x), (metric_b, y) = sa[sid], sb[sid]
            if metric != metric_b or metric not in HIGHER_IS_BETTER:
                continue
            delta = y - x
            if abs(delta) <= tolerance:
                continue
            better = delta > 0 if HIGHER_IS_BETTER[metric] else delta < 0
            row = {"scenario": sid, "metric": metric, "before": x, "after": y, "delta": round(delta, 6),
                   "direction": "better" if better else "worse"}
            scores.append(row)
            (improvements if better else regressions).append(dict(row, step="score"))
    added = sorted({s["id"] for s in other["scenarios"]} - {s["id"] for s in base["scenarios"]})
    removed = sorted({s["id"] for s in base["scenarios"]} - {s["id"] for s in other["scenarios"]})
    if regressions:
        verdict = "REGRESSION"
    elif not same_fixtures:
        verdict = "DIFFERENT_FIXTURES"
    elif improvements:
        verdict = "IMPROVED"
    else:
        verdict = "SAME"
    return {"schema": COMPARE_SCHEMA, "base_result_sha256": base["result_sha256"],
            "other_result_sha256": other["result_sha256"], "same_fixtures": same_fixtures,
            "same_result": base["result_sha256"] == other["result_sha256"], "tolerance": tolerance,
            "status_changes": changes, "score_changes": scores, "regressions": regressions,
            "improvements": improvements, "scenarios_added": added, "scenarios_removed": removed,
            "python": [base.get("python"), other.get("python")], "verdict": verdict}


def render_compare(cmp):
    lines = [f"Run comparison: {cmp['verdict']}  (same fixtures: {cmp['same_fixtures']}, "
             f"identical result: {cmp['same_result']})"]
    for row in cmp["status_changes"]:
        lines.append(f"  status {row['scenario']} / {row['step']}: {row['before']} -> {row['after']}")
    for row in cmp["score_changes"]:
        lines.append(f"  score  {row['scenario']} {row['metric']}: {row['before']} -> {row['after']} ({row['direction']})")
    if cmp["scenarios_added"]:
        lines.append("  added: " + ", ".join(cmp["scenarios_added"]))
    if cmp["scenarios_removed"]:
        lines.append("  removed: " + ", ".join(cmp["scenarios_removed"]))
    if cmp["python"][0] != cmp["python"][1]:
        lines.append(f"  note: Python {cmp['python'][0]} vs {cmp['python'][1]}")
    return "\n".join(lines)


def load(run_dir):
    try:
        return rn.read_run(run_dir)
    except rn.RunError as error:
        raise MatrixError(str(error)) from error


def _cell(text):
    return str(text).replace("|", "/").replace("\n", " ")


def render_report(run, base=None, guard=None, tolerance=DEFAULT_TOLERANCE):
    """Markdown text of a run (matrix, steps, findings), with a comparison when ``base`` is given."""
    matrix = build_matrix(run)
    totals = run["totals"]
    lines = ["# Cross-dataset and cross-modality test report", "",
             f"- Verdict: **{run['verdict']}** (PASS {totals['PASS']}, FAIL {totals['FAIL']}, SKIP {totals['SKIP']})",
             f"- Fixtures: `{run['fixtures']['fixtures_sha256'][:16]}`, seed {run['fixtures']['seed']}",
             f"- Result: `{run['result_sha256'][:16]}`, Python {run.get('python')}, {run.get('system')}"]
    if guard is not None:
        lines.append(f"- Guard: **{guard['verdict']}**" + ("" if guard.get("monitored") else " (static checks only)"))
    lines += ["", "## Result matrix", "", "| modality | " + " | ".join(t.split("_")[0] for t in cat.TASKS) + " |",
              "|---|" + "---|" * len(cat.TASKS)]
    for m in cat.MODALITIES:
        lines.append(f"| {m} | " + " | ".join(matrix["cells"][m][t] for t in cat.TASKS) + " |")
    lines += ["", "## Edge cases", "", "| edge case | status | scenarios |", "|---|---|---|"]
    for case, info in matrix["edge_cases"].items():
        if info["status"] != "none":
            lines.append(f"| {case} | {info['status']} | {_cell(', '.join(info['scenarios']))} |")
    names = run["steps"]
    lines += ["", "## Steps", "", "| scenario | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in run["scenarios"]:
        got = {st["step"]: st["status"] for st in s["steps"]}
        lines.append(f"| {s['id']} | " + " | ".join(got.get(n, "-") for n in names) + " |")
    scores = _scores(run)
    if scores:
        lines += ["", "## Reference baseline scores", "", "These are floors; a real model must beat them.", "",
                  "| scenario | metric | baseline |", "|---|---|---|"]
        for sid, (metric, value) in sorted(scores.items()):
            lines.append(f"| {sid} | {metric} | {value} |")
    findings = [(s["id"], st) for s in run["scenarios"] for st in s["steps"] if st["status"] != "PASS"]
    blocked = {}
    for s in run["scenarios"]:
        for st in s["steps"]:
            if st["step"] == "dataset_intelligence":
                for check in (st.get("observations") or {}).get("blocked_checks", []) or []:
                    blocked.setdefault(check, []).append(s["id"])
    lines += ["", "## Findings", ""]
    if not findings and not blocked:
        lines.append("No failing or skipped step; no readiness block.")
    for sid, st in findings:
        lines.append(f"- {st['status']} {sid} / {st['step']}: {_cell(st['detail'])}")
    for check, ids in sorted(blocked.items()):
        lines.append(f"- Stage 3 readiness BLOCKED by `{check}` in {len(ids)} scenario(s): {', '.join(ids)}")
    if matrix["untested_scenarios"]:
        lines.append("- Not in this run: " + ", ".join(matrix["untested_scenarios"]))
    if base is not None:
        cmp = compare_runs(base, run, tolerance)
        lines += ["", "## Comparison with the earlier run", "",
                  f"- Verdict: **{cmp['verdict']}** (same fixtures: {cmp['same_fixtures']}, identical result: {cmp['same_result']})"]
        for row in cmp["status_changes"]:
            lines.append(f"- {row['scenario']} / {row['step']}: {row['before']} -> {row['after']}")
        for row in cmp["score_changes"]:
            lines.append(f"- {row['scenario']} {row['metric']}: {row['before']} -> {row['after']} ({row['direction']})")
        if cmp["scenarios_added"]:
            lines.append("- added: " + ", ".join(cmp["scenarios_added"]))
        if cmp["scenarios_removed"]:
            lines.append("- removed: " + ", ".join(cmp["scenarios_removed"]))
    return "\n".join(lines) + "\n"


def write_report(text, path):
    """Write the report to a NEW file. Refused if it holds an absolute path or a secret."""
    target = Path(path)
    if target.exists():
        raise MatrixError(f"report file already exists (choose a new one): {target}")
    if gd.fx.ABSOLUTE.search(text) or gd.SECRET.search(text):
        raise MatrixError("the report would hold an absolute path or a secret; nothing was written")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return str(target)
