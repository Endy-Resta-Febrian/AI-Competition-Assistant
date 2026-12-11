"""One-stop Stage 13 report (Phase 13.6).

``run_stage13_report`` reads a folder of runs (and, optionally, the
``split_report.json`` of Phase 13.2) and writes, into one new folder, the
answer to *where does the training work stand?*:

* the runs by status, modality and task;
* run folders that break the contract (Phase 13.1 check);
* the split: policy, seed, counts, leakage result, and whether the split
  manifest is the one the runs were planned with;
* test-split use: which runs scored it (it must be none or the final
  representative run);
* the comparison and the best configuration (Phase 13.5), with the
  files it writes (``comparison.json``, ``best_run.json``,
  ``comparison.md``, ``comparison_evidence.csv``);
* a status and the exact next command.

Reads only; nothing is trained and nothing is changed in the run folders.
Standard library only. Writes ``stage13_report.json`` and
``stage13_summary.md`` (LF).
"""

import json
from pathlib import Path

from src.shared_training import contract
from src.shared_training.comparison import ComparisonError, collect_runs, compare_runs, write_comparison
from src.shared_training.splits import REPORT_SCHEMA

PHASE_13_6 = "13.6"
REPORT_SCHEMA_13_6 = "aica-stage13-report/1"
REPORT_FILE = "stage13_report.json"
SUMMARY_FILE = "stage13_summary.md"
NO_RUNS = "NO_RUNS"
NO_COMPARABLE_RUNS = "NO_COMPARABLE_RUNS"
PROBLEMS = "PROBLEMS"
NEEDS_MORE_SEEDS = "NEEDS_MORE_SEEDS"
READY_FOR_FINAL_TEST = "READY_FOR_FINAL_TEST"
FINAL_TEST_DONE = "FINAL_TEST_DONE"


def _read_split_report(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ComparisonError(f"cannot read the split report: {error}") from error
    if not isinstance(data, dict) or data.get("schema") != REPORT_SCHEMA:
        raise ComparisonError(f"{path} is not a split report ({REPORT_SCHEMA})")
    return data


def _count(items, key):
    result = {}
    for item in items:
        value = item.get(key) or "unknown"
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))


def _quote(path):
    text = str(path)
    return f'"{text}"' if " " in text else text


def build_report(runs_root, dataset=None, split_report=None, runs_root_display=None):
    """Build the report dict (nothing is written)."""
    records = collect_runs(runs_root)
    shown = runs_root_display or str(runs_root)
    problems = []
    for record in records:
        found = contract.check_run_folder(record["folder"])
        for text in found:
            problems.append({"run": record["folder"], "problem": text})
    comparison = compare_runs(records, dataset=dataset)
    split = None
    if split_report:
        data = _read_split_report(split_report)
        leakage = data.get("leakage") or {}
        warns = [c for c in leakage.get("checks", []) if c.get("status") == "WARN"]
        manifest_sha = (data.get("split_manifest") or {}).get("sha256")
        planned_with = sorted({r["manifest_sha256"] for r in records if r.get("manifest_sha256")})
        split = {"policy": data.get("policy"), "seed": data.get("seed"), "counts": data.get("counts"),
                 "leakage_ok": bool(leakage.get("ok")), "leakage_warnings": [c["check"] + ": " + c["detail"]
                                                                              for c in warns],
                 "split_manifest_sha256": manifest_sha,
                 "runs_use_this_manifest": bool(manifest_sha) and planned_with == [manifest_sha]
                 if planned_with else None}
        if not split["leakage_ok"]:
            problems.append({"run": None, "problem": "the split report says the split leaks"})
        if planned_with and not split["runs_use_this_manifest"]:
            problems.append({"run": None, "problem": "the runs were not all planned with this split manifest "
                                                     "(manifest_sha256 differs)"})
    test_runs = [r["folder"] for r in records if r.get("test_evaluated")]
    best = comparison.get("best")
    if not records:
        status = NO_RUNS
    elif problems:
        status = PROBLEMS
    elif not comparison["groups"]:
        status = NO_COMPARABLE_RUNS
    elif test_runs:
        status = FINAL_TEST_DONE
    elif best["confidence"] == "separated" or (best["confidence"] == "only_one_configuration" and best["runs"] >= 3):
        status = READY_FOR_FINAL_TEST
    else:
        status = NEEDS_MORE_SEEDS
    next_steps = []
    if status == NO_RUNS:
        next_steps.append(f"create a run: python -m src.shared_training template > spec.json ; init --spec "
                          f"spec.json --runs-root {_quote(shown)}")
    elif status == PROBLEMS:
        next_steps += [f"fix: {p['problem']}" + (f" ({p['run']})" if p["run"] else "") for p in problems[:5]]
    elif status == NO_COMPARABLE_RUNS:
        next_steps.append("finish at least one run (COMPLETED with a validation summary); see the excluded list "
                          "for the reasons")
    elif status == NEEDS_MORE_SEEDS:
        next_steps.append(f"python -m src.shared_training repeat --run {_quote(best['representative_run'])} "
                          "--seeds 2,3,4 --runs-root " + _quote(shown) + "   (then train and evaluate them)")
    elif status == READY_FOR_FINAL_TEST:
        next_steps.append("score the test split ONCE for the representative run (its spec needs use_test and "
                          "final_test_acknowledged): python -m src.shared_training evaluate --run "
                          f"{_quote(best['representative_run'])} --predictions TEST_PREDICTIONS.csv --split test")
    else:
        next_steps.append("the test split was scored: report the result; do not choose a model with it")
    return {"schema": REPORT_SCHEMA_13_6, "phase": PHASE_13_6, "runs_root": str(runs_root), "status": status,
            "runs": {"total": len(records), "by_status": _count(records, "status"),
                     "by_modality": _count(records, "modality"), "by_task": _count(records, "task_type")},
            "contract_problems": problems, "split": split, "test_scored_runs": test_runs,
            "comparison": comparison, "best": best, "next_steps": next_steps}


def render_summary(report):
    lines = ["# Stage 13 report", "", f"Status: **{report['status']}**", "",
             f"Runs: {report['runs']['total']} (" + ", ".join(f"{k} {v}" for k, v in report["runs"]["by_status"]
                                                               .items()) + ")"]
    if report["runs"]["total"]:
        lines.append("By modality: " + ", ".join(f"{k} {v}" for k, v in report["runs"]["by_modality"].items()))
    split = report["split"]
    if split:
        lines += ["", f"Split: policy {split['policy']}, seed {split['seed']}, counts {split['counts']}; "
                      f"leakage {'none found' if split['leakage_ok'] else 'FOUND'}."]
        lines += [f"- warning: {w}" for w in split["leakage_warnings"]]
    comparison = report["comparison"]
    best = report["best"]
    if best:
        key = comparison["key"]
        lines += ["", f"Best on {key['dataset']} by {key['primary_metric']} ({key['direction']} is better): "
                      f"**{best['model']}**, mean {best['mean']:.5g} over {best['runs']} run(s), "
                      f"confidence `{best['confidence']}`."] + [f"- {r}" for r in best["reasons"]]
    if report["test_scored_runs"]:
        lines += ["", f"Test split scored for {len(report['test_scored_runs'])} run(s)."]
    if report["contract_problems"]:
        lines += ["", "Contract problems:"] + [f"- {p['problem']}" for p in report["contract_problems"][:10]]
    for text in comparison.get("warnings", []):
        lines.append(f"- warning: {text}")
    lines += ["", "Next:"] + [f"- {s}" for s in report["next_steps"]]
    return "\n".join(lines) + "\n"


def run_stage13_report(runs_root, output_dir, dataset=None, split_report=None):
    """Build the report and write it (and the comparison files) into a new or empty folder."""
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ComparisonError(f"output folder must be new or empty: {out}")
    report = build_report(runs_root, dataset, split_report)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    if report["comparison"]["groups"]:
        files += [Path(p).name for p in write_comparison(report["comparison"], out)]
    (out / REPORT_FILE).write_bytes((json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
                                    .encode("utf-8"))
    (out / SUMMARY_FILE).write_bytes(render_summary(report).encode("utf-8"))
    report["files"] = sorted(files + [REPORT_FILE, SUMMARY_FILE])
    return report
