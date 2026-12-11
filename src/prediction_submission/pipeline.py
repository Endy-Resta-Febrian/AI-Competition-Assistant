"""One-stop Stage 14 report (Phase 14.6).

``run_stage14_report`` reads a folder of predictions (and, optionally, the
submission ledger) and writes, into one new folder, the answer to *where
does the submission work stand?*:

* the predictions by status, modality and task, and prediction folders that
  break the contract (Phase 14.1 check);
* blends and whether their components and record still match (14.5);
* determinism results kept next to the predictions (14.2);
* the submissions built from each COMPLETED prediction (14.3) with the
  decision of the guard (14.4): ready, WARN reasons, or changed since it was
  judged;
* the ledger (14.5): its chain, what is prepared, submitted and scored, and
  the public score next to the validation score of the same metric;
* a status and the exact next command.

Reads only; nothing is predicted, uploaded or changed. Standard library
only. Writes ``stage14_report.json`` and ``stage14_summary.md`` (LF).
"""

import json
from pathlib import Path

from src.prediction_submission import blend as pb
from src.prediction_submission import contract as pc
from src.prediction_submission import inference as pi
from src.prediction_submission import ledger as pl
from src.prediction_submission import mapping as pm
from src.prediction_submission import validation as pv

PHASE_14_6 = "14.6"
REPORT_SCHEMA = "aica-stage14-report/1"
REPORT_FILE = "stage14_report.json"
SUMMARY_FILE = "stage14_summary.md"
NO_PREDICTIONS = "NO_PREDICTIONS"
PROBLEMS = "PROBLEMS"
NO_COMPLETED_PREDICTIONS = "NO_COMPLETED_PREDICTIONS"
NEEDS_SUBMISSION = "NEEDS_SUBMISSION"
NEEDS_VALIDATION = "NEEDS_VALIDATION"
READY_TO_SUBMIT = "READY_TO_SUBMIT"
WAITING_FOR_SCORE = "WAITING_FOR_SCORE"
SCORED = "SCORED"
PUBLIC_GAP_WARN = 0.1


class ReportError(pc.PredictionError):
    """The report cannot be built or written."""


def _count(items, key):
    result = {}
    for item in items:
        value = item.get(key) or "unknown"
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))


def _quote(path):
    text = str(path)
    return f'"{text}"' if " " in text else text


def find_predictions(root):
    """Prediction folders under ``root`` (a folder that has ``predict_metadata.json``), sorted."""
    root = Path(root)
    if not root.is_dir():
        raise ReportError(f"predictions folder not found: {root}")
    return sorted(p.parent for p in root.rglob(pc.METADATA_FILE))


def build_report(predictions_root, ledger=None, shown=None):
    """Build the report dict (nothing is written)."""
    folders = find_predictions(predictions_root)
    shown = shown or str(predictions_root)
    records, problems, submissions, blends, determinism = [], [], [], [], []
    for folder in folders:
        meta = pc._read_json(folder / pc.METADATA_FILE) or {}
        found = pc.check_prediction_folder(folder)
        for text in found:
            problems.append({"prediction": str(folder), "problem": text})
        records.append({"folder": str(folder), "status": meta.get("status"), "modality": meta.get("modality"),
                        "task_type": meta.get("task_type"), "model_id": meta.get("model_id"),
                        "predict_name": meta.get("predict_name"), "rows": meta.get("test_rows"),
                        "validation_primary": meta.get("validation_primary")})
        if (folder / pb.BLEND_FILE).is_file():
            issues = pb.check_blend_folder(folder)
            blends.append({"prediction": str(folder), "ok": not issues, "issues": issues,
                           "method": (meta.get("blend") or {}).get("method")})
            problems.extend({"prediction": str(folder), "problem": text} for text in issues)
        report = pc._read_json(folder / pi.DETERMINISM_FILE)
        if report:
            determinism.append({"prediction": str(folder), "status": report.get("status")})
        sub_root = folder / pm.SUBMISSIONS_DIR
        for record_file in sorted(sub_root.glob(f"*/{pm.RECORD_FILE}")) if sub_root.is_dir() else []:
            directory = record_file.parent
            record = pc._read_json(record_file) or {}
            issues = pm.check_submission_record(directory)
            report = pc._read_json(directory / pv.VALIDATION_FILE)
            ok, reason = pv.validation_is_current(directory)
            warns = [c["check"] + ": " + c["detail"] for c in (report or {}).get("checks", [])
                     if c.get("status") == "WARN"]
            state = ("CHANGED" if issues else "NOT_VALIDATED" if not report else "READY" if ok
                     else "STALE" if "changed after" in reason else "FAILED")
            submissions.append({"prediction": str(folder), "dir": str(directory), "name": record.get("name"),
                                "submission_sha256": record.get("submission_sha256"), "state": state,
                                "reason": reason if state != "READY" else None, "warnings": warns,
                                "model_id": record.get("model_id")})
            if issues:
                problems.extend({"prediction": str(folder), "problem": f"submission {record.get('name')}: {t}"}
                                for t in issues)
    ledger_info = None
    if ledger:
        summary = pl.ledger_summary(ledger)
        ledger_info = {"file": str(ledger), "ok": summary["ok"], "entries": summary["entries"],
                       "problems": summary["problems"], "submissions": summary["submissions"]}
        if not summary["ok"]:
            problems.extend({"prediction": None, "problem": f"ledger: {t}"} for t in summary["problems"])
    by_sha = {s["submission_sha256"]: s for s in (ledger_info or {}).get("submissions", [])}
    gaps = []
    for entry in (ledger_info or {}).get("submissions", []):
        primary = entry.get("validation_primary") or {}
        for score in entry.get("public_scores", []):
            if primary.get("name") and score.get("metric") == primary["name"] and score["score"] is not None \
                    and isinstance(primary.get("value"), (int, float)):
                gap = score["score"] - primary["value"]
                gaps.append({"name": entry["name"], "metric": primary["name"], "validation": primary["value"],
                             "public": score["score"], "gap": gap, "large": abs(gap) > PUBLIC_GAP_WARN})
    completed = [r for r in records if r["status"] == "COMPLETED"]
    ready = [s for s in submissions if s["state"] == "READY"]
    unrecorded = [s for s in ready if (by_sha.get(s["submission_sha256"]) or {}).get("state") is None]
    unsubmitted = [s for s in ready if (by_sha.get(s["submission_sha256"]) or {}).get("state") == "prepared"]
    unscored = [s for s in ready if (by_sha.get(s["submission_sha256"]) or {}).get("state") == "submitted"]
    scored = [s for s in ready if (by_sha.get(s["submission_sha256"]) or {}).get("state") == "scored"]
    if not records:
        status = NO_PREDICTIONS
    elif problems:
        status = PROBLEMS
    elif not completed:
        status = NO_COMPLETED_PREDICTIONS
    elif not submissions:
        status = NEEDS_SUBMISSION
    elif not ready:
        status = NEEDS_VALIDATION
    elif unrecorded or unsubmitted:
        status = READY_TO_SUBMIT
    elif unscored:
        status = WAITING_FOR_SCORE
    else:
        status = SCORED
    steps = []
    if status == NO_PREDICTIONS:
        steps.append("python -m src.prediction_submission from-source --source BEST_RUN_JSON --test-manifest TEST.csv "
                     "--id-column ID --output spec.json ; validate ; init --predictions-root " + _quote(shown))
    elif status == PROBLEMS:
        steps += [f"fix: {p['problem']}" + (f" ({p['prediction']})" if p["prediction"] else "") for p in problems[:5]]
    elif status == NO_COMPLETED_PREDICTIONS:
        steps.append("python -m src.prediction_submission plan --prediction FOLDER ; run --prediction FOLDER "
                     "--loader package.module:function")
    elif status == NEEDS_SUBMISSION:
        folder = completed[0]["folder"]
        steps.append(f"python -m src.prediction_submission map-propose --prediction {_quote(folder)} --sample "
                     "SAMPLE_SUBMISSION.csv --id-column ID --output map.json ; map-check ; map-build")
    elif status == NEEDS_VALIDATION:
        steps += [f"python -m src.prediction_submission validate-submission --dir {_quote(s['dir'])}"
                  + (f"   ({s['reason']})" if s["reason"] else "") for s in submissions[:3]]
    elif status == READY_TO_SUBMIT:
        for s in (unrecorded or unsubmitted)[:3]:
            steps.append(f"python -m src.prediction_submission ledger-add --ledger LEDGER.jsonl --dir {_quote(s['dir'])}"
                         if s in unrecorded else
                         f"hand {_quote(s['dir'])} in yourself, then: ledger-event --ledger LEDGER.jsonl --event "
                         "submitted --dir " + _quote(s["dir"]))
    elif status == WAITING_FOR_SCORE:
        steps.append("when the competition shows the public score: ledger-event --event scored --public-score X "
                     "--metric NAME --dir " + _quote(unscored[0]["dir"]))
    else:
        steps.append("compare the public scores with the validation scores below; do not tune on the public score")
    return {"schema": REPORT_SCHEMA, "phase": PHASE_14_6, "predictions_root": str(predictions_root), "status": status,
            "predictions": {"total": len(records), "by_status": _count(records, "status"),
                            "by_modality": _count(records, "modality"), "by_task": _count(records, "task_type")},
            "records": records, "contract_problems": problems, "blends": blends, "determinism": determinism,
            "submissions": submissions, "ledger": ledger_info, "public_vs_validation": gaps,
            "counts": {"ready": len(ready), "to_record": len(unrecorded), "to_submit": len(unsubmitted),
                       "waiting_for_score": len(unscored), "scored": len(scored)},
            "next_steps": steps}


def render_summary(report):
    lines = ["# Stage 14 report", "", f"Status: **{report['status']}**", "",
             f"Predictions: {report['predictions']['total']} (" + ", ".join(
                 f"{k} {v}" for k, v in report["predictions"]["by_status"].items()) + ")"]
    if report["predictions"]["total"]:
        lines.append("By modality: " + ", ".join(f"{k} {v}" for k, v in report["predictions"]["by_modality"].items()))
    if report["blends"]:
        lines += ["", "Blends: " + ", ".join(f"{Path(b['prediction']).name} ({b['method']}, "
                                              f"{'OK' if b['ok'] else 'CHANGED'})" for b in report["blends"])]
    if report["determinism"]:
        lines += ["", "Determinism: " + ", ".join(f"{Path(d['prediction']).name} {d['status']}"
                                                   for d in report["determinism"])]
    if report["submissions"]:
        lines += ["", "Submissions:"]
        for s in report["submissions"]:
            lines.append(f"- {s['name']} ({Path(s['prediction']).name}): {s['state']}"
                         + (f" - {s['reason']}" if s["reason"] else ""))
            lines += [f"  - warning: {w}" for w in s["warnings"][:3]]
    ledger = report["ledger"]
    if ledger:
        lines += ["", f"Ledger: {ledger['entries']} entries, " + ("chain OK" if ledger["ok"] else "CHAIN BROKEN")]
    if report["public_vs_validation"]:
        lines += ["", "Public score against validation score (same metric):"]
        for g in report["public_vs_validation"]:
            lines.append(f"- {g['name']} {g['metric']}: validation {g['validation']:.5g}, public {g['public']:.5g} "
                         f"(gap {g['gap']:+.3g})" + (" - large gap: look for overfitting to validation or a shift "
                                                       "in the test data" if g["large"] else ""))
    if report["contract_problems"]:
        lines += ["", "Problems:"] + [f"- {p['problem']}" for p in report["contract_problems"][:10]]
    lines += ["", "Next:"] + [f"- {s}" for s in report["next_steps"]]
    return "\n".join(lines) + "\n"


def run_stage14_report(predictions_root, output_dir, ledger=None):
    """Build the report and write it into a new or empty folder."""
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ReportError(f"output folder must be new or empty: {out}")
    report = build_report(predictions_root, ledger)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_bytes((json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
                                    .encode("utf-8"))
    (out / SUMMARY_FILE).write_bytes(render_summary(report).encode("utf-8"))
    report["files"] = [REPORT_FILE, SUMMARY_FILE]
    return report
