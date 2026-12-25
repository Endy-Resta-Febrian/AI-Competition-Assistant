"""Submission validation and guard (Stage 14, Phase 14.4).

Phase 14.3 writes a submission file. This module decides whether it may
be handed in, and records the decision. Nothing is uploaded and nothing
is changed except one report file.

``validate_submission(submission_dir)`` checks a submission built by
``build_submission_file`` against everything it came from:

* ``record``: the file still has the SHA-256 that was recorded, the
  mapping is unchanged, the sample file and the predictions it came from
  are unchanged;
* ``shape``: the same columns as the sample, in the same order, one row
  per sample row, the same ids in the same order;
* ``cells``: no empty cell and no NaN, inf, None or null in a target column;
* ``numbers``: numeric columns are finite; probability columns are in
  [0, 1] and, when the columns are all the classes, add up to 1;
* ``labels``: a label column holds only labels the mapping or the model
  knows (multilabel: every part);
* ``duplicates``: ids are unique (FAIL); the same answer for every row is a
  WARN (a constant submission is almost never intended);
* ``distribution``: the predicted classes are compared with the classes of
  the validation split of the source run (total variation distance, a class
  that is never predicted, the mean probability of one class); numbers are
  compared with the validation targets (shift of the mean in standard
  deviations, share of values outside the validation range). A shift is a
  WARN, never a FAIL: a test set may truly differ.

The result is ``PASS``, ``WARN`` or ``FAIL``; ``ready`` is false on any
FAIL. It is written to ``submission_validation.json`` next to the
submission with the SHA-256 of the file it judged, so
``validation_is_current`` can tell when the file changed afterwards.

``validate_file`` runs the checks that need only a file and its sample
(shape, cells, numbers, duplicates), for a submission made elsewhere.
Standard library only.
"""

import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import contract as pc
from src.prediction_submission import mapping as pm

PHASE_14_4 = "14.4"
VALIDATION_SCHEMA = "aica-submission-validation/1"
VALIDATION_FILE = "submission_validation.json"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
MISSING_TOKENS = ("", "nan", "none", "null", "inf", "+inf", "-inf", "infinity", "-infinity", "na", "n/a")
TV_WARN = 0.25
RARE_CLASS_SHARE = 0.05
MEAN_SHIFT_WARN = 1.0
OUTSIDE_RANGE_WARN = 0.10
PROB_SHIFT_WARN = 0.25


class ValidationError(pc.PredictionError):
    """The submission cannot be validated."""


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _is_number(text):
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _column_checks(header, rows, id_column, rules, labels, task, allowed):
    """Cell, number, label and duplicate checks shared by ``validate_submission`` and ``validate_file``."""
    checks = []
    targets = [c for c in header if c != id_column]
    index = {c: header.index(c) for c in header}
    empty = {c: sum(1 for r in rows if r[index[c]].strip().lower() in MISSING_TOKENS) for c in targets}
    bad = {c: n for c, n in empty.items() if n}
    checks.append(_check("cells", FAIL if bad else PASS,
                         "empty or NaN/inf cells: " + ", ".join(f"{c} {n}" for c, n in bad.items()) if bad
                         else f"no empty, NaN or inf cell in {len(targets)} target column(s)"))
    ids = [r[index[id_column]] for r in rows]
    duplicate = len(ids) - len(set(ids))
    checks.append(_check("ids", FAIL if duplicate else PASS, f"{duplicate} duplicate id(s)" if duplicate
                         else f"{len(ids)} unique ids"))
    numeric, issues, prob_columns = [], [], []
    for column in targets:
        rule = (rules or {}).get(column) or {}
        values = [r[index[column]] for r in rows]
        if rule.get("from") == "prob":
            prob_columns.append(column)
            floats = []
            for v in values:
                if _is_number(v):
                    floats.append(float(v))
                else:
                    issues.append(f"{column}: {v!r} is not a finite number")
                    break
            if floats and (min(floats) < 0 or max(floats) > 1):
                issues.append(f"{column}: probability outside [0, 1] (min {min(floats):.6g}, max {max(floats):.6g})")
            numeric.append(column)
        elif task == "regression" or (not rules and all(_is_number(v) for v in values[:50])):
            if not all(_is_number(v) for v in values):
                issues.append(f"{column}: not every value is a finite number")
            numeric.append(column)
    if len(prob_columns) > 1 and labels and {(rules[c] or {}).get("label") for c in prob_columns} == set(labels) \
            and task != "multilabel_classification":
        decimals = [rules[c].get("decimals") for c in prob_columns if rules[c].get("decimals") is not None]
        tolerance = max(1e-3, (10 ** -min(decimals)) * len(prob_columns)) if decimals else 1e-3
        try:
            worst = max(abs(sum(float(r[index[c]]) for c in prob_columns) - 1.0) for r in rows)
        except ValueError:
            worst = 0.0
        if worst > tolerance:
            issues.append(f"probabilities of a row add up to {1 + worst:.4g} at worst (tolerance {tolerance:.2g})")
    checks.append(_check("numbers", FAIL if issues else PASS, "; ".join(issues[:4]) or (
        f"{len(numeric)} numeric column(s) are finite" + (", probabilities in [0, 1]" if prob_columns else ""))
        if numeric else "no numeric column"))
    label_issues = []
    for column in targets:
        rule = (rules or {}).get(column) or {}
        if rule.get("from") != "y_pred" or task == "regression" or not allowed:
            continue
        for value in {r[index[column]] for r in rows}:
            parts = [p for p in value.split(str(rule.get("separator", " "))) if p] \
                if task == "multilabel_classification" else [value]
            unseen = [p for p in parts if p not in allowed]
            if unseen:
                label_issues.append(f"{column}: {unseen[0]!r} is not a known label")
                break
    if allowed and any((rules or {}).get(c, {}).get("from") == "y_pred" for c in targets) and task != "regression":
        checks.append(_check("labels", FAIL if label_issues else PASS, "; ".join(label_issues[:3])
                             or f"every label is one of {len(allowed)} known label(s)"))
    constant = []
    if len(rows) > 1:
        for column in targets:
            if len({r[index[column]] for r in rows}) == 1:
                constant.append(column)
    checks.append(_check("constant", WARN if constant else PASS,
                         "the same value in every row: " + ", ".join(constant) if constant
                         else "predictions vary between rows"))
    return checks


def _validation_reference(run_folder):
    """Validation targets of the source run: ``(task_rows)`` as ``[(y_true, probs?)]`` or None."""
    from src.shared_training import evaluation
    path = Path(run_folder) / "predictions_validation.csv"
    if not path.is_file():
        return None
    try:
        _, rows = evaluation.read_predictions(path)
    except evaluation.EvalError:
        return None
    return [r["y_true"] for r in rows if r.get("split", "validation").strip().lower() in ("validation", "val", "valid")]


def _distribution_checks(header, rows, id_column, rules, task, reference):
    checks = []
    if not reference:
        return [_check("distribution", WARN, "the source run kept no validation targets: no distribution check")]
    index = {c: header.index(c) for c in header}
    notes, warned = [], False
    if task == "regression":
        try:
            truth = [float(v) for v in reference]
        except ValueError:
            return [_check("distribution", WARN, "the validation targets are not numbers")]
        mean = sum(truth) / len(truth)
        std = math.sqrt(sum((v - mean) ** 2 for v in truth) / len(truth))
        for column, rule in (rules or {}).items():
            if rule.get("from") != "y_pred":
                continue
            values = [float(r[index[column]]) for r in rows]
            shift = abs(sum(values) / len(values) - mean) / std if std else 0.0
            span = (max(truth) - min(truth)) or 1.0
            outside = sum(1 for v in values if v < min(truth) - 0.1 * span or v > max(truth) + 0.1 * span) / len(values)
            if shift > MEAN_SHIFT_WARN:
                warned = True
                notes.append(f"{column}: the mean moved {shift:.2f} standard deviations from the validation mean")
            if outside > OUTSIDE_RANGE_WARN:
                warned = True
                notes.append(f"{column}: {outside:.0%} of the values are outside the validation range")
        checks.append(_check("distribution", WARN if warned else PASS, "; ".join(notes)
                             or "numbers are in the range and around the mean of the validation targets"))
        return checks
    if task in ("asr", "multilabel_classification"):
        return [_check("distribution", PASS, f"no distribution check for {task}")]
    share = {k: v / len(reference) for k, v in Counter(reference).items()}
    for column, rule in (rules or {}).items():
        values = [r[index[column]] for r in rows]
        if rule.get("from") == "y_pred":
            mapping = rule.get("label_map") or {}
            back = {str(v): k for k, v in mapping.items()}
            predicted = Counter(back.get(v, v) for v in values)
            total = sum(predicted.values())
            labels = set(share) | set(predicted)
            tv = 0.5 * sum(abs(predicted.get(l, 0) / total - share.get(l, 0.0)) for l in labels)
            never = sorted(l for l, s in share.items() if s >= RARE_CLASS_SHARE and not predicted.get(l))
            if tv > TV_WARN:
                warned = True
                notes.append(f"{column}: the predicted classes differ from the validation classes "
                             f"(total variation {tv:.2f})")
            if never:
                warned = True
                notes.append(f"{column}: class {never[0]!r} ({share[never[0]]:.0%} of validation) is never predicted")
        elif rule.get("from") == "prob":
            truth = share.get(str(rule.get("label")), 0.0)
            mean = sum(float(v) for v in values) / len(values)
            if abs(mean - truth) > PROB_SHIFT_WARN:
                warned = True
                notes.append(f"{column}: the mean probability {mean:.2f} is far from the validation share {truth:.2f}")
    checks.append(_check("distribution", WARN if warned else PASS, "; ".join(notes)
                         or "the predicted classes look like the classes of the validation split"))
    return checks


def _summary(checks):
    status = FAIL if any(c["status"] == FAIL for c in checks) else WARN if any(c["status"] == WARN for c in checks) \
        else PASS
    return status, status != FAIL


def _segment_check(header, rows, id_column):
    """Masks of a panoptic submission: JSON, RLE, overlap. Image sizes need ``src.vision.panoptic check``."""
    from src.vision.panoptic import segment_problems
    at, name = header.index("segments"), header.index(id_column)
    bad = [(r[name], p) for r in rows for p in segment_problems(r[at])]
    return _check("segments", FAIL if bad else PASS, f"{len(bad)} problem(s): " + "; ".join(
        f"{i}: {p}" for i, p in bad[:3]) if bad else "every mask is valid and masks do not overlap")


def validate_file(submission, sample, id_column):
    """File-only checks of a submission against its sample (shape, cells, numbers, duplicates). Writes nothing."""
    header, rows = pm.read_sample(submission)
    sample_header, sample_rows = pm.read_sample(sample)
    checks = []
    problems = []
    if id_column not in header or id_column not in sample_header:
        raise ValidationError(f"id column {id_column!r} must be in the submission and in the sample")
    if header != sample_header:
        problems.append("the columns differ from the sample: " + ", ".join(header))
    if len(rows) != len(sample_rows):
        problems.append(f"{len(rows)} rows, the sample has {len(sample_rows)}")
    elif header == sample_header and [r[header.index(id_column)] for r in rows] != \
            [r[header.index(id_column)] for r in sample_rows]:
        problems.append("the ids differ from the sample or are in another order")
    checks.append(_check("shape", FAIL if problems else PASS, "; ".join(problems)
                         or f"same columns, {len(rows)} rows and ids as the sample"))
    checks.extend(_column_checks(header, rows, id_column, None, None, None, None))
    if header == sample_header and "segments" in header and sample_rows and all(
            r[header.index("segments")].lstrip().startswith("[") for r in sample_rows):
        checks.append(_segment_check(header, rows, id_column))
    status, ready = _summary(checks)
    return {"status": status, "ready": ready, "checks": checks, "rows": len(rows)}


def validate_submission(submission_dir, base_dir=None, write=True, now=None):
    """Validate a built submission against the prediction and run it came from. Returns the report."""
    submission_dir = Path(submission_dir)
    base_dir = base_dir or Path.cwd()
    record = pm._read_json(submission_dir / pm.RECORD_FILE)
    if not record or record.get("schema") != pm.RECORD_SCHEMA:
        raise ValidationError(f"{submission_dir} has no {pm.RECORD_FILE}: build the submission first (map-build)")
    folder = submission_dir.parent.parent
    meta = pc._read_json(folder / pc.METADATA_FILE) or {}
    spec = record["mapping"]
    task = record.get("task_type")
    checks = []
    problems = pm.check_submission_record(submission_dir)
    sample_path = pc._resolve(str(spec["sample"]["file"]), base_dir)
    if not sample_path.is_file() or pc.file_sha256(sample_path) != record.get("sample_sha256"):
        problems.append("the sample file is missing or changed since the submission was built")
    predictions = meta.get("predictions") or {}
    if predictions.get("sha256") != record.get("predictions_sha256"):
        problems.append("the predictions changed since the submission was built")
    checks.append(_check("record", FAIL if problems else PASS, "; ".join(problems)
                         or "the file, the mapping, the sample and the predictions are those that were recorded"))
    report = {"schema": VALIDATION_SCHEMA, "phase": PHASE_14_4, "checked_at": (now or datetime.now(timezone.utc)).isoformat(),
              "submission": record.get("file"), "name": record.get("name"), "task_type": task, "checks": checks,
              "status": None, "ready": False}
    if problems:
        report["status"], report["ready"] = FAIL, False
        return _finish(report, submission_dir, write, None)
    path = submission_dir / record["file"]
    header, rows = pm.read_sample(path)
    sample_header, sample_rows = pm.read_sample(sample_path)
    id_column = spec["sample"]["id_column"]
    shape = []
    if header != sample_header:
        shape.append("the columns differ from the sample")
    if len(rows) != len(sample_rows):
        shape.append(f"{len(rows)} rows, the sample has {len(sample_rows)}")
    elif [r[header.index(id_column)] for r in rows] != [r[sample_header.index(id_column)] for r in sample_rows]:
        shape.append("the ids differ from the sample or are in another order")
    if meta.get("test_rows") is not None and len(rows) != meta["test_rows"]:
        shape.append(f"{len(rows)} rows, the test file has {meta['test_rows']}")
    checks.append(_check("shape", FAIL if shape else PASS, "; ".join(shape)
                         or f"same columns, ids and order as the sample, {len(rows)} rows = the test rows"))
    if not shape:
        labels = [str(x) for x in (meta.get("labels") or [])]
        allowed = set(labels)
        for rule in spec["columns"].values():
            if rule.get("label_map"):
                allowed |= {str(v) for v in rule["label_map"].values()}
        if any(not r.get("label_map") for r in spec["columns"].values() if r.get("from") == "y_pred"):
            allowed |= set(labels)
        rules = spec["columns"]
        checks.extend(_column_checks(header, rows, id_column, rules, labels, task, allowed))
        reference = _validation_reference(meta.get("source_run") or "")
        if not any(c["status"] == FAIL for c in checks):
            checks.extend(_distribution_checks(header, rows, id_column, rules, task, reference))
    report["status"], report["ready"] = _summary(checks)
    return _finish(report, submission_dir, write, path)


def _finish(report, submission_dir, write, path):
    report["status"], report["ready"] = _summary(report["checks"])
    report["submission_sha256"] = pc.file_sha256(path) if path and path.is_file() else None
    if write:
        target = Path(submission_dir) / VALIDATION_FILE
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        tmp = Path(str(target) + ".tmp")
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, target)
        report["file"] = str(target)
        report["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return report


def validation_is_current(submission_dir):
    """``(ok, reason)``: a report exists, says ready, and was made for the file as it is now."""
    submission_dir = Path(submission_dir)
    report = pm._read_json(submission_dir / VALIDATION_FILE)
    record = pm._read_json(submission_dir / pm.RECORD_FILE)
    if not report or report.get("schema") != VALIDATION_SCHEMA:
        return False, "the submission was not validated yet (validate-submission)"
    if not record or report.get("submission_sha256") != record.get("submission_sha256") \
            or not (submission_dir / record["file"]).is_file() \
            or pc.file_sha256(submission_dir / record["file"]) != report["submission_sha256"]:
        return False, "the submission changed after it was validated"
    if not report.get("ready"):
        return False, "the validation found a FAIL: the submission is not ready"
    return True, f"validated {report['checked_at']}: {report['status']}"
