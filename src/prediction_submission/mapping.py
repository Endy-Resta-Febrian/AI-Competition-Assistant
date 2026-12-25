"""Mapping of test predictions to a ``sample_submission`` file (Stage 14, Phase 14.3).

A competition says what a submission looks like with a sample file: the
columns, their order, the ids and their order. This module turns the
``test_predictions.csv`` of a COMPLETED prediction (Phase 14.2) into a file
with exactly that shape. It writes a local file only; nothing is uploaded.

The existing ``src.submission.SubmissionEngine`` keeps its job for the
tabular pipeline (one numeric column, regression or a binary probability,
pandas). This module is standard library only and covers what that engine
does not: class labels with a label mapping, one probability column per
class, multilabel, text (ASR) and any number of target columns. It keeps
the engine's id rules: ids present, unique, equal to the test ids, the
sample's order and schema unchanged.

Mapping file (``aica-submission-map/1``, JSON):

    {"schema": "aica-submission-map/1", "name": "sub1",
     "sample": {"file": "data\\sample_submission.csv", "sha256": "...", "id_column": "id"},
     "columns": {
        "Survived": {"from": "y_pred", "label_map": {"0": "no", "1": "yes"}},   # label, mapped
        "Score":    {"from": "prob", "label": "1", "decimals": 6},              # one probability
        "Price":    {"from": "y_pred", "decimals": 2},                          # regression value
        "Tags":     {"from": "y_pred", "separator": " "}                        # multilabel: a|b -> "a b"
     }}

Rules: every column of the sample except the id column needs exactly one
rule, and a rule may only name a column of the sample (a column is never
copied silently from the sample, because the sample holds placeholders).
``y_pred`` is taken as it is, mapped through ``label_map`` when given (the
map must cover every label the model knows); ``prob`` takes ``prob_<label>``
of the prediction file. ``decimals`` rounds a number.

``check_submission_map`` writes nothing. ``build_submission_file`` writes
``<prediction folder>/submissions/<name>/<sample file name>`` (LF, must not
exist), reads it back, and records ``submission_record.json`` with the
SHA-256 of the sample, the predictions, the mapping and the result.
"""

import csv
import hashlib
import io
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import contract as pc

PHASE_14_3 = "14.3"
MAP_SCHEMA = "aica-submission-map/1"
RECORD_SCHEMA = "aica-submission-record/1"
RECORD_FILE = "submission_record.json"
SUBMISSIONS_DIR = "submissions"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
RULE_SOURCES = ("y_pred", "prob")
MAX_DECIMALS = 15


class MappingError(pc.PredictionError):
    """The mapping or the submission file cannot be made."""


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path):
    try:
        return json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None


def canonical_sha(value):
    return pc.canonical_sha(value)


def read_sample(path):
    """``(columns, rows)`` of a sample submission. Raises ``MappingError`` when unreadable."""
    csv.field_size_limit(2 ** 31 - 1)       # a mask column is longer than the default 131072
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                raise MappingError("the sample submission is empty")
            rows = []
            for number, line in enumerate(reader, start=2):
                if not line:
                    continue
                if len(line) != len(header):
                    raise MappingError(f"sample row {number} has {len(line)} fields, the header has {len(header)}")
                if len(rows) >= pc.MAX_ROWS:
                    raise MappingError(f"more than {pc.MAX_ROWS} rows")
                rows.append(line)
    except (OSError, csv.Error, UnicodeDecodeError) as error:
        raise MappingError(f"cannot read the sample submission: {error}") from error
    return header, rows


def example_map():
    return {"schema": MAP_SCHEMA, "name": "sub1",
            "sample": {"file": "data\\sample_submission.csv", "sha256": "<sha256 of the sample file>",
                       "id_column": "id"},
            "columns": {"target": {"from": "y_pred", "label_map": {"0": "no", "1": "yes"}}}}


def load_map(path):
    data = _read_json(path)
    if not isinstance(data, dict):
        raise MappingError(f"cannot read the mapping file {path}")
    return data


def _numbers_in(rows, index, limit=200):
    values = []
    for line in rows[:limit]:
        try:
            values.append(float(line[index]))
        except ValueError:
            return None
    return values


def propose_map(prediction_folder, sample_path, id_column, name="sub1", base_dir=None):
    """A starting mapping from the prediction (task, labels) and the shape of the sample. Writes nothing."""
    folder = Path(prediction_folder)
    meta = pc.read_metadata(folder)
    path = pc._resolve(str(sample_path), base_dir)
    header, rows = read_sample(path)
    if id_column not in header:
        raise MappingError(f"id column {id_column!r} is not in the sample submission")
    targets = [c for c in header if c != id_column]
    if not targets:
        raise MappingError("the sample submission has no column besides the id")
    task, labels = meta.get("task_type"), [str(x) for x in (meta.get("labels") or [])]
    columns, notes = {}, []
    if task == "regression" or task == "asr":
        if len(targets) != 1:
            notes.append(f"{task} predicts one value but the sample has {len(targets)} target columns: edit the mapping")
        columns = {c: {"from": "y_pred"} for c in targets[:1]}
    elif task == "multilabel_classification":
        columns = {targets[0]: {"from": "y_pred", "separator": " "}}
        notes.append("multilabel: labels are joined with a space; change 'separator' if the competition differs")
    elif len(targets) == 1:
        values = _numbers_in(rows, header.index(targets[0]))
        floats = values is not None and any(v not in (0.0, 1.0) for v in values)
        if floats and task == "binary_classification" and len(labels) == 2:
            positive = labels[1]
            columns = {targets[0]: {"from": "prob", "label": positive}}
            notes.append(f"the sample holds fractions: the probability of label {positive!r} is used (sorted labels, "
                         "last one is positive); change 'label' if the other class is meant")
        else:
            columns = {targets[0]: {"from": "y_pred"}}
            if labels:
                notes.append("labels are written as the model knows them: add 'label_map' if the competition "
                             f"uses other names (model labels: {', '.join(labels[:8])})")
    elif labels and set(targets) == set(labels):
        columns = {c: {"from": "prob", "label": c} for c in targets}
    elif labels and len(targets) == len(labels):
        columns = {c: {"from": "prob", "label": l} for c, l in zip(targets, labels)}
        notes.append("one probability column per class, matched to the labels in sorted order: check the order")
    else:
        notes.append("the target columns could not be matched to the model's labels: fill 'columns' by hand")
    spec = {"schema": MAP_SCHEMA, "name": name,
            "sample": {"file": str(sample_path), "sha256": pc.file_sha256(path), "id_column": id_column},
            "columns": columns}
    return {"map": spec, "notes": notes}


def _rule_problems(column, rule, labels, prob_labels, task):
    if not isinstance(rule, dict) or rule.get("from") not in RULE_SOURCES:
        return [f"{column}: the rule needs 'from' = y_pred or prob"]
    problems = []
    known = set(rule) - {"from", "label", "label_map", "decimals", "separator"}
    if known:
        problems.append(f"{column}: unknown rule key(s): {', '.join(sorted(known))}")
    decimals = rule.get("decimals")
    if decimals is not None and (isinstance(decimals, bool) or not isinstance(decimals, int)
                                 or not 0 <= decimals <= MAX_DECIMALS):
        problems.append(f"{column}: decimals must be a whole number from 0 to {MAX_DECIMALS}")
    if rule["from"] == "prob":
        label = rule.get("label")
        if not isinstance(label, str) or label not in prob_labels:
            problems.append(f"{column}: 'label' must be one of the probability columns of the predictions "
                            f"({', '.join(sorted(prob_labels)) or 'the file has none'})")
        if "label_map" in rule or "separator" in rule:
            problems.append(f"{column}: label_map and separator belong to y_pred rules")
    else:
        mapping = rule.get("label_map")
        if mapping is not None:
            if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, (str, int, float))
                                                         and not isinstance(v, bool) for k, v in mapping.items()):
                problems.append(f"{column}: label_map must map model labels to text or numbers")
            elif labels:
                lost = sorted(set(labels) - set(mapping))
                if lost:
                    problems.append(f"{column}: label_map does not cover the model's label(s): {', '.join(lost[:5])}")
                if any(str(v).strip() == "" for v in mapping.values()):
                    problems.append(f"{column}: label_map has an empty target value")
            if task == "regression":
                problems.append(f"{column}: label_map makes no sense for regression")
        if "separator" in rule and task != "multilabel_classification":
            problems.append(f"{column}: separator is for multilabel predictions only")
        if "label" in rule:
            problems.append(f"{column}: 'label' belongs to prob rules")
    return problems


def check_submission_map(spec, prediction_folder, base_dir=None):
    """Checks of a mapping against a prediction. Writes nothing. Returns ``{ok, checks, ...}``."""
    checks = []
    base_dir = base_dir or Path.cwd()
    folder = Path(prediction_folder)
    result = {"ok": False, "checks": checks, "rows": None}
    if not isinstance(spec, dict) or spec.get("schema") != MAP_SCHEMA:
        checks.append(_check("schema", FAIL, f"the mapping must be an object with schema {MAP_SCHEMA!r}"))
        return result
    name = spec.get("name")
    sample = spec.get("sample") if isinstance(spec.get("sample"), dict) else {}
    columns = spec.get("columns")
    if not isinstance(name, str) or not pc.NAME_RE.match(name) or not sample.get("file") \
            or not sample.get("id_column") or not isinstance(columns, dict) or not columns:
        checks.append(_check("schema", FAIL, "needs name (letters, digits, . _ -), sample.file, sample.id_column and a "
                                             "non-empty columns object"))
        return result
    checks.append(_check("schema", PASS, f"mapping {name!r}"))
    problems = pc.check_prediction_folder(folder)
    meta = pc._read_json(folder / pc.METADATA_FILE) or {}
    if problems:
        checks.append(_check("prediction", FAIL, "the prediction folder is not valid: " + problems[0]))
        return result
    if meta.get("status") != "COMPLETED":
        checks.append(_check("prediction", FAIL, f"the prediction is {meta.get('status')}, not COMPLETED"))
        return result
    task, labels = meta.get("task_type"), [str(x) for x in (meta.get("labels") or [])]
    try:
        pred_columns, pred_rows = pc.read_test_predictions(folder / meta["predictions"]["file"])
        wrapper = pc._read_json(folder / pc.SPEC_FILE)
        test_columns, test_ids = pc.read_test_ids(wrapper["spec"], base_dir)
    except pc.PredictionError as error:
        checks.append(_check("prediction", FAIL, str(error)))
        return result
    again = pc.check_test_predictions(pred_columns, pred_rows, test_ids, task, labels or None)
    if not again["ok"]:
        checks.append(_check("prediction", FAIL, "test_predictions.csv no longer passes its check: "
                             + "; ".join(c["detail"] for c in again["checks"] if c["status"] == FAIL)))
        return result
    checks.append(_check("prediction", PASS, f"{len(pred_rows)} predictions of a COMPLETED prediction, still valid"))
    path = pc._resolve(str(sample["file"]), base_dir)
    try:
        header, sample_rows = read_sample(path)
    except MappingError as error:
        checks.append(_check("sample", FAIL, str(error)))
        return result
    id_column = sample["id_column"]
    issues = []
    if pc.file_sha256(path) != sample.get("sha256"):
        issues.append("the sample file changed since the mapping was made (SHA-256 differs)")
    if len(set(header)) != len(header):
        issues.append("the sample has duplicate column names")
    if id_column not in header:
        issues.append(f"id column {id_column!r} is not in the sample")
    sample_ids = [r[header.index(id_column)] for r in sample_rows] if id_column in header else []
    if len(set(sample_ids)) != len(sample_ids):
        issues.append("the sample ids are not unique")
    if any(not i.strip() for i in sample_ids):
        issues.append("the sample has an empty id")
    checks.append(_check("sample", FAIL if issues else PASS, "; ".join(issues)
                         or f"{len(sample_rows)} rows, columns: {', '.join(header)}"))
    if issues:
        return result
    expected = set(map(str, test_ids))
    missing, extra = sorted(expected - set(sample_ids)), sorted(set(sample_ids) - expected)
    problems = []
    if missing:
        problems.append(f"{len(missing)} test id(s) are not in the sample, e.g. {missing[0]!r}")
    if extra:
        problems.append(f"{len(extra)} sample id(s) are not test ids, e.g. {extra[0]!r}")
    order_note = "" if sample_ids == [str(i) for i in test_ids] else " (the sample's order is used, it differs from the test file)"
    checks.append(_check("ids", FAIL if problems else PASS, "; ".join(problems)
                         or f"the {len(sample_ids)} sample ids are exactly the test ids{order_note}"))
    targets = [c for c in header if c != id_column]
    unmapped, unknown = [c for c in targets if c not in columns], [c for c in columns if c not in targets]
    problems = []
    if unmapped:
        problems.append(f"no rule for sample column(s): {', '.join(unmapped)}")
    if unknown:
        problems.append(f"rule(s) for column(s) that are not target columns of the sample: {', '.join(unknown)}")
    prob_labels = {c[5:] for c in pred_columns if c.startswith("prob_")}
    for column, rule in columns.items():
        if column in targets:
            problems.extend(_rule_problems(column, rule, labels, prob_labels, task))
    checks.append(_check("columns", FAIL if problems else PASS, "; ".join(problems)
                         or f"{len(columns)} target column(s) have a valid rule"))
    result["ok"] = not any(c["status"] == FAIL for c in checks)
    result.update({"rows": len(sample_rows), "header": header, "id_column": id_column, "sample_path": str(path),
                   "meta": meta, "sample_rows": sample_rows, "pred_rows": pred_rows, "task": task})
    return result


def _number(value, decimals):
    number = float(value)
    if not math.isfinite(number):
        raise MappingError(f"a value is not a finite number: {value!r}")
    if decimals is not None:
        number = round(number, decimals)
    return repr(number)


def _apply(rule, row, task):
    if rule["from"] == "prob":
        return _number(row[f"prob_{rule['label']}"], rule.get("decimals"))
    value = row["y_pred"]
    if task == "multilabel_classification":
        parts = [p.strip() for p in value.split("|") if p.strip()]
        mapping = rule.get("label_map") or {}
        return str(rule.get("separator", " ")).join(str(mapping.get(p, p)) for p in parts)
    if task == "regression":
        return _number(value, rule.get("decimals"))
    mapping = rule.get("label_map")
    if mapping is not None:
        return str(mapping[value.strip()])
    return value


def build_submission_file(spec, prediction_folder, base_dir=None, now=None):
    """Write the submission file for a COMPLETED prediction. Returns the record. The file must not exist."""
    checked = check_submission_map(spec, prediction_folder, base_dir)
    if not checked["ok"]:
        failed = "; ".join(f"{c['check']}: {c['detail']}" for c in checked["checks"] if c["status"] == FAIL)
        raise MappingError("the mapping is not valid: " + failed)
    folder = Path(prediction_folder)
    header, task = checked["header"], checked["task"]
    id_index = header.index(checked["id_column"])
    by_id = {r["id"]: r for r in checked["pred_rows"]}
    out_rows = []
    try:
        for line in checked["sample_rows"]:
            row = by_id[line[id_index]]
            out = list(line)
            for column, rule in spec["columns"].items():
                out[header.index(column)] = _apply(rule, row, task)
            out_rows.append(out)
    except (KeyError, ValueError) as error:
        raise MappingError(f"cannot apply the mapping: {error}") from error
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(out_rows)
    text = buffer.getvalue()
    target_dir = folder / SUBMISSIONS_DIR / spec["name"]
    target = target_dir / Path(str(spec["sample"]["file"]).replace("\\", "/")).name
    if target.exists() or (target_dir / RECORD_FILE).exists():
        raise MappingError(f"the submission already exists: {target}")
    target_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode("utf-8"))
    back_header, back_rows = read_sample(target)
    if back_header != header or len(back_rows) != len(out_rows) \
            or [r[id_index] for r in back_rows] != [r[id_index] for r in checked["sample_rows"]]:
        target.unlink()
        raise MappingError("the written file does not have the shape of the sample (removed)")
    meta = checked["meta"]
    record = {"schema": RECORD_SCHEMA, "phase": PHASE_14_3, "created_at": (now or datetime.now(timezone.utc)).isoformat(),
              "name": spec["name"], "file": target.name, "rows": len(out_rows), "columns": header,
              "submission_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "sample_sha256": spec["sample"]["sha256"], "mapping_sha256": canonical_sha(spec),
              "predictions_sha256": meta["predictions"]["sha256"], "predict_id": meta.get("predict_id"),
              "source_run_id": meta.get("source_run_id"), "model_id": meta.get("model_id"),
              "task_type": task, "test_manifest_sha256": meta.get("test_manifest_sha256"), "mapping": spec}
    tmp = target_dir / (RECORD_FILE + ".tmp")
    tmp.write_bytes((json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(tmp, target_dir / RECORD_FILE)
    record["path"] = str(target)
    return record


def check_submission_record(record_dir):
    """Does a built submission still match its record? Returns a list of problems."""
    record_dir = Path(record_dir)
    record = _read_json(record_dir / RECORD_FILE)
    if not record or record.get("schema") != RECORD_SCHEMA:
        return [f"{RECORD_FILE} is not a submission record"]
    problems = []
    path = record_dir / str(record.get("file", ""))
    if not path.is_file():
        problems.append(f"the submission file is missing: {record.get('file')}")
    elif pc.file_sha256(path) != record.get("submission_sha256"):
        problems.append("the submission file changed after it was recorded")
    if canonical_sha(record.get("mapping")) != record.get("mapping_sha256"):
        problems.append("the mapping in the record was changed")
    return problems
