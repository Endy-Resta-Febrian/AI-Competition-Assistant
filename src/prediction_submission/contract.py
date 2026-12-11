"""Prediction contract (Stage 14, Phase 14.1).

One description of a prediction job and one format for the predictions of
a test set, for every modality. Nothing is predicted here: the contract
is validated, and an empty prediction folder is created that the later
phases fill in. Standard library plus the Stage 13 read functions; no
network; no model is loaded.

``PredictSpec`` (``aica-predict-spec/1``, a JSON object):

* ``predict_name``;
* ``source``: ``{"kind": "run", "run": FOLDER}`` (a Stage 13 run folder)
  or ``{"kind": "best_run", "file": best_run.json}`` (its representative
  run);
* ``test``: ``name``, ``manifest`` (a CSV of the test rows), its
  ``manifest_sha256``, ``id_column``;
* ``options``: ``batch_size``, ``device``, ``probabilities``.

Validation checks (PASS / WARN / FAIL), nothing is written:

* ``schema``; ``source`` (the run folder is valid, COMPLETED, and its
  validation summary is the one that was scored);
* ``training_spec`` (the run's own spec is re-validated now: the
  registered model and its files, the Stage 11 compliance decision, the
  training manifest hash; UNKNOWN is never permission);
* ``checkpoint`` (the weights the run recorded still match their
  SHA-256; WARN when the run recorded none, then the predictor must load
  its own model);
* ``test_data`` (found, SHA-256 equal, the id column is there and unique;
  WARN when a label column of the training data is present: the
  predictor must not read it);
* ``leakage`` (no test id is a train or validation row of the training
  data: FAIL);
* ``options``.

Prediction folder:
``<root>/<modality>/<dataset>/<model>_<predict_name>_<stamp>/`` with
``predict_spec.json`` and ``predict_metadata.json``. Status
PLANNED -> RUNNING -> COMPLETED / FAILED / STOPPED (the Stage 13 moves).

Test prediction file (``aica-test-predictions/1``, CSV, UTF-8, LF):
``id``, ``y_pred``, and optionally ``prob_<label>``. It has no ``y_true``
and no ``split``: a test set is predicted, never scored here.
``check_test_predictions`` demands exactly the ids of the test manifest,
labels the model knows, probabilities in [0, 1] that add up to 1, and
finite numbers for regression.
"""

import csv
import hashlib
import io
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from src.shared_training import contract as run_contract
from src.shared_training.splits import ALIASES

PHASE_14_1 = "14.1"
SPEC_SCHEMA = "aica-predict-spec/1"
PREDICTIONS_SCHEMA = "aica-test-predictions/1"
SPEC_FILE = "predict_spec.json"
METADATA_FILE = "predict_metadata.json"
PREDICTIONS_FILE = "test_predictions.csv"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
STATUSES = run_contract.STATUSES
TRANSITIONS = run_contract.TRANSITIONS
NAME_RE = run_contract.NAME_RE
SHA256_RE = run_contract.SHA256_RE
DEVICES = ("auto", "cpu", "cuda")
LABEL_COLUMNS = ("label", "target", "class", "y", "y_true")
MAX_ROWS = 5_000_000
PROB_TOLERANCE = 1e-3
FORBIDDEN_COLUMNS = ("y_true", "split", "label", "target")


class PredictionError(ValueError):
    """The prediction spec, folder or file is invalid; ``checks`` holds the failed checks."""

    def __init__(self, message, checks=()):
        super().__init__(message)
        self.checks = list(checks)


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def canonical_sha(value):
    return run_contract.canonical_sha(value)


def file_sha256(path):
    return run_contract.file_sha256(path)


def _write_lf(path, data):
    Path(path).write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _resolve(path, base_dir):
    return run_contract._resolve(path, base_dir)


def example_spec():
    return {
        "schema": SPEC_SCHEMA, "predict_name": "final1",
        "source": {"kind": "best_run", "file": "reports\\runs\\comparison\\v1\\best_run.json"},
        "test": {"name": "hidden_test", "manifest": "data\\test.csv", "manifest_sha256": "<sha256 of the test file>",
                 "id_column": "id"},
        "options": {"batch_size": 32, "device": "auto", "probabilities": True},
    }


def load_spec(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise PredictionError(f"cannot read the prediction spec {path}: {error}") from error
    if not isinstance(data, dict):
        raise PredictionError("the prediction spec must be a JSON object")
    return data


def resolve_source(spec, base_dir=None):
    """The run folder named by the spec's source. Raises ``PredictionError``."""
    source = spec.get("source")
    if not isinstance(source, dict):
        raise PredictionError("source must be an object")
    if source.get("kind") == "run":
        return _resolve(source.get("run") or "", base_dir)
    if source.get("kind") == "best_run":
        path = _resolve(source.get("file") or "", base_dir)
        try:
            data = json.loads(path.read_bytes().decode("utf-8-sig"))
        except (OSError, ValueError) as error:
            raise PredictionError(f"cannot read best_run.json: {error}") from error
        if not isinstance(data, dict) or data.get("schema") != "aica-best-run/1" or not data.get("representative_run"):
            raise PredictionError("the file is not a best_run.json (aica-best-run/1) with a representative run")
        return Path(data["representative_run"])
    raise PredictionError("source.kind must be 'run' or 'best_run'")


def _read_json(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def inspect_run(folder, models_dir=None, base_dir=None, check_files=True):
    """Checks of the source run and what the prediction needs from it. Returns ``(checks, info)``."""
    checks, info = [], {}
    folder = Path(folder)
    problems = run_contract.check_run_folder(folder)
    if problems:
        checks.append(_check("source", FAIL, "the run folder is not valid: " + problems[0]))
        return checks, info
    meta = run_contract.read_metadata(folder)
    wrapper = _read_json(folder / run_contract.SPEC_FILE)
    spec = wrapper["spec"]
    info = {"folder": str(folder), "run_id": meta.get("run_id"), "model_id": meta.get("model_id"),
            "task_type": spec.get("task_type"), "modality": spec.get("modality"),
            "dataset": (spec.get("dataset") or {}).get("name"), "pretrained": meta.get("pretrained"),
            "run_spec_sha256": meta.get("spec_sha256"), "training_manifest": (spec.get("dataset") or {}).get("manifest")}
    if meta.get("status") != "COMPLETED":
        checks.append(_check("source", FAIL, f"the run is {meta.get('status')}, not COMPLETED"))
        return checks, info
    summary_path = folder / "validation_summary.json"
    summary = _read_json(summary_path)
    recorded = ((meta.get("evaluations") or {}).get("validation") or {}).get("summary_sha256")
    if not summary or not isinstance(summary.get("primary"), dict):
        checks.append(_check("source", FAIL, "the run has no validation summary: its result is unknown"))
        return checks, info
    if recorded and file_sha256(summary_path) != recorded:
        checks.append(_check("source", FAIL, "validation_summary.json changed after it was scored"))
        return checks, info
    info.update({"validation_primary": summary["primary"], "labels": summary.get("labels"),
                 "positive_label": summary.get("positive_label")})
    checks.append(_check("source", PASS, f"run {meta.get('run_id')} is COMPLETED; validation "
                                         f"{summary['primary']['name']} = {summary['primary']['value']:.6g}"))
    result = run_contract.validate_spec(spec, models_dir, base_dir, check_files)
    failed = [c for c in result["checks"] if c["status"] == FAIL]
    warned = [c for c in result["checks"] if c["status"] == WARN]
    if failed:
        checks.append(_check("training_spec", FAIL, "the run's own spec no longer validates: "
                             + "; ".join(f"{c['check']}: {c['detail']}" for c in failed)))
    else:
        checks.append(_check("training_spec", WARN if warned else PASS,
                             ("still valid; " + "; ".join(f"{c['check']}: {c['detail']}" for c in warned))
                             if warned else "the run's model, compliance decision and training data still check out"))
    state = _read_json(folder / "train_state.json")
    checkpoint = (state or {}).get("checkpoint")
    if not checkpoint:
        checks.append(_check("checkpoint", WARN, "the run recorded no checkpoint: the predictor must load its own "
                                                 "model (a classical baseline, or weights it saved itself)"))
    else:
        path = folder / checkpoint["path"]
        if not path.is_file():
            checks.append(_check("checkpoint", FAIL, f"the checkpoint file is missing: {checkpoint['path']}"))
        elif check_files and (path.stat().st_size != checkpoint["bytes"] or file_sha256(path) != checkpoint["sha256"]):
            checks.append(_check("checkpoint", FAIL, "the checkpoint file changed after it was recorded (SHA-256)"))
        else:
            checks.append(_check("checkpoint", PASS, f"checkpoint of epoch {checkpoint['epoch']} matches its SHA-256"))
            info["checkpoint"] = {"path": str(path), "sha256": checkpoint["sha256"], "epoch": checkpoint["epoch"]}
    return checks, info


def _read_ids(path, id_column):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        ids = []
        if id_column in columns:
            for number, row in enumerate(reader, start=1):
                if len(ids) >= MAX_ROWS:
                    raise PredictionError(f"more than {MAX_ROWS} rows")
                ids.append(str(row[id_column]))
    return columns, ids


def read_test_ids(spec, base_dir=None):
    """``(columns, ids)`` of the test manifest. Raises ``PredictionError`` when unreadable."""
    test = spec["test"]
    path = _resolve(test.get("manifest") or "", base_dir)
    try:
        return _read_ids(path, test.get("id_column"))
    except (OSError, csv.Error, UnicodeDecodeError) as error:
        raise PredictionError(f"cannot read the test manifest: {error}") from error


def validate_predict_spec(spec, models_dir=None, base_dir=None, check_files=True):
    """Validate a spec dict. Returns ``{ok, checks, spec_sha256, source}``; nothing is written."""
    checks = []
    if not isinstance(spec, dict) or spec.get("schema") != SPEC_SCHEMA:
        return {"ok": False, "spec_sha256": None, "source": {},
                "checks": [_check("schema", FAIL, f"not a prediction spec (schema must be {SPEC_SCHEMA})")]}
    problems = []
    if not isinstance(spec.get("predict_name"), str) or not NAME_RE.match(spec["predict_name"]):
        problems.append("predict_name must be 1-64 characters: letters, digits, . _ -")
    for section in ("source", "test", "options"):
        if not isinstance(spec.get(section), dict):
            problems.append(f"{section} must be an object")
    checks.append(_check("schema", FAIL if problems else PASS, "; ".join(problems) or "all sections are valid"))
    if problems:
        return {"ok": False, "checks": checks, "spec_sha256": None, "source": {}}
    info = {}
    try:
        folder = resolve_source(spec, base_dir)
    except PredictionError as error:
        checks.append(_check("source", FAIL, str(error)))
    else:
        found, info = inspect_run(folder, models_dir, base_dir, check_files)
        checks.extend(found)
    test = spec["test"]
    issues = []
    if not isinstance(test.get("name"), str) or not NAME_RE.match(test["name"]):
        issues.append("test.name must be 1-64 characters: letters, digits, . _ -")
    if not isinstance(test.get("id_column"), str) or not test["id_column"].strip():
        issues.append("test.id_column is required")
    if not isinstance(test.get("manifest_sha256"), str) or not SHA256_RE.match(test["manifest_sha256"]):
        issues.append("test.manifest_sha256 is required (64 hex characters): a prediction is tied to the exact test file")
    test_ids = []
    if issues:
        checks.append(_check("test_data", FAIL, "; ".join(issues)))
    else:
        manifest = _resolve(test.get("manifest") or "", base_dir)
        if not test.get("manifest") or not manifest.is_file():
            checks.append(_check("test_data", FAIL, f"test manifest not found: {test.get('manifest')}"))
        elif file_sha256(manifest) != test["manifest_sha256"]:
            checks.append(_check("test_data", FAIL, "the test manifest no longer matches manifest_sha256"))
        else:
            try:
                columns, test_ids = read_test_ids(spec, base_dir)
            except PredictionError as error:
                checks.append(_check("test_data", FAIL, str(error)))
            else:
                if test["id_column"] not in columns:
                    checks.append(_check("test_data", FAIL, f"id column {test['id_column']!r} is not in the test "
                                                            f"manifest columns: {', '.join(columns)}"))
                elif not test_ids:
                    checks.append(_check("test_data", FAIL, "the test manifest has no rows"))
                elif len(set(test_ids)) != len(test_ids):
                    checks.append(_check("test_data", FAIL, "the test ids are not unique"))
                else:
                    labelled = [c for c in columns if c.lower() in LABEL_COLUMNS]
                    checks.append(_check("test_data", WARN if labelled else PASS,
                                         f"{len(test_ids)} rows, ids unique"
                                         + (f"; label-like column(s) {', '.join(labelled)} are present: the "
                                            "predictor must not read them" if labelled else "")))
    training_manifest = info.get("training_manifest")
    if test_ids and training_manifest:
        try:
            columns, rows = _training_rows(_resolve(training_manifest, base_dir), test["id_column"])
        except (OSError, csv.Error, UnicodeDecodeError):
            checks.append(_check("leakage", WARN, "the training manifest could not be read: overlap not checked"))
        else:
            if rows is None:
                checks.append(_check("leakage", WARN, "the training manifest has no column "
                                                      f"{test['id_column']!r}: overlap not checked"))
            else:
                overlap = set(test_ids) & rows
                checks.append(_check("leakage", FAIL if overlap else PASS,
                                     f"{len(overlap)} test id(s) are train or validation rows of the training data, "
                                     f"e.g. {sorted(overlap)[0]!r}" if overlap
                                     else "no test id is a train or validation row of the training data"))
    options = spec["options"]
    issues = []
    batch = options.get("batch_size", 32)
    if isinstance(batch, bool) or not isinstance(batch, int) or not 1 <= batch <= 4096:
        issues.append("options.batch_size must be a whole number from 1 to 4096")
    if options.get("device", "auto") not in DEVICES:
        issues.append(f"options.device must be one of {', '.join(DEVICES)}")
    if not isinstance(options.get("probabilities", True), bool):
        issues.append("options.probabilities must be true or false")
    checks.append(_check("options", FAIL if issues else PASS, "; ".join(issues) or "options are within bounds"))
    ok = not any(c["status"] == FAIL for c in checks)
    return {"ok": ok, "checks": checks, "spec_sha256": canonical_sha(spec) if ok else None, "source": info,
            "test_rows": len(test_ids)}


def _training_rows(path, id_column):
    """Ids of the train / validation rows of the training manifest (all rows without a split column)."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if id_column not in columns:
            return columns, None
        has_split = "split" in columns
        ids = set()
        for row in reader:
            if has_split and ALIASES.get(str(row["split"]).strip().lower()) == "test":
                continue
            ids.add(str(row[id_column]))
    return columns, ids


def _model_id(source):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(source.get("model_id") or "model"))[:48] or "model"


def init_prediction(spec, predictions_root, models_dir=None, base_dir=None, now=None):
    """Validate the spec and create the PLANNED prediction folder. Returns ``{folder, checks, spec_sha256}``."""
    result = validate_predict_spec(spec, models_dir, base_dir)
    if not result["ok"]:
        failed = [c for c in result["checks"] if c["status"] == FAIL]
        raise PredictionError("prediction spec is invalid: " + "; ".join(f"{c['check']}: {c['detail']}"
                                                                         for c in failed), failed)
    source = result["source"]
    moment = now or datetime.now(timezone.utc)
    stamp = moment.strftime("%Y%m%d_%H%M%S")
    folder = (Path(predictions_root) / str(source.get("modality")) / str(source.get("dataset"))
              / f"{_model_id(source)}_{spec['predict_name']}_{stamp}")
    if folder.exists():
        raise PredictionError(f"prediction folder exists: {folder}")
    folder.mkdir(parents=True)
    _write_lf(folder / SPEC_FILE, {"schema": SPEC_SCHEMA, "phase": PHASE_14_1, "created_at": _now(),
                                   "spec_sha256": result["spec_sha256"], "spec": spec, "checks": result["checks"],
                                   "source": source})
    metadata = {
        "predict_id": stamp, "predict_name": spec["predict_name"], "status": "PLANNED", "phase": PHASE_14_1,
        "source_run": source.get("folder"), "source_run_id": source.get("run_id"),
        "source_spec_sha256": source.get("run_spec_sha256"), "model_id": source.get("model_id"),
        "task_type": source.get("task_type"), "modality": source.get("modality"), "dataset": source.get("dataset"),
        "pretrained": source.get("pretrained"), "validation_primary": source.get("validation_primary"),
        "checkpoint": source.get("checkpoint"), "labels": source.get("labels"),
        "test_name": spec["test"]["name"], "test_manifest": spec["test"]["manifest"],
        "test_manifest_sha256": spec["test"]["manifest_sha256"], "test_rows": result["test_rows"],
        "spec_sha256": result["spec_sha256"], "output_dir": str(folder), "created_at": _now(),
        "history": [{"status": "PLANNED", "at": _now()}],
    }
    _write_lf(folder / METADATA_FILE, metadata)
    return {"folder": str(folder), "predict_id": stamp, "spec_sha256": result["spec_sha256"],
            "checks": result["checks"]}


def read_metadata(folder):
    path = Path(folder) / METADATA_FILE
    data = _read_json(path)
    if data is None:
        raise PredictionError(f"cannot read {path}")
    return data


def update_prediction(folder, status, **fields):
    """Move a prediction to a new status (allowed transitions only) and merge ``fields`` into the metadata."""
    if status not in STATUSES:
        raise PredictionError(f"unknown status {status!r}")
    data = read_metadata(folder)
    current = data.get("status")
    if status != current and status not in TRANSITIONS.get(current, ()):
        raise PredictionError(f"a {current} prediction cannot become {status}")
    for key in ("predict_id", "spec_sha256", "source_spec_sha256", "test_manifest_sha256", "history", "created_at"):
        if key in fields:
            raise PredictionError(f"{key} cannot be changed after the prediction was created")
    data.update(fields)
    if status != current:
        data["status"] = status
        data.setdefault("history", []).append({"status": status, "at": _now()})
    target = Path(folder) / METADATA_FILE
    temporary = Path(str(target) + ".tmp")
    temporary.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(temporary, target)
    return data


def check_prediction_folder(folder):
    """Contract check of a prediction folder. Returns a list of problems (empty = OK)."""
    folder = Path(folder)
    wrapper = _read_json(folder / SPEC_FILE)
    if not wrapper or wrapper.get("schema") != SPEC_SCHEMA or not isinstance(wrapper.get("spec"), dict):
        return [f"{SPEC_FILE} is not a prediction spec record"]
    problems = []
    if canonical_sha(wrapper["spec"]) != wrapper.get("spec_sha256"):
        problems.append("predict_spec.json was changed after the prediction was created")
    meta = _read_json(folder / METADATA_FILE)
    if meta is None:
        return problems + [f"cannot read {METADATA_FILE}"]
    if meta.get("spec_sha256") != wrapper.get("spec_sha256"):
        problems.append("predict_metadata.json belongs to a different spec")
    if meta.get("status") not in STATUSES:
        problems.append(f"unknown status {meta.get('status')!r}")
    test = wrapper["spec"].get("test", {})
    if meta.get("test_manifest_sha256") != test.get("manifest_sha256"):
        problems.append("the test manifest hash in the metadata differs from the spec")
    recorded = meta.get("predictions")
    if recorded:
        path = folder / recorded.get("file", "")
        if not path.is_file():
            problems.append(f"predictions file is missing: {recorded.get('file')}")
        elif file_sha256(path) != recorded.get("sha256"):
            problems.append("the predictions file changed after it was recorded")
    if meta.get("status") == "COMPLETED" and not recorded:
        problems.append("a COMPLETED prediction has no recorded predictions file")
    return problems


# ---------------------------------------------------------------------------
# the test prediction file
# ---------------------------------------------------------------------------

def read_test_predictions(path):
    """Read a test prediction CSV. Returns ``(columns, rows)``; every value is a string."""
    path = Path(path)
    if not path.is_file():
        raise PredictionError(f"predictions not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing = [c for c in ("id", "y_pred") if c not in columns]
        if missing:
            raise PredictionError(f"the prediction file needs the columns id and y_pred (missing: "
                                  f"{', '.join(missing)})")
        if len(set(columns)) != len(columns):
            raise PredictionError("the prediction file has duplicate column names")
        rows = []
        for number, row in enumerate(reader, start=1):
            if len(rows) >= MAX_ROWS:
                raise PredictionError(f"more than {MAX_ROWS} rows")
            if None in row or any(v is None for v in row.values()):
                raise PredictionError(f"row {number}: wrong number of fields")
            rows.append(row)
    return columns, rows


def predictions_csv_text(columns, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row.get(c, "") for c in columns])
    return buffer.getvalue()


def write_test_predictions(path, rows, labels=None):
    """Write test predictions (for the predictors of Phase 14.2). ``rows``: dicts with ``id``, ``y_pred`` and
    optionally ``probs`` (``{label: probability}``). The file must not exist. Returns its SHA-256."""
    path = Path(path)
    if path.exists():
        raise PredictionError(f"predictions file exists: {path}")
    prob_labels = list(labels) if labels is not None else sorted({str(k) for r in rows for k in r.get("probs", {})})
    columns = ["id", "y_pred"] + [f"prob_{label}" for label in prob_labels]
    flat = []
    for row in rows:
        item = {"id": row["id"], "y_pred": row["y_pred"]}
        for label in prob_labels:
            if row.get("probs"):
                item[f"prob_{label}"] = repr(float(row["probs"][label]))
        flat.append(item)
    text = predictions_csv_text(columns, flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_test_predictions(columns, rows, expected_ids, task_type=None, labels=None):
    """Checks of a test prediction file against the test ids and the model's labels. Returns ``{ok, checks}``."""
    checks = []
    forbidden = [c for c in columns if c in FORBIDDEN_COLUMNS]
    checks.append(_check("columns", FAIL if forbidden else PASS,
                         f"the file has column(s) a test prediction must not have: {', '.join(forbidden)}"
                         if forbidden else "id, y_pred and optional prob_<label> columns"))
    ids = [r["id"] for r in rows]
    expected = [str(i) for i in expected_ids]
    duplicate = len(ids) - len(set(ids))
    missing = sorted(set(expected) - set(ids))
    extra = sorted(set(ids) - set(expected))
    problems = []
    if duplicate:
        problems.append(f"{duplicate} id(s) predicted more than once")
    if missing:
        problems.append(f"{len(missing)} test id(s) have no prediction, e.g. {missing[0]!r}")
    if extra:
        problems.append(f"{len(extra)} id(s) are not in the test manifest, e.g. {extra[0]!r}")
    checks.append(_check("ids", FAIL if problems else PASS, "; ".join(problems)
                         or f"exactly the {len(expected)} test ids, each once"))
    empty = sum(1 for r in rows if not r["y_pred"].strip())
    classification = task_type is None or "classification" in str(task_type)
    regression = task_type == "regression"
    if regression:
        bad = 0
        for r in rows:
            try:
                if not math.isfinite(float(r["y_pred"])):
                    bad += 1
            except ValueError:
                bad += 1
        checks.append(_check("values", FAIL if bad else PASS, f"{bad} y_pred value(s) are not finite numbers"
                             if bad else "every y_pred is a finite number"))
    elif task_type == "asr":
        checks.append(_check("values", WARN if empty else PASS, f"{empty} empty transcript(s)" if empty
                             else "every transcript has text"))
    else:
        checks.append(_check("values", FAIL if empty else PASS, f"{empty} empty y_pred value(s)" if empty
                             else "every y_pred has a value"))
    if classification and labels:
        known = set(map(str, labels))
        if task_type == "multilabel_classification":
            unseen = sorted({p for r in rows for p in (x.strip() for x in r["y_pred"].split("|")) if p and p not in known})
        else:
            unseen = sorted({r["y_pred"].strip() for r in rows if r["y_pred"].strip() and r["y_pred"].strip() not in known})
        checks.append(_check("labels", FAIL if unseen else PASS,
                             f"label(s) the model never saw: {', '.join(unseen[:5])}" if unseen
                             else "every predicted label is one the model was trained on"))
    prob_columns = [c for c in columns if c.startswith("prob_")]
    if prob_columns:
        names = {c[5:] for c in prob_columns}
        issues = []
        if labels and names != set(map(str, labels)):
            issues.append("prob_<label> columns differ from the model's labels")
        values = []
        try:
            values = [[float(r[c]) for c in prob_columns] for r in rows]
        except ValueError:
            issues.append("a probability is not a number")
        if values:
            if any(not math.isfinite(v) or v < 0 or v > 1 for line in values for v in line):
                issues.append("a probability is outside [0, 1] or not finite")
            elif task_type != "multilabel_classification" and any(abs(sum(line) - 1.0) > PROB_TOLERANCE
                                                                  for line in values):
                issues.append("probabilities of a row do not add up to 1")
        checks.append(_check("probabilities", FAIL if issues else PASS,
                             "; ".join(issues) or f"{len(prob_columns)} probability column(s) are valid"))
    return {"ok": not any(c["status"] == FAIL for c in checks), "checks": checks}


def spec_from_source(source, test_manifest, id_column, test_name="hidden_test", predict_name="final1",
                     base_dir=None):
    """A starting spec from a run folder or a best_run.json (decided by the path) and a test manifest."""
    path = Path(source)
    if path.is_file():
        spec_source = {"kind": "best_run", "file": str(path)}
    elif path.is_dir():
        spec_source = {"kind": "run", "run": str(path)}
    else:
        raise PredictionError(f"source not found: {source}")
    manifest = _resolve(test_manifest, base_dir)
    if not manifest.is_file():
        raise PredictionError(f"test manifest not found: {test_manifest}")
    return {"schema": SPEC_SCHEMA, "predict_name": predict_name, "source": spec_source,
            "test": {"name": test_name, "manifest": str(test_manifest), "manifest_sha256": file_sha256(manifest),
                     "id_column": id_column},
            "options": {"batch_size": 32, "device": "auto", "probabilities": True}}
