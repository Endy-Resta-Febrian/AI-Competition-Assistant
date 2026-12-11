"""Shared evaluation and prediction files (Stage 13, Phase 13.3).

Every modality hands over its predictions in ONE file format and gets
back ONE summary format, scored by the project's existing evaluators
(``src.evaluation``: ``ClassificationMetrics``, ``MulticlassMetrics``,
``RegressionMetrics``; names resolved with ``EvaluationMetricRegistry``).
Metrics that the registry does not have (``f1``, ``precision``,
``recall``, ``balanced_accuracy``, ``wer``, ``cer``, multilabel scores)
are computed here and marked as such in the summary. Nothing is trained;
no network.

Prediction file (``aica-predictions/1``, CSV, UTF-8, LF):

* ``id``       the row id of the split manifest (Phase 13.2);
* ``split``    train / validation / test (aliases val, valid, dev ...);
* ``y_true``   the truth (class label, number, reference text, or
  ``a|b`` for multilabel);
* ``y_pred``   the prediction in the same form;
* ``prob_<label>``  optional, one column per class (classification).

Supported tasks: binary, multiclass and multilabel classification,
regression, asr. Detection, segmentation and ner need structured
predictions and are scored by their modality adapter (Phase 13.4).

Safety rules:

* the test split is scored only when the run spec has ``use_test`` and
  ``final_test_acknowledged``, and only once;
* with a split manifest, every id must belong to the split it claims,
  every id of that split must be predicted, and ``y_true`` must equal
  the manifest label;
* the summary of a split is never overwritten unless asked.

``evaluate_run`` writes ``predictions_<split>.csv`` and
``<split>_summary.json`` into the run folder. ``validation_summary.json``
is a file that Stage 11 already reads as evidence (``test_summary.json``
is not).
"""

import csv
import hashlib
import io
import json
import math
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

from src.shared_training import contract
from src.shared_training.splits import ALIASES, SplitError, make_split, read_manifest, sha256_file

PHASE_13_3 = "13.3"
PREDICTIONS_SCHEMA = "aica-predictions/1"
SUMMARY_SCHEMA = "aica-eval-summary/1"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
MAX_ROWS = 5_000_000
SUPPORTED_TASKS = ("binary_classification", "multiclass_classification", "multilabel_classification", "regression",
                   "asr")
STRUCTURED_TASKS = ("detection", "segmentation", "ner")
RUN_STATUSES_OK = ("RUNNING", "COMPLETED", "STOPPED")
LABEL_SEPARATOR = "|"


class EvalError(ValueError):
    """The predictions, the request, or the run cannot be evaluated."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _split_name(value):
    name = ALIASES.get(str(value).strip().lower())
    if name is None:
        raise EvalError(f"unknown split {value!r} (use train / validation / test)")
    return name


# ---------------------------------------------------------------------------
# prediction files
# ---------------------------------------------------------------------------

def read_predictions(path):
    """Read a prediction CSV. Returns ``(columns, rows)``; every value is a string."""
    path = Path(path)
    if not path.is_file():
        raise EvalError(f"predictions not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing = [c for c in ("id", "split", "y_true", "y_pred") if c not in columns]
        if missing:
            raise EvalError(f"the prediction file needs the columns id, split, y_true, y_pred (missing: "
                            f"{', '.join(missing)})")
        if len(set(columns)) != len(columns):
            raise EvalError("the prediction file has duplicate column names")
        rows = []
        for number, row in enumerate(reader, start=1):
            if len(rows) >= MAX_ROWS:
                raise EvalError(f"more than {MAX_ROWS} rows")
            if None in row or any(v is None for v in row.values()):
                raise EvalError(f"row {number}: wrong number of fields")
            rows.append(row)
    if not rows:
        raise EvalError("the prediction file has no rows")
    return columns, rows


def predictions_text(columns, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row.get(c, "") for c in columns])
    return buffer.getvalue()


def write_predictions(path, rows, labels=None):
    """Write predictions in the shared format (for adapters). ``rows``: dicts with id, split, y_true, y_pred and
    optionally ``probs`` (``{label: probability}``). The file must not exist. Returns its SHA-256."""
    path = Path(path)
    if path.exists():
        raise EvalError(f"predictions file exists: {path}")
    prob_labels = list(labels) if labels is not None else sorted({str(k) for r in rows for k in r.get("probs", {})})
    columns = ["id", "split", "y_true", "y_pred"] + [f"prob_{label}" for label in prob_labels]
    flat = []
    for row in rows:
        item = {"id": row["id"], "split": row["split"], "y_true": row.get("y_true", ""), "y_pred": row["y_pred"]}
        for label in prob_labels:
            if row.get("probs"):
                item[f"prob_{label}"] = repr(float(row["probs"][label]))
        flat.append(item)
    text = predictions_text(columns, flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _select(rows, split):
    chosen, unknown = [], 0
    for row in rows:
        try:
            if _split_name(row["split"]) == split:
                chosen.append(row)
        except EvalError:
            unknown += 1
    return chosen, unknown


def check_predictions(rows, split, manifest=None, split_column="split", label_column=None):
    """Checks of the prediction rows of one split. ``manifest`` is ``(columns, rows)`` from ``read_manifest``."""
    checks = []
    chosen, unknown = _select(rows, split)
    checks.append(_check("split_rows", PASS if chosen else FAIL,
                         f"{len(chosen)} {split} row(s)" if chosen else f"no row for the {split} split"))
    if unknown:
        checks.append(_check("split_names", FAIL, f"{unknown} row(s) with an unknown split name"))
    ids = [r["id"] for r in chosen]
    duplicate = len(ids) - len(set(ids))
    checks.append(_check("id_unique", FAIL if duplicate else PASS,
                         f"{duplicate} id(s) predicted more than once" if duplicate else "every id once"))
    blank = sum(1 for r in chosen if not r["y_true"].strip() or not r["y_pred"].strip())
    checks.append(_check("values_present", FAIL if blank else PASS,
                         f"{blank} row(s) with an empty y_true or y_pred" if blank else "no empty y_true / y_pred"))
    if manifest is not None:
        columns, mrows = manifest
        try:
            assignment = make_split(columns, mrows, "manifest", 0, split_column=split_column)
        except SplitError as error:
            raise EvalError(f"split manifest: {error}") from error
        expected = {i for i, s in assignment.items() if s == split}
        predicted = set(ids)
        wrong = sorted(i for i in predicted if i in assignment and assignment[i] != split)
        unknown_ids = sorted(i for i in predicted if i not in assignment)
        missing = sorted(expected - predicted)
        if wrong or unknown_ids:
            checks.append(_check("manifest_ids", FAIL, f"{len(wrong)} id(s) belong to another split, "
                                                      f"{len(unknown_ids)} id(s) are not in the split manifest"))
        elif missing:
            checks.append(_check("manifest_ids", FAIL, f"{len(missing)} of {len(expected)} {split} id(s) have no "
                                                      f"prediction, e.g. {missing[0]!r}"))
        else:
            checks.append(_check("manifest_ids", PASS, f"all {len(expected)} {split} ids predicted, none from "
                                                      "another split"))
        if label_column:
            if label_column not in columns:
                raise EvalError(f"label column {label_column!r} not in the split manifest")
            truth = {r["_id"]: r[label_column] for r in mrows}
            changed = sum(1 for r in chosen if r["id"] in truth and truth[r["id"]].strip() != r["y_true"].strip())
            checks.append(_check("labels_match", FAIL if changed else PASS,
                                 f"{changed} y_true value(s) differ from the manifest label" if changed
                                 else "y_true equals the manifest label"))
    return checks


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _finite(value):
    return value is not None and isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _put(out, name, value, source):
    if _finite(value):
        out["metrics"][name] = float(value)
        out["sources"][name] = source
    else:
        out["unavailable"][name] = "not defined for these rows"


def _unavailable(out, names, reason):
    for name in names:
        out["unavailable"][name] = reason


REGISTRY_CLASSIFICATION = "src.evaluation.classification_metrics"
REGISTRY_MULTICLASS = "src.evaluation.multiclass_metrics"
REGISTRY_REGRESSION = "src.evaluation.regression_metrics"
LOCAL = "shared_training"


def _default_positive(labels):
    for candidate in ("1", "true", "yes", "positive"):
        for label in labels:
            if label.lower() == candidate:
                return label
    return labels[-1]


def _probabilities(rows, labels):
    columns = [f"prob_{label}" for label in labels]
    present = [c in rows[0] for c in columns]
    if not any(present):
        return None, None
    if not all(present):
        return None, "some prob_<label> columns are missing"
    try:
        matrix = [[float(r[c]) for c in columns] for r in rows]
    except ValueError:
        return None, "a probability is not a number"
    if any(not math.isfinite(v) for line in matrix for v in line):
        return None, "a probability is not finite"
    return matrix, None


def _classification(task, rows, positive_label, out):
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support, precision_score, recall_score)
    y_true = [r["y_true"].strip() for r in rows]
    y_pred = [r["y_pred"].strip() for r in rows]
    prob_labels = {c[5:] for c in rows[0] if c.startswith("prob_")}
    labels = sorted(set(y_true) | set(y_pred) | prob_labels)
    if task == "binary_classification" and len(labels) != 2:
        raise EvalError(f"binary_classification needs exactly 2 labels, found {len(labels)}: "
                        f"{', '.join(labels[:6])}")
    if len(labels) < 2:
        raise EvalError("classification needs at least 2 labels")
    positive = None
    if len(labels) == 2:
        positive = positive_label if positive_label is not None else _default_positive(labels)
        if positive not in labels:
            raise EvalError(f"positive label {positive!r} is not one of {', '.join(labels)}")
        out["positive_label"] = positive
    out["labels"] = labels
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _put(out, "accuracy", accuracy_score(y_true, y_pred), LOCAL)
        _put(out, "balanced_accuracy", balanced_accuracy_score(y_true, y_pred), LOCAL)
        for average in ("macro", "micro", "weighted"):
            _put(out, f"{average}_f1", f1_score(y_true, y_pred, labels=labels, average=average, zero_division=0),
                 LOCAL)
        _put(out, "macro_precision", precision_score(y_true, y_pred, labels=labels, average="macro",
                                                     zero_division=0), LOCAL)
        _put(out, "macro_recall", recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
             LOCAL)
        if positive is not None:
            _put(out, "f1", f1_score(y_true, y_pred, labels=labels, pos_label=positive, average="binary",
                                     zero_division=0), LOCAL)
            _put(out, "precision", precision_score(y_true, y_pred, labels=labels, pos_label=positive,
                                                   average="binary", zero_division=0), LOCAL)
            _put(out, "recall", recall_score(y_true, y_pred, labels=labels, pos_label=positive, average="binary",
                                             zero_division=0), LOCAL)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                                         average=None, zero_division=0)
        out["extras"]["per_class"] = {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                              "f1": float(f1[i]), "support": int(support[i])}
                                      for i, label in enumerate(labels)}
        out["extras"]["confusion_matrix"] = {"labels": labels,
                                             "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
    matrix, problem = _probabilities(rows, labels)
    prob_names = ("roc_auc", "pr_auc", "average_precision", "brier_score", "log_loss")
    if matrix is None:
        _unavailable(out, prob_names, problem or "no prob_<label> columns in the prediction file")
        return
    probs = np.asarray(matrix, dtype=float)
    try:
        if len(labels) == 2:
            from src.evaluation.classification_metrics import ClassificationMetrics
            column = labels.index(positive)
            fraction = min(1.0, max(0.05, 1.0 / len(rows) + 1e-9))
            result = ClassificationMetrics.calculate(np.asarray(y_true), probs[:, column], audit_fraction=fraction,
                                                     positive_label=positive)
            for name in prob_names:
                _put(out, name, result[name], REGISTRY_CLASSIFICATION)
        else:
            from src.evaluation.multiclass_metrics import MulticlassMetrics
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)           # raised inside the existing evaluator
                result = MulticlassMetrics.calculate(np.asarray(y_true), probs, labels=labels)
            _put(out, "log_loss", result["log_loss"], REGISTRY_MULTICLASS)
            _unavailable(out, ("roc_auc", "pr_auc", "average_precision", "brier_score"),
                         "not computed for more than 2 classes")
    except ValueError as error:
        _unavailable(out, prob_names, str(error))


def _regression(rows, out):
    import numpy as np
    from src.evaluation.regression_metrics import RegressionMetrics
    try:
        y_true = np.asarray([float(r["y_true"]) for r in rows], dtype=float)
        y_pred = np.asarray([float(r["y_pred"]) for r in rows], dtype=float)
    except ValueError as error:
        raise EvalError("regression needs numeric y_true and y_pred") from error
    try:
        result = RegressionMetrics.calculate(y_true, y_pred)
    except ValueError as error:
        raise EvalError(str(error)) from error
    for name in ("mae", "mse", "rmse", "r2", "mape"):
        if result.get(name) is None:
            out["unavailable"][name] = "y_true has no non-zero value" if name == "mape" else "not defined"
        else:
            _put(out, name, result[name], REGISTRY_REGRESSION)


def _edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, item in enumerate(a, start=1):
        current = [i]
        for j, other in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (item != other)))
        previous = current
    return previous[-1]


def _asr(rows, out):
    words = chars = word_errors = char_errors = 0
    for row in rows:
        ref = " ".join(row["y_true"].split())
        hyp = " ".join(row["y_pred"].split())
        words += len(ref.split())
        chars += len(ref)
        word_errors += _edit_distance(ref.split(), hyp.split())
        char_errors += _edit_distance(ref, hyp)
    out["extras"]["normalisation"] = "whitespace collapsed; case and punctuation kept"
    if words:
        _put(out, "wer", word_errors / words, LOCAL)
    else:
        out["unavailable"]["wer"] = "the references have no words"
    if chars:
        _put(out, "cer", char_errors / chars, LOCAL)
    else:
        out["unavailable"]["cer"] = "the references have no characters"


def _label_set(text):
    return frozenset(part.strip() for part in text.split(LABEL_SEPARATOR) if part.strip())


def _multilabel(rows, out):
    truth = [_label_set(r["y_true"]) for r in rows]
    pred = [_label_set(r["y_pred"]) for r in rows]
    labels = sorted(set().union(*truth, *pred))
    if not labels:
        raise EvalError("multilabel rows have no labels")
    tp = {label: 0 for label in labels}
    fp = dict(tp)
    fn = dict(tp)
    for t, p in zip(truth, pred):
        for label in labels:
            tp[label] += label in t and label in p
            fp[label] += label not in t and label in p
            fn[label] += label in t and label not in p

    def f1(a, b, c):
        return 2 * a / (2 * a + b + c) if (2 * a + b + c) else 0.0

    out["labels"] = labels
    _put(out, "macro_f1", sum(f1(tp[l], fp[l], fn[l]) for l in labels) / len(labels), LOCAL)
    _put(out, "micro_f1", f1(sum(tp.values()), sum(fp.values()), sum(fn.values())), LOCAL)
    _put(out, "accuracy", sum(t == p for t, p in zip(truth, pred)) / len(rows), LOCAL)
    out["extras"]["accuracy_meaning"] = "exact match of the whole label set"
    out["extras"]["per_label_f1"] = {l: f1(tp[l], fp[l], fn[l]) for l in labels}
    out["unavailable"]["roc_auc"] = "needs per-label probabilities; not supported in Phase 13.3"


def compute_metrics(task, rows, positive_label=None):
    """Score prediction rows (one split). Returns ``{metrics, sources, unavailable, extras, labels}``."""
    if task in STRUCTURED_TASKS:
        raise EvalError(f"{task} needs structured predictions (boxes, masks, spans): it is scored by its modality "
                        "adapter (Phase 13.4), not from a prediction CSV")
    if task not in SUPPORTED_TASKS:
        raise EvalError(f"unknown task {task!r}; use one of {', '.join(SUPPORTED_TASKS)}")
    if not rows:
        raise EvalError("no rows to score")
    out = {"metrics": {}, "sources": {}, "unavailable": {}, "extras": {}, "labels": None}
    if task in ("binary_classification", "multiclass_classification"):
        _classification(task, rows, positive_label, out)
    elif task == "multilabel_classification":
        _multilabel(rows, out)
    elif task == "regression":
        _regression(rows, out)
    else:
        _asr(rows, out)
    return out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate_predictions(predictions, task, split="validation", primary=None, others=(), positive_label=None,
                         manifest_path=None, id_column=None, split_column="split", label_column=None,
                         allow_test=False):
    """Check and score one split of a prediction file. Writes nothing. Returns the summary dict."""
    split = _split_name(split)
    if split == "test" and not allow_test:
        raise EvalError("the test split is scored only for a run whose spec has use_test and "
                        "final_test_acknowledged (it is for one final result)")
    if split == "train":
        raise EvalError("scoring the train split is not a result: use validation or test")
    _, rows = read_predictions(predictions)
    manifest = read_manifest(manifest_path, id_column) if manifest_path else None
    checks = check_predictions(rows, split, manifest, split_column, label_column)
    failed = [c for c in checks if c["status"] == FAIL]
    if failed:
        raise EvalError("the predictions are not valid: " + "; ".join(f"{c['check']}: {c['detail']}" for c in failed))
    chosen, _ = _select(rows, split)
    result = compute_metrics(task, chosen, positive_label)
    wanted = [m for m in ([primary] if primary else []) + list(others) if m]
    missing = [m for m in wanted if m not in result["metrics"]]
    if primary and primary in missing:
        reason = result["unavailable"].get(primary, "not computed for this task")
        raise EvalError(f"the primary metric {primary!r} cannot be computed: {reason}")
    warn = [f"{m}: {result['unavailable'].get(m, 'not computed for this task')}" for m in missing if m != primary]
    summary = {
        "schema": SUMMARY_SCHEMA, "phase": PHASE_13_3, "created_at": _now(), "task_type": task,
        "evaluation_split": split, "rows": len(chosen), "metrics": result["metrics"],
        "metric_sources": result["sources"], "unavailable": result["unavailable"],
        "primary": ({"name": primary, "value": result["metrics"][primary], "direction": contract.direction(primary)}
                    if primary else None),
        "labels": result["labels"], "positive_label": result.get("positive_label"), "extras": result["extras"], "warnings": warn,
        "checks": checks,
        "predictions": {"file": str(predictions), "sha256": sha256_file(predictions)},
        "split_manifest": ({"file": str(manifest_path), "sha256": sha256_file(manifest_path)} if manifest_path
                           else None),
    }
    return summary


def _write_json(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = Path(str(path) + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluate_run(folder, predictions, split="validation", manifest_path=None, id_column=None, split_column="split",
                 label_column=None, positive_label=None, overwrite=False):
    """Score a run folder (Phase 13.1) from a prediction file and write its summary. Returns the summary."""
    folder = Path(folder)
    split = _split_name(split)
    problems = contract.check_run_folder(folder)
    if problems:
        raise EvalError("the run folder is not valid: " + "; ".join(problems))
    meta = contract.read_metadata(folder)
    wrapper = json.loads((folder / contract.SPEC_FILE).read_bytes().decode("utf-8-sig"))
    spec = wrapper["spec"]
    if meta.get("status") not in RUN_STATUSES_OK:
        raise EvalError(f"a {meta.get('status')} run cannot be evaluated (it must be RUNNING, COMPLETED or STOPPED)")
    splits = spec.get("splits", {})
    allow_test = splits.get("use_test") is True and splits.get("final_test_acknowledged") is True
    if split == "test":
        if not allow_test:
            raise EvalError("this run's spec does not allow the test split (use_test and final_test_acknowledged)")
        if meta.get("test_evaluated"):
            raise EvalError("the test split of this run was already scored; it is for one final result")
    summary_name = f"{split}_summary.json"
    predictions_name = f"predictions_{split}.csv"
    if not overwrite and ((folder / summary_name).exists() or (folder / predictions_name).exists()):
        raise EvalError(f"{summary_name} already exists (use --overwrite for a validation re-score)")
    if split == "test" and ((folder / summary_name).exists() or (folder / predictions_name).exists()):
        raise EvalError("the test summary exists; it is never overwritten")
    metrics = spec["metrics"]
    summary = evaluate_predictions(predictions, spec["task_type"], split, metrics["primary"],
                                   metrics.get("others") or (), positive_label, manifest_path, id_column,
                                   split_column, label_column, allow_test=allow_test)
    if manifest_path and sha256_file(manifest_path) != meta.get("manifest_sha256"):
        raise EvalError("the split manifest is not the file this run was planned with (manifest_sha256 differs)")
    columns, rows = read_predictions(predictions)
    chosen, _ = _select(rows, split)
    text = predictions_text(columns, chosen)
    (folder / predictions_name).write_bytes(text.encode("utf-8"))
    summary["predictions"]["copy"] = predictions_name
    summary["predictions"]["copy_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    summary.update({"run_id": meta.get("run_id"), "model_id": meta.get("model_id"), "dataset": meta.get("dataset"),
                    "pretrained": meta.get("pretrained"), "initialization": meta.get("initialization"),
                    "manifest_sha256": meta.get("manifest_sha256"), "spec_sha256": meta.get("spec_sha256"),
                    "seed": meta.get("seed"), "training_seconds": meta.get("training_seconds")})
    digest = _write_json(folder / summary_name, summary)
    evaluations = dict(meta.get("evaluations") or {})
    evaluations[split] = {"summary": summary_name, "summary_sha256": digest, "predictions": predictions_name,
                          "rows": summary["rows"], "at": summary["created_at"]}
    fields = {"evaluations": evaluations}
    if split == "test":
        fields["test_evaluated"] = True
    contract.update_run(folder, meta["status"], **fields)
    summary["files"] = [predictions_name, summary_name]
    return summary
