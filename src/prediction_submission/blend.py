"""Blending of predictions (Stage 14, Phase 14.5).

Several COMPLETED predictions of the same task, data and test file can
be blended into one new prediction. The blend is an ordinary prediction
folder (so mapping, validation and the ledger work on it unchanged): its
status moves through the same lifecycle of Phase 14.2, with a loader
that reads the component files instead of a model.

Rules:

* components: at least two, each COMPLETED and valid, same task,
  modality, dataset, test manifest SHA-256 and labels, exactly the same
  test ids, the same primary metric; tasks: binary classification,
  multiclass classification, regression;
* weights come from the **validation** split only:
  ``equal``; ``score`` (proportional to the validation score of the
  run, or to its inverse for a metric where lower is better);
  ``explicit`` (numbers you give, normalised). The test file never
  decides a weight and no test label exists to do it;
* classification averages the probabilities of the components (every
  component needs ``prob_<label>`` for every label; binary uses the 0.5
  rule on the positive label, multiclass the largest probability) and
  regression averages the values;
* the blend is **scored on the validation split** by the shared
  evaluation (Phase 13.3) using the validation predictions the runs kept:
  the same ids, probabilities for classification. Without that score the
  blend is refused unless ``allow_unscored``. The report says whether the
  blend beats the best single run; it may not.

The blend folder keeps ``blend.json`` (components, their SHA-256, the
weights and the validation result) and a ``blend`` entry in its metadata.
Standard library plus the Stage 13 evaluation (numpy, sklearn). No network.
"""

import copy
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import contract as pc
from src.prediction_submission import inference as pi
from src.shared_training import evaluation

PHASE_14_5 = "14.5"
BLEND_SCHEMA = "aica-blend/1"
BLEND_FILE = "blend.json"
METHODS = ("equal", "score", "explicit")
TASKS = ("binary_classification", "multiclass_classification", "regression")
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


class BlendError(pc.PredictionError):
    """The blend cannot be planned or made."""


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _read_json(path):
    return pc._read_json(path)


def load_components(folders):
    """Read the predictions to blend. Raises ``BlendError`` when one cannot be a component."""
    components = []
    for folder in folders:
        folder = Path(folder)
        problems = pc.check_prediction_folder(folder)
        if problems:
            raise BlendError(f"{folder}: the prediction folder is not valid: {problems[0]}")
        meta = pc.read_metadata(folder)
        if meta.get("status") != "COMPLETED":
            raise BlendError(f"{folder}: the prediction is {meta.get('status')}, not COMPLETED")
        columns, rows = pc.read_test_predictions(folder / meta["predictions"]["file"])
        run = Path(meta.get("source_run") or "")
        summary = _read_json(run / "validation_summary.json") or {}
        validation = None
        path = run / "predictions_validation.csv"
        if path.is_file():
            try:
                validation = evaluation.read_predictions(path)
            except evaluation.EvalError:
                validation = None
        components.append({"folder": str(folder), "meta": meta, "columns": columns, "rows": rows,
                           "summary": summary, "primary": summary.get("primary"),
                           "positive_label": summary.get("positive_label"),
                           "validation": validation})
    return components


def _check_components(components):
    checks = []
    if len(components) < 2:
        return [_check("components", FAIL, "a blend needs at least two predictions")]
    first = components[0]["meta"]
    problems = []
    seen = set()
    for item in components:
        meta = item["meta"]
        key = (item["folder"], meta.get("predict_id"))
        if key in seen:
            problems.append("the same prediction is given twice")
        seen.add(key)
        for field in ("task_type", "modality", "dataset", "test_manifest_sha256"):
            if meta.get(field) != first.get(field):
                problems.append(f"{field} differs: {meta.get(field)!r} against {first.get(field)!r}")
        if list(meta.get("labels") or []) != list(first.get("labels") or []):
            problems.append("the labels differ")
        if sorted(r["id"] for r in item["rows"]) != sorted(r["id"] for r in components[0]["rows"]):
            problems.append("the predicted test ids differ")
        primary = item["primary"] or {}
        if primary.get("name") != (components[0]["primary"] or {}).get("name"):
            problems.append("the primary metric of the runs differs")
        if not primary:
            problems.append(f"{item['folder']}: the run has no validation primary metric")
    if first.get("task_type") not in TASKS:
        problems.append(f"blending supports {', '.join(TASKS)} (this is {first.get('task_type')})")
    checks.append(_check("components", FAIL if problems else PASS, "; ".join(dict.fromkeys(problems))
                         or f"{len(components)} COMPLETED predictions of the same task, data and test file"))
    if not problems and first.get("task_type") != "regression":
        missing = [i["folder"] for i in components
                   if {c[5:] for c in i["columns"] if c.startswith("prob_")} != set(map(str, first.get("labels") or []))]
        checks.append(_check("probabilities", FAIL if missing else PASS,
                             f"no probability for every label in: {missing[0]}" if missing
                             else "every component has a probability for every label"))
    return checks


def compute_weights(components, method="equal", explicit=None):
    """Normalised weights from the validation split (or the numbers you give)."""
    n = len(components)
    if method not in METHODS:
        raise BlendError(f"method must be one of {', '.join(METHODS)}")
    if method == "equal":
        raw = [1.0] * n
    elif method == "explicit":
        if not isinstance(explicit, (list, tuple)) or len(explicit) != n:
            raise BlendError(f"explicit weights need {n} numbers")
        raw = []
        for value in explicit:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise BlendError("weights must be finite numbers from 0")
            raw.append(float(value))
    else:
        raw = []
        for item in components:
            primary = item["primary"] or {}
            value = primary.get("value")
            if not isinstance(value, (int, float)) or value <= 0:
                raise BlendError("weights by score need a positive validation score for every run (use equal or "
                                 "explicit weights)")
            raw.append(1.0 / value if primary.get("direction") == "lower" else float(value))
    total = sum(raw)
    if total <= 0:
        raise BlendError("the weights add up to zero")
    return [w / total for w in raw]


def _blend(task, labels, positive, per_component, weights):
    """Blend ``per_component`` (list of ``{id: row}``) into ``{id: {"y_pred", "probs"}}`` in the first one's order."""
    result = {}
    for key in per_component[0]:
        if task == "regression":
            value = sum(w * float(c[key]["y_pred"]) for w, c in zip(weights, per_component))
            result[key] = {"y_pred": repr(value), "probs": None}
            continue
        probs = {label: sum(w * float(c[key][f"prob_{label}"]) for w, c in zip(weights, per_component))
                 for label in labels}
        if task == "binary_classification" and len(labels) == 2:
            pos = str(positive) if positive is not None else labels[1]
            other = labels[0] if pos == labels[1] else labels[1]
            winner = pos if probs[pos] >= 0.5 else other
        else:
            winner = max(labels, key=lambda label: (probs[label], -labels.index(label)))
        result[key] = {"y_pred": winner, "probs": probs}
    return result


def _validation_score(components, weights, task, labels):
    """Score the blend on the validation split. Returns the result dict (``available`` False with a reason)."""
    unavailable = lambda reason: {"available": False, "reason": reason}                      # noqa: E731
    if any(c["validation"] is None for c in components):
        return unavailable("a run kept no validation predictions (predictions_validation.csv)")
    maps = []
    for item in components:
        rows = [r for r in item["validation"][1] if r.get("split", "").strip().lower() in ("validation", "val", "valid")]
        maps.append({r["id"]: r for r in rows})
    ids = list(maps[0])
    if not ids or any(set(m) != set(ids) for m in maps):
        return unavailable("the runs were validated on different rows")
    if any(m[i]["y_true"] != maps[0][i]["y_true"] for m in maps for i in ids):
        return unavailable("the runs disagree on the validation targets")
    if task != "regression":
        for item in components:
            if not all(f"prob_{label}" in item["validation"][0] for label in labels):
                return unavailable("a run kept no validation probabilities for every label")
    blended = _blend(task, labels, components[0]["positive_label"], maps, weights)
    primary = components[0]["primary"]
    rows = [{"id": i, "split": "validation", "y_true": maps[0][i]["y_true"], "y_pred": blended[i]["y_pred"],
             "probs": blended[i]["probs"]} for i in ids]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "blend_validation.csv"
        evaluation.write_predictions(path, rows, labels if task != "regression" else [])
        try:
            summary = evaluation.evaluate_predictions(path, task, "validation", primary["name"],
                                                      positive_label=components[0]["positive_label"])
        except evaluation.EvalError as error:
            return unavailable(f"the blend could not be scored: {error}")
    value = summary["primary"]["value"]
    lower = primary.get("direction") == "lower"
    singles = [{"folder": c["folder"], "value": c["primary"]["value"]} for c in components]
    best = (min if lower else max)(singles, key=lambda s: s["value"])
    improves = value < best["value"] if lower else value > best["value"]
    return {"available": True, "metric": primary["name"], "direction": primary.get("direction"), "value": value,
            "rows": len(ids), "best_single": best, "improves_on_best_single": bool(improves), "singles": singles}


def plan_blend(folders, method="equal", explicit=None):
    """Checks, weights and the validation score of a blend. Writes nothing."""
    components = load_components(folders)
    checks = _check_components(components)
    plan = {"ok": False, "checks": checks, "weights": None, "validation": None, "method": method, "components": [
        {"folder": c["folder"], "predict_id": c["meta"].get("predict_id"), "run_id": c["meta"].get("source_run_id"),
         "predictions_sha256": c["meta"]["predictions"]["sha256"], "validation_primary": c["primary"]} for c in components]}
    if any(c["status"] == FAIL for c in checks):
        return plan, components
    try:
        weights = compute_weights(components, method, explicit)
    except BlendError as error:
        checks.append(_check("weights", FAIL, str(error)))
        return plan, components
    plan["weights"] = weights
    checks.append(_check("weights", PASS, f"{method}: " + ", ".join(f"{w:.3f}" for w in weights)
                         + " (from the validation split only)"))
    meta = components[0]["meta"]
    labels = [str(x) for x in (meta.get("labels") or [])]
    plan["validation"] = _validation_score(components, weights, meta["task_type"], labels)
    validation = plan["validation"]
    if not validation["available"]:
        checks.append(_check("validation", WARN, validation["reason"]))
    elif validation["improves_on_best_single"]:
        checks.append(_check("validation", PASS, f"{validation['metric']} {validation['value']:.6g} beats the best "
                                                 f"single run ({validation['best_single']['value']:.6g})"))
    else:
        checks.append(_check("validation", WARN, f"{validation['metric']} {validation['value']:.6g} does not beat the "
                                                 f"best single run ({validation['best_single']['value']:.6g})"))
    plan["ok"] = not any(c["status"] == FAIL for c in checks)
    return plan, components


def create_blend(folders, name, predictions_root, method="equal", explicit=None, models_dir=None, base_dir=None,
                 allow_unscored=False, now=None):
    """Make the blend prediction folder and fill it. Returns ``{folder, outcome, plan}``."""
    plan, components = plan_blend(folders, method, explicit)
    if not plan["ok"]:
        raise BlendError("the blend is not possible: " + "; ".join(
            f"{c['check']}: {c['detail']}" for c in plan["checks"] if c["status"] == FAIL))
    validation = plan["validation"]
    if not validation["available"] and not allow_unscored:
        raise BlendError(f"the blend cannot be scored on validation ({validation['reason']}): refused "
                         "(allow_unscored overrides, and the blend is then not judged)")
    base_dir = base_dir or Path.cwd()
    wrapper = _read_json(Path(components[0]["folder"]) / pc.SPEC_FILE)
    spec = copy.deepcopy(wrapper["spec"])
    spec["predict_name"] = name
    meta = components[0]["meta"]
    if meta["task_type"] != "regression":
        spec["options"]["probabilities"] = True
    created = pc.init_prediction(spec, predictions_root, models_dir, base_dir, now)
    folder = Path(created["folder"])
    blend = {"schema": BLEND_SCHEMA, "phase": PHASE_14_5, "created_at": datetime.now(timezone.utc).isoformat(),
             "method": method, "weights": plan["weights"], "components": plan["components"], "validation": validation}
    pc.update_prediction(folder, "PLANNED", model_id="blend", blend=blend,
                         validation_primary=({"name": validation["metric"], "value": validation["value"],
                                              "direction": validation["direction"]} if validation["available"]
                                             else None))
    text = json.dumps(blend, indent=2, ensure_ascii=False) + "\n"
    tmp = folder / (BLEND_FILE + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, folder / BLEND_FILE)
    labels = [str(x) for x in (meta.get("labels") or [])]
    per_component = [{r["id"]: r for r in c["rows"]} for c in components]
    blended = _blend(meta["task_type"], labels, components[0]["positive_label"], per_component, plan["weights"])

    def loader(ctx):
        def predict_batch(rows):
            return [{"id": r["id"], "y_pred": blended[r["id"]]["y_pred"], "probs": blended[r["id"]]["probs"]}
                    for r in rows]
        return predict_batch

    outcome = pi.execute_prediction(folder, loader, models_dir=models_dir, base_dir=base_dir)
    return {"folder": str(folder), "outcome": outcome, "plan": plan}


def check_blend_folder(folder):
    """Does a blend folder still match its ``blend.json``? Returns a list of problems."""
    folder = Path(folder)
    blend = _read_json(folder / BLEND_FILE)
    if not blend or blend.get("schema") != BLEND_SCHEMA:
        return [f"{BLEND_FILE} is not a blend record"]
    problems = []
    meta = pc._read_json(folder / pc.METADATA_FILE) or {}
    if meta.get("blend") != blend:
        problems.append("the blend record differs from the prediction metadata")
    for item in blend.get("components", []):
        path = Path(item["folder"])
        current = pc._read_json(path / pc.METADATA_FILE) or {}
        if (current.get("predictions") or {}).get("sha256") != item.get("predictions_sha256"):
            problems.append(f"component {item['folder']} changed after the blend was made")
    return problems


__all__ = ["BlendError", "check_blend_folder", "compute_weights", "create_blend", "load_components", "plan_blend"]
