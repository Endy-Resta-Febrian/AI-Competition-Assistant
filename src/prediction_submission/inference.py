"""Inference adapters: dry run, resources, batches, resume, determinism (Stage 14, Phase 14.2).

Phase 14.1 made a PLANNED prediction folder. This module fills it, for
every modality, without calling a pipeline itself. What a modality
needs is a *loader*, a function you give it:

    def loader(ctx):
        model = load_my_model(ctx.checkpoint, ctx.labels)       # your code, from the run's own checkpoint
        def predict_batch(rows):                                # rows: list of dicts of the test manifest
            return [{"id": r["id"], "y_pred": "1", "probs": {"0": 0.2, "1": 0.8}} for r in rows]
        return predict_batch

``ctx`` has ``checkpoint`` (path, sha256, epoch, or None), ``run_folder``,
``run_spec``, ``task_type``, ``labels``, ``options`` (batch size, device,
probabilities), ``device`` and ``should_stop()``. Rows given to
``predict_batch`` never contain a label column (``y_true``, ``split``,
``label``, ``target`` and the target column of the training spec): a
test label cannot leak into a prediction.

* ``plan_prediction``: the dry run (spec re-validated, adapter, libraries,
  test rows, checkpoint, memory and time estimate, disk). Writes
  ``prediction_plan.json`` only when asked.
* ``execute_prediction`` / ``resume_prediction``: predicts the test rows
  in batches, appends every batch to ``partial_predictions.jsonl`` and
  records progress in ``predict_state.json``. A stopped or crashed run
  resumes after the last whole batch. Every batch is checked (same ids in
  the same order, a value for every row). The finished file is checked with
  ``check_test_predictions`` and written as ``test_predictions.csv``.
* ``check_determinism``: loads the model twice and predicts a sample
  (repeatability), then one row at a time (batch-size invariance), and
  writes ``determinism_check.json``. A predictor that is not repeatable is
  reported, never hidden.

Standard library only (the estimate uses the Stage 10 / 11 formulas).
No network, no upload. Test labels are not read.
"""

import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import contract as pc
from src.shared_training import adapters as run_adapters
from src.shared_training import contract as run_contract

PHASE_14_2 = "14.2"
PLAN_SCHEMA = "aica-prediction-plan/1"
PLAN_FILE = "prediction_plan.json"
STATE_SCHEMA = "aica-predict-state/1"
STATE_FILE = "predict_state.json"
PARTIAL_FILE = "partial_predictions.jsonl"
STOP_FILE = "STOP_REQUESTED"
DETERMINISM_SCHEMA = "aica-determinism/1"
DETERMINISM_FILE = "determinism_check.json"
STALE_SECONDS = 600
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
SAMPLE_DEFAULT = 16
TOLERANCE_DEFAULT = 1e-6

# What each modality needs to predict. Libraries and tasks are those of the training adapter of Stage 13: a
# model is predicted with the libraries it was trained with. Weights come from the run's own checkpoint.
INFERENCE = {m: {"modules": run_adapters.ADAPTERS[m]["modules"], "optional": run_adapters.ADAPTERS[m]["optional"],
                 "tasks": run_adapters.ADAPTERS[m]["tasks"]} for m in run_adapters.ADAPTERS}
LOADER_NOTE = ("no existing pipeline is called by the shared layer: the loader you give loads the weights of the "
               "run's checkpoint (or trains-free baseline) and returns predict_batch(rows)")


class InferenceError(pc.PredictionError):
    """The prediction cannot be planned, started, resumed or stopped."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(moment=None):
    return (moment or _now()).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _write_json(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
    os.replace(temporary, path)


def _read_json(path):
    try:
        return json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None


def _load_prediction(folder):
    folder = Path(folder)
    problems = pc.check_prediction_folder(folder)
    if problems:
        raise InferenceError("the prediction folder is not valid: " + "; ".join(problems))
    wrapper = _read_json(folder / pc.SPEC_FILE)
    return folder, pc.read_metadata(folder), wrapper["spec"], wrapper.get("source") or {}


def _run_spec(source):
    wrapper = _read_json(Path(source.get("folder", "")) / run_contract.SPEC_FILE) if source.get("folder") else None
    return (wrapper or {}).get("spec") or {}


def hidden_columns(run_spec=None):
    """Columns that are never given to a predictor: label columns."""
    hidden = set(pc.FORBIDDEN_COLUMNS)
    target = ((run_spec or {}).get("dataset") or {}).get("target_column")
    if isinstance(target, str) and target:
        hidden.add(target)
    return hidden


def read_test_rows(spec, base_dir=None, hidden=None):
    """Rows of the test manifest (dicts of strings) without label columns. The manifest hash must match the spec."""
    test = spec["test"]
    path = pc._resolve(test["manifest"], base_dir)
    try:
        if pc.file_sha256(path) != test["manifest_sha256"]:
            raise InferenceError("the test manifest changed since the prediction was planned (SHA-256 differs)")
        hidden = set(hidden) if hidden is not None else set(pc.FORBIDDEN_COLUMNS)
        hidden.discard(test["id_column"])
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if test["id_column"] not in (reader.fieldnames or []):
                raise InferenceError(f"id column {test['id_column']!r} is not in the test manifest")
            rows = []
            for row in reader:
                if len(rows) >= pc.MAX_ROWS:
                    raise InferenceError(f"more than {pc.MAX_ROWS} rows")
                item = {k: v for k, v in row.items() if k not in hidden and k is not None}
                item["id"] = str(row[test["id_column"]])
                rows.append(item)
    except (OSError, csv.Error, UnicodeDecodeError) as error:
        raise InferenceError(f"cannot read the test manifest: {error}") from error
    return rows


# ---------------------------------------------------------------------------
# dry run
# ---------------------------------------------------------------------------

def estimate_inference(modality, parameters, parameter_source, rows, batch_size, device_ask="auto", hardware=None):
    """Memory and time of predicting ``rows`` rows. Order of magnitude only (forward pass, no gradients)."""
    from src.model_discovery import hardware_fit as hf
    from src.model_recommendation.training_strategy import estimate_time
    result = {"parameters": parameters, "parameter_source": parameter_source, "rows": rows, "batch_size": batch_size,
              "memory": None, "time": None, "verdict": hf.UNKNOWN, "notes": []}
    if not parameters:
        result["notes"].append("parameter count unknown: no memory or time estimate (give model.parameters in the "
                               "run spec or register the model)")
        return result
    gpu_gb = hardware.best_gpu_gb if hardware else None
    device = "cpu" if device_ask == "cpu" or (device_ask == "auto" and hardware and not gpu_gb) else "gpu"
    weights = parameters * hf.RUN_DTYPES["fp32"] / hf.GB
    required = weights + hf.RUNTIME_OVERHEAD_GB
    available = (hardware.ram_gb if device == "cpu" else gpu_gb) if hardware else None
    result["memory"] = {"required_gb": round(required, 3), "ram_for_loading_gb": round(weights + hf.LOAD_RAM_EXTRA_GB, 3),
                        "available_gb": available, "on": device if hardware else device_ask}
    result["verdict"] = hf._verdict(required, available, hf.DEFAULT_MARGIN)
    result["notes"].append("weights in fp32 plus runtime overhead; the size of a batch is not modelled: if memory "
                           "runs out, lower options.batch_size")
    result["time"] = estimate_time(parameters, modality, max(int(rows), 1), 1, "forward", device if hardware else "gpu")
    if hardware is None:
        result["notes"].append("hardware not given: pass --hardware FILE or --detect-hardware for a verdict")
    return result


def plan_prediction(folder, models_dir=None, base_dir=None, hardware=None, write=False, find_spec=None):
    """Dry run of a prediction folder. Returns the plan; ``ready`` is false on any FAIL."""
    find_spec = find_spec or importlib.util.find_spec
    folder, meta, spec, source = _load_prediction(folder)
    base_dir = base_dir or Path.cwd()
    checks = []
    validation = pc.validate_predict_spec(spec, models_dir, base_dir)
    failed = [c for c in validation["checks"] if c["status"] == FAIL]
    warned = [c for c in validation["checks"] if c["status"] == WARN]
    checks.append(_check("spec", FAIL if failed else WARN if warned else PASS,
                         "; ".join(f"{c['check']}: {c['detail']}" for c in (failed or warned))
                         or "the prediction spec and its source run still validate"))
    plan = {"schema": PLAN_SCHEMA, "phase": PHASE_14_2, "created_at": _iso(), "predict_name": spec.get("predict_name"),
            "modality": meta.get("modality"), "task_type": meta.get("task_type"), "checks": checks, "ready": False,
            "spec_sha256": meta.get("spec_sha256"), "loader_note": LOADER_NOTE,
            "options": {"batch_size": spec["options"].get("batch_size"), "device": spec["options"].get("device"),
                        "probabilities": spec["options"].get("probabilities")}}
    adapter = INFERENCE.get(meta.get("modality"))
    if adapter is None:
        checks.append(_check("adapter", FAIL, f"no inference adapter for modality {meta.get('modality')!r}"))
        return _finish(plan, folder, write)
    if meta.get("task_type") not in adapter["tasks"]:
        checks.append(_check("adapter", FAIL, f"the {meta['modality']} adapter does not predict {meta.get('task_type')} "
                                              f"(it predicts: {', '.join(adapter['tasks'])})"))
        return _finish(plan, folder, write)
    checks.append(_check("adapter", PASS, f"{meta['modality']} / {meta['task_type']}"))
    missing = [m for m in adapter["modules"] if find_spec(m) is None]
    optional = [m for m in adapter["optional"] if find_spec(m) is None]
    if spec["options"].get("device") == "cuda" and find_spec("torch") is None:
        missing.append("torch")
    checks.append(_check("libraries", FAIL if missing else WARN if optional else PASS,
                         ("missing: " + ", ".join(sorted(set(missing)))) if missing else
                         (("optional libraries not installed: " + ", ".join(optional)) if optional
                          else "all required libraries are installed")))
    rows = None
    try:
        rows = read_test_rows(spec, base_dir, hidden_columns(_run_spec(source)))
        checks.append(_check("test_rows", PASS if rows else FAIL,
                             f"{len(rows)} test rows, label columns hidden from the predictor" if rows
                             else "the test manifest has no rows"))
    except InferenceError as error:
        checks.append(_check("test_rows", FAIL, str(error)))
    plan["rows"] = len(rows) if rows is not None else None
    checkpoint = source.get("checkpoint")
    checks.append(_check("checkpoint", PASS if checkpoint else WARN,
                         f"checkpoint of epoch {checkpoint['epoch']} is given to the loader" if checkpoint
                         else "no checkpoint was recorded by the run: the loader must load its own model"))
    run_spec = _run_spec(source)
    parameters, parameter_source = (run_adapters.model_parameters(run_spec, models_dir) if run_spec.get("model")
                                    else (None, "unknown"))
    estimate = estimate_inference(meta.get("modality"), parameters, parameter_source, plan["rows"] or 0,
                                  int(spec["options"].get("batch_size") or 1), spec["options"].get("device", "auto"),
                                  hardware)
    plan["resources"] = estimate
    detail = f"memory verdict {estimate['verdict']}"
    if estimate["memory"]:
        detail += (f": needs about {estimate['memory']['required_gb']} GB on {estimate['memory']['on']}, "
                   f"available {estimate['memory']['available_gb']}")
    checks.append(_check("resources", FAIL if estimate["verdict"] == "NO_FIT" else
                         WARN if estimate["verdict"] in ("TIGHT", "UNKNOWN") else PASS, detail))
    if (folder / pc.PREDICTIONS_FILE).exists():
        checks.append(_check("output", FAIL, f"{pc.PREDICTIONS_FILE} already exists in the prediction folder"))
    else:
        checks.append(_check("output", PASS, f"{pc.PREDICTIONS_FILE} will be created"))
    if hardware and hardware.disk_free_gb is not None and hardware.disk_free_gb < 0.2:
        checks.append(_check("disk", WARN, "less than 0.2 GB of free disk"))
    return _finish(plan, folder, write)


def _finish(plan, folder, write):
    plan["ready"] = not any(c["status"] == FAIL for c in plan["checks"])
    if write:
        target = Path(folder) / PLAN_FILE
        text = json.dumps(plan, indent=2, ensure_ascii=False, default=str) + "\n"
        temporary = Path(str(target) + ".tmp")
        temporary.write_bytes(text.encode("utf-8"))
        os.replace(temporary, target)
        plan["file"] = str(target)
        plan["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return plan


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------

class PredictContext:
    """What a loader gets."""

    def __init__(self, folder, spec, meta, source, run_spec, base_dir=None):
        self.folder = Path(folder)
        self.spec = spec
        self.options = dict(spec["options"])
        self.task_type = meta.get("task_type")
        self.modality = meta.get("modality")
        self.labels = list(meta.get("labels") or [])
        self.checkpoint = source.get("checkpoint")
        self.run_folder = source.get("folder")
        self.run_spec = run_spec
        self.device = self.options.get("device", "auto")
        self.base_dir = base_dir

    def should_stop(self):
        return (self.folder / STOP_FILE).exists()


def _import_loader(path):
    module, _, name = str(path).partition(":")
    if not module or not name:
        raise InferenceError("the loader must look like package.module:function")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise InferenceError(f"cannot load the loader {path!r}: {error}") from error


def read_state(folder):
    path = Path(folder) / STATE_FILE
    if not path.is_file():
        return None
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("schema") != STATE_SCHEMA:
        raise InferenceError(f"{path} is not a prediction state record")
    return data


def _read_partial(path, expected_ids):
    """Valid rows of the partial file: a prefix of the test ids. A torn last line is dropped (and reported)."""
    rows, torn = [], False
    if Path(path).is_file():
        with open(path, "rb") as handle:
            for number, line in enumerate(handle):
                try:
                    row = json.loads(line.decode("utf-8"))
                except ValueError:
                    torn = True
                    break
                if number >= len(expected_ids) or str(row.get("id")) != expected_ids[number] or "y_pred" not in row:
                    raise InferenceError(f"{PARTIAL_FILE} does not match the test ids at row {number + 1}: "
                                         "delete it and start over")
                rows.append(row)
    return rows, torn


def resume_info(folder):
    """Where would a resume continue? Changes nothing."""
    folder, meta, spec, source = _load_prediction(folder)
    info = {"status": meta.get("status"), "can_resume": False, "reason": None, "rows_done": 0}
    if meta.get("status") != "STOPPED":
        info["reason"] = f"only a STOPPED prediction can be resumed (this one is {meta.get('status')})"
        return info
    done = 0
    path = folder / PARTIAL_FILE
    if path.is_file():
        for line in path.read_bytes().splitlines():
            try:
                json.loads(line.decode("utf-8"))
            except ValueError:
                break
            done += 1
    info.update({"rows_done": done, "can_resume": True, "reason": f"resume after {done} predicted row(s)"})
    return info


def _batch_problem(batch, result, probabilities, labels):
    if not isinstance(result, list) or len(result) != len(batch):
        return f"predict_batch returned {len(result) if isinstance(result, list) else type(result).__name__} " \
               f"result(s) for {len(batch)} row(s)"
    for row, item in zip(batch, result):
        if not isinstance(item, dict) or str(item.get("id")) != row["id"]:
            return f"the result for id {row['id']!r} is missing or in a different order"
        value = item.get("y_pred")
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return f"id {row['id']!r} has no usable y_pred"
        if probabilities:
            probs = item.get("probs")
            if not isinstance(probs, dict) or (labels and set(map(str, probs)) != set(map(str, labels))):
                return f"id {row['id']!r} needs probs for every label (options.probabilities is on)"
    return None


def execute_prediction(folder, loader, resume=False, models_dir=None, base_dir=None, allow_warnings=True):
    """Predict the test rows of a PLANNED (or, with ``resume``, STOPPED) prediction folder."""
    folder, meta, spec, source = _load_prediction(folder)
    base_dir = base_dir or Path.cwd()
    if not callable(loader):
        loader = _import_loader(loader)
    status = meta.get("status")
    if resume and status != "STOPPED":
        raise InferenceError(f"cannot resume: only a STOPPED prediction can be resumed (this one is {status})")
    if not resume and status != "PLANNED":
        raise InferenceError(f"only a PLANNED prediction can be started (this one is {status}); use resume for a "
                             "STOPPED one")
    plan = plan_prediction(folder, models_dir, base_dir)
    if not plan["ready"]:
        failed = [c for c in plan["checks"] if c["status"] == FAIL]
        raise InferenceError("the dry run failed: " + "; ".join(f"{c['check']}: {c['detail']}" for c in failed))
    if not allow_warnings and any(c["status"] == WARN for c in plan["checks"]):
        raise InferenceError("the dry run has warnings and warnings are not allowed")
    run_spec = _run_spec(source)
    rows = read_test_rows(spec, base_dir, hidden_columns(run_spec))
    ids = [r["id"] for r in rows]
    partial_path = folder / PARTIAL_FILE
    done_rows, torn = ([], False)
    if resume:
        done_rows, torn = _read_partial(partial_path, ids)
        with open(partial_path, "wb") as handle:                    # rewrite without a torn last line
            for item in done_rows:
                handle.write((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
    elif partial_path.exists():
        raise InferenceError(f"{PARTIAL_FILE} exists for a PLANNED prediction: remove it first")
    state = {"schema": STATE_SCHEMA, "phase": PHASE_14_2, "rows_total": len(rows), "rows_done": len(done_rows),
             "batch_size": int(spec["options"]["batch_size"]), "started_at": _iso(), "heartbeat_at": _iso(),
             "resumes": (read_state(folder) or {}).get("resumes", 0) + (1 if resume else 0), "torn_line_dropped": torn}
    stop_file = folder / STOP_FILE
    if stop_file.exists():
        stop_file.unlink()
    _write_json(folder / STATE_FILE, state)
    pc.update_prediction(folder, "RUNNING", **({"started_at": _iso()} if not resume else {"resumed_at": _iso()}))
    ctx = PredictContext(folder, spec, meta, source, run_spec, base_dir)
    outcome = {"status": None, "rows": len(rows), "rows_done": len(done_rows), "error": None, "checks": None}
    batch_size = state["batch_size"]
    try:
        predict_batch = loader(ctx)
        if not callable(predict_batch):
            raise InferenceError("the loader must return a function predict_batch(rows)")
        with open(partial_path, "ab") as handle:
            while len(done_rows) < len(rows):
                if ctx.should_stop():
                    pc.update_prediction(folder, "STOPPED", stop_reason="stop requested", stopped_at=_iso())
                    stop_file.unlink()
                    outcome.update({"status": "STOPPED", "rows_done": len(done_rows)})
                    return outcome
                batch = rows[len(done_rows):len(done_rows) + batch_size]
                result = predict_batch([dict(r) for r in batch])
                problem = _batch_problem(batch, result, bool(spec["options"].get("probabilities")), ctx.labels)
                if problem:
                    raise InferenceError(problem)
                for item in result:
                    line = {"id": str(item["id"]), "y_pred": item["y_pred"] if isinstance(item["y_pred"], (int, float))
                            and not isinstance(item["y_pred"], bool) else str(item["y_pred"])}
                    if item.get("probs"):
                        line["probs"] = {str(k): float(v) for k, v in item["probs"].items()}
                    handle.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
                    done_rows.append(line)
                handle.flush()
                os.fsync(handle.fileno())
                state.update({"rows_done": len(done_rows), "heartbeat_at": _iso()})
                _write_json(folder / STATE_FILE, state)
    except KeyboardInterrupt:
        pc.update_prediction(folder, "STOPPED", stop_reason="interrupted (Ctrl+C)", stopped_at=_iso())
        raise
    except Exception as error:                                               # the predictor's failure is a result
        message = f"{type(error).__name__}: {error}"[:500]
        pc.update_prediction(folder, "FAILED", error=message, failed_at=_iso(), rows_done=len(done_rows))
        outcome.update({"status": "FAILED", "error": message, "rows_done": len(done_rows)})
        return outcome
    return _finalize(folder, meta, spec, rows, done_rows, outcome)


def _finalize(folder, meta, spec, rows, done_rows, outcome):
    labels = list(meta.get("labels") or [])
    use_probs = bool(spec["options"].get("probabilities")) and any(r.get("probs") for r in done_rows)
    file_rows = [{"id": r["id"], "y_pred": str(r["y_pred"]), "probs": r.get("probs")} for r in done_rows]
    columns = ["id", "y_pred"] + ([f"prob_{label}" for label in labels] if use_probs else [])
    flat = []
    for r in file_rows:
        item = {"id": r["id"], "y_pred": r["y_pred"]}
        if use_probs:
            for label in labels:
                item[f"prob_{label}"] = repr(float((r["probs"] or {})[label]))
        flat.append(item)
    try:
        result = pc.check_test_predictions(columns, flat, [x["id"] for x in rows], meta.get("task_type"), labels or None)
    except (KeyError, TypeError, ValueError) as error:
        result = {"ok": False, "checks": [_check("probabilities", FAIL, f"probabilities are incomplete: {error}")]}
    outcome["checks"] = result["checks"]
    if not result["ok"]:
        failed = "; ".join(f"{c['check']}: {c['detail']}" for c in result["checks"] if c["status"] == FAIL)
        pc.update_prediction(folder, "STOPPED", stop_reason=f"the predictions were not accepted: {failed}"[:300],
                             stopped_at=_iso())
        outcome.update({"status": "STOPPED", "error": failed, "rows_done": len(done_rows)})
        return outcome
    target = folder / pc.PREDICTIONS_FILE
    sha = pc.write_test_predictions(target, file_rows, labels if use_probs else [])
    pc.update_prediction(folder, "COMPLETED", finished_at=_iso(), rows_predicted=len(done_rows),
                         predictions={"file": pc.PREDICTIONS_FILE, "sha256": sha, "rows": len(done_rows),
                                      "probabilities": use_probs})
    outcome.update({"status": "COMPLETED", "rows_done": len(done_rows), "sha256": sha})
    return outcome


def resume_prediction(folder, loader, models_dir=None, base_dir=None):
    return execute_prediction(folder, loader, resume=True, models_dir=models_dir, base_dir=base_dir)


def request_stop(folder):
    """Ask a running prediction to stop after its current batch."""
    folder, meta, _, _ = _load_prediction(folder)
    if meta.get("status") != "RUNNING":
        raise InferenceError(f"only a RUNNING prediction can be asked to stop (this one is {meta.get('status')})")
    (folder / STOP_FILE).write_bytes(_iso().encode("ascii"))
    return str(folder / STOP_FILE)


def stop_prediction(folder, reason="stopped", force=False, stale_seconds=STALE_SECONDS, now=None):
    """Mark a RUNNING prediction STOPPED (after a crash). A live one (fresh heartbeat) needs ``force``."""
    folder, meta, _, _ = _load_prediction(folder)
    if meta.get("status") != "RUNNING":
        raise InferenceError(f"only a RUNNING prediction can be stopped (this one is {meta.get('status')})")
    state = read_state(folder)
    if state and not force:
        age = ((now or _now()) - datetime.fromisoformat(state["heartbeat_at"])).total_seconds()
        if age < stale_seconds:
            raise InferenceError(f"the prediction reported progress {int(age)} s ago, so it may still be running: "
                                 "use request_stop (cooperative) or force it")
    pc.update_prediction(folder, "STOPPED", stop_reason=str(reason)[:300], stopped_at=_iso())
    if (folder / STOP_FILE).exists():
        (folder / STOP_FILE).unlink()
    return pc.read_metadata(folder)


def prediction_status(folder):
    folder, meta, spec, _ = _load_prediction(folder)
    return {"status": meta.get("status"), "predict_name": meta.get("predict_name"), "state": read_state(folder),
            "rows_total": meta.get("test_rows"), "predictions": meta.get("predictions"),
            "stop_requested": (folder / STOP_FILE).exists(), "has_plan": (folder / PLAN_FILE).is_file(),
            "determinism": (_read_json(folder / DETERMINISM_FILE) or {}).get("status")}


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------

def _compare(first, second, tolerance):
    """``(status, mismatched_rows, max_probability_difference)`` of two lists of results for the same rows."""
    mismatched, worst, exact = 0, 0.0, True
    for a, b in zip(first, second):
        same = str(a["y_pred"]) == str(b["y_pred"])
        if not same:
            try:
                same = abs(float(a["y_pred"]) - float(b["y_pred"])) <= tolerance
                exact = False
            except (TypeError, ValueError):
                same = False
        for label in set(a.get("probs") or {}) | set(b.get("probs") or {}):
            pa, pb = (a.get("probs") or {}).get(label), (b.get("probs") or {}).get(label)
            if pa is None or pb is None:
                same = False
                continue
            difference = abs(float(pa) - float(pb))
            worst = max(worst, difference)
            if difference > 0:
                exact = False
            if difference > tolerance:
                same = False
        if not same:
            mismatched += 1
    return ("DIFFERENT" if mismatched else "IDENTICAL" if exact else "WITHIN_TOLERANCE"), mismatched, worst


def check_determinism(folder, loader, sample=SAMPLE_DEFAULT, tolerance=TOLERANCE_DEFAULT, base_dir=None,
                      models_dir=None):
    """Predict the first ``sample`` test rows three ways and compare. Writes ``determinism_check.json``.

    ``repeatable``: two fresh loads, same batch. ``batch_invariant``: one row at a time against the batch.
    Does not change the status of the prediction and does not need the dry run to be ready."""
    folder, meta, spec, source = _load_prediction(folder)
    base_dir = base_dir or Path.cwd()
    if meta.get("status") == "RUNNING":
        raise InferenceError("a RUNNING prediction cannot be checked now")
    if not isinstance(sample, int) or isinstance(sample, bool) or sample < 1:
        raise InferenceError("sample must be a whole number from 1")
    if not callable(loader):
        loader = _import_loader(loader)
    rows = read_test_rows(spec, base_dir, hidden_columns(_run_spec(source)))[:sample]
    if not rows:
        raise InferenceError("the test manifest has no rows")
    ctx = PredictContext(folder, spec, meta, source, _run_spec(source), base_dir)
    results, error = [], None
    try:
        first = loader(ctx)
        results.append(first([dict(r) for r in rows]))
        second = loader(ctx)
        results.append(second([dict(r) for r in rows]))
        results.append([item for r in rows for item in second([dict(r)])])
        for result in results:
            problem = _batch_problem(rows, result, bool(spec["options"].get("probabilities")), ctx.labels)
            if problem:
                raise InferenceError(problem)
    except InferenceError:
        raise
    except Exception as exc:                                                  # the predictor failed: a result
        error = f"{type(exc).__name__}: {exc}"[:500]
    report = {"schema": DETERMINISM_SCHEMA, "phase": PHASE_14_2, "checked_at": _iso(), "rows": len(rows),
              "tolerance": tolerance, "error": error}
    if error:
        report.update({"status": "ERROR", "repeatable": None, "batch_invariant": None})
    else:
        s1, m1, d1 = _compare(results[0], results[1], tolerance)
        s2, m2, d2 = _compare(results[0], results[2], tolerance)
        report.update({
            "repeatable": {"status": s1, "mismatched_rows": m1, "max_probability_difference": d1},
            "batch_invariant": {"status": s2, "mismatched_rows": m2, "max_probability_difference": d2},
            "status": "DIFFERENT" if "DIFFERENT" in (s1, s2) else
                      "WITHIN_TOLERANCE" if "WITHIN_TOLERANCE" in (s1, s2) else "IDENTICAL",
            "note": ("a predictor that gives different answers for the same rows cannot be reproduced: fix seeds, "
                     "dropout (eval mode) and padding before using these predictions" if "DIFFERENT" in (s1, s2)
                     else "same rows, same answers")})
    _write_json(folder / DETERMINISM_FILE, report)
    report["file"] = str(folder / DETERMINISM_FILE)
    return report
