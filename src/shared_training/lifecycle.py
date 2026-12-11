"""Run lifecycle: start, progress, stop, resume (Stage 13, Phase 13.4).

The shared layer owns the life of a run folder (Phase 13.1: PLANNED,
RUNNING, COMPLETED, FAILED, STOPPED); the pipeline of the modality does
the training inside a *runner*, a function you give it:

    def runner(ctx):
        ctx.resume            # None, or {"checkpoint": path, "epochs_done": n, "epochs_left": m}
        ctx.config            # the pipeline config kwargs of the adapter
        for epoch in range(first, last):
            ...               # train one epoch with the existing pipeline
            ctx.report_epoch(epoch, {"loss": 0.4, "macro_f1": 0.8}, checkpoint=path_in_ctx.checkpoint_dir)
            if ctx.should_stop():
                return {"stopped": True}
        return {"predictions": "path/to/predictions.csv"}     # the shared file format (13.3)

``execute_run`` calls the runner and moves the run to its final status:
COMPLETED (after the validation predictions were scored by the shared
evaluation), FAILED (the runner raised), or STOPPED (stop requested, Ctrl+C,
or the evaluation of the predictions failed). ``resume_run`` continues a
STOPPED run from its last verified checkpoint.

State is kept in ``train_state.json`` (epochs done, history, best epoch,
last checkpoint with its SHA-256, heartbeat). A stop is cooperative: a
``STOP_REQUESTED`` file that the runner reads with ``ctx.should_stop()``.
Standard library only. The shared layer never calls a pipeline itself.
"""

import hashlib
import importlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.shared_training import adapters, contract
from src.shared_training.evaluation import EvalError, evaluate_run

PHASE_13_4 = "13.4"
STATE_SCHEMA = "aica-train-state/1"
STATE_FILE = "train_state.json"
STOP_FILE = "STOP_REQUESTED"
CHECKPOINT_DIR = "checkpoints"
STALE_SECONDS = 600


class LifecycleError(ValueError):
    """The run cannot be started, resumed, or stopped."""


class StopRequested(Exception):
    """A runner may raise this to stop the run cleanly."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(moment=None):
    return (moment or _now()).isoformat()


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
    os.replace(temporary, path)


def read_state(folder):
    path = Path(folder) / STATE_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise LifecycleError(f"cannot read {path}: {error}") from error
    if not isinstance(data, dict) or data.get("schema") != STATE_SCHEMA:
        raise LifecycleError(f"{path} is not a train state record")
    return data


def _new_state(spec):
    return {"schema": STATE_SCHEMA, "phase": PHASE_13_4, "epochs_done": 0, "max_epochs": int(spec["training"]["max_epochs"]),
            "history": [], "best": None, "checkpoint": None, "started_at": _iso(), "heartbeat_at": _iso(),
            "resumes": 0}


class RunContext:
    """What a runner gets: the spec, the adapter config, resume info, and the reporting calls."""

    def __init__(self, folder, spec, config, state, resume=None):
        self.folder = Path(folder)
        self.spec = spec
        self.config = config
        self.state = state
        self.resume = resume
        self.checkpoint_dir = self.folder / CHECKPOINT_DIR

    def should_stop(self):
        return (self.folder / STOP_FILE).exists()

    def report_epoch(self, epoch, metrics=None, checkpoint=None):
        """Record one finished epoch (1-based count of epochs done) and, optionally, its checkpoint file."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise LifecycleError("epoch must be a whole number from 1 (the number of epochs done)")
        state = self.state
        metrics = {str(k): float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))
                   and not isinstance(v, bool) and v == v}
        state["epochs_done"] = max(state["epochs_done"], epoch)
        state["history"].append({"epoch": epoch, "metrics": metrics, "at": _iso()})
        state["heartbeat_at"] = _iso()
        primary = self.spec["metrics"]["primary"]
        if primary in metrics:
            lower = contract.direction(primary) == "lower"
            best = state["best"]
            if best is None or (metrics[primary] < best["value"] if lower else metrics[primary] > best["value"]):
                state["best"] = {"metric": primary, "value": metrics[primary], "epoch": epoch}
        if checkpoint is not None:
            path = Path(checkpoint)
            if not path.is_file():
                raise LifecycleError(f"checkpoint file not found: {path}")
            try:
                relative = path.resolve().relative_to(self.folder.resolve()).as_posix()
            except ValueError as error:
                raise LifecycleError("a checkpoint must be saved inside the run folder (ctx.checkpoint_dir)") \
                    from error
            state["checkpoint"] = {"path": relative, "sha256": _sha256(path), "bytes": path.stat().st_size,
                                   "epoch": epoch}
        _write_json(self.folder / STATE_FILE, state)


def _load_run(folder):
    folder = Path(folder)
    problems = contract.check_run_folder(folder)
    if problems:
        raise LifecycleError("the run folder is not valid: " + "; ".join(problems))
    meta = contract.read_metadata(folder)
    spec = json.loads((folder / contract.SPEC_FILE).read_bytes().decode("utf-8-sig"))["spec"]
    return folder, meta, spec


def resume_info(folder):
    """Can this run be resumed, and from where? Never changes anything."""
    folder, meta, spec = _load_run(folder)
    state = read_state(folder)
    info = {"status": meta.get("status"), "can_resume": False, "reason": None, "checkpoint": None,
            "epochs_done": state["epochs_done"] if state else 0, "epochs_left": None}
    if meta.get("status") != "STOPPED":
        info["reason"] = (f"only a STOPPED run can be resumed (this one is {meta.get('status')}); a RUNNING run "
                          "that died must be stopped first" if meta.get("status") == "RUNNING"
                          else f"a {meta.get('status')} run cannot be resumed")
        return info
    if state is None or not state.get("checkpoint"):
        info["reason"] = "no checkpoint was recorded: start a new run"
        return info
    checkpoint = state["checkpoint"]
    path = folder / checkpoint["path"]
    if not path.is_file():
        info["reason"] = f"the checkpoint file is missing: {checkpoint['path']}"
        return info
    if path.stat().st_size != checkpoint["bytes"] or _sha256(path) != checkpoint["sha256"]:
        info["reason"] = "the checkpoint file changed after it was recorded (SHA-256 differs)"
        return info
    done = int(checkpoint["epoch"])
    left = int(spec["training"]["max_epochs"]) - done
    info.update({"checkpoint": str(path), "epochs_done": done, "epochs_left": left})
    if left < 1:
        info["reason"] = "all epochs are done: finish the run instead"
        return info
    info["can_resume"] = True
    info["reason"] = f"resume from the checkpoint of epoch {done}, {left} epoch(s) left"
    return info


def request_stop(folder):
    """Ask the runner to stop at its next ``should_stop()`` check."""
    folder, meta, _ = _load_run(folder)
    if meta.get("status") != "RUNNING":
        raise LifecycleError(f"only a RUNNING run can be asked to stop (this one is {meta.get('status')})")
    (folder / STOP_FILE).write_bytes(_iso().encode("ascii"))
    return str(folder / STOP_FILE)


def stop_run(folder, reason="stopped", force=False, stale_seconds=STALE_SECONDS, now=None):
    """Mark a RUNNING run STOPPED. A live run (fresh heartbeat) needs ``force``."""
    folder, meta, _ = _load_run(folder)
    if meta.get("status") != "RUNNING":
        raise LifecycleError(f"only a RUNNING run can be stopped (this one is {meta.get('status')})")
    state = read_state(folder)
    if state and not force:
        beat = datetime.fromisoformat(state["heartbeat_at"])
        age = ((now or _now()) - beat).total_seconds()
        if age < stale_seconds:
            raise LifecycleError(f"the run reported progress {int(age)} s ago, so it may still be running: use "
                                 "request_stop (cooperative) or force it")
    contract.update_run(folder, "STOPPED", stop_reason=str(reason)[:300], stopped_at=_iso())
    stop_file = folder / STOP_FILE
    if stop_file.exists():
        stop_file.unlink()
    return contract.read_metadata(folder)


def _import_runner(path):
    module, _, name = path.partition(":")
    if not module or not name:
        raise LifecycleError("the runner must look like package.module:function")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise LifecycleError(f"cannot load the runner {path!r}: {error}") from error


def execute_run(folder, runner, resume=False, models_dir=None, base_dir=None, allow_warnings=True):
    """Start (or resume) a run and call ``runner(ctx)``. Returns the final metadata and what happened."""
    folder, meta, spec = _load_run(folder)
    if callable(runner) is False:
        runner = _import_runner(str(runner))
    info = resume_info(folder) if resume else None
    if resume and not info["can_resume"]:
        raise LifecycleError("cannot resume: " + info["reason"])
    if not resume and meta.get("status") != "PLANNED":
        raise LifecycleError(f"only a PLANNED run can be started (this one is {meta.get('status')}); use resume "
                             "for a STOPPED run")
    plan = adapters.plan_run(spec, models_dir, base_dir or Path.cwd(), folder=folder)
    if not plan["ready"]:
        failed = [c for c in plan["checks"] if c["status"] == "FAIL"]
        raise LifecycleError("the dry run failed: " + "; ".join(f"{c['check']}: {c['detail']}" for c in failed))
    if not allow_warnings and any(c["status"] == "WARN" for c in plan["checks"]):
        raise LifecycleError("the dry run has warnings and warnings are not allowed")
    state = read_state(folder) if resume else _new_state(spec)
    if resume:
        state["resumes"] = state.get("resumes", 0) + 1
        state["epochs_done"] = int(info["epochs_done"])
        state["history"] = [h for h in state["history"] if h["epoch"] <= state["epochs_done"]]
    stop_file = folder / STOP_FILE
    if stop_file.exists():
        stop_file.unlink()
    (folder / CHECKPOINT_DIR).mkdir(exist_ok=True)
    state["heartbeat_at"] = _iso()
    _write_json(folder / STATE_FILE, state)
    contract.update_run(folder, "RUNNING", **({"started_at": _iso()} if not resume else {"resumed_at": _iso()}))
    resume_ctx = ({"checkpoint": info["checkpoint"], "epochs_done": info["epochs_done"],
                   "epochs_left": info["epochs_left"]} if resume else None)
    ctx = RunContext(folder, spec, plan.get("config", {}).get("kwargs", {}), state, resume_ctx)
    outcome = {"status": None, "evaluation": None, "error": None}
    try:
        result = runner(ctx) or {}
    except StopRequested:
        result = {"stopped": True}
    except KeyboardInterrupt:
        contract.update_run(folder, "STOPPED", stop_reason="interrupted (Ctrl+C)", stopped_at=_iso())
        raise
    except Exception as error:                                              # the runner's failure is a result
        message = f"{type(error).__name__}: {error}"[:500]
        contract.update_run(folder, "FAILED", error=message, failed_at=_iso())
        outcome.update({"status": "FAILED", "error": message})
        return outcome
    if not isinstance(result, dict):
        contract.update_run(folder, "FAILED", error="the runner must return a dict or None", failed_at=_iso())
        outcome.update({"status": "FAILED", "error": "the runner must return a dict or None"})
        return outcome
    if result.get("stopped") or ctx.should_stop():
        contract.update_run(folder, "STOPPED", stop_reason="stop requested", stopped_at=_iso())
        if stop_file.exists():
            stop_file.unlink()
        outcome["status"] = "STOPPED"
        return outcome
    predictions = result.get("predictions")
    if predictions is None:
        contract.update_run(folder, "STOPPED", stop_reason="the runner returned no predictions; score them with "
                                                           "'evaluate --run' and then finish the run",
                            stopped_at=_iso())
        outcome.update({"status": "STOPPED", "error": "no predictions returned"})
        return outcome
    try:
        summary = evaluate_run(folder, predictions, "validation", result.get("split_manifest"),
                               result.get("id_column"), result.get("split_column", "split"),
                               result.get("label_column"), result.get("positive_label"), overwrite=True)
    except EvalError as error:
        contract.update_run(folder, "STOPPED", stop_reason=f"the predictions were not accepted: {error}"[:300],
                            stopped_at=_iso())
        outcome.update({"status": "STOPPED", "error": str(error)})
        return outcome
    contract.update_run(folder, "COMPLETED", finished_at=_iso(), epochs_done=state["epochs_done"],
                        training_seconds=result.get("training_seconds"))
    outcome.update({"status": "COMPLETED", "evaluation": {"primary": summary["primary"], "rows": summary["rows"]}})
    return outcome


def resume_run(folder, runner, models_dir=None, base_dir=None):
    return execute_run(folder, runner, resume=True, models_dir=models_dir, base_dir=base_dir)


def run_status(folder):
    folder, meta, spec = _load_run(folder)
    state = read_state(folder)
    return {"status": meta.get("status"), "run_name": meta.get("run_name"), "state": state,
            "resume": resume_info(folder), "max_epochs": int(spec["training"]["max_epochs"]),
            "stop_requested": (folder / STOP_FILE).exists(), "evaluations": meta.get("evaluations")}
