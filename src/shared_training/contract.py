"""Run contract (Stage 13, Phase 13.1).

One description of a training run and one folder layout for every
modality. Nothing is trained here: the contract is validated, and an
empty run folder is created that later phases fill in.

``RunSpec`` (``aica-run-spec/1``, a JSON object):

* ``run_name``, ``task_type`` (for example ``multiclass_classification``),
  ``modality``;
* ``model``: ``kind`` ``registered`` (a Stage 12 registry key, optional
  ``decision`` folder), ``baseline`` (``baseline_id``) or ``scratch``
  (``name``); ``initialization`` ``pretrained`` or ``scratch``;
* ``dataset``: ``name``, ``manifest``, ``manifest_sha256`` (required: a
  run is tied to the exact data it used);
* ``splits``: ``policy``, ``seed``, ``use_test`` (default false);
* ``training``: epochs, batch size, learning rate, weight decay, early
  stopping patience, precision, device;
* ``metrics``: ``primary`` and ``others``.

Validation checks (PASS / WARN / FAIL), nothing is written:
``schema``, ``task_metric``, ``model_source`` (the registered model
exists, its files still match their hashes, its last verification did
not fail), ``compliance`` (pretrained weights need a Stage 11 decision
folder that verifies and names the same model: UNKNOWN is never
permission), ``dataset`` (manifest found, SHA-256 equal), ``splits``
(the test split needs an explicit acknowledgement), ``training`` (bounds).

Run folder: ``<runs-root>/<modality>/<dataset>/<model>_<run_name>_<stamp>/``
with ``run_spec.json`` (spec, its SHA-256, the checks) and
``run_metadata.json`` (status ``PLANNED``; key names follow the vision
runs that Stage 11 already reads as evidence). Status moves
PLANNED -> RUNNING -> COMPLETED / FAILED / STOPPED. Standard library
plus Stage 11 / 12 read functions; no network.
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

PHASE_13_1 = "13.1"
SPEC_SCHEMA = "aica-run-spec/1"
SPEC_FILE = "run_spec.json"
METADATA_FILE = "run_metadata.json"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
STATUSES = ("PLANNED", "RUNNING", "COMPLETED", "FAILED", "STOPPED")
TRANSITIONS = {"PLANNED": ("RUNNING", "STOPPED"), "RUNNING": ("COMPLETED", "FAILED", "STOPPED"),
               "COMPLETED": (), "FAILED": (), "STOPPED": ("RUNNING",)}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MODALITIES = ("tabular", "image", "text", "audio", "video", "multimodal")
LOWER_IS_BETTER = ("rmse", "mae", "mape", "mse", "log_loss", "loss", "wer", "cer", "logloss")
TASKS = {
    "binary_classification": ("f1", ("accuracy", "f1", "roc_auc", "pr_auc", "precision", "recall", "log_loss",
                                     "balanced_accuracy")),
    "multiclass_classification": ("macro_f1", ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy",
                                               "log_loss")),
    "multilabel_classification": ("macro_f1", ("macro_f1", "micro_f1", "accuracy", "roc_auc")),
    "regression": ("rmse", ("rmse", "mae", "r2", "mape", "mse")),
    "detection": ("map50", ("map50", "map", "precision", "recall")),
    "segmentation": ("miou", ("miou", "dice", "pixel_accuracy")),
    "asr": ("wer", ("wer", "cer")),
    "ner": ("f1", ("f1", "precision", "recall")),
}
SPLIT_POLICIES = ("manifest", "stratified", "group", "time", "random")
PRECISIONS = ("auto", "fp32", "fp16", "bf16")
DEVICES = ("auto", "cpu", "cuda")
INITIALIZATIONS = ("pretrained", "scratch")
MODEL_KINDS = ("registered", "baseline", "scratch")
BOUNDS = {"max_epochs": (1, 1000, int), "batch_size": (1, 4096, int), "early_stopping_patience": (0, 100, int),
          "learning_rate": (1e-9, 10.0, float), "weight_decay": (0.0, 10.0, float)}


class ContractError(ValueError):
    """The run spec or run folder is invalid; ``checks`` holds the failed checks."""

    def __init__(self, message, checks=()):
        super().__init__(message)
        self.checks = list(checks)


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def canonical_sha(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_lf(path, data):
    Path(path).write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _number(value, kind):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if kind is int and (isinstance(value, float) and not value.is_integer()):
        return None
    return kind(value)


def direction(metric):
    return "lower" if str(metric).lower() in LOWER_IS_BETTER else "higher"


def example_spec(task_type="multiclass_classification", modality="image"):
    primary, metrics = TASKS[task_type]
    return {
        "schema": SPEC_SCHEMA, "run_name": "baseline1", "task_type": task_type, "modality": modality,
        "model": {"kind": "registered", "key": "owner/name@<40-character-revision>", "initialization": "pretrained",
                  "decision": "reports\\model_decisions\\my_decision"},
        "dataset": {"name": "my_dataset", "manifest": "reports\\checkpoints\\split_manifest.csv",
                    "manifest_sha256": "<sha256 of the manifest file>"},
        "splits": {"policy": "manifest", "seed": 42, "use_test": False},
        "training": {"max_epochs": 10, "batch_size": 16, "learning_rate": 0.001, "weight_decay": 0.0001,
                     "early_stopping_patience": 3, "precision": "auto", "device": "auto"},
        "metrics": {"primary": primary, "others": [m for m in metrics if m != primary][:3]},
    }


def _model_checks(spec, models_dir, check_files, base_dir):
    from src.model_installation.registry import check_entry, find_entry, load_registry

    checks = []
    model = spec.get("model")
    entry = None
    kind = model.get("kind") if isinstance(model, dict) else None
    initialization = model.get("initialization") if isinstance(model, dict) else None
    if kind == "registered":
        key = model.get("key")
        if not models_dir:
            checks.append(_check("model_source", FAIL, "a registered model needs the models folder (models_dir)"))
        else:
            try:
                entry = find_entry(load_registry(models_dir), key) if isinstance(key, str) else None
            except ValueError as error:
                entry = None
                checks.append(_check("model_source", FAIL, str(error)))
            else:
                if entry is None:
                    checks.append(_check("model_source", FAIL, f"not in the registry of {models_dir}: {key!r}"))
                else:
                    problems = check_entry(entry) if check_files else []
                    last = (entry.get("last_verified") or {}).get("overall")
                    if problems:
                        checks.append(_check("model_source", FAIL, "files changed since registration: "
                                                                   + "; ".join(problems[:3])))
                    elif last == "FAILED":
                        checks.append(_check("model_source", FAIL, "the last verification of this model FAILED"))
                    else:
                        note = "files match their hashes" if check_files else "files not re-hashed"
                        checks.append(_check("model_source", WARN if last is None else PASS,
                                             f"{entry['key']} registered; {note}; "
                                             + ("never verified (run verify)" if last is None else f"last verification {last}")))
    elif kind == "baseline":
        ok = isinstance(model.get("baseline_id"), str) and model["baseline_id"].strip()
        checks.append(_check("model_source", PASS if ok else FAIL, "baseline " + (model.get("baseline_id") or "?")
                             if ok else "a baseline needs baseline_id"))
    elif kind == "scratch":
        ok = isinstance(model.get("name"), str) and model["name"].strip()
        checks.append(_check("model_source", PASS if ok else FAIL,
                             f"architecture {model['name']} from scratch" if ok else "scratch needs name"))
    else:
        checks.append(_check("model_source", FAIL, f"model.kind must be one of {', '.join(MODEL_KINDS)}"))
    if initialization not in INITIALIZATIONS:
        checks.append(_check("compliance", FAIL, f"model.initialization must be one of {', '.join(INITIALIZATIONS)}"))
    elif initialization == "scratch":
        checks.append(_check("compliance", PASS, "no pretrained weights"))
    elif kind != "registered":
        checks.append(_check("compliance", FAIL, "pretrained initialization needs a registered model"))
    else:
        decision_path = model.get("decision")
        if not decision_path:
            checks.append(_check("compliance", FAIL, "pretrained weights need model.decision: the Stage 11 "
                                                     "decision folder that cleared this model"))
        else:
            from src.model_recommendation.decision import load_decision, verify_decision

            folder = _resolve(decision_path, base_dir)
            problems = verify_decision(folder)
            if problems:
                checks.append(_check("compliance", FAIL, "decision does not verify: " + "; ".join(problems[:2])))
            else:
                choice = load_decision(folder).get("choice") or {}
                if entry is None:
                    checks.append(_check("compliance", FAIL, "the registered model could not be checked"))
                elif choice.get("repo_id") != entry.get("repo_id") or choice.get("revision") != entry.get("revision"):
                    checks.append(_check("compliance", FAIL, f"the decision is for {choice.get('repo_id')}@"
                                                             f"{choice.get('revision')}, not {entry.get('key')}"))
                else:
                    checks.append(_check("compliance", PASS, "decision verifies and names this model"))
    return checks


def _resolve(path, base_dir):
    candidate = Path(str(path))
    if not candidate.is_absolute() and base_dir:
        candidate = Path(base_dir) / candidate
    return candidate


def validate_spec(spec, models_dir=None, base_dir=None, check_files=True):
    """Validate a spec dict. Returns ``{ok, checks, spec_sha256}``; nothing is written."""
    checks = []
    if not isinstance(spec, dict) or spec.get("schema") != SPEC_SCHEMA:
        return {"ok": False, "spec_sha256": None,
                "checks": [_check("schema", FAIL, f"not a run spec (schema must be {SPEC_SCHEMA})")]}
    problems = []
    if not isinstance(spec.get("run_name"), str) or not NAME_RE.match(spec["run_name"]):
        problems.append("run_name must be 1-64 characters: letters, digits, . _ -")
    if spec.get("modality") not in MODALITIES:
        problems.append(f"modality must be one of {', '.join(MODALITIES)}")
    for section in ("model", "dataset", "splits", "training", "metrics"):
        if not isinstance(spec.get(section), dict):
            problems.append(f"{section} must be an object")
    checks.append(_check("schema", FAIL if problems else PASS, "; ".join(problems) or "all sections present"))
    if problems:
        return {"ok": False, "spec_sha256": None, "checks": checks}
    task = spec.get("task_type")
    metrics = spec["metrics"]
    if task not in TASKS:
        checks.append(_check("task_metric", FAIL, f"task_type must be one of {', '.join(TASKS)}"))
    else:
        allowed = TASKS[task][1]
        wanted = [metrics.get("primary")] + list(metrics.get("others") or [])
        unknown = [m for m in wanted if m not in allowed]
        if unknown:
            checks.append(_check("task_metric", FAIL, f"metric(s) {', '.join(map(str, unknown))} do not fit {task}; "
                                                      f"use: {', '.join(allowed)}"))
        else:
            checks.append(_check("task_metric", PASS, f"primary {metrics['primary']} ({direction(metrics['primary'])}"
                                                      " is better)"))
    checks += _model_checks(spec, models_dir, check_files, base_dir)
    dataset = spec["dataset"]
    if not isinstance(dataset.get("name"), str) or not NAME_RE.match(dataset["name"]):
        checks.append(_check("dataset", FAIL, "dataset.name must be 1-64 characters: letters, digits, . _ -"))
    elif not isinstance(dataset.get("manifest_sha256"), str) or not SHA256_RE.match(dataset["manifest_sha256"]):
        checks.append(_check("dataset", FAIL, "dataset.manifest_sha256 is required (64 hex characters): a run is tied "
                                              "to the exact data it used"))
    else:
        manifest = _resolve(dataset.get("manifest") or "", base_dir)
        if not dataset.get("manifest") or not manifest.is_file():
            checks.append(_check("dataset", FAIL, f"manifest not found: {dataset.get('manifest')}"))
        elif file_sha256(manifest) != dataset["manifest_sha256"]:
            checks.append(_check("dataset", FAIL, "the manifest file no longer matches manifest_sha256"))
        else:
            checks.append(_check("dataset", PASS, f"{manifest.name} matches its SHA-256"))
    splits = spec["splits"]
    issues = []
    if splits.get("policy") not in SPLIT_POLICIES:
        issues.append(f"splits.policy must be one of {', '.join(SPLIT_POLICIES)}")
    if _number(splits.get("seed"), int) is None:
        issues.append("splits.seed must be an integer")
    use_test = splits.get("use_test", False)
    if not isinstance(use_test, bool):
        issues.append("splits.use_test must be true or false")
    elif use_test and splits.get("final_test_acknowledged") is not True:
        issues.append("use_test needs final_test_acknowledged: true (the test split is for one final result, not for "
                      "choosing models)")
    checks.append(_check("splits", FAIL if issues else (WARN if use_test else PASS),
                         "; ".join(issues) or ("the test split is used: final result only" if use_test
                                               else f"policy {splits['policy']}, seed {splits['seed']}, test split "
                                                    "not used")))
    training = spec["training"]
    issues = []
    for key, (low, high, kind) in BOUNDS.items():
        value = _number(training.get(key), kind)
        if value is None or not low <= value <= high:
            issues.append(f"training.{key} must be a number from {low:g} to {high:g}")
    if training.get("precision", "auto") not in PRECISIONS:
        issues.append(f"training.precision must be one of {', '.join(PRECISIONS)}")
    if training.get("device", "auto") not in DEVICES:
        issues.append(f"training.device must be one of {', '.join(DEVICES)}")
    checks.append(_check("training", FAIL if issues else PASS, "; ".join(issues) or "settings are within bounds"))
    ok = not any(c["status"] == FAIL for c in checks)
    return {"ok": ok, "checks": checks, "spec_sha256": canonical_sha(spec) if ok else None}


def load_spec(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read the spec {path}: {error}") from error
    if not isinstance(data, dict):
        raise ContractError("the spec must be a JSON object")
    return data


def _model_id(spec):
    model = spec["model"]
    raw = model.get("key") or model.get("baseline_id") or model.get("name") or "model"
    base = str(raw).split("@")[0].split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:48] or "model"


def init_run(spec, runs_root, models_dir=None, base_dir=None, now=None):
    """Validate the spec and create the PLANNED run folder. Returns ``{folder, run_id, spec_sha256, checks}``."""
    result = validate_spec(spec, models_dir, base_dir)
    if not result["ok"]:
        failed = [c for c in result["checks"] if c["status"] == FAIL]
        raise ContractError("run spec is invalid: " + "; ".join(f"{c['check']}: {c['detail']}" for c in failed), failed)
    moment = now or datetime.now(timezone.utc)
    stamp = moment.strftime("%Y%m%d_%H%M%S")
    folder = Path(runs_root) / spec["modality"] / spec["dataset"]["name"] / f"{_model_id(spec)}_{spec['run_name']}_{stamp}"
    if folder.exists():
        raise ContractError(f"run folder exists: {folder}")
    folder.mkdir(parents=True)
    training, model, dataset = spec["training"], spec["model"], spec["dataset"]
    _write_lf(folder / SPEC_FILE, {"schema": SPEC_SCHEMA, "phase": PHASE_13_1, "created_at": _now(),
                                   "spec_sha256": result["spec_sha256"], "spec": spec, "checks": result["checks"]})
    metadata = {
        "run_id": stamp, "run_name": spec["run_name"], "model_id": _model_id(spec), "task_type": spec["task_type"],
        "modality": spec["modality"], "initialization": model["initialization"],
        "pretrained": model["initialization"] == "pretrained", "model_key": model.get("key"),
        "seed": int(spec["splits"]["seed"]), "split_policy": spec["splits"]["policy"],
        "test_split_used": False, "manifest": dataset["manifest"], "manifest_sha256": dataset["manifest_sha256"],
        "dataset": dataset["name"], "primary_metric": spec["metrics"]["primary"],
        "metric_direction": direction(spec["metrics"]["primary"]),
        "max_epochs": int(training["max_epochs"]), "batch_size": int(training["batch_size"]),
        "learning_rate": float(training["learning_rate"]), "weight_decay": float(training["weight_decay"]),
        "early_stopping_patience": int(training["early_stopping_patience"]),
        "precision": training.get("precision", "auto"), "device": training.get("device", "auto"),
        "spec_sha256": result["spec_sha256"], "status": "PLANNED", "phase": PHASE_13_1,
        "output_dir": str(folder), "created_at": _now(), "history": [{"status": "PLANNED", "at": _now()}],
    }
    _write_lf(folder / METADATA_FILE, metadata)
    return {"folder": str(folder), "run_id": stamp, "spec_sha256": result["spec_sha256"], "checks": result["checks"]}


def read_metadata(folder):
    path = Path(folder) / METADATA_FILE
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read {path}: {error}") from error
    if not isinstance(data, dict):
        raise ContractError(f"{path} is not a JSON object")
    return data


def update_run(folder, status, **fields):
    """Move a run to a new status (allowed transitions only) and merge ``fields`` into run_metadata.json."""
    if status not in STATUSES:
        raise ContractError(f"unknown status {status!r}")
    data = read_metadata(folder)
    current = data.get("status")
    if status != current and status not in TRANSITIONS.get(current, ()):
        raise ContractError(f"a {current} run cannot become {status}")
    for key in ("run_id", "spec_sha256", "manifest_sha256", "test_split_used", "history", "created_at"):
        if key in fields:
            raise ContractError(f"{key} cannot be changed after the run was created")
    data.update(fields)
    if status != current:
        data["status"] = status
        data.setdefault("history", []).append({"status": status, "at": _now()})
    target = Path(folder) / METADATA_FILE
    temporary = Path(folder) / (METADATA_FILE + ".tmp")
    temporary.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(temporary, target)
    return data


def check_run_folder(folder):
    """Contract check of an existing run folder. Returns a list of problems (empty = OK)."""
    folder = Path(folder)
    problems = []
    try:
        wrapper = json.loads((folder / SPEC_FILE).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        return [f"{SPEC_FILE}: {error}"]
    if not isinstance(wrapper, dict) or wrapper.get("schema") != SPEC_SCHEMA or not isinstance(wrapper.get("spec"), dict):
        return [f"{SPEC_FILE} is not a run spec record"]
    if canonical_sha(wrapper["spec"]) != wrapper.get("spec_sha256"):
        problems.append("run_spec.json was changed after the run was created")
    try:
        meta = read_metadata(folder)
    except ContractError as error:
        return problems + [str(error)]
    if meta.get("spec_sha256") != wrapper.get("spec_sha256"):
        problems.append("run_metadata.json belongs to a different spec")
    if meta.get("status") not in STATUSES:
        problems.append(f"unknown status {meta.get('status')!r}")
    if meta.get("test_split_used") and not wrapper["spec"].get("splits", {}).get("use_test"):
        problems.append("the test split was used but the spec does not allow it")
    manifest_sha = wrapper["spec"].get("dataset", {}).get("manifest_sha256")
    if meta.get("manifest_sha256") != manifest_sha:
        problems.append("run_metadata.json names a different dataset manifest than the spec")
    return problems


def spec_from_decision(decision_dir, models_dir, task_type, modality, dataset, run_name="run1", metric=None):
    """A starting spec from a Stage 11 decision (its training plan fills the training section)."""
    from src.model_recommendation.decision import load_decision

    decision = load_decision(decision_dir)
    choice = decision.get("choice") or {}
    plan = decision.get("training_plan") or {}
    if task_type not in TASKS:
        raise ContractError(f"task_type must be one of {', '.join(TASKS)}")
    spec = example_spec(task_type, modality)
    spec["run_name"] = run_name
    spec["dataset"] = dict(dataset)
    if choice.get("kind") == "baseline":
        spec["model"] = {"kind": "baseline", "baseline_id": choice.get("baseline_id"), "initialization": "scratch"}
    else:
        spec["model"] = {"kind": "registered", "key": f"{choice.get('repo_id')}@{choice.get('revision') or 'local'}",
                         "initialization": "pretrained", "decision": str(decision_dir)}
    training = spec["training"]
    if isinstance(plan.get("batch_size"), int) and plan["batch_size"] > 0:
        training["batch_size"] = plan["batch_size"]
    lr = plan.get("learning_rate")
    if isinstance(lr, list) and len(lr) == 2 and all(isinstance(v, (int, float)) and v > 0 for v in lr):
        training["learning_rate"] = round((lr[0] * lr[1]) ** 0.5, 8)
    epochs = plan.get("epochs")
    if isinstance(epochs, list) and len(epochs) == 2 and all(isinstance(v, int) and v > 0 for v in epochs):
        training["max_epochs"] = epochs[1]
    device = {"gpu": "cuda", "cuda": "cuda", "cpu": "cpu"}.get(str(plan.get("device") or "").lower())
    if device:
        training["device"] = device
    if plan.get("precision") in PRECISIONS:
        training["precision"] = plan["precision"]
    if isinstance(plan.get("weight_decay"), (int, float)) and plan["weight_decay"] >= 0:
        training["weight_decay"] = plan["weight_decay"]
    if metric:
        spec["metrics"]["primary"] = metric
        spec["metrics"]["others"] = [m for m in TASKS[task_type][1] if m != metric][:3]
    return spec
