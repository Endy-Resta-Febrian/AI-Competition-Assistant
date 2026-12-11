"""Reproducibility manifest and verification (Stage 15, Phase 15.2).

A manifest says what is needed to get a result again, and ``verify``
says whether that is still possible. Neither trains, predicts, uploads or
changes the item: the manifest is a new file you name.

``build_manifest(kind, folder)`` (``aica-repro-manifest/1``) records for a
Stage 13 run, a Stage 14 prediction or a Stage 14 submission:

* ``files``: every input and output that defines it (path, bytes, SHA-256):
  the spec and metadata, the dataset manifest, the split manifest, the
  checkpoint, the validation summary and predictions, the test file, the
  predictions, the sample, the mapping, the submission and its report;
* ``seeds`` and ``settings`` (the spec's training section, the metrics, the
  pipeline entry the spec maps to);
* ``model`` (registered model key, the hashes the model registry recorded);
* ``environment`` (Phase 15.1 capture) and the git state of the code;
* ``spec`` (the spec itself, enough to initialise the work again);
* ``gaps``: honest limits found while building it: code version not pinned
  (no git, or a dirty tree), a pretrained model whose files are not hashed,
  GPU results that can differ between runs, a predictor whose determinism
  was never checked or came out DIFFERENT, a test split used.

``verify_manifest`` compares the manifest with the files and the machine as
they are now and gives one verdict:

* ``MATCH``: every file is as recorded and the environment is the same;
* ``INPUTS_MATCH_ENVIRONMENT_DIFFERS``: every file is as recorded; the
  environment differs (listed): a rerun can give slightly different numbers;
* ``INPUTS_CHANGED``: a file is missing or changed: it cannot be reproduced
  from this folder;
* ``INCOMPLETE``: every file matches but the manifest lists FAIL-level gaps.

``reproduce_steps`` turns a manifest into an ordered list of what to restore
and which commands to run (text only; nothing is run). Standard library only.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.experiment_management import environment as env_mod
from src.experiment_management import registry as reg
from src.prediction_submission import contract as pc
from src.prediction_submission import inference as pi
from src.prediction_submission import mapping as pm
from src.prediction_submission import validation as pv
from src.shared_training import contract as rc

PHASE_15_2 = "15.2"
MANIFEST_SCHEMA = "aica-repro-manifest/1"
MATCH = "MATCH"
ENV_DIFFERS = "INPUTS_MATCH_ENVIRONMENT_DIFFERS"
INPUTS_CHANGED = "INPUTS_CHANGED"
INCOMPLETE = "INCOMPLETE"
INFO, WARN, FAIL = "INFO", "WARN", "FAIL"


class ReproError(reg.RegistryError):
    """The manifest cannot be built, read or verified."""


def _read_json(path):
    return reg._read_json(path)


def _display(path, base_dir):
    return reg._relative(path, base_dir)


def _file_record(path, base_dir, role):
    path = Path(path)
    if not path.is_file():
        return {"role": role, "path": _display(path, base_dir), "missing": True}
    return {"role": role, "path": _display(path, base_dir), "bytes": path.stat().st_size,
            "sha256": rc.file_sha256(path)}


def _resolve(text, base_dir):
    path = Path(str(text).replace("\\", "/"))
    return path if path.is_absolute() else Path(base_dir) / path


def _gap(kind, severity, detail):
    return {"gap": kind, "severity": severity, "detail": detail}


def _environment_gaps(env, gaps, device=None):
    git = env.get("git")
    if not git:
        gaps.append(_gap("code_version", WARN, "the code is not a git checkout (or git is missing): the exact "
                                                 "code version is not pinned"))
    elif git.get("dirty"):
        gaps.append(_gap("code_version", WARN, f"the git tree had uncommitted changes at commit {git['commit'][:12]}: "
                                                 "the commit does not describe the code that ran"))
    if device in ("cuda", "auto") and ((env.get("hardware") or {}).get("gpus")):
        gaps.append(_gap("gpu_nondeterminism", INFO, "GPU results can differ between runs even with the same seed"))


def _model_record(spec, models_dir, gaps):
    model = dict(spec.get("model") or {})
    record = {"kind": model.get("kind"), "key": model.get("key"), "baseline_id": model.get("baseline_id"),
              "name": model.get("name"), "initialization": model.get("initialization"),
              "decision": model.get("decision"), "files": None}
    if model.get("initialization") == "pretrained":
        entry = None
        if models_dir and model.get("key"):
            try:
                from src.model_installation.registry import find_entry, load_registry
                entry = find_entry(load_registry(models_dir), model["key"])
            except Exception:                                               # a broken registry is a gap, not a crash
                entry = None
        files = [{"path": f.get("path"), "sha256": f.get("sha256"), "bytes": f.get("bytes")}
                 for f in (entry or {}).get("files", []) if f.get("sha256")]
        record["files"] = files or None
        if not files:
            gaps.append(_gap("model_files", WARN, "the pretrained model's files are not hashed in this manifest "
                                                  "(give the models folder, or register the model with hashes)"))
    return record


def _run_manifest(folder, base_dir, models_dir):
    problems = rc.check_run_folder(folder)
    if problems:
        raise ReproError(f"{folder}: not a valid run folder: {problems[0]}")
    meta = rc.read_metadata(folder)
    wrapper = _read_json(folder / rc.SPEC_FILE)
    spec = wrapper["spec"]
    state = _read_json(folder / "train_state.json") or {}
    gaps, files = [], [_file_record(folder / rc.SPEC_FILE, base_dir, "run_spec"),
                       _file_record(folder / rc.METADATA_FILE, base_dir, "run_metadata"),
                       _file_record(_resolve(spec["dataset"]["manifest"], base_dir), base_dir, "dataset_manifest")]
    for name, role in (("validation_summary.json", "validation_summary"),
                       ("predictions_validation.csv", "validation_predictions"),
                       ("train_state.json", "train_state")):
        if (folder / name).is_file():
            files.append(_file_record(folder / name, base_dir, role))
    checkpoint = state.get("checkpoint")
    if checkpoint:
        files.append(_file_record(folder / checkpoint["path"], base_dir, "checkpoint"))
    elif meta.get("status") == "COMPLETED":
        gaps.append(_gap("checkpoint", WARN, "the run recorded no checkpoint: its weights cannot be restored"))
    if meta.get("test_split_used"):
        gaps.append(_gap("test_split_used", INFO, "the test split was scored for this run: it must not be used to "
                                                  "choose a model"))
    if meta.get("status") != "COMPLETED":
        gaps.append(_gap("status", WARN, f"the run is {meta.get('status')}, not COMPLETED"))
    training = spec.get("training") or {}
    seeds = {"split_seed": (spec.get("splits") or {}).get("seed"), "training_seed": (spec.get("splits") or {}).get("seed")}
    settings = {"training": training, "metrics": spec.get("metrics"), "split_policy": (spec.get("splits") or {}).get("policy"),
                "task_type": spec.get("task_type"), "modality": spec.get("modality")}
    try:
        from src.shared_training import adapters
        translated = adapters.translate_config(spec)
        settings["pipeline"] = {"config_class": translated.get("config_class"), "kwargs": translated.get("kwargs"),
                                "ignored": sorted((translated.get("ignored") or {}))}
    except Exception as error:                                              # the adapter is a convenience here
        settings["pipeline"] = {"error": f"{type(error).__name__}: {error}"[:200]}
    return {"identity": {"kind": "run", "run_id": meta.get("run_id"), "run_name": meta.get("run_name"),
                         "spec_sha256": meta.get("spec_sha256")},
            "files": files, "seeds": seeds, "settings": settings, "model": _model_record(spec, models_dir, gaps),
            "spec": spec, "gaps": gaps, "device": training.get("device", "auto")}


def _prediction_manifest(folder, base_dir, models_dir):
    problems = pc.check_prediction_folder(folder)
    if problems:
        raise ReproError(f"{folder}: not a valid prediction folder: {problems[0]}")
    meta = pc.read_metadata(folder)
    wrapper = _read_json(folder / pc.SPEC_FILE)
    spec = wrapper["spec"]
    gaps = []
    files = [_file_record(folder / pc.SPEC_FILE, base_dir, "predict_spec"),
             _file_record(folder / pc.METADATA_FILE, base_dir, "predict_metadata"),
             _file_record(_resolve(spec["test"]["manifest"], base_dir), base_dir, "test_manifest")]
    if meta.get("predictions"):
        files.append(_file_record(folder / meta["predictions"]["file"], base_dir, "test_predictions"))
    else:
        gaps.append(_gap("status", WARN, f"the prediction is {meta.get('status')}: there are no predictions yet"))
    source = Path(meta.get("source_run") or "")
    run_meta = _read_json(source / rc.METADATA_FILE) or {}
    run_spec = (_read_json(source / rc.SPEC_FILE) or {}).get("spec") or {}
    for role, name in (("source_run_spec", rc.SPEC_FILE), ("source_validation_summary", "validation_summary.json")):
        if (source / name).is_file():
            files.append(_file_record(source / name, base_dir, role))
    checkpoint = meta.get("checkpoint")
    if checkpoint and checkpoint.get("path"):
        files.append(_file_record(checkpoint["path"], base_dir, "checkpoint"))
    elif not meta.get("blend"):
        gaps.append(_gap("checkpoint", WARN, "the source run recorded no checkpoint: the loader must load its own model"))
    determinism = _read_json(folder / pi.DETERMINISM_FILE)
    if determinism is None:
        gaps.append(_gap("determinism", WARN, "the predictor's determinism was never checked (determinism command)"))
    elif determinism.get("status") == "DIFFERENT":
        gaps.append(_gap("determinism", FAIL, "the predictor gave different answers for the same rows: these "
                                              "predictions cannot be reproduced"))
    elif determinism.get("status") == "ERROR":
        gaps.append(_gap("determinism", WARN, "the determinism check failed with an error"))
    if meta.get("blend"):
        for item in meta["blend"].get("components", []):
            files.append({"role": "blend_component", "path": _display(Path(item["folder"]) / pc.PREDICTIONS_FILE,
                                                                       base_dir),
                          "sha256": item.get("predictions_sha256")})
    options = spec.get("options") or {}
    return {"identity": {"kind": "prediction", "predict_id": meta.get("predict_id"),
                         "predict_name": meta.get("predict_name"), "spec_sha256": meta.get("spec_sha256")},
            "files": files, "seeds": {"source_run_seed": run_meta.get("seed")},
            "settings": {"options": options, "task_type": meta.get("task_type"), "labels": meta.get("labels"),
                         "blend": meta.get("blend")},
            "model": _model_record(run_spec, models_dir, gaps), "spec": spec, "gaps": gaps,
            "device": options.get("device", "auto")}


def _submission_manifest(directory, base_dir, models_dir):
    record = _read_json(directory / pm.RECORD_FILE)
    if not record or record.get("schema") != pm.RECORD_SCHEMA:
        raise ReproError(f"{directory}: no submission record (map-build first)")
    problems = pm.check_submission_record(directory)
    if problems:
        raise ReproError(f"{directory}: {problems[0]}")
    mapping = record["mapping"]
    files = [_file_record(directory / record["file"], base_dir, "submission"),
             _file_record(directory / pm.RECORD_FILE, base_dir, "submission_record"),
             _file_record(_resolve(mapping["sample"]["file"], base_dir), base_dir, "sample_submission")]
    gaps = []
    if (directory / pv.VALIDATION_FILE).is_file():
        files.append(_file_record(directory / pv.VALIDATION_FILE, base_dir, "validation_report"))
    else:
        gaps.append(_gap("validation", WARN, "the submission was never validated (validate-submission)"))
    prediction = directory.parent.parent
    if (prediction / pc.PREDICTIONS_FILE).is_file():
        files.append(_file_record(prediction / pc.PREDICTIONS_FILE, base_dir, "test_predictions"))
    return {"identity": {"kind": "submission", "name": record.get("name"),
                         "submission_sha256": record.get("submission_sha256"), "predict_id": record.get("predict_id")},
            "files": files, "seeds": {}, "settings": {"task_type": record.get("task_type"),
                                                      "columns": record.get("columns")},
            "model": {"kind": None, "key": None, "model_id": record.get("model_id")}, "spec": mapping,
            "gaps": gaps, "device": None}


BUILDERS = {"run": _run_manifest, "prediction": _prediction_manifest, "submission": _submission_manifest}


def build_manifest(kind, folder, base_dir=None, models_dir=None, env=None, now=None):
    """The manifest dict for a run, prediction or submission folder. Writes nothing."""
    if kind not in BUILDERS:
        raise ReproError(f"kind must be one of {', '.join(reg.KINDS)}")
    base_dir = Path(base_dir or Path.cwd())
    built = BUILDERS[kind](Path(folder), base_dir, models_dir)
    env = env or env_mod.capture_environment(base_dir, now=now)
    gaps = built.pop("gaps")
    _environment_gaps(env, gaps, built.pop("device"))
    _, identity, facts = reg.DESCRIBE[kind](folder)
    return {"schema": MANIFEST_SCHEMA, "phase": PHASE_15_2,
            "created_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
            "item": reg.item_id(kind, identity), "state_sha": reg.state_sha(facts), "base_dir_note": "paths are "
            "relative to the project folder where possible", **built, "environment": env,
            "environment_sha": env_mod.environment_sha(env), "gaps": gaps}


def write_manifest(manifest, path):
    """Write a manifest to a new file (LF). Returns its SHA-256."""
    path = Path(path)
    if path.exists():
        raise ReproError(f"manifest file exists: {path}")
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)
    return rc.file_sha256(path)


def read_manifest(path):
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        raise ReproError(f"{path} is not a reproducibility manifest ({MANIFEST_SCHEMA})")
    return data


def verify_manifest(manifest, base_dir=None, env=None):
    """Compare a manifest with the files and the machine now. Returns ``{verdict, files, environment, gaps}``."""
    base_dir = Path(base_dir or Path.cwd())
    rows = []
    for item in manifest.get("files", []):
        if item.get("missing"):
            rows.append({"role": item["role"], "path": item["path"], "status": "NOT_RECORDED",
                         "detail": "the file was missing when the manifest was made"})
            continue
        path = _resolve(item["path"], base_dir)
        if not path.is_file():
            rows.append({"role": item["role"], "path": item["path"], "status": "MISSING", "detail": "file not found"})
        elif item.get("sha256") and rc.file_sha256(path) != item["sha256"]:
            rows.append({"role": item["role"], "path": item["path"], "status": "CHANGED",
                         "detail": "SHA-256 differs from the manifest"})
        else:
            rows.append({"role": item["role"], "path": item["path"], "status": "OK", "detail": ""})
    env = env or env_mod.capture_environment(base_dir)
    differences = env_mod.diff_environments(manifest.get("environment") or {}, env)
    broken = [r for r in rows if r["status"] in ("MISSING", "CHANGED")]
    fatal = [g for g in manifest.get("gaps", []) if g["severity"] == FAIL]
    if broken:
        verdict = INPUTS_CHANGED
    elif fatal:
        verdict = INCOMPLETE
    elif differences:
        verdict = ENV_DIFFERS
    else:
        verdict = MATCH
    return {"verdict": verdict, "files": rows, "environment": differences, "gaps": manifest.get("gaps", []),
            "checked_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "same_environment": not differences}


def reproduce_steps(manifest):
    """Ordered text steps to get the item again. Nothing is run."""
    kind = manifest["identity"]["kind"]
    steps = ["restore these files with these SHA-256 values (verify tells you which differ): "
             + ", ".join(f"{f['role']} ({f['path']})" for f in manifest["files"] if f.get("sha256") and
                         f["role"] in ("dataset_manifest", "test_manifest", "sample_submission", "checkpoint"))]
    env = manifest.get("environment") or {}
    packages = ", ".join(f"{k}=={v}" for k, v in sorted((env.get("packages") or {}).items()) if v)
    steps.append(f"use Python {env.get('python')} with: {packages or 'the recorded packages'}")
    git = env.get("git")
    if git:
        steps.append(f"check out the code at commit {git['commit']}" + (" (the tree was dirty: that commit is not "
                                                                      "the exact code)" if git.get("dirty") else ""))
    if kind == "run":
        steps += ["write the embedded spec to a file (`spec` in the manifest) and run: python -m src.shared_training "
                  "init --spec SPEC.json --runs-root RUNS ; plan --run FOLDER ; run --run FOLDER --runner "
                  "package.module:function",
                  f"seeds: {manifest.get('seeds')}; compare the new validation summary with the recorded one"]
    elif kind == "prediction":
        steps += ["write the embedded spec to a file and run: python -m src.prediction_submission validate --spec "
                  "SPEC.json ; init --spec SPEC.json --predictions-root PREDS ; determinism ; run --prediction "
                  "FOLDER --loader package.module:function",
                  "compare the new test_predictions.csv SHA-256 with the recorded one"]
    else:
        steps += ["write the embedded mapping to a file and run: python -m src.prediction_submission map-check "
                  "--prediction FOLDER --map MAP.json ; map-build ; validate-submission",
                  "compare the new submission SHA-256 with the recorded one"]
    steps += [f"known gap ({g['severity']}): {g['detail']}" for g in manifest.get("gaps", [])]
    return steps
