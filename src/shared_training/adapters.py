"""Training adapters and the dry-run plan (Stage 13, Phase 13.4).

An adapter connects the shared run contract (Phase 13.1) to the
pipeline that the project already has for a modality (vision, text,
audio, video, multimodal, tabular). It does three things and trains
nothing:

* ``translate_config``: turns a run spec into the arguments of the
  pipeline's own config class. Settings the pipeline has no field for
  are listed under ``ignored`` with the reason; settings the pipeline
  needs but the spec lacks are listed under ``needs``;
* ``build_config``: really builds that config object, so the pipeline's
  own validation (metric names, ranges) answers before anything runs;
* ``plan_run``: the dry run. It checks the spec, the adapter, the
  libraries, the config, the data (manifest SHA-256, train and
  validation rows) and the hardware, and estimates memory and time with
  the Stage 10 / Stage 11 formulas. It writes ``training_plan.json`` only
  when asked.

Spec fields the adapters read besides the Phase 13.1 ones (all
optional): ``dataset.target_column``, ``dataset.text_columns``,
``dataset.id_column``, ``dataset.num_classes``, ``dataset.num_samples``,
``model.parameters``, ``training.mode`` (``finetune_full``,
``finetune_head`` or ``classical``).

Pipelines are only checked for importability and config validity: no
pipeline function is called by this module.
"""

import csv
import hashlib
import importlib
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.shared_training import contract
from src.shared_training.splits import ALIASES

PHASE_13_4 = "13.4"
PLAN_SCHEMA = "aica-training-plan/1"
PLAN_FILE = "training_plan.json"
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
CLASSIFICATION = ("binary_classification", "multiclass_classification")
MODES = ("finetune_full", "finetune_head", "classical")
VISION_TASKS = {"binary_classification": "classification", "multiclass_classification": "classification",
                "detection": "detection", "segmentation": "segmentation"}
RUN_OUTPUT_GB = 1.0                    # room for checkpoints, predictions and reports (rough)

ADAPTERS = {
    "tabular": {"entry": "src.training.classification_trainer:ClassificationTrainer",
                "entry_by_task": {"regression": "src.training.regression_trainer:RegressionTrainer"},
                "config": None, "modules": ("numpy", "pandas", "sklearn"), "optional": ("lightgbm",),
                "tasks": CLASSIFICATION + ("regression",)},
    "image": {"entry": "src.vision.training_pipeline:VisionTrainingPipeline",
              "config": "src.vision.training_pipeline:VisionTrainingConfig", "modules": ("torch", "numpy"),
              "optional": ("torchvision",), "tasks": tuple(VISION_TASKS)},
    "text": {"entry": "src.nlp.text_pipeline:run_text_pipeline",
             "config": "src.nlp.text_pipeline:TextPipelineConfig", "modules": ("numpy", "pandas", "sklearn"),
             "optional": ("transformers", "torch"), "tasks": CLASSIFICATION},
    "audio": {"entry": "src.audio.audio_pipeline:run_audio_pipeline",
              "config": "src.audio.audio_pipeline:AudioPipelineConfig", "modules": ("numpy", "pandas", "sklearn"),
              "optional": ("torch", "librosa"), "tasks": CLASSIFICATION},
    "video": {"entry": "src.video.video_pipeline:run_video_pipeline",
              "config": "src.video.video_pipeline:VideoPipelineConfig", "modules": ("numpy", "pandas", "sklearn"),
              "optional": ("torch", "cv2"), "tasks": CLASSIFICATION},
    "multimodal": {"entry": "src.multimodal.multimodal_pipeline:run_multimodal_pipeline",
                   "config": "src.multimodal.multimodal_pipeline:MultimodalPipelineConfig",
                   "modules": ("numpy", "pandas", "sklearn"), "optional": ("torch",), "tasks": CLASSIFICATION},
}
RESUME_NOTE = ("none of the existing pipelines resumes by itself: a resumed run gives the runner the last verified "
               "checkpoint and the epochs left, and the runner loads those weights and trains the rest")


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def _metrics(spec):
    return spec["metrics"]["primary"]


def _device(spec):
    device = spec["training"].get("device", "auto")
    return "cuda" if device == "cuda" else device


def translate_config(spec):
    """Return ``{adapter, config_class, kwargs, ignored, needs}`` for the spec. Builds nothing."""
    modality, task = spec["modality"], spec["task_type"]
    adapter = ADAPTERS.get(modality)
    if adapter is None:
        raise contract.ContractError(f"no adapter for modality {modality!r}")
    training, dataset = spec["training"], spec["dataset"]
    seed = int(spec["splits"]["seed"])
    kwargs, ignored, needs = {}, {}, []
    ignored["metrics.others"] = "the other metrics are scored from the predictions by the shared evaluation (13.3)"
    ignored["splits"] = "the pipeline is run on the split manifest of the run, not on its own split"
    if modality == "image":
        patience = int(training["early_stopping_patience"])
        kwargs = {"task_type": VISION_TASKS.get(task, task), "epochs": int(training["max_epochs"]),
                  "learning_rate": float(training["learning_rate"]), "weight_decay": float(training["weight_decay"]),
                  "device": _device(spec), "early_stopping_patience": patience if patience >= 1 else None}
        ignored["batch_size"] = "set on the data loaders, not in VisionTrainingConfig"
        ignored["precision"] = "VisionTrainingConfig has no precision field"
        ignored["metrics.primary"] = "the vision pipeline takes its validation metric from validation_fn"
    elif modality == "text":
        kwargs = {"target_column": dataset.get("target_column"), "primary_metric": _metrics(spec),
                  "metrics": (_metrics(spec),), "seed": seed}
        if dataset.get("text_columns"):
            kwargs["text_columns"] = tuple(dataset["text_columns"])
        if dataset.get("id_column"):
            kwargs["id_column"] = dataset["id_column"]
        if not kwargs["target_column"]:
            needs.append("dataset.target_column")
        if spec["model"]["initialization"] == "pretrained":
            kwargs["run_transformer"] = True
            needs.append("a TextTransformerConfig for the registered model (set it in the runner)")
        ignored.update({"max_epochs / batch_size / learning_rate": "belong to TextTransformerConfig, not the "
                                                                   "pipeline config"})
    elif modality in ("audio", "video"):
        kwargs = {"primary_metric": _metrics(spec), "metrics": (_metrics(spec),), "seed": seed, "save_model": True}
        ignored["max_epochs / batch_size / learning_rate"] = "belong to the neural / temporal sub-config"
    elif modality == "multimodal":
        kwargs = {"primary_metric": _metrics(spec), "metrics": (_metrics(spec),), "seed": seed,
                  "device": _device(spec), "epochs": int(training["max_epochs"])}
        ignored["batch_size / learning_rate"] = "belong to the neural sub-config"
    else:
        ignored["training"] = "the tabular trainers take no shared config object; the runner passes the settings"
    return {"adapter": modality, "config_class": adapter["config"], "kwargs": kwargs, "ignored": ignored,
            "needs": needs, "task_supported": task in adapter["tasks"]}


def _load(path):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def build_config(spec):
    """Build the pipeline's config object from the spec. Raises ``ValueError`` with the pipeline's own message."""
    translated = translate_config(spec)
    if translated["config_class"] is None:
        return None
    if translated["needs"] and any(n.startswith("dataset.") for n in translated["needs"]):
        raise ValueError("missing in the spec: " + ", ".join(n for n in translated["needs"] if n.startswith("dataset.")))
    return _load(translated["config_class"])(**translated["kwargs"])


# ---------------------------------------------------------------------------
# data and resources
# ---------------------------------------------------------------------------

def count_rows(manifest_path, split_column="split"):
    """Rows per split of a dataset manifest. Without a split column: ``{"all": n}``."""
    counts = {}
    with open(manifest_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        has_split = split_column in (reader.fieldnames or [])
        for row in reader:
            name = ALIASES.get(str(row.get(split_column, "")).strip().lower(), "other") if has_split else "all"
            counts[name] = counts.get(name, 0) + 1
    return counts


def model_parameters(spec, models_dir=None):
    """``(parameters, source)``: the spec's hint, else the safetensors headers of the registered model."""
    hint = spec["model"].get("parameters")
    if isinstance(hint, int) and not isinstance(hint, bool) and hint > 0:
        return hint, "model.parameters in the spec"
    if spec["model"].get("kind") == "registered" and models_dir:
        from src.model_installation.registry import find_entry, load_registry
        from src.model_installation.verify import read_safetensors_header
        entry = find_entry(load_registry(models_dir), spec["model"].get("key"))
        if entry:
            total = 0
            for item in entry.get("files", []):
                if str(item.get("path", "")).endswith(".safetensors"):
                    total += read_safetensors_header(Path(entry["path"]) / item["path"])["parameters"]
            if total:
                return total, "safetensors headers of the registered model"
    return None, "unknown (give model.parameters in the spec)"


def estimate_resources(spec, parameters, parameter_source, train_rows, hardware=None, folder="."):
    """Memory, disk and time estimate with the Stage 10 / Stage 11 formulas. Order of magnitude only."""
    from src.model_discovery import hardware_fit as hf
    from src.model_recommendation.training_strategy import estimate_time
    training = spec["training"]
    mode = training.get("mode") or ("classical" if spec["model"].get("kind") == "baseline" else "finetune_full")
    precision = training.get("precision", "auto")
    dtype = precision if precision in ("fp16", "bf16") else "fp32"
    device_ask = training.get("device", "auto")
    result = {"mode": mode, "dtype": dtype, "parameters": parameters, "parameter_source": parameter_source,
              "train_rows": train_rows, "memory": None, "time": None, "verdict": hf.UNKNOWN, "notes": [],
              "disk_needed_gb": RUN_OUTPUT_GB}
    gpu_gb = hardware.best_gpu_gb if hardware else None
    has_gpu = bool(gpu_gb)
    device = "cpu" if device_ask == "cpu" or (device_ask == "auto" and hardware and not has_gpu) else "gpu"
    result["device"] = device if hardware else device_ask
    if mode == "classical":
        result["notes"].append("classical model: no GPU memory estimate; time depends on the library")
        return result
    if not parameters:
        result["notes"].append("parameter count unknown: no memory or time estimate")
        return result
    weights = parameters * hf.RUN_DTYPES[dtype] / hf.GB
    if mode == "finetune_head":
        memory = weights * 1.2 + weights * 0.5 + hf.RUNTIME_OVERHEAD_GB
    else:
        memory = parameters * hf.FULL_FINETUNE_BYTES_PER_PARAM / hf.GB + weights + hf.RUNTIME_OVERHEAD_GB
    ram = weights + hf.LOAD_RAM_EXTRA_GB
    available = (hardware.ram_gb if device == "cpu" else gpu_gb) if hardware else None
    result["memory"] = {"required_gb": round(memory, 3), "ram_for_loading_gb": round(ram, 3),
                        "available_gb": available, "on": device}
    result["verdict"] = hf._verdict(memory, available, hf.DEFAULT_MARGIN)
    approach = "finetune_full" if mode == "finetune_full" else "forward"
    result["time"] = estimate_time(parameters, spec["modality"], train_rows, int(training["max_epochs"]), approach,
                                   device if hardware else "gpu")
    if hardware is None:
        result["notes"].append("hardware not given: pass --hardware FILE or --detect-hardware for a verdict")
    if hardware and hardware.disk_free_gb is not None and hardware.disk_free_gb < RUN_OUTPUT_GB:
        result["notes"].append("less than 1 GB of free disk")
    return result


# ---------------------------------------------------------------------------
# dry run
# ---------------------------------------------------------------------------

def plan_run(spec, models_dir=None, base_dir=None, hardware=None, folder=None, write=False, find_spec=None):
    """Dry run of a spec (or of a run folder's spec). Returns the plan; ``ready`` is false on any FAIL."""
    find_spec = find_spec or importlib.util.find_spec
    checks = []
    validation = contract.validate_spec(spec, models_dir, base_dir)
    failed = [c for c in validation["checks"] if c["status"] == FAIL]
    checks.append(_check("spec", FAIL if failed else PASS,
                         "; ".join(f"{c['check']}: {c['detail']}" for c in failed) or "the run spec is valid"))
    plan = {"schema": PLAN_SCHEMA, "phase": PHASE_13_4, "created_at": _now(), "run_name": spec.get("run_name"),
            "modality": spec.get("modality"), "task_type": spec.get("task_type"), "checks": checks, "ready": False,
            "spec_sha256": validation.get("spec_sha256"), "resume_note": RESUME_NOTE}
    if failed:
        return _finish(plan, folder, write)
    adapter = ADAPTERS.get(spec["modality"])
    if adapter is None:
        checks.append(_check("adapter", FAIL, f"no adapter for modality {spec['modality']!r}"))
        return _finish(plan, folder, write)
    entry = adapter.get("entry_by_task", {}).get(spec["task_type"], adapter["entry"])
    plan["entry"] = entry
    if spec["task_type"] not in adapter["tasks"]:
        checks.append(_check("adapter", FAIL, f"the {spec['modality']} adapter does not run {spec['task_type']} "
                                              f"(it runs: {', '.join(adapter['tasks'])})"))
        return _finish(plan, folder, write)
    checks.append(_check("adapter", PASS, f"{spec['modality']}: {entry}"))
    missing = [m for m in adapter["modules"] if find_spec(m) is None]
    optional = [m for m in adapter["optional"] if find_spec(m) is None]
    if spec["training"].get("device") == "cuda" and find_spec("torch") is None:
        missing.append("torch")
    checks.append(_check("libraries", FAIL if missing else (WARN if optional else PASS),
                         ("missing: " + ", ".join(sorted(set(missing)))) if missing else
                         (("optional libraries not installed: " + ", ".join(optional)) if optional
                          else "all required libraries are installed")))
    translated = translate_config(spec)
    plan["config"] = {"class": translated["config_class"], "kwargs": translated["kwargs"],
                      "ignored": translated["ignored"], "needs": translated["needs"]}
    try:
        build_config(spec)
        checks.append(_check("config", WARN if translated["needs"] else PASS,
                             ("built; still needed: " + "; ".join(translated["needs"])) if translated["needs"]
                             else (f"{translated['config_class'].split(':')[1]} accepts the settings"
                                   if translated["config_class"] else "no shared config object for this adapter")))
    except (ValueError, TypeError, ImportError) as error:
        checks.append(_check("config", FAIL, f"the pipeline config rejects the spec: {error}"))
    manifest = contract._resolve(spec["dataset"]["manifest"], base_dir)
    rows = {}
    try:
        rows = count_rows(manifest)
    except (OSError, csv.Error, UnicodeDecodeError) as error:
        checks.append(_check("data", FAIL, f"cannot read the dataset manifest: {error}"))
    if rows:
        if "all" in rows:
            checks.append(_check("data", WARN, f"the manifest has no split column ({rows['all']} rows): run the "
                                               "split (13.2) and use its split_manifest.csv"))
        elif not rows.get("train") or not rows.get("validation"):
            checks.append(_check("data", FAIL, "the manifest needs train and validation rows (found: "
                                               + ", ".join(f"{k} {v}" for k, v in sorted(rows.items())) + ")"))
        else:
            checks.append(_check("data", PASS, ", ".join(f"{k} {v}" for k, v in sorted(rows.items()))))
    plan["rows"] = rows
    train_rows = rows.get("train") or rows.get("all") or spec["dataset"].get("num_samples")
    parameters, source = model_parameters(spec, models_dir)
    plan["resources"] = estimate_resources(spec, parameters, source, train_rows, hardware)
    verdict = plan["resources"]["verdict"]
    detail = f"memory verdict {verdict}"
    if plan["resources"]["memory"]:
        memory = plan["resources"]["memory"]
        detail += f": needs about {memory['required_gb']} GB on {memory['on']}, available {memory['available_gb']}"
    checks.append(_check("resources", FAIL if verdict == "NO_FIT" else WARN if verdict in ("TIGHT", "UNKNOWN")
                         else PASS, detail))
    if folder is not None:
        problems = contract.check_run_folder(folder)
        checks.append(_check("run_folder", FAIL if problems else PASS, "; ".join(problems) or "run folder is valid"))
    return _finish(plan, folder, write)


def _finish(plan, folder, write):
    plan["ready"] = not any(c["status"] == FAIL for c in plan["checks"])
    if write and folder is not None:
        target = Path(folder) / PLAN_FILE
        text = json.dumps(plan, indent=2, ensure_ascii=False, default=str) + "\n"
        temporary = Path(str(target) + ".tmp")
        temporary.write_bytes(text.encode("utf-8"))
        os.replace(temporary, target)
        plan["file"] = str(target)
        plan["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return plan
