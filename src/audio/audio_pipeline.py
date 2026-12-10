"""Phase 7.6 - End-to-end audio classification pipeline and submission.

One call (or one CLI command) goes from data to a submission file:

1. Source detection: a raw audio folder / CSV manifest (runs Phase 7.2
   preprocessing first), a Phase 7.2 output folder
   (``processed_manifest.csv``; runs Phase 7.3 feature extraction), or a
   Phase 7.3 output folder (``features.csv``; used as is).
2. Phase 7.4 classical baselines (majority reference + selected models).
3. Phase 7.5 small CNN on log-mel (``neural="auto"``: only when PyTorch
   can be imported; ``"on"``: required; ``"off"``: skipped). Every model
   sees the same train/valid/test rows.
4. Model selection on the VALIDATION split with a simple rule: highest
   primary metric; the neural model must beat the best baseline by
   ``min_improvement``, otherwise the simpler baseline is chosen. Cautions
   when the choice does not beat the majority reference or valid is small.
5. Refit of the chosen model (``refit="train_valid"``: on train + valid,
   default; ``"train"``: keep the model fitted on train only). Phase 7.4
   models are not stored on disk, so the pipeline refits them.
6. File-level test predictions (segment scores averaged per file), test
   labels blanked and never used, and a validated submission CSV
   (``audio_submission``), optionally in the order of a sample submission.
7. Evaluation outputs for the chosen model: all supported metrics on
   valid, per-class report, confusion matrix, most frequent confusions,
   and the list of misclassified validation files.

Everything is written to a NEW or empty output folder; inputs are only
read. Validation scores describe the provided data only. They are not a
claim about real-world or leaderboard performance.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .audio_baseline import (
    DEFAULT_MODELS,
    LEVELS,
    PREDICTION_COLUMN,
    RECOMMENDATION_MARGIN,
    REFERENCE_MODEL,
    SUPPORTED_METRICS,
    SUPPORTED_MODELS,
    AudioBaselineClassifier,
    AudioBaselineConfig,
    _distribution,
    _file_keys,
    _json_safe,
    _predict_frame,
    _split_frames,
    _text,
    evaluate_audio_predictions,
    load_feature_table,
    run_audio_baselines,
    save_audio_baseline_artifacts,
)
from .audio_features import AudioFeatureConfig, extract_audio_features
from .audio_neural import (
    MODEL_NAME as NEURAL_MODEL_NAME,
    AudioNeuralClassifier,
    AudioNeuralConfig,
    AudioNeuralDependencyError,
    _PrecomputedScores,
    compare_with_audio_baseline,
    load_log_mel_inputs,
    run_audio_neural,
    save_audio_neural_artifacts,
    torch_available,
)
from .audio_preprocessor import AudioPreprocessingConfig, prepare_audio_dataset
from .audio_submission import (
    ID_SOURCES,
    AudioSubmissionConfig,
    audio_file_ids,
    build_audio_submission,
    read_sample_submission,
    save_audio_submission,
)


__all__ = [
    "DISCLAIMER",
    "METRIC_ALIASES",
    "NEURAL_MODES",
    "REFIT_MODES",
    "AudioPipelineConfig",
    "AudioPipelineResult",
    "detect_audio_source",
    "format_audio_pipeline_summary",
    "load_audio_pipeline_model",
    "resolve_audio_metric",
    "run_audio_pipeline",
    "select_audio_model",
    "build_parser",
    "main",
]

PHASE = "7.6"
NEURAL_MODES = ("auto", "on", "off")
REFIT_MODES = ("train_valid", "train")
SOURCE_KINDS = ("raw", "prepared", "features")
FAMILY_COMPLEXITY = {"reference": 0, "baseline": 1, "neural": 2}
MIN_VALID_FILES_CAUTION = 30
STATUS_COMPLETED = "COMPLETED"
STATUS_NO_TEST = "COMPLETED_NO_TEST_SPLIT"
METRIC_ALIASES = {
    "acc": "accuracy",
    "accuracy_score": "accuracy",
    "balanced_acc": "balanced_accuracy",
    "f1_macro": "macro_f1",
    "macro_f1_score": "macro_f1",
    "f1": "macro_f1",
    "f1_weighted": "weighted_f1",
    "precision_macro": "macro_precision",
    "recall_macro": "macro_recall",
    "uar": "macro_recall",
    "unweighted_average_recall": "macro_recall",
}
DISCLAIMER = (
    "Model choice and metrics use the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard performance."
)
BASELINE_MODEL_FILE = "baseline_model.joblib"
FINAL_METADATA_FILE = "final_model.json"


# ---------------------------------------------------------------------------
# Metrics and model selection
# ---------------------------------------------------------------------------


def resolve_audio_metric(name):
    """Map a competition metric name (or alias) to a Phase 7.4 metric."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Metric name must be a non-empty string.")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = METRIC_ALIASES.get(key, key)
    if key not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric '{name}'. Use one of {SUPPORTED_METRICS} "
            f"or an alias {sorted(METRIC_ALIASES)}.")
    return key


def _resolve_metric_list(metrics, primary_metric):
    if isinstance(metrics, str):
        metrics = [m for m in metrics.split(",") if m.strip()]
    resolved = list(dict.fromkeys(resolve_audio_metric(m) for m in metrics))
    if not resolved:
        raise ValueError("At least one metric is required.")
    primary = resolve_audio_metric(primary_metric) if primary_metric else resolved[0]
    if primary in resolved:
        resolved.remove(primary)
    return [primary] + resolved


def select_audio_model(candidates, primary_metric, min_improvement=0.01, reference=None,
                       valid_rows=None, min_valid_rows=MIN_VALID_FILES_CAUTION):
    """Choose one candidate from validation results.

    ``candidates``: dicts with ``name``, ``family`` (``baseline`` or
    ``neural``) and ``metrics``. Rule: rank by the primary metric (higher
    is better; ties go to the simpler family, then the earlier candidate).
    When the top model is more complex than the best simpler one but wins
    by less than ``min_improvement``, the simpler one is chosen. Cautions
    are added when the choice does not beat ``reference`` (majority) by
    more than the Phase 7.4 margin, or when valid has few files.
    """
    primary_metric = resolve_audio_metric(primary_metric)
    if (isinstance(min_improvement, bool) or not isinstance(min_improvement, (int, float))
            or not np.isfinite(min_improvement) or min_improvement < 0):
        raise ValueError("min_improvement must be a finite number >= 0.")
    candidates = list(candidates or [])
    if not candidates:
        raise ValueError("At least one candidate model is required.")
    for index, item in enumerate(candidates):
        if not isinstance(item, dict) or "name" not in item or "metrics" not in item:
            raise ValueError(f"Candidate {index} must be a dict with name and metrics.")
        if item.get("family") not in ("baseline", "neural"):
            raise ValueError(f"Candidate {index} family must be 'baseline' or 'neural'.")
        if primary_metric not in item["metrics"]:
            raise ValueError(f"Candidate '{item['name']}' has no '{primary_metric}' score.")

    def score(index):
        return float(candidates[index]["metrics"][primary_metric])

    order = sorted(range(len(candidates)),
                   key=lambda i: (-score(i), FAMILY_COMPLEXITY[candidates[i]["family"]], i))
    chosen = order[0]
    reason = (f"Highest validation {primary_metric} ({score(chosen):.4f}) among "
              f"{len(candidates)} candidate(s).")
    simpler = [i for i in order if FAMILY_COMPLEXITY[candidates[i]["family"]]
               < FAMILY_COMPLEXITY[candidates[chosen]["family"]]]
    if simpler:
        best_simple = simpler[0]
        gain = score(chosen) - score(best_simple)
        if gain < min_improvement:
            reason = (f"'{candidates[chosen]['name']}' scored {score(chosen):.4f}, only "
                      f"{gain:+.4f} above '{candidates[best_simple]['name']}' "
                      f"({score(best_simple):.4f}), below min_improvement "
                      f"{min_improvement}; the simpler model is chosen.")
            chosen = best_simple
    cautions = []
    if reference is not None and primary_metric in reference:
        floor = float(reference[primary_metric])
        if score(chosen) - floor <= RECOMMENDATION_MARGIN:
            cautions.append(
                f"The chosen model does not beat the majority reference ({primary_metric} "
                f"{floor:.4f}) by more than {RECOMMENDATION_MARGIN}. Check labels, data "
                "size and features before submitting.")
    if valid_rows is not None and valid_rows < min_valid_rows:
        cautions.append(f"Only {valid_rows} validation files; differences between models "
                        "are likely noise.")
    if len(candidates) == 1:
        cautions.append("Only one candidate model was evaluated.")
    ranking = [{"rank": rank + 1, "name": candidates[i]["name"],
                "family": candidates[i]["family"], "score": score(i),
                "metrics": candidates[i]["metrics"]}
               for rank, i in enumerate(order)]
    return _json_safe({
        "phase": PHASE,
        "primary_metric": primary_metric,
        "metric_direction": "maximize",
        "min_improvement": float(min_improvement),
        "chosen": {"name": candidates[chosen]["name"],
                   "family": candidates[chosen]["family"],
                   "score": score(chosen), "index": chosen},
        "reason": reason,
        "ranking": ranking,
        "reference": reference,
        "cautions": cautions,
        "selection_split": "valid",
        "disclaimer": DISCLAIMER,
    })


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _config_dict(value):
    return None if value is None else _json_safe(value.to_dict())


@dataclass(frozen=True)
class AudioPipelineConfig:
    """Pipeline options. Every option is recorded in ``pipeline_report.json``."""

    metrics: tuple = ("macro_f1", "accuracy", "weighted_f1")
    primary_metric: str | None = None
    level: str = "file"
    seed: int = 42
    baseline_models: tuple = DEFAULT_MODELS
    class_weight: str | None = None
    neural: str = "auto"
    neural_config: AudioNeuralConfig | None = None
    min_improvement: float = 0.01
    refit: str = "train_valid"
    valid_size: float = 0.2
    preprocess_config: AudioPreprocessingConfig | None = None
    feature_config: AudioFeatureConfig | None = None
    feature_cache: bool = True
    submission: AudioSubmissionConfig = field(default_factory=AudioSubmissionConfig)
    save_model: bool = False

    def __post_init__(self):
        object.__setattr__(self, "metrics",
                           tuple(_resolve_metric_list(self.metrics, self.primary_metric)))
        object.__setattr__(self, "primary_metric", self.metrics[0])
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) \
                or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        models = self.baseline_models
        if isinstance(models, str):
            models = [m.strip() for m in models.split(",") if m.strip()]
        models = tuple(dict.fromkeys(models))
        unknown = [m for m in models if m not in SUPPORTED_MODELS]
        if unknown:
            raise ValueError(f"Unknown baseline models {unknown}; use {SUPPORTED_MODELS}.")
        if not [m for m in models if m != REFERENCE_MODEL] and self.neural == "off":
            raise ValueError("Select at least one baseline model besides 'majority' "
                             "or enable the neural model.")
        object.__setattr__(self, "baseline_models", models)
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if self.neural not in NEURAL_MODES:
            raise ValueError(f"neural must be one of {NEURAL_MODES}.")
        if self.neural_config is not None and not isinstance(self.neural_config,
                                                             AudioNeuralConfig):
            raise TypeError("neural_config must be an AudioNeuralConfig or None.")
        if (isinstance(self.min_improvement, bool)
                or not isinstance(self.min_improvement, (int, float))
                or not np.isfinite(self.min_improvement) or self.min_improvement < 0):
            raise ValueError("min_improvement must be a finite number >= 0.")
        if self.refit not in REFIT_MODES:
            raise ValueError(f"refit must be one of {REFIT_MODES}.")
        if (isinstance(self.valid_size, bool) or not isinstance(self.valid_size, (int, float))
                or not 0 < self.valid_size < 1):
            raise ValueError("valid_size must be in (0, 1).")
        if self.preprocess_config is not None and not isinstance(self.preprocess_config,
                                                                 AudioPreprocessingConfig):
            raise TypeError("preprocess_config must be an AudioPreprocessingConfig or None.")
        if self.feature_config is not None and not isinstance(self.feature_config,
                                                              AudioFeatureConfig):
            raise TypeError("feature_config must be an AudioFeatureConfig or None.")
        if not isinstance(self.submission, AudioSubmissionConfig):
            raise TypeError("submission must be an AudioSubmissionConfig.")
        for name in ("feature_cache", "save_model"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")

    @property
    def resolved_neural_config(self):
        if self.neural_config is not None:
            return self.neural_config
        return AudioNeuralConfig(seed=int(self.seed))

    def to_dict(self):
        return _json_safe({
            "metrics": list(self.metrics),
            "primary_metric": self.primary_metric,
            "level": self.level,
            "seed": int(self.seed),
            "baseline_models": list(self.baseline_models),
            "class_weight": self.class_weight,
            "neural": self.neural,
            "neural_config": self.resolved_neural_config.to_dict(),
            "min_improvement": float(self.min_improvement),
            "refit": self.refit,
            "valid_size": float(self.valid_size),
            "preprocess_config": _config_dict(self.preprocess_config),
            "feature_config": _config_dict(self.feature_config),
            "feature_cache": self.feature_cache,
            "submission": self.submission.to_dict(),
            "save_model": self.save_model,
        })


@dataclass
class AudioPipelineResult:
    status: str
    output_dir: str
    report: dict
    submission: pd.DataFrame | None
    test_predictions: pd.DataFrame | None
    valid_predictions: pd.DataFrame
    paths: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def detect_audio_source(source):
    """``features`` (Phase 7.3 output), ``prepared`` (Phase 7.2 output) or ``raw``."""
    path = Path(source)
    if path.is_dir():
        if (path / "features.csv").is_file() and (path / "feature_names.json").is_file():
            return "features"
        if (path / "processed_manifest.csv").is_file():
            return "prepared"
        return "raw"
    if path.is_file() and path.suffix.lower() == ".csv":
        return "raw"
    raise FileNotFoundError(f"Source not found (folder or .csv manifest expected): {path}")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path, data):
    Path(path).write_text(json.dumps(_json_safe(data), indent=2, ensure_ascii=False),
                          encoding="utf-8")
    return str(path)


def _write_csv(path, frame):
    frame.to_csv(path, index=False, lineterminator="\n")
    return str(path)


class _Steps:
    def __init__(self):
        self.items = []

    def run(self, name, function, *args, **kwargs):
        started = time.perf_counter()
        entry = {"step": name, "status": "running"}
        self.items.append(entry)
        try:
            value = function(*args, **kwargs)
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                         seconds=round(time.perf_counter() - started, 3))
            raise
        entry.update(status="done", seconds=round(time.perf_counter() - started, 3))
        return value

    def skip(self, name, reason):
        self.items.append({"step": name, "status": "skipped", "reason": reason})


def _top_confusions(valid_predictions, target_column, limit=10):
    errors = valid_predictions[valid_predictions[target_column]
                               != valid_predictions[PREDICTION_COLUMN]]
    if errors.empty:
        return []
    counts = errors.groupby([target_column, PREDICTION_COLUMN]).size()
    counts = counts.sort_values(ascending=False, kind="mergesort").head(limit)
    return [{"true": str(t), "predicted": str(p), "files": int(n)}
            for (t, p), n in counts.items()]


def _confusion_frame(evaluation):
    matrix = evaluation["confusion_matrix"]
    frame = pd.DataFrame(matrix["matrix"], columns=matrix["labels"])
    frame.insert(0, "true_label", matrix["labels"])
    return frame


def _per_class_frame(evaluation):
    rows = [{"label": label, **values} for label, values in evaluation["per_class"].items()]
    return pd.DataFrame(rows, columns=["label", "precision", "recall", "f1", "support"])


def _file_level(frame, classifier_like, target_column=None):
    """File-level prediction table for the submission (always level='file')."""
    return _predict_frame(classifier_like, frame, "file", "row", target_column)


def _check_output(output_dir):
    output = Path(output_dir)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is a file: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}. Choose a new folder; "
                              "nothing is overwritten.")
    return output


def _source_overlap_warnings(train, valid, test):
    found = []
    if "sha256" not in train.columns:
        return found
    seen = (set(train["sha256"].map(_text)) | set(valid["sha256"].map(_text))) - {""}
    shared = seen & set(test["sha256"].map(_text))
    if shared:
        found.append(f"{len(shared)} test segment(s) are byte-identical (sha256) to a "
                     "train/valid segment.")
    return found


# ---------------------------------------------------------------------------
# Final model (refit + test predictions)
# ---------------------------------------------------------------------------


def _fit_final_baseline(chosen_result, train, valid, feature_names, refit, target_column):
    if refit == "train":
        return chosen_result.classifier, int(len(train))
    config = AudioBaselineConfig.from_dict(chosen_result.report["config"])
    combined = pd.concat([train, valid])
    classifier = AudioBaselineClassifier(feature_names, config)
    classifier.fit(combined, target_column)
    return classifier, int(len(combined))


def _fit_final_neural(data, train, valid, config, target_column):
    combined = pd.concat([train, valid])
    specs = [data.spectrograms[i] for i in combined.index]
    classifier = AudioNeuralClassifier(config)
    classifier.fit(specs, combined[target_column].map(_text).tolist(),
                   _file_keys(combined, "row" if "row" in combined.columns else None))
    return classifier, int(len(combined))


def _save_final_baseline(classifier, folder, metadata):
    import joblib

    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, folder / BASELINE_MODEL_FILE)
    _write_json(folder / FINAL_METADATA_FILE, metadata)
    return {"model": str(folder / BASELINE_MODEL_FILE),
            "metadata": str(folder / FINAL_METADATA_FILE)}


def load_audio_pipeline_model(model_dir, device="cpu"):
    """Load ``final_model/`` written with ``save_model=True``.

    Returns ``(classifier, metadata)``. A baseline model is a joblib
    (pickle) file: load only folders you created yourself.
    """
    folder = Path(model_dir)
    meta_path = folder / FINAL_METADATA_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"{FINAL_METADATA_FILE} not found in {folder}.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("family") == "neural":
        from .audio_neural import load_audio_neural_classifier

        return load_audio_neural_classifier(folder / "neural", device=device), metadata
    import joblib

    return joblib.load(folder / BASELINE_MODEL_FILE), metadata


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_audio_pipeline(source, output_dir, config=None, sample_submission=None,
                       target_column="label", split_column="split"):
    """Run the full Stage 7 pipeline and write every artifact to ``output_dir``.

    ``source``: raw audio folder / CSV manifest, Phase 7.2 output folder or
    Phase 7.3 output folder. ``sample_submission``: optional DataFrame or
    CSV path. Returns an :class:`AudioPipelineResult`.
    """
    config = config or AudioPipelineConfig()
    if not isinstance(config, AudioPipelineConfig):
        raise TypeError("config must be an AudioPipelineConfig.")
    source_kind = detect_audio_source(source)
    if isinstance(sample_submission, (str, Path)):
        sample_submission = read_sample_submission(
            sample_submission, separator=config.submission.separator,
            encoding=config.submission.encoding)
    output = _check_output(output_dir)
    if config.neural == "on" and not torch_available():
        raise AudioNeuralDependencyError(
            "neural='on' needs PyTorch in this environment; use neural='auto' or 'off'.")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    steps = _Steps()
    paths = {}
    report_warnings = []

    # 1. data stages ---------------------------------------------------------
    features_dir = Path(source)
    prepared_dir = None
    if source_kind == "raw":
        prepared_dir = output / "prepared"
        prepared = steps.run("preprocess_7_2", prepare_audio_dataset, source, prepared_dir,
                             config=config.preprocess_config, valid_size=config.valid_size,
                             seed=int(config.seed))
        report_warnings += [f"Phase 7.2: {w}" for w in prepared.warnings]
    else:
        steps.skip("preprocess_7_2", f"source is a Phase {'7.2' if source_kind == 'prepared' else '7.3'} output")
    if source_kind in ("raw", "prepared"):
        prepared_dir = prepared_dir or Path(source)
        features_dir = output / "features"
        steps.run("features_7_3", extract_audio_features, prepared_dir, features_dir,
                  config=config.feature_config, cache=config.feature_cache)
    else:
        steps.skip("features_7_3", "source is a Phase 7.3 output")
    table, feature_names, feature_state = load_feature_table(features_dir)
    if target_column not in table.columns or split_column not in table.columns:
        raise ValueError(f"features.csv needs '{target_column}' and '{split_column}' columns.")
    table = table.reset_index(drop=True)
    train, valid, test = _split_frames(table, split_column)
    if train.empty or valid.empty:
        raise ValueError("Train and valid rows are both required (Phase 7.2 split).")
    if feature_state.get("n_failures"):
        report_warnings.append(
            f"Phase 7.3 quarantined {feature_state['n_failures']} file(s); they are not "
            "in the pipeline.")
    if not test.empty:
        report_warnings += _source_overlap_warnings(train, valid, test)

    # 2. Phase 7.4 baselines ---------------------------------------------------
    metrics = list(config.metrics)
    primary = config.primary_metric
    models = [m for m in config.baseline_models if m != REFERENCE_MODEL]
    baseline_results, baseline_comparison = steps.run(
        "baseline_7_4", run_audio_baselines, table, feature_names,
        models=models or [REFERENCE_MODEL], metrics=metrics, primary_metric=primary,
        seed=int(config.seed), class_weight=config.class_weight, include_reference=True,
        level=config.level, feature_state=feature_state)
    paths["baseline"] = save_audio_baseline_artifacts(
        baseline_results, baseline_comparison, output / "baseline")
    for item in baseline_comparison.get("skipped_models", []):
        report_warnings.append(f"Baseline {item['model']} skipped: {item['reason']}")
    reference = next((r for r in baseline_results if r.report["model"] == REFERENCE_MODEL),
                     None)
    candidates, sources = [], []
    for result in baseline_results:
        if result.report["model"] == REFERENCE_MODEL:
            continue
        candidates.append({"name": result.report["model"], "family": "baseline",
                           "metrics": result.report["validation"]["metrics"]})
        sources.append(result)

    # 3. Phase 7.5 neural -----------------------------------------------------
    neural_result = None
    neural_data = None
    neural_status = {"mode": config.neural, "ran": False, "reason": None}
    if config.neural == "off":
        steps.skip("neural_7_5", "neural='off'")
        neural_status["reason"] = "disabled"
    elif not torch_available():
        steps.skip("neural_7_5", "PyTorch is not installed (neural='auto')")
        neural_status["reason"] = "PyTorch is not installed"
    else:
        try:
            neural_data = steps.run("log_mel_inputs_7_5", load_log_mel_inputs, features_dir)
            neural_result = steps.run(
                "neural_7_5", run_audio_neural, neural_data, config.resolved_neural_config,
                metrics=metrics, level=config.level, target_column=target_column,
                split_column=split_column)
        except (RuntimeError, MemoryError, ValueError, FileNotFoundError) as exc:
            if config.neural == "on":
                raise
            neural_status["reason"] = f"failed: {type(exc).__name__}: {exc}"
            report_warnings.append(f"Neural model skipped ({neural_status['reason']}).")
            neural_result = None
        if neural_result is not None:
            neural_status.update(ran=True, reason=None)
            best_baseline = sources[0].report if sources else None
            ranked = [e["index"] for e in baseline_comparison["ranking"]
                      if not e["is_reference"]]
            if ranked:
                best_baseline = baseline_results[ranked[0]].report
            comparison = (compare_with_audio_baseline(best_baseline, neural_result.report)
                          if best_baseline is not None else None)
            paths["neural"] = save_audio_neural_artifacts(neural_result, output / "neural",
                                                          comparison=comparison)
            candidates.append({"name": NEURAL_MODEL_NAME, "family": "neural",
                               "metrics": neural_result.report["validation"]["metrics"]})
            sources.append(neural_result)
    if not candidates:
        raise ValueError("No candidate model besides the majority reference was evaluated.")

    # 4. selection ---------------------------------------------------------------
    valid_files = int(sources[0].report["rows"]["valid"])
    selection = steps.run(
        "select_model", select_audio_model, candidates, primary,
        min_improvement=config.min_improvement,
        reference=reference.report["validation"]["metrics"] if reference else None,
        valid_rows=valid_files)
    chosen_index = selection["chosen"]["index"]
    chosen = sources[chosen_index]
    chosen_family = selection["chosen"]["family"]
    chosen_name = selection["chosen"]["name"]

    # 5. evaluation of the chosen model (valid) -------------------------------
    valid_predictions = chosen.valid_predictions.copy()
    labels = list(chosen.report["validation"]["confusion_matrix"]["labels"])
    full_evaluation = evaluate_audio_predictions(
        valid_predictions[target_column], valid_predictions[PREDICTION_COLUMN],
        metrics=SUPPORTED_METRICS, labels=labels)
    errors = valid_predictions[~valid_predictions["correct"].astype(bool)]
    evaluation = {
        "phase": PHASE,
        "model": chosen_name,
        "family": chosen_family,
        "split": "valid",
        "evaluation_level": config.level,
        "fitted_on": "train",
        "primary_metric": {"name": primary, "value": full_evaluation["metrics"][primary]},
        "metrics": full_evaluation["metrics"],
        "per_class": full_evaluation["per_class"],
        "confusion_matrix": full_evaluation["confusion_matrix"],
        "top_confusions": _top_confusions(valid_predictions, target_column),
        "misclassified": int(len(errors)),
        "rows": int(len(valid_predictions)),
        "reference_metrics": reference.report["validation"]["metrics"] if reference else None,
        "disclaimer": DISCLAIMER,
    }
    paths["evaluation"] = _write_json(output / "evaluation.json", evaluation)
    paths["confusion_matrix"] = _write_csv(output / "confusion_matrix.csv",
                                           _confusion_frame(full_evaluation))
    paths["per_class"] = _write_csv(output / "per_class_metrics.csv",
                                    _per_class_frame(full_evaluation))
    paths["valid_predictions"] = _write_csv(output / "valid_predictions.csv",
                                            valid_predictions)
    paths["valid_errors"] = _write_csv(output / "valid_errors.csv", errors)

    # 6. refit + test predictions + submission ---------------------------------
    status = STATUS_NO_TEST
    submission = None
    test_predictions = None
    submission_report = None
    final = {"model": chosen_name, "family": chosen_family, "refit": config.refit}
    if test.empty:
        steps.skip("refit_final_model", "no test split")
        steps.skip("submission", "no test split")
        report_warnings.append("No test rows (split == 'test'); no submission was written.")
    else:
        test_input = test.copy()
        blanked = int((test_input[target_column].map(_text).str.strip() != "").sum())
        test_input[target_column] = ""
        if blanked:
            report_warnings.append(
                f"Test rows had {blanked} non-empty label(s); they were blanked and not used.")
        if chosen_family == "baseline":
            classifier, fit_segments = steps.run(
                "refit_final_model", _fit_final_baseline, chosen, train, valid,
                feature_names, config.refit, target_column)
            test_predictions = _file_level(test_input, classifier)
            final_classes = list(classifier.classes_)
            if config.save_model:
                paths["final_model"] = _save_final_baseline(
                    classifier, output / "final_model",
                    {"phase": PHASE, "family": "baseline", "model": chosen_name,
                     "refit": config.refit, "classes": list(classifier.classes_),
                     "feature_names": list(feature_names),
                     "features_config_id": feature_state.get("config_id"),
                     "warning": "joblib/pickle file: load only if you created it."})
        else:
            neural_config = config.resolved_neural_config
            if config.refit == "train":
                classifier, fit_segments = steps.run(
                    "refit_final_model", _fit_final_neural, neural_data, train,
                    train.iloc[0:0], neural_config, target_column)
            else:
                classifier, fit_segments = steps.run(
                    "refit_final_model", _fit_final_neural, neural_data, train, valid,
                    neural_config, target_column)
            try:
                specs = [neural_data.spectrograms[i] for i in test_input.index]
                adapter = _PrecomputedScores(classifier.classes_,
                                             classifier.predict_proba(specs))
                test_predictions = _file_level(test_input, adapter)
                final_classes = list(classifier.classes_)
                if config.save_model:
                    folder = output / "final_model"
                    folder.mkdir(parents=True, exist_ok=False)
                    saved = classifier.save(folder / "neural")
                    _write_json(folder / FINAL_METADATA_FILE,
                                {"phase": PHASE, "family": "neural", "model": chosen_name,
                                 "refit": config.refit, "classes": list(classifier.classes_),
                                 "features_config_id": feature_state.get("config_id")})
                    paths["final_model"] = dict(saved, metadata=str(
                        folder / FINAL_METADATA_FILE))
                final["neural_training"] = classifier.training_
            finally:
                classifier.release()
        final.update({
            "fit_on": "train + valid" if config.refit == "train_valid" else "train",
            "fit_segments": fit_segments,
            "classes": final_classes,
            "validation_metrics_refer_to": "the model fitted on train only (before refit)",
            "test_labels_used": False,
        })
        submission, submission_report = steps.run(
            "submission", build_audio_submission, test_predictions, config.submission,
            sample_submission=sample_submission)
        test_predictions.insert(0, "submission_id",
                                audio_file_ids(test_predictions, submission_report["id_source"]))
        paths["test_predictions"] = _write_csv(output / "test_predictions.csv",
                                               test_predictions)
        paths["submission"] = save_audio_submission(submission, output / "submission.csv",
                                                    config.submission)
        paths["submission_report"] = _write_json(output / "submission_report.json",
                                                 submission_report)
        status = STATUS_COMPLETED

    # 7. report -----------------------------------------------------------------
    report = {
        "phase": PHASE,
        "task": "audio_classification_pipeline",
        "status": status,
        "created_utc": _now(),
        "seconds": round(time.perf_counter() - started, 3),
        "source": str(source),
        "source_kind": source_kind,
        "features_dir": str(features_dir),
        "features": {"phase": feature_state.get("phase"),
                     "config_id": feature_state.get("config_id"),
                     "n_features": len(feature_names)},
        "config": config.to_dict(),
        "segments": {"train": int(len(train)), "valid": int(len(valid)),
                     "test": int(len(test))},
        "files": {"train": len(set(_file_keys(train, "row"))),
                  "valid": len(set(_file_keys(valid, "row"))),
                  "test": len(set(_file_keys(test, "row"))) if not test.empty else 0},
        "label_distribution": {"train": _distribution(train[target_column]),
                               "valid": _distribution(valid[target_column])},
        "steps": steps.items,
        "baseline_ranking": baseline_comparison["ranking"],
        "neural": neural_status,
        "selection": selection,
        "evaluation": {"model": chosen_name, "metrics": full_evaluation["metrics"],
                       "misclassified": evaluation["misclassified"],
                       "rows": evaluation["rows"]},
        "final_model": final,
        "test": None if test_predictions is None else {
            "files": int(len(test_predictions)),
            "prediction_distribution": _distribution(test_predictions[PREDICTION_COLUMN]),
            "labels_used": False,
        },
        "submission": submission_report,
        "leakage_guards": {
            "preprocessing_fit_on": "train" if source_kind == "raw" else "see Phase 7.2 state",
            "models_fit_on": "train",
            "model_selection_on": "valid",
            "final_fit_on": final.get("fit_on"),
            "test_labels_used": False,
        },
        "warnings": report_warnings + list(selection["cautions"]),
        "disclaimer": DISCLAIMER,
    }
    report = _json_safe(report)
    paths["report"] = _write_json(output / "pipeline_report.json", report)
    summary_path = output / "summary.txt"
    summary_path.write_text(format_audio_pipeline_summary(report) + "\n", encoding="utf-8")
    paths["summary"] = str(summary_path)
    return AudioPipelineResult(status=status, output_dir=str(output), report=report,
                               submission=submission, test_predictions=test_predictions,
                               valid_predictions=valid_predictions, paths=paths)


# ---------------------------------------------------------------------------
# Summary and CLI
# ---------------------------------------------------------------------------


def format_audio_pipeline_summary(report):
    """Short plain-text summary of a ``pipeline_report.json`` dict."""
    selection = report["selection"]
    primary = selection["primary_metric"]
    lines = [
        f"Audio pipeline (Phase {report['phase']}): {report['status']}",
        f"Source: {report['source']} ({report['source_kind']})",
        f"Files: train {report['files']['train']}, valid {report['files']['valid']}, "
        f"test {report['files']['test']}",
        f"Validation {primary} ranking:",
    ]
    for entry in selection["ranking"]:
        lines.append(f"  {entry['rank']}. {entry['name']} ({entry['family']}): "
                     f"{entry['score']:.4f}")
    reference = selection.get("reference") or {}
    if primary in reference:
        lines.append(f"  majority reference: {float(reference[primary]):.4f}")
    if not report["neural"]["ran"]:
        lines.append(f"  neural model not run: {report['neural']['reason']}")
    lines.append(f"Chosen: {selection['chosen']['name']} - {selection['reason']}")
    final = report.get("final_model") or {}
    if final.get("fit_on"):
        lines.append(f"Final model fitted on: {final['fit_on']}")
    if report.get("submission"):
        sub = report["submission"]
        lines.append(f"Submission: {sub['rows']} rows, columns {sub['columns']}, "
                     f"id source {sub['id_source']}")
    for item in report.get("warnings", []):
        lines.append(f"WARNING: {item}")
    lines.append(report["disclaimer"])
    return "\n".join(lines)


def _csv_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.audio.audio_pipeline",
        description="Phase 7.6 end-to-end audio classification: (7.2 preprocessing) -> "
                    "7.3 features -> 7.4 baselines + optional 7.5 CNN -> model choice on "
                    "valid -> refit -> test predictions -> submission CSV.")
    parser.add_argument("source", help="Raw audio folder or CSV manifest, Phase 7.2 output "
                                       "folder, or Phase 7.3 output folder.")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--sample-submission", default=None,
                        help="Sample submission CSV (column and row order are kept).")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--target-column", default="label",
                        help="Name of the prediction column in the submission.")
    parser.add_argument("--id-source", choices=ID_SOURCES, default="auto")
    parser.add_argument("--label-mapping", default=None,
                        help="JSON object or JSON file mapping predicted labels to output values.")
    parser.add_argument("--metrics", default="macro_f1,accuracy,weighted_f1")
    parser.add_argument("--primary-metric", default=None,
                        help="Competition metric used to choose the model (aliases allowed).")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help=f"Phase 7.4 models from {','.join(SUPPORTED_MODELS)}.")
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--level", choices=LEVELS, default="file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neural", choices=NEURAL_MODES, default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-improvement", type=float, default=0.01)
    parser.add_argument("--refit", choices=REFIT_MODES, default="train_valid")
    parser.add_argument("--valid-size", type=float, default=0.2,
                        help="Valid fraction when Phase 7.2 has to split (raw source only).")
    parser.add_argument("--save-model", action="store_true",
                        help="Also write final_model/ (baseline: joblib file).")
    return parser


def _label_mapping(value):
    if value is None:
        return None
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    mapping = json.loads(text)
    if not isinstance(mapping, dict):
        raise ValueError("--label-mapping must be a JSON object.")
    return mapping


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        neural_config = AudioNeuralConfig(seed=args.seed, device=args.device,
                                          epochs=args.epochs, batch_size=args.batch_size)
        config = AudioPipelineConfig(
            metrics=tuple(_csv_list(args.metrics)), primary_metric=args.primary_metric,
            level=args.level, seed=args.seed, baseline_models=tuple(_csv_list(args.models)),
            class_weight=None if args.class_weight == "none" else args.class_weight,
            neural=args.neural, neural_config=neural_config,
            min_improvement=args.min_improvement, refit=args.refit,
            valid_size=args.valid_size,
            submission=AudioSubmissionConfig(
                id_column=args.id_column, target_column=args.target_column,
                id_source=args.id_source, label_mapping=_label_mapping(args.label_mapping)),
            save_model=args.save_model)
        result = run_audio_pipeline(args.source, args.output, config=config,
                                    sample_submission=args.sample_submission)
    except (ValueError, TypeError, RuntimeError, MemoryError, FileExistsError,
            FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_audio_pipeline_summary(result.report))
    print(f"Output: {result.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
