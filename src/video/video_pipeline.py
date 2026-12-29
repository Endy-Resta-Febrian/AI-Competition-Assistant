"""Phase 8.6 - End-to-end video classification pipeline and submission.

One call (or one CLI command) goes from data to a submission file:

1. Source detection: a raw video folder / CSV manifest (runs Phase 8.2
   frame extraction first), a Phase 8.2 output folder
   (``frames_manifest.csv``; runs Phase 8.3 clip features), or a Phase 8.3
   output folder (``features.csv``; used as is).
2. Phase 8.4 classical baselines (majority reference + selected models,
   train-median imputation, feature groups).
3. Phase 8.5 temporal model (``temporal="auto"``: only when PyTorch can
   be imported and the 8.3 sequences exist; ``"on"``: required;
   ``"off"``: skipped). Every model sees the same train/valid/test rows.
4. Model selection on the VALIDATION split with the Stage 7.6 rule
   (``select_model``): highest primary metric; the temporal model
   must beat the best baseline by ``min_improvement``, otherwise the
   simpler baseline is chosen; cautions when the choice does not beat the
   majority reference or valid is small.
5. Refit of the chosen model (``refit="train_valid"`` default, or
   ``"train"``), clip-level test predictions with test labels blanked.
6. Test videos that could not be used (quarantined in 8.2, failed in
   8.3) get the most frequent TRAIN label (``missing_test="majority"``,
   recorded and flagged) or stop the run (``"error"``), so the submission
   keeps one row per test video.
7. Submission CSV (Stage 7.6 submission code: id from file name, stem,
   relative path or row; optional sample submission order; label
   mapping; validation and read-back), evaluation outputs (all metrics,
   per-class report, confusion matrix, top confusions, misclassified
   clips), ``pipeline_report.json`` and ``summary.txt``.

Everything is written to a NEW or empty output folder; inputs are only
read. Validation scores describe the provided data only. They are not a
claim about real-world or leaderboard performance.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.media_common.baseline import (
    DEFAULT_MODELS,
    PREDICTION_COLUMN,
    REFERENCE_MODEL,
    SUPPORTED_METRICS,
    SUPPORTED_MODELS,
    FeatureClassifier,
    FeatureClassifierConfig,
    _distribution,
    _json_safe,
    _predict_frame,
    _split_frames,
    _text,
    evaluate_predictions,
    save_baseline_artifacts,
)
from src.media_common.cross_validation import (
    HINT,
    check_folds,
    cross_validate,
    fold_cautions,
    fold_note,
    fold_report,
    fold_split,
    use_fold_scores,
)
from src.media_common.neural import _PrecomputedScores
from src.media_common.selection import (
    METRIC_ALIASES,
    REFIT_MODES,
    _check_output,
    _confusion_frame,
    _per_class_frame,
    _resolve_metric_list,
    _Steps,
    _top_confusions,
    _write_csv,
    _write_json,
    resolve_metric,
    select_model,
)
from src.media_common.submission import (
    ID_SOURCES,
    SubmissionConfig,
    build_submission,
    file_ids,
    read_sample_submission,
    save_submission,
)
from src.video.video_baseline import (
    FEATURE_GROUPS,
    impute_with_train_median,
    load_video_feature_table,
    run_video_baselines,
    select_feature_groups,
)
from src.video.video_features import VideoFeatureConfig, extract_video_features
from src.video.video_preprocessor import VideoFrameConfig, prepare_video_frames
from src.video.video_temporal import (
    VideoTemporalClassifier,
    VideoTemporalConfig,
    VideoTemporalDependencyError,
    _clip_groups,
    compare_with_video_baseline,
    load_sequence_inputs,
    run_video_temporal,
    save_video_temporal_artifacts,
    torch_available,
)

PHASE = "8.6"
TEMPORAL_MODES = ("auto", "on", "off")
MISSING_TEST_MODES = ("majority", "error")
SOURCE_KINDS = ("raw", "frames", "features")
STATUS_COMPLETED = "COMPLETED"
STATUS_NO_TEST = "COMPLETED_NO_TEST_SPLIT"
VideoSubmissionConfig = SubmissionConfig
resolve_video_metric = resolve_metric
DISCLAIMER = (
    "Model choice and metrics use the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard performance."
)
BASELINE_MODEL_FILE = "baseline_model.joblib"
FINAL_METADATA_FILE = "final_model.json"

__all__ = [
    "DISCLAIMER", "METRIC_ALIASES", "MISSING_TEST_MODES", "TEMPORAL_MODES",
    "VideoPipelineConfig", "VideoPipelineResult", "VideoSubmissionConfig",
    "detect_video_source", "format_video_pipeline_summary",
    "load_video_pipeline_model", "resolve_video_metric",
    "run_video_pipeline", "select_video_model", "build_parser", "main",
]


def select_video_model(candidates, primary_metric, min_improvement=0.01,
                       reference=None, valid_rows=None, min_valid_rows=30):
    """Stage 7.6 selection rule; ``family`` is ``baseline`` or ``neural``
    (the 8.5 temporal model counts as ``neural``)."""
    selection = select_model(candidates, primary_metric,
                             min_improvement=min_improvement,
                             reference=reference, valid_rows=valid_rows,
                             min_valid_rows=min_valid_rows)
    selection = dict(selection)
    selection["phase"] = PHASE
    selection["cautions"] = [c.replace("validation files", "validation clips")
                             for c in selection["cautions"]]
    return selection


@dataclass(frozen=True)
class VideoPipelineConfig:
    """Pipeline options. Every option is recorded in ``pipeline_report.json``."""

    metrics: tuple = ("macro_f1", "accuracy", "weighted_f1")
    primary_metric: str | None = None
    seed: int = 42
    baseline_models: tuple = DEFAULT_MODELS
    class_weight: str | None = None
    feature_groups: tuple | None = None
    temporal: str = "auto"
    temporal_config: VideoTemporalConfig | None = None
    min_improvement: float = 0.01
    refit: str = "train_valid"
    valid_size: float = 0.2
    folds: int = 0
    frame_config: VideoFrameConfig | None = None
    feature_config: VideoFeatureConfig | None = None
    missing_test: str = "majority"
    submission: SubmissionConfig = field(
        default_factory=SubmissionConfig)
    save_model: bool = False

    def __post_init__(self):
        object.__setattr__(self, "metrics", tuple(
            _resolve_metric_list(self.metrics, self.primary_metric)))
        object.__setattr__(self, "primary_metric", self.metrics[0])
        object.__setattr__(self, "folds", check_folds(self.folds))
        if isinstance(self.seed, bool) or not isinstance(
                self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        models = self.baseline_models
        if isinstance(models, str):
            models = [m.strip() for m in models.split(",") if m.strip()]
        models = tuple(dict.fromkeys(models))
        unknown = [m for m in models if m not in SUPPORTED_MODELS]
        if unknown:
            raise ValueError(f"Unknown baseline models {unknown}; use "
                             f"{SUPPORTED_MODELS}.")
        if not [m for m in models if m != REFERENCE_MODEL] \
                and self.temporal == "off":
            raise ValueError("Select at least one baseline model besides "
                             "'majority' or enable the temporal model.")
        object.__setattr__(self, "baseline_models", models)
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if self.feature_groups is not None:
            groups = self.feature_groups
            if isinstance(groups, str):
                groups = [g.strip() for g in groups.split(",") if g.strip()]
            groups = tuple(dict.fromkeys(groups))
            if not groups or any(g not in FEATURE_GROUPS for g in groups):
                raise ValueError(f"feature_groups must be a subset of "
                                 f"{FEATURE_GROUPS}.")
            object.__setattr__(self, "feature_groups", groups)
        if self.temporal not in TEMPORAL_MODES:
            raise ValueError(f"temporal must be one of {TEMPORAL_MODES}.")
        if self.temporal_config is not None and not isinstance(
                self.temporal_config, VideoTemporalConfig):
            raise TypeError("temporal_config must be a VideoTemporalConfig.")
        if (isinstance(self.min_improvement, bool)
                or not isinstance(self.min_improvement, (int, float))
                or not np.isfinite(self.min_improvement)
                or self.min_improvement < 0):
            raise ValueError("min_improvement must be a finite number >= 0.")
        if self.refit not in REFIT_MODES:
            raise ValueError(f"refit must be one of {REFIT_MODES}.")
        if (isinstance(self.valid_size, bool)
                or not isinstance(self.valid_size, (int, float))
                or not 0 < self.valid_size < 1):
            raise ValueError("valid_size must be in (0, 1).")
        if self.frame_config is not None and not isinstance(
                self.frame_config, VideoFrameConfig):
            raise TypeError("frame_config must be a VideoFrameConfig.")
        if self.feature_config is not None and not isinstance(
                self.feature_config, VideoFeatureConfig):
            raise TypeError("feature_config must be a VideoFeatureConfig.")
        if self.missing_test not in MISSING_TEST_MODES:
            raise ValueError(f"missing_test must be one of {MISSING_TEST_MODES}.")
        if not isinstance(self.submission, SubmissionConfig):
            raise TypeError("submission must be a VideoSubmissionConfig.")
        if not isinstance(self.save_model, bool):
            raise TypeError("save_model must be a bool.")

    @property
    def resolved_temporal_config(self):
        if self.temporal_config is not None:
            return self.temporal_config
        return VideoTemporalConfig(seed=int(self.seed))

    def to_dict(self):
        def conf(value):
            if value is None:
                return None
            data = value.to_dict() if hasattr(value, "to_dict") else value
            return data

        return _json_safe({
            "metrics": list(self.metrics),
            "primary_metric": self.primary_metric,
            "seed": int(self.seed),
            "baseline_models": list(self.baseline_models),
            "class_weight": self.class_weight,
            "feature_groups": (list(self.feature_groups)
                               if self.feature_groups else None),
            "temporal": self.temporal,
            "temporal_config": self.resolved_temporal_config.to_dict(),
            "min_improvement": float(self.min_improvement),
            "refit": self.refit,
            "valid_size": float(self.valid_size),
            "folds": self.folds,
            "frame_config": conf(self.frame_config),
            "feature_config": conf(self.feature_config),
            "missing_test": self.missing_test,
            "submission": self.submission.to_dict(),
            "save_model": self.save_model,
        })


@dataclass
class VideoPipelineResult:
    status: str
    output_dir: str
    report: dict
    submission: pd.DataFrame | None
    test_predictions: pd.DataFrame | None
    valid_predictions: pd.DataFrame
    paths: dict = field(default_factory=dict)


def detect_video_source(source):
    """``features`` (8.3 output), ``frames`` (8.2 output) or ``raw``."""
    path = Path(source)
    if path.is_dir():
        if (path / "features.csv").is_file() and \
                (path / "feature_names.json").is_file():
            return "features"
        if (path / "frames_manifest.csv").is_file() and \
                (path / "frames_state.json").is_file():
            return "frames"
        return "raw"
    if path.is_file() and path.suffix.lower() == ".csv":
        return "raw"
    raise FileNotFoundError(
        f"Source not found (folder or .csv manifest expected): {path}")


def _missing_test_clips(frames_dir, features_dir, used_rows):
    """Test clips of the 8.2/8.3 run that have no feature row."""
    missing = []
    seen = set(used_rows)
    if frames_dir is not None:
        quarantine = Path(frames_dir) / "quarantine_manifest.csv"
        if quarantine.is_file():
            table = pd.read_csv(quarantine, dtype=str, keep_default_na=False)
            for record in table.to_dict(orient="records"):
                if record.get("split", "").strip().lower() == "test" and \
                        record["row"] not in seen:
                    missing.append({"row": record["row"],
                                    "relative_path": record.get("relative_path", ""),
                                    "reason": "quarantined in Phase 8.2: "
                                              + record.get("reasons", "")})
                    seen.add(record["row"])
    failures = Path(features_dir) / "failures.csv"
    if failures.is_file():
        table = pd.read_csv(failures, dtype=str, keep_default_na=False)
        manifest = None
        if frames_dir is not None and \
                (Path(frames_dir) / "frames_manifest.csv").is_file():
            manifest = pd.read_csv(Path(frames_dir) / "frames_manifest.csv",
                                   dtype=str, keep_default_na=False)
        for record in table.to_dict(orient="records"):
            if record.get("split", "").strip().lower() != "test" or \
                    record["row"] in seen:
                continue
            relative = ""
            if manifest is not None:
                match = manifest[manifest["row"] == record["row"]]
                if not match.empty:
                    relative = match.iloc[0]["relative_path"]
            missing.append({"row": record["row"], "relative_path": relative,
                            "reason": "failed in Phase 8.3: "
                                      + record.get("error", "")})
            seen.add(record["row"])
    return missing


def _split_report(train, valid):
    """Whether whole groups (for example persons) were kept on one side."""
    parts = [_clip_groups(part) for part in (train, valid)]
    if None in parts:
        return {"grouped": False}
    shared = set(parts[0]) & set(parts[1])
    return {"grouped": not shared, "train_groups": len(set(parts[0])),
            "valid_groups": len(set(parts[1])), "groups_in_both": len(shared)}


def _fit_final_baseline(chosen_result, train, valid, feature_names, refit):
    if refit == "train":
        return chosen_result.classifier, int(len(train))
    config = FeatureClassifierConfig.from_dict(chosen_result.report["config"])
    combined = pd.concat([train, valid])
    classifier = FeatureClassifier(feature_names, config)
    classifier.fit(combined, "label")
    return classifier, int(len(combined))


def _fit_final_temporal(data, frames, config):
    sequences = [data.sequences[i] for i in frames.index]
    classifier = VideoTemporalClassifier(config)
    classifier.fit(sequences, frames["label"].map(_text).tolist(),
                   frames["row"].map(_text).tolist(),
                   groups=_clip_groups(frames))
    return classifier, int(len(frames))


def load_video_pipeline_model(model_dir, device="cpu"):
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
        from src.video.video_temporal import load_video_temporal_classifier

        return load_video_temporal_classifier(folder / "temporal",
                                              device=device), metadata
    import joblib

    return joblib.load(folder / BASELINE_MODEL_FILE), metadata


def run_video_pipeline(source, output_dir, config=None, sample_submission=None,
                       loader_kwargs=None):
    """Run the full Stage 8 pipeline and write every artifact to ``output_dir``.

    ``source``: raw video folder / CSV manifest (``loader_kwargs`` such as
    ``path_column``, ``label_column``, ``split_column``, ``video_root``
    are passed to Phase 8.2), Phase 8.2 output folder, or Phase 8.3
    output folder. ``sample_submission``: DataFrame or CSV path.
    """
    config = config or VideoPipelineConfig()
    if not isinstance(config, VideoPipelineConfig):
        raise TypeError("config must be a VideoPipelineConfig.")
    source_kind = detect_video_source(source)
    if isinstance(sample_submission, (str, Path)):
        sample_submission = read_sample_submission(
            sample_submission, separator=config.submission.separator,
            encoding=config.submission.encoding)
    output = _check_output(output_dir)
    if config.temporal == "on" and not torch_available():
        raise VideoTemporalDependencyError(
            "temporal='on' needs PyTorch in this environment; use "
            "temporal='auto' or 'off'.")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    steps = _Steps()
    paths = {}
    report_warnings = []

    # 1. data stages -----------------------------------------------------
    frames_dir = None
    features_dir = Path(source)
    if source_kind == "raw":
        frames_dir = output / "frames"
        prepared = steps.run(
            "frames_8_2", prepare_video_frames, source, frames_dir,
            config=config.frame_config, valid_size=config.valid_size,
            seed=int(config.seed), **(loader_kwargs or {}))
        report_warnings += [f"Phase 8.2: {w}"
                            for w in prepared.warnings]
    else:
        steps.skip("frames_8_2", f"source is a Phase "
                   f"{'8.2' if source_kind == 'frames' else '8.3'} output")
    if source_kind in ("raw", "frames"):
        frames_dir = frames_dir or Path(source)
        features_dir = output / "features"
        steps.run("features_8_3", extract_video_features, frames_dir,
                  features_dir, config=config.feature_config)
    else:
        steps.skip("features_8_3", "source is a Phase 8.3 output")
    table, all_names, feature_state = load_video_feature_table(features_dir)
    if source_kind == "features":
        recorded = feature_state.get("frames_dir")
        if recorded and Path(recorded).is_dir():
            frames_dir = Path(recorded)
        else:
            report_warnings.append(
                "Phase 8.2 folder of these features was not found; test "
                "clips quarantined there cannot be listed.")
    table = table.reset_index(drop=True)
    for column in ("label", "split", "row"):
        if column not in table.columns:
            raise ValueError(f"features.csv needs a '{column}' column.")
    train, valid, test = _split_frames(table, "split")
    if train.empty or valid.empty:
        raise ValueError("Train and valid clips are both required.")
    failures = (feature_state.get("counts") or {}).get("failures")
    if failures:
        report_warnings.append(f"Phase 8.3 could not process {failures} clip(s).")
    if not test.empty:
        seen = (set(train["sha256"].map(_text)) | set(valid["sha256"].map(_text))) - {""}
        shared = seen & set(test["sha256"].map(_text))
        if shared:
            report_warnings.append(
                f"{len(shared)} test clip(s) are byte-identical (sha256) to a "
                "train/valid clip.")

    # 2. Phase 8.4 baselines -------------------------------------------------
    metrics = list(config.metrics)
    primary = config.primary_metric
    models = [m for m in config.baseline_models if m != REFERENCE_MODEL]
    run = steps.run(
        "baseline_8_4", run_video_baselines, table, all_names,
        feature_state=feature_state, models=models or [REFERENCE_MODEL],
        metrics=metrics, primary_metric=primary, seed=int(config.seed),
        class_weight=config.class_weight, include_reference=True,
        feature_groups=config.feature_groups)
    baseline_results, baseline_comparison = run.results, run.comparison
    paths["baseline"] = save_baseline_artifacts(
        baseline_results, baseline_comparison, output / "baseline")
    _write_json(output / "baseline" / "video_baseline_summary.json", run.summary)
    selected = select_feature_groups(all_names, config.feature_groups)
    filled, feature_names, imputation = impute_with_train_median(table, selected)
    for item in baseline_comparison.get("skipped_models", []):
        report_warnings.append(f"Baseline {item['model']} skipped: {item['reason']}")
    reference = next((r for r in baseline_results
                      if r.report["model"] == REFERENCE_MODEL), None)
    candidates, sources = [], []
    for result in baseline_results:
        if result.report["model"] == REFERENCE_MODEL:
            continue
        candidates.append({"name": result.report["model"], "family": "baseline",
                           "metrics": result.report["validation"]["metrics"]})
        sources.append(result)

    # 3. Phase 8.5 temporal ---------------------------------------------------
    temporal_result = None
    temporal_data = None
    temporal_status = {"mode": config.temporal, "ran": False, "reason": None}
    has_sequences = ("sequence_path" in table.columns
                     and (table["sequence_path"].map(_text).str.strip() != "").all())
    if config.temporal == "off":
        steps.skip("temporal_8_5", "temporal='off'")
        temporal_status["reason"] = "disabled"
    elif not torch_available():
        steps.skip("temporal_8_5", "PyTorch is not installed (temporal='auto')")
        temporal_status["reason"] = "PyTorch is not installed"
    elif not has_sequences:
        if config.temporal == "on":
            raise ValueError("temporal='on' needs the Phase 8.3 sequences "
                             "(run 8.3 without --no-sequences).")
        steps.skip("temporal_8_5", "Phase 8.3 sequences are missing")
        temporal_status["reason"] = "Phase 8.3 sequences are missing"
    else:
        temporal_config = config.resolved_temporal_config
        try:
            temporal_data = steps.run(
                "sequence_inputs_8_5", load_sequence_inputs, features_dir,
                use_embeddings=temporal_config.use_embeddings)
            temporal_result = steps.run(
                "temporal_8_5", run_video_temporal, temporal_data,
                temporal_config, metrics=metrics)
        except (RuntimeError, MemoryError, ValueError, FileNotFoundError) as exc:
            if config.temporal == "on":
                raise
            temporal_status["reason"] = f"failed: {type(exc).__name__}: {exc}"
            report_warnings.append(
                f"Temporal model skipped ({temporal_status['reason']}).")
            temporal_result = None
        if temporal_result is not None:
            temporal_status.update(ran=True, reason=None)
            ranked = [e["index"] for e in baseline_comparison["ranking"]
                      if not e["is_reference"]]
            best = baseline_results[ranked[0]].report if ranked else None
            comparison = (compare_with_video_baseline(best, temporal_result.report)
                          if best is not None else None)
            paths["temporal"] = save_video_temporal_artifacts(
                temporal_result, output / "temporal", comparison=comparison)
            candidates.append({"name": temporal_result.report["model"],
                               "family": "neural",
                               "metrics": temporal_result.report["validation"]["metrics"]})
            sources.append(temporal_result)
    if not candidates:
        raise ValueError("No candidate model besides the majority reference "
                         "was evaluated.")

    # 4. selection -----------------------------------------------------------
    valid_clips = int(sources[0].report["rows"]["valid"])
    reference_metrics = reference.report["validation"]["metrics"] if reference else None
    validated = None
    if config.folds:
        labelled = pd.concat([train, valid])

        def run_fold(held):
            results = run_video_baselines(
                fold_split(table, labelled.index, held), all_names,
                feature_state=feature_state, models=models or [REFERENCE_MODEL],
                metrics=metrics, primary_metric=primary, seed=int(config.seed),
                class_weight=config.class_weight, include_reference=True,
                feature_groups=config.feature_groups).results
            found = {r.report["model"]: r.valid_predictions for r in results}
            if temporal_result is not None:
                fold_data = replace(temporal_data, table=fold_split(
                    temporal_data.table, labelled.index, held))
                try:
                    found[temporal_result.report["model"]] = run_video_temporal(
                        fold_data, config.resolved_temporal_config,
                        metrics=metrics).valid_predictions
                except (RuntimeError, MemoryError, ValueError) as exc:
                    if config.temporal == "on":
                        raise
                    report_warnings.append("Temporal model failed in a fold "
                                           f"({type(exc).__name__}: {exc}).")
            return found

        links = [labelled["row"].map(_text)] + [
            labelled[c].map(_text) for c in ("group", "sha256") if c in labelled.columns]
        validated = steps.run(
            "cross_validation", cross_validate, labelled["label"].map(_text), links,
            config.folds, int(config.seed), run_fold,
            lambda true, predicted: evaluate_predictions(
                true, predicted, metrics=metrics)["metrics"])
        report_warnings += validated["warnings"]
        sources = [s for s, c in zip(sources, candidates)
                   if c["name"] in validated["scores"]]
        candidates = use_fold_scores(candidates, validated)
        reference_metrics = validated["scores"][REFERENCE_MODEL]["metrics"]
        valid_clips = len(validated["predictions"][REFERENCE_MODEL])
    selection = steps.run(
        "select_model", select_video_model, candidates, primary,
        min_improvement=config.min_improvement, reference=reference_metrics,
        valid_rows=valid_clips)
    if validated:
        selection["selection_split"] = "out_of_fold"
        selection["cautions"] += fold_cautions(validated, selection["ranking"], primary)
    chosen = sources[selection["chosen"]["index"]]
    chosen_family = selection["chosen"]["family"]
    chosen_name = selection["chosen"]["name"]

    # 5. evaluation of the chosen model (valid, or every fold) ---------------
    valid_predictions = (validated["predictions"][chosen_name] if validated
                         else chosen.valid_predictions).copy()
    labels = list(chosen.report["validation"]["confusion_matrix"]["labels"])
    full = evaluate_predictions(
        valid_predictions["label"], valid_predictions[PREDICTION_COLUMN],
        metrics=SUPPORTED_METRICS, labels=labels)
    errors = valid_predictions[~valid_predictions["correct"].astype(bool)]
    evaluation = {
        "phase": PHASE, "model": chosen_name, "family": chosen_family,
        "split": "out_of_fold" if validated else "valid",
        "fitted_on": "the other folds" if validated else "train",
        "primary_metric": {"name": primary, "value": full["metrics"][primary]},
        "metrics": full["metrics"], "per_class": full["per_class"],
        "confusion_matrix": full["confusion_matrix"],
        "top_confusions": [
            {"true": c["true"], "predicted": c["predicted"], "clips": c["files"]}
            for c in _top_confusions(valid_predictions, "label")],
        "misclassified": int(len(errors)), "rows": int(len(valid_predictions)),
        "reference_metrics": reference_metrics,
        "disclaimer": DISCLAIMER,
    }
    paths["evaluation"] = _write_json(output / "evaluation.json", evaluation)
    paths["confusion_matrix"] = _write_csv(output / "confusion_matrix.csv",
                                           _confusion_frame(full))
    paths["per_class"] = _write_csv(output / "per_class_metrics.csv",
                                    _per_class_frame(full))
    paths["valid_predictions"] = _write_csv(output / "valid_predictions.csv",
                                            valid_predictions)
    paths["valid_errors"] = _write_csv(output / "valid_errors.csv", errors)

    # 6. refit + test predictions + submission ------------------------------
    status = STATUS_NO_TEST
    submission = None
    test_predictions = None
    submission_report = None
    fallback = []
    final = {"model": chosen_name, "family": chosen_family, "refit": config.refit}
    missing = _missing_test_clips(frames_dir, features_dir,
                                  table["row"].map(_text).tolist())
    if test.empty and not missing:
        steps.skip("refit_final_model", "no test split")
        steps.skip("submission", "no test split")
        report_warnings.append("No test clips (split == 'test'); no submission "
                               "was written.")
    else:
        if missing and config.missing_test == "error":
            raise ValueError(
                f"{len(missing)} test clip(s) have no features (e.g. "
                f"{missing[0]['relative_path']}: {missing[0]['reason']}); use "
                "missing_test='majority' or fix the files.")
        blanked = int((test["label"].map(_text).str.strip() != "").sum())
        test_input = filled.loc[test.index].copy()
        test_input["label"] = ""
        if blanked:
            report_warnings.append(f"Test rows had {blanked} non-empty label(s); "
                                   "they were blanked and not used.")
        train_f, valid_f = filled.loc[train.index], filled.loc[valid.index]
        if chosen_family == "baseline":
            classifier, fit_rows = steps.run(
                "refit_final_model", _fit_final_baseline, chosen, train_f,
                valid_f, feature_names, config.refit)
            final_classes = list(classifier.classes_)
            if not test_input.empty:
                test_predictions = _predict_frame(classifier, test_input,
                                                  "file", "row")
            if config.save_model:
                import joblib

                folder = output / "final_model"
                folder.mkdir(parents=True, exist_ok=False)
                joblib.dump(classifier, folder / BASELINE_MODEL_FILE)
                _write_json(folder / FINAL_METADATA_FILE, {
                    "phase": PHASE, "family": "baseline", "model": chosen_name,
                    "refit": config.refit, "classes": final_classes,
                    "feature_names": list(feature_names),
                    "imputation": imputation,
                    "features_config_id": feature_state.get("config_id"),
                    "warning": "joblib/pickle file: load only if you created it."})
                paths["final_model"] = str(folder)
        else:
            frames = (train if config.refit == "train"
                      else pd.concat([train, valid]))
            classifier, fit_rows = steps.run(
                "refit_final_model", _fit_final_temporal, temporal_data, frames,
                config.resolved_temporal_config)
            try:
                final_classes = list(classifier.classes_)
                if not test_input.empty:
                    seqs = [temporal_data.sequences[i] for i in test_input.index]
                    adapter = _PrecomputedScores(final_classes,
                                                 classifier.predict_proba(seqs))
                    test_predictions = _predict_frame(adapter, test_input,
                                                      "file", "row")
                if config.save_model:
                    folder = output / "final_model"
                    folder.mkdir(parents=True, exist_ok=False)
                    classifier.save(folder / "temporal")
                    _write_json(folder / FINAL_METADATA_FILE, {
                        "phase": PHASE, "family": "neural", "model": chosen_name,
                        "refit": config.refit, "classes": final_classes,
                        "features_config_id": feature_state.get("config_id")})
                    paths["final_model"] = str(folder)
                final["temporal_training"] = classifier.training_
            finally:
                classifier.release()
        if test_predictions is None:
            test_predictions = pd.DataFrame(
                columns=["row", "segments", "relative_path", PREDICTION_COLUMN])
        test_predictions["fallback"] = False
        if missing:
            majority = train["label"].map(_text).value_counts()
            majority = sorted(majority[majority == majority.max()].index)[0]
            fallback = [dict(item, prediction=majority) for item in missing]
            extra = pd.DataFrame([{"row": item["row"], "segments": 0,
                                   "relative_path": item["relative_path"],
                                   PREDICTION_COLUMN: majority, "fallback": True}
                                  for item in missing])
            test_predictions = pd.concat([test_predictions, extra],
                                         ignore_index=True)
            report_warnings.append(
                f"{len(missing)} test clip(s) had no features; they got the most "
                f"frequent train label '{majority}' (column fallback=True).")
        final.update({
            "fit_on": "train + valid" if config.refit == "train_valid" else "train",
            "fit_rows": fit_rows, "classes": final_classes,
            "validation_metrics_refer_to": (
                "models fitted on the other folds (before refit)" if validated
                else "the model fitted on train only (before refit)"),
            "test_labels_used": False,
        })
        submission, submission_report = steps.run(
            "submission", build_submission,
            test_predictions.drop(columns=["fallback"]), config.submission,
            sample_submission=sample_submission)
        submission_report = dict(submission_report, phase=PHASE,
                                 fallback_rows=len(fallback))
        test_predictions.insert(0, "submission_id", file_ids(
            test_predictions, submission_report["id_source"]))
        paths["test_predictions"] = _write_csv(output / "test_predictions.csv",
                                               test_predictions)
        paths["submission"] = save_submission(
            submission, output / "submission.csv", config.submission)
        paths["submission_report"] = _write_json(
            output / "submission_report.json", submission_report)
        status = STATUS_COMPLETED

    # 7. report ----------------------------------------------------------------
    report = {
        "phase": PHASE,
        "task": "video_classification_pipeline",
        "status": status,
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started, 3),
        "source": str(source),
        "source_kind": source_kind,
        "frames_dir": None if frames_dir is None else str(frames_dir),
        "features_dir": str(features_dir),
        "features": {"phase": feature_state.get("phase"),
                     "config_id": feature_state.get("config_id"),
                     "n_features": len(feature_names),
                     "backbone": (feature_state.get("backbone") or {}).get("name"),
                     "imputation": imputation},
        "config": config.to_dict(),
        "clips": {"train": int(len(train)), "valid": int(len(valid)),
                  "test": int(len(test)), "test_without_features": len(missing)},
        "split": _split_report(train, valid),
        "label_distribution": {"train": _distribution(train["label"]),
                               "valid": _distribution(valid["label"])},
        "steps": steps.items,
        "baseline_ranking": baseline_comparison["ranking"],
        "temporal": temporal_status,
        "selection": selection,
        "cross_validation": fold_report(validated) if validated else None,
        "evaluation": {"model": chosen_name, "metrics": full["metrics"],
                       "misclassified": evaluation["misclassified"],
                       "rows": evaluation["rows"]},
        "final_model": final,
        "test": None if test_predictions is None else {
            "clips": int(len(test_predictions)),
            "fallback_clips": fallback,
            "prediction_distribution": _distribution(
                test_predictions[PREDICTION_COLUMN]),
            "labels_used": False,
        },
        "submission": submission_report,
        "leakage_guards": {
            "frame_statistics_fit_on": "train (Phase 8.2)",
            "imputation_fit_on": "train",
            "models_fit_on": "train",
            "model_selection_on": ("out-of-fold predictions" if validated
                                   else "valid"),
            "final_fit_on": final.get("fit_on"),
            "test_labels_used": False,
        },
        "warnings": report_warnings + list(selection["cautions"]),
        "disclaimer": DISCLAIMER,
    }
    report = _json_safe(report)
    paths["report"] = _write_json(output / "pipeline_report.json", report)
    summary_path = output / "summary.txt"
    summary_path.write_text(format_video_pipeline_summary(report) + "\n",
                            encoding="utf-8")
    paths["summary"] = str(summary_path)
    return VideoPipelineResult(status=status, output_dir=str(output),
                               report=report, submission=submission,
                               test_predictions=test_predictions,
                               valid_predictions=valid_predictions, paths=paths)


def format_video_pipeline_summary(report):
    selection = report["selection"]
    primary = selection["primary_metric"]
    clips = report["clips"]
    lines = [
        f"Video pipeline (Phase {report['phase']}): {report['status']}",
        f"Source: {report['source']} ({report['source_kind']})",
        f"Clips: train {clips['train']}, valid {clips['valid']}, test "
        f"{clips['test']} (+{clips['test_without_features']} without features)",
        "Train/valid split: " + (
            f"by group ({report['split']['train_groups']} train, "
            f"{report['split']['valid_groups']} valid groups)"
            if report["split"]["grouped"] else "not separated by group"),
        f"Validation {primary} ranking:",
    ]
    for entry in selection["ranking"]:
        lines.append(f"  {entry['rank']}. {entry['name']} ({entry['family']}): "
                     f"{entry['score']:.4f}{fold_note(report, entry['name'], primary)}")
    if not report.get("cross_validation"):
        lines.append(f"  {HINT}")
    reference = selection.get("reference") or {}
    if primary in reference:
        lines.append(f"  majority reference: {float(reference[primary]):.4f}")
    if not report["temporal"]["ran"]:
        lines.append(f"  temporal model not run: {report['temporal']['reason']}")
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


def _label_mapping(value):
    if value is None:
        return None
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    mapping = json.loads(text)
    if not isinstance(mapping, dict):
        raise ValueError("--label-mapping must be a JSON object.")
    return mapping


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.video.video_pipeline",
        description="Phase 8.6 end-to-end video classification: (8.2 frames) -> "
                    "8.3 clip features -> 8.4 baselines + optional 8.5 temporal "
                    "model -> model choice on valid -> refit -> test "
                    "predictions -> submission CSV.")
    parser.add_argument("source", help="Raw video folder or CSV manifest, Phase "
                                       "8.2 output folder, or Phase 8.3 output folder.")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--target-column", default="label",
                        help="Name of the prediction column in the submission.")
    parser.add_argument("--id-source", choices=ID_SOURCES, default="auto")
    parser.add_argument("--label-mapping", default=None,
                        help="JSON object or JSON file mapping labels to output values.")
    parser.add_argument("--metrics", default="macro_f1,accuracy,weighted_f1")
    parser.add_argument("--primary-metric", default=None,
                        help="Competition metric used to choose the model.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--class-weight", choices=("none", "balanced"),
                        default="none")
    parser.add_argument("--feature-groups", default=None,
                        help=f"Comma list from {','.join(FEATURE_GROUPS)}.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temporal", choices=TEMPORAL_MODES, default="auto")
    parser.add_argument("--temporal-model", choices=("gru", "tcn"), default="gru")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-improvement", type=float, default=0.01)
    parser.add_argument("--refit", choices=REFIT_MODES, default="train_valid")
    parser.add_argument("--missing-test", choices=MISSING_TEST_MODES,
                        default="majority")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=0,
                        help="Score every model with this many folds over all labelled files "
                             "instead of one split (e.g. 5; takes that many times the training).")
    # raw source (Phase 8.2) options
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--video-root", default=None)
    parser.add_argument("--group-column", default=None,
                        help="CSV manifest column (e.g. subject) whose clips "
                             "must stay in one split.")
    parser.add_argument("--group-from-folder", action="store_true",
                        help="Raw folder class/subject/clip: keep every "
                             "subject folder in one split.")
    parser.add_argument("--num-frames", default="auto")
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--decoder", default="auto")
    # Phase 8.3 options
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--backbone-weights", default=None)
    parser.add_argument("--save-model", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        num_frames = args.num_frames
        if num_frames != "auto":
            num_frames = int(num_frames)
        frame_config = VideoFrameConfig(num_frames=num_frames,
                                        frame_size=args.frame_size,
                                        decoder=args.decoder)
        feature_config = VideoFeatureConfig(
            backbone=args.backbone, backbone_weights=args.backbone_weights,
            device=args.device)
        config = VideoPipelineConfig(
            metrics=tuple(_csv_list(args.metrics)),
            primary_metric=args.primary_metric, seed=args.seed,
            baseline_models=tuple(_csv_list(args.models)),
            class_weight=None if args.class_weight == "none" else args.class_weight,
            feature_groups=(tuple(_csv_list(args.feature_groups))
                            if args.feature_groups else None),
            temporal=args.temporal,
            temporal_config=VideoTemporalConfig(
                model=args.temporal_model, seed=args.seed, epochs=args.epochs,
                device=args.device),
            min_improvement=args.min_improvement, refit=args.refit,
            valid_size=args.valid_size, folds=args.folds, frame_config=frame_config,
            feature_config=feature_config, missing_test=args.missing_test,
            submission=SubmissionConfig(
                id_column=args.id_column, target_column=args.target_column,
                id_source=args.id_source,
                label_mapping=_label_mapping(args.label_mapping)),
            save_model=args.save_model)
        grouping = {"group_column": args.group_column,
                    "group_from_folder": args.group_from_folder}
        if any(grouping.values()) and detect_video_source(args.source) != "raw":
            raise ValueError("Group options need raw videos: the split of a "
                             "Phase 8.2/8.3 folder is already fixed.")
        loader_kwargs = grouping
        if Path(args.source).is_file():
            loader_kwargs |= {"path_column": args.path_column,
                             "label_column": args.label_column,
                             "split_column": args.split_column,
                             "video_root": args.video_root}
        result = run_video_pipeline(args.source, args.output, config=config,
                                    sample_submission=args.sample_submission,
                                    loader_kwargs=loader_kwargs)
    except (ValueError, TypeError, RuntimeError, MemoryError, FileExistsError,
            FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_video_pipeline_summary(result.report))
    print(f"Output: {result.output_dir}")
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.video.video_pipeline", main))
