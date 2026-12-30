"""Phase 6.7 - End-to-end NLP text classification pipeline.

``run_text_pipeline`` chains the Phase 6 pieces in one reproducible run:

    load -> profile -> readiness -> preprocess -> TF-IDF baselines
    -> optional local transformer -> comparison -> recommendation
    -> refit of the recommended model on train + valid
    -> optional submission -> JSON report and text summary

Rules kept from earlier phases:

* Local only. No download, no cloud service, no dependency install. The
  transformer step is optional and is skipped (not failed) when
  ``torch``/``transformers`` are missing.
* Test labels are never used. A target column in the test file is
  dropped by the Phase 6.4 preprocessor and recorded in the report.
* The validation split is used for evaluation and model choice. After that the
  recommended model is fitted again on train + valid for the test predictions
  (``refit="train"`` keeps the train-only model). Scores always describe
  models that did not see the scored rows.
* Original files and DataFrames are not modified; artifacts are written
  to a new run folder and existing files are never overwritten.

Command line (from the repository root)::

    python -m src.nlp.text_pipeline --train train.csv --target label \
        --test test.csv --id-column id --metric macro_f1 \
        --submission-target-column label --output-dir reports/nlp

Validation scores are computed on the provided data only. They are not
a claim about real-world or leaderboard performance.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.media_common.cross_validation import (
    HINT,
    check_folds,
    cross_validate,
    fold_cautions,
    fold_note,
    fold_report,
    use_fold_scores,
)
from src.media_common.selection import REFIT_MODES
from src.nlp.text_baseline import (
    DISCLAIMER,
    PREDICTION_COLUMN,
    SUPPORTED_METRICS as BASE_METRICS,
    SUPPORTED_MODELS as BASELINE_MODELS,
    TextBaselineClassifier,
    TextBaselineConfig,
    _json_safe,
    _prediction_frame,
    run_text_baseline,
    save_text_baseline_artifacts,
)
from src.nlp.text_evaluation import (
    PHASE,
    TextSubmissionConfig,
    build_text_submission,
    evaluate_text_metrics,
    majority_class_reference,
    recommend_text_model,
    resolve_metric_name,
    resolve_metric_names,
    save_text_submission,
)
from src.nlp.text_loader import TextDataset, load_text_dataset
from src.nlp.text_preprocessor import (
    TextCleaningConfig,
    _is_classification_target,
    make_duplicate_groups_keys,
    prepare_text_dataset,
    save_preprocessing_artifacts,
)
from src.nlp.text_profiler import profile_text_dataset
from src.nlp.text_transformer import (
    TextTransformerClassifier,
    TextTransformerConfig,
    TransformerDependencyError,
    check_transformer_dependencies,
    compare_with_baseline,
    run_text_transformer,
    save_text_transformer_artifacts,
)


STATUS_COMPLETED = "COMPLETED"
STATUS_BLOCKED = "BLOCKED"
MIN_TRAIN_ROWS_WARNING = 50


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextPipelineConfig:
    """Options for one end-to-end run. Every option is recorded in the report."""

    target_column: str
    text_columns: tuple | None = None
    id_column: str | None = None
    metrics: tuple = ("macro_f1", "accuracy", "weighted_f1")
    primary_metric: str | None = None
    valid_size: float = 0.2
    folds: int = 0
    seed: int = 42
    cleaning: TextCleaningConfig = field(default_factory=TextCleaningConfig)
    baseline_models: tuple = BASELINE_MODELS
    baseline_options: dict = field(default_factory=dict)
    run_transformer: bool = False
    transformer: TextTransformerConfig | None = None
    min_improvement: float = 0.01
    refit: str = "train_valid"
    submission: TextSubmissionConfig | None = None

    def __post_init__(self):
        if not isinstance(self.target_column, str) or not self.target_column.strip():
            raise ValueError("target_column must be a non-empty string.")
        if self.text_columns is not None:
            columns = (
                (self.text_columns,) if isinstance(self.text_columns, str)
                else tuple(self.text_columns)
            )
            if not columns or not all(isinstance(c, str) and c.strip() for c in columns):
                raise ValueError("text_columns must be None or non-empty strings.")
            object.__setattr__(self, "text_columns", columns)
        if self.id_column is not None and (
            not isinstance(self.id_column, str) or not self.id_column.strip()
        ):
            raise ValueError("id_column must be None or a non-empty string.")
        if self.id_column is not None and (
            self.id_column == self.target_column
            or (self.text_columns and self.id_column in self.text_columns)
        ):
            raise ValueError("id_column must differ from the text and target columns.")
        metrics = tuple(resolve_metric_names(self.metrics))
        object.__setattr__(self, "metrics", metrics)
        primary = (
            metrics[0] if self.primary_metric is None
            else resolve_metric_name(self.primary_metric)
        )
        if primary not in metrics:
            metrics = (primary,) + metrics
            object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "primary_metric", primary)
        if (
            isinstance(self.valid_size, bool)
            or not isinstance(self.valid_size, (int, float))
            or not 0.0 < float(self.valid_size) < 1.0
        ):
            raise ValueError("valid_size must be in (0, 1).")
        object.__setattr__(self, "folds", check_folds(self.folds))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        if not isinstance(self.cleaning, TextCleaningConfig):
            raise TypeError("cleaning must be a TextCleaningConfig.")
        models = (
            (self.baseline_models,) if isinstance(self.baseline_models, str)
            else tuple(self.baseline_models)
        )
        if not models:
            raise ValueError("At least one baseline model is required.")
        unknown = [name for name in models if name not in BASELINE_MODELS]
        if unknown:
            raise ValueError(f"Unknown baseline models {unknown}; use {BASELINE_MODELS}.")
        object.__setattr__(self, "baseline_models", models)
        if not isinstance(self.baseline_options, dict):
            raise TypeError("baseline_options must be a dict.")
        for key in ("model", "seed"):
            if key in self.baseline_options:
                raise ValueError(f"baseline_options must not set '{key}'.")
        TextBaselineConfig(**self.baseline_options)
        if not isinstance(self.run_transformer, bool):
            raise TypeError("run_transformer must be a bool.")
        if self.transformer is not None and not isinstance(
            self.transformer, TextTransformerConfig
        ):
            raise TypeError("transformer must be a TextTransformerConfig or None.")
        if (
            isinstance(self.min_improvement, bool)
            or not isinstance(self.min_improvement, (int, float))
            or self.min_improvement < 0
        ):
            raise ValueError("min_improvement must be a number >= 0.")
        if self.refit not in REFIT_MODES:
            raise ValueError(f"refit must be one of {REFIT_MODES}.")
        if self.submission is not None:
            if not isinstance(self.submission, TextSubmissionConfig):
                raise TypeError("submission must be a TextSubmissionConfig or None.")
            if self.id_column is not None and self.submission.id_column != self.id_column:
                raise ValueError("submission.id_column must equal id_column.")

    def to_dict(self):
        return _json_safe(
            {
                "target_column": self.target_column,
                "text_columns": None if self.text_columns is None else list(self.text_columns),
                "id_column": self.id_column,
                "metrics": list(self.metrics),
                "primary_metric": self.primary_metric,
                "valid_size": self.valid_size,
                "folds": self.folds,
                "seed": self.seed,
                "cleaning": self.cleaning.to_dict(),
                "baseline_models": list(self.baseline_models),
                "baseline_options": dict(self.baseline_options),
                "run_transformer": self.run_transformer,
                "transformer": None if self.transformer is None else self.transformer.to_dict(),
                "min_improvement": self.min_improvement,
                "refit": self.refit,
                "submission": None if self.submission is None else self.submission.to_dict(),
            }
        )

    @classmethod
    def from_competition_spec(cls, spec, **overrides):
        """Build a config from a ``CompetitionSpec`` (metric, target, id, prediction column)."""
        direction = getattr(spec, "metric_direction", None)
        if direction == "minimize":
            raise ValueError(
                "The competition metric is minimized; the text pipeline only supports "
                "metrics where higher is better."
            )
        dataset = getattr(spec, "dataset", None)
        target = getattr(spec, "target_column", None) or getattr(dataset, "target_column", None)
        id_column = getattr(spec, "id_column", None) or getattr(dataset, "id_column", None)
        metric = getattr(spec, "evaluation_metric", None)
        values = {"target_column": target, "id_column": id_column}
        if metric:
            values["metrics"] = (resolve_metric_name(metric),)
        prediction_column = getattr(spec, "prediction_column", None)
        if id_column and prediction_column:
            values["submission"] = TextSubmissionConfig(
                id_column=id_column, target_column=prediction_column
            )
        values.update(overrides)
        return cls(**values)


@dataclass(frozen=True)
class TextPipelineResult:
    status: str
    report: dict
    prepared: object = None
    baseline_results: dict = field(default_factory=dict)
    transformer_results: dict = field(default_factory=dict)
    submission: pd.DataFrame | None = None
    test_predictions: dict = field(default_factory=dict)
    submission_config: TextSubmissionConfig | None = None
    fold_predictions: dict = field(default_factory=dict)
    final_test_predictions: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _step(steps, name, status, **details):
    entry = {"step": name, "status": status}
    entry.update(details)
    steps.append(entry)
    return entry


def _load(source, label, **kwargs):
    if isinstance(source, TextDataset):
        return source
    if isinstance(source, pd.DataFrame):
        raise TypeError(f"{label} must be a file path or a TextDataset.")
    return load_text_dataset(source, **kwargs)


def _readiness(dataset, text_columns, target_column):
    issues = []
    warnings_list = []
    frame = dataset.dataframe
    if not text_columns:
        issues.append({"check": "text_columns", "message": "No text column was found or given."})
    if target_column not in frame.columns:
        issues.append({"check": "target", "message": f"Target '{target_column}' is missing."})
        return issues, warnings_list
    labels = frame[target_column].dropna()
    if labels.empty:
        issues.append({"check": "target", "message": "Target has no labels."})
    elif not _is_classification_target(frame[target_column]):
        issues.append(
            {
                "check": "task_type",
                "message": "Target looks continuous; the text pipeline supports "
                "classification only.",
            }
        )
    elif labels.map(str).nunique() < 2:
        issues.append({"check": "classes", "message": "Target needs at least two classes."})
    if len(frame) < MIN_TRAIN_ROWS_WARNING:
        warnings_list.append(
            f"Only {len(frame)} training rows; validation results will be unstable."
        )
    return issues, warnings_list


def _candidate(name, family, result, target_column, metrics):
    frame = result.valid_predictions
    evaluation = evaluate_text_metrics(
        frame[target_column].tolist(), frame[PREDICTION_COLUMN].tolist(), metrics
    )
    return {
        "name": name,
        "family": family,
        "metrics": evaluation["metrics"],
        "per_class": evaluation["per_class"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "warnings": list(result.report.get("warnings", [])),
        "config": result.report.get("config"),
    }


def _cross_validate(config, prepared, text_columns, metrics, transformer_results, warnings_list):
    """Every model of this run on the same folds; rows with the same text stay in one fold."""
    target = config.target_column
    labelled = pd.concat([prepared.train, prepared.valid])

    def run_fold(held):
        fold = replace(prepared, train=labelled[~held], valid=labelled[held], test=None)
        majority = fold.train[target].map(str).value_counts().index[0]
        label = next(value for value in fold.train[target] if str(value) == majority)
        found = {"majority_class_reference": fold.valid[[target]].assign(**{PREDICTION_COLUMN: label})}
        for model in config.baseline_models:
            found[f"tfidf_{model}"] = run_text_baseline(
                prepared=fold, metrics=metrics, config=TextBaselineConfig(
                    model=model, seed=config.seed, **config.baseline_options)).valid_predictions
        for name in transformer_results:
            try:
                result = run_text_transformer(
                    prepared=fold, metrics=metrics,
                    config=config.transformer or TextTransformerConfig(seed=config.seed))
            except (MemoryError, ValueError, RuntimeError) as error:
                warnings_list.append(f"Transformer failed in a fold ({type(error).__name__}: {error}).")
            else:
                result.classifier.release()
                found[name] = result.valid_predictions
        return found

    return cross_validate(
        labelled[target], [make_duplicate_groups_keys(labelled, text_columns)], config.folds,
        config.seed, run_fold,
        lambda true, predicted: evaluate_text_metrics(true, predicted, config.metrics)["metrics"],
        target_column=target)


def _refit_final_model(config, prepared, text_columns, name, id_column):
    """Fit model ``name`` again on train + valid; returns (test predictions, rows, fit warnings)."""
    labelled = pd.concat([prepared.train, prepared.valid])
    if name.startswith("tfidf_"):
        classifier = TextBaselineClassifier(text_columns, TextBaselineConfig(
            model=name.removeprefix("tfidf_"), seed=config.seed, **config.baseline_options))
    else:
        classifier = TextTransformerClassifier(
            text_columns, config.transformer or TextTransformerConfig(seed=config.seed))
    try:
        classifier.fit(labelled, config.target_column)
        test = prepared.test.drop(columns=[config.target_column], errors="ignore")
        predictions = _prediction_frame(test, classifier.predict(test), id_column)
    finally:
        if hasattr(classifier, "release"):
            classifier.release()
    return predictions, int(len(labelled)), list(classifier.fit_warnings_)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_text_pipeline(train, config, test=None, sample_submission=None):
    """Run the whole NLP flow and return a ``TextPipelineResult``.

    ``train``/``test`` are file paths or ``TextDataset`` objects.
    ``sample_submission`` is a path or DataFrame. A ``BLOCKED`` result is
    returned (not raised) when readiness checks fail; nothing is trained
    in that case.
    """
    if not isinstance(config, TextPipelineConfig):
        raise TypeError("config must be a TextPipelineConfig.")
    steps = []
    warnings_list = []
    report = {
        "phase": PHASE,
        "task": "text_classification_pipeline",
        "created_utc": _now(),
        "status": None,
        "config": config.to_dict(),
        "steps": steps,
        "warnings": warnings_list,
        "leakage_guards": {
            "test_labels_used": False,
            "valid_used_for": "evaluation and model choice only",
            "preprocessing_fit_on": "train",
        },
        "disclaimer": DISCLAIMER,
    }

    # 1. Load
    text_columns = list(config.text_columns) if config.text_columns else None
    dataset = _load(
        train, "train", text_columns=text_columns, target_column=config.target_column
    )
    if text_columns is None:
        text_columns = [c for c in dataset.text_columns if c != config.id_column]
    test_dataset = None
    if test is not None:
        test_dataset = _load(test, "test", text_columns=text_columns or None)
    _step(
        steps, "load", "completed",
        train_path=dataset.source_path,
        train_rows=int(len(dataset.dataframe)),
        test_path=None if test_dataset is None else test_dataset.source_path,
        test_rows=None if test_dataset is None else int(len(test_dataset.dataframe)),
        text_columns=text_columns,
    )

    # 2. Profile (read-only)
    profile = profile_text_dataset(dataset, text_columns=text_columns or None, random_state=config.seed) \
        if text_columns else None
    report["profile"] = profile
    _step(
        steps, "profile", "completed" if profile else "skipped",
        warning_codes=[w.get("code") for w in (profile or {}).get("warnings", []) if isinstance(w, dict)],
    )

    # 3. Readiness
    issues, ready_warnings = _readiness(dataset, text_columns, config.target_column)
    warnings_list.extend(ready_warnings)
    if test_dataset is not None and config.target_column in test_dataset.dataframe.columns:
        warnings_list.append(
            f"Test file has the target column '{config.target_column}'; it is ignored."
        )
    if config.submission is not None:
        if test_dataset is None:
            issues.append({"check": "submission", "message": "Submission needs a test file."})
        elif config.submission.id_column not in test_dataset.dataframe.columns:
            issues.append(
                {
                    "check": "submission",
                    "message": f"ID column '{config.submission.id_column}' is missing from test.",
                }
            )
    report["readiness"] = {
        "status": STATUS_BLOCKED if issues else "READY",
        "issues": issues,
    }
    if issues:
        _step(steps, "readiness", "blocked", issues=issues)
        report["status"] = STATUS_BLOCKED
        return TextPipelineResult(status=STATUS_BLOCKED, report=_json_safe(report))
    _step(steps, "readiness", "completed")

    # 4. Preprocess
    prepared = prepare_text_dataset(
        dataset,
        test_dataset=test_dataset,
        text_columns=text_columns,
        config=config.cleaning,
        valid_size=config.valid_size,
        seed=config.seed,
    )
    report["preprocessing"] = prepared.report
    _step(steps, "preprocess", "completed", rows=prepared.report["rows"])

    id_for_models = config.id_column
    if id_for_models is not None:
        frames = [prepared.train, prepared.valid] + ([prepared.test] if prepared.test is not None else [])
        if any(id_for_models not in frame.columns for frame in frames):
            id_for_models = None
            warnings_list.append(
                f"ID column '{config.id_column}' is not in every split; prediction files "
                "use row positions and the submission takes IDs from the test file."
            )
    run_metrics = [name for name in config.metrics if name in BASE_METRICS] or ["accuracy"]

    # 5. Baselines
    candidates = []
    baseline_results = {}
    test_predictions = {}
    for model in config.baseline_models:
        name = f"tfidf_{model}"
        options = dict(config.baseline_options)
        result = run_text_baseline(
            prepared=prepared,
            config=TextBaselineConfig(model=model, seed=config.seed, **options),
            metrics=run_metrics,
            id_column=id_for_models,
        )
        baseline_results[name] = result
        candidates.append(_candidate(name, "baseline", result, config.target_column, config.metrics))
        if result.test_predictions is not None:
            test_predictions[name] = result.test_predictions
    _step(steps, "baseline", "completed", models=list(baseline_results))

    # 6. Optional transformer
    transformer_results = {}
    transformer_status = {"dependencies": None}
    if not config.run_transformer:
        _step(steps, "transformer", "skipped", reason="run_transformer is false")
    else:
        transformer_config = config.transformer or TextTransformerConfig(seed=config.seed)
        transformer_status["dependencies"] = check_transformer_dependencies()
        name = f"transformer_{transformer_config.model_id}"
        try:
            result = run_text_transformer(
                prepared=prepared,
                config=transformer_config,
                metrics=run_metrics,
                id_column=id_for_models,
            )
        except TransformerDependencyError as error:
            _step(steps, "transformer", "skipped", reason=str(error))
            warnings_list.append("Transformer skipped: optional dependency missing.")
        except (MemoryError, ValueError, FileNotFoundError, RuntimeError) as error:
            _step(steps, "transformer", "failed", reason=f"{type(error).__name__}: {error}")
            warnings_list.append(
                f"Transformer step failed ({type(error).__name__}); baseline results are "
                "still reported."
            )
        else:
            result.classifier.release()
            transformer_results[name] = result
            candidates.append(
                _candidate(name, "transformer", result, config.target_column, config.metrics)
            )
            if result.test_predictions is not None:
                test_predictions[name] = result.test_predictions
            _step(steps, "transformer", "completed", models=[name])
    report["transformer_status"] = transformer_status

    # 7. Comparison
    reference = majority_class_reference(
        prepared.train[config.target_column], prepared.valid[config.target_column], config.metrics
    )
    comparisons = []
    if transformer_results:
        best_baseline = max(
            (c for c in candidates if c["family"] == "baseline"),
            key=lambda c: c["metrics"][config.primary_metric],
        )
        for name, result in transformer_results.items():
            comparisons.append(
                compare_with_baseline(
                    baseline_results[best_baseline["name"]].report, result.report
                )
            )
    valid_rows = int(len(prepared.valid))
    validated = None
    if config.folds:
        validated = _cross_validate(config, prepared, text_columns, run_metrics,
                                    transformer_results, warnings_list)
        candidates = use_fold_scores(candidates, validated)
        for candidate in candidates:
            frame = validated["predictions"][candidate["name"]]
            evaluation = evaluate_text_metrics(
                frame[config.target_column].tolist(), frame[PREDICTION_COLUMN].tolist(), config.metrics)
            candidate.update(per_class=evaluation["per_class"],
                             confusion_matrix=evaluation["confusion_matrix"])
        reference = {**reference, "metrics": validated["scores"][reference["name"]]["metrics"]}
        valid_rows = len(validated["predictions"][reference["name"]])
        report["cross_validation"] = fold_report(validated)
        warnings_list.extend(validated["warnings"])
        _step(steps, "cross_validation", "completed", folds=config.folds)
    report["candidates"] = candidates
    report["majority_reference"] = reference
    report["baseline_vs_transformer"] = comparisons
    _step(steps, "comparison", "completed", candidates=[c["name"] for c in candidates])

    # 8. Recommendation
    recommendation = recommend_text_model(
        candidates,
        config.primary_metric,
        min_improvement=config.min_improvement,
        reference=reference,
        valid_rows=valid_rows,
    )
    if validated:
        recommendation["selection_split"] = "out_of_fold"
        recommendation["cautions"] += fold_cautions(
            validated, recommendation["ranking"], config.primary_metric)
    report["recommendation"] = recommendation
    _step(steps, "recommendation", "completed", recommended=recommendation["recommended"]["name"])

    # 9. Final model: the recommended one, fitted again on every labelled row
    chosen = recommendation["recommended"]["name"]
    final_predictions = None
    if prepared.test is None:
        _step(steps, "refit_final_model", "skipped", reason="no test data")
    else:
        final_predictions = test_predictions[chosen]
        final = {"model": chosen, "refit": config.refit, "fit_on": "train",
                 "fit_rows": int(len(prepared.train)),
                 "validation_metrics_refer_to": (
                     "models fitted on the other folds (before refit)" if validated
                     else "the model fitted on train only (before refit)")}
        if config.refit == "train":
            _step(steps, "refit_final_model", "skipped", reason="refit is 'train'")
        else:
            try:
                predictions, rows, notes = _refit_final_model(
                    config, prepared, text_columns, chosen, id_for_models)
            except (MemoryError, ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as error:
                reason = f"{type(error).__name__}: {error}"
                _step(steps, "refit_final_model", "failed", reason=reason)
                warnings_list.append(
                    f"The refit on train + valid failed ({reason}); the test predictions come "
                    "from the model fitted on train only.")
            else:
                changed = (predictions[PREDICTION_COLUMN].map(str).to_numpy()
                           != final_predictions[PREDICTION_COLUMN].map(str).to_numpy())
                final.update(fit_on="train + valid", fit_rows=rows,
                             changed_test_predictions=int(changed.sum()))
                warnings_list.extend(f"Refit: {note}" for note in notes)
                final_predictions = predictions
                report["leakage_guards"]["valid_used_for"] = (
                    "evaluation and model choice, then the refit of the chosen model")
                _step(steps, "refit_final_model", "completed", model=chosen, rows=rows)
        report["final_model"] = final

    # 10. Submission
    submission = None
    if config.submission is None:
        _step(steps, "submission", "skipped", reason="no submission configuration")
    elif prepared.test is None:
        _step(steps, "submission", "skipped", reason="no test data")
    else:
        sample = sample_submission
        if sample is not None and not isinstance(sample, pd.DataFrame):
            sample = pd.read_csv(sample, encoding="utf-8-sig")
        submission, submission_report = build_text_submission(
            prepared.test, final_predictions, config.submission, sample_submission=sample
        )
        submission_report["model"] = chosen
        report["submission"] = submission_report
        _step(steps, "submission", "completed", model=chosen, rows=int(len(submission)))

    report["status"] = STATUS_COMPLETED
    return TextPipelineResult(
        status=STATUS_COMPLETED,
        report=_json_safe(report),
        prepared=prepared,
        baseline_results=baseline_results,
        transformer_results=transformer_results,
        submission=submission,
        test_predictions=test_predictions,
        submission_config=config.submission if submission is not None else None,
        fold_predictions=validated["predictions"] if validated else {},
        final_test_predictions=final_predictions,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def format_text_pipeline_summary(report):
    """Short plain-text summary of a pipeline report."""
    lines = [
        f"=== NLP PIPELINE (Phase {report.get('phase')}) ===",
        f"Status          : {report.get('status')}",
    ]
    config = report.get("config") or {}
    lines.append(f"Target          : {config.get('target_column')}")
    lines.append(f"Primary metric  : {config.get('primary_metric')}")
    for step in report.get("steps", []):
        extra = step.get("reason") or ""
        lines.append(f"  - {step['step']:<17}{step['status']}" + (f" ({extra})" if extra else ""))
    readiness = report.get("readiness") or {}
    for issue in readiness.get("issues", []):
        lines.append(f"BLOCKED {issue['check']}: {issue['message']}")
    primary = config.get("primary_metric")
    if report.get("candidates"):
        lines.append("Validation results:")
        reference = report.get("majority_reference") or {}
        if reference:
            lines.append(
                f"  {'majority_class_reference':<32}{primary}={reference['metrics'].get(primary, 0):.4f}"
            )
        for candidate in report["candidates"]:
            lines.append(
                f"  {candidate['name']:<32}{primary}={candidate['metrics'][primary]:.4f}"
                + fold_note(report, candidate["name"], primary)
            )
        if not report.get("cross_validation"):
            lines.append(f"  {HINT}")
    recommendation = report.get("recommendation")
    if recommendation:
        lines.append(f"Recommended     : {recommendation['recommended']['name']}")
        lines.append(f"Reason          : {recommendation['reason']}")
        for caution in recommendation.get("cautions", []):
            lines.append(f"Caution         : {caution}")
    final = report.get("final_model")
    if final:
        lines.append(f"Final model     : fitted on {final['fit_on']} ({final['fit_rows']} rows)")
    submission = report.get("submission")
    if submission:
        lines.append(
            f"Submission      : {submission['rows']} rows, columns {submission['columns']}"
        )
    for warning in report.get("warnings", []):
        lines.append(f"Warning         : {warning}")
    lines.append(f"Note            : {report.get('disclaimer')}")
    return "\n".join(lines)


def save_text_pipeline_artifacts(result, output_dir, run_name=None):
    """Write everything to a new run folder; refuses to reuse an existing one."""
    if not isinstance(result, TextPipelineResult):
        raise TypeError("result must be a TextPipelineResult.")
    if run_name is None:
        run_name = "nlp_pipeline_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / run_name
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    paths = {"run_dir": str(run_dir)}
    if result.prepared is not None:
        paths["preprocessing"] = save_preprocessing_artifacts(
            result.prepared, run_dir / "preprocessing"
        )
    for name, item in result.baseline_results.items():
        paths[name] = save_text_baseline_artifacts(item, run_dir / "models" / name)
    for name, item in result.transformer_results.items():
        paths[name] = save_text_transformer_artifacts(item, run_dir / "models" / name)
    if result.fold_predictions:
        folder = run_dir / "fold_predictions"
        folder.mkdir()
        for name, frame in result.fold_predictions.items():
            frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
        paths["fold_predictions"] = str(folder)
    if result.final_test_predictions is not None:
        path = run_dir / "test_predictions.csv"
        result.final_test_predictions.to_csv(path, encoding="utf-8")
        paths["test_predictions"] = str(path)
    if result.submission is not None:
        paths["submission"] = save_text_submission(
            result.submission, run_dir / "submission.csv", result.submission_config
        )
    report_path = run_dir / "pipeline_report.json"
    report = dict(result.report)
    report["artifacts"] = paths
    report_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    summary_path = run_dir / "summary.txt"
    summary_path.write_text(format_text_pipeline_summary(result.report) + "\n", encoding="utf-8")
    paths["report"] = str(report_path)
    paths["summary"] = str(summary_path)
    return paths


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_argument_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.nlp.text_pipeline",
        description="Local end-to-end NLP text classification pipeline (Phase 6.7).",
    )
    parser.add_argument("--train", required=True, help="Training file (CSV/XLSX/Parquet).")
    parser.add_argument("--target", required=True, help="Target (label) column.")
    parser.add_argument("--test", help="Test file without labels (optional).")
    parser.add_argument("--text-columns", nargs="+", help="Text columns (default: auto).")
    parser.add_argument("--id-column", help="ID column for prediction files and submission.")
    parser.add_argument("--metric", nargs="+", default=["macro_f1", "accuracy", "weighted_f1"],
                        help="Metrics; the first is the primary metric.")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=0,
                        help="Score every model with this many folds over all labelled files "
                             "instead of one split (e.g. 5; takes that many times the training).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-models", nargs="+", default=list(BASELINE_MODELS),
                        choices=list(BASELINE_MODELS))
    parser.add_argument("--transformer", action="store_true",
                        help="Also train a local transformer (needs torch; no downloads).")
    parser.add_argument("--transformer-model", default="scratch_tiny",
                        choices=["scratch_tiny", "local_pretrained"])
    parser.add_argument("--transformer-path", help="Local model folder for local_pretrained.")
    parser.add_argument("--transformer-epochs", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-improvement", type=float, default=0.01)
    parser.add_argument("--refit", choices=REFIT_MODES, default="train_valid",
                        help="Rows for the final model that predicts the test file.")
    parser.add_argument("--submission-target-column",
                        help="Target column name in the submission file (enables submission).")
    parser.add_argument("--submission-id-column", help="ID column name in the submission file.")
    parser.add_argument("--sample-submission", help="Sample submission CSV for column order and IDs.")
    parser.add_argument("--output-dir", default="reports/nlp")
    return parser


def main(argv=None):
    args = build_argument_parser().parse_args(argv)
    submission = None
    if args.submission_target_column:
        if not args.id_column:
            print("--submission-target-column needs --id-column.", file=sys.stderr)
            return 2
        submission = TextSubmissionConfig(
            id_column=args.id_column,
            target_column=args.submission_target_column,
            output_id_column=args.submission_id_column,
        )
    transformer = None
    if args.transformer:
        transformer = TextTransformerConfig(
            model_id=args.transformer_model,
            model_path=args.transformer_path,
            epochs=args.transformer_epochs,
            device=args.device,
            seed=args.seed,
        )
    config = TextPipelineConfig(
        target_column=args.target,
        text_columns=args.text_columns,
        id_column=args.id_column,
        metrics=tuple(args.metric),
        valid_size=args.valid_size,
        folds=args.folds,
        seed=args.seed,
        baseline_models=tuple(args.baseline_models),
        run_transformer=args.transformer,
        transformer=transformer,
        min_improvement=args.min_improvement,
        refit=args.refit,
        submission=submission,
    )
    result = run_text_pipeline(
        args.train, config, test=args.test, sample_submission=args.sample_submission
    )
    paths = save_text_pipeline_artifacts(result, args.output_dir)
    print(format_text_pipeline_summary(result.report))
    print(f"Report          : {paths['report']}")
    if "submission" in paths:
        print(f"Submission file : {paths['submission']}")
    return 0 if result.status == STATUS_COMPLETED else 1


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.nlp.text_pipeline", main))
