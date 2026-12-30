"""End-to-end multimodal pipeline (Stage 9, Phase 9.6).

One entry point goes from data to a submission file:

1. Source detection (``detect_multimodal_source``): a CSV manifest or a
   per-sample folder (runs Phase 9.2, then 9.3), a Phase 9.2 output
   folder (runs 9.3), or a Phase 9.3 feature folder (used as is).
2. Phase 9.4 classical fusion baselines (early and late fusion,
   ablations, missing-modality checks).
3. Phase 9.5 neural fusion: ``neural="auto"`` (only when PyTorch is
   installed), ``"on"`` (required) or ``"off"``.
4. Strategy selection on VALID with the Stage 7.6 rule
   (``select_model``): highest primary metric; the neural model
   must beat the best classical strategy by ``min_improvement``,
   otherwise the simpler strategy wins; cautions against the majority
   reference and small valid sets.
5. Evaluation of the chosen strategy on VALID: all metrics, per-class
   report, confusion matrix, top confusions, misclassified samples,
   per-modality scores (single-modality models, ablations, blanking),
   and an error analysis per combination of available modalities.
6. Refit of the chosen strategy on TRAIN + VALID (``refit="train"`` keeps
   the models fitted on TRAIN only), test predictions, and a submission file written with
   the Stage 7.6 submission code (same layout as Stage 7/8: id from the
   sample id, its stem, or the row; sample-submission order; label
   mapping; validation and read-back).

Every artifact goes to a NEW or empty folder; inputs are only read.
``route_multimodal_dataset`` is a read-only helper that says which stage
pipeline fits a dataset (used by the agent tools).
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.media_common.baseline import evaluate_predictions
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
from src.media_common.selection import (
    REFIT_MODES,
    _confusion_frame,
    _per_class_frame,
    resolve_metric,
    select_model,
)
from src.media_common.submission import (
    ID_SOURCES,
    SubmissionConfig,
    build_submission,
    read_sample_submission,
    save_submission,
)
from src.multimodal.multimodal_features import (
    MultimodalFeatureConfig,
    extract_multimodal_features,
    load_multimodal_features,
)
from src.multimodal.multimodal_fusion import (
    MultimodalFusionConfig,
    modality_presence,
    run_multimodal_fusion,
)
from src.multimodal.multimodal_loader import load_multimodal_dataset
from src.multimodal.multimodal_neural import (
    NeuralFusionConfig,
    run_neural_fusion,
    torch_available,
)
from src.multimodal.multimodal_preprocessor import (
    MultimodalPreprocessingConfig,
    prepare_multimodal_dataset,
)

PHASE = "9.6"
NEURAL_MODES = ("auto", "on", "off")
MISSING_TEST_MODES = ("majority", "error")
SOURCE_KINDS = ("raw", "prepared", "features")
STATUS_COMPLETED = "COMPLETED"
STATUS_NO_TEST = "COMPLETED_NO_TEST_SPLIT"
DISCLAIMER = (
    "Validation metrics describe models fitted on TRAIN only (before the "
    "refit) and the "
    "strategy is chosen on the same VALID split. They are not a claim "
    "about real-world or leaderboard performance."
)
SINGLE_MODALITY_PIPELINES = {
    "image": "Stage 5 vision pipeline (src.vision)",
    "text": "Stage 6 NLP pipeline (src.nlp.text_pipeline)",
    "audio": "Stage 7 audio pipeline (python -m src.audio.audio_pipeline)",
    "video": "Stage 8 video pipeline (python -m src.video.video_pipeline)",
    "tabular": "Stage 4 tabular workflow (/regression or /competition)",
}


class MultimodalPipelineError(ValueError):
    """Raised when the multimodal pipeline cannot run."""


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, data):
    Path(path).write_text(json.dumps(_json_safe(data), indent=2,
                                     ensure_ascii=False, default=str),
                          encoding="utf-8")
    return str(path)


def _write_csv(path, frame):
    frame.to_csv(path, index=False, lineterminator="\n")
    return str(path)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultimodalPipelineConfig:
    """Pipeline options. Every option is recorded in the report."""

    primary_metric: str = "macro_f1"
    metrics: tuple = ("accuracy", "macro_f1", "weighted_f1")
    neural: str = "auto"
    min_improvement: float = 0.01
    missing_test: str = "majority"
    fusion_models: tuple = ("logistic_regression", "lightgbm")
    neural_fusions: tuple = ("concat", "gated", "attention")
    device: str = "auto"
    epochs: int = 60
    seed: int = 42
    image_size: int = 64
    video_num_frames: int = 8
    audio_sample_rate: int = 16000
    audio_seconds: float = 1.0
    folds: int = 0
    refit: str = "train_valid"
    submission_id_column: str = "id"
    submission_target_column: str = "label"
    id_source: str = "auto"
    label_mapping: dict | None = None

    def __post_init__(self):
        try:
            primary = resolve_metric(self.primary_metric)
            metrics = [resolve_metric(m) for m in self.metrics]
        except ValueError as exc:
            raise MultimodalPipelineError(str(exc)) from exc
        object.__setattr__(self, "primary_metric", primary)
        object.__setattr__(self, "metrics", tuple(dict.fromkeys(
            [primary] + metrics)))
        try:
            object.__setattr__(self, "folds", check_folds(self.folds))
        except ValueError as exc:
            raise MultimodalPipelineError(str(exc)) from exc
        if self.neural not in NEURAL_MODES:
            raise MultimodalPipelineError(
                f"neural must be one of {NEURAL_MODES}.")
        if self.refit not in REFIT_MODES:
            raise MultimodalPipelineError(
                f"refit must be one of {REFIT_MODES}.")
        if self.missing_test not in MISSING_TEST_MODES:
            raise MultimodalPipelineError(
                f"missing_test must be one of {MISSING_TEST_MODES}.")
        if (isinstance(self.min_improvement, bool)
                or not isinstance(self.min_improvement, (int, float))
                or not np.isfinite(self.min_improvement)
                or self.min_improvement < 0):
            raise MultimodalPipelineError("min_improvement must be >= 0.")
        if self.id_source not in ID_SOURCES:
            raise MultimodalPipelineError(
                f"id_source must be one of {ID_SOURCES}.")
        object.__setattr__(self, "fusion_models", tuple(self.fusion_models))
        object.__setattr__(self, "neural_fusions", tuple(self.neural_fusions))
        try:
            self.fusion_config()
            self.neural_config()
            self.submission_config()
            self.preprocessing_config()
        except (ValueError, TypeError) as exc:
            raise MultimodalPipelineError(str(exc)) from exc

    def fusion_config(self):
        return MultimodalFusionConfig(
            models=self.fusion_models, metrics=self.metrics,
            primary_metric=self.primary_metric, seed=self.seed)

    def neural_config(self):
        return NeuralFusionConfig(fusions=self.neural_fusions,
                                  device=self.device, epochs=self.epochs,
                                  seed=self.seed)

    def preprocessing_config(self):
        from src.audio.audio_preprocessor import AudioPreprocessingConfig

        return MultimodalPreprocessingConfig(
            image_size=self.image_size, video_num_frames=self.video_num_frames,
            seed=self.seed,
            audio_config=AudioPreprocessingConfig(
                target_sample_rate=self.audio_sample_rate,
                length_mode="fixed",
                target_duration_seconds=self.audio_seconds))

    def submission_config(self):
        return SubmissionConfig(
            id_column=self.submission_id_column,
            target_column=self.submission_target_column,
            id_source=self.id_source, label_mapping=self.label_mapping)

    def to_dict(self):
        data = asdict(self)
        for key in ("metrics", "fusion_models", "neural_fusions"):
            data[key] = list(data[key])
        return data


@dataclass
class MultimodalPipelineResult:
    output_dir: str
    status: str
    report: dict
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    submission: pd.DataFrame | None
    paths: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Source detection and routing (read-only)
# ---------------------------------------------------------------------------

def detect_multimodal_source(source):
    """Return ``raw``, ``prepared`` (Phase 9.2) or ``features`` (9.3)."""
    path = Path(source)
    if path.is_dir():
        if (path / "features.csv").is_file() and (
                path / "feature_manifest.json").is_file():
            return "features"
        if (path / "samples.csv").is_file() and (
                path / "preprocess_state.json").is_file():
            return "prepared"
        return "raw"
    if path.is_file() and path.suffix.lower() in (".csv", ".tsv", ".txt"):
        return "raw"
    raise MultimodalPipelineError(
        f"Source must be a CSV manifest or a folder: {path}")


def route_multimodal_dataset(source, **loader_kwargs):
    """Read-only: modalities found and which pipeline fits the dataset."""
    kind = detect_multimodal_source(source)
    if kind == "features":
        _table, manifest, state = load_multimodal_features(source)
        modalities = sorted({e["modality"] for e in manifest} - {"mask"})
        summary = {"rows": state.get("rows"),
                   "rows_by_split": state.get("rows_by_split")}
    elif kind == "prepared":
        state = json.loads((Path(source) / "preprocess_state.json")
                           .read_text(encoding="utf-8"))
        modalities = sorted({info.get("modality") for info in
                             state["state"]["columns"].values()} - {None})
        summary = {"rows": state["counts"]["kept"],
                   "rows_by_split": state["counts"]["kept_by_split"]}
    else:
        dataset = load_multimodal_dataset(source, **loader_kwargs)
        modalities = list(dataset.modalities)
        frame = dataset.dataframe
        summary = {
            "rows": int(len(frame)),
            "id_column": dataset.id_column,
            "label_column": dataset.label_column,
            "split_column": dataset.split_column,
            "columns": {m: dataset.columns_for(m) for m in modalities},
            "labels": (sorted(frame[dataset.label_column].dropna()
                              .astype(str).unique().tolist())[:50]
                       if dataset.label_column else []),
            "issues": list(dataset.issues)[:20],
        }
    file_modalities = [m for m in modalities if m != "av"]
    if len(file_modalities) >= 2:
        recommendation = ("Stage 9 multimodal pipeline "
                          "(python -m src.multimodal.multimodal_pipeline)")
    elif len(file_modalities) == 1:
        recommendation = SINGLE_MODALITY_PIPELINES.get(
            file_modalities[0], "single-modality pipeline")
    else:
        recommendation = "No supported modality found."
    return _json_safe({"source": str(source), "source_kind": kind,
                       "modalities": modalities,
                       "multimodal": len(file_modalities) >= 2,
                       "recommended_pipeline": recommendation, **summary})


# ---------------------------------------------------------------------------
# Selection and evaluation helpers
# ---------------------------------------------------------------------------

def presence_combinations(table, manifest):
    """Per row, the ``+``-joined list of available modalities."""
    presence = modality_presence(table, manifest)
    names = [m for m in presence if m != "av"]
    combos = []
    for row in range(len(table)):
        present = [m for m in names if presence[m][row]]
        combos.append("+".join(present) if present else "none")
    return combos


def missing_combination_errors(frame, metrics=("accuracy", "macro_f1")):
    """Metrics per combination of available modalities (VALID rows)."""
    rows = []
    labels = sorted(set(frame["label"].astype(str))
                    | set(frame["prediction"].astype(str)))
    for combo, part in frame.groupby("available_modalities", sort=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evaluation = evaluate_predictions(
                part["label"].tolist(), part["prediction"].tolist(), metrics,
                labels=labels)
        rows.append({"available_modalities": combo, "rows": len(part),
                     "errors": int((part["label"] != part["prediction"])
                                   .sum()),
                     **evaluation["metrics"]})
    return pd.DataFrame(rows).sort_values(
        ["rows", "available_modalities"], ascending=[False, True],
        kind="stable").reset_index(drop=True)


def per_modality_scores(fusion_results, metric):
    """One row per modality from the Phase 9.4 diagnostics."""
    table = fusion_results.set_index("experiment")[metric]
    modalities = sorted({name.split(":", 1)[1] for name in table.index
                         if name.startswith(("only_model:", "only:",
                                              "drop:", "missing:"))})
    early = [n for n in table.index if n.startswith("early:")]
    reference = float(table[early[0]]) if early else None
    rows = []
    for modality in modalities:
        def get(prefix):
            key = f"{prefix}:{modality}"
            return float(table[key]) if key in table.index else None

        drop = get("drop")
        rows.append({
            "modality": modality,
            f"single_model_{metric}": get("only_model"),
            f"early_only_{metric}": get("only"),
            f"early_without_{metric}": drop,
            "drop_delta": (None if drop is None or reference is None
                           else reference - drop),
            f"blanked_on_valid_{metric}": get("missing"),
        })
    return pd.DataFrame(rows)


def _cross_validate(config, features_dir, table, late_and_early, best_fusion):
    """Fold scores of the fusion strategies (and the best neural fusion) from the feature table.

    The text vocabulary and scaling of Phase 9.3 were fitted, without labels, on the
    original train rows; everything that learns from labels is fitted again per fold.
    """
    split = table["split"].fillna("").astype(str).str.lower()
    labelled = table[split.isin(["train", "valid", "val", "validation", "dev"])]
    links = ([labelled["group_id"].fillna("").astype(str)]
             if "group_id" in labelled.columns else [])
    fusion_config = replace(config.fusion_config(), ablation=False, missing_robustness=False)

    def run_fold(held):
        with tempfile.TemporaryDirectory() as folder:
            features = Path(folder) / "features"
            features.mkdir()
            for name in ("feature_manifest.json", "feature_state.json"):
                shutil.copy(Path(features_dir) / name, features / name)
            part = fold_split(table, labelled.index, held)
            part = part[part["split"] != "unused"]
            part.to_csv(features / "features.csv", index=False, encoding="utf-8")
            fusion = run_multimodal_fusion(features, Path(folder) / "fusion", fusion_config)
            classes = fusion.report["classes"]
            truth = part.loc[part["split"] == "valid", ["sample_id", "label"]].astype(str)
            found = {name: truth.assign(prediction=[
                         classes[i] for i in fusion.probabilities[name]["valid"].argmax(1)])
                     for name in ["majority", *late_and_early] if name in fusion.probabilities}
            if best_fusion:
                neural = run_neural_fusion(
                    features, Path(folder) / "neural",
                    replace(config.neural_config(), fusions=(best_fusion,),
                            missing_robustness=False),
                    metrics=config.metrics, primary_metric=config.primary_metric)
                found[f"neural:{best_fusion}"] = neural.valid_predictions[
                    ["sample_id", "label", "prediction"]]
            return found

    return cross_validate(
        labelled["label"], links, config.folds, config.seed, run_fold,
        lambda true, predicted: evaluate_predictions(
            true, predicted, config.metrics)["metrics"])


def _refit_final_model(config, features_dir, table, chosen, model_dir):
    """Fit strategy ``chosen`` again on TRAIN + VALID and predict TEST.

    The fusion code needs VALID rows to report on, so copies of the VALID rows
    stay in that split; their scores are optimistic and are thrown away with
    the temporary folder. Returns (test frame, number of fitted rows).
    """
    split = table["split"].fillna("").astype(str).str.lower()
    held = split.isin(["valid", "val", "validation", "dev"])
    copies = table[held].copy()
    copies["split"] = "valid"
    copies["sample_id"] = "__refit_copy_" + copies["sample_id"].astype(str)
    part = table.copy()
    part.loc[held, "split"] = "train"
    with tempfile.TemporaryDirectory() as folder:
        features = Path(folder) / "features"
        features.mkdir()
        for name in ("feature_manifest.json", "feature_state.json"):
            shutil.copy(Path(features_dir) / name, features / name)
        pd.concat([part, copies]).to_csv(features / "features.csv", index=False,
                                         encoding="utf-8")
        if chosen.startswith("neural:"):
            fusion = chosen.split(":", 1)[1]
            result = run_neural_fusion(
                features, Path(folder) / "neural",
                replace(config.neural_config(), fusions=(fusion,),
                        missing_robustness=False),
                metrics=config.metrics, primary_metric=config.primary_metric)
            frame = result.test_predictions.copy()
            shutil.copytree(Path(folder) / "neural" / "models" / fusion, model_dir)
        else:
            fusion_config = config.fusion_config()
            models = ((chosen.split(":", 1)[1],) if chosen.startswith("early:")
                      else fusion_config.models[:1])
            result = run_multimodal_fusion(
                features, Path(folder) / "fusion",
                replace(fusion_config, models=models, ablation=False,
                        missing_robustness=False))
            if chosen not in result.probabilities:
                raise MultimodalPipelineError(f"{chosen} could not be refitted.")
            classes = list(result.report["classes"])
            probs = result.probabilities[chosen]["test"]
            frame = pd.DataFrame({
                "sample_id": table.loc[(split == "test"), "sample_id"].astype(str).to_numpy(),
                "prediction": [classes[i] for i in probs.argmax(1)]})
            for index, label in enumerate(classes):
                frame[f"prob_{label}"] = probs[:, index]
    return frame, int((part["split"].fillna("").astype(str).str.lower() == "train").sum())


def _top_confusions(frame, limit=10):
    errors = frame[frame["label"] != frame["prediction"]]
    if errors.empty:
        return []
    counts = errors.groupby(["label", "prediction"]).size().sort_values(
        ascending=False, kind="mergesort").head(limit)
    return [{"true": str(t), "predicted": str(p), "samples": int(n)}
            for (t, p), n in counts.items()]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_multimodal_pipeline(source, output_dir, config=None,
                            sample_submission=None, **loader_kwargs):
    """Run the full Stage 9 pipeline; see the module docstring."""
    started = time.perf_counter()
    if config is None:
        config = MultimodalPipelineConfig()
    if not isinstance(config, MultimodalPipelineConfig):
        raise TypeError("config must be a MultimodalPipelineConfig.")
    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is a file: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}. "
                              "Choose a new folder; nothing is overwritten.")
    kind = detect_multimodal_source(source)
    source_path = Path(source).resolve()
    if kind != "raw" and loader_kwargs:
        raise MultimodalPipelineError(
            "Loader options are only used with a raw CSV/folder source.")
    if kind == "raw" and source_path.is_dir() and (
            output == source_path or output.is_relative_to(source_path)):
        raise MultimodalPipelineError(
            "output_dir must be outside the dataset folder.")
    if kind != "raw" and (output == source_path
                          or output.is_relative_to(source_path)):
        raise MultimodalPipelineError(
            "output_dir must be outside the input folder (read-only).")
    use_neural = config.neural == "on" or (
        config.neural == "auto" and torch_available())
    if config.neural == "on" and not torch_available():
        from src.multimodal.multimodal_neural import _import_torch

        _import_torch()            # raises the dependency error, no output
    sample = None
    if sample_submission is not None:
        sample = (sample_submission if isinstance(sample_submission,
                                                  pd.DataFrame)
                  else read_sample_submission(sample_submission))

    output.mkdir(parents=True, exist_ok=True)
    steps, run_warnings = [], []

    def step(name, function, *args, **kwargs):
        t0 = time.perf_counter()
        value = function(*args, **kwargs)
        steps.append({"step": name,
                      "seconds": round(time.perf_counter() - t0, 3)})
        return value

    expected_test_ids = None
    if kind == "raw":
        prepared = step("prepare_9_2", prepare_multimodal_dataset, source,
                        output / "prepared", config.preprocessing_config(),
                        **loader_kwargs)
        manifest = prepared.split_manifest
        expected_test_ids = manifest.loc[manifest["split"] == "test",
                                         "sample_id"].astype(str).tolist()
        features_dir = output / "features"
        step("features_9_3", extract_multimodal_features,
             prepared.output_dir, features_dir,
             MultimodalFeatureConfig(seed=config.seed))
    elif kind == "prepared":
        split_manifest = source_path / "split_manifest.csv"
        if split_manifest.is_file():
            manifest = pd.read_csv(split_manifest, dtype=str)
            expected_test_ids = manifest.loc[manifest["split"] == "test",
                                             "sample_id"].tolist()
        features_dir = output / "features"
        step("features_9_3", extract_multimodal_features, source_path,
             features_dir, MultimodalFeatureConfig(seed=config.seed))
    else:
        features_dir = source_path

    table, feature_manifest, _fstate = load_multimodal_features(features_dir)
    fusion = step("fusion_9_4", run_multimodal_fusion, features_dir,
                  output / "fusion", config.fusion_config())
    run_warnings += [f"9.4:{w}" for w in fusion.warnings]
    neural = None
    if use_neural:
        neural = step("neural_9_5", run_neural_fusion, features_dir,
                      output / "neural", config.neural_config(),
                      baseline_dir=output / "fusion",
                      metrics=config.metrics,
                      primary_metric=config.primary_metric)
        run_warnings += [f"9.5:{w}" for w in neural.warnings]
    elif config.neural == "auto":
        run_warnings.append("neural_skipped:pytorch_not_installed")

    # -- strategy selection on VALID ------------------------------------
    metric = config.primary_metric
    results = fusion.results
    reference = results[results["experiment"] == "majority"].iloc[0]
    candidates = []
    for _, row in results[results["kind"].isin(["early", "late"])].iterrows():
        candidates.append({"name": row["experiment"], "family": "baseline",
                           "metrics": {m: float(row[m])
                                       for m in config.metrics}})
    if neural is not None:
        best = neural.results[neural.results["experiment"]
                              == f"neural:{neural.report['best_fusion']}"]
        row = best.iloc[0]
        candidates.append({"name": row["experiment"], "family": "neural",
                           "metrics": {m: float(row[m])
                                       for m in config.metrics}})
    valid_rows = int(fusion.report["rows"]["valid"])
    reference_metrics = {m: float(reference[m]) for m in config.metrics}
    validated = None
    if config.folds:
        validated = step(
            "cross_validation", _cross_validate, config, features_dir, table,
            [c["name"] for c in candidates if c["family"] == "baseline"],
            neural.report["best_fusion"] if neural is not None else None)
        run_warnings += [f"folds:{w}" for w in validated["warnings"]]
        candidates = use_fold_scores(candidates, validated)
        reference_metrics = validated["scores"]["majority"]["metrics"]
        valid_rows = len(validated["predictions"]["majority"])
    selection = select_model(
        candidates, metric, min_improvement=config.min_improvement,
        reference=reference_metrics, valid_rows=valid_rows)
    selection = dict(selection)
    if validated:
        selection["selection_split"] = "out_of_fold"
        selection["cautions"] = selection["cautions"] + fold_cautions(
            validated, selection["ranking"], metric)
    selection["phase"] = PHASE
    selection["cautions"] = [c.replace("validation files", "validation samples")
                             for c in selection["cautions"]]
    chosen = selection["chosen"]["name"] if isinstance(
        selection.get("chosen"), dict) else selection.get("chosen")
    if chosen is None:
        chosen = selection["ranking"][0]["name"]
    classes = list(fusion.report["classes"])

    split = table["split"].fillna("").astype(str).str.lower().replace(
        {"val": "valid", "validation": "valid", "dev": "valid"}).to_numpy()
    valid_ids = table["sample_id"].astype(str).to_numpy()[split == "valid"]
    test_ids = table["sample_id"].astype(str).to_numpy()[split == "test"]
    if chosen.startswith("neural:"):
        valid_frame = neural.valid_predictions.copy()
        test_frame = neural.test_predictions.copy()
        family = "neural"
    else:
        probs = fusion.probabilities[chosen]
        valid_frame = pd.DataFrame({
            "sample_id": valid_ids,
            "label": table["label"].astype(str).to_numpy()[split == "valid"],
            "prediction": [classes[i] for i in probs["valid"].argmax(1)]})
        test_frame = pd.DataFrame({
            "sample_id": test_ids,
            "prediction": [classes[i] for i in probs["test"].argmax(1)]
            if len(test_ids) else []})
        for index, label in enumerate(classes):
            valid_frame[f"prob_{label}"] = probs["valid"][:, index]
            test_frame[f"prob_{label}"] = (probs["test"][:, index]
                                           if len(test_ids) else [])
        family = "baseline"
    valid_frame["sample_id"] = valid_frame["sample_id"].astype(str)
    test_frame["sample_id"] = test_frame["sample_id"].astype(str)
    paths = {}
    final = {"model": chosen, "refit": config.refit, "fit_on": "train",
             "fit_rows": int((split == "train").sum()),
             "validation_metrics_refer_to": (
                 "models fitted on the other folds (before refit)" if validated
                 else "the models fitted on train only (before refit)")}
    if config.refit == "train_valid" and len(test_frame):
        try:
            refitted, fit_rows = step("refit_final_model", _refit_final_model, config,
                                      features_dir, table, chosen, output / "final_model")
        except (MemoryError, ValueError, RuntimeError) as error:
            run_warnings.append(f"refit_failed_train_only_model_used:{type(error).__name__}: {error}")
        else:
            refitted["sample_id"] = refitted["sample_id"].astype(str)
            final.update(fit_on="train + valid", fit_rows=fit_rows, changed_test_predictions=int(
                (refitted["prediction"].to_numpy() != test_frame["prediction"].to_numpy()).sum()))
            test_frame = refitted
            if (output / "final_model").is_dir():
                paths["final_model"] = str(output / "final_model")

    if validated:           # every labelled sample, each predicted by a model that did not see it
        valid_frame = validated["predictions"][chosen].copy()
        valid_frame["sample_id"] = valid_frame["sample_id"].astype(str)

    # -- evaluation -------------------------------------------------------
    combos = dict(zip(table["sample_id"].astype(str),
                      presence_combinations(table, feature_manifest)))
    valid_frame.insert(3, "available_modalities",
                       valid_frame["sample_id"].map(combos))
    valid_frame.insert(4, "correct",
                       valid_frame["label"] == valid_frame["prediction"])
    evaluation = evaluate_predictions(
        valid_frame["label"].tolist(), valid_frame["prediction"].tolist(),
        config.metrics, labels=classes)
    combo_table = missing_combination_errors(valid_frame, config.metrics)
    modality_table = per_modality_scores(results, metric)
    errors = valid_frame[~valid_frame["correct"]]

    # -- test predictions and submission ----------------------------------
    status = STATUS_COMPLETED
    submission, submission_report = None, None
    fallback_ids = []
    if expected_test_ids is not None:
        fallback_ids = sorted(set(expected_test_ids) - set(test_frame[
            "sample_id"]))
    if fallback_ids:
        if config.missing_test == "error":
            raise MultimodalPipelineError(
                f"{len(fallback_ids)} test sample(s) have no features: "
                f"{fallback_ids[:5]}")
        train_labels = table.loc[np.isin(
            split, ["train"] if final["fit_on"] == "train" else ["train", "valid"]), "label"].astype(str)
        majority = train_labels.value_counts().sort_index().idxmax()
        extra = pd.DataFrame({"sample_id": fallback_ids,
                              "prediction": majority})
        test_frame["fallback"] = False
        extra["fallback"] = True
        test_frame = pd.concat([test_frame, extra], ignore_index=True)
        run_warnings.append(f"test_fallback_majority:{len(fallback_ids)}")
    elif len(test_frame):
        test_frame["fallback"] = False
    if len(test_frame) == 0:
        status = STATUS_NO_TEST
        run_warnings.append("no_test_split:no_submission_written")
    else:
        predictions = pd.DataFrame({
            "row": test_frame["sample_id"],
            "relative_path": test_frame["sample_id"],
            "prediction": test_frame["prediction"]})
        submission, submission_report = build_submission(
            predictions, config.submission_config(), sample)
        sub_config = SubmissionConfig(
            id_column=submission_report["id_column"],
            target_column=submission_report["target_column"])
        paths["submission"] = save_submission(
            submission, output / "submission.csv", sub_config)
        paths["submission_report"] = _write_json(
            output / "submission_report.json", submission_report)

    paths.update({
        "valid_predictions": _write_csv(output / "valid_predictions.csv",
                                        valid_frame),
        "valid_errors": _write_csv(output / "valid_errors.csv", errors),
        "test_predictions": _write_csv(output / "test_predictions.csv",
                                       test_frame),
        "confusion_matrix": _write_csv(output / "confusion_matrix.csv",
                                       _confusion_frame(evaluation)),
        "per_class_metrics": _write_csv(output / "per_class_metrics.csv",
                                        _per_class_frame(evaluation)),
        "per_modality_metrics": _write_csv(
            output / "per_modality_metrics.csv", modality_table),
        "missing_combination_errors": _write_csv(
            output / "missing_combination_errors.csv", combo_table),
        "evaluation": _write_json(output / "evaluation.json", evaluation),
    })
    report = _json_safe({
        "phase": PHASE,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source_path),
        "source_kind": kind,
        "config": config.to_dict(),
        "features_dir": str(features_dir),
        "modalities": fusion.report["modalities"],
        "rows": fusion.report["rows"],
        "classes": classes,
        "neural": {"mode": config.neural, "ran": neural is not None,
                   "best_fusion": (neural.report["best_fusion"]
                                   if neural is not None else None)},
        "selection": selection,
        "cross_validation": fold_report(validated) if validated else None,
        "chosen_strategy": chosen,
        "chosen_family": family,
        "fitted_on": final["fit_on"],
        "final_model": final,
        "valid_evaluation": evaluation["metrics"],
        "top_confusions": _top_confusions(valid_frame),
        "missing_combinations": combo_table.to_dict(orient="records"),
        "per_modality": modality_table.to_dict(orient="records"),
        "test_rows": int(len(test_frame)),
        "test_fallback_rows": len(fallback_ids),
        "test_labels_used": False,
        "submission": submission_report,
        "steps": steps,
        "seconds": round(time.perf_counter() - started, 3),
        "warnings": sorted(set(run_warnings)),
        "disclaimer": DISCLAIMER,
        "paths": paths,
    })
    paths["pipeline_report"] = _write_json(output / "pipeline_report.json",
                                           report)
    summary = format_multimodal_pipeline_summary(report)
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    paths["summary"] = str(output / "summary.txt")
    return MultimodalPipelineResult(
        output_dir=str(output), status=status, report=report,
        valid_predictions=valid_frame, test_predictions=test_frame,
        submission=submission, paths=paths)


def load_multimodal_pipeline_report(output_dir):
    path = Path(output_dir) / "pipeline_report.json"
    if not path.is_file():
        raise FileNotFoundError(f"pipeline_report.json not found in "
                                f"{output_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_multimodal_pipeline_summary(report):
    metric = report["config"]["primary_metric"]
    lines = [
        "Multimodal pipeline (Phase 9.6)",
        f"  status    : {report['status']}",
        f"  source    : {report['source']} ({report['source_kind']})",
        f"  rows      : {report['rows']}",
        f"  modalities: {report['modalities']}",
        f"  neural    : {report['neural']}",
        f"  chosen    : {report['chosen_strategy']} "
        f"({report['chosen_family']})",
        f"  valid     : {report['valid_evaluation']}"
        + fold_note(report, report["chosen_strategy"], metric),
        f"  reason    : {report['selection'].get('reason', '')}",
    ]
    if not report.get("cross_validation"):
        lines.append(f"  folds     : {HINT}")
    for caution in report["selection"].get("cautions", []):
        lines.append(f"  caution   : {caution}")
    lines.append(f"  missing-modality combinations ({metric}):")
    for row in report["missing_combinations"]:
        lines.append(f"    {row['available_modalities']:<40} rows "
                     f"{row['rows']:>4}  {metric} {row.get(metric, 0):.4f}")
    if report["test_rows"]:
        lines.append(f"  final     : fitted on {report['final_model']['fit_on']} "
                     f"({report['final_model']['fit_rows']} rows)")
    if report.get("submission"):
        lines.append(f"  submission: {report['paths'].get('submission')} "
                     f"({report['submission']['rows']} rows, id source "
                     f"{report['submission']['id_source']})")
    for warning in report["warnings"]:
        lines.append(f"  warning   : {warning}")
    lines.append(f"  {report['disclaimer']}")
    return "\n".join(lines)


def _label_mapping(value):
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.multimodal.multimodal_pipeline",
        description="Stage 9 multimodal pipeline: data -> fusion -> "
                    "submission (Phase 9.6).")
    parser.add_argument("source", help="CSV manifest, sample folder, "
                        "Phase 9.2 folder, or Phase 9.3 feature folder.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--modality", action="append", default=None,
                        metavar="MODALITY=COL[,COL]")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--submission-id-column", default="id")
    parser.add_argument("--submission-target-column", default="label")
    parser.add_argument("--id-source", default="auto", choices=ID_SOURCES)
    parser.add_argument("--label-mapping", default=None,
                        help="JSON text or JSON file.")
    parser.add_argument("--primary-metric", default="macro_f1")
    parser.add_argument("--neural", default="auto", choices=NEURAL_MODES)
    parser.add_argument("--min-improvement", type=float, default=0.01)
    parser.add_argument("--refit", choices=REFIT_MODES, default="train_valid",
                        help="Rows for the final model that predicts the test samples.")
    parser.add_argument("--missing-test", default="majority",
                        choices=MISSING_TEST_MODES)
    parser.add_argument("--models", default="logistic_regression,lightgbm")
    parser.add_argument("--fusions", default="concat,gated,attention")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--video-frames", type=int, default=8)
    parser.add_argument("--audio-rate", type=int, default=16000)
    parser.add_argument("--audio-seconds", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=0,
                        help="Score every model with this many folds over all labelled files "
                             "instead of one split (e.g. 5; takes that many times the training).")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    def csv(value):
        return tuple(v.strip() for v in value.split(",") if v.strip())

    from src.multimodal.multimodal_neural import MultimodalNeuralDependencyError
    from src.multimodal.multimodal_profiler import _parse_modality_args

    try:
        config = MultimodalPipelineConfig(
            primary_metric=args.primary_metric, neural=args.neural,
            min_improvement=args.min_improvement,
            refit=args.refit, missing_test=args.missing_test, fusion_models=csv(args.models),
            neural_fusions=csv(args.fusions), device=args.device,
            epochs=args.epochs, seed=args.seed, image_size=args.image_size,
            video_num_frames=args.video_frames,
            audio_sample_rate=args.audio_rate,
            audio_seconds=args.audio_seconds, folds=args.folds,
            submission_id_column=args.submission_id_column,
            submission_target_column=args.submission_target_column,
            id_source=args.id_source,
            label_mapping=_label_mapping(args.label_mapping))
        loader_kwargs = {}
        if detect_multimodal_source(args.source) == "raw" and Path(
                args.source).is_file():
            loader_kwargs = {
                "modality_columns": _parse_modality_args(args.modality),
                "id_column": args.id_column,
                "label_column": args.label_column,
                "split_column": args.split_column,
                "data_root": args.data_root,
            }
        result = run_multimodal_pipeline(
            args.source, args.output, config,
            sample_submission=args.sample_submission, **loader_kwargs)
    except MultimodalNeuralDependencyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (MultimodalPipelineError, FileExistsError, FileNotFoundError,
            ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(format_multimodal_pipeline_summary(result.report))
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.multimodal.multimodal_pipeline", main))
