"""Classic fusion baselines (Stage 9, Phase 9.4).

Input is a Phase 9.3 feature folder (``features.csv``,
``feature_manifest.json``, ``feature_state.json``). Every model is the
Stage 7 ``AudioBaselineClassifier`` (StandardScaler + logistic regression,
linear SVC, random forest, or LightGBM when installed), fitted on TRAIN
rows only and evaluated on VALID rows with the Stage 7 metrics. TEST rows
are only predicted.

Experiments
-----------
* ``majority``: class-prior reference.
* ``early``: all modalities (plus the ``mask__`` columns) in one model,
  once per configured model.
* ``late_mean`` / ``late_weighted`` / ``late_stacking``: one model per
  modality, fitted on the TRAIN rows where that modality is present.
  Probabilities are averaged over the modalities that are present in a
  row (``mean``), weighted by each modality's out-of-fold TRAIN score
  (``weighted``), or combined by a logistic-regression meta-model fitted
  on out-of-fold TRAIN probabilities plus presence flags (``stacking``).
  A row without any available modality gets the TRAIN class prior.
* ``only:<modality>`` and ``drop:<modality>``: early-fusion ablations with
  one modality alone or one modality removed.
* ``missing:<modality>``: robustness check. The early model is applied to
  VALID rows with that modality blanked as if it were missing (features
  replaced by their missing fill and its masks set to 0).

Out-of-fold scores use grouped, stratified folds on TRAIN only (the
Phase 9.2 ``group_id`` keeps shared content in one fold). Valid labels
are never used for fitting, weighting, or stacking. Selecting the best
experiment on VALID makes its valid score optimistic; this is reported.
"""

import argparse
import json
import sys
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.audio.audio_baseline import (
    SUPPORTED_METRICS,
    AudioBaselineClassifier,
    AudioBaselineConfig,
    evaluate_audio_predictions,
    lightgbm_available,
)
from src.multimodal.multimodal_features import (
    load_multimodal_features,
    select_feature_columns,
)

PHASE = "9.4"
FUSION_MODELS = ("logistic_regression", "linear_svc", "random_forest",
                 "lightgbm")
LATE_METHODS = ("mean", "weighted", "stacking")
FEATURE_MODALITIES = ("text", "image", "audio", "video", "tabular", "av")
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. The best experiment is chosen on that same split, so its score "
    "is optimistic. They are not a claim about real-world or leaderboard "
    "performance."
)


class MultimodalFusionError(ValueError):
    """Raised when a fusion baseline cannot be run."""


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _text(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MultimodalFusionConfig:
    """Fusion options. Every option is recorded in ``fusion_report.json``."""

    models: tuple = ("logistic_regression", "lightgbm")
    late_model: str = "logistic_regression"
    late_methods: tuple = LATE_METHODS
    ablation: bool = True
    missing_robustness: bool = True
    include_masks: bool = True
    oof_folds: int = 5
    metrics: tuple = ("accuracy", "macro_f1", "weighted_f1")
    primary_metric: str = "macro_f1"
    class_weight: str | None = None
    seed: int = 42
    C: float = 1.0
    n_estimators: int = 200
    min_modality_train_rows: int = 4

    def __post_init__(self):
        self.models = tuple(self.models)
        if not self.models or any(m not in FUSION_MODELS for m in self.models):
            raise MultimodalFusionError(
                f"models must be a non-empty subset of {FUSION_MODELS}.")
        if self.late_model not in FUSION_MODELS:
            raise MultimodalFusionError(
                f"late_model must be one of {FUSION_MODELS}.")
        self.late_methods = tuple(self.late_methods)
        if any(m not in LATE_METHODS for m in self.late_methods):
            raise MultimodalFusionError(
                f"late_methods must be a subset of {LATE_METHODS}.")
        self.metrics = tuple(self.metrics)
        if not self.metrics or any(m not in SUPPORTED_METRICS
                                   for m in self.metrics):
            raise MultimodalFusionError(
                f"metrics must be a non-empty subset of {SUPPORTED_METRICS}.")
        if self.primary_metric not in self.metrics:
            raise MultimodalFusionError("primary_metric must be in metrics.")
        for name in ("oof_folds", "min_modality_train_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or (
                    value < 2):
                raise MultimodalFusionError(f"{name} must be an int >= 2.")
        try:
            self.model_config(self.late_model)
        except (ValueError, TypeError) as exc:
            raise MultimodalFusionError(str(exc)) from exc

    def model_config(self, model):
        return AudioBaselineConfig(
            model=model, seed=self.seed, class_weight=self.class_weight,
            C=self.C, n_estimators=self.n_estimators)

    def to_dict(self):
        data = asdict(self)
        for key in ("models", "late_methods", "metrics"):
            data[key] = list(data[key])
        return data


@dataclass
class MultimodalFusionResult:
    output_dir: str
    results: pd.DataFrame
    report: dict
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    probabilities: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Feature groups and presence
# ---------------------------------------------------------------------------

def modality_feature_groups(manifest, include_masks=True):
    """``{modality: [feature columns]}`` and ``{modality: [mask columns]}``."""
    groups, masks = {}, {}
    for modality in FEATURE_MODALITIES:
        names = select_feature_columns(manifest, modality)
        if names:
            groups[modality] = names
    for entry in manifest:
        if entry["kind"] != "mask":
            continue
        name = entry["name"]
        parts = name.split("__")
        modality = {"tab": "tabular"}.get(parts[1], parts[1])
        if modality in groups:
            masks.setdefault(modality, []).append(name)
    if not include_masks:
        masks = {}
    return groups, masks


def modality_presence(table, manifest):
    """Boolean ``{modality: (rows,)}`` built from the Phase 9.3 masks."""
    groups, _ = modality_feature_groups(manifest)
    presence = {}
    for modality in groups:
        if modality == "av":
            parts = [f"mask__{m}" for m in ("audio", "video")
                     if f"mask__{m}" in table.columns]
            present = np.ones(len(table), dtype=bool)
            for column in parts:
                present &= table[column].to_numpy(dtype=float) > 0.5
        else:
            column = f"mask__{modality}"
            if column in table.columns:
                present = table[column].to_numpy(dtype=float) > 0.5
            else:
                present = np.ones(len(table), dtype=bool)
        presence[modality] = present
    return presence


def _canonical_split(series):
    split = series.map(_text).str.strip().str.lower()
    return split.replace({"val": "valid", "validation": "valid",
                          "dev": "valid"}).to_numpy()


def _impute(table, names, train_mask):
    """Fill non-finite values with the TRAIN median (0.0 if none)."""
    values = table[names].to_numpy(dtype=np.float64, copy=True)
    filled = {}
    for index, name in enumerate(names):
        column = values[:, index]
        bad = ~np.isfinite(column)
        if bad.any():
            train_ok = column[train_mask & ~bad]
            value = float(np.median(train_ok)) if train_ok.size else 0.0
            column[bad] = value
            filled[name] = value
    out = table.copy()
    out[names] = values
    return out, filled


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _probabilities(classifier, frame, classes):
    """Scores in ``classes`` order, turned into probabilities if needed."""
    scores = classifier.scores(frame)
    if classifier.score_type != "probability":
        shifted = scores - scores.max(axis=1, keepdims=True)
        scores = np.exp(shifted)
        scores /= scores.sum(axis=1, keepdims=True)
    out = np.zeros((len(frame), len(classes)))
    for index, label in enumerate(classifier.classes_):
        out[:, classes.index(label)] = scores[:, index]
    return out


def _folds(labels, groups, n_folds, seed):
    counts = Counter(labels)
    n = min(n_folds, min(counts.values()))
    if n < 2:
        return None
    if groups is not None and len(set(groups)) >= n:
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True,
                                        random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels, groups))
    splitter = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def _fit(names, frame, config, model, labels_column="label"):
    classifier = AudioBaselineClassifier(names, config.model_config(model))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        classifier.fit(frame, labels_column)
    return classifier


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_multimodal_fusion(features_dir, output_dir, config=None):
    """Run early/late fusion, ablations, and missing-modality checks."""
    if config is None:
        config = MultimodalFusionConfig()
    if not isinstance(config, MultimodalFusionConfig):
        raise TypeError("config must be a MultimodalFusionConfig.")
    features_dir = Path(features_dir).resolve()
    output = Path(output_dir).resolve()
    if output == features_dir or _is_inside(output, features_dir):
        raise MultimodalFusionError(
            "output_dir must be outside the Phase 9.3 folder (read-only).")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output_dir is not empty: {output}")
    try:
        table, manifest, feature_state = load_multimodal_features(
            features_dir)
    except FileNotFoundError as exc:
        raise MultimodalFusionError(
            f"Not a Phase 9.3 feature folder: {features_dir}") from exc

    run_warnings = []
    models = []
    for model in config.models:
        if model == "lightgbm" and not lightgbm_available():
            run_warnings.append("lightgbm_not_installed:skipped")
            continue
        models.append(model)
    late_model = config.late_model
    if late_model == "lightgbm" and not lightgbm_available():
        run_warnings.append("lightgbm_not_installed:late_model_fallback")
        late_model = "logistic_regression"
    if not models:
        models = ["logistic_regression"]
        run_warnings.append("no_model_available:using_logistic_regression")

    split = _canonical_split(table["split"])
    train_mask = split == "train"
    valid_mask = split == "valid"
    test_mask = split == "test"
    labels = table["label"].map(_text).str.strip()
    if not train_mask.any():
        raise MultimodalFusionError("No TRAIN rows.")
    if not valid_mask.any():
        raise MultimodalFusionError(
            "No VALID rows: fusion baselines are evaluated on VALID only.")
    if (labels[train_mask] == "").any() or (labels[valid_mask] == "").any():
        raise MultimodalFusionError("TRAIN and VALID rows need labels.")
    classes = sorted(labels[train_mask].unique().tolist())
    if len(classes) < 2:
        raise MultimodalFusionError("At least two classes are needed in TRAIN.")
    unseen = sorted(set(labels[valid_mask]) - set(classes))
    if unseen:
        run_warnings.append(f"valid_labels_not_in_train:{unseen}")

    groups, masks = modality_feature_groups(manifest, config.include_masks)
    if not groups:
        raise MultimodalFusionError("The feature table has no modality.")
    all_masks = [m for names in masks.values() for m in names]
    feature_names = [n for names in groups.values() for n in names]
    table, imputed = _impute(table, feature_names + all_masks, train_mask)
    if imputed:
        run_warnings.append(f"imputed_columns:{len(imputed)}")
    table["label"] = labels
    presence = modality_presence(table, manifest)
    train = table[train_mask]
    valid = table[valid_mask]
    test = table[test_mask]
    y_valid = valid["label"].tolist()
    prior = np.array([(train["label"] == c).mean() for c in classes])

    results = []
    store = {}   # experiment -> (valid_probs, test_probs)

    def record(name, kind, model, valid_probs, test_probs, extra=None):
        predictions = [classes[i] for i in valid_probs.argmax(axis=1)]
        evaluation = evaluate_audio_predictions(
            y_valid, predictions, config.metrics, labels=classes)
        row = {"experiment": name, "kind": kind, "model": model,
               **{m: evaluation["metrics"][m] for m in config.metrics},
               "valid_rows": len(y_valid)}
        row.update(extra or {})
        results.append(row)
        store[name] = (valid_probs, test_probs, evaluation)

    # -- reference -----------------------------------------------------------
    record("majority", "reference", "majority",
           np.tile(prior, (len(valid), 1)), np.tile(prior, (len(test), 1)))

    # -- early fusion --------------------------------------------------------
    early_names = feature_names + all_masks
    importance = {}
    for model in models:
        classifier = _fit(early_names, train, config, model)
        importance[f"early:{model}"] = classifier.feature_importance()
        record(f"early:{model}", "early", model,
               _probabilities(classifier, valid, classes),
               _probabilities(classifier, test, classes),
               {"features": len(early_names)})
        if model == models[0]:
            early_primary = classifier

    # -- per-modality models (late fusion) -----------------------------------
    per_modality = {}
    oof = {}
    weights = {}
    train_groups = (train["group_id"].map(_text).tolist()
                    if "group_id" in train.columns else None)
    folds = _folds(train["label"].tolist(), train_groups, config.oof_folds,
                   config.seed)
    if folds is None:
        run_warnings.append("too_few_rows_per_class_for_oof:stacking_and_"
                            "weights_skipped")
    for modality, names in groups.items():
        cols = names + masks.get(modality, [])
        present_train = presence[modality][train_mask]
        sub = train[present_train]
        if len(sub) < config.min_modality_train_rows or sub[
                "label"].nunique() < 2:
            run_warnings.append(f"modality_skipped_too_few_train_rows:"
                                f"{modality}")
            continue
        classifier = _fit(cols, sub, config, late_model)
        per_modality[modality] = (classifier, cols)
        if folds is not None:
            probs = np.tile(prior, (len(train), 1))
            for fit_idx, held_idx in folds:
                fit_rows = np.zeros(len(train), dtype=bool)
                fit_rows[fit_idx] = True
                fit_rows &= present_train
                fit_frame = train[fit_rows]
                if len(fit_frame) < 2 or fit_frame["label"].nunique() < 2:
                    continue
                fold_model = _fit(cols, fit_frame, config, late_model)
                held = np.zeros(len(train), dtype=bool)
                held[held_idx] = True
                held &= present_train
                if held.any():
                    probs[held] = _probabilities(fold_model, train[held],
                                                 classes)
            oof[modality] = probs
            seen = present_train
            predicted = [classes[i] for i in probs[seen].argmax(axis=1)]
            score = evaluate_audio_predictions(
                train["label"][seen].tolist(), predicted,
                [config.primary_metric], labels=classes)
            weights[modality] = max(score["metrics"][config.primary_metric],
                                    1e-6)
        record(f"only_model:{modality}", "single_modality_model",
               late_model,
               _probabilities(classifier, valid, classes),
               _probabilities(classifier, test, classes),
               {"features": len(cols), "note": "rows without this modality "
                "are scored from its fill values"})
    if not per_modality:
        raise MultimodalFusionError(
            "No modality has enough TRAIN rows for a per-modality model.")

    def late_scores(frame, rows_mask, method):
        stacked, present = [], []
        for modality, (classifier, _cols) in per_modality.items():
            stacked.append(_probabilities(classifier, frame, classes))
            present.append(presence[modality][rows_mask])
        stacked = np.stack(stacked)          # (M, N, C)
        present = np.stack(present).astype(float)   # (M, N)
        if method == "weighted":
            w = np.array([weights[m] for m in per_modality])[:, None]
        else:
            w = np.ones((len(per_modality), 1))
        weight = present * w
        total = weight.sum(axis=0)
        fused = (stacked * weight[:, :, None]).sum(axis=0)
        out = np.tile(prior, (frame.shape[0], 1))
        has = total > 0
        out[has] = fused[has] / total[has, None]
        return out, stacked, present

    for method in config.late_methods:
        if method in ("weighted", "stacking") and folds is None:
            continue
        if method == "stacking":
            names = list(per_modality)

            def meta_features(stacked, present):
                parts = []
                for index in range(len(names)):
                    probs = np.where(present[index][:, None] > 0,
                                     stacked[index], prior[None, :])
                    parts.append(probs)
                parts.append(present.T)
                return np.hstack(parts)

            train_stack = np.stack([oof[m] for m in names])
            train_present = np.stack([presence[m][train_mask]
                                      for m in names]).astype(float)
            meta_train = meta_features(train_stack, train_present)
            meta = LogisticRegression(C=config.C, max_iter=2000,
                                      class_weight=config.class_weight,
                                      random_state=config.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta.fit(meta_train, train["label"].to_numpy())

            def meta_probs(frame, rows_mask):
                _, stacked, present = late_scores(frame, rows_mask, "mean")
                if frame.shape[0] == 0:
                    return np.zeros((0, len(classes)))
                raw = meta.predict_proba(meta_features(stacked, present))
                out = np.zeros((frame.shape[0], len(classes)))
                for index, label in enumerate(meta.classes_):
                    out[:, classes.index(str(label))] = raw[:, index]
                return out

            record("late_stacking", "late", late_model,
                   meta_probs(valid, valid_mask), meta_probs(test, test_mask),
                   {"modalities": "+".join(names),
                    "meta_model": "logistic_regression_on_oof_train"})
        else:
            record(f"late_{method}", "late", late_model,
                   late_scores(valid, valid_mask, method)[0],
                   late_scores(test, test_mask, method)[0],
                   {"modalities": "+".join(per_modality)})

    # -- ablations -----------------------------------------------------------
    primary_model = models[0]
    if config.ablation and len(groups) > 1:
        for modality in groups:
            only = groups[modality] + masks.get(modality, [])
            dropped = [n for m, names in groups.items() if m != modality
                       for n in names + masks.get(m, [])]
            for name, cols in ((f"only:{modality}", only),
                               (f"drop:{modality}", dropped)):
                classifier = _fit(cols, train, config, primary_model)
                record(name, "ablation", primary_model,
                       _probabilities(classifier, valid, classes),
                       _probabilities(classifier, test, classes),
                       {"features": len(cols)})

    # -- missing-modality robustness -----------------------------------------
    fill_value = 0.0 if feature_state.get("missing_fill") != "nan" else None
    if config.missing_robustness:
        for modality in groups:
            blanked = valid.copy()
            for name in groups[modality]:
                blanked[name] = (fill_value if fill_value is not None else
                                 imputed.get(name, 0.0))
            for name in masks.get(modality, []):
                blanked[name] = 0.0
            if modality in ("audio", "video") and "av" in groups:
                for name in groups["av"]:
                    blanked[name] = fill_value or 0.0
                for name in masks.get("av", []):
                    blanked[name] = 0.0
            record(f"missing:{modality}", "missing_robustness",
                   primary_model,
                   _probabilities(early_primary, blanked, classes),
                   np.zeros((0, len(classes))),
                   {"note": "early model, valid rows with this modality "
                            "blanked"})

    # -- summary and outputs -------------------------------------------------
    frame = pd.DataFrame(results)
    eligible = frame[~frame["kind"].isin(["missing_robustness"])]
    eligible = eligible.sort_values(config.primary_metric, ascending=False,
                                    kind="stable")
    best = eligible.iloc[0]["experiment"]
    reference = float(frame.loc[frame["experiment"] == "majority",
                                config.primary_metric].iloc[0])
    early_best = frame[frame["kind"] == "early"][config.primary_metric].max()
    contributions = {}
    for modality in groups:
        drop = frame.loc[frame["experiment"] == f"drop:{modality}",
                         config.primary_metric]
        if len(drop):
            contributions[modality] = float(
                frame.loc[frame["experiment"] == f"early:{primary_model}",
                          config.primary_metric].iloc[0] - drop.iloc[0])

    output.mkdir(parents=True, exist_ok=True)
    valid_probs, test_probs, best_eval = store[best]
    valid_frame = pd.DataFrame({
        "sample_id": valid["sample_id"].tolist(),
        "label": y_valid,
        "prediction": [classes[i] for i in valid_probs.argmax(axis=1)],
    })
    for index, label in enumerate(classes):
        valid_frame[f"prob_{label}"] = valid_probs[:, index]
    test_frame = pd.DataFrame({
        "sample_id": test["sample_id"].tolist(),
        "prediction": [classes[i] for i in test_probs.argmax(axis=1)]
        if len(test) else [],
    })
    for index, label in enumerate(classes):
        test_frame[f"prob_{label}"] = test_probs[:, index] if len(
            test) else []

    report = _json_safe({
        "phase": PHASE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(features_dir),
        "config": config.to_dict(),
        "models_run": models,
        "late_model": late_model,
        "classes": classes,
        "rows": {"train": int(train_mask.sum()), "valid": int(
            valid_mask.sum()), "test": int(test_mask.sum())},
        "modalities": {m: len(n) for m, n in groups.items()},
        "modality_presence": {
            m: {s: int(p[split == s].sum()) for s in ("train", "valid",
                                                       "test")}
            for m, p in presence.items()},
        "fitted_on": "train",
        "evaluated_on": "valid",
        "oof_folds": len(folds) if folds else 0,
        "late_weights": weights,
        "imputed_columns": imputed,
        "primary_metric": config.primary_metric,
        "best_experiment": best,
        "best_is_optimistic": True,
        "majority_reference": reference,
        "best_early": None if pd.isna(early_best) else float(early_best),
        "drop_modality_delta": contributions,
        "best_evaluation": best_eval,
        "feature_importance": importance,
        "warnings": sorted(set(run_warnings)),
        "disclaimer": DISCLAIMER,
    })
    paths = {
        "results_csv": str(output / "fusion_results.csv"),
        "report_json": str(output / "fusion_report.json"),
        "valid_predictions": str(output / "valid_predictions.csv"),
        "test_predictions": str(output / "test_predictions.csv"),
    }
    frame.to_csv(paths["results_csv"], index=False, encoding="utf-8")
    Path(paths["report_json"]).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    valid_frame.to_csv(paths["valid_predictions"], index=False,
                       encoding="utf-8")
    test_frame.to_csv(paths["test_predictions"], index=False,
                      encoding="utf-8")
    return MultimodalFusionResult(
        output_dir=str(output), results=frame, report=report,
        valid_predictions=valid_frame, test_predictions=test_frame,
        probabilities={name: {"valid": v, "test": t}
                       for name, (v, t, _e) in store.items()},
        paths=paths, warnings=report["warnings"])


def format_fusion_summary(result, top=10):
    report = result.report
    metric = report["primary_metric"]
    lines = [
        "Multimodal fusion baselines (Phase 9.4)",
        f"  output   : {result.output_dir}",
        f"  rows     : {report['rows']}",
        f"  classes  : {report['classes']}",
        f"  best     : {report['best_experiment']} (valid {metric}, "
        "optimistic: chosen on valid)",
        f"  majority : {report['majority_reference']:.4f}",
        "",
        f"  {'experiment':<28} {metric:>10}",
    ]
    ordered = result.results.sort_values(metric, ascending=False,
                                         kind="stable")
    for _, row in ordered.head(top).iterrows():
        lines.append(f"  {row['experiment']:<28} {row[metric]:>10.4f}")
    for warning in result.warnings:
        lines.append(f"    warning: {warning}")
    lines.append(f"  {DISCLAIMER}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Classic multimodal fusion baselines (Phase 9.4) on a "
                    "Phase 9.3 feature folder.")
    parser.add_argument("features_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", default="logistic_regression,lightgbm")
    parser.add_argument("--late-model", default="logistic_regression")
    parser.add_argument("--late-methods", default=",".join(LATE_METHODS))
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--no-missing-check", action="store_true")
    parser.add_argument("--no-masks", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--metric", default="macro_f1")
    parser.add_argument("--class-weight", default=None,
                        choices=["balanced"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    def csv(value):
        return tuple(v.strip() for v in value.split(",") if v.strip())

    metrics = tuple(dict.fromkeys(("accuracy", "macro_f1", "weighted_f1",
                                   args.metric)))
    config = MultimodalFusionConfig(
        models=csv(args.models), late_model=args.late_model,
        late_methods=csv(args.late_methods), ablation=not args.no_ablation,
        missing_robustness=not args.no_missing_check,
        include_masks=not args.no_masks, oof_folds=args.folds,
        metrics=metrics, primary_metric=args.metric,
        class_weight=args.class_weight, seed=args.seed)
    result = run_multimodal_fusion(args.features_dir, args.output, config)
    print(format_fusion_summary(result))
    print(f"Saved: {result.paths['report_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
