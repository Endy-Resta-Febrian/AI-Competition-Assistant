"""Phase 8.4 - Classical video classification baseline on Phase 8.3 features.

Input is a Phase 8.3 output folder (``features.csv``,
``feature_names.json``, ``feature_state.json``). The models, metrics,
ranking and artifacts are the Stage 7.4 audio baseline
(``src.audio.audio_baseline``), reused unchanged: the 8.3 table has the
same layout (one row per clip, ``segment`` = 0).

Video-specific steps added here:

* feature-group selection (``frame``, ``motion``, ``clip``,
  ``embedding``) by column prefix;
* missing values (for example an unknown clip duration) are filled with
  the TRAIN median of that column; a column that has no finite train
  value is dropped. Nothing is fitted on valid or test rows;
* an optional feature-group ablation: one model fitted on each group
  alone and on all groups, ranked on the validation metric;
* ``video_baseline_summary.json``, ``confusion_matrix.csv`` and
  ``per_class_report.csv`` for the recommended model, next to the 7.4
  artifacts (``comparison.json`` + one folder per model).

Metrics are validation-split metrics on the data provided, not a claim
about real-world or leaderboard performance. Nothing is downloaded.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.media_common.baseline import (
    DEFAULT_METRICS,
    DEFAULT_MODELS,
    DISCLAIMER,
    SUPPORTED_METRICS,
    SUPPORTED_MODELS,
    FeatureClassifierConfig,
    lightgbm_available,
    load_feature_table,
    run_feature_baseline,
    run_feature_baselines,
    save_baseline_artifacts,
)

PHASE = "8.4"
BASE_PHASE = "7.4"
FEATURE_GROUPS = ("frame", "motion", "clip", "embedding")
GROUP_PREFIXES = {
    "frame": "frame_",
    "motion": "motion_",
    "clip": "clip_",
    "embedding": "emb_",
}
TASK = "video_classification_baseline"


class VideoBaselineError(ValueError):
    """Invalid input or configuration for the video baseline."""


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


def load_video_feature_table(features_dir):
    """Read a Phase 8.3 folder: ``(table, feature_names, state)``.

    A folder whose ``feature_state.json`` names another phase is refused;
    a folder without state is accepted with the 7.3/8.3 layout check of
    ``load_feature_table``.
    """
    table, names, state = load_feature_table(features_dir)
    phase = state.get("phase") if state else None
    if phase not in (None, "8.3"):
        raise VideoBaselineError(
            f"Expected Phase 8.3 video features, found phase {phase!r}.")
    return table, names, state


def feature_group_of(name):
    for group, prefix in GROUP_PREFIXES.items():
        if name.startswith(prefix):
            return group
    return None


def select_feature_groups(feature_names, groups=None):
    """Feature names whose prefix belongs to ``groups`` (None = all)."""
    feature_names = list(feature_names)
    if groups is None:
        return feature_names
    if isinstance(groups, str):
        groups = [groups]
    groups = list(dict.fromkeys(groups))
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown or not groups:
        raise VideoBaselineError(
            f"feature groups must be a non-empty subset of {FEATURE_GROUPS}.")
    selected = [n for n in feature_names if feature_group_of(n) in groups]
    if not selected:
        raise VideoBaselineError(
            f"No feature belongs to the groups {groups}.")
    return selected


def group_counts(feature_names):
    counts = {group: 0 for group in FEATURE_GROUPS}
    other = 0
    for name in feature_names:
        group = feature_group_of(name)
        if group is None:
            other += 1
        else:
            counts[group] += 1
    if other:
        counts["other"] = other
    return counts


def _split_mask(table, value, split_column="split"):
    split = table[split_column].map(_text).str.strip().str.lower()
    split = split.replace({"val": "valid", "validation": "valid",
                           "dev": "valid"})
    return split == value


def impute_with_train_median(table, feature_names, split_column="split"):
    """Fill non-finite values with the TRAIN median of each column.

    Returns ``(filled_table, kept_names, info)``. Columns with no finite
    train value are dropped. Valid/test rows never influence a fill value.
    """
    train_mask = _split_mask(table, "train", split_column)
    if not train_mask.any():
        raise VideoBaselineError("No training rows (split == 'train').")
    filled = table.copy()
    values = filled[list(feature_names)].to_numpy(dtype=np.float64)
    finite = np.isfinite(values)
    kept, dropped, imputed = [], [], {}
    train_rows = train_mask.to_numpy()
    for index, name in enumerate(feature_names):
        column = values[:, index]
        ok = finite[:, index]
        if ok.all():
            kept.append(name)
            continue
        train_ok = column[train_rows & ok]
        if train_ok.size == 0:
            dropped.append(name)
            continue
        median = float(np.median(train_ok))
        missing = ~ok
        counts = {}
        for split in ("train", "valid", "test"):
            mask = _split_mask(filled, split, split_column).to_numpy()
            count = int((missing & mask).sum())
            if count:
                counts[split] = count
        column = column.copy()
        column[missing] = median
        filled[name] = column
        imputed[name] = {"value": median, "rows": counts}
        kept.append(name)
    if not kept:
        raise VideoBaselineError("No usable feature column is left.")
    info = {
        "strategy": "train_median",
        "fitted_on": "train",
        "imputed_columns": imputed,
        "dropped_columns": dropped,
    }
    return filled, kept, info


@dataclass
class VideoBaselineRun:
    results: list
    comparison: dict
    summary: dict
    ablation: dict | None = None
    paths: dict = field(default_factory=dict)

    @property
    def recommended(self):
        rec = self.comparison.get("recommendation") or {}
        index = rec.get("index")
        if index is None:
            index = self.comparison.get("best_index")
        return None if index is None else self.results[index]


def _retag(report, extra):
    report = dict(report)
    report["base_phase"] = report.get("phase", BASE_PHASE)
    report["phase"] = PHASE
    if "task" in report:
        report["task"] = TASK
    report.update(extra)
    return report


def run_feature_group_ablation(table, feature_names, model="logistic_regression",
                               groups=None, metrics=DEFAULT_METRICS,
                               primary_metric=None, seed=42,
                               class_weight=None):
    """Fit ``model`` on each feature group alone and on all groups.

    Returns a JSON-ready dict ranked by the validation metric.
    """
    if model not in SUPPORTED_MODELS:
        raise VideoBaselineError(f"model must be one of {SUPPORTED_MODELS}.")
    if model == "lightgbm" and not lightgbm_available():
        raise VideoBaselineError("lightgbm is not installed.")
    metrics = list(metrics)
    primary = primary_metric or metrics[0]
    present = [g for g in FEATURE_GROUPS
               if any(feature_group_of(n) == g for n in feature_names)]
    if groups is not None:
        present = [g for g in present if g in groups]
    candidates = [("all", list(feature_names))]
    candidates += [(g, select_feature_groups(feature_names, [g]))
                   for g in present]
    entries = []
    for name, columns in candidates:
        config = FeatureClassifierConfig(model=model, seed=seed,
                                         class_weight=class_weight)
        result = run_feature_baseline(table, columns, config=config,
                                      metrics=metrics)
        entries.append({
            "groups": name,
            "n_features": len(columns),
            "metrics": result.report["validation"]["metrics"],
        })
    entries.sort(key=lambda e: -e["metrics"][primary])
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank
    return {
        "phase": PHASE,
        "model": model,
        "primary_metric": primary,
        "selection_split": "valid",
        "ranking": entries,
        "note": "Validation only; small differences are not reliable.",
    }


def run_video_baselines(table, feature_names, feature_state=None,
                        models=DEFAULT_MODELS, metrics=DEFAULT_METRICS,
                        primary_metric=None, seed=42, class_weight=None,
                        include_reference=True, feature_groups=None,
                        ablation=False, ablation_model="logistic_regression"):
    """Rank the Stage 7.4 models on Phase 8.3 clip features.

    Train-only fitting everywhere (imputation, scaler, model). Test labels
    are blanked by the 7.4 code before prediction.
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    selected = select_feature_groups(feature_names, feature_groups)
    filled, kept, imputation = impute_with_train_median(table, selected)
    results, comparison = run_feature_baselines(
        filled, kept, models=models, metrics=metrics,
        primary_metric=primary_metric, seed=seed, class_weight=class_weight,
        include_reference=include_reference, level="file",
        feature_state=feature_state)
    video_info = {
        "feature_groups_requested": (list(feature_groups)
                                     if feature_groups else "all"),
        "feature_group_counts": group_counts(kept),
        "imputation": imputation,
    }
    for result in results:
        retagged = _retag(result.report, {"video": video_info})
        result.report.clear()
        result.report.update(retagged)
    comparison = _retag(comparison, {"video": video_info})
    run = VideoBaselineRun(results=results, comparison=comparison,
                           summary={})
    if ablation:
        run.ablation = run_feature_group_ablation(
            filled, kept, model=ablation_model, metrics=metrics,
            primary_metric=primary_metric, seed=seed,
            class_weight=class_weight)
    run.summary = _build_summary(run, feature_state)
    return run


def _build_summary(run, feature_state):
    comparison = run.comparison
    best = run.recommended
    summary = {
        "phase": PHASE,
        "base_phase": BASE_PHASE,
        "task": TASK,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "primary_metric": comparison["primary_metric"],
        "metrics": comparison["metrics"],
        "selection_split": "valid",
        "ranking": comparison["ranking"],
        "recommendation": comparison["recommendation"],
        "skipped_models": comparison.get("skipped_models", []),
        "video": comparison["video"],
        "features": None,
        "ablation": run.ablation,
        "leakage_guards": {
            "imputation_fit_on": "train",
            "scaler_fit_on": "train",
            "model_fit_on": "train",
            "valid_used_for": "evaluation and model ranking only",
            "test_labels_used": False,
        },
        "disclaimer": DISCLAIMER,
    }
    if best is not None:
        validation = best.report["validation"]
        summary["recommended_model"] = {
            "model": best.report["model"],
            "metrics": validation["metrics"],
            "per_class": validation["per_class"],
            "confusion_matrix": validation["confusion_matrix"],
            "warnings": best.report.get("warnings", []),
            "test_rows": (None if best.test_predictions is None
                          else int(len(best.test_predictions))),
        }
    if feature_state:
        summary["features"] = {
            "phase": feature_state.get("phase"),
            "config_id": feature_state.get("config_id"),
            "feature_count": feature_state.get("feature_count"),
            "backbone": feature_state.get("backbone"),
            "frames_state": feature_state.get("frames_state"),
        }
    return summary


def save_video_baseline_artifacts(run, output_dir):
    """Write the 7.4 artifacts plus the video summary. Never overwrites."""
    if not isinstance(run, VideoBaselineRun):
        raise TypeError("run must be a VideoBaselineRun.")
    output = Path(output_dir)
    paths = save_baseline_artifacts(run.results, run.comparison,
                                    output)
    summary_path = output / "video_baseline_summary.json"
    summary_path.write_text(json.dumps(run.summary, indent=2,
                                       ensure_ascii=False), encoding="utf-8")
    paths["summary"] = str(summary_path)
    best = run.recommended
    if best is not None:
        validation = best.report["validation"]
        cm_path = output / "confusion_matrix.csv"
        _confusion_frame(validation).to_csv(cm_path, lineterminator="\n")
        paths["confusion_matrix"] = str(cm_path)
        pc_path = output / "per_class_report.csv"
        _per_class_frame(validation).to_csv(pc_path, index=False,
                                            lineterminator="\n")
        paths["per_class_report"] = str(pc_path)
    if run.ablation is not None:
        ab_path = output / "feature_group_ablation.json"
        ab_path.write_text(json.dumps(run.ablation, indent=2),
                           encoding="utf-8")
        paths["ablation"] = str(ab_path)
    run.paths = paths
    return paths


def run_video_baseline_folder(features_dir, output_dir, **kwargs):
    """Load a Phase 8.3 folder, run the baselines, save the artifacts."""
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    if output.resolve() == Path(features_dir).resolve():
        raise VideoBaselineError("output_dir must differ from features_dir.")
    table, names, state = load_video_feature_table(features_dir)
    run = run_video_baselines(table, names, feature_state=state, **kwargs)
    save_video_baseline_artifacts(run, output)
    return run


def _confusion_frame(evaluation):
    cm = evaluation["confusion_matrix"]
    labels = cm["labels"]
    frame = pd.DataFrame(cm["matrix"], index=labels, columns=labels)
    frame.index.name = "true\\predicted"
    return frame


def _per_class_frame(evaluation):
    rows = [{"label": label, **values}
            for label, values in evaluation["per_class"].items()]
    return pd.DataFrame(rows, columns=["label", "precision", "recall", "f1",
                                       "support"])


def format_video_baseline_summary(summary):
    primary = summary["primary_metric"]
    lines = [f"Video baseline (Phase 8.4) - validation {primary}:"]
    for entry in summary["ranking"]:
        tag = " (reference)" if entry["is_reference"] else ""
        lines.append(f"  {entry['rank']}. {entry['model']}{tag}: "
                     f"{entry['metrics'][primary]:.4f}")
    for item in summary.get("skipped_models", []):
        lines.append(f"  skipped {item['model']}: {item['reason']}")
    lines.append(f"Recommendation: {summary['recommendation']['reason']}")
    ablation = summary.get("ablation")
    if ablation:
        lines.append(f"Feature-group ablation ({ablation['model']}):")
        for entry in ablation["ranking"]:
            lines.append(f"  {entry['rank']}. {entry['groups']} "
                         f"({entry['n_features']} features): "
                         f"{entry['metrics'][ablation['primary_metric']]:.4f}")
    return "\n".join(lines)


def _csv_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.video.video_baseline",
        description="Phase 8.4 video classification baseline on Phase 8.3 "
                    "clip features (Stage 7.4 models). Validation only.")
    parser.add_argument("features_dir", help="Phase 8.3 output folder.")
    parser.add_argument("--output", required=True,
                        help="New or empty output folder.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help=f"Comma list from {','.join(SUPPORTED_MODELS)}.")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help=f"Comma list from {','.join(SUPPORTED_METRICS)}.")
    parser.add_argument("--primary-metric", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=("none", "balanced"),
                        default="none")
    parser.add_argument("--feature-groups", default=None,
                        help=f"Comma list from {','.join(FEATURE_GROUPS)} "
                             "(default: all).")
    parser.add_argument("--ablation", action="store_true",
                        help="Also fit one model per feature group.")
    parser.add_argument("--ablation-model", default="logistic_regression",
                        choices=SUPPORTED_MODELS)
    parser.add_argument("--no-reference", action="store_true",
                        help="Do not add the majority-class reference.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run = run_video_baseline_folder(
            args.features_dir, args.output,
            models=_csv_list(args.models), metrics=_csv_list(args.metrics),
            primary_metric=args.primary_metric, seed=args.seed,
            class_weight=(None if args.class_weight == "none"
                          else args.class_weight),
            include_reference=not args.no_reference,
            feature_groups=(_csv_list(args.feature_groups)
                            if args.feature_groups else None),
            ablation=args.ablation, ablation_model=args.ablation_model)
    except (ValueError, TypeError, ImportError, FileExistsError,
            FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_video_baseline_summary(run.summary))
    print(f"Output: {args.output}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
