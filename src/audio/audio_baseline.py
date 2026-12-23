"""Phase 7.4 - Classical audio classification baseline on Phase 7.3 features.

Input is the Phase 7.3 output folder (``features.csv`` +
``feature_names.json``) or an equivalent DataFrame with ``row``,
``segment``, ``split``, ``label`` and numeric feature columns
(MFCC / log-mel / spectral summary statistics).

* ``AudioBaselineConfig``: model (``majority`` reference,
  ``logistic_regression``, ``linear_svc``, ``random_forest``,
  ``lightgbm``), seed, class weighting, and model options.
* ``AudioBaselineClassifier``: ``fit`` uses TRAIN rows only. The
  ``StandardScaler`` is part of the pipeline, so its mean/std are fitted
  on train only. Prediction reads only the feature columns; a label
  column in the input is never used.
* Segment aggregation: when Phase 7.2 cut a file into chunks, the
  segment scores (probabilities, or decision scores for ``linear_svc``)
  are averaged per file and metrics are computed per file
  (``level="file"``, default) or per segment (``level="segment"``).
* ``evaluate_audio_predictions``: selected metrics (accuracy,
  balanced accuracy, macro/weighted F1, macro precision/recall), a
  per-class report, and a confusion matrix.
* ``run_audio_baseline`` / ``run_audio_baselines``: fit on train,
  evaluate on valid, predict test without test labels, rank models on a
  validation metric, compare with the majority-class reference, and give
  a simple recommendation.
* ``save_audio_baseline_artifacts`` and the CLI
  ``python -m src.audio.audio_baseline FEATURES_DIR --output OUT_DIR``.

LightGBM is optional and imported lazily; when it cannot be imported the
model is skipped with a warning. Nothing is downloaded.

Metrics are validation-split metrics on the data provided. They are not
a claim about real-world or leaderboard performance.
"""

import argparse
import sys
from pathlib import Path

from src.media_common.baseline import (  # noqa: F401  (earlier names stay importable)
    DEFAULT_METRICS,
    DEFAULT_MODELS,
    DISCLAIMER,
    LEVELS,
    PREDICTION_COLUMN,
    RECOMMENDATION_MARGIN,
    REFERENCE_MODEL,
    SUPPORTED_METRICS,
    SUPPORTED_MODELS,
    FeatureBaselineResult as AudioBaselineResult,
    FeatureClassifier as AudioBaselineClassifier,
    FeatureClassifierConfig as AudioBaselineConfig,
    _distribution,
    _file_keys,
    _json_safe,
    _predict_frame,
    _resolve_metrics,
    _split_frames,
    _text,
    aggregate_segment_scores,
    evaluate_predictions as evaluate_audio_predictions,
    lightgbm_available,
    load_feature_table,
    run_feature_baseline as run_audio_baseline,
    run_feature_baselines as run_audio_baselines,
    save_baseline_artifacts as save_audio_baseline_artifacts,
)

__all__ = [
    "DEFAULT_METRICS",
    "DEFAULT_MODELS",
    "DISCLAIMER",
    "SUPPORTED_METRICS",
    "SUPPORTED_MODELS",
    "AudioBaselineClassifier",
    "AudioBaselineConfig",
    "AudioBaselineResult",
    "aggregate_segment_scores",
    "evaluate_audio_predictions",
    "lightgbm_available",
    "load_feature_table",
    "run_audio_baseline",
    "run_audio_baselines",
    "save_audio_baseline_artifacts",
    "build_parser",
    "main",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _csv_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.audio.audio_baseline",
        description="Phase 7.4 audio classification baseline on Phase 7.3 features "
                    "(scikit-learn, optional LightGBM). Validation metrics only.")
    parser.add_argument("features_dir", help="Phase 7.3 output folder (features.csv).")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help=f"Comma list from {','.join(SUPPORTED_MODELS)}.")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help=f"Comma list from {','.join(SUPPORTED_METRICS)}.")
    parser.add_argument("--primary-metric", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--level", choices=LEVELS, default="file")
    parser.add_argument("--no-reference", action="store_true",
                        help="Do not add the majority-class reference.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        table, feature_names, state = load_feature_table(args.features_dir)
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        results, comparison = run_audio_baselines(
            table, feature_names, models=_csv_list(args.models),
            metrics=_csv_list(args.metrics), primary_metric=args.primary_metric,
            seed=args.seed,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            include_reference=not args.no_reference, level=args.level,
            feature_state=state)
        save_audio_baseline_artifacts(results, comparison, output)
    except (ValueError, TypeError, ImportError, FileExistsError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    primary = comparison["primary_metric"]
    print(f"Validation {primary} (level={args.level}):")
    for entry in comparison["ranking"]:
        tag = " (reference)" if entry["is_reference"] else ""
        print(f"  {entry['rank']}. {entry['model']}{tag}: {entry['metrics'][primary]:.4f}")
    for item in comparison["skipped_models"]:
        print(f"  skipped {item['model']}: {item['reason']}")
    print(f"Recommendation: {comparison['recommendation']['reason']}")
    print(f"Output: {output}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
