"""Metric names, model selection and report files of the end-to-end pipelines.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.media_common.baseline import (
    PREDICTION_COLUMN,
    RECOMMENDATION_MARGIN,
    SUPPORTED_METRICS,
    _json_safe,
)

PHASE = "7.6"
REFIT_MODES = ("train_valid", "train")
FAMILY_COMPLEXITY = {"reference": 0, "baseline": 1, "neural": 2}
MIN_VALID_FILES_CAUTION = 30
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


def resolve_metric(name):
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
    resolved = list(dict.fromkeys(resolve_metric(m) for m in metrics))
    if not resolved:
        raise ValueError("At least one metric is required.")
    primary = resolve_metric(primary_metric) if primary_metric else resolved[0]
    if primary in resolved:
        resolved.remove(primary)
    return [primary] + resolved


def select_model(candidates, primary_metric, min_improvement=0.01, reference=None,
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
    primary_metric = resolve_metric(primary_metric)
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


def _check_output(output_dir):
    output = Path(output_dir)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is a file: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}. Choose a new folder; "
                              "nothing is overwritten.")
    return output
