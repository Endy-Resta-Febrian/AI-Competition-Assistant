"""Evidence from local experiments and a diverse shortlist (Stage 11, Phase 11.4).

Evidence
--------
``collect_evidence`` reads, read-only, the results of experiments that
were already run on this machine (Stages 5-9 write run folders such as
``artifacts/vision/<dataset>/<run>/`` with ``run_metadata.json`` and
``validation_summary.json``) and/or an evidence file that you write by
hand (CSV or JSON with ``model``, ``metric``, ``value`` and optional
``split``, ``dataset``, ``pretrained``). Each run becomes an
``EvidenceRun``: model name, architecture family (Phase 11.2 matching),
metrics, split, dataset key, pretrained flag, training time.

``summarize_evidence`` picks one metric (given, or the first available
from ``METRIC_PRIORITY``) and one dataset (the one with the most runs, or
the given key), keeps the best run per family, and scales the families
between 0 (worst) and 1 (best). Lower-is-better metrics (loss, RMSE,
MAE, WER, ...) are inverted. With one measured family the score is the
neutral 0.5 (nothing to compare). Runs on a ``test`` split are skipped
unless allowed: choosing a model on the test split leaks the test set.

The recommender turns this into an optional ``evidence`` score component
(weight ``evidence_weight``, default 0.2, only when evidence is given;
families without a run get the neutral 0.5). Without evidence every
score is the same as in Phase 11.3.

Portfolio
---------
``build_portfolio`` picks a small, diverse shortlist from the eligible
(cleared) models: greedy by score, with a penalty for a family that is
already in the shortlist, optionally within a training-time budget
(Phase 11.3 estimates). It also names an ensembling method for the task.
UNKNOWN is still never permission: provisional models are never in the
portfolio.

Standard library only; nothing is trained or downloaded.
"""

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.model_recommendation.knowledge_base import match_family

PHASE_11_4 = "11.4"
METRIC_PRIORITY = ("macro_f1", "f1_macro", "f1", "balanced_accuracy", "accuracy", "roc_auc", "auc", "map",
                   "miou", "dice", "r2", "rmse", "mae", "mse", "log_loss", "wer", "cer")
LOWER_IS_BETTER = {"rmse", "mae", "mse", "log_loss", "wer", "cer", "loss", "validation_loss"}
METRIC_ALIASES = {"f1_macro": "macro_f1", "auc": "roc_auc", "miou": "mean_iou", "map": "map"}
MODEL_KEYS = ("model_id", "model_name", "model", "repo_id", "architecture", "backbone", "base_model",
              "checkpoint_name", "estimator")
RUN_FILES = ("run_metadata.json", "validation_summary.json", "metrics.json", "summary.json", "result.json",
             "results.json", "evaluation_summary.json")
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES = 3000
MAX_DEPTH = 8
NEUTRAL = 0.5
DEFAULT_EVIDENCE_WEIGHT = 0.2
FAMILY_PENALTY = 0.15
ENSEMBLE_METHODS = {
    "classification": "average the class probabilities (soft voting); with out-of-fold predictions, a "
                      "logistic-regression stacker",
    "regression": "mean or validation-weighted mean of the predictions; ridge stacker on out-of-fold predictions",
    "detection": "weighted boxes fusion (WBF) of the detectors' boxes",
    "segmentation": "average the per-pixel probabilities, then threshold / argmax",
    "ner": "token-level majority vote over aligned tokens",
    "asr": "pick the best single model (ensembling transcripts is rarely worth it)",
}


class EvidenceError(ValueError):
    """Invalid evidence input."""


@dataclass
class EvidenceRun:
    model: str
    family: str | None
    metrics: dict
    split: str
    dataset: str | None
    pretrained: bool | None
    training_seconds: float | None
    source: str
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class EvidenceSummary:
    metric: str | None
    higher_is_better: bool
    dataset: str | None
    family_scores: dict
    family_best: dict
    runs_used: int
    runs_total: int
    warnings: list = field(default_factory=list)
    baseline_runs: list = field(default_factory=list)

    def score_for(self, family):
        if family is None or family not in self.family_scores:
            return None
        return self.family_scores[family]

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value == value and abs(value) != float("inf") else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if number == number and abs(number) != float("inf") else None
    return None


def _metric_name(name):
    name = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    for prefix in ("val_", "validation_", "best_val_", "best_"):
        if name.startswith(prefix) and name[len(prefix):] in METRIC_PRIORITY:
            name = name[len(prefix):]
    return METRIC_ALIASES.get(name, name)


def _extract_metrics(data):
    metrics = {}
    known = set(METRIC_PRIORITY) | set(METRIC_ALIASES) | {"mean_iou"}
    for key, value in data.items():
        name = _metric_name(key)
        if name in known or METRIC_ALIASES.get(name) in known:
            number = _number(value)
            if number is not None:
                metrics[METRIC_ALIASES.get(name, name)] = number
    nested = data.get("metrics")
    if isinstance(nested, dict):
        for key, value in nested.items():
            number = _number(value if not isinstance(value, dict) else value.get("value"))
            if number is not None:
                metrics[_metric_name(key)] = number
    primary = data.get("primary_metric")
    if isinstance(primary, dict) and primary.get("name") is not None:
        number = _number(primary.get("value"))
        if number is not None:
            metrics[_metric_name(primary["name"])] = number
    return metrics


def _model_name(data):
    for key in MODEL_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _run_from_mapping(data, source, default_split="validation", folder=None):
    model = _model_name(data)
    metrics = _extract_metrics(data)
    if model is None or not metrics:
        return None
    split = str(data.get("evaluation_split") or data.get("split") or default_split).strip().lower()
    dataset = (data.get("dataset") or data.get("dataset_name") or data.get("manifest_sha256")
               or (folder.parent.name if folder is not None else None))
    pretrained = data.get("pretrained")
    if not isinstance(pretrained, bool):
        initialization = str(data.get("initialization") or "").lower()
        pretrained = False if initialization == "scratch" else True if initialization == "pretrained" else None
        if isinstance(data.get("pretrained"), str):
            text = data["pretrained"].strip().lower()
            pretrained = True if text in ("true", "yes", "1") else False if text in ("false", "no", "0") else None
    seconds = _number(data.get("training_seconds"))
    family = match_family(model)
    notes = []
    if family is None:
        notes.append("model family not recognised")
    return EvidenceRun(model=model, family=family.family if family else None, metrics=metrics, split=split,
                       dataset=str(dataset) if dataset is not None else None, pretrained=pretrained,
                       training_seconds=seconds, source=str(source), notes=notes)


def _read_json(path):
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def scan_run_folders(roots, max_files=MAX_FILES, max_depth=MAX_DEPTH):
    """Find run folders under ``roots`` and turn each into an EvidenceRun. Read-only."""
    runs, warnings = [], []
    seen_files = 0
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            warnings.append(f"evidence root not found: {root}")
            continue
        base_depth = len(root.resolve().parts)
        for current, dirs, files in os.walk(root):
            current_path = Path(current)
            if len(current_path.resolve().parts) - base_depth >= max_depth:
                dirs[:] = []
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", ".venv", "venv"))
            names = [f for f in sorted(files) if f.lower() in RUN_FILES]
            if not names:
                continue
            merged = {}
            for name in names:
                seen_files += 1
                if seen_files > max_files:
                    warnings.append(f"stopped after {max_files} files")
                    return runs, warnings
                data = _read_json(current_path / name)
                if isinstance(data, dict):
                    for key, value in data.items():
                        merged.setdefault(key, value)
            run = _run_from_mapping(merged, current_path, folder=current_path)
            if run is not None:
                runs.append(run)
    return runs, warnings


def read_evidence_file(path):
    """Read a hand-written evidence file: CSV (header row) or JSON (list of objects).

    Columns: model, metric, value (required); split, dataset, pretrained,
    training_seconds (optional). One row per model and metric.
    """
    path = Path(path)
    if not path.is_file():
        raise EvidenceError(f"evidence file not found: {path}")
    if path.suffix.lower() == ".json":
        data = _read_json(path)
        if not isinstance(data, list):
            raise EvidenceError("JSON evidence must be a list of objects")
        rows = data
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    grouped = {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise EvidenceError(f"row {index}: not an object")
        row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        model, metric, value = row.get("model"), row.get("metric"), _number(row.get("value"))
        if not isinstance(model, str) or not model.strip() or not isinstance(metric, str) or not metric.strip() \
                or value is None:
            raise EvidenceError(f"row {index}: needs model, metric, and a numeric value")
        key = (model.strip(), str(row.get("split") or "validation").strip().lower(), str(row.get("dataset") or ""))
        entry = grouped.setdefault(key, {"model": key[0], "split": key[1], "dataset": key[2] or None,
                                         "metrics": {}, "pretrained": row.get("pretrained"),
                                         "training_seconds": row.get("training_seconds")})
        entry["metrics"][_metric_name(metric)] = value
    runs = []
    for entry in grouped.values():
        run = _run_from_mapping(entry, path, default_split=entry["split"])
        if run is not None:
            run.dataset = entry["dataset"]
            runs.append(run)
    return runs


def collect_evidence(roots=(), files=()):
    runs, warnings = scan_run_folders(roots) if roots else ([], [])
    for path in files:
        runs.extend(read_evidence_file(path))
    return runs, warnings


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def summarize_evidence(runs, metric=None, dataset=None, allow_test_split=False, warnings=()):
    warnings = list(warnings)
    total = len(runs)
    usable = []
    for run in runs:
        if run.split == "test" and not allow_test_split:
            warnings.append(f"{run.model}: test-split result skipped (choosing on the test split leaks it)")
            continue
        usable.append(run)
    if metric is not None:
        metric = _metric_name(metric)
    else:
        available = {name for run in usable for name in run.metrics}
        metric = next((m for m in METRIC_PRIORITY if m in available), None)
        if metric is None and available:
            metric = sorted(available)[0]
    higher = metric not in LOWER_IS_BETTER
    with_metric = [r for r in usable if metric in r.metrics]
    if dataset is None and with_metric:
        counts = {}
        for run in with_metric:
            counts[run.dataset] = counts.get(run.dataset, 0) + 1
        dataset = max(counts, key=lambda d: (counts[d], str(d)))
        if len(counts) > 1:
            warnings.append(f"runs from {len(counts)} datasets; only '{dataset}' is compared "
                            "(give --evidence-dataset to choose)")
    chosen = [r for r in with_metric if r.dataset == dataset]
    best = {}
    for run in chosen:
        if run.family is None:
            continue
        value = run.metrics[metric]
        current = best.get(run.family)
        if current is None or (value > current["value"] if higher else value < current["value"]):
            best[run.family] = {"value": value, "model": run.model, "pretrained": run.pretrained,
                                "source": run.source}
    scores = {}
    if best:
        values = [b["value"] for b in best.values()]
        low, high = min(values), max(values)
        for family, entry in best.items():
            if high == low:
                scores[family] = NEUTRAL
            else:
                scaled = (entry["value"] - low) / (high - low)
                scores[family] = round(scaled if higher else 1 - scaled, 4)
        if len(best) == 1:
            warnings.append("only one model family has local results: nothing to compare (neutral 0.5)")
    baseline_runs = [{"model": r.model, "value": r.metrics[metric], "pretrained": r.pretrained}
                     for r in chosen if r.family is None]
    return EvidenceSummary(metric=metric, higher_is_better=higher, dataset=dataset, family_scores=scores,
                           family_best=best, runs_used=len(chosen), runs_total=total, warnings=warnings,
                           baseline_runs=baseline_runs)


# ---------------------------------------------------------------------------
# portfolio
# ---------------------------------------------------------------------------

def _hours(item):
    plan = item.training_plan if not isinstance(item, dict) else item.get("training_plan")
    if not isinstance(plan, dict):
        return None
    return (plan.get("time_estimate") or {}).get("hours_total")


def build_portfolio(items, size=3, time_budget_hours=None, task=None):
    """Greedy diverse shortlist from eligible ``ModelRecommendation`` items (best first)."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise EvidenceError("portfolio size must be an integer >= 0")
    if time_budget_hours is not None and (isinstance(time_budget_hours, bool)
                                          or not isinstance(time_budget_hours, (int, float))
                                          or time_budget_hours <= 0):
        raise EvidenceError("time budget must be a positive number of hours")
    remaining = list(items)
    members, skipped, notes = [], [], []
    used_hours = 0.0
    family_count = {}
    while remaining and len(members) < size:
        def adjusted(item):
            return item.score - FAMILY_PENALTY * family_count.get(item.family or item.repo_id, 0)

        remaining.sort(key=lambda i: (-adjusted(i), i.repo_id.lower()))
        item = remaining.pop(0)
        hours = _hours(item)
        if time_budget_hours is not None and hours is not None and used_hours + hours > time_budget_hours:
            skipped.append({"repo_id": item.repo_id, "reason": f"about {hours:g} h does not fit the remaining "
                                                               f"{time_budget_hours - used_hours:g} h"})
            continue
        if hours is None and time_budget_hours is not None:
            notes.append(f"{item.repo_id}: training time unknown, not counted in the budget")
        key = item.family or item.repo_id
        members.append({"repo_id": item.repo_id, "family": item.family, "score": item.score,
                        "adjusted_score": round(adjusted(item), 4), "hours": hours,
                        "same_family_before": family_count.get(key, 0)})
        family_count[key] = family_count.get(key, 0) + 1
        used_hours += hours or 0.0
    families = {m["family"] or m["repo_id"] for m in members}
    if len(members) > 1 and len(families) < len(members):
        notes.append("not enough different families among the eligible models; the shortlist repeats a family")
    method = ENSEMBLE_METHODS.get(task or "", ENSEMBLE_METHODS["classification"])
    if len(members) < 2:
        method = "single model (fewer than 2 members)"
    return {"phase": PHASE_11_4, "size": size, "time_budget_hours": time_budget_hours,
            "members": members, "total_hours": round(used_hours, 2), "distinct_families": len(families),
            "ensemble_method": method, "skipped": skipped, "notes": notes}
