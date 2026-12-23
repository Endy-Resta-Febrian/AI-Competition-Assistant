"""Helpers for optional PyTorch models: devices, seeds, holdout split and the
comparison of a neural report with a baseline report.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.media_common.baseline import _json_safe

PHASE = "7.5"
SUPPORTED_DEVICES_HINT = "'auto', 'cpu', 'cuda' or 'cuda:<index>'"
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard "
    "performance. A small CNN trained from scratch without pretraining "
    "usually does not beat the classical baseline on small datasets."
)


def _versions(torch=None):
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__, "torch": None, "cuda": None}
    if torch is not None:
        versions["torch"] = str(torch.__version__)
        versions["cuda"] = getattr(torch.version, "cuda", None)
    return versions


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and math.isfinite(float(value)))


def _validate_device_string(device):
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")
    value = device.strip().lower()
    if value in ("auto", "cpu", "cuda") or re.fullmatch(r"cuda:\d+", value):
        return value
    raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")


def _check_local_path(name, value):
    if value is None:
        return
    text = str(value)
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        raise ValueError(f"{name} must be a local file path; URLs are not allowed "
                         "(nothing is downloaded).")
    if not text.strip():
        raise ValueError(f"{name} must not be empty.")


def _resolve_device(torch, requested):
    value = _validate_device_string(requested)
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use device='cpu' or 'auto'.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {value}")
    return device


def _set_seed(torch, seed, deterministic):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _holdout_split(file_keys, file_labels, fraction, seed):
    """Split unique TRAIN file keys into fit / holdout (grouped by file)."""
    from sklearn.model_selection import train_test_split

    keys = np.asarray(file_keys, dtype=object)
    labels = np.asarray(file_labels, dtype=object)
    n_holdout = max(1, int(round(len(keys) * fraction)))
    counts = pd.Series(labels).value_counts()
    stratify = labels if (counts.min() >= 2 and n_holdout >= len(counts)
                          and len(keys) - n_holdout >= len(counts)) else None
    fit_keys, holdout_keys = train_test_split(
        keys, test_size=n_holdout, random_state=seed, stratify=stratify)
    return set(fit_keys.tolist()), set(holdout_keys.tolist()), stratify is not None


class _PrecomputedScores:
    """Adapter so the Phase 7.4 prediction-table code can be reused."""

    score_type = "probability"

    def __init__(self, classes, scores):
        self.classes_ = list(classes)
        self._scores = scores

    def scores(self, frame):
        if len(frame) != len(self._scores):
            raise ValueError("Score rows do not match the frame.")
        return self._scores


def load_baseline_report(path, model=None):
    """Read a Phase 7.4 ``baseline_report.json`` or pick one from an output folder.

    For a folder, ``model`` selects the sub-folder; by default the
    recommended model of ``comparison.json`` is used, else the best ranked
    model that is not the majority reference.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if not path.is_dir():
        raise FileNotFoundError(f"Phase 7.4 report or folder not found: {path}")
    if model is None:
        comparison_path = path / "comparison.json"
        if not comparison_path.is_file():
            raise FileNotFoundError(f"comparison.json not found in {path}; pass model=.")
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        model = (comparison.get("recommendation") or {}).get("model")
        if not model:
            ranked = [e for e in comparison.get("ranking", []) if not e.get("is_reference")]
            if not ranked:
                raise ValueError("comparison.json lists no non-reference model.")
            model = ranked[0]["model"]
    report_path = path / str(model) / "baseline_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"baseline_report.json not found for model {model!r} in {path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def compare_with_baseline(baseline_report, neural_report, metrics=None):
    """Compare a Phase 7.4 baseline report with a Phase 7.5 neural report.

    Both must come from the same validation split. Different row counts,
    evaluation level, target, valid label distribution, or Phase 7.3
    ``config_id`` are listed as warnings and ``comparable`` is false.
    """
    for name, report in (("baseline_report", baseline_report), ("neural_report", neural_report)):
        if not isinstance(report, dict) or "validation" not in report:
            raise ValueError(f"{name} must be a report dict with a 'validation' section.")
    base_metrics = baseline_report["validation"]["metrics"]
    neural_metrics = neural_report["validation"]["metrics"]
    if metrics is None:
        metrics = [name for name in base_metrics if name in neural_metrics]
    elif isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("The reports share no metric.")
    missing = [m for m in metrics if m not in base_metrics or m not in neural_metrics]
    if missing:
        raise ValueError(f"Metrics missing from a report: {missing}")
    warnings_list = []
    checks = (
        ("valid rows", (baseline_report.get("rows") or {}).get("valid"),
         (neural_report.get("rows") or {}).get("valid")),
        ("valid segments", (baseline_report.get("segments") or {}).get("valid"),
         (neural_report.get("segments") or {}).get("valid")),
        ("evaluation level", baseline_report.get("evaluation_level"),
         neural_report.get("evaluation_level")),
        ("target column", baseline_report.get("target_column"), neural_report.get("target_column")),
        ("valid label distribution",
         (baseline_report.get("label_distribution") or {}).get("valid"),
         (neural_report.get("label_distribution") or {}).get("valid")),
        ("Phase 7.3 config_id", (baseline_report.get("features") or {}).get("config_id"),
         (neural_report.get("features") or {}).get("config_id")),
    )
    for label, left, right in checks:
        if left != right:
            warnings_list.append(f"Different {label}: baseline={left!r}, neural={right!r}")
    rows = []
    for name in metrics:
        base_value = float(base_metrics[name])
        neural_value = float(neural_metrics[name])
        rows.append({
            "metric": name, "baseline": base_value, "neural": neural_value,
            "difference": neural_value - base_value,
            "better": ("neural" if neural_value > base_value
                       else "baseline" if base_value > neural_value else "tie"),
        })
    return _json_safe({
        "phase": PHASE,
        "baseline_phase": baseline_report.get("phase"),
        "neural_phase": neural_report.get("phase"),
        "baseline_model": baseline_report.get("model"),
        "neural_model": neural_report.get("model"),
        "split": "valid",
        "comparable": not warnings_list,
        "metrics": rows,
        "warnings": warnings_list,
        "note": "A single validation split; small differences can be noise. " + DISCLAIMER,
    })
