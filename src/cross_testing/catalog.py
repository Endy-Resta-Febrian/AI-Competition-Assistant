"""Scenario catalog for cross-dataset and cross-modality testing (Stage 17, Phase 17.1).

A scenario says which kind of competition data the assistant must handle:
the modality (tabular, text, image, audio, video, multimodal), the task
(binary or multiclass classification, regression), the metric, the columns
and the edge cases it carries (missing values, imbalance, unicode text, ...).
Phase 17.1 writes a small, deterministic synthetic dataset for every
scenario (``fixtures.py``); later phases run the existing stages on them.

The catalog is plain data in this file. It reads nothing and writes nothing.
"""

PHASE_17_1 = "17.1"
CATALOG_SCHEMA = "aica-cross-catalog/1"

MODALITIES = ("tabular", "text", "image", "audio", "video", "multimodal")
TASKS = ("binary_classification", "multiclass_classification", "regression")
METRICS = {
    "binary_classification": ("accuracy", "f1", "roc_auc"),
    "multiclass_classification": ("accuracy", "f1_macro"),
    "regression": ("rmse", "mae", "r2"),
}
EDGE_CASES = (
    "missing_values", "categorical", "imbalanced", "constant_column", "duplicate_rows",
    "high_cardinality", "unicode_text", "short_text", "media_files", "mixed_modalities",
    "string_labels", "numeric_labels", "outliers",
)


class CatalogError(ValueError):
    """A scenario is unknown or the catalog is not valid."""


def _s(scenario_id, modality, task, metric, target, train_rows, test_rows, edge_cases, description, classes=None):
    return {
        "id": scenario_id,
        "modality": modality,
        "task": task,
        "metric": metric,
        "id_column": "id",
        "target": target,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "classes": list(classes) if classes else [],
        "edge_cases": sorted(edge_cases),
        "description": description,
    }


SCENARIOS = (
    _s("tab-binary-basic", "tabular", "binary_classification", "accuracy", "label", 120, 40,
       ["numeric_labels"], "Numeric features, a clean 0/1 target.", classes=("0", "1")),
    _s("tab-multiclass-basic", "tabular", "multiclass_classification", "f1_macro", "species", 150, 45,
       ["string_labels"], "Three balanced string classes from four numeric features.",
       classes=("alpha", "beta", "gamma")),
    _s("tab-regression-basic", "tabular", "regression", "rmse", "price", 120, 40,
       ["outliers"], "Linear numeric target with a few outliers."),
    _s("tab-binary-missing", "tabular", "binary_classification", "f1", "churn", 140, 40,
       ["missing_values", "categorical", "string_labels"],
       "Empty cells in numeric and categorical columns; yes/no target.", classes=("no", "yes")),
    _s("tab-multiclass-imbalanced", "tabular", "multiclass_classification", "f1_macro", "grade", 160, 50,
       ["imbalanced", "numeric_labels"], "Four classes, the rarest under 10 percent of rows.",
       classes=("0", "1", "2", "3")),
    _s("tab-regression-messy", "tabular", "regression", "mae", "target", 130, 40,
       ["constant_column", "duplicate_rows", "high_cardinality", "categorical"],
       "A constant column, repeated rows and an id-like text column."),
    _s("text-binary-sentiment", "text", "binary_classification", "accuracy", "sentiment", 120, 40,
       ["string_labels"], "Short English reviews, positive or negative.", classes=("negative", "positive")),
    _s("text-multiclass-unicode", "text", "multiclass_classification", "f1_macro", "topic", 120, 36,
       ["unicode_text", "short_text", "string_labels"],
       "Indonesian and accented text, three topics, some very short rows.", classes=("ekonomi", "olahraga", "teknologi")),
    _s("image-multiclass-shapes", "image", "multiclass_classification", "accuracy", "label", 36, 12,
       ["media_files", "string_labels"], "16x16 PNG images of three colours.", classes=("blue", "green", "red")),
    _s("audio-binary-tones", "audio", "binary_classification", "accuracy", "label", 24, 8,
       ["media_files", "string_labels"], "Short 8 kHz WAV tones, low or high pitch.", classes=("high", "low")),
    _s("video-binary-motion", "video", "binary_classification", "accuracy", "label", 12, 4,
       ["media_files", "string_labels"], "Tiny uncompressed AVI clips, a dot moving across or down.",
       classes=("down", "across")),
    _s("multimodal-binary", "multimodal", "binary_classification", "f1", "label", 40, 12,
       ["media_files", "mixed_modalities", "missing_values", "numeric_labels"],
       "Numeric, text and image columns in one table.", classes=("0", "1")),
)


def validate_catalog(scenarios=SCENARIOS):
    """Return a list of problems (empty when the catalog is valid)."""
    problems = []
    seen = set()
    for item in scenarios:
        sid = item.get("id")
        if not sid or sid in seen:
            problems.append(f"duplicate or empty id: {sid!r}")
        seen.add(sid)
        if item.get("modality") not in MODALITIES:
            problems.append(f"{sid}: unknown modality {item.get('modality')!r}")
        task = item.get("task")
        if task not in TASKS:
            problems.append(f"{sid}: unknown task {task!r}")
        elif item.get("metric") not in METRICS[task]:
            problems.append(f"{sid}: metric {item.get('metric')!r} does not fit {task}")
        for case in item.get("edge_cases", []):
            if case not in EDGE_CASES:
                problems.append(f"{sid}: unknown edge case {case!r}")
        classes = item.get("classes", [])
        if task == "regression" and classes:
            problems.append(f"{sid}: regression has classes")
        if task == "binary_classification" and len(classes) != 2:
            problems.append(f"{sid}: binary needs 2 classes")
        if task == "multiclass_classification" and len(classes) < 3:
            problems.append(f"{sid}: multiclass needs 3 or more classes")
        if not (0 < item.get("test_rows", 0) <= item.get("train_rows", 0)):
            problems.append(f"{sid}: row counts not valid")
        if item.get("target") == item.get("id_column"):
            problems.append(f"{sid}: target equals id column")
    return problems


def list_scenarios(modality=None, task=None, tag=None):
    """Scenarios that match every given filter (copies; the catalog is not changed)."""
    for value, allowed, name in ((modality, MODALITIES, "modality"), (task, TASKS, "task"), (tag, EDGE_CASES, "edge case")):
        if value is not None and value not in allowed:
            raise CatalogError(f"unknown {name}: {value!r} (choose from {', '.join(allowed)})")
    out = []
    for item in SCENARIOS:
        if modality and item["modality"] != modality:
            continue
        if task and item["task"] != task:
            continue
        if tag and tag not in item["edge_cases"]:
            continue
        out.append(dict(item, classes=list(item["classes"]), edge_cases=list(item["edge_cases"])))
    return out


def get_scenario(scenario_id):
    for item in SCENARIOS:
        if item["id"] == scenario_id:
            return dict(item, classes=list(item["classes"]), edge_cases=list(item["edge_cases"]))
    raise CatalogError(f"unknown scenario: {scenario_id!r}")


def coverage(scenarios=None):
    """Modality x task matrix with scenario counts, plus the modalities or tasks no scenario covers."""
    scenarios = SCENARIOS if scenarios is None else scenarios
    matrix = {m: {t: 0 for t in TASKS} for m in MODALITIES}
    cases = {c: 0 for c in EDGE_CASES}
    for item in scenarios:
        matrix[item["modality"]][item["task"]] += 1
        for case in item["edge_cases"]:
            cases[case] += 1
    return {
        "schema": CATALOG_SCHEMA,
        "scenarios": len(scenarios),
        "matrix": matrix,
        "edge_cases": cases,
        "modalities_missing": [m for m in MODALITIES if not any(matrix[m].values())],
        "tasks_missing": [t for t in TASKS if not any(matrix[m][t] for m in MODALITIES)],
    }


def render_coverage(cov):
    width = max(len(m) for m in MODALITIES)
    lines = ["Coverage (scenarios per modality and task)",
             " " * width + "  " + "  ".join(f"{t.split('_')[0]:>10}" for t in TASKS)]
    for m in MODALITIES:
        lines.append(f"{m:<{width}}  " + "  ".join(f"{cov['matrix'][m][t]:>10}" for t in TASKS))
    lines.append(f"Total scenarios: {cov['scenarios']}")
    lines.append("Edge cases: " + ", ".join(f"{c} {n}" for c, n in cov["edge_cases"].items() if n))
    if cov["modalities_missing"]:
        lines.append("Modalities without a scenario: " + ", ".join(cov["modalities_missing"]))
    if cov["tasks_missing"]:
        lines.append("Tasks without a scenario: " + ", ".join(cov["tasks_missing"]))
    return "\n".join(lines)
