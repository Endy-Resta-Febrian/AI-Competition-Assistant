"""K-fold scores for the end-to-end text, audio, video and multimodal pipelines.

One train/valid split gives one number that depends on which files happened to
be in valid. Here every labelled file is predicted once by a model that did not
see it. All models get the same folds, and files that belong together (one
person, identical content) are never on both sides.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HINT = "Score from one split only; --folds 5 scores every labelled file (about 5 times the training)."


def check_folds(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0 or value == 1:
        raise ValueError("folds must be 0 (one split) or an int >= 2.")
    return int(value)


def _together(links, rows):
    """One number per row; rows that share a non-empty key in any list get the same number."""
    parent = list(range(rows))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for keys in links:
        first = {}
        for row, key in enumerate(keys):
            if key is None or not str(key).strip():
                continue
            parent[find(row)] = find(first.setdefault(str(key).strip(), row))
    return np.array([find(row) for row in range(rows)])


def assign_folds(labels, links, folds, seed=42):
    """Fold number per row, stratified by label. Returns ``(numbers, warnings)``."""
    labels = np.array([str(label) for label in labels], dtype=object)
    groups = _together(links, len(labels))
    if len(set(groups)) < folds:
        raise ValueError(f"{folds} folds need at least {folds} independent files or groups; "
                         f"this data has {len(set(groups))}.")
    notes = []
    rare = sorted(label for label in set(labels) if len(set(groups[labels == label])) < folds)
    if rare:
        notes.append(f"Classes with fewer than {folds} independent files are missing from some folds: {rare}")
    largest = max(pd.Series(labels).value_counts())
    if largest < folds:
        raise ValueError(f"No class has {folds} files; use fewer folds.")
    numbers = np.empty(len(labels), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(seed))
    for number, (_, held) in enumerate(splitter.split(labels, labels, groups)):
        numbers[held] = number
    for number in range(folds):
        held = numbers == number
        if not held.any() or len(set(labels[~held])) < 2:
            raise ValueError(f"The files cannot be divided into {folds} folds that all have training "
                             "files of two classes; use fewer folds.")
    return numbers, notes


def cross_validate(labels, links, folds, seed, run_fold, evaluate, target_column="label",
                   prediction_column="prediction"):
    """Score every model on the files it did not see.

    ``run_fold(held)`` gets a mask of the held-out rows and returns the predictions
    of those rows per model name. ``evaluate(true, predicted)`` returns the metrics.
    ``metrics`` is the score of all held-out predictions together; ``mean`` and
    ``std`` say how much it moves between folds.
    """
    numbers, notes = assign_folds(labels, links, folds, seed)
    parts = {}
    for number in range(folds):
        for name, frame in run_fold(numbers == number).items():
            parts.setdefault(name, {})[number] = frame.assign(fold=number + 1)
    scores, predictions = {}, {}
    for name, found in parts.items():
        if len(found) < folds:
            notes.append(f"{name} did not finish in every fold and has no fold score.")
            continue
        together = pd.concat(found.values(), ignore_index=True)
        by_fold = [evaluate(frame[target_column].tolist(), frame[prediction_column].tolist())
                   for frame in found.values()]
        predictions[name] = together
        scores[name] = {
            "metrics": evaluate(together[target_column].tolist(), together[prediction_column].tolist()),
            "mean": {metric: float(np.mean([fold[metric] for fold in by_fold])) for metric in by_fold[0]},
            "std": {metric: float(np.std([fold[metric] for fold in by_fold], ddof=1)) for metric in by_fold[0]},
            "by_fold": by_fold,
        }
    return {"folds": folds, "seed": int(seed), "scores": scores, "predictions": predictions, "warnings": notes}


def use_fold_scores(candidates, validated):
    """The candidates with their fold score; the score of the single split stays beside it."""
    return [{**item, "split_metrics": item["metrics"], "metrics": validated["scores"][item["name"]]["metrics"]}
            for item in candidates if item["name"] in validated["scores"]]


def fold_cautions(validated, ranking, metric):
    """Whether the first model is really ahead of the second, judged by the differences per fold."""
    if len(ranking) < 2:
        return []
    first, second = (validated["scores"][entry["name"]]["by_fold"] for entry in ranking[:2])
    gaps = np.array([a[metric] - b[metric] for a, b in zip(first, second)])
    error = gaps.std(ddof=1) / np.sqrt(len(gaps))
    if gaps.mean() > 2 * error:
        return []
    return [f"'{ranking[0]['name']}' and '{ranking[1]['name']}' differ by {gaps.mean():+.4f} {metric} per fold, "
            "which can be chance."]


def fold_report(validated):
    """The part of the result that belongs in a JSON report."""
    return {key: value for key, value in validated.items() if key != "predictions"}


def fold_note(report, name, metric):
    """Text behind a score in a summary, empty without folds."""
    score = ((report.get("cross_validation") or {}).get("scores") or {}).get(name)
    return "" if not score else f"  (per fold {score['mean'][metric]:.4f} ± {score['std'][metric]:.4f})"


def fold_split(table, rows, held, column="split"):
    """A copy of ``table`` in which ``rows[held]`` is valid, the other ``rows`` train, and the rest unused."""
    part = table.copy()
    part[column] = "unused"
    part.loc[rows[~held], column] = "train"
    part.loc[rows[held], column] = "valid"
    return part
