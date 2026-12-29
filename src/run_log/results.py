"""Find the score and the submission that a command has just written."""
import csv
import hashlib
import json
import os
from pathlib import Path

OUTPUTS = ("output", "out", "output_dir", "run")
TRAINED = ("run", "model", "source")        # where a predict command reads its model
MAX_ENTRIES, MAX_DEPTH = 20000, 3
MAIN_METRICS = ("macro_f1", "f1", "accuracy", "rmse", "mae", "r2")


def _score(metric, value, **others):
    others = {k: v for k, v in others.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {"metric": metric, "value": float(value), "others": others}


def from_metrics(metrics, primary=None):
    """A score from {name: number}; the main one is ``primary`` or the best known name."""
    numbers = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not numbers:
        return None
    lower = {k.lower(): k for k in numbers}
    name = primary if primary in numbers else next((lower[m] for m in MAIN_METRICS if m in lower), next(iter(numbers)))
    return _score(name, numbers[name], **{k: v for k, v in numbers.items() if k != name})


def _report(r):
    """The ``report.json`` files of the project; every module has its own layout."""
    if "macro_f1_choice_on_other_folds" in r:                                       # blend of fold runs
        return _score("macro_f1", r["macro_f1_choice_on_other_folds"], accuracy=r["out_of_fold"].get("accuracy"))
    if "out_of_fold_with_limits" in r:                                              # panoptic segmentation
        return _score("pq", max(r["out_of_fold"]["pq"], r["out_of_fold_with_limits"]["pq"]))
    if "out_of_fold" in r:                                                          # fold runs of images and texts
        best = max(r["out_of_fold"], r.get("out_of_fold_tuned") or r["out_of_fold"], key=lambda s: s["macro_f1"])
        return _score("macro_f1", best["macro_f1"], accuracy=best.get("accuracy"))
    if "constant_answer_score" in r:                                                # pretrained features
        best = r["candidates"][0]
        return _score(r["metric"], best["score"], accuracy=best["accuracy"], one_answer=r["constant_answer_score"])
    if "validation" in r:                                                           # few-shot cipher
        kinds = r["validation"]
        name = "new_machine" if "new_machine" in kinds else next(iter(kinds))
        return _score(f"accuracy_at_2 ({name})", kinds[name]["accuracy_at_2"],
                      baseline=kinds[name].get("baseline_accuracy_at_2"))
    if "majority" in r:                                                             # image baseline
        return from_metrics(r["model"], r["config"]["metric"])
    return None


def _exam_cheating(r):
    best = next(c for c in r["candidates"] if (c["features"], c["model"]) == (r["features"], r["model"]))
    return _score(r["metric"], max(best["score"], best["tuned"]), accuracy=best["accuracy"],
                  one_answer=r["always_cheat_score"])


def _task(r):
    m = r["metrics"]
    # The half-split value is not tuned on the rows it is measured on.
    name = next((n for n in ("macro_f1_tuned_half_split", "macro_f1_tuned") if n in m), None)
    return from_metrics(m, name)


def _pipeline(r):
    config = r.get("config") or {}
    primary = config.get("primary_metric") or next(iter(config.get("metrics") or []), None)
    metrics = (r.get("evaluation") or {}).get("metrics") or r.get("valid_evaluation") or _nlp_metrics(r)
    return from_metrics(metrics, primary) if metrics else None


def _nlp_metrics(r):
    name = r["recommendation"]["recommended"]["name"]
    return next(c["metrics"] for c in r["candidates"] if c["name"] == name)


def _shared(r):
    return from_metrics(r["metrics"], (r.get("primary") or {}).get("name"))


READERS = {"report.json": _report, "model.json": _exam_cheating, "valid_report.json": _task,
           "pipeline_report.json": _pipeline, "validation_summary.json": _shared}


def read_score(path):
    """Score of one result file, or None when the file is something else."""
    try:
        return READERS[Path(path).name](json.loads(Path(path).read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
        return None


def _files(base, since):
    """Files at most three folders deep and not older than ``since``, newest last."""
    base, found, seen = Path(base), [], 0
    for folder, folders, names in os.walk(base):
        if len(Path(folder).relative_to(base).parts) >= MAX_DEPTH:
            folders.clear()
        seen += len(names) + len(folders)
        for name in names:
            if name in READERS or name == "submission.csv":
                path = Path(folder) / name
                changed = path.stat().st_mtime
                if changed >= since:
                    found.append((changed, path))
        if seen > MAX_ENTRIES:
            break
    return [p for _, p in sorted(found)]


def _submission(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = sum(1 for _ in csv.reader(handle)) - 1
    return {"file": str(Path(path).resolve()), "rows": rows,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def collect(settings, since):
    """(score, submission) written after ``since`` by a command with these settings."""
    since -= 2                                      # some disks store the time in steps of two seconds
    score = submission = None
    for key in OUTPUTS:
        value = settings.get(key)
        if not isinstance(value, (str, Path)):
            continue
        path = Path(value)
        if path.is_file() and path.suffix.lower() == ".csv" and path.stat().st_mtime >= since:
            submission = submission or _submission(path)
        elif path.is_dir():
            for found in _files(path, since):
                if found.name == "submission.csv":
                    submission = _submission(found)
                else:
                    score = read_score(found) or score
    if submission and not score:
        for key in TRAINED:
            value = settings.get(key)
            if isinstance(value, str) and Path(value).is_dir():
                score = next(filter(None, (read_score(Path(value) / name) for name in READERS)), None)
                if score:
                    break
    return score, submission
