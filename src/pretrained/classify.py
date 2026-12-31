"""Compare feature sets on the same folds, keep the best and predict the test set.

Every feature set gets a logistic regression; with several sets the mean of
their probabilities is a candidate too. The strength of the regularization is
chosen for each fold on the other folds, so it does not flatter the score.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.pretrained.extract import load_features
from src.vision.classification_baseline import scores
from src.vision.fold_finetune import submission_table, write_submission

STRENGTHS = (0.0003, 0.003, 0.03, 0.3)
METRICS = ("macro_f1", "accuracy", "f1")
MEAN = "mean of all"
MAX_WORKERS = 8                 # every worker holds a copy of the training rows


def make_score(metric, classes, positive=None):
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if metric != "f1":
        return lambda y, p: scores(y, p, classes)[metric]
    if len(classes) != 2 or positive not in classes:
        raise ValueError(f"The metric f1 needs two classes and --positive, one of {classes}")
    k = classes.index(positive)

    def f1(y, p):
        y, p = np.asarray(y) == k, np.asarray(p) == k
        return float(2 * (y & p).sum() / max(1, y.sum() + p.sum()))
    return f1


def _classifier(strength):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=strength, class_weight="balanced", max_iter=2000))


def _one_thread():
    """One thread inside the matrix library.

    The matrices here are small: with several threads the cores mostly wait for
    each other, which made one training up to 25 times slower.
    """
    from threadpoolctl import threadpool_limits
    return threadpool_limits(1)


def make_folds(y, groups, folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.full(len(y), -1)
    for k, (_, held) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
                                  .split(y, y, groups)):
        fold[held] = k
    for k in range(folds):
        if not (fold == k).any() or len(set(y[fold != k])) < len(set(y)):
            raise ValueError(f"{len(set(groups))} groups are too few for {folds} folds.")
    return fold


def out_of_fold(X, y, fold, score):
    """(probabilities, strength chosen on all folds) for one feature set."""
    k, classes = fold.max() + 1, y.max() + 1
    table = np.zeros((len(STRENGTHS), len(y), classes))

    def train(job):
        i, f = job
        held = fold == f
        table[i, held] = _classifier(STRENGTHS[i]).fit(X[~held], y[~held]).predict_proba(X[held])
    jobs = [(i, f) for i in range(len(STRENGTHS)) for f in range(k)]
    with _one_thread(), ThreadPoolExecutor(
            min(MAX_WORKERS, os.cpu_count() or 1), initializer=_one_thread) as pool:  # OpenMP counts per thread
        list(pool.map(train, jobs))
    predicted = table.argmax(2)

    def best(rows):
        return int(np.argmax([score(y[rows], p[rows]) for p in predicted]))
    result = np.zeros((len(y), classes))
    for f in range(k):
        held = fold == f
        result[held] = table[best(~held), held]
    return result, STRENGTHS[best(np.ones(len(y), bool))]


def _names(metas):
    names = [f"{m['model']}" for m in metas]
    if len(set(names)) != len(names):
        raise ValueError(f"The same model is given twice: {names}")
    return names


def _groups(meta, rows, log):
    if any(r["group"] for r in rows):
        return [r["group"] for r in rows], "given"
    if meta["media"] == "videos":
        log("WARNING: every video counts as independent. If the same person or scene is in several "
            "videos, extract with --group-from-folder or --group-column, otherwise the score is too high.")
        return list(range(len(rows))), "none"
    if meta["media"] == "audio":
        log("WARNING: every sound file counts as independent, only equal files stay together. If the same "
            "speaker or recording is in several files, extract with --group-from-folder or --group-column, otherwise the "
            "score is too high.")
        return [hashlib.sha256((Path(meta["root"]) / r["item"]).read_bytes()).hexdigest() for r in rows], "copies"
    from src.vision.image_groups import group_images
    log("Looking for copies of one photo ...")
    return group_images([Path(meta["root"]) / r["item"] for r in rows]).tolist(), "copies"


def run_compare(folders, output, metric="macro_f1", positive=None, folds=5, repeats=None,
                seed=42, log=print):
    import joblib
    import sklearn

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    loaded = [load_features(f) for f in folders]
    names = _names([m for m, _, _ in loaded])
    first = [(r["item"], r["label"], r["group"]) for r in loaded[0][1]]
    for (_, rows, _), name in zip(loaded, names):
        if [(r["item"], r["label"], r["group"]) for r in rows] != first:
            raise ValueError(f"{name} was extracted from other files or labels than {names[0]}")
    usable = np.all([np.isfinite(t).all(1) for _, _, t in loaded], axis=0)
    rows = [r for r, ok in zip(loaded[0][1], usable) if ok]
    if not all(r["label"] for r in rows):
        raise ValueError("These features have no labels; extract the train folder with --labeled or --labels.")
    tables = [t[usable] for _, _, t in loaded]
    classes = sorted({r["label"] for r in rows})
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    score = make_score(metric, classes, positive)
    y = np.array([classes.index(r["label"]) for r in rows])
    groups, source = _groups(loaded[0][0], rows, log)
    repeats = repeats or (3 if len(y) < 2000 else 1)
    log(f"{len(y)} items {dict(Counter(r['label'] for r in rows))}, {len(set(groups))} groups"
        + (f", {int((~usable).sum())} unreadable left out" if not usable.all() else ""))

    results = {name: [] for name in names}
    if len(names) > 1:
        results[MEAN] = []
    strengths, sums = {}, {name: 0 for name in results}
    for repeat in range(repeats):
        fold = make_folds(y, groups, folds, seed + repeat)
        found = {}
        for name, table in zip(names, tables):
            found[name], strength = out_of_fold(table, y, fold, score)
            strengths.setdefault(name, []).append(strength)
        if len(names) > 1:
            found[MEAN] = np.mean([found[n] for n in names], axis=0)
        for name, probability in found.items():
            sums[name] = sums[name] + probability / repeats
            results[name].append({"score": score(y, probability.argmax(1)),
                                  "accuracy": float((probability.argmax(1) == y).mean())})
    candidates = [{"features": name, "score": float(np.mean([r["score"] for r in runs])),
                   "score_std": float(np.std([r["score"] for r in runs])),
                   "accuracy": float(np.mean([r["accuracy"] for r in runs]))}
                  for name, runs in results.items()]
    candidates.sort(key=lambda c: -c["score"])
    best = candidates[0]["features"]
    used = names if best == MEAN else [best]
    top = Counter(y.tolist()).most_common(1)[0][0]
    constant = max(score(y, np.full(len(y), k)) for k in range(len(classes)))
    probability = sums[best]
    fitted = {}
    for name, table in zip(names, tables):
        if name in used:
            middle = sorted(strengths[name])[len(strengths[name]) // 2]
            with _one_thread():
                fitted[name] = _classifier(middle).fit(table, y)
    keys = ("model", "repo", "revision", "weights", "media", "frames", "size", "width")
    report = {
        "metric": metric, "positive": positive, "classes": classes, "items": len(y),
        "groups": len(set(groups)), "groups_from": source, "folds": folds, "repeats": repeats,
        "candidates": candidates, "best": best, "constant_answer_score": constant,
        "majority_accuracy": float((y == top).mean()),
        "recall": scores(y, probability.argmax(1), classes)["recall"],
        "train_share": {c: float((y == i).mean()) for i, c in enumerate(classes)},
        "models": {n: {k: m[k] for k in keys} for (m, _, _), n in zip(loaded, names) if n in used},
        "sklearn": sklearn.__version__,
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, output / "classifiers.joblib")
    with (output / "out_of_fold.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "label", "predicted", *[f"prob_{c}" for c in classes]])
        for r, p in zip(rows, probability):
            writer.writerow([r["item"], r["label"], classes[p.argmax()], *[f"{v:.6f}" for v in p]])
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    text = report_text(report)
    (output / "report.txt").write_text(text, encoding="utf-8")
    log(text)
    return report


def report_text(report):
    metric = report["metric"] + (f" ({report['positive']})" if report["positive"] else "")
    lines = [f"{report['items']} items in {report['groups']} groups, {report['folds']} folds, "
             f"{report['repeats']} repeat(s), metric {metric}", "",
             f"{'features':<18}{'score':>8}{'+-':>8}{'accuracy':>10}"]
    lines += [f"{c['features']:<18}{c['score']:>8.4f}{c['score_std']:>8.4f}{c['accuracy']:>10.4f}"
              for c in report["candidates"]]
    lines += [f"{'one fixed answer':<18}{report['constant_answer_score']:>8.4f}", "",
              f"Saved: {report['best']}", "Recall per class: "
              + ", ".join(f"{c} {v:.3f}" for c, v in report["recall"].items())]
    if report["candidates"][0]["score"] <= report["constant_answer_score"]:
        lines.append("WARNING: nothing beats always giving the same answer; do not submit this.")
    return "\n".join(lines) + "\n"


def run_predict(run, folders, output, sample=None, label_values=None, log=print):
    import joblib
    import sklearn

    run = Path(run)
    if Path(output).exists():
        raise FileExistsError(f"The file exists already: {output}")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if report["sklearn"] != sklearn.__version__:
        raise RuntimeError(f"The run was made with scikit-learn {report['sklearn']}, this is "
                           f"{sklearn.__version__}; run compare again.")
    classes = report["classes"]
    if label_values and len(label_values) != len(classes):
        raise ValueError(f"--label-values needs one value per class: {classes}")
    given = {meta["model"]: (meta, rows, table) for meta, rows, table in map(load_features, folders)}
    missing = sorted(set(report["models"]) - set(given))
    if missing:
        raise ValueError(f"Test features are missing for: {', '.join(missing)}")
    items = None
    for name, trained in report["models"].items():
        meta, rows, _ = given[name]
        different = [k for k, v in trained.items() if meta[k] != v]
        if different:
            raise ValueError(f"The test features of {name} differ from train in: {', '.join(different)}")
        if items is not None and [r["item"] for r in rows] != items:
            raise ValueError("The test features come from different files.")
        items = [r["item"] for r in rows]
    values = label_values or classes
    submission_table(items, [values[0]] * len(items), sample)
    classifiers = joblib.load(run / "classifiers.joblib")
    probability = np.zeros((len(items), len(classes)))
    count = np.zeros(len(items))
    for name in report["models"]:
        table = given[name][2]
        good = np.isfinite(table).all(1)
        probability[good] += classifiers[name].predict_proba(table[good])
        count += good
    unread = count == 0
    probability[~unread] /= count[~unread, None]
    if unread.any():
        common = max(classes, key=lambda c: report["train_share"][c])
        probability[unread, classes.index(common)] = 1
        log(f"WARNING: {int(unread.sum())} unreadable item(s) get '{common}', first: "
            f"{items[int(np.argmax(unread))]}")
    chosen = probability.argmax(1)
    write_submission(submission_table(items, [values[i] for i in chosen], sample), output)
    with Path(output).with_name(Path(output).stem + "_probabilities.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", *classes])
        writer.writerows([i, *[f"{v:.6f}" for v in p]] for i, p in zip(items, probability))
    log("Predicted (train share in brackets): " + ", ".join(
        f"{c} {(chosen == i).mean():.1%} ({report['train_share'][c]:.1%})" for i, c in enumerate(classes)))
    log(f"Submission: {output}")
    return probability
