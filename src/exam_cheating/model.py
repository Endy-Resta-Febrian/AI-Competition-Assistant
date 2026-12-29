"""Evaluation per subject, training and prediction."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.exam_cheating.features import BLOCKS

POSITIVE, NEGATIVE = "cheat", "normal"
METRICS = ("f1", "macro_f1")
FOLDS = 5
REPEATS = 3
MIN_FILLED = 0.9        # a feature must exist in this share of the training videos


def subject_folds(subjects, seed, folds=FOLDS):
    """(train, valid) indices; a person is never on both sides."""
    people = np.array(sorted(set(subjects)))
    if len(people) < folds:
        raise ValueError(f"{len(people)} subjects are too few for {folds} folds")
    np.random.default_rng(seed).shuffle(people)
    for part in np.array_split(people, folds):
        valid = np.isin(subjects, part)
        yield np.flatnonzero(~valid), np.flatnonzero(valid)


def make_model(kind, columns):
    """Classifier for a feature table with these columns; CLIP goes through a PCA fitted on train only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clip = [c for c in columns if c.startswith("clip:")]
    other = [c for c in columns if not c.startswith("clip:")]
    components = 0.9 if kind == "logistic" else 16
    parts = []
    if clip:
        parts.append(("clip", make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                                            PCA(components, svd_solver="full")), clip))
    if other:
        parts.append(("other", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                             StandardScaler()), other))
    last = (LogisticRegression(max_iter=3000, C=0.05) if kind == "logistic" else
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=150, random_state=0))
    return make_pipeline(ColumnTransformer(parts), last)


def score(y, predicted, metric):
    from sklearn.metrics import f1_score
    return float(f1_score(y, predicted, average="macro" if metric == "macro_f1" else "binary", zero_division=0))


def best_threshold(y, probability, metric):
    grid = np.round(np.arange(0.2, 0.801, 0.02), 2)
    scores = np.array([score(y, probability >= t, metric) for t in grid])
    top = grid[scores >= scores.max() - 1e-12]
    return float(top[np.argmin(np.abs(top - 0.5))])


def evaluate(make, X, y, subjects, metric, repeats=None):
    """Mean and spread over repeated subject splits, from out-of-fold predictions.

    ``tuned`` uses for every fold the threshold chosen on the other folds.
    """
    from sklearn.metrics import accuracy_score, roc_auc_score
    rows, probabilities = [], []
    for seed in range(repeats or REPEATS):
        probability, folds = np.zeros(len(y)), list(subject_folds(subjects, seed))
        for train, valid in folds:
            model = make().fit(X.iloc[train], y[train])
            probability[valid] = model.predict_proba(X.iloc[valid])[:, 1]
        tuned = np.zeros(len(y), int)
        for train, valid in folds:
            tuned[valid] = probability[valid] >= best_threshold(y[train], probability[train], metric)
        plain = probability >= 0.5
        rows.append({"score": score(y, plain, metric), "tuned": score(y, tuned, metric),
                     "accuracy": accuracy_score(y, plain), "auc": roc_auc_score(y, probability)})
        probabilities.append(probability)
    table = pd.DataFrame(rows)
    return {**table.mean().to_dict(), "score_std": float(table["score"].std(ddof=0))}, np.mean(probabilities, axis=0)


def feature_sets(columns):
    """Every single block and all growing combinations of the blocks present."""
    present = [b for b in BLOCKS if any(c.startswith(f"{b}:") for c in columns)]
    sets = [(b,) for b in present]
    if {"motion", "pose"} <= set(present):
        sets.append(("motion", "pose"))
    if len(present) > 1 and tuple(present) not in sets:
        sets.append(tuple(present))
    return {" + ".join(s): [c for c in columns if c.split(":")[0] in (*s, "view")] for s in sets}


def value_range(features):
    """{column: (1st, 99th percentile)} of the training videos."""
    q = features.quantile([0.01, 0.99])
    return {c: [float(q.loc[0.01, c]), float(q.loc[0.99, c])] for c in features}


def outside_range(meta, features):
    """{block: share of test values outside the usual training range}; about 0.02 when alike."""
    if "range" not in meta:             # saved by an older version
        return {}
    out = {}
    for block in meta["blocks"]:
        shares = []
        for column in (c for c in meta["columns"] if c.startswith(f"{block}:") and c in features):
            values = features[column].dropna()
            low, high = meta["range"][column]
            if len(values):
                shares.append(float(((values < low) | (values > high)).mean()))
        if shares:
            out[block] = float(np.mean(shares))
    return out


def train(videos, features, out_dir, metric="f1", repeats=None, by_clip=False, say=print):
    """Compare the candidates, fit the best on all videos and save it with its report.

    ``by_clip`` records that the features do not depend on the frame rate. The
    camera view is left out then, because sequences do not tell it.
    """
    import joblib
    import sklearn

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {out_dir}")
    unknown = sorted(set(videos["kelas"]) - {POSITIVE, NEGATIVE})
    if unknown:
        raise ValueError(f"Unexpected classes {unknown}; expected {POSITIVE} and {NEGATIVE}")
    y = (videos["kelas"] == POSITIVE).to_numpy(int)
    if len(set(y)) < 2:
        raise ValueError("Both classes are needed for training")
    subjects = videos["subjek"].to_numpy(str)
    X = features.loc[:, features.notna().mean() >= MIN_FILLED]
    if by_clip:
        X = X.drop(columns="view:side", errors="ignore")
    results, best = [], None
    for name, columns in feature_sets(X.columns).items():
        for kind in ("logistic", "boosting"):
            result, probability = evaluate(lambda: make_model(kind, columns), X[columns], y, subjects, metric, repeats)
            results.append({"features": name, "model": kind, **result})
            say(f"{name} / {kind}: {metric} {result['score']:.3f} +- {result['score_std']:.3f}, "
                f"accuracy {result['accuracy']:.3f}, AUC {result['auc']:.3f}")
            if best is None or result["score"] > best[0]["score"]:
                best = (results[-1], columns, probability)
    if best is None:
        raise ValueError("No usable feature block")
    chosen, columns, probability = best
    threshold = best_threshold(y, probability, metric) if chosen["tuned"] > chosen["score"] else 0.5
    model = make_model(chosen["model"], columns).fit(X[columns], y)
    actions = videos.assign(right=(probability >= threshold) == y).groupby(["kelas", "aksi"])["right"].mean()
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metric": metric, "features": chosen["features"], "model": chosen["model"],
        "blocks": chosen["features"].split(" + "), "columns": columns, "threshold": threshold,
        "by_clip": by_clip, "range": value_range(X[columns]),
        "always_cheat_score": score(y, np.ones(len(y), int), metric),
        "videos": len(y), "subjects": len(set(subjects)), "candidates": results,
        "accuracy_per_action": {f"{k[0]}/{k[1]}": float(v) for k, v in actions.items()},
        "train_share_cheat": float(y.mean()), "sklearn": sklearn.__version__,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    videos.assign(probability=probability).to_csv(out_dir / "oof_predictions.csv", index=False)
    (out_dir / "report.txt").write_text(report_text(meta), encoding="utf-8")
    return meta


def report_text(meta):
    metric = meta["metric"]
    lines = [f"{meta['videos']} videos, {meta['subjects']} subjects; {FOLDS} folds per subject, repeated",
             f"Always answering '{POSITIVE}': {metric} {meta['always_cheat_score']:.3f}", "",
             f"{'features':<24}{'model':<10}{metric:>9}{'+-':>7}{'tuned':>8}{'acc':>7}{'AUC':>7}"]
    for r in sorted(meta["candidates"], key=lambda r: -r["score"]):
        lines.append(f"{r['features']:<24}{r['model']:<10}{r['score']:>9.3f}{r['score_std']:>7.3f}"
                     f"{r['tuned']:>8.3f}{r['accuracy']:>7.3f}{r['auc']:>7.3f}")
    lines += ["", f"Saved: {meta['features']} / {meta['model']}, threshold {meta['threshold']:.2f}",
              "The best of several candidates looks slightly better than it is.", "", "Accuracy per action:"]
    lines += [f"  {k}: {v:.3f}" for k, v in meta["accuracy_per_action"].items()]
    if max(r["score"] for r in meta["candidates"]) <= meta["always_cheat_score"]:
        lines.append(f"WARNING: no candidate beats always answering '{POSITIVE}'.")
    return "\n".join(lines) + "\n"


def load_model(model_dir):
    import joblib
    import sklearn
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    if meta["sklearn"] != sklearn.__version__:
        raise RuntimeError(f"The model was saved with scikit-learn {meta['sklearn']}, this is {sklearn.__version__}; "
                           "train again")
    return joblib.load(model_dir / "model.joblib"), meta


def predict(model, meta, features):
    """(labels, probability of cheat); features missing for a video are imputed from train."""
    X = features.reindex(columns=meta["columns"])
    probability = model.predict_proba(X)[:, 1]
    return np.where(probability >= meta["threshold"], POSITIVE, NEGATIVE), probability
