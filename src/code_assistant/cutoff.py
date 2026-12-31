"""Pick the class for F1 metrics better than "the most probable one".

F1 rewards finding a rare class, so the best cut is often not 0.50. Here every
class gets a factor for its probability, and the largest product wins; with
two classes that is the same as moving the cut. The factors are learned from
predictions on held-out folds, and the score of a fold uses factors that were
learned on the other folds.
"""

import numpy as np

METRICS = ("f1", "macro_f1", "weighted_f1")
NAME = "ambang"             # "lightgbm+ambang" is the same model with these factors
MAX_ROWS = 100_000          # enough to place a cut
CUTS = np.round(np.arange(0.02, 0.985, 0.02), 2)
STEPS = 2.0 ** np.arange(-3, 3.25, 0.25)
ROUNDS = 3


def scale(raw, factors):
    """Probabilities times the factors, again with sum one."""
    moved = raw * factors
    total = moved.sum(axis=1, keepdims=True)
    return np.divide(moved, total, out=raw.astype(float).copy(), where=total > 0)


def _score(y, raw, factors, metric):
    size = raw.shape[1]
    chosen = (raw * factors).argmax(axis=1)
    right = np.bincount(y[chosen == y], minlength=size).astype(float)
    truth, guessed = np.bincount(y, minlength=size), np.bincount(chosen, minlength=size)
    f1 = 2 * right / np.maximum(truth + guessed, 1)
    if metric == "f1":
        return f1[1]
    if metric == "weighted_f1":
        return float((f1 * truth).sum() / truth.sum())
    return f1[(truth + guessed) > 0].mean()


def learn(y, raw, metric, seed=42):
    """The factors with the best score on these rows; all 1 when nothing is better."""
    y, raw = np.asarray(y), np.asarray(raw, dtype=float)
    if len(y) > MAX_ROWS:
        rows = np.random.default_rng(seed).choice(len(y), MAX_ROWS, replace=False)
        y, raw = y[rows], raw[rows]
    factors = np.ones(raw.shape[1])
    best = _score(y, raw, factors, metric)
    if raw.shape[1] == 2:
        found = np.array([_score(y, raw, _of_cut(cut), metric) for cut in CUTS])
        # The mean of neighbours: a peak at one cut only is mostly luck.
        smooth = np.convolve(np.pad(found, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        at = int(smooth.argmax())
        return _of_cut(CUTS[at]) if found[at] > best else factors
    for _ in range(ROUNDS):
        before = best
        for k in range(len(factors)):
            for step in STEPS:
                tried = factors.copy()
                tried[k] = step
                value = _score(y, raw, tried, metric)
                if value > best + 1e-9:
                    best, factors = value, tried
        if best <= before:
            break
    return factors / np.exp(np.log(factors).mean())


def _of_cut(cut):
    return np.array([1.0, (1 - cut) / cut])


def cut_of(factors):
    """The probability from which the second of two classes is chosen."""
    return float(factors[0] / (factors[0] + factors[1]))


def per_fold(y_folds, raw_folds, metric):
    """(factors for every fold learned on the other folds, factors learned on all folds)."""
    def on(folds):
        return learn(np.concatenate([y_folds[f] for f in folds]), np.concatenate([raw_folds[f] for f in folds]), metric)
    folds = range(len(y_folds))
    return [on([f for f in folds if f != fold]) for fold in folds], on(folds)
