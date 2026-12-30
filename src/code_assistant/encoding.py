"""Target encoding: a category with many values becomes the average answer of its rows.

A training row never sees its own answer: its number is made from the other
four fifths of the training rows (or from other groups). New values get the
overall average, and values with few rows are pulled towards it; how strongly
is estimated from the data.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NAME = "target_encoding"    # "ridge+target_encoding" is the same model with these numbers
MANY = 20                   # a column with more different values than this is encoded by default
PARTS = 5
EMPTY = "__kosong__"


def find_columns(wanted, features, categorical):
    """The columns to encode for the ``target_encoding`` argument: None (automatic), True, False, or names."""
    if wanted is False:
        return []
    if wanted is None or wanted is True:
        return [c for c in categorical if wanted or features[c].nunique() > MANY]
    names = [wanted] if isinstance(wanted, str) else list(wanted)
    wrong = [c for c in names if c not in categorical]
    if wrong:
        raise ValueError(f"target_encoding hanya untuk kolom kategori yang dipakai. Tidak cocok: {wrong}. "
                         f"Pilihan: {list(categorical)}")
    return list(dict.fromkeys(names))


class TargetEncoder(BaseEstimator, TransformerMixin):
    """One column per category column, or one per class for more than two classes.

    ``groups`` has one code per row label of the training table; rows of one group then never inform each other.
    """

    def __init__(self, classes=0, groups=None, seed=42):
        self.classes, self.groups, self.seed = classes, groups, seed

    def _answers(self, y):
        y = np.asarray(y)
        return np.eye(self.classes)[y.astype(int)] if self.classes > 2 else y.astype(float)[:, None]

    @staticmethod
    def _levels(values):
        return values.astype(object).where(values.notna(), EMPTY).astype(str)

    @staticmethod
    def _learn(codes, answers, size):
        """(average answer per value after pulling, overall average)."""
        middle = answers.mean(axis=0)
        rows = np.bincount(codes, minlength=size).astype(float)
        sums = np.column_stack([np.bincount(codes, weights=column, minlength=size) for column in answers.T])
        seen = rows > 0
        means = np.divide(sums, rows[:, None], out=np.tile(middle, (size, 1)), where=seen[:, None])
        total, found = rows.sum(), seen.sum()
        between = (rows[:, None] * (means - middle) ** 2).sum(axis=0)
        within = np.maximum(((answers - middle) ** 2).sum(axis=0) - between, 0) / max(total - found, 1)
        spread = (between - (found - 1) * within) / max(total - (rows ** 2).sum() / total, 1e-9)
        # The rows that the overall average counts for: many when the values hardly differ from each other.
        weight = np.clip(within / np.maximum(spread, 1e-12), 1.0, 1000.0)
        return (sums + weight * middle) / (rows[:, None] + weight), middle

    def fit(self, X, y):
        answers = self._answers(y)
        self.learned_, self.names_ = {}, list(X.columns)
        for column in X.columns:
            codes, levels = pd.factorize(self._levels(X[column]))
            numbers, middle = self._learn(codes, answers, len(levels))
            self.learned_[column] = (pd.Index(levels), numbers, middle)
        return self

    def transform(self, X):
        made = []
        for column in self.names_:
            levels, numbers, middle = self.learned_[column]
            at = levels.get_indexer(self._levels(X[column]))
            made.append(np.where(at[:, None] >= 0, numbers[at], middle))
        return np.hstack(made)

    def _parts(self, X):
        random = np.random.default_rng(self.seed)
        if self.groups is not None:
            codes = pd.factorize(np.asarray(self.groups)[X.index])[0]
            if codes.max() > 0:
                return (random.permutation(codes.max() + 1) % PARTS)[codes]
        return random.permutation(len(X)) % PARTS

    def fit_transform(self, X, y=None, **_):
        self.fit(X, y)
        result, answers, parts = self.transform(X), self._answers(y), self._parts(X)
        width = answers.shape[1]
        for number, column in enumerate(self.names_):
            codes, levels = pd.factorize(self._levels(X[column]))
            at = slice(number * width, (number + 1) * width)
            for part in np.unique(parts):
                held = parts == part
                numbers, _ = self._learn(codes[~held], answers[~held], len(levels))
                result[held, at] = numbers[codes[held]]
        return result
