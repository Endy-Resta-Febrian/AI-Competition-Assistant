"""Does the test table look like the training table? If not, the validation score may not hold on the leaderboard.

Two views of the same question. A small model tries to tell training rows from
test rows; its AUC on rows it has not seen is 0.5 when it cannot. Then every
column is compared on its own, to name what differs. No answers are used.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MIN_ROWS = 100          # per table; with fewer rows every difference can be luck
MAX_ROWS = 10_000       # per table, so the check takes seconds
CATEGORIES = 30         # the rest is counted together
SMALLEST = 0.1          # a smaller difference of a column is not worth a line
CERTAIN = 0.001         # allowed chance of naming a column by luck, over all columns
DIFFERENT, VERY_DIFFERENT = 0.6, 0.8
SHOWN = 5


@dataclass
class Shift:
    auc: float
    luck: float             # an AUC up to 0.5 + luck also happens with equal tables
    columns: list           # [{"column", "difference" (0 to 1), "detail"}], largest first
    telling: list           # the columns that the model used most

    @property
    def found(self):
        return bool(self.columns) or self.auc > max(DIFFERENT, 0.5 + self.luck)

    def describe(self):
        return {"auc": round(self.auc, 4), "columns": self.columns}

    def lines(self):
        number = f"AUC {self.auc:.2f}, 0.50 = tidak bisa dibedakan"
        if not self.found:
            return [f"Data train dan test mirip ({number})"]
        level = "sangat berbeda" if self.auc > VERY_DIFFERENT else "berbeda" if self.auc > DIFFERENT else "sedikit berbeda"
        lines = [f"[catatan] Data test {level} dari data train ({number}), jadi skor leaderboard bisa jauh dari skor validasi"
                 if self.auc > DIFFERENT else f"[catatan] Data test {level} dari data train ({number})"]
        lines += [f"  {item['column']}: {item['detail']}" for item in self.columns[:SHOWN]]
        if len(self.columns) > SHOWN:
            lines.append(f"  ... dan {len(self.columns) - SHOWN} kolom lain")
        if not self.columns:
            lines.append(f"  Tidak ada satu kolom yang menonjol. Yang paling membedakan: {', '.join(self.telling)}")
        return [*lines, "  Coba juga tanpa kolom itu (ignore=[...]). Kalau skor validasinya hampir sama, lebih aman tidak memakainya."]


def _sample(frame, seed):
    return frame.sample(min(len(frame), MAX_ROWS), random_state=seed)


def _missing(train, test):
    """(difference, p value, detail) of the share of missing values."""
    first, second = train.isna(), test.isna()
    counts = [[first.sum(), (~first).sum()], [second.sum(), (~second).sum()]]
    if 0 in np.sum(counts, axis=0):
        return 0.0, 1.0, ""
    return (abs(first.mean() - second.mean()), stats.fisher_exact(counts)[1],
            f"kosong {first.mean():.0%} di train, {second.mean():.0%} di test")


def _numbers(train, test):
    train, test = train.dropna(), test.dropna()
    if not len(train) or not len(test):
        return 0.0, 1.0, ""
    found = stats.ks_2samp(train, test, method="asymp")
    low, high = np.percentile(train, [25, 75]), np.percentile(test, [25, 75])
    return (float(found.statistic), float(found.pvalue),
            f"nilai tengah {train.median():.4g} di train, {test.median():.4g} di test " +
            f"(separuh data di {low[0]:.4g} sampai {low[1]:.4g}, dan {high[0]:.4g} sampai {high[1]:.4g})")


def _categories(train, test):
    train, test = train.dropna().astype(str), test.dropna().astype(str)
    if not len(train) or not len(test):
        return 0.0, 1.0, ""
    counts = pd.DataFrame({"train": train.value_counts(), "test": test.value_counts()}).fillna(0)
    # Chosen by both tables together: values that are frequent in one small table by luck must not be picked for it.
    together = counts.sum(axis=1).sort_values(ascending=False, kind="stable")
    expected = together * counts.sum().min() / together.sum()
    order = expected.index[expected >= 5][:CATEGORIES]
    kept, rest = counts.loc[order], counts.drop(order).sum()
    whole = pd.concat([kept, rest.to_frame("").T]) if rest.sum() else kept
    if len(whole) < 2 or not len(kept):
        return 0.0, 1.0, ""
    shares = kept / counts.sum()
    value = (shares["train"] - shares["test"]).abs().idxmax()
    whole_shares = whole / whole.sum()
    return (float((whole_shares["train"] - whole_shares["test"]).abs().sum() / 2),
            float(stats.chi2_contingency(whole.to_numpy()).pvalue),
            f"'{str(value)[:30]}' {shares.loc[value, 'train']:.0%} di train, {shares.loc[value, 'test']:.0%} di test")


def _different_columns(train, test, categorical):
    found = []
    for column in train.columns:
        compare = _categories if column in categorical else _numbers
        views = [compare(train[column], test[column]), _missing(train[column], test[column])]
        views = [v for v in views if v[0] >= SMALLEST and v[1] < CERTAIN / len(train.columns)]
        if views:
            difference, _, detail = max(views, key=lambda v: v[0])
            found.append({"column": str(column), "difference": round(float(difference), 4), "detail": detail})
    return sorted(found, key=lambda item: -item["difference"])


def _tell_apart(train, test, categorical, seed):
    """(AUC on rows that the model has not seen, its most used columns)."""
    from lightgbm import LGBMClassifier
    both = pd.concat([train, test], ignore_index=True)
    for column in categorical:
        both[column] = both[column].astype("category").cat.codes.astype("int32") + 1        # 0 is a missing value
    names = list(both.columns)
    both.columns = [f"f{i}" for i in range(len(names))]        # LightGBM refuses some characters in names
    from_test = np.r_[np.zeros(len(train), int), np.ones(len(test), int)]
    guessed, used = np.zeros(len(both)), np.zeros(len(names))
    codes = [f"f{i}" for i, name in enumerate(names) if name in categorical]
    for fitted_on, tested_on in StratifiedKFold(3, shuffle=True, random_state=seed).split(both, from_test):
        model = LGBMClassifier(n_estimators=60, learning_rate=0.1, num_leaves=15, min_child_samples=20, importance_type="gain",
                               class_weight="balanced", random_state=seed, n_jobs=2, verbosity=-1)
        model.fit(both.iloc[fitted_on], from_test[fitted_on], categorical_feature=codes)
        # Ranked within the fold: the levels of three separate models cannot be compared.
        guessed[tested_on] = stats.rankdata(model.predict_proba(both.iloc[tested_on])[:, 1]) / len(tested_on)
        used += model.feature_importances_
    return float(roc_auc_score(from_test, guessed)), [str(names[i]) for i in np.argsort(-used, kind="stable")[:3] if used[i] > 0]


def compare(train, test, categorical, seed=42):
    """A ``Shift`` for two feature tables with the same columns, or None when they are too small to judge."""
    if min(len(train), len(test)) < MIN_ROWS or not len(train.columns):
        return None
    train, test = _sample(train, seed), _sample(test, seed)
    categorical = [c for c in train.columns if c in set(categorical)]
    auc, telling = _tell_apart(train, test, categorical, seed)
    luck = 4 * np.sqrt((len(train) + len(test) + 1) / (12 * len(train) * len(test)))
    return Shift(auc, float(luck), _different_columns(train, test, categorical), telling)
